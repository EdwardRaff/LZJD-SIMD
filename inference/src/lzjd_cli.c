#define _DARWIN_C_SOURCE 1
#define _POSIX_C_SOURCE 200809L

#include "lzjd_digest.h"
#include "lzjd_intersection.h"

#include <dirent.h>
#include <errno.h>
#include <getopt.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

enum { LZJD_DIGEST_CAPACITY = 1024 };

typedef struct {
    char **items;
    size_t count;
    size_t capacity;
} PathList;

typedef struct {
    char *name;
    uint32_t values[LZJD_DIGEST_CAPACITY];
    size_t count;
} Digest;

typedef struct {
    Digest *items;
    size_t count;
    size_t capacity;
} DigestList;

typedef struct {
    const DigestList *left;
    const DigestList *right;
    lzjd_intersection_fn kernel;
    unsigned threshold;
    int triangular;
    FILE *output;
    atomic_size_t next_left;
    pthread_mutex_t output_mutex;
} CompareContext;

static void usage(FILE *output, const char *program) {
    fprintf(output,
            "usage: %s [options] FILE...\n"
            "       %s -c [options] DIGEST_FILE [DIGEST_FILE]\n"
            "       %s -g [options] FILE...\n\n"
            "jLZJD-compatible options:\n"
            "  -r, --deep              recursively include regular files\n"
            "  -c, --compare           compare one digest file internally or two files\n"
            "  -g, --gen-compare       generate digests and compare all pairs\n"
            "  -t, --threshold N       only emit similarities at least N (default 20)\n"
            "  -p, --threads N         use N worker threads\n"
            "  -o, --output FILE       write output to FILE instead of stdout\n\n"
            "native extensions:\n"
            "      --parallel          enable parallel execution (default)\n"
            "      --no-parallel       force one worker\n"
            "      --intersection NAME select an intersection implementation\n"
            "      --show-config       print selected digest and intersection variants\n"
            "      --benchmark N MANIFEST DIGESTS TIMINGS\n"
            "                          emit the paper benchmark timing format\n",
            program, program, program);
}

static int parse_positive(const char *text, unsigned *value) {
    char *end = NULL;
    errno = 0;
    unsigned long parsed = strtoul(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0'
            || parsed == 0UL || parsed > UINT32_MAX) return 0;
    *value = (unsigned) parsed;
    return 1;
}

static unsigned logical_cpus(void) {
#if defined(_SC_NPROCESSORS_ONLN)
    long value = sysconf(_SC_NPROCESSORS_ONLN);
    return value > 0 && (unsigned long) value <= UINT32_MAX
            ? (unsigned) value : 1U;
#elif defined(__APPLE__)
    unsigned value = 1U;
    size_t size = sizeof(value);
    return sysctlbyname("hw.logicalcpu", &value, &size, NULL, 0) == 0
            && value != 0U ? value : 1U;
#else
    return 1U;
#endif
}

static int path_list_add(PathList *list, const char *path) {
    if (list->count == list->capacity) {
        size_t capacity = list->capacity == 0U ? 64U : list->capacity * 2U;
        char **larger = realloc(list->items, capacity * sizeof(*larger));
        if (larger == NULL) return 0;
        list->items = larger;
        list->capacity = capacity;
    }
    list->items[list->count] = strdup(path);
    if (list->items[list->count] == NULL) return 0;
    list->count++;
    return 1;
}

static void path_list_destroy(PathList *list) {
    for (size_t index = 0; index < list->count; index++) free(list->items[index]);
    free(list->items);
}

static int collect_path(PathList *list, const char *path, int recursive) {
    struct stat attributes;
    if (lstat(path, &attributes) != 0) {
        fprintf(stderr, "cannot stat %s: %s\n", path, strerror(errno));
        return 0;
    }
    if (S_ISREG(attributes.st_mode)) return path_list_add(list, path);
    if (!S_ISDIR(attributes.st_mode) || !recursive) return 1;

    DIR *directory = opendir(path);
    if (directory == NULL) {
        fprintf(stderr, "cannot open directory %s: %s\n", path, strerror(errno));
        return 0;
    }
    int ok = 1;
    struct dirent *entry;
    while (ok && (entry = readdir(directory)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0)
            continue;
        size_t length = strlen(path) + strlen(entry->d_name) + 2U;
        char *child = malloc(length);
        if (child == NULL) {
            ok = 0;
            break;
        }
        snprintf(child, length, "%s/%s", path, entry->d_name);
        ok = collect_path(list, child, recursive);
        free(child);
    }
    if (closedir(directory) != 0) ok = 0;
    return ok;
}

static int make_temp_path(char path_template[]) {
    int descriptor = mkstemp(path_template);
    if (descriptor < 0) return 0;
    if (close(descriptor) != 0 || unlink(path_template) != 0) return 0;
    return 1;
}

static int copy_file_to_stream(const char *path, FILE *output) {
    FILE *input = fopen(path, "rb");
    if (input == NULL) return 0;
    unsigned char buffer[65536];
    int ok = 1;
    while (!feof(input)) {
        size_t count = fread(buffer, 1, sizeof(buffer), input);
        if (count != 0U && fwrite(buffer, 1, count, output) != count) {
            ok = 0;
            break;
        }
        if (ferror(input)) {
            ok = 0;
            break;
        }
    }
    if (fclose(input) != 0) ok = 0;
    return ok;
}

static int base64_value(unsigned char byte) {
    if (byte >= 'A' && byte <= 'Z') return byte - 'A';
    if (byte >= 'a' && byte <= 'z') return byte - 'a' + 26;
    if (byte >= '0' && byte <= '9') return byte - '0' + 52;
    if (byte == '+') return 62;
    if (byte == '/') return 63;
    return -1;
}

static int decode_base64(const char *text, unsigned char *output,
        size_t capacity, size_t *output_size) {
    size_t used = 0;
    unsigned accumulator = 0;
    unsigned bits = 0;
    for (const unsigned char *cursor = (const unsigned char *) text;
            *cursor != '\0'; cursor++) {
        if (*cursor == '=') break;
        int value = base64_value(*cursor);
        if (value < 0) return 0;
        accumulator = (accumulator << 6) | (unsigned) value;
        bits += 6U;
        if (bits >= 8U) {
            bits -= 8U;
            if (used == capacity) return 0;
            output[used++] = (unsigned char) (accumulator >> bits);
            accumulator &= bits == 0U ? 0U : (1U << bits) - 1U;
        }
    }
    *output_size = used;
    return 1;
}

static int digest_list_add(DigestList *list, const char *name,
        const unsigned char *bytes, size_t byte_count) {
    if (byte_count % 4U != 0U || byte_count > LZJD_DIGEST_CAPACITY * 4U)
        return 0;
    if (list->count == list->capacity) {
        size_t capacity = list->capacity == 0U ? 64U : list->capacity * 2U;
        Digest *larger = realloc(list->items, capacity * sizeof(*larger));
        if (larger == NULL) return 0;
        list->items = larger;
        list->capacity = capacity;
    }
    Digest *digest = &list->items[list->count];
    digest->name = strdup(name);
    if (digest->name == NULL) return 0;
    digest->count = byte_count / 4U;
    for (size_t index = 0; index < digest->count; index++) {
        digest->values[index] = ((uint32_t) bytes[index * 4U] << 24)
                | ((uint32_t) bytes[index * 4U + 1U] << 16)
                | ((uint32_t) bytes[index * 4U + 2U] << 8)
                | (uint32_t) bytes[index * 4U + 3U];
    }
    while (digest->count != 0U && digest->values[digest->count - 1U] == 0U)
        digest->count--;
    if (!lzjd_is_strictly_signed_sorted(digest->values, digest->count)) {
        free(digest->name);
        return 0;
    }
    list->count++;
    return 1;
}

static void digest_list_destroy(DigestList *list) {
    for (size_t index = 0; index < list->count; index++) free(list->items[index].name);
    free(list->items);
}

static int load_digests(const char *path, DigestList *list) {
    FILE *input = fopen(path, "r");
    if (input == NULL) {
        fprintf(stderr, "cannot open digest file %s: %s\n", path, strerror(errno));
        return 0;
    }
    char *line = NULL;
    size_t capacity = 0;
    ssize_t length;
    int ok = 1;
    while (ok && (length = getline(&line, &capacity, input)) >= 0) {
        while (length > 0 && (line[length - 1] == '\n' || line[length - 1] == '\r'))
            line[--length] = '\0';
        if (length == 0) continue;
        if (strncmp(line, "lzjd:", 5U) != 0) {
            ok = 0;
            break;
        }
        char *separator = strrchr(line + 5U, ':');
        if (separator == NULL) {
            ok = 0;
            break;
        }
        *separator = '\0';
        unsigned char decoded[LZJD_DIGEST_CAPACITY * 4U];
        size_t decoded_size = 0;
        ok = decode_base64(separator + 1U, decoded, sizeof(decoded), &decoded_size)
                && digest_list_add(list, line + 5U, decoded, decoded_size);
    }
    free(line);
    if (fclose(input) != 0) ok = 0;
    if (!ok) fprintf(stderr, "invalid digest stream: %s\n", path);
    return ok;
}

static void *compare_worker(void *pointer) {
    CompareContext *context = pointer;
    size_t left_index;
    while ((left_index = atomic_fetch_add(&context->next_left, 1U))
            < context->left->count) {
        size_t first_right = context->triangular ? left_index + 1U : 0U;
        const Digest *left = &context->left->items[left_index];
        for (size_t right_index = first_right;
                right_index < context->right->count; right_index++) {
            const Digest *right = &context->right->items[right_index];
            size_t intersection = context->kernel(
                    left->values, left->count, right->values, right->count);
            size_t union_size = left->count + right->count - intersection;
            unsigned score = union_size == 0U ? 100U
                    : (unsigned) (100.0 * (double) intersection
                            / (double) union_size + 0.5);
            if (score >= context->threshold) {
                pthread_mutex_lock(&context->output_mutex);
                fprintf(context->output, "%s|%s|%03u\n",
                        left->name, right->name, score);
                pthread_mutex_unlock(&context->output_mutex);
            }
        }
    }
    return NULL;
}

static int compare_lists(const DigestList *left, const DigestList *right,
        int triangular, unsigned threshold, unsigned workers,
        lzjd_intersection_fn kernel, FILE *output) {
    if (left->count == 0U || right->count == 0U) return 1;
    if ((size_t) workers > left->count) workers = (unsigned) left->count;
    CompareContext context = {
        .left = left,
        .right = right,
        .kernel = kernel,
        .threshold = threshold,
        .triangular = triangular,
        .output = output,
    };
    atomic_init(&context.next_left, 0U);
    if (pthread_mutex_init(&context.output_mutex, NULL) != 0) return 0;
    pthread_t *threads = calloc(workers, sizeof(*threads));
    if (threads == NULL) {
        pthread_mutex_destroy(&context.output_mutex);
        return 0;
    }
    unsigned started = 0;
    for (; started < workers; started++) {
        if (pthread_create(&threads[started], NULL, compare_worker, &context) != 0)
            break;
    }
    for (unsigned index = 0; index < started; index++) pthread_join(threads[index], NULL);
    free(threads);
    pthread_mutex_destroy(&context.output_mutex);
    return started == workers && fflush(output) == 0;
}

static int run_comparison(const char *left_path, const char *right_path,
        unsigned threshold, unsigned workers, lzjd_intersection_fn kernel,
        FILE *output) {
    DigestList left = {0}, right = {0};
    int triangular = right_path == NULL;
    int ok = load_digests(left_path, &left);
    if (ok && triangular) ok = compare_lists(
            &left, &left, 1, threshold, workers, kernel, output);
    else if (ok) {
        ok = load_digests(right_path, &right)
                && compare_lists(&left, &right, 0,
                        threshold, workers, kernel, output);
    }
    digest_list_destroy(&left);
    digest_list_destroy(&right);
    return ok;
}

int main(int argc, char **argv) {
    if (argc == 6 && strcmp(argv[1], "--benchmark") == 0) {
        unsigned workers;
        if (!parse_positive(argv[2], &workers)) {
            fprintf(stderr, "invalid benchmark worker count\n");
            return EXIT_FAILURE;
        }
        return lzjd_digest_benchmark(
                workers, argv[3], argv[4], argv[5]);
    }

    unsigned workers = logical_cpus();
    unsigned threshold = 20U;
    int recursive = 0, compare = 0, generate_compare = 0;
    const char *output_path = NULL;
    const char *intersection_name = "native";
    enum { OPT_PARALLEL = 1000, OPT_NO_PARALLEL, OPT_INTERSECTION, OPT_SHOW_CONFIG };
    static const struct option long_options[] = {
        {"deep", no_argument, NULL, 'r'},
        {"compare", no_argument, NULL, 'c'},
        {"gen-compare", no_argument, NULL, 'g'},
        {"threshold", required_argument, NULL, 't'},
        {"threads", required_argument, NULL, 'p'},
        {"output", required_argument, NULL, 'o'},
        {"parallel", no_argument, NULL, OPT_PARALLEL},
        {"no-parallel", no_argument, NULL, OPT_NO_PARALLEL},
        {"intersection", required_argument, NULL, OPT_INTERSECTION},
        {"show-config", no_argument, NULL, OPT_SHOW_CONFIG},
        {"help", no_argument, NULL, 'h'},
        {NULL, 0, NULL, 0},
    };

    int option;
    while ((option = getopt_long(argc, argv, "rcgt:p:o:h", long_options, NULL)) != -1) {
        switch (option) {
            case 'r': recursive = 1; break;
            case 'c': compare = 1; break;
            case 'g': generate_compare = 1; break;
            case 't':
            {
                char *end = NULL;
                errno = 0;
                unsigned long parsed = strtoul(optarg, &end, 10);
                if (errno != 0 || end == optarg || *end != '\0' || parsed > 100UL) {
                    fprintf(stderr, "threshold must be between 0 and 100\n");
                    return EXIT_FAILURE;
                }
                threshold = (unsigned) parsed;
                break;
            }
            case 'p':
                if (!parse_positive(optarg, &workers)) {
                    fprintf(stderr, "invalid thread count\n");
                    return EXIT_FAILURE;
                }
                break;
            case 'o': output_path = optarg; break;
            case OPT_PARALLEL:
                if (workers == 1U) workers = logical_cpus();
                break;
            case OPT_NO_PARALLEL: workers = 1U; break;
            case OPT_INTERSECTION: intersection_name = optarg; break;
            case OPT_SHOW_CONFIG:
                printf("digest=%s\nintersection=%s\n",
                        lzjd_digest_variant_name(), lzjd_intersection_native_name());
                return EXIT_SUCCESS;
            case 'h': usage(stdout, argv[0]); return EXIT_SUCCESS;
            default: usage(stderr, argv[0]); return EXIT_FAILURE;
        }
    }
    if (compare && generate_compare) {
        fprintf(stderr, "--compare and --gen-compare are mutually exclusive\n");
        return EXIT_FAILURE;
    }
    lzjd_intersection_fn kernel = lzjd_intersection_by_name(intersection_name);
    if (kernel == NULL) {
        fprintf(stderr, "unknown intersection implementation: %s\n", intersection_name);
        return EXIT_FAILURE;
    }

    int positional_count = argc - optind;
    if (compare) {
        if (positional_count < 1 || positional_count > 2) {
            usage(stderr, argv[0]);
            return EXIT_FAILURE;
        }
        FILE *output = output_path == NULL ? stdout : fopen(output_path, "w");
        if (output == NULL) {
            fprintf(stderr, "cannot open %s: %s\n", output_path, strerror(errno));
            return EXIT_FAILURE;
        }
        int ok = run_comparison(argv[optind],
                positional_count == 2 ? argv[optind + 1] : NULL,
                threshold, workers, kernel, output);
        if (output != stdout && fclose(output) != 0) ok = 0;
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    PathList files = {0};
    int ok = 1;
    for (int index = optind; ok && index < argc; index++)
        ok = collect_path(&files, argv[index], recursive);
    if (!ok || files.count == 0U) {
        if (ok) fprintf(stderr, "no regular input files selected\n");
        path_list_destroy(&files);
        return EXIT_FAILURE;
    }

    if (generate_compare) {
        char digest_path[] = "/tmp/lzjd-generated-XXXXXX";
        if (!make_temp_path(digest_path)) ok = 0;
        if (ok) ok = lzjd_digest_paths_to_file(
                (const char *const *) files.items, files.count, workers, digest_path)
                == EXIT_SUCCESS;
        FILE *output = output_path == NULL ? stdout : fopen(output_path, "w");
        if (output == NULL) ok = 0;
        if (ok) ok = run_comparison(
                digest_path, NULL, threshold, workers, kernel, output);
        if (output != NULL && output != stdout && fclose(output) != 0) ok = 0;
        unlink(digest_path);
    } else if (output_path != NULL) {
        ok = lzjd_digest_paths_to_file(
                (const char *const *) files.items, files.count, workers, output_path)
                == EXIT_SUCCESS;
    } else {
        char digest_path[] = "/tmp/lzjd-output-XXXXXX";
        if (!make_temp_path(digest_path)) ok = 0;
        if (ok) ok = lzjd_digest_paths_to_file(
                (const char *const *) files.items, files.count, workers, digest_path)
                == EXIT_SUCCESS;
        if (ok) ok = copy_file_to_stream(digest_path, stdout);
        unlink(digest_path);
    }
    path_list_destroy(&files);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
