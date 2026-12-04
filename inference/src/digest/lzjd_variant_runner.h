#ifndef LZJD_VARIANT_RUNNER_H
#define LZJD_VARIANT_RUNNER_H

#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "lzjd_digest.h"

#ifndef LZJD_VARIANT_NAME
#error "Define LZJD_VARIANT_NAME before including lzjd_variant_runner.h"
#endif

/* A variant may append implementation-specific fields to each timing row. */
#ifndef LZJD_VARIANT_TIMING_HEADER
#define LZJD_VARIANT_TIMING_HEADER ""
#define LZJD_VARIANT_TIMING_FORMAT ""
#define LZJD_VARIANT_TIMING_VALUES(set)
#endif

#ifndef LZJD_VARIANT_COMPLETE_PREFIX
#define LZJD_VARIANT_COMPLETE_PREFIX(set) 0U
#endif

#ifndef LZJD_VARIANT_SKIPPED_HASH
#define LZJD_VARIANT_SKIPPED_HASH(set) ((void) (set))
#endif

#ifndef LZJD_VARIANT_CONSIDER_HASH
#define LZJD_VARIANT_CONSIDER_HASH(set, byte, hash, length, first_byte) \
    lzjd_seen_contains_or_insert((set), (hash))
#endif

enum {
    LZJD_MINHASH_SIZE = 1024,
    LZJD_IO_BUFFER_SIZE = 8 * 1024 * 1024
};

typedef struct {
    uint32_t len;
    uint32_t h1;
    uint8_t data[4];
} LzjdMurmur32Stream;

typedef struct {
    uint32_t values[LZJD_MINHASH_SIZE];
    size_t size;
    size_t limit;
} LzjdSignedMaxHeap;

static uint64_t lzjd_clock_ns(clockid_t clock_id) {
    struct timespec ts;
    if (clock_gettime(clock_id, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t) ts.tv_sec * UINT64_C(1000000000) + (uint64_t) ts.tv_nsec;
}

static inline uint32_t lzjd_rotl32(uint32_t value, unsigned amount) {
    return (value << amount) | (value >> (32U - amount));
}

static inline uint32_t lzjd_fmix32(uint32_t value) {
    value ^= value >> 16;
    value *= UINT32_C(0x85ebca6b);
    value ^= value >> 13;
    value *= UINT32_C(0xc2b2ae35);
    value ^= value >> 16;
    return value;
}

static inline void lzjd_murmur_reset(LzjdMurmur32Stream *state) {
    state->len = 0;
    state->h1 = 0;
}

/* Bit-for-bit equivalent to com.edwardraff.jlzjd.MurmurHash3.pushByte. */
static inline uint32_t lzjd_murmur_push_byte(
        LzjdMurmur32Stream *state, uint8_t byte) {
    const uint32_t c1 = UINT32_C(0xcc9e2d51);
    const uint32_t c2 = UINT32_C(0x1b873593);
    state->data[state->len & 3U] = byte;
    state->len++;

    uint32_t output;
    if ((state->len & 3U) == 0U) {
        uint32_t k1 = (uint32_t) state->data[0]
                | ((uint32_t) state->data[1] << 8)
                | ((uint32_t) state->data[2] << 16)
                | ((uint32_t) state->data[3] << 24);
        k1 *= c1;
        k1 = lzjd_rotl32(k1, 15);
        k1 *= c2;
        state->h1 ^= k1;
        state->h1 = lzjd_rotl32(state->h1, 13);
        state->h1 = state->h1 * 5U + UINT32_C(0xe6546b64);
        output = state->h1;
    } else {
        uint32_t k1 = 0;
        output = state->h1;
        switch (state->len & 3U) {
            case 3:
                k1 ^= (uint32_t) state->data[2] << 16;
                /* fall through */
            case 2:
                k1 ^= (uint32_t) state->data[1] << 8;
                /* fall through */
            case 1:
                k1 ^= (uint32_t) state->data[0];
                k1 *= c1;
                k1 = lzjd_rotl32(k1, 15);
                k1 *= c2;
                output ^= k1;
                break;
            default:
                break;
        }
    }
    return lzjd_fmix32(output ^ state->len);
}

static inline int lzjd_signed_less(uint32_t left, uint32_t right) {
    return (left ^ UINT32_C(0x80000000))
            < (right ^ UINT32_C(0x80000000));
}

static inline int lzjd_signed_greater(uint32_t left, uint32_t right) {
    return lzjd_signed_less(right, left);
}

static void lzjd_heap_sift_up(LzjdSignedMaxHeap *heap, size_t index) {
    while (index > 0) {
        size_t parent = (index - 1U) / 2U;
        if (!lzjd_signed_greater(heap->values[index], heap->values[parent])) {
            break;
        }
        uint32_t temporary = heap->values[index];
        heap->values[index] = heap->values[parent];
        heap->values[parent] = temporary;
        index = parent;
    }
}

static void lzjd_heap_sift_down(LzjdSignedMaxHeap *heap, size_t index) {
    while (1) {
        size_t left = index * 2U + 1U;
        if (left >= heap->size) {
            break;
        }
        size_t largest = left;
        size_t right = left + 1U;
        if (right < heap->size
                && lzjd_signed_greater(heap->values[right], heap->values[left])) {
            largest = right;
        }
        if (!lzjd_signed_greater(heap->values[largest], heap->values[index])) {
            break;
        }
        uint32_t temporary = heap->values[index];
        heap->values[index] = heap->values[largest];
        heap->values[largest] = temporary;
        index = largest;
    }
}

static inline void lzjd_heap_consider(
        LzjdSignedMaxHeap *heap, uint32_t value) {
    if (heap->limit == 0) {
        return;
    }
    if (heap->size < heap->limit) {
        heap->values[heap->size] = value;
        lzjd_heap_sift_up(heap, heap->size);
        heap->size++;
    } else if (lzjd_signed_less(value, heap->values[0])) {
        heap->values[0] = value;
        lzjd_heap_sift_down(heap, 0);
    }
}

/* Optional strategy hook, included only after stream and heap types exist. */
#ifdef LZJD_VARIANT_BATCH_HEADER
#include LZJD_VARIANT_BATCH_HEADER
#endif

static int lzjd_signed_compare(const void *left_pointer,
        const void *right_pointer) {
    uint32_t left = *(const uint32_t *) left_pointer;
    uint32_t right = *(const uint32_t *) right_pointer;
    if (lzjd_signed_less(left, right)) {
        return -1;
    }
    return lzjd_signed_less(right, left) ? 1 : 0;
}

static size_t lzjd_base64_encode(
        const uint8_t *input, size_t input_size, char *output) {
    static const char alphabet[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t input_index = 0;
    size_t output_index = 0;
    while (input_index + 3U <= input_size) {
        uint32_t block = ((uint32_t) input[input_index] << 16)
                | ((uint32_t) input[input_index + 1U] << 8)
                | (uint32_t) input[input_index + 2U];
        output[output_index++] = alphabet[(block >> 18) & 63U];
        output[output_index++] = alphabet[(block >> 12) & 63U];
        output[output_index++] = alphabet[(block >> 6) & 63U];
        output[output_index++] = alphabet[block & 63U];
        input_index += 3U;
    }
    size_t remaining = input_size - input_index;
    if (remaining == 1U) {
        uint32_t block = (uint32_t) input[input_index] << 16;
        output[output_index++] = alphabet[(block >> 18) & 63U];
        output[output_index++] = alphabet[(block >> 12) & 63U];
        output[output_index++] = '=';
        output[output_index++] = '=';
    } else if (remaining == 2U) {
        uint32_t block = ((uint32_t) input[input_index] << 16)
                | ((uint32_t) input[input_index + 1U] << 8);
        output[output_index++] = alphabet[(block >> 18) & 63U];
        output[output_index++] = alphabet[(block >> 12) & 63U];
        output[output_index++] = alphabet[(block >> 6) & 63U];
        output[output_index++] = '=';
    }
    output[output_index] = '\0';
    return output_index;
}

static int lzjd_process_file(const char *path, LzjdSeenSet *seen,
        uint8_t *io_buffer, FILE *digest_output, FILE *timing_output,
        unsigned worker_id, pthread_mutex_t *output_mutex) {
    uint64_t total_start = lzjd_clock_ns(CLOCK_MONOTONIC_RAW);
    uint64_t cpu_start = lzjd_clock_ns(CLOCK_THREAD_CPUTIME_ID);
    struct stat attributes;
    if (stat(path, &attributes) != 0) {
        fprintf(stderr, "stat failed for %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (attributes.st_size < 0) {
        fprintf(stderr, "negative file size for %s\n", path);
        return -1;
    }
    uint64_t expected_size = (uint64_t) attributes.st_size;
    size_t limit = expected_size / 2U < LZJD_MINHASH_SIZE
            ? (size_t) (expected_size / 2U) : LZJD_MINHASH_SIZE;

    FILE *input = fopen(path, "rb");
    if (input == NULL) {
        fprintf(stderr, "open failed for %s: %s\n", path, strerror(errno));
        return -1;
    }

    lzjd_seen_prepare(seen, expected_size);
    LzjdMurmur32Stream murmur = {0};
    lzjd_murmur_reset(&murmur);
    LzjdSignedMaxHeap heap = {.size = 0, .limit = limit};
    uint64_t observed_size = 0;
    uint64_t read_ns = 0;
    uint64_t update_ns = 0;

    while (1) {
        uint64_t phase_start = lzjd_clock_ns(CLOCK_MONOTONIC_RAW);
        size_t count = fread(io_buffer, 1, LZJD_IO_BUFFER_SIZE, input);
        read_ns += lzjd_clock_ns(CLOCK_MONOTONIC_RAW) - phase_start;
        if (count == 0) {
            if (ferror(input)) {
                fprintf(stderr, "read failed for %s: %s\n", path, strerror(errno));
                fclose(input);
                return -1;
            }
            break;
        }
        observed_size += count;
        phase_start = lzjd_clock_ns(CLOCK_MONOTONIC_RAW);
        size_t i = 0;
        while (i < count) {
#ifdef LZJD_VARIANT_TRY_BATCH
            size_t batched = LZJD_VARIANT_TRY_BATCH(
                    seen, &murmur, io_buffer + i, count - i, &heap);
            if (batched != 0U) {
                i += batched;
                continue;
            }
#endif
            unsigned complete_prefix = LZJD_VARIANT_COMPLETE_PREFIX(seen);
            while (i < count && murmur.len < complete_prefix) {
                (void) lzjd_murmur_push_byte(&murmur, io_buffer[i++]);
                LZJD_VARIANT_SKIPPED_HASH(seen);
            }
            if (i == count) {
                break;
            }
            uint8_t byte = io_buffer[i++];
            uint32_t hash = lzjd_murmur_push_byte(&murmur, byte);
            if (LZJD_VARIANT_CONSIDER_HASH(seen, byte, hash,
                    murmur.len, murmur.data[0])) {
                lzjd_heap_consider(&heap, hash);
                lzjd_murmur_reset(&murmur);
            }
        }
        update_ns += lzjd_clock_ns(CLOCK_MONOTONIC_RAW) - phase_start;
    }
    if (fclose(input) != 0) {
        fprintf(stderr, "close failed for %s: %s\n", path, strerror(errno));
        return -1;
    }
    if (observed_size != expected_size) {
        fprintf(stderr, "size changed for %s: expected=%" PRIu64
                " observed=%" PRIu64 "\n", path, expected_size, observed_size);
        return -1;
    }

    uint64_t finalize_start = lzjd_clock_ns(CLOCK_MONOTONIC_RAW);
    qsort(heap.values, heap.size, sizeof(*heap.values), lzjd_signed_compare);
    uint8_t packed[LZJD_MINHASH_SIZE * sizeof(uint32_t)] = {0};
    for (size_t i = 0; i < heap.size; i++) {
        uint32_t value = heap.values[i];
        packed[i * 4U] = (uint8_t) (value >> 24);
        packed[i * 4U + 1U] = (uint8_t) (value >> 16);
        packed[i * 4U + 2U] = (uint8_t) (value >> 8);
        packed[i * 4U + 3U] = (uint8_t) value;
    }
    char encoded[((sizeof(packed) + 2U) / 3U) * 4U + 1U];
    lzjd_base64_encode(packed, sizeof(packed), encoded);
    uint64_t finalize_ns = lzjd_clock_ns(CLOCK_MONOTONIC_RAW) - finalize_start;

    uint64_t cpu_ns = lzjd_clock_ns(CLOCK_THREAD_CPUTIME_ID) - cpu_start;
    uint64_t total_ns = lzjd_clock_ns(CLOCK_MONOTONIC_RAW) - total_start;
    if (output_mutex != NULL) {
        pthread_mutex_lock(output_mutex);
    }
    fprintf(digest_output, "lzjd:%s:%s\n", path, encoded);
    fprintf(timing_output,
            "%s\t%s\t%" PRIu64 "\t%zu\t%" PRIu64 "\t%" PRIu64
            "\t%" PRIu64 "\t%" PRIu64 "\t%" PRIu64 "\t%u"
            LZJD_VARIANT_TIMING_FORMAT "\n",
            LZJD_VARIANT_NAME, path, observed_size, heap.size, read_ns, update_ns,
            finalize_ns, total_ns, cpu_ns, worker_id
            LZJD_VARIANT_TIMING_VALUES(seen));
    fflush(digest_output);
    fflush(timing_output);
    if (output_mutex != NULL) {
        pthread_mutex_unlock(output_mutex);
    }
    return 0;
}

typedef struct {
    char *path;
    uint64_t size;
} LzjdParallelJob;

typedef struct {
    size_t *jobs;
    size_t head;
    size_t tail;
    pthread_mutex_t mutex;
} LzjdWorkDeque;

typedef struct {
    LzjdParallelJob *jobs;
    size_t job_count;
    LzjdWorkDeque *deques;
    unsigned worker_count;
    FILE *digest_output;
    FILE *timing_output;
    pthread_mutex_t output_mutex;
    atomic_int failed;
} LzjdParallelContext;

typedef struct {
    LzjdParallelContext *context;
    unsigned worker_id;
} LzjdWorkerArgument;

static int lzjd_parallel_job_compare(const void *left_pointer,
        const void *right_pointer) {
    const LzjdParallelJob *left = left_pointer;
    const LzjdParallelJob *right = right_pointer;
    if (left->size != right->size) {
        return left->size > right->size ? -1 : 1;
    }
    return strcmp(left->path, right->path);
}

static int lzjd_deque_pop_front(LzjdWorkDeque *deque, size_t *job) {
    int found = 0;
    pthread_mutex_lock(&deque->mutex);
    if (deque->head < deque->tail) {
        *job = deque->jobs[deque->head++];
        found = 1;
    }
    pthread_mutex_unlock(&deque->mutex);
    return found;
}

static int lzjd_deque_steal_back(LzjdWorkDeque *deque, size_t *job) {
    int found = 0;
    pthread_mutex_lock(&deque->mutex);
    if (deque->head < deque->tail) {
        *job = deque->jobs[--deque->tail];
        found = 1;
    }
    pthread_mutex_unlock(&deque->mutex);
    return found;
}

static int lzjd_next_parallel_job(LzjdParallelContext *context,
        unsigned worker_id, size_t *job) {
    if (lzjd_deque_pop_front(&context->deques[worker_id], job)) {
        return 1;
    }
    for (unsigned offset = 1; offset < context->worker_count; offset++) {
        unsigned victim = (worker_id + offset) % context->worker_count;
        if (lzjd_deque_steal_back(&context->deques[victim], job)) {
            return 1;
        }
    }
    return 0;
}

static void *lzjd_parallel_worker(void *pointer) {
    LzjdWorkerArgument *argument = pointer;
    LzjdParallelContext *context = argument->context;
    LzjdSeenSet seen;
    lzjd_seen_init(&seen);
    uint8_t *io_buffer = malloc(LZJD_IO_BUFFER_SIZE);
    if (io_buffer == NULL) {
        atomic_store(&context->failed, 1);
        lzjd_seen_destroy(&seen);
        return NULL;
    }

    size_t job;
    while (!atomic_load(&context->failed)
            && lzjd_next_parallel_job(context, argument->worker_id, &job)) {
        if (lzjd_process_file(context->jobs[job].path, &seen, io_buffer,
                context->digest_output, context->timing_output,
                argument->worker_id, &context->output_mutex) != 0) {
            atomic_store(&context->failed, 1);
            break;
        }
    }
    free(io_buffer);
    lzjd_seen_destroy(&seen);
    return NULL;
}

static int lzjd_parallel_main(unsigned worker_count, const char *manifest_path,
        const char *digest_path, const char *timing_path) {
    FILE *manifest = fopen(manifest_path, "r");
    FILE *digest_output = fopen(digest_path, "w");
    FILE *timing_output = fopen(timing_path, "w");
    if (manifest == NULL || digest_output == NULL || timing_output == NULL) {
        fprintf(stderr, "failed to open parallel input/output: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }

    LzjdParallelJob *jobs = NULL;
    size_t job_count = 0;
    size_t job_capacity = 0;
    char *path = NULL;
    size_t path_capacity = 0;
    ssize_t length;
    int status = EXIT_SUCCESS;
    while ((length = getline(&path, &path_capacity, manifest)) >= 0) {
        while (length > 0 && (path[length - 1] == '\n' || path[length - 1] == '\r')) {
            path[--length] = '\0';
        }
        if (length == 0) {
            continue;
        }
        struct stat attributes;
        if (stat(path, &attributes) != 0
                || attributes.st_size < 0) {
            fprintf(stderr, "invalid parallel manifest path: %s\n", path);
            status = EXIT_FAILURE;
            break;
        }
        if (job_count == job_capacity) {
            job_capacity = job_capacity == 0 ? 1024U : job_capacity * 2U;
            LzjdParallelJob *larger = realloc(
                    jobs, job_capacity * sizeof(*jobs));
            if (larger == NULL) {
                fprintf(stderr, "failed to grow parallel job list\n");
                status = EXIT_FAILURE;
                break;
            }
            jobs = larger;
        }
        jobs[job_count].path = strdup(path);
        jobs[job_count].size = (uint64_t) attributes.st_size;
        if (jobs[job_count].path == NULL) {
            status = EXIT_FAILURE;
            break;
        }
        job_count++;
    }
    free(path);
    fclose(manifest);
    if (status != EXIT_SUCCESS || job_count == 0 || worker_count > job_count) {
        if (job_count == 0 || worker_count > job_count) {
            fprintf(stderr, "invalid parallel worker/job count\n");
        }
        for (size_t i = 0; i < job_count; i++) {
            free(jobs[i].path);
        }
        free(jobs);
        fclose(digest_output);
        fclose(timing_output);
        return EXIT_FAILURE;
    }

    qsort(jobs, job_count, sizeof(*jobs), lzjd_parallel_job_compare);
    LzjdWorkDeque *deques = calloc(worker_count, sizeof(*deques));
    size_t *counts = calloc(worker_count, sizeof(*counts));
    size_t *positions = calloc(worker_count, sizeof(*positions));
    if (deques == NULL || counts == NULL || positions == NULL) {
        fprintf(stderr, "failed to allocate parallel queues\n");
        status = EXIT_FAILURE;
        goto parallel_cleanup_jobs;
    }
    for (size_t i = 0; i < job_count; i++) {
        counts[i % worker_count]++;
    }
    for (unsigned worker = 0; worker < worker_count; worker++) {
        deques[worker].jobs = malloc(counts[worker] * sizeof(size_t));
        if (deques[worker].jobs == NULL
                || pthread_mutex_init(&deques[worker].mutex, NULL) != 0) {
            fprintf(stderr, "failed to initialize work deque\n");
            status = EXIT_FAILURE;
            for (unsigned initialized = 0; initialized < worker; initialized++) {
                pthread_mutex_destroy(&deques[initialized].mutex);
                free(deques[initialized].jobs);
            }
            free(deques[worker].jobs);
            free(deques);
            free(counts);
            free(positions);
            goto parallel_cleanup_jobs;
        }
        deques[worker].tail = counts[worker];
    }
    for (size_t i = 0; i < job_count; i++) {
        unsigned worker = (unsigned) (i % worker_count);
        deques[worker].jobs[positions[worker]++] = i;
    }
    free(counts);
    free(positions);

    fprintf(timing_output,
            "variant\tpath\tsize_bytes\tdigest_values\tread_wall_ns"
            "\tupdate_wall_ns\tfinalize_wall_ns\ttotal_wall_ns\tthread_cpu_ns"
            "\tworker_id" LZJD_VARIANT_TIMING_HEADER "\n");
    LzjdParallelContext context = {
        .jobs = jobs,
        .job_count = job_count,
        .deques = deques,
        .worker_count = worker_count,
        .digest_output = digest_output,
        .timing_output = timing_output
    };
    atomic_init(&context.failed, 0);
    pthread_mutex_init(&context.output_mutex, NULL);
    pthread_t *threads = calloc(worker_count, sizeof(*threads));
    LzjdWorkerArgument *arguments = calloc(worker_count, sizeof(*arguments));
    if (threads == NULL || arguments == NULL) {
        fprintf(stderr, "failed to allocate worker handles\n");
        atomic_store(&context.failed, 1);
        status = EXIT_FAILURE;
    }
    unsigned started = 0;
    if (status == EXIT_SUCCESS) {
        for (unsigned worker = 0; worker < worker_count; worker++) {
            arguments[worker].context = &context;
            arguments[worker].worker_id = worker;
            if (pthread_create(&threads[worker], NULL,
                    lzjd_parallel_worker, &arguments[worker]) != 0) {
                fprintf(stderr, "failed to create worker thread\n");
                atomic_store(&context.failed, 1);
                status = EXIT_FAILURE;
                break;
            }
            started++;
        }
    }
    for (unsigned worker = 0; worker < started; worker++) {
        pthread_join(threads[worker], NULL);
    }
    if (atomic_load(&context.failed)) {
        status = EXIT_FAILURE;
    }
    free(threads);
    free(arguments);
    pthread_mutex_destroy(&context.output_mutex);
    for (unsigned worker = 0; worker < worker_count; worker++) {
        pthread_mutex_destroy(&deques[worker].mutex);
        free(deques[worker].jobs);
    }
    free(deques);

parallel_cleanup_jobs:
    for (size_t i = 0; i < job_count; i++) {
        free(jobs[i].path);
    }
    free(jobs);
    fclose(digest_output);
    fclose(timing_output);
    return status;
}

const char *lzjd_digest_variant_name(void) {
    return LZJD_VARIANT_NAME;
}

int lzjd_digest_benchmark(unsigned workers, const char *manifest_path,
        const char *digest_path, const char *timing_path) {
    if (workers == 0U) {
        fprintf(stderr, "worker count must be positive\n");
        return EXIT_FAILURE;
    }
    return lzjd_parallel_main(workers, manifest_path, digest_path, timing_path);
}

int lzjd_digest_paths_to_file(const char *const *paths, size_t path_count,
        unsigned workers, const char *digest_path) {
    if (path_count == 0U || workers == 0U || digest_path == NULL) {
        fprintf(stderr, "digest input, worker count, and output are required\n");
        return EXIT_FAILURE;
    }
    if ((size_t) workers > path_count) workers = (unsigned) path_count;

    char manifest_path[] = "/tmp/lzjd-manifest-XXXXXX";
    int manifest_fd = mkstemp(manifest_path);
    if (manifest_fd < 0) {
        fprintf(stderr, "cannot create temporary manifest: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    FILE *manifest = fdopen(manifest_fd, "w");
    if (manifest == NULL) {
        close(manifest_fd);
        unlink(manifest_path);
        return EXIT_FAILURE;
    }
    int status = EXIT_SUCCESS;
    for (size_t index = 0; index < path_count; index++) {
        if (strchr(paths[index], '\n') != NULL
                || fprintf(manifest, "%s\n", paths[index]) < 0) {
            fprintf(stderr, "invalid input path\n");
            status = EXIT_FAILURE;
            break;
        }
    }
    if (fclose(manifest) != 0) status = EXIT_FAILURE;

    char timing_path[] = "/tmp/lzjd-timing-XXXXXX";
    int timing_fd = mkstemp(timing_path);
    if (timing_fd < 0) {
        unlink(manifest_path);
        return EXIT_FAILURE;
    }
    close(timing_fd);
    if (status == EXIT_SUCCESS) {
        status = lzjd_parallel_main(
                workers, manifest_path, digest_path, timing_path);
    }
    unlink(manifest_path);
    unlink(timing_path);
    return status;
}

#endif
