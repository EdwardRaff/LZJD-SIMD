#define _GNU_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

enum { BUFFER_BYTES = 1024 * 1024 };

static int measure_file(const char *path, uint8_t *buffer,
        uint64_t *size, double *entropy) {
    uint64_t counts[256] = {0};
    FILE *input = fopen(path, "rb");
    if (input == NULL) {
        fprintf(stderr, "open failed for %s: %s\n", path, strerror(errno));
        return -1;
    }
    *size = 0;
    while (1) {
        size_t count = fread(buffer, 1, BUFFER_BYTES, input);
        for (size_t i = 0; i < count; i++) {
            counts[buffer[i]]++;
        }
        *size += count;
        if (count == 0) {
            if (ferror(input)) {
                fprintf(stderr, "read failed for %s: %s\n",
                        path, strerror(errno));
                fclose(input);
                return -1;
            }
            break;
        }
    }
    if (fclose(input) != 0) {
        fprintf(stderr, "close failed for %s: %s\n", path, strerror(errno));
        return -1;
    }
    *entropy = 0.0;
    if (*size != 0) {
        for (size_t i = 0; i < 256; i++) {
            if (counts[i] != 0) {
                double probability = (double) counts[i] / (double) *size;
                *entropy -= probability * (log(probability) / log(2.0));
            }
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MANIFEST OUTPUT_TSV\n", argv[0]);
        return EXIT_FAILURE;
    }
    FILE *manifest = fopen(argv[1], "r");
    FILE *output = fopen(argv[2], "wx");
    if (manifest == NULL || output == NULL) {
        fprintf(stderr, "failed to open input/output: %s\n", strerror(errno));
        return EXIT_FAILURE;
    }
    uint8_t *buffer = malloc(BUFFER_BYTES);
    if (buffer == NULL) {
        fprintf(stderr, "failed to allocate input buffer\n");
        return EXIT_FAILURE;
    }
    fprintf(output, "path\tsize_bytes\tentropy_bits_per_byte\n");
    char *path = NULL;
    size_t capacity = 0;
    ssize_t length;
    int status = EXIT_SUCCESS;
    while ((length = getline(&path, &capacity, manifest)) >= 0) {
        while (length > 0
                && (path[length - 1] == '\n' || path[length - 1] == '\r')) {
            path[--length] = '\0';
        }
        if (length == 0) {
            continue;
        }
        uint64_t size;
        double entropy;
        if (measure_file(path, buffer, &size, &entropy) != 0) {
            status = EXIT_FAILURE;
            break;
        }
        fprintf(output, "%s\t%" PRIu64 "\t%.12f\n", path, size, entropy);
    }
    free(path);
    free(buffer);
    fclose(manifest);
    fclose(output);
    return status;
}
