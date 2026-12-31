#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "trailer.h"

#include <stdio.h>
#include <string.h>

static int starts_gguf(const char *path, uint64_t off) {
    FILE *f = fopen(path, "rb");
    unsigned char b[4];
    int seek_ok;

    if (f == NULL) {
        return 0;
    }
#ifdef _WIN32
    seek_ok = _fseeki64(f, (__int64)off, SEEK_SET) == 0;
#else
    seek_ok = fseeko(f, (off_t)off, SEEK_SET) == 0;
#endif
    if (!seek_ok || fread(b, 1, 4, f) != 4) {
        fclose(f);
        return 0;
    }
    fclose(f);
    return memcmp(b, "GGUF", 4) == 0;
}

int main(int argc, char **argv) {
    aix_trailer tr;

    if (argc != 2) {
        fprintf(stderr, "usage: singleai-probe <fused-file>\n");
        return 2;
    }
    if (aix_find_path(argv[1], &tr) != 0) {
        fprintf(stderr, "not a fused SingleAI file: %s\n", argv[1]);
        return 1;
    }
    printf("payload_off=%llu\n", (unsigned long long)tr.payload_off);
    printf("payload_size=%llu\n", (unsigned long long)tr.payload_size);
    printf("trailer_off=%llu\n", (unsigned long long)tr.trailer_off);
    printf("gguf=%s\n", starts_gguf(argv[1], tr.payload_off) ? "yes" : "no");
    return 0;
}
