#ifndef SINGLEAI_TRAILER_H
#define SINGLEAI_TRAILER_H

#include <stddef.h>
#include <stdint.h>

/* On-disk trailer, 16 bytes, little-endian:
 *   u32 magic 'AIXE' | u16 version | u16 reserved | u64 payload_size
 * It sits immediately before an Authenticode certificate when the file is
 * signed, and at end of file otherwise. The GGUF starts payload_size bytes
 * before the trailer, on a 64 KB boundary.
 */

#define AIX_MAGIC 0x45584941u
#define AIX_VERSION 1
#define AIX_ALIGN 65536u
#define AIX_FAT32_MAX 4294967295ull

typedef struct aix_trailer {
    uint64_t payload_off;
    uint64_t payload_size;
    uint64_t trailer_off;
    uint16_t version;
} aix_trailer;

/* Where the 16 trailer bytes are. hdr is the start of the file. */
int aix_trailer_offset(const uint8_t *hdr, size_t hdr_len, uint64_t file_size, uint64_t *trailer_off);

/* 0 on success. trailer is the 16 bytes at trailer_off. */
int aix_parse(const uint8_t trailer[16], uint64_t trailer_off, uint64_t file_size, aix_trailer *out);

/* 0 on success, -1 if the bytes are not a fused SingleAI file. */
int aix_find(const uint8_t *file, size_t size, aix_trailer *out);

/* Same, reading only the PE headers and the 16 trailer bytes.
 * Uses 64-bit file offsets, so a payload past 2 GB is fine on Windows.
 */
int aix_find_path(const char *path, aix_trailer *out);

#endif
