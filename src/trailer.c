#define _GNU_SOURCE
#ifndef _WIN32
#define _FILE_OFFSET_BITS 64
#endif

#include "trailer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t ru16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t ru32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t ru64(const uint8_t *p) {
    return (uint64_t)ru32(p) | ((uint64_t)ru32(p + 4) << 32);
}

static int seek_abs(FILE *f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (__int64)off, SEEK_SET);
#else
    return fseeko(f, (off_t)off, SEEK_SET);
#endif
}

static int file_size(FILE *f, uint64_t *out) {
#ifdef _WIN32
    __int64 n;
    if (_fseeki64(f, 0, SEEK_END) != 0) {
        return -1;
    }
    n = _ftelli64(f);
#else
    off_t n;
    if (fseeko(f, 0, SEEK_END) != 0) {
        return -1;
    }
    n = ftello(f);
#endif
    if (n < 0) {
        return -1;
    }
    *out = (uint64_t)n;
    return 0;
}

int aix_parse(const uint8_t trailer[16], uint64_t trailer_off, uint64_t file_size, aix_trailer *out) {
    uint32_t magic;
    uint16_t version;
    uint16_t reserved;
    uint64_t payload;
    uint64_t off;

    if (trailer == NULL || out == NULL) {
        return -1;
    }
    magic = ru32(trailer);
    version = ru16(trailer + 4);
    reserved = ru16(trailer + 6);
    payload = ru64(trailer + 8);
    if (magic != AIX_MAGIC || version != AIX_VERSION || reserved != 0) {
        return -1;
    }
    if (payload > trailer_off) {
        return -1;
    }
    off = trailer_off - payload;
    if ((off % AIX_ALIGN) != 0) {
        return -1;
    }
    if (trailer_off + 16 > file_size) {
        return -1;
    }
    out->payload_off = off;
    out->payload_size = payload;
    out->trailer_off = trailer_off;
    out->version = version;
    return 0;
}

/* Security-directory file offset, or 0. The directory entry lives in the
 * optional header. Its VirtualAddress is a file offset, not a virtual address.
 */
static uint64_t pe_cert_off(const uint8_t *hdr, size_t hdr_len, uint64_t file_size) {
    uint32_t lfanew;
    uint16_t magic;
    uint16_t opt_size;
    uint32_t num;
    uint32_t va;
    uint32_t sz;
    size_t opt;
    size_t num_off;
    size_t dd_off;
    size_t ent;

    if (hdr == NULL || hdr_len < 0x40 || hdr[0] != 'M' || hdr[1] != 'Z') {
        return 0;
    }
    lfanew = ru32(hdr + 0x3C);
    if ((uint64_t)lfanew + 24 > file_size || (size_t)lfanew + 24 > hdr_len) {
        return 0;
    }
    if (memcmp(hdr + lfanew, "PE\0\0", 4) != 0) {
        return 0;
    }
    opt_size = ru16(hdr + lfanew + 4 + 16);
    opt = (size_t)lfanew + 24;
    if (opt + 2 > hdr_len || (uint64_t)opt + opt_size > file_size || opt + opt_size > hdr_len) {
        return 0;
    }
    magic = ru16(hdr + opt);
    if (magic == 0x20B) {
        num_off = opt + 108;
        dd_off = opt + 112;
    } else if (magic == 0x10B) {
        num_off = opt + 92;
        dd_off = opt + 96;
    } else {
        return 0;
    }
    if (num_off + 4 > hdr_len) {
        return 0;
    }
    num = ru32(hdr + num_off);
    if (num <= 4) {
        return 0;
    }
    ent = dd_off + 4u * 8u;
    if (ent + 8 > hdr_len || ent + 8 > opt + opt_size) {
        return 0;
    }
    va = ru32(hdr + ent);
    sz = ru32(hdr + ent + 4);
    if (va < 16 || sz < 8) {
        return 0;
    }
    if ((uint64_t)va + sz > file_size) {
        return 0;
    }
    return va;
}

int aix_trailer_offset(const uint8_t *hdr, size_t hdr_len, uint64_t file_size, uint64_t *trailer_off) {
    uint64_t cert;

    if (trailer_off == NULL || file_size < 16) {
        return -1;
    }
    cert = pe_cert_off(hdr, hdr_len, file_size);
    *trailer_off = cert != 0 ? cert - 16 : file_size - 16;
    return 0;
}

int aix_find(const uint8_t *file, size_t size, aix_trailer *out) {
    uint64_t trailer_off;

    if (file == NULL || out == NULL) {
        return -1;
    }
    if (aix_trailer_offset(file, size, (uint64_t)size, &trailer_off) != 0) {
        return -1;
    }
    if (trailer_off + 16 > size) {
        return -1;
    }
    return aix_parse(file + trailer_off, trailer_off, (uint64_t)size, out);
}

static int read_headers(FILE *f, uint64_t file_size, uint8_t **out_buf, size_t *out_len) {
    uint8_t first[0x40];
    size_t need = 8192;
    uint8_t *buf;

    if (file_size < 0x40) {
        need = (size_t)file_size;
    }
    if (seek_abs(f, 0) != 0 || fread(first, 1, sizeof first, f) != sizeof first) {
        if (file_size >= 0x40) {
            return -1;
        }
    }
    if (file_size >= 0x40 && first[0] == 'M' && first[1] == 'Z') {
        uint32_t lfanew = ru32(first + 0x3C);
        if ((uint64_t)lfanew + 26 < file_size && lfanew < 1024 * 1024) {
            uint16_t opt_size;
            if (seek_abs(f, (uint64_t)lfanew + 4 + 16) != 0) {
                return -1;
            }
            if (fread(&opt_size, 2, 1, f) != 1) {
                return -1;
            }
            opt_size = ru16((const uint8_t *)&opt_size);
            need = (size_t)lfanew + 24u + opt_size;
            if (need < 8192) {
                need = 8192;
            }
            if (need > file_size) {
                need = (size_t)file_size;
            }
        }
    }
    buf = (uint8_t *)malloc(need);
    if (buf == NULL) {
        return -1;
    }
    if (seek_abs(f, 0) != 0 || fread(buf, 1, need, f) != need) {
        free(buf);
        return -1;
    }
    *out_buf = buf;
    *out_len = need;
    return 0;
}

int aix_find_path(const char *path, aix_trailer *out) {
    FILE *f;
    uint8_t *hdr = NULL;
    size_t hdr_len = 0;
    uint8_t tail[16];
    uint64_t sz = 0;
    uint64_t trailer_off = 0;

    if (path == NULL || out == NULL) {
        return -1;
    }
    f = fopen(path, "rb");
    if (f == NULL) {
        return -1;
    }
    if (file_size(f, &sz) != 0 || sz < 16) {
        fclose(f);
        return -1;
    }
    if (read_headers(f, sz, &hdr, &hdr_len) != 0) {
        fclose(f);
        return -1;
    }
    if (aix_trailer_offset(hdr, hdr_len, sz, &trailer_off) != 0) {
        free(hdr);
        fclose(f);
        return -1;
    }
    free(hdr);
    if (seek_abs(f, trailer_off) != 0 || fread(tail, 1, 16, f) != 16) {
        fclose(f);
        return -1;
    }
    fclose(f);
    return aix_parse(tail, trailer_off, sz, out);
}
