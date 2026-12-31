#include "map_windows.h"

#ifdef _WIN32

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <stdlib.h>
#include <string.h>

static int open_self(HANDLE *out) {
    wchar_t path[MAX_PATH];
    DWORD n;
    int i;

    n = GetModuleFileNameW(NULL, path, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return -1;
    }
    for (i = 0; i < 90; i++) {
        HANDLE h = CreateFileW(
            path,
            GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_DELETE,
            NULL,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            NULL);
        if (h != INVALID_HANDLE_VALUE) {
            *out = h;
            return 0;
        }
        if (GetLastError() != ERROR_SHARING_VIOLATION) {
            return -1;
        }
        Sleep(1000);
    }
    return -1;
}

static int read_at(HANDLE file, uint64_t off, void *dst, DWORD n) {
    LARGE_INTEGER li;
    DWORD got = 0;

    li.QuadPart = (LONGLONG)off;
    if (!SetFilePointerEx(file, li, NULL, FILE_BEGIN)) {
        return -1;
    }
    if (!ReadFile(file, dst, n, &got, NULL) || got != n) {
        return -1;
    }
    return 0;
}

int aix_map_self(aix_map *out) {
    HANDLE file = NULL;
    HANDLE mapping = NULL;
    void *view = NULL;
    LARGE_INTEGER sz;
    aix_trailer tr;
    uint8_t *hdr = NULL;
    uint8_t tail[16];
    DWORD hdr_need = 65536;
    uint64_t trailer_off = 0;
    DWORD hi;
    DWORD lo;

    if (out == NULL) {
        return -1;
    }
    memset(out, 0, sizeof *out);
    if (open_self(&file) != 0) {
        return -1;
    }
    if (!GetFileSizeEx(file, &sz) || sz.QuadPart < 16) {
        CloseHandle(file);
        return -1;
    }
    hdr = (uint8_t *)malloc(hdr_need);
    if (hdr == NULL) {
        CloseHandle(file);
        return -1;
    }
    if ((uint64_t)sz.QuadPart < hdr_need) {
        hdr_need = (DWORD)sz.QuadPart;
    }
    if (read_at(file, 0, hdr, hdr_need) != 0) {
        free(hdr);
        CloseHandle(file);
        return -1;
    }
    if (aix_trailer_offset(hdr, hdr_need, (uint64_t)sz.QuadPart, &trailer_off) != 0) {
        free(hdr);
        CloseHandle(file);
        return -1;
    }
    free(hdr);
    if (read_at(file, trailer_off, tail, 16) != 0 ||
        aix_parse(tail, trailer_off, (uint64_t)sz.QuadPart, &tr) != 0) {
        CloseHandle(file);
        return -1;
    }
    mapping = CreateFileMappingW(file, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mapping == NULL) {
        CloseHandle(file);
        return -1;
    }
    hi = (DWORD)(tr.payload_off >> 32);
    lo = (DWORD)(tr.payload_off & 0xffffffffu);
    view = MapViewOfFile(mapping, FILE_MAP_READ, hi, lo, (SIZE_T)tr.payload_size);
    if (view == NULL) {
        CloseHandle(mapping);
        CloseHandle(file);
        return -1;
    }
    out->file = file;
    out->mapping = mapping;
    out->view = view;
    out->payload = (uint8_t *)view;
    out->payload_size = tr.payload_size;
    return 0;
}

void aix_map_close(aix_map *m) {
    if (m == NULL) {
        return;
    }
    if (m->view != NULL) {
        UnmapViewOfFile(m->view);
    }
    if (m->mapping != NULL) {
        CloseHandle((HANDLE)m->mapping);
    }
    if (m->file != NULL) {
        CloseHandle((HANDLE)m->file);
    }
    memset(m, 0, sizeof *m);
}

#endif
