#ifndef SINGLEAI_MAP_WINDOWS_H
#define SINGLEAI_MAP_WINDOWS_H

/* Maps this process's own executable and returns a pointer at the GGUF.
 * The view stays mapped until aix_map_close. Handles are kept open for the
 * life of the view: Windows wants the mapping handle alive until UnmapViewOfFile.
 *
 * CreateFile uses FILE_SHARE_READ | FILE_SHARE_DELETE. A sharing violation on
 * the first tries is normal; Defender scans a new multi-gigabyte exe. This
 * retries for about 90 seconds.
 *
 * The payload offset must be a multiple of the allocation granularity (64 KB).
 * fuse.py is what guarantees that.
 */

#ifdef _WIN32

#include "trailer.h"

#include <stdint.h>

typedef struct aix_map {
    void *file;
    void *mapping;
    void *view;
    uint8_t *payload;
    uint64_t payload_size;
} aix_map;

int aix_map_self(aix_map *out);
void aix_map_close(aix_map *m);

#endif

#endif
