// Tells whether this guest writes files. A program that ends gets time as long as it does.
#ifndef CRANOS_FILES_WRITTEN_H
#define CRANOS_FILES_WRITTEN_H

#include <stdint.h>
#include <stdio.h>
#include <time.h>

// A test sets its own paths.
#ifndef CRANOS_DISKSTATS_PATH
#define CRANOS_DISKSTATS_PATH "/proc/diskstats"
#endif
// The file "inflight" of a disk has the reads and the writes on their way.
#ifndef CRANOS_BLOCK_DIR
#define CRANOS_BLOCK_DIR "/sys/class/block"
#endif
// vfs_ro counts the start and the end of each change in a folder of the host here. The number is odd
// while a change is on its way.
#ifndef CRANOS_VFS_CHANGES_PATH
#define CRANOS_VFS_CHANGES_PATH "/run/cranos-vfs-changes"
#endif

struct write_watch {
    uint64_t count;
    int64_t last_ms;
    int64_t checked_ms;
};

// Adds the finished writes. Returns 1 while a request is on its way.
static inline int count_writes(uint64_t *count) {
    unsigned long long done, now;
    int busy = 0;
    FILE *file = fopen(CRANOS_VFS_CHANGES_PATH, "r");
    if (file) {
        if (fscanf(file, "%llu", &done) == 1) {
            *count += done;
            busy = done & 1;
        }
        fclose(file);
    }
    file = fopen(CRANOS_DISKSTATS_PATH, "r");
    if (file) {
        char line[512], disk[64], path[320];
        while (fgets(line, sizeof(line), file)) {
            if (sscanf(line, "%*s %*s %63s %*s %*s %*s %*s %llu %*s %*s %*s %llu", disk, &done, &now) != 3) continue;
            // This number has reads too. A program that only reads has nothing to save.
            snprintf(path, sizeof(path), "%s/%s/inflight", CRANOS_BLOCK_DIR, disk);
            FILE *inflight = fopen(path, "r");
            if (inflight) {
                if (fscanf(inflight, "%*u %llu", &now) != 1) now = 0;
                fclose(inflight);
            }
            *count += done;
            busy |= now != 0;
        }
        fclose(file);
    }
    return busy;
}

// Waits after the last work of the programs until the disks and the desktop have each write. vfs_ro can
// still have changes that it collected.
static inline void wait_for_writes(int limit_ms) {
    uint64_t count = 0;
    struct timespec ts = {0, 2000000}; /* 2 ms */
    for (int waited = 0; waited < limit_ms && count_writes(&count); waited += 2) nanosleep(&ts, NULL);
}

// The time since the last write. The first call for an empty watch starts the time.
static inline int64_t ms_without_write(struct write_watch *watch, int64_t now_ms) {
    if (watch->checked_ms == 0 || now_ms - watch->checked_ms >= 100) {
        uint64_t count = 0;
        int busy = count_writes(&count);
        if (watch->checked_ms == 0 || busy || count != watch->count) watch->last_ms = now_ms;
        watch->count = count;
        watch->checked_ms = now_ms;
    }
    return now_ms - watch->last_ms;
}

#endif
