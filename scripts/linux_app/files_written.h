// Tells whether this guest writes files. A program that ends gets time as long as it does.
// Also brings the writes of all programs out of the memory of the guest.
#ifndef CRANOS_FILES_WRITTEN_H
#define CRANOS_FILES_WRITTEN_H

#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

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

// Linux counts here the memory with writes that it did not send yet.
#ifndef CRANOS_MEMINFO_PATH
#define CRANOS_MEMINFO_PATH "/proc/meminfo"
#endif
// Each processor has a part of these numbers. A write to this file adds them.
#ifndef CRANOS_STAT_REFRESH_PATH
#define CRANOS_STAT_REFRESH_PATH "/proc/sys/vm/stat_refresh"
#endif

// A slow disk gets this time before a copy of the memory or the end of the guest.
#ifndef FILES_WAIT_MS
#define FILES_WAIT_MS 5000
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

// The writes in the memory of the guest, in KiB.
static inline uint64_t unsent_kib(void) {
    char line[128];
    unsigned long long part, all = 0;
    FILE *file = fopen(CRANOS_STAT_REFRESH_PATH, "w");
    if (file) {
        fputs("1\n", file);
        fclose(file);
    }
    file = fopen(CRANOS_MEMINFO_PATH, "r");
    while (file && fgets(line, sizeof(line), file)) {
        if (sscanf(line, "Dirty: %llu", &part) == 1 || sscanf(line, "Writeback: %llu", &part) == 1 ||
            sscanf(line, "WritebackTmp: %llu", &part) == 1) {
            all += part;
        }
    }
    if (file) fclose(file);
    return all;
}

// Sends all writes of this guest. sync() waits for a disk. It only starts the writes to a folder of the host.
// Returns 0 when Linux still has some of them after FILES_WAIT_MS.
static inline int send_all_writes(void) {
    struct timespec start, now, pause = {0, 1000000};
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        sync();
        if (unsent_kib() == 0) return 1;
        clock_gettime(CLOCK_MONOTONIC, &now);
        if ((now.tv_sec - start.tv_sec) * 1000 + (now.tv_nsec - start.tv_nsec) / 1000000 >= FILES_WAIT_MS) return 0;
        nanosleep(&pause, NULL);
    }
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
