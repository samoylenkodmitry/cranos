// Optional per-guest trace for the headless compositor and its observer.
// A single writer appends one complete record per phase in a fresh tmpfs file.
#pragma once
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

enum phase { BUFFER_READY, READBACK, DISPLAY, SUBMISSION, FENCE_WAIT, PHASES };
enum outcome { FINISHED, EXPIRED, FAILED };
enum { MAX_RECORDS = 4096 };

struct timing_record {
    uint64_t start_ns, elapsed_ns;
    uint32_t phase, outcome;
};

struct timing_log {
    int fd;
    unsigned records;
};

struct phase_stats {
    uint64_t max_ns;
    unsigned count, expired, failed;
};

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t timing_begin(const struct timing_log *log) {
    return log->fd >= 0 ? monotonic_ns() : 0;
}

static inline void timing_record_phase(struct timing_log *log, enum phase phase,
                                       uint64_t start, uint64_t end, enum outcome outcome) {
    if (log->fd < 0)
        return;
    struct timing_record record = {start, end - start, phase, outcome};
    if (write(log->fd, &record, sizeof(record)) != sizeof(record)) {
        // A failed write can leave a seemingly complete prefix.
        fprintf(stderr, "wl_headless: incomplete timing trace\n");
        if (ftruncate(log->fd, 0))
            perror("wl_headless: cannot invalidate timing trace");
        close(log->fd);
        log->fd = -1;
        return;
    }
    if (++log->records >= MAX_RECORDS) {
        close(log->fd);
        log->fd = -1;
    }
}

static inline void timing_end(struct timing_log *log, enum phase phase, uint64_t start, enum outcome outcome) {
    if (log->fd >= 0)
        timing_record_phase(log, phase, start, monotonic_ns(), outcome);
}

// Reject a partial or saturated log. The observer takes a snapshot before
// it switches to its report page. Include only phases started in this interval.
static inline int timing_summary(const char *path, uint64_t from, uint64_t until,
                                 struct phase_stats stats[PHASES]) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    struct timing_record r;
    unsigned count = 0;
    size_t bytes;
    while ((bytes = fread(&r, 1, sizeof(r), f)) == sizeof(r)) {
        if (++count >= MAX_RECORDS || r.phase >= PHASES || r.outcome > FAILED) {
            fclose(f);
            return 0;
        }
        if (r.start_ns < from || r.start_ns >= until)
            continue;
        struct phase_stats *s = &stats[r.phase];
        ++s->count;
        s->expired += r.outcome == EXPIRED;
        s->failed += r.outcome == FAILED;
        if (r.elapsed_ns > s->max_ns)
            s->max_ns = r.elapsed_ns;
    }
    int ok = !bytes && !ferror(f) && count;
    fclose(f);
    return ok;
}
