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

// The three spans refer to one submission. The GPU clock has a separate
// epoch. Subtract ticks before converting them to avoid losing precision.
struct gpu_sample {
    uint64_t work_ns, post_ns, uncertainty_ns, late_ns;
    uint64_t first_ns, polls, call_ns, final_ns, negative_ns, timer_ns;
};

static inline int split_fence(struct gpu_sample *out, uint64_t start, uint64_t observed,
                              uint64_t due, uint64_t polled, const uint64_t ticks[2],
                              const uint64_t clock_pair[2], uint64_t deviation, double period) {
    if (!(period > 0) || observed <= start || polled > observed ||
        ticks[0] >= ticks[1] || ticks[1] > clock_pair[0] || clock_pair[1] < observed)
        return 0;
    double work = (ticks[1] - ticks[0]) * period;
    double ago = (clock_pair[0] - ticks[1]) * period;
    if (!(work >= 1 && work < 1e12 && ago < 1e12) || ago > clock_pair[1] ||
        deviation >= 1000000000ULL)
        return 0;
    uint64_t end = clock_pair[1] - (uint64_t)ago;
    uint64_t span = observed - start;
    if ((end > observed && end - observed > deviation) ||
        (end < start && start - end > deviation) ||
        (end >= start ? end - start : 0) + deviation < (uint64_t)work)
        return 0;
    uint64_t post = end >= observed ? 0 : end < start ? span : observed - end;
    // The last event-loop timer might have been due before the GPU finished.
    // Only count lateness known to follow the GPU marker, even at max deviation.
    uint64_t latest = post > deviation ? observed - (post - deviation) : observed;
    if (due > latest)
        latest = due;
    *out = (struct gpu_sample){
        .work_ns = (uint64_t)work, .post_ns = post, .uncertainty_ns = deviation,
        .late_ns = polled > latest ? polled - latest : 0,
        .first_ns = end > (uint64_t)work ? end - (uint64_t)work : 0,
    };
    return 1;
}

struct poll_history {
    uint64_t polls, call_ns, timer_ns, last_negative;
};

static inline void record_poll(struct poll_history *p, uint64_t due, uint64_t begin,
                               uint64_t end, int negative) {
    ++p->polls;
    p->call_ns += end - begin;
    if (begin > due)
        p->timer_ns += begin - due;
    if (negative)
        p->last_negative = begin;
}

static inline void finish_sample(struct gpu_sample *s, const struct poll_history *p,
                                 uint64_t submitted, uint64_t polled, uint64_t observed) {
    // Clip GPU overlap with QueueSubmit to the measured fence interval.
    s->first_ns = s->first_ns > submitted ? s->first_ns - submitted : 0;
    if (s->post_ns > observed - submitted)
        s->post_ns = observed - submitted;
    if (s->late_ns > s->post_ns)
        s->late_ns = s->post_ns;
    s->polls = p->polls;
    s->call_ns = p->call_ns;
    s->timer_ns = p->timer_ns;
    s->final_ns = observed - polled;
    // A NOT_READY query that *started* after the latest possible GPU
    // marker proves that a later check was needed, even on an idle loop.
    uint64_t latest = observed - s->post_ns + s->uncertainty_ns;
    if (p->last_negative > latest)
        s->negative_ns = p->last_negative - latest;
}

struct timing_record {
    uint64_t start_ns, elapsed_ns;
    uint32_t phase, outcome;
    struct gpu_sample gpu;
};

struct timing_log {
    int fd;
    unsigned records;
};

struct phase_stats {
    uint64_t max_ns;
    unsigned count, expired, failed, calibrated;
    struct gpu_sample peak;
};

static inline uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t timing_begin(const struct timing_log *log) {
    return log->fd >= 0 ? monotonic_ns() : 0;
}

static inline void timing_write(struct timing_log *log, struct timing_record record) {
    if (log->fd < 0)
        return;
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

static inline void timing_record_phase(struct timing_log *log, enum phase phase,
                                       uint64_t start, uint64_t end, enum outcome outcome) {
    timing_write(log, (struct timing_record){start, end - start, phase, outcome, {0}});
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
        if (r.gpu.work_ns) {
            if (r.phase != FENCE_WAIT || r.outcome != FINISHED ||
                r.gpu.late_ns > r.gpu.post_ns || r.gpu.post_ns > r.elapsed_ns ||
                !r.gpu.polls || r.gpu.final_ns > r.gpu.call_ns || r.gpu.call_ns > r.elapsed_ns ||
                r.gpu.timer_ns > r.elapsed_ns - r.gpu.call_ns || r.gpu.negative_ns > r.gpu.post_ns ||
                (r.gpu.negative_ns && r.gpu.polls < 2) || r.gpu.first_ns > r.elapsed_ns + r.gpu.uncertainty_ns) {
                fclose(f);
                return 0;
            }
            ++s->calibrated;
        }
        if (r.elapsed_ns > s->max_ns) {
            s->max_ns = r.elapsed_ns;
            s->peak = r.gpu;
        }
    }
    int ok = !bytes && !ferror(f) && count;
    fclose(f);
    return ok;
}
