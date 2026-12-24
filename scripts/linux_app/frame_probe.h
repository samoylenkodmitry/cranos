// Opt-in input timing for disposable display tests. The caller selects a
// pixel with a stable value until the client responds. Never log its value.
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define HC_WINDOW_MARK 0xc4a00009ULL

struct frame_probe {
    unsigned x, y;
    size_t pixel;
    uint64_t events, press, received, flushed;
    uint32_t previous;
    int enabled;
};

static inline uint64_t probe_clock(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static inline int probe_init(struct frame_probe *p, const char *spec, unsigned w, unsigned h) {
    if (!spec)
        return 0;
    unsigned x, y;
    char extra;
    if (sscanf(spec, "%4u,%4u%c", &x, &y, &extra) != 2 || x >= w || y >= h)
        return -1;
    p->x = x;
    p->y = y;
    p->pixel = (size_t)y * w + x;
    p->enabled = 1;
    return 0;
}

static inline void probe_resize(struct frame_probe *p, unsigned w, unsigned h) {
    if (!p->enabled)
        return;
    p->press = 0;
    if (p->x < w && p->y < h)
        p->pixel = (size_t)p->y * w + p->x;
    else
        p->enabled = 0;
}

static inline void probe_event(struct frame_probe *p, uint64_t e, const uint32_t *pixels) {
    if (!p->enabled)
        return;
    ++p->events;
    uint32_t kind = e >> 48;
    if (kind == 6)
        p->press = 0;
    if (kind == 3 && (e & 0xffffff) && pixels) {
        p->received = probe_clock();
        p->press = p->events;
        p->flushed = 0;
        p->previous = pixels[p->pixel] & 0xffffff;
    }
}

static inline void probe_flush(struct frame_probe *p) {
    if (p->press && !p->flushed)
        p->flushed = probe_clock();
}

typedef uint64_t (*probe_call)(uint64_t, uintptr_t, uint64_t, uint64_t);

static inline int probe_frame(struct frame_probe *p, const uint32_t *pixels,
                              uint64_t commit, uint64_t submitted, uint64_t observed,
                              probe_call call) {
    if (!p->press || (pixels[p->pixel] & 0xffffff) == p->previous)
        return 0;
    uint64_t stamp[] = {p->flushed, commit, submitted, observed, probe_clock()};
    uint64_t event = p->press;
    p->press = 0;
    if (event > UINT32_MAX)
        return -1;
    uint32_t us[5];
    for (int i = 0; i < 5; ++i) {
        if (stamp[i] < (i ? stamp[i - 1] : p->received) || stamp[i] - p->received > 10000000000ULL)
            return -1;
        us[i] = (stamp[i] - p->received) / 1000;
    }
    if (!call) {
        fprintf(stderr, "INPUT_STAGES %u %u %u %u %u %u\n",
                (unsigned)event, us[0], us[1], us[2], us[3], us[4]);
        return 1;
    }
    return call(HC_WINDOW_MARK, (event << 32) | us[0], ((uint64_t)us[1] << 32) | us[2],
                ((uint64_t)us[3] << 32) | us[4]) ? -1 : 1;
}
