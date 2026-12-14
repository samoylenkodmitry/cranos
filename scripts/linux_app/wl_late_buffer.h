// Watch an implicit fence without blocking other Wayland clients. The surface
// owns a reference to the dma-buf until cancellation or transfer to the GPU.
#pragma once
#include <wayland-server-core.h>
#include "wl_timing.h"

struct late_buffer {
    struct wl_event_source *watch, *timer;
    void (*ready)(struct late_buffer *, enum outcome);
};

static void clear_late_buffer(struct late_buffer *late) {
    if (late->watch)
        wl_event_source_remove(late->watch);
    if (late->timer)
        wl_event_source_remove(late->timer);
    *late = (struct late_buffer){0};
}

static int finish_late_buffer(struct late_buffer *late, enum outcome result) {
    void (*ready)(struct late_buffer *, enum outcome) = late->ready;
    clear_late_buffer(late);
    ready(late, result);
    return 0;
}

static int late_buffer_expired(void *data) {
    return finish_late_buffer(data, EXPIRED);
}

static int late_buffer_ready(int fd, uint32_t mask, void *data) {
    (void)fd;
    return finish_late_buffer(data, mask == WL_EVENT_READABLE ? FINISHED : FAILED);
}

static int defer_buffer(struct late_buffer *late, struct wl_event_loop *loop,
                        int fd, int timeout_ms, void (*ready)(struct late_buffer *, enum outcome)) {
    late->ready = ready;
    late->watch = wl_event_loop_add_fd(loop, fd, WL_EVENT_READABLE, late_buffer_ready, late);
    late->timer = wl_event_loop_add_timer(loop, late_buffer_expired, late);
    if (!late->watch || !late->timer || wl_event_source_timer_update(late->timer, timeout_ms)) {
        clear_late_buffer(late);
        return 0;
    }
    return 1;
}
