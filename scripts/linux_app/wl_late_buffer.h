// A slow implicit fence must not discard the final frame of a static window.
// Retain at most one committed buffer per surface. Wayland owns the fd via
// the buffer resource. No callback may outlive either resource.
#pragma once
#include <stdint.h>
#include <wayland-server-core.h>
#include <wayland-server-protocol.h>

struct late_buffer {
    struct wl_resource *buffer;
    struct wl_listener destroy;
    struct wl_event_source *watch, *timer;
    void (*ready)(struct late_buffer *);
    int latched;
};

static void clear_late_buffer(struct late_buffer *late, int release) {
    if (!late->buffer)
        return;
    if (late->watch)
        wl_event_source_remove(late->watch);
    if (late->timer)
        wl_event_source_remove(late->timer);
    wl_list_remove(&late->destroy.link);
    if (release)
        wl_buffer_send_release(late->buffer);
    *late = (struct late_buffer){0};
}

static void late_buffer_destroyed(struct wl_listener *listener, void *data) {
    (void)data;
    struct late_buffer *late = wl_container_of(listener, late, destroy);
    clear_late_buffer(late, 0);
}

static int late_buffer_expired(void *data) {
    clear_late_buffer(data, 1);
    return 0;
}

static int late_buffer_ready(int fd, uint32_t mask, void *data) {
    (void)fd;
    struct late_buffer *late = data;
    if (mask == WL_EVENT_READABLE)
        late->ready(late);
    clear_late_buffer(late, 1);
    return 0;
}

static int defer_buffer(struct late_buffer *late, struct wl_event_loop *loop,
                        struct wl_resource *buffer, int fd, int timeout_ms,
                        int latched, void (*ready)(struct late_buffer *)) {
    late->buffer = buffer;
    late->ready = ready;
    late->latched = latched;
    late->destroy.notify = late_buffer_destroyed;
    wl_resource_add_destroy_listener(buffer, &late->destroy);
    late->watch = wl_event_loop_add_fd(loop, fd, WL_EVENT_READABLE, late_buffer_ready, late);
    late->timer = wl_event_loop_add_timer(loop, late_buffer_expired, late);
    if (!late->watch || !late->timer || wl_event_source_timer_update(late->timer, timeout_ms)) {
        // The caller still owns the release on failure.
        clear_late_buffer(late, 0);
        return 0;
    }
    return 1;
}
