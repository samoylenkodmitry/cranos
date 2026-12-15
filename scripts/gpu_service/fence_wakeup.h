#pragma once
#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <stdint.h>
#include <unistd.h>

// The renderer owns the descriptors. Only the client process calls
// context_poll and the callbacks, even with THREAD_SYNC enabled.
enum { WATCH_CONTEXTS = 64, MAX_CONSECUTIVE_EMPTY_POLLS = 16 };
struct fence_watches {
    struct pollfd fds[WATCH_CONTEXTS + 1]; // index zero is the request socket
    uint32_t ids[WATCH_CONTEXTS + 1];
    uint8_t empty_polls[WATCH_CONTEXTS + 1];
    unsigned count;
};

static void forget_context(struct fence_watches *w, uint32_t ctx) {
    for (unsigned i = 1; i <= w->count; i++) {
        if (w->ids[i] == ctx) {
            w->fds[i] = w->fds[w->count];
            w->ids[i] = w->ids[w->count];
            w->empty_polls[i] = w->empty_polls[w->count--];
            return;
        }
    }
}

static bool watch_context(struct fence_watches *w, uint32_t ctx) {
    for (unsigned i = 1; i <= w->count; i++)
        if (w->ids[i] == ctx) return true;
    if (w->count >= WATCH_CONTEXTS) return false;
    int fd = virgl_renderer_context_get_poll_fd(ctx);
    if (fd < 0) return false;
    w->ids[++w->count] = ctx;
    w->fds[w->count] = (struct pollfd){.fd = fd, .events = POLLIN};
    w->empty_polls[w->count] = 0;
    return true;
}

static bool worker_readable(struct fence_watches *w, int sock, int notify) {
    _Static_assert(sizeof(g_fences.items) <= PIPE_BUF, "fence batches must be atomic");
    w->fds[0] = (struct pollfd){.fd = sock, .events = POLLIN};
    while (w->count) {
        int rc = poll(w->fds, w->count + 1, -1);
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0) return false;
        // Descending indices allow removal without skipping a ready slot.
        for (unsigned i = w->count; i; i--) {
            short events = w->fds[i].revents;
            if (!events) continue;
            if (events != POLLIN) {
                forget_context(w, w->ids[i]);
                continue;
            }
            unsigned before = g_fences.count;
            virgl_renderer_context_poll(w->ids[i]);
            if (g_fences.count > before) {
                w->empty_polls[i] = 0;
            } else if (++w->empty_polls[i] >= MAX_CONSECUTIVE_EMPTY_POLLS) {
                // A broken or persistently readable fd must never spin.
                forget_context(w, w->ids[i]);
            }
        }
        // A full nonblocking pipe leaves the complete batch available to
        // the next ordinary POLL_FENCES request. Never wait for a reader.
        size_t bytes = g_fences.count * sizeof(g_fences.items[0]);
        if (bytes && write(notify, g_fences.items, bytes) == (ssize_t)bytes)
            g_fences.count = 0;
        if (w->fds[0].revents) return true;
    }
    return true;
}
