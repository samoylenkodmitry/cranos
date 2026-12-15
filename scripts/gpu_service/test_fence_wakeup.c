// Linux control for descriptor lifetime, broken sources and backpressure.
// This test supplies a pollable event in place of a live renderer.
#define _GNU_SOURCE
#include <assert.h>
#include <stdbool.h>
#include <fcntl.h>
#include <unistd.h>
#include "protocol.h"

static struct {
    struct cranos_gpu_fence_event items[256];
    unsigned count;
} g_fences;

static int ready[2];
static int virgl_renderer_context_get_poll_fd(uint32_t ctx) {
    return ctx == 7 ? ready[0] : -1;
}

static void virgl_renderer_context_poll(uint32_t ctx) {
    char byte;
    assert(ctx == 7 && read(ready[0], &byte, 1) == 1);
    g_fences.items[g_fences.count++] = (struct cranos_gpu_fence_event){ctx, 4, 19};
}

#include "fence_wakeup.h"

int main(void) {
    alarm(3);
    struct fence_watches w = {0};
    int request[2], events[2];
    assert(!pipe(request) && !pipe(ready) && !pipe2(events, O_NONBLOCK));
    assert(write(request[1], "x", 1) == 1);
    assert(!watch_context(&w, 6) && !w.count);
    assert(watch_context(&w, 7) && watch_context(&w, 7) && w.count == 1);
    assert(write(ready[1], "x", 1) == 1);
    assert(worker_readable(&w, request[0], events[1]));
    struct cranos_gpu_fence_event e;
    assert(read(events[0], &e, sizeof(e)) == sizeof(e));
    assert(e.ctx_id == 7 && e.ring_idx == 4 && e.fence_id == 19 && !g_fences.count);

    // A full pipe keeps the callback for the next synchronous poll.
    while (write(events[1], &e, sizeof(e)) == sizeof(e)) {}
    assert(errno == EAGAIN && write(ready[1], "x", 1) == 1);
    assert(worker_readable(&w, request[0], events[1]));
    assert(g_fences.count == 1 && g_fences.items[0].fence_id == 19);
    g_fences.count = 0;
    forget_context(&w, 7);
    assert(!w.count && watch_context(&w, 7));
    close(ready[1]);
    assert(worker_readable(&w, request[0], events[1]) && !w.count);
    assert(fcntl(ready[0], F_GETFD) >= 0);
    return 0;
}
