// Real Wayland event loop with a controllable implicit fence.
#include <assert.h>
#include <stdio.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include "../linux_app/wl_late_buffer.h"

static unsigned completed;
static enum outcome last;

static void complete(struct late_buffer *late, enum outcome result) {
    assert(!late->watch && !late->timer);
    last = result;
    ++completed;
}

int main(void) {
    struct wl_display *display = wl_display_create();
    assert(display);
    struct wl_event_loop *loop = wl_display_get_event_loop(display);
    struct late_buffer late = {0};
    int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    assert(fd >= 0);

    assert(defer_buffer(&late, loop, fd, 2000, complete));
    assert(!wl_event_loop_dispatch(loop, 0) && late.watch && !completed);
    assert(!eventfd_write(fd, 1));
    assert(!wl_event_loop_dispatch(loop, 100) && last == FINISHED && completed == 1);
    assert(!wl_event_loop_dispatch(loop, 0) && completed == 1);
    eventfd_t value;
    assert(!eventfd_read(fd, &value));

    assert(defer_buffer(&late, loop, fd, 1, complete));
    assert(!wl_event_loop_dispatch(loop, 100) && last == EXPIRED && completed == 2);
    assert(defer_buffer(&late, loop, fd, 2000, complete));
    assert(!eventfd_write(fd, 1));
    clear_late_buffer(&late);
    assert(!wl_event_loop_dispatch(loop, 0) && completed == 2);

    int pipefd[2];
    assert(!pipe(pipefd));
    assert(defer_buffer(&late, loop, pipefd[0], 1000, complete));
    close(pipefd[1]);
    assert(!wl_event_loop_dispatch(loop, 100) && last == FAILED && completed == 3);
    close(pipefd[0]);
    close(fd);
    wl_display_destroy(display);
    puts("PASS implicit fence readiness, expiry, cancellation and hangup");
}
