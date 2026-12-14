// Real Wayland resources with a controllable stand-in for the dma-buf fence.
#include <assert.h>
#include <stdio.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>
#include "../linux_app/wl_late_buffer.h"

static unsigned presented;

static void present(struct late_buffer *late) {
    assert(late->latched);
    assert(wl_resource_get_user_data(late->buffer) == &presented);
    ++presented;
}

int main(void) {
    struct wl_display *display = wl_display_create();
    assert(display);
    struct wl_event_loop *loop = wl_display_get_event_loop(display);
    int sockets[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0);
    struct wl_client *client = wl_client_create(display, sockets[0]);
    assert(client);
    struct wl_resource *buffer = wl_resource_create(client, &wl_buffer_interface, 1, 0);
    assert(buffer);
    wl_resource_set_user_data(buffer, &presented);
    struct late_buffer late = {0};
    int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    assert(fd >= 0);

    // The final frame may signal after the client stops drawing.
    assert(defer_buffer(&late, loop, buffer, fd, 2000, 0, present));
    assert(!wl_event_loop_dispatch(loop, 0) && late.buffer && !presented);
    late.latched = 1;
    assert(!eventfd_write(fd, 1));
    assert(!wl_event_loop_dispatch(loop, 100) && !late.buffer && presented == 1);
    assert(!wl_event_loop_dispatch(loop, 0) && presented == 1);
    eventfd_t value;
    assert(!eventfd_read(fd, &value));

    // Silence has a deadline. A superseded frame cannot replace newer pixels.
    assert(defer_buffer(&late, loop, buffer, fd, 1, 1, present));
    assert(!wl_event_loop_dispatch(loop, 100) && !late.buffer && presented == 1);
    assert(defer_buffer(&late, loop, buffer, fd, 2000, 1, present));
    clear_late_buffer(&late, 1);
    assert(!eventfd_write(fd, 1));
    assert(!wl_event_loop_dispatch(loop, 0) && presented == 1);

    // Destroying a buffer with a readable event must cancel the watcher.
    assert(defer_buffer(&late, loop, buffer, fd, 2000, 1, present));
    wl_resource_destroy(buffer);
    assert(!wl_event_loop_dispatch(loop, 0) && !late.buffer && presented == 1);
    close(fd);
    wl_client_destroy(client);
    close(sockets[1]);
    wl_display_destroy(display);
    puts("PASS late buffer readiness, expiry and cancellation");
}
