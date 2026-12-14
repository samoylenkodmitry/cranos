// Exercise a real surface commit without a Vulkan device. An unsignalled
// eventfd stands in for the implicit fence. Observe wl_buffer.release on
// the wire so a premature release cannot pass even if no client redraws.
#define main compositor_main
#include "../linux_app/wl_headless.c"
#undef main
#include <assert.h>
#include <sys/eventfd.h>
#include <sys/socket.h>

int main(void) {
    struct server_state srv = {.display = wl_display_create(), .timing.fd = -1};
    assert(srv.display);
    int sockets[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
    struct wl_client *client = wl_client_create(srv.display, sockets[0]);
    assert(client);
    struct surface_state s = {.server = &srv, .pending_scale = 1};
    wl_list_init(&s.children);
    s.resource = wl_resource_create(client, &wl_surface_interface, 1, 0);
    assert(s.resource);
    wl_resource_set_user_data(s.resource, &s);
    struct dmabuf_buffer db = {.sync_fd = eventfd(0, EFD_NONBLOCK), .server = &srv, .imported = 1,
                               .width = 2, .height = 2, .format = DRM_FORMAT_XRGB8888};
    assert(db.sync_fd >= 0);
    struct wl_resource *buf = wl_resource_create(client, &wl_buffer_interface, 1, 0);
    assert(buf);
    wl_resource_set_implementation(buf, &dmabuf_buffer_impl, &db, NULL);
    assert(!setenv("WL_HEADLESS_SYNC_TIMEOUT_MS", "1", 1));
    srv.vk.enabled = 1;
    surface_attach(client, s.resource, buf, 0, 0);
    surface_commit(client, s.resource);
    wl_client_flush(client);
    uint32_t msg[4];
    assert(recv(sockets[1], msg, sizeof(msg), MSG_DONTWAIT) < 0 && errno == EAGAIN);

    // The disabled backend bypasses the GPU readback when the event fires.
    srv.vk.enabled = 0;
    assert(!eventfd_write(db.sync_fd, 1));
    assert(!wl_event_loop_dispatch(wl_display_get_event_loop(srv.display), 100));
    wl_client_flush(client);
    assert(recv(sockets[1], msg, sizeof(msg), MSG_DONTWAIT) == 8);
    assert(msg[0] == wl_resource_get_id(buf) && (msg[1] & 0xffff) == WL_BUFFER_RELEASE);
    close(db.sync_fd);
    wl_client_destroy(client);
    close(sockets[1]);
    wl_display_destroy(srv.display);
    puts("PASS surface keeps the final committed buffer until its fence signals");
}
