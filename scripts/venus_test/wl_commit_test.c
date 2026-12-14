// Use real Wayland resources, the event loop and the release wire protocol.
// An eventfd controls the producer. Stub the Vulkan driver so the test can
// hold a submitted command indefinitely and detect premature reuse.
#define _GNU_SOURCE
#include <assert.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/ioctl.h>
#include <linux/sync_file.h>
#include <vulkan/vulkan.h>

static unsigned submits, polls, busy;
static VkResult submit_result = VK_SUCCESS, fence_result = VK_NOT_READY;

static VkResult submit(void) {
    assert(!busy);
    ++submits;
    busy = submit_result == VK_SUCCESS;
    return submit_result;
}

static VkResult fake_status(void) {
    assert(busy);
    ++polls;
    if (fence_result == VK_SUCCESS)
        busy = 0;
    return fence_result;
}

static int signal_fd;
static VkResult fake_export(VkDevice device, const VkFenceGetFdInfoKHR *info, int *fd) {
    (void)device;
    assert(busy && info->handleType == VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT);
    if (signal_fd < 0)
        return VK_ERROR_TOO_MANY_OBJECTS;
    *fd = signal_fd;
    return VK_SUCCESS;
}

static int fake_info(int fd, unsigned long op, struct sync_file_info *file) {
    assert(fd == signal_fd && op == SYNC_IOC_FILE_INFO);
    uint64_t val;
    if (eventfd_read(fd, &val))
        return 0;
    struct sync_fence_info *info = (void *)(uintptr_t)file->sync_fence_info;
    assert(file->num_fences >= 2);
    file->num_fences = 2;
    file->status = info[0].status = info[1].status = 1;
    info[0].timestamp_ns = 32;
    info[1].timestamp_ns = 29;
    busy = 0;
    return 0;
}

#define ioctl fake_info
#define vkResetCommandBuffer(cmd, flags) (assert(!busy), VK_SUCCESS)
#define vkBeginCommandBuffer(cmd, info) ((void)(info), VK_SUCCESS)
#define vkCmdPipelineBarrier(cmd, a, b, flags, n, p, nb, buf, ni, img) ((void)(buf), (void)(img))
#define vkCmdCopyImageToBuffer(cmd, img, layout, buf, n, regions) ((void)(regions))
#define vkEndCommandBuffer(cmd) VK_SUCCESS
#define vkResetFences(device, count, fences) (assert(!busy), VK_SUCCESS)
#define vkQueueSubmit(queue, n, info, fence) ((void)(info), submit())
#define vkGetFenceStatus(device, fence) fake_status()
#define vkWaitForFences(...) (abort(), VK_ERROR_UNKNOWN)
#define main compositor_main
#include "../linux_app/wl_headless.c"
#undef main

static struct server_state srv;
static struct wl_event_loop *loop;
static struct wl_client *client;
static int wire;
static uint32_t pixels[4];

static struct surface_state *surface(void) {
    struct surface_state *s = calloc(1, sizeof(*s));
    assert(s);
    s->server = &srv;
    s->pending_scale = 1;
    wl_list_init(&s->ready_link);
    wl_list_init(&s->children);
    wl_list_init(&s->sub_link);
    wl_list_insert(&srv.surfaces, &s->all_link);
    s->resource = wl_resource_create(client, &wl_surface_interface, 1, 0);
    assert(s->resource);
    wl_resource_set_implementation(s->resource, &surface_impl, s, surface_destroy_handler);
    return s;
}

static struct wl_resource *buffer(int ready) {
    struct dmabuf_buffer *db = calloc(1, sizeof(*db));
    assert(db);
    *db = (struct dmabuf_buffer){.sync_fd = eventfd(ready, EFD_NONBLOCK), .server = &srv,
        .imported = 1, .width = 2, .height = 2, .format = DRM_FORMAT_XRGB8888};
    assert(db->sync_fd >= 0);
    struct wl_resource *buf = wl_resource_create(client, &wl_buffer_interface, 1, 0);
    assert(buf);
    wl_resource_set_implementation(buf, &dmabuf_buffer_impl, db, dmabuf_buffer_destroy_handler);
    return buf;
}

static void commit(struct surface_state *s, struct wl_resource *buf) {
    surface_attach(client, s->resource, buf, 0, 0);
    surface_commit(client, s->resource);
}

static void expect_release(struct wl_resource *buf) {
    wl_client_flush(client);
    uint32_t msg[2];
    ssize_t n = recv(wire, msg, sizeof(msg), MSG_DONTWAIT);
    if (!buf) {
        assert(n < 0 && errno == EAGAIN);
        return;
    }
    assert(n == 8 && msg[0] == wl_resource_get_id(buf) && (msg[1] & 0xffff) == WL_BUFFER_RELEASE);
}

static void advance(VkResult result) {
    unsigned before = polls;
    fence_result = result;
    for (int i = 0; i < 4 && polls == before; ++i)
        assert(!wl_event_loop_dispatch(loop, 100));
    assert(polls == before + 1);
    fence_result = VK_NOT_READY;
}

static void move_pointer(int x) {
    int input[2];
    assert(!pipe2(input, O_NONBLOCK));
    struct wl_event_source *src = wl_event_loop_add_fd(loop, input[0], WL_EVENT_READABLE,
                                                       on_event_fifo, &srv);
    assert(src);
    uint64_t motion = (1ULL << 48) | ((uint64_t)x << 24) | 33;
    assert(write(input[1], &motion, sizeof(motion)) == sizeof(motion));
    assert(!wl_event_loop_dispatch(loop, 100));
    assert(srv.pointer_x == x && srv.pointer_y == 33);
    wl_event_source_remove(src);
    close(input[0]);
    close(input[1]);
}

static void check_readback(void) {
    _Alignas(64) uint32_t src[96];
    uint32_t ref[96], got[96];
    const uint32_t formats[] = {DRM_FORMAT_XRGB8888, DRM_FORMAT_ARGB8888,
                                DRM_FORMAT_XBGR8888, DRM_FORMAT_ABGR8888};
    for (unsigned i = 0; i < 96; ++i)
        src[i] = 0x03567891U * (i + 1);
    for (unsigned off = 0; off <= 1; ++off) {
        struct vk_state vk = {.staging_ptr = src + off, .staging_coherent = 1};
        for (unsigned fmt = 0; fmt < 4; ++fmt) {
            for (int n = 1; n <= 80; ++n) {
                struct dmabuf_buffer db = {.width = n, .height = 1, .format = formats[fmt]};
                memset(ref, 0x35, sizeof(ref));
                memcpy(got, ref, sizeof(ref));
                int a, b;
                vk.scalar_readback = 1;
                assert(!copy_readback(&vk, &db, ref + 1, &a));
                vk.scalar_readback = 0;
                assert(!copy_readback(&vk, &db, got + 1, &b));
                assert(a == b && !memcmp(ref, got, sizeof(ref)));
            }
        }
    }
}

static uint64_t marker(uint64_t op, uintptr_t a, uint64_t b, uint64_t c) {
    assert(op == HC_WINDOW_MARK && (a >> 32) == 1);
    assert((uint32_t)a <= b >> 32 && (uint32_t)b <= c >> 32);
    assert((uint32_t)c >= c >> 32);
    return 0;
}

static void check_probe(void) {
    struct frame_probe p = {0};
    uint32_t screen[2] = {0};
    assert(probe_init(&p, "2,0", 2, 1));
    assert(!probe_init(&p, "1,0", 2, 1));
    probe_event(&p, (3ULL << 48) | 1, screen);
    probe_flush(&p);
    uint64_t t = probe_clock();
    assert(!probe_frame(&p, screen, t, t, t, marker));
    screen[1] = 5;
    assert(probe_frame(&p, screen, t, t, t, marker) == 1);
    assert(!probe_frame(&p, screen, t, t, t, marker));
    probe_event(&p, (3ULL << 48) | 1, screen);
    probe_flush(&p);
    screen[1] = 6;
    assert(probe_frame(&p, screen, 0, t, t, marker) == -1);
    probe_event(&p, (3ULL << 48) | 1, screen);
    probe_event(&p, 6ULL << 48, screen);
    assert(!p.press);
}

int main(void) {
    check_readback();
    check_probe();
    srv.display = wl_display_create();
    assert(srv.display);
    srv.timing.fd = -1;
    srv.width = srv.height = 640;
    wl_list_init(&srv.ready);
    wl_list_init(&srv.surfaces);
    wl_list_init(&srv.keyboards);
    wl_list_init(&srv.pointers);
    srv.vk = (struct vk_state){.enabled = 1, .staging_buf = (VkBuffer)1,
        .staging_size = sizeof(pixels), .staging_ptr = pixels, .staging_coherent = 1};
    loop = wl_display_get_event_loop(srv.display);
    int sockets[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
    client = wl_client_create(srv.display, sockets[0]);
    assert(client);
    wire = sockets[1];
    struct surface_state *a = surface(), *b = surface();
    struct wl_resource *first = buffer(0), *second = buffer(1), *third = buffer(1);
    struct dmabuf_buffer *db = wl_resource_get_user_data(first);

    // A static window may never send another commit. The event loop must
    // deliver its final pixels and process unrelated work during both waits.
    commit(a, first);
    assert(!submits && a->late.watch);
    move_pointer(100);
    expect_release(NULL);
    assert(!eventfd_write(db->sync_fd, 1));
    assert(!wl_event_loop_dispatch(loop, 100));
    assert(busy && submits == 1 && !a->mapped);
    move_pointer(200);
    advance(VK_NOT_READY);
    assert(!a->mapped);
    expect_release(NULL);

    // Queue another client. Replace just its unsubmitted image.
    commit(b, second);
    commit(b, third);
    expect_release(second);
    assert(submits == 1);
    pixels[0] = 0x003388cc;
    advance(VK_SUCCESS);
    expect_release(first);
    assert(a->mapped && a->pixels[0] == 0xff3388cc && submits == 2);
    assert(!b->mapped && busy);
    expect_release(NULL);

    // An explicit unmap must win against the late copy.
    commit(b, NULL);
    advance(VK_SUCCESS);
    assert(!b->mapped && !busy);
    expect_release(third);

    // Reattaching one image cannot return it to the client mid-transfer.
    commit(a, second);
    commit(a, second);
    commit(a, third);
    expect_release(NULL);
    advance(VK_SUCCESS);
    expect_release(second);
    wl_resource_destroy(a->resource);
    assert(!srv.transfer.surface && busy);
    advance(VK_SUCCESS);
    expect_release(third);

    // Resource destruction cancels a pending fd event. A submitted image
    // must instead survive until completion. Never send to a dead resource.
    struct wl_resource *late = buffer(0);
    commit(b, late);
    assert(!eventfd_write(b->queued->sync_fd, 1));
    wl_resource_destroy(late);
    assert(!wl_event_loop_dispatch(loop, 0) && !b->queued && !busy);
    commit(b, first);
    int fd = db->sync_fd;
    wl_resource_destroy(first);
    assert(fcntl(fd, F_GETFD) >= 0 && busy);
    advance(VK_SUCCESS);
    assert(fcntl(fd, F_GETFD) == -1 && errno == EBADF);
    expect_release(NULL);

    // A failed submit owns no fence. The next frame can still run.
    submit_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    commit(b, second);
    assert(!busy);
    expect_release(second);
    submit_result = VK_SUCCESS;
    commit(b, third);
    assert(busy);
    advance(VK_SUCCESS);
    expect_release(third);
    expect_release(NULL);

    // A missed deadline must not free staging memory or freeze input.
    assert(!setenv("WL_HEADLESS_FENCE_TIMEOUT_NS", "0", 1));
    uint32_t old = b->pixels[0];
    pixels[0] = 0x00ff0000;
    commit(b, second);
    advance(VK_NOT_READY);
    assert(busy && srv.transfer.expired);
    move_pointer(300);
    assert(!unsetenv("WL_HEADLESS_FENCE_TIMEOUT_NS"));
    commit(b, third);
    expect_release(NULL);
    advance(VK_SUCCESS);
    assert(b->pixels[0] == old && busy);
    expect_release(second);
    advance(VK_SUCCESS);
    assert(b->pixels[0] == 0xffff0000);
    expect_release(third);

    // A successful sync-file export consumes the Vulkan fence. Only a
    // descriptor event can complete this job before its two-second watchdog.
    srv.vk.export_fence = fake_export;
    unsigned before = polls;
    signal_fd = eventfd(0, EFD_NONBLOCK);
    assert(signal_fd >= 0);
    commit(b, second);
    assert(busy && srv.transfer.sync_source);
    move_pointer(399);
    commit(b, NULL);
    expect_release(NULL);
    assert(!eventfd_write(signal_fd, 1));
    assert(!wl_event_loop_dispatch(loop, 100));
    expect_release(second);
    assert(!busy && !b->mapped && polls == before && !srv.transfer.sync_source);
    assert(fcntl(signal_fd, F_GETFD) == -1 && errno == EBADF);

    // An unsuccessful export leaves the Vulkan fence intact.
    signal_fd = -1;
    commit(b, third);
    assert(busy && !srv.transfer.exported);
    advance(VK_SUCCESS);
    expect_release(third);

    wl_event_source_remove(srv.fence_timer);
    wl_client_destroy(client);
    close(wire);
    wl_display_destroy(srv.display);
    puts("PASS asynchronous producer and GPU fences, release order, cancellation and retry");
}
