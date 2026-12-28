// Use real Wayland resources, the event loop and the release wire protocol.
// An eventfd controls the producer. Stub the Vulkan driver so the test can
// hold a submitted command indefinitely and detect premature reuse.
#define _GNU_SOURCE
#include <assert.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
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

#define vkResetCommandBuffer(cmd, flags) (assert(!busy), VK_SUCCESS)
#define vkBeginCommandBuffer(cmd, info) ((void)(info), VK_SUCCESS)
#define vkCmdPipelineBarrier(cmd, a, b, flags, n, p, nb, buf, ni, img) ((void)(p), (void)(buf), (void)(img))
#define vkCmdCopyImageToBuffer(cmd, img, layout, buf, n, regions) ((void)(buf), (void)(regions))
#define vkEndCommandBuffer(cmd) VK_SUCCESS
#define vkResetFences(device, count, fences) (assert(!busy), VK_SUCCESS)
#define vkQueueSubmit(queue, n, info, fence) ((void)(info), submit())
#define vkGetFenceStatus(device, fence) fake_status()
#define vkWaitForFences(...) (abort(), VK_ERROR_UNKNOWN)
#define CRANOS_TEST_VMMCALL 1
#define main compositor_main
#include "../linux_app/wl_headless.c"
#undef main

static CranosWindowMetaV2 recorded_metas[32];
static unsigned recorded_meta_count;
// Windows that the desktop knows, as in WindowSurfaceTableV2 of cranos-runtime.
static struct { uint32_t id; uint64_t token; } table[16];
static unsigned table_len;
static int strict_table;
static uint64_t next_test_host_token = 700;
static int old_desktop;
// The pictures of the windows in their order.
static CranosPresentV2 shown[16];
static unsigned shown_count;
static uint64_t surface_flags;
static uint64_t desktop_scale = SCALE_ONE;

static uint64_t strict_meta(const CranosWindowMetaV2 *m) {
    unsigned at = 0;
    while (at < table_len && table[at].id != m->local_win_id)
        ++at;
    unsigned parent = 0;
    while (parent < table_len && table[parent].id != m->parent_local_id)
        ++parent;
    if (m->parent_local_id && parent == table_len)
        return UINT64_MAX;
    if (m->op == CRANOS_META_OP_MAP) {
        // The desktop accepts each new number, also for a window that it already shows.
        if (at < table_len || table_len == 16)
            return UINT64_MAX;
        table[table_len].id = m->local_win_id;
        return table[table_len++].token = next_test_host_token++;
    }
    if (at == table_len || table[at].token != m->host_token)
        return UINT64_MAX;
    if (m->op == CRANOS_META_OP_UNMAP)
        table[at] = table[--table_len];
    return 0;
}

static uint64_t cranos_vmmcall(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)stride;
    if (op == CRANOS_HC_WINDOW_META_V2 && dims == sizeof(CranosWindowMetaV2)) {
        const CranosWindowMetaV2 *m = (const CranosWindowMetaV2 *)ptr;
        if (recorded_meta_count < 32)
            recorded_metas[recorded_meta_count++] = *m;
        if (strict_table)
            return strict_meta(m);
        if (m->op == CRANOS_META_OP_MAP)
            return next_test_host_token++;
        return old_desktop && m->op > CRANOS_META_OP_ACK_CONFIGURE ? UINT64_MAX : 0;
    }
    if (op == CRANOS_HC_WINDOW_PRESENT_V2 && shown_count < 16)
        shown[shown_count++] = *(const CranosPresentV2 *)ptr;
    if (op == HC_SURFACE_META)
        surface_flags = ptr;
    if (op == HC_CLOCK)
        return dims == CLOCK_ASKS_SCALE ? desktop_scale : 0;
    return 0;
}

static uint64_t cranos_vmmcall_poll_v2(uint64_t *out_rdx, uint64_t *out_r8,
                                       uint64_t *out_r9, uint64_t *out_r10) {
    if (out_rdx) *out_rdx = 0;
    if (out_r8)  *out_r8  = 0;
    if (out_r9)  *out_r9  = 0;
    if (out_r10) *out_r10 = 0;
    return 0;
}

static struct server_state srv;
static struct wl_event_loop *loop;
static struct wl_client *client;
static int wire;
static uint32_t pixels[64 * 128];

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
        struct vk_state vk = {.staging.ptr = src + off, .staging.coherent = 1};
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

static int imports, reject_import;

static uint64_t import_frame(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t swap) {
    assert(op == HC_VENUS_PRESENT && ptr && dims == ((uint64_t)2 << 32 | 1));
    assert(swap == 1);
    ++imports;
    return reject_import ? UINT64_MAX : 0;
}

static void check_direct(void) {
    uint32_t pixels_a[2] = {0x80112233, 0x80445566};
    uint32_t pixels_b[2] = {0x80778899, 0x80010203};
    uint32_t old[2] = {17, 23};
    struct server_state host = {.width = 2, .height = 1, .hypercall = 1};
    host.timing.fd = -1;
    host.vk.direct = 1;
    host.vk.staging = (struct transfer_buffer){.ptr = pixels_a, .size = 8, .coherent = 1};
    host.vk.retained = (struct transfer_buffer){.ptr = pixels_b, .size = 8, .coherent = 1};
    struct surface_state root = {.server = &host, .buf_w = 2, .buf_h = 1, .mapped = 1,
                                 .pixels = old, .xdg_toplevel = (void *)1};
    struct dmabuf_buffer db = {.width = 2, .height = 1, .format = DRM_FORMAT_XBGR8888};
    struct readback job = {.buffer = &db, .surface = &root};
    wl_list_init(&root.children);
    wl_list_init(&host.surfaces);
    wl_list_insert(&host.surfaces, &root.all_link);
    host.focused_surface = &root;
    host.width = 4;
    assert(single_surface(&root, &job, 1) && !single_surface(&root, &job, 0));
    host.width = 2;
    assert(present_transfer(&root, &job, import_frame));
    assert(imports == 1 && old[0] == 17 && host.vk.retained.ptr == pixels_a);
    assert(present_transfer(&root, &job, import_frame));
    assert(imports == 2 && old[0] == 17 && host.vk.retained.ptr == pixels_b);
    struct surface_state popup = {.xdg_popup = (void *)1, .mapped = 1};
    wl_list_insert(&host.surfaces, &popup.all_link);
    assert(!present_transfer(&root, &job, import_frame));
    assert(!single_surface(&root, &job, 1));
    restore_transfer(&host.vk);
    assert(old[0] == 0xff998877 && old[1] == 0xff030201 && !host.vk.retained_owner);
    wl_list_remove(&popup.all_link);
    root.scale = 2;
    assert(!present_transfer(&root, &job, import_frame));
    root.scale = 1;
    host.vk.staging.coherent = 0;
    assert(!present_transfer(&root, &job, import_frame));
    host.vk.staging.coherent = 1;
    reject_import = 1;
    assert(!present_transfer(&root, &job, import_frame));
    assert(imports == 3 && !host.vk.direct && host.vk.staging.ptr == pixels_a);
    assert(!apply_readback(&root, &db));
    assert(old[0] == 0xff332211 && old[1] == 0xff665544);
}

static struct wl_resource *wm;

static void open_popup(struct surface_state *s, struct wl_resource *parent, struct wl_resource *positioner,
                       int32_t x, int32_t y, int32_t w, int32_t h) {
    wm_base_get_xdg_surface(client, wm, 0, s->resource);
    xdg_surface_get_popup(client, s->xdg_surface, 0, parent, positioner);
    surface_commit(client, s->resource);
    wl_client_flush(client);
    // xdg_popup.configure followed by xdg_surface.configure.
    uint32_t msg[9];
    assert(recv(wire, msg, sizeof(msg), MSG_DONTWAIT) == (ssize_t)sizeof(msg));
    assert(msg[0] == wl_resource_get_id(s->xdg_popup) && (msg[1] & 0xffff) == XDG_POPUP_CONFIGURE);
    assert((int32_t)msg[2] == x && (int32_t)msg[3] == y);
    assert((int32_t)msg[4] == w && (int32_t)msg[5] == h);
    assert(msg[6] == wl_resource_get_id(s->xdg_surface) && (msg[7] & 0xffff) == XDG_SURFACE_CONFIGURE);
}

static struct surface_state *popup_at(struct wl_resource *parent, struct wl_resource *positioner,
                                      int32_t x, int32_t y, int32_t w, int32_t h) {
    struct surface_state *s = surface();
    open_popup(s, parent, positioner, x, y, w, h);
    return s;
}

static void dismiss(struct surface_state *s) {
    wl_resource_destroy(s->xdg_popup);
    wl_resource_destroy(s->xdg_surface);
    wl_resource_destroy(s->resource);
}

static void check_popup(void) {
    wm = wl_resource_create(client, &xdg_wm_base_interface, 2, 0);
    struct surface_state *root = surface();
    wm_base_get_xdg_surface(client, wm, 0, root->resource);
    xdg_surface_set_geom(client, root->xdg_surface, 10, 15, 620, 610);
    surface_commit(client, root->resource);
    struct wl_resource *p = wl_resource_create(client, &xdg_positioner_interface, 2, 0);
    struct positioner_state position = {0};
    wl_resource_set_implementation(p, &positioner_impl, &position, NULL);
    positioner_impl.set_size(client, p, 200, 100);
    positioner_impl.set_anchor_rect(client, p, 580, 40, 20, 10);
    positioner_impl.set_anchor(client, p, XDG_POSITIONER_ANCHOR_BOTTOM_RIGHT);
    positioner_impl.set_gravity(client, p, XDG_POSITIONER_GRAVITY_BOTTOM_LEFT);
    positioner_impl.set_offset(client, p, 3, 2);
    struct surface_state *menu = popup_at(root->xdg_surface, p, 403, 52, 200, 100);
    assert(menu->popup_x == 413 && menu->popup_y == 67);
    xdg_surface_set_geom(client, menu->xdg_surface, 6, 4, 200, 100);
    assert(menu->popup_x == 413);
    surface_commit(client, menu->resource);
    assert(menu->popup_x == 407 && menu->popup_y == 63);
    menu->mapped = 1;
    menu->buf_w = 212;
    menu->buf_h = 108;
    menu->pixels = calloc(menu->buf_w * menu->buf_h, sizeof(uint32_t));
    srv.canvas = calloc(srv.width * srv.height, sizeof(uint32_t));
    assert(menu->pixels && srv.canvas);
    menu->pixels[6 * menu->buf_w + 7] = 0xff123456;
    present_canvas(&srv);
    assert(srv.canvas[69 * srv.width + 414] == 0xff123456);
    int32_t sx, sy;
    assert(pick_pointer_target(&srv, 414, 69, &sx, &sy) == menu && sx == 7 && sy == 6);

    // The child flips to the left. The parent and child retain separate geometry.
    positioner_impl.set_anchor_rect(client, p, 180, 10, 20, 10);
    positioner_impl.set_gravity(client, p, XDG_POSITIONER_GRAVITY_BOTTOM_RIGHT);
    positioner_impl.set_constraint_adjustment(client, p, XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_FLIP_X);
    struct surface_state *child = popup_at(menu->xdg_surface, p, -17, 22, 200, 100);
    assert(child->popup_x == 396 && child->popup_y == 89);
    // GTK 4 closes a menu that moves and opens it again on the same surface.
    popup_grab(client, child->xdg_popup, NULL, 0);
    child->mapped = 1;
    wl_resource_destroy(child->xdg_popup);
    wl_resource_destroy(child->xdg_surface);
    commit(child, NULL);
    assert(!child->mapped && !child->popup_grab);
    open_popup(child, menu->xdg_surface, p, -17, 22, 200, 100);
    // A menu can also lose its picture and keep its role.
    child->mapped = 1;
    commit(child, NULL);
    assert(!child->mapped && child->xdg_popup);
    wl_client_flush(client);
    uint32_t msg[9];
    assert(recv(wire, msg, sizeof(msg), MSG_DONTWAIT) < 0);
    surface_commit(client, child->resource);
    wl_client_flush(client);
    assert(recv(wire, msg, sizeof(msg), MSG_DONTWAIT) == (ssize_t)sizeof(msg));
    assert(msg[0] == wl_resource_get_id(child->xdg_popup) && msg[6] == wl_resource_get_id(child->xdg_surface));
    dismiss(child);
    dismiss(menu);
    assert(srv.canvas[69 * srv.width + 414] != 0xff123456);
    free(srv.canvas);
    srv.canvas = NULL;
    assert(!pick_pointer_target(&srv, 414, 69, &sx, &sy));

    positioner_impl.set_anchor_rect(client, p, 570, 580, 20, 10);
    positioner_impl.set_constraint_adjustment(client, p, 0);
    dismiss(popup_at(root->xdg_surface, p, 593, 592, 200, 100));
    positioner_impl.set_constraint_adjustment(client, p, XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_SLIDE_X |
                                              XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_FLIP_Y);
    dismiss(popup_at(root->xdg_surface, p, 430, 482, 200, 100));
    // The desktop is larger than the canvas. The menu can leave its window and stays on the desktop.
    wl_list_init(&srv.outputs);
    root->v2_mapped = 1;
    root->local_win_id = 9;
    const uint64_t work = 1000 | 700 << 16, top = CRANOS_PLACE_ZERO + 50;
    wm_v2_dispatch_event(&srv, (uint64_t)CRANOS_EV_PLACE << 48 | (CRANOS_PLACE_ZERO + 300ULL) << 24 | top, 9, 0, 0, work);
    assert(root->place_x == 300 && root->place_y == 50 && screen_size(&srv, 0) == 1000 && screen_size(&srv, 1) == 700);
    dismiss(popup_at(root->xdg_surface, p, 500, 482, 200, 100));
    wm_v2_dispatch_event(&srv, (uint64_t)CRANOS_EV_PLACE << 48 | (CRANOS_PLACE_ZERO - 400ULL) << 24 | top, 9, 0, 0, work);
    assert(root->place_x == -400);
    dismiss(popup_at(root->xdg_surface, p, 593, 482, 200, 100));
    root->v2_mapped = 0;
    root->local_win_id = 0;
    srv.work_w = srv.work_h = 0;
    positioner_impl.set_constraint_adjustment(client, p, XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_SLIDE_X |
                                              XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_RESIZE_Y);
    dismiss(popup_at(root->xdg_surface, p, 430, 592, 200, 33));
    positioner_impl.set_anchor(client, p, XDG_POSITIONER_ANCHOR_NONE);
    positioner_impl.set_gravity(client, p, XDG_POSITIONER_GRAVITY_NONE);
    positioner_impl.set_anchor_rect(client, p, 200, 100, 40, 30);
    dismiss(popup_at(root->xdg_surface, p, 123, 67, 200, 100));
    wl_resource_destroy(p);
    wl_resource_destroy(root->xdg_surface);
    wl_resource_destroy(root->resource);
    wl_resource_destroy(wm);
    puts("PASS popup configure, constraints, nested geometry, pointer target and dismissal");
}

// The Xvfb test exercises real open/close notifications. Hold this watch
// quiet so that we can move the deadline without wall-clock sleeps.
static void check_mirror(struct surface_state *s, struct wl_resource *one,
                         struct wl_resource *two) {
    unsigned before = submits;
    uint64_t frames = srv.frame_count;
    srv.started = 1;
    srv.canvas = calloc((size_t)srv.width * srv.height, sizeof(*srv.canvas));
    assert(srv.canvas);
    srv.mirror = (struct desktop_mirror){
        .fd = inotify_init1(IN_NONBLOCK), .streaming = 1,
        .interval = 500000000, .next = UINT64_MAX,
    };
    assert(srv.mirror.fd >= 0);
    commit(s, one);
    commit(s, two);
    expect_release(one);
    assert(!busy && submits == before && s->queued == wl_resource_get_user_data(two));
    retry_mirror(&srv);
    expect_release(NULL);
    assert(!busy && srv.frame_count == frames);

    // No further commit. Host mode must retry even without hypercall input.
    srv.mirror.next = 0;
    assert(!srv.hypercall);
    srv.input_timer = wl_event_loop_add_timer(loop, on_input_timer, &srv);
    assert(srv.input_timer && !on_input_timer(&srv));
    wl_event_source_remove(srv.input_timer);
    srv.input_timer = NULL;
    assert(busy && submits == before + 1 && !s->queued);
    expect_release(NULL);
    advance(VK_SUCCESS);
    expect_release(two);
    ++frames;
    assert(srv.frame_count == frames);

    // A synchronous update cannot bypass the deadline either.
    srv.mirror.next = UINT64_MAX;
    present_canvas(&srv);
    assert(srv.canvas_pending && srv.frame_count == frames);
    srv.mirror.next = 0;
    retry_mirror(&srv);
    ++frames;
    assert(!srv.canvas_pending && srv.frame_count == frames);

    srv.mirror.next = UINT64_MAX;
    commit(s, one);
    commit(s, NULL);
    expect_release(one);
    retry_mirror(&srv);
    assert(!busy && !s->queued);
    commit(s, two);
    assert(!busy);
    move_pointer(73);
    retry_mirror(&srv);
    assert(busy && submits == before + 2);
    advance(VK_SUCCESS);
    expect_release(two);

    close(srv.mirror.fd);
    srv.mirror = (struct desktop_mirror){0};
    srv.started = 0;
    free(srv.canvas);
    srv.canvas = NULL;
    puts("PASS mirror pacing, superseded buffer release, unmap, final frame and input");
}

static struct surface_state *window(void) {
    struct surface_state *s = surface();
    s->xdg_toplevel = wl_resource_create(client, &xdg_toplevel_interface, 1, 0);
    assert(s->xdg_toplevel);
    wl_resource_set_implementation(s->xdg_toplevel, &toplevel_impl, s, xdg_toplevel_destroy_handler);
    return s;
}

static void cycle_window(void) {
    const uint64_t alt = (3ULL << 48) | ((uint64_t)KEY_LEFTALT << 24);
    const uint64_t tab = (3ULL << 48) | ((uint64_t)KEY_TAB << 24);
    dispatch_input_event(&srv, alt | 1);
    dispatch_input_event(&srv, tab | 1);
    dispatch_input_event(&srv, tab);
    dispatch_input_event(&srv, alt);
}

static void check_vr_windows(struct wl_resource *buf) {
    assert(!setenv("CRANOS_VR_PORT", "", 1));
    configure_desktop(&srv);
    assert(!srv.switch_windows);
    assert(!setenv("CRANOS_VR_PORT", "9950", 1));
    assert(!setenv("CRANOS_VR_MIRROR_FPS", "0", 1));
    configure_desktop(&srv);
    assert(srv.switch_windows && !srv.mirror.interval);
    srv.seat_focused = 1;
    srv.canvas = calloc((size_t)srv.width * srv.height, sizeof(*srv.canvas));
    assert(srv.canvas);
    struct surface_state *launcher = window(), *game = window(), *child = surface();
    subcompositor_get_subsurface(client, NULL, 0, child->resource, game->resource);

    pixels[0] = 0xffffffff;
    commit(launcher, buf);
    advance(VK_SUCCESS);
    expect_release(buf);
    assert(srv.focused_surface == launcher && srv.canvas[0] == 0xffffffff);
    assert(!next_window(&srv, launcher));

    // No second frame. The parent commits before the paced GPU readback.
    srv.mirror = (struct desktop_mirror){.fd = -1, .streaming = 1,
        .interval = 500000000, .next = UINT64_MAX};
    commit(child, buf);
    surface_commit(client, game->resource);
    assert(!busy && srv.focused_surface == launcher);
    srv.mirror.next = 0;
    retry_mirror(&srv);
    pixels[0] = 0xff334477;
    advance(VK_SUCCESS);
    expect_release(buf);
    assert(srv.focused_surface == game && srv.pointer_surface == game);
    assert(srv.canvas[0] == 0xff334477);

    // A background repaint stays available for the user's next switch.
    pixels[0] = 0xff887711;
    srv.mirror.next = 0;
    commit(launcher, buf);
    advance(VK_SUCCESS);
    expect_release(buf);
    assert(srv.focused_surface == game && srv.canvas[0] == 0xff334477);
    cycle_window();
    assert(srv.focused_surface == launcher && srv.canvas[0] == 0xff887711);
    cycle_window();
    assert(srv.focused_surface == game && srv.canvas[0] == 0xff334477);

    // The GPU completes before the parent commit this time.
    commit(child, NULL);
    assert(srv.focused_surface == game && srv.canvas[0] == 0xff334477);
    surface_commit(client, game->resource);
    assert(srv.focused_surface == launcher && !next_window(&srv, launcher));
    assert(srv.canvas[0] == 0xff887711);
    pixels[0] = 0xff337744;
    commit(child, buf);
    advance(VK_SUCCESS);
    expect_release(buf);
    assert(srv.focused_surface == launcher && !next_window(&srv, launcher));
    surface_commit(client, game->resource);
    assert(srv.focused_surface == game);
    assert(srv.canvas[0] == 0xff337744);
    wl_resource_destroy(game->xdg_toplevel);
    assert(srv.focused_surface == launcher && srv.pointer_surface == launcher);
    assert(srv.canvas[0] == 0xff887711);
    // A directly drawn toplevel needs no parent commit. Closing it
    // must also restore the last image from the background client.
    struct surface_state *other = window();
    commit(other, buf);
    advance(VK_SUCCESS);
    expect_release(buf);
    assert(srv.focused_surface == other && srv.canvas[0] == 0xff337744);
    commit(other, NULL);
    assert(srv.focused_surface == launcher && srv.canvas[0] == 0xff887711);
    puts("PASS VR launcher, paced child, background repaint, Alt+Tab and close");
}

static void check_output_retirement(void) {
    int pair[2];
    assert(!socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair));
    assert(dup2(pair[0], OUTPUT_SOCKET) == OUTPUT_SOCKET);
    close(pair[0]);
    struct venus_output out = {.enabled = 1, .submitted = 2, .waiting = 1};
    struct surface_state a = {0}, b = {0};
    out.shown = &out.images[1];
    out.images[0].owner = &a;
    out.images[1].owner = &b;
    assert(!output_ready(&out) && out.waiting && out.enabled);
    uint64_t retired = 1;
    assert(send(pair[1], &retired, sizeof(retired), 0) == sizeof(retired));
    assert(output_ready(&out) && !out.waiting);
    assert(output_next(&out, 0) == &out.images[0]);
    assert(output_next(&out, 1) == &out.images[2]);
    output_forget(&out, &a);
    assert(!out.images[0].owner && out.images[1].owner == &b);
    assert(output_next(&out, 1) == &out.images[0]);
    out.waiting = 1;
    retired = 2;
    assert(send(pair[1], &retired, sizeof(retired), 0) == sizeof(retired));
    assert(!output_ready(&out) && !out.enabled);
    close(pair[1]);
}

static struct surface_state *toplevel_surface(const char *title, const char *app_id) {
    struct surface_state *s = surface();
    s->xdg_surface = wl_resource_create(client, &xdg_surface_interface, 2, 0);
    assert(s->xdg_surface);
    wl_resource_set_implementation(s->xdg_surface, &xdg_surface_impl, s, xdg_surface_destroy_handler);
    s->xdg_toplevel = wl_resource_create(client, &xdg_toplevel_interface, 2, 0);
    assert(s->xdg_toplevel);
    wl_resource_set_implementation(s->xdg_toplevel, &toplevel_impl, s, xdg_toplevel_destroy_handler);
    toplevel_set_title(client, s->xdg_toplevel, title);
    toplevel_set_app_id(client, s->xdg_toplevel, app_id);
    return s;
}

static void drain_wire(void) {
    wl_client_flush(client);
    uint8_t sink[256];
    while (recv(wire, sink, sizeof(sink), MSG_DONTWAIT) > 0) {
    }
}

static void check_v2_late_key_release(struct surface_state *first, struct surface_state *second) {
    const uint64_t blur = 6ULL << 48;
    const uint64_t focus = blur | (1ULL << 24);
    const uint64_t key = (3ULL << 48) | ((uint64_t)KEY_A << 24);
    const uint64_t button = (2ULL << 48) | ((uint64_t)BTN_LEFT << 24);
    wm_v2_dispatch_event(&srv, focus, first->local_win_id, first->host_token, 1000, 0);
    wm_v2_dispatch_event(&srv, key | 1, first->local_win_id, first->host_token, 1000, 0);
    assert(srv.pressed_keys[KEY_A]);
    wm_v2_dispatch_event(&srv, blur, first->local_win_id, first->host_token, 1000, 0);
    assert(!srv.pressed_keys[KEY_A] && !srv.focused_surface);

    // A click changes focus before the host drains the old window's held keys.
    wm_v2_dispatch_event(&srv, focus, second->local_win_id, second->host_token, 1000, 0);
    wm_v2_dispatch_event(&srv, button | 1, second->local_win_id, second->host_token, 1000, 0);
    wm_v2_dispatch_event(&srv, key | 1, second->local_win_id, second->host_token, 1000, 0);
    wm_v2_dispatch_event(&srv, key, first->local_win_id, first->host_token, 1000, 0);
    assert(srv.focused_surface == second && srv.pointer_surface == second);
    assert(srv.pressed_keys[KEY_A] && srv.pressed_buttons == 1);
    wm_v2_dispatch_event(&srv, key, second->local_win_id, second->host_token, 1000, 0);
    assert(!srv.pressed_keys[KEY_A]);
    wm_v2_dispatch_event(&srv, blur, second->local_win_id, second->host_token, 1000, 0);
    assert(!srv.pressed_buttons && !srv.focused_surface);
    wm_v2_dispatch_event(&srv, key, first->local_win_id, first->host_token, 1000, 0);
    assert(!srv.focused_surface);
}

static void check_v2_button_release(struct surface_state *s, struct surface_state *other) {
    struct seat_resource pointer = {.res = wl_resource_create(client, &wl_pointer_interface, 1, 0)};
    assert(pointer.res);
    wl_list_insert(&srv.pointers, &pointer.link);
    const uint64_t focus = 6ULL << 48;
    const uint64_t button = (2ULL << 48) | ((uint64_t)BTN_LEFT << 24);
    wm_v2_dispatch_event(&srv, focus | (1ULL << 24), s->local_win_id, s->host_token, 1000, 0);
    drain_wire();

    // A normal drag ends on mouse-up. Opening a panel ends it earlier on blur.
    for (int blur = 0; blur <= 1; ++blur) {
        wm_v2_dispatch_event(&srv, button | 1, s->local_win_id, s->host_token, 1000, 0);
        if (blur)
            wm_v2_dispatch_event(&srv, focus, s->local_win_id, s->host_token, 1000, 0);
        else
            wm_v2_dispatch_event(&srv, button, s->local_win_id, s->host_token, 1000, 0);
        wl_client_flush(client);
        uint32_t msg[6];
        for (int pressed = 1; pressed >= 0; --pressed) {
            assert(recv(wire, msg, sizeof(msg), MSG_DONTWAIT) == sizeof(msg));
            assert(msg[0] == wl_resource_get_id(pointer.res) && (msg[1] & 0xffff) == WL_POINTER_BUTTON);
            assert(msg[4] == BTN_LEFT && msg[5] == (uint32_t)pressed);
        }
        assert(!srv.pressed_buttons);
        // Discard the toplevel configuration from blur before the delayed mouse-up.
        drain_wire();
    }
    wm_v2_dispatch_event(&srv, button, s->local_win_id, s->host_token, 1000, 0);
    wl_client_flush(client);
    uint32_t extra;
    assert(recv(wire, &extra, sizeof(extra), MSG_DONTWAIT) < 0 && errno == EAGAIN);

    // A delayed release must not end the next window's drag or move its pointer.
    wm_v2_dispatch_event(&srv, focus | (1ULL << 24), other->local_win_id, other->host_token, 1000, 0);
    wm_v2_dispatch_event(&srv, button | 1, other->local_win_id, other->host_token, 1000, 0);
    drain_wire();
    wm_v2_dispatch_event(&srv, button, s->local_win_id, s->host_token, 1000, 0);
    wl_client_flush(client);
    assert(srv.pointer_surface == other && srv.pressed_buttons == 1);
    assert(recv(wire, &extra, sizeof(extra), MSG_DONTWAIT) < 0 && errno == EAGAIN);
    wm_v2_dispatch_event(&srv, button, other->local_win_id, other->host_token, 1000, 0);
    assert(!srv.pressed_buttons);
    wm_v2_dispatch_event(&srv, focus, other->local_win_id, other->host_token, 1000, 0);
    drain_wire();
    wl_list_remove(&pointer.link);
    wl_resource_destroy(pointer.res);
}

// Read the messages of the keyboard. Return the number of keymaps and keep the last modifiers.
static int keyboard_messages(struct wl_resource *keyboard, uint32_t mods[4]) {
    int keymaps = 0;
    wl_client_flush(client);
    uint32_t head[2], body[64];
    while (recv(wire, head, sizeof(head), MSG_DONTWAIT) == sizeof(head)) {
        ssize_t size = (ssize_t)(head[1] >> 16) - (ssize_t)sizeof(head);
        assert(size >= 0 && size <= (ssize_t)sizeof(body) && recv(wire, body, (size_t)size, 0) == size);
        if (head[0] != wl_resource_get_id(keyboard))
            continue;
        keymaps += (head[1] & 0xffff) == WL_KEYBOARD_KEYMAP;
        if ((head[1] & 0xffff) == WL_KEYBOARD_MODIFIERS)
            memcpy(mods, body + 1, 4 * sizeof(*mods));
    }
    return keymaps;
}

static xkb_keysym_t typed(uint32_t key) {
    return xkb_state_key_get_one_sym(srv.xkb_state, key + 8);
}

// The words are the ones of the test guest_keyboard.rs.
static void check_keyboard_layouts(void) {
    enum { US = 612019, RU = US + (1 << 20), RU_CAPS = 5854899, FOUR = 3377843, FOUR_MORE = 215173 };
    const uint64_t kind = (uint64_t)CRANOS_EV_KEYBOARD << 48;
    struct wl_resource *seat = wl_resource_create(client, &wl_seat_interface, 5, 0);
    assert(seat);
    wl_resource_set_user_data(seat, &srv);
    srv.keymap_fd = -1;
    srv.xkb_ctx = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
    assert(srv.xkb_ctx && !load_keymap(&srv, "us") && typed(KEY_A) == XKB_KEY_a);
    seat_get_keyboard(client, seat, 0);
    struct seat_resource *link = wl_container_of(srv.keyboards.next, link, link);
    struct wl_resource *keyboard = link->res;
    uint32_t mods[4] = {0};

    // The guest offers its features at its start and after its memory comes back.
    int hypercall = srv.hypercall, wm_v2 = srv.wm_v2;
    srv.hypercall = srv.wm_v2 = 1;
    struct surface_state *s = toplevel_surface("Keys", "org.example.keys");
    assert(wm_v2_ensure_mapped(s));
    surface_flags = 0;
    offer_layouts(&srv, 0);
    assert(surface_flags == (SURFACE_META_LAYOUTS | SURFACE_META_RESTORES | SURFACE_META_PINGS));
    surface_flags = 0;
    on_instant_present(SIGHUP, &srv);
    assert(surface_flags & SURFACE_META_LAYOUTS && surface_flags & SURFACE_META_RESTORES);

    wm_v2_dispatch_event(&srv, 6ULL << 48 | 1ULL << 24, s->local_win_id, s->host_token, 1000, 0);
    assert(keyboard_messages(keyboard, mods) == 1 && !mods[3]);
    // No window has the number of this event.
    wm_v2_dispatch_event(&srv, kind | (uint64_t)RU << 24, 99, 1, 1000, 0);
    assert(typed(KEY_A) == XKB_KEY_Cyrillic_ef && typed(KEY_KP1) == XKB_KEY_KP_1);
    assert(keyboard_messages(keyboard, mods) == 1 && mods[3] == 1);
    dispatch_key_event(&srv, KEY_LEFTSHIFT, 1, 0);
    assert(typed(KEY_A) == XKB_KEY_Cyrillic_EF);
    dispatch_key_event(&srv, KEY_LEFTSHIFT, 0, 0);
    dispatch_input_event(&srv, kind | (uint64_t)RU_CAPS << 24);
    assert(typed(KEY_A) == XKB_KEY_Cyrillic_EF && typed(KEY_1) == XKB_KEY_1);
    // The same list needs no new keymap.
    dispatch_input_event(&srv, kind | (uint64_t)US << 24);
    assert(typed(KEY_A) == XKB_KEY_a);
    assert(keyboard_messages(keyboard, mods) == 0 && !mods[3] && !(mods[2] & 2));

    // A held Shift stays when the list changes. Then four layouts, the last one active.
    dispatch_key_event(&srv, KEY_LEFTSHIFT, 1, 0);
    dispatch_input_event(&srv, kind | (uint64_t)FOUR << 24 | FOUR_MORE);
    assert(!strcmp(srv.layouts, "us,gb,de,fr") && typed(KEY_1) == XKB_KEY_1 && typed(KEY_A) == XKB_KEY_Q);
    dispatch_key_event(&srv, KEY_LEFTSHIFT, 0, 0);
    assert(typed(KEY_A) == XKB_KEY_q && keyboard_messages(keyboard, mods) == 1 && mods[3] == 3);

    // An unknown layout or broken words change nothing.
    const uint32_t wrong[] = {26 << 5 | 26, 0, US | 3 << 20, 31 << 5 | 31};
    for (unsigned i = 0; i < 4; ++i)
        dispatch_input_event(&srv, kind | (uint64_t)wrong[i] << 24);
    assert(typed(KEY_A) == XKB_KEY_q && keyboard_messages(keyboard, mods) == 0);

    wm_v2_dispatch_event(&srv, 6ULL << 48, s->local_win_id, s->host_token, 1000, 0);
    drain_wire();
    wl_resource_destroy(keyboard);
    wl_resource_destroy(seat);
    assert(wl_list_empty(&srv.keyboards));
    srv.hypercall = hypercall;
    srv.wm_v2 = wm_v2;
}

// Read the pings on the wire. Return their number and the serial of the last one.
static int pings(struct wl_resource *base, uint32_t *serial) {
    int count = 0;
    wl_client_flush(client);
    uint32_t head[2], body[64];
    while (recv(wire, head, sizeof(head), MSG_DONTWAIT) == sizeof(head)) {
        ssize_t size = (ssize_t)(head[1] >> 16) - (ssize_t)sizeof(head);
        assert(size >= 0 && size <= (ssize_t)sizeof(body) && recv(wire, body, (size_t)size, 0) == size);
        if (head[0] != wl_resource_get_id(base) || (head[1] & 0xffff) != XDG_WM_BASE_PING)
            continue;
        ++count;
        *serial = body[0];
    }
    return count;
}

// The desktop asks if the programs still answer. One window stands for all of them.
static void check_answers(void) {
    const uint64_t ask = (uint64_t)CRANOS_EV_PING << 48;
    int hypercall = srv.hypercall, wm_v2 = srv.wm_v2;
    srv.hypercall = srv.wm_v2 = 1;
    uint32_t serial = 0, second = 0;

    // Nobody has to answer in a guest without a window, and for a program without xdg_wm_base.
    surface_flags = 0;
    wm_v2_dispatch_event(&srv, ask, 99, 1, 1000, 0);
    assert(surface_flags & SURFACE_META_ANSWERED);
    struct surface_state *one = toplevel_surface("One", "org.example.answers");
    struct surface_state *two = toplevel_surface("Two", "org.example.answers");
    assert(wm_v2_ensure_mapped(one) && wm_v2_ensure_mapped(two));
    surface_flags = 0;
    wm_v2_dispatch_event(&srv, ask, one->local_win_id, one->host_token, 1000, 0);
    assert(surface_flags & SURFACE_META_ANSWERED);

    struct wl_resource *base = wl_resource_create(client, &xdg_wm_base_interface, 2, 0);
    assert(base);
    wl_resource_set_implementation(base, &wm_base_impl, &srv, NULL);
    drain_wire();
    surface_flags = 0;
    wm_v2_dispatch_event(&srv, ask, one->local_win_id, one->host_token, 1000, 0);
    assert(pings(base, &serial) == 1);
    wm_base_pong(client, base, serial + 1);
    tell_answers(&srv);
    assert(!surface_flags);
    wm_base_pong(client, base, serial);
    assert(surface_flags & SURFACE_META_ANSWERED);

    // An answer to an older question does not count. A window that is gone needs no answer.
    surface_flags = 0;
    wm_v2_dispatch_event(&srv, ask, two->local_win_id, two->host_token, 1000, 0);
    assert(pings(base, &second) == 1 && second != serial);
    wm_base_pong(client, base, serial);
    assert(!surface_flags);
    struct surface_state *s;
    wl_list_for_each(s, &srv.surfaces, all_link) {
        if (s != one && s != two)
            s->ping = 0; // The windows of the other checks.
    }
    wl_resource_destroy(one->resource);
    tell_answers(&srv);
    assert(!surface_flags);
    wl_resource_destroy(two->resource);
    tell_answers(&srv);
    assert(surface_flags & SURFACE_META_ANSWERED);

    wl_resource_destroy(base);
    drain_wire();
    srv.hypercall = hypercall;
    srv.wm_v2 = wm_v2;
    puts("PASS the display server knows when all programs answer");
}

static void check_v2_modal_sibling_and_cancelled_close(void) {
    int prev_v2 = srv.wm_v2;
    int prev_hc = srv.hypercall;
    if (!srv.client_launches.next)
        wl_list_init(&srv.client_launches);
    srv.wm_v2 = 1;
    srv.hypercall = 1;
    recorded_meta_count = 0;

    struct wl_resource *wm_dialog =
        wl_resource_create(client, &cranos_xdg_wm_dialog_v1_interface_def, 1, 0);
    assert(wm_dialog);
    wl_resource_set_implementation(wm_dialog, &xdg_wm_dialog_v1_impl, &srv, NULL);

    struct surface_state *owner = toplevel_surface("Note 1", "org.example.editor");
    struct surface_state *sibling = toplevel_surface("Note 2", "org.example.editor");
    struct surface_state *modal = toplevel_surface("Save Changes?", "org.example.editor");

    assert(wm_v2_ensure_mapped(owner));
    assert(wm_v2_ensure_mapped(sibling));
    check_v2_late_key_release(owner, sibling);
    check_v2_button_release(owner, sibling);

    // Link modal to owner via xdg_toplevel.set_parent + xdg_dialog_v1.set_modal before map.
    toplevel_set_parent(client, modal->xdg_toplevel, owner->xdg_toplevel);
    xdg_wm_dialog_get_xdg_dialog(client, wm_dialog, 0, modal->xdg_toplevel);
    struct wl_resource *dlg_res = modal->xdg_dialog;
    assert(dlg_res != NULL);
    xdg_dialog_set_modal(client, dlg_res);
    // Initial configure must never detach xdg_dialog or clear is_modal.
    send_xdg_configure(modal);
    assert(modal->xdg_dialog == dlg_res);
    assert(wl_resource_get_user_data(dlg_res) == modal);
    assert(modal->is_modal == 1);
    assert(wm_v2_ensure_mapped(modal));

    assert(recorded_meta_count == 3);
    assert(recorded_metas[0].op == CRANOS_META_OP_MAP && recorded_metas[0].kind == CRANOS_WIN_KIND_NORMAL &&
           recorded_metas[0].modal_scope == CRANOS_MODAL_NONE);
    assert(recorded_metas[1].op == CRANOS_META_OP_MAP && recorded_metas[1].kind == CRANOS_WIN_KIND_NORMAL &&
           recorded_metas[1].modal_scope == CRANOS_MODAL_NONE);
    assert(recorded_metas[2].op == CRANOS_META_OP_MAP &&
           recorded_metas[2].kind == CRANOS_WIN_KIND_DIALOG &&
           recorded_metas[2].parent_local_id == owner->local_win_id &&
           recorded_metas[2].modal_scope == CRANOS_MODAL_PARENT_WINDOW);

    // Focus activation and resize configures must preserve xdg_dialog and is_modal.
    uint64_t focus_ev = (6ULL << 48) | (1ULL << 24);
    wm_v2_dispatch_event(&srv, focus_ev, modal->local_win_id, modal->host_token, 1000,
                         CRANOS_STATE_ACTIVATED);
    assert(modal->xdg_dialog == dlg_res);
    assert(wl_resource_get_user_data(dlg_res) == modal);
    assert(modal->is_modal == 1);
    uint64_t resize_ev = (5ULL << 48) | (480ULL << 24) | 320ULL;
    wm_v2_dispatch_event(&srv, resize_ev, modal->local_win_id, modal->host_token, 1000,
                         CRANOS_STATE_ACTIVATED);
    assert(modal->xdg_dialog == dlg_res);
    assert(wl_resource_get_user_data(dlg_res) == modal);
    assert(modal->is_modal == 1);

    // Dynamic unset_modal -> set_modal on the original xdg_dialog handle emits OP_UPDATE.
    xdg_dialog_unset_modal(client, dlg_res);
    xdg_dialog_set_modal(client, dlg_res);
    assert(recorded_meta_count == 5);
    assert(recorded_metas[3].op == CRANOS_META_OP_UPDATE &&
           recorded_metas[3].modal_scope == CRANOS_MODAL_NONE);
    assert(recorded_metas[4].op == CRANOS_META_OP_UPDATE &&
           recorded_metas[4].parent_local_id == owner->local_win_id &&
           recorded_metas[4].modal_scope == CRANOS_MODAL_PARENT_WINDOW);

    // Cancelled individual close on sibling sends xdg_toplevel.close to sibling ONLY and leaves it mapped.
    drain_wire();
    uint64_t close_ev = ((uint64_t)CRANOS_EV_CLOSE_REQUEST) << 48;
    wm_v2_dispatch_event(&srv, close_ev, sibling->local_win_id, sibling->host_token, 1000, 0);
    wl_client_flush(client);
    uint32_t msg[2] = {0, 0};
    ssize_t n = recv(wire, msg, sizeof(msg), MSG_DONTWAIT);
    assert(n == 8 && msg[0] == wl_resource_get_id(sibling->xdg_toplevel) &&
           (msg[1] & 0xffff) == XDG_TOPLEVEL_CLOSE);
    assert(sibling->v2_mapped && owner->v2_mapped && modal->v2_mapped);
    assert(recorded_meta_count == 5);

    // Session/program-wide close (CRANOS_CLOSE_SESSION) on child dialog MUST NOT send xdg_toplevel.close;
    // it surfaces/focuses the dialog instead so the user can answer the question.
    drain_wire();
    uint64_t session_close_ev = (((uint64_t)CRANOS_EV_CLOSE_REQUEST) << 48) |
                                (((uint64_t)CRANOS_CLOSE_SESSION) << 24);
    srv.focused_surface = sibling;
    wm_v2_dispatch_event(&srv, session_close_ev, modal->local_win_id, modal->host_token, 1000, 0);
    wl_client_flush(client);
    {
        uint32_t buf[64];
        ssize_t got = recv(wire, buf, sizeof(buf), MSG_DONTWAIT);
        for (ssize_t off = 0; got > 0 && off + 8 <= got;) {
            uint32_t obj = buf[off / 4];
            uint32_t op = buf[off / 4 + 1] & 0xffffU;
            uint32_t sz = (buf[off / 4 + 1] >> 16) & 0xffffU;
            assert(sz >= 8 && !(obj == wl_resource_get_id(modal->xdg_toplevel) && op == XDG_TOPLEVEL_CLOSE));
            off += sz;
        }
        assert(srv.focused_surface == modal && modal->is_activated == 1);
    }

    // Close request on owner while child modal dialog is mapped MUST NOT send xdg_toplevel.close
    // to owner (neither explicit nor session-wide); it focuses modal instead.
    for (int mode = 0; mode < 2; ++mode) {
        drain_wire();
        srv.focused_surface = owner;
        uint64_t ev = mode == 0 ? close_ev : session_close_ev;
        wm_v2_dispatch_event(&srv, ev, owner->local_win_id, owner->host_token, 1000, 0);
        wl_client_flush(client);
        uint32_t buf[64];
        ssize_t got = recv(wire, buf, sizeof(buf), MSG_DONTWAIT);
        for (ssize_t off = 0; got > 0 && off + 8 <= got;) {
            uint32_t obj = buf[off / 4];
            uint32_t op = buf[off / 4 + 1] & 0xffffU;
            uint32_t sz = (buf[off / 4 + 1] >> 16) & 0xffffU;
            assert(sz >= 8 && !(obj == wl_resource_get_id(owner->xdg_toplevel) && op == XDG_TOPLEVEL_CLOSE));
            off += sz;
        }
        assert(srv.focused_surface == modal && modal->is_activated == 1);
    }

    // Explicit user close (a == 0) directly on modal DOES send xdg_toplevel.close to modal.
    drain_wire();
    wm_v2_dispatch_event(&srv, close_ev, modal->local_win_id, modal->host_token, 1000, 0);
    wl_client_flush(client);
    memset(msg, 0, sizeof(msg));
    n = recv(wire, msg, sizeof(msg), MSG_DONTWAIT);
    assert(n == 8 && msg[0] == wl_resource_get_id(modal->xdg_toplevel) &&
           (msg[1] & 0xffff) == XDG_TOPLEVEL_CLOSE);

    // Session close on unblocked sibling DOES send xdg_toplevel.close to sibling.
    drain_wire();
    wm_v2_dispatch_event(&srv, session_close_ev, sibling->local_win_id, sibling->host_token, 1000, 0);
    wl_client_flush(client);
    memset(msg, 0, sizeof(msg));
    n = recv(wire, msg, sizeof(msg), MSG_DONTWAIT);
    assert(n == 8 && msg[0] == wl_resource_get_id(sibling->xdg_toplevel) &&
           (msg[1] & 0xffff) == XDG_TOPLEVEL_CLOSE);

    // Closing modal emits OP_UNMAP for modal ONLY; owner and sibling stay mapped.
    uint32_t modal_id = modal->local_win_id;
    uint64_t modal_tok = modal->host_token;
    wl_resource_destroy(modal->xdg_toplevel);
    assert(!modal->v2_mapped && owner->v2_mapped && sibling->v2_mapped);
    assert(recorded_meta_count == 6 &&
           recorded_metas[5].op == CRANOS_META_OP_UNMAP &&
           recorded_metas[5].local_win_id == modal_id &&
           recorded_metas[5].host_token == modal_tok);

    // Once modal is gone, session close on owner DOES send xdg_toplevel.close to owner.
    drain_wire();
    wm_v2_dispatch_event(&srv, session_close_ev, owner->local_win_id, owner->host_token, 1000, 0);
    wl_client_flush(client);
    memset(msg, 0, sizeof(msg));
    n = recv(wire, msg, sizeof(msg), MSG_DONTWAIT);
    assert(n == 8 && msg[0] == wl_resource_get_id(owner->xdg_toplevel) &&
           (msg[1] & 0xffff) == XDG_TOPLEVEL_CLOSE);

    // Closing sibling individually unmaps sibling ONLY; owner stays mapped.
    uint32_t sib_id = sibling->local_win_id;
    wl_resource_destroy(sibling->xdg_toplevel);
    assert(!sibling->v2_mapped && owner->v2_mapped);
    assert(recorded_meta_count == 7 &&
           recorded_metas[6].op == CRANOS_META_OP_UNMAP &&
           recorded_metas[6].local_win_id == sib_id);

    wl_resource_destroy(owner->xdg_toplevel);
    wl_resource_destroy(modal->resource);
    wl_resource_destroy(sibling->resource);
    wl_resource_destroy(owner->resource);
    wl_resource_destroy(wm_dialog);
    drain_wire();
    srv.wm_v2 = prev_v2;
    srv.hypercall = prev_hc;
}

/* Reads one configure event of `top` and returns its states as bits. The program always learns that it
 * draws no edge and no shadow. */
static uint32_t configured(struct wl_resource *top) {
    uint32_t msg[64], states = 0;
    wl_client_flush(client);
    assert(recv(wire, msg, sizeof(msg), MSG_DONTWAIT) >= 20);
    assert(msg[0] == wl_resource_get_id(top) && (msg[1] & 0xffff) == XDG_TOPLEVEL_CONFIGURE);
    for (uint32_t i = 0; i < msg[4] / 4; ++i)
        states |= 1U << msg[5 + i];
    const uint32_t sides = 1U << XDG_TOPLEVEL_STATE_TILED_LEFT | 1U << XDG_TOPLEVEL_STATE_TILED_RIGHT |
                           1U << XDG_TOPLEVEL_STATE_TILED_TOP | 1U << XDG_TOPLEVEL_STATE_TILED_BOTTOM;
    assert((states & sides) == sides);
    return states & ~sides;
}

/* Reads one event with one number. Returns the object of the event. */
static struct wl_resource *answered(uint32_t number) {
    uint32_t msg[4];
    wl_client_flush(client);
    assert(recv(wire, msg, sizeof(msg), MSG_DONTWAIT) == 12);
    assert(msg[1] == 12u << 16 && msg[2] == number);
    return wl_client_get_object(client, msg[0]);
}

/* The desktop draws the title bar of each program, also when the program asks for its own one. */
static void check_title_bars(void) {
    const uint32_t desktop = ZXDG_TOPLEVEL_DECORATION_V1_MODE_SERVER_SIDE;
    int prev_v2 = srv.wm_v2;
    srv.wm_v2 = 1;
    drain_wire();
    struct surface_state *s = toplevel_surface("Letter", "org.example.editor");
    xdg_deco_mgr_get_toplevel_decoration(client, NULL, 0, s->xdg_toplevel);
    struct wl_resource *bar = answered(desktop);
    xdg_deco_impl.set_mode(client, bar, ZXDG_TOPLEVEL_DECORATION_V1_MODE_CLIENT_SIDE);
    assert(answered(desktop) == bar);
    xdg_deco_impl.unset_mode(client, bar);
    assert(answered(desktop) == bar);
    wl_resource_destroy(bar);
    drain_wire();

    bind_kde_decoration_mgr(client, &srv, 1, 0);
    struct wl_resource *manager = answered(KDE_DECORATION_SERVER);
    kde_decoration_manager_impl.create(client, manager, 0, s->resource);
    bar = answered(KDE_DECORATION_SERVER);
    assert(bar != manager);
    kde_decoration_impl.request_mode(client, bar, 1);
    assert(answered(KDE_DECORATION_SERVER) == bar);
    wl_resource_destroy(bar);
    wl_resource_destroy(manager);
    drain_wire();
    wl_resource_destroy(s->xdg_toplevel);
    wl_resource_destroy(s->resource);
    drain_wire();
    srv.wm_v2 = prev_v2;
    puts("PASS the desktop draws the title bar of each program");
}

/* GTK 4 can close a window and open it again on the same surface. It then waits for a first size again. */
static void check_window_comes_back(void) {
    int prev_v2 = srv.wm_v2;
    srv.wm_v2 = 1;
    drain_wire();
    struct surface_state *s = toplevel_surface("Letter", "org.example.editor");
    surface_commit(client, s->resource);
    (void)configured(s->xdg_toplevel);
    s->target_w = 500;
    wl_resource_destroy(s->xdg_toplevel);
    surface_commit(client, s->resource);
    drain_wire();
    xdg_surface_get_toplevel(client, s->xdg_surface, 0);
    surface_commit(client, s->resource);
    (void)configured(s->xdg_toplevel);
    assert(!s->target_w);
    wl_resource_destroy(s->xdg_toplevel);
    wl_resource_destroy(s->resource);
    drain_wire();
    srv.wm_v2 = prev_v2;
    puts("PASS a window that comes back gets a first size");
}

static void check_v2_title_bar_buttons(void) {
    const uint32_t active = 1U << XDG_TOPLEVEL_STATE_ACTIVATED;
    const uint32_t maximized = 1U << XDG_TOPLEVEL_STATE_MAXIMIZED;
    const uint64_t focus = 6ULL << 48;
    const uint64_t resize = (5ULL << 48) | (960ULL << 24) | 640ULL;
    int prev_v2 = srv.wm_v2, prev_hc = srv.hypercall;
    srv.wm_v2 = srv.hypercall = 1;
    recorded_meta_count = 0;
    struct surface_state *s = toplevel_surface("Letter", "org.example.editor");
    struct wl_resource *top = s->xdg_toplevel;

    // A program can restore its maximized state before its first frame. The request waits for
    // the window. There is no window to hide yet.
    toplevel_impl.set_minimized(client, top);
    toplevel_impl.set_maximized(client, top);
    assert(!recorded_meta_count);
    assert(wm_v2_ensure_mapped(s));
    assert(recorded_meta_count == 2 && recorded_metas[0].op == CRANOS_META_OP_MAP);
    assert(recorded_metas[1].op == CRANOS_META_OP_SET_MAXIMIZED &&
           recorded_metas[1].configure_serial == 1 && recorded_metas[1].host_token == s->host_token);
    drain_wire();

    // An older desktop rejects the requests. The program gets an answer from it too.
    for (old_desktop = 1; old_desktop >= 0; --old_desktop) {
        recorded_meta_count = 0;
        toplevel_impl.set_maximized(client, top);
        assert(configured(top) == 0);
        toplevel_impl.set_minimized(client, top);
        assert(recorded_meta_count == 2 && s->v2_mapped);
        assert(recorded_metas[1].op == CRANOS_META_OP_MINIMIZE &&
               recorded_metas[1].local_win_id == s->local_win_id &&
               recorded_metas[1].host_token == s->host_token);
    }
    old_desktop = 0;

    // The desktop answers with a size. The states stay correct through the dock and back.
    wm_v2_dispatch_event(&srv, resize, s->local_win_id, s->host_token, 1000,
                         CRANOS_STATE_ACTIVATED | CRANOS_STATE_MAXIMIZED);
    assert(configured(top) == (active | maximized) && s->target_w == 960);
    wm_v2_dispatch_event(&srv, focus, s->local_win_id, s->host_token, 1000, 0);
    assert(configured(top) == maximized && !srv.focused_surface);
    wm_v2_dispatch_event(&srv, focus | (1ULL << 24), s->local_win_id, s->host_token, 1000, 0);
    assert(configured(top) == (active | maximized) && srv.focused_surface == s);

    recorded_meta_count = 0;
    toplevel_impl.unset_maximized(client, top);
    assert(recorded_meta_count == 1 && recorded_metas[0].op == CRANOS_META_OP_SET_MAXIMIZED &&
           recorded_metas[0].configure_serial == 0);
    drain_wire();
    wm_v2_dispatch_event(&srv, resize, s->local_win_id, s->host_token, 1000, CRANOS_STATE_ACTIVATED);
    assert(configured(top) == active && !s->wants_maximized);

    wl_resource_destroy(top);
    wl_resource_destroy(s->resource);
    drain_wire();
    srv.wm_v2 = prev_v2;
    srv.hypercall = prev_hc;
}

static void check_v2_fullscreen(void) {
    int prev_v2 = srv.wm_v2;
    int prev_hc = srv.hypercall;
    srv.wm_v2 = 1;
    srv.hypercall = 1;
    recorded_meta_count = 0;
    next_test_host_token = 0x5500;
    drain_wire();

    uint32_t active = 1u << XDG_TOPLEVEL_STATE_ACTIVATED;
    uint32_t fullscreen = 1u << XDG_TOPLEVEL_STATE_FULLSCREEN;
    uint64_t resize_fs = (5ULL << 48) | (1920ULL << 24) | 1080ULL;
    uint64_t resize_win = (5ULL << 48) | (640ULL << 24) | 400ULL;
    uint64_t focus = 6ULL << 48;

    struct surface_state *s = toplevel_surface("Player", "org.example.video");
    struct wl_resource *top = s->xdg_toplevel;

    // A program can ask for full screen before its first frame; the meta op fires on map.
    toplevel_impl.set_fullscreen(client, top, NULL);
    assert(!recorded_meta_count && s->wants_fullscreen);
    assert(wm_v2_ensure_mapped(s));
    assert(recorded_meta_count == 2 && recorded_metas[0].op == CRANOS_META_OP_MAP);
    assert(recorded_metas[1].op == CRANOS_META_OP_SET_FULLSCREEN &&
           recorded_metas[1].configure_serial == 1 &&
           recorded_metas[1].host_token == s->host_token);
    drain_wire();

    // Desktop accepts full screen with full display dimensions and STATE_FULLSCREEN.
    wm_v2_dispatch_event(&srv, resize_fs, s->local_win_id, s->host_token, 1000,
                         CRANOS_STATE_ACTIVATED | CRANOS_STATE_FULLSCREEN);
    assert(configured(top) == (active | fullscreen) &&
           s->target_w == 1920 && s->target_h == 1080 &&
           s->is_fullscreen && s->wants_fullscreen);
    wm_v2_dispatch_event(&srv, focus, s->local_win_id, s->host_token, 1000, 0);
    assert(configured(top) == fullscreen && !srv.focused_surface);
    wm_v2_dispatch_event(&srv, focus | (1ULL << 24), s->local_win_id, s->host_token, 1000, 0);
    assert(configured(top) == (active | fullscreen) && srv.focused_surface == s);

    // Program exits full screen via unset_fullscreen -> CRANOS_META_OP_SET_FULLSCREEN(0).
    recorded_meta_count = 0;
    toplevel_impl.unset_fullscreen(client, top);
    assert(recorded_meta_count == 1 &&
           recorded_metas[0].op == CRANOS_META_OP_SET_FULLSCREEN &&
           recorded_metas[0].configure_serial == 0 &&
           recorded_metas[0].host_token == s->host_token);
    drain_wire();
    wm_v2_dispatch_event(&srv, resize_win, s->local_win_id, s->host_token, 1000,
                         CRANOS_STATE_ACTIVATED);
    assert(configured(top) == active && s->target_w == 640 && s->target_h == 400 &&
           !s->is_fullscreen && !s->wants_fullscreen);

    // Re-enter full screen, then verify desktop-initiated exit (Escape) clears guest state too.
    recorded_meta_count = 0;
    toplevel_impl.set_fullscreen(client, top, NULL);
    assert(recorded_meta_count == 1 &&
           recorded_metas[0].op == CRANOS_META_OP_SET_FULLSCREEN &&
           recorded_metas[0].configure_serial == 1);
    drain_wire();
    wm_v2_dispatch_event(&srv, resize_fs, s->local_win_id, s->host_token, 1000,
                         CRANOS_STATE_ACTIVATED | CRANOS_STATE_FULLSCREEN);
    assert(configured(top) == (active | fullscreen) && s->is_fullscreen);
    wm_v2_dispatch_event(&srv, resize_win, s->local_win_id, s->host_token, 1000,
                         CRANOS_STATE_ACTIVATED);
    assert(configured(top) == active && !s->is_fullscreen && !s->wants_fullscreen);

    wl_resource_destroy(top);
    wl_resource_destroy(s->resource);
    drain_wire();
    srv.wm_v2 = prev_v2;
    srv.hypercall = prev_hc;
}

static struct wl_resource *sized_buffer(int width, int height) {
    struct wl_resource *buf = buffer(1);
    struct dmabuf_buffer *db = wl_resource_get_user_data(buf);
    db->width = width;
    db->height = height;
    return buf;
}

/* Sends a size request of at least 64x64 and returns the serial of its configure. */
static uint32_t ask_size(struct surface_state *s, uint32_t number, uint32_t w, uint32_t h) {
    const uint64_t resize = (5ULL << 48) | ((uint64_t)w << 24) | h;
    wm_v2_dispatch_event(&srv, resize, s->local_win_id, s->host_token, 1000,
                         CRANOS_STATE_ACTIVATED | (uint64_t)number << CRANOS_REQUEST_SHIFT);
    assert(s->target_w == (int32_t)w && s->target_h == (int32_t)h && s->is_activated);
    return srv.serial;
}

/* Shows the picture of one more commit and returns the size request that it answers. */
static uint32_t next_answer(struct surface_state *s, struct wl_resource *buf) {
    unsigned before = shown_count;
    commit(s, buf);
    advance(VK_SUCCESS);
    assert(!busy && shown_count == before + 1);
    return shown[before].request;
}

static void check_v2_size_answers(void) {
    int prev_v2 = srv.wm_v2, prev_hc = srv.hypercall;
    uint64_t prev_interval = srv.mirror.interval;
    srv.wm_v2 = srv.hypercall = 1;
    srv.mirror.interval = 0;
    shown_count = 0;
    struct surface_state *s = toplevel_surface("Photo", "org.example.viewer");
    struct wl_resource *start = sized_buffer(64, 64), *wide = sized_buffer(128, 64);
    struct wl_resource *tall = sized_buffer(64, 128);
    assert(!next_answer(s, start) && s->v2_mapped);

    // An older desktop sends no number and rejects a picture with one.
    recorded_meta_count = 0;
    uint32_t serial = ask_size(s, 0, 960, 640);
    xdg_surface_ack(client, s->xdg_surface, serial);
    assert(recorded_meta_count == 1 && recorded_metas[0].op == CRANOS_META_OP_ACK_CONFIGURE &&
           recorded_metas[0].configure_serial == serial);
    assert(!next_answer(s, start));

    // Two older pictures still wait for the GPU when the program acknowledges the newest of two
    // requests. They must not pass as the answer.
    shown_count = 0;
    commit(s, wide);
    commit(s, tall);
    recorded_meta_count = 0;
    uint32_t older = ask_size(s, 7, 960, 640);
    uint32_t newest = ask_size(s, 8, 64, 64);
    // The first number tells the desktop at once that the pictures have numbers.
    assert(recorded_meta_count == 1 && recorded_metas[0].op == CRANOS_META_OP_ACK_CONFIGURE &&
           recorded_metas[0].configure_serial == 7ULL << CRANOS_REQUEST_SHIFT);
    xdg_surface_ack(client, s->xdg_surface, older);
    advance(VK_SUCCESS);
    assert(busy && shown_count == 1 && shown[0].geom_w == 128 && !shown[0].request);
    xdg_surface_ack(client, s->xdg_surface, newest);
    commit(s, start);
    advance(VK_SUCCESS);
    assert(busy && shown_count == 2 && shown[1].geom_h == 128 && !shown[1].request);
    advance(VK_SUCCESS);
    assert(!busy && shown_count == 3 && shown[2].geom_h == 64 && shown[2].request == 8);

    // The GPU drops the picture that answers the next request. The old picture on the screen
    // does not answer it. The next picture does.
    serial = ask_size(s, 9, 128, 64);
    xdg_surface_ack(client, s->xdg_surface, serial);
    struct wl_resource *lost = sized_buffer(128, 64);
    ((struct dmabuf_buffer *)wl_resource_get_user_data(lost))->imported = 0;
    commit(s, lost);
    assert(!busy && !s->queued);
    wm_v2_present_window(s);
    assert(shown_count == 4 && shown[3].request == 8);
    assert(next_answer(s, wide) == 9);

    // The program acknowledges a change of the focus too. It answers the last request again.
    const uint64_t focus = 6ULL << 48;
    wm_v2_dispatch_event(&srv, focus, s->local_win_id, s->host_token, 1000, 0);
    xdg_surface_ack(client, s->xdg_surface, srv.serial);
    assert(next_answer(s, wide) == 9);

    // The program acknowledges first and draws later. The old picture is no answer.
    serial = ask_size(s, 10, 64, 64);
    xdg_surface_ack(client, s->xdg_surface, serial);
    shown_count = 0;
    surface_commit(client, s->resource);
    assert(!shown_count);
    assert(next_answer(s, start) == 10);

    // The picture on the screen already has the requested size, and the program draws no other.
    // The serial of the guest wraps around between this request and its acknowledgement.
    srv.serial = UINT32_MAX - 1;
    ask_size(s, 11, 64, 64);
    wm_v2_dispatch_event(&srv, focus | (1ULL << 24), s->local_win_id, s->host_token, 1000, 0);
    assert(srv.serial < 64);
    xdg_surface_ack(client, s->xdg_surface, srv.serial);
    shown_count = 0;
    surface_commit(client, s->resource);
    surface_commit(client, s->resource);
    assert(shown_count == 1 && shown[0].request == 11);

    // A restored guest gets a new table of windows. An old number would answer a new request.
    strict_table = 1;
    present_cached_canvas(&srv);
    strict_table = table_len = 0;
    assert(shown_count >= 2 && !shown[shown_count - 1].request);
    // The second signal of a restore finds the window in the table.
    uint32_t known = s->local_win_id;
    present_cached_canvas(&srv);
    assert(s->local_win_id == known);
    assert(!next_answer(s, wide));
    serial = ask_size(s, 10, 128, 64);
    xdg_surface_ack(client, s->xdg_surface, serial);
    assert(next_answer(s, wide) == 10);

    wl_resource_destroy(s->xdg_toplevel);
    wl_resource_destroy(s->resource);
    drain_wire();
    srv.wm_v2 = prev_v2;
    srv.hypercall = prev_hc;
    srv.mirror.interval = prev_interval;
    puts("PASS a picture names the size request that its commit answers");
}

static void expect_table(struct surface_state **all, unsigned count) {
    assert(table_len == count);
    for (unsigned i = 0; i < count; ++i) {
        unsigned found = 0;
        for (unsigned j = 0; j < table_len; ++j)
            found += table[j].id == all[i]->local_win_id && table[j].token == all[i]->host_token;
        assert(found == 1 && all[i]->v2_mapped);
    }
}

/* The desktop gives a program from saved memory a new table. The program must come back with each of
 * its windows once, although the guest gets two signals. */
static void check_restored_windows(struct wl_resource *picture) {
    int prev_v2 = srv.wm_v2, prev_hc = srv.hypercall;
    uint64_t prev_interval = srv.mirror.interval;
    struct wl_list others;
    wl_list_init(&others);
    wl_list_insert_list(&others, &srv.surfaces);
    wl_list_init(&srv.surfaces);
    srv.mirror.interval = 0;
    srv.wm_v2 = srv.hypercall = strict_table = 1;

    // The dialog is older than its window, and the pop-up is newer than its window.
    struct surface_state *dialog = toplevel_surface("Save?", "org.example.editor");
    struct surface_state *first = toplevel_surface("Note 1", "org.example.editor");
    struct surface_state *second = toplevel_surface("Note 2", "org.example.editor");
    struct surface_state *menu = surface(), *all[] = {first, second, dialog, menu};
    toplevel_set_parent(client, dialog->xdg_toplevel, first->xdg_toplevel);
    menu->xdg_popup = (void *)1;
    menu->popup_parent = second;
    menu->popup_w = menu->popup_h = 2;
    for (unsigned i = 0; i < 4; ++i) {
        commit(all[i], picture);
        advance(VK_SUCCESS);
        wm_v2_present_window(all[i]);
    }
    expect_table(all, 4);
    uint32_t id = first->local_win_id;
    // The signals must not look for a real GPU on the computer of the test.
    struct vk_state gpu = srv.vk;
    srv.vk.enabled = 0;
    if (!srv.dmabufs.next)
        wl_list_init(&srv.dmabufs);

    // A checkpoint does not end the program. The desktop keeps the table.
    on_instant_present(SIGHUP, &srv);
    on_venus_reattach(SIGUSR2, &srv);
    expect_table(all, 4);
    assert(first->local_win_id == id);

    for (int restore = 0; restore < 2; ++restore) {
        on_venus_detach(SIGUSR1, &srv);
        table_len = 0;
        on_instant_present(SIGHUP, &srv);
        expect_table(all, 4);
        assert(first->local_win_id != id);
        id = first->local_win_id;
        // Without a GPU the second signal does not come.
        if (restore)
            on_venus_reattach(SIGUSR2, &srv);
        expect_table(all, 4);
        assert(first->local_win_id == id);
    }
    // The second signal alone brings the windows back too.
    table_len = 0;
    on_venus_reattach(SIGUSR2, &srv);
    expect_table(all, 4);

    // Two windows that name each other as the parent must not stop the display server.
    toplevel_set_parent(client, first->xdg_toplevel, dialog->xdg_toplevel);
    table_len = 0;
    on_instant_present(SIGHUP, &srv);
    toplevel_set_parent(client, first->xdg_toplevel, NULL);
    srv.vk = gpu;

    menu->xdg_popup = NULL;
    wm_v2_unmap_surface(menu);
    wl_resource_destroy(menu->resource);
    for (unsigned i = 3; i-- > 0;) {
        wl_resource_destroy(all[i]->xdg_toplevel);
        wl_resource_destroy(all[i]->resource);
    }
    drain_wire();
    strict_table = table_len = 0;
    wl_list_insert_list(&srv.surfaces, &others);
    srv.wm_v2 = prev_v2;
    srv.hypercall = prev_hc;
    srv.mirror.interval = prev_interval;
    puts("PASS a program from saved memory comes back with each window once");
}

static void request(int to, const uint32_t *words, size_t count, int fd) {
    struct iovec text = {(void *)words, count * sizeof *words};
    union { struct cmsghdr head; char room[CMSG_SPACE(sizeof fd)]; } extra = {0};
    struct msghdr message = {.msg_iov = &text, .msg_iovlen = 1};
    if (fd >= 0) {
        message.msg_control = &extra;
        message.msg_controllen = sizeof extra;
        extra.head = (struct cmsghdr){
            .cmsg_len = CMSG_LEN(sizeof fd), .cmsg_level = SOL_SOCKET, .cmsg_type = SCM_RIGHTS};
        memcpy(CMSG_DATA(&extra.head), &fd, sizeof fd);
    }
    assert(sendmsg(to, &message, 0) == (ssize_t)text.iov_len);
}

/* A program on a large screen sends a picture through shared memory. The desktop takes 3840 x 2160. A
 * program with whole scales can send more. */
static void check_large_picture(void) {
    enum { W = MAX_BUFFER_W, H = MAX_BUFFER_H, DISPLAY = 1, REGISTRY, SHM, POOL, FITS, TOO_WIDE };
    const uint32_t bytes = W * H * 4, color = 0x00336699, format = WL_SHM_FORMAT_XRGB8888;
    struct wl_display *display = wl_display_create();
    assert(display && !wl_display_init_shm(display));
    int pair[2], memory = memfd_create("picture", MFD_CLOEXEC);
    assert(memory >= 0 && !ftruncate(memory, bytes));
    assert(pwrite(memory, &color, sizeof color, bytes - sizeof color) == sizeof color);
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, pair));
    struct wl_client *program = wl_client_create(display, pair[0]);
    struct wl_event_loop *events = wl_display_get_event_loop(display);
    assert(program);

    // The only global of this display is `wl_shm`. Its number is the first word of the answer.
    request(pair[1], (uint32_t[]){DISPLAY, 12u << 16 | 1, REGISTRY}, 3, -1);
    assert(!wl_event_loop_dispatch(events, 100));
    wl_client_flush(program);
    uint32_t global[16];
    assert(recv(pair[1], global, sizeof global, 0) > 12 && global[0] == REGISTRY);
    uint32_t bind[8] = {REGISTRY, 32u << 16, global[2], 7, 0, 0, 1, SHM};
    memcpy(&bind[4], "wl_shm", 7);
    request(pair[1], bind, 8, -1);
    request(pair[1], (uint32_t[]){SHM, 16u << 16, POOL, bytes}, 4, memory);
    request(pair[1], (uint32_t[]){POOL, 32u << 16, FITS, 0, W, H, W * 4, format}, 8, -1);
    request(pair[1], (uint32_t[]){POOL, 32u << 16, TOO_WIDE, 0, W + 1, 1, W * 4 + 4, format}, 8, -1);
    // The kernel hands out the bytes behind a file descriptor in a later read.
    for (int i = 0; i < 10 && !wl_client_get_object(program, TOO_WIDE); ++i)
        assert(!wl_event_loop_dispatch(events, 100));

    struct surface_state s = {.server = &srv};
    struct wl_resource *fits = wl_client_get_object(program, FITS);
    struct wl_resource *too_wide = wl_client_get_object(program, TOO_WIDE);
    assert(fits && too_wide);
    assert(!ingest_shm_buffer(&s, wl_shm_buffer_get(fits)));
    assert(s.buf_w == W && s.buf_h == H && s.pixels[(size_t)W * H - 1] == (0xff000000U | color));
    assert(ingest_shm_buffer(&s, wl_shm_buffer_get(too_wide)) && s.buf_w == W);
    free(s.pixels);
    wl_client_destroy(program);
    wl_display_destroy(display);
    close(pair[1]);
    close(memory);
    puts("PASS a window of a large screen gets its whole picture");
}

/* The first number of the last event `code` for `to`. Reads all events. */
static uint32_t last_event(struct wl_resource *to, uint32_t code) {
    uint32_t words[256], found = UINT32_MAX;
    wl_client_flush(client);
    ssize_t bytes = recv(wire, words, sizeof words, MSG_DONTWAIT);
    assert(bytes < (ssize_t)sizeof words);
    for (ssize_t at = 0; at * 4 + 8 <= bytes; at += words[at + 1] >> 18) {
        if (words[at] == wl_resource_get_id(to) && (words[at + 1] & 0xffff) == code)
            found = words[at + 2];
    }
    return found;
}

static void move_to_scale(struct surface_state *s, uint64_t scale) {
    desktop_scale = scale;
    wm_v2_dispatch_event(&srv, (uint64_t)CRANOS_EV_PLACE << 48 | (uint64_t)CRANOS_PLACE_ZERO << 24 |
                         CRANOS_PLACE_ZERO, s->local_win_id, s->host_token, 1000, 1200ULL << 16 | 1600);
}

static CranosPresentV2 next_picture(struct surface_state *s, struct wl_resource *buf) {
    (void)next_answer(s, buf);
    CranosPresentV2 p = shown[--shown_count];
    assert(p.logical_buffer_w == 32 && p.logical_buffer_h == 32 && p.geom_w == 32 && p.geom_h == 32);
    assert(p.stride_bytes == p.raster_w * 4);
    return p;
}

/* A desktop with a scale of 1.75 shows a window of 32 x 32 points with 56 x 56 pixels. */
static void check_scale(void) {
    int prev_v2 = srv.wm_v2, prev_hc = srv.hypercall;
    uint64_t prev_interval = srv.mirror.interval;
    srv.wm_v2 = srv.hypercall = 1;
    srv.mirror.interval = 0;
    shown_count = 0;
    // The left half of a picture of 64 pixels is black.
    static uint32_t old_pixels[64 * 64];
    memcpy(old_pixels, pixels, sizeof old_pixels);
    for (int i = 0; i < 64 * 64; ++i)
        pixels[i] = i % 64 < 32 ? 0 : 0x00ffffff;

    struct wl_resource *manager = wl_resource_create(client, &wp_fractional_scale_manager_v1_interface, 1, 0);
    struct wl_resource *viewporter = wl_resource_create(client, &wp_viewporter_interface, 1, 0);
    struct surface_state *s = toplevel_surface("Sharp", "org.example.sharp");
    struct surface_state *whole = toplevel_surface("Whole", "org.example.whole");
    struct surface_state *plain = toplevel_surface("Plain", "org.example.plain");
    struct wl_resource *small = sized_buffer(32, 32), *dense = sized_buffer(56, 56);
    struct wl_resource *twice = sized_buffer(64, 64);

    // An older desktop answers with the time.
    desktop_scale = 1790000000;
    drain_wire();
    fractional_get(client, manager, 0, s->resource);
    assert(s->fractional && srv.scale == SCALE_ONE && last_event(s->fractional, 0) == SCALE_ONE);
    bind_output(client, &srv, 3, 0);
    struct seat_resource *out = wl_container_of(srv.outputs.next, out, link);
    assert(last_event(out->res, WL_OUTPUT_SCALE) == 1);
    CranosPresentV2 p = next_picture(s, small);
    assert(p.raster_w == 32 && p.pixels_gva == (uintptr_t)s->pixels);
    assert(last_event(s->resource, WL_SURFACE_ENTER) == wl_resource_get_id(out->res));

    // The window moves to a desktop with 1.75. The program learns it and draws again.
    move_to_scale(s, 210);
    assert(srv.scale == 210 && last_event(s->fractional, 0) == 210);
    move_to_scale(s, 210);
    assert(last_event(s->fractional, 0) == UINT32_MAX);
    bind_output(client, &srv, 3, 0);
    out = wl_container_of(srv.outputs.next, out, link);
    assert(last_event(out->res, WL_OUTPUT_SCALE) == 2);
    viewporter_get_viewport(client, viewporter, 0, s->resource);
    viewport_set_destination(client, s->viewport, 32, 32);
    p = next_picture(s, dense);
    assert(p.raster_w == 56 && p.raster_h == 56 && p.pixels_gva == (uintptr_t)s->pixels);

    // A program with whole numbers draws 64 pixels. The desktop gets 56 with the same parts.
    surface_set_buffer_scale(client, whole->resource, 2);
    p = next_picture(whole, twice);
    assert(p.raster_w == 56 && p.raster_h == 56 && p.pixels_gva == (uintptr_t)whole->win_pixels);
    for (int y = 0; y < 56; ++y)
        assert(whole->win_pixels[y * 56 + 27] == 0xff000000U && whole->win_pixels[y * 56 + 28] == 0xffffffffU);

    // A program that knows no scale keeps its picture. The desktop enlarges it.
    p = next_picture(plain, small);
    assert(p.raster_w == 32 && p.pixels_gva == (uintptr_t)plain->pixels);

    // Back on the first desktop, an old picture gets the size of this desktop until the program draws.
    move_to_scale(s, SCALE_ONE);
    assert(last_event(s->fractional, 0) == SCALE_ONE);
    p = next_picture(s, dense);
    assert(p.raster_w == 32 && p.pixels_gva == (uintptr_t)s->win_pixels);

    memcpy(pixels, old_pixels, sizeof old_pixels);
    srv.work_w = srv.work_h = 0;
    struct surface_state *all[] = {s, whole, plain};
    for (int i = 0; i < 3; ++i) {
        wl_resource_destroy(all[i]->xdg_toplevel);
        wl_resource_destroy(all[i]->resource);
    }
    drain_wire();
    shown_count = 0;
    srv.wm_v2 = prev_v2;
    srv.hypercall = prev_hc;
    srv.mirror.interval = prev_interval;
    puts("PASS a program learns the scale of the desktop and its picture has the pixels of the screen");
}

int main(void) {
    srv.scale = SCALE_ONE;
    wl_list_init(&srv.outputs);
    check_output_retirement();
    check_large_picture();
    check_readback();
    check_direct();
    check_probe();
    srv.display = wl_display_create();
    assert(srv.display);
    srv.timing.fd = -1;
    srv.width = srv.height = 640;
    wl_list_init(&srv.ready);
    wl_list_init(&srv.surfaces);
    wl_list_init(&srv.keyboards);
    wl_list_init(&srv.pointers);
    srv.vk = (struct vk_state){.enabled = 1, .staging.buf = (VkBuffer)1,
        .staging.size = sizeof(pixels), .staging.ptr = pixels, .staging.coherent = 1};
    loop = wl_display_get_event_loop(srv.display);
    int sockets[2];
    assert(!socketpair(AF_UNIX, SOCK_STREAM, 0, sockets));
    client = wl_client_create(srv.display, sockets[0]);
    assert(client);
    wire = sockets[1];
    check_popup();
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

    check_mirror(b, second, third);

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

    check_vr_windows(second);
    check_v2_modal_sibling_and_cancelled_close();
    check_title_bars();
    check_v2_title_bar_buttons();
    check_window_comes_back();
    check_v2_fullscreen();
    check_v2_size_answers();
    check_scale();
    check_restored_windows(second);
    check_keyboard_layouts();
    check_answers();
    wl_event_source_remove(srv.fence_timer);
    srv.shutting_down = 1;
    wl_client_destroy(client);
    free(srv.canvas);
    close(wire);
    wl_display_destroy(srv.display);
    puts("PASS asynchronous producer and GPU fences, release order, cancellation and retry");
}
