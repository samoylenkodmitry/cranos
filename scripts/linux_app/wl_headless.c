// Minimal unprivileged headless Wayland server for Xwayland + glamor + DRI3.
// Advertises wl_compositor, wl_shm, wl_output, wl_seat, xdg_wm_base, and
// zwp_linux_dmabuf_v1 (v4) backed by a DRM render node (/dev/dri/renderD128).
// Runs inside the isolated Linux guest only.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <wayland-server-core.h>
#include <wayland-server-protocol.h>

#include "linux-dmabuf-v1-server-protocol.h"
#include "xdg-shell-server-protocol.h"

#define DRM_FORMAT_XRGB8888 0x34325258U
#define DRM_FORMAT_ARGB8888 0x34325241U
#define DRM_FORMAT_XBGR8888 0x34324258U
#define DRM_FORMAT_ABGR8888 0x34324241U
#define DRM_FORMAT_MOD_LINEAR 0ULL
#define DRM_FORMAT_MOD_INVALID 0x00ffffffffffffffULL

struct dmabuf_format_entry {
    uint32_t format;
    uint32_t pad;
    uint64_t modifier;
};

struct server_state {
    struct wl_display *display;
    int32_t width;
    int32_t height;
    dev_t drm_rdev;
    int format_table_fd;
    uint32_t format_table_size;
    uint16_t format_count;
    uint32_t serial;
};

struct surface_state {
    struct server_state *server;
    struct wl_resource *pending_buffer;
    struct wl_listener pending_destroy;
    struct wl_resource *frame_cbs[16];
    struct wl_listener frame_destroy[16];
    int frame_cb_count;
    struct wl_resource *xdg_surface;
    struct wl_resource *xdg_toplevel;
    int configured;
};

static struct wl_display *g_display = NULL;

static void on_signal(int sig) {
    (void)sig;
    if (g_display)
        wl_display_terminate(g_display);
}

static uint32_t now_msec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint32_t)((uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL);
}

static void destroy_resource_cb(struct wl_client *client, struct wl_resource *res) {
    (void)client;
    wl_resource_destroy(res);
}

/* ---- wl_buffer (dmabuf-backed sink) ---- */

static const struct wl_buffer_interface dmabuf_buffer_impl = {
    .destroy = destroy_resource_cb,
};

/* ---- wl_surface / wl_compositor ---- */

static void on_pending_buffer_destroy(struct wl_listener *listener, void *data) {
    (void)data;
    struct surface_state *s = wl_container_of(listener, s, pending_destroy);
    s->pending_buffer = NULL;
}

static void clear_pending_buffer(struct surface_state *s) {
    if (s->pending_buffer) {
        wl_list_remove(&s->pending_destroy.link);
        s->pending_buffer = NULL;
    }
}

static void on_frame_cb_destroy(struct wl_listener *listener, void *data) {
    (void)data;
    struct wl_resource *res = data;
    for (int i = 0; i < 16; ++i) {
        struct surface_state *s = wl_resource_get_user_data(res);
        if (s && s->frame_cbs[i] == res) {
            s->frame_cbs[i] = NULL;
            wl_list_remove(&listener->link);
            return;
        }
    }
}

static void surface_destroy_handler(struct wl_resource *res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s)
        return;
    if (s->xdg_toplevel) {
        wl_resource_set_user_data(s->xdg_toplevel, NULL);
        s->xdg_toplevel = NULL;
    }
    if (s->xdg_surface) {
        wl_resource_set_user_data(s->xdg_surface, NULL);
        s->xdg_surface = NULL;
    }
    clear_pending_buffer(s);
    for (int i = 0; i < 16; ++i) {
        if (s->frame_cbs[i]) {
            wl_list_remove(&s->frame_destroy[i].link);
            wl_resource_set_user_data(s->frame_cbs[i], NULL);
            s->frame_cbs[i] = NULL;
        }
    }
    free(s);
}

static void surface_attach(struct wl_client *client, struct wl_resource *res,
                           struct wl_resource *buffer, int32_t x, int32_t y) {
    (void)client;
    (void)x;
    (void)y;
    struct surface_state *s = wl_resource_get_user_data(res);
    clear_pending_buffer(s);
    if (buffer) {
        s->pending_buffer = buffer;
        s->pending_destroy.notify = on_pending_buffer_destroy;
        wl_resource_add_destroy_listener(buffer, &s->pending_destroy);
    }
}

static void surface_damage(struct wl_client *client, struct wl_resource *res,
                           int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)client; (void)res; (void)x; (void)y; (void)w; (void)h;
}

static void surface_frame(struct wl_client *client, struct wl_resource *res, uint32_t cb_id) {
    struct surface_state *s = wl_resource_get_user_data(res);
    struct wl_resource *cb = wl_resource_create(client, &wl_callback_interface, 1, cb_id);
    if (!cb) {
        wl_client_post_no_memory(client);
        return;
    }
    for (int i = 0; i < 16; ++i) {
        if (!s->frame_cbs[i]) {
            s->frame_cbs[i] = cb;
            wl_resource_set_user_data(cb, s);
            s->frame_destroy[i].notify = on_frame_cb_destroy;
            wl_resource_add_destroy_listener(cb, &s->frame_destroy[i]);
            return;
        }
    }
    wl_callback_send_done(cb, now_msec());
    wl_resource_destroy(cb);
}

static void surface_set_opaque_region(struct wl_client *c, struct wl_resource *r,
                                      struct wl_resource *reg) {
    (void)c; (void)r; (void)reg;
}
static void surface_set_input_region(struct wl_client *c, struct wl_resource *r,
                                     struct wl_resource *reg) {
    (void)c; (void)r; (void)reg;
}

static void send_xdg_configure(struct surface_state *s) {
    if (!s->xdg_surface || !s->xdg_toplevel)
        return;
    struct wl_array states;
    wl_array_init(&states);
    uint32_t *st = wl_array_add(&states, sizeof(*st));
    if (st)
        *st = XDG_TOPLEVEL_STATE_ACTIVATED;
    xdg_toplevel_send_configure(s->xdg_toplevel, s->server->width, s->server->height, &states);
    wl_array_release(&states);
    xdg_surface_send_configure(s->xdg_surface, ++s->server->serial);
    s->configured = 1;
}

static void surface_commit(struct wl_client *client, struct wl_resource *res) {
    (void)client;
    struct surface_state *s = wl_resource_get_user_data(res);
    if (s->xdg_toplevel && !s->configured)
        send_xdg_configure(s);
    if (s->pending_buffer) {
        struct wl_resource *buf = s->pending_buffer;
        clear_pending_buffer(s);
        wl_buffer_send_release(buf);
    }
    uint32_t t = now_msec();
    for (int i = 0; i < 16; ++i) {
        if (s->frame_cbs[i]) {
            struct wl_resource *cb = s->frame_cbs[i];
            s->frame_cbs[i] = NULL;
            wl_list_remove(&s->frame_destroy[i].link);
            wl_resource_set_user_data(cb, NULL);
            wl_callback_send_done(cb, t);
            wl_resource_destroy(cb);
        }
    }
}

static void surface_set_buffer_transform(struct wl_client *c, struct wl_resource *r, int32_t t) {
    (void)c; (void)r; (void)t;
}
static void surface_set_buffer_scale(struct wl_client *c, struct wl_resource *r, int32_t sc) {
    (void)c; (void)r; (void)sc;
}
static void surface_damage_buffer(struct wl_client *c, struct wl_resource *r,
                                  int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c; (void)r; (void)x; (void)y; (void)w; (void)h;
}
static void surface_offset(struct wl_client *c, struct wl_resource *r, int32_t x, int32_t y) {
    (void)c; (void)r; (void)x; (void)y;
}

static const struct wl_surface_interface surface_impl = {
    .destroy = destroy_resource_cb,
    .attach = surface_attach,
    .damage = surface_damage,
    .frame = surface_frame,
    .set_opaque_region = surface_set_opaque_region,
    .set_input_region = surface_set_input_region,
    .commit = surface_commit,
    .set_buffer_transform = surface_set_buffer_transform,
    .set_buffer_scale = surface_set_buffer_scale,
    .damage_buffer = surface_damage_buffer,
    .offset = surface_offset,
};

static void region_noop(struct wl_client *c, struct wl_resource *r,
                        int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c; (void)r; (void)x; (void)y; (void)w; (void)h;
}

static const struct wl_region_interface region_impl = {
    .destroy = destroy_resource_cb,
    .add = region_noop,
    .subtract = region_noop,
};

static void compositor_create_surface(struct wl_client *client, struct wl_resource *res,
                                      uint32_t id) {
    struct server_state *srv = wl_resource_get_user_data(res);
    struct surface_state *s = calloc(1, sizeof(*s));
    if (!s) {
        wl_client_post_no_memory(client);
        return;
    }
    s->server = srv;
    struct wl_resource *sr = wl_resource_create(client, &wl_surface_interface,
                                                wl_resource_get_version(res), id);
    if (!sr) {
        free(s);
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(sr, &surface_impl, s, surface_destroy_handler);
}

static void compositor_create_region(struct wl_client *client, struct wl_resource *res,
                                     uint32_t id) {
    struct wl_resource *rr = wl_resource_create(client, &wl_region_interface,
                                                wl_resource_get_version(res), id);
    if (!rr) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(rr, &region_impl, NULL, NULL);
}

static const struct wl_compositor_interface compositor_impl = {
    .create_surface = compositor_create_surface,
    .create_region = compositor_create_region,
};

static void bind_compositor(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 4 ? version : 4;
    struct wl_resource *res = wl_resource_create(client, &wl_compositor_interface, (int)v, id);
    if (res)
        wl_resource_set_implementation(res, &compositor_impl, data, NULL);
}

/* ---- wl_output ---- */

static const struct wl_output_interface output_impl = {
    .release = destroy_resource_cb,
};

static void bind_output(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    struct server_state *srv = data;
    uint32_t v = version < 3 ? version : 3;
    struct wl_resource *res = wl_resource_create(client, &wl_output_interface, (int)v, id);
    if (!res)
        return;
    wl_resource_set_implementation(res, &output_impl, srv, NULL);
    wl_output_send_geometry(res, 0, 0, 300, 190, WL_OUTPUT_SUBPIXEL_UNKNOWN,
                            "CranOS", "Venus", WL_OUTPUT_TRANSFORM_NORMAL);
    wl_output_send_mode(res, WL_OUTPUT_MODE_CURRENT | WL_OUTPUT_MODE_PREFERRED,
                        srv->width, srv->height, 60000);
    if (v >= 2) {
        wl_output_send_scale(res, 1);
        wl_output_send_done(res);
    }
}

/* ---- wl_seat ---- */

static void pointer_set_cursor(struct wl_client *c, struct wl_resource *r, uint32_t s,
                               struct wl_resource *surf, int32_t hx, int32_t hy) {
    (void)c; (void)r; (void)s; (void)surf; (void)hx; (void)hy;
}

static const struct wl_pointer_interface pointer_impl = {
    .set_cursor = pointer_set_cursor,
    .release = destroy_resource_cb,
};

static const struct wl_keyboard_interface keyboard_impl = {
    .release = destroy_resource_cb,
};

static void seat_get_pointer(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct wl_resource *pr = wl_resource_create(client, &wl_pointer_interface,
                                                wl_resource_get_version(res), id);
    if (pr)
        wl_resource_set_implementation(pr, &pointer_impl, NULL, NULL);
}

static void seat_get_keyboard(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct wl_resource *kr = wl_resource_create(client, &wl_keyboard_interface,
                                                wl_resource_get_version(res), id);
    if (kr)
        wl_resource_set_implementation(kr, &keyboard_impl, NULL, NULL);
}

static void seat_get_touch(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct wl_resource *tr = wl_resource_create(client, &wl_touch_interface,
                                                wl_resource_get_version(res), id);
    if (tr)
        wl_resource_set_implementation(tr, NULL, NULL, NULL);
}

static const struct wl_seat_interface seat_impl = {
    .get_pointer = seat_get_pointer,
    .get_keyboard = seat_get_keyboard,
    .get_touch = seat_get_touch,
    .release = destroy_resource_cb,
};

static void bind_seat(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 5 ? version : 5;
    struct wl_resource *res = wl_resource_create(client, &wl_seat_interface, (int)v, id);
    if (!res)
        return;
    wl_resource_set_implementation(res, &seat_impl, data, NULL);
    wl_seat_send_capabilities(res, WL_SEAT_CAPABILITY_POINTER | WL_SEAT_CAPABILITY_KEYBOARD);
    if (v >= 2)
        wl_seat_send_name(res, "seat0");
}

/* ---- xdg_wm_base ---- */

static void toplevel_set_parent(struct wl_client *c, struct wl_resource *r, struct wl_resource *p) {
    (void)c; (void)r; (void)p;
}
static void toplevel_set_str(struct wl_client *c, struct wl_resource *r, const char *s) {
    (void)c; (void)r; (void)s;
}
static void toplevel_show_menu(struct wl_client *c, struct wl_resource *r, struct wl_resource *s,
                               uint32_t ser, int32_t x, int32_t y) {
    (void)c; (void)r; (void)s; (void)ser; (void)x; (void)y;
}
static void toplevel_move(struct wl_client *c, struct wl_resource *r, struct wl_resource *s,
                          uint32_t ser) {
    (void)c; (void)r; (void)s; (void)ser;
}
static void toplevel_resize(struct wl_client *c, struct wl_resource *r, struct wl_resource *s,
                            uint32_t ser, uint32_t e) {
    (void)c; (void)r; (void)s; (void)ser; (void)e;
}
static void toplevel_set_size(struct wl_client *c, struct wl_resource *r, int32_t w, int32_t h) {
    (void)c; (void)r; (void)w; (void)h;
}
static void toplevel_noop(struct wl_client *c, struct wl_resource *r) {
    (void)c; (void)r;
}
static void toplevel_set_fs(struct wl_client *c, struct wl_resource *r, struct wl_resource *o) {
    (void)c; (void)r; (void)o;
}

static const struct xdg_toplevel_interface toplevel_impl = {
    .destroy = destroy_resource_cb,
    .set_parent = toplevel_set_parent,
    .set_title = toplevel_set_str,
    .set_app_id = toplevel_set_str,
    .show_window_menu = toplevel_show_menu,
    .move = toplevel_move,
    .resize = toplevel_resize,
    .set_max_size = toplevel_set_size,
    .set_min_size = toplevel_set_size,
    .set_maximized = toplevel_noop,
    .unset_maximized = toplevel_noop,
    .set_fullscreen = toplevel_set_fs,
    .unset_fullscreen = toplevel_noop,
    .set_minimized = toplevel_noop,
};

static void xdg_toplevel_destroy_handler(struct wl_resource *res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (s && s->xdg_toplevel == res)
        s->xdg_toplevel = NULL;
}

static void xdg_surface_get_toplevel(struct wl_client *client, struct wl_resource *res,
                                     uint32_t id) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_DEFUNCT_SURFACES,
                               "xdg_surface outlived its wl_surface");
        return;
    }
    if (s->xdg_toplevel) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_ROLE,
                               "xdg_surface already has an xdg_toplevel role");
        return;
    }
    struct wl_resource *tr = wl_resource_create(client, &xdg_toplevel_interface,
                                                wl_resource_get_version(res), id);
    if (!tr) {
        wl_client_post_no_memory(client);
        return;
    }
    s->xdg_toplevel = tr;
    wl_resource_set_implementation(tr, &toplevel_impl, s, xdg_toplevel_destroy_handler);
}

static void xdg_surface_get_popup(struct wl_client *c, struct wl_resource *r, uint32_t id,
                                  struct wl_resource *p, struct wl_resource *pos) {
    (void)c; (void)r; (void)id; (void)p; (void)pos;
}
static void xdg_surface_set_geom(struct wl_client *c, struct wl_resource *r,
                                 int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c; (void)r; (void)x; (void)y; (void)w; (void)h;
}
static void xdg_surface_ack(struct wl_client *c, struct wl_resource *r, uint32_t ser) {
    (void)c; (void)r; (void)ser;
}

static const struct xdg_surface_interface xdg_surface_impl = {
    .destroy = destroy_resource_cb,
    .get_toplevel = xdg_surface_get_toplevel,
    .get_popup = xdg_surface_get_popup,
    .set_window_geometry = xdg_surface_set_geom,
    .ack_configure = xdg_surface_ack,
};

static void xdg_surface_destroy_handler(struct wl_resource *res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (s && s->xdg_surface == res)
        s->xdg_surface = NULL;
}

static void wm_base_create_positioner(struct wl_client *c, struct wl_resource *r, uint32_t id) {
    struct wl_resource *pr = wl_resource_create(c, &xdg_positioner_interface,
                                                wl_resource_get_version(r), id);
    if (pr)
        wl_resource_set_implementation(pr, NULL, NULL, NULL);
}

static void wm_base_get_xdg_surface(struct wl_client *client, struct wl_resource *res,
                                    uint32_t id, struct wl_resource *surf_res) {
    struct surface_state *s = wl_resource_get_user_data(surf_res);
    if (!s) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_DEFUNCT_SURFACES,
                               "wl_surface is defunct");
        return;
    }
    if (s->xdg_surface) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_ROLE,
                               "wl_surface already has an xdg_surface role");
        return;
    }
    struct wl_resource *xr = wl_resource_create(client, &xdg_surface_interface,
                                                wl_resource_get_version(res), id);
    if (!xr) {
        wl_client_post_no_memory(client);
        return;
    }
    s->xdg_surface = xr;
    wl_resource_set_implementation(xr, &xdg_surface_impl, s, xdg_surface_destroy_handler);
}

static void wm_base_pong(struct wl_client *c, struct wl_resource *r, uint32_t ser) {
    (void)c; (void)r; (void)ser;
}

static const struct xdg_wm_base_interface wm_base_impl = {
    .destroy = destroy_resource_cb,
    .create_positioner = wm_base_create_positioner,
    .get_xdg_surface = wm_base_get_xdg_surface,
    .pong = wm_base_pong,
};

static void bind_wm_base(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 2 ? version : 2;
    struct wl_resource *res = wl_resource_create(client, &xdg_wm_base_interface, (int)v, id);
    if (res)
        wl_resource_set_implementation(res, &wm_base_impl, data, NULL);
}

/* ---- zwp_linux_dmabuf_v1 ---- */

static void params_add(struct wl_client *c, struct wl_resource *r, int32_t fd, uint32_t plane,
                       uint32_t off, uint32_t stride, uint32_t mod_hi, uint32_t mod_lo) {
    (void)c; (void)r; (void)plane; (void)off; (void)stride; (void)mod_hi; (void)mod_lo;
    if (fd >= 0)
        close(fd);
}

static void params_create(struct wl_client *client, struct wl_resource *res,
                          int32_t w, int32_t h, uint32_t fmt, uint32_t flags) {
    (void)w; (void)h; (void)fmt; (void)flags;
    struct wl_resource *buf = wl_resource_create(client, &wl_buffer_interface, 1, 0);
    if (!buf) {
        zwp_linux_buffer_params_v1_send_failed(res);
        return;
    }
    wl_resource_set_implementation(buf, &dmabuf_buffer_impl, NULL, NULL);
    zwp_linux_buffer_params_v1_send_created(res, buf);
}

static void params_create_immed(struct wl_client *client, struct wl_resource *res,
                                uint32_t buf_id, int32_t w, int32_t h,
                                uint32_t fmt, uint32_t flags) {
    (void)res; (void)w; (void)h; (void)fmt; (void)flags;
    struct wl_resource *buf = wl_resource_create(client, &wl_buffer_interface, 1, buf_id);
    if (!buf) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(buf, &dmabuf_buffer_impl, NULL, NULL);
}

static const struct zwp_linux_buffer_params_v1_interface params_impl = {
    .destroy = destroy_resource_cb,
    .add = params_add,
    .create = params_create,
    .create_immed = params_create_immed,
};

static const struct zwp_linux_dmabuf_feedback_v1_interface feedback_impl = {
    .destroy = destroy_resource_cb,
};

static void send_dmabuf_feedback(struct server_state *srv, struct wl_resource *fb) {
    struct wl_array dev_arr;
    wl_array_init(&dev_arr);
    dev_t *dp = wl_array_add(&dev_arr, sizeof(dev_t));
    if (dp)
        *dp = srv->drm_rdev;
    zwp_linux_dmabuf_feedback_v1_send_main_device(fb, &dev_arr);
    zwp_linux_dmabuf_feedback_v1_send_format_table(fb, srv->format_table_fd, srv->format_table_size);
    zwp_linux_dmabuf_feedback_v1_send_tranche_target_device(fb, &dev_arr);
    zwp_linux_dmabuf_feedback_v1_send_tranche_flags(fb, 0);

    struct wl_array idx_arr;
    wl_array_init(&idx_arr);
    uint16_t *idx = wl_array_add(&idx_arr, (size_t)srv->format_count * sizeof(uint16_t));
    if (idx) {
        for (uint16_t i = 0; i < srv->format_count; ++i)
            idx[i] = i;
    }
    zwp_linux_dmabuf_feedback_v1_send_tranche_formats(fb, &idx_arr);
    zwp_linux_dmabuf_feedback_v1_send_tranche_done(fb);
    zwp_linux_dmabuf_feedback_v1_send_done(fb);

    wl_array_release(&idx_arr);
    wl_array_release(&dev_arr);
}

static void dmabuf_create_params(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct wl_resource *pr = wl_resource_create(client, &zwp_linux_buffer_params_v1_interface,
                                                wl_resource_get_version(res), id);
    if (pr)
        wl_resource_set_implementation(pr, &params_impl, NULL, NULL);
}

static void dmabuf_get_default_feedback(struct wl_client *client, struct wl_resource *res,
                                        uint32_t id) {
    struct server_state *srv = wl_resource_get_user_data(res);
    struct wl_resource *fb = wl_resource_create(client, &zwp_linux_dmabuf_feedback_v1_interface,
                                                wl_resource_get_version(res), id);
    if (!fb) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(fb, &feedback_impl, NULL, NULL);
    send_dmabuf_feedback(srv, fb);
}

static void dmabuf_get_surface_feedback(struct wl_client *client, struct wl_resource *res,
                                        uint32_t id, struct wl_resource *surface) {
    (void)surface;
    dmabuf_get_default_feedback(client, res, id);
}

static const struct zwp_linux_dmabuf_v1_interface dmabuf_impl = {
    .destroy = destroy_resource_cb,
    .create_params = dmabuf_create_params,
    .get_default_feedback = dmabuf_get_default_feedback,
    .get_surface_feedback = dmabuf_get_surface_feedback,
};

static const uint32_t k_formats[] = {
    DRM_FORMAT_XRGB8888,
    DRM_FORMAT_ARGB8888,
    DRM_FORMAT_XBGR8888,
    DRM_FORMAT_ABGR8888,
};

static const uint64_t k_modifiers[] = {
    DRM_FORMAT_MOD_LINEAR,
    DRM_FORMAT_MOD_INVALID,
};

static void bind_dmabuf(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 4 ? version : 4;
    struct wl_resource *res = wl_resource_create(client, &zwp_linux_dmabuf_v1_interface,
                                                 (int)v, id);
    if (!res)
        return;
    wl_resource_set_implementation(res, &dmabuf_impl, data, NULL);
    if (v < 4) {
        for (size_t i = 0; i < sizeof(k_formats) / sizeof(k_formats[0]); ++i) {
            zwp_linux_dmabuf_v1_send_format(res, k_formats[i]);
            if (v >= 3) {
                for (size_t j = 0; j < sizeof(k_modifiers) / sizeof(k_modifiers[0]); ++j) {
                    zwp_linux_dmabuf_v1_send_modifier(res, k_formats[i],
                                                      (uint32_t)(k_modifiers[j] >> 32),
                                                      (uint32_t)(k_modifiers[j] & 0xffffffffU));
                }
            }
        }
    }
}

static int init_format_table(struct server_state *srv) {
    size_t nf = sizeof(k_formats) / sizeof(k_formats[0]);
    size_t nm = sizeof(k_modifiers) / sizeof(k_modifiers[0]);
    size_t count = nf * nm;
    size_t bytes = count * sizeof(struct dmabuf_format_entry);
    int fd = memfd_create("cranos-dmabuf-fmt", MFD_CLOEXEC);
    if (fd < 0)
        return -1;
    struct dmabuf_format_entry entries[16];
    size_t k = 0;
    for (size_t i = 0; i < nf; ++i) {
        for (size_t j = 0; j < nm; ++j) {
            entries[k].format = k_formats[i];
            entries[k].pad = 0;
            entries[k].modifier = k_modifiers[j];
            ++k;
        }
    }
    if (write(fd, entries, bytes) != (ssize_t)bytes) {
        close(fd);
        return -1;
    }
    srv->format_table_fd = fd;
    srv->format_table_size = (uint32_t)bytes;
    srv->format_count = (uint16_t)count;
    return 0;
}

int main(int argc, char **argv) {
    struct server_state srv;
    memset(&srv, 0, sizeof(srv));
    srv.width = 1120;
    srv.height = 700;
    srv.format_table_fd = -1;
    const char *drm_path = "/dev/dri/renderD128";
    const char *sock_name = "wayland-0";

    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--width"))
            srv.width = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--height"))
            srv.height = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--drm"))
            drm_path = argv[i + 1];
        else if (!strcmp(argv[i], "--socket"))
            sock_name = argv[i + 1];
    }

    struct stat st;
    if (stat(drm_path, &st) != 0) {
        fprintf(stderr, "wl_headless: stat(%s) failed: %s\n", drm_path, strerror(errno));
        return 1;
    }
    srv.drm_rdev = st.st_rdev;
    if (init_format_table(&srv) != 0) {
        perror("wl_headless: memfd_create");
        return 1;
    }

    srv.display = wl_display_create();
    if (!srv.display)
        return 1;
    g_display = srv.display;
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    signal(SIGPIPE, SIG_IGN);

    if (wl_display_init_shm(srv.display) != 0)
        return 1;
    wl_display_add_shm_format(srv.display, WL_SHM_FORMAT_XRGB8888);
    wl_display_add_shm_format(srv.display, WL_SHM_FORMAT_ARGB8888);

    wl_global_create(srv.display, &wl_compositor_interface, 4, &srv, bind_compositor);
    wl_global_create(srv.display, &wl_output_interface, 3, &srv, bind_output);
    wl_global_create(srv.display, &wl_seat_interface, 5, &srv, bind_seat);
    wl_global_create(srv.display, &xdg_wm_base_interface, 2, &srv, bind_wm_base);
    wl_global_create(srv.display, &zwp_linux_dmabuf_v1_interface, 4, &srv, bind_dmabuf);

    if (wl_display_add_socket(srv.display, sock_name) != 0) {
        perror("wl_headless: wl_display_add_socket");
        return 1;
    }

    wl_display_run(srv.display);
    wl_display_destroy(srv.display);
    if (srv.format_table_fd >= 0)
        close(srv.format_table_fd);
    return 0;
}
