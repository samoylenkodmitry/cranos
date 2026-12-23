/* Open three guest windows with the same title.
 *
 * Each window counts the keys, the button presses and the button releases that it
 * receives. It shows the counts in its title. The host test can thus prove which window
 * took an input and how often. A close request or the key Q ends one window. The program
 * ends with its last window. */
#define _GNU_SOURCE
#include <linux/input-event-codes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <wayland-client.h>

#include "xdg-decoration-unstable-v1-client-protocol.h"
#include "xdg-shell-client-protocol.h"

enum { TWINS = 3, WIDTH = 480, HEIGHT = 300 };

struct twin {
    struct wl_surface *surface;
    struct xdg_surface *xdg;
    struct xdg_toplevel *toplevel;
    struct zxdg_toplevel_decoration_v1 *decoration;
    uint32_t color;
    int keys, presses, releases, drawn;
};

static struct wl_compositor *compositor;
static struct wl_shm *shm;
static struct wl_seat *seat;
static struct xdg_wm_base *shell;
static struct zxdg_decoration_manager_v1 *decorations;
static struct twin twins[TWINS] = {
    {.color = 0xff2f6fdeu}, {.color = 0xff2e9e6bu}, {.color = 0xffb0662eu}};
static struct twin *keyboard_twin, *pointer_twin;

static struct twin *twin_of(struct wl_surface *surface) {
    for (int i = 0; i < TWINS; i++)
        if (surface && twins[i].surface == surface)
            return &twins[i];
    return NULL;
}

static void show_counts(struct twin *t) {
    char title[96];
    snprintf(title, sizeof title, "Twin keys %d presses %d releases %d", t->keys, t->presses,
             t->releases);
    xdg_toplevel_set_title(t->toplevel, title);
    wl_surface_commit(t->surface);
}

static void draw(struct twin *t) {
    size_t size = (size_t)WIDTH * HEIGHT * 4;
    int fd = memfd_create("twin", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, (off_t)size) != 0)
        exit(3);
    uint32_t *pixels = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (pixels == MAP_FAILED)
        exit(4);
    for (int i = 0; i < WIDTH * HEIGHT; i++)
        pixels[i] = t->color;
    munmap(pixels, size);
    struct wl_shm_pool *pool = wl_shm_create_pool(shm, fd, (int32_t)size);
    struct wl_buffer *buffer = wl_shm_pool_create_buffer(
        pool, 0, WIDTH, HEIGHT, WIDTH * 4, WL_SHM_FORMAT_XRGB8888);
    wl_shm_pool_destroy(pool);
    close(fd);
    wl_surface_attach(t->surface, buffer, 0, 0);
    wl_surface_damage(t->surface, 0, 0, WIDTH, HEIGHT);
    wl_surface_commit(t->surface);
}

static void xdg_configure(void *data, struct xdg_surface *xdg, uint32_t serial) {
    struct twin *t = data;
    xdg_surface_ack_configure(xdg, serial);
    if (!t->drawn) {
        t->drawn = 1;
        draw(t);
    }
}
static const struct xdg_surface_listener xdg_listener = {.configure = xdg_configure};

static void top_configure(void *data, struct xdg_toplevel *top, int32_t w, int32_t h,
                          struct wl_array *states) {
    (void)data, (void)top, (void)w, (void)h, (void)states;
}
static void top_close(void *data, struct xdg_toplevel *top) {
    struct twin *t = data;
    (void)top;
    if (keyboard_twin == t)
        keyboard_twin = NULL;
    if (pointer_twin == t)
        pointer_twin = NULL;
    zxdg_toplevel_decoration_v1_destroy(t->decoration);
    xdg_toplevel_destroy(t->toplevel);
    xdg_surface_destroy(t->xdg);
    wl_surface_destroy(t->surface);
    memset(t, 0, sizeof *t);
}
static const struct xdg_toplevel_listener top_listener = {
    .configure = top_configure, .close = top_close};

static void ping(void *data, struct xdg_wm_base *base, uint32_t serial) {
    (void)data;
    xdg_wm_base_pong(base, serial);
}
static const struct xdg_wm_base_listener shell_listener = {.ping = ping};

static void keymap(void *d, struct wl_keyboard *k, uint32_t format, int32_t fd, uint32_t size) {
    (void)d, (void)k, (void)format, (void)size;
    close(fd);
}
static void key_enter(void *d, struct wl_keyboard *k, uint32_t serial, struct wl_surface *surface,
                      struct wl_array *keys) {
    (void)d, (void)k, (void)serial, (void)keys;
    keyboard_twin = twin_of(surface);
}
static void key_leave(void *d, struct wl_keyboard *k, uint32_t serial, struct wl_surface *surface) {
    (void)d, (void)k, (void)serial, (void)surface;
    keyboard_twin = NULL;
}
static void key(void *d, struct wl_keyboard *k, uint32_t serial, uint32_t time, uint32_t code,
                uint32_t state) {
    (void)d, (void)k, (void)serial, (void)time;
    if (!keyboard_twin || state != WL_KEYBOARD_KEY_STATE_PRESSED)
        return;
    if (code == KEY_Q) {
        top_close(keyboard_twin, keyboard_twin->toplevel);
        return;
    }
    keyboard_twin->keys++;
    show_counts(keyboard_twin);
}
static void modifiers(void *d, struct wl_keyboard *k, uint32_t serial, uint32_t depressed,
                      uint32_t latched, uint32_t locked, uint32_t group) {
    (void)d, (void)k, (void)serial, (void)depressed, (void)latched, (void)locked, (void)group;
}
static void repeat(void *d, struct wl_keyboard *k, int32_t rate, int32_t delay) {
    (void)d, (void)k, (void)rate, (void)delay;
}
static const struct wl_keyboard_listener keyboard_listener = {
    .keymap = keymap, .enter = key_enter, .leave = key_leave,
    .key = key, .modifiers = modifiers, .repeat_info = repeat};

static void pointer_enter(void *d, struct wl_pointer *p, uint32_t serial,
                          struct wl_surface *surface, wl_fixed_t x, wl_fixed_t y) {
    (void)d, (void)p, (void)serial, (void)x, (void)y;
    pointer_twin = twin_of(surface);
}
static void pointer_leave(void *d, struct wl_pointer *p, uint32_t serial,
                          struct wl_surface *surface) {
    (void)d, (void)p, (void)serial, (void)surface;
    pointer_twin = NULL;
}
static void motion(void *d, struct wl_pointer *p, uint32_t time, wl_fixed_t x, wl_fixed_t y) {
    (void)d, (void)p, (void)time, (void)x, (void)y;
}
static void button(void *d, struct wl_pointer *p, uint32_t serial, uint32_t time, uint32_t code,
                   uint32_t state) {
    (void)d, (void)p, (void)serial, (void)time, (void)code;
    if (!pointer_twin)
        return;
    if (state == WL_POINTER_BUTTON_STATE_PRESSED)
        pointer_twin->presses++;
    else
        pointer_twin->releases++;
    show_counts(pointer_twin);
}
static void axis(void *d, struct wl_pointer *p, uint32_t time, uint32_t which, wl_fixed_t value) {
    (void)d, (void)p, (void)time, (void)which, (void)value;
}
static void pointer_frame(void *d, struct wl_pointer *p) { (void)d, (void)p; }
static void axis_source(void *d, struct wl_pointer *p, uint32_t source) {
    (void)d, (void)p, (void)source;
}
static void axis_stop(void *d, struct wl_pointer *p, uint32_t time, uint32_t which) {
    (void)d, (void)p, (void)time, (void)which;
}
static void axis_discrete(void *d, struct wl_pointer *p, uint32_t which, int32_t steps) {
    (void)d, (void)p, (void)which, (void)steps;
}
static const struct wl_pointer_listener pointer_listener = {
    .enter = pointer_enter, .leave = pointer_leave, .motion = motion, .button = button,
    .axis = axis, .frame = pointer_frame, .axis_source = axis_source, .axis_stop = axis_stop,
    .axis_discrete = axis_discrete};

static void global(void *d, struct wl_registry *r, uint32_t name, const char *kind, uint32_t v) {
    (void)d;
    if (!strcmp(kind, wl_compositor_interface.name))
        compositor = wl_registry_bind(r, name, &wl_compositor_interface, v < 4 ? v : 4);
    else if (!strcmp(kind, wl_shm_interface.name))
        shm = wl_registry_bind(r, name, &wl_shm_interface, 1);
    else if (!strcmp(kind, wl_seat_interface.name))
        seat = wl_registry_bind(r, name, &wl_seat_interface, v < 5 ? v : 5);
    else if (!strcmp(kind, xdg_wm_base_interface.name))
        shell = wl_registry_bind(r, name, &xdg_wm_base_interface, 1);
    else if (!strcmp(kind, zxdg_decoration_manager_v1_interface.name))
        decorations = wl_registry_bind(r, name, &zxdg_decoration_manager_v1_interface, 1);
}
static void gone(void *d, struct wl_registry *r, uint32_t name) { (void)d, (void)r, (void)name; }
static const struct wl_registry_listener registry_listener = {.global = global,
                                                              .global_remove = gone};

int main(void) {
    struct wl_display *display = wl_display_connect(NULL);
    if (!display)
        return 1;
    wl_registry_add_listener(wl_display_get_registry(display), &registry_listener, NULL);
    wl_display_roundtrip(display);
    if (!compositor || !shm || !seat || !shell || !decorations)
        return 2;
    xdg_wm_base_add_listener(shell, &shell_listener, NULL);
    wl_keyboard_add_listener(wl_seat_get_keyboard(seat), &keyboard_listener, NULL);
    wl_pointer_add_listener(wl_seat_get_pointer(seat), &pointer_listener, NULL);
    for (int i = 0; i < TWINS; i++) {
        struct twin *t = &twins[i];
        t->surface = wl_compositor_create_surface(compositor);
        t->xdg = xdg_wm_base_get_xdg_surface(shell, t->surface);
        xdg_surface_add_listener(t->xdg, &xdg_listener, t);
        t->toplevel = xdg_surface_get_toplevel(t->xdg);
        xdg_toplevel_add_listener(t->toplevel, &top_listener, t);
        xdg_toplevel_set_app_id(t->toplevel, "twins");
        /* The host draws the title bar of a window with server side decoration. */
        t->decoration =
            zxdg_decoration_manager_v1_get_toplevel_decoration(decorations, t->toplevel);
        zxdg_toplevel_decoration_v1_set_mode(t->decoration,
                                             ZXDG_TOPLEVEL_DECORATION_V1_MODE_SERVER_SIDE);
        show_counts(t);
    }
    while (twins[0].surface || twins[1].surface || twins[2].surface)
        if (wl_display_dispatch(display) < 0)
            return 5;
    wl_display_flush(display);
    return 0;
}
