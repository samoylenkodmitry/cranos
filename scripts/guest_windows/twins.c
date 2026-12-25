/* Open three guest windows with the same title.
 *
 * Each window counts the keys, the button presses and the button releases that it
 * receives. It shows the counts in its title. The host test can thus prove which window
 * took an input and how often. A close request or the key Q ends one window. The program
 * ends with its last window.
 *
 * With the argument "own" the program opens one window and draws the title bar itself. The
 * two buttons at the right end of this bar ask the desktop for the dock and for the whole
 * screen. The key D opens a small dialog that blocks the window. The key G makes a window
 * larger. The key M names a smallest size for the window. The title shows the keys, the states from the
 * desktop and the size of the last frame.
 *
 * With the argument "slow" the program opens one window with the title bar of the desktop. It
 * needs 700 ms for each answer to the desktop. The title shows the same numbers.
 *
 * With "late" the program draws its title bar too. Its first picture has one point, like the
 * placeholder of a program that waits for the graphics card. The real picture comes after 700 ms.
 * "fills" does the same and asks for the whole desktop before. "tiny" stays with 40 x 30 points.
 * "strip" comes back with the least size that it accepts.
 *
 * With the argument "typing" the program opens one window and shows the typed text in its title and
 * on its output. A shortcut looks like ^c and a dead key like [dead_acute]. Escape clears the text.
 * A click looks like [click] or [ctrl+shift+click] and a turn of the wheel like [ctrl+wheel].
 *
 * With the argument "colors" the program opens one window. Each key gives it the next of three colors. The
 * key T gives it the color before, 1.5 s later. The title stays the same.
 *
 * With the argument "keep" this window stays open after a close request, like a program that asks
 * about unsaved work. Only the key Q ends it. After the key H it hangs. After the key J it answers
 * the desktop once more and then hangs at the next question. The key C crashes the program. The key W
 * kills the display process of its session. */
#define _GNU_SOURCE
#include <linux/input-event-codes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <wayland-client.h>
#include <xkbcommon/xkbcommon.h>

#include "xdg-decoration-unstable-v1-client-protocol.h"
#include "xdg-dialog-v1-client-protocol.h"
#include "xdg-shell-client-protocol.h"

enum { TWINS = 3, WIDTH = 480, HEIGHT = 300, BAR = 32 };

struct twin {
    struct wl_surface *surface;
    struct xdg_surface *xdg;
    struct xdg_toplevel *toplevel;
    struct zxdg_toplevel_decoration_v1 *decoration;
    struct xdg_dialog_v1 *dialog;
    uint32_t color;
    int keys, presses, releases, drawn;
    int width, height, active, maximized, fullscreen;
};

static struct wl_display *display;
static struct wl_compositor *compositor;
static struct wl_shm *shm;
static struct wl_seat *seat;
static struct xdg_wm_base *shell;
static struct zxdg_decoration_manager_v1 *decorations;
static struct xdg_wm_dialog_v1 *dialogs;
static struct twin twins[TWINS] = {
    {.color = 0xff2f6fdeu}, {.color = 0xff2e9e6bu}, {.color = 0xffb0662eu}};
static struct twin *keyboard_twin, *pointer_twin;
static int own_bar, slow, keep, late, fills, tiny, strip, colors, pointer_x, pointer_y;
static struct xkb_context *typing;
static struct xkb_state *letters;
static char text[80];

static struct twin *twin_of(struct wl_surface *surface) {
    for (int i = 0; i < TWINS; i++)
        if (surface && twins[i].surface == surface)
            return &twins[i];
    return NULL;
}

static void show_counts(struct twin *t) {
    char title[96];
    if (typing)
        snprintf(title, sizeof title, "Typed %s", text);
    else if (own_bar || slow || keep)
        snprintf(title, sizeof title, "Own keys %d active %d maximized %d size %dx%d%s", t->keys,
                 t->active, t->maximized, t->width, t->height, t->fullscreen ? " full" : "");
    else
        snprintf(title, sizeof title, "Twin keys %d presses %d releases %d", t->keys, t->presses,
                 t->releases);
    xdg_toplevel_set_title(t->toplevel, title);
    wl_surface_commit(t->surface);
}

static void draw(struct twin *t) {
    size_t size = (size_t)t->width * (size_t)t->height * 4;
    int fd = memfd_create("twin", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, (off_t)size) != 0)
        exit(3);
    uint32_t *pixels = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (pixels == MAP_FAILED)
        exit(4);
    for (int i = 0; i < t->width * t->height; i++) {
        int row = i / t->width, right = t->width - i % t->width;
        pixels[i] = !own_bar || row >= BAR ? t->color
                    : right <= BAR         ? 0xff28c840u
                    : right <= 2 * BAR     ? 0xfffebc2eu
                    : t->active            ? 0xffd0d0d8u
                                           : 0xff80808cu;
    }
    munmap(pixels, size);
    struct wl_shm_pool *pool = wl_shm_create_pool(shm, fd, (int32_t)size);
    struct wl_buffer *buffer = wl_shm_pool_create_buffer(
        pool, 0, t->width, t->height, t->width * 4, WL_SHM_FORMAT_XRGB8888);
    wl_shm_pool_destroy(pool);
    close(fd);
    wl_surface_attach(t->surface, buffer, 0, 0);
    wl_surface_damage(t->surface, 0, 0, t->width, t->height);
    wl_surface_commit(t->surface);
}

static void xdg_configure(void *data, struct xdg_surface *xdg, uint32_t serial) {
    struct twin *t = data;
    int first = !t->drawn;
    if (slow && t->drawn)
        usleep(700000);
    xdg_surface_ack_configure(xdg, serial);
    if (!t->drawn || own_bar || slow) {
        t->drawn = 1;
        if (own_bar || slow)
            show_counts(t);
        draw(t);
        /* The next size can wait in the same queue. This picture must go out before it. */
        if (slow || late)
            wl_display_flush(display);
        if (late && first) {
            usleep(700000);
            t->width = 900;
            t->height = 600;
            show_counts(t);
            draw(t);
        }
    }
}
static const struct xdg_surface_listener xdg_listener = {.configure = xdg_configure};

static void top_configure(void *data, struct xdg_toplevel *top, int32_t w, int32_t h,
                          struct wl_array *states) {
    struct twin *t = data;
    (void)top;
    if (!own_bar && !slow)
        return;
    if (w > 0 && h > 0) {
        t->width = w;
        t->height = h;
    }
    t->active = t->maximized = t->fullscreen = 0;
    uint32_t *state;
    wl_array_for_each(state, states) {
        t->active |= *state == XDG_TOPLEVEL_STATE_ACTIVATED;
        t->maximized |= *state == XDG_TOPLEVEL_STATE_MAXIMIZED;
        t->fullscreen |= *state == XDG_TOPLEVEL_STATE_FULLSCREEN;
    }
}
static void end_window(struct twin *t) {
    if (keyboard_twin == t)
        keyboard_twin = NULL;
    if (pointer_twin == t)
        pointer_twin = NULL;
    if (t->decoration)
        zxdg_toplevel_decoration_v1_destroy(t->decoration);
    if (t->dialog)
        xdg_dialog_v1_destroy(t->dialog);
    xdg_toplevel_destroy(t->toplevel);
    xdg_surface_destroy(t->xdg);
    wl_surface_destroy(t->surface);
    memset(t, 0, sizeof *t);
}
static void top_close(void *data, struct xdg_toplevel *top) {
    (void)top;
    if (!keep)
        end_window(data);
}
static const struct xdg_toplevel_listener top_listener = {
    .configure = top_configure, .close = top_close};

/* The user cannot change this size, because the smallest and the largest size are the same. */
static void fix_size(struct twin *t, int width, int height) {
    t->width = width;
    t->height = height;
    xdg_toplevel_set_min_size(t->toplevel, width, height);
    xdg_toplevel_set_max_size(t->toplevel, width, height);
}

static void open_window(struct twin *t, struct twin *owner) {
    /* The last twin is smaller than any window of the desktop itself. */
    int small = t == &twins[TWINS - 1];
    t->width = small ? 220 : WIDTH;
    t->height = small ? 120 : HEIGHT;
    t->surface = wl_compositor_create_surface(compositor);
    t->xdg = xdg_wm_base_get_xdg_surface(shell, t->surface);
    xdg_surface_add_listener(t->xdg, &xdg_listener, t);
    t->toplevel = xdg_surface_get_toplevel(t->xdg);
    xdg_toplevel_add_listener(t->toplevel, &top_listener, t);
    xdg_toplevel_set_app_id(t->toplevel, "twins");
    if (owner) {
        xdg_toplevel_set_parent(t->toplevel, owner->toplevel);
        t->dialog = xdg_wm_dialog_v1_get_xdg_dialog(dialogs, t->toplevel);
        xdg_dialog_v1_set_modal(t->dialog);
        fix_size(t, 240, 160);
    }
    if (late)
        t->width = t->height = 1;
    if (fills)
        xdg_toplevel_set_maximized(t->toplevel);
    if (tiny) {
        t->width = 40;
        t->height = 30;
    }
    if (strip) {
        t->width = 500;
        t->height = 120;
        xdg_toplevel_set_min_size(t->toplevel, t->width, t->height);
    }
    if (!own_bar) {
        /* The host draws the title bar of a window with server side decoration. */
        t->decoration =
            zxdg_decoration_manager_v1_get_toplevel_decoration(decorations, t->toplevel);
        zxdg_toplevel_decoration_v1_set_mode(t->decoration,
                                             ZXDG_TOPLEVEL_DECORATION_V1_MODE_SERVER_SIDE);
    }
    show_counts(t);
}

/* The program hangs at this question of the desktop. 0: never. */
static int hangs_at;

static void ping(void *data, struct xdg_wm_base *base, uint32_t serial) {
    (void)data;
    if (hangs_at && !--hangs_at)
        for (;;)
            pause();
    xdg_wm_base_pong(base, serial);
}
static const struct xdg_wm_base_listener shell_listener = {.ping = ping};

static void keymap(void *d, struct wl_keyboard *k, uint32_t format, int32_t fd, uint32_t size) {
    (void)d, (void)k, (void)format;
    char *map = typing ? mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (map == MAP_FAILED)
        return;
    struct xkb_keymap *layouts = xkb_keymap_new_from_string(typing, map, XKB_KEYMAP_FORMAT_TEXT_V1,
                                                            XKB_KEYMAP_COMPILE_NO_FLAGS);
    munmap(map, size);
    if (!layouts)
        exit(5);
    xkb_state_unref(letters);
    letters = xkb_state_new(layouts);
    xkb_keymap_unref(layouts);
}
static int is_held(const char *modifier) {
    return xkb_state_mod_name_is_active(letters, modifier, XKB_STATE_MODS_EFFECTIVE) > 0;
}
static void show_text(struct twin *t) {
    puts(text);
    fflush(stdout);
    show_counts(t);
}
static void type_pointer(const char *what) {
    size_t used = strlen(text);
    snprintf(text + used, sizeof text - used, "[%s%s%s]", is_held(XKB_MOD_NAME_CTRL) ? "ctrl+" : "",
             is_held(XKB_MOD_NAME_SHIFT) ? "shift+" : "", what);
    show_text(pointer_twin);
}
static void type_key(uint32_t code) {
    char name[64] = "", letter[8] = "";
    size_t used = strlen(text);
    xkb_keysym_get_name(xkb_state_key_get_one_sym(letters, code + 8), name, sizeof name);
    if (strstr(name, "Shift_") || strstr(name, "Control_"))
        return;
    if (code == KEY_ESC)
        text[0] = 0;
    else if (is_held(XKB_MOD_NAME_CTRL))
        snprintf(text + used, sizeof text - used, "^%s", name);
    else if (xkb_state_key_get_utf8(letters, code + 8, letter, sizeof letter) > 0)
        snprintf(text + used, sizeof text - used, "%s", letter);
    else if (!strncmp(name, "dead_", 5))
        snprintf(text + used, sizeof text - used, "[%s]", name);
    else
        return;
    show_text(keyboard_twin);
}
static void key_enter(void *d, struct wl_keyboard *k, uint32_t serial, struct wl_surface *surface,
                      struct wl_array *keys) {
    (void)d, (void)k, (void)serial, (void)keys;
    keyboard_twin = twin_of(surface);
    if (typing && !text[0]) {
        puts("ready");
        fflush(stdout);
    }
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
    if (letters) {
        type_key(code);
        return;
    }
    if (code == KEY_Q) {
        end_window(keyboard_twin);
        return;
    }
    if (keep && code == KEY_H)
        for (;;)
            pause();
    if (keep && code == KEY_J)
        hangs_at = 2;
    if (keep && code == KEY_C)
        abort();
    if (keep && code == KEY_W)
        exit(system("kill -9 $(cat /tmp/cranos-x11.pid 2>/dev/null || cat /tmp/cranos-wl.pid)"));
    if (own_bar && code == KEY_D && !twins[1].surface) {
        twins[1].color = 0xff2e9e6bu;
        open_window(&twins[1], keyboard_twin);
        return;
    }
    if ((own_bar || slow) && code == KEY_F) {
        if (keyboard_twin->fullscreen)
            xdg_toplevel_unset_fullscreen(keyboard_twin->toplevel);
        else
            xdg_toplevel_set_fullscreen(keyboard_twin->toplevel, NULL);
        return;
    }
    if ((own_bar || slow) && code == KEY_G) {
        if (keyboard_twin->dialog) {
            fix_size(keyboard_twin, 300, 220);
        } else {
            keyboard_twin->width = 520;
            keyboard_twin->height = 340;
        }
        show_counts(keyboard_twin);
        draw(keyboard_twin);
        return;
    }
    if (own_bar && code == KEY_M) {
        xdg_toplevel_set_min_size(keyboard_twin->toplevel, 640, 420);
        wl_surface_commit(keyboard_twin->surface);
        return;
    }
    if (colors) {
        static uint32_t now, all[TWINS] = {0xff2f6fdeu, 0xff2e9e6bu, 0xffb0662eu};
        if (code == KEY_T)
            usleep(1500000);
        now += code == KEY_T ? TWINS - 1 : 1;
        keyboard_twin->color = all[now % TWINS];
        draw(keyboard_twin);
        return;
    }
    keyboard_twin->keys++;
    show_counts(keyboard_twin);
}
static void modifiers(void *d, struct wl_keyboard *k, uint32_t serial, uint32_t depressed,
                      uint32_t latched, uint32_t locked, uint32_t group) {
    (void)d, (void)k, (void)serial;
    if (letters)
        xkb_state_update_mask(letters, depressed, latched, locked, 0, 0, group);
}
static void repeat(void *d, struct wl_keyboard *k, int32_t rate, int32_t delay) {
    (void)d, (void)k, (void)rate, (void)delay;
}
static const struct wl_keyboard_listener keyboard_listener = {
    .keymap = keymap, .enter = key_enter, .leave = key_leave,
    .key = key, .modifiers = modifiers, .repeat_info = repeat};

static void pointer_enter(void *d, struct wl_pointer *p, uint32_t serial,
                          struct wl_surface *surface, wl_fixed_t x, wl_fixed_t y) {
    (void)d, (void)p, (void)serial;
    pointer_twin = twin_of(surface);
    pointer_x = wl_fixed_to_int(x);
    pointer_y = wl_fixed_to_int(y);
}
static void pointer_leave(void *d, struct wl_pointer *p, uint32_t serial,
                          struct wl_surface *surface) {
    (void)d, (void)p, (void)serial, (void)surface;
    pointer_twin = NULL;
}
static void motion(void *d, struct wl_pointer *p, uint32_t time, wl_fixed_t x, wl_fixed_t y) {
    (void)d, (void)p, (void)time;
    pointer_x = wl_fixed_to_int(x);
    pointer_y = wl_fixed_to_int(y);
}
static void use_bar(struct twin *t) {
    int right = t->width - pointer_x;
    if (pointer_y >= BAR || right > 2 * BAR)
        return;
    if (right > BAR)
        xdg_toplevel_set_minimized(t->toplevel);
    else if (t->maximized)
        xdg_toplevel_unset_maximized(t->toplevel);
    else
        xdg_toplevel_set_maximized(t->toplevel);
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
    if (letters && state == WL_POINTER_BUTTON_STATE_PRESSED)
        type_pointer("click");
    show_counts(pointer_twin);
    if (own_bar && state == WL_POINTER_BUTTON_STATE_RELEASED)
        use_bar(pointer_twin);
}
static void axis(void *d, struct wl_pointer *p, uint32_t time, uint32_t which, wl_fixed_t value) {
    (void)d, (void)p, (void)time, (void)which, (void)value;
    if (letters && pointer_twin)
        type_pointer("wheel");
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
    else if (!strcmp(kind, xdg_wm_dialog_v1_interface.name))
        dialogs = wl_registry_bind(r, name, &xdg_wm_dialog_v1_interface, 1);
}
static void gone(void *d, struct wl_registry *r, uint32_t name) { (void)d, (void)r, (void)name; }
static const struct wl_registry_listener registry_listener = {.global = global,
                                                              .global_remove = gone};

int main(int argc, char **argv) {
    display = wl_display_connect(NULL);
    fills = argc > 1 && !strcmp(argv[1], "fills");
    late = fills || (argc > 1 && !strcmp(argv[1], "late"));
    tiny = argc > 1 && !strcmp(argv[1], "tiny");
    strip = argc > 1 && !strcmp(argv[1], "strip");
    own_bar = late || tiny || strip || (argc > 1 && !strcmp(argv[1], "own"));
    slow = argc > 1 && !strcmp(argv[1], "slow");
    typing = argc > 1 && !strcmp(argv[1], "typing") ? xkb_context_new(XKB_CONTEXT_NO_FLAGS) : NULL;
    keep = argc > 1 && !strcmp(argv[1], "keep");
    colors = argc > 1 && !strcmp(argv[1], "colors");
    if (!display)
        return 1;
    wl_registry_add_listener(wl_display_get_registry(display), &registry_listener, NULL);
    wl_display_roundtrip(display);
    if (!compositor || !shm || !seat || !shell || !decorations || (own_bar && !dialogs))
        return 2;
    xdg_wm_base_add_listener(shell, &shell_listener, NULL);
    wl_keyboard_add_listener(wl_seat_get_keyboard(seat), &keyboard_listener, NULL);
    wl_pointer_add_listener(wl_seat_get_pointer(seat), &pointer_listener, NULL);
    for (int i = 0; i < (own_bar || slow || typing || keep || colors ? 1 : TWINS); i++)
        open_window(&twins[i], NULL);
    while (twins[0].surface || twins[1].surface || twins[2].surface)
        if (wl_display_dispatch(display) < 0)
            return 5;
    wl_display_flush(display);
    return 0;
}
