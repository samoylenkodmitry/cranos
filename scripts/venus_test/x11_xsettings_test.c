/* Host/Xvfb test for freedesktop XSETTINGS 0.5 & RESOURCE_MANAGER HiDPI in the CranOS X11 bridge.
 *
 * Verifies:
 * 1. Exact little-endian wire encoding (header, serial, padded integer/string records, overflow bounds)
 *    across Dark/Light theme and HiDPI scales (1.0x, 1.25x, 1.5x, 1.75x, 2.0x).
 * 2. GVDB user dconf parser (flat + prefix-tree + cyclic/malformed safety), INI/keyfile/`.Xresources`
 *    overrides, and `RESOURCE_MANAGER` `Xft.dpi` merge/preservation logic.
 * 3. Live X11/Xvfb integration with `run_x11`:
 *    - `_XSETTINGS_S0` selection ownership + ICCCM §2.8 `MANAGER` ClientMessage on startup;
 *    - Live Dark <-> Light updates via `/tools/look` (`CRANOS_TEST_LOOK`) + `PropertyNotify` delivery;
 *    - Live HiDPI scale updates (`1.0x` -> `1.75x` -> `2.0x` -> `1.75x`) via `CRANOS_TEST_SCALE` +
 *      `PropertyNotify` + root `RESOURCE_MANAGER` `Xft.dpi` updates preserving unrelated entries;
 *    - Strict idempotency on unchanged/invalid theme or scale writes (`serial` does not advance);
 *    - Immediate kept-memory snapshot restore (`SIGHUP` + `HC_CLOCK(0, 2)` & `HC_CLOCK(0, 3)`) refresh;
 *    - Explicit `$HOME` user overrides (`gtk-3.0/settings.ini`, `dconf/user`, `.Xresources`) preserved
 *      across desktop theme and scale toggles;
 *    - Politeness when another XSETTINGS manager already owns or claims `_XSETTINGS_S0`. */
#define _GNU_SOURCE
#include <assert.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
#define CRANOS_X11_CALL_TEST
#include "../linux_app/x11.c"

static atomic_uint g_host_look = 0;
static atomic_uint g_host_scale = 0;
static atomic_int g_stop_bridge = 0;
static atomic_int g_wake_bridge = 0;

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)ptr;
    (void)stride;
    if (op == HC_CLOCK && dims == CLOCK_ASKS_LOOK)
        return (uint64_t)atomic_load(&g_host_look);
    if (op == HC_CLOCK && dims == CLOCK_ASKS_SCALE)
        return (uint64_t)atomic_load(&g_host_scale);
    if (op == 0xc4a00002ULL) {
        if (atomic_exchange(&g_wake_bridge, 0))
            g_force_present = 1;
        if (atomic_load(&g_stop_bridge))
            return (9ULL << 48) | (1ULL << 24);
    }
    return 0;
}

static void write_file_bytes(const char *path, const void *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    assert(fd >= 0);
    assert(write(fd, data, len) == (ssize_t)len);
    assert(close(fd) == 0);
}

static void write_look_digit(const char *path, char digit) {
    /* Mirrors guest_tools.c `show_look`: pwrite 1 byte at offset 0. */
    int fd = open(path, O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
    assert(fd >= 0);
    assert(pwrite(fd, &digit, 1, 0) == 1);
    assert(close(fd) == 0);
}

struct parsed_xsettings {
    uint8_t byte_order;
    uint32_t serial;
    uint32_t n_settings;
    int has_dark;
    int32_t prefer_dark;
    uint32_t dark_serial;
    int has_theme;
    char theme[128];
    uint32_t theme_serial;
    int has_xft_dpi;
    int32_t xft_dpi;
    uint32_t xft_dpi_serial;
    int has_unscaled_dpi;
    int32_t unscaled_dpi;
    uint32_t unscaled_dpi_serial;
    int has_window_scale;
    int32_t window_scale;
    uint32_t window_scale_serial;
};

static void decode_wire(const unsigned char *buf, size_t len, struct parsed_xsettings *out) {
    memset(out, 0, sizeof(*out));
    assert(len >= 12U && (len & 3U) == 0);
    out->byte_order = buf[0];
    assert(buf[1] == 0 && buf[2] == 0 && buf[3] == 0);
    out->serial = x11_xsettings_get_u32_le(buf + 4);
    out->n_settings = x11_xsettings_get_u32_le(buf + 8);
    size_t off = 12U;
    for (uint32_t i = 0; i < out->n_settings; ++i) {
        assert(off + 4U <= len);
        uint8_t type = buf[off];
        assert(buf[off + 1] == 0);
        uint16_t nlen = x11_xsettings_get_u16_le(buf + off + 2);
        size_t npad = x11_xsettings_pad4(nlen);
        assert(off + 4U + nlen + npad + 4U <= len);
        char name[128];
        assert(nlen < sizeof(name));
        memcpy(name, buf + off + 4U, nlen);
        name[nlen] = '\0';
        for (size_t k = 0; k < npad; ++k)
            assert(buf[off + 4U + nlen + k] == 0);
        off += 4U + nlen + npad;
        uint32_t last_serial = x11_xsettings_get_u32_le(buf + off);
        off += 4U;
        if (type == X11_XSETTINGS_TYPE_INT) {
            assert(off + 4U <= len);
            int32_t v = (int32_t)x11_xsettings_get_u32_le(buf + off);
            off += 4U;
            if (strcmp(name, "Gtk/ApplicationPreferDarkTheme") == 0) {
                out->has_dark = 1;
                out->prefer_dark = v;
                out->dark_serial = last_serial;
            } else if (strcmp(name, "Xft/DPI") == 0) {
                out->has_xft_dpi = 1;
                out->xft_dpi = v;
                out->xft_dpi_serial = last_serial;
            } else if (strcmp(name, "Gdk/UnscaledDPI") == 0) {
                out->has_unscaled_dpi = 1;
                out->unscaled_dpi = v;
                out->unscaled_dpi_serial = last_serial;
            } else if (strcmp(name, "Gdk/WindowScalingFactor") == 0) {
                out->has_window_scale = 1;
                out->window_scale = v;
                out->window_scale_serial = last_serial;
            }
        } else if (type == X11_XSETTINGS_TYPE_STRING) {
            assert(off + 4U <= len);
            uint32_t vlen = x11_xsettings_get_u32_le(buf + off);
            off += 4U;
            size_t vpad = x11_xsettings_pad4(vlen);
            assert(off + vlen + vpad <= len);
            for (size_t k = 0; k < vpad; ++k)
                assert(buf[off + vlen + k] == 0);
            if (strcmp(name, "Net/ThemeName") == 0) {
                assert(vlen < sizeof(out->theme));
                memcpy(out->theme, buf + off, vlen);
                out->theme[vlen] = '\0';
                out->has_theme = 1;
                out->theme_serial = last_serial;
            }
            off += vlen + vpad;
        } else {
            assert(0 && "unexpected xsettings type");
        }
    }
    assert(off == len);
}

static void read_xsettings_prop(Display *d, Window owner, struct parsed_xsettings *out) {
    Atom prop = XInternAtom(d, "_XSETTINGS_SETTINGS", False);
    Atom actual_type = None;
    int actual_fmt = 0;
    unsigned long nitems = 0, bytes_after = 0;
    unsigned char *data = NULL;
    int rc = XGetWindowProperty(d, owner, prop, 0, 4096, False, prop,
                                &actual_type, &actual_fmt, &nitems, &bytes_after, &data);
    assert(rc == Success && actual_type == prop && actual_fmt == 8 && bytes_after == 0 && data != NULL);
    decode_wire(data, (size_t)nitems, out);
    XFree(data);
}

static void read_resource_manager(Display *d, Window root, char *out, size_t out_cap) {
    Atom actual_type = None;
    int actual_fmt = 0;
    unsigned long nitems = 0, bytes_after = 0;
    unsigned char *data = NULL;
    int rc = XGetWindowProperty(d, root, XA_RESOURCE_MANAGER, 0, 16384, False, XA_STRING,
                                &actual_type, &actual_fmt, &nitems, &bytes_after, &data);
    assert(rc == Success && actual_type == XA_STRING && actual_fmt == 8 && data != NULL);
    assert(nitems < out_cap);
    memcpy(out, data, nitems);
    out[nitems] = '\0';
    XFree(data);
}

/* Builds a flat single-bucket GVDB (same format as guest_tools.py `dconf_file`). */
static size_t build_flat_gvdb(unsigned char *buf, size_t cap, const char *key, const char *val) {
    memset(buf, 0, cap);
    size_t table = 24;
    size_t end = table + 8 + 4 + 24;
    size_t klen = strlen(key);
    size_t vlen = strlen(val) + 3; /* \0\0s */
    size_t name_at = end;
    size_t val_at = (name_at + klen + 7U) & ~7U;
    assert(val_at + vlen <= cap);
    uint32_t h = 5381U;
    for (size_t i = 0; i < klen; ++i)
        h = h * 33U + (unsigned char)key[i];
    x11_xsettings_put_u32_le(buf + 0, 0x72615647U);
    x11_xsettings_put_u32_le(buf + 4, 0x746e6169U);
    x11_xsettings_put_u32_le(buf + 16, (uint32_t)table);
    x11_xsettings_put_u32_le(buf + 20, (uint32_t)end);
    x11_xsettings_put_u32_le(buf + table + 0, 0);
    x11_xsettings_put_u32_le(buf + table + 4, 1);
    x11_xsettings_put_u32_le(buf + table + 8, 0);
    size_t it = table + 12;
    x11_xsettings_put_u32_le(buf + it + 0, h);
    x11_xsettings_put_u32_le(buf + it + 4, 0xffffffffU);
    x11_xsettings_put_u32_le(buf + it + 8, (uint32_t)name_at);
    x11_xsettings_put_u16_le(buf + it + 12, (uint16_t)klen);
    buf[it + 14] = 'v';
    x11_xsettings_put_u32_le(buf + it + 16, (uint32_t)val_at);
    x11_xsettings_put_u32_le(buf + it + 20, (uint32_t)(val_at + vlen));
    memcpy(buf + name_at, key, klen);
    memcpy(buf + val_at, val, strlen(val));
    buf[val_at + strlen(val)] = '\0';
    buf[val_at + strlen(val) + 1] = '\0';
    buf[val_at + strlen(val) + 2] = 's';
    return val_at + vlen;
}

/* Builds a 2-level prefix-tree GVDB (same parent-chain structure written by `dconf compile`). */
static size_t build_tree_gvdb(unsigned char *buf, size_t cap,
                              const char *prefix, const char *leaf, const char *val) {
    memset(buf, 0, cap);
    size_t table = 24;
    size_t end = table + 8 + 4 + 2 * 24;
    size_t plen = strlen(prefix);
    size_t llen = strlen(leaf);
    size_t vlen = strlen(val) + 3;
    size_t p_at = end;
    size_t l_at = p_at + plen;
    size_t v_at = (l_at + llen + 7U) & ~7U;
    assert(v_at + vlen <= cap);
    x11_xsettings_put_u32_le(buf + 0, 0x72615647U);
    x11_xsettings_put_u32_le(buf + 4, 0x746e6169U);
    x11_xsettings_put_u32_le(buf + 16, (uint32_t)table);
    x11_xsettings_put_u32_le(buf + 20, (uint32_t)end);
    x11_xsettings_put_u32_le(buf + table + 0, 0);
    x11_xsettings_put_u32_le(buf + table + 4, 1);
    x11_xsettings_put_u32_le(buf + table + 8, 0);
    /* Item 0: directory prefix */
    size_t it0 = table + 12;
    x11_xsettings_put_u32_le(buf + it0 + 4, 0xffffffffU);
    x11_xsettings_put_u32_le(buf + it0 + 8, (uint32_t)p_at);
    x11_xsettings_put_u16_le(buf + it0 + 12, (uint16_t)plen);
    buf[it0 + 14] = 'L';
    /* Item 1: leaf value with parent=0 */
    size_t it1 = it0 + 24;
    x11_xsettings_put_u32_le(buf + it1 + 4, 0U);
    x11_xsettings_put_u32_le(buf + it1 + 8, (uint32_t)l_at);
    x11_xsettings_put_u16_le(buf + it1 + 12, (uint16_t)llen);
    buf[it1 + 14] = 'v';
    x11_xsettings_put_u32_le(buf + it1 + 16, (uint32_t)v_at);
    x11_xsettings_put_u32_le(buf + it1 + 20, (uint32_t)(v_at + vlen));
    memcpy(buf + p_at, prefix, plen);
    memcpy(buf + l_at, leaf, llen);
    memcpy(buf + v_at, val, strlen(val));
    buf[v_at + strlen(val)] = '\0';
    buf[v_at + strlen(val) + 1] = '\0';
    buf[v_at + strlen(val) + 2] = 's';
    return v_at + vlen;
}

static void test_wire_and_resolvers(void) {
    /* 1. Verify 4-byte padding across all string length remainders mod 4 (0, 1, 2, 3) + DPI records. */
    const struct {
        const char *theme;
        unsigned scale_120;
        unsigned want_dpi;
        int32_t want_xft;
        int32_t want_unscaled;
        int32_t want_ws;
    } scale_cases[] = {
        {"Adwaita-dark", 120U, 96U, 98304, 98304, 1},
        {"A", 150U, 120U, 122880, 122880, 1},
        {"AB", 180U, 144U, 147456, 147456, 1},
        {"Adwaita", 210U, 168U, 172032, 172032, 1},
        {"Adwaita-dark", 240U, 192U, 196608, 98304, 2},
    };
    for (size_t i = 0; i < sizeof(scale_cases) / sizeof(scale_cases[0]); ++i) {
        struct x11_user_theme_choice own = {.has_theme = 1};
        snprintf(own.theme_name, sizeof(own.theme_name), "%s", scale_cases[i].theme);
        struct x11_xsettings_values v;
        assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_DARK, scale_cases[i].scale_120, &own, &v));
        assert(v.has_dpi && v.dpi == scale_cases[i].want_dpi);
        assert(v.xft_dpi == scale_cases[i].want_xft);
        assert(v.unscaled_dpi == scale_cases[i].want_unscaled);
        assert(v.window_scale == scale_cases[i].want_ws);

        unsigned char wire[X11_XSETTINGS_MAX_WIRE];
        memset(wire, 0xaa, sizeof(wire));
        size_t len = x11_xsettings_encode((uint32_t)(i + 10), &v, (uint32_t)(i + 7),
                                           (uint32_t)(i + 8), (uint32_t)(i + 10), wire, sizeof(wire));
        assert(len > 12U && (len & 3U) == 0);
        struct parsed_xsettings parsed;
        decode_wire(wire, len, &parsed);
        assert(parsed.byte_order == 0);
        assert(parsed.serial == (uint32_t)(i + 10));
        assert(parsed.n_settings == 5U);
        assert(parsed.has_dark && parsed.dark_serial == (uint32_t)(i + 8));
        assert(parsed.has_theme && strcmp(parsed.theme, scale_cases[i].theme) == 0 &&
               parsed.theme_serial == (uint32_t)(i + 7));
        assert(parsed.has_xft_dpi && parsed.xft_dpi == scale_cases[i].want_xft &&
               parsed.xft_dpi_serial == (uint32_t)(i + 10));
        assert(parsed.has_unscaled_dpi && parsed.unscaled_dpi == scale_cases[i].want_unscaled &&
               parsed.unscaled_dpi_serial == (uint32_t)(i + 10));
        assert(parsed.has_window_scale && parsed.window_scale == scale_cases[i].want_ws &&
               parsed.window_scale_serial == (uint32_t)(i + 10));
        /* Buffer too small fails closed with 0. */
        assert(x11_xsettings_encode(1, &v, 1, 1, 1, wire, len - 1) == 0);
    }

    /* 2. Scale text parser (both raw 120-scaled and decimal factors). */
    assert(x11_xsettings_parse_scale_text("1.0") == 120U);
    assert(x11_xsettings_parse_scale_text("1.25") == 150U);
    assert(x11_xsettings_parse_scale_text("1.5") == 180U);
    assert(x11_xsettings_parse_scale_text("1.75\n") == 210U);
    assert(x11_xsettings_parse_scale_text("2.0") == 240U);
    assert(x11_xsettings_parse_scale_text("210") == 210U);
    assert(x11_xsettings_parse_scale_text("0") == 0U);
    assert(x11_xsettings_parse_scale_text("1700000000") == 0U);
    assert(x11_xsettings_parse_scale_text("bad") == 0U);

    /* 3. RESOURCE_MANAGER merge preserves unrelated keys and replaces existing Xft.dpi. */
    char merged[512];
    size_t mlen = x11_xsettings_merge_resource_dpi(NULL, 0, 168U, merged, sizeof(merged));
    assert(mlen == strlen("Xft.dpi: 168\n") && strcmp(merged, "Xft.dpi: 168\n") == 0);

    const char *existing = "*customization: -color\nXft.dpi: 96\nXcursor.theme: Adwaita\n*Xft.dpi:\t120\n";
    mlen = x11_xsettings_merge_resource_dpi(existing, strlen(existing), 168U, merged, sizeof(merged));
    assert(mlen > 0 && strcmp(merged, "*customization: -color\nXcursor.theme: Adwaita\nXft.dpi: 168\n") == 0);

    /* Handles existing buffer without trailing newline. */
    const char *no_nl = "Xcursor.size: 24";
    mlen = x11_xsettings_merge_resource_dpi(no_nl, strlen(no_nl), 192U, merged, sizeof(merged));
    assert(mlen > 0 && strcmp(merged, "Xcursor.size: 24\nXft.dpi: 192\n") == 0);

    /* 4. GVDB lookup for flat, prefix-tree, and cyclic/malformed inputs. */
    unsigned char gvdb[512];
    size_t glen = build_flat_gvdb(gvdb, sizeof(gvdb), "/org/gnome/desktop/interface/gtk-theme", "Mine");
    char out[64];
    assert(x11_gvdb_lookup_string_buf(gvdb, glen, "/org/gnome/desktop/interface/gtk-theme", out, sizeof(out)));
    assert(strcmp(out, "Mine") == 0);
    assert(!x11_gvdb_lookup_string_buf(gvdb, glen, "/org/gnome/desktop/interface/color-scheme", out, sizeof(out)));

    glen = build_tree_gvdb(gvdb, sizeof(gvdb), "/org/gnome/desktop/interface/", "color-scheme", "prefer-light");
    assert(x11_gvdb_lookup_string_buf(gvdb, glen, "/org/gnome/desktop/interface/color-scheme", out, sizeof(out)));
    assert(strcmp(out, "prefer-light") == 0);

    /* Corrupt item 0's parent to point to itself (cycle) — must fail closed without hanging. */
    x11_xsettings_put_u32_le(gvdb + 24 + 12 + 4, 0U);
    assert(!x11_gvdb_lookup_string_buf(gvdb, glen, "/org/gnome/desktop/interface/color-scheme", out, sizeof(out)));

    /* 5. Resolution precedence checks (both unknown fails closed; scale-only works; user DPI override). */
    struct x11_xsettings_values r;
    assert(!x11_xsettings_resolve(X11_XSETTINGS_LOOK_UNKNOWN, X11_XSETTINGS_SCALE_UNKNOWN, NULL, &r));
    assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_UNKNOWN, 210U, NULL, &r));
    assert(!r.has_theme && !r.has_prefer_dark && r.has_dpi && r.dpi == 168U && r.xft_dpi == 172032);
    assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_DARK, X11_XSETTINGS_SCALE_UNKNOWN, NULL, &r));
    assert(r.prefer_dark == 1 && strcmp(r.theme_name, "Adwaita-dark") == 0 && !r.has_dpi);

    struct x11_user_theme_choice own_dpi = {.has_xft_dpi = 1, .dpi = 144U, .xft_dpi_1024 = 147456};
    assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_DARK, 210U, &own_dpi, &r));
    assert(r.dpi == 144U && r.xft_dpi == 147456 && r.unscaled_dpi == 147456 && r.window_scale == 1);

    puts("PASS xsettings wire encoding, HiDPI scales, RESOURCE_MANAGER merge, GVDB, and overrides");
}

static void *bridge_thread(void *arg) {
    (void)arg;
    int rc = run_x11(NULL, NULL);
    assert(rc == 0);
    return NULL;
}

static int wait_for_event_type(Display *d, int want_type, Window want_win, Atom want_atom,
                               int timeout_ms, XEvent *out_ev) {
    struct pollfd pfd = {.fd = ConnectionNumber(d), .events = POLLIN};
    int waited = 0;
    while (waited < timeout_ms) {
        while (XPending(d)) {
            XEvent ev;
            XNextEvent(d, &ev);
            if (ev.type != want_type)
                continue;
            if (want_type == ClientMessage &&
                (ev.xclient.window != want_win || ev.xclient.message_type != want_atom))
                continue;
            if (want_type == PropertyNotify &&
                (ev.xproperty.window != want_win || ev.xproperty.atom != want_atom))
                continue;
            if (out_ev)
                *out_ev = ev;
            return 1;
        }
        (void)poll(&pfd, 1, 20);
        waited += 20;
    }
    return 0;
}

static void test_live_x11_lifecycle(const char *tmp_dir) {
    char look_path[PATH_MAX];
    char scale_path[PATH_MAX];
    char ready_path[PATH_MAX];
    char cfg_home[PATH_MAX];
    char home_dir[PATH_MAX];
    snprintf(look_path, sizeof(look_path), "%s/look", tmp_dir);
    snprintf(scale_path, sizeof(scale_path), "%s/scale", tmp_dir);
    snprintf(ready_path, sizeof(ready_path), "%s/ready", tmp_dir);
    snprintf(cfg_home, sizeof(cfg_home), "%s/cfg", tmp_dir);
    snprintf(home_dir, sizeof(home_dir), "%s/home", tmp_dir);
    assert(mkdir(cfg_home, 0755) == 0);
    assert(mkdir(home_dir, 0755) == 0);
    write_look_digit(look_path, '1'); /* Initial: Dark */
    write_file_bytes(scale_path, "1.0\n", 4); /* Initial: 1.0x (96 DPI) */
    (void)unlink(ready_path);

    assert(setenv("CRANOS_TEST_LOOK", look_path, 1) == 0);
    assert(setenv("CRANOS_TEST_SCALE", scale_path, 1) == 0);
    assert(setenv("CRANOS_X11_READY", ready_path, 1) == 0);
    assert(setenv("XDG_CONFIG_HOME", cfg_home, 1) == 0);
    assert(setenv("HOME", home_dir, 1) == 0);
    atomic_store(&g_stop_bridge, 0);
    atomic_store(&g_wake_bridge, 0);
    atomic_store(&g_host_look, 0);
    atomic_store(&g_host_scale, 0);

    Display *obs = XOpenDisplay(NULL);
    assert(obs != NULL);
    Window root = DefaultRootWindow(obs);
    Atom a_sel = XInternAtom(obs, "_XSETTINGS_S0", False);
    Atom a_prop = XInternAtom(obs, "_XSETTINGS_SETTINGS", False);
    Atom a_mgr = XInternAtom(obs, "MANAGER", False);

    /* Seed an unrelated RESOURCE_MANAGER entry before startup to verify non-destructive merge. */
    const char *seed_rm = "*customization: -color\nXcursor.size: 24\n";
    XChangeProperty(obs, root, XA_RESOURCE_MANAGER, XA_STRING, 8, PropModeReplace,
                    (const unsigned char *)seed_rm, (int)strlen(seed_rm));
    XSelectInput(obs, root, StructureNotifyMask | PropertyChangeMask);
    XSync(obs, False);

    assert(XInternAtom(obs, "WM_PROTOCOLS", True) == None);

    pthread_t th;
    assert(pthread_create(&th, NULL, bridge_thread, NULL) == 0);

    /* 1. Client receives ICCCM §2.8 MANAGER announcement & initial Dark + 96 DPI before READY. */
    XEvent ev;
    assert(wait_for_event_type(obs, ClientMessage, root, a_mgr, 5000, &ev));
    assert((Atom)ev.xclient.data.l[1] == a_sel);
    Window owner = (Window)ev.xclient.data.l[2];
    assert(owner != None && XGetSelectionOwner(obs, a_sel) == owner);
    for (int i = 0; i < 200 && access(ready_path, F_OK) != 0; ++i)
        usleep(5000);
    assert(access(ready_path, F_OK) == 0);
    /* A program can look for the names of the window manager without making them. */
    assert(XInternAtom(obs, "WM_PROTOCOLS", True) != None && XInternAtom(obs, "WM_DELETE_WINDOW", True) != None);

    struct parsed_xsettings st;
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 1U && st.n_settings == 5U);
    assert(st.has_dark && st.prefer_dark == 1 && st.has_theme && strcmp(st.theme, "Adwaita-dark") == 0);
    assert(st.has_xft_dpi && st.xft_dpi == 98304 && st.unscaled_dpi == 98304 && st.window_scale == 1);

    char rm[1024];
    read_resource_manager(obs, root, rm, sizeof(rm));
    assert(strcmp(rm, "*customization: -color\nXcursor.size: 24\nXft.dpi: 96\n") == 0);

    /* Subscribe to PropertyNotify on the XSETTINGS manager window just like GTK 3 does. */
    XSelectInput(obs, owner, PropertyChangeMask);
    XSync(obs, False);

    /* 2. Live Dark -> Light toggle delivers PropertyNotify & increments serial to 2 (DPI serial stays 1). */
    write_look_digit(look_path, '2');
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 2U && st.prefer_dark == 0 && strcmp(st.theme, "Adwaita") == 0);
    assert(st.dark_serial == 2U && st.theme_serial == 2U && st.xft_dpi_serial == 1U);

    /* 3. Live scale change 1.0x -> 1.75x (4K): updates Xft/DPI=172032, UnscaledDPI=172032, ws=1 & RESOURCE_MANAGER. */
    write_file_bytes(scale_path, "1.75\n", 5);
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 3U && st.xft_dpi == 172032 && st.unscaled_dpi == 172032 && st.window_scale == 1);
    assert(st.xft_dpi_serial == 3U && st.theme_serial == 2U);
    read_resource_manager(obs, root, rm, sizeof(rm));
    assert(strcmp(rm, "*customization: -color\nXcursor.size: 24\nXft.dpi: 168\n") == 0);

    /* 4. Live scale change 1.75x -> 2.0x: updates Xft/DPI=196608, UnscaledDPI=98304, ws=2 & RESOURCE_MANAGER=192. */
    write_file_bytes(scale_path, "2.0\n", 4);
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 4U && st.xft_dpi == 196608 && st.unscaled_dpi == 98304 && st.window_scale == 2);
    read_resource_manager(obs, root, rm, sizeof(rm));
    assert(strcmp(rm, "*customization: -color\nXcursor.size: 24\nXft.dpi: 192\n") == 0);

    /* 5. Writing unchanged theme/scale or invalid values must be a no-op (serial stays 4). */
    write_look_digit(look_path, '2');
    write_look_digit(look_path, '0');
    write_file_bytes(scale_path, "2.0\n", 4);
    write_file_bytes(scale_path, "99999\n", 6);
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 250, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 4U && st.prefer_dark == 0 && st.xft_dpi == 196608);

    /* 6. Another manager taking _XSETTINGS_S0 causes bridge to yield via SelectionClear. */
    Window rival = XCreateSimpleWindow(obs, root, 0, 0, 1, 1, 0, 0, 0);
    XSetSelectionOwner(obs, a_sel, rival, CurrentTime);
    XSync(obs, False);
    usleep(80000);
    write_look_digit(look_path, '1');
    write_file_bytes(scale_path, "1.0\n", 4);
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 250, &ev));
    XDestroyWindow(obs, rival);
    XSync(obs, False);

    atomic_store(&g_stop_bridge, 1);
    assert(pthread_join(th, NULL) == 0);
    assert(unsetenv("WINEPREFIX") == 0);
    XCloseDisplay(obs);
    puts("PASS live X11 XSETTINGS + HiDPI scale + RESOURCE_MANAGER + idempotency + SelectionClear");
}

static void test_snapshot_restore_and_user_overrides(const char *tmp_dir) {
    char home_dir[PATH_MAX];
    char xres_path[PATH_MAX + 32];
    char cfg_home[PATH_MAX];
    char gtk3_dir[PATH_MAX + 32];
    char ini_path[PATH_MAX + 64];
    char dconf_dir[PATH_MAX + 32];
    char dconf_path[PATH_MAX + 64];
    char wine_pfx[PATH_MAX + 32];
    char wine_user_reg[PATH_MAX + 64];
    snprintf(home_dir, sizeof(home_dir), "%s/home2", tmp_dir);
    snprintf(xres_path, sizeof(xres_path), "%s/.Xresources", home_dir);
    snprintf(cfg_home, sizeof(cfg_home), "%s/cfg2", tmp_dir);
    snprintf(gtk3_dir, sizeof(gtk3_dir), "%s/gtk-3.0", cfg_home);
    snprintf(ini_path, sizeof(ini_path), "%s/settings.ini", gtk3_dir);
    snprintf(dconf_dir, sizeof(dconf_dir), "%s/dconf", cfg_home);
    snprintf(dconf_path, sizeof(dconf_path), "%s/user", dconf_dir);
    snprintf(wine_pfx, sizeof(wine_pfx), "%s/wine_pfx", tmp_dir);
    snprintf(wine_user_reg, sizeof(wine_user_reg), "%s/user.reg", wine_pfx);
    assert(mkdir(home_dir, 0755) == 0);
    assert(mkdir(cfg_home, 0755) == 0);
    assert(mkdir(gtk3_dir, 0755) == 0);
    assert(mkdir(dconf_dir, 0755) == 0);
    assert(mkdir(wine_pfx, 0755) == 0);
    const char *seed_reg =
        "WINE REGISTRY Version 2\n\n[Control Panel\\\\Desktop] 1735123456\n\"FontSmoothing\"=\"2\"\n";
    write_file_bytes(wine_user_reg, seed_reg, strlen(seed_reg));

    /* Part A: Snapshot restore via HC_CLOCK(0, 2) + HC_CLOCK(0, 3) + SIGHUP wake (1080p Dark -> 4K Light). */
    assert(unsetenv("CRANOS_TEST_LOOK") == 0);
    assert(unsetenv("CRANOS_TEST_SCALE") == 0);
    assert(unsetenv("CRANOS_X11_READY") == 0);
    assert(setenv("XDG_CONFIG_HOME", cfg_home, 1) == 0);
    assert(setenv("HOME", home_dir, 1) == 0);
    assert(setenv("WINEPREFIX", wine_pfx, 1) == 0);
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_DARK);
    atomic_store(&g_host_scale, 120U); /* 1.0x (1080p) */
    atomic_store(&g_stop_bridge, 0);
    atomic_store(&g_wake_bridge, 0);

    Display *obs = XOpenDisplay(NULL);
    assert(obs != NULL);
    Window root = DefaultRootWindow(obs);
    Atom a_sel = XInternAtom(obs, "_XSETTINGS_S0", False);
    Atom a_prop = XInternAtom(obs, "_XSETTINGS_SETTINGS", False);
    Atom a_mgr = XInternAtom(obs, "MANAGER", False);
    XDeleteProperty(obs, root, XA_RESOURCE_MANAGER);
    XSelectInput(obs, root, StructureNotifyMask);
    XSync(obs, False);

    pthread_t th;
    assert(pthread_create(&th, NULL, bridge_thread, NULL) == 0);

    XEvent ev;
    assert(wait_for_event_type(obs, ClientMessage, root, a_mgr, 5000, &ev));
    assert((Atom)ev.xclient.data.l[1] == a_sel);
    Window owner = (Window)ev.xclient.data.l[2];
    assert(owner != None && XGetSelectionOwner(obs, a_sel) == owner);
    struct parsed_xsettings st;
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 1U && st.prefer_dark == 1 && strcmp(st.theme, "Adwaita-dark") == 0);
    assert(st.has_xft_dpi && st.xft_dpi == 98304 && st.unscaled_dpi == 98304 && st.window_scale == 1);
    {
        char *reg = NULL;
        size_t rlen = 0;
        assert(wine_sync_read_file(wine_user_reg, &reg, &rlen, NULL));
        char *z = malloc(rlen + 1U);
        assert(z != NULL);
        memcpy(z, reg, rlen);
        z[rlen] = '\0';
        assert(strstr(z, "\"AppsUseLightTheme\"=dword:00000000") != NULL);
        assert(strstr(z, "\"LogPixels\"=dword:00000060") != NULL);
        free(z);
        free(reg);
    }

    XSelectInput(obs, owner, PropertyChangeMask);
    XSync(obs, False);

    /* Container saved on 1080p Dark laptop, restored on 4K Light monitor (scale_120=210 -> 168 DPI). */
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_LIGHT);
    atomic_store(&g_host_scale, 210U);
    atomic_store(&g_wake_bridge, 1);
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 2U && st.prefer_dark == 0 && strcmp(st.theme, "Adwaita") == 0);
    assert(st.xft_dpi == 172032 && st.unscaled_dpi == 172032 && st.window_scale == 1);
    char rm[256];
    read_resource_manager(obs, root, rm, sizeof(rm));
    assert(strcmp(rm, "Xft.dpi: 168\n") == 0);
    {
        char *reg = NULL;
        size_t rlen = 0;
        assert(wine_sync_read_file(wine_user_reg, &reg, &rlen, NULL));
        char *z = malloc(rlen + 1U);
        assert(z != NULL);
        memcpy(z, reg, rlen);
        z[rlen] = '\0';
        assert(strstr(z, "\"AppsUseLightTheme\"=dword:00000001") != NULL);
        assert(strstr(z, "\"LogPixels\"=dword:000000a8") != NULL);
        free(z);
        free(reg);
    }

    /* Part B: Explicit user overrides (`settings.ini` gtk-theme-name + gtk-xft-dpi, `.Xresources`, `dconf/user`). */
    const char *ini = "[Settings]\ngtk-theme-name=Adwaita\ngtk-xft-dpi=147456\n";
    write_file_bytes(ini_path, ini, strlen(ini));
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 3U && st.prefer_dark == 0 && strcmp(st.theme, "Adwaita") == 0);
    assert(st.xft_dpi == 147456 && st.unscaled_dpi == 147456 && st.window_scale == 1);
    read_resource_manager(obs, root, rm, sizeof(rm));
    assert(strcmp(rm, "Xft.dpi: 144\n") == 0);

    /* Desktop toggles to Dark + 2.0x, but user's settings.ini stays authoritative (no PropertyNotify). */
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_DARK);
    atomic_store(&g_host_scale, 240U);
    atomic_store(&g_wake_bridge, 1);
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 250, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 3U && strcmp(st.theme, "Adwaita") == 0 && st.xft_dpi == 147456);

    /* Seed dconf/user (`Mine`) + ~/.Xresources (`Xft.dpi: 120`), then remove settings.ini -> single transition. */
    unsigned char gvdb[512];
    size_t glen = build_tree_gvdb(gvdb, sizeof(gvdb), "/org/gnome/desktop/interface/", "gtk-theme", "Mine");
    write_file_bytes(dconf_path, gvdb, glen);
    const char *xres = "! User DPI override\nXft.dpi: 120\n";
    write_file_bytes(xres_path, xres, strlen(xres));
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 200, &ev));
    assert(unlink(ini_path) == 0);
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 4U && st.prefer_dark == 0 && strcmp(st.theme, "Mine") == 0);
    assert(st.xft_dpi == 122880 && st.unscaled_dpi == 122880 && st.window_scale == 1);
    read_resource_manager(obs, root, rm, sizeof(rm));
    assert(strcmp(rm, "Xft.dpi: 120\n") == 0);

    atomic_store(&g_stop_bridge, 1);
    assert(pthread_join(th, NULL) == 0);
    assert(unsetenv("WINEPREFIX") == 0);
    XCloseDisplay(obs);
    puts("PASS snapshot-restore HiDPI/theme wake and $HOME settings.ini / .Xresources / dconf overrides");
}

static void test_preexisting_owner_not_stolen(void) {
    assert(unsetenv("CRANOS_TEST_LOOK") == 0);
    assert(unsetenv("CRANOS_TEST_SCALE") == 0);
    assert(unsetenv("CRANOS_X11_READY") == 0);
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_DARK);
    atomic_store(&g_host_scale, 210U);
    atomic_store(&g_stop_bridge, 0);
    atomic_store(&g_wake_bridge, 0);

    Display *obs = XOpenDisplay(NULL);
    assert(obs != NULL);
    Window root = DefaultRootWindow(obs);
    Atom a_sel = XInternAtom(obs, "_XSETTINGS_S0", False);
    const char *keep_rm = "Xft.dpi: 111\n";
    XChangeProperty(obs, root, XA_RESOURCE_MANAGER, XA_STRING, 8, PropModeReplace,
                    (const unsigned char *)keep_rm, (int)strlen(keep_rm));
    Window existing = XCreateSimpleWindow(obs, root, 0, 0, 1, 1, 0, 0, 0);
    XSetSelectionOwner(obs, a_sel, existing, CurrentTime);
    XSync(obs, False);
    assert(XGetSelectionOwner(obs, a_sel) == existing);

    pthread_t th;
    assert(pthread_create(&th, NULL, bridge_thread, NULL) == 0);
    usleep(150000);
    assert(XGetSelectionOwner(obs, a_sel) == existing);
    char rm[128];
    read_resource_manager(obs, root, rm, sizeof(rm));
    assert(strcmp(rm, "Xft.dpi: 111\n") == 0);

    atomic_store(&g_stop_bridge, 1);
    assert(pthread_join(th, NULL) == 0);
    XDestroyWindow(obs, existing);
    XCloseDisplay(obs);
    puts("PASS pre-existing _XSETTINGS_S0 manager and RESOURCE_MANAGER are never stolen");
}

int main(void) {
    test_wire_and_resolvers();
    char tmpl[] = "/tmp/cranos-xsettings-XXXXXX";
    char *dir = mkdtemp(tmpl);
    assert(dir != NULL);
    test_live_x11_lifecycle(dir);
    test_snapshot_restore_and_user_overrides(dir);
    test_preexisting_owner_not_stolen();
    return 0;
}
