/* Host/Xvfb test for freedesktop XSETTINGS 0.5 manager in the CranOS X11 guest bridge.
 *
 * Verifies:
 * 1. Exact little-endian wire encoding (header, serial, padded integer/string records, overflow bounds).
 * 2. GVDB user dconf parser (flat + prefix-tree + cyclic/malformed safety) and INI/keyfile overrides.
 * 3. Live X11/Xvfb integration with `run_x11`:
 *    - `_XSETTINGS_S0` selection ownership + ICCCM §2.8 `MANAGER` ClientMessage on startup;
 *    - Live Dark <-> Light updates via `/tools/look` (`CRANOS_TEST_LOOK`) + `PropertyNotify` delivery;
 *    - Strict idempotency on unchanged/invalid theme writes (`serial` does not advance);
 *    - Immediate kept-memory snapshot restore (`SIGHUP` + `HC_CLOCK(0, 2)`) theme refresh;
 *    - Explicit `$XDG_CONFIG_HOME` user overrides (`gtk-3.0/settings.ini` and `dconf/user`) preserved
 *      across desktop Dark <-> Light toggles;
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
static atomic_int g_stop_bridge = 0;
static atomic_int g_wake_bridge = 0;

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)ptr;
    (void)stride;
    if (op == HC_CLOCK && dims == CLOCK_ASKS_LOOK)
        return (uint64_t)atomic_load(&g_host_look);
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
    /* Verify 4-byte padding across all string length remainders mod 4 (0, 1, 2, 3). */
    const char *themes[] = {"Adwaita-dark", "A", "AB", "Adwaita"};
    for (size_t i = 0; i < sizeof(themes) / sizeof(themes[0]); ++i) {
        struct x11_xsettings_values v = {
            .has_theme = 1,
            .has_prefer_dark = 1,
            .prefer_dark = (i % 2 == 0) ? 1 : 0,
        };
        snprintf(v.theme_name, sizeof(v.theme_name), "%s", themes[i]);
        unsigned char wire[X11_XSETTINGS_MAX_WIRE];
        memset(wire, 0xaa, sizeof(wire));
        size_t len = x11_xsettings_encode((uint32_t)(i + 10), &v, (uint32_t)(i + 7),
                                           (uint32_t)(i + 10), wire, sizeof(wire));
        assert(len > 12U && (len & 3U) == 0);
        struct parsed_xsettings parsed;
        decode_wire(wire, len, &parsed);
        assert(parsed.byte_order == 0);
        assert(parsed.serial == (uint32_t)(i + 10));
        assert(parsed.n_settings == 2U);
        assert(parsed.has_dark && parsed.prefer_dark == v.prefer_dark && parsed.dark_serial == (uint32_t)(i + 10));
        assert(parsed.has_theme && strcmp(parsed.theme, themes[i]) == 0 && parsed.theme_serial == (uint32_t)(i + 7));
        /* Buffer too small fails closed with 0. */
        assert(x11_xsettings_encode(1, &v, 1, 1, wire, len - 1) == 0);
    }

    /* Verify GVDB lookup for flat, prefix-tree, and cyclic/malformed inputs. */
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

    /* Resolution precedence checks. */
    struct x11_xsettings_values r;
    assert(!x11_xsettings_resolve(X11_XSETTINGS_LOOK_UNKNOWN, NULL, &r));
    assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_DARK, NULL, &r));
    assert(r.prefer_dark == 1 && strcmp(r.theme_name, "Adwaita-dark") == 0);
    assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_LIGHT, NULL, &r));
    assert(r.prefer_dark == 0 && strcmp(r.theme_name, "Adwaita") == 0);

    struct x11_user_theme_choice own_theme = {.has_theme = 1};
    snprintf(own_theme.theme_name, sizeof(own_theme.theme_name), "Adwaita");
    assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_DARK, &own_theme, &r));
    assert(r.prefer_dark == 0 && strcmp(r.theme_name, "Adwaita") == 0);

    struct x11_user_theme_choice own_scheme = {.scheme = X11_XSETTINGS_LOOK_LIGHT};
    assert(x11_xsettings_resolve(X11_XSETTINGS_LOOK_DARK, &own_scheme, &r));
    assert(r.prefer_dark == 0 && strcmp(r.theme_name, "Adwaita") == 0);

    puts("PASS xsettings wire encoding, padding, GVDB parser, and override resolution");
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
    char ready_path[PATH_MAX];
    char cfg_home[PATH_MAX];
    snprintf(look_path, sizeof(look_path), "%s/look", tmp_dir);
    snprintf(ready_path, sizeof(ready_path), "%s/ready", tmp_dir);
    snprintf(cfg_home, sizeof(cfg_home), "%s/cfg", tmp_dir);
    assert(mkdir(cfg_home, 0755) == 0);
    write_look_digit(look_path, '1'); /* Initial: Dark */
    (void)unlink(ready_path);

    assert(setenv("CRANOS_TEST_LOOK", look_path, 1) == 0);
    assert(setenv("CRANOS_X11_READY", ready_path, 1) == 0);
    assert(setenv("XDG_CONFIG_HOME", cfg_home, 1) == 0);
    atomic_store(&g_stop_bridge, 0);
    atomic_store(&g_wake_bridge, 0);
    atomic_store(&g_host_look, 0);

    Display *obs = XOpenDisplay(NULL);
    assert(obs != NULL);
    Window root = DefaultRootWindow(obs);
    Atom a_sel = XInternAtom(obs, "_XSETTINGS_S0", False);
    Atom a_prop = XInternAtom(obs, "_XSETTINGS_SETTINGS", False);
    Atom a_mgr = XInternAtom(obs, "MANAGER", False);
    XSelectInput(obs, root, StructureNotifyMask);
    XSync(obs, False);

    pthread_t th;
    assert(pthread_create(&th, NULL, bridge_thread, NULL) == 0);

    /* 1. Client receives ICCCM §2.8 MANAGER announcement & initial Dark settings before READY. */
    XEvent ev;
    assert(wait_for_event_type(obs, ClientMessage, root, a_mgr, 5000, &ev));
    assert((Atom)ev.xclient.data.l[1] == a_sel);
    Window owner = (Window)ev.xclient.data.l[2];
    assert(owner != None && XGetSelectionOwner(obs, a_sel) == owner);
    for (int i = 0; i < 200 && access(ready_path, F_OK) != 0; ++i)
        usleep(5000);
    assert(access(ready_path, F_OK) == 0);

    struct parsed_xsettings st;
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 1U && st.has_dark && st.prefer_dark == 1 && st.has_theme &&
           strcmp(st.theme, "Adwaita-dark") == 0);

    /* Subscribe to PropertyNotify on the XSETTINGS manager window just like GTK 3 does. */
    XSelectInput(obs, owner, PropertyChangeMask);
    XSync(obs, False);

    /* 2. Live Dark -> Light toggle delivers PropertyNotify & increments serial to 2. */
    write_look_digit(look_path, '2');
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 2U && st.prefer_dark == 0 && strcmp(st.theme, "Adwaita") == 0);

    /* 3. Writing unchanged theme ('2') or invalid ('0') must be a no-op (no PropertyNotify, serial stays 2). */
    write_look_digit(look_path, '2');
    write_look_digit(look_path, '0');
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 250, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 2U && st.prefer_dark == 0 && strcmp(st.theme, "Adwaita") == 0);

    /* 4. Live Light -> Dark toggle delivers PropertyNotify & increments serial to 3. */
    write_look_digit(look_path, '1');
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 3U && st.prefer_dark == 1 && strcmp(st.theme, "Adwaita-dark") == 0);

    /* 5. Another manager taking _XSETTINGS_S0 causes bridge to yield via SelectionClear. */
    Window rival = XCreateSimpleWindow(obs, root, 0, 0, 1, 1, 0, 0, 0);
    XSetSelectionOwner(obs, a_sel, rival, CurrentTime);
    XSync(obs, False);
    usleep(80000);
    write_look_digit(look_path, '2');
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 250, &ev));
    XDestroyWindow(obs, rival);
    XSync(obs, False);

    atomic_store(&g_stop_bridge, 1);
    assert(pthread_join(th, NULL) == 0);
    XCloseDisplay(obs);
    puts("PASS live X11 XSETTINGS manager, PropertyNotify updates, idempotency, and SelectionClear");
}

static void test_snapshot_restore_and_user_overrides(const char *tmp_dir) {
    char cfg_home[PATH_MAX];
    char gtk3_dir[PATH_MAX + 32];
    char ini_path[PATH_MAX + 64];
    char dconf_dir[PATH_MAX + 32];
    char dconf_path[PATH_MAX + 64];
    snprintf(cfg_home, sizeof(cfg_home), "%s/cfg2", tmp_dir);
    snprintf(gtk3_dir, sizeof(gtk3_dir), "%s/gtk-3.0", cfg_home);
    snprintf(ini_path, sizeof(ini_path), "%s/settings.ini", gtk3_dir);
    snprintf(dconf_dir, sizeof(dconf_dir), "%s/dconf", cfg_home);
    snprintf(dconf_path, sizeof(dconf_path), "%s/user", dconf_dir);
    assert(mkdir(cfg_home, 0755) == 0);
    assert(mkdir(gtk3_dir, 0755) == 0);
    assert(mkdir(dconf_dir, 0755) == 0);

    /* Part A: Snapshot restore via HC_CLOCK(0, 2) + SIGHUP wake updates immediately. */
    assert(unsetenv("CRANOS_TEST_LOOK") == 0);
    assert(unsetenv("CRANOS_X11_READY") == 0);
    assert(setenv("XDG_CONFIG_HOME", cfg_home, 1) == 0);
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_DARK);
    atomic_store(&g_stop_bridge, 0);
    atomic_store(&g_wake_bridge, 0);

    Display *obs = XOpenDisplay(NULL);
    assert(obs != NULL);
    Window root = DefaultRootWindow(obs);
    Atom a_sel = XInternAtom(obs, "_XSETTINGS_S0", False);
    Atom a_prop = XInternAtom(obs, "_XSETTINGS_SETTINGS", False);
    Atom a_mgr = XInternAtom(obs, "MANAGER", False);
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

    XSelectInput(obs, owner, PropertyChangeMask);
    XSync(obs, False);

    /* Desktop switched to Light while container was asleep; wake fires g_force_present. */
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_LIGHT);
    atomic_store(&g_wake_bridge, 1);
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 2U && st.prefer_dark == 0 && strcmp(st.theme, "Adwaita") == 0);

    /* Part B: Explicit user override in `$XDG_CONFIG_HOME/gtk-3.0/settings.ini` stays across Dark toggle. */
    const char *ini = "[Settings]\ngtk-theme-name=Adwaita\n";
    write_file_bytes(ini_path, ini, strlen(ini));
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_DARK);
    atomic_store(&g_wake_bridge, 1);
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 250, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 2U && st.prefer_dark == 0 && strcmp(st.theme, "Adwaita") == 0);

    /* Write dconf/user (`Mine`) while settings.ini is still present (`settings.ini` keeps precedence),
     * then remove settings.ini -> single clean transition to dconf override `Mine` (serial 3). */
    unsigned char gvdb[512];
    size_t glen = build_tree_gvdb(gvdb, sizeof(gvdb), "/org/gnome/desktop/interface/", "gtk-theme", "Mine");
    write_file_bytes(dconf_path, gvdb, glen);
    assert(!wait_for_event_type(obs, PropertyNotify, owner, a_prop, 200, &ev));
    assert(unlink(ini_path) == 0);
    assert(wait_for_event_type(obs, PropertyNotify, owner, a_prop, 3000, &ev));
    read_xsettings_prop(obs, owner, &st);
    assert(st.serial == 3U && st.prefer_dark == 0 && strcmp(st.theme, "Mine") == 0);

    atomic_store(&g_stop_bridge, 1);
    assert(pthread_join(th, NULL) == 0);
    XCloseDisplay(obs);
    puts("PASS snapshot-restore XSETTINGS wake and $HOME settings.ini / dconf override preservation");
}

static void test_preexisting_owner_not_stolen(void) {
    assert(unsetenv("CRANOS_TEST_LOOK") == 0);
    assert(unsetenv("CRANOS_X11_READY") == 0);
    atomic_store(&g_host_look, X11_XSETTINGS_LOOK_DARK);
    atomic_store(&g_stop_bridge, 0);
    atomic_store(&g_wake_bridge, 0);

    Display *obs = XOpenDisplay(NULL);
    assert(obs != NULL);
    Window root = DefaultRootWindow(obs);
    Atom a_sel = XInternAtom(obs, "_XSETTINGS_S0", False);
    Window existing = XCreateSimpleWindow(obs, root, 0, 0, 1, 1, 0, 0, 0);
    XSetSelectionOwner(obs, a_sel, existing, CurrentTime);
    XSync(obs, False);
    assert(XGetSelectionOwner(obs, a_sel) == existing);

    pthread_t th;
    assert(pthread_create(&th, NULL, bridge_thread, NULL) == 0);
    usleep(150000);
    assert(XGetSelectionOwner(obs, a_sel) == existing);

    atomic_store(&g_stop_bridge, 1);
    assert(pthread_join(th, NULL) == 0);
    XDestroyWindow(obs, existing);
    XCloseDisplay(obs);
    puts("PASS pre-existing _XSETTINGS_S0 manager is never stolen");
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
