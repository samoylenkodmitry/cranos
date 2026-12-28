/* Freedesktop XSETTINGS 0.5 manager for the CranOS X11 guest display bridge.
 *
 * Owns `_XSETTINGS_S<screen>` (ICCCM §2.8 manager selection) on an unmapped helper window and
 * publishes little-endian `_XSETTINGS_SETTINGS` carrying `Gtk/ApplicationPreferDarkTheme` and
 * `Net/ThemeName` so X11 GTK 3 applications follow CranOS Dark/Light theme at startup, on live
 * toggle, and immediately after kept-memory snapshot restore — while preserving explicit user
 * theme choices in `$XDG_CONFIG_HOME` (`gtk-3.0/settings.ini`, `dconf/user`, or GSettings keyfile)
 * and leaving `Gtk/DecorationLayout` unset so `#555` no-button defaults stay intact. */
#pragma once

#include <X11/Xlib.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>
#include "idle_wait.h"

#define X11_XSETTINGS_LOOK_UNKNOWN 0U
#define X11_XSETTINGS_LOOK_DARK    1U
#define X11_XSETTINGS_LOOK_LIGHT   2U

#define X11_XSETTINGS_TYPE_INT    0U
#define X11_XSETTINGS_TYPE_STRING 1U
#define X11_XSETTINGS_TYPE_COLOR  2U

#define X11_XSETTINGS_MAX_THEME 128U
#define X11_XSETTINGS_MAX_WIRE  512U
#define X11_XSETTINGS_GVDB_MAX  (2U * 1024U * 1024U)

struct x11_xsettings_values {
    int has_theme;
    char theme_name[X11_XSETTINGS_MAX_THEME];
    int has_prefer_dark;
    int prefer_dark;
};

struct x11_xsettings {
    Display *d;
    Window root;
    Window win;
    Atom a_selection;
    Atom a_settings;
    Atom a_manager;
    int owned;
    int has_published;
    uint32_t serial;
    uint32_t theme_serial;
    uint32_t prefer_dark_serial;
    unsigned last_look;
    struct x11_xsettings_values current;
    char look_path[PATH_MAX];
    int use_test_look;
    int inotify_fd;
    int look_wd;
    int gtk3_wd;
    int dconf_wd;
    int keyfile_wd;
    uint64_t fallback_ms;
};

static inline void x11_xsettings_put_u16_le(unsigned char *p, uint16_t v) {
    p[0] = (unsigned char)(v & 0xffU);
    p[1] = (unsigned char)((v >> 8) & 0xffU);
}

static inline void x11_xsettings_put_u32_le(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xffU);
    p[1] = (unsigned char)((v >> 8) & 0xffU);
    p[2] = (unsigned char)((v >> 16) & 0xffU);
    p[3] = (unsigned char)((v >> 24) & 0xffU);
}

static inline uint16_t x11_xsettings_get_u16_le(const unsigned char *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t x11_xsettings_get_u32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline size_t x11_xsettings_pad4(size_t n) {
    return (4U - (n & 3U)) & 3U;
}

static inline int x11_xsettings_values_equal(const struct x11_xsettings_values *a,
                                             const struct x11_xsettings_values *b) {
    if (a->has_theme != b->has_theme || a->has_prefer_dark != b->has_prefer_dark)
        return 0;
    if (a->has_prefer_dark && a->prefer_dark != b->prefer_dark)
        return 0;
    if (a->has_theme && strcmp(a->theme_name, b->theme_name) != 0)
        return 0;
    return 1;
}

static inline int x11_xsettings_append_int(unsigned char *out, size_t cap, size_t *off,
                                           const char *name, uint32_t last_serial, int32_t value) {
    size_t nlen = strlen(name);
    size_t npad = x11_xsettings_pad4(nlen);
    size_t need = 4U + nlen + npad + 4U + 4U;
    if (nlen > 0xffffU || *off > cap || need > cap - *off)
        return 0;
    unsigned char *p = out + *off;
    p[0] = (unsigned char)X11_XSETTINGS_TYPE_INT;
    p[1] = 0;
    x11_xsettings_put_u16_le(p + 2, (uint16_t)nlen);
    memcpy(p + 4, name, nlen);
    if (npad)
        memset(p + 4 + nlen, 0, npad);
    size_t voff = 4U + nlen + npad;
    x11_xsettings_put_u32_le(p + voff, last_serial);
    x11_xsettings_put_u32_le(p + voff + 4U, (uint32_t)value);
    *off += need;
    return 1;
}

static inline int x11_xsettings_append_string(unsigned char *out, size_t cap, size_t *off,
                                              const char *name, uint32_t last_serial, const char *value) {
    size_t nlen = strlen(name);
    size_t npad = x11_xsettings_pad4(nlen);
    size_t vlen = strlen(value);
    size_t vpad = x11_xsettings_pad4(vlen);
    size_t need = 4U + nlen + npad + 4U + 4U + vlen + vpad;
    if (nlen > 0xffffU || vlen > 0xffffffffU || *off > cap || need > cap - *off)
        return 0;
    unsigned char *p = out + *off;
    p[0] = (unsigned char)X11_XSETTINGS_TYPE_STRING;
    p[1] = 0;
    x11_xsettings_put_u16_le(p + 2, (uint16_t)nlen);
    memcpy(p + 4, name, nlen);
    if (npad)
        memset(p + 4 + nlen, 0, npad);
    size_t voff = 4U + nlen + npad;
    x11_xsettings_put_u32_le(p + voff, last_serial);
    x11_xsettings_put_u32_le(p + voff + 4U, (uint32_t)vlen);
    if (vlen)
        memcpy(p + voff + 8U, value, vlen);
    if (vpad)
        memset(p + voff + 8U + vlen, 0, vpad);
    *off += need;
    return 1;
}

/* Encodes `values` into freedesktop XSETTINGS 0.5 little-endian binary wire format.
 * Returns total encoded bytes (multiple of 4), or 0 on overflow. */
static inline size_t x11_xsettings_encode(uint32_t serial,
                                          const struct x11_xsettings_values *values,
                                          uint32_t theme_serial,
                                          uint32_t prefer_dark_serial,
                                          unsigned char *out,
                                          size_t cap) {
    if (!values || !out || cap < 12U)
        return 0;
    uint32_t count = (values->has_prefer_dark ? 1U : 0U) + (values->has_theme ? 1U : 0U);
    out[0] = 0; /* LSBFirst */
    out[1] = 0;
    out[2] = 0;
    out[3] = 0;
    x11_xsettings_put_u32_le(out + 4, serial);
    x11_xsettings_put_u32_le(out + 8, count);
    size_t off = 12U;
    if (values->has_prefer_dark) {
        if (!x11_xsettings_append_int(out, cap, &off, "Gtk/ApplicationPreferDarkTheme",
                                      prefer_dark_serial, values->prefer_dark ? 1 : 0))
            return 0;
    }
    if (values->has_theme) {
        if (!x11_xsettings_append_string(out, cap, &off, "Net/ThemeName",
                                         theme_serial, values->theme_name))
            return 0;
    }
    return off;
}

static inline char *x11_xsettings_trim(char *s) {
    while (*s && isspace((unsigned char)*s))
        ++s;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1]))
        s[--len] = '\0';
    return s;
}

static inline void x11_xsettings_unquote(char *s) {
    size_t len = strlen(s);
    if (len >= 2 && ((s[0] == '\'' && s[len - 1] == '\'') || (s[0] == '"' && s[len - 1] == '"'))) {
        memmove(s, s + 1, len - 2);
        s[len - 2] = '\0';
    }
}

static inline int x11_xsettings_parse_bool(const char *s, int *out) {
    if (!strcmp(s, "1") || !strcasecmp(s, "true") || !strcasecmp(s, "yes")) {
        *out = 1;
        return 1;
    }
    if (!strcmp(s, "0") || !strcasecmp(s, "false") || !strcasecmp(s, "no")) {
        *out = 0;
        return 1;
    }
    return 0;
}

static inline int x11_xsettings_theme_is_dark_name(const char *theme) {
    size_t len = strlen(theme);
    return len >= 5 && strcasecmp(theme + len - 5, "-dark") == 0;
}

/* Reconstructs a GVDB item's full key path by walking its parent chain (supports both flat
 * single-entry tables and multi-level prefix trees written by `dconf`). */
static inline int x11_gvdb_item_path(const unsigned char *buf, size_t size,
                                     size_t items_off, size_t n_items, uint32_t idx,
                                     char *out, size_t out_cap) {
    uint32_t chain[16];
    size_t depth = 0;
    uint32_t cur = idx;
    while (cur != 0xffffffffU) {
        if (cur >= n_items || depth >= 16U)
            return 0;
        for (size_t k = 0; k < depth; ++k) {
            if (chain[k] == cur)
                return 0; /* Reject cyclic malformed files. */
        }
        chain[depth++] = cur;
        cur = x11_xsettings_get_u32_le(buf + items_off + (size_t)cur * 24U + 4U);
    }
    size_t pos = 0;
    for (size_t d = depth; d-- > 0;) {
        const unsigned char *it = buf + items_off + (size_t)chain[d] * 24U;
        uint32_t ks = x11_xsettings_get_u32_le(it + 8U);
        uint16_t klen = x11_xsettings_get_u16_le(it + 12U);
        if ((uint64_t)ks + (uint64_t)klen > (uint64_t)size)
            return 0;
        if (pos + klen + 1U > out_cap)
            return 0;
        if (klen)
            memcpy(out + pos, buf + ks, klen);
        pos += klen;
    }
    out[pos] = '\0';
    return 1;
}

/* Pure C, bounds-checked read-only lookup of a GVariant string ('s') key inside a GVDB buffer. */
static inline int x11_gvdb_lookup_string_buf(const unsigned char *buf, size_t size,
                                             const char *wanted_key,
                                             char *out, size_t out_cap) {
    if (!buf || size < 24U || !wanted_key || !out || out_cap == 0)
        return 0;
    uint32_t sig0 = x11_xsettings_get_u32_le(buf + 0U);
    uint32_t sig1 = x11_xsettings_get_u32_le(buf + 4U);
    uint32_t ver = x11_xsettings_get_u32_le(buf + 8U);
    uint32_t root_start = x11_xsettings_get_u32_le(buf + 16U);
    uint32_t root_end = x11_xsettings_get_u32_le(buf + 20U);
    if (sig0 != 0x72615647U || sig1 != 0x746e6169U || ver != 0U)
        return 0;
    if (root_start < 24U || root_end > size || root_end < root_start || root_end - root_start < 8U)
        return 0;
    uint32_t n_bloom = x11_xsettings_get_u32_le(buf + root_start) & 0x07ffffffU;
    uint32_t n_buck = x11_xsettings_get_u32_le(buf + root_start + 4U) & 0x07ffffffU;
    uint64_t items_off64 = (uint64_t)root_start + 8ULL + 4ULL * n_bloom + 4ULL * n_buck;
    if (items_off64 > (uint64_t)root_end)
        return 0;
    size_t items_off = (size_t)items_off64;
    size_t n_items = ((size_t)root_end - items_off) / 24U;
    if (n_items > 16384U)
        n_items = 16384U;

    char path[256];
    for (size_t i = 0; i < n_items; ++i) {
        const unsigned char *it = buf + items_off + i * 24U;
        if (it[14] != (unsigned char)'v')
            continue;
        if (!x11_gvdb_item_path(buf, size, items_off, n_items, (uint32_t)i, path, sizeof(path)))
            continue;
        if (strcmp(path, wanted_key) != 0)
            continue;
        uint32_t vs = x11_xsettings_get_u32_le(it + 16U);
        uint32_t ve = x11_xsettings_get_u32_le(it + 20U);
        if (ve < vs || ve > size || ve - vs < 3U)
            return 0;
        /* GVariant variant-boxed string: `<bytes>\0\0s`. */
        if (buf[ve - 1U] != (unsigned char)'s' || buf[ve - 2U] != 0 || buf[ve - 3U] != 0)
            return 0;
        size_t slen = (size_t)(ve - vs) - 3U;
        if (slen == 0 || slen >= out_cap || memchr(buf + vs, '\0', slen) != NULL)
            return 0;
        memcpy(out, buf + vs, slen);
        out[slen] = '\0';
        return 1;
    }
    return 0;
}

static inline int x11_gvdb_read_file(const char *path, unsigned char **out_buf, size_t *out_size) {
    *out_buf = NULL;
    *out_size = 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24 ||
        (uint64_t)st.st_size > X11_XSETTINGS_GVDB_MAX) {
        close(fd);
        return 0;
    }
    size_t sz = (size_t)st.st_size;
    unsigned char *buf = malloc(sz);
    if (!buf) {
        close(fd);
        return 0;
    }
    size_t got = 0;
    while (got < sz) {
        ssize_t n = read(fd, buf + got, sz - got);
        if (n <= 0) {
            if (n < 0 && errno == EINTR)
                continue;
            free(buf);
            close(fd);
            return 0;
        }
        got += (size_t)n;
    }
    close(fd);
    *out_buf = buf;
    *out_size = sz;
    return 1;
}

static inline int x11_xsettings_config_home(char *out, size_t cap) {
    const char *xdg = getenv("XDG_CONFIG_HOME");
    if (xdg && xdg[0] == '/') {
        int n = snprintf(out, cap, "%s", xdg);
        return n > 0 && (size_t)n < cap;
    }
    const char *home = getenv("HOME");
    if (home && home[0] == '/') {
        int n = snprintf(out, cap, "%s/.config", home);
        return n > 0 && (size_t)n < cap;
    }
    return 0;
}

struct x11_user_theme_choice {
    int has_theme;
    char theme_name[X11_XSETTINGS_MAX_THEME];
    int has_prefer_dark;
    int prefer_dark;
    unsigned scheme; /* X11_XSETTINGS_LOOK_* */
};

static inline void x11_xsettings_read_gtk3_ini(const char *path, struct x11_user_theme_choice *u) {
    FILE *f = fopen(path, "re");
    if (!f)
        return;
    char line[512];
    int in_settings = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        char *p = x11_xsettings_trim(line);
        if (!p[0] || p[0] == '#' || p[0] == ';')
            continue;
        if (p[0] == '[') {
            in_settings = (strcmp(p, "[Settings]") == 0);
            continue;
        }
        if (!in_settings)
            continue;
        char *eq = strchr(p, '=');
        if (!eq)
            continue;
        *eq = '\0';
        char *key = x11_xsettings_trim(p);
        char *val = x11_xsettings_trim(eq + 1);
        if (strcmp(key, "gtk-theme-name") == 0 && val[0] != '\0') {
            snprintf(u->theme_name, sizeof(u->theme_name), "%s", val);
            u->has_theme = 1;
        } else if (strcmp(key, "gtk-application-prefer-dark-theme") == 0) {
            int b = 0;
            if (x11_xsettings_parse_bool(val, &b)) {
                u->prefer_dark = b;
                u->has_prefer_dark = 1;
            }
        }
    }
    fclose(f);
}

static inline void x11_xsettings_read_keyfile(const char *path, struct x11_user_theme_choice *u) {
    FILE *f = fopen(path, "re");
    if (!f)
        return;
    char line[512];
    int in_iface = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        char *p = x11_xsettings_trim(line);
        if (!p[0] || p[0] == '#' || p[0] == ';')
            continue;
        if (p[0] == '[') {
            in_iface = (strcmp(p, "[org/gnome/desktop/interface]") == 0);
            continue;
        }
        if (!in_iface)
            continue;
        char *eq = strchr(p, '=');
        if (!eq)
            continue;
        *eq = '\0';
        char *key = x11_xsettings_trim(p);
        char *val = x11_xsettings_trim(eq + 1);
        x11_xsettings_unquote(val);
        if (!u->has_theme && strcmp(key, "gtk-theme") == 0 && val[0] != '\0') {
            snprintf(u->theme_name, sizeof(u->theme_name), "%s", val);
            u->has_theme = 1;
        } else if (u->scheme == X11_XSETTINGS_LOOK_UNKNOWN && strcmp(key, "color-scheme") == 0) {
            if (strcmp(val, "prefer-dark") == 0)
                u->scheme = X11_XSETTINGS_LOOK_DARK;
            else if (strcmp(val, "prefer-light") == 0)
                u->scheme = X11_XSETTINGS_LOOK_LIGHT;
        }
    }
    fclose(f);
}

static inline void x11_xsettings_read_user_choice(const char *config_home,
                                                  struct x11_user_theme_choice *u) {
    memset(u, 0, sizeof(*u));
    if (!config_home || !config_home[0])
        return;
    char path[PATH_MAX + 64];
    if (snprintf(path, sizeof(path), "%s/gtk-3.0/settings.ini", config_home) < (int)sizeof(path))
        x11_xsettings_read_gtk3_ini(path, u);

    if ((!u->has_theme || u->scheme == X11_XSETTINGS_LOOK_UNKNOWN) &&
        snprintf(path, sizeof(path), "%s/dconf/user", config_home) < (int)sizeof(path)) {
        unsigned char *gvdb = NULL;
        size_t gvdb_sz = 0;
        if (x11_gvdb_read_file(path, &gvdb, &gvdb_sz)) {
            char val[X11_XSETTINGS_MAX_THEME];
            if (!u->has_theme &&
                x11_gvdb_lookup_string_buf(gvdb, gvdb_sz, "/org/gnome/desktop/interface/gtk-theme",
                                           val, sizeof(val))) {
                snprintf(u->theme_name, sizeof(u->theme_name), "%s", val);
                u->has_theme = 1;
            }
            if (u->scheme == X11_XSETTINGS_LOOK_UNKNOWN &&
                x11_gvdb_lookup_string_buf(gvdb, gvdb_sz, "/org/gnome/desktop/interface/color-scheme",
                                           val, sizeof(val))) {
                if (strcmp(val, "prefer-dark") == 0)
                    u->scheme = X11_XSETTINGS_LOOK_DARK;
                else if (strcmp(val, "prefer-light") == 0)
                    u->scheme = X11_XSETTINGS_LOOK_LIGHT;
            }
            free(gvdb);
        }
    }

    if ((!u->has_theme || u->scheme == X11_XSETTINGS_LOOK_UNKNOWN) &&
        snprintf(path, sizeof(path), "%s/glib-2.0/settings/keyfile", config_home) < (int)sizeof(path)) {
        x11_xsettings_read_keyfile(path, u);
    }
}

/* Resolves desktop Dark/Light state + optional `$HOME` user overrides into published XSETTINGS.
 * Returns 1 if valid settings should be published, 0 when desktop look is unknown. */
static inline int x11_xsettings_resolve(unsigned desktop_look,
                                        const struct x11_user_theme_choice *user,
                                        struct x11_xsettings_values *out) {
    memset(out, 0, sizeof(*out));
    if (desktop_look != X11_XSETTINGS_LOOK_DARK && desktop_look != X11_XSETTINGS_LOOK_LIGHT)
        return 0;
    int dark = (desktop_look == X11_XSETTINGS_LOOK_DARK) ? 1 : 0;
    if (user) {
        if (user->has_prefer_dark)
            dark = user->prefer_dark ? 1 : 0;
        else if (user->scheme == X11_XSETTINGS_LOOK_DARK)
            dark = 1;
        else if (user->scheme == X11_XSETTINGS_LOOK_LIGHT)
            dark = 0;
        else if (user->has_theme)
            dark = x11_xsettings_theme_is_dark_name(user->theme_name);
    }
    out->has_prefer_dark = 1;
    out->prefer_dark = dark;
    out->has_theme = 1;
    if (user && user->has_theme)
        snprintf(out->theme_name, sizeof(out->theme_name), "%s", user->theme_name);
    else
        snprintf(out->theme_name, sizeof(out->theme_name), "%s", dark ? "Adwaita-dark" : "Adwaita");
    return 1;
}

static inline unsigned x11_xsettings_read_look_file(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return X11_XSETTINGS_LOOK_UNKNOWN;
    char ch = '\0';
    ssize_t n = read(fd, &ch, 1);
    close(fd);
    if (n != 1)
        return X11_XSETTINGS_LOOK_UNKNOWN;
    if (ch == '1')
        return X11_XSETTINGS_LOOK_DARK;
    if (ch == '2')
        return X11_XSETTINGS_LOOK_LIGHT;
    return X11_XSETTINGS_LOOK_UNKNOWN;
}

static inline int x11_xsettings_watch_parent(int inotify_fd, const char *file_path) {
    if (inotify_fd < 0 || !file_path || !file_path[0])
        return -1;
    char dir[PATH_MAX];
    snprintf(dir, sizeof(dir), "%s", file_path);
    char *slash = strrchr(dir, '/');
    if (!slash)
        return -1;
    if (slash == dir)
        dir[1] = '\0';
    else
        *slash = '\0';
    return inotify_add_watch(inotify_fd, dir,
                             IN_MODIFY | IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_DELETE);
}

static inline void x11_xsettings_refresh_watches(struct x11_xsettings *xs) {
    if (xs->inotify_fd < 0)
        return;
    if (xs->look_wd < 0)
        xs->look_wd = x11_xsettings_watch_parent(xs->inotify_fd, xs->look_path);
    char cfg[PATH_MAX];
    if (!x11_xsettings_config_home(cfg, sizeof(cfg)))
        return;
    char dir[PATH_MAX + 64];
    const uint32_t mask = IN_MODIFY | IN_CLOSE_WRITE | IN_MOVED_TO | IN_CREATE | IN_DELETE;
    if (xs->gtk3_wd < 0 && snprintf(dir, sizeof(dir), "%s/gtk-3.0", cfg) < (int)sizeof(dir))
        xs->gtk3_wd = inotify_add_watch(xs->inotify_fd, dir, mask);
    if (xs->dconf_wd < 0 && snprintf(dir, sizeof(dir), "%s/dconf", cfg) < (int)sizeof(dir))
        xs->dconf_wd = inotify_add_watch(xs->inotify_fd, dir, mask);
    if (xs->keyfile_wd < 0 &&
        snprintf(dir, sizeof(dir), "%s/glib-2.0/settings", cfg) < (int)sizeof(dir))
        xs->keyfile_wd = inotify_add_watch(xs->inotify_fd, dir, mask);
}

static inline int x11_xsettings_publish(struct x11_xsettings *xs,
                                        const struct x11_xsettings_values *vals) {
    if (!xs->d)
        return 0;
    if (!xs->has_published) {
        if (XGetSelectionOwner(xs->d, xs->a_selection) != None)
            return 0;
        if (xs->win == None)
            xs->win = XCreateSimpleWindow(xs->d, xs->root, 0, 0, 1, 1, 0, 0, 0);
        if (xs->win == None)
            return 0;
        uint32_t next_serial = xs->serial + 1U;
        unsigned char wire[X11_XSETTINGS_MAX_WIRE];
        size_t wlen = x11_xsettings_encode(next_serial, vals, next_serial, next_serial,
                                           wire, sizeof(wire));
        if (!wlen)
            return 0;
        XChangeProperty(xs->d, xs->win, xs->a_settings, xs->a_settings, 8, PropModeReplace,
                        wire, (int)wlen);
        XSetSelectionOwner(xs->d, xs->a_selection, xs->win, CurrentTime);
        if (XGetSelectionOwner(xs->d, xs->a_selection) != xs->win)
            return 0;
        xs->owned = 1;
        xs->has_published = 1;
        xs->serial = next_serial;
        xs->theme_serial = next_serial;
        xs->prefer_dark_serial = next_serial;
        xs->current = *vals;

        XEvent ev;
        memset(&ev, 0, sizeof(ev));
        ev.xclient.type = ClientMessage;
        ev.xclient.window = xs->root;
        ev.xclient.message_type = xs->a_manager;
        ev.xclient.format = 32;
        ev.xclient.data.l[0] = CurrentTime;
        ev.xclient.data.l[1] = (long)xs->a_selection;
        ev.xclient.data.l[2] = (long)xs->win;
        ev.xclient.data.l[3] = 0;
        ev.xclient.data.l[4] = 0;
        XSendEvent(xs->d, xs->root, False, StructureNotifyMask, &ev);
        XFlush(xs->d);
        return 1;
    }

    if (!xs->owned || x11_xsettings_values_equal(&xs->current, vals))
        return 0;

    uint32_t next_serial = xs->serial + 1U;
    uint32_t next_theme_serial = xs->theme_serial;
    uint32_t next_dark_serial = xs->prefer_dark_serial;
    if (xs->current.has_theme != vals->has_theme ||
        (vals->has_theme && strcmp(xs->current.theme_name, vals->theme_name) != 0))
        next_theme_serial = next_serial;
    if (xs->current.has_prefer_dark != vals->has_prefer_dark ||
        xs->current.prefer_dark != vals->prefer_dark)
        next_dark_serial = next_serial;

    unsigned char wire[X11_XSETTINGS_MAX_WIRE];
    size_t wlen = x11_xsettings_encode(next_serial, vals, next_theme_serial, next_dark_serial,
                                       wire, sizeof(wire));
    if (!wlen)
        return 0;
    XChangeProperty(xs->d, xs->win, xs->a_settings, xs->a_settings, 8, PropModeReplace,
                    wire, (int)wlen);
    XFlush(xs->d);
    xs->serial = next_serial;
    xs->theme_serial = next_theme_serial;
    xs->prefer_dark_serial = next_dark_serial;
    xs->current = *vals;
    return 1;
}

static inline int x11_xsettings_sync(struct x11_xsettings *xs, unsigned host_look, int prefer_host) {
    unsigned look = X11_XSETTINGS_LOOK_UNKNOWN;
    if (xs->use_test_look) {
        look = x11_xsettings_read_look_file(xs->look_path);
    } else if (prefer_host) {
        look = (host_look == X11_XSETTINGS_LOOK_DARK || host_look == X11_XSETTINGS_LOOK_LIGHT)
                   ? host_look
                   : x11_xsettings_read_look_file(xs->look_path);
    } else {
        look = x11_xsettings_read_look_file(xs->look_path);
        if (look == X11_XSETTINGS_LOOK_UNKNOWN &&
            (host_look == X11_XSETTINGS_LOOK_DARK || host_look == X11_XSETTINGS_LOOK_LIGHT))
            look = host_look;
    }
    if (look == X11_XSETTINGS_LOOK_UNKNOWN)
        look = xs->last_look;
    if (look == X11_XSETTINGS_LOOK_UNKNOWN)
        return 0;
    xs->last_look = look;

    struct x11_user_theme_choice user;
    char cfg[PATH_MAX];
    if (x11_xsettings_config_home(cfg, sizeof(cfg)))
        x11_xsettings_read_user_choice(cfg, &user);
    else
        memset(&user, 0, sizeof(user));

    struct x11_xsettings_values vals;
    if (!x11_xsettings_resolve(look, &user, &vals))
        return 0;
    return x11_xsettings_publish(xs, &vals);
}

static inline void x11_xsettings_init(struct x11_xsettings *xs, Display *d, Window root,
                                      unsigned initial_host_look) {
    memset(xs, 0, sizeof(*xs));
    xs->d = d;
    xs->root = root;
    xs->win = None;
    xs->inotify_fd = -1;
    xs->look_wd = -1;
    xs->gtk3_wd = -1;
    xs->dconf_wd = -1;
    xs->keyfile_wd = -1;

    char sel_name[32];
    snprintf(sel_name, sizeof(sel_name), "_XSETTINGS_S%d", DefaultScreen(d));
    xs->a_selection = XInternAtom(d, sel_name, False);
    xs->a_settings = XInternAtom(d, "_XSETTINGS_SETTINGS", False);
    xs->a_manager = XInternAtom(d, "MANAGER", False);

    const char *test_look = getenv("CRANOS_TEST_LOOK");
    if (test_look && test_look[0]) {
        snprintf(xs->look_path, sizeof(xs->look_path), "%s", test_look);
        xs->use_test_look = 1;
    } else {
        snprintf(xs->look_path, sizeof(xs->look_path), "/tools/look");
        xs->use_test_look = 0;
    }

    xs->inotify_fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    x11_xsettings_refresh_watches(xs);
    (void)x11_xsettings_sync(xs, initial_host_look, 1);
}

static inline int x11_xsettings_poll_fd(const struct x11_xsettings *xs) {
    return xs ? xs->inotify_fd : -1;
}

static inline void x11_xsettings_on_selection_clear(struct x11_xsettings *xs,
                                                    const XSelectionClearEvent *ev) {
    if (xs && ev && ev->selection == xs->a_selection)
        xs->owned = 0;
}

static inline void x11_xsettings_tick(struct x11_xsettings *xs, uint64_t now_ms,
                                      int force, unsigned host_look) {
    if (!xs || !xs->d)
        return;
    int changed = force ? 1 : 0;
    if (xs->inotify_fd >= 0) {
        char buf[1024] __attribute__((aligned(__alignof__(struct inotify_event))));
        for (;;) {
            ssize_t n = read(xs->inotify_fd, buf, sizeof(buf));
            if (n > 0) {
                changed = 1;
                continue;
            }
            if (n < 0 && errno == EINTR)
                continue;
            break;
        }
    }
    if (!changed && xs->look_wd < 0 && cranos_is_due(&xs->fallback_ms, now_ms, 1000)) {
        x11_xsettings_refresh_watches(xs);
        changed = 1;
    }
    if (changed)
        (void)x11_xsettings_sync(xs, host_look, force);
}

static inline void x11_xsettings_fini(struct x11_xsettings *xs) {
    if (!xs)
        return;
    if (xs->inotify_fd >= 0) {
        close(xs->inotify_fd);
        xs->inotify_fd = -1;
    }
    if (xs->d && xs->win != None) {
        XDestroyWindow(xs->d, xs->win);
        xs->win = None;
    }
    xs->owned = 0;
}
