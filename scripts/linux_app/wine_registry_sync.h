/* Non-destructive Wine prefix registry synchronization for CranOS Dark/Light theme and HiDPI.
 *
 * Updates existing Wine `WINE REGISTRY Version 2` hives inside `$WINEPREFIX` without clobbering
 * unrelated sections, timestamps, comments, multiline values, or user-customized settings:
 * - `$WINEPREFIX/user.reg`:
 *     [Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize]
 *       "AppsUseLightTheme"=dword:00000000|00000001
 *       "SystemUsesLightTheme"=dword:00000000|00000001
 *     [Control Panel\\Desktop]
 *       "LogPixels"=dword:<hex_dpi>
 * - `$WINEPREFIX/system.reg`:
 *     [System\\CurrentControlSet\\Hardware Profiles\\Current\\Software\\Fonts]
 *       "LogPixels"=dword:<hex_dpi>
 *
 * Tracks CranOS's last-written values in `$WINEPREFIX/.cranos-look-state` so any key edited by
 * the user (via `winecfg`, `regedit`, or a Windows program) is left untouched forever while the
 * key remains present, while non-overridden keys continue tracking desktop Dark/Light and DPI.
 * Performs zero I/O when `WINEPREFIX` is unset or empty, and never creates a stub `user.reg`
 * before `wineboot` initializes a fresh prefix. */
#pragma once

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#define WINE_SYNC_LOOK_UNKNOWN 0U
#define WINE_SYNC_LOOK_DARK    1U
#define WINE_SYNC_LOOK_LIGHT   2U

#define WINE_SYNC_SCALE_UNKNOWN 0U
#define WINE_SYNC_SCALE_ONE     120U
#define WINE_SYNC_SCALE_MAX     (4U * WINE_SYNC_SCALE_ONE)
#define WINE_SYNC_DPI_DEFAULT   96U
#define WINE_SYNC_REG_MAX_BYTES (32U * 1024U * 1024U)

enum wine_sync_state_kind {
    WINE_STATE_UNSET = 0,
    WINE_STATE_MANAGED = 1,
    WINE_STATE_OVERRIDDEN = 2,
};

struct wine_sync_key_state {
    enum wine_sync_state_kind kind;
    uint32_t value;
};

struct wine_sync_state {
    struct wine_sync_key_state apps_light;
    struct wine_sync_key_state sys_light;
    struct wine_sync_key_state user_dpi;
    struct wine_sync_key_state sys_dpi;
};

struct wine_reg_target {
    const char *section;
    const char *name;
    uint32_t wanted;
    int enabled;
    int allow_factory_default;
    uint32_t factory_default;
    struct wine_sync_key_state *state;
    /* Discovered during Pass 1: */
    int found;
    int is_dword;
    uint32_t current;
    /* Decided between Pass 1 and Pass 2: */
    int should_write;
    int emitted;
};

struct wine_reg_buf {
    char *data;
    size_t len;
    size_t cap;
    int oom;
};

static inline unsigned wine_sync_scale_to_dpi(unsigned scale_120) {
    if (scale_120 < WINE_SYNC_SCALE_ONE || scale_120 > WINE_SYNC_SCALE_MAX)
        return 0U;
    return (scale_120 * WINE_SYNC_DPI_DEFAULT + (WINE_SYNC_SCALE_ONE / 2U)) / WINE_SYNC_SCALE_ONE;
}

static inline unsigned wine_sync_parse_scale_text(const char *s) {
    if (!s)
        return WINE_SYNC_SCALE_UNKNOWN;
    while (*s && isspace((unsigned char)*s))
        ++s;
    if (!isdigit((unsigned char)*s))
        return WINE_SYNC_SCALE_UNKNOWN;
    unsigned whole = 0;
    while (isdigit((unsigned char)*s)) {
        whole = whole * 10U + (unsigned)(*s - '0');
        if (whole > 10000U)
            return WINE_SYNC_SCALE_UNKNOWN;
        ++s;
    }
    int has_dot = 0;
    unsigned frac = 0, denom = 1;
    if (*s == '.') {
        has_dot = 1;
        ++s;
        if (!isdigit((unsigned char)*s))
            return WINE_SYNC_SCALE_UNKNOWN;
        while (isdigit((unsigned char)*s)) {
            if (denom < 1000U) {
                frac = frac * 10U + (unsigned)(*s - '0');
                denom *= 10U;
            }
            ++s;
        }
    }
    while (*s && isspace((unsigned char)*s))
        ++s;
    if (*s != '\0')
        return WINE_SYNC_SCALE_UNKNOWN;
    if (!has_dot && whole >= WINE_SYNC_SCALE_ONE && whole <= WINE_SYNC_SCALE_MAX)
        return whole;
    if (whole >= 1U && whole <= 4U) {
        unsigned scale_120 = whole * WINE_SYNC_SCALE_ONE +
                             (frac * WINE_SYNC_SCALE_ONE + denom / 2U) / denom;
        if (scale_120 >= WINE_SYNC_SCALE_ONE && scale_120 <= WINE_SYNC_SCALE_MAX)
            return scale_120;
    }
    return WINE_SYNC_SCALE_UNKNOWN;
}

static inline int wine_sync_state_equal(const struct wine_sync_state *a,
                                        const struct wine_sync_state *b) {
    return a->apps_light.kind == b->apps_light.kind &&
           a->apps_light.value == b->apps_light.value &&
           a->sys_light.kind == b->sys_light.kind &&
           a->sys_light.value == b->sys_light.value &&
           a->user_dpi.kind == b->user_dpi.kind &&
           a->user_dpi.value == b->user_dpi.value &&
           a->sys_dpi.kind == b->sys_dpi.kind &&
           a->sys_dpi.value == b->sys_dpi.value;
}

static inline void wine_reg_buf_append(struct wine_reg_buf *b, const char *src, size_t n) {
    if (b->oom || n == 0)
        return;
    if (n > SIZE_MAX - b->len) {
        b->oom = 1;
        return;
    }
    size_t need = b->len + n;
    if (need > b->cap) {
        size_t new_cap = b->cap ? b->cap : 4096U;
        while (new_cap < need) {
            if (new_cap > SIZE_MAX / 2U) {
                new_cap = need;
                break;
            }
            new_cap *= 2U;
        }
        char *next = realloc(b->data, new_cap);
        if (!next) {
            b->oom = 1;
            return;
        }
        b->data = next;
        b->cap = new_cap;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
}

static inline void wine_reg_buf_append_str(struct wine_reg_buf *b, const char *s) {
    wine_reg_buf_append(b, s, strlen(s));
}

static inline void wine_reg_buf_append_dword(struct wine_reg_buf *b, const char *name,
                                             uint32_t value, const char *nl) {
    char line[160];
    int n = snprintf(line, sizeof(line), "\"%s\"=dword:%08x%s", name, value, nl);
    if (n > 0 && (size_t)n < sizeof(line))
        wine_reg_buf_append(b, line, (size_t)n);
    else
        b->oom = 1;
}

/* Counts consecutive backslashes before line terminator; an odd count indicates a Wine `.reg`
 * line continuation (`\<nl>`), whereas an even count (e.g. `"C:\\"`) is literal escaped slashes. */
static inline int wine_reg_line_continues(const char *line, size_t content_len) {
    size_t slashes = 0;
    while (slashes < content_len && line[content_len - 1U - slashes] == '\\')
        ++slashes;
    return (slashes & 1U) != 0U;
}

static inline int wine_reg_has_v2_header(const char *buf, size_t len) {
    static const char magic[] = "WINE REGISTRY Version 2";
    const size_t mlen = sizeof(magic) - 1U;
    if (len < mlen || memcmp(buf, magic, mlen) != 0)
        return 0;
    return len == mlen || buf[mlen] == '\n' || buf[mlen] == '\r' || buf[mlen] == ' ' || buf[mlen] == '\t';
}

static inline int wine_reg_match_section(const char *line, size_t content_len, const char *target) {
    if (content_len < 3U || line[0] != '[')
        return 0;
    const char *rb = memchr(line + 1, ']', content_len - 1U);
    if (!rb)
        return 0;
    size_t slen = (size_t)(rb - (line + 1));
    size_t tlen = strlen(target);
    return slen == tlen && strncasecmp(line + 1, target, tlen) == 0;
}

static inline int wine_reg_parse_value_line(const char *line, size_t content_len,
                                            const char *target_name,
                                            int *out_is_dword, uint32_t *out_val) {
    size_t nlen = strlen(target_name);
    /* Expected prefix: `"<target_name>"=` */
    if (content_len < nlen + 3U || line[0] != '"')
        return 0;
    if (strncasecmp(line + 1, target_name, nlen) != 0)
        return 0;
    if (line[1U + nlen] != '"' || line[2U + nlen] != '=')
        return 0;
    const char *val = line + 3U + nlen;
    size_t vlen = content_len - (3U + nlen);
    if (vlen > 6U && strncasecmp(val, "dword:", 6U) == 0) {
        const char *hex = val + 6U;
        size_t hlen = vlen - 6U;
        while (hlen > 0 && (hex[hlen - 1U] == ' ' || hex[hlen - 1U] == '\t'))
            --hlen;
        if (hlen >= 1U && hlen <= 8U) {
            uint32_t acc = 0;
            int ok = 1;
            for (size_t i = 0; i < hlen; ++i) {
                unsigned char c = (unsigned char)hex[i];
                uint32_t d;
                if (c >= '0' && c <= '9')
                    d = (uint32_t)(c - '0');
                else if (c >= 'a' && c <= 'f')
                    d = 10U + (uint32_t)(c - 'a');
                else if (c >= 'A' && c <= 'F')
                    d = 10U + (uint32_t)(c - 'A');
                else {
                    ok = 0;
                    break;
                }
                acc = (acc << 4) | d;
            }
            if (ok) {
                *out_is_dword = 1;
                *out_val = acc;
                return 1;
            }
        }
    }
    *out_is_dword = 0;
    *out_val = 0;
    return 1;
}

static inline void wine_sync_decide_target(struct wine_reg_target *t) {
    t->should_write = 0;
    t->emitted = 0;
    if (!t->enabled)
        return;
    if (!t->found) {
        t->should_write = 1;
        t->state->kind = WINE_STATE_MANAGED;
        t->state->value = t->wanted;
        return;
    }
    if (!t->is_dword) {
        t->state->kind = WINE_STATE_OVERRIDDEN;
        t->state->value = 0;
        return;
    }
    if (t->state->kind == WINE_STATE_OVERRIDDEN) {
        return;
    }
    if (t->state->kind == WINE_STATE_MANAGED) {
        if (t->current == t->state->value) {
            if (t->current != t->wanted) {
                t->should_write = 1;
                t->state->value = t->wanted;
            }
        } else {
            t->state->kind = WINE_STATE_OVERRIDDEN;
            t->state->value = 0;
        }
        return;
    }
    /* First observation of this prefix (WINE_STATE_UNSET): adopt Wine's factory default if allowed. */
    if (t->allow_factory_default && t->current == t->factory_default) {
        t->state->kind = WINE_STATE_MANAGED;
        t->state->value = t->wanted;
        if (t->current != t->wanted)
            t->should_write = 1;
    } else {
        t->state->kind = WINE_STATE_OVERRIDDEN;
        t->state->value = 0;
    }
}

static inline int wine_reg_find_section_for_line(const char *line, size_t content_len,
                                                 const struct wine_reg_target *targets,
                                                 size_t n_targets) {
    for (size_t i = 0; i < n_targets; ++i) {
        if (!targets[i].enabled)
            continue;
        if (wine_reg_match_section(line, content_len, targets[i].section))
            return (int)i;
    }
    return -1;
}

/* Pure in-memory Wine `.reg` updater.
 * Returns: 1 if `*out_buf` holds modified bytes (caller frees), 0 if no rewrite needed, -1 on error. */
static inline int wine_reg_update_buffer(const char *in, size_t in_len,
                                         struct wine_reg_target *targets, size_t n_targets,
                                         char **out_buf, size_t *out_len) {
    *out_buf = NULL;
    *out_len = 0;
    if (!in || !wine_reg_has_v2_header(in, in_len))
        return 0;

    /* Pass 1: inspect existing keys without mutating anything. */
    const char *active_section = NULL;
    int in_cont = 0;
    size_t pos = 0;
    while (pos < in_len) {
        size_t lstart = pos;
        while (pos < in_len && in[pos] != '\n')
            ++pos;
        size_t content_len = pos - lstart;
        if (content_len > 0 && in[lstart + content_len - 1U] == '\r')
            --content_len;
        if (pos < in_len && in[pos] == '\n')
            ++pos;
        const char *line = in + lstart;
        if (in_cont) {
            in_cont = wine_reg_line_continues(line, content_len);
            continue;
        }
        if (content_len > 0 && line[0] == '[') {
            int idx = wine_reg_find_section_for_line(line, content_len, targets, n_targets);
            active_section = (idx >= 0) ? targets[idx].section : NULL;
            continue;
        }
        if (active_section && content_len > 0 && line[0] == '"') {
            for (size_t i = 0; i < n_targets; ++i) {
                if (!targets[i].enabled || strcasecmp(targets[i].section, active_section) != 0)
                    continue;
                int is_dw = 0;
                uint32_t val = 0;
                if (wine_reg_parse_value_line(line, content_len, targets[i].name, &is_dw, &val)) {
                    targets[i].found = 1;
                    targets[i].is_dword = is_dw;
                    targets[i].current = val;
                    break;
                }
            }
        }
        in_cont = wine_reg_line_continues(line, content_len);
    }

    int any_write = 0;
    for (size_t i = 0; i < n_targets; ++i) {
        wine_sync_decide_target(&targets[i]);
        if (targets[i].should_write)
            any_write = 1;
    }
    if (!any_write)
        return 0;

    /* Detect newline style from the header line. */
    const char *nl = "\n";
    for (size_t i = 0; i < in_len; ++i) {
        if (in[i] == '\n') {
            if (i > 0 && in[i - 1U] == '\r')
                nl = "\r\n";
            break;
        }
    }

    /* Pass 2: emit updated buffer preserving every unrelated line byte-for-byte. */
    struct wine_reg_buf out = {0};
    out.cap = in_len + 256U;
    out.data = malloc(out.cap);
    if (!out.data)
        return -1;

    active_section = NULL;
    in_cont = 0;
    int skip_cont = 0;
    size_t pending_blanks_start = 0;
    size_t pending_blanks_len = 0;
    pos = 0;
    while (pos < in_len) {
        size_t lstart = pos;
        while (pos < in_len && in[pos] != '\n')
            ++pos;
        size_t raw_len = (pos < in_len && in[pos] == '\n') ? (pos - lstart + 1U) : (pos - lstart);
        size_t content_len = pos - lstart;
        if (content_len > 0 && in[lstart + content_len - 1U] == '\r')
            --content_len;
        if (pos < in_len && in[pos] == '\n')
            ++pos;
        const char *line = in + lstart;

        if (in_cont) {
            in_cont = wine_reg_line_continues(line, content_len);
            if (!skip_cont)
                wine_reg_buf_append(&out, line, raw_len);
            if (!in_cont)
                skip_cont = 0;
            continue;
        }

        if (content_len == 0 && active_section != NULL) {
            /* Buffer trailing blank lines within a target section so newly inserted keys
             * land immediately after existing values and before the section separator blank line. */
            if (pending_blanks_len == 0)
                pending_blanks_start = lstart;
            pending_blanks_len += raw_len;
            continue;
        }

        if (content_len > 0 && line[0] == '[') {
            if (active_section != NULL) {
                for (size_t i = 0; i < n_targets; ++i) {
                    if (targets[i].should_write && !targets[i].emitted &&
                        strcasecmp(targets[i].section, active_section) == 0) {
                        wine_reg_buf_append_dword(&out, targets[i].name, targets[i].wanted, nl);
                        targets[i].emitted = 1;
                    }
                }
                if (pending_blanks_len > 0) {
                    wine_reg_buf_append(&out, in + pending_blanks_start, pending_blanks_len);
                    pending_blanks_len = 0;
                }
            }
            int idx = wine_reg_find_section_for_line(line, content_len, targets, n_targets);
            active_section = (idx >= 0) ? targets[idx].section : NULL;
            wine_reg_buf_append(&out, line, raw_len);
            continue;
        }

        if (pending_blanks_len > 0) {
            wine_reg_buf_append(&out, in + pending_blanks_start, pending_blanks_len);
            pending_blanks_len = 0;
        }

        int replaced = 0;
        if (active_section && content_len > 0 && line[0] == '"') {
            for (size_t i = 0; i < n_targets; ++i) {
                if (!targets[i].should_write ||
                    strcasecmp(targets[i].section, active_section) != 0)
                    continue;
                int is_dw = 0;
                uint32_t val = 0;
                if (wine_reg_parse_value_line(line, content_len, targets[i].name, &is_dw, &val)) {
                    if (!targets[i].emitted) {
                        wine_reg_buf_append_dword(&out, targets[i].name, targets[i].wanted, nl);
                        targets[i].emitted = 1;
                    }
                    replaced = 1;
                    break;
                }
            }
        }
        in_cont = wine_reg_line_continues(line, content_len);
        if (replaced) {
            skip_cont = in_cont;
        } else {
            wine_reg_buf_append(&out, line, raw_len);
        }
    }

    if (active_section != NULL) {
        for (size_t i = 0; i < n_targets; ++i) {
            if (targets[i].should_write && !targets[i].emitted &&
                strcasecmp(targets[i].section, active_section) == 0) {
                if (out.len > 0 && out.data[out.len - 1U] != '\n')
                    wine_reg_buf_append_str(&out, nl);
                wine_reg_buf_append_dword(&out, targets[i].name, targets[i].wanted, nl);
                targets[i].emitted = 1;
            }
        }
        if (pending_blanks_len > 0) {
            wine_reg_buf_append(&out, in + pending_blanks_start, pending_blanks_len);
            pending_blanks_len = 0;
        }
    }

    /* Append any missing target sections cleanly at EOF. */
    for (size_t i = 0; i < n_targets; ++i) {
        if (!targets[i].should_write || targets[i].emitted)
            continue;
        if (out.len > 0 && out.data[out.len - 1U] != '\n')
            wine_reg_buf_append_str(&out, nl);
        if (out.len > 0 && !(out.len >= 2U && out.data[out.len - 1U] == '\n' &&
                             (out.data[out.len - 2U] == '\n' ||
                              (out.len >= 3U && out.data[out.len - 2U] == '\r' &&
                               out.data[out.len - 3U] == '\n')))) {
            wine_reg_buf_append_str(&out, nl);
        }
        wine_reg_buf_append_str(&out, "[");
        wine_reg_buf_append_str(&out, targets[i].section);
        wine_reg_buf_append_str(&out, "]");
        wine_reg_buf_append_str(&out, nl);
        for (size_t j = i; j < n_targets; ++j) {
            if (targets[j].should_write && !targets[j].emitted &&
                strcasecmp(targets[j].section, targets[i].section) == 0) {
                wine_reg_buf_append_dword(&out, targets[j].name, targets[j].wanted, nl);
                targets[j].emitted = 1;
            }
        }
    }

    if (out.oom) {
        free(out.data);
        return -1;
    }
    if (out.len == in_len && memcmp(out.data, in, in_len) == 0) {
        free(out.data);
        return 0;
    }
    *out_buf = out.data;
    *out_len = out.len;
    return 1;
}

static inline int wine_sync_read_file(const char *path, char **out_buf, size_t *out_len, mode_t *out_mode) {
    *out_buf = NULL;
    *out_len = 0;
    if (out_mode)
        *out_mode = 0644;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (uint64_t)st.st_size > WINE_SYNC_REG_MAX_BYTES) {
        close(fd);
        return 0;
    }
    if (out_mode)
        *out_mode = st.st_mode & 0777;
    size_t sz = (size_t)st.st_size;
    char *buf = malloc(sz);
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
    *out_len = sz;
    return 1;
}

static inline int wine_sync_atomic_write(const char *prefix, const char *dest_path,
                                         const char *data, size_t len, mode_t mode) {
    static unsigned s_tmp_seq = 0;
    char tmp_path[PATH_MAX + 64];
    int fd = -1;
    for (int tries = 0; tries < 16; ++tries) {
        int n = snprintf(tmp_path, sizeof(tmp_path), "%s/.cranos-reg-tmp.%ld.%u",
                         prefix, (long)getpid(), ++s_tmp_seq);
        if (n <= 0 || (size_t)n >= sizeof(tmp_path))
            return -1;
        fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, mode);
        if (fd >= 0)
            break;
        if (errno != EEXIST)
            return -1;
    }
    if (fd < 0)
        return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t wr = write(fd, data + off, len - off);
        if (wr < 0) {
            if (errno == EINTR)
                continue;
            close(fd);
            (void)unlink(tmp_path);
            return -1;
        }
        off += (size_t)wr;
    }
    if (fsync(fd) != 0) {
        close(fd);
        (void)unlink(tmp_path);
        return -1;
    }
    if (close(fd) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    if (rename(tmp_path, dest_path) != 0) {
        (void)unlink(tmp_path);
        return -1;
    }
    return 0;
}

static inline void wine_sync_parse_state_entry(const char *val, struct wine_sync_key_state *out) {
    if (strcmp(val, "user") == 0) {
        out->kind = WINE_STATE_OVERRIDDEN;
        out->value = 0;
        return;
    }
    char *end = NULL;
    unsigned long v = strtoul(val, &end, 10);
    if (end && *end == '\0' && end != val && v <= UINT32_MAX) {
        out->kind = WINE_STATE_MANAGED;
        out->value = (uint32_t)v;
    }
}

static inline void wine_sync_load_state(const char *prefix, struct wine_sync_state *st) {
    memset(st, 0, sizeof(*st));
    char path[PATH_MAX + 64];
    if (snprintf(path, sizeof(path), "%s/.cranos-look-state", prefix) >= (int)sizeof(path))
        return;
    FILE *f = fopen(path, "re");
    if (!f)
        return;
    char line[128];
    while (fgets(line, sizeof(line), f) != NULL) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1U] == '\n' || line[len - 1U] == '\r'))
            line[--len] = '\0';
        char *eq = strchr(line, '=');
        if (!eq)
            continue;
        *eq = '\0';
        const char *k = line;
        const char *v = eq + 1;
        if (strcmp(k, "apps_use_light_theme") == 0)
            wine_sync_parse_state_entry(v, &st->apps_light);
        else if (strcmp(k, "system_uses_light_theme") == 0)
            wine_sync_parse_state_entry(v, &st->sys_light);
        else if (strcmp(k, "user_log_pixels") == 0)
            wine_sync_parse_state_entry(v, &st->user_dpi);
        else if (strcmp(k, "system_log_pixels") == 0)
            wine_sync_parse_state_entry(v, &st->sys_dpi);
    }
    fclose(f);
}

static inline void wine_sync_format_state_line(char *buf, size_t cap, size_t *off,
                                               const char *key, const struct wine_sync_key_state *ks) {
    if (ks->kind == WINE_STATE_UNSET || *off >= cap)
        return;
    int n = (ks->kind == WINE_STATE_OVERRIDDEN)
                ? snprintf(buf + *off, cap - *off, "%s=user\n", key)
                : snprintf(buf + *off, cap - *off, "%s=%u\n", key, ks->value);
    if (n > 0 && (size_t)n < cap - *off)
        *off += (size_t)n;
}

static inline void wine_sync_save_state(const char *prefix, const struct wine_sync_state *st) {
    char path[PATH_MAX + 64];
    if (snprintf(path, sizeof(path), "%s/.cranos-look-state", prefix) >= (int)sizeof(path))
        return;
    char buf[256];
    size_t off = 0;
    wine_sync_format_state_line(buf, sizeof(buf), &off, "apps_use_light_theme", &st->apps_light);
    wine_sync_format_state_line(buf, sizeof(buf), &off, "system_uses_light_theme", &st->sys_light);
    wine_sync_format_state_line(buf, sizeof(buf), &off, "user_log_pixels", &st->user_dpi);
    wine_sync_format_state_line(buf, sizeof(buf), &off, "system_log_pixels", &st->sys_dpi);
    if (off > 0)
        (void)wine_sync_atomic_write(prefix, path, buf, off, 0644);
}

/* Synchronizes `$WINEPREFIX/user.reg` (Dark/Light + Desktop LogPixels) and `$WINEPREFIX/system.reg`
 * (Hardware Profiles Fonts LogPixels). Returns 1 if any `.reg` file was updated, 0 if no-op, -1 on error. */
static inline int wine_registry_sync_prefix(const char *prefix,
                                            unsigned desktop_look,
                                            unsigned desktop_scale_120) {
    if (!prefix || !prefix[0])
        return 0;
    int has_look = (desktop_look == WINE_SYNC_LOOK_DARK || desktop_look == WINE_SYNC_LOOK_LIGHT);
    unsigned dpi = wine_sync_scale_to_dpi(desktop_scale_120);
    int has_dpi = (dpi != 0U);
    if (!has_look && !has_dpi)
        return 0;

    char user_reg_path[PATH_MAX + 32];
    if (snprintf(user_reg_path, sizeof(user_reg_path), "%s/user.reg", prefix) >= (int)sizeof(user_reg_path))
        return 0;

    /* Never create a stub user.reg before wineboot initializes the prefix. */
    char *user_in = NULL;
    size_t user_in_len = 0;
    mode_t user_mode = 0644;
    if (!wine_sync_read_file(user_reg_path, &user_in, &user_in_len, &user_mode))
        return 0;
    if (!wine_reg_has_v2_header(user_in, user_in_len)) {
        free(user_in);
        return 0;
    }

    struct wine_sync_state orig_state;
    wine_sync_load_state(prefix, &orig_state);
    struct wine_sync_state next_state = orig_state;

    uint32_t wanted_light = (desktop_look == WINE_SYNC_LOOK_LIGHT) ? 1U : 0U;
    struct wine_reg_target user_targets[3] = {
        {
            .section = "Software\\\\Microsoft\\\\Windows\\\\CurrentVersion\\\\Themes\\\\Personalize",
            .name = "AppsUseLightTheme",
            .wanted = wanted_light,
            .enabled = has_look,
            .allow_factory_default = 0,
            .factory_default = 0,
            .state = &next_state.apps_light,
        },
        {
            .section = "Software\\\\Microsoft\\\\Windows\\\\CurrentVersion\\\\Themes\\\\Personalize",
            .name = "SystemUsesLightTheme",
            .wanted = wanted_light,
            .enabled = has_look,
            .allow_factory_default = 0,
            .factory_default = 0,
            .state = &next_state.sys_light,
        },
        {
            .section = "Control Panel\\\\Desktop",
            .name = "LogPixels",
            .wanted = (uint32_t)dpi,
            .enabled = has_dpi,
            .allow_factory_default = 1,
            .factory_default = WINE_SYNC_DPI_DEFAULT,
            .state = &next_state.user_dpi,
        },
    };

    int updated_any = 0;
    char *user_out = NULL;
    size_t user_out_len = 0;
    int rc = wine_reg_update_buffer(user_in, user_in_len, user_targets, 3U, &user_out, &user_out_len);
    free(user_in);
    if (rc < 0)
        return -1;
    if (rc > 0) {
        if (wine_sync_atomic_write(prefix, user_reg_path, user_out, user_out_len, user_mode) != 0) {
            free(user_out);
            return -1;
        }
        free(user_out);
        updated_any = 1;
    }

    if (has_dpi) {
        char sys_reg_path[PATH_MAX + 32];
        if (snprintf(sys_reg_path, sizeof(sys_reg_path), "%s/system.reg", prefix) < (int)sizeof(sys_reg_path)) {
            char *sys_in = NULL;
            size_t sys_in_len = 0;
            mode_t sys_mode = 0644;
            if (wine_sync_read_file(sys_reg_path, &sys_in, &sys_in_len, &sys_mode)) {
                struct wine_reg_target sys_target = {
                    .section = "System\\\\CurrentControlSet\\\\Hardware Profiles\\\\Current\\\\Software\\\\Fonts",
                    .name = "LogPixels",
                    .wanted = (uint32_t)dpi,
                    .enabled = 1,
                    .allow_factory_default = 1,
                    .factory_default = WINE_SYNC_DPI_DEFAULT,
                    .state = &next_state.sys_dpi,
                };
                char *sys_out = NULL;
                size_t sys_out_len = 0;
                int src = wine_reg_update_buffer(sys_in, sys_in_len, &sys_target, 1U, &sys_out, &sys_out_len);
                free(sys_in);
                if (src > 0) {
                    if (wine_sync_atomic_write(prefix, sys_reg_path, sys_out, sys_out_len, sys_mode) == 0)
                        updated_any = 1;
                    free(sys_out);
                }
            }
        }
    }

    if (!wine_sync_state_equal(&orig_state, &next_state))
        wine_sync_save_state(prefix, &next_state);
    return updated_any;
}

static inline int wine_registry_sync_env(unsigned desktop_look, unsigned desktop_scale_120) {
    const char *prefix = getenv("WINEPREFIX");
    if (!prefix || !prefix[0])
        return 0;
    return wine_registry_sync_prefix(prefix, desktop_look, desktop_scale_120);
}
