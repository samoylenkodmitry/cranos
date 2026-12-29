/*
 * Compiled XKB keymap cache wrapper (`/usr/bin/xkbcomp`) for CranOS guests (#252).
 *
 * `Xvfb` and `Xwayland` invoke `/usr/bin/xkbcomp` on every container start to compile the
 * exact same static default XKB keymap (`evdev + us`) into `/tmp/server-<N>.xkm`.
 * On an exact byte-for-byte match of the stdin keymap spec + `-R/usr/share/X11/xkb` +
 * `-xkm - <out.xkm>`, this helper verifies the precompiled `.xkm` against its recorded byte
 * size and FNV-1a-64 digest and copies it directly in <1 ms.
 * On any mismatch, non-default flag, missing/corrupt/truncated cache, or write error, it
 * losslessly replays the full original stdin into `/usr/bin/xkbcomp.real` preserving its
 * exact argv, streams, and exit status.
 *
 * An image from an older builder has no cache. The guest tools bring one for it, and `cranos_root`
 * shows this program in the place of its `/usr/bin/xkbcomp`.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Image.base() uses this marker to distinguish the cache wrapper from the real xkbcomp binary. */
__attribute__((used)) static const char XKBCOMP_CACHE_MARKER[] = "cran-xkbcomp-cache-v1";

#define MAX_CACHE_SPEC_BYTES 4096U
#define MAX_CACHE_XKM_BYTES (256U * 1024U)

struct xkb_cache_cfg {
    const char *real_bin;
    const char *expected_root;
    const char *spec_path;
    const char *xkm_path;
    const char *meta_path;
};

#ifndef XKBCOMP_CACHE_TEST
static const struct xkb_cache_cfg PROD_XKB_CFG = {
    .real_bin = "/usr/bin/xkbcomp.real",
    .expected_root = "/usr/share/X11/xkb",
    .spec_path = "/mnt/etc/xkb-cache/default.spec",
    .xkm_path = "/mnt/etc/xkb-cache/default.xkm",
    .meta_path = "/mnt/etc/xkb-cache/default.meta",
};
/* `/mnt/usr` still shows the program of the image. */
static const struct xkb_cache_cfg TOOLS_XKB_CFG = {
    .real_bin = "/mnt/usr/bin/xkbcomp",
    .expected_root = "/usr/share/X11/xkb",
    .spec_path = "/mnt/cranos/xkb/default.spec",
    .xkm_path = "/mnt/cranos/xkb/default.xkm",
    .meta_path = "/mnt/cranos/xkb/default.meta",
};
#endif

static uint64_t fnv1a64(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static int ends_with(const char *s, const char *suffix) {
    size_t slen = strlen(s);
    size_t flen = strlen(suffix);
    return slen >= flen && strcmp(s + slen - flen, suffix) == 0;
}

/* Strict allowlist parser for Xorg's `xkbcomp -w N -R<root> -xkm - -em1 ... <out.xkm>` call. */
static int parse_xkbcomp_args(
    int argc,
    char **argv,
    const char *expected_root,
    const char **out_dst
) {
    int want_xkm = 0;
    const char *xkb_root = NULL;
    const char *pos[2] = { NULL, NULL };
    int n_pos = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "-xkm") == 0) {
            want_xkm = 1;
        } else if (strcmp(a, "-w") == 0 || strcmp(a, "-em1") == 0 ||
                   strcmp(a, "-emp") == 0 || strcmp(a, "-eml") == 0) {
            if (i + 1 >= argc) return 0;
            i++;
        } else if (strncmp(a, "-R", 2) == 0) {
            if (a[2] != '\0') {
                xkb_root = a + 2;
            } else {
                if (i + 1 >= argc) return 0;
                xkb_root = argv[++i];
            }
        } else if (strcmp(a, "-") == 0) {
            if (n_pos >= 2) return 0;
            pos[n_pos++] = a;
        } else if (a[0] == '-') {
            /* Any unrecognized option delegates directly to xkbcomp.real. */
            return 0;
        } else {
            if (n_pos >= 2) return 0;
            pos[n_pos++] = a;
        }
    }

    if (!want_xkm || n_pos != 2) return 0;
    if (strcmp(pos[0], "-") != 0) return 0;
    if (!pos[1][0] || strcmp(pos[1], "-") == 0 || !ends_with(pos[1], ".xkm")) return 0;
    if (!xkb_root || strcmp(xkb_root, expected_root) != 0) return 0;

    *out_dst = pos[1];
    return 1;
}

static int read_entire_file(const char *path, uint8_t *buf, size_t max_bytes, size_t *out_len) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (size_t)st.st_size > max_bytes) {
        close(fd);
        return -1;
    }
    size_t want = (size_t)st.st_size;
    size_t off = 0;
    while (off < want) {
        ssize_t n = read(fd, buf + off, want - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        if (n == 0) {
            close(fd);
            return -1;
        }
        off += (size_t)n;
    }
    /* Ensure file did not grow past expected size during read. */
    uint8_t extra = 0;
    ssize_t tail = read(fd, &extra, 1);
    close(fd);
    if (tail != 0) return -1;
    *out_len = off;
    return 0;
}

static int parse_xkm_meta(
    const char *path,
    size_t *out_xkm_size,
    uint64_t *out_xkm_hash,
    size_t *out_spec_size,
    uint64_t *out_spec_hash
) {
    uint8_t raw[160];
    size_t len = 0;
    if (read_entire_file(path, raw, sizeof(raw) - 1, &len) != 0) return -1;
    raw[len] = '\0';
    unsigned long long xkm_sz = 0, xkm_h = 0, spec_sz = 0, spec_h = 0;
    char trailing = '\0';
    if (sscanf((const char *)raw, "%llu %llx %llu %llx %c",
               &xkm_sz, &xkm_h, &spec_sz, &spec_h, &trailing) != 4) {
        return -1;
    }
    if (xkm_sz == 0 || xkm_sz > MAX_CACHE_XKM_BYTES ||
        spec_sz == 0 || spec_sz > MAX_CACHE_SPEC_BYTES) {
        return -1;
    }
    *out_xkm_size = (size_t)xkm_sz;
    *out_xkm_hash = (uint64_t)xkm_h;
    *out_spec_size = (size_t)spec_sz;
    *out_spec_hash = (uint64_t)spec_h;
    return 0;
}

static int write_all_exact(int fd, const uint8_t *data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        off += (size_t)n;
    }
    return 0;
}

static int write_xkm_output(const char *dst, const uint8_t *xkm, size_t xkm_len) {
    void (*prev_sig)(int) = signal(SIGXFSZ, SIG_IGN);
    int fd = open(dst, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (fd < 0) {
        signal(SIGXFSZ, prev_sig);
        return -1;
    }
    if (write_all_exact(fd, xkm, xkm_len) != 0) {
        close(fd);
        (void)unlink(dst);
        signal(SIGXFSZ, prev_sig);
        return -1;
    }
    if (close(fd) != 0) {
        (void)unlink(dst);
        signal(SIGXFSZ, prev_sig);
        return -1;
    }
    signal(SIGXFSZ, prev_sig);
    return 0;
}

static int exec_real_with_replay(
    const struct xkb_cache_cfg *cfg,
    char **argv,
    const uint8_t *prefix,
    size_t prefix_len,
    int stdin_eof
) {
    if (prefix_len > 0 || !stdin_eof) {
        int pfd[2];
        if (pipe(pfd) != 0) {
            perror("xkbcomp_cache: pipe");
            return 127;
        }
        pid_t feeder = fork();
        if (feeder < 0) {
            perror("xkbcomp_cache: fork");
            close(pfd[0]);
            close(pfd[1]);
            return 127;
        }
        if (feeder == 0) {
            signal(SIGPIPE, SIG_IGN);
            close(pfd[0]);
            close(STDOUT_FILENO);
            close(STDERR_FILENO);
            if (prefix_len > 0 && write_all_exact(pfd[1], prefix, prefix_len) != 0) {
                close(pfd[1]);
                _exit(0);
            }
            if (!stdin_eof) {
                uint8_t chunk[4096];
                for (;;) {
                    ssize_t n = read(STDIN_FILENO, chunk, sizeof(chunk));
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        break;
                    }
                    if (n == 0) break;
                    if (write_all_exact(pfd[1], chunk, (size_t)n) != 0) {
                        break;
                    }
                }
            }
            close(pfd[1]);
            _exit(0);
        }
        close(pfd[1]);
        if (dup2(pfd[0], STDIN_FILENO) < 0) {
            perror("xkbcomp_cache: dup2 stdin");
            close(pfd[0]);
            return 127;
        }
        close(pfd[0]);
    }

    execv(cfg->real_bin, argv);
    perror("xkbcomp_cache: exec real xkbcomp");
    return 127;
}

static int run_xkbcomp_cache(const struct xkb_cache_cfg *cfg, int argc, char **argv) {
    const char *dst = NULL;
    if (!parse_xkbcomp_args(argc, argv, cfg->expected_root, &dst)) {
        execv(cfg->real_bin, argv);
        perror("xkbcomp_cache: exec real xkbcomp");
        return 127;
    }

    uint8_t spec_buf[MAX_CACHE_SPEC_BYTES];
    size_t spec_len = 0;
    size_t expected_xkm_size = 0;
    uint64_t expected_xkm_hash = 0;
    size_t expected_spec_size = 0;
    uint64_t expected_spec_hash = 0;
    if (read_entire_file(cfg->spec_path, spec_buf, sizeof(spec_buf), &spec_len) != 0 ||
        parse_xkm_meta(cfg->meta_path, &expected_xkm_size, &expected_xkm_hash,
                       &expected_spec_size, &expected_spec_hash) != 0 ||
        spec_len != expected_spec_size ||
        fnv1a64(spec_buf, spec_len) != expected_spec_hash) {
        execv(cfg->real_bin, argv);
        perror("xkbcomp_cache: exec real xkbcomp");
        return 127;
    }

    /* Read up to spec_len + 1 bytes from stdin so inputs longer than spec_len never falsely match. */
    uint8_t in_buf[MAX_CACHE_SPEC_BYTES + 1U];
    size_t in_len = 0;
    int stdin_eof = 0;
    while (in_len <= spec_len) {
        ssize_t n = read(STDIN_FILENO, in_buf + in_len, (spec_len + 1U) - in_len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return exec_real_with_replay(cfg, argv, in_buf, in_len, 0);
        }
        if (n == 0) {
            stdin_eof = 1;
            break;
        }
        in_len += (size_t)n;
    }

    if (stdin_eof && in_len == spec_len && memcmp(in_buf, spec_buf, spec_len) == 0) {
        uint8_t *xkm_buf = malloc(expected_xkm_size);
        if (xkm_buf) {
            size_t actual_len = 0;
            if (read_entire_file(cfg->xkm_path, xkm_buf, expected_xkm_size, &actual_len) == 0 &&
                actual_len == expected_xkm_size &&
                fnv1a64(xkm_buf, actual_len) == expected_xkm_hash) {
                int wr_ok = (write_xkm_output(dst, xkm_buf, actual_len) == 0);
                free(xkm_buf);
                if (wr_ok) {
                    return 0;
                }
            } else {
                free(xkm_buf);
            }
        }
    }

    return exec_real_with_replay(cfg, argv, in_buf, in_len, stdin_eof);
}

#ifndef XKBCOMP_CACHE_TEST
int main(int argc, char **argv) {
    int own = access(PROD_XKB_CFG.real_bin, X_OK) == 0;
    struct xkb_cache_cfg cfg = own ? PROD_XKB_CFG : TOOLS_XKB_CFG;
    /* The X server of the common Linux sees only `/usr` of the image and the table of the tools (x_server.h). */
    if (own && access(cfg.meta_path, F_OK)) {
        cfg = TOOLS_XKB_CFG;
        cfg.real_bin = PROD_XKB_CFG.real_bin;
    } else if (!own && access(cfg.real_bin, X_OK)) {
        cfg.real_bin = "/usr/bin/xkbcomp";
    }
    return run_xkbcomp_cache(&cfg, argc, argv);
}
#endif
