/*
 * Minimal compiled native guest hot-path launcher (`/mnt/cranos_init`) for CranOS (#252).
 *
 * Replaces multi-process bash startup (`launch.sh` + `session.sh`) on the warm `base:{image}`
 * restore hot path for shared Zygote hosts, dedicated X11 apps, and Venus Wayland desktop apps
 * (including `CRANOS_OPEN_FILE`, `CRANOS_WEB=1` native net setup, `CRANOS_LIVE_SNAP=1`, and
 * optional `venus-output` DRM primary fd handoff):
 * - Decides eligibility BEFORE starting VFS, mounting anything, touching `/tmp/home`, staging
 *   `/tmp/open`, or spawning `/mnt/net`, falling back immediately to `/usr/bin/bash /mnt/launch.sh`
 *   for images with a prepared folder, DirectGPU, NVENC, VR, VFS_RO, SNAPSHOT_PREPARE, `:cow` overlays,
 *   legacy `.img` volumes, Venus+X11 fallback, or older prebuilt helpers. The log gets the reason.
 * - Executes scoped `vfs_ro --daemon`, direct `mount(MS_BIND)` syscalls, `~/Host/<alias>`
 *   symlinks, GTK/Qt bookmark seeding, atomic `CRANOS_OPEN_FILE` staging (preserving open inodes
 *   across same-basename re-opens), and Linux ioctl `cran0`/`usb0` interface setup (zero `ip`
 *   forks).
 * - Execs `/mnt/cranos_zygote` directly for shared groups, or supervises X11 / Venus Wayland
 *   sessions (matching `session.sh`'s exact keep-alive exit-12/13/14, app-index ordering,
 *   lazy `Xwayland` for `.x11` ctl apps, PID files, and silent control-FIFO contracts).
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "card_answer.h"
#include "child_exec.h"
#include "files_written.h"
#include "open_file_stage.h"
#include "session_services.h"
#include "x_server.h"
#include "gtk_renderer.h"

#ifdef __linux__
#include <arpa/inet.h>
#include <grp.h>
#include <net/if.h>
#include <net/route.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#endif

/* Image.base() writes etc/cran-init-v1 only when this marker is present in the binary. */
__attribute__((used)) static const char CRANOS_INIT_MARKER[] = "cran-init-v1";

#define MAX_MOUNTS 32
#define MAX_SPAWNED_PIDS 256

enum init_elig {
    ELIG_NATIVE = 0,
    ELIG_FALLBACK_SHELL = 1,
    ELIG_BAD_ARG = 64,
    ELIG_BAD_NET = 77,
    ELIG_BAD_MOUNT = 79,
};

struct mount_spec {
    char alias[36];
    int rw;
    int cow;
};

struct cranos_init_cfg {
    const char *self_bin;
    const char *mnt_dir;
    const char *tmp_dir;
    const char *run_dir;
    const char *home_dir;
    const char *host_dir;
    const char *grants_dir;
    const char *vfs_base_dir;
    const char *vfs_ready_file;
    const char *sys_net_dir;
    const char *net_bin;
    const char *net_ready_default;
    const char *net_log_path;
    const char *sound_dir;
    const char *dri_render_path;
    const char *dri_card_path;
    const char *venus_output_root_bin;
    const char *snap_wait_bin;
    const char *wl_headless_bin;
    const char *xwayland_bin;
    const char *x11_sock_path;
    const char *x11_ready_path;
    const char *x11_randr_lib;
    const char *ctl_fifo_path;
    const char *first_present_path;
    const char *no_window_path;
    const char *proc_dir;
    const char *output_path;
    const char *x11_pid_path;
    const char *wl_pid_path;
    const char *app_pid_path;
    const char *programs_path; /* open_again.sh writes the group of each later program here. */
    const char *mode_marker_path;
    const char *xvfb_bin;
    const char *x11_bin;
    const char *bash_bin;
    int drop_privs;
    int check_fuse_dev;
    int check_dri_char_dev;
    int check_sound_dev;
    int configure_net_ioctl;
};

#ifndef CRANOS_INIT_TEST
static const struct cranos_init_cfg PROD_CFG = {
    .self_bin = "/mnt/cranos_init",
    .mnt_dir = "/mnt",
    .tmp_dir = "/tmp",
    .run_dir = "/tmp/run",
    .home_dir = "/tmp/home",
    .host_dir = "/host",
    .grants_dir = "/grants",
    .vfs_base_dir = "/run/cranos-vfs",
    .vfs_ready_file = "/tmp/cranos-vfs-scoped.ready",
    .sys_net_dir = "/sys/class/net",
    .net_bin = "/mnt/net",
    .net_ready_default = "/tmp/cranos-net.ready",
    .net_log_path = NULL,
    .sound_dir = "/dev/snd",
    .dri_render_path = "/dev/dri/renderD128",
    .dri_card_path = "/dev/dri/card0",
    .venus_output_root_bin = "/venus-output",
    .snap_wait_bin = "/mnt/cranos_snap_wait",
    .wl_headless_bin = "/mnt/wl_headless",
    .xwayland_bin = "/usr/bin/Xwayland",
    .x11_sock_path = "/tmp/.X11-unix/X0",
    .x11_ready_path = "/tmp/cranos-x11-ready",
    .x11_randr_lib = NULL,
    .ctl_fifo_path = "/tmp/cranos-ctl.fifo",
    .first_present_path = "/tmp/cranos-first-present",
    .no_window_path = "/tmp/cranos-no-window",
    .proc_dir = "/proc",
    .output_path = "/tmp/output",
    .x11_pid_path = "/tmp/cranos-x11.pid",
    .wl_pid_path = "/tmp/cranos-wl.pid",
    .app_pid_path = "/tmp/cranos-app.pid",
    .programs_path = "/tmp/cranos-programs",
    .mode_marker_path = "/tmp/cranos-init.mode",
    .xvfb_bin = "/usr/bin/Xvfb",
    .x11_bin = "/mnt/x11",
    .bash_bin = "/usr/bin/bash",
    .drop_privs = 1,
    .check_fuse_dev = 1,
    .check_dri_char_dev = 1,
    .check_sound_dev = 1,
    .configure_net_ioctl = 1,
};
#endif

static volatile sig_atomic_t g_init_stop = 0;

static void on_init_signal(int sig) {
    (void)sig;
    g_init_stop = 1;
}

static int64_t init_mono_ms(void) {
    struct timespec ts = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)ts.tv_nsec / 1000000LL;
}

static int env_eq_one(const char *name) {
    const char *v = getenv(name);
    return v && strcmp(v, "1") == 0;
}

static int env_nonempty(const char *name) {
    const char *v = getenv(name);
    return v && v[0] != '\0';
}

static int valid_prog_name(const char *s) {
    if (!s || !s[0]) return 0;
    size_t n = strlen(s);
    if (n > 48) return 0;
    if (!isalnum((unsigned char)s[0])) return 0;
    for (size_t i = 1; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '_' && c != '-') return 0;
    }
    return 1;
}

static int valid_mount_alias(const char *s) {
    if (!s || !s[0]) return 0;
    size_t n = strlen(s);
    if (n > 32) return 0;
    if (!isalnum((unsigned char)s[0])) return 0;
    for (size_t i = 1; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '_' && c != '-') return 0;
    }
    return 1;
}

/* Parses CRANOS_MOUNTS (`alias:ro,alias2:rw`). Returns mount count >= 0, or -1 on invalid spec. */
static int parse_mounts_csv(const char *csv, struct mount_spec *out, size_t max_out) {
    if (!csv || !csv[0]) return 0;
    size_t count = 0;
    const char *p = csv;
    while (*p) {
        const char *comma = strchr(p, ',');
        size_t len = comma ? (size_t)(comma - p) : strlen(p);
        if (len > 0) {
            if (count >= max_out || len >= 64) return -1;
            char tok[64];
            memcpy(tok, p, len);
            tok[len] = '\0';
            char *colon = strchr(tok, ':');
            if (!colon) return -1;
            *colon = '\0';
            const char *alias = tok;
            const char *mode = colon + 1;
            if (!valid_mount_alias(alias)) return -1;
            struct mount_spec spec;
            memset(&spec, 0, sizeof(spec));
            snprintf(spec.alias, sizeof(spec.alias), "%s", alias);
            if (strcmp(mode, "ro") == 0) {
                spec.rw = 0;
            } else if (strcmp(mode, "rw") == 0) {
                spec.rw = 1;
            } else if (strcmp(mode, "cow") == 0) {
                spec.cow = 1;
            } else {
                return -1;
            }
            out[count++] = spec;
        }
        if (!comma) break;
        p = comma + 1;
    }
    return (int)count;
}

static int path_exists(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0;
}

static int path_is_dir(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int path_is_reg_file(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int path_is_char_dev(const char *path) {
    struct stat st;
    return path && stat(path, &st) == 0 && S_ISCHR(st.st_mode);
}

static int dri_node_ready(const struct cranos_init_cfg *cfg, const char *path) {
    if (!path || !path[0]) return 0;
    return cfg->check_dri_char_dev ? path_is_char_dev(path) : path_exists(path);
}

static void mkdir_p(const char *path, mode_t mode) {
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, mode);
            *p = '/';
        }
    }
    (void)mkdir(tmp, mode);
}

static void chown_if_needed(const char *path, uid_t uid, gid_t gid, int drop_privs) {
    if (!drop_privs) return;
    struct stat st;
    if (lstat(path, &st) != 0) return;
    if (st.st_uid == uid && st.st_gid == gid) return;
    if (chown(path, uid, gid) != 0) {
        /* FUSE dir-home may decline chown when already mapped to uid/gid 1000. */
        (void)errno;
    }
}

static int write_file_exact(const char *path, const char *data, size_t len, mode_t mode) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, mode);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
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
    close(fd);
    return 0;
}

static int append_file_exact(const char *path, const char *data, size_t len, mode_t mode) {
    int fd = open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, mode);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, data + off, len - off);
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
    close(fd);
    return 0;
}

static void write_pid_file(const char *path, pid_t pid) {
    if (!path || !path[0]) return;
    char buf[32];
    int n = snprintf(buf, sizeof(buf), "%d\n", (int)pid);
    if (n > 0) {
        (void)write_file_exact(path, buf, (size_t)n, 0644);
    }
}

static int should_use_wayland(const struct cranos_init_cfg *cfg, const char *prog) {
    if (!env_eq_one("CRANOS_VENUS") || !env_eq_one("CRANOS_WAYLAND")) return 0;
    if (!dri_node_ready(cfg, cfg->dri_render_path)) return 0;
    if (!cfg->wl_headless_bin || access(cfg->wl_headless_bin, X_OK) != 0) return 0;
    char x11_flag[320];
    snprintf(x11_flag, sizeof(x11_flag), "%s/apps/%s.x11", cfg->mnt_dir, prog);
    return !path_exists(x11_flag);
}

/* A direct start of a VR game has no window of the program itself. launch.sh shows its mirror window with Wayland. */
static int starts_vr_game(void) {
    const char *file = getenv("CRANOS_OPEN_FILE");
    const char *name = file ? strrchr(file, '/') : NULL;
    return env_nonempty("CRANVR_LAUNCH_APPID") || (file && strcmp(name ? name + 1 : file, "cranvr_launch.env") == 0);
}

/* A program with the graphics card that uses X11. */
static int should_use_x11_with_card(const struct cranos_init_cfg *cfg, const char *prog) {
    if (!env_eq_one("CRANOS_VENUS") || !dri_node_ready(cfg, cfg->dri_render_path)) return 0;
    if (!env_eq_one("CRANOS_WAYLAND")) return 1;
    char x11_flag[320];
    snprintf(x11_flag, sizeof(x11_flag), "%s/apps/%s.x11", cfg->mnt_dir, prog);
    return path_exists(x11_flag) && !starts_vr_game();
}

static int resolve_venus_output(
    const struct cranos_init_cfg *cfg,
    const char *prog,
    char *out,
    size_t out_sz
) {
    if (!env_eq_one("CRANOS_VENUS") || !env_eq_one("CRANOS_WAYLAND")) return 0;
    if (!dri_node_ready(cfg, cfg->dri_card_path)) return 0;
    char x11_flag[320];
    snprintf(x11_flag, sizeof(x11_flag), "%s/apps/%s.x11", cfg->mnt_dir, prog);
    if (path_exists(x11_flag)) return 0;
    if (cfg->venus_output_root_bin && cfg->venus_output_root_bin[0] &&
        access(cfg->venus_output_root_bin, X_OK) == 0) {
        snprintf(out, out_sz, "%s", cfg->venus_output_root_bin);
        return 1;
    }
    char mnt_owner[320];
    snprintf(mnt_owner, sizeof(mnt_owner), "%s/venus-output", cfg->mnt_dir);
    if (access(mnt_owner, X_OK) == 0) {
        snprintf(out, out_sz, "%s", mnt_owner);
        return 1;
    }
    return 0;
}

/* The option or the file of the image for which a session needs launch.sh. */
static const char *g_shell_reason = "";

static enum init_elig needs_shell(const char *reason) {
    g_shell_reason = reason;
    return ELIG_FALLBACK_SHELL;
}

/* An older kernel loads the sound card as a module. launch.sh does this. */
static int speakers_ready(const struct cranos_init_cfg *cfg) {
    char marker[320], helper[320], card[384];
    snprintf(marker, sizeof(marker), "%s/etc/cran-audio-v1", cfg->mnt_dir);
    snprintf(helper, sizeof(helper), "%s/vr_audio", cfg->mnt_dir);
    snprintf(card, sizeof(card), "%s/pcmC0D1c", cfg->sound_dir ? cfg->sound_dir : "");
    return path_is_reg_file(marker) && access(helper, X_OK) == 0 &&
           (cfg->check_sound_dev ? path_is_char_dev(card) : path_exists(card));
}

/* Decides hot-path eligibility BEFORE starting VFS, mounting, staging files, or spawning net. */
static enum init_elig check_hot_path_eligibility(
    const struct cranos_init_cfg *cfg,
    const char *prog,
    struct mount_spec *mounts,
    int *out_mount_count,
    int *out_need_scoped_vfs,
    int *out_use_wayland
) {
    *out_mount_count = 0;
    *out_need_scoped_vfs = 0;
    *out_use_wayland = 0;

    char check[320];
    snprintf(check, sizeof(check), "%s/etc/cran-guest", cfg->mnt_dir);
    if (access(check, R_OK) != 0) return ELIG_BAD_ARG;
    if (!valid_prog_name(prog)) return ELIG_BAD_ARG;

    int is_zygote = (strcmp(prog, "zygote") == 0);
    if (strcmp(prog, "base") == 0) {
        return needs_shell("base");
    }
    if (is_zygote) {
        snprintf(check, sizeof(check), "%s/cranos_zygote", cfg->mnt_dir);
        if (access(check, X_OK) != 0) return ELIG_BAD_ARG;
    } else {
        snprintf(check, sizeof(check), "%s/apps/%s.sh", cfg->mnt_dir, prog);
        if (!path_is_reg_file(check)) return ELIG_BAD_ARG;
    }

    if (!env_eq_one("CRANOS_SKIP_BASE_INIT")) return needs_shell("CRANOS_SKIP_BASE_INIT");
    if (strcmp(prog, "shared") == 0 || strcmp(prog, "pkgbuilder") == 0) return needs_shell("a tool of CranOS");
    /* launch.sh puts the changes of the home on top of a folder that the image brings. */
    snprintf(check, sizeof(check), "%s/prefix", cfg->mnt_dir);
    if (access(check, F_OK) == 0) return needs_shell("a prepared folder");

    int mcnt = parse_mounts_csv(getenv("CRANOS_MOUNTS"), mounts, MAX_MOUNTS);
    if (mcnt < 0) return ELIG_BAD_MOUNT;
    *out_mount_count = mcnt;

    static const char *const switches[] = {
        "CRANOS_HOME", "CRANOS_VR_BUS", "CRANOS_VR_AUDIO", "CRANOS_DIRECT_GPU",
        "CRANOS_NVENC", "CRANOS_VFS_RO", "CRANOS_SNAPSHOT_PREPARE",
    };
    static const char *const values[] = {"CRANOS_VR_PORT", "CRANOS_VR_UDP_PORTS", "WINEPREFIX"};
    for (size_t i = 0; i < sizeof(switches) / sizeof(switches[0]); i++) {
        if (env_eq_one(switches[i])) return needs_shell(switches[i]);
    }
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); i++) {
        if (env_nonempty(values[i])) return needs_shell(values[i]);
    }
    if (env_eq_one("CRANOS_AUDIO") && !speakers_ready(cfg)) return needs_shell("CRANOS_AUDIO");
    for (int i = 0; i < mcnt; i++) {
        if (mounts[i].cow) return needs_shell("a folder with own changes");
    }

    int want_venus = env_eq_one("CRANOS_VENUS");
    int want_wayland = env_eq_one("CRANOS_WAYLAND");
    if (!is_zygote) {
        if (want_venus) {
            if (should_use_wayland(cfg, prog)) {
                *out_use_wayland = 1;
            } else if (!should_use_x11_with_card(cfg, prog)) {
                /* A missing wl_headless or renderD128 stays on session.sh. */
                return needs_shell("CRANOS_VENUS without Wayland");
            }
        } else if (want_wayland) {
            return needs_shell("CRANOS_WAYLAND without CRANOS_VENUS");
        }
    }

    int dir_home = env_eq_one("CRANOS_DIR_HOME");
    int has_mounts_env = env_nonempty("CRANOS_MOUNTS");
    const char *grants_env = getenv("CRANOS_GRANTS");
    int allow_grants = (!grants_env || !grants_env[0] || strcmp(grants_env, "1") == 0);
    char vfs_bin[320];
    snprintf(vfs_bin, sizeof(vfs_bin), "%s/vfs_ro", cfg->mnt_dir);
    int has_vfs_bin = (access(vfs_bin, X_OK) == 0);
    char fuse_ko[320];
    snprintf(fuse_ko, sizeof(fuse_ko), "%s/fuse.ko", cfg->mnt_dir);
    int has_fuse_dev = cfg->check_fuse_dev ? path_is_char_dev("/dev/fuse") : 1;
    int has_fuse_ko = path_is_reg_file(fuse_ko);

    int need_scoped = (dir_home || has_mounts_env ||
                       (allow_grants && has_vfs_bin && (has_fuse_dev || has_fuse_ko)));
    *out_need_scoped_vfs = need_scoped;
    if (need_scoped) {
        if (!has_vfs_bin) return (dir_home || has_mounts_env) ? ELIG_BAD_MOUNT : needs_shell("vfs_ro");
        char daemon_marker[320];
        snprintf(daemon_marker, sizeof(daemon_marker), "%s/etc/cran-vfs-daemon-v1", cfg->mnt_dir);
        if (!path_is_reg_file(daemon_marker) || !has_fuse_dev) {
            return needs_shell("cran-vfs-daemon-v1");
        }
    }

    if (env_eq_one("CRANOS_WEB")) {
        if (!cfg->net_bin || access(cfg->net_bin, X_OK) != 0) {
            return ELIG_BAD_NET;
        }
    }
    return ELIG_NATIVE;
}

/* Seeds ~/Host/<alias> symlinks and GTK/Qt bookmarks byte-for-byte compatible with launch.sh. */
static void seed_home_and_bookmarks(
    const struct cranos_init_cfg *cfg,
    const struct mount_spec *mounts,
    int mcnt
) {
    static const char *const rel_dirs[] = {
        "Host",
        ".config",
        ".config/gtk-3.0",
        "config",
        "config/gtk-3.0",
    };
    char path[384];
    for (size_t i = 0; i < sizeof(rel_dirs) / sizeof(rel_dirs[0]); i++) {
        snprintf(path, sizeof(path), "%s/%s", cfg->home_dir, rel_dirs[i]);
        mkdir_p(path, 0755);
        chown_if_needed(path, 1000, 1000, cfg->drop_privs);
    }

    char bm_lines[MAX_MOUNTS][448];
    char bm_urls[MAX_MOUNTS][384];
    int n_bm = 0;
    for (int i = 0; i < mcnt && n_bm < MAX_MOUNTS; i++) {
        char target[320];
        snprintf(target, sizeof(target), "%s/%.32s", cfg->host_dir, mounts[i].alias);
        if (!path_is_dir(target)) continue;
        char link_path[384];
        snprintf(link_path, sizeof(link_path), "%s/Host/%.32s", cfg->home_dir, mounts[i].alias);
        struct stat lst;
        if (lstat(link_path, &lst) != 0 && errno == ENOENT) {
            if (symlink(target, link_path) != 0) {
                /* Non-fatal if home forbids symlinks; bookmark still points directly to target. */
                (void)errno;
            }
        }
        snprintf(bm_urls[n_bm], sizeof(bm_urls[n_bm]), "file://%s", target);
        snprintf(bm_lines[n_bm], sizeof(bm_lines[n_bm]), "file://%s Host: %.32s",
                 target, mounts[i].alias);
        n_bm++;
    }

    if (n_bm == 0) return;

    char gtk_body[4096];
    int gpos = snprintf(gtk_body, sizeof(gtk_body), "file://%s/Host Host\n", cfg->home_dir);
    for (int i = 0; i < n_bm && gpos > 0 && (size_t)gpos < sizeof(gtk_body); i++) {
        gpos += snprintf(gtk_body + gpos, sizeof(gtk_body) - (size_t)gpos, "%s\n", bm_lines[i]);
    }

    char qt_urls[2048];
    int upos = snprintf(qt_urls, sizeof(qt_urls), "file://%s, file://%s/Host",
                        cfg->home_dir, cfg->home_dir);
    for (int i = 0; i < n_bm && upos > 0 && (size_t)upos < sizeof(qt_urls); i++) {
        upos += snprintf(qt_urls + upos, sizeof(qt_urls) - (size_t)upos, ", %s", bm_urls[i]);
    }
    char qt_body[4608];
    int qlen = snprintf(qt_body, sizeof(qt_body),
                        "[FileDialog]\nshortcuts=%s\nsidebarUrls=%s\n", qt_urls, qt_urls);

    static const char *const cfg_dirs[] = { ".config", "config" };
    for (size_t i = 0; i < 2; i++) {
        struct stat st;
        char gtk_file[384];
        snprintf(gtk_file, sizeof(gtk_file), "%s/%s/gtk-3.0/bookmarks", cfg->home_dir, cfg_dirs[i]);
        if (lstat(gtk_file, &st) != 0 && errno == ENOENT && gpos > 0) {
            if (write_file_exact(gtk_file, gtk_body, (size_t)gpos, 0644) == 0) {
                chown_if_needed(gtk_file, 1000, 1000, cfg->drop_privs);
            }
        }
        char qt_file[384];
        snprintf(qt_file, sizeof(qt_file), "%s/%s/QtProject.conf", cfg->home_dir, cfg_dirs[i]);
        if (lstat(qt_file, &st) != 0 && errno == ENOENT && qlen > 0) {
            if (write_file_exact(qt_file, qt_body, (size_t)qlen, 0644) == 0) {
                chown_if_needed(qt_file, 1000, 1000, cfg->drop_privs);
            }
        }
    }
}

/*
 * Validates and stages CRANOS_OPEN_FILE via shared `open_file_stage.h` matching launch.sh.
 */
static int stage_open_file(const struct cranos_init_cfg *cfg) {
    const char *raw = getenv("CRANOS_OPEN_FILE");
    if (!raw || !raw[0]) return 0;
    char staged[512];
    int rc = cranos_stage_open_file_path(
        raw, cfg->grants_dir, cfg->tmp_dir, cfg->drop_privs,
        "cranos_init", staged, sizeof(staged));
    if (rc < 0) return -1;
    if (rc == 0) {
        unsetenv("CRANOS_OPEN_FILE");
        return 0;
    }
    if (strcmp(staged, raw) != 0) {
        setenv("CRANOS_OPEN_FILE", staged, 1);
    }
    return 0;
}

#ifdef __linux__
static int configure_ipv4_iface_linux(
    const char *ifname,
    uint32_t ip_host,
    uint32_t mask_host,
    int add_default_route
) {
    int s = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (s < 0) return -1;

    struct ifreq ifr;
    memset(&ifr, 0, sizeof(ifr));
    snprintf(ifr.ifr_name, sizeof(ifr.ifr_name), "%s", ifname);

    if (ip_host != 0U) {
        struct sockaddr_in *sin = (struct sockaddr_in *)&ifr.ifr_addr;
        sin->sin_family = AF_INET;
        sin->sin_addr.s_addr = htonl(ip_host);
        if (ioctl(s, SIOCSIFADDR, &ifr) != 0) {
            close(s);
            return -1;
        }

        memset(&ifr.ifr_addr, 0, sizeof(ifr.ifr_addr));
        sin->sin_family = AF_INET;
        sin->sin_addr.s_addr = htonl(mask_host);
        if (ioctl(s, SIOCSIFNETMASK, &ifr) != 0) {
            close(s);
            return -1;
        }
    }

    if (ioctl(s, SIOCGIFFLAGS, &ifr) != 0) {
        close(s);
        return -1;
    }
    ifr.ifr_flags |= IFF_UP;
    if (ioctl(s, SIOCSIFFLAGS, &ifr) != 0) {
        close(s);
        return -1;
    }

    if (add_default_route) {
        struct rtentry rt;
        memset(&rt, 0, sizeof(rt));
        struct sockaddr_in *dst = (struct sockaddr_in *)&rt.rt_dst;
        struct sockaddr_in *gen = (struct sockaddr_in *)&rt.rt_genmask;
        dst->sin_family = AF_INET;
        dst->sin_addr.s_addr = htonl(0U);
        gen->sin_family = AF_INET;
        gen->sin_addr.s_addr = htonl(0U);
        rt.rt_flags = RTF_UP;
        rt.rt_dev = (char *)ifname;
        if (ioctl(s, SIOCADDRT, &rt) != 0 && errno != EEXIST) {
            close(s);
            return -1;
        }
    }

    close(s);
    return 0;
}
#endif

static void terminate_and_reap_child(pid_t pid, int grace_ms) {
    if (pid <= 1) return;
    (void)kill(pid, SIGTERM);
    int64_t deadline = init_mono_ms() + grace_ms;
    for (;;) {
        pid_t w = waitpid(pid, NULL, WNOHANG);
        if (w == pid || (w < 0 && errno == ECHILD)) return;
        if (init_mono_ms() >= deadline) break;
        struct timespec ts = {0, 2000000}; /* 2 ms */
        nanosleep(&ts, NULL);
    }
    (void)kill(pid, SIGKILL);
    for (;;) {
        pid_t w = waitpid(pid, NULL, 0);
        if (w == pid || (w < 0 && errno != EINTR)) break;
    }
}

/* Spawns /mnt/net and configures cran0/usb0 identically to launch.sh without invoking `ip`. */
static int setup_web_network(const struct cranos_init_cfg *cfg, pid_t *out_net_pid) {
    if (out_net_pid) *out_net_pid = -1;
    if (!env_eq_one("CRANOS_WEB")) return 0;
    if (!cfg->net_bin || access(cfg->net_bin, X_OK) != 0) return 77;

    const char *env_ready = getenv("CRANOS_NET_READY");
    const char *net_ready = (env_ready && env_ready[0]) ? env_ready : cfg->net_ready_default;
    (void)unlink(net_ready);

    pid_t net_pid = fork();
    if (net_pid < 0) return 11;
    if (net_pid == 0) {
        setenv("CRANOS_NET_READY", net_ready, 1);
        exec_guest_child((char *[]){ (char *)cfg->net_bin, NULL });
        _exit(127);
    }

    char cran0_dir[384], usb0_dir[384];
    snprintf(cran0_dir, sizeof(cran0_dir), "%s/cran0", cfg->sys_net_dir);
    snprintf(usb0_dir, sizeof(usb0_dir), "%s/usb0", cfg->sys_net_dir);

    int64_t t0 = init_mono_ms();
    int64_t deadline = t0 + 1300;
    for (;;) {
        if (g_init_stop) {
            terminate_and_reap_child(net_pid, 200);
            return 11;
        }
        if (path_is_reg_file(net_ready)) break;
        if (path_is_dir(cran0_dir) && !path_is_dir(usb0_dir)) break;
        int wst = 0;
        if (waitpid(net_pid, &wst, WNOHANG) == net_pid) {
            return 11;
        }
        int64_t now = init_mono_ms();
        if (now >= deadline) break;
        struct timespec ts = {0, (now - t0 < 50) ? 1000000L : 5000000L};
        nanosleep(&ts, NULL);
    }

    int has_cran0 = path_is_dir(cran0_dir);
    int has_usb0 = path_is_dir(usb0_dir);
    int has_ready = path_is_reg_file(net_ready);
    if ((!has_cran0 && !has_usb0) || (has_usb0 && !has_ready)) {
        terminate_and_reap_child(net_pid, 200);
        return 11;
    }

    if (has_cran0) {
        if (cfg->configure_net_ioctl) {
#ifdef __linux__
            if (configure_ipv4_iface_linux("cran0", 0x0A4D0002U, 0xFFFFFFFCU, 1) != 0) {
                terminate_and_reap_child(net_pid, 200);
                return 1;
            }
#endif
        } else if (cfg->net_log_path && cfg->net_log_path[0]) {
            const char *line = "cran0 10.77.0.2/30 up default\n";
            (void)append_file_exact(cfg->net_log_path, line, strlen(line), 0644);
        }
    }
    if (has_usb0) {
        if (cfg->configure_net_ioctl) {
#ifdef __linux__
            if (configure_ipv4_iface_linux("usb0", 0U, 0U, 0) != 0) {
                terminate_and_reap_child(net_pid, 200);
                return 1;
            }
#endif
        } else if (cfg->net_log_path && cfg->net_log_path[0]) {
            const char *line = "usb0 up\n";
            (void)append_file_exact(cfg->net_log_path, line, strlen(line), 0644);
        }
    }

    int wst = 0;
    if (waitpid(net_pid, &wst, WNOHANG) == net_pid || kill(net_pid, 0) != 0) {
        return 1;
    }
    if (out_net_pid) *out_net_pid = net_pid;
    return 0;
}

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

/* The tools of CranOS in an image. `is_own_tool` in cranos-runtime has the same names. */
static int is_own_tool(const char *prog) {
    return strcmp(prog, "shared") == 0 || strcmp(prog, "venuscheck") == 0 ||
           strcmp(prog, "nvencprobe") == 0 || strcmp(prog, "pkgbuilder") == 0;
}

static int append_ctl_app(char ***out_list, size_t *out_len, size_t *out_cap, const char *name, size_t len) {
    if (*out_len == *out_cap) {
        size_t next_cap = (*out_cap == 0) ? 64U : (*out_cap * 2U);
        char **grown = realloc(*out_list, next_cap * sizeof(*grown));
        if (!grown) return -1;
        *out_list = grown;
        *out_cap = next_cap;
    }
    char *copy = malloc(len + 1U);
    if (!copy) return -1;
    memcpy(copy, name, len);
    copy[len] = '\0';
    (*out_list)[(*out_len)++] = copy;
    return 0;
}

static void free_ctl_apps(char **list, size_t len) {
    for (size_t i = 0; i < len; i++) {
        free(list[i]);
    }
    free(list);
}

static int collect_ctl_apps(const struct cranos_init_cfg *cfg, char ***out_list, size_t *out_len) {
    *out_list = NULL;
    *out_len = 0;
    size_t cap = 0;
    const char *raw = getenv("CRANOS_CTL_APPS");
    if (raw && raw[0]) {
        const char *p = raw;
        while (*p) {
            const char *c = strchr(p, ',');
            size_t len = c ? (size_t)(c - p) : strlen(p);
            if (len > 0) {
                if (append_ctl_app(out_list, out_len, &cap, p, len) != 0) {
                    free_ctl_apps(*out_list, *out_len);
                    *out_list = NULL;
                    *out_len = 0;
                    return -1;
                }
            }
            if (!c) break;
            p = c + 1;
        }
        return 0;
    }

    char apps_dir[320];
    snprintf(apps_dir, sizeof(apps_dir), "%s/apps", cfg->mnt_dir);
    DIR *dir = opendir(apps_dir);
    if (!dir) return 0;

    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        size_t len = strlen(de->d_name);
        if (len <= 3 || strcmp(de->d_name + len - 3, ".sh") != 0) continue;
        char full[384];
        snprintf(full, sizeof(full), "%s/%s", apps_dir, de->d_name);
        if (!path_is_reg_file(full)) continue;
        size_t base_len = len - 3;
        if (base_len == 0 || base_len >= 64) continue;
        char base[64];
        memcpy(base, de->d_name, base_len);
        base[base_len] = '\0';
        if (is_own_tool(base)) continue;
        if (append_ctl_app(out_list, out_len, &cap, base, base_len) != 0) {
            closedir(dir);
            free_ctl_apps(*out_list, *out_len);
            *out_list = NULL;
            *out_len = 0;
            return -1;
        }
    }
    closedir(dir);

    if (*out_len > 1) {
        qsort(*out_list, *out_len, sizeof((*out_list)[0]), cmp_str_ptr);
    }
    return 0;
}

static void dump_output_tail(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    char buf[8192];
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > (off_t)(sizeof(buf) - 1)) {
        (void)lseek(fd, -(off_t)(sizeof(buf) - 1), SEEK_END);
    }
    size_t total = 0;
    while (total < sizeof(buf) - 1) {
        ssize_t n = read(fd, buf + total, sizeof(buf) - 1 - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    close(fd);
    if (total == 0) return;
    buf[total] = '\0';
    int lines = 0;
    size_t start = total;
    while (start > 0) {
        start--;
        if (buf[start] == '\n' && start < total - 1) {
            lines++;
            if (lines >= 32) {
                start++;
                break;
            }
        }
    }
    size_t rem = total - start;
    const char *p = buf + start;
    while (rem > 0) {
        ssize_t wr = write(STDOUT_FILENO, p, rem);
        if (wr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        p += (size_t)wr;
        rem -= (size_t)wr;
    }
}

static int parse_nonneg_decimal(const char *s, long *out) {
    if (!s || !s[0]) return -1;
    long val = 0;
    for (const char *p = s; *p; p++) {
        if (!isdigit((unsigned char)*p)) return -1;
        if (val > 100000L) return -1;
        val = val * 10L + (*p - '0');
    }
    *out = val;
    return 0;
}

static int status_to_code(int st) {
    if (WIFEXITED(st)) return WEXITSTATUS(st);
    if (WIFSIGNALED(st)) return 128 + WTERMSIG(st);
    return 1;
}

/* The graphics card can be busy with other programs, so a start takes its time. A server that ends does not
 * use this time. */
#define DISPLAY_WAIT_MS 20000

static int wait_for_display_inproc(pid_t server_pid, const char *sock_path, int timeout_ms, int *server_status) {
    int64_t deadline = init_mono_ms() + timeout_ms;
    for (;;) {
        int st = 0;
        pid_t w = waitpid(server_pid, &st, WNOHANG);
        if (w == server_pid) {
            if (server_status) *server_status = st;
            return -1;
        }
        struct stat sst;
        if (stat(sock_path, &sst) == 0 && S_ISSOCK(sst.st_mode)) {
            return 0;
        }
        if (g_init_stop || init_mono_ms() >= deadline) {
            return -1;
        }
        struct timespec ts = {0, 1000000}; /* 1 ms */
        nanosleep(&ts, NULL);
    }
}

static int drop_to_unprivileged(const struct cranos_init_cfg *cfg) {
#ifdef __linux__
    if (cfg->drop_privs && getuid() == 0) {
        if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) {
            perror("cranos_init: drop privileges");
            return -1;
        }
    }
#else
    (void)cfg;
#endif
    return 0;
}

/* The programs play into the first half of the loopback card. vr_audio gives the second half to the desktop. */
static int start_speakers(const struct cranos_init_cfg *cfg) {
    char path[640];
    DIR *dir = opendir(cfg->sound_dir);
    if (!dir) return -1;
    int bad = 0;
    struct dirent *entry;
    while ((entry = readdir(dir))) {
        snprintf(path, sizeof(path), "%s/%s", cfg->sound_dir, entry->d_name);
        if (cfg->check_sound_dev ? !path_is_char_dev(path) : !path_is_reg_file(path)) continue;
        if ((cfg->drop_privs && chown(path, 1000, 1000) != 0) || chmod(path, 0666) != 0) bad = 1;
    }
    closedir(dir);
    if (bad) return -1;
    snprintf(path, sizeof(path), "%s/vr_audio", cfg->mnt_dir);
    pid_t p = fork();
    if (p == 0) {
#ifdef __linux__
        /* The busy programs of the guest must not hold up its sound. */
        (void)setrlimit(RLIMIT_RTPRIO, &(struct rlimit){10, 10});
#endif
        if (drop_to_unprivileged(cfg) != 0) _exit(1);
        exec_guest_child((char *[]){ path, "--speakers", NULL });
        _exit(127);
    }
    return p < 0 ? -1 : 0;
}

static int open_dri_card_fd197(const char *card_path) {
    int fd = open(card_path, O_RDWR);
    if (fd < 0) return -1;
    if (fd != 197) {
        if (dup2(fd, 197) < 0) {
            close(fd);
            return -1;
        }
        close(fd);
    }
    int flags = fcntl(197, F_GETFD);
    if (flags >= 0 && (flags & FD_CLOEXEC)) {
        (void)fcntl(197, F_SETFD, flags & ~FD_CLOEXEC);
    }
    return 0;
}

struct running_entry {
    pid_t pid;
    char name[64];
};

/* The file with the answer of the card. It is empty in a session without this question. */
static char g_card_answer[384];

/* The X server of a guest has no DRI3, so it cannot take a picture from the graphics card. Mesa then copies each
 * picture into shared memory. Without this a 3D program ends at its first picture. The GLX library of Mesa refuses the
 * card on a server without DRI3. LIBGL_KOPPER_DRI2 lets it draw with the card there too. */
static void copy_pictures_to_x11(void) {
    setenv("MESA_VK_WSI_DEBUG", "sw", 0);
    setenv("LIBGL_KOPPER_DRI2", "1", 0);
}

static pid_t spawn_client_app(
    const struct cranos_init_cfg *cfg,
    const char *prog_name,
    int append_output,
    int force_x11_under_wl
) {
    char script[320];
    snprintf(script, sizeof(script), "%s/apps/%s.sh", cfg->mnt_dir, prog_name);
    if (!path_is_reg_file(script)) return -1;

    pid_t p = fork();
    if (p < 0) return -1;
    if (p == 0) {
        (void)setpgid(0, 0);
        int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (append_output ? O_APPEND : O_TRUNC);
        int ofd = open(cfg->output_path, flags, 0644);
        if (ofd >= 0) {
            (void)dup2(ofd, STDOUT_FILENO);
            (void)dup2(ofd, STDERR_FILENO);
            close(ofd);
        }
        if (force_x11_under_wl) {
            unsetenv("WAYLAND_DISPLAY");
            unsetenv("CRANOS_WAYLAND");
            setenv("CRANOS_X11_GEOMETRY", "1280x720", 1);
            setenv("DISPLAY", ":0", 1);
            setenv("GDK_BACKEND", "x11", 1);
            copy_pictures_to_x11();
        }
        if (g_card_answer[0]) {
            char apps[320];
            snprintf(apps, sizeof(apps), "%s/apps", cfg->mnt_dir);
            wait_for_card_answer(apps, prog_name, g_card_answer, DISPLAY_WAIT_MS);
        }
        char *argv[] = { (char *)cfg->bash_bin, script, NULL };
        exec_guest_child(argv);
        _exit(127);
    }
    /* Both processes do this, so the group exists before the first signal. */
    (void)setpgid(p, p);
    write_pid_file(cfg->app_pid_path, p);
    return p;
}

/* A program that ends gets this time after its last write. */
#define PROGRAM_QUIET_MS 5000

/* Reaps the children that have ended. Returns the number of process groups that still run. */
static size_t reap_groups(const pid_t *groups, size_t n) {
    while (waitpid(-1, NULL, WNOHANG) > 0) {}
    size_t live = 0;
    for (size_t i = 0; i < n; i++) {
        live += groups[i] > 1 && (kill(-groups[i], 0) == 0 || errno == EPERM);
    }
    return live;
}

/* Sends a signal to all programs. Waits for their end, or until nothing writes a file for this time. */
static size_t end_groups(const pid_t *groups, size_t n, int signal_nr, int quiet_ms) {
    for (size_t i = 0; i < n; i++) {
        if (groups[i] > 1) (void)kill(-groups[i], signal_nr);
    }
    struct write_watch watch = {0};
    size_t live;
    while ((live = reap_groups(groups, n)) > 0 && ms_without_write(&watch, init_mono_ms()) < quiet_ms) {
        struct timespec ts = {0, 2000000}; /* 2 ms */
        nanosleep(&ts, NULL);
    }
    return live;
}

/* Adds the programs that open_again.sh started for a later file. Returns the new number of groups. */
static size_t add_later_programs(const char *path, pid_t *groups, size_t n, size_t max) {
    FILE *file = fopen(path, "r");
    if (!file) return n;
    char line[32];
    while (n < max && fgets(line, sizeof(line), file)) {
        long group = strtol(line, NULL, 10);
        if (group > 1 && group <= INT32_MAX) groups[n++] = (pid_t)group;
    }
    fclose(file);
    return n;
}

/* The programs end first, so they can write their files and still have their display. The services end next, because
 * the programs use them. Each client is the first process of its own process group. */
static void kill_all_session_procs(
    const struct cranos_init_cfg *cfg,
    pid_t primary,
    pid_t bridge,
    pid_t xwl_pid,
    const pid_t *clients,
    size_t n_clients
) {
    pid_t groups[2 * MAX_SPAWNED_PIDS];
    for (size_t i = 0; i < n_clients; i++) groups[i] = clients[i];
    size_t n = add_later_programs(cfg->programs_path, groups, n_clients, 2 * MAX_SPAWNED_PIDS);
    if (end_groups(groups, n, SIGTERM, PROGRAM_QUIET_MS) > 0) {
        (void)end_groups(groups, n, SIGKILL, 500);
    }
    /* The programs and their children have the number of this session. The bus tells its address to its services. */
    char session[48], bus[400] = "";
    const char *address = getenv("DBUS_SESSION_BUS_ADDRESS");
    snprintf(session, sizeof(session), "CRANOS_SESSION_PID=%ld", (long)getpid());
    if (address && *address) snprintf(bus, sizeof(bus), "DBUS_STARTER_ADDRESS=%s", address);
    (void)end_services(cfg->proc_dir, geteuid(), (const char *const[]){session, bus, NULL});
    const pid_t display[] = {bridge, xwl_pid, primary};
    for (size_t i = 0; i < 3; i++) {
        if (display[i] > 1 && kill(display[i], 0) == 0) terminate_and_reap_child(display[i], 250);
    }
}

struct session_supervisor {
    int is_wayland;
    int ctl_fd;
    const char *prog;
    pid_t primary_pid;
    const char *primary_name;
    pid_t bridge_pid;
    const char *bridge_name;
    /* The second display process: Xwayland of a Wayland session, or wl_headless below the Xwayland of an X11 session. */
    pid_t xwl_pid;
    char **ctl_apps;
    size_t n_ctl_apps;
    char line_buf[128];
    size_t line_len;
    pid_t all_clients[MAX_SPAWNED_PIDS];
    size_t all_clients_cnt;
    /* The clients whose first process still runs. */
    struct running_entry running[MAX_SPAWNED_PIDS];
    size_t running_cnt;
    /* The last client that failed. */
    char failed_msg[160];
    int failed_status;
    int seen_first_present;
    /* Since this time no window is there. */
    int64_t no_window_since_ms;
    unsigned long long window_gone; /* The same moment as in /proc. */
    /* Since this time also no program runs. */
    int64_t no_program_since_ms;
};

static void ensure_xwayland_running(const struct cranos_init_cfg *cfg, struct session_supervisor *st) {
    if (st->xwl_pid > 1 && kill(st->xwl_pid, 0) == 0) {
        int wst = 0;
        if (waitpid(st->xwl_pid, &wst, WNOHANG) != st->xwl_pid) {
            return;
        }
        st->xwl_pid = -1;
    }
    if (!cfg->xwayland_bin || access(cfg->xwayland_bin, X_OK) != 0) return;

    pid_t xp = fork();
    if (xp < 0) return;
    if (xp == 0) {
        char xlog[384];
        snprintf(xlog, sizeof(xlog), "%s/xwayland.log", cfg->tmp_dir);
        int lfd = open(xlog, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (lfd >= 0) {
            (void)dup2(lfd, STDOUT_FILENO);
            (void)dup2(lfd, STDERR_FILENO);
            close(lfd);
        }
        char *argv[] = {
            (char *)cfg->xwayland_bin, ":0", "-shm",
            "-geometry", "1280x720", "-nolisten", "tcp", "-noreset",
            NULL,
        };
        exec_x_server(argv);
        _exit(127);
    }
    st->xwl_pid = xp;
    (void)wait_for_display_inproc(xp, cfg->x11_sock_path, DISPLAY_WAIT_MS, NULL);
}

static void add_client(struct session_supervisor *st, pid_t pid, const char *name) {
    if (st->all_clients_cnt < MAX_SPAWNED_PIDS) st->all_clients[st->all_clients_cnt++] = pid;
    if (st->running_cnt < MAX_SPAWNED_PIDS) {
        struct running_entry *entry = &st->running[st->running_cnt++];
        entry->pid = pid;
        snprintf(entry->name, sizeof(entry->name), "%s", name);
    }
}

static void drain_ctl_fifo(const struct cranos_init_cfg *cfg, struct session_supervisor *st) {
    if (st->ctl_fd < 0) return;
    char rbuf[64];
    for (;;) {
        ssize_t rn = read(st->ctl_fd, rbuf, sizeof(rbuf));
        if (rn <= 0) break;
        for (ssize_t i = 0; i < rn; i++) {
            if (rbuf[i] == '\n') {
                st->line_buf[st->line_len] = '\0';
                long idx = -1;
                if (parse_nonneg_decimal(st->line_buf, &idx) == 0 &&
                    idx >= 0 && (size_t)idx <= st->n_ctl_apps) {
                    const char *target = (idx == 0) ? st->prog : st->ctl_apps[(size_t)idx - 1U];
                    int force_x11 = 0;
                    if (st->is_wayland) {
                        char x11_flag[320];
                        snprintf(x11_flag, sizeof(x11_flag), "%s/apps/%s.x11", cfg->mnt_dir, target);
                        if (path_exists(x11_flag) && cfg->xwayland_bin &&
                            access(cfg->xwayland_bin, X_OK) == 0) {
                            ensure_xwayland_running(cfg, st);
                            force_x11 = 1;
                        }
                    }
                    pid_t cp = spawn_client_app(cfg, target, 1, force_x11);
                    if (cp > 0) add_client(st, cp, target);
                }
                st->line_len = 0;
            } else if (rbuf[i] != '\r' && st->line_len + 1 < sizeof(st->line_buf)) {
                st->line_buf[st->line_len++] = rbuf[i];
            }
        }
    }
}

/* Call this before the children are reaped. A client that failed before the frame of another client
 * does not count. */
static void look_for_first_frame(const struct cranos_init_cfg *cfg, struct session_supervisor *sess) {
    if (sess->seen_first_present || access(cfg->first_present_path, F_OK) != 0) return;
    sess->seen_first_present = 1;
    sess->failed_msg[0] = '\0';
    sess->failed_status = 0;
}

static void record_reaped_child(
    struct session_supervisor *sess,
    pid_t w,
    int wst,
    int *primary_exited,
    int *primary_st,
    int *bridge_exited,
    int *bridge_st
) {
    if (w == sess->primary_pid) {
        *primary_exited = 1;
        *primary_st = wst;
        return;
    }
    if (sess->bridge_pid > 0 && w == sess->bridge_pid) {
        *bridge_exited = 1;
        *bridge_st = wst;
        return;
    }
    if (sess->xwl_pid > 0 && w == sess->xwl_pid) {
        sess->xwl_pid = -1;
        return;
    }
    for (size_t k = 0; k < sess->running_cnt; k++) {
        if (sess->running[k].pid == w) {
            int c = status_to_code(wst);
            if (c != 0) {
                snprintf(sess->failed_msg, sizeof(sess->failed_msg),
                         "%s ended with status %d", sess->running[k].name, c);
                sess->failed_status = c;
            } else if (sess->seen_first_present) {
                sess->failed_msg[0] = '\0';
                sess->failed_status = 0;
            }
            sess->running[k] = sess->running[--sess->running_cnt];
            break;
        }
    }
    /* The first process of a program can end before the rest of its group. */
    for (size_t k = sess->all_clients_cnt; k-- > 0;) {
        if (kill(-sess->all_clients[k], 0) != 0) {
            sess->all_clients[k] = sess->all_clients[--sess->all_clients_cnt];
        }
    }
}

/* The time since the start of this Linux, in ticks as in /proc/<number>/stat. */
static unsigned long long read_uptime(const char *proc_dir) {
    char path[640];
    unsigned long long seconds = 0, hundredths = 0;
    snprintf(path, sizeof(path), "%s/uptime", proc_dir);
    FILE *file = fopen(path, "re");
    if (!file) return 0;
    if (fscanf(file, "%llu.%2llu", &seconds, &hundredths) != 2) seconds = hundredths = 0;
    fclose(file);
    return seconds * 100ULL + hundredths;
}

/* The services of the container have started before this moment. The first program starts later. The clock of a process
 * has steps of 10 ms, so a service can have the same time. Its number then tells the order. */
static unsigned long long session_began;
static int last_service;

static int read_last_process(const char *proc_dir) {
    char path[640];
    int number = 0;
    snprintf(path, sizeof(path), "%s/loadavg", proc_dir);
    FILE *file = fopen(path, "re");
    if (!file) return 0;
    if (fscanf(file, "%*s %*s %*s %*s %d", &number) != 1) number = 0;
    fclose(file);
    return number;
}

/* The end of the last window. */
struct last_window {
    int quit;                /* The person ended the programs. No later window is wanted. */
    unsigned long long gone; /* The time of this end. */
};

#define BUS_WINDOW_TICKS 3000ULL /* A process from the message bus gets this time for its first window. */
#define BUS_ASKED_TICKS 1000ULL  /* A program asks the bus for its next window at most this time before its own end. */
#define BUS_LOADS_TICKS 200ULL   /* A process has loaded its libraries after this time. */
#define BUS_REST_TICKS 1000ULL   /* It has ended its work after this time without a change. */
#define BUS_FIRST_TICKS 100ULL   /* The first look at a process tells nothing about its work. */
#define QUIT_FIRST_TICKS 30ULL   /* The same after a Quit, for a process with an open file. */

static unsigned long long add_text(unsigned long long sum, const char *text) {
    while (*text) sum = (sum ^ (unsigned char)*text++) * 1099511628211ULL;
    return sum;
}

/* The output of the programs goes into one file. A new line of any program moves its place for all of them. */
static int is_log(const struct cranos_init_cfg *cfg, const struct stat *file) {
    struct stat log;
    for (int i = 0; i < 3; i++) {
        if ((i < 2 ? fstat(i + 1, &log) : stat(cfg->output_path, &log)) == 0 && log.st_dev == file->st_dev &&
            log.st_ino == file->st_ino) {
            return 1;
        }
    }
    return 0;
}

/* Counts the files that a process has open for writing, and makes a sum of them and of its places in them. Returns -1
 * when Linux tells nothing about this process. */
static int sum_written_files(const struct cranos_init_cfg *cfg, const char *number, unsigned long long *sum) {
    char path[640], line[80], place[80];
    int told = 0, count = 0;
    *sum = 14695981039346656037ULL;
    snprintf(path, sizeof(path), "%s/%s/fd", cfg->proc_dir, number);
    DIR *fds = opendir(path);
    struct dirent *entry;
    while (fds && (entry = readdir(fds))) {
        struct stat st;
        if (!isdigit((unsigned char)entry->d_name[0])) continue;
        told = 1;
        if (fstatat(dirfd(fds), entry->d_name, &st, 0) != 0 || !S_ISREG(st.st_mode) || is_log(cfg, &st)) continue;
        snprintf(path, sizeof(path), "%s/%s/fdinfo/%s", cfg->proc_dir, number, entry->d_name);
        FILE *info = fopen(path, "re");
        unsigned long long one = add_text(*sum, entry->d_name);
        unsigned flags = 0;
        while (info && fgets(line, sizeof(line), info)) {
            if (sscanf(line, "pos: %79s", place) == 1 || sscanf(line, "ino: %79s", place) == 1) {
                one = add_text(add_text(one, " "), place);
            }
            (void)sscanf(line, "flags: %o", &flags);
        }
        if (info) fclose(info);
        if (flags & 3) {
            *sum = one;
            count++;
        }
    }
    if (fds) closedir(fds);
    return told ? count : -1;
}

/* A process without a library for a display cannot show a window. */
static int can_show_window(const char *proc_dir, const char *number) {
    static const char *const libraries[] = {"/libX11.so", "/libxcb.so", "/libwayland-client.so"};
    char path[640], *line = NULL;
    size_t size = 0;
    int found = 0;
    snprintf(path, sizeof(path), "%s/%s/maps", proc_dir, number);
    FILE *file = fopen(path, "re");
    if (!file) return 1;
    while (!found && getline(&line, &size, file) >= 0) {
        for (int i = 0; i < 3; i++) found |= strstr(line, libraries[i]) != NULL;
    }
    free(line);
    fclose(file);
    return found;
}

/* See bus_process_counts() in session.sh. */
static int bus_process_counts(const struct cranos_init_cfg *cfg, const char *number, const struct guest_process *p,
                              unsigned long long now, const struct last_window *last) {
    static struct {
        int process, shows;
        unsigned long long files, works_until;
    } known[32];
    static unsigned next;
    unsigned long long files;
    int count = sum_written_files(cfg, number, &files);
    if (count < 0) return 1;
    int process = atoi(number);
    unsigned at = 0;
    while (at < 32 && known[at].process != process) at++;
    if (at == 32) {
        at = next++ % 32;
        known[at].process = process;
        known[at].shows = -1;
        known[at].works_until = now + (!last->quit ? BUS_FIRST_TICKS : count ? QUIT_FIRST_TICKS : 0);
    } else if (known[at].files != files || p->state == 'D') {
        known[at].works_until = now + BUS_REST_TICKS;
    }
    known[at].files = files;
    if (known[at].works_until > now) return 1;
    if (last->quit || p->start + BUS_ASKED_TICKS < last->gone || p->start + BUS_WINDOW_TICKS <= now) return 0;
    if (p->start + BUS_LOADS_TICKS > now) return 1;
    if (known[at].shows < 0) known[at].shows = can_show_window(cfg->proc_dir, number);
    return known[at].shows;
}

/* See any_program_runs() in session.sh. With `names` the list goes on after the first program and collects all. */
static int find_programs(const struct cranos_init_cfg *cfg, const struct last_window *last, char *names, size_t size) {
    static const char *const services[] = {
        "cranos", "dbus-", "xdg-dbus-proxy", "gpg-agent", "ssh-agent", "pipewire", "wireplumber", "pulseaudio",
        "kioworker", "ibus-",
    };
    /* The message bus puts these names into the environment of a process. It does not stay its parent. */
    static const char *const from_bus[] = {"DBUS_STARTER_ADDRESS=", "DBUS_STARTER_BUS_TYPE=", NULL};
    DIR *proc = opendir(cfg->proc_dir);
    if (!proc) return 0;
    const unsigned long long now = read_uptime(cfg->proc_dir);
    int found = 0, any = 0;
    struct dirent *entry;
    while ((names || !any) && (entry = readdir(proc))) {
        struct guest_process process;
        const char *number = entry->d_name;
        if (!isdigit((unsigned char)number[0]) || !read_process(cfg->proc_dir, number, &process)) continue;
        found = process.user == geteuid() && process.state != 'Z' && process.group != (int)getpgrp() &&
                (process.start > session_began || (process.start == session_began && atoi(number) > last_service));
        for (size_t i = 0; found && i < sizeof(services) / sizeof(services[0]); i++) {
            found = strncmp(process.name, services[i], strlen(services[i])) != 0;
        }
        if (found && has_entry(cfg->proc_dir, number, from_bus)) {
            found = bus_process_counts(cfg, number, &process, now, last);
        }
        any |= found;
        size_t used = found && names ? strlen(names) : size;
        if (used < size) snprintf(names + used, size - used, "%s%s", used ? " " : "", process.name);
    }
    closedir(proc);
    return any;
}

/* The display process writes "quit" into its file when the person ended the programs. */
static struct last_window read_last_window(const struct cranos_init_cfg *cfg, unsigned long long gone) {
    struct last_window last = {.gone = gone};
    char text[4] = "";
    int file = open(cfg->no_window_path, O_RDONLY | O_CLOEXEC);
    last.quit = file >= 0 && read(file, text, sizeof(text)) == sizeof(text) && memcmp(text, "quit", 4) == 0;
    if (file >= 0) close(file);
    return last;
}


/* The session ends after this time without a window and without a program. The program can ask the message
 * bus for the process with its next window and end at once. The bus needs a moment to start this process. */
#define EMPTY_SESSION_MS 150
/* A program that failed can leave processes that never end. The session ends after this time without a window. */
#define FAILED_SESSION_MS 1000

static int is_empty_session(const struct cranos_init_cfg *cfg, struct session_supervisor *sess) {
    if (!sess->seen_first_present || sess->running_cnt > 0 || access(cfg->no_window_path, F_OK) != 0) {
        sess->no_window_since_ms = sess->no_program_since_ms = 0;
        return 0;
    }
    int64_t now = init_mono_ms();
    if (sess->no_window_since_ms == 0) {
        sess->no_window_since_ms = now;
        sess->window_gone = read_uptime(cfg->proc_dir);
    }
    const struct last_window last = read_last_window(cfg, sess->window_gone);
    if (find_programs(cfg, &last, NULL, 0)) {
        sess->no_program_since_ms = 0;
        return sess->failed_status != 0 && now - sess->no_window_since_ms >= FAILED_SESSION_MS;
    }
    if (sess->no_program_since_ms == 0) sess->no_program_since_ms = now;
    return now - sess->no_program_since_ms >= EMPTY_SESSION_MS;
}

/* Shared session supervisor for both X11 and Venus Wayland sessions. */
static int run_session_supervisor(
    const struct cranos_init_cfg *cfg,
    struct session_supervisor *sess
) {
    pid_t first_client = spawn_client_app(cfg, sess->prog, 0, 0);
    if (first_client < 0) {
        kill_all_session_procs(cfg, sess->primary_pid, sess->bridge_pid, sess->xwl_pid, NULL, 0);
        return 127;
    }
    add_client(sess, first_client, sess->prog);

    if (!env_eq_one("CRANOS_KEEP_ALIVE")) {
        int rc = 0;
        for (;;) {
            int st = 0;
            pid_t w = waitpid(-1, &st, 0);
            if (w < 0) {
                if (errno == EINTR && !g_init_stop) continue;
                break;
            }
            if (w == sess->primary_pid ||
                (sess->bridge_pid > 0 && w == sess->bridge_pid) ||
                (sess->xwl_pid > 0 && w == sess->xwl_pid) ||
                w == first_client) {
                rc = status_to_code(st);
                break;
            }
        }
        kill_all_session_procs(cfg, sess->primary_pid, sess->bridge_pid, sess->xwl_pid,
                               sess->all_clients, sess->all_clients_cnt);
        dump_output_tail(cfg->output_path);
        return rc;
    }

    int primary_exited = 0, bridge_exited = 0;
    int primary_st = 0, bridge_st = 0;
    for (int i = 0; i < 50 && !g_init_stop; i++) {
        struct stat st;
        if (stat(cfg->ctl_fifo_path, &st) == 0 && S_ISFIFO(st.st_mode)) break;
        look_for_first_frame(cfg, sess);
        int wst = 0;
        pid_t w;
        while ((w = waitpid(-1, &wst, WNOHANG)) > 0) {
            record_reaped_child(sess, w, wst, &primary_exited, &primary_st,
                                &bridge_exited, &bridge_st);
        }
        if (primary_exited || bridge_exited) break;
        struct timespec ts = {0, 10000000}; /* 10 ms */
        nanosleep(&ts, NULL);
    }

    struct stat fst;
    if (!primary_exited && !bridge_exited &&
        (stat(cfg->ctl_fifo_path, &fst) != 0 || !S_ISFIFO(fst.st_mode))) {
        (void)mkfifo(cfg->ctl_fifo_path, 0600);
    }
    if (!primary_exited && !bridge_exited) {
        sess->ctl_fd = open(cfg->ctl_fifo_path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    }

    (void)collect_ctl_apps(cfg, &sess->ctl_apps, &sess->n_ctl_apps);

    while (!g_init_stop && !primary_exited && !bridge_exited) {
        look_for_first_frame(cfg, sess);
        int wst = 0;
        pid_t w;
        while ((w = waitpid(-1, &wst, WNOHANG)) > 0) {
            record_reaped_child(sess, w, wst, &primary_exited, &primary_st,
                                &bridge_exited, &bridge_st);
        }
        if (primary_exited || bridge_exited) break;

        drain_ctl_fifo(cfg, sess);

        int no_frame = !sess->seen_first_present && sess->failed_status != 0 && sess->running_cnt == 0;
        if (no_frame || is_empty_session(cfg, sess)) {
            if (sess->ctl_fd >= 0) close(sess->ctl_fd);
            free_ctl_apps(sess->ctl_apps, sess->n_ctl_apps);
            kill_all_session_procs(cfg, sess->primary_pid, sess->bridge_pid, sess->xwl_pid,
                                   sess->all_clients, sess->all_clients_cnt);
            dump_output_tail(cfg->output_path);
            if (sess->failed_status != 0) {
                printf("%s%s\n", sess->failed_msg, no_frame ? " before a frame" : "");
            }
            fflush(stdout);
            return no_frame ? 14 : sess->failed_status;
        }

        if (sess->ctl_fd >= 0) {
            struct pollfd pfd = { .fd = sess->ctl_fd, .events = POLLIN };
            int pr = poll(&pfd, 1, 50);
            if (pr > 0 && (pfd.revents & POLLIN)) {
                drain_ctl_fifo(cfg, sess);
            }
        } else {
            struct timespec ts = {0, 50000000}; /* 50 ms */
            nanosleep(&ts, NULL);
        }
    }

    if (sess->ctl_fd >= 0) close(sess->ctl_fd);
    free_ctl_apps(sess->ctl_apps, sess->n_ctl_apps);
    char left[200] = "";
    if (sess->seen_first_present && access(cfg->no_window_path, F_OK) == 0) {
        const struct last_window last = read_last_window(cfg, sess->window_gone);
        (void)find_programs(cfg, &last, left, sizeof(left));
    }
    kill_all_session_procs(cfg, sess->primary_pid, sess->bridge_pid, sess->xwl_pid,
                           sess->all_clients, sess->all_clients_cnt);
    dump_output_tail(cfg->output_path);

    int rc = 0;
    if (primary_exited) {
        int c = status_to_code(primary_st);
        if (c != 0) {
            printf("%s ended with status %d\n", sess->primary_name, c);
            rc = 13;
        }
    }
    if (bridge_exited && sess->bridge_name) {
        int c = status_to_code(bridge_st);
        if (c != 0) {
            printf("%s ended with status %d\n", sess->bridge_name, c);
            rc = 13;
        }
    }
    /* CranOS ends a session that does not end itself after a Quit. These processes are the reason, and the log of
     * CranOS shows them. */
    for (char *c = left; *c; c++) *c = isprint((unsigned char)*c) ? *c : '?';
    if (rc == 0 && left[0]) printf("[left] %s\n", left);
    fflush(stdout);
    return rc;
}

static int prepare_session_process(const struct cranos_init_cfg *cfg) {
    session_began = read_uptime(cfg->proc_dir);
    last_service = read_last_process(cfg->proc_dir);
    if (drop_to_unprivileged(cfg) != 0) return -1;
    if (!env_nonempty("XDG_DATA_DIRS")) {
        setenv("XDG_DATA_DIRS", "/usr/share:/usr/local/share", 1);
    }
    if (chdir(cfg->home_dir) != 0 && chdir(cfg->tmp_dir) != 0) {
        perror("cranos_init: chdir");
        return -1;
    }
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_init_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    /* The display process asks this process to end the session. */
    char pid[16];
    snprintf(pid, sizeof(pid), "%ld", (long)getpid());
    setenv("CRANOS_SESSION_PID", pid, 1);
    (void)unlink(cfg->programs_path);
    (void)unlink(cfg->no_window_path);
#ifdef __linux__
    /* Reap the processes that outlive the first process of a program. */
    (void)prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
#endif
    return 0;
}

static int x11_randr_enabled(const struct cranos_init_cfg *cfg) {
    char marker[320];
    snprintf(marker, sizeof(marker), "%s/etc/cran-x11-randr-v1", cfg->mnt_dir);
    if (!path_is_reg_file(marker)) return 0;
    if (cfg->x11_randr_lib) return path_exists(cfg->x11_randr_lib);
    return path_exists("/usr/lib/libXrandr.so.2") ||
           path_exists("/usr/lib64/libXrandr.so.2") ||
           path_exists("/usr/lib/x86_64-linux-gnu/libXrandr.so.2");
}

static void wait_for_x11_ready(pid_t bridge, const char *ready_path, int timeout_ms) {
    int64_t deadline = init_mono_ms() + timeout_ms;
    while (init_mono_ms() < deadline) {
        if (path_exists(ready_path)) return;
        siginfo_t si;
        memset(&si, 0, sizeof(si));
        int rc = waitid(P_PID, (id_t)bridge, &si, WEXITED | WNOHANG | WNOWAIT);
        if ((rc == 0 && si.si_pid == bridge) || (rc < 0 && errno != EINTR)) return;
        struct timespec ts = {0, 1000000};
        nanosleep(&ts, NULL);
    }
}

static void use_card_drivers(void) {
    setenv("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/virtio_icd.json", 1);
    setenv("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/virtio_icd.json", 1);
    setenv("MESA_LOADER_DRIVER_OVERRIDE", "zink", 1);
    setenv("GALLIUM_DRIVER", "zink", 1);
    setenv("LIBGL_ALWAYS_SOFTWARE", "0", 1);
}

/* Starts wl_headless for the Xwayland of an X11 session. It needs no graphics card itself. The X11 bridge brings the keys
 * to Xwayland. With a keyboard of wl_headless Xwayland would compile one more keyboard table before its first client. */
static pid_t start_display_below_xwayland(const struct cranos_init_cfg *cfg) {
    char *argv[] = {
        (char *)cfg->wl_headless_bin, "--no-vulkan", "--width", "1120", "--height", "700",
        "--drm", (char *)cfg->dri_render_path, "--socket", "xwayland-0", NULL,
    };
    pid_t display = fork();
    if (display == 0) {
        setenv("CRANOS_WL_KEYBOARD", "0", 1);
        exec_guest_child(argv);
        _exit(127);
    }
    return display;
}

/* Native X11 session launcher matching session.sh keep-alive & exit-10/12/13/14 contracts. */
static int run_native_x11_session(const struct cranos_init_cfg *cfg, const char *prog) {
    if (prepare_session_process(cfg) != 0) return 126;

    int card = should_use_x11_with_card(cfg, prog);
    pid_t below = -1;
    /* Without this extension the screen has the size of the window from its start. */
    pid_t stored = x11_randr_enabled(cfg) ? take_x_server() : -1;
    if (stored < 0) end_x_server();
    if (card) {
        use_card_drivers();
        copy_pictures_to_x11();
        unsetenv("CRANOS_WAYLAND");
        unsetenv("WAYLAND_DISPLAY");
        if (stored < 0 && cfg->wl_headless_bin && access(cfg->wl_headless_bin, X_OK) == 0 &&
            cfg->xwayland_bin && access(cfg->xwayland_bin, X_OK) == 0) {
            const char *run = getenv("XDG_RUNTIME_DIR");
            char socket[384];
            snprintf(socket, sizeof(socket), "%s/xwayland-0", run && run[0] ? run : cfg->run_dir);
            below = start_display_below_xwayland(cfg);
            if (below < 0) return 12;
            if (wait_for_display_inproc(below, socket, DISPLAY_WAIT_MS, NULL) != 0) {
                terminate_and_reap_child(below, 200);
                return 12;
            }
        }
    } else {
        draw_gtk_without_opengl();
    }

    int use_randr = below < 0 && x11_randr_enabled(cfg);
    char ready_buf[320];
    const char *ready_path = cfg->x11_ready_path;
    if (!ready_path || !ready_path[0]) {
        snprintf(ready_buf, sizeof(ready_buf), "%s/cranos-x11-ready", cfg->tmp_dir);
        ready_path = ready_buf;
    }

    pid_t server = stored > 0 ? stored : fork();
    if (server < 0) {
        if (below > 0) terminate_and_reap_child(below, 200);
        return 10;
    }
    if (server == 0 && below > 0) {
        setenv("WAYLAND_DISPLAY", "xwayland-0", 1);
        char *argv[] = {
            (char *)cfg->xwayland_bin, ":0", "-shm", "-geometry", "1120x700", "-nolisten", "tcp", "-noreset", NULL,
        };
        exec_x_server(argv);
        _exit(127);
    }
    if (server == 0) {
        char fresh[320];
        snprintf(fresh, sizeof(fresh), "%s/cranos/fresh_screen.so", cfg->mnt_dir);
        setenv("LD_PRELOAD", fresh, 1);
        char *argv[] = {
            (char *)cfg->xvfb_bin, ":0",
            "-screen", "0", use_randr ? "3840x2160x24" : "1120x700x24",
            "-nolisten", "tcp", "-noreset",
            card ? "+extension" : "-extension", "GLX",
            NULL,
        };
        exec_x_server(argv);
        _exit(127);
    }

    int server_st = 0;
    if (wait_for_display_inproc(server, cfg->x11_sock_path, DISPLAY_WAIT_MS, &server_st) != 0) {
        terminate_and_reap_child(server, 200);
        if (below > 0) terminate_and_reap_child(below, 200);
        return 10;
    }

    if (use_randr) (void)unlink(ready_path);
    pid_t bridge = fork();
    if (bridge < 0) {
        terminate_and_reap_child(server, 200);
        if (below > 0) terminate_and_reap_child(below, 200);
        return 13;
    }
    if (bridge == 0) {
        if (use_randr) {
            const char *geom = getenv("CRANOS_X11_GEOMETRY");
            setenv("CRANOS_X11_INIT_MODE", (geom && geom[0]) ? geom : "1120x700", 1);
            setenv("CRANOS_X11_READY", ready_path, 1);
        }
        char *argv[] = { (char *)cfg->x11_bin, NULL };
        exec_guest_child(argv);
        _exit(127);
    }
    write_pid_file(cfg->x11_pid_path, bridge);
    if (use_randr) wait_for_x11_ready(bridge, ready_path, 1000);

    struct session_supervisor sess;
    memset(&sess, 0, sizeof(sess));
    sess.is_wayland = 0;
    sess.ctl_fd = -1;
    sess.prog = prog;
    sess.primary_pid = server;
    sess.primary_name = "X server";
    sess.bridge_pid = bridge;
    sess.bridge_name = "X11 bridge";
    sess.xwl_pid = below;
    return run_session_supervisor(cfg, &sess);
}

/* Native Venus Wayland session launcher matching session.sh keep-alive & exit-12/13/14 contracts. */
static int run_native_wayland_session(const struct cranos_init_cfg *cfg, const char *prog) {
    if (prepare_session_process(cfg) != 0) return 126;
    end_x_server();

    use_card_drivers();
    setenv("GBM_BACKEND", "venus", 1);
    setenv("GBM_BACKENDS_PATH", "/usr/lib/gbm", 1);
    setenv("WAYLAND_DISPLAY", "wayland-0", 1);
    setenv("MOZ_ENABLE_WAYLAND", "1", 1);
    setenv("GDK_BACKEND", "wayland", 1);
    unsetenv("DISPLAY");

    const char *xdg_run = getenv("XDG_RUNTIME_DIR");
    if (!xdg_run || !xdg_run[0]) xdg_run = cfg->run_dir;

    g_card_answer[0] = '\0';
    unsetenv("CRANOS_WL_OPAQUE_FD_FILE");
    char venus_core_marker[320];
    snprintf(venus_core_marker, sizeof(venus_core_marker), "%s/etc/cran-venus-core", cfg->mnt_dir);
    if (path_is_reg_file(venus_core_marker)) {
        char later[400];
        snprintf(g_card_answer, sizeof(g_card_answer), "%s/venus-opaque-fd", xdg_run);
        snprintf(later, sizeof(later), "%s.later", g_card_answer);
        setenv("CRANOS_WL_OPAQUE_FD_FILE", g_card_answer, 1);
        (void)unlink(g_card_answer);
        (void)unlink(later);
    }

    char *wl_argv[24];
    int ac = 0;
    wl_argv[ac++] = (char *)cfg->wl_headless_bin;
    wl_argv[ac++] = "--width";
    wl_argv[ac++] = "1280";
    wl_argv[ac++] = "--height";
    wl_argv[ac++] = "720";
    wl_argv[ac++] = "--drm";
    wl_argv[ac++] = (char *)cfg->dri_render_path;
    wl_argv[ac++] = "--socket";
    wl_argv[ac++] = "wayland-0";
    if (env_eq_one("CRANOS_KEEP_ALIVE")) {
        wl_argv[ac++] = "--switch-windows";
    }
    const char *wl_hc = getenv("CRANOS_WAYLAND_HYPERCALL");
    if (!wl_hc || !wl_hc[0] || strcmp(wl_hc, "1") == 0) {
        wl_argv[ac++] = "--hypercall";
    }
    const char *wl_dump = getenv("CRANOS_WL_DUMP");
    if (wl_dump && wl_dump[0]) {
        wl_argv[ac++] = "--dump";
        wl_argv[ac++] = (char *)wl_dump;
    }
    const char *wl_events = getenv("CRANOS_WL_EVENTS");
    if (wl_events && wl_events[0]) {
        wl_argv[ac++] = "--event-fifo";
        wl_argv[ac++] = (char *)wl_events;
    }
    const char *wl_clip = getenv("CRANOS_WL_CLIPBOARD");
    if (wl_clip && wl_clip[0]) {
        wl_argv[ac++] = "--clipboard-out";
        wl_argv[ac++] = (char *)wl_clip;
    }
    wl_argv[ac] = NULL;

    pid_t wl_pid = fork();
    if (wl_pid < 0) return 12;
    if (wl_pid == 0) {
        exec_guest_child(wl_argv);
        _exit(127);
    }
    write_pid_file(cfg->wl_pid_path, wl_pid);

    if (env_nonempty("CRANOS_WL_OUTPUT")) {
        (void)close(198);
        unsetenv("CRANOS_WL_OUTPUT");
    }

    char wl_sock[384];
    snprintf(wl_sock, sizeof(wl_sock), "%s/wayland-0", xdg_run);
    int wl_st = 0;
    if (wait_for_display_inproc(wl_pid, wl_sock, DISPLAY_WAIT_MS, &wl_st) != 0) {
        terminate_and_reap_child(wl_pid, 200);
        return 12;
    }

    setenv(CARD_ANSWER, "0", 1);
    unsetenv("CRANOS_WL_OPAQUE_FD_FILE");

    pid_t observer = -1;
    const char *obs_bin = getenv("CRANOS_WL_OBSERVER");
    if (obs_bin && obs_bin[0] && access(obs_bin, X_OK) == 0) {
        observer = fork();
        if (observer == 0) {
            exec_guest_child((char *[]){ (char *)obs_bin, NULL });
            _exit(127);
        }
    }

    struct session_supervisor sess;
    memset(&sess, 0, sizeof(sess));
    sess.is_wayland = 1;
    sess.ctl_fd = -1;
    sess.prog = prog;
    sess.primary_pid = wl_pid;
    sess.primary_name = "wl_headless";
    sess.bridge_pid = observer;
    sess.bridge_name = (observer > 0) ? "observer" : NULL;
    sess.xwl_pid = -1;
    return run_session_supervisor(cfg, &sess);
}

/* Executes session-only entry (invoked after cranos_snap_wait --live-session and/or venus-output). */
static int run_session_only(const struct cranos_init_cfg *cfg, const char *prog) {
    if (!valid_prog_name(prog)) return 64;
    char app_script[320];
    snprintf(app_script, sizeof(app_script), "%s/apps/%s.sh", cfg->mnt_dir, prog);
    if (!path_is_reg_file(app_script)) return 64;

    if (drop_to_unprivileged(cfg) != 0) return 126;

    if (fcntl(197, F_GETFD) >= 0) {
        char venus_owner[384];
        if (!env_nonempty("CRANOS_WL_OUTPUT") &&
            resolve_venus_output(cfg, prog, venus_owner, sizeof(venus_owner))) {
            execl(venus_owner, venus_owner, cfg->self_bin, "--session-only", prog, (char *)NULL);
            perror("cranos_init: exec venus-output");
            return 127;
        }
        (void)close(197);
    }

    if (should_use_wayland(cfg, prog)) {
        return run_native_wayland_session(cfg, prog);
    }
    return run_native_x11_session(cfg, prog);
}

/* The package data decides if a program can take one more file after its start. Matches launch.sh. */
static void export_open_handler(const struct cranos_init_cfg *cfg, const char *prog) {
    char takes_files[320], handler[320], app[320];
    snprintf(takes_files, sizeof(takes_files), "%s/apps/%s.open", cfg->mnt_dir, prog);
    snprintf(handler, sizeof(handler), "%s/open_again.sh", cfg->mnt_dir);
    if (!path_is_reg_file(takes_files) || access(handler, X_OK) != 0) return;
    snprintf(app, sizeof(app), "%s/apps/%s.sh", cfg->mnt_dir, prog);
    setenv("CRANOS_OPEN_HANDLER", handler, 1);
    setenv("CRANOS_OPEN_APP", app, 1);
}

/* Hands off an eligible non-zygote session, optionally via live-snap and/or venus-output. */
static int launch_native_session_handoff(
    const struct cranos_init_cfg *cfg,
    const char *prog,
    int use_wayland
) {
    /* cranos_snap_wait and the display process read these two variables. */
    export_open_handler(cfg, prog);

    int use_live_snap = env_eq_one("CRANOS_LIVE_SNAP") &&
                        !env_eq_one("CRANOS_SNAPSHOT_PREPARE") &&
                        cfg->snap_wait_bin && access(cfg->snap_wait_bin, X_OK) == 0;
    char venus_owner[384];
    int has_venus_owner = resolve_venus_output(cfg, prog, venus_owner, sizeof(venus_owner));

    if (use_live_snap) {
        if (has_venus_owner) {
            if (open_dri_card_fd197(cfg->dri_card_path) != 0) {
                perror("cranos_init: open dri card0");
                return 1;
            }
        }
        execl(cfg->snap_wait_bin, cfg->snap_wait_bin,
              "--live-session", "--", cfg->self_bin, "--session-only", prog, (char *)NULL);
        perror("cranos_init: exec cranos_snap_wait --live-session");
        return 127;
    }

    if (has_venus_owner) {
        if (open_dri_card_fd197(cfg->dri_card_path) != 0) {
            perror("cranos_init: open dri card0");
            return 1;
        }
        if (drop_to_unprivileged(cfg) != 0) return 126;
        execl(venus_owner, venus_owner, cfg->self_bin, "--session-only", prog, (char *)NULL);
        perror("cranos_init: exec venus-output");
        return 127;
    }

    if (use_wayland) {
        return run_native_wayland_session(cfg, prog);
    }
    return run_native_x11_session(cfg, prog);
}

#ifndef CRANOS_INIT_TEST
static int path_is_nonempty_file(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0;
}

static int run_vfs_daemon(const struct cranos_init_cfg *cfg, int rw) {
    mkdir_p(cfg->vfs_base_dir, 0700);
    (void)chmod(cfg->vfs_base_dir, 0700);
    (void)unlink(cfg->vfs_ready_file);

    pid_t p = fork();
    if (p < 0) return -1;
    if (p == 0) {
        char vfs_bin[320];
        snprintf(vfs_bin, sizeof(vfs_bin), "%s/vfs_ro", cfg->mnt_dir);
        char *argv[6];
        int ac = 0;
        argv[ac++] = vfs_bin;
        if (rw) argv[ac++] = "--rw";
        argv[ac++] = "--daemon";
        argv[ac++] = (char *)cfg->vfs_base_dir;
        argv[ac++] = (char *)cfg->vfs_ready_file;
        argv[ac] = NULL;
        exec_guest_child(argv);
        _exit(127);
    }
    int st = 0;
    while (waitpid(p, &st, 0) < 0) {
        if (errno != EINTR) return -1;
    }
    if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return -1;
    if (!path_is_nonempty_file(cfg->vfs_ready_file)) return -1;
    return 0;
}

/* Makes the socket of the session bus for the programs. The daemon starts with the first program that
 * connects. An image without the helper has no bus. */
static void start_session_bus(const struct cranos_init_cfg *cfg) {
    char helper[320], path[320], address[336];
    snprintf(helper, sizeof(helper), "%s/cranos_notify", cfg->mnt_dir);
    snprintf(path, sizeof(path), "%s/bus", cfg->run_dir);
    if (access(helper, X_OK) != 0) return;
    pid_t p = fork();
    if (p == 0) {
        if (drop_to_unprivileged(cfg) != 0) _exit(1);
        exec_guest_child((char *[]){ helper, "--start-bus", path, NULL });
        _exit(127);
    }
    int st = 0;
    while (p > 0 && waitpid(p, &st, 0) < 0 && errno == EINTR) {}
    if (p < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return;
    snprintf(address, sizeof(address), "unix:path=%s", path);
    setenv("DBUS_SESSION_BUS_ADDRESS", address, 1);
    /* Nothing in the guest reads the names of buttons aloud. */
    setenv("NO_AT_BRIDGE", "1", 1);
    setenv("GTK_A11Y", "none", 1);
}

static void log_init_serial(const char *line) {
    int fd = open("/dev/ttyS0", O_WRONLY | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd >= 0) {
        ssize_t wr = write(fd, line, strlen(line));
        (void)wr;
        close(fd);
    }
}

/* An image from an early builder lacks some commands of the program scripts. The guest tools have them. */
static void add_commands(void) {
    char path[4096];
    const char *old = getenv("PATH");
    int n = snprintf(path, sizeof(path), "%s:/mnt/cranos/commands", old && *old ? old : "/usr/bin");
    if (n > 0 && (size_t)n < sizeof(path)) setenv("PATH", path, 1);
}

/* The tools of this CranOS that did not start in this image (guest_tools.c). */
static void tell_kept_tools(void) {
    char text[1024];
    int fd = open("/tools/kept", O_RDONLY | O_CLOEXEC);
    ssize_t size = fd >= 0 ? read(fd, text, sizeof(text)) : 0;
    if (size > 0) (void)!write(STDERR_FILENO, text, (size_t)size);
    if (fd >= 0) close(fd);
}

int main(int argc, char **argv) {
    const struct cranos_init_cfg *cfg = &PROD_CFG;
    if (argc == 3 && strcmp(argv[1], "--session-only") == 0) {
        return run_session_only(cfg, argv[2]);
    }
    if (argc != 2) return 64;
    const char *prog = argv[1];

    struct mount_spec mounts[MAX_MOUNTS];
    int mcnt = 0;
    int need_scoped = 0;
    int use_wayland = 0;
    enum init_elig elig = check_hot_path_eligibility(
        cfg, prog, mounts, &mcnt, &need_scoped, &use_wayland
    );
    if (elig == ELIG_BAD_ARG) return 64;
    if (elig == ELIG_BAD_NET) return 77;
    if (elig == ELIG_BAD_MOUNT) return 79;
    if (elig == ELIG_FALLBACK_SHELL) {
        char line[160];
        snprintf(line, sizeof(line), "[cranos-init] needs the shell: %s\n", g_shell_reason);
        log_init_serial(line);
        end_x_server();
        execl("/usr/bin/bash", "/usr/bin/bash", "/mnt/launch.sh", prog, (char *)NULL);
        perror("cranos_init: fallback exec launch.sh");
        return 127;
    }

    int64_t t0 = init_mono_ms();
    if (env_eq_one("CRANOS_AUDIO") && start_speakers(cfg) != 0) return 78;
    add_commands();
    mkdir_p(cfg->home_dir, 0700);
    mkdir_p(cfg->run_dir, 0700);
    (void)chmod(cfg->home_dir, 0700);
    (void)chmod(cfg->run_dir, 0700);
    chown_if_needed(cfg->home_dir, 1000, 1000, cfg->drop_privs);
    chown_if_needed(cfg->run_dir, 1000, 1000, cfg->drop_privs);

    setenv("XDG_RUNTIME_DIR", cfg->run_dir, 1);
    setenv("HOME", cfg->home_dir, 1);
    setenv("LANG", "C.UTF-8", 1);
    setenv("DISPLAY", ":0", 1);
    setenv("XDG_CONFIG_HOME", "/tmp/home/config", 1);
    setenv("XDG_CACHE_HOME", "/tmp/home/cache", 1);

    int dir_home = env_eq_one("CRANOS_DIR_HOME");
    int has_mounts_env = env_nonempty("CRANOS_MOUNTS");
    const char *grants_env = getenv("CRANOS_GRANTS");
    int allow_grants = (!grants_env || !grants_env[0] || strcmp(grants_env, "1") == 0);
    int vfs_active = 0;

    if (need_scoped) {
        int rw = dir_home;
        for (int i = 0; i < mcnt; i++) {
            if (mounts[i].rw) rw = 1;
        }
        if (run_vfs_daemon(cfg, rw) == 0) {
            vfs_active = 1;
        } else if (dir_home || has_mounts_env) {
            return 79;
        }
    }

    if (vfs_active) {
        char src[384];
        if (dir_home) {
            snprintf(src, sizeof(src), "%s/home", cfg->vfs_base_dir);
            if (!path_is_dir(src)) return 79;
            if (mount(src, cfg->home_dir, NULL, MS_BIND, NULL) != 0) return 79;
        }
        if (allow_grants) {
            snprintf(src, sizeof(src), "%s/grants", cfg->vfs_base_dir);
            if (path_is_dir(src)) {
                mkdir_p(cfg->grants_dir, 0755);
                if (mount(src, cfg->grants_dir, NULL, MS_BIND, NULL) != 0) {
                    perror("cranos_init: bind /grants");
                }
            }
        }
        for (int i = 0; i < mcnt; i++) {
            snprintf(src, sizeof(src), "%s/mounts/%.32s", cfg->vfs_base_dir, mounts[i].alias);
            if (!path_is_dir(src)) return 79;
            char dst[384];
            snprintf(dst, sizeof(dst), "%s/%.32s", cfg->host_dir, mounts[i].alias);
            mkdir_p(dst, 0755);
            if (mount(src, dst, NULL, MS_BIND, NULL) != 0) return 79;
        }
        seed_home_and_bookmarks(cfg, mounts, mcnt);
    }

    if (stage_open_file(cfg) != 0) {
        return 1;
    }

    struct sigaction init_sa;
    memset(&init_sa, 0, sizeof(init_sa));
    init_sa.sa_handler = on_init_signal;
    sigaction(SIGTERM, &init_sa, NULL);
    sigaction(SIGINT, &init_sa, NULL);

    int net_rc = setup_web_network(cfg, NULL);
    if (net_rc != 0) {
        return net_rc;
    }

    start_session_bus(cfg);

    int is_zygote = (strcmp(prog, "zygote") == 0);
    int64_t setup_ms = init_mono_ms() - t0;
    const char *mode_tag = is_zygote ? "zygote" : (use_wayland ? "wayland" : "x11");
    char mode_line[32];
    int mlen_tag = snprintf(mode_line, sizeof(mode_line), "%s\n", mode_tag);
    if (mlen_tag > 0) {
        (void)write_file_exact(cfg->mode_marker_path, mode_line, (size_t)mlen_tag, 0644);
    }
    char ms_buf[32];
    int mlen = snprintf(ms_buf, sizeof(ms_buf), "%lld\n", (long long)setup_ms);
    if (mlen > 0) {
        (void)write_file_exact("/tmp/cranos-init.ms", ms_buf, (size_t)mlen, 0644);
    }
    char trace[224];
    snprintf(trace, sizeof(trace),
             "[cranos-init] mode=%s prog=%s vfs=%d mounts=%d web=%d live=%d setup_ms=%lld\n",
             mode_tag, prog, vfs_active, mcnt, env_eq_one("CRANOS_WEB"),
             env_eq_one("CRANOS_LIVE_SNAP"), (long long)setup_ms);
    log_init_serial(trace);
    tell_kept_tools();

    if (is_zygote) {
        end_x_server();
        if (env_eq_one("CRANOS_LIVE_SNAP") && cfg->snap_wait_bin && access(cfg->snap_wait_bin, X_OK) == 0) {
            /* It saves the memory of the whole group. */
            execl(cfg->snap_wait_bin, cfg->snap_wait_bin, "--live-session", "--",
                  "/mnt/cranos_zygote", (char *)NULL);
            perror("cranos_init: exec cranos_snap_wait for a group");
        }
        execl("/mnt/cranos_zygote", "/mnt/cranos_zygote", (char *)NULL);
        perror("cranos_init: exec /mnt/cranos_zygote");
        return 127;
    }
    return launch_native_session_handoff(cfg, prog, use_wayland);
}
#endif /* CRANOS_INIT_TEST */
