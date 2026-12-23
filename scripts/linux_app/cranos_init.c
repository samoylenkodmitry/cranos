/*
 * Minimal compiled native guest hot-path launcher (`/mnt/cranos_init`) for CranOS (#252 Phase 1).
 *
 * Replaces multi-process bash startup (`launch.sh` + `session.sh`) on the warm `base:{image}`
 * restore hot path for shared Zygote hosts and dedicated X11 apps:
 * - Decides eligibility BEFORE starting VFS, mounting anything, or touching `/tmp/home`,
 *   falling back immediately to `/usr/bin/bash /mnt/launch.sh <prog>` for Wine, Steam, Venus,
 *   Wayland, LiveSnap, Audio, DirectGPU, NVENC, VR, Web, `:cow` overlays, legacy `.img` volumes,
 *   `CRANOS_OPEN_FILE`, or older prebuilt helpers.
 * - Executes scoped `vfs_ro --daemon`, direct `mount(MS_BIND)` syscalls, `~/Host/<alias>`
 *   symlinks, GTK/Qt bookmark seeding, and `lstat`-guarded `chown` (skipping redundant cross-VM
 *   FUSE `SETATTR` RPCs when `uid == 1000 && gid == 1000`).
 * - Execs `/mnt/cranos_zygote` directly for shared groups, or runs an in-process X11 session
 *   supervisor (preserving `session.sh`'s exact keep-alive exit-14 / exit-13, app-index ordering,
 *   PID files, and silent control-FIFO behavior) with zero bash startup overhead.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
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

#ifdef __linux__
#include <grp.h>
#include <sys/mount.h>
#endif

/* Image.base() writes etc/cran-init-v1 only when this marker is present in the binary. */
__attribute__((used)) static const char CRANOS_INIT_MARKER[] = "cran-init-v1";

#define MAX_MOUNTS 32
#define MAX_STARTING 32
#define MAX_SPAWNED_PIDS 256

enum init_elig {
    ELIG_NATIVE = 0,
    ELIG_FALLBACK_SHELL = 1,
    ELIG_BAD_ARG = 64,
    ELIG_BAD_MOUNT = 79,
};

struct mount_spec {
    char alias[36];
    int rw;
    int cow;
};

struct cranos_init_cfg {
    const char *mnt_dir;
    const char *tmp_dir;
    const char *run_dir;
    const char *home_dir;
    const char *host_dir;
    const char *grants_dir;
    const char *vfs_base_dir;
    const char *vfs_ready_file;
    const char *x11_sock_path;
    const char *ctl_fifo_path;
    const char *first_present_path;
    const char *output_path;
    const char *x11_pid_path;
    const char *app_pid_path;
    const char *mode_marker_path;
    const char *xvfb_bin;
    const char *x11_bin;
    const char *bash_bin;
    int drop_privs;
    int check_fuse_dev;
};

#ifndef CRANOS_INIT_TEST
static const struct cranos_init_cfg PROD_CFG = {
    .mnt_dir = "/mnt",
    .tmp_dir = "/tmp",
    .run_dir = "/tmp/run",
    .home_dir = "/tmp/home",
    .host_dir = "/host",
    .grants_dir = "/grants",
    .vfs_base_dir = "/run/cranos-vfs",
    .vfs_ready_file = "/tmp/cranos-vfs-scoped.ready",
    .x11_sock_path = "/tmp/.X11-unix/X0",
    .ctl_fifo_path = "/tmp/cranos-ctl.fifo",
    .first_present_path = "/tmp/cranos-first-present",
    .output_path = "/tmp/output",
    .x11_pid_path = "/tmp/cranos-x11.pid",
    .app_pid_path = "/tmp/cranos-app.pid",
    .mode_marker_path = "/tmp/cranos-init.mode",
    .xvfb_bin = "/usr/bin/Xvfb",
    .x11_bin = "/mnt/x11",
    .bash_bin = "/usr/bin/bash",
    .drop_privs = 1,
    .check_fuse_dev = 1,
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

static int path_is_dir(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISDIR(st.st_mode);
}

static int path_is_reg_file(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

static int path_is_char_dev(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISCHR(st.st_mode);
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

static void write_pid_file(const char *path, pid_t pid) {
    char buf[32];
    int n = snprintf(buf, sizeof(buf), "%d\n", (int)pid);
    if (n > 0) {
        (void)write_file_exact(path, buf, (size_t)n, 0644);
    }
}

/* Decides hot-path eligibility BEFORE starting VFS, mounting, or touching `/tmp/home`. */
static enum init_elig check_hot_path_eligibility(
    const struct cranos_init_cfg *cfg,
    const char *prog,
    struct mount_spec *mounts,
    int *out_mount_count,
    int *out_need_scoped_vfs
) {
    char check[320];
    snprintf(check, sizeof(check), "%s/etc/cran-guest", cfg->mnt_dir);
    if (access(check, R_OK) != 0) return ELIG_BAD_ARG;
    if (!valid_prog_name(prog)) return ELIG_BAD_ARG;

    int is_zygote = (strcmp(prog, "zygote") == 0);
    if (strcmp(prog, "base") == 0) {
        return ELIG_FALLBACK_SHELL;
    }
    if (is_zygote) {
        snprintf(check, sizeof(check), "%s/cranos_zygote", cfg->mnt_dir);
        if (access(check, X_OK) != 0) return ELIG_BAD_ARG;
    } else {
        snprintf(check, sizeof(check), "%s/apps/%s.sh", cfg->mnt_dir, prog);
        if (!path_is_reg_file(check)) return ELIG_BAD_ARG;
    }

    if (!env_eq_one("CRANOS_SKIP_BASE_INIT")) return ELIG_FALLBACK_SHELL;
    if (strcmp(prog, "shared") == 0 || strcmp(prog, "pkgbuilder") == 0 ||
        strcmp(prog, "wine") == 0 || strcmp(prog, "steam") == 0) {
        return ELIG_FALLBACK_SHELL;
    }

    int mcnt = parse_mounts_csv(getenv("CRANOS_MOUNTS"), mounts, MAX_MOUNTS);
    if (mcnt < 0) return ELIG_BAD_MOUNT;
    *out_mount_count = mcnt;

    if (env_eq_one("CRANOS_HOME") || env_eq_one("CRANOS_AUDIO") ||
        env_nonempty("CRANOS_VR_PORT") || env_eq_one("CRANOS_VR_BUS") ||
        env_eq_one("CRANOS_VR_AUDIO") || env_eq_one("CRANOS_DIRECT_GPU") ||
        env_eq_one("CRANOS_NVENC") || env_eq_one("CRANOS_WEB") ||
        env_eq_one("CRANOS_VFS_RO") || env_eq_one("CRANOS_VENUS") ||
        env_eq_one("CRANOS_WAYLAND") || env_eq_one("CRANOS_LIVE_SNAP") ||
        env_eq_one("CRANOS_SNAPSHOT_PREPARE") || env_nonempty("CRANOS_OPEN_FILE") ||
        env_nonempty("WINEPREFIX")) {
        return ELIG_FALLBACK_SHELL;
    }
    for (int i = 0; i < mcnt; i++) {
        if (mounts[i].cow) return ELIG_FALLBACK_SHELL;
    }

    int dir_home = env_eq_one("CRANOS_DIR_HOME");
    int has_mounts_env = env_nonempty("CRANOS_MOUNTS");
    const char *grants_env = getenv("CRANOS_GRANTS");
    int allow_grants = (!grants_env || strcmp(grants_env, "0") != 0);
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
        if (!has_vfs_bin) return (dir_home || has_mounts_env) ? ELIG_BAD_MOUNT : ELIG_FALLBACK_SHELL;
        char daemon_marker[320];
        snprintf(daemon_marker, sizeof(daemon_marker), "%s/etc/cran-vfs-daemon-v1", cfg->mnt_dir);
        if (!path_is_reg_file(daemon_marker) || !has_fuse_dev) {
            return ELIG_FALLBACK_SHELL;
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

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static int is_excluded_ctl_app(const char *prog) {
    return strcmp(prog, "shared") == 0 || strcmp(prog, "venuscheck") == 0 ||
           strcmp(prog, "nvencprobe") == 0 || strcmp(prog, "calc") == 0 ||
           strcmp(prog, "wine") == 0 || strcmp(prog, "beatsaber") == 0;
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
        if (is_excluded_ctl_app(base)) continue;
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

struct starting_entry {
    pid_t pid;
    char name[64];
};

static pid_t spawn_client_app(
    const struct cranos_init_cfg *cfg,
    const char *prog_name,
    int append_output
) {
    char script[320];
    snprintf(script, sizeof(script), "%s/apps/%s.sh", cfg->mnt_dir, prog_name);
    if (!path_is_reg_file(script)) return -1;

    pid_t p = fork();
    if (p < 0) return -1;
    if (p == 0) {
        int flags = O_WRONLY | O_CREAT | O_CLOEXEC | (append_output ? O_APPEND : O_TRUNC);
        int ofd = open(cfg->output_path, flags, 0644);
        if (ofd >= 0) {
            (void)dup2(ofd, STDOUT_FILENO);
            (void)dup2(ofd, STDERR_FILENO);
            close(ofd);
        }
        char *argv[] = { (char *)cfg->bash_bin, script, NULL };
        execv(argv[0], argv);
        _exit(127);
    }
    write_pid_file(cfg->app_pid_path, p);
    return p;
}

static void kill_all_session_procs(pid_t server, pid_t bridge, const pid_t *clients, size_t n_clients) {
    for (size_t i = 0; i < n_clients; i++) {
        if (clients[i] > 1) (void)kill(clients[i], SIGTERM);
    }
    if (bridge > 1) (void)kill(bridge, SIGTERM);
    if (server > 1) (void)kill(server, SIGTERM);
    int64_t deadline = init_mono_ms() + 150;
    while (init_mono_ms() < deadline) {
        pid_t w = waitpid(-1, NULL, WNOHANG);
        if (w < 0 && errno == ECHILD) break;
        if (w <= 0) {
            struct timespec ts = {0, 2000000}; /* 2 ms */
            nanosleep(&ts, NULL);
        }
    }
}

struct x11_session_state {
    int ctl_fd;
    const char *prog;
    char **ctl_apps;
    size_t n_ctl_apps;
    char line_buf[128];
    size_t line_len;
    pid_t all_clients[MAX_SPAWNED_PIDS];
    size_t all_clients_cnt;
    struct starting_entry starting[MAX_STARTING];
    size_t starting_cnt;
    char failed_msg[160];
    int seen_first_present;
};

static void drain_ctl_fifo(const struct cranos_init_cfg *cfg, struct x11_session_state *st) {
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
                    pid_t cp = spawn_client_app(cfg, target, 1);
                    if (cp > 0) {
                        if (st->all_clients_cnt < MAX_SPAWNED_PIDS) {
                            st->all_clients[st->all_clients_cnt++] = cp;
                        }
                        if (!st->seen_first_present && st->starting_cnt < MAX_STARTING) {
                            st->starting[st->starting_cnt].pid = cp;
                            snprintf(st->starting[st->starting_cnt].name,
                                     sizeof(st->starting[st->starting_cnt].name),
                                     "%s", target);
                            st->starting_cnt++;
                        }
                    }
                }
                st->line_len = 0;
            } else if (rbuf[i] != '\r' && st->line_len + 1 < sizeof(st->line_buf)) {
                st->line_buf[st->line_len++] = rbuf[i];
            }
        }
    }
}

/* Native X11 session supervisor matching session.sh keep-alive & exit-13/14 contracts. */
static int run_native_x11_session(const struct cranos_init_cfg *cfg, const char *prog) {
#ifdef __linux__
    if (cfg->drop_privs) {
        if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) {
            perror("cranos_init: drop privileges");
            return 126;
        }
    }
#endif
    if (!env_nonempty("XDG_DATA_DIRS")) {
        setenv("XDG_DATA_DIRS", "/usr/share:/usr/local/share", 1);
    }
    if (chdir(cfg->home_dir) != 0 && chdir(cfg->tmp_dir) != 0) {
        perror("cranos_init: chdir");
        return 126;
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_init_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);

    pid_t server = fork();
    if (server < 0) return 10;
    if (server == 0) {
        char *argv[] = {
            (char *)cfg->xvfb_bin, ":0",
            "-screen", "0", "1120x700x24",
            "-nolisten", "tcp", "-noreset",
            "-extension", "GLX",
            NULL,
        };
        execv(argv[0], argv);
        _exit(127);
    }

    int server_st = 0;
    if (wait_for_display_inproc(server, cfg->x11_sock_path, 2500, &server_st) != 0) {
        (void)kill(server, SIGTERM);
        (void)waitpid(server, NULL, 0);
        return 10;
    }

    pid_t bridge = fork();
    if (bridge < 0) {
        (void)kill(server, SIGTERM);
        (void)waitpid(server, NULL, 0);
        return 13;
    }
    if (bridge == 0) {
        char *argv[] = { (char *)cfg->x11_bin, NULL };
        execv(argv[0], argv);
        _exit(127);
    }
    write_pid_file(cfg->x11_pid_path, bridge);

    struct x11_session_state sess;
    memset(&sess, 0, sizeof(sess));
    sess.ctl_fd = -1;
    sess.prog = prog;

    pid_t first_client = spawn_client_app(cfg, prog, 0);
    if (first_client < 0) {
        kill_all_session_procs(server, bridge, NULL, 0);
        return 127;
    }
    sess.all_clients[sess.all_clients_cnt++] = first_client;
    sess.starting[sess.starting_cnt].pid = first_client;
    snprintf(sess.starting[sess.starting_cnt].name, sizeof(sess.starting[sess.starting_cnt].name), "%s", prog);
    sess.starting_cnt++;

    int keep_alive = env_eq_one("CRANOS_KEEP_ALIVE");
    if (!keep_alive) {
        int rc = 0;
        for (;;) {
            int st = 0;
            pid_t w = waitpid(-1, &st, 0);
            if (w < 0) {
                if (errno == EINTR && !g_init_stop) continue;
                break;
            }
            if (w == server || w == bridge || w == first_client) {
                rc = status_to_code(st);
                break;
            }
        }
        kill_all_session_procs(server, bridge, sess.all_clients, sess.all_clients_cnt);
        dump_output_tail(cfg->output_path);
        return rc;
    }

    /* Keep-alive mode: wait up to 500 ms for x11 bridge to create ctl FIFO, else create it. */
    int server_exited = 0, bridge_exited = 0;
    int bridge_st = 0;
    for (int i = 0; i < 50 && !g_init_stop; i++) {
        struct stat st;
        if (stat(cfg->ctl_fifo_path, &st) == 0 && S_ISFIFO(st.st_mode)) break;
        int wst = 0;
        pid_t w = waitpid(-1, &wst, WNOHANG);
        while (w > 0) {
            if (w == server) { server_exited = 1; server_st = wst; }
            else if (w == bridge) { bridge_exited = 1; bridge_st = wst; }
            else {
                for (size_t k = 0; k < sess.starting_cnt; k++) {
                    if (sess.starting[k].pid == w) {
                        int c = status_to_code(wst);
                        if (c != 0) {
                            snprintf(sess.failed_msg, sizeof(sess.failed_msg),
                                     "%s ended with status %d before a frame", sess.starting[k].name, c);
                        }
                        sess.starting[k] = sess.starting[--sess.starting_cnt];
                        break;
                    }
                }
            }
            w = waitpid(-1, &wst, WNOHANG);
        }
        if (server_exited || bridge_exited) break;
        struct timespec ts = {0, 10000000}; /* 10 ms */
        nanosleep(&ts, NULL);
    }
    struct stat fst;
    if (!server_exited && !bridge_exited &&
        (stat(cfg->ctl_fifo_path, &fst) != 0 || !S_ISFIFO(fst.st_mode))) {
        (void)mkfifo(cfg->ctl_fifo_path, 0600);
    }
    if (!server_exited && !bridge_exited) {
        sess.ctl_fd = open(cfg->ctl_fifo_path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    }

    (void)collect_ctl_apps(cfg, &sess.ctl_apps, &sess.n_ctl_apps);

    while (!g_init_stop && !server_exited && !bridge_exited) {
        int wst = 0;
        pid_t w;
        while ((w = waitpid(-1, &wst, WNOHANG)) > 0) {
            if (w == server) {
                server_exited = 1;
                server_st = wst;
            } else if (w == bridge) {
                bridge_exited = 1;
                bridge_st = wst;
            } else {
                for (size_t k = 0; k < sess.starting_cnt; k++) {
                    if (sess.starting[k].pid == w) {
                        int c = status_to_code(wst);
                        if (c != 0) {
                            snprintf(sess.failed_msg, sizeof(sess.failed_msg),
                                     "%s ended with status %d before a frame", sess.starting[k].name, c);
                        }
                        sess.starting[k] = sess.starting[--sess.starting_cnt];
                        break;
                    }
                }
                for (size_t k = 0; k < sess.all_clients_cnt; k++) {
                    if (sess.all_clients[k] == w) {
                        sess.all_clients[k] = sess.all_clients[--sess.all_clients_cnt];
                        break;
                    }
                }
            }
        }
        if (server_exited || bridge_exited) break;

        drain_ctl_fifo(cfg, &sess);

        if (!sess.seen_first_present && access(cfg->first_present_path, F_OK) == 0) {
            sess.seen_first_present = 1;
            sess.starting_cnt = 0;
            sess.failed_msg[0] = '\0';
        } else if (!sess.seen_first_present && sess.failed_msg[0] != '\0' && sess.starting_cnt == 0) {
            if (sess.ctl_fd >= 0) close(sess.ctl_fd);
            free_ctl_apps(sess.ctl_apps, sess.n_ctl_apps);
            kill_all_session_procs(server, bridge, sess.all_clients, sess.all_clients_cnt);
            dump_output_tail(cfg->output_path);
            printf("%s\n", sess.failed_msg);
            fflush(stdout);
            return 14;
        }

        if (sess.ctl_fd >= 0) {
            struct pollfd pfd = { .fd = sess.ctl_fd, .events = POLLIN };
            int pr = poll(&pfd, 1, 50);
            if (pr > 0 && (pfd.revents & POLLIN)) {
                drain_ctl_fifo(cfg, &sess);
            }
        } else {
            struct timespec ts = {0, 50000000}; /* 50 ms */
            nanosleep(&ts, NULL);
        }
    }

    if (sess.ctl_fd >= 0) close(sess.ctl_fd);
    free_ctl_apps(sess.ctl_apps, sess.n_ctl_apps);
    kill_all_session_procs(server, bridge, sess.all_clients, sess.all_clients_cnt);
    dump_output_tail(cfg->output_path);

    int rc = 0;
    if (server_exited) {
        int c = status_to_code(server_st);
        if (c != 0) {
            printf("X server ended with status %d\n", c);
            rc = 13;
        }
    }
    if (bridge_exited) {
        int c = status_to_code(bridge_st);
        if (c != 0) {
            printf("X11 bridge ended with status %d\n", c);
            rc = 13;
        }
    }
    fflush(stdout);
    return rc;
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
        execv(argv[0], argv);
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

static void log_init_serial(const char *line) {
    int fd = open("/dev/ttyS0", O_WRONLY | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd >= 0) {
        ssize_t wr = write(fd, line, strlen(line));
        (void)wr;
        close(fd);
    }
}

int main(int argc, char **argv) {
    if (argc != 2) return 64;
    const char *prog = argv[1];
    const struct cranos_init_cfg *cfg = &PROD_CFG;

    struct mount_spec mounts[MAX_MOUNTS];
    int mcnt = 0;
    int need_scoped = 0;
    enum init_elig elig = check_hot_path_eligibility(cfg, prog, mounts, &mcnt, &need_scoped);
    if (elig == ELIG_BAD_ARG) return 64;
    if (elig == ELIG_BAD_MOUNT) return 79;
    if (elig == ELIG_FALLBACK_SHELL) {
        execl("/usr/bin/bash", "/usr/bin/bash", "/mnt/launch.sh", prog, (char *)NULL);
        perror("cranos_init: fallback exec launch.sh");
        return 127;
    }

    int64_t t0 = init_mono_ms();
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
    int allow_grants = (!grants_env || strcmp(grants_env, "0") != 0);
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

    int is_zygote = (strcmp(prog, "zygote") == 0);
    int64_t setup_ms = init_mono_ms() - t0;
    const char *mode_str = is_zygote ? "zygote\n" : "x11\n";
    (void)write_file_exact(cfg->mode_marker_path, mode_str, strlen(mode_str), 0644);
    char ms_buf[32];
    int mlen = snprintf(ms_buf, sizeof(ms_buf), "%lld\n", (long long)setup_ms);
    if (mlen > 0) {
        (void)write_file_exact("/tmp/cranos-init.ms", ms_buf, (size_t)mlen, 0644);
    }
    char trace[192];
    snprintf(trace, sizeof(trace),
             "[cranos-init] mode=%s prog=%s vfs=%d mounts=%d setup_ms=%lld\n",
             is_zygote ? "zygote" : "x11", prog, vfs_active, mcnt,
             (long long)setup_ms);
    log_init_serial(trace);

    if (is_zygote) {
        execl("/mnt/cranos_zygote", "/mnt/cranos_zygote", (char *)NULL);
        perror("cranos_init: exec /mnt/cranos_zygote");
        return 127;
    }
    return run_native_x11_session(cfg, prog);
}
#endif /* CRANOS_INIT_TEST */
