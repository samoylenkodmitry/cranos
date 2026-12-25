/*
 * CranOS Android-Zygote-style warm shared container host supervisor (`/mnt/cranos_zygote`).
 *
 * Pre-warms Venus/Wayland (`wl_headless --switch-windows --hypercall`), XWayland (`:0`) +
 * `xfwm4`, cgroup v2, and core shared libraries (`dlopen(RTLD_LAZY | RTLD_GLOBAL)`), then
 * receives host commands over direct AMD SVM hypercalls (`HC_ZYGOTE_RECV`) to `fork()`
 * isolated per-app mount-namespace + cgroup v2 children in <50 ms without rebooting Linux.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "child_exec.h"
#include "files_written.h"
#include "open_file_stage.h"
#include "open_inbox.h"

#ifndef ZYGOTE_HOST_TEST
#include <grp.h>
#include <poll.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/un.h>
#endif

#define HC_SHUTDOWN     0xC4A00003ULL
#define HC_ZYGOTE_HELLO 0xC4A00018ULL
#define HC_ZYGOTE_RECV  0xC4A00019ULL
#define HC_ZYGOTE_EVENT 0xC4A0001AULL

#define ZYGOTE_MAGIC        0x5A594731U /* "ZYG1" */
#define ZYGOTE_HEADER_BYTES 24U
#define MAX_ZYGOTE_MSG      4096U
#define MAX_APPS            16
#define APP_QUIET_MS        4000 /* from SIGTERM or the last write of a file to SIGKILL */
#define HOME_SAVE_MS        2000 /* Linux writes a change of a home by itself after 1 s, see launch.sh */

#define CAP_WAYLAND (1U << 0)
#define CAP_X11     (1U << 1)
#define CAP_VENUS   (1U << 2)
#define CAP_VFS     (1U << 3)
#define CAP_NET     (1U << 4)
#define CAP_CGROUP2 (1U << 5)

/* The image builder writes this name into the image when it finds it in this program. */
__attribute__((used)) static const char GROUP_HOME[] = "cran-group-home-v1";

#define CMD_SPAWN     1U
#define CMD_KILL      2U
#define CMD_OPEN_FILE 4U
#define CMD_SHUTDOWN  250U

#define EVT_SPAWNED 1U
#define EVT_EXITED  2U
#define EVT_ERROR   3U

/* The files of the home at the end of an application. */
#define HOME_LATE    1U /* The disk needs more time. */
#define HOME_REFUSED 2U

#define SPAWN_FLAG_WAYLAND  (1U << 0)
#define SPAWN_FLAG_X11      (1U << 1)
#define SPAWN_FLAG_WEB      (1U << 2)
#define SPAWN_FLAG_AUDIO    (1U << 3)
#define SPAWN_FLAG_DIR_HOME (1U << 4)
#define SPAWN_FLAG_VENUS    (1U << 5)

struct zygote_spawn_req {
    uint32_t app_id;
    uint64_t surface_id;
    uint32_t flags;
    uint32_t mem_limit_mib;
    char program[64];
    char home_subpath[256];
    char mounts_csv[512];
    char open_file[CRANOS_INBOX_MAX_LINK + 1]; /* The path of a file, or a link. */
    char wine_exe[512];
    char wine_workdir[512];
    char wine_args[512];
};

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}

static inline void wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static inline void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static inline void wr_u64(uint8_t *p, uint64_t v) {
    wr_u32(p, (uint32_t)(v & 0xFFFFFFFFU));
    wr_u32(p + 4, (uint32_t)(v >> 32));
}

static int valid_ident(const char *s, size_t max_len) {
    size_t n = strlen(s);
    if (n == 0 || n > max_len) return 0;
    for (size_t i = 0; i < n; i++) {
        char c = s[i];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                 (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return 0;
    }
    return 1;
}

static int read_len_str(const uint8_t *pay, size_t pay_len, size_t *pos, char *out, size_t out_cap) {
    if (*pos + 2 > pay_len) return -EINVAL;
    uint16_t slen = rd_u16(pay + *pos);
    *pos += 2;
    if (*pos + slen > pay_len || (size_t)slen >= out_cap) return -EINVAL;
    memcpy(out, pay + *pos, slen);
    out[slen] = '\0';
    *pos += slen;
    return 0;
}

static int decode_spawn_req(const uint8_t *frame, size_t frame_len, struct zygote_spawn_req *out) {
    if (frame_len < ZYGOTE_HEADER_BYTES) return -EINVAL;
    if (rd_u32(frame) != ZYGOTE_MAGIC) return -EINVAL;
    if (rd_u16(frame + 4) != CMD_SPAWN) return -EINVAL;
    uint16_t pay_len = rd_u16(frame + 6);
    if (ZYGOTE_HEADER_BYTES + (size_t)pay_len > frame_len) return -EINVAL;

    memset(out, 0, sizeof(*out));
    out->app_id = rd_u32(frame + 8);
    out->flags = rd_u32(frame + 12);
    out->surface_id = rd_u64(frame + 16);

    const uint8_t *pay = frame + ZYGOTE_HEADER_BYTES;
    size_t pos = 0;
    if (read_len_str(pay, pay_len, &pos, out->program, sizeof(out->program)) != 0) return -EINVAL;
    if (read_len_str(pay, pay_len, &pos, out->home_subpath, sizeof(out->home_subpath)) != 0) return -EINVAL;
    if (read_len_str(pay, pay_len, &pos, out->mounts_csv, sizeof(out->mounts_csv)) != 0) return -EINVAL;
    if (read_len_str(pay, pay_len, &pos, out->open_file, sizeof(out->open_file)) != 0) return -EINVAL;
    if (pos + 4 > pay_len) return -EINVAL;
    out->mem_limit_mib = rd_u32(pay + pos);
    pos += 4;
    if (pos < pay_len) {
        if (read_len_str(pay, pay_len, &pos, out->wine_exe, sizeof(out->wine_exe)) != 0) return -EINVAL;
        if (read_len_str(pay, pay_len, &pos, out->wine_workdir, sizeof(out->wine_workdir)) != 0) return -EINVAL;
        if (read_len_str(pay, pay_len, &pos, out->wine_args, sizeof(out->wine_args)) != 0) return -EINVAL;
    }
    if (!valid_ident(out->program, 48)) return -EINVAL;
    return 0;
}

static size_t encode_event_frame(
    uint8_t *buf,
    size_t cap,
    uint16_t op,
    uint32_t app_id,
    uint64_t arg0,
    uint32_t arg1,
    const char *msg
) {
    size_t mlen = msg ? strlen(msg) : 0;
    if (ZYGOTE_HEADER_BYTES + mlen > cap) {
        mlen = (cap > ZYGOTE_HEADER_BYTES) ? (cap - ZYGOTE_HEADER_BYTES) : 0;
    }
    wr_u32(buf + 0, ZYGOTE_MAGIC);
    wr_u16(buf + 4, op);
    wr_u16(buf + 6, (uint16_t)mlen);
    wr_u32(buf + 8, app_id);
    wr_u32(buf + 12, arg1);
    wr_u64(buf + 16, arg0);
    if (mlen > 0) {
        memcpy(buf + ZYGOTE_HEADER_BYTES, msg, mlen);
    }
    return ZYGOTE_HEADER_BYTES + mlen;
}

/* Gives a link to the start script of the program. Returns 0 for a path. */
static int set_open_link(const char *target) {
    unsetenv("CRANOS_OPEN_URL");
    return cranos_inbox_link(target) && setenv("CRANOS_OPEN_URL", target, 1) == 0;
}

static int stage_zygote_open_file(
    const char *raw,
    const char *grants_dir,
    const char *tmp_dir,
    int drop_privs,
    char *out_path,
    size_t out_sz
) {
    return cranos_stage_open_file_path(
        raw, grants_dir, tmp_dir, drop_privs, "cranos_zygote", out_path, out_sz
    );
}

#ifndef ZYGOTE_HOST_TEST

struct child_slot {
    int active;
    uint32_t app_id;
    pid_t pid;
    char home_dir[128];
    char cgroup_dir[128];
    int exited;
    int code;
    int ending; /* It got the signal to end. */
    pid_t saver; /* It brings the home to the disk after the end. */
    int64_t save_end_ms;
    uint32_t home_save;
};

static struct child_slot g_children[MAX_APPS];
static pid_t g_wl_pid = -1;
static int g_wl_ctl_fd = -1;
static pid_t g_xwayland_pid = -1;
static pid_t g_wm_pid = -1;
static uint32_t g_caps = 0;

static uint64_t monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

static int wl_ctl_cmd(const char *cmd, const char *expect_prefix, int timeout_ms) {
    if (g_wl_ctl_fd < 0)
        return -1;
    size_t len = strlen(cmd);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(g_wl_ctl_fd, cmd + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        off += (size_t)w;
    }
    char buf[128];
    size_t got = 0;
    uint64_t deadline = monotonic_us() + (uint64_t)timeout_ms * 1000ULL;
    while (got < sizeof(buf) - 1) {
        uint64_t now = monotonic_us();
        if (now >= deadline)
            return -1;
        int wait_ms = (int)((deadline - now + 999ULL) / 1000ULL);
        struct pollfd pfd = { .fd = g_wl_ctl_fd, .events = POLLIN };
        int pr = poll(&pfd, 1, wait_ms);
        if (pr <= 0)
            return -1;
        ssize_t r = read(g_wl_ctl_fd, buf + got, sizeof(buf) - 1 - got);
        if (r <= 0)
            return -1;
        got += (size_t)r;
        buf[got] = '\0';
        if (strchr(buf, '\n') != NULL)
            return (strncmp(buf, expect_prefix, strlen(expect_prefix)) == 0) ? 0 : -1;
    }
    return -1;
}

static int wl_ctl_add_launch(uint32_t launch_id) {
    char cmd[64];
    char expect[64];
    snprintf(cmd, sizeof(cmd), "ADD_LAUNCH %u\n", launch_id);
    snprintf(expect, sizeof(expect), "READY %u", launch_id);
    return wl_ctl_cmd(cmd, expect, 500);
}

static void wl_ctl_del_launch(uint32_t launch_id) {
    if (g_wl_ctl_fd < 0)
        return;
    char cmd[64];
    char expect[64];
    snprintf(cmd, sizeof(cmd), "DEL_LAUNCH %u\n", launch_id);
    snprintf(expect, sizeof(expect), "OK %u", launch_id);
    (void)wl_ctl_cmd(cmd, expect, 200);
}

static inline uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    uint64_t ret = nr;
    __asm__ volatile(
        "vmmcall"
        : "+a"(ret)
        : "b"(rbx), "c"(rcx)
        : "memory", "cc");
    return ret;
}

static void send_event(uint16_t op, uint32_t app_id, uint64_t arg0, uint32_t arg1, const char *msg) {
    uint8_t frame[512];
    size_t len = encode_event_frame(frame, sizeof(frame), op, app_id, arg0, arg1, msg);
    vmcall2(HC_ZYGOTE_EVENT, (uint64_t)(uintptr_t)frame, len);
}

static int write_text_file(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_TRUNC);
    if (fd < 0) return -1;
    ssize_t n = write(fd, text, strlen(text));
    close(fd);
    return (n >= 0) ? 0 : -1;
}

/* cranos_snap_wait stops and wakes the display processes in its own order. */
static void note_pid(const char *path, pid_t pid) {
    char text[16];
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    int len = snprintf(text, sizeof(text), "%d\n", (int)pid);
    ssize_t written = write(fd, text, (size_t)len);
    (void)written;
    close(fd);
}

static void mkdir_p_simple(const char *path, mode_t mode) {
    char tmp[256];
    snprintf(tmp, sizeof(tmp), "%s", path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, mode);
            *p = '/';
        }
    }
    mkdir(tmp, mode);
}

static int wait_for_socket(pid_t pid, const char *path, int max_ms) {
    struct stat st;
    int waited = 0;
    while (waited < max_ms) {
        if (pid > 0 && waitpid(pid, NULL, WNOHANG) == pid) {
            return -1;
        }
        if (stat(path, &st) == 0 && S_ISSOCK(st.st_mode)) {
            return 0;
        }
        struct timespec ts = {0, 1000000}; /* 1 ms */
        nanosleep(&ts, NULL);
        waited += 1;
    }
    return -1;
}

static void prewarm_chrome_assets(void) {
    static const char *chrome_assets[] = {
        "/opt/google/chrome/chrome",
        "/opt/google/chrome/icudtl.dat",
        "/opt/google/chrome/v8_context_snapshot.bin",
        "/opt/google/chrome/resources.pak",
    };
    for (size_t i = 0; i < sizeof(chrome_assets) / sizeof(chrome_assets[0]); i++) {
        int fd = open(chrome_assets[i], O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && st.st_size > 0) {
                (void)posix_fadvise(fd, 0, st.st_size, POSIX_FADV_WILLNEED);
            }
            close(fd);
        }
    }
}

static void setup_cgroup2(void) {
    if (access("/sys/fs/cgroup/cgroup.controllers", R_OK) == 0) {
        g_caps |= CAP_CGROUP2;
        int fd = open("/sys/fs/cgroup/cgroup.subtree_control", O_RDONLY | O_CLOEXEC);
        char buf[64];
        ssize_t n = (fd >= 0) ? read(fd, buf, sizeof(buf) - 1) : -1;
        if (fd >= 0) close(fd);
        if (n <= 0 || (buf[n] = '\0', strstr(buf, "memory") == NULL)) {
            (void)write_text_file("/sys/fs/cgroup/cgroup.subtree_control", "+memory +pids");
        }
        return;
    }
    mkdir("/sys/fs/cgroup", 0755);
    if (mount("cgroup2", "/sys/fs/cgroup", "cgroup2", 0, "") == 0 || errno == EBUSY) {
        if (access("/sys/fs/cgroup/cgroup.controllers", R_OK) == 0) {
            (void)write_text_file("/sys/fs/cgroup/cgroup.subtree_control", "+memory +pids");
            g_caps |= CAP_CGROUP2;
        }
    }
}

static int ensure_xwayland_started(void) {
    if (g_xwayland_pid > 0 && kill(g_xwayland_pid, 0) == 0 && access("/tmp/.X11-unix/X0", F_OK) == 0) {
        return 0;
    }
    if ((g_caps & CAP_WAYLAND) == 0 || access("/usr/bin/Xwayland", X_OK) != 0) {
        return -1;
    }
    pid_t xp = fork();
    if (xp < 0) {
        return -1;
    }
    if (xp == 0) {
        if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
        char *argv[] = {
            "/usr/bin/Xwayland", ":0",
            "-shm", "-geometry", "1280x720",
            "-nolisten", "tcp", "-noreset",
            NULL,
        };
        exec_guest_child(argv);
        _exit(127);
    }
    g_xwayland_pid = xp;
    if (wait_for_socket(g_xwayland_pid, "/tmp/.X11-unix/X0", 3000) != 0) {
        if (g_xwayland_pid > 0) {
            kill(g_xwayland_pid, SIGTERM);
            g_xwayland_pid = -1;
        }
        return -1;
    }
    g_caps |= CAP_X11;
    if (g_wm_pid <= 0 && access("/usr/bin/xfwm4", X_OK) == 0) {
        pid_t wp = fork();
        if (wp == 0) {
            if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
            setenv("DISPLAY", ":0", 1);
            setenv("GDK_BACKEND", "x11", 1);
            unsetenv("WAYLAND_DISPLAY");
            char *argv[] = {
                "/usr/bin/xfwm4", "--compositor=off", "--sm-client-disable", NULL
            };
            exec_guest_child(argv);
            _exit(127);
        }
        g_wm_pid = wp;
    }
    return 0;
}

static void start_warm_display_stack(void) {
    int has_dri = (access("/dev/dri/renderD128", R_OK | W_OK) == 0);
    int has_wl = (access("/mnt/wl_headless", X_OK) == 0);
    int has_xwayland = (access("/usr/bin/Xwayland", X_OK) == 0);
    int has_xvfb = (access("/usr/bin/Xvfb", X_OK) == 0);

    mkdir_p_simple("/tmp/run", 0700);
    if (chown("/tmp/run", 1000, 1000) != 0) {
        perror("cranos_zygote: chown /tmp/run");
    }
    mkdir_p_simple("/tmp/.X11-unix", 01777);

    if (has_dri && has_wl) {
        setenv("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/virtio_icd.json", 1);
        setenv("VK_DRIVER_FILES", "/usr/share/vulkan/icd.d/virtio_icd.json", 1);
        setenv("MESA_LOADER_DRIVER_OVERRIDE", "zink", 1);
        setenv("GALLIUM_DRIVER", "zink", 1);
        setenv("LIBGL_ALWAYS_SOFTWARE", "0", 1);
        setenv("GBM_BACKEND", "venus", 1);
        setenv("GBM_BACKENDS_PATH", "/usr/lib/gbm", 1);
        setenv("XDG_RUNTIME_DIR", "/tmp/run", 1);
        setenv("CRANOS_WL_DIRECT", "1", 1);
        unlink("/tmp/run/venus-opaque-fd");
        if (access("/mnt/etc/cran-venus-core", F_OK) == 0) {
            setenv("CRANOS_WL_OPAQUE_FD_FILE", "/tmp/run/venus-opaque-fd", 1);
        }

        int ctl_sv[2] = {-1, -1};
        if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ctl_sv) != 0) {
            ctl_sv[0] = -1;
            ctl_sv[1] = -1;
        }
        pid_t p = fork();
        if (p == 0) {
            if (ctl_sv[0] >= 0) close(ctl_sv[0]);
            char ctl_fd_str[16] = "-1";
            if (ctl_sv[1] >= 0) {
                if (ctl_sv[1] != 3) {
                    if (dup2(ctl_sv[1], 3) < 0) _exit(126);
                    close(ctl_sv[1]);
                }
                (void)fcntl(3, F_SETFD, 0); /* Keep fd 3 open across execv */
                snprintf(ctl_fd_str, sizeof(ctl_fd_str), "3");
            }
            if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
            /* The host sends one more file for a program of this guest as one more spawn. */
            unsetenv("CRANOS_OPEN_HANDLER");
            char *argv[] = {
                "/mnt/wl_headless",
                "--width", "1280",
                "--height", "720",
                "--drm", "/dev/dri/renderD128",
                "--socket", "cranos-zygote-0",
                "--ctl-fd", ctl_fd_str,
                "--switch-windows",
                "--hypercall",
                NULL,
            };
            exec_guest_child(argv);
            _exit(127);
        }
        if (ctl_sv[1] >= 0) close(ctl_sv[1]);
        g_wl_ctl_fd = ctl_sv[0];
        g_wl_pid = p;
        if (p > 0) note_pid("/tmp/cranos-wl.pid", p);
        if (wait_for_socket(g_wl_pid, "/tmp/run/cranos-zygote-0", 4000) == 0) {
            g_caps |= CAP_WAYLAND | CAP_VENUS;
            setenv("WAYLAND_DISPLAY", "cranos-zygote-0", 1);
            /* Advertise CAP_X11 when Xwayland is installed, but start Xwayland lazily
             * on the first X11 app spawn so Wayland-only shared containers never map an
             * idle rootful Xwayland window. */
            if (has_xwayland) {
                g_caps |= CAP_X11;
            }
        }
    } else if (has_xvfb) {
        int use_randr = access("/mnt/etc/cran-x11-randr-v1", R_OK) == 0 &&
                        (access("/usr/lib/libXrandr.so.2", R_OK) == 0 ||
                         access("/usr/lib64/libXrandr.so.2", R_OK) == 0 ||
                         access("/usr/lib/x86_64-linux-gnu/libXrandr.so.2", R_OK) == 0);
        pid_t xp = fork();
        if (xp == 0) {
            if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
            char *argv[] = {
                "/usr/bin/Xvfb", ":0",
                "-screen", "0", use_randr ? "3840x2160x24" : "1120x700x24",
                "-nolisten", "tcp", "-noreset",
                "-extension", "GLX",
                NULL,
            };
            exec_guest_child(argv);
            _exit(127);
        }
        g_xwayland_pid = xp;
        if (wait_for_socket(g_xwayland_pid, "/tmp/.X11-unix/X0", 3000) == 0) {
            g_caps |= CAP_X11;
            if (access("/mnt/x11", X_OK) == 0) {
                if (use_randr) (void)unlink("/tmp/cranos-x11-ready");
                pid_t bp = fork();
                if (bp == 0) {
                    if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
                    setenv("DISPLAY", ":0", 1);
                    if (use_randr) {
                        const char *geom = getenv("CRANOS_X11_GEOMETRY");
                        setenv("CRANOS_X11_INIT_MODE", (geom && geom[0]) ? geom : "1120x700", 1);
                        setenv("CRANOS_X11_READY", "/tmp/cranos-x11-ready", 1);
                    }
                    char *argv[] = { "/mnt/x11", NULL };
                    exec_guest_child(argv);
                    _exit(127);
                }
                g_wl_pid = bp;
                if (bp > 0) note_pid("/tmp/cranos-x11.pid", bp);
                if (use_randr) {
                    for (int ms = 0; ms < 1000 && access("/tmp/cranos-x11-ready", F_OK) != 0; ++ms) {
                        siginfo_t si;
                        memset(&si, 0, sizeof(si));
                        int wrc = waitid(P_PID, (id_t)bp, &si, WEXITED | WNOHANG | WNOWAIT);
                        if ((wrc == 0 && si.si_pid == bp) || (wrc < 0 && errno != EINTR)) break;
                        struct timespec ts = {0, 1000000};
                        nanosleep(&ts, NULL);
                    }
                }
            }
            if (access("/usr/bin/xfwm4", X_OK) == 0) {
                pid_t wp = fork();
                if (wp == 0) {
                    if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
                    setenv("DISPLAY", ":0", 1);
                    setenv("GDK_BACKEND", "x11", 1);
                    unsetenv("WAYLAND_DISPLAY");
                    char *argv[] = {
                        "/usr/bin/xfwm4", "--compositor=off", "--sm-client-disable", NULL
                    };
                    exec_guest_child(argv);
                    _exit(127);
                }
                g_wm_pid = wp;
            }
        }
    }
}

static void apply_child_cgroup(uint32_t app_id, uint32_t mem_limit_mib, char *out_cg, size_t cap) {
    out_cg[0] = '\0';
    if ((g_caps & CAP_CGROUP2) == 0) return;
    snprintf(out_cg, cap, "/sys/fs/cgroup/app-%u", app_id);
    if (mkdir(out_cg, 0755) != 0 && errno != EEXIST) {
        out_cg[0] = '\0';
        return;
    }
    char path[192];
    char val[64];
    if (mem_limit_mib >= 128) {
        snprintf(path, sizeof(path), "%s/memory.high", out_cg);
        snprintf(val, sizeof(val), "%llu\n", (unsigned long long)mem_limit_mib * 1024ULL * 1024ULL);
        (void)write_text_file(path, val);
    }
    snprintf(path, sizeof(path), "%s/pids.max", out_cg);
    (void)write_text_file(path, "512\n");
    snprintf(path, sizeof(path), "%s/cgroup.procs", out_cg);
    snprintf(val, sizeof(val), "%d\n", (int)getpid());
    (void)write_text_file(path, val);
}

static void handle_spawn(const struct zygote_spawn_req *req) {
    uint64_t t0 = monotonic_us();
    int slot = -1;
    for (int i = 0; i < MAX_APPS; i++) {
        if (!g_children[i].active) {
            slot = i;
            break;
        }
    }
    if (slot < 0) {
        send_event(EVT_ERROR, req->app_id, (uint64_t)(-ENOSPC), 0, "max zygote apps active");
        return;
    }

    char app_script[128];
    snprintf(app_script, sizeof(app_script), "/mnt/apps/%s.sh", req->program);
    if (access(app_script, R_OK) != 0) {
        send_event(EVT_ERROR, req->app_id, (uint64_t)(-ENOENT), 0, "missing app script");
        return;
    }

    /* launch.sh mounts the saved home of the group. A temporary folder in its place loses files. */
    int saved_home = (req->flags & SPAWN_FLAG_DIR_HOME) != 0;
    char home_dir[128];
    snprintf(home_dir, sizeof(home_dir), "/tmp/zygote/app-%u/home", req->app_id);
    if (saved_home) {
        struct stat home, tmp;
        if (stat("/tmp/home", &home) != 0 || stat("/tmp", &tmp) != 0 || home.st_dev == tmp.st_dev) {
            send_event(EVT_ERROR, req->app_id, (uint64_t)(-ENODEV), 0, "the saved home is missing");
            return;
        }
    } else {
        mkdir_p_simple(home_dir, 0700);
        if (chown(home_dir, 1000, 1000) != 0) {
            send_event(EVT_ERROR, req->app_id, (uint64_t)(-errno), 0, "private home chown failed");
            return;
        }
    }

    char x11_marker[140];
    snprintf(x11_marker, sizeof(x11_marker), "/mnt/apps/%s.x11", req->program);
    int force_x11 = ((req->flags & SPAWN_FLAG_X11) != 0) || (access(x11_marker, F_OK) == 0);
    int use_wayland = (!force_x11 && (g_caps & CAP_WAYLAND) != 0);
    if (!use_wayland && ensure_xwayland_started() != 0) {
        send_event(EVT_ERROR, req->app_id, (uint64_t)(-ENOENT), 0, "Xwayland failed to start");
        return;
    }
    char wl_display_name[64];
    snprintf(wl_display_name, sizeof(wl_display_name), "cranos-zygote-0");
    int has_launch_sock = 0;
    if (use_wayland && g_wl_ctl_fd >= 0) {
        if (wl_ctl_add_launch(req->app_id) == 0) {
            snprintf(wl_display_name, sizeof(wl_display_name), "wayland-l%u", req->app_id);
            has_launch_sock = 1;
        }
    }

    int err_pipe[2] = {-1, -1};
    if (pipe2(err_pipe, O_CLOEXEC) != 0) {
        if (has_launch_sock) wl_ctl_del_launch(req->app_id);
        send_event(EVT_ERROR, req->app_id, (uint64_t)(-errno), 0, "pipe2 failed");
        return;
    }

    pid_t pid = fork();
    if (pid < 0) {
        int e = errno;
        close(err_pipe[0]);
        close(err_pipe[1]);
        if (has_launch_sock) wl_ctl_del_launch(req->app_id);
        send_event(EVT_ERROR, req->app_id, (uint64_t)(-e), 0, "fork failed");
        return;
    }
    if (pid == 0) {
        close(err_pipe[0]);
        setsid();
        char cg[128];
        apply_child_cgroup(req->app_id, req->mem_limit_mib, cg, sizeof(cg));

        /* Private per-app mount namespace so each container sees only its home & mounts. */
        if (unshare(CLONE_NEWNS) != 0 || mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL) != 0 ||
            (!saved_home && mount(home_dir, "/tmp/home", NULL, MS_BIND, NULL) != 0)) {
            int e = errno ? errno : EPERM;
            ssize_t wr = write(err_pipe[1], &e, sizeof(e));
            (void)wr;
            _exit(126);
        }
        char staged_open[512];
        staged_open[0] = '\0';
        if (!set_open_link(req->open_file) && req->open_file[0] != '\0') {
            if (stage_zygote_open_file(req->open_file, "/grants", "/tmp", 1,
                                       staged_open, sizeof(staged_open)) < 0) {
                int e = errno ? errno : EIO;
                ssize_t wr = write(err_pipe[1], &e, sizeof(e));
                (void)wr;
                _exit(126);
            }
        }
        if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) {
            int e = errno ? errno : EPERM;
            ssize_t wr = write(err_pipe[1], &e, sizeof(e));
            (void)wr;
            _exit(126);
        }
        setenv("HOME", "/tmp/home", 1);
        setenv("XDG_RUNTIME_DIR", "/tmp/run", 1);
        setenv("XDG_CONFIG_HOME", "/tmp/home/config", 1);
        setenv("XDG_CACHE_HOME", "/tmp/home/cache", 1);
        setenv("NO_AT_BRIDGE", "1", 1);
        char launch_id_str[32];
        snprintf(launch_id_str, sizeof(launch_id_str), "%u", req->app_id);
        setenv("CRANOS_LAUNCH_ID", launch_id_str, 1);
        if (staged_open[0] != '\0') {
            setenv("CRANOS_OPEN_FILE", staged_open, 1);
        } else {
            unsetenv("CRANOS_OPEN_FILE");
        }
        unsetenv("CRANOS_OPEN_HANDLER");
        if (req->wine_exe[0] != '\0') {
            setenv("CRANOS_WINE_EXE", req->wine_exe, 1);
        } else {
            unsetenv("CRANOS_WINE_EXE");
        }
        if (req->wine_workdir[0] != '\0') {
            setenv("CRANOS_WINE_WORKDIR", req->wine_workdir, 1);
        } else {
            unsetenv("CRANOS_WINE_WORKDIR");
        }
        if (req->wine_args[0] != '\0') {
            setenv("CRANOS_WINE_ARGS", req->wine_args, 1);
        } else {
            unsetenv("CRANOS_WINE_ARGS");
        }
        if ((req->flags & SPAWN_FLAG_WEB) != 0) {
            setenv("CRANOS_WEB", "1", 1);
        } else {
            unsetenv("CRANOS_WEB");
        }
        if ((req->flags & SPAWN_FLAG_VENUS) != 0 && (g_caps & CAP_VENUS) != 0) {
            setenv("CRANOS_VENUS", "1", 1);
            if (access("/tmp/run/venus-opaque-fd", F_OK) == 0) {
                setenv("CRANOS_VENUS_OPAQUE_FD", "1", 1);
            }
        }

        if (use_wayland) {
            setenv("CRANOS_WAYLAND", "1", 1);
            setenv("WAYLAND_DISPLAY", wl_display_name, 1);
            setenv("MOZ_ENABLE_WAYLAND", "1", 1);
            setenv("GDK_BACKEND", "wayland", 1);
            setenv("QT_QPA_PLATFORM", "wayland", 1);
            unsetenv("DISPLAY");
        } else {
            unsetenv("WAYLAND_DISPLAY");
            unsetenv("CRANOS_WAYLAND");
            setenv("DISPLAY", ":0", 1);
            setenv("GDK_BACKEND", "x11", 1);
        }
        if (chdir("/tmp/home") != 0 && chdir("/tmp") != 0) {
            int e = errno ? errno : ENOENT;
            ssize_t wr = write(err_pipe[1], &e, sizeof(e));
            (void)wr;
            _exit(126);
        }
        if (staged_open[0] != '\0' && strcmp(req->program, "wine") != 0) {
            char *argv[] = { "/usr/bin/bash", app_script, staged_open, NULL };
            exec_guest_child(argv);
        } else {
            char *argv[] = { "/usr/bin/bash", app_script, NULL };
            exec_guest_child(argv);
        }
        int e = errno ? errno : ENOEXEC;
        ssize_t wr = write(err_pipe[1], &e, sizeof(e));
        (void)wr;
        _exit(127);
    }

    close(err_pipe[1]);
    int child_errno = 0;
    ssize_t en = read(err_pipe[0], &child_errno, sizeof(child_errno));
    close(err_pipe[0]);
    if (en == (ssize_t)sizeof(child_errno)) {
        (void)waitpid(pid, NULL, 0);
        if (has_launch_sock) wl_ctl_del_launch(req->app_id);
        send_event(EVT_ERROR, req->app_id, (uint64_t)(-child_errno), 0, "exec failed");
        return;
    }

    /* Record unprivileged per-run open context for warm document/URL re-dispatch. */
    mkdir_p_simple("/run/cranos-zygote", 0755);
    char ctx_path[128];
    char ctx_body[384];
    snprintf(ctx_path, sizeof(ctx_path), "/run/cranos-zygote/run-%u.env", req->app_id);
    snprintf(ctx_body, sizeof(ctx_body),
             "WAYLAND_DISPLAY=%s\nCRANOS_LAUNCH_ID=%u\nPROGRAM=%s\n",
             wl_display_name, req->app_id, req->program);
    int cfd = open(ctx_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (cfd >= 0) {
        ssize_t wr = write(cfd, ctx_body, strlen(ctx_body));
        (void)wr;
        int rc = fchown(cfd, 1000, 1000);
        (void)rc;
        close(cfd);
    }

    uint32_t spawn_us = (uint32_t)(monotonic_us() - t0);
    memset(&g_children[slot], 0, sizeof(g_children[slot]));
    g_children[slot].active = 1;
    g_children[slot].app_id = req->app_id;
    g_children[slot].pid = pid;
    snprintf(g_children[slot].home_dir, sizeof(g_children[slot].home_dir), "%s", home_dir);
    snprintf(g_children[slot].cgroup_dir, sizeof(g_children[slot].cgroup_dir), "/sys/fs/cgroup/app-%u", req->app_id);
    send_event(EVT_SPAWNED, req->app_id, (uint64_t)pid, spawn_us, NULL);
}

/* The time without a write since the last call of stop_child(). */
static struct write_watch g_writes;

/* Asks an application to end. reap_children() kills what is left after the time. */
static void stop_child(struct child_slot *c) {
    kill(-c->pid, SIGTERM);
    c->ending = 1;
    g_writes = (struct write_watch){0};
}

/* Returns 1 while the disk of the home still gets the files of an ended application. The host tells the
 * person about the end after that. A process of its own waits for the disk, so the others go on. */
static int saves_home(struct child_slot *c) {
    int64_t now_ms = (int64_t)(monotonic_us() / 1000);
    if (c->saver == 0) {
        c->save_end_ms = now_ms + HOME_SAVE_MS;
        c->saver = fork();
        if (c->saver == 0) {
            int fd = open("/tmp/home", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            _exit(fd < 0 || syncfs(fd) == 0 ? 0 : 1); /* Not each group has a home. */
        }
    }
    if (c->saver > 0 && now_ms < c->save_end_ms) return 1;
    if (c->saver > 0) c->home_save = HOME_LATE;
    return 0;
}

static void finish_child(struct child_slot *c) {
    c->active = 0;
    if (c->cgroup_dir[0] != '\0') {
        rmdir(c->cgroup_dir);
    }
    wl_ctl_del_launch(c->app_id);
    char ctx_path[128];
    snprintf(ctx_path, sizeof(ctx_path), "/run/cranos-zygote/run-%u.env", c->app_id);
    unlink(ctx_path);
    send_event(EVT_EXITED, c->app_id, (uint64_t)(int64_t)c->code, c->home_save, NULL);
}

/* An application ends with its first process. The rest of its process group gets time to write its
 * files. The host may stop the guest after the last exit event. */
static int reap_children(void) {
    int status = 0;
    pid_t pid;
    while ((pid = waitpid(-1, &status, WNOHANG)) > 0) {
        for (int i = 0; i < MAX_APPS; i++) {
            struct child_slot *c = &g_children[i];
            if (c->active && c->pid == pid) {
                c->code = WIFEXITED(status) ? WEXITSTATUS(status) : (128 + WTERMSIG(status));
                c->exited = 1;
                if (!c->ending) stop_child(c);
                break;
            }
            if (c->active && c->saver == pid) {
                c->saver = -1;
                if (status != 0) c->home_save = HOME_REFUSED;
                break;
            }
        }
    }
    int active = 0;
    for (int i = 0; i < MAX_APPS; i++) {
        struct child_slot *c = &g_children[i];
        if (!c->active) continue;
        if (c->exited && kill(-c->pid, 0) != 0 && !saves_home(c)) {
            finish_child(c);
            continue;
        }
        active++;
        if (c->ending && ms_without_write(&g_writes, (int64_t)(monotonic_us() / 1000)) >= APP_QUIET_MS) {
            kill(-c->pid, SIGKILL);
        }
    }
    return active;
}

static void handle_kill(uint32_t app_id) {
    for (int i = 0; i < MAX_APPS; i++) {
        if (g_children[i].active && g_children[i].app_id == app_id) {
            stop_child(&g_children[i]);
            return;
        }
    }
}

static uint64_t receive(uint8_t *buf) {
    /* Touch writable byte before VMMCALL so PTE.W is guaranteed 1 even without MADV_DONTFORK. */
    *(volatile uint8_t *)buf = 0;
    return vmcall2(HC_ZYGOTE_RECV, (uint64_t)(uintptr_t)buf, MAX_ZYGOTE_MSG);
}

static int is_shutdown(const uint8_t *buf, uint64_t len) {
    return len != UINT64_MAX && len >= ZYGOTE_HEADER_BYTES && rd_u32(buf) == ZYGOTE_MAGIC &&
           rd_u16(buf + 4) == CMD_SHUTDOWN;
}

/* The programs get time to write their files. A second order from the host ends this time. */
static void shutdown_all(uint8_t *buf) {
    for (int i = 0; i < MAX_APPS; i++) {
        if (g_children[i].active) stop_child(&g_children[i]);
    }
    while (reap_children() > 0) {
        if (is_shutdown(buf, receive(buf))) {
            for (int i = 0; i < MAX_APPS; i++) {
                if (g_children[i].active) kill(-g_children[i].pid, SIGKILL);
            }
        }
        struct timespec ts = {0, 5000000}; /* 5 ms */
        nanosleep(&ts, NULL);
    }
    sync();
    if (g_wm_pid > 0) kill(g_wm_pid, SIGTERM);
    if (g_xwayland_pid > 0) kill(g_xwayland_pid, SIGTERM);
    if (g_wl_pid > 0) kill(g_wl_pid, SIGTERM);
    if (g_wl_ctl_fd >= 0) {
        close(g_wl_ctl_fd);
        g_wl_ctl_fd = -1;
    }
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    /* Collect the processes that outlive the first process of an application. */
    (void)prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
    mkdir_p_simple("/tmp/zygote", 0755);
    mkdir_p_simple("/tmp/home", 0700);
    if (chown("/tmp/home", 1000, 1000) != 0) {
        perror("cranos_zygote: chown /tmp/home");
    }

    if (access("/run/cranos-vfs", R_OK) == 0) g_caps |= CAP_VFS;
    if (access("/sys/class/net/cran0", F_OK) == 0) g_caps |= CAP_NET;
    setup_cgroup2();
    start_warm_display_stack();

    (void)vmcall2(HC_ZYGOTE_HELLO, (uint64_t)g_caps, 0);

    uint8_t *cmd_buf = NULL;
    if (posix_memalign((void **)&cmd_buf, 4096, MAX_ZYGOTE_MSG) != 0 || !cmd_buf) {
        vmcall2(HC_SHUTDOWN, 1, 0);
        return 1;
    }
    /* Keep the hypercall RX page strictly private to the parent so fork() never marks it CoW RO. */
    (void)madvise(cmd_buf, MAX_ZYGOTE_MSG, MADV_DONTFORK);
    memset(cmd_buf, 0, MAX_ZYGOTE_MSG);

    unsigned idle = 0;
    int chrome_prewarmed = 0;
    for (;;) {
        reap_children();
        uint64_t got = receive(cmd_buf);
        if (got == 0) {
            idle++;
            if (!chrome_prewarmed && idle == 64) {
                chrome_prewarmed = 1;
                prewarm_chrome_assets();
            }
            if (idle < 64) {
                __asm__ volatile("pause");
            } else if (idle < 512) {
                struct timespec ts = {0, 200000}; /* 200 us hot burst */
                nanosleep(&ts, NULL);
            } else {
                struct timespec ts = {0, 3000000}; /* 3 ms idle */
                nanosleep(&ts, NULL);
            }
            continue;
        }
        if (got == UINT64_MAX) {
            break;
        }
        idle = 0;
        if (got < ZYGOTE_HEADER_BYTES || rd_u32(cmd_buf) != ZYGOTE_MAGIC) {
            continue;
        }
        uint16_t op = rd_u16(cmd_buf + 4);
        uint32_t app_id = rd_u32(cmd_buf + 8);
        if (op == CMD_SHUTDOWN) {
            break;
        } else if (op == CMD_SPAWN) {
            struct zygote_spawn_req req;
            if (decode_spawn_req(cmd_buf, (size_t)got, &req) == 0) {
                handle_spawn(&req);
            } else {
                send_event(EVT_ERROR, app_id, (uint64_t)(-EINVAL), 0, "bad spawn request");
            }
        } else if (op == CMD_KILL) {
            handle_kill(app_id);
        }
    }

    shutdown_all(cmd_buf);
    return 0;
}

#endif /* ZYGOTE_HOST_TEST */
