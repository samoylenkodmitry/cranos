/*
 * CranOS Android-Zygote-style warm shared container host supervisor (`/mnt/cranos_zygote`).
 *
 * Pre-warms Venus/Wayland (`wl_headless --switch-windows --hypercall`), XWayland (`:0`) +
 * `xfwm4`, cgroup v2, and core shared libraries (`dlopen(RTLD_LAZY | RTLD_GLOBAL)`), then
 * receives host commands over direct AMD SVM hypercalls (`HC_ZYGOTE_RECV`) to `fork()`
 * isolated per-app mount-namespace + cgroup v2 children in <50 ms without rebooting Linux.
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
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifndef ZYGOTE_HOST_TEST
#include <dlfcn.h>
#include <grp.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/mount.h>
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

#define CAP_WAYLAND (1U << 0)
#define CAP_X11     (1U << 1)
#define CAP_VENUS   (1U << 2)
#define CAP_VFS     (1U << 3)
#define CAP_NET     (1U << 4)
#define CAP_CGROUP2 (1U << 5)

#define CMD_SPAWN     1U
#define CMD_KILL      2U
#define CMD_FOCUS     3U
#define CMD_OPEN_FILE 4U
#define CMD_SHUTDOWN  250U

#define EVT_SPAWNED 1U
#define EVT_EXITED  2U
#define EVT_ERROR   3U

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
    char open_file[512];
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

#ifndef ZYGOTE_HOST_TEST

struct child_slot {
    int active;
    uint32_t app_id;
    pid_t pid;
    char home_dir[128];
    char cgroup_dir[128];
};

static struct child_slot g_children[MAX_APPS];
static pid_t g_wl_pid = -1;
static pid_t g_xwayland_pid = -1;
static pid_t g_wm_pid = -1;
static uint32_t g_caps = 0;

static inline uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    uint64_t ret = nr;
    __asm__ volatile(
        "vmmcall"
        : "+a"(ret)
        : "b"(rbx), "c"(rcx)
        : "memory", "cc");
    return ret;
}

static uint64_t monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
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

static void preload_shared_libraries(void) {
    static const char *libs[] = {
        "libm.so.6",
        "libX11.so.6",
        "libwayland-client.so.0",
        "libEGL.so.1",
        "libvulkan.so.1",
        "libfontconfig.so.1",
        "libfreetype.so.6",
    };
    for (size_t i = 0; i < sizeof(libs) / sizeof(libs[0]); i++) {
        (void)dlopen(libs[i], RTLD_LAZY | RTLD_GLOBAL);
    }
    static const char *chrome_assets[] = {
        "/opt/google/chrome/chrome",
        "/opt/google/chrome/icudtl.dat",
        "/opt/google/chrome/v8_context_snapshot.bin",
        "/opt/google/chrome/resources.pak",
    };
    for (size_t i = 0; i < sizeof(chrome_assets) / sizeof(chrome_assets[0]); i++) {
        int fd = open(chrome_assets[i], O_RDONLY);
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
    mkdir("/sys/fs/cgroup", 0755);
    if (mount("cgroup2", "/sys/fs/cgroup", "cgroup2", 0, "") == 0 || errno == EBUSY) {
        if (access("/sys/fs/cgroup/cgroup.controllers", R_OK) == 0) {
            (void)write_text_file("/sys/fs/cgroup/cgroup.subtree_control", "+memory +pids");
            g_caps |= CAP_CGROUP2;
        }
    }
}

static void start_warm_display_stack(void) {
    int has_dri = (access("/dev/dri/renderD128", R_OK | W_OK) == 0);
    int has_wl = (access("/mnt/wl_headless", X_OK) == 0);
    int has_xwayland = (access("/usr/bin/Xwayland", X_OK) == 0);
    int has_xvfb = (access("/usr/bin/Xvfb", X_OK) == 0);

    mkdir_p_simple("/tmp/run", 0700);
    chown("/tmp/run", 1000, 1000);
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

        pid_t p = fork();
        if (p == 0) {
            if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
            char *argv[] = {
                "/mnt/wl_headless",
                "--width", "1280",
                "--height", "720",
                "--drm", "/dev/dri/renderD128",
                "--socket", "cranos-zygote-0",
                "--switch-windows",
                "--hypercall",
                NULL,
            };
            execv(argv[0], argv);
            _exit(127);
        }
        g_wl_pid = p;
        if (wait_for_socket(g_wl_pid, "/tmp/run/cranos-zygote-0", 4000) == 0) {
            g_caps |= CAP_WAYLAND | CAP_VENUS;
            setenv("WAYLAND_DISPLAY", "cranos-zygote-0", 1);
            if (has_xwayland) {
                pid_t xp = fork();
                if (xp == 0) {
                    if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
                    char *argv[] = {
                        "/usr/bin/Xwayland", ":0",
                        "-shm", "-geometry", "1280x720",
                        "-nolisten", "tcp", "-noreset",
                        NULL,
                    };
                    execv(argv[0], argv);
                    _exit(127);
                }
                g_xwayland_pid = xp;
                if (wait_for_socket(g_xwayland_pid, "/tmp/.X11-unix/X0", 3000) == 0) {
                    g_caps |= CAP_X11;
                }
            }
        }
    } else if (has_xvfb) {
        pid_t xp = fork();
        if (xp == 0) {
            if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
            char *argv[] = {
                "/usr/bin/Xvfb", ":0",
                "-screen", "0", "1120x700x24",
                "-nolisten", "tcp", "-noreset",
                "-extension", "GLX",
                NULL,
            };
            execv(argv[0], argv);
            _exit(127);
        }
        g_xwayland_pid = xp;
        if (wait_for_socket(g_xwayland_pid, "/tmp/.X11-unix/X0", 3000) == 0) {
            g_caps |= CAP_X11;
            if (access("/mnt/x11", X_OK) == 0) {
                pid_t bp = fork();
                if (bp == 0) {
                    if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
                    setenv("DISPLAY", ":0", 1);
                    char *argv[] = { "/mnt/x11", NULL };
                    execv(argv[0], argv);
                    _exit(127);
                }
                g_wl_pid = bp;
            }
        }
    }

    if ((g_caps & CAP_X11) != 0 && access("/usr/bin/xfwm4", X_OK) == 0) {
        pid_t wp = fork();
        if (wp == 0) {
            if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) _exit(126);
            setenv("DISPLAY", ":0", 1);
            setenv("GDK_BACKEND", "x11", 1);
            unsetenv("WAYLAND_DISPLAY");
            char *argv[] = {
                "/usr/bin/xfwm4", "--compositor=off", "--sm-client-disable", NULL
            };
            execv(argv[0], argv);
            _exit(127);
        }
        g_wm_pid = wp;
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

    char home_dir[128];
    snprintf(home_dir, sizeof(home_dir), "/tmp/zygote/app-%u/home", req->app_id);
    mkdir_p_simple(home_dir, 0700);
    chown(home_dir, 1000, 1000);

    pid_t pid = fork();
    if (pid < 0) {
        send_event(EVT_ERROR, req->app_id, (uint64_t)(-errno), 0, "fork failed");
        return;
    }
    if (pid == 0) {
        setsid();
        char cg[128];
        apply_child_cgroup(req->app_id, req->mem_limit_mib, cg, sizeof(cg));

        /* Private per-app mount namespace so each container sees only its home & mounts. */
        if (unshare(CLONE_NEWNS) == 0) {
            (void)mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL);
            if ((req->flags & SPAWN_FLAG_DIR_HOME) != 0 && access("/run/cranos-vfs/home", R_OK) == 0) {
                (void)mount("/run/cranos-vfs/home", "/tmp/home", NULL, MS_BIND, NULL);
            } else {
                (void)mount(home_dir, "/tmp/home", NULL, MS_BIND, NULL);
            }
        }

        if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) {
            _exit(126);
        }
        setenv("HOME", "/tmp/home", 1);
        setenv("XDG_RUNTIME_DIR", "/tmp/run", 1);
        setenv("XDG_CONFIG_HOME", "/tmp/home/config", 1);
        setenv("XDG_CACHE_HOME", "/tmp/home/cache", 1);
        setenv("NO_AT_BRIDGE", "1", 1);
        if (req->open_file[0] != '\0') {
            setenv("CRANOS_OPEN_FILE", req->open_file, 1);
        } else {
            unsetenv("CRANOS_OPEN_FILE");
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

        char x11_marker[140];
        snprintf(x11_marker, sizeof(x11_marker), "/mnt/apps/%s.x11", req->program);
        int force_x11 = ((req->flags & SPAWN_FLAG_X11) != 0) || (access(x11_marker, F_OK) == 0);
        if (!force_x11 && (g_caps & CAP_WAYLAND) != 0) {
            setenv("CRANOS_WAYLAND", "1", 1);
            setenv("WAYLAND_DISPLAY", "cranos-zygote-0", 1);
            unsetenv("DISPLAY");
        } else {
            unsetenv("WAYLAND_DISPLAY");
            unsetenv("CRANOS_WAYLAND");
            setenv("DISPLAY", ":0", 1);
            setenv("GDK_BACKEND", "x11", 1);
        }
        if (chdir("/tmp/home") != 0) {
            (void)chdir("/tmp");
        }
        char *argv[] = { "/usr/bin/bash", app_script, NULL };
        execv(argv[0], argv);
        _exit(127);
    }

    uint32_t spawn_us = (uint32_t)(monotonic_us() - t0);
    g_children[slot].active = 1;
    g_children[slot].app_id = req->app_id;
    g_children[slot].pid = pid;
    snprintf(g_children[slot].home_dir, sizeof(g_children[slot].home_dir), "%s", home_dir);
    snprintf(g_children[slot].cgroup_dir, sizeof(g_children[slot].cgroup_dir), "/sys/fs/cgroup/app-%u", req->app_id);
    send_event(EVT_SPAWNED, req->app_id, (uint64_t)pid, spawn_us, NULL);
}

static void reap_children(void) {
    int status = 0;
    pid_t pid;
    while ((pid = waitpid(-1, &status, WNOHANG)) > 0) {
        for (int i = 0; i < MAX_APPS; i++) {
            if (g_children[i].active && g_children[i].pid == pid) {
                int code = WIFEXITED(status) ? WEXITSTATUS(status) : (128 + WTERMSIG(status));
                uint32_t aid = g_children[i].app_id;
                g_children[i].active = 0;
                if (g_children[i].cgroup_dir[0] != '\0') {
                    rmdir(g_children[i].cgroup_dir);
                }
                send_event(EVT_EXITED, aid, (uint64_t)(int64_t)code, 0, NULL);
                break;
            }
        }
    }
}

static void handle_kill(uint32_t app_id) {
    for (int i = 0; i < MAX_APPS; i++) {
        if (g_children[i].active && g_children[i].app_id == app_id) {
            pid_t target = g_children[i].pid;
            kill(-target, SIGTERM);
            int status = 0;
            int reaped = 0;
            for (int w = 0; w < 10; w++) {
                if (waitpid(target, &status, WNOHANG) == target) {
                    reaped = 1;
                    break;
                }
                struct timespec ts = {0, 10000000}; /* 10 ms */
                nanosleep(&ts, NULL);
            }
            if (!reaped) {
                kill(-target, SIGKILL);
                (void)waitpid(target, &status, 0);
            }
            int code = WIFEXITED(status) ? WEXITSTATUS(status) : (128 + WTERMSIG(status));
            g_children[i].active = 0;
            if (g_children[i].cgroup_dir[0] != '\0') {
                rmdir(g_children[i].cgroup_dir);
            }
            send_event(EVT_EXITED, app_id, (uint64_t)(int64_t)code, 0, NULL);
            return;
        }
    }
}

static void shutdown_all(void) {
    for (int i = 0; i < MAX_APPS; i++) {
        if (g_children[i].active) {
            kill(-g_children[i].pid, SIGTERM);
        }
    }
    if (g_wm_pid > 0) kill(g_wm_pid, SIGTERM);
    if (g_xwayland_pid > 0) kill(g_xwayland_pid, SIGTERM);
    if (g_wl_pid > 0) kill(g_wl_pid, SIGTERM);
}

int main(void) {
    signal(SIGPIPE, SIG_IGN);
    mkdir_p_simple("/tmp/zygote", 0755);
    mkdir_p_simple("/tmp/home", 0700);
    chown("/tmp/home", 1000, 1000);

    if (access("/run/cranos-vfs", R_OK) == 0) g_caps |= CAP_VFS;
    if (access("/sys/class/net/cran0", F_OK) == 0) g_caps |= CAP_NET;
    setup_cgroup2();
    preload_shared_libraries();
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
    for (;;) {
        reap_children();
        /* Touch writable byte before VMMCALL so PTE.W is guaranteed 1 even without MADV_DONTFORK. */
        volatile uint8_t *touch = cmd_buf;
        *touch = 0;
        uint64_t got = vmcall2(HC_ZYGOTE_RECV, (uint64_t)(uintptr_t)cmd_buf, MAX_ZYGOTE_MSG);
        if (got == 0) {
            idle++;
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

    shutdown_all();
    return 0;
}

#endif /* ZYGOTE_HOST_TEST */
