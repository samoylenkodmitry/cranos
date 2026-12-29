/*
 * CranOS VM Snapshot Capture & Clone-Resume Helper (`/mnt/cranos_snap_wait`).
 *
 * Supports two modes:
 * 1. One-shot template capture (default / `--exit-after-capture` / `--test-init`):
 *    Pre-warms application files into the Linux page cache (`posix_fadvise`), arms a
 *    page-aligned `CRNSCKY1` cookie shared with the AMD SVM hypervisor, and executes
 *    `VMMCALL(HC_SNAPSHOT_READY)`.
 * 2. Live desktop session supervisor (`--live-session -- <cmd...>`):
 *    Runs as root around an unprivileged desktop session (e.g. `setpriv ... session.sh`),
 *    polls `VMMCALL(HC_SNAPSHOT_POLL)` every 32 ms, and on checkpoint (`cmd == 1`) or
 *    hibernate-on-close (`cmd == 2`) freezes all session processes (`SIGSTOP`).
 *    If any session process holds an open DRM/dmabuf descriptor or mapping (`/dev/dri/`,
 *    `/dmabuf:`, `anon_inode:dmabuf`), the guest asks CranOS to keep the graphics card
 *    (`save_with_card`) without terminating any app process. Otherwise it signals
 *    `wl_headless` (`SIGUSR1`) to drop Vulkan/Venus state, unbinds `virtio_gpu`, flushes
 *    writes, and invokes `VMMCALL(HC_SNAPSHOT_READY)` with `SNAP_FLAG_LIVE_SESSION`.
 *    On wake (either in-place continue `rax == 0` or restored snapshot `rax == 1`),
 *    rebinds `virtio_gpu` when unbound, restores `/dev/dri` node permissions, signals
 *    `wl_headless` (`SIGUSR2`) to re-init Venus, resumes all stopped session processes
 *    (`SIGCONT`), and forwards any fresh `open_file`/`open_url` cookie target.
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/random.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "files_written.h"
#include "x_server.h"

#define HC_SHUTDOWN                  0xC4A00003ULL
#define HC_SNAPSHOT_READY            0xC4A0001BULL
#define HC_SNAPSHOT_POLL             0xC4A0001FULL
/* A close waits for this at most before the copy of the memory begins. Each poll wakes a core. */
#define LIVE_POLL_US                 32000
/* With this reason the call says that the guest cannot save. */
#define SNAP_CANNOT_GRAPHICS         1ULL
#define SNAP_GOES_ON                 3ULL
/* With this reason the call asks whether CranOS keeps the card of this guest for its next start. */
#define SNAP_ASKS_FOR_CARD           2ULL
#define SNAP_KEEPS_CARD              4ULL
/* The answer to HC_SNAPSHOT_READY while the card still works for this guest. */
#define SNAP_CARD_BUSY               2ULL
/* A program can wait for a picture that never comes. */
#define CARD_WAIT_MS                 3000
/* A thread can wait for a slow disk before it stops. */
#define STOP_WAIT_MS                 500
#define FILES_LEFT                   "[snap-abort] files_left=1 a disk does not take the files of the programs\n"
#define SNAP_FLAG_EXIT_AFTER_CAPTURE (1ULL << 0)
#define SNAP_FLAG_LIVE_SESSION       (1ULL << 1)
#define SNAP_FLAG_BASE_TEMPLATE      (1ULL << 2)
#define SNAP_FLAG_CARD               (1ULL << 3)

#define SNAPSHOT_COOKIE_VERSION 2U
#define SNAPSHOT_COOKIE_SHORT_LEN 64U
#define SNAPSHOT_COOKIE_STR_LEN 384U
#define SNAPSHOT_COOKIE_MOUNTS_LEN 512U
#define SNAPSHOT_COOKIE_RESERVED_LEN 448U

/* Image.base() writes etc/cran-wait-socket-v1 only when this marker is present in the binary. */
__attribute__((used)) static const char WAIT_SOCKET_MARKER[] = "cran-wait-socket-v1";

#define MAX_SESSION_PIDS 1024

struct cranos_snap_cookie {
    char     magic[8];       /* "CRNSCKY1" */
    uint32_t version;        /* 2 (v1 prefix 0..1024 unchanged) */
    uint32_t flags;
    uint64_t restore_gen;
    uint64_t epoch_secs;
    uint64_t rng64[4];
    char     launch_program[SNAPSHOT_COOKIE_SHORT_LEN];     /* offsets 64..128 */
    char     launch_home[SNAPSHOT_COOKIE_SHORT_LEN];        /* offsets 128..192 */
    char     launch_flags[SNAPSHOT_COOKIE_SHORT_LEN];       /* offsets 192..256 */
    char     open_url[SNAPSHOT_COOKIE_STR_LEN];             /* offsets 256..640 */
    char     open_file[SNAPSHOT_COOKIE_STR_LEN];            /* offsets 640..1024 */
    char     launch_mounts[SNAPSHOT_COOKIE_MOUNTS_LEN];     /* offsets 1024..1536 (v2) */
    char     launch_share_group[SNAPSHOT_COOKIE_SHORT_LEN]; /* offsets 1536..1600 (v2) */
    uint8_t  reserved[SNAPSHOT_COOKIE_RESERVED_LEN];        /* offsets 1600..2048 (v2) */
};

_Static_assert(offsetof(struct cranos_snap_cookie, launch_mounts) == 1024, "v1 prefix must stay 1024B");
_Static_assert(offsetof(struct cranos_snap_cookie, launch_share_group) == 1536, "share_group offset mismatch");
_Static_assert(sizeof(struct cranos_snap_cookie) == 2048, "cookie v2 layout must match Rust");

#ifdef CRANOS_TEST
static uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx);
#else
static inline uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    uint64_t ret = nr;
    __asm__ volatile(
        "vmmcall"
        : "+a"(ret)
        : "b"(rbx), "c"(rcx)
        : "memory", "cc");
    return ret;
}
#endif

static void prewarm_path(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        (void)posix_fadvise(fd, 0, st.st_size, POSIX_FADV_WILLNEED);
    }
    close(fd);
}

static void prewarm_configured_paths(void) {
    const char *raw = getenv("CRANOS_PREWARM_PATHS");
    if (!raw || !raw[0]) return;
    char buf[1024];
    snprintf(buf, sizeof(buf), "%s", raw);
    char *save = NULL;
    for (char *tok = strtok_r(buf, ":", &save); tok != NULL; tok = strtok_r(NULL, ":", &save)) {
        if (tok[0] == '/') {
            prewarm_path(tok);
        }
    }
}

static void emit_test_line(const char *line) {
    /* Raise console_loglevel so KERN_EMERG prints synchronously on serial8250_console_write. */
    (void)syscall(SYS_syslog, 8, NULL, 7);
    (void)mkdir("/dev", 0755);
    (void)mount("devtmpfs", "/dev", "devtmpfs", 0, NULL);
    (void)mknod("/dev/kmsg", S_IFCHR | 0600, makedev(1, 11));
    int kfd = open("/dev/kmsg", O_WRONLY);
    if (kfd >= 0) {
        char buf[1024];
        int n = snprintf(buf, sizeof(buf), "<0>%s\n", line);
        if (n > 0) {
            ssize_t wr = write(kfd, buf, (size_t)n);
            (void)wr;
        }
        close(kfd);
    }
    printf("%s\n", line);
    fflush(stdout);
}

/* The desktop writes the time zone into the reserved bytes of a v2 page. An older desktop leaves
 * zeros there. Zone::guest_block in cranos-runtime builds the same layout. */
struct cranos_snap_zone {
    char     mark[8];   /* "CRNZONE1" */
    char     name[64];  /* empty for UTC */
    uint32_t file_len;
    uint8_t  file[372];
};
_Static_assert(sizeof(struct cranos_snap_zone) == SNAPSHOT_COOKIE_RESERVED_LEN, "zone must fit the page");

/* A name becomes a path below /etc/zoneinfo, so it has only the characters of zone names. */
static int zone_name_is_safe(const char *name) {
    const char *end = memchr(name, 0, sizeof ((struct cranos_snap_zone *)0)->name);
    if (!end || end == name || name[0] == '/' || end[-1] == '/' || strstr(name, "//"))
        return 0;
    for (const char *c = name; c < end; c++)
        if (!isalnum((unsigned char)*c) && !strchr("/_+-", *c))
            return 0;
    return 1;
}

/* Gives the zone of the desktop to the guest. Programs without TZ follow /etc/localtime, also while
 * they run. launch.sh makes this link from TZ, so before launch.sh TZ names the zone too. */
static void apply_zone(const struct cranos_snap_cookie *c, int before_launch) {
    const struct cranos_snap_zone *zone = (const void *)((const char *)c + 1600);
    char path[96], *slash;
    if (c->version < 2U || memcmp(zone->mark, "CRNZONE1", sizeof zone->mark) != 0)
        return;
    if (!zone->name[0]) {
        /* UTC. The saved memory can have another zone. */
        unsetenv("TZ");
        unsetenv("TZDIR");
        (void)unlink("/etc/localtime");
        return;
    }
    if (!zone_name_is_safe(zone->name) || zone->file_len < 44 || zone->file_len > sizeof zone->file ||
        memcmp(zone->file, "TZif", 4) != 0)
        return;
    snprintf(path, sizeof path, "/etc/zoneinfo/%s", zone->name);
    (void)mkdir("/etc", 0755);
    for (slash = strchr(path + 5, '/'); slash; slash = strchr(slash + 1, '/')) {
        *slash = 0;
        (void)mkdir(path, 0755);
        *slash = '/';
    }
    /* A program from the saved memory can read both names now, so each change is one rename. */
    static const char next[] = "/etc/zoneinfo/.next";
    (void)unlink(next);
    int fd = open(next, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    if (fd < 0)
        return;
    ssize_t n = write(fd, zone->file, zone->file_len);
    if (close(fd) != 0 || n != (ssize_t)zone->file_len || rename(next, path) != 0)
        return;
    setenv("TZDIR", "/etc/zoneinfo", 1);
    setenv("TZ", zone->name, 1);
    if (before_launch)
        return;
    (void)unlink("/etc/.localtime");
    if (symlink(path, "/etc/.localtime") == 0 && rename("/etc/.localtime", "/etc/localtime") == 0) {
        unsetenv("TZ");
        unsetenv("TZDIR");
    }
}

static void log_serial_line(const char *line);

/* Each copy of a saved memory starts with the same random generator. A write to /dev/urandom reaches the
 * generator up to a minute later. So add the seed of this copy, and make Linux use it at once. */
static int renew_random(const uint64_t seed[4]) {
    struct {
        struct rand_pool_info head;
        uint8_t data[32];
    } add;
    int fd = open("/dev/urandom", O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        log_serial_line("[snap-wake] no /dev/urandom, so this copy keeps the random numbers of the saved memory\n");
        return -1;
    }
    add.head.entropy_count = 256;
    add.head.buf_size = sizeof(add.data);
    memcpy(add.data, seed, sizeof(add.data));
    int bad = ioctl(fd, RNDADDENTROPY, &add) != 0;
    bad |= ioctl(fd, RNDRESEEDCRNG) != 0;
    explicit_bzero(&add, sizeof(add));
    close(fd);
    if (bad) log_serial_line("[snap-wake] the random generator did not take the new seed\n");
    return bad ? -1 : 0;
}

static void apply_clone_clock(const struct cranos_snap_cookie *c) {
    if (c->epoch_secs > 1700000000ULL) {
        struct timespec ts;
        ts.tv_sec = (time_t)c->epoch_secs;
        ts.tv_nsec = 0;
        (void)clock_settime(CLOCK_REALTIME, &ts);
    }
}

#ifndef CRANOS_CGROUP_MEM_MAX_PATH
#define CRANOS_CGROUP_MEM_MAX_PATH "/sys/fs/cgroup/container/memory.max"
#endif

static void write_existing_cgroup_text(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_TRUNC | O_CLOEXEC);
    if (fd < 0) return;
    size_t len = strlen(text);
    ssize_t wr = write(fd, text, len);
    (void)wr;
    close(fd);
}

/* Updates /sys/fs/cgroup/container/memory.max on kept-session wake when launch_flags carries
 * `mem=<64..=8192>` or `mem=max`. Absent or invalid tokens fail closed without touching the limit. */
static void apply_memory_limit_from_cookie(const struct cranos_snap_cookie *c) {
    size_t n = strnlen(c->launch_flags, sizeof(c->launch_flags));
    if (n == 0) return;
    char buf[SNAPSHOT_COOKIE_SHORT_LEN + 1];
    memcpy(buf, c->launch_flags, n);
    buf[n] = '\0';
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok != NULL; tok = strtok_r(NULL, ",", &save)) {
        if (strncmp(tok, "mem=", 4) != 0) continue;
        const char *val = tok + 4;
        if (strcmp(val, "max") == 0) {
            write_existing_cgroup_text(CRANOS_CGROUP_MEM_MAX_PATH, "max\n");
            return;
        }
        if (*val < '0' || *val > '9') return;
        for (const char *p = val; *p; p++)
            if (*p < '0' || *p > '9') return;
        errno = 0;
        char *end = NULL;
        unsigned long long mib = strtoull(val, &end, 10);
        if (errno || !end || *end != '\0' || mib < 64ULL || mib > 8192ULL) return;
        char out[64];
        snprintf(out, sizeof(out), "%llu\n", mib * 1024ULL * 1024ULL);
        write_existing_cgroup_text(CRANOS_CGROUP_MEM_MAX_PATH, out);
        return;
    }
}

static void apply_clone_cookie(const struct cranos_snap_cookie *c, int preserve_machine_id,
                               int before_launch) {
    apply_clone_clock(c);
    (void)renew_random(c->rng64);
    if (!preserve_machine_id) {
        (void)mkdir("/etc", 0755);
        int mfd = open("/etc/machine-id", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (mfd >= 0) {
            char id[34];
            uint64_t own[2] = {0, 0};
            /* Each program can read this file, so it gets no part of the seed. */
            (void)!getrandom(own, sizeof(own), 0);
            snprintf(id, sizeof(id), "%016llx%016llx\n", (unsigned long long)own[0], (unsigned long long)own[1]);
            ssize_t wr = write(mfd, id, 33);
            (void)wr;
            close(mfd);
        }
    }
    apply_zone(c, before_launch);
    if (!before_launch) {
        apply_memory_limit_from_cookie(c);
    }
    char gen_buf[32];
    snprintf(gen_buf, sizeof(gen_buf), "%llu", (unsigned long long)c->restore_gen);
    setenv("CRANOS_RESTORE_GEN", gen_buf, 1);
    if (c->open_url[0] != '\0') {
        setenv("CRANOS_OPEN_URL", c->open_url, 1);
    }
    if (c->open_file[0] != '\0') {
        setenv("CRANOS_OPEN_FILE", c->open_file, 1);
    }
}

/* ---- Live desktop session snapshot supervisor (`--live-session`) ---- */

static pid_t read_pid_file(const char *path) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    char buf[32];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return -1;
    buf[n] = '\0';
    long v = strtol(buf, NULL, 10);
    return (v > 1) ? (pid_t)v : -1;
}

static int parse_proc_stat(pid_t pid, char *out_state, pid_t *out_ppid, pid_t *out_pgrp) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/stat", (int)pid);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return -1;
    buf[n] = '\0';
    char *rp = strrchr(buf, ')');
    if (!rp || rp[1] != ' ' || rp[2] == '\0') return -1;
    if (out_state) *out_state = rp[2];
    int ppid = 0, pgrp = 0;
    if (sscanf(rp + 3, " %d %d", &ppid, &pgrp) != 2) return -1;
    if (out_ppid) *out_ppid = (pid_t)ppid;
    if (out_pgrp) *out_pgrp = (pid_t)pgrp;
    return 0;
}

static int is_session_descendant(pid_t pid, pid_t root_pid, pid_t root_pgid) {
    if (pid == root_pid) return 1;
    pid_t cur = pid;
    for (int depth = 0; depth < 32 && cur > 1; depth++) {
        pid_t ppid = 0, pgrp = 0;
        if (parse_proc_stat(cur, NULL, &ppid, &pgrp) != 0)
            return 0;
        if (pgrp == root_pgid || ppid == root_pid)
            return 1;
        if (ppid == cur)
            break;
        cur = ppid;
    }
    return 0;
}

static int pid_list_contains(const pid_t *list, size_t count, pid_t pid) {
    for (size_t i = 0; i < count; i++) {
        if (list[i] == pid) return 1;
    }
    return 0;
}

static void collect_session_pids(
    pid_t self_pid,
    pid_t root_pid,
    pid_t wl_pid,
    pid_t *stopped,
    size_t *stopped_cnt)
{
    DIR *dir = opendir("/proc");
    if (!dir) return;
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        if (!isdigit((unsigned char)de->d_name[0]))
            continue;
        long v = strtol(de->d_name, NULL, 10);
        if (v <= 1) continue;
        pid_t pid = (pid_t)v;
        if (pid == self_pid || pid == wl_pid)
            continue;
        if (!is_session_descendant(pid, root_pid, root_pid))
            continue;
        if (!pid_list_contains(stopped, *stopped_cnt, pid) && *stopped_cnt < MAX_SESSION_PIDS) {
            stopped[(*stopped_cnt)++] = pid;
        }
    }
    closedir(dir);
}

static int pid_alive(pid_t pid) {
    if (pid <= 1) return 0;
    char st = '\0';
    return parse_proc_stat(pid, &st, NULL, NULL) == 0 && st != 'Z' && st != 'X';
}

static int find_virtio_gpu_dev(char *out, size_t out_sz) {
    out[0] = '\0';
    DIR *dir = opendir("/sys/bus/virtio/drivers/virtio_gpu");
    if (!dir) return -1;
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        if (strncmp(de->d_name, "virtio", 6) == 0 && isdigit((unsigned char)de->d_name[6])) {
            snprintf(out, out_sz, "%.63s", de->d_name);
            closedir(dir);
            return 0;
        }
    }
    closedir(dir);
    return -1;
}

static int write_sysfs_str(const char *path, const char *val) {
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    size_t len = strlen(val);
    ssize_t n = write(fd, val, len);
    close(fd);
    return (n == (ssize_t)len) ? 0 : -1;
}

static void chmod_all_dri_nodes(void) {
    DIR *dir = opendir("/dev/dri");
    if (!dir) return;
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        if (strncmp(de->d_name, "renderD", 7) == 0 || strncmp(de->d_name, "card", 4) == 0) {
            char p[96];
            snprintf(p, sizeof(p), "/dev/dri/%.63s", de->d_name);
            (void)chmod(p, 0666);
        }
    }
    closedir(dir);
}

static int any_dri_render_node_exists(void) {
    DIR *dir = opendir("/dev/dri");
    if (!dir) return 0;
    struct dirent *de;
    int found = 0;
    while ((de = readdir(dir)) != NULL) {
        if (strncmp(de->d_name, "renderD", 7) == 0) {
            found = 1;
            break;
        }
    }
    closedir(dir);
    return found;
}

static void wait_dri_render_state(int want_exists, int timeout_ms) {
    int waited_us = 0;
    while (waited_us < timeout_ms * 1000) {
        if (any_dri_render_node_exists() == want_exists)
            return;
        usleep(500);
        waited_us += 500;
    }
}

static void wait_path_state(const char *path, int want_exists, int timeout_ms) {
    int waited_us = 0;
    while (waited_us < timeout_ms * 1000) {
        int exists = (access(path, F_OK) == 0);
        if (exists == want_exists)
            return;
        usleep(500);
        waited_us += 500;
    }
}

static int64_t mono_ms(void) {
    struct timespec ts = {0, 0};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000LL + (int64_t)ts.tv_nsec / 1000000LL;
}

static void log_serial_line(const char *line) {
    int fd = open("/dev/ttyS0", O_WRONLY | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd >= 0) {
        ssize_t wr = write(fd, line, strlen(line));
        (void)wr;
        close(fd);
    }
}

static void dispatch_restored_open_target(const struct cranos_snap_cookie *cookie) {
    const char *file_arg = cookie->open_file[0] ? cookie->open_file : NULL;
    const char *url_arg = cookie->open_url[0] ? cookie->open_url : NULL;
    const char *arg = file_arg ? file_arg : url_arg;
    if (!arg) return;
    const char *handler = getenv("CRANOS_OPEN_HANDLER");
    if (!handler || !handler[0] || access(handler, X_OK) != 0)
        return;

    pid_t helper = fork();
    if (helper != 0) return;
    /* The end of the session finds the program by its own group. See open_again.sh. */
    (void)setsid();
    /* Child drops to unprivileged UID 1000 matching the running desktop session. */
    if (setgid(1000) != 0 || setuid(1000) != 0)
        _exit(1);
    setenv("HOME", "/tmp/home", 1);
    setenv("XDG_RUNTIME_DIR", "/tmp/run", 1);
    /* The handler takes the display variables from the display process of the session. */
    execl(handler, handler, arg, (char *)NULL);
    _exit(0);
}

/* `target` is an open-file link target or `/proc/<pid>/maps` pathname. The kernel names a
 * graphics buffer "/dmabuf:" (or "anon_inode:dmabuf"). The display server keeps its format table
 * open as "/memfd:cranos-dmabuf-fmt", which is ordinary shared memory and stays across snapshots. */
static int is_card_file(const char *target) {
    return strncmp(target, "/dev/dri/", 9) == 0 ||
           strncmp(target, "/dmabuf:", 8) == 0 ||
           strncmp(target, "anon_inode:dmabuf", 17) == 0;
}

static int find_pid_gpu_fd(const char *proc_root, pid_t pid, char *fd_out, size_t fd_sz,
                           char *target_out, size_t target_sz) {
    char fddir_path[256];
    snprintf(fddir_path, sizeof(fddir_path), "%s/%d/fd", proc_root, (int)pid);
    DIR *fdir = opendir(fddir_path);
    if (!fdir) return 0;
    struct dirent *fde;
    while ((fde = readdir(fdir)) != NULL) {
        if (!isdigit((unsigned char)fde->d_name[0])) continue;
        char link_path[512];
        char target[256];
        snprintf(link_path, sizeof(link_path), "%s/%d/fd/%.63s", proc_root, (int)pid, fde->d_name);
        ssize_t n = readlink(link_path, target, sizeof(target) - 1);
        if (n <= 0) continue;
        target[n] = '\0';
        if (is_card_file(target)) {
            if (fd_out && fd_sz > 0) snprintf(fd_out, fd_sz, "%.16s", fde->d_name);
            if (target_out && target_sz > 0) snprintf(target_out, target_sz, "%s", target);
            closedir(fdir);
            return 1;
        }
    }
    closedir(fdir);
    return 0;
}

static int find_pid_gpu_map(const char *proc_root, pid_t pid, char *target_out, size_t target_sz) {
    char maps_path[256];
    snprintf(maps_path, sizeof(maps_path), "%s/%d/maps", proc_root, (int)pid);
    FILE *f = fopen(maps_path, "re");
    if (!f) return 0;
    char line[512];
    int found = 0;
    int skip_rest = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        size_t len = strlen(line);
        int has_nl = (len > 0 && line[len - 1] == '\n');
        if (skip_rest) {
            skip_rest = !has_nl;
            continue;
        }
        if (!has_nl) skip_rest = 1;
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) {
            line[--len] = '\0';
        }
        /* Format: <addr> <perms> <offset> <dev> <inode>[   <pathname>] */
        const char *p = line;
        for (int field = 0; field < 5; field++) {
            while (*p == ' ' || *p == '\t') p++;
            if (*p == '\0') break;
            while (*p != '\0' && *p != ' ' && *p != '\t') p++;
        }
        while (*p == ' ' || *p == '\t') p++;
        if (*p != '\0' && is_card_file(p)) {
            if (target_out && target_sz > 0) snprintf(target_out, target_sz, "%s", p);
            found = 1;
            break;
        }
    }
    fclose(f);
    return found;
}

/* Generic OS-level GPU-usage detection: inspects `/proc/<pid>/fd` and `/proc/<pid>/maps`
 * for active DRM/dmabuf descriptors or mappings without checking program names or cmdlines. */
static int process_holds_gpu_device_in(const char *proc_root, pid_t pid,
                                       char *kind_out, size_t kind_sz,
                                       char *target_out, size_t target_sz) {
    char fd_name[20];
    if (find_pid_gpu_fd(proc_root, pid, fd_name, sizeof(fd_name), target_out, target_sz)) {
        if (kind_out && kind_sz > 0) snprintf(kind_out, kind_sz, "fd=%.16s", fd_name);
        return 1;
    }
    if (find_pid_gpu_map(proc_root, pid, target_out, target_sz)) {
        if (kind_out && kind_sz > 0) snprintf(kind_out, kind_sz, "map");
        return 1;
    }
    return 0;
}

/* `name` gets the first letters of the process that holds a GPU descriptor or mapping. */
static int find_gpu_device_holder_in(const char *proc_root, const pid_t *skip, size_t skip_cnt,
                                     char *out, size_t out_sz, uint64_t *name) {
    if (out && out_sz > 0) out[0] = '\0';
    if (name) *name = 0;
    DIR *pdir = opendir(proc_root);
    if (!pdir) return 0;
    struct dirent *pde;
    while ((pde = readdir(pdir)) != NULL) {
        if (!isdigit((unsigned char)pde->d_name[0])) continue;
        long v = strtol(pde->d_name, NULL, 10);
        if (v <= 1 || pid_list_contains(skip, skip_cnt, (pid_t)v)) continue;
        char kind[24];
        char target[256];
        if (process_holds_gpu_device_in(proc_root, (pid_t)v, kind, sizeof(kind), target, sizeof(target))) {
            if (name || (out && out_sz > 0)) {
                char comm[64] = "?";
                char cpath[512];
                snprintf(cpath, sizeof(cpath), "%s/%ld/comm", proc_root, v);
                int cfd = open(cpath, O_RDONLY | O_CLOEXEC);
                if (cfd >= 0) {
                    ssize_t cn = read(cfd, comm, sizeof(comm) - 1);
                    close(cfd);
                    if (cn > 0) {
                        comm[cn] = '\0';
                        for (ssize_t k = 0; k < cn; k++) {
                            if (comm[k] == '\n' || comm[k] == '\r') { comm[k] = '\0'; break; }
                        }
                    }
                }
                if (name) {
                    memcpy(name, comm, strnlen(comm, sizeof(*name)));
                }
                if (out && out_sz > 0) {
                    snprintf(out, out_sz, "pid=%ld(%.32s) %.20s target=%.160s", v, comm, kind, target);
                }
            }
            closedir(pdir);
            return 1;
        }
    }
    closedir(pdir);
    return 0;
}

static void signal_all(const pid_t *pids, size_t count, int number) {
    for (size_t i = 0; i < count; i++) (void)kill(pids[i], number);
}

/* A thread that ended counts as stopped. */
static int all_threads_stopped(pid_t pid) {
    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/task", (int)pid);
    DIR *dir = opendir(path);
    if (!dir) return 1;
    int stopped = 1;
    struct dirent *de;
    while (stopped && (de = readdir(dir)) != NULL) {
        char state = '\0';
        if (!isdigit((unsigned char)de->d_name[0])) continue;
        if (parse_proc_stat((pid_t)atoi(de->d_name), &state, NULL, NULL) == 0) {
            stopped = strchr("TtZX", state) != NULL;
        }
    }
    closedir(dir);
    return stopped;
}

/* `kill` returns before another processor has stopped the threads of the process. A thread that waits for a disk
 * stops after its request, so this wait has an end. */
static void wait_stopped(const pid_t *pids, size_t count, int64_t end) {
    for (size_t i = 0; i < count; i++) {
        while (!all_threads_stopped(pids[i]) && mono_ms() < end) usleep(200);
    }
}

/* Reports that a process is in the way. A program can have unsaved work, so the desktop asks it to close.
 * An older CranOS does not know this report and waits for the end. Returns 1 when the programs end. */
static int cannot_save(int exit_after, uint64_t holder, const pid_t *stopped, size_t stopped_cnt) {
    uint64_t answer = vmcall2(HC_SNAPSHOT_POLL, SNAP_CANNOT_GRAPHICS, holder);
    if (!exit_after || answer == SNAP_GOES_ON) return 0;
    for (size_t i = 0; i < stopped_cnt; i++) {
        (void)kill(stopped[i], SIGTERM);
        (void)kill(stopped[i], SIGCONT);
    }
    return 1;
}

static uint64_t ask_for_copy(struct cranos_snap_cookie *cookie, uint64_t flags) {
    memset(cookie, 0, 4096);
    memcpy(cookie->magic, "CRNSCKY1", 8);
    cookie->version = SNAPSHOT_COOKIE_VERSION;
    return vmcall2(HC_SNAPSHOT_READY, (uint64_t)(uintptr_t)cookie, flags);
}

static void apply_wake_cookie(const struct cranos_snap_cookie *cookie) {
    const char *home_env = getenv("CRANOS_HOME");
    apply_clone_cookie(cookie, home_env && strcmp(home_env, "1") == 0, 0);
}

/* The bridge has the last picture in its own memory. It goes on before the X server and the programs, shows this
 * picture and then asks the X server for a new one. */
static void wake_x11_bridge(void) {
    pid_t pid = read_pid_file("/tmp/cranos-x11.pid");
    if (!pid_alive(pid)) return;
    (void)kill(pid, SIGHUP);
    (void)kill(pid, SIGCONT);
}

/* CranOS keeps the card with all its pictures and gives it back at the wake. The memory of the guest and the
 * card fit together only when nothing is on its way between them, so all processes stop first. */
static void save_with_card(struct cranos_snap_cookie *cookie, pid_t wl_pid, uint64_t holder,
                           const pid_t *stopped, size_t stopped_cnt) {
    int has_display = pid_alive(wl_pid);
    signal_all(&wl_pid, (size_t)has_display, SIGSTOP);
    int64_t end = mono_ms() + STOP_WAIT_MS;
    wait_stopped(stopped, stopped_cnt, end);
    wait_stopped(&wl_pid, (size_t)has_display, end);
    int sent = send_all_writes();
    end = mono_ms() + CARD_WAIT_MS;
    uint64_t ret = SNAP_CARD_BUSY;
    while (sent && (ret = ask_for_copy(cookie, SNAP_FLAG_LIVE_SESSION | SNAP_FLAG_EXIT_AFTER_CAPTURE |
                                                   SNAP_FLAG_CARD)) == SNAP_CARD_BUSY &&
           mono_ms() < end) {
        usleep(2000);
    }
    int64_t t_wake = mono_ms();
    signal_all(&wl_pid, (size_t)has_display, SIGCONT);
    if (ret == SNAP_CARD_BUSY) {
        log_serial_line(sent ? "[snap-abort] card_busy=1 the card has work that does not end\n" : FILES_LEFT);
        if (cannot_save(1, holder, stopped, stopped_cnt)) return;
    } else {
        /* The display server and the X11 bridge show their last picture at once. */
        signal_all(&wl_pid, (size_t)has_display, SIGHUP);
        wake_x11_bridge();
        if (ret == 1ULL) apply_wake_cookie(cookie);
    }
    signal_all(stopped, stopped_cnt, SIGCONT);
    if (ret != 1ULL) return;
    char trace[96];
    snprintf(trace, sizeof(trace), "[snap-wake] ret=1 card=kept total_ms=%lld\n",
             (long long)(mono_ms() - t_wake));
    log_serial_line(trace);
    dispatch_restored_open_target(cookie);
}

static void run_live_snapshot_cycle(
    pid_t child_root,
    struct cranos_snap_cookie *cookie,
    int exit_after)
{
    pid_t self_pid = getpid();
    pid_t wl_pid = read_pid_file("/tmp/cranos-wl.pid");

    pid_t stopped[MAX_SESSION_PIDS];
    size_t stopped_cnt = 0;

    /* 1. Freeze all session processes first (two passes so nothing forks mid-freeze) before
     *    inspecting GPU descriptors/mappings or tearing down Venus/virtio_gpu. */
    for (int pass = 0; pass < 2; pass++) {
        size_t prev_stopped = stopped_cnt;
        collect_session_pids(self_pid, child_root, wl_pid, stopped, &stopped_cnt);
        for (size_t i = prev_stopped; i < stopped_cnt; i++) {
            (void)kill(stopped[i], SIGSTOP);
        }
        if (pass == 0) usleep(1000);
    }

    /* 2. Any session process holding a DRM/dmabuf descriptor or mapping cannot detach the
     *    graphics card by itself. Ask CranOS to keep the card for the whole session intact. */
    char busy_detail[256];
    uint64_t holder = 0;
    pid_t skip_display[2] = {self_pid, wl_pid};
    if (exit_after &&
        find_gpu_device_holder_in("/proc", skip_display, 2, busy_detail, sizeof(busy_detail), &holder) &&
        vmcall2(HC_SNAPSHOT_POLL, SNAP_ASKS_FOR_CARD, holder) == SNAP_KEEPS_CARD) {
        save_with_card(cookie, wl_pid, holder, stopped, stopped_cnt);
        return;
    }

    /* 3. Signal wl_headless to drop its Vulkan/Venus instance and dmabuf VkImages cleanly. */
    if (pid_alive(wl_pid)) {
        (void)unlink("/tmp/cranos-venus-detached");
        (void)kill(wl_pid, SIGUSR1);
        wait_path_state("/tmp/cranos-venus-detached", 1, 600);
    }

    /* 4. Verify zero processes still hold /dev/dri or dmabuf descriptors/mappings before unbinding
     *    virtio_gpu. Linux removes /dev/dri/renderD128 immediately on unbind, but keeps DRM minor 0
     *    pinned until the last drm_file/dmabuf reference closes — which would force minor 1 on wake
     *    and break Venus GPU acceleration. Abort live snapshot capture whenever any reference remains. */
    char vgpu_dev[64];
    vgpu_dev[0] = '\0';
    int drm_unbound_clean = 1;
    holder = 0;
    if (find_virtio_gpu_dev(vgpu_dev, sizeof(vgpu_dev)) == 0) {
        int fd_busy = 0;
        for (int tries = 0; tries < 20; tries++) {
            fd_busy = find_gpu_device_holder_in("/proc", &self_pid, 1, busy_detail, sizeof(busy_detail), &holder);
            if (!fd_busy) break;
            usleep(5000);
        }
        if (fd_busy) {
            drm_unbound_clean = 0;
            char msg[320];
            snprintf(msg, sizeof(msg),
                     "[snap-abort] drm_fd_busy=1 (%s) skipping poisoned live snapshot\n",
                     busy_detail);
            log_serial_line(msg);
        } else {
            (void)write_sysfs_str("/sys/bus/virtio/drivers/virtio_gpu/unbind", vgpu_dev);
            wait_dri_render_state(0, 450);
            if (any_dri_render_node_exists()) {
                drm_unbound_clean = 0;
                log_serial_line("[snap-abort] drm_minor_busy=1 skipping poisoned live snapshot\n");
            }
        }
    }

    /* 5. All files must be on their disk before the copy. The person can delete a copy, and a home in an image
     *    must fit the memory. A disk that does not take the files gives no copy. */
    if (drm_unbound_clean && !send_all_writes()) {
        drm_unbound_clean = 0;
        log_serial_line(FILES_LEFT);
    }

    if (!drm_unbound_clean) {
        if (cannot_save(exit_after, holder, stopped, stopped_cnt)) return;
        if (vgpu_dev[0] != '\0') {
            (void)write_sysfs_str("/sys/bus/virtio/drivers/virtio_gpu/bind", vgpu_dev);
            wait_dri_render_state(1, 600);
            chmod_all_dri_nodes();
        }
        if (pid_alive(wl_pid)) {
            (void)kill(wl_pid, SIGUSR2);
        }
        for (size_t i = 0; i < stopped_cnt; i++) {
            (void)kill(stopped[i], SIGCONT);
        }
        return;
    }

    /* 6. Refresh cookie header and trigger atomic multi-vCPU capture in the AMD SVM host. */
    uint64_t flags = SNAP_FLAG_LIVE_SESSION | (exit_after ? SNAP_FLAG_EXIT_AFTER_CAPTURE : 0ULL);
    uint64_t ret = ask_for_copy(cookie, flags);

    /* 7. Wake path: ret == 0 (in-place checkpoint continue) or ret == 1 (restored clone!). */
    int64_t t_wake0 = mono_ms();
    /* Immediately present wl_headless's cached 1280x720 canvas (<1 ms, zero Vulkan/DRM)
     * BEFORE virtio_gpu/bind so the user sees the restored app within ~15-25 ms. */
    if (pid_alive(wl_pid)) {
        (void)kill(wl_pid, SIGHUP);
    }
    wake_x11_bridge();
    if (ret == 1ULL) apply_wake_cookie(cookie);

    /* 8. Rebind virtio_gpu against the fresh host Venus grant and restore node permissions. */
    int bind_rc = 0;
    int minor0_ok = 1;
    int64_t t_bind0 = mono_ms();
    if (vgpu_dev[0] != '\0') {
        bind_rc = write_sysfs_str("/sys/bus/virtio/drivers/virtio_gpu/bind", vgpu_dev);
        wait_dri_render_state(1, 600);
        chmod_all_dri_nodes();
        minor0_ok = (access("/dev/dri/renderD128", F_OK) == 0);
        if (ret == 1ULL && !minor0_ok) {
            log_serial_line("[snap-wake] minor_leak=1 aborting restore to prevent SwiftShader fallback\n");
            for (size_t i = 0; i < stopped_cnt; i++) {
                (void)kill(stopped[i], SIGKILL);
            }
            if (pid_alive(wl_pid)) {
                (void)kill(wl_pid, SIGKILL);
            }
            _exit(88);
        }
    }
    int64_t bind_ms = mono_ms() - t_bind0;

    /* 9. Signal wl_headless to re-stat /dev/dri/renderD* and re-init Venus. */
    int64_t t_wl0 = mono_ms();
    int wl_reattached = 1;
    if (pid_alive(wl_pid)) {
        (void)unlink("/tmp/cranos-venus-reattached");
        (void)kill(wl_pid, SIGUSR2);
        wait_path_state("/tmp/cranos-venus-reattached", 1, 1200);
        wl_reattached = (access("/tmp/cranos-venus-reattached", F_OK) == 0);
    }
    int64_t wl_ms = mono_ms() - t_wl0;

    /* 10. Resume all stopped session processes. */
    for (size_t i = 0; i < stopped_cnt; i++) {
        (void)kill(stopped[i], SIGCONT);
    }

    /* 11. Forward any fresh open_file / open_url requested on this restore generation. */
    if (ret == 1ULL) {
        char trace[224];
        snprintf(trace, sizeof(trace),
                 "[snap-wake] ret=%llu vgpu=%s bind_rc=%d minor0=%d minor_leak=%d bind_ms=%lld wl_ms=%lld wl_ok=%d total_ms=%lld\n",
                 (unsigned long long)ret,
                 vgpu_dev[0] ? vgpu_dev : "none",
                 bind_rc,
                 minor0_ok,
                 minor0_ok ? 0 : 1,
                 (long long)bind_ms,
                 (long long)wl_ms,
                 wl_reattached,
                 (long long)(mono_ms() - t_wake0));
        log_serial_line(trace);
        dispatch_restored_open_target(cookie);
    }
}

static int run_live_session(int argc, char **argv, int cmd_idx) {
    if (cmd_idx >= argc) {
        fprintf(stderr, "cranos_snap_wait --live-session: missing command\n");
        return 64;
    }

    struct cranos_snap_cookie *cookie = NULL;
    if (posix_memalign((void **)&cookie, 4096, 4096) != 0 || !cookie) {
        execvp(argv[cmd_idx], &argv[cmd_idx]);
        perror("cranos_snap_wait fallback execvp");
        return 127;
    }
    memset(cookie, 0, 4096);
    memcpy(cookie->magic, "CRNSCKY1", 8);
    cookie->version = SNAPSHOT_COOKIE_VERSION;
    (void)madvise(cookie, 4096, MADV_NOHUGEPAGE);
    (void)mlock(cookie, 4096);

    pid_t child = fork();
    if (child < 0) {
        perror("cranos_snap_wait fork");
        execvp(argv[cmd_idx], &argv[cmd_idx]);
        return 127;
    }
    if (child == 0) {
        (void)setpgid(0, 0);
        execvp(argv[cmd_idx], &argv[cmd_idx]);
        perror("cranos_snap_wait execvp");
        _exit(127);
    }

    (void)setpgid(child, child);
    /* Close any optional /dev/dri/card0 fd inherited from launch.sh so parent never pins DRM. */
    (void)close(197);

    for (;;) {
        /* The session and the helper of an open target end here. One call takes both. With a call for each,
         * the session can end between the calls, and nobody sees its end. */
        int status = 0;
        pid_t w;
        while ((w = waitpid(-1, &status, WNOHANG)) > 0) {
            if (w == child) return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
        }

        uint64_t cmd = vmcall2(HC_SNAPSHOT_POLL, 0, 0);
        if (cmd == 1ULL || cmd == 2ULL) {
            run_live_snapshot_cycle(child, cookie, cmd == 2ULL);
        }
        usleep(LIVE_POLL_US);
    }
}

static void export_base_launch_flags(const struct cranos_snap_cookie *c) {
    unsetenv("CRANOS_WEB");
    unsetenv("CRANOS_AUDIO");
    unsetenv("CRANOS_VFS_RO");
    unsetenv("CRANOS_GRANTS");
    unsetenv("CRANOS_VENUS");
    unsetenv("CRANOS_WAYLAND");
    unsetenv("CRANOS_WL_DIRECT");
    unsetenv("CRANOS_KEEP_ALIVE");
    unsetenv("CRANOS_LIVE_SNAP");
    unsetenv("CRANOS_MOUNTS");
    unsetenv("CRANOS_SHARE_GROUP");

    if (strcmp(c->launch_home, "dir") == 0) {
        setenv("CRANOS_DIR_HOME", "1", 1);
        unsetenv("CRANOS_HOME");
    } else if (strcmp(c->launch_home, "vol") == 0) {
        setenv("CRANOS_HOME", "1", 1);
        unsetenv("CRANOS_DIR_HOME");
    } else {
        unsetenv("CRANOS_HOME");
        unsetenv("CRANOS_DIR_HOME");
    }
    char flags_copy[SNAPSHOT_COOKIE_SHORT_LEN];
    snprintf(flags_copy, sizeof(flags_copy), "%s", c->launch_flags);
    char *save = NULL;
    for (char *tok = strtok_r(flags_copy, ",", &save); tok != NULL; tok = strtok_r(NULL, ",", &save)) {
        if (strcmp(tok, "web") == 0) setenv("CRANOS_WEB", "1", 1);
        else if (strcmp(tok, "audio") == 0) setenv("CRANOS_AUDIO", "1", 1);
        else if (strcmp(tok, "vfs_ro") == 0) setenv("CRANOS_VFS_RO", "1", 1);
        else if (strcmp(tok, "no_grants") == 0) setenv("CRANOS_GRANTS", "0", 1);
        else if (strcmp(tok, "venus") == 0) {
            setenv("CRANOS_VENUS", "1", 1);
            setenv("CRANOS_WAYLAND", "1", 1);
            setenv("CRANOS_WL_DIRECT", "1", 1);
        } else if (strcmp(tok, "keep_alive") == 0) setenv("CRANOS_KEEP_ALIVE", "1", 1);
        else if (strcmp(tok, "live_snap") == 0) setenv("CRANOS_LIVE_SNAP", "1", 1);
    }
    if (c->version >= 2U) {
        if (c->launch_mounts[0] != '\0') {
            setenv("CRANOS_MOUNTS", c->launch_mounts, 1);
        }
        if (c->launch_share_group[0] != '\0') {
            setenv("CRANOS_SHARE_GROUP", c->launch_share_group, 1);
        }
    }
}

static int has_cranos_volume(void) {
    DIR *dir = opendir("/sys/class/block");
    if (!dir) return 0;
    struct dirent *de;
    int found = 0;
    while ((de = readdir(dir)) != NULL) {
        if (strncmp(de->d_name, "vd", 2) != 0)
            continue;
        char path[160];
        snprintf(path, sizeof(path), "/sys/class/block/%.32s/serial", de->d_name);
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        char buf[64];
        ssize_t n = read(fd, buf, sizeof(buf) - 1);
        close(fd);
        if (n > 0) {
            while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == '\0')) {
                n--;
            }
            buf[n] = '\0';
            if (strcmp(buf, "cranos-volume") == 0) {
                found = 1;
                break;
            }
        }
    }
    closedir(dir);
    return found;
}

static void wait_cranos_volume(int timeout_ms) {
    int waited_us = 0;
    while (waited_us < timeout_ms * 1000) {
        if (has_cranos_volume())
            return;
        usleep(500);
        waited_us += 500;
    }
}

/* Re-probes every unbound `virtio-mmio.*` platform slot on base-snapshot restore wake so
 * newly attached host devices (`virtio_gpu` Venus at 0xD000_3000 and persistent `cranos-volume`
 * `virtio_blk` at 0xD000_4000) bind cleanly without touching RTX 2070 during template capture. */
static int bind_unbound_virtio_mmio_devices(void) {
    DIR *dir = opendir("/sys/bus/platform/devices");
    if (!dir) return 0;
    int bound = 0;
    struct dirent *de;
    while ((de = readdir(dir)) != NULL) {
        if (strncmp(de->d_name, "virtio-mmio.", 12) != 0)
            continue;
        char drv_path[160];
        snprintf(drv_path, sizeof(drv_path),
                 "/sys/bus/platform/devices/%.63s/driver", de->d_name);
        if (access(drv_path, F_OK) == 0)
            continue;
        if (write_sysfs_str("/sys/bus/platform/drivers/virtio-mmio/bind", de->d_name) == 0) {
            bound++;
        }
    }
    closedir(dir);
    return bound;
}

static int bind_virtio_mmio_by_addr(const char *addr_hex) {
    FILE *f = fopen("/proc/iomem", "r");
    if (!f) return -1;
    size_t alen = strlen(addr_hex);
    char line[256];
    int found = 0;
    int bound = 0;
    while (fgets(line, sizeof(line), f) != NULL) {
        const char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (strncasecmp(p, addr_hex, alen) != 0 || p[alen] != '-')
            continue;
        const char *colon = strchr(p + alen, ':');
        if (!colon) continue;
        colon++;
        while (*colon == ' ' || *colon == '\t') colon++;
        char dev[64];
        size_t dlen = 0;
        while (colon[dlen] && colon[dlen] != '\n' && colon[dlen] != '\r' &&
               colon[dlen] != ' ' && colon[dlen] != '\t' && dlen + 1 < sizeof(dev)) {
            dev[dlen] = colon[dlen];
            dlen++;
        }
        dev[dlen] = '\0';
        if (strncmp(dev, "virtio-mmio.", 12) != 0)
            continue;
        found = 1;
        char drv_path[160];
        snprintf(drv_path, sizeof(drv_path),
                 "/sys/bus/platform/devices/%.63s/driver", dev);
        if (access(drv_path, F_OK) == 0)
            continue;
        if (write_sysfs_str("/sys/bus/platform/drivers/virtio-mmio/bind", dev) == 0) {
            bound++;
        }
    }
    fclose(f);
    return found ? bound : -1;
}

static void prewarm_file_sync(const char *path, uint8_t *buf, size_t buf_sz, size_t *budget) {
    if (*budget == 0) return;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
        (size_t)st.st_size <= *budget) {
        size_t rem = (size_t)st.st_size;
        while (rem > 0) {
            size_t chunk = rem < buf_sz ? rem : buf_sz;
            ssize_t n = read(fd, buf, chunk);
            if (n <= 0) break;
            rem -= (size_t)n;
        }
        *budget -= (size_t)st.st_size;
    }
    close(fd);
}

static void prewarm_base_runtime(void) {
    static const char *const paths[] = {
        "/mnt/cranos_init",
        "/mnt/launch.sh",
        "/mnt/session.sh",
        "/mnt/vfs_ro",
        "/mnt/cranos_zygote",
        "/mnt/x11",
        "/mnt/wl_headless",
        "/mnt/venus-output",
        "/mnt/net",
        "/usr/share/vulkan/icd.d/virtio_icd.json",
        "/usr/lib/libwayland-server.so.0",
        "/usr/lib/libxkbcommon.so.0",
        "/usr/lib/libvulkan.so.1",
        "/usr/lib/libvulkan_virtio.so",
        "/usr/lib/libdrm.so.2",
        "/usr/lib/libgbm.so.1",
        "/usr/bin/Xvfb",
        "/usr/bin/xkbcomp",
        "/mnt/etc/xkb-cache/default.spec",
        "/mnt/etc/xkb-cache/default.xkm",
        "/mnt/etc/xkb-cache/default.meta",
        "/usr/bin/bash",
        "/usr/bin/mount",
        "/usr/bin/setpriv",
        "/usr/bin/chown",
        "/usr/bin/chmod",
        "/usr/bin/mkdir",
        "/usr/bin/ln",
        "/usr/bin/rm",
        "/usr/lib/libX11.so.6",
        "/usr/lib/libXtst.so.6",
        "/usr/lib/libXdamage.so.1",
        "/usr/lib/libXrandr.so.2",
        "/usr/lib/libxcb.so.1",
    };
    const size_t buf_sz = 65536U;
    uint8_t *buf = malloc(buf_sz);
    if (!buf) return;
    size_t budget = 16U * 1024U * 1024U;
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        prewarm_file_sync(paths[i], buf, buf_sz, &budget);
    }
    free(buf);
}

static int run_wait_socket(int argc, char **argv, int idx) {
    if (idx + 1 >= argc) return 64;
    char *end = NULL;
    long pid_val = strtol(argv[idx], &end, 10);
    if (!end || *end != '\0' || pid_val <= 1 || pid_val > 4194304L) return 1;
    pid_t pid = (pid_t)pid_val;
    const char *path = argv[idx + 1];
    long timeout_ms = 2500;
    if (idx + 2 < argc) {
        char *tend = NULL;
        long t = strtol(argv[idx + 2], &tend, 10);
        if (!tend || *tend != '\0' || t <= 0 || t > 60000) {
            return 64;
        }
        timeout_ms = t;
    }
    int64_t deadline = mono_ms() + timeout_ms;
    for (;;) {
        if (kill(pid, 0) != 0) return 1;
        char pstate = '\0';
        if (parse_proc_stat(pid, &pstate, NULL, NULL) == 0 && (pstate == 'Z' || pstate == 'X')) {
            return 1;
        }
        struct stat st;
        if (stat(path, &st) == 0 && S_ISSOCK(st.st_mode)) return 0;
        if (mono_ms() >= deadline) return 1;
        struct timespec ts = {0, 1000000}; /* 1 ms */
        nanosleep(&ts, NULL);
    }
}

static void run_x_server(int ready) {
    char *const environment[] = {"PATH=/bin", NULL};
    char *const command[] = {"/bin/Xvfb", ":0", "-screen", "0", "3840x2160x24", "-nolisten", "tcp", "-noreset",
                             "+extension", "GLX", "-displayfd", "3", NULL};
    if (chroot(X_SERVER_ROOT) || chdir("/")) return;
    int log = open("/tmp/log", O_WRONLY | O_CREAT | O_TRUNC, 0644), none = open("/dev/null", O_RDONLY);
    if (log < 0 || none < 0 || dup2(none, 0) < 0 || dup2(log, 1) < 0 || dup2(log, 2) < 0 || dup2(ready, 3) < 0 ||
        fcntl(3, F_SETFD, 0) || syscall(SYS_close_range, 4U, ~0U, 0U) < 0) return;
    /* The user of the programs. */
    if (setsid() < 0 || setgroups(0, NULL) || setgid(1000) || setuid(1000)) return;
    execve(command[0], command, environment);
}

/* Starts the X server of the common Linux (x_server.h). Returns its process when it takes connections, or -1.
 * A Linux without it still starts each program. */
static pid_t start_x_server(void) {
    int ready[2];
    if (access(X_SERVER_ROOT "/bin/Xvfb", X_OK)) return -1;
    if (link("/tools/cranos_tools", X_SERVER_ROOT "/bin/sh") ||
        link("/tools/cranos_tools", X_SERVER_ROOT "/bin/xkbcomp") ||
        mkdir(X_SERVER_ROOT "/tmp", 0700) || chmod(X_SERVER_ROOT "/tmp", 01777) ||
        mkdir(X_SERVER_SOCKETS, 0700) || chmod(X_SERVER_SOCKETS, 01777) ||
        ((mkdir(X_SERVER_ROOT "/dev", 0755) || mknod(X_SERVER_ROOT "/dev/null", S_IFCHR | 0666, makedev(1, 3))) &&
         errno != EEXIST) || pipe2(ready, O_CLOEXEC)) {
        perror("cranos_snap_wait: folder of the X server");
        return -1;
    }
    pid_t server = fork();
    if (server == 0) {
        run_x_server(ready[1]);
        _exit(127);
    }
    close(ready[1]);
    /* The server writes the number of its display and then the end of the line. */
    char sign = 0;
    struct pollfd wait = {.fd = ready[0], .events = POLLIN};
    while (server > 0 && sign != '\n' && poll(&wait, 1, 10000) == 1 && read(ready[0], &sign, 1) == 1) {}
    close(ready[0]);
    if (sign == '\n') return server;
    fputs("cranos_snap_wait: the X server did not start\n", stderr);
    if (server > 0) {
        (void)kill(server, SIGKILL);
        (void)waitpid(server, NULL, 0);
    }
    return -1;
}

/* The host boots this PID 1 from the initramfs with both block devices absent.
 * The kernel has registered its platform slots. No application file has been read.
 * Each clone gets its own devices before the normal /init probes the root disk. */
static int run_linux_base(void) {
    static struct cranos_snap_cookie cookie __attribute__((aligned(4096)));
    /* A fork takes the right to write from the pages of this process. The host needs it at the page of the cookie, so
     * the first write comes later. */
    pid_t x_server = start_x_server();
    memcpy(cookie.magic, "CRNSCKY1", 8);
    cookie.version = SNAPSHOT_COOKIE_VERSION;
    if (mlock(&cookie, sizeof cookie) != 0) return 1;
    if (vmcall2(HC_SNAPSHOT_READY, (uintptr_t)&cookie,
                SNAP_FLAG_BASE_TEMPLATE | SNAP_FLAG_EXIT_AFTER_CAPTURE) != 1 ||
        !cookie.restore_gen) return 1;

    (void)mkdir("/dev", 0755);
    (void)mkdir("/sys", 0755);
    if (mount("devtmpfs", "/dev", "devtmpfs", 0, NULL) != 0 ||
        mount("sysfs", "/sys", "sysfs", 0, NULL) != 0) return 1;
    /* The booted topology stays fixed. Only this clone inherits this CPU mask. */
    cpu_set_t mask, actual;
    CPU_ZERO(&mask);
    for (unsigned int cpu = 0; cpu < 32; ++cpu)
        if (cookie.flags & (1U << cpu)) CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof mask, &mask) != 0 ||
        sched_getaffinity(0, sizeof actual, &actual) != 0 ||
        !CPU_EQUAL(&mask, &actual)) return 1;
    /* The server has one thread. */
    if (x_server > 0) (void)sched_setaffinity(x_server, sizeof mask, &mask);
    apply_clone_clock(&cookie);
    /* A cloned random generator must absorb host entropy before any app starts. */
    if (renew_random(cookie.rng64) != 0) return 1;
    explicit_bzero(cookie.rng64, sizeof cookie.rng64);
    /* A kernel with virtio-mmio built in saw empty slots. A modular kernel
     * will probe them when /init loads the driver. */
    (void)bind_unbound_virtio_mmio_devices();
    if (umount("/sys") != 0 || umount("/dev") != 0) return 1;
    execl("/init", "/init", (char *)NULL);
    return 1;
}

static int run_base_template(void) {
    struct cranos_snap_cookie *cookie = NULL;
    if (posix_memalign((void **)&cookie, 4096, 4096) != 0 || !cookie) {
        return 1;
    }
    memset(cookie, 0, 4096);
    memcpy(cookie->magic, "CRNSCKY1", 8);
    cookie->version = SNAPSHOT_COOKIE_VERSION;
    (void)madvise(cookie, 4096, MADV_NOHUGEPAGE);
    (void)mlock(cookie, 4096);

    /* Unbind virtio_gpu if already bound before capture so the immutable base snapshot has zero
     * open DRM fds and every restored clone binds a pristine Venus GPU (/dev/dri/card0+renderD128). */
    char vgpu_dev[64];
    vgpu_dev[0] = '\0';
    if (find_virtio_gpu_dev(vgpu_dev, sizeof(vgpu_dev)) == 0) {
        (void)write_sysfs_str("/sys/bus/virtio/drivers/virtio_gpu/unbind", vgpu_dev);
        wait_dri_render_state(0, 300);
    }
    prewarm_base_runtime();
    sync();

    uint64_t flags = SNAP_FLAG_BASE_TEMPLATE | SNAP_FLAG_EXIT_AFTER_CAPTURE;
    uint64_t ret = vmcall2(HC_SNAPSHOT_READY, (uint64_t)(uintptr_t)cookie, flags);
    if (ret != 1ULL) {
        return 0;
    }

    int64_t t_wake0 = mono_ms();
    unsetenv("CRANOS_OPEN_URL");
    unsetenv("CRANOS_OPEN_FILE");
    apply_clone_cookie(cookie, 0, 1);
    export_base_launch_flags(cookie);

    /* Probe and bind only the VirtIO-MMIO devices actually attached for this clone
     * (`0xD000_3000` Venus `virtio_gpu`, `0xD000_4000` persistent `cranos-volume`). */
    int bind_rc = 0;
    int mmio_bound = 0;
    int64_t t_bind0 = mono_ms();
    const char *want_venus_env = getenv("CRANOS_VENUS");
    int want_venus = (want_venus_env && strcmp(want_venus_env, "1") == 0);
    int want_vol = (strcmp(cookie->launch_home, "vol") == 0);
    int iomem_missing = 0;
    if (want_venus) {
        if (vgpu_dev[0] != '\0') {
            bind_rc = write_sysfs_str("/sys/bus/virtio/drivers/virtio_gpu/bind", vgpu_dev);
        } else {
            int r = bind_virtio_mmio_by_addr("d0003000");
            if (r < 0) iomem_missing = 1;
            else mmio_bound += r;
        }
    }
    if (want_vol && !has_cranos_volume()) {
        int r = bind_virtio_mmio_by_addr("d0004000");
        if (r < 0) iomem_missing = 1;
        else mmio_bound += r;
    }
    if (iomem_missing) {
        mmio_bound += bind_unbound_virtio_mmio_devices();
    }
    int dri_ok = 1;
    if (want_venus) {
        wait_dri_render_state(1, 800);
        chmod_all_dri_nodes();
        dri_ok = any_dri_render_node_exists();
    }
    int vol_ok = 1;
    if (want_vol) {
        wait_cranos_volume(800);
        vol_ok = has_cranos_volume();
    }
    int64_t bind_ms = mono_ms() - t_bind0;

    char prog[SNAPSHOT_COOKIE_SHORT_LEN];
    snprintf(prog, sizeof(prog), "%s", cookie->launch_program);
    if (!prog[0]) {
        fprintf(stderr, "cranos_snap_wait --base-template: missing launch_program in cookie\n");
        return 64;
    }
    char trace[1024];
    snprintf(trace, sizeof(trace),
             "[base-wake] ver=%u prog=%s home=%s flags=%s mounts=%s group=%s vgpu=%s bind_rc=%d mmio_bound=%d dri_ok=%d vol_ok=%d bind_ms=%lld wake_ms=%lld\n",
             (unsigned)cookie->version,
             prog, cookie->launch_home, cookie->launch_flags,
             (cookie->version >= 2U && cookie->launch_mounts[0]) ? cookie->launch_mounts : "-",
             (cookie->version >= 2U && cookie->launch_share_group[0]) ? cookie->launch_share_group : "-",
             vgpu_dev[0] ? vgpu_dev : "mmio", bind_rc, mmio_bound, dri_ok, vol_ok,
             (long long)bind_ms, (long long)(mono_ms() - t_wake0));
    log_serial_line(trace);

    setenv("CRANOS_SKIP_BASE_INIT", "1", 1);
    setenv("CRANOS_XRGB", "1", 1);
    if (access("/mnt/cranos_init", X_OK) == 0 && access("/mnt/etc/cran-init-v1", F_OK) == 0) {
        execl("/mnt/cranos_init", "/mnt/cranos_init", prog, (char *)NULL);
        perror("cranos_snap_wait base exec /mnt/cranos_init");
    }
    execl("/usr/bin/bash", "/usr/bin/bash", "/mnt/launch.sh", prog, (char *)NULL);
    perror("cranos_snap_wait base exec /mnt/launch.sh");
    return 127;
}

static void zone_now(char *zone, size_t size) {
    time_t now = time(NULL);
    struct tm *local = localtime(&now);
    zone[0] = 0;
    if (local)
        (void)strftime(zone, size, "%Z%z", local);
}

/* A program of the test start that already runs at the save. Its answer comes after the wake. */
struct kept_program {
    int ask, answer;
};

static struct kept_program keep_program(const char *tz) {
    struct kept_program kept = {-1, -1};
    int ask[2], answer[2];
    if (pipe(ask) != 0 || pipe(answer) != 0)
        return kept;
    if (fork() == 0) {
        char zone[64], go;
        uint64_t random = 0;
        if (tz)
            setenv("TZ", tz, 1);
        zone_now(zone, sizeof(zone));
        if (read(ask[0], &go, 1) != 1)
            _exit(1);
        zone_now(zone, 24);
        (void)!getrandom(&random, sizeof(random), 0);
        snprintf(zone + strlen(zone), 32, " random=%016llx", (unsigned long long)random);
        _exit(write(answer[1], zone, sizeof(zone)) != sizeof(zone));
    }
    kept.ask = ask[1];
    kept.answer = answer[0];
    return kept;
}

static void ask_program(struct kept_program kept, char *zone, size_t size) {
    zone[0] = 0;
    if (write(kept.ask, "", 1) == 1 && read(kept.answer, zone, size) <= 0)
        zone[0] = 0;
}

int main(int argc, char **argv) {
    if (getpid() == 1 && argc == 2 && !strcmp(argv[1], "--linux-base"))
        return run_linux_base();
    int exit_after_capture = 0;
    int test_init = 0;
    int live_session = 0;
    int base_template = 0;
    int wait_socket = 0;
    int cmd_idx = 1;
    if (getpid() == 1 && argc <= 1) {
        test_init = 1;
        exit_after_capture = 1;
    }
    while (cmd_idx < argc) {
        if (strcmp(argv[cmd_idx], "--exit-after-capture") == 0) {
            exit_after_capture = 1;
            cmd_idx++;
        } else if (strcmp(argv[cmd_idx], "--test-init") == 0) {
            test_init = 1;
            exit_after_capture = 1;
            cmd_idx++;
        } else if (strcmp(argv[cmd_idx], "--live-session") == 0) {
            live_session = 1;
            cmd_idx++;
        } else if (strcmp(argv[cmd_idx], "--base-template") == 0) {
            base_template = 1;
            cmd_idx++;
        } else if (strcmp(argv[cmd_idx], "--wait-socket") == 0) {
            wait_socket = 1;
            cmd_idx++;
            break;
        } else if (strcmp(argv[cmd_idx], "--") == 0) {
            cmd_idx++;
            break;
        } else {
            break;
        }
    }

    if (wait_socket) {
        return run_wait_socket(argc, argv, cmd_idx);
    }
    if (base_template) {
        return run_base_template();
    }
    if (live_session) {
        return run_live_session(argc, argv, cmd_idx);
    }

    if (!test_init) {
        prewarm_configured_paths();
    }

    struct kept_program without_tz = {-1, -1}, with_tz = {-1, -1};
    if (test_init) {
        /* A container has its devices before the save. This guest starts without any. */
        (void)mkdir("/dev", 0755);
        (void)mount("devtmpfs", "/dev", "devtmpfs", 0, NULL);
        /* A fork makes the pages of the parent read-only, so it comes before the cookie. */
        without_tz = keep_program(NULL);
        with_tz = keep_program("OLD+3");
    }

    /* Page-aligned writable cookie page so SVM packet_page() translates cleanly. */
    struct cranos_snap_cookie *cookie = NULL;
    if (posix_memalign((void **)&cookie, 4096, 4096) != 0 || !cookie) {
        if (test_init) {
            vmcall2(HC_SHUTDOWN, 1, 0);
        }
        return 1;
    }
    memset(cookie, 0, 4096);
    memcpy(cookie->magic, "CRNSCKY1", 8);
    cookie->version = SNAPSHOT_COOKIE_VERSION;

    /* Scratch page pre-populated before capture to prove per-clone CoW memory isolation. */
    uint64_t *scratch = NULL;
    if (test_init) {
        /* The zone of an older start. A wake must replace it. */
        setenv("TZ", "OLD+3", 1);
        if (posix_memalign((void **)&scratch, 4096, 4096) == 0 && scratch) {
            scratch[0] = 0x55AA55AA12345678ULL;
        }
    }

    uint64_t flags = exit_after_capture ? SNAP_FLAG_EXIT_AFTER_CAPTURE : 0ULL;
    uint64_t ret = vmcall2(HC_SNAPSHOT_READY, (uint64_t)(uintptr_t)cookie, flags);

    if (ret == 1ULL) {
        apply_clone_cookie(cookie, 0, 0);
        if (test_init) {
            uint64_t before = scratch ? scratch[0] : 0ULL;
            if (scratch) {
                scratch[0] = 0xCAFE000000000000ULL | cookie->restore_gen;
            }
            struct timespec now_rt = {0, 0};
            (void)clock_gettime(CLOCK_REALTIME, &now_rt);
            char zone[32], kept[64], kept_tz[64];
            uint64_t random[2] = {0, 0};
            (void)!getrandom(random, sizeof(random), 0);
            zone_now(zone, sizeof(zone));
            ask_program(without_tz, kept, sizeof(kept));
            ask_program(with_tz, kept_tz, sizeof(kept_tz));
            char msg[1152];
            snprintf(msg, sizeof(msg),
                     "SNAP_CLONE_OK gen=%llu epoch=%llu rt=%lld rng0=%016llx random=%016llx%016llx zone=%s kept=%s kept_tz=%s url=%s file=%s before=%016llx after=%016llx",
                     (unsigned long long)cookie->restore_gen,
                     (unsigned long long)cookie->epoch_secs,
                     (long long)now_rt.tv_sec,
                     (unsigned long long)cookie->rng64[0],
                     (unsigned long long)random[0],
                     (unsigned long long)random[1],
                     zone,
                     kept,
                     kept_tz,
                     cookie->open_url,
                     cookie->open_file,
                     (unsigned long long)before,
                     (unsigned long long)(scratch ? scratch[0] : 0ULL));
            emit_test_line(msg);
            vmcall2(HC_SHUTDOWN, 0, 0);
            return 0;
        }
    } else if (test_init) {
        printf("SNAP_CAPTURE_RETURN ret=%llu\n", (unsigned long long)ret);
        fflush(stdout);
        vmcall2(HC_SHUTDOWN, ret == 0ULL ? 0 : 2, 0);
        return ret == 0ULL ? 0 : 2;
    }

    if (cmd_idx < argc) {
        execvp(argv[cmd_idx], &argv[cmd_idx]);
        perror("cranos_snap_wait execvp");
        return 127;
    }
    return 0;
}
