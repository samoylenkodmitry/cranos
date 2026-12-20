/*
 * CranOS VM Snapshot Capture & Clone-Resume Helper (`/mnt/cranos_snap_wait`).
 *
 * Pre-warms application files into the Linux page cache (`posix_fadvise`), arms a
 * page-aligned `CRNSCKY1` cookie shared with the AMD SVM hypervisor, and executes
 * `VMMCALL(HC_SNAPSHOT_READY)`.
 *
 * - Capturing template VM sees `rax == 0` (or exits cleanly when `--exit-after-capture`
 *   sets `SNAP_FLAG_EXIT_AFTER_CAPTURE`).
 * - Restored CoW clones wake directly at the next instruction with `rax == 1`, apply
 *   fresh host UTC `CLOCK_REALTIME` + 256-bit entropy + unique `/etc/machine-id`, export
 *   `CRANOS_OPEN_URL` / `CRANOS_OPEN_FILE`, and `execv` the target app in <1 ms.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#define HC_SHUTDOWN                  0xC4A00003ULL
#define HC_SNAPSHOT_READY            0xC4A0001BULL
#define SNAP_FLAG_EXIT_AFTER_CAPTURE (1ULL << 0)

#define SNAPSHOT_COOKIE_VERSION 1U
#define SNAPSHOT_COOKIE_STR_LEN 384U

struct cranos_snap_cookie {
    char     magic[8];       /* "CRNSCKY1" */
    uint32_t version;        /* 1 */
    uint32_t flags;
    uint64_t restore_gen;
    uint64_t epoch_secs;
    uint64_t rng64[4];
    uint8_t  reserved[192];  /* offsets 64..256 */
    char     open_url[SNAPSHOT_COOKIE_STR_LEN];  /* offsets 256..640 */
    char     open_file[SNAPSHOT_COOKIE_STR_LEN]; /* offsets 640..1024 */
};

_Static_assert(sizeof(struct cranos_snap_cookie) == 1024, "cookie layout must match Rust");

static inline uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    uint64_t ret = nr;
    __asm__ volatile(
        "vmmcall"
        : "+a"(ret)
        : "b"(rbx), "c"(rcx)
        : "memory", "cc");
    return ret;
}

static void prewarm_path(const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        (void)posix_fadvise(fd, 0, st.st_size, POSIX_FADV_WILLNEED);
    }
    close(fd);
}

static void prewarm_default_chrome(void) {
    static const char *paths[] = {
        "/opt/google/chrome/chrome",
        "/opt/google/chrome/icudtl.dat",
        "/opt/google/chrome/v8_context_snapshot.bin",
        "/opt/google/chrome/resources.pak",
        "/opt/google/chrome/chrome_100_percent.pak",
    };
    for (size_t i = 0; i < sizeof(paths) / sizeof(paths[0]); i++) {
        prewarm_path(paths[i]);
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
            (void)write(kfd, buf, (size_t)n);
        }
        close(kfd);
    }
    printf("%s\n", line);
    fflush(stdout);
}

static void apply_clone_cookie(const struct cranos_snap_cookie *c) {
    if (c->epoch_secs > 1700000000ULL) {
        struct timespec ts;
        ts.tv_sec = (time_t)c->epoch_secs;
        ts.tv_nsec = 0;
        (void)clock_settime(CLOCK_REALTIME, &ts);
    }
    int rfd = open("/dev/urandom", O_WRONLY);
    if (rfd >= 0) {
        (void)write(rfd, c->rng64, sizeof(c->rng64));
        close(rfd);
    }
    (void)mkdir("/etc", 0755);
    int mfd = open("/etc/machine-id", O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (mfd >= 0) {
        char id[34];
        snprintf(id, sizeof(id), "%016llx%016llx\n",
                 (unsigned long long)c->rng64[0],
                 (unsigned long long)c->rng64[1]);
        (void)write(mfd, id, 33);
        close(mfd);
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

int main(int argc, char **argv) {
    int exit_after_capture = 0;
    int test_init = 0;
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
        } else if (strcmp(argv[cmd_idx], "--") == 0) {
            cmd_idx++;
            break;
        } else {
            break;
        }
    }

    if (!test_init) {
        prewarm_default_chrome();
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
        if (posix_memalign((void **)&scratch, 4096, 4096) == 0 && scratch) {
            scratch[0] = 0x55AA55AA12345678ULL;
        }
    }

    uint64_t flags = exit_after_capture ? SNAP_FLAG_EXIT_AFTER_CAPTURE : 0ULL;
    uint64_t ret = vmcall2(HC_SNAPSHOT_READY, (uint64_t)(uintptr_t)cookie, flags);

    if (ret == 1ULL) {
        apply_clone_cookie(cookie);
        if (test_init) {
            uint64_t before = scratch ? scratch[0] : 0ULL;
            if (scratch) {
                scratch[0] = 0xCAFE000000000000ULL | cookie->restore_gen;
            }
            struct timespec now_rt = {0, 0};
            (void)clock_gettime(CLOCK_REALTIME, &now_rt);
            char msg[960];
            snprintf(msg, sizeof(msg),
                     "SNAP_CLONE_OK gen=%llu epoch=%llu rt=%lld rng0=%016llx url=%s file=%s before=%016llx after=%016llx",
                     (unsigned long long)cookie->restore_gen,
                     (unsigned long long)cookie->epoch_secs,
                     (long long)now_rt.tv_sec,
                     (unsigned long long)cookie->rng64[0],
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
