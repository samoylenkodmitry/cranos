// Uses the files of a home all the time while its window changes. test_home_requests_boot.py closes
// the program, keeps its memory, stops the storage service, and powers off the guest abruptly
// while another processor waits in a file request.
//
// Two threads write a file with a new number, give it its name and read it again. The argument is the
// folder. A wrong text goes to the file "broken". An error of the system is no fault here, because the
// test takes the disk away. The thread then starts its round again. A third thread asks for the free
// space all the time. The kernel of the guest keeps no answer to that, so nearly always a request waits.
// With a second argument "abrupt", a pinned thread sends VFS2 OP_STATFS hypercalls directly on one
// vCPU while a sibling thread on another vCPU issues HC_SHUTDOWN right after the request enters
// direct_vfs::run(), alongside the concurrent FUSE file writers.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

enum { WIDTH = 1120, HEIGHT = 700, LINE = 16, SIZE = 32 << 10 };

#define HC_SHUTDOWN    0xC4A00003ULL
#define HC_VFS_RO      0xC4A00012ULL
#define VFS2_MAGIC     0x56465332U
#define VFS_OP_STATFS  14U
#define VFS_HDR_BYTES  32U
#define VFS_PAGE_BYTES 4096U

static _Atomic unsigned completed_rounds[2] = {0, 0};
static _Atomic int direct_ready = 0;
static _Atomic unsigned direct_seq = 0;
static _Atomic int direct_in_flight = 0;
static alignas(4096) unsigned char direct_rpc_page[VFS_PAGE_BYTES];

static void rest(long ms) {
    nanosleep(&(struct timespec){ms / 1000, ms % 1000 * 1000000}, NULL);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void spin_us(uint64_t us) {
    uint64_t deadline = now_ns() + us * 1000ULL;
    while (now_ns() < deadline) {
#if defined(__x86_64__)
        __asm__ volatile("pause" ::: "memory");
#endif
    }
}

static uint64_t vfs_hypercall(void *page, size_t len) {
#if defined(__x86_64__)
    uint64_t result = HC_VFS_RO;
    __asm__ volatile("vmmcall" : "+a"(result) : "b"(page), "c"(len) : "memory");
    return result;
#else
    (void)page;
    (void)len;
    return UINT64_MAX;
#endif
}

static void pack_statfs(unsigned char *buf, const char *path) {
    uint32_t path_len = (uint32_t)strlen(path);
    memset(buf, 0, VFS_HDR_BYTES);
    uint32_t magic = VFS2_MAGIC;
    uint16_t op = VFS_OP_STATFS;
    memcpy(buf + 0, &magic, 4);
    memcpy(buf + 4, &op, 2);
    memcpy(buf + 20, &path_len, 4);
    memcpy(buf + VFS_HDR_BYTES, path, path_len);
}

static void power_off_now(void) {
#if defined(__x86_64__)
    register uint64_t rax __asm__("rax") = HC_SHUTDOWN;
    register uint64_t rbx __asm__("rbx") = 0;
    __asm__ volatile("vmmcall" : "+r"(rax) : "r"(rbx) : "memory");
#endif
    _exit(0);
}

static unsigned count_lines(const char *name) {
    int file = open(name, O_RDONLY);
    if (file < 0)
        return 0;
    char buf[256];
    unsigned lines = 0;
    for (;;) {
        ssize_t got = read(file, buf, sizeof(buf));
        if (got <= 0)
            break;
        for (ssize_t i = 0; i < got; i++)
            if (buf[i] == '\n')
                lines++;
    }
    close(file);
    return lines;
}

static void pin_single_cpu(long cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((size_t)cpu, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
}

static void pin_worker_cpus(long exclude_cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (long cpu = 0; cpu < exclude_cpu; cpu++)
        CPU_SET((size_t)cpu, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
}

static void *direct_vfs_worker(void *raw) {
    const char *path = (const char *)raw;
    pin_single_cpu(0);
    memset(direct_rpc_page, 0, sizeof(direct_rpc_page));
    while (atomic_load(&completed_rounds[0]) < 3 || atomic_load(&completed_rounds[1]) < 3)
        rest(5);
    // Warm up and prove the direct VFS2 OP_STATFS request succeeds against storage-service.
    for (;;) {
        pack_statfs(direct_rpc_page, path);
        uint64_t rc = vfs_hypercall(direct_rpc_page, sizeof(direct_rpc_page));
        uint16_t status = 0xffffu;
        memcpy(&status, direct_rpc_page + 6, 2);
        if (rc != UINT64_MAX && status == 0)
            break;
        rest(5);
    }
    atomic_store_explicit(&direct_ready, 1, memory_order_release);
    for (;;) {
        pack_statfs(direct_rpc_page, path);
        atomic_store_explicit(&direct_in_flight, 1, memory_order_release);
        atomic_fetch_add_explicit(&direct_seq, 1, memory_order_release);
        (void)vfs_hypercall(direct_rpc_page, sizeof(direct_rpc_page));
        atomic_store_explicit(&direct_in_flight, 0, memory_order_release);
    }
    return NULL;
}

struct abrupt_args {
    long killer_cpu;
    uint64_t delay_us;
};

static void *stop_during_request(void *raw) {
    struct abrupt_args cfg = *(struct abrupt_args *)raw;
    free(raw);
    if (cfg.killer_cpu > 0)
        pin_single_cpu(cfg.killer_cpu);
    while (!atomic_load_explicit(&direct_ready, memory_order_acquire))
        rest(5);
    uint64_t cap = now_ns() + 200000000ULL;
    unsigned seen = atomic_load_explicit(&direct_seq, memory_order_acquire);
    while (now_ns() < cap) {
        unsigned cur = atomic_load_explicit(&direct_seq, memory_order_acquire);
        if (cur == seen) {
#if defined(__x86_64__)
            __asm__ volatile("pause" ::: "memory");
#endif
            continue;
        }
        seen = cur;
        spin_us(cfg.delay_us);
        if (atomic_load_explicit(&direct_in_flight, memory_order_acquire) > 0)
            break;
    }
    power_off_now();
    return NULL;
}

static void note(const char *name, const char *text) {
    int file = open(name, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (file < 0 || write(file, text, strlen(text)) < 0)
        fprintf(stderr, "%s: %s\n", name, strerror(errno));
    if (file >= 0)
        close(file);
}

static void broken(char worker, unsigned round, const char *what) {
    char text[128];
    snprintf(text, sizeof(text), "%c %u %s\n", worker, round, what);
    fputs(text, stderr);
    note("broken", text);
    exit(5);
}

static void *use_files(void *which) {
    char worker = *(char *)which, name[32], fresh[32], missing[64], line[LINE + 1];
    static __thread char text[SIZE], found[SIZE];
    snprintf(name, sizeof(name), "work-%c", worker);
    snprintf(fresh, sizeof(fresh), "new-%c", worker);
    for (unsigned round = 1;; round++) {
        snprintf(line, sizeof(line), "%c %013u\n", worker, round);
        for (int at = 0; at < SIZE; at += LINE)
            memcpy(text + at, line, LINE);
        for (;; rest(50)) {
            snprintf(missing, sizeof(missing), "none-%c-%u", worker, round);
            if (!access(missing, F_OK))
                broken(worker, round, "finds a missing file");
            int file = open(fresh, O_RDWR | O_CREAT | O_TRUNC, 0600);
            if (file < 0)
                continue;
            int good = write(file, text, SIZE) == SIZE && (round % 8 || !fsync(file));
            if (close(file) || !good || rename(fresh, name))
                continue;
            if ((file = open(name, O_RDONLY)) < 0)
                continue;
            posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
            ssize_t length = pread(file, found, SIZE, 0);
            close(file);
            if (length < 0)
                continue;
            if (length != SIZE || memcmp(found, text, SIZE))
                broken(worker, round, "reads another text");
            atomic_fetch_add(&completed_rounds[worker == 'b' ? 1 : 0], 1);
            break;
        }
    }
    return NULL;
}

static void *ask(void *folder) {
    struct statvfs space;
    for (;;)
        if (statvfs(folder, &space))
            rest(50);
    return NULL;
}

int main(int argc, char **argv) {
    pthread_t thread;
    int abrupt = argc == 3 && strcmp(argv[2], "abrupt") == 0;
    if ((argc != 2 && !abrupt) || chdir(argv[1]))
        return 3;
    note("starts", "start\n");
    unsigned run = abrupt ? count_lines("starts") : 0;
    long ncpus = sysconf(_SC_NPROCESSORS_ONLN);
    long killer_cpu = ncpus >= 2 ? ncpus - 1 : 0;
    if (abrupt && killer_cpu > 0)
        pin_worker_cpus(killer_cpu);
    for (int i = 0; i < 2; i++)
        pthread_create(&thread, NULL, use_files, &"ab"[i]);
    pthread_create(&thread, NULL, ask, ".");
    Display *display = XOpenDisplay(NULL);
    if (!display)
        return 4;
    Window window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, WIDTH, HEIGHT, 0, 0, 0xffffff);
    XStoreName(display, window, "Requests of a home");
    XMapWindow(display, window);
    GC gc = XCreateGC(display, window, 0, NULL);
    XSync(display, False);
    if (abrupt) {
        struct abrupt_args *cfg = malloc(sizeof(*cfg));
        if (!cfg)
            return 6;
        cfg->killer_cpu = killer_cpu;
        cfg->delay_us = 15ULL + (uint64_t)((run ? run - 1 : 0) % 5) * 15ULL;
        pthread_create(&thread, NULL, direct_vfs_worker, (void *)"/mounts/work");
        pthread_create(&thread, NULL, stop_during_request, cfg);
    }
    // The window changes all the time, so each turn of the desktop is long.
    for (unsigned step = 0;; step++, rest(16)) {
        for (int row = 0; row < HEIGHT; row += 20) {
            XSetForeground(display, gc, (step * 0x030507 + row * 0x010203) & 0xffffff);
            XFillRectangle(display, window, gc, 0, row, WIDTH, 20);
        }
        XSync(display, False);
    }
}
