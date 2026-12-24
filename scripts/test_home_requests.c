// Uses the files of a home all the time while its window changes. test_home_requests_boot.py closes
// the program, keeps its memory, stops the storage service, and powers off the guest abruptly
// while another processor waits in a file request.
//
// Two threads write a file with a new number, give it its name and read it again. The argument is the
// folder. A wrong text goes to the file "broken". An error of the system is no fault here, because the
// test takes the disk away. The thread then starts its round again. A third thread asks for the free
// space all the time. The kernel of the guest keeps no answer to that, so nearly always a request waits.
// With a second argument "abrupt", an extra thread on a dedicated CPU issues HC_SHUTDOWN while a
// statvfs request is in flight on another CPU.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

enum { WIDTH = 1120, HEIGHT = 700, LINE = 16, SIZE = 32 << 10 };

static _Atomic unsigned completed_rounds = 0;
static _Atomic unsigned statvfs_seq = 0;
static _Atomic int active_statvfs = 0;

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

static void power_off_now(void) {
#if defined(__x86_64__)
    register uint64_t rax __asm__("rax") = 0xC4A00003ULL; /* HC_SHUTDOWN */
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

struct abrupt_args {
    long killer_cpu;
    uint64_t delay_us;
};

static void *stop_during_request(void *raw) {
    struct abrupt_args cfg = *(struct abrupt_args *)raw;
    free(raw);
    if (cfg.killer_cpu > 0)
        pin_single_cpu(cfg.killer_cpu);
    while (atomic_load(&completed_rounds) < 6)
        rest(5);
    // Keep the killer vCPU busy briefly so Linux schedules vfs_ro on another vCPU.
    spin_us(2000);
    uint64_t cap = now_ns() + 200000000ULL;
    unsigned seen = atomic_load(&statvfs_seq);
    while (now_ns() < cap) {
        unsigned cur = atomic_load(&statvfs_seq);
        if (cur == seen) {
#if defined(__x86_64__)
            __asm__ volatile("pause" ::: "memory");
#endif
            continue;
        }
        seen = cur;
        spin_us(cfg.delay_us);
        if (atomic_load(&active_statvfs) > 0)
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
            atomic_fetch_add(&completed_rounds, 1);
            break;
        }
    }
    return NULL;
}

static void *ask(void *folder) {
    struct statvfs space;
    for (;;) {
        atomic_fetch_add(&active_statvfs, 1);
        atomic_fetch_add(&statvfs_seq, 1);
        int failed = statvfs(folder, &space);
        atomic_fetch_sub(&active_statvfs, 1);
        if (failed)
            rest(50);
    }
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
        cfg->delay_us = 25ULL + (uint64_t)((run ? run - 1 : 0) % 5) * 20ULL;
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
