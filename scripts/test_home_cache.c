// Writes files in a home and tells how far it came. test_home_cache_boot.py cuts the power, ends the guest,
// keeps its memory and changes the same folder meanwhile.
//
// The arguments are the folder and the work:
// log    writes 20000 short lines into one open file.
// change makes a file, closes it and shows each new text of this file in the file "echo".
// save   makes files and saves each fourth one to the drive. A file "saved-N" tells that the save of number N
//        returned.
// ticks  writes a line each millisecond with its number and the time of day. It ends when a file "stop"
//        appears.
// end    writes 4000 such lines and then ends the guest at once, as a power cut of the guest does.
// both   makes files with its own letter and looks for the files of the other program.
// sizes  reads files while Linux has not sent all their writes. The checks are in linux_app/unsent_files.h.
// full   makes files of 64 KiB until it hears of an error. Then it tells how many files it closed without one.
// fill   takes all of the disk when a file "go" appears.
#include <X11/Xlib.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "linux_app/unsent_files.h"

#define HC_SHUTDOWN 0xC4A00003ULL

static const char *work, *letter;

static void rest(long ms) {
    nanosleep(&(struct timespec){ms / 1000, ms % 1000 * 1000000}, NULL);
}

static long long now_ms(clockid_t clock) {
    struct timespec now;
    clock_gettime(clock, &now);
    return now.tv_sec * 1000LL + now.tv_nsec / 1000000;
}

static void fail(const char *what) {
    char text[200];
    int len = snprintf(text, sizeof(text), "%s: %s\n", what, strerror(errno)), file = open("broken", O_WRONLY | O_CREAT, 0600);
    fputs(text, stderr);
    if (file < 0 || write(file, text, len) != len)
        fputs("no file for the error\n", stderr);
    exit(5);
}

// The text of a file is its name, again and again.
static void make(const char *name, int save) {
    char text[4096];
    size_t len = strlen(name);
    for (size_t i = 0; i < sizeof(text); i++)
        text[i] = i % (len + 1) == len ? '\n' : name[i % (len + 1)];
    int file = open(name, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (file < 0 || write(file, text, sizeof(text)) != sizeof(text) || (save && fsync(file)) || close(file))
        fail(name);
}

static void lines(void) {
    char line[64];
    int file = open("log", O_WRONLY | O_CREAT | O_EXCL, 0600);
    for (int i = 1; i <= 20000; i++) {
        int len = snprintf(line, sizeof(line), "line %08d\n", i);
        if (write(file, line, len) != len)
            fail("log");
    }
    if (close(file))
        fail("log");
    make("log-done", 1);
}

static void change(void) {
    static char seen[8192], now[8192];
    make("letter", 0);
    while (access("stop", F_OK)) {
        int file = open("letter", O_RDONLY);
        ssize_t len = file < 0 ? 0 : read(file, now, sizeof(now) - 1);
        if (file >= 0)
            close(file);
        now[len < 0 ? 0 : len] = '\0';
        // Linux can fill a file with zeros up to its old size.
        if (len > 0 && strlen(now) != (size_t)len)
            fail("mixed letter");
        if (len > 0 && strcmp(seen, now)) {
            strcpy(seen, now);
            if ((file = open("echo", O_WRONLY | O_CREAT | O_TRUNC, 0600)) < 0 || write(file, now, len) != len || close(file))
                fail("echo");
        }
        rest(5);
    }
    int file = open("letter", O_WRONLY | O_APPEND);
    if (file < 0 || write(file, " end", 4) != 4 || close(file))
        fail("letter");
    make("stopped", 1);
}

static void save(void) {
    char name[32];
    for (int i = 1;; i++, rest(3)) {
        snprintf(name, sizeof(name), "file-%05d", i);
        make(name, i % 4 == 0);
        if (i % 4 == 0) {
            snprintf(name, sizeof(name), "saved-%05d", i);
            make(name, 0);
        }
    }
}

static void ticks(int most) {
    char line[64];
    int file = open("ticks", O_WRONLY | O_CREAT | O_APPEND, 0600);
    long long next = now_ms(CLOCK_MONOTONIC);
    for (int i = 1; !most || i <= most; i++) {
        int len = snprintf(line, sizeof(line), "%08d %lld\n", i, now_ms(CLOCK_REALTIME));
        if (write(file, line, len) != len)
            fail("ticks");
        if (i % 500 == 0 && !access("stop", F_OK)) {
            close(file);
            make("stopped", 1);
            return;
        }
        next++;
        while (now_ms(CLOCK_MONOTONIC) < next)
            nanosleep(&(struct timespec){0, 200000}, NULL);
    }
#ifdef __x86_64__
    register unsigned long long rax __asm__("rax") = HC_SHUTDOWN, rbx __asm__("rbx") = 0;
    __asm__ volatile("vmmcall" : "+r"(rax) : "r"(rbx) : "memory");
#endif
}

static void both(void) {
    char name[32], other[32];
    long long longest = 0;
    for (int i = 1; i <= 60; i++) {
        snprintf(name, sizeof(name), "%s-%04d", letter, i);
        snprintf(other, sizeof(other), "%s-%04d", *letter == 'a' ? "b" : "a", i);
        make(name, 0);
        long long began = now_ms(CLOCK_MONOTONIC), spent;
        while (access(other, F_OK) && (spent = now_ms(CLOCK_MONOTONIC) - began) < 60000)
            rest(5);
        spent = now_ms(CLOCK_MONOTONIC) - began;
        if (i > 1 && spent > longest)
            longest = spent;
        if (spent >= 60000)
            fail(other);
    }
    char text[64];
    snprintf(name, sizeof(name), "%s-done", letter);
    int len = snprintf(text, sizeof(text), "%lld\n", longest), file = open(name, O_WRONLY | O_CREAT, 0600);
    if (file < 0 || write(file, text, len) != len || close(file))
        fail(name);
}

static void sizes(void) {
    char text[32];
    int reads = 0;
    const char *fault = check_unsent_files(&reads, NULL);
    if (fault)
        fail(fault);
    int len = snprintf(text, sizeof(text), "%d\n", reads), file = open("sizes-done", O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (file < 0 || write(file, text, len) != len || close(file))
        fail("sizes-done");
}

static char block[1 << 20];

// Returns 0 or the first error that the program hears.
static int add(const char *name, size_t len) {
    int file = open(name, O_WRONLY | O_CREAT | O_EXCL, 0600), error = 0;
    if (file < 0)
        return errno;
    ssize_t done = write(file, block, len);
    if (done != (ssize_t)len)
        error = done < 0 ? errno : ENOSPC;
    if (close(file) && !error)
        error = errno;
    return error;
}

static void full(void) {
    char name[32], text[96];
    int count = 0, error, file = -1, len;
    // The last file of the program needs a place.
    if ((error = add("ballast", sizeof(block)))) {
        errno = error;
        fail("ballast");
    }
    do {
        snprintf(name, sizeof(name), "part-%04d", ++count);
    } while (!(error = add(name, 65536)));
    len = snprintf(text, sizeof(text), "%d %s\n", count - 1, strerror(error));
    unlink("ballast");
    for (int turn = 0; turn < 200; turn++, rest(100)) {
        file = open("full-done", O_WRONLY | O_CREAT, 0600);
        if (file >= 0 && pwrite(file, text, len, 0) == len && !fsync(file) && !close(file))
            return;
        if (file >= 0)
            close(file);
    }
    fail("full-done");
}

static void fill(void) {
    int file = open("big", O_WRONLY | O_CREAT, 0600);
    while (access("go", F_OK))
        rest(5);
    // With the write cache only a save or a close tells that the disk is full.
    while (write(file, block, sizeof(block)) == sizeof(block) && !fsync(file)) {}
    close(file);
}

static void *start(void *unused) {
    if (!strcmp(work, "log"))
        lines();
    else if (!strcmp(work, "change"))
        change();
    else if (!strcmp(work, "save"))
        save();
    else if (!strcmp(work, "sizes"))
        sizes();
    else if (!strcmp(work, "full"))
        full();
    else if (!strcmp(work, "fill"))
        fill();
    else if (!strcmp(work, "ticks") || !strcmp(work, "end"))
        ticks(*work == 'e' ? 4000 : 0);
    else
        both();
    return unused;
}

int main(int argc, char **argv) {
    pthread_t thread;
    if (argc < 3 || chdir(argv[1]))
        return 3;
    work = argv[2];
    letter = argc > 3 ? argv[3] : "a";
    Display *display = XOpenDisplay(NULL);
    if (!display)
        return 4;
    Window window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, 640, 400, 0, 0, 0x336699);
    XStoreName(display, window, "Changes of a home");
    XMapWindow(display, window);
    XSync(display, False);
    pthread_create(&thread, NULL, start, NULL);
    GC gc = XCreateGC(display, window, 0, NULL);
    for (unsigned step = 0;; step++, rest(200)) {
        XSetForeground(display, gc, 0x336699 + (step & 1));
        XFillRectangle(display, window, gc, 0, 0, 640, 400);
        XSync(display, False);
    }
}
