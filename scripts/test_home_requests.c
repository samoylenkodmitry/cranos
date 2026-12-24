// Uses the files of a home all the time while its window changes. test_home_requests_boot.py closes
// the program, keeps its memory and stops the storage service meanwhile.
//
// Two threads write a file with a new number, give it its name and read it again. The argument is the
// folder. A wrong text goes to the file "broken". An error of the system is no fault here, because the
// test takes the disk away. The thread then starts its round again. A third thread asks for the free
// space all the time. The kernel of the guest keeps no answer to that, so nearly always a request waits.
#include <X11/Xlib.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

enum { WIDTH = 1120, HEIGHT = 700, LINE = 16, SIZE = 32 << 10 };

static void rest(long ms) {
    nanosleep(&(struct timespec){ms / 1000, ms % 1000 * 1000000}, NULL);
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
    if (argc != 2 || chdir(argv[1]))
        return 3;
    note("starts", "start\n");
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
    // The window changes all the time, so each turn of the desktop is long.
    for (unsigned step = 0;; step++, rest(16)) {
        for (int row = 0; row < HEIGHT; row += 20) {
            XSetForeground(display, gc, (step * 0x030507 + row * 0x010203) & 0xffffff);
            XFillRectangle(display, window, gc, 0, row, WIDTH, 20);
        }
        XSync(display, False);
    }
}
