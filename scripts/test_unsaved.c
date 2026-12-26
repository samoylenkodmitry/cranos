// A program with unsaved work for the restart test. It keeps the typed text in memory and saves it
// only when something asks it to end. With the argument "refuse" it never ends on a request. With
// "asks" it stays open as long as it has a text, like an editor that shows a question. With
// "memory 6144" it fills this number of MiB after its window opens. A yellow block shows that it
// reads its keys.
//
// The key F2 starts three file saves without fsync. The test ends the session 30 s after the key, so
// the files are then 30 s, 5 s and 1 s old. The program finds the marker of its first run at the
// next start. Then it only prints what it finds in its home. The kernel log shows this line. A close
// can also keep the memory of the program. The next start then shows the same window. The key F3
// prints the line with the text from the memory. The key F4 saves the text like an editor does. The
// key F5 ends the display of the session. CranOS logs the output of a session with an error only, and a
// session goes on without its program. After the key F6 the program hangs.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

enum { WIDTH = 1120, HEIGHT = 700, SIZE = 100000 };
static const struct { const char *name; int after; } SAVES[] = {{"save30", 0}, {"save5", 25}, {"save1", 29}};
static char body[SIZE], read_back[SIZE + 1];
static volatile sig_atomic_t asked;

static void on_signal(int number) { asked = number; }

static void fill(const char *name) {
    for (size_t i = 0; i < SIZE; i++)
        body[i] = name[i % strlen(name)];
}

// Ordinary programs write a new file and rename it. Few of them call fsync.
static int save(const char *name, const char *data, size_t len, int durable) {
    char part[64];
    snprintf(part, sizeof(part), "%s.part", name);
    int file = open(part, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (file < 0)
        return 0;
    int good = write(file, data, len) == (ssize_t)len && (!durable || !fsync(file));
    good = !close(file) && good && !rename(part, name);
    if (durable && good) {
        // A folder home can have no fsync for a folder. The file itself is safe then.
        int folder = open(".", O_RDONLY | O_DIRECTORY);
        if (folder >= 0) {
            (void)!fsync(folder);
            close(folder);
        }
    }
    return good;
}

static const char *check(const char *name) {
    int file = open(name, O_RDONLY);
    if (file < 0)
        return "lost";
    ssize_t len = 0, part;
    while (len <= SIZE && (part = read(file, read_back + len, SIZE + 1 - len)) > 0)
        len += part;
    close(file);
    fill(name);
    return len == SIZE && !memcmp(body, read_back, SIZE) ? "kept" : "damaged";
}

// Without a text the program has only the file.
static void report(const char *start, const char *text) {
    char found[128] = "";
    int file = open("work", O_RDONLY);
    if (file >= 0) {
        ssize_t len = read(file, found, sizeof(found) - 1);
        found[len > 0 ? len : 0] = 0;
        close(file);
    }
    fprintf(stderr, "REPORT start=%s save30=%s", start, check("save30"));
    fprintf(stderr, " save5=%s save1=%s", check("save5"), check("save1"));
    fprintf(stderr, " work=[%s] file=[%s]\n", text ? text : found, found);
}

// A value in each page makes the memory real.
static int use_memory(size_t mib) {
    unsigned char *memory = malloc(mib << 20);
    if (!memory)
        return 0;
    for (size_t at = 0; at < mib << 20; at += 4096)
        memset(memory + at, 1 + at / 4096 % 255, 4096);
    __asm__ volatile("" : : "r"(memory) : "memory");
    return 1;
}

static int end_session(void) {
    int bridge = 0;
    FILE *file = fopen("/tmp/cranos-x11.pid", "r");
    if (!file || fscanf(file, "%d", &bridge) != 1 || bridge < 2)
        return 9;
    fclose(file);
    return kill(bridge, SIGTERM) ? 9 : 3;
}

int main(int argc, char **argv) {
    int refuse = argc > 1 && !strcmp(argv[1], "refuse"), asks = argc > 1 && !strcmp(argv[1], "asks");
    if (!access("started", F_OK))
        return report("new", NULL), 3;
    if (!save("started", "1", 1, 1)) {
        fprintf(stderr, "REPORT no home\n");
        return 3;
    }
    for (int number = 1; number < NSIG; number++)
        if (number == SIGTERM || number == SIGINT || number == SIGHUP)
            signal(number, on_signal);
    Display *display = XOpenDisplay(NULL);
    if (!display)
        return 4;
    Window window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, WIDTH, HEIGHT, 0, 0,
                                        refuse ? 0xb04040 : 0xffffff);
    Atom ends = XInternAtom(display, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(display, window, &ends, 1);
    XStoreName(display, window, refuse ? "Refuses to end" : "Unsaved work");
    XSelectInput(display, window, ExposureMask | KeyPressMask | ButtonPressMask | StructureNotifyMask);
    XMapWindow(display, window);
    GC pen = XCreateGC(display, window, 0, NULL);
    XFontStruct *font = XLoadQueryFont(display, "9x15bold");
    if (font)
        XSetFont(display, pen, font->fid);
    size_t memory = argc > 2 && !strcmp(argv[1], "memory") ? strtoul(argv[2], NULL, 10) : 0;
    char text[128] = "";
    size_t len = 0, saved = 0;
    int draw = 1, ready = 0;
    struct timespec first = {0}, now;
    for (;;) {
        while (XPending(display)) {
            XEvent event;
            XNextEvent(display, &event);
            if (event.type == MapNotify)
                XSetInputFocus(display, window, RevertToPointerRoot, CurrentTime);
            else if (event.type == ClientMessage && (Atom)event.xclient.data.l[0] == ends)
                asked = SIGTERM;
            else if (event.type == KeyPress) {
                char typed[8];
                KeySym key = 0;
                int count = XLookupString(&event.xkey, typed, sizeof(typed), &key, NULL);
                if (key == XK_F2 && !first.tv_sec)
                    clock_gettime(CLOCK_MONOTONIC, &first);
                else if (key == XK_F3)
                    report("same", text);
                else if (key == XK_F5)
                    return end_session();
                else if (key == XK_F6)
                    for (;;)
                        pause();
                else if (key == XK_F4 && !save("work", text, len, 0))
                    return 8;
                else if (count == 1 && typed[0] >= ' ' && typed[0] < 127 && len + 1 < sizeof(text))
                    text[len++] = typed[0], text[len] = 0;
            }
            draw = 1;
        }
        if (first.tv_sec && saved < 3) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec - first.tv_sec >= SAVES[saved].after) {
                fill(SAVES[saved].name);
                if (!save(SAVES[saved].name, body, SIZE, 0))
                    return 5;
                saved += 1;
                draw = 1;
            }
        }
        if (asked && !refuse && !(asks && len))
            return save("work", text, len, 0) ? 0 : 6;
        if (draw) {
            // One block for each typed character and one for each saved file. The test counts them.
            XClearWindow(display, window);
            for (size_t i = 0; i < len; i++) {
                XSetForeground(display, pen, 0x2060c0);
                XFillRectangle(display, window, pen, 20 + 20 * i, 60, 16, 16);
            }
            for (size_t i = 0; i < saved; i++) {
                XSetForeground(display, pen, 0x208040);
                XFillRectangle(display, window, pen, 20 + 40 * i, 100, 32, 32);
            }
            if (ready) {
                XSetForeground(display, pen, 0xe0c020);
                XFillRectangle(display, window, pen, 20, 160, 32, 32);
            }
            XSetForeground(display, pen, 0);
            XDrawString(display, window, pen, 20, 40, text, (int)len);
            XFlush(display);
            draw = 0;
            if (!ready) {
                XSync(display, False);
                if (memory && !use_memory(memory))
                    return 7;
                ready = draw = 1;
                continue;
            }
        }
        fd_set files;
        FD_ZERO(&files);
        FD_SET(ConnectionNumber(display), &files);
        struct timeval wait = {.tv_usec = 50000};
        select(ConnectionNumber(display) + 1, &files, NULL, NULL, &wait);
    }
}
