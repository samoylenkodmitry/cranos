// Run on a private Xvfb of 320x200. The real bridge places the windows of test clients. It must not
// report a frame before a client draws.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
#define CRANOS_X11_CALL_TEST
#include "../linux_app/x11.c"

struct test {
    const char *name;
    int x, y, w, h;
    long flags;            // PMaxSize has the size of the window
    const char *option;    // the command line of the program has this option
    unsigned border;
    int alpha;             // the window has an alpha channel, like the windows of GTK
    int transient, splash; // a dialog of another window, a window with the type "splash"
    int below;             // another main window exists
    int managed;           // a window manager runs
    int want[4];
};

static const struct test tests[] = {
    {"a large window gets the display", 0, 0, 200, 150, .want = {0, 0, 320, 200}},
    {"a large window away from the corner too", 10, 10, 200, 150, .want = {0, 0, 320, 200}},
    {"a window with a border fits", 0, 0, 200, 150, .border = 3, .want = {0, 0, 314, 194}},
    {"a border larger than the display", 0, 0, 200, 150, .border = 170, .want = {0, 0, 200, 150}},
    {"a new window of Qt", 0, 0, 200, 150, USSize, .want = {0, 0, 320, 200}},
    {"a restored window of Qt", 1, 25, 200, 150, USPosition | USSize, .want = {0, 0, 320, 200}},
    {"a small window goes to the center", 0, 0, 100, 80, .want = {110, 60, 100, 80}},
    {"a small window with an alpha channel", 0, 0, 100, 80, .alpha = 1, .want = {110, 60, 100, 80}},
    {"a large window with an alpha channel", 0, 0, 200, 150, .alpha = 1, .want = {0, 0, 320, 200}},
    {"a small restored window too", 111, 85, 100, 80, USPosition | USSize, .want = {110, 60, 100, 80}},
    {"a fixed size stays", 0, 0, 200, 150, PMaxSize, .want = {60, 25, 200, 150}},
    {"the user chose the place", 30, 20, 200, 150, USPosition | USSize, "-geometry", .want = {30, 20, 200, 150}},
    {"the user chose the corner", 0, 0, 100, 80, USPosition, "-geom", .want = {0, 0, 100, 80}},
    {"the user chose the size", 0, 0, 200, 150, USSize, "-geometry", .want = {0, 0, 200, 150}},
    {"another option", 0, 0, 200, 150, 0, "-", .want = {0, 0, 320, 200}},
    {"a dialog stays", 0, 0, 200, 150, .transient = 1, .want = {0, 0, 200, 150}},
    {"a splash screen stays", 0, 0, 200, 150, .splash = 1, .want = {0, 0, 200, 150}},
    {"a second program covers the display", 0, 0, 200, 150, .below = 1, .want = {0, 0, 320, 200}},
    {"a dialog stays in the middle of its program", 10, 10, 120, 80, .transient = 1, .below = 1, .want = {100, 60, 120, 80}},
    {"a window manager decides", 0, 0, 200, 150, .managed = 1, .want = {0, 0, 200, 150}},
};

static Display *client;
static Window root, below, window;
static unsigned polls, current, frames, same_id;

static Window create(int x, int y, int w, int h, unsigned border, int alpha) {
    if (!alpha)
        return XCreateSimpleWindow(client, root, x, y, (unsigned)w, (unsigned)h, border, 0, 0x1122cc);
    XVisualInfo info;
    assert(XMatchVisualInfo(client, DefaultScreen(client), 32, TrueColor, &info));
    XSetWindowAttributes at = {.background_pixel = 0xff1122cc, .border_pixel = 0,
                               .colormap = XCreateColormap(client, root, info.visual, AllocNone)};
    return XCreateWindow(client, root, x, y, (unsigned)w, (unsigned)h, border, 32, InputOutput, info.visual,
                         CWBackPixel | CWBorderPixel | CWColormap, &at);
}

static void check(Window w, const int *want, const char *name) {
    XWindowAttributes at;
    XSync(client, False);
    assert(XGetWindowAttributes(client, w, &at));
    if (at.x != want[0] || at.y != want[1] || at.width != want[2] || at.height != want[3]) {
        printf("FAIL %s: %dx%d at %d,%d\n", name, at.width, at.height, at.x, at.y);
        exit(1);
    }
}

static void open_window(const struct test *t) {
    if (t->below) {
        static const int first[] = {40, 30, 100, 80};
        below = create(first[0], first[1], first[2], first[3], 0, 0);
        XMapWindow(client, below);
    }
    Atom check_atom = XInternAtom(client, "_NET_SUPPORTING_WM_CHECK", False);
    if (t->managed)
        XChangeProperty(client, root, check_atom, XA_WINDOW, 32, PropModeReplace, (unsigned char *)&root, 1);
    window = create(t->x, t->y, t->w, t->h, t->border, t->alpha);
    if (t->option)
        XSetCommand(client, window, (char *[]){"program", (char *)t->option}, 2);
    XSizeHints hints = {.flags = t->flags, .max_width = t->w, .max_height = t->h};
    XSetWMNormalHints(client, window, &hints);
    if (t->transient)
        XSetTransientForHint(client, window, below ? below : root);
    if (t->splash) {
        Atom splash = XInternAtom(client, "_NET_WM_WINDOW_TYPE_SPLASH", False);
        XChangeProperty(client, window, XInternAtom(client, "_NET_WM_WINDOW_TYPE", False), XA_ATOM, 32,
                        PropModeReplace, (unsigned char *)&splash, 1);
    }
    XMapWindow(client, window);
    XSync(client, False);
}

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)dims, (void)stride;
    if (op == 0xc4a00004ULL) {
        const uint8_t *px = (const uint8_t *)ptr;
        assert(polls >= 5); // The background alone is no frame.
        if (!frames++)
            assert(px[3] == 0xff);
    }
    if (op != 0xc4a00002ULL)
        return 0;
    // Give the bridge five rounds for each step.
    if (++polls % 5)
        return 0;
    if (polls == 5) {
        assert(!frames && access("first-frame", F_OK));
        puts("PASS an empty display sends no frame");
        open_window(&tests[0]);
        return 0;
    }
    const struct test *t = &tests[current];
    static int step;
    switch (step++) {
    case 0:
        check(window, t->want, t->name);
        XMoveResizeWindow(client, window, 5, 6, 170, 120);
        XSync(client, False);
        return 0;
    case 1:
        // The bridge places a window once. Later the program decides.
        check(window, (int[]){5, 6, 170, 120}, "a later size of the program stays");
        if (below) {
            XDestroyWindow(client, below);
            XSync(client, False);
            below = None;
        }
        break;
    }
    step = 0;
    printf("PASS %s\n", t->name);
    XDeleteProperty(client, root, XInternAtom(client, "_NET_SUPPORTING_WM_CHECK", False));
    XSync(client, False);
    // The next program starts. The X server gives the free window ID away again.
    XCloseDisplay(client);
    client = XOpenDisplay(NULL);
    assert(client);
    if (++current == sizeof(tests) / sizeof(*tests)) {
        assert(frames && same_id && !access("first-frame", F_OK));
        unlink("first-frame");
        exit(0);
    }
    Window last = window;
    open_window(&tests[current]);
    same_id += window == last;
    return 0;
}

int main(void) {
    client = XOpenDisplay(NULL);
    assert(client);
    root = DefaultRootWindow(client);
    unlink("first-frame");
    return run_x11(NULL, "first-frame");
}
