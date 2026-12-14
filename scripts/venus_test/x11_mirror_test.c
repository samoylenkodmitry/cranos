// Run on a private Xvfb. Drive the real bridge with one input poll per 10 ms
// of simulated time. Count root reads separately from submitted frames.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <assert.h>
#include <fcntl.h>
#include <pty.h>
#include "../linux_app/frame_probe.h"

static unsigned tick, reads, frames;
static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
#define CRANOS_X11_TEST
#define probe_clock() (tick * 10000000ULL)
#define XGetImage(...) (++reads, XGetImage(__VA_ARGS__))
#define XPending(d) (XSync(d, False), XPending(d))
#define main run_x11
#include "../linux_app/x11.c"
#undef main

static Display *writer;
static Window root;
static char tty[128];
static int encoder, wheel;
static unsigned pixel;
static int paced;

static void paint(unsigned color) {
    XSetWindowBackground(writer, root, color);
    XClearWindow(writer, root);
    XSync(writer, False);
}

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    if (op == 0xc4a00008) {
        assert(ptr && dims && stride);
        pixel = *(uint32_t *)ptr & 0xffffff;
        ++frames;
        return 0;
    }
    assert(op == 0xc4a00002);
    if (tick == 104 && !wheel) {
        wheel = 1;
        return (4ULL << 48) | (5ULL << 24) | 1;
    }
    switch (tick) {
    case 0:
        assert(reads == 1 && frames == 1);
        break;
    case 2:
        // A listening host alone must not slow down the desktop.
        assert(reads == 3 && frames == 3);
        encoder = open(tty, O_RDWR | O_NOCTTY);
        assert(encoder >= 0);
        break;
    case 102:
        // 100 distinct repaints over one second. No catch-up burst.
        assert(reads == (paced ? 5U : 103U) && frames == reads);
        assert(pixel == (paced ? 54U : 103U));
        printf("100 repaints, %u XGetImage calls during stream\n", reads - 3);
        break;
    case 103:
        assert(pixel == 104);
        break;
    case 105: {
        XEvent ev;
        assert(XCheckTypedEvent(writer, ButtonPress, &ev) && ev.xbutton.button == 5);
        assert(XCheckTypedEvent(writer, ButtonRelease, &ev) && ev.xbutton.button == 5);
        assert(pixel == 106);
        break;
    }
    case 154:
        assert(pixel == (paced ? 154U : 155U));
        assert(!close(encoder));
        break;
    case 155:
        assert(pixel == 156);
        encoder = open(tty, O_RDWR | O_NOCTTY);
        assert(encoder >= 0);
        break;
    case 157:
        assert(pixel == (paced ? 157U : 158U));
        // Advance time without triggering the 30-poll fallback refresh.
        tick = 205;
        break;
    case 206:
        // One damage event survived the wait, with no further repaints.
        assert(pixel == 158);
        assert(!close(encoder));
        break;
    case 207:
        assert(pixel == 208);
        puts("PASS desktop, wheel, disconnect and reconnect");
        exit(0);
    }
    ++tick;
    if (tick <= 157 || tick == 207)
        paint(tick + 1);
    return 0;
}

int main(void) {
    int master, slave;
    assert(!openpty(&master, &slave, tty, NULL, NULL));
    assert(!close(slave));
    assert(!setenv("CRANOS_NVENC_DEVICE", tty, 1));
    assert(!setenv("CRANOS_XRGB", "1", 1));
    paced = getenv("CRANOS_VR_PORT") && !getenv("CRANOS_VR_MIRROR_FPS");
    struct desktop_mirror watch = mirror_watch();
    if (paced) {
        assert(watch.fd >= 0);
        int wd = inotify_add_watch(watch.fd, tty, IN_MASK_ADD | IN_OPEN);
        assert(wd >= 0 && !inotify_rm_watch(watch.fd, wd));
        assert(mirror_ready(&watch, 1) && watch.fd == -1);
    } else {
        assert(watch.fd == -1);
    }
    writer = XOpenDisplay(NULL);
    assert(writer);
    root = DefaultRootWindow(writer);
    XSelectInput(writer, root, ButtonPressMask | ButtonReleaseMask);
    paint(1);
    return run_x11();
}
