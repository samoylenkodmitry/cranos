// Run on a private Xvfb. Drive the real bridge with one input poll per 10 ms
// of simulated time. Count root reads separately from submitted frames.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <assert.h>
#include <fcntl.h>
#include <pty.h>
#include <unistd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include "../linux_app/frame_probe.h"

static unsigned tick, elapsed, reads, sent, frames;
static Bool sharing;
static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);

// Each empty input poll must give the guest scheduler a turn. Queued
// events, including the wheel event below, must drain without pauses.
static int waiting_for_yield;
static int mirror_sleep(useconds_t usec) {
    if (usec > 1000)
        return usleep(usec); // Initial display connection and capture.
    assert(usec && waiting_for_yield);
    waiting_for_yield = 0;
    return 0;
}
#define usleep mirror_sleep
#define CRANOS_X11_TEST
#define probe_clock() ((tick + elapsed) * 10000000ULL)
// Each read of the display starts with one copy in the X server.
#define XCopyArea(...) (++reads, XCopyArea(__VA_ARGS__))
// These reads send the pixels through the connection. An X server with MIT-SHM needs none.
#define XGetImage(...) (++sent, XGetImage(__VA_ARGS__))
// The bridge clears the display at its start. The first client paints after that.
static void paint(unsigned color);
static int pending(Display *d) {
    XSync(d, False);
    if (!tick && !reads)
        paint(1);
    return XPending(d);
}
#define XPending pending
#include "../linux_app/x11.c"
#undef usleep

static Display *writer;
static Window root, companion;
static const unsigned companion_color = 0x1122cc;
static char tty[128];
static int encoder, wheel;
static int listener = -1, client;
static struct sockaddr_un endpoint = {.sun_family = AF_UNIX};
static unsigned pixel;
static int paced;
static char first_frame[] = "/tmp/cranos-first-frame-XXXXXX";

static void start_stream(void) {
    if (listener < 0) {
        encoder = open(tty, O_RDWR | O_NOCTTY);
    } else {
        client = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(client >= 0 && !connect(client, (struct sockaddr *)&endpoint, sizeof(endpoint)));
        encoder = accept(listener, NULL, NULL);
        elapsed += 10; // Let the next socket observation run.
    }
    assert(encoder >= 0);
}

static void stop_stream(void) {
    assert(!close(encoder));
    if (listener >= 0) {
        assert(!close(client));
        elapsed += 10;
    }
}

static void paint(unsigned color) {
    XSetWindowBackground(writer, root, color);
    XClearWindow(writer, root);
    XSync(writer, False);
}

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    if (op == 0xc4a00008) {
        assert(ptr && dims && stride);
        pixel = *(uint32_t *)ptr & 0xffffff;
        assert(access(first_frame, F_OK));
        ++frames;
        return 0;
    }
    assert(op == 0xc4a00002);
    assert(!waiting_for_yield);
    if (tick == 104 && !wheel) {
        wheel = 1;
        return (4ULL << 48) | (5ULL << 24) | 1;
    }
    switch (tick) {
    case 0:
        assert(reads == 1 && frames == 1);
        // The bridge creates the file after the first frame only.
        assert(!unlink(first_frame));
        break;
    case 2:
        // A listening host alone must not slow down the desktop.
        assert(reads == 3 && frames == 3);
        start_stream();
        break;
    case 102:
        // 100 distinct repaints over one second. No catch-up burst.
        assert(reads == (paced ? 5U : 103U) && frames == reads);
        assert(pixel == (paced ? 54U : 103U));
        assert(sent == (sharing ? 0 : reads));
        printf("100 repaints, %u reads of the display during stream\n", reads - 3);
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
        stop_stream();
        break;
    case 155:
        assert(pixel == 156);
        start_stream();
        break;
    case 156:
        // Map a companion over the launcher just after a capture. A
        // background repaint must not hide it or consume its damage.
        companion = XCreateSimpleWindow(writer, root, 0, 0, 160, 100, 0, 0, companion_color);
        XMapRaised(writer, companion);
        break;
    case 157:
        assert(pixel == (paced ? 157U : companion_color));
        // Advance time without triggering the 30-poll fallback refresh.
        tick = 205;
        break;
    case 206:
        // One damage event survived the wait, with no further repaints.
        assert(pixel == companion_color);
        XDestroyWindow(writer, companion);
        XSync(writer, False);
        stop_stream();
        break;
    case 207:
        assert(pixel == 158);
        if (listener >= 0) {
            assert(!close(listener));
            assert(!unlink(endpoint.sun_path));
        }
        puts("PASS desktop, wheel, reconnect, raised window and close");
        exit(0);
    }
    waiting_for_yield = 1;
    ++tick;
    if (tick <= 157)
        paint(tick + 1);
    return 0;
}

int main(void) {
    const char *path = getenv("CRANOS_NVENC_SOCKET");
    if (path) {
        assert(strlen(path) < sizeof(endpoint.sun_path));
        strcpy(endpoint.sun_path, path);
        listener = socket(AF_UNIX, SOCK_STREAM, 0);
        assert(listener >= 0 && !bind(listener, (struct sockaddr *)&endpoint, sizeof(endpoint)));
        assert(!listen(listener, 1));
    } else {
        int master, slave;
        assert(!openpty(&master, &slave, tty, NULL, NULL));
        assert(!close(slave));
        assert(!setenv("CRANOS_NVENC_DEVICE", tty, 1));
    }
    assert(!setenv("CRANOS_XRGB", "1", 1));
    paced = (getenv("CRANOS_VR_PORT") || getenv("CRANOS_VR_BUS_DEVICE")) &&
        !getenv("CRANOS_VR_MIRROR_FPS");
    struct desktop_mirror watch = mirror_watch();
    if (paced && !path) {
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
    sharing = XShmQueryExtension(writer);
    XSelectInput(writer, root, ButtonPressMask | ButtonReleaseMask);
    int fd = mkstemp(first_frame);
    assert(fd >= 0 && !close(fd) && !unlink(first_frame));
    return run_x11(NULL, first_frame);
}
