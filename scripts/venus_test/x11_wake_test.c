// Run on a private Xvfb. A click on a program that CranOS keeps wakes the bridge before the X server. The bridge
// must show its last picture although the X server does not answer, and a new one after the X server goes on.
// Before the first window the bridge must leave the empty display alone.
#define _GNU_SOURCE
#include <assert.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
#define CRANOS_X11_CALL_TEST
#include <X11/Xlib.h>
static unsigned reads;
// Each read of the display starts with one copy in the X server.
#define XCopyArea(...) (++reads, XCopyArea(__VA_ARGS__))
#include "../linux_app/x11.c"

enum { W = 320, H = 200, OLD = 0x3366cc, NEW = 0xcc6633 };

static Display *client;
static Window window;
static pid_t server, bridge;
static int stage = -1, polls;
static volatile unsigned pictures, last_color; // The signal changes them.

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    if (op == 0xc4a00004ULL || op == 0xc4a00008ULL) {
        assert(dims == ((uint64_t)W << 32 | H) && stride == W * 4);
        const uint32_t *pixels = (const uint32_t *)ptr;
        uint32_t color = pixels[W * H / 2 + W / 2] & 0xffffff;
        last_color = op == 0xc4a00008ULL ? color : (color & 0xff) << 16 | (color & 0xff00) | color >> 16;
        ++pictures;
        return 0;
    }
    if (op != 0xc4a00002ULL)
        return 0;
    ++polls;
    if (stage == -1 && polls == 100) {
        // One read at the start, one for the background of the display.
        assert(!pictures && reads <= 2);
        puts("PASS the bridge does not read a display without a window");
        XMapWindow(client, window);
        XSync(client, False);
        stage = 0;
        polls = 0;
    } else if (stage == 0 && last_color == OLD && polls > 20) {
        // The program draws something new, and all processes stop before the bridge reads it.
        XSetWindowBackground(client, window, NEW);
        XClearWindow(client, window);
        XSync(client, False);
        assert(!kill(server, SIGSTOP));
        unsigned before = pictures;
        raise(SIGHUP);
        assert(pictures == before + 1 && last_color == OLD);
        puts("PASS the bridge shows its last picture while the X server is stopped");
        // The bridge waits for the X server now. Its second signal comes in this wait.
        if (!fork()) {
            usleep(100000);
            assert(!kill(bridge, SIGHUP));
            usleep(100000);
            _exit(kill(server, SIGCONT));
        }
        stage = 1;
        polls = 0;
    } else if (stage == 1 && last_color == NEW) {
        assert(pictures >= 4);
        puts("PASS the bridge shows the new picture after the X server goes on");
        stage = 2;
        return 9ULL << 48 | 1ULL << 24;
    }
    assert(polls < 2000);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1)
        assert(!setenv("CRANOS_XRGB", argv[1], 1));
    bridge = getpid();
    client = XOpenDisplay(NULL);
    assert(client);
    struct ucred peer;
    socklen_t size = sizeof(peer);
    assert(!getsockopt(ConnectionNumber(client), SOL_SOCKET, SO_PEERCRED, &peer, &size));
    server = peer.pid;
    signal(SIGHUP, on_x11_sighup);
    raise(SIGHUP);
    assert(!pictures);
    window = XCreateSimpleWindow(client, DefaultRootWindow(client), 0, 0, W, H, 0, 0, OLD);
    XSync(client, False);
    assert(!run_x11(NULL, NULL) && stage == 2);
    return 0;
}
