// Copy an X11 root window into the CranOS guest surface. Run in the Linux guest only.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/XTest.h>
#include <X11/extensions/Xdamage.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "frame_probe.h"
#include "desktop_mirror.h"

#ifndef CRANOS_X11_TEST
static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(ptr), "c"(dims), "d"(stride) : "memory");
    return op;
}
#endif

int main(void) {
    struct desktop_mirror mirror = mirror_watch();
    Display *d = NULL;
    for (int i = 0; !d && i < 200; ++i) {
        d = XOpenDisplay(NULL);
        if (!d)
            usleep(25000);
    }
    if (!d) {
        fputs("No X display\n", stderr);
        return 2;
    }
    unsigned w = DisplayWidth(d, 0), h = DisplayHeight(d, 0);
    if (!w || !h || w > 1920 || h > 1080)
        return 3;
    struct frame_probe probe = {0};
    if (probe_init(&probe, getenv("CRANOS_INPUT_PROBE"), w, h))
        return 3;
    Window root = DefaultRootWindow(d);
    size_t n = (size_t)w * h;
    const char *format = getenv("CRANOS_XRGB");
    int native = format && !strcmp(format, "1");
    uint32_t *last = calloc(n, sizeof(*last));
    uint32_t *rgba = native ? NULL : calloc(n, sizeof(*rgba));
    if (!last || (!native && !rgba))
        return 4;
    unsigned char keys[256] = {0};
    int pressed = 0;
    int damage_event, damage_error;
    Damage damage = XDamageQueryExtension(d, &damage_event, &damage_error)
        ? XDamageCreate(d, root, XDamageReportNonEmpty) : None;
    int started = 0, dirty = 1;
    unsigned idle = 0;
    for (;;) {
        // Keep polling input when the display is idle. A periodic refresh
        // covers servers that omit notifications for child windows.
        if (!damage || !started || ++idle >= 30)
            dirty = 1;
        while (XPending(d)) {
            XEvent ev;
            XNextEvent(d, &ev);
            if (damage && ev.type == damage_event + XDamageNotify)
                dirty = 1;
        }
        // Keep damage pending until we actually sample the latest frame.
        if (dirty && (!started || !mirror.interval || mirror_ready(&mirror, probe_clock()))) {
            if (mirror.streaming)
                mirror_presented(&mirror, probe_clock());
            dirty = 0;
            idle = 0;
            if (damage)
                XDamageSubtract(d, damage, None, None);
            uint64_t begin = probe.press ? probe_clock() : 0;
            XImage *x = XGetImage(d, root, 0, 0, w, h, AllPlanes, ZPixmap);
            if (!x || x->bits_per_pixel != 32 || x->bytes_per_line != (int)w * 4 ||
                x->red_mask != 0xff0000 || x->green_mask != 0xff00 ||
                x->blue_mask != 0xff || x->byte_order != LSBFirst)
                return 5;
            uint64_t copied = probe.press ? probe_clock() : 0;
            const uint32_t *src = (const uint32_t *)x->data;
            if (!started) {
                for (size_t i = 0; i < n && !started; ++i)
                    started = (src[i] & 0xffffff) != 0;
            }
            if (started && memcmp(src, last, n * 4)) {
                memcpy(last, src, n * 4);
                if (!native) {
                    for (size_t i = 0; i < n; ++i)
                        rgba[i] = 0xff000000 | (src[i] & 0xff) << 16 |
                                  (src[i] & 0xff00) | ((src[i] >> 16) & 0xff);
                }
                // XGetImage is synchronous. The request begins both the
                // producer observation and readback phases on this path.
                if (probe_frame(&probe, src, begin, begin, copied, call) < 0)
                    return 7;
                if (call(native ? 0xc4a00008 : 0xc4a00004, (uintptr_t)(native ? src : rgba),
                         ((uint64_t)w << 32) | h, w * 4))
                    return 6;
            }
            XDestroyImage(x);
        }
        if (!started)
            usleep(50000);
        XFlush(d);
        for (;;) {
            uint64_t e = call(0xc4a00002, 0, 0, 0);
            if (!e) {
                // The host can pause the whole vCPU on an empty poll.
                // Sleep inside Linux too so another guest thread can run
                // before the next poll, even on a single vCPU.
                usleep(1000);
                break;
            }
            if (mirror.interval)
                mirror_input(&mirror, probe_clock());
            probe_event(&probe, e, last);
            unsigned a = (e >> 24) & 0xffffff, b = e & 0xffffff;
            switch (e >> 48) {
            case 1:
                if (a < w && b < h)
                    XTestFakeMotionEvent(d, 0, (int)a, (int)b, 0);
                break;
            case 2:
                if (a == 272)
                    XTestFakeButtonEvent(d, 1, pressed = !!b, 0);
                break;
            case 3:
                if (a < 248)
                    XTestFakeKeyEvent(d, a + 8, keys[a + 8] = !!b, 0);
                break;
            case 4:
                if (a >= 4 && a <= 7 && b <= 32) {
                    for (unsigned i = 0; i < b; ++i) {
                        XTestFakeButtonEvent(d, a, True, 0);
                        XTestFakeButtonEvent(d, a, False, 0);
                    }
                }
                break;
            case 6:
                if (!a) {
                    if (pressed)
                        XTestFakeButtonEvent(d, 1, 0, 0);
                    pressed = 0;
                    for (int i = 8; i < 256; ++i)
                        if (keys[i])
                            XTestFakeKeyEvent(d, i, keys[i] = 0, 0);
                }
            }
            XFlush(d);
            probe_flush(&probe);
        }
    }
}
