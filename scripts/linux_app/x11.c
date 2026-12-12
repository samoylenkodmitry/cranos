// Copy an X11 root window into the CranOS guest surface. Run in the Linux guest only.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/XTest.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(ptr), "c"(dims), "d"(stride) : "memory");
    return op;
}

int main(void) {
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
    Window root = DefaultRootWindow(d);
    size_t n = (size_t)w * h;
    uint32_t *rgba = calloc(n, 4);
    if (!rgba)
        return 4;
    unsigned char keys[256] = {0};
    int pressed = 0;
    // Xvfb emits a blank desktop before its first client maps a window.
    int started = 0;
    for (;;) {
        XImage *x = XGetImage(d, root, 0, 0, w, h, AllPlanes, ZPixmap);
        if (!x || x->bits_per_pixel != 32 || x->bytes_per_line != (int)w * 4 ||
            x->red_mask != 0xff0000 || x->blue_mask != 0xff || x->byte_order != LSBFirst)
            return 5;
        uint32_t *src = (uint32_t *)x->data;
        int changed = 0;
        for (size_t i = 0; i < n; ++i) {
            uint32_t word =
                0xff000000 | (src[i] & 0xff) << 16 | (src[i] & 0xff00) | ((src[i] >> 16) & 0xff);
            started |= word != 0xff000000;
            changed |= word != rgba[i];
            rgba[i] = word;
        }
        XDestroyImage(x);
        if (started && changed && call(0xc4a00004, (uintptr_t)rgba, ((uint64_t)w << 32) | h, w * 4))
            return 6;
        XFlush(d);
        for (;;) {
            uint64_t e = call(0xc4a00002, 0, 0, 0);
            if (!e)
                break;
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
        }
    }
}
