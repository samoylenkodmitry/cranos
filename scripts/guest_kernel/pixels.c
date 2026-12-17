// KVM observer at the X11 bridge boundary. The guest browser must paint
// both colors from the local page. A process, window or splash is insufficient.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#ifdef PROBE_AUDIO
#include <X11/extensions/XTest.h>
#endif
#include <stdio.h>
#include <unistd.h>

int main(void) {
    Display *d = XOpenDisplay(NULL);
    if (!d || getuid() != 1000) return 1;
    unsigned seen = 0;
    for (int i = 0; i < 2500; ++i) {
        XImage *p = XGetImage(d, DefaultRootWindow(d), 560, 350, 8, 1, AllPlanes, ZPixmap);
        if (!p) return 1;
        unsigned long color = XGetPixel(p, 0, 0);
        for (int x = 1; x < 8; ++x)
            if (XGetPixel(p, x, 0) != color) color = 0;
        XDestroyImage(p);
        unsigned hit = color == 0x12ab34 ? 1 : color == 0xd77a31 ? 2 : 0;
        if (hit && !seen) {
            puts("PROBE-PAINT");
            fflush(stdout);
        }
        seen |= hit;
        if (seen == 3) {
            puts("PROBE-CHANGED");
#ifdef PROBE_AUDIO
            fflush(stdout);
            // Trigger Web Audio through a real input event. The browser keeps
            // the normal autoplay and sandbox settings.
            XTestFakeMotionEvent(d, 0, 450, 380, CurrentTime);
            XTestFakeButtonEvent(d, 1, True, CurrentTime);
            XTestFakeButtonEvent(d, 1, False, CurrentTime);
            XSync(d, False);
            for (;;) pause();
#endif
            return 0;
        }
        usleep(10000);
    }
    return 1;
}
