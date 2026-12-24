/* An X11 program for test_x11_window_boot.py. Its window fills the display with black and white
 * columns, each one pixel wide. A red box in the last rows moves all the time. */
#include <X11/Xlib.h>
#include <unistd.h>

int main(void) {
    Display *d = XOpenDisplay(NULL);
    if (!d)
        return 1;
    int w = DisplayWidth(d, 0), h = DisplayHeight(d, 0);
    Window window = XCreateSimpleWindow(d, DefaultRootWindow(d), 0, 0, (unsigned)w, (unsigned)h, 0, 0, 0);
    XStoreName(d, window, "Columns");
    XSelectInput(d, window, ExposureMask | StructureNotifyMask);
    XMapWindow(d, window);
    GC gc = XCreateGC(d, window, 0, NULL);
    for (int step = 0;; ++step) {
        int all = step == 0;
        while (XPending(d)) {
            XEvent event;
            XNextEvent(d, &event);
            if (event.type == ConfigureNotify &&
                (event.xconfigure.width != w || event.xconfigure.height != h)) {
                w = event.xconfigure.width;
                h = event.xconfigure.height;
                all = 1;
            }
            all |= event.type == Expose;
        }
        if (all) {
            XSetForeground(d, gc, 0);
            XFillRectangle(d, window, gc, 0, 0, (unsigned)w, (unsigned)h);
            XSetForeground(d, gc, 0xffffff);
            for (int x = 1; x < w; x += 2)
                XDrawLine(d, window, gc, x, 0, x, h > 60 ? h - 61 : h - 1);
        }
        if (w > 60 && h > 60) {
            XSetForeground(d, gc, 0);
            XFillRectangle(d, window, gc, 0, h - 60, (unsigned)w, 60);
            XSetForeground(d, gc, 0xff0000);
            XFillRectangle(d, window, gc, (step * 8) % (w - 60), h - 60, 60, 60);
        }
        XFlush(d);
        usleep(50000);
    }
}
