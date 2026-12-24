/* An X11 window of one colour. Each key takes the next colour. The argument is the first colour. */
#include <X11/Xlib.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    static const unsigned long colours[] = {0xff0000, 0x00ff00, 0x0000ff, 0xffff00, 0x00ffff, 0xff00ff};
    unsigned at = argc > 1 ? (unsigned)atoi(argv[1]) : 0;
    Display *d = XOpenDisplay(NULL);
    if (!d)
        return 1;
    Window window = XCreateSimpleWindow(d, DefaultRootWindow(d), 0, 0, (unsigned)DisplayWidth(d, 0),
                                        (unsigned)DisplayHeight(d, 0), 0, 0, colours[at % 6]);
    Atom close = XInternAtom(d, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(d, window, &close, 1);
    XSelectInput(d, window, KeyPressMask);
    XMapWindow(d, window);
    for (;;) {
        XEvent event;
        XNextEvent(d, &event);
        if (event.type == ClientMessage && (Atom)event.xclient.data.l[0] == close)
            return 0;
        if (event.type != KeyPress)
            continue;
        XSetWindowBackground(d, window, colours[++at % 6]);
        XClearWindow(d, window);
    }
}
