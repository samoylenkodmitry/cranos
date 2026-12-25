/* An X11 window of one colour. Each key takes the next colour. The first argument is the first colour.
 * With "mute" the program takes no close request. With "asks" only a second window takes it, and the
 * program stays open, as a program with a question does. With "hides" a key takes the window away and
 * the program goes on. With "bare" the window has no frame, as a splash screen. */
#include <X11/Xlib.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    static const unsigned long colours[] = {0xff0000, 0x00ff00, 0x0000ff, 0xffff00, 0x00ffff, 0xff00ff};
    unsigned at = argc > 1 ? (unsigned)atoi(argv[1]) : 0;
    Display *d = XOpenDisplay(NULL);
    if (!d)
        return 1;
    Window window = XCreateSimpleWindow(d, DefaultRootWindow(d), 0, 0, (unsigned)DisplayWidth(d, 0),
                                        (unsigned)DisplayHeight(d, 0), 0, 0, colours[at % 6]);
    Atom close = XInternAtom(d, "WM_DELETE_WINDOW", False);
    int mute = argc > 2 && !strcmp(argv[2], "mute"), asks = argc > 2 && !strcmp(argv[2], "asks");
    int hides = argc > 2 && !strcmp(argv[2], "hides");
    if (argc > 2 && !strcmp(argv[2], "bare"))
        XChangeWindowAttributes(d, window, CWOverrideRedirect, &(XSetWindowAttributes){.override_redirect = True});
    if (!mute && !asks)
        XSetWMProtocols(d, window, &close, 1);
    XSelectInput(d, window, KeyPressMask);
    XMapWindow(d, window);
    if (asks) {
        Window second = XCreateSimpleWindow(d, DefaultRootWindow(d), 40, 40, 200, 100, 0, 0, 0xffffff);
        XSetWMProtocols(d, second, &close, 1);
        XMapWindow(d, second);
    }
    for (;;) {
        XEvent event;
        XNextEvent(d, &event);
        if (!asks && event.type == ClientMessage && (Atom)event.xclient.data.l[0] == close)
            return 0;
        if (event.type != KeyPress)
            continue;
        if (hides) {
            XUnmapWindow(d, window);
            continue;
        }
        XSetWindowBackground(d, window, colours[++at % 6]);
        XClearWindow(d, window);
    }
}
