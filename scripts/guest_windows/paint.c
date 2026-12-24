/* An X11 window of one colour. Each key takes the next colour. The first argument is the first colour.
 * With "mute" the program takes no close request. With "asks" only a second window takes it, and the
 * program stays open, as a program with a question does. With "behind" a question is in front of the
 * window, which takes no request before the question closes. With "first" the window opens after the
 * question. */
#include <X11/Xlib.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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
    int behind = argc > 2 && !strcmp(argv[2], "behind"), first = argc > 2 && !strcmp(argv[2], "first");
    if (!mute && !asks)
        XSetWMProtocols(d, window, &close, 1);
    XSelectInput(d, window, KeyPressMask);
    if (!first)
        XMapWindow(d, window);
    Window second = None;
    if (asks || behind || first) {
        second = XCreateSimpleWindow(d, DefaultRootWindow(d), 40, 40, 200, 100, 0, 0, 0xffffff);
        XSetWMProtocols(d, second, &close, 1);
        XMapWindow(d, second);
    }
    for (;;) {
        XEvent event;
        XNextEvent(d, &event);
        if (!asks && event.type == ClientMessage && (Atom)event.xclient.data.l[0] == close) {
            if (second == None)
                return 0;
            if (event.xclient.window == second) {
                XDestroyWindow(d, second);
                second = None;
                usleep(300000);
                XMapWindow(d, window);
            }
        }
        if (event.type != KeyPress)
            continue;
        XSetWindowBackground(d, window, colours[++at % 6]);
        XClearWindow(d, window);
    }
}
