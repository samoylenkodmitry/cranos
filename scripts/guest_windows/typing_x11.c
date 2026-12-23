/* An X11 window that writes the typed text to its output. It takes the whole display. */
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <locale.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    char text[80] = "";
    setlocale(LC_ALL, "C.UTF-8");
    Display *display = XOpenDisplay(NULL);
    if (!display)
        return 1;
    int screen = DefaultScreen(display);
    Window window = XCreateSimpleWindow(display, RootWindow(display, screen), 0, 0,
                                        (unsigned)DisplayWidth(display, screen),
                                        (unsigned)DisplayHeight(display, screen), 0, 0, 0x2f6fde);
    XSelectInput(display, window, KeyPressMask | ExposureMask);
    XMapWindow(display, window);
    XIM method = XOpenIM(display, NULL, NULL, NULL);
    XIC input = method ? XCreateIC(method, XNInputStyle, XIMPreeditNothing | XIMStatusNothing,
                                   XNClientWindow, window, NULL) : NULL;
    if (!input)
        return 2;
    for (;;) {
        XEvent event;
        XNextEvent(display, &event);
        if (event.type == Expose && !text[0]) {
            XSetInputFocus(display, window, RevertToParent, CurrentTime);
            XSetICFocus(input);
            puts("ready");
            fflush(stdout);
        }
        if (XFilterEvent(&event, None) || event.type != KeyPress)
            continue;
        char letter[16] = "";
        KeySym key = NoSymbol;
        int n = Xutf8LookupString(input, &event.xkey, letter, sizeof letter - 1, &key, NULL);
        size_t used = strlen(text);
        if (key == XK_Escape)
            text[0] = 0;
        else if (event.xkey.state & ControlMask)
            snprintf(text + used, sizeof text - used, "^%s", XKeysymToString(key));
        else if (n > 0)
            snprintf(text + used, sizeof text - used, "%.*s", n, letter);
        else
            continue;
        puts(text);
        fflush(stdout);
    }
}
