/* An X11 program for test_shared_keyboard_boot.py. Each of its windows takes the keyboard at its start and
 * writes its letters to NAME.keys or NAME.dialog.
 * t: take the keyboard again and again, also behind another program
 * d: open a dialog
 * x: end this window */
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>

static Display *display;
static Window program, dialog;

static Window open_window(Window owner, unsigned w, unsigned h, unsigned long color) {
    Window win = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, w, h, 0, 0, color);
    XSelectInput(display, win, KeyPressMask | StructureNotifyMask);
    if (owner)
        XSetTransientForHint(display, win, owner);
    XMapWindow(display, win);
    return win;
}

int main(int argc, char **argv) {
    if (argc != 3 || !(display = XOpenDisplay(NULL)))
        return 1;
    int takes = 0;
    program = open_window(None, 700, 500, strtoul(argv[2], NULL, 16));
    for (;;) {
        while (!XPending(display)) {
            struct pollfd events = {.fd = ConnectionNumber(display), .events = POLLIN};
            if (!poll(&events, 1, takes ? 5 : -1))
                XSetInputFocus(display, program, RevertToParent, CurrentTime);
        }
        XEvent ev;
        XNextEvent(display, &ev);
        if (ev.type == MapNotify)
            XSetInputFocus(display, ev.xmap.window, RevertToParent, CurrentTime);
        if (ev.type != KeyPress)
            continue;
        char letter = 0, name[80];
        if (XLookupString(&ev.xkey, &letter, 1, NULL, NULL) != 1)
            continue;
        snprintf(name, sizeof(name), "%s.%s", argv[1], ev.xkey.window == program ? "keys" : "dialog");
        FILE *file = fopen(name, "a");
        if (!file || fputc(letter, file) == EOF || fclose(file))
            return 2;
        takes |= letter == 't';
        if (letter == 'd')
            dialog = open_window(program, 300, 200, 0xe0c020);
        if (letter != 'x')
            continue;
        if (ev.xkey.window == program)
            return 0;
        XDestroyWindow(display, dialog);
    }
}
