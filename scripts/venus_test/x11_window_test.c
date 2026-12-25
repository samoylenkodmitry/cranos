// Run on a private Xvfb. A client destroys its window while the real bridge
// reads the window list. The bridge must keep the session alive. Then the host
// asks for the next window.
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <assert.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
static Status query_tree(Display *, Window, Window *, Window *, Window **, unsigned *);
#define CRANOS_X11_CALL_TEST
#define XQueryTree query_tree
#include "../linux_app/x11.c"
#undef XQueryTree

static Display *client;
static Window stable, victim;
static unsigned scans, lost_before_attributes;
static uint64_t reported_windows, reported_flags;
static Window covered, cover;
static unsigned keycode;
static unsigned switches;
static uint64_t next_event;
static unsigned answers;
// Two more programs. One of them takes no close request. The other one has a hidden window that takes it.
static Display *silent, *hidden;
static int silent_ended;

static Window window(int x) {
    Window w = XCreateSimpleWindow(client, DefaultRootWindow(client), x, 0, 100, 100, 0, 0, 0x1122cc);
    XMapWindow(client, w);
    XSync(client, False);
    return w;
}

static Window window_of(Display *d, int mapped, int asks) {
    Window w = XCreateSimpleWindow(d, DefaultRootWindow(d), 0, 0, 100, 100, 0, 0, 0x44aa22);
    Atom close = XInternAtom(d, "WM_DELETE_WINDOW", False);
    if (asks)
        XSetWMProtocols(d, w, &close, 1);
    if (mapped)
        XMapWindow(d, w);
    XSync(d, False);
    return w;
}

// The desktop asks if the programs still answer. `covered` does not know the message, so it counts as
// answering. `cover` answers two questions late, with the event masks of the standard and then with those of
// Qt. It ends without an answer to the third one.
static int ping_step(void) {
    static unsigned polls, questions;
    const uint64_t ask = 9ULL << 48 | 2ULL << 24;
    Atom ping = XInternAtom(client, "_NET_WM_PING", False);
    XEvent ev;
    if (!questions) {
        XSetWMProtocols(client, cover, &ping, 1);
        XSync(client, False);
    } else if (++polls < 60) {
        assert(answers == questions - 1);
        return 0;
    } else if (polls == 60) {
        assert(XCheckTypedEvent(client, ClientMessage, &ev) && ev.xclient.window == cover);
        assert((Atom)ev.xclient.data.l[0] == ping && (Window)ev.xclient.data.l[2] == cover);
        assert(!XCheckTypedEvent(client, ClientMessage, &ev));
        if (questions < 3) {
            ev.xclient.window = DefaultRootWindow(client);
            long mask = questions == 1 ? SubstructureNotifyMask : StructureNotifyMask;
            XSendEvent(client, ev.xclient.window, False, mask | SubstructureRedirectMask, &ev);
        } else {
            XDestroyWindow(client, cover);
        }
        // The test sees its own answer too.
        XSync(client, True);
        return 0;
    } else if (answers < questions) {
        assert(polls < 200);
        return 0;
    }
    if (questions == 3) {
        puts("PASS the bridge knows when all programs answer");
        return -1;
    }
    polls = 0;
    ++questions;
    next_event = ask;
    return 1;
}

// Xlib ends the program after this function. The test goes on.
static jmp_buf after_end;
static int connection_ended(Display *d) {
    assert(d == silent);
    silent_ended = 1;
    longjmp(after_end, 1);
}

static int goes_on(Display *d) {
    if (!setjmp(after_end))
        XSync(d, True);
    return !silent_ended;
}

static void destroy(void) {
    XDestroyWindow(client, victim);
    XSync(client, False);
    victim = None;
}

static Status query_tree(Display *d, Window root, Window *r, Window *p, Window **children, unsigned *n) {
    // Check the host's last observation before the next scan creates a new window.
    if (scans != 0 && !answers) {
        assert(reported_windows == (scans == 2 ? 1u : 2u));
        assert(reported_flags == (SURFACE_META_ASKS | SURFACE_META_LAYOUTS | SURFACE_META_PINGS));
    }
    if (!victim)
        victim = window(100);
    Status ok = XQueryTree(d, root, r, p, children, n);
    if (++scans == 2) {
        destroy();
        ++lost_before_attributes;
    }
    return ok;
}

static Window top_window(void) {
    Window root, parent, *children, top;
    unsigned n;
    assert(XQueryTree(client, DefaultRootWindow(client), &root, &parent, &children, &n) && n);
    top = children[n - 1];
    XFree(children);
    return top;
}

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)stride;
    if (op == HC_SURFACE_META) {
        reported_windows = dims;
        reported_flags = ptr & ~SURFACE_META_ANSWERED;
        answers += (ptr & SURFACE_META_ANSWERED) != 0;
    }
    if (scans == 6) {
        assert(lost_before_attributes == 1);
        puts("PASS the number of windows after the end of a window during the lookup");
        XDestroyWindow(client, stable);
        XDestroyWindow(client, victim);
        covered = window(0);
        cover = window(0);
        // The last pointer position is outside the lower window.
        XMoveWindow(client, cover, 50, 0);
        XSelectInput(client, covered, KeyPressMask);
        XSelectInput(client, cover, KeyPressMask);
        XWarpPointer(client, None, cover, 0, 0, 0, 0, 90, 50);
        keycode = XKeysymToKeycode(client, XK_a);
        XSync(client, False);
        assert(top_window() == cover);
        ++scans;
    }
    // Every event poll sends one "Next Window".
    if (scans > 6 && op == 0xc4a00002ULL) {
        XSync(client, False);
        if (switches && switches < 3) {
            Window top = switches & 1 ? covered : cover;
            XEvent key;
            assert(top_window() == top);
            XTestFakeKeyEvent(client, keycode, True, 0);
            XTestFakeKeyEvent(client, keycode, False, 0);
            XSync(client, False);
            assert(XCheckTypedEvent(client, KeyPress, &key) && key.xkey.window == top);
        }
        if (switches == 2) {
            puts("PASS the next window comes to the top and gets the keys");
            // A window manager lists its windows. It gets a request instead.
            Window list[2] = {covered, cover};
            XSelectInput(client, DefaultRootWindow(client), SubstructureNotifyMask);
            XChangeProperty(client, DefaultRootWindow(client),
                            XInternAtom(client, "_NET_CLIENT_LIST_STACKING", False), XA_WINDOW, 32,
                            PropModeReplace, (const unsigned char *)list, 2);
            XSync(client, False);
        }
        XEvent ev;
        if (switches == 3) {
            assert(XCheckTypedEvent(client, ClientMessage, &ev));
            assert(ev.xclient.window == covered && ev.xclient.data.l[0] == 2);
            assert(ev.xclient.message_type == XInternAtom(client, "_NET_ACTIVE_WINDOW", False));
            puts("PASS the window manager gets the request for the lowest window");
            // This program reads the close request of one of its two windows only.
            XDeleteProperty(client, DefaultRootWindow(client),
                            XInternAtom(client, "_NET_CLIENT_LIST_STACKING", False));
            Atom close = XInternAtom(client, "WM_DELETE_WINDOW", False);
            XSetWMProtocols(client, cover, &close, 1);
            XSync(client, False);
            XSetIOErrorHandler(connection_ended);
            silent = XOpenDisplay(NULL);
            hidden = XOpenDisplay(NULL);
            assert(silent && hidden);
            window_of(silent, 1, 0);
            window_of(silent, 1, 0);
            window_of(hidden, 1, 0);
            window_of(hidden, 0, 1);
            ++switches;
            return 9ULL << 48;
        }
        if (switches == 4) {
            assert(XCheckTypedEvent(client, ClientMessage, &ev));
            assert(ev.xclient.window == cover);
            assert(ev.xclient.message_type == XInternAtom(client, "WM_PROTOCOLS", False));
            assert((Atom)ev.xclient.data.l[0] == XInternAtom(client, "WM_DELETE_WINDOW", False));
            assert(!XCheckTypedEvent(client, ClientMessage, &ev));
            XWindowAttributes still;
            assert(XGetWindowAttributes(client, covered, &still) && still.map_state == IsViewable);
            puts("PASS a close request goes to each window that takes it");
            assert(goes_on(hidden));
            assert(!goes_on(silent));
            puts("PASS a program ends when none of its windows takes the close request");
            XCloseDisplay(hidden);
            ++switches;
        }
        if (switches == 5) {
            int step = ping_step();
            if (step >= 0)
                return step ? next_event : 0;
            XDestroyWindow(client, covered);
            XSync(client, False);
            ++switches;
        }
        if (switches == 6) {
            // The bridge reads the window list from time to time.
            static Window splash;
            if (reported_windows || !(reported_flags & SURFACE_META_BARE) != !splash)
                return 0;
            if (!splash) {
                puts("PASS a program without a window is known to the host");
                XSetWindowAttributes own = {.override_redirect = True};
                splash = XCreateWindow(client, DefaultRootWindow(client), 0, 0, 100, 100, 0, CopyFromParent, InputOutput,
                                       CopyFromParent, CWOverrideRedirect, &own);
                XMapWindow(client, splash);
                XSync(client, False);
                return 0;
            }
            puts("PASS a window without a frame is known to the host");
            FILE *owners = fopen("/tmp/cranos-window-owners", "r");
            int owner = 0, found = 0;
            while (owners && fscanf(owners, "%d", &owner) == 1)
                found |= owner == getpid();
            assert(found);
            fclose(owners);
            puts("PASS the session knows the process of a window");
            return 9ULL << 48 | 1ULL << 24;
        }
        ++switches;
        return 8ULL << 48 | 1;
    }
    return 0;
}

int main(void) {
    (void)unlink("/tmp/cranos-window-owners");
    client = XOpenDisplay(NULL);
    assert(client);
    stable = window(0);
    assert(stable);
    // A window manager places the windows. The bridge then reads the window list for the host only.
    XChangeProperty(client, DefaultRootWindow(client), XInternAtom(client, "_NET_SUPPORTING_WM_CHECK", False),
                    XA_WINDOW, 32, PropModeReplace, (const unsigned char *)&stable, 1);
    XSync(client, False);
    // No session listens here, so the last event ends the bridge.
    int status = run_x11(NULL, NULL);
    assert(!status && switches == 6);
    return status;
}
