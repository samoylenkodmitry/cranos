/*
 * The window in front on an X11 display without a window manager. Only this window gets the keys. The
 * programs of a container share the display, and each program can call XSetInputFocus at any time. So
 * the bridge gives the keyboard away itself, as a window manager does it:
 * - A new program window comes to the front. So does a window that its program raises.
 * - A click brings the window below the pointer to the front.
 * - The person can choose a program in the dock or in the launcher.
 * - A dialog stays above its program window. It gets the keys only when its program is in front.
 * - After the end of a window the keys go to the window that had them before it.
 * The X server is locked from the look at the windows until the key is delivered. No other program can
 * take the keyboard in this time.
 *
 * This part has its own connection and its own events. Never use the other connection of the bridge
 * between front_lock() and front_unlock(), because the server does not answer it.
 */
#ifndef CRANOS_X11_FRONT_H
#define CRANOS_X11_FRONT_H

#include "x11_process.h"

#define FRONT_WINDOWS 64
// A program that takes the keyboard again and again must not keep the processor busy.
#define FRONT_REPAIR_MS 100

struct front_window {
    Window win;
    int owner; // the index of the window of this dialog, or -1
    int main;  // the index of the program window
    int depth; // the number of owners
    int other; // a splash screen or a panel keeps its own place
};

struct x11_front {
    Display *d;
    Window root;
    Window active; // gets the keys
    Window main;   // the program window of `active`
    unsigned launch; // the program of `main`, or 0 when nobody knows it
    Window opened[FRONT_WINDOWS];
    unsigned opened_count;
    int managed; // a window manager does all of this
    int changed, lost;
    uint64_t repaired_ms;
    unsigned char down[256]; // the keys that the person holds
};

static void front_forget(struct x11_front *f, Window w) {
    unsigned kept = 0;
    for (unsigned i = 0; i < f->opened_count; ++i)
        if (f->opened[i] != w)
            f->opened[kept++] = f->opened[i];
    f->opened_count = kept;
}

static int front_opened(const struct x11_front *f, Window w) {
    for (unsigned i = 0; i < f->opened_count; ++i)
        if (f->opened[i] == w)
            return (int)i + 1;
    return 0;
}

static void front_read_events(struct x11_front *f) {
    while (XEventsQueued(f->d, QueuedAfterReading)) {
        XEvent ev;
        XNextEvent(f->d, &ev);
        switch (ev.type) {
        case MapNotify:
            if (ev.xmap.override_redirect)
                break;
            front_forget(f, ev.xmap.window);
            if (f->opened_count == FRONT_WINDOWS)
                front_forget(f, f->opened[0]);
            f->opened[f->opened_count++] = ev.xmap.window;
            f->changed = 1;
            break;
        case UnmapNotify:
        case DestroyNotify: {
            // The next program can get the same window ID.
            Window w = ev.type == UnmapNotify ? ev.xunmap.window : ev.xdestroywindow.window;
            front_forget(f, w);
            if (f->active == w)
                f->active = None;
            if (f->main == w)
                f->main = None, f->launch = 0;
            f->changed = 1;
            break;
        }
        case ConfigureNotify:
            f->changed |= !ev.xconfigure.override_redirect;
            break;
        case ReparentNotify:
        case CirculateNotify:
            f->changed = 1;
            break;
        case FocusOut:
            // A menu can hold the keyboard for a moment. A program can also give it to a part of its window.
            if (ev.xfocus.window == f->active && ev.xfocus.detail != NotifyInferior &&
                ev.xfocus.mode != NotifyGrab && ev.xfocus.mode != NotifyUngrab)
                f->lost = 1;
            break;
        }
    }
}

static void front_lock(struct x11_front *f) {
    XGrabServer(f->d);
    XSync(f->d, False);
    front_read_events(f);
}

static void front_unlock(struct x11_front *f) {
    XUngrabServer(f->d);
    XFlush(f->d);
}

// Reads the windows from the top to the bottom.
static int front_windows(struct x11_front *f, struct front_window *list) {
    Display *d = f->d;
    Window r, p, *children = NULL, owners[FRONT_WINDOWS];
    unsigned n = 0;
    int count = 0, mains = 0;
    if (!XQueryTree(d, f->root, &r, &p, &children, &n))
        return 0;
    while (n-- && count < FRONT_WINDOWS) {
        XWindowAttributes at;
        if (!XGetWindowAttributes(d, children[n], &at) || !is_app_window(&at))
            continue;
        int main = is_main_window(d, children[n]);
        owners[count] = None;
        int dialog = !main && is_dialog_window(d, children[n], f->root, &owners[count]);
        list[count] = (struct front_window){children[n], dialog ? -2 : -1, count, 0, !main && !dialog};
        mains += main;
        ++count;
    }
    if (children)
        XFree(children);
    for (int i = 0; i < count; ++i) {
        if (list[i].owner != -2)
            continue;
        list[i].owner = -1;
        for (int j = 0; j < count && list[i].owner < 0; ++j)
            if (j != i && owners[i] != None && list[j].win == owners[i])
                list[i].owner = j;
        // Without its owner a dialog belongs to a window of the same program.
        Window leader = list[i].owner < 0 ? window_leader(d, list[i].win) : None;
        for (int j = 0; j < count && list[i].owner < 0; ++j)
            if (leader != None && is_main_window(d, list[j].win) && window_leader(d, list[j].win) == leader)
                list[i].owner = j;
        for (int j = 0; j < count && list[i].owner < 0; ++j)
            if (same_program(d, list[i].win, list[j].win) && is_main_window(d, list[j].win))
                list[i].owner = j;
        // A splash screen with a dialog is a program window too.
        int opens = list[i].owner < 0 || list[list[i].owner].other;
        if (list[i].owner >= 0)
            list[list[i].owner].other = 0;
        mains += opens;
    }
    for (int i = 0; i < count; ++i) {
        if (!mains)
            list[i].other = 0;
        while (list[list[i].main].owner >= 0 && list[i].depth < count) {
            list[i].main = list[list[i].main].owner;
            ++list[i].depth;
        }
        // Two dialogs can name each other as their owner.
        if (list[i].depth == count)
            list[i].main = i, list[i].owner = -1, list[i].depth = 0;
    }
    return count;
}

static int front_find(const struct front_window *list, int count, Window w) {
    for (int i = 0; w != None && i < count; ++i)
        if (list[i].win == w)
            return i;
    return -1;
}

static int front_has_atom(Display *d, Window w, const char *property, const char *value) {
    Atom type = None, want = XInternAtom(d, value, False);
    int format = 0, found = 0;
    unsigned long count = 0, rest = 0;
    unsigned char *data = NULL;
    XGetWindowProperty(d, w, XInternAtom(d, property, False), 0, 64, False, XA_ATOM, &type, &format, &count, &rest, &data);
    for (unsigned long i = 0; data && format == 32 && i < count; ++i)
        found |= ((Atom *)data)[i] == want;
    if (data)
        XFree(data);
    return found;
}

// A clock or another window without an input field can refuse the keyboard.
static int front_takes_keys(Display *d, Window w) {
    XWMHints *hints = XGetWMHints(d, w);
    int refuses = hints && (hints->flags & InputHint) && !hints->input;
    if (hints)
        XFree(hints);
    return !refuses || front_has_atom(d, w, "WM_PROTOCOLS", "WM_TAKE_FOCUS");
}

static int front_belongs_to(const struct front_window *list, int i, int owner) {
    while (i >= 0 && i != owner)
        i = list[i].owner;
    return i == owner;
}

// Returns the window for the keys in the program of `main`, or -1. `order` has the windows of this program first.
static int front_choose(struct x11_front *f, const struct front_window *list, int count, const int *order, int used,
                        int main, int wanted) {
    int choice = -1, now = front_find(list, count, f->active);
    for (int i = 0; i < used && choice < 0; ++i)
        if (list[order[i]].main == main && list[order[i]].owner >= 0 && front_opened(f, list[order[i]].win) &&
            front_takes_keys(f->d, list[order[i]].win))
            choice = order[i];
    if (choice < 0 && wanted >= 0 && front_takes_keys(f->d, list[wanted].win))
        choice = wanted;
    if (choice < 0 && now >= 0 && (list[now].main == main || (list[now].other && f->main == list[main].win)))
        choice = now;
    for (int i = 0; i < used; ++i) {
        if (list[order[i]].main != main)
            continue;
        // A program with an open modal dialog waits for this dialog.
        int modal = list[order[i]].owner >= 0 && (choice < 0 || !front_belongs_to(list, choice, order[i])) &&
                    front_has_atom(f->d, list[order[i]].win, "_NET_WM_STATE", "_NET_WM_STATE_MODAL");
        if ((modal || choice < 0) && front_takes_keys(f->d, list[order[i]].win)) {
            choice = order[i];
            if (modal)
                break;
        }
    }
    return choice;
}

// Returns true when the window with the keyboard is `active`, a part of it or a menu of its program.
static int front_has_keyboard(struct x11_front *f) {
    Window focus = None;
    int revert;
    XGetInputFocus(f->d, &focus, &revert);
    if (focus == f->active)
        return 1;
    if (focus == None || focus == PointerRoot || focus == f->root || f->active == None)
        return 0;
    for (;;) {
        Window r, parent = None, *children = NULL;
        unsigned n;
        if (!XQueryTree(f->d, focus, &r, &parent, &children, &n))
            return 0;
        if (children)
            XFree(children);
        if (parent == None || parent == f->root)
            break;
        focus = parent;
    }
    XWindowAttributes at;
    return focus == f->active || (same_program(f->d, focus, f->active) && XGetWindowAttributes(f->d, focus, &at) &&
                                  at.override_redirect);
}

static void front_give_keyboard(struct x11_front *f) {
    if (front_has_keyboard(f))
        return;
    // The end of this window must not give the keys to a window below the pointer.
    XSetInputFocus(f->d, f->active, RevertToNone, CurrentTime);
    if (f->active == None || !front_has_atom(f->d, f->active, "WM_PROTOCOLS", "WM_TAKE_FOCUS"))
        return;
    XEvent ev = {.xclient = {.type = ClientMessage, .window = f->active, .format = 32}};
    ev.xclient.message_type = XInternAtom(f->d, "WM_PROTOCOLS", False);
    ev.xclient.data.l[0] = (long)XInternAtom(f->d, "WM_TAKE_FOCUS", False);
    ev.xclient.data.l[1] = CurrentTime;
    XSendEvent(f->d, f->active, False, NoEventMask, &ev);
}

// The X server repeats a held key. The repeats must not go on in another window. The person can still
// hold a modifier key and click.
static void front_release_keys(struct x11_front *f) {
    for (unsigned code = 8; code < 256; ++code) {
        if (!f->down[code] || IsModifierKey(XkbKeycodeToKeysym(f->d, (KeyCode)code, 0, 0)))
            continue;
        f->down[code] = 0;
        XTestFakeKeyEvent(f->d, code, False, 0);
    }
}

static int front_is_managed(struct x11_front *f) {
    XWindowAttributes at;
    return has_property(f->d, f->root, "_NET_SUPPORTING_WM_CHECK", NULL) ||
           !XGetWindowAttributes(f->d, f->root, &at) || (at.all_event_masks & SubstructureRedirectMask);
}

// Brings the windows into their order and gives the keyboard to the window in front. The person can want
// another window: `wanted`, or the next one with `next`. The server is locked.
static void front_arrange(struct x11_front *f, Window wanted, int next) {
    f->changed = f->lost = 0;
    f->managed = front_is_managed(f);
    if (f->managed)
        return;
    struct front_window list[FRONT_WINDOWS];
    int count = front_windows(f, list), order[FRONT_WINDOWS], main = -1, lowest = -1, last = 0;
    for (int i = 0; i < count; ++i) {
        if (list[i].owner >= 0 || list[i].other)
            continue;
        if (main < 0)
            main = i;
        // The last one of several new windows.
        if (front_opened(f, list[i].win) > last) {
            last = front_opened(f, list[i].win);
            main = i;
        }
        lowest = i;
    }
    int want = front_find(list, count, wanted);
    if (next && lowest != main) {
        main = lowest;
    } else if (next && main >= 0) {
        // One program only. Its windows take turns.
        int now = front_find(list, count, f->active);
        for (int i = 1; i < count && want < 0; ++i)
            if (list[(now + i) % count].main == main && front_takes_keys(f->d, list[(now + i) % count].win))
                want = (now + i) % count;
    }
    if (want >= 0 && !list[want].other)
        main = list[want].main;
    // The program in front comes first. A dialog stays above its owner.
    Window windows[FRONT_WINDOWS];
    int used = 0, moves = 0, at = 0, movable[FRONT_WINDOWS];
    for (int g = -1; main >= 0 && g < count; ++g) {
        int group = g < 0 ? main : g;
        if ((g == main) || list[group].owner >= 0 || list[group].other)
            continue;
        for (int depth = count; depth >= 0; --depth)
            for (int i = 0; i < count; ++i)
                if (list[i].main == group && list[i].depth == depth && !list[i].other)
                    order[used++] = i;
    }
    for (int i = 0; i < count; ++i)
        if (!list[i].other)
            movable[at++] = i;
    for (int i = 0; i < used; ++i) {
        windows[i] = list[order[i]].win;
        moves |= order[i] != movable[i];
    }
    int choice = main < 0 ? -1 : front_choose(f, list, count, order, used, main, want);
    if (moves)
        XRestackWindows(f->d, windows, used);
    Window active = choice < 0 ? None : list[choice].win;
    if (active != f->active) {
        front_release_keys(f);
        if (f->active != None)
            XSelectInput(f->d, f->active, NoEventMask);
        if (active != None)
            XSelectInput(f->d, active, FocusChangeMask);
        f->active = active;
    }
    Window before = f->main;
    f->main = main < 0 ? None : list[main].win;
    if (f->main != before)
        f->launch = f->main == None ? 0 : launch_of_process(x11_window_process(f->d, f->main));
    f->opened_count = 0;
    if (main >= 0) {
        front_give_keyboard(f);
        return;
    }
    // A program without a window of its own can still show a menu.
    Window focus;
    int revert;
    XGetInputFocus(f->d, &focus, &revert);
    if (focus == None)
        XSetInputFocus(f->d, PointerRoot, RevertToPointerRoot, CurrentTime);
}

static int front_open(struct x11_front *f) {
    memset(f, 0, sizeof(*f));
    f->d = XOpenDisplay(NULL);
    if (!f->d)
        return 0;
    f->root = DefaultRootWindow(f->d);
    XSelectInput(f->d, f->root, SubstructureNotifyMask);
    f->changed = 1;
    return 1;
}

// Call this in each round of the bridge.
static void front_tick(struct x11_front *f, uint64_t now_ms) {
    front_read_events(f);
    if (f->managed && !f->changed)
        return;
    if (!f->changed && !(f->lost && now_ms - f->repaired_ms >= FRONT_REPAIR_MS))
        return;
    f->repaired_ms = now_ms;
    front_lock(f);
    front_arrange(f, None, 0);
    front_unlock(f);
}

static void front_key(struct x11_front *f, unsigned code, int down) {
    front_lock(f);
    if (f->changed || (!f->managed && (f->lost || !front_has_keyboard(f))))
        front_arrange(f, None, 0);
    f->down[code] = (unsigned char)down;
    XTestFakeKeyEvent(f->d, code, down, 0);
    front_unlock(f);
}

static void front_press(struct x11_front *f, unsigned button) {
    front_lock(f);
    Window r, below = None;
    int x, y, wx, wy;
    unsigned mask;
    XWindowAttributes at;
    if (!f->managed && XQueryPointer(f->d, f->root, &r, &below, &x, &y, &wx, &wy, &mask) && below != None &&
        below != f->active && XGetWindowAttributes(f->d, below, &at) && is_app_window(&at))
        front_arrange(f, below, 0);
    XTestFakeButtonEvent(f->d, button, True, 0);
    front_unlock(f);
}

// Brings the last used window of a program to the front. A program without a window stays as it is, because its
// first window comes to the front itself.
static void front_show(struct x11_front *f, unsigned launch, unsigned first) {
    front_lock(f);
    struct front_window list[FRONT_WINDOWS];
    int count = f->managed ? 0 : front_windows(f, list);
    for (int i = 0; i < count; ++i) {
        if (!list[i].other && process_belongs_to(x11_window_process(f->d, list[i].win), launch, first)) {
            front_arrange(f, list[i].win, 0);
            break;
        }
    }
    front_unlock(f);
}

// Returns 0 when a window manager must do this.
static int front_next(struct x11_front *f) {
    front_lock(f);
    front_arrange(f, None, 1);
    front_unlock(f);
    return !f->managed;
}

#endif
