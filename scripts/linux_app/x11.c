// Copy an X11 root window into the CranOS guest surface. Run in the Linux guest only.
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#include <X11/XKBlib.h>
#include <X11/extensions/XTest.h>
#include <X11/extensions/Xdamage.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "frame_probe.h"
#include "desktop_mirror.h"
#include "keyboard_event.h"
#include "session_end.h"

// The empty part of the display. It does not count as the first frame of an application.
#define BACKGROUND 0x1e1e20u

static int is_app_window(const XWindowAttributes *attr) {
    return attr->map_state == IsViewable && !attr->override_redirect &&
           attr->width >= 64 && attr->height >= 64;
}

#ifndef CRANOS_X11_TEST
#include "clipboard_wire.h"
#include "open_inbox.h"
#define HC_SURFACE_META 0xc4a00021ULL
#define SURFACE_META_CSD 1ULL
// This program takes event 9. The number of windows is exact, also zero.
#define SURFACE_META_ASKS 8ULL
static volatile sig_atomic_t g_force_present = 0;
#ifndef CRANOS_X11_CALL_TEST
static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(ptr), "c"(dims), "d"(stride) : "memory");
    return op;
}
#endif

/* The loop asks the host for input about every millisecond. Each hundredth turn also asks for a
 * file or a link that the person opened in this program. This adds no wake of an idle guest. */
static void x11_poll_inbox(void) {
    static unsigned turns;
    if (++turns % 100u == 0) (void)cranos_inbox_poll(call);
}

struct x11_clip_state {
    Window win;
    Atom a_clipboard;
    Atom a_targets;
    Atom a_utf8_string;
    Atom a_prop;
    Window last_owner;
    unsigned poll_ticks;
    struct clip_bundle host;
    /* Guest->host capture state */
    int capturing;
    int stage_targets;
    Atom targets[CLIP_MAX_OFFERINGS];
    unsigned target_count;
    unsigned target_idx;
    struct clip_bundle cap;
    struct clip_bundle last_sent;
};

static int xclip_bundles_equal(const struct clip_bundle *a, const struct clip_bundle *b) {
    if (a->count != b->count)
        return 0;
    for (unsigned i = 0; i < a->count; ++i) {
        if (strcmp(a->items[i].mime, b->items[i].mime) != 0 ||
            a->items[i].len != b->items[i].len)
            return 0;
        if (a->items[i].len > 0 && memcmp(a->items[i].data, b->items[i].data, a->items[i].len) != 0)
            return 0;
    }
    return 1;
}

static void xclip_init(Display *d, Window root, struct x11_clip_state *xc) {
    memset(xc, 0, sizeof(*xc));
    xc->win = XCreateSimpleWindow(d, root, 0, 0, 1, 1, 0, 0, 0);
    xc->a_clipboard = XInternAtom(d, "CLIPBOARD", False);
    xc->a_targets = XInternAtom(d, "TARGETS", False);
    xc->a_utf8_string = XInternAtom(d, "UTF8_STRING", False);
    xc->a_prop = XInternAtom(d, "CRANOS_CLIP_DATA", False);
}

static void xclip_handle_selection_request(Display *d, struct x11_clip_state *xc,
                                           const XSelectionRequestEvent *req) {
    XEvent resp;
    memset(&resp, 0, sizeof(resp));
    resp.xselection.type = SelectionNotify;
    resp.xselection.display = req->display;
    resp.xselection.requestor = req->requestor;
    resp.xselection.selection = req->selection;
    resp.xselection.target = req->target;
    resp.xselection.time = req->time;
    resp.xselection.property = None;

    Atom prop = req->property == None ? req->target : req->property;
    if (req->selection == xc->a_clipboard && xc->host.count > 0) {
        if (req->target == xc->a_targets) {
            Atom list[CLIP_MAX_OFFERINGS + 4];
            unsigned n = 0;
            list[n++] = xc->a_targets;
            if (clip_bundle_find(&xc->host, "text/plain;charset=utf-8")) {
                list[n++] = xc->a_utf8_string;
                list[n++] = XA_STRING;
            }
            for (unsigned i = 0; i < xc->host.count && n < CLIP_MAX_OFFERINGS + 3; ++i)
                list[n++] = XInternAtom(d, xc->host.items[i].mime, False);
            XChangeProperty(d, req->requestor, prop, XA_ATOM, 32, PropModeReplace,
                            (const unsigned char *)list, (int)n);
            resp.xselection.property = prop;
        } else {
            const struct clip_offering *off = NULL;
            if (req->target == xc->a_utf8_string || req->target == XA_STRING) {
                off = clip_bundle_find(&xc->host, "text/plain;charset=utf-8");
            } else {
                char *name = XGetAtomName(d, req->target);
                if (name) {
                    off = clip_bundle_find(&xc->host, name);
                    XFree(name);
                }
            }
            if (off) {
                XChangeProperty(d, req->requestor, prop, req->target, 8, PropModeReplace,
                                off->data ? off->data : (const unsigned char *)"",
                                (int)off->len);
                resp.xselection.property = prop;
            }
        }
    }
    XSendEvent(d, req->requestor, False, 0, &resp);
    XFlush(d);
}

static void xclip_finish_capture(struct x11_clip_state *xc) {
    if (xc->cap.count > 0 && !xclip_bundles_equal(&xc->cap, &xc->last_sent)) {
        size_t wlen = 0;
        unsigned char *wire = clip_encode_wire(&xc->cap, &wlen);
        if (wire && wlen >= 8) {
            for (size_t p = 0; p < wlen; p += 4096)
                (void)((const volatile unsigned char *)wire)[p];
            (void)((const volatile unsigned char *)wire)[wlen - 1];
            (void)call(HC_CLIPBOARD_PUT, (uintptr_t)wire, (uint64_t)wlen, 0);
            free(wire);
        }
        clip_bundle_clear(&xc->last_sent);
        xc->last_sent = xc->cap;
        memset(&xc->cap, 0, sizeof(xc->cap));
    } else {
        clip_bundle_clear(&xc->cap);
    }
    xc->capturing = 0;
    xc->stage_targets = 0;
    xc->target_count = 0;
    xc->target_idx = 0;
}

static void xclip_request_next(Display *d, struct x11_clip_state *xc) {
    if (xc->target_idx >= xc->target_count) {
        xclip_finish_capture(xc);
        return;
    }
    XConvertSelection(d, xc->a_clipboard, xc->targets[xc->target_idx],
                      xc->a_prop, xc->win, CurrentTime);
    XFlush(d);
}

static void xclip_handle_selection_notify(Display *d, struct x11_clip_state *xc,
                                          const XSelectionEvent *ev) {
    if (!xc->capturing || ev->selection != xc->a_clipboard)
        return;
    if (ev->property == None) {
        if (xc->stage_targets) {
            xclip_finish_capture(xc);
        } else {
            ++xc->target_idx;
            xclip_request_next(d, xc);
        }
        return;
    }
    Atom actual_type = None;
    int actual_fmt = 0;
    unsigned long nitems = 0, bytes_after = 0;
    unsigned char *data = NULL;
    if (XGetWindowProperty(d, xc->win, xc->a_prop, 0, (long)(CLIP_MAX_BYTES / 4), True,
                           AnyPropertyType, &actual_type, &actual_fmt, &nitems,
                           &bytes_after, &data) != Success || !data) {
        if (xc->stage_targets) {
            xclip_finish_capture(xc);
        } else {
            ++xc->target_idx;
            xclip_request_next(d, xc);
        }
        return;
    }
    if (xc->stage_targets) {
        xc->stage_targets = 0;
        xc->target_count = 0;
        if (actual_type == XA_ATOM && actual_fmt == 32) {
            const Atom *atoms = (const Atom *)data;
            for (unsigned long i = 0; i < nitems && xc->target_count < CLIP_MAX_OFFERINGS; ++i) {
                if (atoms[i] == xc->a_utf8_string || atoms[i] == XA_STRING) {
                    xc->targets[xc->target_count++] = atoms[i];
                    continue;
                }
                char *name = XGetAtomName(d, atoms[i]);
                if (name) {
                    if (clip_is_valid_mime(name))
                        xc->targets[xc->target_count++] = atoms[i];
                    XFree(name);
                }
            }
        }
        XFree(data);
        xc->target_idx = 0;
        xclip_request_next(d, xc);
        return;
    }
    if (actual_fmt == 8 && xc->target_idx < xc->target_count) {
        Atom t = xc->targets[xc->target_idx];
        if (t == xc->a_utf8_string) {
            (void)clip_bundle_add(&xc->cap, "text/plain;charset=utf-8", data, (size_t)nitems);
        } else if (t == XA_STRING) {
            (void)clip_bundle_add(&xc->cap, "text/plain", data, (size_t)nitems);
        } else {
            char *name = XGetAtomName(d, t);
            if (name) {
                (void)clip_bundle_add(&xc->cap, name, data, (size_t)nitems);
                XFree(name);
            }
        }
    }
    XFree(data);
    ++xc->target_idx;
    xclip_request_next(d, xc);
}

static void xclip_tick(Display *d, struct x11_clip_state *xc) {
    /* 1. Host -> Guest approved clipboard delivery. */
    uint64_t info = call(HC_CLIPBOARD_POLL, 0, 0, 0);
    if (info && info != UINT64_MAX) {
        size_t total = (size_t)(info >> 32);
        if (total >= 8 && total <= CLIP_MAX_BYTES) {
            unsigned char *wire = malloc(total);
            if (wire) {
                for (size_t p = 0; p < total; p += 4096)
                    ((volatile unsigned char *)wire)[p] = 0;
                ((volatile unsigned char *)wire)[total - 1] = 0;
                size_t off = 0;
                int ok = 1;
                while (off < total) {
                    size_t want = total - off;
                    if (want > 65536)
                        want = 65536;
                    uint64_t got = call(HC_CLIPBOARD_GET, (uintptr_t)(wire + off),
                                        (uint64_t)off, (uint64_t)want);
                    if (!got || got == UINT64_MAX || got > want) {
                        ok = 0;
                        break;
                    }
                    off += (size_t)got;
                }
                (void)call(HC_CLIPBOARD_GET, 0, UINT64_MAX, 0);
                if (ok) {
                    struct clip_bundle decoded;
                    memset(&decoded, 0, sizeof(decoded));
                    if (clip_decode_wire(wire, total, &decoded) == 0) {
                        clip_bundle_clear(&xc->host);
                        xc->host = decoded;
                        XSetSelectionOwner(d, xc->a_clipboard, xc->win, CurrentTime);
                        xc->last_owner = xc->win;
                        XFlush(d);
                    }
                }
                free(wire);
            }
        } else {
            (void)call(HC_CLIPBOARD_GET, 0, UINT64_MAX, 0);
        }
    }

    /* 2. Guest -> Host immediate capture whenever an X11 client owns CLIPBOARD. */
    if (!xc->capturing && (++xc->poll_ticks % 200u) == 0u) {
        Window owner = XGetSelectionOwner(d, xc->a_clipboard);
        if (owner != None && owner != xc->win) {
            xc->last_owner = owner;
            clip_bundle_clear(&xc->cap);
            xc->capturing = 1;
            xc->stage_targets = 1;
            XConvertSelection(d, xc->a_clipboard, xc->a_targets, xc->a_prop,
                              xc->win, CurrentTime);
            XFlush(d);
        }
    }
}

static void x11_sync_surface_meta(Display *d, Window root, Atom a_motif,
                                  int *last_csd, unsigned *last_wins) {
    Window r_ret = None, p_ret = None, *children = NULL;
    unsigned nchildren = 0;
    if (!XQueryTree(d, root, &r_ret, &p_ret, &children, &nchildren))
        return;
    unsigned active_wins = 0;
    int top_csd = 0;
    for (unsigned i = 0; i < nchildren; ++i) {
        XWindowAttributes attr;
        if (!XGetWindowAttributes(d, children[i], &attr))
            continue;
        if (!is_app_window(&attr))
            continue;
        int csd = 0;
        if (a_motif != None) {
            Atom actual_type = None;
            int actual_fmt = 0;
            unsigned long nitems = 0, bytes_after = 0;
            unsigned char *prop = NULL;
            if (XGetWindowProperty(d, children[i], a_motif, 0, 5, False,
                                   AnyPropertyType, &actual_type, &actual_fmt,
                                   &nitems, &bytes_after, &prop) != Success)
                continue; // The child can disappear after XGetWindowAttributes.
            if (prop) {
                if (actual_fmt == 32 && nitems >= 3) {
                    const unsigned long *hints = (const unsigned long *)prop;
                    // MWM_HINTS_DECORATIONS with zero decorations requests a client title.
                    csd = (hints[0] & 2UL) != 0 && hints[2] == 0UL;
                }
                XFree(prop);
            }
        }
        // XQueryTree lists children from bottom to top. A window without
        // hints must not inherit the decoration policy of a lower window.
        ++active_wins;
        top_csd = csd;
    }
    if (children)
        XFree(children);
    if (top_csd != *last_csd || active_wins != *last_wins) {
        *last_csd = top_csd;
        *last_wins = active_wins;
        (void)call(HC_SURFACE_META, SURFACE_META_ASKS | SURFACE_META_LAYOUTS | (top_csd ? SURFACE_META_CSD : 0ULL),
                   (uint64_t)active_wins, 0);
    }
}
#endif

// An application can destroy a window between the window list and a request
// for that window. The default handler of Xlib then ends this process and with
// it the whole session. The failed request returns an error to its caller.
static int x11_error(Display *d, XErrorEvent *error) {
    (void)d;
    if (error->error_code != BadWindow && error->error_code != BadDrawable)
        fprintf(stderr, "X11 error %u, request %u.%u, resource %#lx\n", error->error_code,
                error->request_code, error->minor_code, error->resourceid);
    return 0;
}

static int has_property(Display *d, Window w, const char *name, Atom *first) {
    Atom type = None;
    int format = 0;
    unsigned long count = 0, rest = 0;
    unsigned char *data = NULL;
    XGetWindowProperty(d, w, XInternAtom(d, name, False), 0, 1, False, AnyPropertyType, &type, &format,
                       &count, &rest, &data);
    int found = data && format == 32 && count;
    if (found && first)
        *first = *(Atom *)data;
    if (data)
        XFree(data);
    return found;
}

// Returns true for the window of a program. A dialog or a splash screen keeps its own place.
static int is_main_window(Display *d, Window w) {
    Window owner = None;
    Atom type = None;
    return !XGetTransientForHint(d, w, &owner) &&
           (!has_property(d, w, "_NET_WM_WINDOW_TYPE", &type) ||
            type == XInternAtom(d, "_NET_WM_WINDOW_TYPE_NORMAL", False));
}

// Returns true when the command line of a program has -geometry. The hints USPosition and USSize do
// not tell this. Qt sets USSize for each window, and both when it restores a saved window.
static int has_geometry_option(Display *d, Window w) {
    char **args = NULL;
    int count = 0, found = 0;
    if (!XGetCommand(d, w, &args, &count))
        return 0;
    for (int i = 1; i < count; ++i) // X programs also accept a short form such as -geom.
        found |= strlen(args[i]) > 1 && !strncmp("-geometry", args[i], strlen(args[i]));
    XFreeStringList(args);
    return found;
}

// Places the only program on the display, once. A large window gets the whole display. A small one,
// or one with a fixed size, goes to the center. A window manager does this work itself.
static void place_only_window(Display *d, Window root, int w, int h, Window *placed) {
    Window r, p, *children = NULL, only = None;
    unsigned n = 0, windows = 0;
    XWindowAttributes attr, at = {0};
    if (has_property(d, root, "_NET_SUPPORTING_WM_CHECK", NULL) || !XQueryTree(d, root, &r, &p, &children, &n))
        return;
    for (unsigned i = 0; i < n; ++i) {
        if (XGetWindowAttributes(d, children[i], &attr) && is_app_window(&attr) && is_main_window(d, children[i])) {
            only = children[i];
            at = attr;
            ++windows;
        }
    }
    if (children)
        XFree(children);
    if (windows != 1 || only == *placed)
        return;
    *placed = only;
    int border = 2 * at.border_width;
    if (border >= w || border >= h || has_geometry_option(d, only))
        return;
    XSizeHints hints = {0};
    long supplied = 0;
    (void)XGetWMNormalHints(d, only, &hints, &supplied);
    int fixed = (hints.flags & PMaxSize) && (hints.max_width < w - border || hints.max_height < h - border);
    if (!fixed && at.width * 2 >= w && at.height * 2 >= h)
        XMoveResizeWindow(d, only, 0, 0, (unsigned)(w - border), (unsigned)(h - border));
    else if (at.width + border < w && at.height + border < h)
        XMoveWindow(d, only, (w - at.width - border) / 2, (h - at.height - border) / 2);
}

// Shows the lowest window. A window manager must do this itself, because it
// decides the order and the keyboard focus of its windows.
static void next_window(Display *d, Window root) {
    Atom type = None;
    int format = 0;
    unsigned long count = 0, rest = 0;
    unsigned char *list = NULL;
    XGetWindowProperty(d, root, XInternAtom(d, "_NET_CLIENT_LIST_STACKING", False), 0, 1, False,
                       XA_WINDOW, &type, &format, &count, &rest, &list);
    if (type == XA_WINDOW && format == 32 && count) {
        XEvent ev = {.xclient = {.type = ClientMessage, .window = *(Window *)list, .format = 32}};
        ev.xclient.message_type = XInternAtom(d, "_NET_ACTIVE_WINDOW", False);
        ev.xclient.data.l[0] = 2; // The user asks, not an application.
        XSendEvent(d, root, False, SubstructureRedirectMask | SubstructureNotifyMask, &ev);
        XFree(list);
        return;
    }
    if (list)
        XFree(list);
    Window r, p, *children = NULL;
    unsigned n = 0;
    if (!XQueryTree(d, root, &r, &p, &children, &n))
        return;
    for (unsigned i = 0; i < n; ++i) {
        XWindowAttributes attr;
        if (!XGetWindowAttributes(d, children[i], &attr) || !is_app_window(&attr))
            continue;
        XRaiseWindow(d, children[i]);
        // Without a window manager the keys go to the window below the pointer.
        XWarpPointer(d, None, children[i], 0, 0, 0, 0, attr.width / 2, attr.height / 2);
        break;
    }
    if (children)
        XFree(children);
}

static int takes_close_request(Display *d, Window w) {
    Atom *protocols = NULL, close = XInternAtom(d, "WM_DELETE_WINDOW", False);
    int count = 0, found = 0;
    if (!XGetWMProtocols(d, w, &protocols, &count))
        return 0;
    for (int i = 0; i < count; ++i)
        found |= protocols[i] == close;
    XFree(protocols);
    return found;
}

static void ask_window_to_close(Display *d, Window w) {
    if (!takes_close_request(d, w))
        return;
    XEvent ev = {.xclient = {.type = ClientMessage, .window = w, .format = 32}};
    ev.xclient.message_type = XInternAtom(d, "WM_PROTOCOLS", False);
    ev.xclient.data.l[0] = (long)XInternAtom(d, "WM_DELETE_WINDOW", False);
    ev.xclient.data.l[1] = CurrentTime;
    XSendEvent(d, w, False, NoEventMask, &ev);
}

// Asks each window of a program to close. The program can show a question and stay.
static void close_windows(Display *d, Window root) {
    Atom type = None;
    int format = 0;
    unsigned long count = 0, rest = 0;
    unsigned char *list = NULL;
    // A window manager puts each window into a frame, so its own list has the windows.
    XGetWindowProperty(d, root, XInternAtom(d, "_NET_CLIENT_LIST", False), 0, 1024, False,
                       XA_WINDOW, &type, &format, &count, &rest, &list);
    if (type == XA_WINDOW && format == 32 && count) {
        for (unsigned long i = 0; i < count; ++i)
            ask_window_to_close(d, ((Window *)list)[i]);
        XFree(list);
        return;
    }
    if (list)
        XFree(list);
    Window r, p, *children = NULL;
    unsigned n = 0;
    if (!XQueryTree(d, root, &r, &p, &children, &n))
        return;
    for (unsigned i = 0; i < n; ++i) {
        XWindowAttributes attr;
        if (XGetWindowAttributes(d, children[i], &attr) && is_app_window(&attr))
            ask_window_to_close(d, children[i]);
    }
    if (children)
        XFree(children);
}

// Reads a copy of the display. The X server paints a window with an alpha channel at the moment of the
// read. That sends an XDamageNotify event. In XGetImage of the display the event lands between the
// pixels, and libX11 ends the program.
static XImage *read_display(Display *d, Window root, Pixmap copy, GC gc, unsigned w, unsigned h) {
    XCopyArea(d, root, copy, gc, 0, 0, w, h, 0, 0);
    return XGetImage(d, copy, 0, 0, w, h, AllPlanes, ZPixmap);
}

// Load a keymap with one group for each layout into the X server.
static int load_keymap(Display *d, const char *layouts) {
    char symbols[64] = "pc";
    size_t used = strlen(symbols);
    for (unsigned group = 0; layouts[group * 3]; ++group) {
        used += (size_t)snprintf(symbols + used, sizeof(symbols) - used, "+%.2s:%u", layouts + group * 3, group + 1);
        if (!layouts[group * 3 + 2])
            break;
    }
    XSync(d, False);
    // The display name comes from the session and holds no other text than ":0".
    FILE *xkbcomp = popen("xkbcomp -w 0 - \"$DISPLAY\" >/dev/null 2>&1", "w");
    if (!xkbcomp)
        return -1;
    fprintf(xkbcomp, "xkb_keymap { xkb_keycodes { include \"evdev+aliases(qwerty)\" }; xkb_types { include \"complete\" };"
            " xkb_compat { include \"complete\" }; xkb_symbols { include \"%s+inet(evdev)\" }; };\n", symbols);
    return pclose(xkbcomp) == 0 ? 0 : -1;
}

// Take the layouts and the lock keys of the desktop. The old keymap stays when the new one fails.
static void set_keyboard(Display *d, uint32_t a, uint32_t b, char loaded[12]) {
    struct keyboard_event event;
    if (!read_keyboard_event(a, b, &event))
        return;
    if (strcmp(event.layouts, loaded)) {
        if (load_keymap(d, event.layouts) != 0) {
            fprintf(stderr, "x11: no keymap for %s\n", event.layouts);
            return;
        }
        memcpy(loaded, event.layouts, sizeof(event.layouts));
    }
    XkbLockGroup(d, XkbUseCoreKbd, event.active);
    // The desktop has no Num Lock. Its number block gives digits.
    XkbLockModifiers(d, XkbUseCoreKbd, LockMask | Mod2Mask, (event.caps_lock ? LockMask : 0) | Mod2Mask);
}

static int run_x11(const char *ctl_fifo, const char *first_frame) {
    struct desktop_mirror mirror = mirror_watch();
    Display *d = NULL;
    for (int i = 0; !d && i < 2500; ++i) {
        d = XOpenDisplay(NULL);
        if (!d)
            usleep(2000);
    }
    if (!d) {
        fputs("No X display\n", stderr);
        return 2;
    }
    XSetErrorHandler(x11_error);
    unsigned w = DisplayWidth(d, 0), h = DisplayHeight(d, 0);
    if (!w || !h || w > 1920 || h > 1080)
        return 3;
    Visual *colors = DefaultVisual(d, 0);
    if (colors->red_mask != 0xff0000 || colors->green_mask != 0xff00 || colors->blue_mask != 0xff)
        return 5;
    struct frame_probe probe = {0};
    if (probe_init(&probe, getenv("CRANOS_INPUT_PROBE"), w, h))
        return 3;
    Window root = DefaultRootWindow(d);
    size_t n = (size_t)w * h;
    const char *format = getenv("CRANOS_XRGB");
    int native = format && !strcmp(format, "1");
    uint32_t *last = calloc(n, sizeof(*last));
    uint32_t *rgba = native ? NULL : calloc(n, sizeof(*rgba));
    if (!last || (!native && !rgba))
        return 4;
    unsigned char keys[256] = {0};
    char layouts[12] = "us";
    int pressed = 0;
    int damage_event, damage_error;
    Damage damage = XDamageQueryExtension(d, &damage_event, &damage_error)
        ? XDamageCreate(d, root, XDamageReportNonEmpty) : None;
    int started = 0, dirty = 1, moved = 1;
    unsigned idle = 0;
    Window placed = None;
    Pixmap copy = XCreatePixmap(d, root, w, h, (unsigned)DefaultDepth(d, 0));
    XGCValues all = {.subwindow_mode = IncludeInferiors, .graphics_exposures = False};
    GC gc = XCreateGC(d, copy, GCSubwindowMode | GCGraphicsExposures, &all);
    XSetWindowBackground(d, root, BACKGROUND);
    XClearWindow(d, root);
    XSelectInput(d, root, SubstructureNotifyMask);
#ifndef CRANOS_X11_TEST
    struct x11_clip_state xclip;
    xclip_init(d, root, &xclip);
    Atom a_motif = XInternAtom(d, "_MOTIF_WM_HINTS", False);
    int last_meta_csd = -1;
    unsigned last_meta_wins = 0;
    unsigned meta_ticks = 0;
#endif
    for (;;) {
        int forced = 0;
#ifndef CRANOS_X11_TEST
        if (g_force_present) {
            g_force_present = 0;
            forced = 1;
            dirty = 1;
            // A new session of the desktop learns the windows and the layouts at the next tick.
            last_meta_csd = -1;
            meta_ticks = 0;
        }
#endif
        // Keep polling input when the display is idle. A periodic refresh
        // covers servers that omit notifications for child windows.
        if (!damage || ++idle >= (started ? 30u : 10u))
            dirty = 1;
        while (XPending(d)) {
            XEvent ev;
            XNextEvent(d, &ev);
            if (damage && ev.type == damage_event + XDamageNotify)
                dirty = 1;
            else if (ev.type == MapNotify || ev.type == UnmapNotify || ev.type == DestroyNotify) {
                moved = 1;
                if (!started && ev.type == MapNotify)
                    dirty = 1;
                // The next program can get the same window ID.
                if (ev.type == DestroyNotify && ev.xdestroywindow.window == placed)
                    placed = None;
            }
#ifndef CRANOS_X11_TEST
            else if (ev.type == SelectionRequest)
                xclip_handle_selection_request(d, &xclip, &ev.xselectionrequest);
            else if (ev.type == SelectionNotify)
                xclip_handle_selection_notify(d, &xclip, &ev.xselection);
#endif
        }
        if (moved) {
            moved = 0;
            place_only_window(d, root, (int)w, (int)h, &placed);
        }
#ifndef CRANOS_X11_TEST
        xclip_tick(d, &xclip);
        x11_poll_inbox();
        if ((++meta_ticks % 20u) == 1u)
            x11_sync_surface_meta(d, root, a_motif, &last_meta_csd, &last_meta_wins);
#endif
        // Keep damage pending until we actually sample the latest frame.
        if (dirty && (!started || !mirror.interval || mirror_ready(&mirror, probe_clock()))) {
            if (mirror.streaming)
                mirror_presented(&mirror, probe_clock());
            dirty = 0;
            idle = 0;
            if (damage)
                XDamageSubtract(d, damage, None, None);
            uint64_t begin = probe.press ? probe_clock() : 0;
            XImage *x;
            XEvent map;
            // A window can open just before the server reads the display. Its event then comes before
            // the image. Place the window and read again, so no frame shows it at the old place. A
            // program that opens windows all the time must not hold up the frames.
            int tries = 8;
            while ((x = read_display(d, root, copy, gc, w, h)) && tries-- &&
                   XCheckTypedEvent(d, MapNotify, &map)) {
                XDestroyImage(x);
                place_only_window(d, root, (int)w, (int)h, &placed);
            }
            if (!x || x->bits_per_pixel != 32 || x->bytes_per_line != (int)w * 4 || x->byte_order != LSBFirst)
                return 5;
            uint64_t copied = probe.press ? probe_clock() : 0;
            const uint32_t *src = (const uint32_t *)x->data;
            if (!started) {
                for (size_t i = 0; i < n && !started; ++i)
                    started = (src[i] & 0xffffff) != 0 && (src[i] & 0xffffff) != BACKGROUND;
            }
            if (started && (forced || memcmp(src, last, n * 4))) {
                memcpy(last, src, n * 4);
                if (!native) {
                    for (size_t i = 0; i < n; ++i)
                        rgba[i] = 0xff000000 | (src[i] & 0xff) << 16 |
                                  (src[i] & 0xff00) | ((src[i] >> 16) & 0xff);
                }
                // XGetImage is synchronous. The request begins both the
                // producer observation and readback phases on this path.
                if (probe_frame(&probe, src, begin, begin, copied, call) < 0)
                    return 7;
                if (call(native ? 0xc4a00008 : 0xc4a00004, (uintptr_t)(native ? src : rgba),
                         ((uint64_t)w << 32) | h, w * 4))
                    return 6;
                // Tell the session that the window shows an application.
                if (first_frame) {
                    int fd = open(first_frame, O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
                    if (fd >= 0)
                        close(fd);
                    first_frame = NULL;
                }
            }
            XDestroyImage(x);
        }
        XFlush(d);
        if (!started && !dirty && !XEventsQueued(d, QueuedAlready)) {
            struct pollfd pfd = {.fd = ConnectionNumber(d), .events = POLLIN};
            (void)poll(&pfd, 1, 5);
        }
        for (;;) {
            uint64_t e = call(0xc4a00002, 0, 0, 0);
            if (!e) {
                // The host can pause the whole vCPU on an empty poll.
                // Sleep inside Linux too so another guest thread can run
                // before the next poll, even on a single vCPU.
                usleep(1000);
                break;
            }
            if (mirror.interval)
                mirror_input(&mirror, probe_clock());
            probe_event(&probe, e, last);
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
            case CRANOS_EV_KEYBOARD:
                set_keyboard(d, a, b, layouts);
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
                break;
            case 8:
                if (b)
                    next_window(d, root);
                else if (ctl_fifo) {
                    int cfd = open(ctl_fifo, O_WRONLY | O_NONBLOCK | O_CLOEXEC);
                    if (cfd >= 0) {
                        char msg[32];
                        int n = snprintf(msg, sizeof(msg), "%u\n", a);
                        if (n > 0) {
                            ssize_t wr = write(cfd, msg, (size_t)n);
                            (void)wr;
                        }
                        close(cfd);
                    }
                }
                break;
            case 9:
                if (!a)
                    close_windows(d, root);
                else if (!ask_session_to_end())
                    return 0;
                break;
            }
            XFlush(d);
            probe_flush(&probe);
        }
    }
}

#if !defined(CRANOS_X11_TEST) && !defined(CRANOS_X11_CALL_TEST)
static void on_x11_sighup(int sig) {
    (void)sig;
    g_force_present = 1;
}

int main(int argc, char **argv) {
    /* A guest asks a new copy of this program if it starts with the libraries of its image. */
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return 0;
    /* A Wayland program can show its window before this bridge has a display. A copy of the memory
     * from that moment sends SIGHUP at its start. Without a handler the signal ends the session. */
    signal(SIGHUP, on_x11_sighup);
    const char *ctl_fifo = "/tmp/cranos-ctl.fifo";
    unlink(ctl_fifo);
    (void)mkfifo(ctl_fifo, 0600);
    return run_x11(ctl_fifo, "/tmp/cranos-first-present");
}
#endif
