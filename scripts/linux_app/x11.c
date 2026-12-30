// Copy an X11 root window into the CranOS guest surface. Run in the Linux guest only.
#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#include <X11/XKBlib.h>
#include <X11/extensions/XShm.h>
#include <X11/extensions/XTest.h>
#include <X11/extensions/Xdamage.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include "frame_probe.h"
#include "idle_wait.h"
#include "desktop_mirror.h"
#include "keyboard_event.h"
#include "session_end.h"
#include "x11_randr.h"
#include "x11_xsettings.h"

/* Image.base() writes etc/cran-x11-randr-v1 only when this marker is present in the binary. */
__attribute__((used)) static const char X11_RANDR_MARKER[] = "cran-x11-randr-v1";

// The empty part of the display. It does not count as the first frame of an application.
#define BACKGROUND 0x1e1e20u

static int is_visible(const XWindowAttributes *attr) {
    return attr->map_state == IsViewable && attr->class == InputOutput && attr->width >= 64 && attr->height >= 64;
}

static int is_app_window(const XWindowAttributes *attr) {
    return is_visible(attr) && !attr->override_redirect;
}

/* Sleep before the next question to the host. An event of the display or a watched settings file
 * ends a longer sleep. A display that sends events all the time still leaves a millisecond for
 * the other programs of the guest. */
static void x11_rest(Display *d, int extra_fd, uint64_t quiet_ms) {
    int wait = cranos_idle_wait_ms(quiet_ms);
    struct pollfd events[2] = {
        {.fd = ConnectionNumber(d), .events = POLLIN},
        {.fd = extra_fd, .events = POLLIN},
    };
    nfds_t nfds = extra_fd >= 0 ? 2 : 1;
    if (wait == 1 || XPending(d))
        usleep(1000);
    else
        (void)poll(events, nfds, wait);
}

#ifndef CRANOS_X11_TEST
#include "clipboard_wire.h"
#include "open_inbox.h"
#define HC_CLOCK 0xc4a00005ULL
#define CLOCK_ASKS_LOOK 2ULL
#define CLOCK_ASKS_SCALE 3ULL
#define HC_SURFACE_META 0xc4a00021ULL
// This program takes event 9. The number of windows is exact, also zero.
#define SURFACE_META_ASKS 8ULL
static volatile sig_atomic_t g_force_present = 0;
#ifndef CRANOS_X11_CALL_TEST
static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(ptr), "c"(dims), "d"(stride) : "memory");
    return op;
}
#endif

static unsigned x11_query_host_look(void) {
    const char *test_look = getenv("CRANOS_TEST_LOOK");
    if (test_look && test_look[0])
        return X11_XSETTINGS_LOOK_UNKNOWN;
    uint64_t answer = call(HC_CLOCK, 0, CLOCK_ASKS_LOOK, 0);
    return (answer == X11_XSETTINGS_LOOK_DARK || answer == X11_XSETTINGS_LOOK_LIGHT) ? (unsigned)answer
                                                                                     : X11_XSETTINGS_LOOK_UNKNOWN;
}

static unsigned x11_query_host_scale(void) {
    const char *test_scale = getenv("CRANOS_TEST_SCALE");
    if (test_scale && test_scale[0])
        return X11_XSETTINGS_SCALE_UNKNOWN;
    uint64_t answer = call(HC_CLOCK, 0, CLOCK_ASKS_SCALE, 0);
    return (answer >= X11_XSETTINGS_SCALE_ONE && answer <= X11_XSETTINGS_SCALE_MAX)
               ? (unsigned)answer
               : X11_XSETTINGS_SCALE_UNKNOWN;
}
#else
static unsigned x11_query_host_look(void) {
    return X11_XSETTINGS_LOOK_UNKNOWN;
}

static unsigned x11_query_host_scale(void) {
    return X11_XSETTINGS_SCALE_UNKNOWN;
}
#endif

#ifndef CRANOS_X11_TEST

/* The last picture of the display. After a click the bridge goes on before the X server and the programs, so it
 * shows this picture at once. The signal can come at any moment, also in a request to the X server. */
static struct { uint64_t op, pixels, dims, stride; } g_kept;
static volatile sig_atomic_t g_has_kept = 0;

static void keep_picture(uint64_t op, const uint32_t *pixels, unsigned w, unsigned h) {
    g_has_kept = 0;
    atomic_signal_fence(memory_order_seq_cst);
    g_kept.op = op;
    g_kept.pixels = (uintptr_t)pixels;
    g_kept.dims = (uint64_t)w << 32 | h;
    g_kept.stride = (uint64_t)w * 4;
    atomic_signal_fence(memory_order_seq_cst);
    g_has_kept = pixels != NULL;
}

__attribute__((unused)) static void on_x11_sighup(int sig) {
    (void)sig;
    if (g_has_kept)
        (void)call(g_kept.op, (uintptr_t)g_kept.pixels, g_kept.dims, g_kept.stride);
    g_force_present = 1;
}

struct x11_clip_state {
    Window win;
    Atom a_clipboard;
    Atom a_targets;
    Atom a_utf8_string;
    Atom a_prop;
    Window last_owner;
    uint64_t looked_ms;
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

static void xclip_tick(Display *d, struct x11_clip_state *xc, uint64_t now_ms) {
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
    if (!xc->capturing && cranos_is_due(&xc->looked_ms, now_ms, 200)) {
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

// `front` is the launch of the program in front, or 0. `more`: flags for one report. The caller sends a
// report with it also without a change.
static void x11_sync_surface_meta(Display *d, Window root, unsigned front, unsigned *last_wins, unsigned *last_front,
                                  uint64_t *more) {
    static int last_bare;
    Window r_ret = None, p_ret = None, *children = NULL;
    unsigned nchildren = 0;
    if (!XQueryTree(d, root, &r_ret, &p_ret, &children, &nchildren))
        return;
    unsigned active_wins = 0;
    int bare = 0;
    for (unsigned i = 0; i < nchildren; ++i) {
        XWindowAttributes attr;
        if (!XGetWindowAttributes(d, children[i], &attr))
            continue;
        if (is_app_window(&attr))
            ++active_wins;
        bare |= is_visible(&attr);
    }
    if (children)
        XFree(children);
    bare &= !active_wins;
    if (active_wins != *last_wins || bare != last_bare || front != *last_front || *more) {
        *last_wins = active_wins;
        *last_front = front;
        last_bare = bare;
        uint64_t flags = SURFACE_META_ASKS | SURFACE_META_LAYOUTS | SURFACE_META_PINGS | *more;
        if (bare)
            flags |= SURFACE_META_BARE;
        *more = 0;
        (void)call(HC_SURFACE_META, flags, (uint64_t)active_wins, front);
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

// Returns true for a dialog window and sets *owner to its program window (if any).
static int is_dialog_window(Display *d, Window w, Window root, Window *owner) {
    Window trans = None;
    if (XGetTransientForHint(d, w, &trans) && trans != None) {
        *owner = (trans == root) ? None : trans;
        return 1;
    }
    Atom type = None;
    if (has_property(d, w, "_NET_WM_WINDOW_TYPE", &type) &&
        type == XInternAtom(d, "_NET_WM_WINDOW_TYPE_DIALOG", False)) {
        *owner = None;
        return 1;
    }
    return 0;
}

static Window window_leader(Display *d, Window w) {
    Atom leader = None;
    return has_property(d, w, "WM_CLIENT_LEADER", &leader) ? (Window)leader : None;
}

#define MAX_PLACED_WINDOWS 64

struct placed_window {
    Window win;
    int filled;
};

struct placed_list {
    struct placed_window items[MAX_PLACED_WINDOWS];
    unsigned count;
    int shared;
};

static int placed_find(const struct placed_list *pl, Window w) {
    for (unsigned i = 0; i < pl->count; ++i)
        if (pl->items[i].win == w)
            return (int)i;
    return -1;
}

static void placed_remove(struct placed_list *pl, Window w) {
    int idx = placed_find(pl, w);
    if (idx >= 0) {
        pl->items[idx] = pl->items[pl->count - 1];
        --pl->count;
    }
}

static int placed_upsert(struct placed_list *pl, Window w, int filled) {
    int idx = placed_find(pl, w);
    if (idx >= 0) {
        pl->items[idx].filled = filled;
        return idx;
    }
    if (pl->count >= MAX_PLACED_WINDOWS) {
        memmove(&pl->items[0], &pl->items[1], (MAX_PLACED_WINDOWS - 1) * sizeof(pl->items[0]));
        pl->count = MAX_PLACED_WINDOWS - 1;
    }
    pl->items[pl->count].win = w;
    pl->items[pl->count].filled = filled;
    return (int)pl->count++;
}

// Places each main window on the display when it opens and when the display resizes. On a shared
// display every resizable main window covers the whole display so no part of a lower program peeks
// out. A small single program, or one with a fixed size, goes to the center. A dialog keeps its
// size and stays in the middle of its program. A window manager does this work itself.
static void place_windows(Display *d, Window root, int w, int h,
                          struct placed_list *pl, int resized) {
    Window r, p, *children = NULL;
    unsigned n = 0;
    if (has_property(d, root, "_NET_SUPPORTING_WM_CHECK", NULL) || !XQueryTree(d, root, &r, &p, &children, &n))
        return;

    // Drop destroyed or unmapped windows whose IDs may be reused by later programs.
    for (unsigned i = 0; i < pl->count;) {
        int alive = 0;
        for (unsigned j = 0; j < n; ++j) {
            if (children[j] == pl->items[i].win) {
                alive = 1;
                break;
            }
        }
        if (!alive) {
            pl->items[i] = pl->items[pl->count - 1];
            --pl->count;
        } else {
            ++i;
        }
    }

    Window mains[MAX_PLACED_WINDOWS];
    XWindowAttributes main_attrs[MAX_PLACED_WINDOWS];
    unsigned main_count = 0;
    for (unsigned i = 0; i < n && main_count < MAX_PLACED_WINDOWS; ++i) {
        XWindowAttributes attr;
        if (XGetWindowAttributes(d, children[i], &attr) && is_app_window(&attr) && is_main_window(d, children[i])) {
            mains[main_count] = children[i];
            main_attrs[main_count] = attr;
            ++main_count;
        }
    }

    int shared_now = main_count > 1;
    int became_shared = shared_now && !pl->shared;
    pl->shared = shared_now;

    int moved_main = 0;
    for (unsigned i = 0; i < main_count; ++i) {
        Window win = mains[i];
        XWindowAttributes at = main_attrs[i];
        int idx = placed_find(pl, win);
        int is_new = (idx < 0);
        if (!is_new && !resized && !became_shared)
            continue;
        int border = 2 * at.border_width;
        if (border >= w || border >= h || has_geometry_option(d, win)) {
            if (is_new)
                placed_upsert(pl, win, 0);
            continue;
        }
        XSizeHints hints = {0};
        long supplied = 0;
        (void)XGetWMNormalHints(d, win, &hints, &supplied);
        int fixed = (hints.flags & PMaxSize) && (hints.max_width < w - border || hints.max_height < h - border);
        int filled = is_new ? 0 : pl->items[idx].filled;
        if (is_new || became_shared) {
            filled = !fixed && (shared_now || (at.width * 2 >= w && at.height * 2 >= h) ||
                                (at.width >= 640 && at.height >= 400));
        }
        placed_upsert(pl, win, filled);
        if (filled && !fixed) {
            XMoveResizeWindow(d, win, 0, 0, (unsigned)(w - border), (unsigned)(h - border));
            moved_main = 1;
        } else if (filled && fixed) {
            int tw = hints.max_width < w - border ? hints.max_width : w - border;
            int th = hints.max_height < h - border ? hints.max_height : h - border;
            if (tw >= 64 && th >= 64) {
                XMoveResizeWindow(d, win, (w - tw - border) / 2, (h - th - border) / 2,
                                  (unsigned)tw, (unsigned)th);
                moved_main = 1;
            }
        } else if (at.width + border < w && at.height + border < h) {
            XMoveWindow(d, win, (w - at.width - border) / 2, (h - at.height - border) / 2);
            moved_main = 1;
        } else if (!is_new && (at.width + border > w || at.height + border > h)) {
            XMoveWindow(d, win, 0, 0);
            moved_main = 1;
        }
    }

    if (moved_main)
        XSync(d, False);

    // Keep every dialog at its own size, centered on its owner program.
    for (unsigned i = 0; i < n; ++i) {
        Window win = children[i];
        XWindowAttributes at;
        Window owner = None;
        if (!XGetWindowAttributes(d, win, &at) || !is_app_window(&at) ||
            !is_dialog_window(d, win, root, &owner))
            continue;
        if (owner == None && main_count > 0) {
            Window leader = window_leader(d, win);
            for (unsigned m = main_count; m > 0; --m) {
                if (leader != None && window_leader(d, mains[m - 1]) == leader) {
                    owner = mains[m - 1];
                    break;
                }
            }
            if (owner == None)
                owner = mains[main_count - 1];
        }
        if (owner == None)
            continue;
        int idx = placed_find(pl, win);
        int is_new = (idx < 0);
        if (!is_new && !resized && !moved_main)
            continue;
        placed_upsert(pl, win, 0);
        if (has_geometry_option(d, win))
            continue;
        XWindowAttributes oat;
        if (!XGetWindowAttributes(d, owner, &oat) || !is_app_window(&oat))
            continue;
        int dborder = 2 * at.border_width;
        int dx = oat.x + (oat.width - at.width - dborder) / 2;
        int dy = oat.y + (oat.height - at.height - dborder) / 2;
        if (dx + at.width + dborder > w)
            dx = w - at.width - dborder;
        if (dy + at.height + dborder > h)
            dy = h - at.height - dborder;
        if (dx < 0)
            dx = 0;
        if (dy < 0)
            dy = 0;
        XMoveWindow(d, win, dx, dy);
    }

    if (children)
        XFree(children);
}

// Asks a window manager for the lowest window. It decides the order and the keyboard focus of its windows.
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
        // This window manager has no list. The keys can go to the window below the pointer.
        XWarpPointer(d, None, children[i], 0, 0, 0, 0, attr.width / 2, attr.height / 2);
        break;
    }
    if (children)
        XFree(children);
}

static int takes_message(Display *d, Window w, const char *name) {
    Atom *protocols = NULL, close = XInternAtom(d, name, False);
    int count = 0, found = 0;
    if (!XGetWMProtocols(d, w, &protocols, &count))
        return 0;
    for (int i = 0; i < count; ++i)
        found |= protocols[i] == close;
    XFree(protocols);
    return found;
}

static int takes_close_request(Display *d, Window w) {
    return takes_message(d, w, "WM_DELETE_WINDOW");
}

static void send_message(Display *d, Window w, const char *name) {
    XEvent ev = {.xclient = {.type = ClientMessage, .window = w, .format = 32}};
    ev.xclient.message_type = XInternAtom(d, "WM_PROTOCOLS", False);
    ev.xclient.data.l[0] = (long)XInternAtom(d, name, False);
    ev.xclient.data.l[1] = CurrentTime;
    ev.xclient.data.l[2] = (long)w;
    XSendEvent(d, w, False, NoEventMask, &ev);
}

static void ask_window_to_close(Display *d, Window w) {
    send_message(d, w, "WM_DELETE_WINDOW");
}

// The X server gives each connection its own range of numbers. So two windows of one program have the same
// upper bits. Xlib.h has the mask of the lower bits under the name `private4`.
static int same_program(Display *d, Window a, Window b) {
    return !((a ^ b) & ~((_XPrivDisplay)d)->private4);
}

#include "x11_front.h"

static int program_takes_close_request(Display *d, Window w, const Window *windows, unsigned long n) {
    for (unsigned long i = 0; i < n; ++i)
        if (same_program(d, w, windows[i]) && takes_close_request(d, windows[i]))
            return 1;
    return 0;
}

// Resolves a child/modal dialog in `windows[0..n]` to its live owner window index, or -1 if
// `windows[idx]` is a normal window or a standalone dialog with no live parent/main window.
// Sets `*out_app_modal` when the dialog blocks all windows of its client (group-transient or
// `_NET_WM_STATE_MODAL` without a specific parent window).
static int close_dialog_owner(Display *d, Window root, const Window *windows, unsigned long n,
                              unsigned long idx, int *out_app_modal) {
    Window w = windows[idx];
    Window trans = None;
    int has_trans = XGetTransientForHint(d, w, &trans) && trans != None;
    Atom type = None;
    int is_dlg_type = has_property(d, w, "_NET_WM_WINDOW_TYPE", &type) &&
                      type == XInternAtom(d, "_NET_WM_WINDOW_TYPE_DIALOG", False);
    int is_modal = front_has_atom(d, w, "_NET_WM_STATE", "_NET_WM_STATE_MODAL");
    if (!has_trans && !is_dlg_type && !is_modal)
        return -1;

    if (has_trans && trans == root)
        *out_app_modal = 1;

    if (has_trans && trans != root) {
        for (unsigned long j = 0; j < n; ++j)
            if (j != idx && windows[j] == trans)
                return (int)j;
    }

    Window leader = window_leader(d, w);
    if (leader != None) {
        for (unsigned long j = 0; j < n; ++j) {
            if (j != idx && is_main_window(d, windows[j]) && window_leader(d, windows[j]) == leader) {
                if (is_modal)
                    *out_app_modal = 1;
                return (int)j;
            }
        }
    }

    for (unsigned long j = 0; j < n; ++j) {
        if (j != idx && is_main_window(d, windows[j]) && same_program(d, w, windows[j])) {
            if (is_modal)
                *out_app_modal = 1;
            return (int)j;
        }
    }
    return -1;
}

// Closes these windows of all programs. A program that takes the close request for one of its windows can
// show a question and stay. Another program cannot, so its connection ends, as a window manager does it.
// Open child/modal dialogs (such as unsaved-work prompts) and their blocked owner windows are preserved
// instead of being dismissed, and the topmost preserved dialog is returned in `*raised_dialog`.
// `all` also has the windows that nobody sees, because such a window can take the request too.
static void close_list(Display *d, Window root, const Window *windows, unsigned long n, const Window *all,
                       unsigned all_n, int may_end, Window *raised_dialog) {
    if (raised_dialog)
        *raised_dialog = None;
    if (!n)
        return;

    int owner_stack[64];
    unsigned char modal_stack[64];
    unsigned char blocked_stack[64];
    int *owner_of = n <= 64 ? owner_stack : malloc(n * sizeof(*owner_of));
    unsigned char *app_modal = n <= 64 ? modal_stack : calloc(n, sizeof(*app_modal));
    unsigned char *blocked = n <= 64 ? blocked_stack : calloc(n, sizeof(*blocked));
    if (!owner_of || !app_modal || !blocked) {
        if (owner_of != owner_stack)
            free(owner_of);
        if (app_modal != modal_stack)
            free(app_modal);
        if (blocked != blocked_stack)
            free(blocked);
        return;
    }
    if (n <= 64) {
        memset(app_modal, 0, n);
        memset(blocked, 0, n);
    }

    for (unsigned long i = 0; i < n; ++i) {
        int is_app_modal = 0;
        owner_of[i] = close_dialog_owner(d, root, windows, n, i, &is_app_modal);
        app_modal[i] = (unsigned char)is_app_modal;
    }

    // Break any cycle in WM_TRANSIENT_FOR chains so cyclic dialogs never deadlock each other.
    for (unsigned long i = 0; i < n; ++i) {
        int cur = owner_of[i];
        unsigned long hops = 0;
        while (cur >= 0 && hops < n) {
            if ((unsigned long)cur == i) {
                owner_of[i] = -1;
                break;
            }
            cur = owner_of[cur];
            ++hops;
        }
        if (hops == n)
            owner_of[i] = -1;
    }

    for (unsigned long i = 0; i < n; ++i) {
        if (owner_of[i] < 0)
            continue;
        int cur = owner_of[i];
        unsigned long hops = 0;
        while (cur >= 0 && hops < n) {
            blocked[cur] = 1;
            cur = owner_of[cur];
            ++hops;
        }
        if (app_modal[i]) {
            Window leader = window_leader(d, windows[i]);
            for (unsigned long k = 0; k < n; ++k) {
                if (k == i)
                    continue;
                if ((leader != None && window_leader(d, windows[k]) == leader) ||
                    same_program(d, windows[i], windows[k]))
                    blocked[k] = 1;
            }
        }
        if (raised_dialog)
            *raised_dialog = windows[i];
    }

    for (unsigned long i = 0; i < n; ++i) {
        if (owner_of[i] >= 0 || blocked[i])
            continue;
        if (takes_close_request(d, windows[i])) {
            ask_window_to_close(d, windows[i]);
            continue;
        }
        if (!may_end)
            continue;
        int has_protected = 0;
        for (unsigned long k = 0; k < n; ++k) {
            if (same_program(d, windows[k], windows[i]) && (owner_of[k] >= 0 || blocked[k])) {
                has_protected = 1;
                break;
            }
        }
        if (has_protected)
            continue;
        unsigned long first = 0;
        while (!same_program(d, windows[first], windows[i]))
            ++first;
        if (first == i && !program_takes_close_request(d, windows[i], windows, n) &&
            !program_takes_close_request(d, windows[i], all, all_n))
            XKillClient(d, windows[i]);
    }

    if (owner_of != owner_stack)
        free(owner_of);
    if (app_modal != modal_stack)
        free(app_modal);
    if (blocked != blocked_stack)
        free(blocked);
}

// A window manager puts each window into a frame, so its own list has the windows. The caller frees a list
// that is not NULL. `count` is zero without a window manager.
static unsigned char *managed_windows(Display *d, Window root, unsigned long *count) {
    Atom type = None;
    int format = 0;
    unsigned long rest = 0;
    unsigned char *list = NULL;
    XGetWindowProperty(d, root, XInternAtom(d, "_NET_CLIENT_LIST", False), 0, 1024, False,
                       XA_WINDOW, &type, &format, count, &rest, &list);
    if (type != XA_WINDOW || format != 32)
        *count = 0;
    return list;
}

// The windows whose program has not answered yet. A program without this message counts as answering.
static Window silent_windows[64];
static unsigned silent_count;

static void ask_windows(Display *d, const Window *windows, unsigned long n) {
    for (unsigned long i = 0; i < n && silent_count < 64; ++i) {
        XWindowAttributes attr;
        if (!XGetWindowAttributes(d, windows[i], &attr) || attr.map_state != IsViewable ||
            !takes_message(d, windows[i], "_NET_WM_PING"))
            continue;
        send_message(d, windows[i], "_NET_WM_PING");
        silent_windows[silent_count++] = windows[i];
    }
}

// Ask the programs if they still answer. A program sends the message back to the root window.
static void ping_programs(Display *d, Window root) {
    Window r, p, *children = NULL;
    unsigned child_count = 0;
    unsigned long count = 0;
    unsigned char *list = managed_windows(d, root, &count);
    silent_count = 0;
    if (count)
        ask_windows(d, (const Window *)list, count);
    else if (XQueryTree(d, root, &r, &p, &children, &child_count))
        ask_windows(d, children, child_count);
    if (list)
        XFree(list);
    if (children)
        XFree(children);
}

#ifndef CRANOS_X11_TEST
static void window_answers(Window w) {
    for (unsigned i = 0; i < silent_count; ++i)
        if (silent_windows[i] == w)
            silent_windows[i--] = silent_windows[--silent_count];
}

static void take_answer(Display *d, const XClientMessageEvent *ev) {
    if (ev->message_type == XInternAtom(d, "WM_PROTOCOLS", False) && ev->format == 32 &&
        (Atom)ev->data.l[0] == XInternAtom(d, "_NET_WM_PING", False))
        window_answers((Window)ev->data.l[2]);
}

// A window that is gone gives no answer. A window in the frame of a window manager ends without an event.
static int all_answered(Display *d) {
    for (unsigned i = silent_count; i-- > 0;) {
        XWindowAttributes attr;
        if (!XGetWindowAttributes(d, silent_windows[i], &attr))
            window_answers(silent_windows[i]);
    }
    return silent_count == 0;
}
#endif

static void close_windows(Display *d, Window root, struct x11_front *front) {
    Window r, p, *children = NULL;
    unsigned child_count = 0, shown = 0;
    if (!XQueryTree(d, root, &r, &p, &children, &child_count))
        children = NULL, child_count = 0;
    unsigned long count = 0;
    unsigned char *list = managed_windows(d, root, &count);
    Window raised_dialog = None;
    int managed = count > 0;
    if (count) {
        close_list(d, root, (const Window *)list, count, children, child_count, 1, &raised_dialog);
    } else if (child_count) {
        Window *apps = malloc(child_count * sizeof(*apps));
        for (unsigned i = 0; apps && i < child_count; ++i) {
            XWindowAttributes attr;
            if (XGetWindowAttributes(d, children[i], &attr) && is_app_window(&attr))
                apps[shown++] = children[i];
        }
        // Below a window manager without a list these windows are its own frames. It must not end.
        XWindowAttributes attr;
        managed = !XGetWindowAttributes(d, root, &attr) || (attr.all_event_masks & SubstructureRedirectMask);
        close_list(d, root, apps, shown, children, child_count, !managed, &raised_dialog);
        free(apps);
    }
    if (raised_dialog != None) {
        XRaiseWindow(d, raised_dialog);
        if (managed || has_property(d, root, "_NET_SUPPORTING_WM_CHECK", NULL)) {
            XEvent ev = {.xclient = {.type = ClientMessage, .window = raised_dialog, .format = 32}};
            ev.xclient.message_type = XInternAtom(d, "_NET_ACTIVE_WINDOW", False);
            ev.xclient.data.l[0] = 2; // The user asks, not an application.
            XSendEvent(d, root, False, SubstructureRedirectMask | SubstructureNotifyMask, &ev);
        }
        XFlush(d);
        if (front && !front->managed) {
            front_lock(front);
            front_arrange(front, raised_dialog, 0);
            front_unlock(front);
        }
    }
    if (list)
        XFree(list);
    if (children)
        XFree(children);
}

/* The copy of the display. The X server writes it into memory that it shares with this program, so the pixels need no
 * way through the connection. `shared` is empty when the X server cannot share memory. */
struct display_copy {
    Pixmap pixmap;
    GC gc;
    XImage *shared;
    XShmSegmentInfo memory;
};

static int g_share_failed;

static int share_error(Display *d, XErrorEvent *error) {
    (void)d;
    (void)error;
    g_share_failed = 1;
    return 0;
}

static Pixmap share_pixmap(Display *d, Window root, unsigned w, unsigned h, struct display_copy *copy) {
    int major, minor;
    Bool pixmaps = False;
    const unsigned depth = (unsigned)DefaultDepth(d, 0);
    if (!XShmQueryVersion(d, &major, &minor, &pixmaps) || !pixmaps || XShmPixmapFormat(d) != ZPixmap)
        return None;
    XImage *image = XShmCreateImage(d, DefaultVisual(d, 0), depth, ZPixmap, NULL, &copy->memory, w, h);
    if (!image)
        return None;
    Pixmap pixmap = None;
    copy->memory.shmid = shmget(IPC_PRIVATE, (size_t)image->bytes_per_line * h, IPC_CREAT | 0600);
    if (copy->memory.shmid >= 0) {
        copy->memory.shmaddr = image->data = shmat(copy->memory.shmid, NULL, 0);
        copy->memory.readOnly = False;
        if (image->data != (char *)-1) {
            XSync(d, False);
            g_share_failed = 0;
            XErrorHandler before = XSetErrorHandler(share_error);
            XShmAttach(d, &copy->memory);
            XSync(d, False);
            if (!g_share_failed) {
                pixmap = XShmCreatePixmap(d, root, image->data, &copy->memory, w, h, depth);
                XSync(d, False);
                if (g_share_failed) {
                    XShmDetach(d, &copy->memory);
                    XSync(d, False);
                    pixmap = None;
                }
            }
            XSetErrorHandler(before);
            if (!pixmap)
                shmdt(image->data);
        }
        // The memory ends with the last program that uses it.
        shmctl(copy->memory.shmid, IPC_RMID, NULL);
    }
    if (pixmap)
        copy->shared = image;
    else {
        image->data = NULL;
        XDestroyImage(image);
    }
    return pixmap;
}

static int open_copy(Display *d, Window root, unsigned w, unsigned h, struct display_copy *copy) {
    memset(copy, 0, sizeof(*copy));
    copy->pixmap = share_pixmap(d, root, w, h, copy);
    if (!copy->pixmap)
        copy->pixmap = XCreatePixmap(d, root, w, h, (unsigned)DefaultDepth(d, 0));
    if (!copy->pixmap)
        return 0;
    XGCValues all = {.subwindow_mode = IncludeInferiors, .graphics_exposures = False};
    copy->gc = XCreateGC(d, copy->pixmap, GCSubwindowMode | GCGraphicsExposures, &all);
    return 1;
}

static void close_copy(Display *d, struct display_copy *copy) {
    XFreeGC(d, copy->gc);
    XFreePixmap(d, copy->pixmap);
    if (copy->shared) {
        XShmDetach(d, &copy->memory);
        XSync(d, False);
        copy->shared->data = NULL;
        XDestroyImage(copy->shared);
        shmdt(copy->memory.shmaddr);
    }
}

// Reads a copy of the display. The X server paints a window with an alpha channel at the moment of the
// read. That sends an XDamageNotify event. In XGetImage of the display the event lands between the
// pixels, and libX11 ends the program.
static XImage *read_display(Display *d, Window root, struct display_copy *copy, unsigned w, unsigned h) {
    XCopyArea(d, root, copy->pixmap, copy->gc, 0, 0, w, h, 0, 0);
    if (!copy->shared)
        return XGetImage(d, copy->pixmap, 0, 0, w, h, AllPlanes, ZPixmap);
    XSync(d, False);
    return copy->shared;
}

static void end_picture(const struct display_copy *copy, XImage *image) {
    if (image != copy->shared)
        XDestroyImage(image);
}

static int has_window(Display *d, Window root) {
    Window top, parent, *children = NULL;
    unsigned count = 0;
    int found = 0;
    if (!XQueryTree(d, root, &top, &parent, &children, &count))
        return 1;
    for (unsigned i = 0; i < count && !found; ++i) {
        XWindowAttributes attr;
        found = XGetWindowAttributes(d, children[i], &attr) && attr.map_state == IsViewable;
    }
    if (children)
        XFree(children);
    return found;
}

// The layouts of the display. The program `loader` puts the layouts of `next` there. The pictures go on in
// this time. The next input of the desktop waits, so a key never meets the old layouts.
struct x11_keyboard {
    char layouts[12];
    struct keyboard_event next;
    pid_t loader;
};

extern char **environ;

// Start to load a keymap with one group for each layout into the X server.
static pid_t start_keymap(Display *d, const char *layouts) {
    char symbols[64] = "pc", keymap[512];
    size_t used = strlen(symbols);
    for (unsigned group = 0; layouts[group * 3]; ++group) {
        used += (size_t)snprintf(symbols + used, sizeof(symbols) - used, "+%.2s:%u", layouts + group * 3, group + 1);
        if (!layouts[group * 3 + 2])
            break;
    }
    int size = snprintf(keymap, sizeof(keymap),
                        "xkb_keymap { xkb_keycodes { include \"evdev+aliases(qwerty)\" }; xkb_types { include \"complete\" };"
                        " xkb_compat { include \"complete\" }; xkb_symbols { include \"%s+inet(evdev)\" }; };\n", symbols);
    int in[2];
    if (pipe(in))
        return 0;
    XSync(d, False);
    posix_spawn_file_actions_t files;
    posix_spawn_file_actions_init(&files);
    posix_spawn_file_actions_adddup2(&files, in[0], 0);
    posix_spawn_file_actions_addclose(&files, in[0]);
    posix_spawn_file_actions_addclose(&files, in[1]);
    posix_spawn_file_actions_addopen(&files, 1, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&files, 2, "/dev/null", O_WRONLY, 0);
    char *const command[] = {"xkbcomp", "-w", "0", "-", DisplayString(d), NULL};
    pid_t loader = 0;
    if (posix_spawnp(&loader, command[0], &files, NULL, command, environ))
        loader = 0;
    posix_spawn_file_actions_destroy(&files);
    // This side keeps the end for reading until the text is in the pipe. So a program that has ended does no harm.
    if (loader && write(in[1], keymap, (size_t)size) != size)
        fputs("x11: xkbcomp did not get the keymap\n", stderr);
    close(in[0]);
    close(in[1]);
    return loader;
}

static void lock_keys(Display *d, const struct keyboard_event *event) {
    XkbLockGroup(d, XkbUseCoreKbd, event->active);
    // The desktop has no Num Lock. Its number block gives digits.
    XkbLockModifiers(d, XkbUseCoreKbd, LockMask | Mod2Mask, (event->caps_lock ? LockMask : 0) | Mod2Mask);
}

// Take the layouts and the lock keys of the desktop.
static void set_keyboard(Display *d, uint32_t a, uint32_t b, struct x11_keyboard *keyboard) {
    if (!read_keyboard_event(a, b, &keyboard->next))
        return;
    if (!strcmp(keyboard->next.layouts, keyboard->layouts))
        lock_keys(d, &keyboard->next);
    else if (!(keyboard->loader = start_keymap(d, keyboard->next.layouts)))
        fputs("x11: xkbcomp does not start\n", stderr);
}

// Returns 1 until the new layouts are in the display. The old keymap stays when the new one fails.
static int keyboard_is_loading(Display *d, struct x11_keyboard *keyboard) {
    int status = 0;
    if (!keyboard->loader)
        return 0;
    pid_t ended = waitpid(keyboard->loader, &status, WNOHANG);
    if (!ended || (ended < 0 && errno == EINTR))
        return 1;
    keyboard->loader = 0;
    if (ended < 0 || status) {
        fprintf(stderr, "x11: no keymap for %s\n", keyboard->next.layouts);
        return 0;
    }
    memcpy(keyboard->layouts, keyboard->next.layouts, sizeof(keyboard->layouts));
    lock_keys(d, &keyboard->next);
    // The next key uses the other connection.
    XSync(d, False);
    return 0;
}

struct x11_canvas {
    unsigned w, h;
    size_t n;
    int native;
    uint32_t *last;
    uint32_t *rgba;
    struct display_copy copy;
    Damage damage;
    int has_damage;
    struct placed_list placed;
};

static int apply_x11_resize(Display *d, Window root, struct x11_randr *rr,
                            struct x11_canvas *c, struct frame_probe *probe,
                            unsigned req_w, unsigned req_h) {
    unsigned new_w = c->w, new_h = c->h;
    if (!x11_randr_resize(rr, d, root, req_w, req_h, &new_w, &new_h))
        return 0;
    size_t new_n = (size_t)new_w * new_h;
    uint32_t *new_last = calloc(new_n, sizeof(*new_last));
    uint32_t *new_rgba = c->native ? NULL : calloc(new_n, sizeof(*new_rgba));
    if (!new_last || (!c->native && !new_rgba)) {
        free(new_last);
        free(new_rgba);
        (void)x11_randr_resize(rr, d, root, c->w, c->h, &new_w, &new_h);
        return 0;
    }
    struct display_copy new_copy;
    if (!open_copy(d, root, new_w, new_h, &new_copy)) {
        free(new_last);
        free(new_rgba);
        (void)x11_randr_resize(rr, d, root, c->w, c->h, &new_w, &new_h);
        return 0;
    }
#ifndef CRANOS_X11_TEST
    keep_picture(0, NULL, 0, 0);
#endif
    free(c->last);
    free(c->rgba);
    close_copy(d, &c->copy);
    c->last = new_last;
    c->rgba = new_rgba;
    c->copy = new_copy;
    c->w = new_w;
    c->h = new_h;
    c->n = new_n;
    if (c->has_damage) {
        if (c->damage)
            XDamageDestroy(d, c->damage);
        c->damage = XDamageCreate(d, root, XDamageReportNonEmpty);
    }
    probe_resize(probe, new_w, new_h);
    XClearWindow(d, root);
    place_windows(d, root, (int)new_w, (int)new_h, &c->placed, 1);
    XFlush(d);
    return 1;
}

/* On a usual desktop the window manager made these names before the first program started. Some programs only look
 * for a name that is there. Such a program could not say that it takes a request to close. */
static void make_window_names(Display *d) {
    char *names[] = {"WM_PROTOCOLS", "WM_DELETE_WINDOW", "WM_TAKE_FOCUS", "WM_STATE"};
    Atom atoms[sizeof(names) / sizeof(names[0])];
    XInternAtoms(d, names, sizeof(names) / sizeof(names[0]), False, atoms);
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
    make_window_names(d);
    Window root = DefaultRootWindow(d);
    struct x11_canvas c = {
        .w = (unsigned)DisplayWidth(d, 0),
        .h = (unsigned)DisplayHeight(d, 0),
    };
    XWindowAttributes rat;
    if (XGetWindowAttributes(d, root, &rat) && rat.width > 0 && rat.height > 0) {
        c.w = (unsigned)rat.width;
        c.h = (unsigned)rat.height;
    }
    if (!c.w || !c.h || c.w > X11_MAX_SURFACE_W || c.h > X11_MAX_SURFACE_H)
        return 3;
    struct x11_randr rr;
    (void)x11_randr_init(&rr, d, root);
    unsigned init_w = 0, init_h = 0;
    if (x11_randr_parse_mode(getenv("CRANOS_X11_INIT_MODE"), &init_w, &init_h))
        (void)x11_randr_resize(&rr, d, root, init_w, init_h, &c.w, &c.h);
    struct x11_xsettings xset;
    x11_xsettings_init(&xset, d, root, x11_query_host_look(), x11_query_host_scale());
    xset.scale_poll_ms = probe_clock() / 1000000;
    const char *ready_path = getenv("CRANOS_X11_READY");
    if (ready_path && ready_path[0]) {
        int rfd = open(ready_path, O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
        if (rfd >= 0)
            close(rfd);
    }
    Visual *colors = DefaultVisual(d, 0);
    if (colors->red_mask != 0xff0000 || colors->green_mask != 0xff00 || colors->blue_mask != 0xff)
        return 5;
    struct frame_probe probe = {0};
    if (probe_init(&probe, getenv("CRANOS_INPUT_PROBE"), c.w, c.h))
        return 3;
    c.n = (size_t)c.w * c.h;
    const char *format = getenv("CRANOS_XRGB");
    c.native = format && !strcmp(format, "1");
    c.last = calloc(c.n, sizeof(*c.last));
    c.rgba = c.native ? NULL : calloc(c.n, sizeof(*c.rgba));
    if (!c.last || (!c.native && !c.rgba))
        return 4;
    unsigned char keys[256] = {0};
    struct x11_keyboard keyboard = {.layouts = "us"};
    int pressed = 0;
    int damage_event, damage_error;
    c.has_damage = XDamageQueryExtension(d, &damage_event, &damage_error);
    c.damage = c.has_damage ? XDamageCreate(d, root, XDamageReportNonEmpty) : None;
    int started = 0, dirty = 1, moved = 1, resize_present = 0;
    struct x11_front front;
    if (!front_open(&front))
        return 2;
    unsigned idle = 0;
    if (!open_copy(d, root, c.w, c.h, &c.copy))
        return 4;
    XSetWindowBackground(d, root, BACKGROUND);
    XClearWindow(d, root);
    // A program sends its answer to _NET_WM_PING to the root window. Qt does this with StructureNotifyMask.
    // The standard names SubstructureNotifyMask.
    XSelectInput(d, root, SubstructureNotifyMask | StructureNotifyMask);
#ifndef CRANOS_X11_TEST
    struct x11_clip_state xclip;
    xclip_init(d, root, &xclip);
    unsigned last_meta_wins = UINT_MAX, last_front = 0;
    int pinged = 0;
    uint64_t more_meta = 0;
    unsigned meta_ticks = 0;
    uint64_t inbox_ms = 0;
#endif
    // The time of the last input, event of the display or new picture.
    uint64_t busy_ms = probe_clock() / 1000000;
    for (;;) {
        int forced = resize_present;
        resize_present = 0;
#ifndef CRANOS_X11_TEST
        if (g_force_present) {
            g_force_present = 0;
            forced = 1;
            dirty = 1;
            // A new session of the desktop learns the windows and the layouts at the next tick.
            last_meta_wins = UINT_MAX;
            more_meta |= SURFACE_META_WOKE;
            meta_ticks = 0;
            x11_xsettings_tick(&xset, probe_clock() / 1000000, 1,
                               x11_query_host_look(), x11_query_host_scale());
        }
#endif
        // Keep polling input when the display is idle. A periodic refresh
        // covers servers that omit notifications for child windows. A display without a window
        // has no first picture.
        if (!c.damage || ++idle >= (started ? 30u : 10u)) {
            idle = 0;
            dirty |= started || has_window(d, root);
        }
        while (XPending(d)) {
            XEvent ev;
            XNextEvent(d, &ev);
            busy_ms = probe_clock() / 1000000;
            if (c.damage && ev.type == damage_event + XDamageNotify)
                dirty = 1;
            else if (rr.ready && ev.type == rr.event_base + X11_RR_SCREEN_CHANGE_NOTIFY)
                x11_randr_on_event(&rr, &ev);
            else if (ev.type == MapNotify || ev.type == UnmapNotify || ev.type == DestroyNotify) {
                moved = 1;
                if (!started && ev.type == MapNotify)
                    dirty = 1;
                // The next program can get the same window ID.
                if (ev.type == DestroyNotify)
                    placed_remove(&c.placed, ev.xdestroywindow.window);
            } else if (ev.type == SelectionClear) {
                x11_xsettings_on_selection_clear(&xset, &ev.xselectionclear);
            }
#ifndef CRANOS_X11_TEST
            else if (ev.type == ClientMessage && ev.xclient.window == root)
                take_answer(d, &ev.xclient);
            else if (ev.type == SelectionRequest)
                xclip_handle_selection_request(d, &xclip, &ev.xselectionrequest);
            else if (ev.type == SelectionNotify)
                xclip_handle_selection_notify(d, &xclip, &ev.xselection);
#endif
        }
        if (moved) {
            moved = 0;
            place_windows(d, root, (int)c.w, (int)c.h, &c.placed, 0);
            XFlush(d);
        }
        const uint64_t tick_ms = probe_clock() / 1000000;
        front_tick(&front, tick_ms);
        unsigned live_scale = X11_XSETTINGS_SCALE_UNKNOWN;
        unsigned live_look = X11_XSETTINGS_LOOK_UNKNOWN;
        if (!xset.use_test_scale && cranos_is_due(&xset.scale_poll_ms, tick_ms, 1000)) {
            live_scale = x11_query_host_scale();
            if (live_scale != X11_XSETTINGS_SCALE_UNKNOWN && live_scale != xset.last_scale_120)
                live_look = x11_query_host_look();
        }
        x11_xsettings_tick(&xset, tick_ms, 0, live_look, live_scale);
#ifndef CRANOS_X11_TEST
        const uint64_t now_ms = tick_ms;
        xclip_tick(d, &xclip, now_ms);
        // The desktop leaves a file or a link here that the person opened in this program.
        if (cranos_is_due(&inbox_ms, now_ms, 100))
            (void)cranos_inbox_poll(call);
        if (pinged && all_answered(d)) {
            pinged = 0;
            more_meta |= SURFACE_META_ANSWERED;
            meta_ticks = 0;
        }
        // A quiet guest makes few rounds. A click in the dock must know the program in front before that.
        if ((++meta_ticks % 20u) == 1u || front.launch != last_front) {
            x11_sync_surface_meta(d, root, front.launch, &last_meta_wins, &last_front, &more_meta);
            if (!first_frame)
                tell_windows(last_meta_wins != 0);
        }
#endif
        // Keep damage pending until we actually sample the latest frame.
        if (dirty && (!started || forced || !mirror.interval || mirror_ready(&mirror, probe_clock()))) {
            if (mirror.streaming)
                mirror_presented(&mirror, probe_clock());
            dirty = 0;
            idle = 0;
            if (c.damage)
                XDamageSubtract(d, c.damage, None, None);
            uint64_t begin = probe.press ? probe_clock() : 0;
            XImage *x;
            XEvent map;
            // A window can open just before the server reads the display. Its event then comes before
            // the image. Place the window and read again, so no frame shows it at the old place. A
            // program that opens windows all the time must not hold up the frames.
            int tries = 8;
            while ((x = read_display(d, root, &c.copy, c.w, c.h)) && tries-- &&
                   XCheckTypedEvent(d, MapNotify, &map)) {
                end_picture(&c.copy, x);
                place_windows(d, root, (int)c.w, (int)c.h, &c.placed, 0);
            }
            if (!x || x->bits_per_pixel != 32 || x->bytes_per_line != (int)c.w * 4 || x->byte_order != LSBFirst)
                return 5;
            uint64_t copied = probe.press ? probe_clock() : 0;
            const uint32_t *src = (const uint32_t *)x->data;
            if (!started) {
                for (size_t i = 0; i < c.n && !started; ++i)
                    started = (src[i] & 0xffffff) != 0 && (src[i] & 0xffffff) != BACKGROUND;
            }
            if (started && (forced || memcmp(src, c.last, c.n * 4))) {
                busy_ms = probe_clock() / 1000000;
#ifndef CRANOS_X11_TEST
                keep_picture(0, NULL, 0, 0);
#endif
                memcpy(c.last, src, c.n * 4);
                if (!c.native) {
                    for (size_t i = 0; i < c.n; ++i)
                        c.rgba[i] = 0xff000000 | (src[i] & 0xff) << 16 |
                                    (src[i] & 0xff00) | ((src[i] >> 16) & 0xff);
                }
                // The read is synchronous. The request begins both the
                // producer observation and readback phases on this path.
                if (probe_frame(&probe, src, begin, begin, copied, call) < 0)
                    return 7;
                if (call(c.native ? 0xc4a00008 : 0xc4a00004, (uintptr_t)(c.native ? src : c.rgba),
                         ((uint64_t)c.w << 32) | c.h, c.w * 4))
                    return 6;
#ifndef CRANOS_X11_TEST
                keep_picture(c.native ? 0xc4a00008 : 0xc4a00004, c.native ? c.last : c.rgba, c.w, c.h);
#endif
                // Tell the session that the window shows an application.
                if (first_frame) {
                    int fd = open(first_frame, O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
                    if (fd >= 0)
                        close(fd);
                    first_frame = NULL;
                }
            }
            end_picture(&c.copy, x);
        }
        XFlush(d);
        unsigned pending_rw = 0, pending_rh = 0;
        for (;;) {
            uint64_t e = keyboard_is_loading(d, &keyboard) ? 0 : call(0xc4a00002, 0, 0, 0);
            if (!e) {
                // The host can pause the whole vCPU on an empty poll.
                // Sleep inside Linux too so another guest thread can run
                // before the next poll, even on a single vCPU.
                if (pending_rw && pending_rh) {
                    if (apply_x11_resize(d, root, &rr, &c, &probe, pending_rw, pending_rh)) {
                        dirty = 1;
                        resize_present = 1;
                        x11_xsettings_tick(&xset, probe_clock() / 1000000, 0,
                                           X11_XSETTINGS_LOOK_UNKNOWN, x11_query_host_scale());
                    }
                    pending_rw = 0;
                    pending_rh = 0;
                    break;
                }
                x11_rest(d, x11_xsettings_poll_fd(&xset), dirty ? 0 : probe_clock() / 1000000 - busy_ms);
                break;
            }
            busy_ms = probe_clock() / 1000000;
            if (mirror.interval)
                mirror_input(&mirror, probe_clock());
            probe_event(&probe, e, c.last);
            unsigned a = (e >> 24) & 0xffffff, b = e & 0xffffff;
            switch (e >> 48) {
            case 1:
                if (pending_rw && pending_rh) {
                    if (apply_x11_resize(d, root, &rr, &c, &probe, pending_rw, pending_rh)) {
                        dirty = 1;
                        resize_present = 1;
                    }
                    pending_rw = 0;
                    pending_rh = 0;
                }
                if (a < c.w && b < c.h)
                    XTestFakeMotionEvent(front.d, 0, (int)a, (int)b, 0);
                break;
            case 2:
                if (a != 272)
                    break;
                pressed = !!b;
                if (pressed)
                    front_press(&front, 1);
                else
                    XTestFakeButtonEvent(front.d, 1, False, 0);
                break;
            case 3:
                if (a < 248)
                    front_key(&front, a + 8, keys[a + 8] = !!b);
                break;
            case CRANOS_EV_KEYBOARD:
                set_keyboard(d, a, b, &keyboard);
                break;
            case 4:
                if (a >= 4 && a <= 7 && b <= 32) {
                    for (unsigned i = 0; i < b; ++i) {
                        XTestFakeButtonEvent(front.d, a, True, 0);
                        XTestFakeButtonEvent(front.d, a, False, 0);
                    }
                }
                break;
            case 5:
                if (a && b) {
                    pending_rw = a;
                    pending_rh = b;
                }
                break;
            case 6:
                if (!a) {
                    if (pressed)
                        XTestFakeButtonEvent(front.d, 1, False, 0);
                    pressed = 0;
                    for (int i = 8; i < 256; ++i)
                        if (keys[i])
                            front_key(&front, (unsigned)i, keys[i] = 0);
                }
                break;
            case 8:
                if (b) {
                    if (!front_next(&front))
                        next_window(d, root);
                } else if (ctl_fifo) {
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
            case CRANOS_EV_SHOW:
                front_show(&front, b, a);
                break;
            case 9:
                if (!a) {
                    person_quits();
                    close_windows(d, root, &front);
                } else if (a == 2) {
                    ping_programs(d, root);
#ifndef CRANOS_X11_TEST
                    pinged = 1;
#endif
                } else if (!ask_session_to_end()) {
                    x11_xsettings_fini(&xset);
                    x11_randr_fini(&rr);
                    return 0;
                }
                break;
            }
            // The next key uses the other connection. The server must know this event before it.
            XSync(d, False);
            XFlush(front.d);
            probe_flush(&probe);
        }
    }
}

#if !defined(CRANOS_X11_TEST) && !defined(CRANOS_X11_CALL_TEST)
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
