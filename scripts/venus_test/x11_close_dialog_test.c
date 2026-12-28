/* Live Xvfb integration tests verifying that X11 session close (`close_windows`) preserves
 * open transient/modal confirmation dialogs and their blocked owner windows instead of
 * dismissing the question as Cancel, while still closing normal windows and standalone dialogs. */
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <assert.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t call(uint64_t op, uintptr_t a, uint64_t b, uint64_t c) {
    (void)op;
    (void)a;
    (void)b;
    (void)c;
    return 0;
}

#define CRANOS_X11_TEST
#include "../linux_app/x11.c"

static Window create_win(Display *d, int x, int y, unsigned w, unsigned h, int takes_close) {
    Window win = XCreateSimpleWindow(d, DefaultRootWindow(d), x, y, w, h, 0, 0, 0x336699);
    if (takes_close) {
        Atom del = XInternAtom(d, "WM_DELETE_WINDOW", False);
        XSetWMProtocols(d, win, &del, 1);
    }
    XMapWindow(d, win);
    XSync(d, False);
    return win;
}

static void set_atom_prop(Display *d, Window w, const char *prop, const char *val) {
    Atom a = XInternAtom(d, val, False);
    XChangeProperty(d, w, XInternAtom(d, prop, False), XA_ATOM, 32, PropModeReplace,
                    (const unsigned char *)&a, 1);
    XSync(d, False);
}

static void set_leader(Display *d, Window w, Window leader) {
    XChangeProperty(d, w, XInternAtom(d, "WM_CLIENT_LEADER", False), XA_WINDOW, 32, PropModeReplace,
                    (const unsigned char *)&leader, 1);
    XSync(d, False);
}

static int count_delete_messages(Display *d, Window target) {
    Atom wm_protocols = XInternAtom(d, "WM_PROTOCOLS", False);
    Atom wm_delete = XInternAtom(d, "WM_DELETE_WINDOW", False);
    XSync(d, False);
    int hits = 0;
    XEvent ev;
    while (XCheckTypedWindowEvent(d, target, ClientMessage, &ev)) {
        if (ev.xclient.message_type == wm_protocols && (Atom)ev.xclient.data.l[0] == wm_delete)
            ++hits;
    }
    return hits;
}

static Window topmost_window(Display *d) {
    Window r, p, *children = NULL;
    unsigned n = 0;
    assert(XQueryTree(d, DefaultRootWindow(d), &r, &p, &children, &n) && n > 0);
    Window top = children[n - 1];
    XFree(children);
    return top;
}

static jmp_buf g_io_jmp;
static Display *g_expected_killed;
static int g_killed_seen;

static int on_io_error(Display *d) {
    assert(d == g_expected_killed);
    g_killed_seen = 1;
    longjmp(g_io_jmp, 1);
}

static int connection_alive(Display *d) {
    g_killed_seen = 0;
    if (!setjmp(g_io_jmp))
        XSync(d, True);
    return !g_killed_seen;
}

/* Case 1: Main window receives WM_DELETE_WINDOW -> spawns modal transient dialog ("Unsaved changes?") ->
 * second close_windows arrives -> dialog & main window get ZERO WM_DELETE_WINDOW and dialog stays on top. */
static void test_spawned_question_dialog_survives_second_close(Display *bridge, Window root,
                                                               struct x11_front *front) {
    Display *app = XOpenDisplay(NULL);
    assert(app != NULL);
    Window main_w = create_win(app, 20, 20, 200, 140, 1);

    close_windows(bridge, root, front);
    XSync(bridge, False);
    assert(count_delete_messages(app, main_w) == 1);

    /* App opens a transient modal confirmation dialog and lowers it behind main_w to test raising. */
    Window dlg = create_win(app, 40, 40, 140, 80, 1);
    XSetTransientForHint(app, dlg, main_w);
    set_atom_prop(app, dlg, "_NET_WM_STATE", "_NET_WM_STATE_MODAL");
    XRaiseWindow(app, main_w);
    XSync(app, False);
    assert(topmost_window(bridge) == main_w);

    /* Second close_windows (repeated Quit/Reboot): must NOT dismiss dlg or re-ask main_w, and must raise dlg. */
    close_windows(bridge, root, front);
    XSync(bridge, False);
    assert(count_delete_messages(app, dlg) == 0);
    assert(count_delete_messages(app, main_w) == 0);
    assert(topmost_window(bridge) == dlg);
    assert(front->active == dlg);

    /* Once the user dismisses the dialog, a subsequent close_windows closes main_w normally. */
    XDestroyWindow(app, dlg);
    XSync(app, False);
    close_windows(bridge, root, front);
    XSync(bridge, False);
    assert(count_delete_messages(app, main_w) == 1);

    XCloseDisplay(app);
    XSync(bridge, False);
    puts("PASS spawned question dialog survives repeated close and rises to front");
}

/* Case 2: Already-open _NET_WM_WINDOW_TYPE_DIALOG + _NET_WM_STATE_MODAL (without WM_TRANSIENT_FOR,
 * matched by WM_CLIENT_LEADER across two main windows) protects its app while an unrelated app closes. */
static void test_app_modal_type_dialog_and_unrelated_app(Display *bridge, Window root,
                                                         struct x11_front *front) {
    Display *app_b = XOpenDisplay(NULL);
    Display *app_c = XOpenDisplay(NULL);
    assert(app_b && app_c);

    Window b1 = create_win(app_b, 10, 10, 160, 100, 1);
    Window b2 = create_win(app_b, 30, 30, 160, 100, 1);
    Window bd = create_win(app_b, 50, 50, 120, 70, 1);
    set_leader(app_b, b1, b1);
    set_leader(app_b, b2, b1);
    set_leader(app_b, bd, b1);
    set_atom_prop(app_b, bd, "_NET_WM_WINDOW_TYPE", "_NET_WM_WINDOW_TYPE_DIALOG");
    set_atom_prop(app_b, bd, "_NET_WM_STATE", "_NET_WM_STATE_MODAL");

    Window c1 = create_win(app_c, 80, 20, 140, 100, 1);

    close_windows(bridge, root, front);
    XSync(bridge, False);
    assert(count_delete_messages(app_b, bd) == 0);
    assert(count_delete_messages(app_b, b1) == 0);
    assert(count_delete_messages(app_b, b2) == 0);
    assert(count_delete_messages(app_c, c1) == 1);
    assert(topmost_window(bridge) == bd);

    XCloseDisplay(app_b);
    XCloseDisplay(app_c);
    XSync(bridge, False);
    puts("PASS app-modal _NET_WM_WINDOW_TYPE_DIALOG protects its app while sibling apps close");
}

/* Case 3: Two main windows of one program where only M1 has a window-transient dialog D ->
 * D and M1 are preserved, while unblocked M2 receives WM_DELETE_WINDOW. */
static void test_window_transient_leaves_sibling_closeable(Display *bridge, Window root,
                                                           struct x11_front *front) {
    Display *app = XOpenDisplay(NULL);
    assert(app != NULL);
    Window m1 = create_win(app, 10, 10, 140, 100, 1);
    Window m2 = create_win(app, 20, 20, 140, 100, 1);
    Window d1 = create_win(app, 30, 30, 120, 80, 1);
    XSetTransientForHint(app, d1, m1);
    XSync(app, False);

    close_windows(bridge, root, front);
    XSync(bridge, False);
    assert(count_delete_messages(app, d1) == 0);
    assert(count_delete_messages(app, m1) == 0);
    assert(count_delete_messages(app, m2) == 1);

    XCloseDisplay(app);
    XSync(bridge, False);
    puts("PASS window-transient dialog protects its owner while unblocked sibling closes");
}

/* Case 4: Standalone top-level dialog with no live parent/main window still receives WM_DELETE_WINDOW. */
static void test_standalone_dialog_closes_normally(Display *bridge, Window root,
                                                   struct x11_front *front) {
    Display *app = XOpenDisplay(NULL);
    assert(app != NULL);
    Window standalone = create_win(app, 20, 20, 140, 80, 1);
    set_atom_prop(app, standalone, "_NET_WM_WINDOW_TYPE", "_NET_WM_WINDOW_TYPE_DIALOG");

    close_windows(bridge, root, front);
    XSync(bridge, False);
    assert(count_delete_messages(app, standalone) == 1);

    XCloseDisplay(app);
    XSync(bridge, False);
    puts("PASS standalone dialog without parent closes normally");
}

/* Case 5: XKillClient skips a non-WM_DELETE_WINDOW client that has an open child dialog,
 * while still ending a normal non-WM_DELETE_WINDOW client with no dialog. */
static void test_kill_client_respects_open_dialog(Display *bridge, Window root,
                                                  struct x11_front *front) {
    Display *protected_app = XOpenDisplay(NULL);
    Display *silent_app = XOpenDisplay(NULL);
    assert(protected_app && silent_app);

    Window p_main = create_win(protected_app, 10, 10, 120, 90, 0);
    Window p_dlg = create_win(protected_app, 20, 20, 100, 70, 0);
    XSetTransientForHint(protected_app, p_dlg, p_main);
    XSync(protected_app, False);

    (void)create_win(silent_app, 50, 50, 120, 90, 0);

    XSetIOErrorHandler(on_io_error);
    g_expected_killed = silent_app;
    close_windows(bridge, root, front);
    XSync(bridge, False);

    assert(connection_alive(protected_app));
    assert(!connection_alive(silent_app));

    XCloseDisplay(protected_app);
    XSync(bridge, False);
    puts("PASS XKillClient preserves non-WM_DELETE_WINDOW client with open dialog");
}

/* Case 6: Managed WM mode (_NET_CLIENT_LIST + _NET_SUPPORTING_WM_CHECK) emits _NET_ACTIVE_WINDOW
 * for the preserved dialog and does not dismiss it. */
static void test_managed_wm_activates_preserved_dialog(Display *bridge, Window root,
                                                       struct x11_front *front) {
    Display *wm = XOpenDisplay(NULL);
    Display *app = XOpenDisplay(NULL);
    assert(wm && app);
    XSelectInput(wm, root, SubstructureNotifyMask);
    Window main_w = create_win(app, 10, 10, 160, 120, 1);
    Window dlg = create_win(app, 30, 30, 100, 70, 1);
    XSetTransientForHint(app, dlg, main_w);
    XSync(app, False);

    Window list[2] = {main_w, dlg};
    XChangeProperty(wm, root, XInternAtom(wm, "_NET_SUPPORTING_WM_CHECK", False), XA_WINDOW, 32,
                    PropModeReplace, (const unsigned char *)&main_w, 1);
    XChangeProperty(wm, root, XInternAtom(wm, "_NET_CLIENT_LIST", False), XA_WINDOW, 32,
                    PropModeReplace, (const unsigned char *)list, 2);
    XSync(wm, False);

    close_windows(bridge, root, front);
    XSync(bridge, False);
    XSync(wm, False);

    assert(count_delete_messages(app, dlg) == 0);
    assert(count_delete_messages(app, main_w) == 0);

    Atom active_atom = XInternAtom(wm, "_NET_ACTIVE_WINDOW", False);
    int got_activate = 0;
    XEvent ev;
    while (XCheckTypedEvent(wm, ClientMessage, &ev)) {
        if (ev.xclient.message_type == active_atom && ev.xclient.window == dlg &&
            ev.xclient.data.l[0] == 2)
            got_activate = 1;
    }
    assert(got_activate == 1);

    XDeleteProperty(wm, root, XInternAtom(wm, "_NET_CLIENT_LIST", False));
    XDeleteProperty(wm, root, XInternAtom(wm, "_NET_SUPPORTING_WM_CHECK", False));
    XCloseDisplay(app);
    XCloseDisplay(wm);
    XSync(bridge, False);
    puts("PASS managed WM mode activates preserved dialog via _NET_ACTIVE_WINDOW");
}

int main(void) {
    (void)run_x11;
    Display *bridge = XOpenDisplay(NULL);
    assert(bridge != NULL);
    XSetErrorHandler(x11_error);
    Window root = DefaultRootWindow(bridge);
    struct x11_front front;
    assert(front_open(&front));

    test_spawned_question_dialog_survives_second_close(bridge, root, &front);
    test_app_modal_type_dialog_and_unrelated_app(bridge, root, &front);
    test_window_transient_leaves_sibling_closeable(bridge, root, &front);
    test_standalone_dialog_closes_normally(bridge, root, &front);
    test_kill_client_respects_open_dialog(bridge, root, &front);
    test_managed_wm_activates_preserved_dialog(bridge, root, &front);

    XCloseDisplay(front.d);
    XCloseDisplay(bridge);
    return 0;
}
