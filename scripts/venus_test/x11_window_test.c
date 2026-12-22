// Run on a private Xvfb. A client destroys its window while the real bridge
// reads the window list. The bridge must keep the session alive.
#include <X11/Xlib.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
static Status query_tree(Display *, Window, Window *, Window *, Window **, unsigned *);
static Status window_attributes(Display *, Window, XWindowAttributes *);
#define CRANOS_X11_CALL_TEST
#define XQueryTree query_tree
#define XGetWindowAttributes window_attributes
#define main run_x11
#include "../linux_app/x11.c"
#undef main
#undef XGetWindowAttributes
#undef XQueryTree

static Display *client;
static Window stable, victim;
static unsigned scans, lost_before_attributes, lost_before_property, reports;

static Window window(int x) {
    Window w = XCreateSimpleWindow(client, DefaultRootWindow(client), x, 0, 100, 100, 0, 0, 0x1122cc);
    XMapWindow(client, w);
    XSync(client, False);
    return w;
}

static void destroy(void) {
    XDestroyWindow(client, victim);
    XSync(client, False);
    victim = None;
}

static Status query_tree(Display *d, Window root, Window *r, Window *p, Window **children, unsigned *n) {
    if (!victim)
        victim = window(100);
    Status ok = XQueryTree(d, root, r, p, children, n);
    if (++scans == 2) {
        destroy();
        ++lost_before_attributes;
    }
    return ok;
}

static Status window_attributes(Display *d, Window w, XWindowAttributes *attr) {
    int last = scans == 4 && w == victim;
    Status ok = XGetWindowAttributes(d, w, attr);
    if (last) {
        assert(ok);
        destroy();
        ++lost_before_property;
    }
    return ok;
}

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)dims;
    (void)stride;
    if (op == HC_SURFACE_META) {
        ++reports;
        assert(ptr == 0);
    }
    if (scans == 6) {
        assert(lost_before_attributes == 1 && lost_before_property == 1 && reports);
        puts("PASS window destroyed before its attributes and before its property");
        exit(0);
    }
    return 0;
}

int main(void) {
    client = XOpenDisplay(NULL);
    assert(client);
    stable = window(0);
    assert(stable);
    return run_x11();
}
