// Observe the real Xwayland root instead of calling CranOS hypercalls under QEMU.
#define _DEFAULT_SOURCE
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/XTest.h>
#include <glob.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static Display *d;
static Window root;

static void key(KeySym sym, KeySym modifier) {
    if (modifier)
        XTestFakeKeyEvent(d, XKeysymToKeycode(d, modifier), True, 0);
    XTestFakeKeyEvent(d, XKeysymToKeycode(d, sym), True, 0);
    XTestFakeKeyEvent(d, XKeysymToKeycode(d, sym), False, 0);
    if (modifier)
        XTestFakeKeyEvent(d, XKeysymToKeycode(d, modifier), False, 0);
}

static void navigate(const char *url) {
    key(XK_l, XK_Control_L);
    XSync(d, False);
    usleep(200000);
    for (; *url; ++url) {
        key(*url == ':' ? XK_semicolon : (KeySym)*url, *url == ':' ? XK_Shift_L : 0);
        XSync(d, False);
        usleep(30000);
    }
    key(XK_Return, 0);
    XSync(d, False);
}

// Chrome 158 downloads the GPU report. Only print the renderer and feature rows.
static int gpu_report(void) {
    for (int attempt = 0; attempt < 60; ++attempt) {
        glob_t matches = {0};
        if (!glob("Downloads/about-gpu-*.txt", 0, NULL, &matches)) {
            FILE *file = fopen(matches.gl_pathv[0], "r");
            globfree(&matches);
            if (!file)
                return 0;
            char line[2048];
            while (fgets(line, sizeof(line), file))
                if (!strncmp(line, "GL_RENDERER", 11) ||
                    (!strncmp(line, "*   ", 4) && strstr(line, "Hardware accelerated")))
                    fputs(line, stdout);
            fclose(file);
            return 1;
        }
        globfree(&matches);
        usleep(100000);
    }
    return 0;
}

static void copy_page_text(void) {
    Atom clipboard = XInternAtom(d, "CLIPBOARD", False);
    Atom utf8 = XInternAtom(d, "UTF8_STRING", False);
    Atom property = XInternAtom(d, "TEST_REPORT", False);
    Window w = XCreateSimpleWindow(d, root, 0, 0, 1, 1, 0, 0, 0);
    key(XK_a, XK_Control_L);
    key(XK_c, XK_Control_L);
    XSync(d, False);
    usleep(300000);
    XConvertSelection(d, clipboard, utf8, property, w, CurrentTime);
    for (int i = 0; i < 50; i++) {
        XEvent e;
        if (XCheckTypedWindowEvent(d, w, SelectionNotify, &e)) {
            Atom type;
            int format;
            unsigned long count, left;
            unsigned char *data = NULL;
            if (e.xselection.property != None &&
                XGetWindowProperty(d, w, property, 0, 65536, True, utf8, &type, &format, &count, &left,
                                   &data) == Success &&
                data) {
                printf("REPORT\n%.*s\n", (int)count, data);
                XFree(data);
            }
            break;
        }
        usleep(20000);
    }
    XDestroyWindow(d, w);
}

static unsigned long pixel(int x, int y) {
    XImage *image = XGetImage(d, root, x, y, 1, 1, AllPlanes, ZPixmap);
    if (!image)
        exit(1);
    unsigned long rgb = XGetPixel(image, 0, 0) & 0xffffff;
    XDestroyImage(image);
    return rgb;
}

int main(void) {
    setbuf(stdout, NULL);
    for (int i = 0; !d && i < 80; ++i) {
        d = XOpenDisplay(NULL);
        if (!d)
            usleep(50000);
    }
    if (!d)
        return 1;
    int op, event, error;
    if (!XQueryExtension(d, "DRI3", &op, &event, &error)) {
        puts("FAIL_DRI3");
        return 1;
    }
    puts("PASS_DRI3");
    root = DefaultRootWindow(d);
    if (!strcmp(getenv("TEST_APP"), "chrome")) {
        sleep(6);
        navigate("chrome://gpu");
        sleep(3);
        XTestFakeMotionEvent(d, 0, 90, 120, 0);
        XTestFakeButtonEvent(d, 1, True, 0);
        XTestFakeButtonEvent(d, 1, False, 0);
        XSync(d, False);
        if (!gpu_report()) {
            puts("Chrome did not download the GPU report");
            return 1;
        }
        navigate("chrome://sandbox");
        sleep(1);
        copy_page_text();
        navigate("file:///webgpu.html");
        for (int t = 0; t < 100 && pixel(520, 360) != 0x00ff00; ++t)
            usleep(100000);
        int presented = pixel(520, 360) == 0x00ff00;
        copy_page_text();
        if (!presented)
            return 1;
        puts("PASS_WEBGPU_CANVAS");
        navigate("file:///scroll.html");
        sleep(2);

        XTestFakeMotionEvent(d, 0, 520, 360, 0);
        // A solid fill alone missed a bad row pitch at width 1120. Check a vertical edge.
        XImage *edge = XGetImage(d, root, 127, 240, 2, 240, AllPlanes, ZPixmap);
        if (!edge)
            return 1;
        for (int row = 0; row < 240; ++row) {
            if ((XGetPixel(edge, 0, row) & 0xffffff) != 0x118844 ||
                (XGetPixel(edge, 1, row) & 0xffffff) != 0xdd7722) {
                printf("Wrong Chrome column at row %d\n", row);
                return 1;
            }
        }
        XDestroyImage(edge);
        unsigned long before = pixel(520, 360);
        for (int i = 0; i < 8; ++i) {
            XTestFakeButtonEvent(d, 5, True, 0);
            XTestFakeButtonEvent(d, 5, False, 0);
        }
        XSync(d, False);
        sleep(1);
        unsigned long after = pixel(520, 360);
        printf("Wheel pixels %06lx -> %06lx\n", before, after);
        if (before != 0xdd7722 || after != 0x3388cc)
            return 1;
        puts("PASS_SCROLL_PIXELS");
        return 0;
    }
    if (!strcmp(getenv("TEST_APP"), "wine")) {
        for (int t = 0; t < 400; ++t) {
            usleep(100000);
            if (pixel(80, 60) != 0xff0000)
                continue;
            XImage *im = XGetImage(d, root, 0, 0, 320, 240, AllPlanes, ZPixmap);
            if (!im)
                return 1;
            int good = 0;
            unsigned colors[] = {0xff0000, 0x00ff00, 0x0000ff, 0x00ffff};
            for (int y = 0; y < 240; ++y)
                for (int x = 0; x < 320; ++x)
                    good += (XGetPixel(im, x, y) & 0xffffff) == colors[y / 120 * 2 + x / 160];
            XDestroyImage(im);
            printf("Quad pixels %d/76800\n", good);
            if (good == 320 * 240) {
                puts("PASS_QUAD_PIXELS");
                break;
            }
        }
    }
    pause();
    return 1;
}
