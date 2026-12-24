// Run on a private Xvfb of 3840x2160. Exercises initial RandR mode sizing, dynamic shrink/grow,
// coalesced continuous drag without mode accumulation, single-window refitting (both fillable
// and fixed-size), >1920x1080 frames, clamping, and fallback when libXrandr is unavailable.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
#define CRANOS_X11_CALL_TEST
#include "../linux_app/x11.c"

static Display *client;
static Window root, app_win, front_win, dialog_win;
static int fixed_mode_fallback;
static unsigned last_w, last_h, frame_count, poll_count;
static unsigned last_red_pixels;
static uint64_t queue[32];
static unsigned q_head, q_tail;
static int stage;
static char ready_file[128];

static void push_event(uint64_t ev) {
    assert(q_tail < sizeof(queue) / sizeof(queue[0]));
    queue[q_tail++] = ev;
}

static uint64_t resize_ev(unsigned w, unsigned h) {
    return (5ULL << 48) | ((uint64_t)w << 24) | h;
}

static void assert_window_size(Window win, int want_w, int want_h, const char *label) {
    XWindowAttributes at;
    XSync(client, False);
    assert(XGetWindowAttributes(client, win, &at));
    if (at.width != want_w || at.height != want_h) {
        fprintf(stderr, "FAIL %s: window is %dx%d, want %dx%d\n", label, at.width, at.height, want_w, want_h);
        exit(1);
    }
}

static int randr_mode_count(void) {
    struct x11_randr rr;
    if (!x11_randr_init(&rr, client, root))
        return -1;
    struct x11_rr_screen_resources *res = rr.get_screen_resources(client, root);
    int n = res ? res->nmode : -1;
    if (res)
        rr.free_screen_resources(res);
    x11_randr_fini(&rr);
    return n;
}

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    if (op == 0xc4a00004ULL || op == 0xc4a00008ULL) {
        unsigned fw = (unsigned)(dims >> 32);
        unsigned fh = (unsigned)(dims & 0xffffffffU);
        assert(ptr != 0 && fw >= 64 && fh >= 64 && stride == fw * 4U);
        last_w = fw;
        last_h = fh;
        // Count pure red pixels (0xff0000 in XRGB or 0xff0000ff in RGBA).
        const uint32_t *px = (const uint32_t *)ptr;
        unsigned red = 0;
        uint32_t red_rgb = (op == 0xc4a00008ULL) ? 0x00ff0000U : 0x000000ffU;
        for (size_t i = 0; i < (size_t)fw * fh; ++i) {
            if ((px[i] & 0x00ffffffU) == red_rgb)
                ++red;
        }
        last_red_pixels = red;
        ++frame_count;
        return 0;
    }
    if (op != 0xc4a00002ULL)
        return 0;
    if (q_head < q_tail) {
        uint64_t ev = queue[q_head++];
        if (q_head == q_tail)
            q_head = q_tail = 0;
        return ev;
    }
    ++poll_count;
    if (fixed_mode_fallback) {
        if (stage == 0 && frame_count >= 1) {
            assert(last_w == 320 && last_h == 200);
            push_event(resize_ev(240, 160));
            stage = 1;
            poll_count = 0;
        } else if (stage == 1 && poll_count >= 8) {
            assert(last_w == 320 && last_h == 200);
            assert_window_size(app_win, 320, 200, "fallback ignores resize");
            puts("PASS fallback without libXrandr keeps fixed size");
            push_event((9ULL << 48) | (1ULL << 24));
            stage = 2;
        }
        return 0;
    }

    switch (stage) {
    case 0:
        if (frame_count >= 1) {
            assert(access(ready_file, F_OK) == 0);
            assert(last_w == 1120 && last_h == 700);
            assert_window_size(app_win, 1120, 700, "initial mode 1120x700");
            puts("PASS initial mode 1120x700 and ready file");
            push_event(resize_ev(900, 540));
            stage = 1;
            poll_count = 0;
        }
        break;
    case 1:
        if (last_w == 900 && last_h == 540) {
            assert_window_size(app_win, 900, 540, "shrink to 900x540");
            puts("PASS shrink to 900x540");
            // Burst of coalesced drag events followed by pointer motion inside new bounds.
            push_event(resize_ev(960, 580));
            push_event(resize_ev(1080, 640));
            push_event(resize_ev(1240, 720));
            push_event(resize_ev(1440, 820));
            push_event((1ULL << 48) | (1400ULL << 24) | 800ULL);
            stage = 2;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 2:
        if (last_w == 1440 && last_h == 820) {
            assert_window_size(app_win, 1440, 820, "coalesced drag grow to 1440x820");
            puts("PASS coalesced drag grow to 1440x820");
            // Shrink below half of target, then jump >2x to >1920x1080 (2560x1440).
            push_event(resize_ev(400, 300));
            stage = 3;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 3:
        if (last_w == 400 && last_h == 300) {
            assert_window_size(app_win, 400, 300, "small shrink 400x300");
            push_event(resize_ev(2560, 1440));
            stage = 4;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 4:
        if (last_w == 2560 && last_h == 1440) {
            assert_window_size(app_win, 2560, 1440, "grow >2x to 2560x1440");
            // Verify step-by-step drag does not leak RandR modes.
            stage = 5;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 5: {
        static const unsigned steps[][2] = {
            {1000, 600}, {1040, 620}, {1080, 640}, {1120, 660},
            {1160, 680}, {1200, 700}, {1280, 740}, {1360, 780},
        };
        static size_t idx = 0;
        if (idx == 0) {
            push_event(resize_ev(steps[0][0], steps[0][1]));
            idx = 1;
            poll_count = 0;
        } else if (last_w == steps[idx - 1][0] && last_h == steps[idx - 1][1]) {
            if (idx < sizeof(steps) / sizeof(steps[0])) {
                push_event(resize_ev(steps[idx][0], steps[idx][1]));
                ++idx;
                poll_count = 0;
            } else {
                int modes = randr_mode_count();
                assert(modes > 0 && modes <= 3);
                printf("PASS multi-step drag kept RandR mode count bounded (%d)\n", modes);
                // Clamp below minimum and above maximum.
                push_event(resize_ev(20, 30));
                stage = 6;
                poll_count = 0;
            }
        } else {
            assert(poll_count < 40);
        }
        break;
    }
    case 6:
        if (last_w == 64 && last_h == 64) {
            push_event(resize_ev(5000, 3000));
            stage = 7;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 7:
        if (last_w == 3840 && last_h == 2160) {
            assert_window_size(app_win, 3840, 2160, "clamped max 3840x2160");
            puts("PASS clamp min 64x64 and max 3840x2160");
            // Replace with a fixed-size window and verify re-centering without stretching.
            XDestroyWindow(client, app_win);
            app_win = XCreateSimpleWindow(client, root, 0, 0, 200, 150, 0, 0, 0x22aa44);
            XSizeHints hints = {.flags = PMaxSize, .max_width = 200, .max_height = 150};
            XSetWMNormalHints(client, app_win, &hints);
            XMapWindow(client, app_win);
            XSync(client, False);
            push_event(resize_ev(800, 600));
            stage = 8;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 8:
        if (last_w == 800 && last_h == 600 && poll_count >= 5) {
            XWindowAttributes at;
            XSync(client, False);
            assert(XGetWindowAttributes(client, app_win, &at));
            assert(at.width == 200 && at.height == 150);
            assert(at.x == 300 && at.y == 225);
            puts("PASS fixed-size window re-centers on resize");
            // Two programs share one display: lower is full red, front opens lower/smaller.
            // Front must cover the whole display (zero red pixels visible), with a dialog kept
            // at its own size in the middle of the front program, both before and after resize.
            XDestroyWindow(client, app_win);
            app_win = XCreateSimpleWindow(client, root, 0, 0, 800, 600, 0, 0, 0xff0000);
            XMapWindow(client, app_win);
            front_win = XCreateSimpleWindow(client, root, 0, 40, 700, 520, 0, 0, 0x0044cc);
            XMapWindow(client, front_win);
            dialog_win = XCreateSimpleWindow(client, root, 10, 10, 240, 140, 0, 0, 0x00cc44);
            XSetTransientForHint(client, dialog_win, front_win);
            XMapWindow(client, dialog_win);
            XSync(client, False);
            stage = 9;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 9:
        if (poll_count >= 6) {
            XWindowAttributes at;
            XSync(client, False);
            assert_window_size(app_win, 800, 600, "shared lower red program");
            assert_window_size(front_win, 800, 600, "shared front program covers display");
            assert(XGetWindowAttributes(client, front_win, &at) && at.x == 0 && at.y == 0);
            assert(XGetWindowAttributes(client, dialog_win, &at));
            assert(at.width == 240 && at.height == 140 && at.x == 280 && at.y == 230);
            assert(last_red_pixels == 0);
            puts("PASS shared display: zero red pixels visible and dialog centered");
            push_event(resize_ev(1360, 800));
            stage = 10;
            poll_count = 0;
        }
        break;
    case 10:
        if (last_w == 1360 && last_h == 800 && poll_count >= 5) {
            XWindowAttributes at;
            XSync(client, False);
            assert_window_size(app_win, 1360, 800, "shared lower red program after grow");
            assert_window_size(front_win, 1360, 800, "shared front program after grow");
            assert(XGetWindowAttributes(client, front_win, &at) && at.x == 0 && at.y == 0);
            assert(XGetWindowAttributes(client, dialog_win, &at));
            assert(at.width == 240 && at.height == 140 && at.x == 560 && at.y == 330);
            assert(last_red_pixels == 0);
            push_event(resize_ev(840, 520));
            stage = 11;
            poll_count = 0;
        } else {
            assert(poll_count < 40);
        }
        break;
    case 11:
        if (last_w == 840 && last_h == 520 && poll_count >= 5) {
            XWindowAttributes at;
            XSync(client, False);
            assert_window_size(app_win, 840, 520, "shared lower red program after shrink");
            assert_window_size(front_win, 840, 520, "shared front program after shrink");
            assert(XGetWindowAttributes(client, front_win, &at) && at.x == 0 && at.y == 0);
            assert(XGetWindowAttributes(client, dialog_win, &at));
            assert(at.width == 240 && at.height == 140 && at.x == 300 && at.y == 190);
            assert(last_red_pixels == 0);
            puts("PASS shared display after grow and shrink: zero red pixels and dialog centered");
            push_event((9ULL << 48) | (1ULL << 24));
            stage = 12;
        } else {
            assert(poll_count < 40);
        }
        break;
    default:
        break;
    }
    return 0;
}

int main(void) {
    const char *override = getenv("CRANOS_XRANDR_LIB");
    fixed_mode_fallback = (override && !override[0]);
    if (!fixed_mode_fallback) {
        snprintf(ready_file, sizeof(ready_file), "/tmp/cranos-x11-ready-%ld", (long)getpid());
        unlink(ready_file);
        assert(setenv("CRANOS_X11_INIT_MODE", "1120x700", 1) == 0);
        assert(setenv("CRANOS_X11_READY", ready_file, 1) == 0);
    }
    client = XOpenDisplay(NULL);
    assert(client);
    root = DefaultRootWindow(client);
    unsigned init_w = fixed_mode_fallback ? 320 : 1120;
    unsigned init_h = fixed_mode_fallback ? 200 : 700;
    app_win = XCreateSimpleWindow(client, root, 0, 0, init_w, init_h, 0, 0, 0x3366cc);
    XMapWindow(client, app_win);
    XSync(client, False);
    int rc = run_x11(NULL, NULL);
    if (ready_file[0])
        unlink(ready_file);
    assert(rc == 0);
    assert(fixed_mode_fallback ? stage == 2 : stage == 12);
    return 0;
}
