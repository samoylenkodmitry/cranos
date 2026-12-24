// Run on a private Xvfb. The host sends the layouts and a physical key. A client must read the letter.
#include <X11/Xlib.h>
#include <X11/keysym.h>
#include <assert.h>
#include <linux/input-event-codes.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
#define CRANOS_X11_CALL_TEST
#include "../linux_app/x11.c"

// The words are the ones of the test guest_keyboard.rs.
enum { US = 612019, RU = US + (1 << 20), RU_CAPS = 5854899, FOUR = 3377843, FOUR_MORE = 215173 };

static const struct step {
    uint32_t a, b, key;
    KeySym expected;
} steps[] = {
    {0, 0, KEY_A, XK_a}, // An older desktop sends no layouts.
    {RU, 0, KEY_A, XK_Cyrillic_ef},
    {RU_CAPS, 0, KEY_A, XK_Cyrillic_EF},
    {RU, 0, KEY_KP1, XK_KP_1},
    {US, 0, KEY_A, XK_a},
    {FOUR, FOUR_MORE, KEY_A, XK_q},
    {26 << 5 | 26, 0, KEY_A, XK_q}, // This layout does not exist.
};

static Display *client;
static unsigned step, sent, waits;
static uint64_t offered;

// The desktop sends no repeats to a Linux program, because the X server makes them.
static uint64_t hold_a_key(void) {
    static int down, presses;
    static time_t start;
    if (!down) {
        down = 1;
        start = time(NULL);
        return 3ULL << 48 | (uint64_t)KEY_A << 24 | 1;
    }
    XEvent ev;
    XSync(client, False);
    while (XPending(client)) {
        XNextEvent(client, &ev);
        presses += ev.type == KeyPress;
    }
    if (presses > 3) {
        puts("PASS an X11 program gets the repeats of a held key");
        exit(0);
    }
    if (time(NULL) - start > 20) {
        fprintf(stderr, "a held key gave %d presses\n", presses);
        exit(1);
    }
    return 0;
}

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)dims, (void)stride;
    if (op == HC_SURFACE_META)
        offered = ptr;
    if (op != 0xc4a00002ULL)
        return 0;
    if (step == sizeof(steps) / sizeof(*steps))
        return hold_a_key();
    const struct step *now = &steps[step];
    switch (sent++) {
    case 0:
        return (uint64_t)CRANOS_EV_KEYBOARD << 48 | (uint64_t)now->a << 24 | now->b;
    case 1:
        return 3ULL << 48 | (uint64_t)now->key << 24 | 1;
    case 2:
        return 3ULL << 48 | (uint64_t)now->key << 24;
    }
    XEvent ev;
    KeySym got = NoSymbol;
    XSync(client, False);
    while (XPending(client)) {
        XNextEvent(client, &ev);
        if (ev.type == MappingNotify)
            XRefreshKeyboardMapping(&ev.xmapping);
        else if (ev.type == KeyPress)
            XLookupString(&ev.xkey, NULL, 0, &got, NULL);
    }
    // The bridge has its own connection. Its key can reach the server after this read.
    if (got == NoSymbol && ++waits < 2000)
        return 0;
    waits = 0;
    if (got != now->expected) {
        fprintf(stderr, "step %u: got %s, not %s\n", step, XKeysymToString(got), XKeysymToString(now->expected));
        exit(1);
    }
    sent = 0;
    if (++step == sizeof(steps) / sizeof(*steps)) {
        assert(offered & SURFACE_META_LAYOUTS);
        puts("PASS an X11 program gets the letters of the layouts, Caps Lock and the number block");
    }
    return 0;
}

int main(void) {
    client = XOpenDisplay(NULL);
    assert(client);
    // The bridge moves a small window to the center, away from the pointer.
    Window window = XCreateSimpleWindow(client, DefaultRootWindow(client), 0, 0, 320, 200, 0, 0, 0x1122cc);
    XSelectInput(client, window, KeyPressMask);
    XMapWindow(client, window);
    XWarpPointer(client, None, window, 0, 0, 0, 0, 50, 50);
    XSync(client, False);
    return run_x11(NULL, NULL);
}
