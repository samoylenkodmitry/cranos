// The event KEYBOARD from the desktop: the keyboard layouts, the active one and Caps Lock.
// Layouts::words in crates/cranos-runtime/src/guest_keyboard.rs builds the two words.
#ifndef CRANOS_KEYBOARD_EVENT_H
#define CRANOS_KEYBOARD_EVENT_H

#include <stdint.h>

#define CRANOS_EV_KEYBOARD 11u
// Flag of HC_SURFACE_META. The guest says that it knows the event.
#define SURFACE_META_LAYOUTS 4ULL

struct keyboard_event {
    char layouts[12]; // Up to four xkb names of two letters: "us,ru".
    unsigned active;
    int caps_lock;
};

// Returns zero for words that no desktop sends.
static inline int read_keyboard_event(uint32_t a, uint32_t b, struct keyboard_event *event) {
    const uint32_t names[4] = {a & 0x3ff, (a >> 10) & 0x3ff, b & 0x3ff, (b >> 10) & 0x3ff};
    unsigned count = 0;
    char *out = event->layouts;
    for (; count < 4 && names[count]; ++count) {
        uint32_t first = names[count] >> 5, second = names[count] & 31;
        if (!first || first > 26 || !second || second > 26)
            return 0;
        if (count)
            *out++ = ',';
        *out++ = (char)('a' + first - 1);
        *out++ = (char)('a' + second - 1);
    }
    *out = 0;
    event->active = (a >> 20) & 3;
    event->caps_lock = (a >> 22) & 1;
    return event->active < count;
}

#endif
