#pragma once
#include <stdint.h>

// Optional extension to a solicited HELLO. All fields are little-endian u32.
// The counts describe the complete probe. Only the bounded prefixes follow.
#define DISPLAY_QUERY "DSP1"
#define DISPLAY_OUTPUTS 8
#define DISPLAY_MODES 16
struct display_mode {
    uint32_t width, height, millihz, flags; // preferred=1, interlaced=2
};
struct display_output {
    uint32_t connector, type, index, connection, crtc, modes;
    struct display_mode current, advertised[DISPLAY_MODES];
};
struct display_inventory {
    char tag[4];
    uint32_t outputs;
    struct display_output items[DISPLAY_OUTPUTS];
};
_Static_assert(sizeof(struct display_inventory) == 2376, "display inventory layout");
