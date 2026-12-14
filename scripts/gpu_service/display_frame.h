#pragma once
#include <stdint.h>

// Private, same-machine SOCK_SEQPACKET header. Each packet also carries
// one linear B8G8R8A8 DMA-BUF at offset zero and one sync_file, in order.
struct display_frame {
    uint32_t version;
    uint32_t width, height;
    uint32_t pitch;
};

static inline int valid_display_frame(struct display_frame f) {
    return f.version == 1 && f.width && f.width <= 4096 && f.height && f.height <= 2160 &&
           f.pitch >= f.width * 4 && f.pitch <= 65536 && f.pitch % 4 == 0;
}

// Only the trusted consumer holds the other end of the worker socket.
// The launcher binds that connection to one nonzero generation. The
// consumer may release an earlier target once its last reader has finished.
// A source fence never releases a target.
struct display_request {
    struct display_frame frame;
    uint32_t generation, reserved;
    uint64_t serial, released;
};

#define DISPLAY_TARGETS 2

struct display_slots {
    uint32_t generation;
    uint64_t newest, held[DISPLAY_TARGETS];
};

// Reject a stale release before changing any state, even with room left.
// A failed connection retires the whole pool. Serial numbers never wrap.
static inline int reserve_target(struct display_slots *s, const struct display_request *r) {
    if (!s->generation || r->generation != s->generation || r->reserved ||
        r->serial <= s->newest || !valid_display_frame(r->frame))
        return -1;
    for (int i = 0; i < DISPLAY_TARGETS; ++i) {
        if (s->held[i] != r->released) continue;
        s->held[i] = s->newest = r->serial;
        return i;
    }
    return -1;
}
