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
