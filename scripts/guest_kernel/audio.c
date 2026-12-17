// Keep the speaker bridge's actual ALSA reader. QEMU cannot handle the
// CranOS hypercall, so verify the stereo samples at the call boundary.
#include <stdint.h>
#include <stddef.h>

static uint64_t measure(unsigned char *page, size_t bytes);
#define CRANOS_AUDIO_CALL measure
#include "../linux_app/vr_audio.c"

static uint64_t measure(unsigned char *page, size_t bytes) {
    static unsigned good;
    if (getuid() != 1000 || !bytes || bytes > AUDIO_PERIOD_FRAMES * AUDIO_BYTES_PER_FRAME ||
        bytes % AUDIO_BYTES_PER_FRAME) return UINT64_MAX;
    const int16_t *pcm = (const int16_t *)page;
    unsigned rises[2] = {0};
    int peak[2] = {0};
    for (size_t i = 2; i < bytes / sizeof(*pcm); ++i) {
        if (pcm[i] > 0 && pcm[i - 2] <= 0) ++rises[i % 2];
        if (pcm[i] > peak[i % 2]) peak[i % 2] = pcm[i];
    }
    // A 5 ms window contains five left cycles and two or three right
    // cycles. A zero crossing exactly on the boundary can be missed.
    if (peak[0] > 1000 && peak[1] > 1000 && rises[0] >= 4 && rises[0] <= 5 &&
        rises[1] >= 2 && rises[1] <= 3 && ++good == 100) {
        puts("PROBE-AUDIO");
        fflush(stdout);
        g_stop = 1;
    }
    return bytes;
}
