// Exercise the real ALSA setup and capture loop. Only VMMCALL is replaced.
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
static uint64_t receive(unsigned char *page, size_t len);
#define CRANOS_AUDIO_CALL receive
#define main capture
#include "vr_audio.c"
#undef main

static int calls, revoked;
static uint64_t receive(unsigned char *page, size_t len) {
    assert(((uintptr_t)page & 4095) == 0);
    assert(len == AUDIO_PERIOD_FRAMES * AUDIO_BYTES_PER_FRAME);
    ++calls;
    if (revoked || calls < 3) return UINT64_MAX;
    if (calls == 3) return 0; // busy queue
    g_stop = 1;
    return len;
}

int main(void) {
    char *args[] = {"vr_audio", "--speakers", "null", NULL};
    assert(capture(3, args) == 0);
    assert(calls == 4);
    calls = g_stop = 0;
    revoked = 1;
    assert(capture(3, args) == 1);
    assert(calls == 4);
    puts("PASS ALSA capture, transient translation, backpressure and revoked output");
    return 0;
}
