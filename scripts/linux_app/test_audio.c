// Exercise the real ALSA setup and capture loop with the "null" device. The test
// replaces VMMCALL and lets single ALSA calls fail.
#include <alsa/asoundlib.h>
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <unistd.h>

static int opens, restarts, pauses;
static useconds_t slept[16];
static int failed_opens, failed_reads, read_error;

static int test_open(snd_pcm_t **pcm, const char *name, snd_pcm_stream_t stream, int mode) {
    ++opens;
    if (failed_opens && failed_opens--) return -EBUSY;
    return snd_pcm_open(pcm, name, stream, mode);
}

static int test_drop(snd_pcm_t *pcm) {
    ++restarts;
    return snd_pcm_drop(pcm);
}

static snd_pcm_sframes_t test_read(snd_pcm_t *pcm, void *data, snd_pcm_uframes_t frames) {
    if (failed_reads && failed_reads--) return read_error;
    return snd_pcm_readi(pcm, data, frames);
}

static int test_sleep(useconds_t time) {
    assert(pauses < 16);
    slept[pauses++] = time;
    return 0;
}

static uint64_t receive(unsigned char *page, size_t len);
#define CRANOS_AUDIO_CALL receive
#define snd_pcm_open test_open
#define snd_pcm_drop test_drop
#define snd_pcm_readi test_read
#define usleep test_sleep
#define main capture
#include "vr_audio.c"
#undef main

static int calls, rejected, busy;
static uint64_t receive(unsigned char *page, size_t len) {
    assert(((uintptr_t)page & 4095) == 0);
    assert(len == AUDIO_PERIOD_FRAMES * AUDIO_BYTES_PER_FRAME);
    ++calls;
    if (rejected && rejected--) return UINT64_MAX;
    if (busy && busy--) return 0;
    g_stop = 1;
    return len;
}

// Each run ends with the first accepted period.
static void run(void) {
    char *args[] = {"vr_audio", "--speakers", "null", NULL};
    calls = opens = restarts = pauses = g_stop = 0;
    assert(capture(3, args) == 0);
    assert(!failed_opens && !failed_reads && !rejected && !busy);
}

int main(void) {
    rejected = 2;
    busy = 1;
    run();
    assert(calls == 4 && opens == 1 && restarts == 0 && pauses == 0);

    // A stalled virtual CPU ends a read. An overrun and a suspended stream use the same way back.
    const int errors[] = {-EIO, -EPIPE, -ESTRPIPE, -EBADFD};
    for (unsigned i = 0; i < sizeof(errors) / sizeof(*errors); ++i) {
        failed_reads = 1;
        read_error = errors[i];
        run();
        assert(calls == 1 && opens == 1 && restarts == 1 && pauses == 0);
    }

    // The device stays broken. Each attempt opens it again after a longer pause.
    failed_reads = 11;
    read_error = -EIO;
    run();
    assert(calls == 1 && opens == 11 && restarts == 1 && pauses == 10);
    for (int i = 0; i < pauses; ++i) assert(slept[i] == (i < 7 ? 10000u << i : 1000000u));

    failed_opens = 3;
    run();
    assert(calls == 1 && opens == 4 && pauses == 2);

    // The speaker service comes back after four rejected periods.
    rejected = 16;
    run();
    assert(calls == 17 && opens == 1 && pauses == 3 && slept[2] == 40000);

    puts("PASS ALSA capture, transient translation, backpressure and recovery from each error");
    return 0;
}
