// Exercise the real ALSA setup and capture loop with the "null" device. The test
// replaces VMMCALL and lets single ALSA calls fail.
#include <alsa/asoundlib.h>
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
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

// The loopback card. A computer for tests has none. A program starts to play in each third wait.
static int card, played, waits;

static int card_open(snd_ctl_t **ctl, const char *name, int mode) {
    assert(!strcmp(name, "hw:Loopback") && mode == SND_CTL_NONBLOCK);
    if (!card) return -ENOENT;
    *ctl = (snd_ctl_t *)&card;
    return 0;
}

static int card_events(snd_ctl_t *ctl, int on) { return ctl == (snd_ctl_t *)&card && on ? 0 : -EINVAL; }

static int card_value(snd_ctl_t *ctl, snd_ctl_elem_value_t *value) {
    assert(ctl == (snd_ctl_t *)&card && snd_ctl_elem_value_get_device(value) == 1);
    assert(!strcmp(snd_ctl_elem_value_get_name(value), "PCM Slave Active"));
    snd_ctl_elem_value_set_boolean(value, 0, played);
    return 0;
}

static int card_wait(snd_ctl_t *ctl, int ms) {
    assert(ctl == (snd_ctl_t *)&card && ms > 0);
    played = ++waits % 3 == 0;
    return played;
}

static int card_read(snd_ctl_t *ctl, snd_ctl_event_t *event) { return ctl && event ? 0 : -EINVAL; }

static int card_close(snd_ctl_t *ctl) { return ctl == (snd_ctl_t *)&card ? 0 : -EINVAL; }

static uint64_t receive(unsigned char *page, size_t len);
#define CRANOS_AUDIO_CALL receive
#define snd_pcm_open test_open
#define snd_pcm_drop test_drop
#define snd_pcm_readi test_read
#define snd_ctl_open card_open
#define snd_ctl_subscribe_events card_events
#define snd_ctl_elem_read card_value
#define snd_ctl_wait card_wait
#define snd_ctl_read card_read
#define snd_ctl_close card_close
#define usleep test_sleep
#define main capture
#include "vr_audio.c"
#undef main

static int calls, rejected, busy, more, ends;
static uint64_t receive(unsigned char *page, size_t len) {
    assert(((uintptr_t)page & 4095) == 0);
    assert(len == AUDIO_PERIOD_FRAMES * AUDIO_BYTES_PER_FRAME);
    ++calls;
    if (rejected && rejected--) return UINT64_MAX;
    if (busy && busy--) return 0;
    if (ends && !--ends) played = 0;
    if (more && more--) return len;
    g_stop = 1;
    return len;
}

// Each run ends with the first accepted period after `more` others.
static void run(void) {
    char *args[] = {"vr_audio", "--speakers", "null", NULL};
    calls = opens = restarts = pauses = waits = g_stop = 0;
    assert(capture(3, args) == 0);
    assert(!failed_opens && !failed_reads && !rejected && !busy && !more);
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
    for (int i = 0; i < pauses; ++i) assert(slept[i] == (i < 4 ? 10000u << i : 100000u));

    failed_opens = 3;
    run();
    assert(calls == 1 && opens == 4 && pauses == 2);

    // The speaker service comes back after four rejected periods.
    rejected = 16;
    run();
    assert(calls == 17 && opens == 1 && pauses == 3 && slept[2] == 40000);

    // The capture stands still until a program plays. Its first period is the first one of the program.
    card = 1;
    run();
    assert(calls == 1 && opens == 1 && restarts == 1 && waits == 3 && pauses == 0);

    // A program that plays silence keeps the capture. The test device gives only silence.
    more = 3 * AUDIO_SILENT_PERIODS;
    run();
    assert(waits == 0 && restarts == 0 && calls == 3 * AUDIO_SILENT_PERIODS + 1);

    // The program ends. The capture stops after the silent periods, and it comes back with the next program.
    played = 0;
    ends = 1;
    more = AUDIO_SILENT_PERIODS;
    run();
    assert(waits == 6 && restarts == 2 && calls == AUDIO_SILENT_PERIODS + 1);

    puts("PASS ALSA capture, transient translation, backpressure, recovery from each error and sleep without sound");
    return 0;
}
