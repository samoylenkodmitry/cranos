/*
 * Capture 48 kHz 16-bit interleaved stereo PCM from an ALSA loopback device
 * and send each 5 ms period to either the CranOS speaker service or the
 * existing cranvr-nvenc-host datagram socket.
 */
#include <alsa/asoundlib.h>
#include <errno.h>
#include <signal.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#define AUDIO_RATE 48000u
#define AUDIO_CHANNELS 2u
#define AUDIO_BYTES_PER_FRAME (AUDIO_CHANNELS * sizeof(int16_t))
#define AUDIO_PERIOD_FRAMES 240u
// A busy guest can give this process no processor for 50 ms and longer. ALSA keeps the sound of this
// time. The capture still returns after each period, so a large buffer adds no delay.
#define AUDIO_BUFFER_FRAMES 7680u
// The capture stops after this many silent periods in a row, when no program plays.
#define AUDIO_SILENT_PERIODS 400u
#define AUDIO_CARD "hw:Loopback"
// A signal can come just before a wait. The process then ends after this time.
#define AUDIO_WAIT_MS 1000
#define AUDIO_PRIORITY 10

static volatile sig_atomic_t g_stop = 0;

#ifndef CRANOS_AUDIO_CALL
static uint64_t speaker_packet(unsigned char *page, size_t len) {
    uint64_t result = 0xc4a00011u;
    __asm__ volatile("vmmcall" : "+a"(result) : "b"(page), "c"(len) : "memory");
    return result;
}
#define CRANOS_AUDIO_CALL speaker_packet
#endif

static int submit_period(unsigned char *page, size_t len) {
    // A vCPU can briefly see a non-resident mapping during Linux compaction.
    // Touch the writable page again, with a finite retry limit as in net.c.
    for (int i = 0; i < 4; ++i) {
        uint64_t n = CRANOS_AUDIO_CALL(page, len);
        if (n != UINT64_MAX) return n == len || n == 0 ? 0 : -1;
        volatile unsigned char *first = page;
        *first = *first;
        sched_yield();
    }
    return -1;
}

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static int configure_capture(snd_pcm_t *pcm) {
    snd_pcm_hw_params_t *hw = NULL;
    snd_pcm_hw_params_alloca(&hw);

    int err = snd_pcm_hw_params_any(pcm, hw);
    if (err < 0) return err;
    err = snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
    if (err < 0) return err;
    err = snd_pcm_hw_params_set_format(pcm, hw, SND_PCM_FORMAT_S16_LE);
    if (err < 0) return err;
    err = snd_pcm_hw_params_set_channels(pcm, hw, AUDIO_CHANNELS);
    if (err < 0) return err;

    unsigned int rate = AUDIO_RATE;
    err = snd_pcm_hw_params_set_rate_near(pcm, hw, &rate, NULL);
    if (err < 0) return err;
    if (rate != AUDIO_RATE) {
        fprintf(stderr, "vr_audio: expected %u Hz, got %u Hz\n", AUDIO_RATE, rate);
        return -EINVAL;
    }

    snd_pcm_uframes_t period = AUDIO_PERIOD_FRAMES;
    err = snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, NULL);
    if (err < 0) return err;

    snd_pcm_uframes_t buffer = AUDIO_BUFFER_FRAMES;
    err = snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer);
    if (err < 0) return err;

    err = snd_pcm_hw_params(pcm, hw);
    if (err < 0) return err;
    return snd_pcm_prepare(pcm);
}

static snd_pcm_t *open_capture(const char *device, int *err) {
    snd_pcm_t *pcm = NULL;
    *err = snd_pcm_open(&pcm, device, SND_PCM_STREAM_CAPTURE, 0);
    if (*err >= 0) *err = configure_capture(pcm);
    if (*err >= 0) return pcm;
    if (pcm) snd_pcm_close(pcm);
    return NULL;
}

/*
 * Nothing starts this program again, so an error must not end it. ALSA
 * reports EIO after 100 ms without progress, for example when a virtual CPU
 * stood still. The stream runs on in that case and rejects a bare prepare.
 */
static int restart_capture(snd_pcm_t *pcm) {
    snd_pcm_drop(pcm);
    return snd_pcm_prepare(pcm);
}

/*
 * Wait 10 ms after the second failure in a row, then twice as long each time,
 * up to 100 ms. The guest stays silent for the rest of a pause after the
 * device or the receiver works again.
 */
static void pause_after(unsigned failures) {
    if (failures > 1 && !g_stop) usleep(failures > 5 ? 100000 : 10000u << (failures - 2));
}

/*
 * The loopback device says if a program has an open sound output. Returns 1 or 0, or an error for a
 * device without this value.
 */
static int is_played(snd_ctl_t *card) {
    snd_ctl_elem_value_t *value;
    snd_ctl_elem_value_alloca(&value);
    snd_ctl_elem_value_set_interface(value, SND_CTL_ELEM_IFACE_PCM);
    snd_ctl_elem_value_set_device(value, 1);
    snd_ctl_elem_value_set_name(value, "PCM Slave Active");
    int err = snd_ctl_elem_read(card, value);
    return err < 0 ? err : snd_ctl_elem_value_get_boolean(value, 0);
}

/*
 * Sleep until a program plays. A capture of silence wakes the guest and the computer 200 times in a
 * second. An event that comes after the look at the value ends the wait at once.
 */
static void wait_for_sound(snd_ctl_t *card) {
    snd_ctl_event_t *event;
    snd_ctl_event_alloca(&event);
    while (!g_stop && is_played(card) == 0) {
        if (snd_ctl_wait(card, AUDIO_WAIT_MS) > 0) while (snd_ctl_read(card, event) > 0) {}
    }
}

static snd_ctl_t *open_card(void) {
    snd_ctl_t *card = NULL;
    if (snd_ctl_open(&card, AUDIO_CARD, SND_CTL_NONBLOCK) < 0) return NULL;
    if (snd_ctl_subscribe_events(card, 1) >= 0 && is_played(card) >= 0) return card;
    snd_ctl_close(card);
    return NULL;
}

static int is_silent(const void *pcm, size_t bytes) {
    const uint64_t *word = pcm;
    uint64_t all = 0;
    for (size_t i = 0; i < bytes / sizeof(*word); ++i) all |= word[i];
    return !all;
}

static int send_period(int sock, const struct sockaddr_un *dst, const void *pcm, size_t bytes) {
    if (sendto(sock, pcm, bytes, MSG_DONTWAIT, (const struct sockaddr *)dst, sizeof(*dst)) >= 0) return 0;
    int e = errno;
    // A missing or slow receiver loses this period.
    return e == ENOENT || e == EAGAIN || e == EWOULDBLOCK || e == ECONNREFUSED || e == EINTR ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return 0;
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s <unix-dgram-socket|--speakers> [alsa-device]\n", argv[0]);
        return 2;
    }
    const int speakers = !strcmp(argv[1], "--speakers");
    const char *sock_path = argv[1];
    const char *alsa_dev = argc == 3 ? argv[2] : "hw:Loopback,1,0";

    struct sockaddr_un dst;
    memset(&dst, 0, sizeof(dst));
    dst.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(dst.sun_path)) {
        fprintf(stderr, "vr_audio: socket path too long\n");
        return 2;
    }
    memcpy(dst.sun_path, sock_path, strlen(sock_path) + 1);

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    int sock = speakers ? -1 : socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (!speakers && sock < 0) {
        perror("vr_audio: socket");
        return 1;
    }

    // The start script allows this priority. Without it the process works as before.
    sched_setscheduler(0, SCHED_FIFO, &(struct sched_param){.sched_priority = AUDIO_PRIORITY});
    // The program in the headset socket expects every period.
    snd_ctl_t *card = speakers ? open_card() : NULL;
    unsigned silent = AUDIO_SILENT_PERIODS;

    static _Alignas(4096) int16_t buf[4096 / sizeof(int16_t)];
    snd_pcm_t *pcm = NULL;
    unsigned failures = 0;
    while (!g_stop) {
        int err = 0;
        if (!pcm) pcm = open_capture(alsa_dev, &err);
        if (pcm && card && silent >= AUDIO_SILENT_PERIODS) {
            silent = 0;
            // The open device has its settings already, so the first read starts at once.
            if (is_played(card) == 0 && restart_capture(pcm) >= 0) {
                wait_for_sound(card);
                continue;
            }
        }
        snd_pcm_sframes_t frames = pcm ? snd_pcm_readi(pcm, buf, AUDIO_PERIOD_FRAMES) : err;
        if (frames == 0 || frames == -EINTR) continue;
        if (frames < 0) {
            if (++failures == 2)
                fprintf(stderr, "vr_audio: capture from %s: %s\n", alsa_dev, snd_strerror((int)frames));
            if (pcm && (failures > 1 || restart_capture(pcm) < 0)) {
                snd_pcm_close(pcm);
                pcm = NULL;
            }
            pause_after(failures);
            continue;
        }
        // One resident writable guest page. A full queue drops this period
        // to bound latency. Capture must keep pace with Linux playback.
        size_t bytes = (size_t)frames * AUDIO_BYTES_PER_FRAME;
        silent = is_silent(buf, bytes) ? silent + 1 : 0;
        if ((speakers ? submit_period((unsigned char *)buf, bytes) : send_period(sock, &dst, buf, bytes)) == 0) {
            failures = 0;
            continue;
        }
        if (++failures == 2) fprintf(stderr, "vr_audio: the receiver rejects the sound\n");
        pause_after(failures);
    }

    if (card) snd_ctl_close(card);
    if (pcm) snd_pcm_close(pcm);
    if (sock >= 0) close(sock);
    return 0;
}
