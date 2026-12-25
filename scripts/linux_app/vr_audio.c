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

static snd_pcm_format_t g_cap_fmt = SND_PCM_FORMAT_S16_LE;
static unsigned g_cap_channels = AUDIO_CHANNELS;
static unsigned g_cap_rate = AUDIO_RATE;
static int g_cap_native = 1;
static uint64_t g_phase_q32 = 0;
static uint64_t g_step_q32 = ((uint64_t)AUDIO_RATE << 32) / AUDIO_RATE;
static int16_t g_prev_frame[2] = {0, 0};
static int g_has_prev = 0;

static void reset_normalizer(unsigned rate, unsigned channels, snd_pcm_format_t fmt) {
    g_cap_rate = rate;
    g_cap_channels = channels;
    g_cap_fmt = fmt;
    g_cap_native = (rate == AUDIO_RATE && channels == AUDIO_CHANNELS && fmt == SND_PCM_FORMAT_S16_LE);
    g_phase_q32 = 0;
    g_step_q32 = ((uint64_t)rate << 32) / AUDIO_RATE;
    g_prev_frame[0] = 0;
    g_prev_frame[1] = 0;
    g_has_prev = 0;
}

static size_t cap_sample_bytes(snd_pcm_format_t fmt) {
    switch (fmt) {
        case SND_PCM_FORMAT_U8: return 1;
        case SND_PCM_FORMAT_S16_LE: return 2;
        case SND_PCM_FORMAT_S32_LE:
        case SND_PCM_FORMAT_FLOAT_LE: return 4;
        default: return 2;
    }
}

static int32_t read_cap_sample_i32(const unsigned char *p, snd_pcm_format_t fmt) {
    switch (fmt) {
        case SND_PCM_FORMAT_U8:
            return ((int32_t)p[0] - 128) << 8;
        case SND_PCM_FORMAT_S16_LE: {
            uint16_t u = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
            return (int16_t)u;
        }
        case SND_PCM_FORMAT_S32_LE: {
            uint32_t u = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            return (int16_t)(u >> 16);
        }
        case SND_PCM_FORMAT_FLOAT_LE: {
            float f;
            memcpy(&f, p, sizeof(f));
            if (!(f == f)) return 0;
            if (f > 1.0f) f = 1.0f;
            if (f < -1.0f) f = -1.0f;
            return (int32_t)(f * 32767.0f);
        }
        default:
            return 0;
    }
}

static int16_t clamp_i16(int32_t v) {
    if (v > INT16_MAX) return INT16_MAX;
    if (v < INT16_MIN) return INT16_MIN;
    return (int16_t)v;
}

static void decode_cap_frame(const unsigned char *base, unsigned channels, snd_pcm_format_t fmt, int16_t out[2]) {
    size_t sb = cap_sample_bytes(fmt);
    int32_t l = read_cap_sample_i32(base, fmt);
    int32_t r = (channels >= 2) ? read_cap_sample_i32(base + sb, fmt) : l;
    if (channels == 4) {
        /* Quad: FL, FR, RL, RR */
        l += (read_cap_sample_i32(base + 2 * sb, fmt) * 181) >> 8;
        r += (read_cap_sample_i32(base + 3 * sb, fmt) * 181) >> 8;
    } else {
        if (channels >= 3) {
            int32_t fc = (read_cap_sample_i32(base + 2 * sb, fmt) * 181) >> 8;
            l += fc;
            r += fc;
        }
        if (channels >= 5) {
            l += (read_cap_sample_i32(base + 4 * sb, fmt) * 181) >> 8;
            r += (read_cap_sample_i32(base + (channels >= 6 ? 5 : 4) * sb, fmt) * 181) >> 8;
        }
        if (channels >= 7) {
            l += (read_cap_sample_i32(base + 6 * sb, fmt) * 181) >> 8;
            r += (read_cap_sample_i32(base + (channels >= 8 ? 7 : 6) * sb, fmt) * 181) >> 8;
        }
    }
    out[0] = clamp_i16(l);
    out[1] = clamp_i16(r);
}

static int configure_capture_params(snd_pcm_t *pcm, unsigned req_rate, unsigned req_channels, snd_pcm_format_t req_fmt, int exact_rate) {
    snd_pcm_hw_params_t *hw = NULL;
    snd_pcm_hw_params_alloca(&hw);

    int err = snd_pcm_hw_params_any(pcm, hw);
    if (err < 0) return err;
    err = snd_pcm_hw_params_set_access(pcm, hw, SND_PCM_ACCESS_RW_INTERLEAVED);
    if (err < 0) return err;
    err = snd_pcm_hw_params_set_format(pcm, hw, req_fmt);
    if (err < 0) return err;

    unsigned channels = req_channels;
    if (exact_rate) {
        err = snd_pcm_hw_params_set_channels(pcm, hw, channels);
        if (err < 0) return err;
    } else {
        err = snd_pcm_hw_params_set_channels_near(pcm, hw, &channels);
        if (err < 0 || channels < 1 || channels > 8) return -EINVAL;
    }

    unsigned rate = req_rate;
    err = snd_pcm_hw_params_set_rate_near(pcm, hw, &rate, NULL);
    if (err < 0) return err;
    if (exact_rate && rate != AUDIO_RATE) {
        return -EINVAL;
    }
    if (rate < 8000u || rate > 192000u) return -EINVAL;

    snd_pcm_uframes_t period = (snd_pcm_uframes_t)(((uint64_t)AUDIO_PERIOD_FRAMES * rate) / AUDIO_RATE);
    if (period < 32) period = 32;
    err = snd_pcm_hw_params_set_period_size_near(pcm, hw, &period, NULL);
    if (err < 0) return err;

    snd_pcm_uframes_t buffer = (snd_pcm_uframes_t)(((uint64_t)AUDIO_BUFFER_FRAMES * rate) / AUDIO_RATE);
    if (buffer < period * 2) buffer = period * 2;
    err = snd_pcm_hw_params_set_buffer_size_near(pcm, hw, &buffer);
    if (err < 0) return err;

    err = snd_pcm_hw_params(pcm, hw);
    if (err < 0) return err;
    err = snd_pcm_prepare(pcm);
    if (err < 0) return err;

    reset_normalizer(rate, channels, req_fmt);
    return 0;
}

static int configure_flexible_capture(snd_pcm_t *pcm) {
    static const snd_pcm_format_t fmts[] = {
        SND_PCM_FORMAT_S16_LE,
        SND_PCM_FORMAT_S32_LE,
        SND_PCM_FORMAT_FLOAT_LE,
        SND_PCM_FORMAT_U8,
    };
    static const unsigned ch_order[] = {2u, 1u, 6u, 8u, 4u};
    for (size_t f = 0; f < sizeof(fmts) / sizeof(fmts[0]); ++f) {
        for (size_t c = 0; c < sizeof(ch_order) / sizeof(ch_order[0]); ++c) {
            if (configure_capture_params(pcm, AUDIO_RATE, ch_order[c], fmts[f], 0) >= 0) {
                return 0;
            }
        }
        if (configure_capture_params(pcm, AUDIO_RATE, 2u, fmts[f], 0) >= 0) {
            return 0;
        }
    }
    return -EINVAL;
}

static snd_pcm_t *open_capture(const char *device, int *err) {
    snd_pcm_t *pcm = NULL;
    *err = snd_pcm_open(&pcm, device, SND_PCM_STREAM_CAPTURE, 0);
    if (*err < 0) {
        if (pcm) snd_pcm_close(pcm);
        return NULL;
    }
    *err = configure_capture_params(pcm, AUDIO_RATE, AUDIO_CHANNELS, SND_PCM_FORMAT_S16_LE, 1);
    if (*err >= 0) return pcm;

    /* Loopback playback was opened first at another rate/channel/format. Try ALSA plug first. */
    snd_pcm_close(pcm);
    pcm = NULL;
    if (!strncmp(device, "hw:", 3) && strlen(device) < 110) {
        char plug_dev[128];
        snprintf(plug_dev, sizeof(plug_dev), "plughw:%s", device + 3);
        if (snd_pcm_open(&pcm, plug_dev, SND_PCM_STREAM_CAPTURE, 0) >= 0) {
            if (configure_capture_params(pcm, AUDIO_RATE, AUDIO_CHANNELS, SND_PCM_FORMAT_S16_LE, 1) >= 0) {
                return pcm;
            }
            snd_pcm_close(pcm);
            pcm = NULL;
        }
    }

    /* Fall back to hardware params + userspace rate/channel/format normalization into 48kHz stereo S16LE. */
    *err = snd_pcm_open(&pcm, device, SND_PCM_STREAM_CAPTURE, 0);
    if (*err >= 0) {
        *err = configure_flexible_capture(pcm);
        if (*err >= 0) return pcm;
    }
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
    static _Alignas(4096) unsigned char raw_buf[4096 * 8];
    static _Alignas(4096) int16_t out_chunk[4096 / sizeof(int16_t)];
    size_t out_frames = 0;
    snd_pcm_t *pcm = NULL;
    unsigned failures = 0;
    while (!g_stop) {
        int err = 0;
        if (!pcm) {
            out_frames = 0;
            pcm = open_capture(alsa_dev, &err);
        }
        if (pcm && card && silent >= AUDIO_SILENT_PERIODS) {
            silent = 0;
            // The open device has its settings already, so the first read starts at once.
            if (is_played(card) == 0 && restart_capture(pcm) >= 0) {
                if (!g_cap_native) {
                    snd_pcm_close(pcm);
                    pcm = NULL;
                }
                g_has_prev = 0;
                g_phase_q32 = 0;
                out_frames = 0;
                wait_for_sound(card);
                continue;
            }
        }
        snd_pcm_uframes_t want_frames = g_cap_native
            ? AUDIO_PERIOD_FRAMES
            : (snd_pcm_uframes_t)(((uint64_t)AUDIO_PERIOD_FRAMES * g_cap_rate) / AUDIO_RATE);
        if (want_frames < 32) want_frames = 32;
        if (want_frames > 1024) want_frames = 1024;

        void *read_dst = g_cap_native ? (void *)buf : (void *)raw_buf;
        snd_pcm_sframes_t frames = pcm ? snd_pcm_readi(pcm, read_dst, want_frames) : err;
        if (frames == 0 || frames == -EINTR) continue;
        if (frames < 0) {
            if (++failures == 2)
                fprintf(stderr, "vr_audio: capture from %s: %s\n", alsa_dev, snd_strerror((int)frames));
            if (pcm && (failures > 1 || restart_capture(pcm) < 0)) {
                snd_pcm_close(pcm);
                pcm = NULL;
            } else {
                g_has_prev = 0;
                g_phase_q32 = 0;
                out_frames = 0;
            }
            pause_after(failures);
            continue;
        }
        if (g_cap_native) {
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
            continue;
        }

        size_t fb = g_cap_channels * cap_sample_bytes(g_cap_fmt);
        size_t in_frames = (size_t)frames;
        if (!g_has_prev) {
            decode_cap_frame(raw_buf, g_cap_channels, g_cap_fmt, g_prev_frame);
            g_has_prev = 1;
            g_phase_q32 = 0;
        }
        int send_failed = 0;
        while (g_phase_q32 < ((uint64_t)in_frames << 32)) {
            size_t idx = (size_t)(g_phase_q32 >> 32);
            int32_t frac_q16 = (int32_t)((g_phase_q32 & 0xFFFFFFFFu) >> 16);
            int16_t a[2];
            int16_t b[2];
            if (idx == 0) {
                a[0] = g_prev_frame[0];
                a[1] = g_prev_frame[1];
            } else {
                decode_cap_frame(raw_buf + (idx - 1) * fb, g_cap_channels, g_cap_fmt, a);
            }
            decode_cap_frame(raw_buf + idx * fb, g_cap_channels, g_cap_fmt, b);
            out_chunk[out_frames * 2] = (int16_t)(a[0] + (((int32_t)(b[0] - a[0]) * frac_q16) >> 16));
            out_chunk[out_frames * 2 + 1] = (int16_t)(a[1] + (((int32_t)(b[1] - a[1]) * frac_q16) >> 16));
            ++out_frames;
            g_phase_q32 += g_step_q32;
            if (out_frames == AUDIO_PERIOD_FRAMES) {
                size_t bytes = AUDIO_PERIOD_FRAMES * AUDIO_BYTES_PER_FRAME;
                silent = is_silent(out_chunk, bytes) ? silent + 1 : 0;
                if ((speakers ? submit_period((unsigned char *)out_chunk, bytes)
                              : send_period(sock, &dst, out_chunk, bytes)) != 0) {
                    send_failed = 1;
                } else {
                    failures = 0;
                }
                out_frames = 0;
            }
        }
        decode_cap_frame(raw_buf + (in_frames - 1) * fb, g_cap_channels, g_cap_fmt, g_prev_frame);
        g_phase_q32 -= ((uint64_t)in_frames << 32);
        if (send_failed) {
            if (++failures == 2) fprintf(stderr, "vr_audio: the receiver rejects the sound\n");
            pause_after(failures);
        }
    }

    if (card) snd_ctl_close(card);
    if (pcm) snd_pcm_close(pcm);
    if (sock >= 0) close(sock);
    return 0;
}
