/*
 * Capture 48 kHz 16-bit interleaved stereo PCM from an ALSA loopback device
 * and forward 5 ms (240-frame, 960-byte) datagrams to cranvr-nvenc-host over
 * a local Unix SOCK_DGRAM socket.
 */
#include <alsa/asoundlib.h>
#include <errno.h>
#include <signal.h>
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
#define AUDIO_BUFFER_FRAMES 960u

static volatile sig_atomic_t g_stop = 0;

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

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s <unix-dgram-socket> [alsa-device]\n", argv[0]);
        return 2;
    }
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

    int sock = socket(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (sock < 0) {
        perror("vr_audio: socket");
        return 1;
    }

    snd_pcm_t *pcm = NULL;
    int err = snd_pcm_open(&pcm, alsa_dev, SND_PCM_STREAM_CAPTURE, 0);
    if (err < 0) {
        fprintf(stderr, "vr_audio: snd_pcm_open(%s): %s\n", alsa_dev, snd_strerror(err));
        close(sock);
        return 1;
    }
    err = configure_capture(pcm);
    if (err < 0) {
        fprintf(stderr, "vr_audio: configure_capture(%s): %s\n", alsa_dev, snd_strerror(err));
        snd_pcm_close(pcm);
        close(sock);
        return 1;
    }

    int16_t buf[AUDIO_PERIOD_FRAMES * AUDIO_CHANNELS];
    while (!g_stop) {
        snd_pcm_sframes_t frames = snd_pcm_readi(pcm, buf, AUDIO_PERIOD_FRAMES);
        if (frames == -EPIPE) {
            if (snd_pcm_prepare(pcm) < 0) break;
            continue;
        }
        if (frames == -ESTRPIPE) {
            while ((err = snd_pcm_resume(pcm)) == -EAGAIN && !g_stop) {
                usleep(10000);
            }
            if (err < 0 && snd_pcm_prepare(pcm) < 0) break;
            continue;
        }
        if (frames == -EINTR) {
            continue;
        }
        if (frames < 0) {
            fprintf(stderr, "vr_audio: snd_pcm_readi: %s\n", snd_strerror((int)frames));
            break;
        }
        if (frames == 0) {
            continue;
        }
        size_t bytes = (size_t)frames * AUDIO_BYTES_PER_FRAME;
        ssize_t sent = sendto(
            sock, buf, bytes, MSG_DONTWAIT, (const struct sockaddr *)&dst, sizeof(dst));
        if (sent < 0) {
            int e = errno;
            if (e != ENOENT && e != EAGAIN && e != EWOULDBLOCK && e != ECONNREFUSED && e != EINTR) {
                fprintf(stderr, "vr_audio: sendto: %s\n", strerror(e));
                break;
            }
        }
    }

    snd_pcm_close(pcm);
    close(sock);
    return 0;
}
