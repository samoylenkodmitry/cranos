// Play one continuous sine on one channel of the default ALSA output. The
// recording of the emulated device then shows every gap and every lost period.
// "crash" ends the whole guest without a cleanup after the given time.
#include <alsa/asoundlib.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/reboot.h>
#include <time.h>
#include <unistd.h>

#define RATE 48000u

static double seconds(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s HZ left|right [crash SECONDS]\n", argv[0]);
        return 2;
    }
    const unsigned hz = (unsigned)atoi(argv[1]);
    const int channel = !strcmp(argv[2], "right");
    const double crash = argc > 4 && !strcmp(argv[3], "crash") ? atof(argv[4]) : 0;
    if (!hz || RATE % hz) return 2;
    const unsigned cycle = RATE / hz;

    snd_pcm_t *pcm;
    int err = snd_pcm_open(&pcm, "default", SND_PCM_STREAM_PLAYBACK, 0);
    if (!err)
        err = snd_pcm_set_params(pcm, SND_PCM_FORMAT_S16_LE, SND_PCM_ACCESS_RW_INTERLEAVED, 2, RATE, 1, 60000);
    if (err) {
        fprintf(stderr, "tone: %s\n", snd_strerror(err));
        return 1;
    }
    unsigned n = 0, xruns = 0;
    const double start = seconds();
    for (;;) {
        short frames[240][2] = {{0}};
        for (unsigned i = 0; i < 240; ++i)
            frames[i][channel] = (short)lrint(8000 * sin(2 * M_PI * ((n + i) % cycle) / cycle));
        for (snd_pcm_uframes_t done = 0; done < 240;) {
            snd_pcm_sframes_t count = snd_pcm_writei(pcm, frames + done, 240 - done);
            if (count < 0) {
                fprintf(stderr, "tone: %s, xruns %u\n", snd_strerror((int)count), ++xruns);
                if (snd_pcm_recover(pcm, (int)count, 1) < 0) return 1;
                continue;
            }
            done += (snd_pcm_uframes_t)count;
        }
        n += 240;
        if (crash > 0 && seconds() - start >= crash) {
            // The program needs root for this call. The test image sets the mode.
            if (setuid(0) || reboot(RB_AUTOBOOT)) perror("tone: reboot");
            return 1;
        }
    }
}
