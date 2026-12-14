// The encoder owns its dedicated tty from session acceptance to shutdown.
// Observe it without opening the device or consuming any protocol bytes.
#pragma once

#include <errno.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/inotify.h>
#include <sys/stat.h>
#include <unistd.h>

struct desktop_mirror {
    int fd, streaming;
    uint64_t interval, next, interactive_until;
};

static inline struct desktop_mirror mirror_watch(void) {
    struct desktop_mirror m = {.fd = -1};
    const char *port = getenv("CRANOS_VR_PORT");
    const char *device = getenv("CRANOS_NVENC_DEVICE");
    const char *rate = getenv("CRANOS_VR_MIRROR_FPS");
    struct stat st;
    if (!port || !*port || !device || stat(device, &st) || !S_ISCHR(st.st_mode))
        return m;
    char *end;
    long fps = rate ? strtol(rate, &end, 10) : 2;
    if (fps <= 0 || fps > 1000 || (rate && *end))
        return m;
    int fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (fd < 0)
        return m;
    if (inotify_add_watch(fd, device, IN_OPEN | IN_CLOSE | IN_DELETE_SELF | IN_MOVE_SELF) < 0) {
        close(fd);
        return m;
    }
    m.fd = fd;
    m.interval = (1000000000ULL + fps - 1) / fps;
    return m;
}

static inline int mirror_ready(struct desktop_mirror *m, uint64_t now) {
    if (!m->interval)
        return 1;
    // A single device watch produces nameless, fixed-size records.
    struct inotify_event ev;
    for (;;) {
        ssize_t n = read(m->fd, &ev, sizeof(ev));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 && errno == EAGAIN)
            break;
        if (n != sizeof(ev) || !(ev.mask & (IN_OPEN | IN_CLOSE))) {
            // Lost watch, queue overflow or I/O error. Restore normal capture.
            close(m->fd);
            *m = (struct desktop_mirror){.fd = -1};
            return 1;
        }
        m->streaming = !!(ev.mask & IN_OPEN);
        m->next = 0;
    }
    return !m->streaming || now >= m->next || now < m->interactive_until;
}

static inline void mirror_presented(struct desktop_mirror *m, uint64_t now) {
    if (m->streaming)
        m->next = now + m->interval;
}

static inline void mirror_input(struct desktop_mirror *m, uint64_t now) {
    m->interactive_until = now + 500000000ULL;
}
