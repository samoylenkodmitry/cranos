// The encoder owns a dedicated tty or an accepted Unix connection for one
// session. Observe the endpoint without opening it or consuming protocol bytes.
#pragma once

#include <errno.h>
#include <linux/net.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/inotify.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

struct desktop_mirror {
    int fd, streaming;
    uint64_t interval, next, interactive_until;
    const char *socket_path;
    uint64_t check_at;
};

static inline int vr_session(void) {
    const char *port = getenv("CRANOS_VR_PORT");
    const char *bus = getenv("CRANOS_VR_BUS_DEVICE");
    return (port && *port) || (bus && *bus);
}

static inline struct desktop_mirror mirror_watch(void) {
    struct desktop_mirror m = {.fd = -1};
    const char *device = getenv("CRANOS_NVENC_DEVICE");
    const char *socket_path = getenv("CRANOS_NVENC_SOCKET");
    const char *rate = getenv("CRANOS_VR_MIRROR_FPS");
    struct stat st;
    if (!vr_session())
        return m;
    char *end;
    long fps = rate ? strtol(rate, &end, 10) : 2;
    if (fps <= 0 || fps > 1000 || (rate && *end))
        return m;
    if (device && !stat(device, &st) && S_ISCHR(st.st_mode)) {
        int fd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
        if (fd < 0)
            return m;
        if (inotify_add_watch(fd, device, IN_OPEN | IN_CLOSE | IN_DELETE_SELF | IN_MOVE_SELF) < 0) {
            close(fd);
            return m;
        }
        m.fd = fd;
    } else if (socket_path && !stat(socket_path, &st) && S_ISSOCK(st.st_mode)) {
        m.socket_path = socket_path;
    } else {
        return m;
    }
    m.interval = (1000000000ULL + fps - 1) / fps;
    return m;
}

// An AF_UNIX listener stays open across sessions. Linux lists its accepted
// stream under the same pathname with state SS_CONNECTED. Connecting here
// ourselves would occupy the worker. A failed observation leaves capture live.
static inline int mirror_connected(const char *path) {
    FILE *sockets = fopen("/proc/net/unix", "re");
    if (!sockets)
        return 0;
    char line[256];
    int connected = 0;
    while (fgets(line, sizeof(line), sockets)) {
        unsigned type, state;
        int name = 0;
        // Num RefCount Protocol Flags Type St Inode [Path]
        if (sscanf(line, "%*s %*x %*x %*x %x %x %*u %n", &type, &state, &name) != 2 ||
            !name || type != SOCK_STREAM || state != SS_CONNECTED)
            continue;
        line[strcspn(line, "\n")] = 0;
        if (!strcmp(line + name, path)) {
            connected = 1;
            break;
        }
    }
    fclose(sockets);
    return connected;
}

static inline int mirror_ready(struct desktop_mirror *m, uint64_t now) {
    if (!m->interval)
        return 1;
    if (m->socket_path && now >= m->check_at) {
        m->check_at = now + 100000000ULL;
        int streaming = mirror_connected(m->socket_path);
        if (streaming != m->streaming) {
            m->streaming = streaming;
            m->next = 0;
        }
    }
    // A single device watch produces nameless, fixed-size records.
    struct inotify_event ev;
    while (m->fd >= 0) {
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
