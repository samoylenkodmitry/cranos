// Optional GPU service launcher. The owner alone holds the primary node.
// Usage: cranos_display_owner CARD GENERATION PROGRAM [ARGS...]
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include "display_link.h"
#include "display_scanout.h"

// Accept one existing, unscaled console. Never guess a mode, take over
// another DRM master, or enable a panel without a return framebuffer.
static int find_console(struct display_scanout *s, drmModeModeInfo *mode) {
    if (!drmIsMaster(s->fd)) return -1;
    drmModeRes *r = drmModeGetResources(s->fd);
    if (!r) return -1;
    int ok = 0;
    for (int i = 0; i < r->count_crtcs; ++i) {
        drmModeCrtc *c = drmModeGetCrtc(s->fd, r->crtcs[i]);
        if (!c) goto done;
        if (c->mode_valid || c->buffer_id) {
            if (s->crtc || !c->mode_valid || !c->buffer_id || c->x || c->y) {
                drmModeFreeCrtc(c);
                goto done;
            }
            s->crtc = c->crtc_id;
            s->original = c->buffer_id;
            s->width = c->width;
            s->height = c->height;
            *mode = c->mode;
            s->mode = mode;
        }
        drmModeFreeCrtc(c);
    }
    if (!s->crtc || !s->width || !s->height || s->width > 4096 || s->height > 2160)
        goto done;
    for (int i = 0; i < r->count_connectors; ++i) {
        drmModeConnector *out = drmModeGetConnectorCurrent(s->fd, r->connectors[i]);
        if (!out) goto done;
        uint32_t encoder = out->encoder_id;
        int connected = out->connection == DRM_MODE_CONNECTED;
        drmModeFreeConnector(out);
        if (!encoder) continue;
        drmModeEncoder *e = drmModeGetEncoder(s->fd, encoder);
        if (!e) goto done;
        int attached = e->crtc_id == s->crtc;
        drmModeFreeEncoder(e);
        if (attached) {
            if (!connected || s->connector) goto done;
            s->connector = r->connectors[i];
        }
    }
    ok = s->connector && display_is_current(s, s->original);
done:
    drmModeFreeResources(r);
    return ok ? 0 : -1;
}

static int receive_frame(int sock, struct display_scanout *s, uint32_t generation,
                         uint64_t *released) {
    struct display_request r = {0};
    struct iovec vec = {&r, sizeof(r)};
    union { struct cmsghdr hdr; char buf[CMSG_SPACE(2 * sizeof(int))]; } control = {0};
    struct msghdr msg = {.msg_iov = &vec, .msg_iovlen = 1, .msg_control = control.buf,
                         .msg_controllen = sizeof(control.buf)};
    ssize_t n = recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
    if (n < 0) return -1;
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    if (!n && !c) return 0;
    int fds[2];
    if (!c || c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS ||
        c->cmsg_len != CMSG_LEN(sizeof(fds))) {
        if (c && c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS &&
            c->cmsg_len == CMSG_LEN(sizeof(int))) {
            int fd;
            memcpy(&fd, CMSG_DATA(c), sizeof(fd));
            close(fd);
        }
        return -1;
    }
    memcpy(fds, CMSG_DATA(c), sizeof(fds));
    struct display_ack ack = {.serial = r.serial};
    int valid = n == sizeof(r) && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) &&
        r.generation == generation && !r.reserved && r.released == *released &&
        !display_present(s, r.frame, fds[0], fds[1], r.serial, &ack.retired);
    close(fds[0]);
    close(fds[1]);
    if (!valid) return -1;
    *released = ack.retired;
    return send(sock, &ack, sizeof(ack), MSG_NOSIGNAL | MSG_DONTWAIT) == sizeof(ack) ? 1 : -1;
}

// A timeout is not a release. A synchronous console restore may recover
// the output, but never turn the failed transaction into a successful one.
static int restore_console(struct display_scanout *s, struct display_ack *ack) {
    if (!s->pending) {
        if (!s->active) return display_is_current(s, s->original) ? 0 : -1;
        if (!display_flip(s, s->original, 0, &ack->retired)) return 0;
    }
    if ((s->active && display_is_current(s, s->active)) ||
        (s->pending && display_is_current(s, s->pending)) || display_is_current(s, s->original)) {
        if (!drmModeSetCrtc(s->fd, s->crtc, s->original, 0, 0, &s->connector, 1, s->mode) &&
            display_is_current(s, s->original))
            fprintf(stderr, "display owner recovered the console after a flip failure\n");
    }
    return -1;
}

int main(int argc, char **argv) {
    uint32_t generation;
    if (argc < 4 || display_number(argv[2], &generation)) return 1;
    struct display_scanout s = {.fd = open(argv[1], O_RDWR | O_CLOEXEC)};
    drmModeModeInfo mode;
    if (s.fd < 0 || find_console(&s, &mode)) {
        fprintf(stderr, "display owner needs one active console and a free DRM master\n");
        return 1;
    }
    // The separate pipe survives a renderer crash. Only the owner
    // can confirm recovery to the supervisor during RENDERER_DRAIN.
    int pair[2], done[2];
    if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair) || pipe2(done, O_NONBLOCK)) return 1;
    pid_t child = fork();
    if (child < 0) return 1;
    if (!child) {
        close(s.fd);
        close(pair[0]);
        close(done[1]);
        char fd[32], receipt[32];
        snprintf(fd, sizeof(fd), "%d", pair[1]);
        snprintf(receipt, sizeof(receipt), "%d", done[0]);
        char **args = calloc((size_t)argc + 2, sizeof(*args));
        if (!args) _exit(127);
        args[0] = argv[3];
        args[1] = "--display-fd";
        args[2] = fd;
        args[3] = argv[2];
        args[4] = receipt;
        for (int i = 4; i < argc; i++) args[i + 1] = argv[i];
        execv(args[0], args);
        _exit(127);
    }
    close(pair[1]);
    close(done[0]);
    signal(SIGPIPE, SIG_IGN);
    uint64_t released = 0;
    int rc;
    do {
        rc = receive_frame(pair[0], &s, generation, &released);
    } while (rc > 0);
    struct display_ack end = {0};
    int restored = !restore_console(&s, &end);
    if (close(s.fd)) restored = 0;
    if (restored) {
        if (write(done[1], "R", 1) != 1 && errno != EPIPE) restored = 0;
        if (!rc && restored)
            (void)send(pair[0], &end, sizeof(end), MSG_NOSIGNAL | MSG_DONTWAIT);
    }
    close(done[1]);
    close(pair[0]);
    fprintf(stderr, "display owner generation=%u last=%llu restored=%d error=%d\n",
            generation, (unsigned long long)s.newest, restored, rc != 0);
    int status;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || !restored || rc)
        return 1;
    return WEXITSTATUS(status);
}
