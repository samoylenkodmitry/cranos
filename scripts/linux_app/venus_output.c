// Optional owner of a single *guest* VirtIO output. The launcher gives
// this unprivileged process a primary fd. Only the compositor gets a socket.
#define _GNU_SOURCE
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include "../gpu_service/display_scanout.h"

static int open_output(struct display_scanout *s, drmModeModeInfo *mode) {
    drmVersion *version = drmGetVersion(s->fd);
    if (!version) return -1;
    int virtio = !strcmp(version->name, "virtio_gpu");
    drmFreeVersion(version);
    if (!virtio || !drmIsMaster(s->fd)) return -1;
    drmModeRes *r = drmModeGetResources(s->fd);
    if (!r) return -1;
    if (r->count_crtcs == 1 && r->count_connectors == 1) {
        s->crtc = r->crtcs[0];
        s->connector = r->connectors[0];
    }
    drmModeFreeResources(r);
    if (!s->crtc || !s->connector) return -1;
    drmModeCrtc *c = drmModeGetCrtc(s->fd, s->crtc);
    drmModeConnector *out = drmModeGetConnector(s->fd, s->connector);
    if (c && out && out->count_modes && out->connection == DRM_MODE_CONNECTED) {
        *mode = c->mode_valid ? c->mode : out->modes[0];
        s->original = c->buffer_id;
        s->mode = mode;
        s->width = mode->hdisplay;
        s->height = mode->vdisplay;
    }
    if (c) drmModeFreeCrtc(c);
    if (out) drmModeFreeConnector(out);
    return s->width && s->width <= 4096 && s->height && s->height <= 2160 &&
           display_is_current(s, s->original) ? 0 : -1;
}

// Every connection lives for one session. The compositor allows one
// outstanding packet. The reply names the previously displayed serial.
static int next_frame(int sock, struct display_scanout *s) {
    struct display_request request = {0};
    union { struct cmsghdr hdr; char buf[CMSG_SPACE(2 * sizeof(int))]; } control = {0};
    struct iovec vec = {&request, sizeof(request)};
    struct msghdr msg = {.msg_iov = &vec, .msg_iovlen = 1, .msg_control = control.buf,
                         .msg_controllen = sizeof(control.buf)};
    ssize_t n = recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
    if (!n || (n < 0 && errno == ECONNRESET)) return 0;
    if (n < 0) return -1;
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    int fds[2];
    if (!c || c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS ||
        c->cmsg_len != CMSG_LEN(sizeof(fds))) return -1;
    memcpy(fds, CMSG_DATA(c), sizeof(fds));
    uint64_t retired = 0;
    int accepted = n == sizeof(request) && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) &&
        request.generation == 1 && !request.reserved && request.serial == s->newest + 1 &&
        request.released == (s->newest ? s->newest - 1 : 0) &&
        !display_present(s, request.frame, fds[0], fds[1], request.serial, &retired);
    close(fds[0]);
    close(fds[1]);
    if (!accepted || retired != request.serial - 1) return -1;
    ssize_t written = send(sock, &retired, sizeof(retired), MSG_NOSIGNAL);
    if (written == sizeof(retired)) return 1;
    return written < 0 && (errno == EPIPE || errno == ECONNRESET) ? 0 : -1;
}

int main(int argc, char **argv) {
    if (argc < 2 || !getuid()) return 1;
    struct display_scanout s = {.fd = 197};
    drmModeModeInfo mode;
    int pair[2];
    if (open_output(&s, &mode) || socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair)) {
        fprintf(stderr, "venus-output: guest display unavailable, using the desktop alone\n");
        close(s.fd);
        execv(argv[1], &argv[1]);
        return 1;
    }
    pid_t child = fork();
    if (child < 0) return 1;
    if (!child) {
        close(s.fd);
        close(pair[0]);
        if (dup2(pair[1], 198) < 0) _exit(1);
        close(pair[1]);
        char size[32];
        snprintf(size, sizeof(size), "%ux%u", s.width, s.height);
        if (setenv("CRANOS_WL_OUTPUT", size, 1)) _exit(1);
        execv(argv[1], &argv[1]);
        _exit(1);
    }
    close(pair[1]);
    int result;
    do {
        result = next_frame(pair[0], &s);
    } while (result == 1);
    close(pair[0]);
    uint64_t released = 0;
    int restored = !s.pending && (!s.active || !display_flip(&s, s.original, 0, &released)) &&
                   released == s.newest && display_is_current(&s, s.original);
    fprintf(stderr, "VENUS_OUTPUT frames=%llu width=%u height=%u restored=%d error=%d\n",
            (unsigned long long)s.newest, s.width, s.height, restored, result < 0);
    close(s.fd);
    int status;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status)) return 1;
    return !restored || result < 0 ? 1 : WEXITSTATUS(status);
}
