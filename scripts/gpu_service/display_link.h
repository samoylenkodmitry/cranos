#pragma once
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include "display_frame.h"

// A trusted launcher gives one renderer generation its own connected
// SOCK_SEQPACKET endpoint. Only the owner has access to the primary node.
struct display_link {
    int fd;
    uint32_t generation;
    uint64_t active, retired;
};

struct display_ack {
    uint64_t serial, retired;
};

static inline int display_number(const char *s, uint32_t *out) {
    char *end;
    errno = 0;
    unsigned long n = strtoul(s, &end, 10);
    if (*s < '1' || *s > '9' || *end || errno || n > UINT32_MAX) return -1;
    *out = (uint32_t)n;
    return 0;
}

static inline int display_connect(struct display_link *link, const char *fd, const char *gen) {
    int type;
    socklen_t size = sizeof(type);
    uint32_t n, generation;
    struct sockaddr_storage peer;
    socklen_t len = sizeof(peer);
    if (link->fd >= 0 || display_number(fd, &n) || n < 3 || n > INT32_MAX ||
        display_number(gen, &generation) ||
        getsockopt(n, SOL_SOCKET, SO_TYPE, &type, &size) || type != SOCK_SEQPACKET ||
        getpeername(n, (struct sockaddr *)&peer, &len) || peer.ss_family != AF_UNIX ||
        fcntl(n, F_SETFD, FD_CLOEXEC)) return -1;
    *link = (struct display_link){.fd = (int)n, .generation = generation};
    return 0;
}

// A flip acknowledges the previous target. A command serial can skip
// numbers because the renderer also handles unrelated commands.
static inline int display_wait(struct display_link *link, uint64_t serial, int timeout) {
    struct pollfd p = {.fd = link->fd, .events = POLLIN};
    struct display_ack ack;
    if (poll(&p, 1, timeout) != 1 || !(p.revents & POLLIN) ||
        recv(link->fd, &ack, sizeof(ack), MSG_TRUNC | MSG_DONTWAIT) != sizeof(ack) ||
        ack.serial != serial || ack.retired != link->active) return -1;
    link->retired = link->active;
    link->active = serial;
    return 0;
}

// The producer must abandon its pool on any failure. A missing reply
// cannot distinguish a rejected frame from a lost completion event.
static inline int display_submit(struct display_link *link, struct display_frame frame,
                                 uint64_t serial, const int fds[2]) {
    if (serial <= link->active || !valid_display_frame(frame)) return -1;
    struct display_request r = {.frame = frame, .generation = link->generation,
        .serial = serial, .released = link->retired};
    struct iovec vec = {&r, sizeof(r)};
    union { struct cmsghdr hdr; char buf[CMSG_SPACE(2 * sizeof(int))]; } control = {0};
    struct msghdr msg = {.msg_iov = &vec, .msg_iovlen = 1, .msg_control = control.buf,
                         .msg_controllen = sizeof(control.buf)};
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(2 * sizeof(int));
    memcpy(CMSG_DATA(c), fds, 2 * sizeof(int));
    if (sendmsg(link->fd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT) != sizeof(r)) return -1;
    return display_wait(link, serial, 2200);
}

static inline int display_finish(struct display_link *link) {
    if (link->fd < 0) return 0;
    int failed = shutdown(link->fd, SHUT_WR) || display_wait(link, 0, 1000);
    close(link->fd);
    link->fd = -1;
    return failed ? -1 : 0;
}
