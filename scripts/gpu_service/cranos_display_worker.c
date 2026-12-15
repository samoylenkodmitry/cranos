// Private GPU service path for fenced, single-plane linear BGRX frames.
// The launcher gives each client a separate
// SOCK_SEQPACKET pair. No display ownership, mode change or CPU pixel mapping.
#define _GNU_SOURCE
#include <linux/sync_file.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/un.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include "display_copy.h"

int main(int argc, char **argv) {
    struct display_slots slots = {0};
    struct target targets[DISPLAY_TARGETS] = {0};
    if (argc != 1) {
        REQUIRE(argc == 3 && !strcmp(argv[1], "--client"));
        REQUIRE(*argv[2] && !argv[2][strspn(argv[2], "0123456789")]);
        unsigned long long value = strtoull(argv[2], NULL, 10);
        REQUIRE(value && value <= UINT32_MAX);
        slots.generation = (uint32_t)value;
    }
    // Legacy peers use one-off allocations and cannot opt into recycling
    // by changing the packet size mid-stream.
    size_t bytes = slots.generation ? sizeof(struct display_request) : sizeof(struct display_frame);
    // stdin is a private socket, never a device node or a public listener.
    int kind;
    socklen_t size = sizeof(kind);
    REQUIRE(!getsockopt(0, SOL_SOCKET, SO_TYPE, &kind, &size) && kind == SOCK_SEQPACKET);
    struct sockaddr_un peer;
    size = sizeof(peer);
    REQUIRE(!getpeername(0, (struct sockaddr *)&peer, &size) && peer.sun_family == AF_UNIX);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGALRM, SIG_DFL);
    for (int initialized = 0;; initialized = 1) {
        int fds[2];
        struct display_request request = {0};
        struct iovec iov = {&request, bytes};
        union { struct cmsghdr header; char buf[CMSG_SPACE(sizeof(fds))]; } control = {0};
        struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1,
            .msg_control = control.buf, .msg_controllen = sizeof(control.buf)};
        ssize_t n = recvmsg(0, &msg, MSG_CMSG_CLOEXEC);
        if (!n && !msg.msg_controllen) {
            release_display(targets);
            return 0;
        }
        struct cmsghdr *hdr = CMSG_FIRSTHDR(&msg);
        REQUIRE(n == (ssize_t)bytes && valid_display_frame(request.frame) &&
                !(msg.msg_flags & (MSG_CTRUNC | MSG_TRUNC)));
        int slot = slots.generation ? reserve_target(&slots, &request) : 0;
        REQUIRE(slot >= 0);
        REQUIRE(hdr && hdr->cmsg_level == SOL_SOCKET && hdr->cmsg_type == SCM_RIGHTS &&
                hdr->cmsg_len == CMSG_LEN(sizeof(fds)) && !CMSG_NXTHDR(&msg, hdr));
        memcpy(fds, CMSG_DATA(hdr), sizeof(fds));
        alarm(5);
        struct sync_file_info sync = {0};
        REQUIRE(!ioctl(fds[1], SYNC_IOC_FILE_INFO, &sync) && sync.status >= 0);
        if (!initialized) setup();
        transfer(fds, &request.frame, &targets[slot]);
        memcpy(CMSG_DATA(hdr), fds, sizeof(fds));
        REQUIRE(sendmsg(0, &msg, MSG_NOSIGNAL) == (ssize_t)bytes);
        if (!slots.generation) discard(&targets[slot]);
        close(fds[1]);
        alarm(0);
    }
}
