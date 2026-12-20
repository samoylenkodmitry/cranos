// Optional GPU service launcher. The owner alone holds the primary node.
// Usage: cranos_display_owner [--connector ID] CARD GENERATION PROGRAM [ARGS...]
//        cranos_display_owner [--connector ID] --check-console CARD
//        cranos_display_owner --inventory CARD
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <sys/wait.h>
#include "display_link.h"
#include "display_console.h"
#include "display_sysfs.h"

static int receive_frame(int sock, struct display_scanout *s, const struct console_layout *layout,
                         uint32_t generation,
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
        layout_matches(s, layout, 1) &&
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
    if (argc == 3 && !strcmp(argv[1], "--inventory")) {
        int fd = open(argv[2], O_RDONLY | O_CLOEXEC);
        struct display_inventory report;
        if (fd < 0 || inventory(fd, &report) || close(fd)) return 1;
        return write(STDOUT_FILENO, &report, sizeof(report)) != sizeof(report);
    }
    if (argc == 3 && !strcmp(argv[1], "--inventory-sysfs")) {
        struct display_inventory report;
        if (inventory_sysfs(argv[2], &report)) return 1;
        return write(STDOUT_FILENO, &report, sizeof(report)) != sizeof(report);
    }
    uint32_t generation = 0, selected = 0;
    if (argc > 1 && !strcmp(argv[1], "--connector")) {
        if (argc < 5 || display_number(argv[2], &selected)) return 1;
        argc -= 2;
        argv += 2;
    }
    int check = argc > 1 && !strcmp(argv[1], "--check-console");
    if (check ? argc != 3 : (argc < 4 || display_number(argv[2], &generation))) return 1;
    struct display_scanout s = {.fd = open(argv[check ? 2 : 1], O_RDWR | O_CLOEXEC)};
    struct console_layout layout;
    if (s.fd < 0 || find_console(&s, selected, &layout)) {
        fprintf(stderr, "display owner return=unavailable crtc=%u fb=%u connector=%u\n",
                s.crtc, s.original, s.connector);
        return 1;
    }
    if (check) {
        if (close(s.fd)) return 1;
        fprintf(stderr, "display owner return=test-only crtc=%u fb=%u connector=%u size=%ux%u\n",
                s.crtc, s.original, s.connector, s.width, s.height);
        return 0;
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
        rc = receive_frame(pair[0], &s, &layout, generation, &released);
    } while (rc > 0);
    struct display_ack end = {0};
    int restored = target_attached(&s) && !restore_console(&s, &end) && console_restored(&s, &layout);
    if (close(s.fd)) restored = 0;
    if (restored) {
        if (write(done[1], "R", 1) != 1 && errno != EPIPE) restored = 0;
        if (!rc && restored)
            (void)send(pair[0], &end, sizeof(end), MSG_NOSIGNAL | MSG_DONTWAIT);
    }
    close(done[1]);
    close(pair[0]);
    fprintf(stderr, "display owner generation=%u last=%llu restored=%d error=%d\n",
            generation, (unsigned long long)s.newest, restored, rc != 0 || !restored);
    int status;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || !restored || rc)
        return 1;
    return WEXITSTATUS(status);
}
