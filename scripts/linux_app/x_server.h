#ifndef CRANOS_X_SERVER_H
#define CRANOS_X_SERVER_H
/* The X server of the common Linux (`scripts/x_server`). It starts before CranOS stores this Linux, so each copy has
 * a running one and its program connects at once. The server has its own root folder:
 *
 *     /bin       the server, and `sh` with `xkbcomp` for its keyboard tables (cranos_tools.c)
 *     /usr       the list of the keyboard rules, and later `/usr` of the image with its fonts and keyboards
 *     /tmp       its files. The programs see the folder of its socket as `/tmp/.X11-unix`.
 *
 * `cranos_init` takes the server for a session with X11. In each other case the server ends before another one starts.
 * A copy without a running server works as before: the session starts the X server of its image. */
#ifndef X_SERVER_ROOT
#define X_SERVER_ROOT "/tools/xserver"
#endif
#define X_SERVER_SOCKETS X_SERVER_ROOT "/tmp/.X11-unix"

#ifdef __linux__
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stddef.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#ifndef SO_PEERPIDFD
#define SO_PEERPIDFD 77
#endif

/* Returns the running server as a file (pidfd_open(2)), or -1. Linux keeps the process that made the socket.
 * `number` gets its number. */
static inline int open_x_server(pid_t *number) {
    const struct sockaddr_un place = {.sun_family = AF_UNIX, .sun_path = X_SERVER_SOCKETS "/X0"};
    struct ucred owner = {0};
    socklen_t size = sizeof(owner), file_size = sizeof(int);
    int file = -1, fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    if (connect(fd, (const struct sockaddr *)&place, sizeof(place)) ||
        getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &owner, &size) ||
        getsockopt(fd, SOL_SOCKET, SO_PEERPIDFD, &file, &file_size)) file = -1;
    close(fd);
    *number = owner.pid;
    return file;
}

/* Sends the signal and waits for the end of the server. */
static inline void stop_x_server(int server, int how, int milliseconds) {
    struct pollfd end = {.fd = server, .events = POLLIN};
    (void)syscall(SYS_pidfd_send_signal, server, how, NULL, 0);
    (void)poll(&end, 1, milliseconds);
}

/* Another X server can use the same display after this call. */
static inline void end_x_server(void) {
    pid_t number;
    int server = open_x_server(&number);
    if (server >= 0) {
        stop_x_server(server, SIGKILL, 1000);
        close(server);
    }
    (void)unlink(X_SERVER_SOCKETS "/X0");
}

/* Takes the server for this session. A process gets a message about the end of its children only, and the server has
 * another parent. So this call returns a child that ends together with the server, or -1 without a server. */
static inline pid_t take_x_server(void) {
    pid_t number;
    int server = open_x_server(&number);
    if (server < 0) return -1;
    pid_t child = fork();
    if (child == 0) {
        sigset_t ends;
        sigemptyset(&ends);
        sigaddset(&ends, SIGTERM);
        sigaddset(&ends, SIGINT);
        sigprocmask(SIG_BLOCK, &ends, NULL);
        struct pollfd wait[] = {{.fd = server, .events = POLLIN},
                                {.fd = signalfd(-1, &ends, SFD_CLOEXEC), .events = POLLIN}};
        while (poll(wait, 2, -1) < 0 && errno == EINTR) {}
        if (wait[0].revents) _exit(1);
        stop_x_server(server, SIGTERM, 200);
        _exit(0);
    }
    close(server);
    return child;
}
#else
/* Tests on a Mac. */
static inline void end_x_server(void) {}
static inline int take_x_server(void) { return -1; }
#endif

#endif
