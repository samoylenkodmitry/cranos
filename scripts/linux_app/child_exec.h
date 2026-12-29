#ifndef CRANOS_CHILD_EXEC_H
#define CRANOS_CHILD_EXEC_H

#include <errno.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

/* exec keeps ignored signals and the blocked set. Only the supervisor should
 * ignore SIGPIPE when a process closes its end of a control pipe. */
static inline int exec_guest_child(char *const argv[]) {
    struct sigaction action = { .sa_handler = SIG_DFL };
    sigemptyset(&action.sa_mask);
    for (int sig = 1; sig < NSIG; sig++) {
        if (sig == SIGKILL || sig == SIGSTOP) continue;
        /* libc reserves some signal numbers for threads. */
        if (sigaction(sig, &action, NULL) < 0 && errno != EINVAL) return -1;
    }
    if (sigprocmask(SIG_SETMASK, &action.sa_mask, NULL) < 0) return -1;
    return execv(argv[0], argv);
}

/* The GLX part of an X server asks EGL for picture formats. EGL loads the drivers of Mesa and LLVM, about 160 MiB of
 * files, and then fails, because the server cannot open the card. Mesa gives a fixed list of formats in this case.
 * Without a driver file for EGL the server gets the same list at once. The clients keep their drivers. */
static inline int exec_x_server(char *const argv[]) {
    if (setenv("__EGL_VENDOR_LIBRARY_FILENAMES", "/dev/null", 1)) return -1;
    return exec_guest_child(argv);
}

#endif
