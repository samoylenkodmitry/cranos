// The end of a session by the host.
#ifndef CRANOS_SESSION_END_H
#define CRANOS_SESSION_END_H

#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

// The desktop asks if the programs still answer, because it must not keep the memory of a program that
// hangs. An older desktop ignores these flags of HC_SURFACE_META and never asks.
#define SURFACE_META_PINGS 32ULL    // This display process can ask its programs.
#define SURFACE_META_ANSWERED 64ULL // All programs have answered the last question.
#define SURFACE_META_WOKE 128ULL    // The saved memory came back, or the guest goes on after a copy.
// No program has a window with a frame, but one without a frame is there, for example a splash screen.
#define SURFACE_META_BARE 256ULL

// Asks the session script to end its programs while they still have their display. The session then
// ends this process too. Returns 0 when no session listens. The caller ends by itself in that case.
static int ask_session_to_end(void) {
    const char *text = getenv("CRANOS_SESSION_PID");
    pid_t session = text ? (pid_t)strtol(text, NULL, 10) : 0;
    return session > 1 && session == getppid() && kill(session, SIGTERM) == 0;
}

// Tells the session script if a window is there. The display process calls this after its first frame.
// The session ends when also no program runs. A test without the loop of the display does not call it.
static inline void tell_windows(int windows) {
    static int told_none;
    if (told_none == !windows)
        return;
    told_none = !windows;
    if (windows) {
        (void)unlink("/tmp/cranos-no-window");
        return;
    }
    int file = open("/tmp/cranos-no-window", O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
    if (file >= 0)
        close(file);
}

// Tells the session script the process of a window. A process from the message bus counts as a service until it
// has a window. After that it stays a program, because it can still work without a window.
static inline void tell_owner(long process) {
    static long told[32];
    static unsigned count;
    for (unsigned i = 0; i < 32; ++i)
        if (told[i] == process)
            return;
    told[count++ % 32] = process;
    int file = open("/tmp/cranos-window-owners", O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (file < 0)
        return;
    (void)dprintf(file, "%ld\n", process);
    close(file);
}

#endif
