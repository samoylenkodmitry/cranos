// The end of a session by the host.
#ifndef CRANOS_SESSION_END_H
#define CRANOS_SESSION_END_H

#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <time.h>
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

#ifndef CRANOS_NO_WINDOW_PATH // A test sets its own path.
#define CRANOS_NO_WINDOW_PATH "/tmp/cranos-no-window"
#endif
// CranOS forgets a Quit after this time (QUIT_NS in session_end.rs). A program can ask the person, and the person
// can go on with it.
#define QUIT_SECONDS 60

static struct {
    int told_none;
    time_t quit_until;
} session_windows;

static inline time_t session_seconds(void) {
    struct timespec now;
    return clock_gettime(CLOCK_MONOTONIC, &now) == 0 ? now.tv_sec : 0;
}

static inline void tell_no_window(void) {
    int file = open(CRANOS_NO_WINDOW_PATH, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (file < 0)
        return;
    if (session_seconds() < session_windows.quit_until)
        (void)!write(file, "quit\n", 5);
    close(file);
}

// Tells the session script if a window is there. The display process calls this after its first frame.
// The session ends when also no program runs. A test without the loop of the display does not call it.
static inline void tell_windows(int windows) {
    if (session_windows.told_none == !windows)
        return;
    session_windows.told_none = !windows;
    if (windows)
        (void)unlink(CRANOS_NO_WINDOW_PATH);
    else
        tell_no_window();
}

// The person ends the programs. No later window is wanted then, so the session does not wait for one.
static inline void person_quits(void) {
    session_windows.quit_until = session_seconds() + QUIT_SECONDS;
    if (session_windows.told_none)
        tell_no_window();
}

#endif
