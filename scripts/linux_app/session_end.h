// The end of a session by the host.
#ifndef CRANOS_SESSION_END_H
#define CRANOS_SESSION_END_H

#include <signal.h>
#include <stdlib.h>
#include <unistd.h>

// Asks the session script to end its programs while they still have their display. The session then
// ends this process too. Returns 0 when no session listens. The caller ends by itself in that case.
static int ask_session_to_end(void) {
    const char *text = getenv("CRANOS_SESSION_PID");
    pid_t session = text ? (pid_t)strtol(text, NULL, 10) : 0;
    return session > 1 && session == getppid() && kill(session, SIGTERM) == 0;
}

#endif
