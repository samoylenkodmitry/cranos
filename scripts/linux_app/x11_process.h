/*
 * The program of a window. CranOS knows a program by the number of its launch and by its first process.
 * The window can belong to another process of the program, for example when a script starts it.
 *
 * The X server knows the process of each connection. Its X-Resource extension tells it. This file sends the
 * request itself, because an image can be without libXRes. A server without the extension leaves the
 * property that most programs set.
 */
#ifndef CRANOS_X11_PROCESS_H
#define CRANOS_X11_PROCESS_H

#include <X11/Xlibint.h>
#include <X11/extensions/XResproto.h>
#undef min
#undef max

// The event SHOW from the desktop: a person wants to see one program of a shared guest. `a` is the first process
// of the program, `b` is the number of its launch.
#define CRANOS_EV_SHOW 13u

static unsigned x11_ask_process(Display *dpy, Window w) {
    int opcode, event, error;
    if (!XQueryExtension(dpy, XRES_NAME, &opcode, &event, &error))
        return 0;
    // The answer has a list of values: a head of three words, then the words of the value.
    uint32_t words[16] = {0};
    xXResQueryClientIdsReply reply;
    xXResQueryClientIdsReq *req;
    LockDisplay(dpy);
    GetReqExtra(XResQueryClientIds, sz_xXResClientIdSpec, req);
    req->reqType = (CARD8)opcode;
    req->XResReqType = X_XResQueryClientIds;
    req->numSpecs = 1;
    xXResClientIdSpec spec = {.client = (CARD32)w, .mask = X_XResLocalClientPIDMask};
    memcpy(req + 1, &spec, sizeof(spec));
    if (_XReply(dpy, (xReply *)&reply, 0, xFalse)) {
        unsigned long length = reply.length, wanted = length < 16 ? length : 16;
        _XRead(dpy, (char *)words, (long)(4 * wanted));
        _XEatDataWords(dpy, length - wanted);
        if (!reply.numIds || length < 4 || words[2] < 4)
            words[3] = 0;
    }
    UnlockDisplay(dpy);
    SyncHandle();
    return words[3];
}

static unsigned x11_window_process(Display *d, Window w) {
    unsigned process = x11_ask_process(d, w);
    if (process)
        return process;
    Atom type = None;
    int format = 0;
    unsigned long count = 0, rest = 0;
    unsigned char *data = NULL;
    XGetWindowProperty(d, w, XInternAtom(d, "_NET_WM_PID", False), 0, 1, False, XA_CARDINAL, &type, &format, &count, &rest,
                       &data);
    if (data && format == 32 && count)
        process = (unsigned)*(unsigned long *)data;
    if (data)
        XFree(data);
    return process;
}

// Returns the launch of a process, or 0. All processes of a program are in the group of its launch, see
// apply_child_cgroup() in cranos_zygote.c.
static unsigned launch_of_process(unsigned process) {
    char path[64], line[256];
    unsigned launch = 0;
    snprintf(path, sizeof(path), "/proc/%u/cgroup", process);
    FILE *f = process ? fopen(path, "re") : NULL;
    while (f && !launch && fgets(line, sizeof(line), f)) {
        char *at = strstr(line, "/app-");
        if (!at || sscanf(at, "/app-%u", &launch) != 1)
            launch = 0;
    }
    if (f)
        fclose(f);
    return launch;
}

static unsigned parent_of(unsigned process) {
    char path[64], line[512];
    unsigned parent = 0;
    snprintf(path, sizeof(path), "/proc/%u/stat", process);
    FILE *f = fopen(path, "re");
    if (f && fgets(line, sizeof(line), f)) {
        // The name of a program can contain spaces and brackets.
        char *end = strrchr(line, ')');
        if (!end || sscanf(end, ") %*c %u", &parent) != 1)
            parent = 0;
    }
    if (f)
        fclose(f);
    return parent;
}

// Returns true when the process belongs to the program with this launch and this first process. A guest
// without groups has the session and the parents only.
static int process_belongs_to(unsigned process, unsigned launch, unsigned first) {
    unsigned own = launch_of_process(process);
    if (own || !process || !first)
        return own && own == launch;
    if (getsid((pid_t)process) == (pid_t)first)
        return 1;
    for (int i = 0; process > 1 && i < 64; ++i) {
        if (process == first)
            return 1;
        process = parent_of(process);
    }
    return 0;
}

#endif
