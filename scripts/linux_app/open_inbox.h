/*
 * The inbox for files and links that the desktop sends to a guest that already runs.
 *
 * The display process of the session (`wl_headless.c`, `x11.c`) polls it and gives each item to the
 * handler of the session (`open_again.sh`). An item is one of these:
 * - The path of a grant, `/grants/<id>/<name>`. The file stays on the host.
 * - A copy of a small file for an image without grants. It goes to `/tmp/open/<name>`, mode 0444.
 * - A link. Its name is `@link` and its content is the address. The desktop sends links only to a
 *   guest that announces CRANOS_INBOX_LINKS.
 * - A message that the person clicked. Its name is `@notice` and its content is the number of the
 *   message. It goes to `cranos_notify`, also in a session without a handler.
 *
 * An item that the guest cannot use must leave the inbox. It would block every later item.
 */
#ifndef CRANOS_OPEN_INBOX_H
#define CRANOS_OPEN_INBOX_H

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CRANOS_HC_INBOX_POLL 0xc4a00013ULL
#define CRANOS_HC_INBOX_READ 0xc4a00014ULL
#define CRANOS_INBOX_GRANTS 1ULL
#define CRANOS_INBOX_LINKS 2ULL
#define CRANOS_INBOX_NOTICES 4ULL
#define CRANOS_INBOX_MAX_NAME 255
#define CRANOS_INBOX_MAX_COPY (64ULL * 1024ULL * 1024ULL)
#define CRANOS_INBOX_MAX_LINK 2048
#define CRANOS_INBOX_PATH 0xffffffffULL

#ifndef CRANOS_NOTICE_HELPER
#define CRANOS_NOTICE_HELPER "/mnt/cranos_notify"
#endif
/* `cranos_notify` makes this file after the desktop said that it shows messages. */
#ifndef CRANOS_NOTICE_MARKER
#define CRANOS_NOTICE_MARKER "/tmp/cranos-notices"
#endif

enum cranos_inbox_kind { CRANOS_INBOX_NONE, CRANOS_INBOX_OPEN, CRANOS_INBOX_NOTICE };

typedef uint64_t (*cranos_inbox_call)(uint64_t op, uintptr_t ptr, uint64_t a, uint64_t b);

static inline int cranos_inbox_file_name(const char *name) {
    size_t len = strlen(name);
    if (len == 0 || len > 96 || !strcmp(name, ".") || !strcmp(name, "..")) return 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)name[i];
        int letter = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
        if (!letter && (i == 0 || (c != '.' && c != '_' && c != '-'))) return 0;
    }
    return 1;
}

static inline int cranos_inbox_grant_path(const char *path) {
    static const char prefix[] = "/grants/";
    if (strncmp(path, prefix, sizeof(prefix) - 1)) return 0;
    const char *id = path + sizeof(prefix) - 1;
    size_t digits = strspn(id, "0123456789");
    if (digits == 0 || id[digits] != '/') return 0;
    const char *name = id + digits + 1;
    if (!name[0] || strchr(name, '/') || strstr(name, "..")) return 0;
    for (const char *c = name; *c; c++)
        if ((unsigned char)*c < 0x20 || *c == 0x7f || *c == '\\' || *c == '\'') return 0;
    return 1;
}

/* The desktop checks a link before it sends one. The guest checks what it gives to a shell script. */
static inline int cranos_inbox_link(const char *link) {
    if (strncmp(link, "http://", 7) && strncmp(link, "https://", 8) && strncmp(link, "mailto:", 7))
        return 0;
    for (const char *c = link; *c; c++)
        if ((unsigned char)*c <= 0x20 || (unsigned char)*c >= 0x7f) return 0;
    return 1;
}

static inline int cranos_inbox_number(const char *text) {
    size_t digits = strspn(text, "0123456789");
    return digits > 0 && digits <= 10 && !text[digits];
}

static inline void cranos_inbox_drop(cranos_inbox_call call) {
    (void)call(CRANOS_HC_INBOX_READ, 0, UINT64_MAX, 0);
}

/* Reads `total` bytes of the first item. The host removes the item with its last byte. */
static inline int cranos_inbox_read(cranos_inbox_call call, uint64_t total, int fd, char *text) {
    static unsigned char buf[65536] __attribute__((aligned(4096)));
    uint64_t off = 0;
    while (off < total) {
        uint64_t want = total - off < sizeof(buf) ? total - off : sizeof(buf);
        /* The host writes to these pages. Each one must exist. */
        for (size_t p = 0; p < want; p += 4096) ((volatile unsigned char *)buf)[p] = 0;
        ((volatile unsigned char *)buf)[want - 1] = 0;
        uint64_t got = call(CRANOS_HC_INBOX_READ, (uintptr_t)buf, off, want);
        if (!got || got > want) return -1;
        if (text) memcpy(text + off, buf, got);
        for (uint64_t done = 0; !text && done < got;) {
            ssize_t n = write(fd, buf + done, (size_t)(got - done));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return -1;
            done += (uint64_t)n;
        }
        off += got;
    }
    return 0;
}

/* Saves the first item as the file `open_dir`/`name` and puts its path into `out`. Returns 1 for a
 * complete file. The item leaves the inbox in each case. */
static inline int cranos_inbox_save(cranos_inbox_call call, const char *name, uint64_t total,
                                    const char *open_dir, char *out, size_t cap) {
    int len = snprintf(out, cap, "%s/%s", open_dir, name);
    if (!cranos_inbox_file_name(name) || total > CRANOS_INBOX_MAX_COPY || len <= 0 || (size_t)len >= cap) {
        cranos_inbox_drop(call);
        return 0;
    }
    (void)mkdir(open_dir, 0755);
    (void)unlink(out);
    int fd = open(out, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (total == 0 || fd < 0) cranos_inbox_drop(call);
    if (fd < 0) return 0;
    int ok = cranos_inbox_read(call, total, fd, NULL) == 0;
    if (!ok) cranos_inbox_drop(call);
    if (ok) ok = fchmod(fd, 0444) == 0;
    if (close(fd) != 0) ok = 0;
    if (!ok) (void)unlink(out);
    return ok;
}

/* Puts the path, the link or the number of the next item into `out`. */
static inline enum cranos_inbox_kind cranos_inbox_take(cranos_inbox_call call, uint64_t caps, const char *open_dir,
                                    char *out, size_t cap) {
    char name[CRANOS_INBOX_MAX_NAME + 1];
    for (size_t i = 0; i < sizeof(name); i++) ((volatile char *)name)[i] = 0;
    uint64_t info = call(CRANOS_HC_INBOX_POLL, (uintptr_t)name, sizeof(name), caps);
    if (!info || info == UINT64_MAX) return CRANOS_INBOX_NONE;
    uint64_t total = info >> 32, name_len = info & 0xffffffffULL;
    if (name_len == 0 || name_len > CRANOS_INBOX_MAX_NAME || name_len >= cap) {
        cranos_inbox_drop(call);
        return CRANOS_INBOX_NONE;
    }
    name[name_len] = '\0';
    if (total == CRANOS_INBOX_PATH) {
        cranos_inbox_drop(call);
        if (!cranos_inbox_grant_path(name)) return CRANOS_INBOX_NONE;
        memcpy(out, name, name_len + 1);
        return CRANOS_INBOX_OPEN;
    }
    if (!strcmp(name, "@link") || !strcmp(name, "@notice")) {
        int notice = !strcmp(name, "@notice");
        if (total == 0 || total > CRANOS_INBOX_MAX_LINK || total >= cap ||
            cranos_inbox_read(call, total, -1, out) < 0) {
            cranos_inbox_drop(call);
            return CRANOS_INBOX_NONE;
        }
        out[total] = '\0';
        if (strlen(out) != total) return CRANOS_INBOX_NONE;
        if (notice) return cranos_inbox_number(out) ? CRANOS_INBOX_NOTICE : CRANOS_INBOX_NONE;
        return cranos_inbox_link(out) ? CRANOS_INBOX_OPEN : CRANOS_INBOX_NONE;
    }
    return cranos_inbox_save(call, name, total, open_dir, out, cap) ? CRANOS_INBOX_OPEN : CRANOS_INBOX_NONE;
}

/* Takes the next item and starts its helper. Returns 1 after a start. */
static inline int cranos_inbox_poll(cranos_inbox_call call) {
    static const char *handler;
    static int ready;
    if (!ready) {
        handler = getenv("CRANOS_OPEN_HANDLER");
        ready = 1;
    }
    uint64_t caps = access(CRANOS_NOTICE_MARKER, F_OK) == 0 ? CRANOS_INBOX_NOTICES : 0;
    if (handler && handler[0])
        caps |= CRANOS_INBOX_LINKS | (access("/grants", R_OK | X_OK) == 0 ? CRANOS_INBOX_GRANTS : 0);
    if (!caps) return 0;
    char target[CRANOS_INBOX_MAX_LINK + 1];
    enum cranos_inbox_kind kind = cranos_inbox_take(call, caps, "/tmp/open", target, sizeof(target));
    if (kind == CRANOS_INBOX_NONE || (kind == CRANOS_INBOX_OPEN && !(caps & CRANOS_INBOX_LINKS))) return 0;
    /* Nobody waits for the handler. */
    signal(SIGCHLD, SIG_IGN);
    pid_t pid = fork();
    if (pid == 0) {
        /* The program inherits this value. It waits for its own children. */
        signal(SIGCHLD, SIG_DFL);
        setsid();
        int null = open("/dev/null", O_RDWR);
        if (null >= 0) {
            for (int fd = 0; fd <= 2; fd++) (void)dup2(null, fd);
            if (null > 2) close(null);
        }
        if (kind == CRANOS_INBOX_NOTICE)
            execl(CRANOS_NOTICE_HELPER, CRANOS_NOTICE_HELPER, "--opened", target, (char *)NULL);
        else
            execl(handler, handler, target, (char *)NULL);
        _exit(127);
    }
    return pid > 0;
}

#endif /* CRANOS_OPEN_INBOX_H */
