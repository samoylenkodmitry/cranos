/*
 * Shared CRANOS_OPEN_FILE validation and atomic staging helper for guest launchers
 * (`cranos_zygote.c` and `cranos_init.c`).
 *
 * Matches `launch.sh` semantics:
 * - Paths under `<grants_dir>/` without `..` that exist and are not symlinks pass through as-is.
 * - Regular non-symlink files outside `<grants_dir>/` with a safe basename
 *   (`^[A-Za-z0-9_-][A-Za-z0-9._-]{0,95}$`, not `.`/`..`) are copied via `mkstemp` + atomic
 *   `rename` into `<tmp_dir>/open/<base>` (mode 0444, owned 1000:1000 when `drop_privs` is set)
 *   so a second open with the same basename never mutates an inode held open by a live app.
 * - Missing files, symlinks, and unsafe basenames fail closed with a stderr diagnostic.
 */
#ifndef CRANOS_OPEN_FILE_STAGE_H
#define CRANOS_OPEN_FILE_STAGE_H

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int cranos_valid_open_basename(const char *s) {
    if (!s || !s[0]) return 0;
    if (strcmp(s, ".") == 0 || strcmp(s, "..") == 0) return 0;
    size_t n = strlen(s);
    if (n > 96) return 0;
    unsigned char c0 = (unsigned char)s[0];
    if (!isalnum(c0) && c0 != '_' && c0 != '-') return 0;
    for (size_t i = 1; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '.' && c != '_' && c != '-') return 0;
    }
    return 1;
}

static inline int cranos_stage_open_file_path(
    const char *raw,
    const char *grants_dir,
    const char *tmp_dir,
    int drop_privs,
    const char *log_prefix,
    char *out_path,
    size_t out_sz
) {
    if (out_path && out_sz > 0) out_path[0] = '\0';
    if (!raw || !raw[0] || !out_path || out_sz == 0) return 0;

    char grants_prefix[320];
    snprintf(grants_prefix, sizeof(grants_prefix), "%s/", grants_dir);
    size_t gplen = strlen(grants_prefix);

    struct stat lst;
    if (strncmp(raw, grants_prefix, gplen) == 0 &&
        strstr(raw, "..") == NULL &&
        lstat(raw, &lst) == 0 && !S_ISLNK(lst.st_mode)) {
        if (strlen(raw) >= out_sz) return 0;
        snprintf(out_path, out_sz, "%s", raw);
        return 1;
    }

    if (lstat(raw, &lst) == 0 && S_ISREG(lst.st_mode)) {
        const char *slash = strrchr(raw, '/');
        const char *base = slash ? slash + 1 : raw;
        if (!cranos_valid_open_basename(base)) {
            fprintf(stderr, "%s: rejected unsafe CRANOS_OPEN_FILE basename: %s\n", log_prefix, base);
            return 0;
        }
        int sfd = open(raw, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (sfd < 0) {
            fprintf(stderr, "%s: CRANOS_OPEN_FILE missing or symlink: %s\n", log_prefix, raw);
            return 0;
        }
        struct stat fst;
        if (fstat(sfd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
            close(sfd);
            fprintf(stderr, "%s: CRANOS_OPEN_FILE missing or symlink: %s\n", log_prefix, raw);
            return 0;
        }

        char open_dir[384];
        snprintf(open_dir, sizeof(open_dir), "%s/open", tmp_dir);
        if (mkdir(open_dir, 0755) != 0 && errno != EEXIST) {
            close(sfd);
            return -1;
        }
        struct stat odst;
        if (lstat(open_dir, &odst) != 0 || !S_ISDIR(odst.st_mode)) {
            close(sfd);
            return -1;
        }
        (void)chmod(open_dir, 0755);
        if (drop_privs) {
            if (chown(open_dir, 1000, 1000) != 0) (void)errno;
        }

        char tmp_path[448];
        snprintf(tmp_path, sizeof(tmp_path), "%s/.stage.XXXXXX", open_dir);
        int dfd = mkstemp(tmp_path);
        if (dfd < 0) {
            close(sfd);
            return -1;
        }
        (void)fcntl(dfd, F_SETFD, FD_CLOEXEC);

        char buf[16384];
        int copy_err = 0;
        for (;;) {
            ssize_t rn = read(sfd, buf, sizeof(buf));
            if (rn < 0) {
                if (errno == EINTR) continue;
                copy_err = 1;
                break;
            }
            if (rn == 0) break;
            size_t off = 0;
            while (off < (size_t)rn) {
                ssize_t wn = write(dfd, buf + off, (size_t)rn - off);
                if (wn < 0) {
                    if (errno == EINTR) continue;
                    copy_err = 1;
                    break;
                }
                if (wn == 0) {
                    copy_err = 1;
                    break;
                }
                off += (size_t)wn;
            }
            if (copy_err) break;
        }
        close(sfd);
        if (copy_err || fchmod(dfd, 0444) != 0) {
            close(dfd);
            (void)unlink(tmp_path);
            return -1;
        }
        if (drop_privs) {
            if (fchown(dfd, 1000, 1000) != 0) (void)errno;
        }
        close(dfd);

        char dst[512];
        int dlen = snprintf(dst, sizeof(dst), "%s/%.96s", open_dir, base);
        if (dlen <= 0 || (size_t)dlen >= sizeof(dst) || (size_t)dlen >= out_sz ||
            rename(tmp_path, dst) != 0) {
            (void)unlink(tmp_path);
            return -1;
        }
        snprintf(out_path, out_sz, "%s", dst);
        return 1;
    }

    fprintf(stderr, "%s: CRANOS_OPEN_FILE missing or symlink: %s\n", log_prefix, raw);
    return 0;
}

#endif /* CRANOS_OPEN_FILE_STAGE_H */
