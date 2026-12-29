// Ends the services of a session, as a logout does.
//
// A service can keep a change in memory. The settings service of XFCE writes it 5 seconds later, or when it gets
// SIGTERM. The registry of Wine lies in the memory of its server for up to 30 seconds. Nothing in /proc shows such a
// change, so every service gets the signal and a moment for its files.
#ifndef CRANOS_SESSION_SERVICES_H
#define CRANOS_SESSION_SERVICES_H

#include <ctype.h>
#include <dirent.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "files_written.h"

// A service that writes no file for this time does not answer. The session ends without it.
#ifndef SERVICES_QUIET_MS
#define SERVICES_QUIET_MS 500
#endif

struct guest_process {
    char name[32];
    char state;
    int group;
    uid_t user;
    unsigned long long start; /* In ticks since the start of this Linux. */
};

/* Reads /proc/<number>/stat. Returns 0 when this process has ended. */
static inline int read_process(const char *proc_dir, const char *number, struct guest_process *p) {
    char path[640], line[512];
    struct stat owner;
    snprintf(path, sizeof(path), "%s/%s/stat", proc_dir, number);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    ssize_t n = fstat(fd, &owner) == 0 ? read(fd, line, sizeof(line) - 1) : -1;
    close(fd);
    line[n > 0 ? n : 0] = '\0';
    char *name = strchr(line, '('), *rest = strrchr(line, ')');
    p->start = ULLONG_MAX;
    if (!name || !rest ||
        sscanf(rest + 1, " %c %*s %d %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %*s %llu", &p->state,
               &p->group, &p->start) < 2) {
        return 0;
    }
    *rest = '\0';
    snprintf(p->name, sizeof(p->name), "%s", name + 1);
    p->user = owner.st_uid;
    return 1;
}

/* True when the environment of a process has one of these entries. An entry that ends with "=" fits any value. The bus
 * adds a comma and its number to its address. */
static inline int has_entry(const char *proc_dir, const char *number, const char *const *entries) {
    char path[640], *line = NULL;
    size_t size = 0;
    int found = 0;
    snprintf(path, sizeof(path), "%s/%s/environ", proc_dir, number);
    FILE *file = fopen(path, "re");
    while (file && !found && getdelim(&line, &size, '\0', file) >= 0) {
        for (size_t i = 0; entries[i] && !found; i++) {
            size_t length = strlen(entries[i]);
            found = length > 0 && strncmp(line, entries[i], length) == 0 &&
                    (entries[i][length - 1] == '=' || line[length] == '\0' || line[length] == ',');
        }
    }
    free(line);
    if (file) fclose(file);
    return found;
}

/* Sends SIGTERM to the processes of `user` with one of these entries, and waits for their end. The process group of
 * the caller holds the display, so it stays. Returns the number of processes that did not end. */
static inline size_t end_services(const char *proc_dir, uid_t user, const char *const *entries) {
    struct { pid_t id; unsigned long long start; } left[256];
    size_t n = 0;
    DIR *proc = opendir(proc_dir);
    struct dirent *entry;
    struct guest_process p;
    while (proc && n < sizeof(left) / sizeof(left[0]) && (entry = readdir(proc))) {
        if (!isdigit((unsigned char)entry->d_name[0]) || !read_process(proc_dir, entry->d_name, &p)) continue;
        if (p.user != user || p.state == 'Z' || p.group == (int)getpgrp()) continue;
        if (!has_entry(proc_dir, entry->d_name, entries)) continue;
        left[n].id = (pid_t)strtol(entry->d_name, NULL, 10);
        left[n].start = p.start;
        if (left[n].id > 1 && kill(left[n].id, SIGTERM) == 0) n++;
    }
    if (proc) closedir(proc);
    struct write_watch watch = {0};
    for (;;) {
        for (size_t i = n; i-- > 0;) {
            char number[16];
            snprintf(number, sizeof(number), "%d", (int)left[i].id);
            if (!read_process(proc_dir, number, &p) || p.state == 'Z' || p.start != left[i].start) left[i] = left[--n];
        }
        struct timespec now, pause = {0, 2000000}; /* 2 ms */
        clock_gettime(CLOCK_MONOTONIC, &now);
        int64_t ms = (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
        if (n == 0 || ms_without_write(&watch, ms) >= SERVICES_QUIET_MS) return n;
        nanosleep(&pause, NULL);
    }
}

#endif
