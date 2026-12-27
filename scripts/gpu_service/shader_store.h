/* The driver of the card compiles the shaders of a program at its start. It can keep the result in files, and
 * the next start reads them. Each container has a folder of its own for these files, with a user of its own.
 * No other container can read or change them.
 *
 * CranOS names a container by a number in CLIENT_OPEN. The number 0 stands for a start that must leave nothing.
 * The files live in the memory of the service until its end. */
#ifndef CRANOS_SHADER_STORE_H
#define CRANOS_SHADER_STORE_H

#include <errno.h>
#include <ftw.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <unistd.h>

#include "worker_user.h"

#define SHADER_STORES 32u

struct shader_store {
    uint64_t container;
    uint64_t opened;
    /* The last try to empty the folder failed, so nobody gets it again. */
    bool broken;
};

static struct shader_store g_shader_stores[SHADER_STORES];
static const char *g_shader_folder;
static uint64_t g_shader_opens;

/* A worker of the container runs. */
static bool shader_store_in_use(const struct shader_store *store);

static bool shader_store_path(const struct shader_store *store, char *path, size_t size) {
    int n = snprintf(path, size, "%s/%u", g_shader_folder, (unsigned)(store - g_shader_stores));
    return n > 0 && (size_t)n < size;
}

static uint32_t shader_store_user(const struct shader_store *store) {
    return STORE_USER((uint32_t)(store - g_shader_stores));
}

static int shader_store_remove(const char *path, const struct stat *st, int kind, struct FTW *at) {
    (void)st;
    (void)kind;
    return at->level == 0 ? 0 : remove(path);
}

/* The files come from a worker, and a program can take its worker over. So the user of the folder removes them:
 * a link in it leads to nothing that this user could not remove before. */
static bool shader_store_empty(struct shader_store *store) {
    char path[256];
    if (!shader_store_path(store, path, sizeof(path))) return false;
    pid_t pid = fork();
    if (pid == 0) {
        if (!take_user(shader_store_user(store))) _exit(1);
        /* A process of the old container could write again. A test without root has only one user. */
        if (geteuid() == shader_store_user(store)) (void)kill(-1, SIGKILL);
        _exit(nftw(path, shader_store_remove, 16, FTW_DEPTH | FTW_PHYS) == 0 ? 0 : 1);
    }
    int status = -1;
    while (pid > 0 && waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    store->container = 0;
    store->broken = pid <= 0 || status != 0;
    return !store->broken;
}

/* The container that has waited longest for its next start. */
static struct shader_store *shader_store_oldest(const struct shader_store *not_this) {
    struct shader_store *oldest = NULL;
    for (uint32_t i = 0; i < SHADER_STORES; i++) {
        struct shader_store *store = &g_shader_stores[i];
        if (store == not_this || shader_store_in_use(store) || store->broken || !store->container) continue;
        if (!oldest || store->opened < oldest->opened) oldest = store;
    }
    return oldest;
}

static bool shader_folder_is_full(void) {
    struct statvfs now;
    return statvfs(g_shader_folder, &now) == 0
        && (now.f_bavail < now.f_blocks / 4 || (now.f_files && now.f_favail < now.f_files / 4));
}

/* The folder of a container for one worker, or NULL. The program then starts as without a store. */
static struct shader_store *shader_store_open(uint64_t container) {
    if (!g_shader_folder || !container) return NULL;
    struct shader_store *mine = NULL, *unused = NULL;
    for (uint32_t i = 0; i < SHADER_STORES; i++) {
        struct shader_store *store = &g_shader_stores[i];
        if (store->container == container) mine = store;
        else if (!store->container && !store->broken && !unused) unused = store;
    }
    if (mine && shader_store_in_use(mine)) return NULL;
    /* A store of another container goes when there is no place for a new one or little memory. */
    if (!mine && !unused) {
        unused = shader_store_oldest(NULL);
        if (!unused || !shader_store_empty(unused)) return NULL;
    }
    if (!mine) {
        char path[256];
        uint32_t user = shader_store_user(unused);
        if (!shader_store_path(unused, path, sizeof(path))) return NULL;
        if (mkdir(path, 0700) != 0 && errno != EEXIST) return NULL;
        if (geteuid() == 0 && chown(path, user, user) != 0) return NULL;
        mine = unused;
        mine->container = container;
    }
    for (struct shader_store *old; shader_folder_is_full() && (old = shader_store_oldest(mine));)
        (void)shader_store_empty(old);
    mine->opened = ++g_shader_opens;
    return mine;
}

/* Each driver looks for its folder in this variable. */
static bool shader_store_use(const struct shader_store *store) {
    char path[256];
    return shader_store_path(store, path, sizeof(path)) && setenv("XDG_CACHE_HOME", path, 1) == 0;
}

#endif
