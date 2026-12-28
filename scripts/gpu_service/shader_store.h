/* The driver of the card compiles the shaders of a program at its start. It can keep the result in files, and
 * the next start reads them. Each container has a folder of its own for these files, with a user of its own.
 * No other container can read or change them.
 *
 * CranOS names a container by a number in CLIENT_OPEN. The number 0 stands for a start that must leave nothing. CranOS
 * can give it files too, and its folder gets empty after its end.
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

#include "shader_files.h"
#include "worker_user.h"

#define SHADER_STORES 32u

struct shader_store {
    uint64_t container;
    uint64_t opened;
    /* The last try to empty the folder failed, so nobody gets it again. */
    bool broken;
    /* A program without a container had the folder. Nobody gets its files. */
    bool left;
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

/* In a child of the service, while no worker of the container runs. A process that it left could still write. A test
 * without root has only one user. */
static bool shader_store_take_user(const struct shader_store *store) {
    if (!take_user(shader_store_user(store))) return false;
    if (geteuid() == shader_store_user(store)) (void)kill(-1, SIGKILL);
    return true;
}

static bool shader_store_wait(pid_t pid) {
    int status = -1;
    while (pid > 0 && waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    return pid > 0 && status == 0;
}

/* The files come from a worker, and a program can take its worker over. So the user of the folder removes them:
 * a link in it leads to nothing that this user could not remove before. */
static bool shader_store_empty(struct shader_store *store) {
    char path[256];
    if (!shader_store_path(store, path, sizeof(path))) return false;
    pid_t pid = fork();
    if (pid == 0) {
        if (!shader_store_take_user(store)) _exit(1);
        _exit(nftw(path, shader_store_remove, 16, FTW_DEPTH | FTW_PHYS) == 0 ? 0 : 1);
    }
    store->container = 0;
    store->left = false;
    store->broken = !shader_store_wait(pid);
    return !store->broken;
}

static struct shader_store *shader_store_find(uint64_t container) {
    for (uint32_t i = 0; container && i < SHADER_STORES; i++) {
        if (g_shader_stores[i].container == container) return &g_shader_stores[i];
    }
    return NULL;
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

/* An empty folder without a container, or NULL. */
static struct shader_store *shader_store_new(void) {
    struct shader_store *unused = NULL;
    if (!g_shader_folder) return NULL;
    for (uint32_t i = 0; i < SHADER_STORES; i++) {
        struct shader_store *store = &g_shader_stores[i];
        if (store->container || store->broken || shader_store_in_use(store)) continue;
        if (store->left && !shader_store_empty(store)) continue;
        if (!unused) unused = store;
    }
    /* A store of another container goes when there is no place for a new one. */
    if (!unused) {
        unused = shader_store_oldest(NULL);
        if (!unused || !shader_store_empty(unused)) return NULL;
    }
    char path[256];
    uint32_t user = shader_store_user(unused);
    if (!shader_store_path(unused, path, sizeof(path))) return NULL;
    if (mkdir(path, 0700) != 0 && errno != EEXIST) return NULL;
    if (geteuid() == 0 && chown(path, user, user) != 0) return NULL;
    return unused;
}

/* The container starts with this folder. Folders of other containers go when there is little memory. */
static void shader_store_name(struct shader_store *store, uint64_t container) {
    store->container = container;
    store->opened = ++g_shader_opens;
    for (struct shader_store *old; shader_folder_is_full() && (old = shader_store_oldest(store));)
        (void)shader_store_empty(old);
}

/* The folder of a container for one worker, or NULL. The program then starts as without a store. */
static struct shader_store *shader_store_open(uint64_t container) {
    if (!g_shader_folder || !container) return NULL;
    struct shader_store *mine = shader_store_find(container);
    if (mine && shader_store_in_use(mine)) return NULL;
    if (!mine) mine = shader_store_new();
    if (mine) shader_store_name(mine, container);
    return mine;
}

/* Each driver looks for its folder in the first variable. The renderer copies the second one to it after the first
 * instance of a process, see virgl-ready-instance.patch. The driver reads the files at the next instance after it
 * learned the folder. So a worker without a program must not tell it the folder. */
static bool shader_store_use(const struct shader_store *store, bool has_program) {
    char path[256];
    return shader_store_path(store, path, sizeof(path)) && shader_files_names()
        && setenv(has_program ? "XDG_CACHE_HOME" : "VIRGL_RENDER_CACHE_HOME", path, 1) == 0;
}

#endif
