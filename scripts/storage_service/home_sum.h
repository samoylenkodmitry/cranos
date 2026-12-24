/*
 * The sum over a home folder.
 *
 * Another system on this computer can mount the volume of a home, and then no service watched it. Two
 * equal sums prove that no file in the home changed since the close of the program. The sum holds the
 * path, the kind, the owner, the size, the inode number and the change time of each entry. A program
 * cannot set the change time of the file system. A link also counts with its target.
 *
 * A folder counts without its size and its change time. Each entry in it counts by itself, so a temporary
 * file that came and went is no change.
 *
 * The work goes in small steps, because the service answers all other requests between them.
 */
#ifndef CRANOS_HOME_SUM_H
#define CRANOS_HOME_SUM_H

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "file_table.h"

struct sum_entry {
    uint64_t number;
    /* Below the home, for example `mail/inbox`. */
    char *path;
};

struct home_sum {
    /* The home, or -1 without work. */
    int home;
    uint64_t sum;
    uint32_t entries;
    /* Folders that wait. The last one is the next one. */
    char **folders;
    size_t folder_count, folder_room;
    /* The entries of one folder in the order of their numbers, because this is their order on the disk. */
    struct sum_entry *list;
    size_t list_count, list_room, list_at;
    /* Only for NTFS. `ahead`: the records of the next folder are in the cache. */
    struct file_table table;
    int ahead;
};

static inline uint64_t sum_bytes(uint64_t hash, const void *data, size_t len) {
    for (const uint8_t *at = data, *end = at + len; at < end; at++) hash = (hash ^ *at) * 0x100000001B3ULL;
    return hash;
}

/* The parts are added, so the order of the entries does not matter. */
static inline uint64_t sum_of_entry(const char *path, const struct stat *st, const char *target, size_t target_len) {
    int folder = S_ISDIR(st->st_mode);
    const uint64_t facts[] = {
        st->st_mode, st->st_uid, st->st_gid, st->st_ino, folder ? 0 : (uint64_t)st->st_size,
        folder ? 0 : (uint64_t)st->st_ctim.tv_sec, folder ? 0 : (uint64_t)st->st_ctim.tv_nsec,
    };
    uint64_t hash = sum_bytes(0xCBF29CE484222325ULL, path, strlen(path) + 1);
    hash = sum_bytes(hash, facts, sizeof(facts));
    hash = sum_bytes(hash, target, target_len);
    hash = (hash ^ hash >> 33) * 0xFF51AFD7ED558CCDULL;
    hash = (hash ^ hash >> 33) * 0xC4CEB9FE1A85EC53ULL;
    return hash ^ hash >> 33;
}

static inline void sum_end(struct home_sum *work) {
    if (work->home >= 0) close(work->home);
    for (size_t i = 0; i < work->folder_count; i++) free(work->folders[i]);
    for (size_t i = work->list_at; i < work->list_count; i++) free(work->list[i].path);
    free(work->folders);
    free(work->list);
    table_close(&work->table);
    *work = (struct home_sum){.home = -1, .table.disk = -1};
}

/* Makes room for one more element. */
static inline int sum_room(void **list, size_t count, size_t *room, size_t size) {
    if (count < *room) return 0;
    size_t more = *room ? *room * 2 : 64;
    void *grown = realloc(*list, more * size);
    if (!grown) return -ENOMEM;
    *list = grown;
    *room = more;
    return 0;
}

static inline int sum_add_folder(struct home_sum *work, const char *path) {
    int error = sum_room((void **)&work->folders, work->folder_count, &work->folder_room, sizeof(char *));
    char *copy = error ? NULL : strdup(path);
    if (!copy) return -ENOMEM;
    work->folders[work->folder_count++] = copy;
    return 0;
}

/* `table` can have the disk -1. The sum closes it at its end. Returns 0 or a negative errno. */
static inline int sum_begin(struct home_sum *work, const char *home, struct file_table table) {
    struct stat st;
    *work = (struct home_sum){.home = open(home, O_RDONLY | O_DIRECTORY | O_CLOEXEC), .table = table};
    int error = work->home >= 0 && fstat(work->home, &st) == 0 ? sum_add_folder(work, "") : -errno;
    if (error) sum_end(work);
    else work->sum = sum_of_entry("", &st, "", 0);
    return error;
}

static inline int sum_by_number(const void *a, const void *b) {
    uint64_t x = ((const struct sum_entry *)a)->number, y = ((const struct sum_entry *)b)->number;
    return (x > y) - (x < y);
}

static inline int sum_open_folder(const struct home_sum *work, const char *folder) {
    return openat(work->home, *folder ? folder : ".", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
}

/* Reads the names in one folder. */
static inline int sum_read_folder(struct home_sum *work) {
    char *folder = work->folders[--work->folder_count];
    int fd = sum_open_folder(work, folder);
    int error = fd < 0 ? -errno : 0;
    DIR *dir = error ? NULL : fdopendir(fd);
    if (!dir && !error) {
        error = -errno;
        close(fd);
    }
    work->list_count = work->list_at = 0;
    while (!error) {
        errno = 0;
        struct dirent *entry = readdir(dir);
        if (!entry) {
            error = -errno;
            break;
        }
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;
        char path[PATH_MAX];
        int len = snprintf(path, sizeof(path), "%s%s%s", folder, *folder ? "/" : "", entry->d_name);
        if (len >= (int)sizeof(path)) error = -ENAMETOOLONG;
        if (!error)
            error = sum_room((void **)&work->list, work->list_count, &work->list_room, sizeof(work->list[0]));
        char *copy = error ? NULL : strdup(path);
        if (!error && !copy) error = -ENOMEM;
        if (!error) work->list[work->list_count++] = (struct sum_entry){entry->d_ino, copy};
    }
    if (dir) closedir(dir);
    free(folder);
    if (work->list_count) qsort(work->list, work->list_count, sizeof(work->list[0]), sum_by_number);
    return error;
}

static inline int sum_add_entry(struct home_sum *work, const char *path) {
    struct stat st;
    char target[PATH_MAX];
    ssize_t len = 0;
    if (fstatat(work->home, path, &st, AT_SYMLINK_NOFOLLOW | AT_NO_AUTOMOUNT) != 0) return -errno;
    if (S_ISLNK(st.st_mode) && (len = readlinkat(work->home, path, target, sizeof(target))) < 0) return -errno;
    work->sum += sum_of_entry(path, &st, target, (size_t)len);
    work->entries++;
    return S_ISDIR(st.st_mode) ? sum_add_folder(work, path) : 0;
}

/* Looks at up to `limit` entries. Returns 1 at the end, 0 with more work and a negative errno when an entry
 * cannot be read. The caller ends the work with `sum_end`. */
static inline int sum_step(struct home_sum *work, int limit) {
    for (int i = 0; i < limit; i++) {
        if (work->list_at == work->list_count) {
            if (work->folder_count == 0) return 1;
            if (read_records(&work->table)) return 0;
            work->ahead = work->table.disk >= 0 && !work->ahead;
            if (!work->ahead) return sum_read_folder(work);
            int fd = sum_open_folder(work, work->folders[work->folder_count - 1]);
            if (fd < 0) return -errno;
            find_records(&work->table, fd);
            close(fd);
            return 0;
        }
        char *path = work->list[work->list_at++].path;
        int error = sum_add_entry(work, path);
        free(path);
        if (error) return error;
    }
    return 0;
}

#endif
