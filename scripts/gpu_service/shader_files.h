/* All files of a shader folder as one piece of data, so CranOS can store them until the next power-on.
 *
 * Only processes with the user of the folder read and write the files. The data goes only to the same container.
 *
 * For each file: its size (4 bytes), the length of its name (2 bytes), the name below the folder and the bytes.
 * The names are in order, so the same files give the same data.
 *
 * CranOS adds the sets from the clean starts of the programs in the container. A file without a name and without
 * bytes stands before each of them. These sets hold nothing of a container, and no container changes them. */
#ifndef CRANOS_SHADER_FILES_H
#define CRANOS_SHADER_FILES_H

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "protocol.h"

#define SHADER_FILE_HEAD 6u
#define SHADER_FILES_MOST 4096u

/* The NVIDIA driver locks one pair of files for each process. A process reads its own pair, so it does not find the
 * shaders in the pair of another program. The driver also reads the pairs in a list of names, and it neither locks nor
 * changes them. The list has the sets of the clean starts and the pairs of this container, see shader_files_names. So
 * a program also finds the shaders of its last start in a container that runs. */
#define DRIVER_FILES "nvidia/GLCache/"
#define DRIVER_FILE_HEAD 32u
#define OWN_FILES "container"
#define CLEAN_FILES "clean"
#define CLEAN_FILES_MOST 16u
#define OWN_FILES_MOST 8u

/* Our renderer writes what a program asked for at its start, see virgl-ready-device.patch. */
#define DEVICE_FILES "virgl-device-"

/* Before the driver starts. */
static bool shader_files_names(void) {
    char list[(CLEAN_FILES_MOST + OWN_FILES_MOST) * sizeof(OWN_FILES "00;")] = "";
    for (unsigned i = 0; i < CLEAN_FILES_MOST + OWN_FILES_MOST; i++) {
        bool clean = i < CLEAN_FILES_MOST;
        size_t len = strlen(list);
        snprintf(list + len, sizeof(list) - len, "%s%s%u", i ? ";" : "", clean ? CLEAN_FILES : OWN_FILES,
                 clean ? i : i - CLEAN_FILES_MOST);
    }
    return setenv("__GL_SHADER_DISK_CACHE_APP_NAME", OWN_FILES, 1) == 0
        && setenv("__GL_SHADER_DISK_CACHE_READ_ONLY_APP_NAME", list, 1) == 0;
}

static bool shader_name_starts(const char *name, const char *start) {
    return strncmp(name, start, strlen(start)) == 0;
}

/* The last part of the name when the file belongs to a pair of the NVIDIA driver, or NULL. */
static const char *shader_driver_file(const char *name) {
    size_t len = strlen(name);
    if (!shader_name_starts(name, DRIVER_FILES) || len < 4
        || (strcmp(name + len - 4, ".bin") != 0 && strcmp(name + len - 4, ".toc") != 0)) return NULL;
    return strrchr(name, '/') + 1;
}

static bool shader_file_is_clean(const char *name) {
    const char *file = shader_driver_file(name);
    return file && shader_name_starts(file, CLEAN_FILES);
}

/* nftw has no argument for its caller. A process packs one folder and ends. */
static char *g_shader_names[SHADER_FILES_MOST];
static size_t g_shader_count;

static int shader_files_name(const char *path, const struct stat *st, int kind, struct FTW *at) {
    (void)st;
    (void)at;
    if (kind == FTW_D) return 0;
    if (kind != FTW_F || g_shader_count == SHADER_FILES_MOST) return 1;
    g_shader_names[g_shader_count] = strdup(path);
    return g_shader_names[g_shader_count++] ? 0 : 1;
}

static int shader_files_order(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static bool shader_file_copy(int to, const void *data, size_t len) {
    for (const char *from = data; len;) {
        ssize_t n = write(to, from, len);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        from += n;
        len -= (size_t)n;
    }
    return true;
}

/* Writes the files of the folder to `to`. False for an error, a link or a set that is too large. */
static bool shader_files_pack(const char *folder, int to) {
    static uint8_t bytes[65536];
    size_t root = strlen(folder) + 1, total = 0;
    if (nftw(folder, shader_files_name, 16, FTW_PHYS) != 0) return false;
    qsort(g_shader_names, g_shader_count, sizeof(char *), shader_files_order);
    for (size_t i = 0; i < g_shader_count; i++) {
        const char *name = g_shader_names[i] + root;
        size_t name_len = strlen(name);
        if (shader_file_is_clean(name)) continue;
        struct stat st;
        int fd = open(g_shader_names[i], O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || name_len > UINT16_MAX
            || (uint64_t)st.st_size > CRANOS_GPU_MAX_SHADER_FILES) return false;
        size_t size = (size_t)st.st_size;
        total += SHADER_FILE_HEAD + name_len + size;
        if (total > CRANOS_GPU_MAX_SHADER_FILES) return false;
        uint32_t size32 = (uint32_t)size;
        uint16_t name16 = (uint16_t)name_len;
        if (!shader_file_copy(to, &size32, 4) || !shader_file_copy(to, &name16, 2)
            || !shader_file_copy(to, name, name_len)) return false;
        while (size) {
            ssize_t n = read(fd, bytes, size < sizeof(bytes) ? size : sizeof(bytes));
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0 || !shader_file_copy(to, bytes, (size_t)n)) return false;
            size -= (size_t)n;
        }
        close(fd);
    }
    return true;
}

static size_t g_shader_root;

static int shader_files_drop(const char *path, const struct stat *st, int kind, struct FTW *at) {
    (void)st;
    (void)at;
    return kind == FTW_F && shader_file_is_clean(path + g_shader_root) ? unlink(path) : 0;
}

/* The programs of a container can change, so each start gets the sets again. */
static bool shader_files_drop_clean(const char *folder) {
    g_shader_root = strlen(folder) + 1;
    return nftw(folder, shader_files_drop, 16, FTW_PHYS) == 0;
}

static bool shader_folder_is_empty(const char *folder) {
    DIR *open_folder = opendir(folder);
    if (!open_folder) return false;
    bool empty = true;
    for (struct dirent *one; empty && (one = readdir(open_folder));)
        empty = strcmp(one->d_name, ".") == 0 || strcmp(one->d_name, "..") == 0;
    closedir(open_folder);
    return empty;
}

/* A name stays below the folder. */
static bool shader_file_name_is_good(const char *name) {
    if (!*name || *name == '/') return false;
    for (const char *part = name; part; part = strchr(part, '/')) {
        if (*part == '/') part++;
        size_t len = strcspn(part, "/");
        if (len == 0 || (len == 1 && part[0] == '.') || (len == 2 && part[0] == '.' && part[1] == '.')) return false;
    }
    return true;
}

/* The pairs of the driver in the sets of clean starts, in the order of their arrival. */
struct clean_pairs {
    unsigned count;
    char last[512];
};

/* Gives a file of the driver its name in the list. False for a pair without a shader and for a full list. */
static bool shader_file_clean_name(struct clean_pairs *pairs, char *name, size_t size, uint32_t bytes) {
    size_t stem = strlen(name) - 4;
    char end[5];
    memcpy(end, name + stem, sizeof(end));
    name[stem] = '\0';
    /* The names in a set are in order, so the .bin of a pair comes first. */
    if (strcmp(end, ".bin") == 0) {
        pairs->last[0] = '\0';
        if (bytes <= DRIVER_FILE_HEAD || pairs->count == CLEAN_FILES_MOST) return false;
        snprintf(pairs->last, sizeof(pairs->last), "%s", name);
        pairs->count++;
    } else if (strcmp(pairs->last, name) != 0) {
        return false;
    }
    char *file = strrchr(name, '/') + 1;
    size_t room = size - (size_t)(file - name);
    int n = snprintf(file, room, "%s%u%s", CLEAN_FILES, pairs->count - 1, end);
    return n > 0 && (size_t)n < room;
}

/* Writes the files into the folder. `has_own`: the folder has newer files of the container. The driver compiles again
 * what a missing file had. */
static void shader_files_write(const char *folder, const uint8_t *data, size_t len, bool has_own) {
    unsigned clean_sets = 0;
    struct clean_pairs pairs = {0};
    bool got_own = has_own;
    while (len >= SHADER_FILE_HEAD) {
        uint32_t size;
        uint16_t name_len;
        memcpy(&size, data, 4);
        memcpy(&name_len, data + 4, 2);
        data += SHADER_FILE_HEAD;
        len -= SHADER_FILE_HEAD;
        char name[512], path[768];
        if ((size_t)name_len + size > len) return;
        const uint8_t *bytes = data + name_len;
        data += (size_t)name_len + size;
        len -= (size_t)name_len + size;
        if (!name_len && !size) {
            clean_sets++;
            continue;
        }
        if (!clean_sets) {
            if (has_own) continue;
            got_own = true;
        }
        if (name_len >= sizeof(name)) continue;
        memcpy(name, bytes - name_len, name_len);
        name[name_len] = '\0';
        if (strlen(name) != name_len || !shader_file_name_is_good(name)) continue;
        const char *file = shader_driver_file(name);
        if (file && !clean_sets) {
            /* An older version of the service left names that the driver does not read any more. */
            if (!shader_name_starts(file, OWN_FILES)) continue;
        } else if (file) {
            if (!shader_file_clean_name(&pairs, name, sizeof(name), size)) continue;
        } else if (clean_sets && (got_own || clean_sets > 1) && shader_name_starts(name, DEVICE_FILES)) {
            /* The first program starts next. Its device is the only one that the renderer prepares. */
            continue;
        }
        int n = snprintf(path, sizeof(path), "%s/%s", folder, name);
        if (n < 0 || (size_t)n >= sizeof(path)) continue;
        for (char *slash = path + strlen(folder) + 1; (slash = strchr(slash, '/')); *slash++ = '/') {
            *slash = '\0';
            (void)mkdir(path, 0700);
        }
        int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) continue;
        bool whole = shader_file_copy(fd, bytes, size);
        close(fd);
        if (!whole) (void)unlink(path);
    }
}

#endif
