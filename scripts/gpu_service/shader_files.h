/* All files of a shader folder as one piece of data, so CranOS can store them until the next power-on.
 *
 * Only processes with the user of the folder read and write the files. The data goes only to the same container.
 *
 * For each file: its size (4 bytes), the length of its name (2 bytes), the name below the folder and the bytes.
 * The names are in order, so the same files give the same data. */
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

/* Writes the files into an empty folder. The driver compiles again what a missing file had. */
static void shader_files_write(const char *folder, const uint8_t *data, size_t len) {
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
        if (name_len >= sizeof(name)) continue;
        memcpy(name, bytes - name_len, name_len);
        name[name_len] = '\0';
        if (strlen(name) != name_len || !shader_file_name_is_good(name)) continue;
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
