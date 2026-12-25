/* The host side of vfs_ro.c for tests: a folder with real files. Include this after vfs_ro.c. */
#pragma once

static char g_disk[] = "/tmp/cranos-folder-XXXXXX";
static int g_no_exchange, g_disk_full, g_folder_lost, g_calls;
/* The answer for the home says that no other guest changes it. */
static int g_one_writer;
/* The clock of the desktop and the last crash of the storage service, in tenths of a second. */
static uint32_t g_now = 1, g_crash;
/* This name must lead to one of the two texts after every call. */
static const char *g_name, *g_old, *g_new;

static int swap_or_move(const char *from, const char *to, uint32_t flags) {
    if ((flags & RENAME_EXCHANGE) == 0) {
        return rename(from, to);
    }
    if (g_no_exchange) {
        errno = EINVAL;
        return -1;
    }
#ifdef __linux__
    return (int)syscall(SYS_renameat2, AT_FDCWD, from, AT_FDCWD, to, flags);
#else
    return renamex_np(from, to, RENAME_SWAP);
#endif
}

static const char *on_disk(const char *path) {
    static char full[2][1200];
    static int turn;
    turn = !turn;
    snprintf(full[turn], sizeof(full[turn]), "%s%s", g_disk, path);
    return full[turn];
}

static const char *text_of(const char *path) {
    static char text[64];
    int fd = open(on_disk(path), O_RDONLY);
    ssize_t n = fd < 0 ? -1 : read(fd, text, sizeof(text) - 1u);
    if (fd >= 0) close(fd);
    text[n < 0 ? 0 : n] = '\0';
    return n < 0 ? "no file" : text;
}

static size_t list(const char *path, uint64_t skip, unsigned char *out) {
    struct dirent **found = NULL;
    size_t len = 0;
    int n = scandir(on_disk(path), &found, NULL, alphasort);
    for (int i = 0; i < n; ++i) {
        const char *name = found[i]->d_name;
        if (strcmp(name, ".") != 0 && strcmp(name, "..") != 0 && skip-- == 0) {
            skip = 0;
            char full[1500];
            struct stat st;
            snprintf(full, sizeof(full), "%s/%s", on_disk(path), name);
            assert(lstat(full, &st) == 0);
            memset(out + len, 0, 12);
            out[len] = S_ISDIR(st.st_mode);
            put_le16(out + len + 2, (uint16_t)strlen(name));
            put_le64(out + len + 4, (uint64_t)st.st_size);
            memcpy(out + len + 12, name, strlen(name));
            len += 12u + strlen(name);
        }
        free(found[i]);
    }
    free(found);
    return n < 0 ? SIZE_MAX : len;
}

static uint64_t host_call(unsigned char *page, size_t len) {
    uint16_t op = get_le16(page + 4);
    uint64_t arg0 = get_le64(page + 8);
    uint32_t arg1 = get_le32(page + 16), pay = get_le32(page + 20), aux0 = get_le32(page + 24);
    int more = op == VFS_OP_WRITE || op == VFS_OP_RENAME || op == VFS_OP_SYMLINK;
    char path[VFS_MAX_PATH + 1] = {0}, second[VFS_MAX_PATH + 1] = {0};
    unsigned char *data = page + VFS_HEADER_BYTES;
    uint32_t path_len = more ? aux0 : pay, rest = pay - path_len;
    struct stat st = {0};
    long rc = 0;
    size_t out = 0;
    assert(len >= VFS_BUF_BYTES && path_len > 0 && path_len <= VFS_MAX_PATH);
    memcpy(path, data, path_len);
    ++g_calls;
    uint32_t last = get_le32(page + 28), first = op == VFS_OP_FSYNC ? aux0 : last;
    if (last != 0 && first <= g_crash && g_crash < last + VFS_WRITTEN_AFTER) {
        put_le16(page + 6, (uint16_t)-EIO);
        return 0;
    }
    if (op == VFS_OP_RENAME) {
        assert(rest <= VFS_MAX_PATH);
        memcpy(second, data + path_len, rest);
        if (g_folder_lost && strstr(second, VFS_KEPT_DIR)) {
            g_folder_lost = 0;
            (void)rmdir(on_disk("/home/" VFS_KEPT_DIR));
        }
        rc = swap_or_move(on_disk(path), on_disk(second), arg1);
    } else if (op == VFS_OP_SYMLINK) {
        assert(rest <= VFS_MAX_PATH);
        memcpy(second, data + path_len, rest);
        rc = symlink(second, on_disk(path));
    } else if (op == VFS_OP_READLINK) {
        rc = readlink(on_disk(path), (char *)data, VFS_MAX_PATH);
        out = rc < 0 ? 0 : (size_t)rc;
    } else if (op == VFS_OP_READDIR) {
        out = list(path, arg0, data);
        rc = out == SIZE_MAX ? -1 : 0;
    } else if (op == VFS_OP_MKDIR) {
        errno = ENOSPC;
        rc = g_disk_full ? -1 : mkdir(on_disk(path), arg1);
    } else if (op == VFS_OP_RMDIR) {
        rc = rmdir(on_disk(path));
    } else if (op == VFS_OP_UNLINK) {
        rc = unlink(on_disk(path));
    } else if (op == VFS_OP_TRUNCATE) {
        rc = truncate(on_disk(path), (off_t)arg0);
    } else if (op == VFS_OP_CHMOD) {
        /* The storage service is root. This process must be able to open its own files. */
        rc = lstat(on_disk(path), &st) == 0 ? chmod(on_disk(path), arg1 | (S_ISDIR(st.st_mode) ? 0700u : 0600u)) : -1;
    } else if (op == VFS_OP_UTIMENS) {
        struct timespec times[2] = {{.tv_sec = (time_t)arg0, .tv_nsec = (long)arg1}, {0}};
        times[1] = times[0];
        rc = utimensat(AT_FDCWD, on_disk(path), times, AT_SYMLINK_NOFOLLOW);
    } else if (op == VFS_OP_STATFS) {
        out = 48;
        for (size_t i = 0; i < 5; ++i) put_le64(data + 8u * i, 1u << 20);
        put_le64(data + 40, 4096);
    } else if (op == VFS_OP_STAT) {
        rc = lstat(on_disk(path), &st);
    } else {
        int fd = open(on_disk(path), O_RDWR | (op == VFS_OP_CREATE ? O_CREAT | (int)(aux0 & O_TRUNC) : 0), 0644);
        rc = fd < 0 ? -1 : 0;
        if (fd >= 0 && op == VFS_OP_WRITE) {
            /* This file is the free space of the disk. Another process of the test can change it. */
            struct stat space;
            int limited = stat(on_disk("/space"), &space) == 0;
            size_t room = limited && (size_t)space.st_size < rest ? (size_t)space.st_size : rest;
            errno = ENOSPC;
            rc = rest > 0 && room == 0 ? -1 : pwrite(fd, data + path_len, room, (off_t)arg0);
            if (limited && rc > 0) assert(truncate(on_disk("/space"), space.st_size - (off_t)rc) == 0);
            arg0 = (uint64_t)rc;
        } else if (fd >= 0 && op == VFS_OP_READ) {
            rc = pread(fd, data, arg1, (off_t)arg0);
            out = rc < 0 ? 0 : (size_t)rc;
        } else {
            assert(op == VFS_OP_CREATE || op == VFS_OP_FSYNC);
        }
        if (fd >= 0) close(fd);
        if (op == VFS_OP_CREATE) arg0 = 0;
    }
    put_le16(page + 6, (uint16_t)(rc < 0 ? -errno : 0));
    put_le64(page + 8, op == VFS_OP_STAT ? (uint64_t)st.st_size : arg0);
    put_le32(page + 16, op == VFS_OP_READDIR ? 0 : VFS_FLAG_WRITABLE | (S_ISDIR(st.st_mode) ? VFS_FLAG_IS_DIR : 0) |
                                      (S_ISLNK(st.st_mode) ? VFS_FLAG_IS_SYMLINK : 0) |
                                      (g_one_writer && strcmp(path, "/home") == 0 ? VFS_FLAG_ONE_WRITER : 0));
    put_le32(page + 20, (uint32_t)out);
    int wrote = op == VFS_OP_WRITE && rc >= 0 && lstat(on_disk(path), &st) == 0;
    put_le32(page + 24, wrote ? (uint32_t)st.st_mtime : (uint32_t)st.st_mode);
    put_le32(page + 28, op == VFS_OP_STAT ? (uint32_t)st.st_mtime : g_now);
    if (op == VFS_OP_CREATE && rc >= 0) {
        put_le32(page + 20, 4);
        put_le32(data, g_now);
    }
    if (g_name) {
        const char *now = text_of(g_name);
        assert(strcmp(now, g_old) == 0 || strcmp(now, g_new) == 0);
    }
    return 0;
}
