/* Collects the changes of files in the home and in each mounted folder, and sends them together.
 *
 * Each request alone costs a program a wait of 0.05 to 0.3 ms. A program with many small files or many short
 * writes waits most of its time. Here the program goes on at once, and the changes leave after
 *   - 20 ms without work, or 0.2 s after the first of them, or about 1 MiB,
 *   - each save to the drive (fsync),
 *   - each request that depends on them.
 * So the end of this process by force can lose changes of the last 0.2 s that no save followed.
 *
 * The desktop gives this right for one second at a time, and only to the one guest that can write in the
 * folder. With this right the bridge also knows the names in a folder that the program uses a lot, so it
 * answers a question for a missing name itself. The desktop counts the changes that others make in the
 * folder. After such a change the bridge forgets the names and sends each change alone for 10 s.
 *
 * `gathered.rs` has the format of the list. */
#ifndef CRANOS_VFS_GATHER_H
#define CRANOS_VFS_GATHER_H

#define GATHER_OP 23u
#define GATHER_MOST 1024u
/* The paths of the service are longer than the paths here. */
#define GATHER_BYTES (VFS_BULK_BUF_BYTES - 65536u)
#define GATHER_AGE_MS 200
#define GATHER_IDLE_MS 20
/* The right ends 0.1 s later. */
#define GATHER_RIGHT_MS 900
#define GATHER_PAUSE_MS 10000
/* A longer write saves no time in a list. */
#define GATHER_WRITE_MOST (VFS_BULK_BUF_BYTES / 4u)
/* A file system can refuse a write far away. The program must hear of that at once. */
#define GATHER_OFFSET_MOST (1ULL << 40)
/* Near the end of the space the program must hear of a full disk at once. */
#define GATHER_FREE_BYTES (64ULL << 20)
#define GATHER_TOPS 8u
#define GATHER_FOLDERS 64u
#define GATHER_NAMES 4096u
#define GATHER_PATHS 4096u /* A power of two, and more than two paths for each request */
/* The storage service makes files with this mask. */
#define GATHER_UMASK 022u

/* The home or a mounted folder. */
struct gather_top {
    char path[VFS_MAX_PATH + 1];
    int never;
    int64_t until, again;
    /* The two clocks go apart when a copy of the memory goes on later. The right ended before that. */
    int64_t apart;
    int asked;
    uint32_t others;
};

/* The names in a folder. A name is a number of 64 bits, 0 is a free place and 1 a removed name. */
struct gather_folder {
    uint64_t key;
    char path[VFS_MAX_PATH + 1];
    uint64_t *names;
    uint32_t size, filled;
    int complete, asked;
    uint64_t used;
};

static struct {
    VfsState *st;
    struct gather_top tops[GATHER_TOPS];
    /* The collected requests. All of them lie in the folder `top`. */
    struct gather_top *top;
    size_t bytes, last;
    uint32_t count;
    int64_t oldest;
    struct {
        uint64_t ino;
        uint16_t op;
    } items[GATHER_MOST];
    /* Their paths and the folders of new and removed names. */
    uint64_t paths[GATHER_PATHS];
    struct gather_folder folders[GATHER_FOLDERS];
    uint64_t uses;
} g_gather;
static alignas(4096) unsigned char g_gather_page[VFS_BULK_BUF_BYTES];

/* A test has its own clocks. */
#ifndef CRANOS_GATHER_CLOCK
#define CRANOS_GATHER_CLOCK clock_gettime
#endif

static int64_t gather_clock(clockid_t clock) {
    struct timespec now;
    CRANOS_GATHER_CLOCK(clock, &now);
    return (int64_t)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static int64_t gather_now(void) {
    return gather_clock(CLOCK_MONOTONIC);
}

/* The time of day less the time since the start of the guest. */
static int64_t gather_apart(void) {
    return gather_clock(CLOCK_REALTIME) - gather_now();
}

static uint64_t gather_key(const char *text, size_t len) {
    uint64_t hash = 1469598103934665603ULL;
    for (size_t i = 0; i < len; ++i) {
        hash = (hash ^ (unsigned char)text[i]) * 1099511628211ULL;
    }
    hash ^= hash >> 32;
    return hash < 2 ? hash + 2 : hash;
}

/* The length of the folder in a path. */
static size_t gather_folder_len(const char *path) {
    const char *slash = strrchr(path, '/');
    return slash ? (size_t)(slash - path) : 0;
}

static void gather_forget_folder(struct gather_folder *folder) {
    free(folder->names);
    memset(folder, 0, sizeof(*folder));
}

static void gather_forget(void) {
    for (size_t i = 0; i < GATHER_FOLDERS; ++i) {
        gather_forget_folder(&g_gather.folders[i]);
    }
}

static struct gather_folder *gather_find_folder(const char *path, size_t len) {
    uint64_t key = gather_key(path, len);
    for (size_t i = 0; i < GATHER_FOLDERS; ++i) {
        struct gather_folder *folder = &g_gather.folders[i];
        if (folder->key == key && strncmp(folder->path, path, len) == 0 && folder->path[len] == '\0') {
            folder->used = ++g_gather.uses;
            return folder;
        }
    }
    return NULL;
}

static struct gather_folder *gather_take_folder(const char *path, size_t len) {
    struct gather_folder *folder = gather_find_folder(path, len);
    if (folder) {
        return folder;
    }
    folder = &g_gather.folders[0];
    for (size_t i = 1; i < GATHER_FOLDERS; ++i) {
        if (g_gather.folders[i].used < folder->used) {
            folder = &g_gather.folders[i];
        }
    }
    gather_forget_folder(folder);
    folder->key = gather_key(path, len);
    memcpy(folder->path, path, len);
    folder->path[len] = '\0';
    folder->used = ++g_gather.uses;
    return folder;
}

static uint64_t *gather_name_at(const struct gather_folder *folder, uint64_t name) {
    for (uint32_t i = (uint32_t)name; folder->size > 0; ++i) {
        uint64_t *at = &folder->names[i & (folder->size - 1u)];
        if (*at == name || *at == 0) {
            return at;
        }
    }
    return NULL;
}

static int gather_has_name(const struct gather_folder *folder, uint64_t name) {
    const uint64_t *at = gather_name_at(folder, name);
    return at && *at == name;
}

static int gather_add_name(struct gather_folder *folder, uint64_t name) {
    if (gather_has_name(folder, name)) {
        return 0;
    }
    if ((folder->filled + 1u) * 2u > folder->size) {
        struct gather_folder wide = *folder;
        wide.size = folder->size == 0 ? 64u : folder->size * 2u;
        wide.filled = 0;
        wide.names = wide.size > GATHER_NAMES * 4u ? NULL : calloc(wide.size, sizeof(uint64_t));
        if (!wide.names) {
            return -ENOMEM;
        }
        for (uint32_t i = 0; i < folder->size; ++i) {
            if (folder->names[i] > 1) {
                *gather_name_at(&wide, folder->names[i]) = folder->names[i];
                ++wide.filled;
            }
        }
        free(folder->names);
        *folder = wide;
    }
    *gather_name_at(folder, name) = name;
    ++folder->filled;
    return 0;
}

/* The program made or removed this name. */
static void gather_name(const char *path, int exists) {
    size_t len = gather_folder_len(path);
    struct gather_folder *folder = gather_find_folder(path, len);
    if (!folder || !folder->complete) {
        return;
    }
    uint64_t name = gather_key(path + len + 1u, strlen(path) - len - 1u);
    if (exists) {
        folder->complete = gather_add_name(folder, name) == 0;
    } else if (gather_has_name(folder, name)) {
        *gather_name_at(folder, name) = 1;
    }
}

/* The names in this folder and in the folders below it are not known any more. */
static void gather_forget_below(const char *path) {
    size_t len = strlen(path);
    for (size_t i = 0; i < GATHER_FOLDERS; ++i) {
        const char *known = g_gather.folders[i].path;
        if (strncmp(known, path, len) == 0 && (known[len] == '\0' || known[len] == '/')) {
            gather_forget_folder(&g_gather.folders[i]);
        }
    }
}

/* The names after this change. The service did it, or it is in the list. */
static void gather_done(uint16_t op, const char *path, const unsigned char *more, size_t more_len, uint32_t flags) {
    if (!g_gather.st) {
        return;
    }
    if (op == VFS_OP_CREATE || op == VFS_OP_SYMLINK) {
        gather_name(path, 1);
    } else if (op == VFS_OP_MKDIR) {
        gather_name(path, 1);
        gather_forget_below(path);
        gather_take_folder(path, strlen(path))->complete = 1;
    } else if (op == VFS_OP_UNLINK || op == VFS_OP_RMDIR) {
        gather_name(path, 0);
        gather_forget_below(path);
    } else if (op == VFS_OP_RENAME) {
        char new_path[VFS_MAX_PATH + 1];
        memcpy(new_path, more, more_len);
        new_path[more_len] = '\0';
        gather_forget_below(path);
        gather_forget_below(new_path);
        if ((flags & RENAME_EXCHANGE) == 0) {
            gather_name(path, 0);
            gather_name(new_path, 1);
        }
    }
}

static uint64_t *gather_path_at(uint64_t key) {
    uint32_t i = (uint32_t)key;
    while (g_gather.paths[i & (GATHER_PATHS - 1u)] != 0 && g_gather.paths[i & (GATHER_PATHS - 1u)] != key) {
        ++i;
    }
    return &g_gather.paths[i & (GATHER_PATHS - 1u)];
}

/* Tells the node of a request how the request ended. */
static void gather_end(uint32_t i, int status, uint32_t changed) {
    uint16_t op = g_gather.items[i].op;
    VfsInode *node = op == VFS_OP_UNLINK ? NULL : inode_find_by_id(g_gather.st, g_gather.items[i].ino);
    if (!node) {
        return;
    }
    if (status < 0) {
        node->late = status;
        node->lost |= op == VFS_OP_CREATE;
    } else if (op != VFS_OP_MKDIR) {
        g_rpc_changed = changed;
        node_changed(node);
    }
}

static int gather_call(unsigned char *page, size_t bytes) {
    size_t len = (bytes + 4095u) & ~(size_t)4095u;
    for (int attempt = 0; attempt < 4; ++attempt) {
        if (CRANOS_VFS_RO_CALL(page, len) != UINT64_MAX) {
            return get_le32(page) == VFS2_MAGIC ? (int16_t)get_le16(page + 6) : -EIO;
        }
        /* The memory of the page was not there. */
        for (size_t at = 0; at < len; at += 4096u) {
            *(volatile unsigned char *)(page + at) = page[at];
        }
        sched_yield();
    }
    return -EIO;
}

/* Sends the list in `g_gather_page` and reads the right from its answer. */
static int gather_ask(struct gather_top *top, size_t bytes, uint32_t count) {
    unsigned char *page = g_gather_page;
    int64_t now = gather_now();
    memset(page, 0, VFS_HEADER_BYTES);
    put_le32(page, VFS2_MAGIC);
    put_le16(page + 4, GATHER_OP);
    put_le32(page + 16, count);
    put_le32(page + 20, (uint32_t)(bytes - VFS_HEADER_BYTES));
    put_le32(page + 24, (uint32_t)strlen(top->path));
    int status = gather_call(page, bytes);
    if (status < 0) {
        top->until = 0;
        top->again = now + GATHER_PAUSE_MS;
        /* Another guest can write there now, or the service ended. */
        top->never = status != -EBUSY && status != -EIO;
        gather_forget();
        return status;
    }
    uint32_t others = get_le32(page + 16);
    if (!top->asked || others != top->others) {
        gather_forget();
        top->again = top->asked ? now + GATHER_PAUSE_MS : 0;
    }
    top->asked = 1;
    top->others = others;
    top->until = now + GATHER_RIGHT_MS;
    top->apart = gather_apart();
    if (get_le64(page + 8) < GATHER_FREE_BYTES) {
        top->again = now + GATHER_PAUSE_MS;
    }
    return 0;
}

/* The desktop took no list, so each request goes alone. */
static void gather_send_each(uint32_t count) {
    size_t at = VFS_HEADER_BYTES + strlen(g_gather.top->path);
    for (uint32_t i = 0; i < count; ++i) {
        const unsigned char *part = g_gather_page + at;
        size_t bytes = VFS_HEADER_BYTES + get_le32(part + 20);
        const VfsInode *node = inode_find_by_id(g_gather.st, g_gather.items[i].ino);
        int status = node && node->lost ? node->late : 0;
        if (status == 0) {
            size_t len = (bytes + 4095u) & ~(size_t)4095u;
            if (len > g_rpc_faulted_len) {
                prefault_rpc_buf(len);
            }
            memcpy(g_rpc_page, part, bytes);
            status = gather_call(g_rpc_page, bytes);
        }
        int made = g_gather.items[i].op == VFS_OP_CREATE;
        gather_end(i, status, get_le32(g_rpc_page + (made ? VFS_HEADER_BYTES : 28u)));
        at += bytes;
    }
}

static void gather_send(void) {
    uint32_t count = g_gather.count;
    if (count == 0) {
        return;
    }
    g_gather.count = 0;
    int status = gather_ask(g_gather.top, g_gather.bytes, count);
    if (status == 0 && get_le32(g_gather_page + 20) == 2u * count) {
        uint32_t changed = get_le32(g_gather_page + 28);
        for (uint32_t i = 0; i < count; ++i) {
            gather_end(i, (int16_t)get_le16(g_gather_page + VFS_HEADER_BYTES + 2u * i), changed);
        }
    } else if (status == 0 || status == -EIO) {
        /* The service had the list, and nobody knows what it did. */
        for (uint32_t i = 0; i < count; ++i) {
            gather_end(i, -EIO, 0);
        }
    } else {
        gather_send_each(count);
    }
    memset(g_gather.paths, 0, sizeof(g_gather.paths));
}

/* Sends the collected changes that this request depends on. */
static void gather_settle(uint16_t op, const char *path) {
    if (g_gather.count == 0) {
        return;
    }
    int reads_one = op == VFS_OP_STAT || op == VFS_OP_READ || op == VFS_OP_READLINK;
    if (!reads_one || *gather_path_at(gather_key(path, strlen(path))) != 0) {
        gather_send();
    }
}

/* Returns the home or the mounted folder of this path when the bridge may collect changes there now. */
static struct gather_top *gather_right(const char *path) {
    size_t len = top_folder_len(path);
    struct gather_top *top = NULL;
    if (!g_gather.st || len == 0 || path[len] != '/') {
        return NULL;
    }
    for (size_t i = 0; i < GATHER_TOPS && !top; ++i) {
        struct gather_top *one = &g_gather.tops[i];
        if (one->path[0] == '\0') {
            memcpy(one->path, path, len);
            top = one;
        } else if (strncmp(one->path, path, len) == 0 && one->path[len] == '\0') {
            top = one;
        }
    }
    if (!top || top->never) {
        return NULL;
    }
    int64_t now = gather_now(), apart = gather_apart() - top->apart;
    if (apart > GATHER_IDLE_MS || apart < -GATHER_IDLE_MS) {
        top->until = 0;
    }
    if (now >= top->again && now >= top->until) {
        gather_send();
        if (now >= top->until) {
            memcpy(g_gather_page + VFS_HEADER_BYTES, top->path, len);
            (void)gather_ask(top, VFS_HEADER_BYTES + len, 0);
        }
    }
    return now < top->again || now >= top->until ? NULL : top;
}

/* Reads the names of a folder that the program uses. */
static void gather_list(struct gather_folder *folder) {
    static unsigned char page[VFS_READDIR_BUF_BYTES];
    uint64_t cursor = 0;
    for (;;) {
        uint32_t next = 0;
        size_t len = 0;
        if (vfs_rpc(VFS_OP_READDIR, cursor, 0, folder->path, NULL, &next, page, sizeof(page), &len) < 0) {
            return;
        }
        for (size_t at = 0; at + 12u <= len;) {
            size_t name_len = get_le16(page + at + 2);
            if (at + 12u + name_len > len ||
                gather_add_name(folder, gather_key((const char *)page + at + 12u, name_len)) != 0) {
                return;
            }
            at += 12u + name_len;
        }
        if (folder->filled > GATHER_NAMES) {
            return;
        }
        if (next == 0 || len == 0) {
            folder->complete = 1;
            return;
        }
        cursor = next;
    }
}

static int gather_is_utf8(const unsigned char *text) {
    while (*text) {
        unsigned more = *text < 0x80u ? 0 : *text < 0xc2u ? 9 : *text < 0xe0u ? 1 : *text < 0xf0u ? 2 : *text < 0xf5u ? 3 : 9;
        if (more == 9 || (*text == 0xe0u && text[1] < 0xa0u) || (*text == 0xedu && text[1] > 0x9fu) ||
            (*text == 0xf0u && text[1] < 0x90u) || (*text == 0xf4u && text[1] > 0x8fu)) {
            return 0;
        }
        for (++text; more > 0; --more, ++text) {
            if ((*text & 0xc0u) != 0x80u) {
                return 0;
            }
        }
    }
    return 1;
}

/* The desktop or the file system refuses some names. The program must hear of that at once, so a change of
 * such a name goes alone. These rules can stop more names than the desktop does, see `resolve_scoped_access`
 * and `is_restricted_secret_path`. */
static int gather_takes_name(const char *path) {
    size_t len = gather_folder_len(path);
    const char *name = path + len + 1u;
    return strlen(name) <= 255u && !strchr(name, '\\') && !strcasestr(name, "wifi.") &&
           (len < 7u || strncasecmp(path + len - 7u, "/cranos", 7) != 0) && gather_is_utf8((const unsigned char *)name);
}

/* Returns the home or the mounted folder of this path when the bridge may collect changes there and knows
 * that this name exists or that it is free. The second question for a folder reads its names. */
static struct gather_top *gather_if(const char *path, int exists) {
    struct gather_top *top = gather_takes_name(path) ? gather_right(path) : NULL;
    size_t len = gather_folder_len(path);
    if (!top) {
        return NULL;
    }
    struct gather_folder *folder = gather_take_folder(path, len);
    if (!folder->complete && folder->asked++ == 1) {
        gather_send();
        if (gather_now() < top->again) {
            return NULL;
        }
        gather_list(folder);
    }
    uint64_t name = gather_key(path + len + 1u, strlen(path) - len - 1u);
    return folder->complete && gather_has_name(folder, name) == exists ? top : NULL;
}

/* The guest can keep the answer for a missing name so long. After that the bridge asks the desktop. */
static uint32_t gather_left_ns(const struct gather_top *top) {
    int64_t left = top->until - gather_now();
    return left <= 0 ? 0 : (uint32_t)left * 1000000u;
}

static void gather_mark(const char *path, size_t len) {
    uint64_t key = gather_key(path, len);
    *gather_path_at(key) = key;
}

static void gather_put(struct gather_top *top, uint16_t op, uint64_t arg0, uint32_t arg1, uint32_t aux0,
                       const VfsInode *node, const char *path, const unsigned char *data, size_t data_len) {
    size_t path_len = strlen(path), need = VFS_HEADER_BYTES + path_len + data_len;
    uint64_t ino = node ? node->ino : 0;
    if (g_gather.count > 0 && (g_gather.top != top || g_gather.count == GATHER_MOST ||
                               g_gather.bytes + need > GATHER_BYTES)) {
        gather_send();
    }
    if (g_gather.count == 0) {
        size_t top_len = strlen(top->path);
        g_gather.top = top;
        g_gather.oldest = gather_now();
        memcpy(g_gather_page + VFS_HEADER_BYTES, top->path, top_len);
        g_gather.bytes = VFS_HEADER_BYTES + top_len;
    }
    unsigned char *last = g_gather_page + g_gather.last;
    if (g_gather.count > 0 && op == VFS_OP_WRITE && g_gather.items[g_gather.count - 1u].op == op &&
        g_gather.items[g_gather.count - 1u].ino == ino && get_le32(last + 16) == arg1 &&
        get_le64(last + 8) + get_le32(last + 20) - get_le32(last + 24) == arg0) {
        /* The program goes on where its last write ended. */
        memcpy(g_gather_page + g_gather.bytes, data, data_len);
        put_le32(last + 20, get_le32(last + 20) + (uint32_t)data_len);
        g_gather.bytes += data_len;
        return;
    }
    unsigned char *part = g_gather_page + g_gather.bytes;
    memset(part, 0, VFS_HEADER_BYTES);
    put_le32(part, VFS2_MAGIC);
    put_le16(part + 4, op);
    put_le64(part + 8, arg0);
    put_le32(part + 16, arg1);
    put_le32(part + 20, (uint32_t)(path_len + data_len));
    put_le32(part + 24, aux0);
    put_le32(part + 28, op == VFS_OP_WRITE ? node->open_change : 0);
    memcpy(part + VFS_HEADER_BYTES, path, path_len);
    if (data_len > 0) {
        memcpy(part + VFS_HEADER_BYTES + path_len, data, data_len);
    }
    g_gather.last = g_gather.bytes;
    g_gather.bytes += need;
    g_gather.items[g_gather.count].ino = ino;
    g_gather.items[g_gather.count++].op = op;
    gather_mark(path, path_len);
    if (op != VFS_OP_WRITE) {
        gather_mark(path, gather_folder_len(path));
        gather_done(op, path, NULL, 0, 0);
    }
}

/* Returns the error of an earlier change of this file. The program hears it once. A file that nobody could
 * make has no other end. */
static int gather_error(VfsInode *node) {
    int status = node->late;
    if (!node->lost) {
        node->late = 0;
    }
    return status;
}

static void gather_start(VfsState *st) {
    gather_forget();
    memset(&g_gather, 0, sizeof(g_gather));
    g_gather.st = st;
}

#endif
