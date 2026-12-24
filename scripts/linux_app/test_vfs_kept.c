/*
 * Checks files that lose their name while a program has them open or mapped. The host side of
 * vfs_ro.c is a folder with real files, so a wrong order of the steps loses real content. It also checks
 * the open files after a crash of the storage service, and the changes that the bridge collects.
 */
#define _GNU_SOURCE
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CRANOS_VFS_RO_TEST_LIB 1
static uint64_t host_call(unsigned char *page, size_t len);
#define CRANOS_VFS_RO_CALL host_call
/* The time since the start and the time of a pause in the milliseconds of this test. */
#include <time.h>
static int64_t g_ms = 1, g_pause;
static void clock_ms(clockid_t clock, struct timespec *now) {
    int64_t ms = clock == CLOCK_REALTIME ? g_ms + g_pause : g_ms;
    *now = (struct timespec){.tv_sec = ms / 1000, .tv_nsec = ms % 1000 * 1000000};
}
#define CRANOS_GATHER_CLOCK clock_ms
#include "vfs_ro.c"
#ifdef __linux__
#include <sys/syscall.h>
#else
struct fuse_getattr_in { uint32_t getattr_flags, dummy; uint64_t fh; };
struct fuse_release_in { uint64_t fh; uint32_t flags, release_flags; uint64_t lock_owner; };
struct fuse_fsync_in { uint64_t fh; uint32_t fsync_flags, padding; };
#endif

static char g_disk[] = "/tmp/cranos-kept-XXXXXX";
static int g_no_exchange, g_disk_full, g_folder_lost, g_calls;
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

static void put(const char *path, const char *text) {
    int fd = open(on_disk(path), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0 && write(fd, text, strlen(text)) == (ssize_t)strlen(text));
    close(fd);
}

static int count(const char *folder) {
    DIR *d = opendir(on_disk(folder));
    int n = 0;
    if (!d) return -1;
    for (struct dirent *e; (e = readdir(d)) != NULL;) n += e->d_name[0] != '.' || e->d_name[1] > '.';
    closedir(d);
    return n;
}

static size_t list(const char *path, unsigned char *out) {
    struct dirent **found = NULL;
    size_t len = 0;
    int n = scandir(on_disk(path), &found, NULL, alphasort);
    for (int i = 0; i < n; ++i) {
        const char *name = found[i]->d_name;
        if (strcmp(name, ".") != 0 && strcmp(name, "..") != 0) {
            char full[1500];
            struct stat st;
            snprintf(full, sizeof(full), "%s/%s", on_disk(path), name);
            assert(lstat(full, &st) == 0);
            memset(out + len, 0, 12);
            out[len] = S_ISDIR(st.st_mode);
            put_le16(out + len + 2, (uint16_t)strlen(name));
            memcpy(out + len + 12, name, strlen(name));
            len += 12u + strlen(name);
        }
        free(found[i]);
    }
    free(found);
    return n < 0 ? SIZE_MAX : len;
}

/* The answer to a list of changes, the changes of others, and the error of each write in a list. */
static int g_list = -EOPNOTSUPP, g_write_error, g_lists;
static uint32_t g_others;
static uint64_t g_free = 1ULL << 30;

static void host_list(unsigned char *page, size_t len) {
    static unsigned char one[VFS_BULK_BUF_BYTES];
    uint32_t pay = get_le32(page + 20), folder = get_le32(page + 24), count = get_le32(page + 16);
    unsigned char *part = page + VFS_HEADER_BYTES + folder, *end = page + VFS_HEADER_BYTES + pay;
    int status[GATHER_MOST];
    char lost[VFS_MAX_PATH + 1] = "";
    assert(VFS_HEADER_BYTES + pay <= len && pay >= folder && count <= GATHER_MOST);
    put_le32(page + 20, 0);
    put_le16(page + 6, (uint16_t)g_list);
    if (g_list == 0) {
        ++g_lists;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t bytes = VFS_HEADER_BYTES + get_le32(part + 20);
            uint16_t op = get_le16(part + 4);
            char path[VFS_MAX_PATH + 1] = "";
            assert(part + bytes <= end);
            memcpy(path, part + VFS_HEADER_BYTES, op == VFS_OP_WRITE ? get_le32(part + 24) : bytes - VFS_HEADER_BYTES);
            memcpy(one, part, bytes);
            if (strcmp(path, lost) == 0) {
                status[i] = -EEXIST;
            } else if (op == VFS_OP_WRITE && g_write_error != 0) {
                status[i] = g_write_error;
            } else {
                int calls = g_calls;
                (void)host_call(one, sizeof(one));
                g_calls = calls;
                status[i] = (int16_t)get_le16(one + 6);
                if (status[i] < 0 && op == VFS_OP_CREATE) strcpy(lost, path);
            }
            part += bytes;
        }
        assert(part == end);
        for (uint32_t i = 0; i < count; ++i) put_le16(page + VFS_HEADER_BYTES + 2u * i, (uint16_t)status[i]);
        put_le32(page + 20, 2u * count);
    }
    put_le64(page + 8, g_free);
    put_le32(page + 16, g_others);
    put_le32(page + 28, g_now);
}

static uint64_t host_call(unsigned char *page, size_t len) {
    uint16_t op = get_le16(page + 4);
    if (op == GATHER_OP) {
        ++g_calls;
        host_list(page, len);
        return 0;
    }
    uint64_t arg0 = get_le64(page + 8);
    uint32_t arg1 = get_le32(page + 16), pay = get_le32(page + 20), aux0 = get_le32(page + 24);
    int more = op == VFS_OP_WRITE || op == VFS_OP_RENAME;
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
    } else if (op == VFS_OP_READDIR) {
        out = list(path, data);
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
        rc = chmod(on_disk(path), arg1);
    } else if (op == VFS_OP_STAT) {
        rc = lstat(on_disk(path), &st);
    } else {
        int fd = open(on_disk(path), O_RDWR | (op == VFS_OP_CREATE ? O_CREAT | (int)(aux0 & (O_TRUNC | O_EXCL)) : 0), 0644);
        rc = fd < 0 ? -1 : 0;
        if (fd >= 0 && op == VFS_OP_WRITE) {
            rc = pwrite(fd, data + path_len, rest, (off_t)arg0);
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
    put_le32(page + 16, op == VFS_OP_READDIR ? 0 : VFS_FLAG_WRITABLE | (S_ISDIR(st.st_mode) ? VFS_FLAG_IS_DIR : 0));
    put_le32(page + 20, (uint32_t)out);
    put_le32(page + 24, (uint32_t)st.st_mode);
    put_le32(page + 28, op == VFS_OP_STAT ? 0 : g_now);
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

/* The kernel side: one request, its error and the start of its answer. */
static VfsState g_st;
static uint8_t g_answer[8192];
static size_t g_answer_len;

static int ask(uint32_t opcode, uint64_t node, const void *head, size_t head_len, const char *names, size_t names_len) {
    uint8_t req[4096];
    struct fuse_in_header in;
    struct fuse_out_header out;
    memset(&in, 0, sizeof(in));
    in.len = (uint32_t)(sizeof(in) + head_len + names_len);
    in.opcode = opcode;
    in.nodeid = node;
    memcpy(req, &in, sizeof(in));
    if (head_len) memcpy(req + sizeof(in), head, head_len);
    if (names_len) memcpy(req + sizeof(in) + head_len, names, names_len);
    vfs_handle_fuse_msg(&g_st, req, in.len, g_answer, sizeof(g_answer), &g_answer_len);
    if (g_answer_len == 0) return 0;
    memcpy(&out, g_answer, sizeof(out));
    memmove(g_answer, g_answer + sizeof(out), sizeof(g_answer) - sizeof(out));
    g_answer_len -= sizeof(out);
    return out.error;
}

static uint64_t look(uint64_t folder, const char *name) {
    struct fuse_entry_out entry;
    if (ask(FUSE_LOOKUP, folder, NULL, 0, name, strlen(name) + 1u) != 0) return 0;
    memcpy(&entry, g_answer, sizeof(entry));
    return entry.nodeid;
}

static void open_node(uint64_t node) {
    struct fuse_open_in op = {.flags = O_RDWR};
    assert(ask(FUSE_OPEN, node, &op, sizeof(op), NULL, 0) == 0);
}

static uint64_t create_with(uint64_t folder, const char *name, const char *text, uint32_t flags) {
    struct fuse_create_in cr;
    struct fuse_entry_out entry;
    struct fuse_write_in wr;
    memset(&cr, 0, sizeof(cr));
    cr.flags = O_RDWR | O_CREAT | O_TRUNC | flags;
    cr.mode = S_IFREG | 0600;
    assert(ask(FUSE_CREATE, folder, &cr, sizeof(cr), name, strlen(name) + 1u) == 0);
    memcpy(&entry, g_answer, sizeof(entry));
    memset(&wr, 0, sizeof(wr));
    wr.size = (uint32_t)strlen(text);
    assert(ask(FUSE_WRITE, entry.nodeid, &wr, sizeof(wr), text, wr.size) == 0);
    return entry.nodeid;
}

static uint64_t create(uint64_t folder, const char *name, const char *text) {
    return create_with(folder, name, text, 0);
}

static int write_node(uint64_t node, const char *text) {
    struct fuse_write_in wr;
    memset(&wr, 0, sizeof(wr));
    wr.size = (uint32_t)strlen(text);
    return ask(FUSE_WRITE, node, &wr, sizeof(wr), text, wr.size);
}

static int save(uint64_t node) {
    struct fuse_fsync_in fs;
    memset(&fs, 0, sizeof(fs));
    return ask(FUSE_FSYNC, node, &fs, sizeof(fs), NULL, 0);
}

static const char *read_node(uint64_t node) {
    static char text[64];
    struct fuse_read_in rd;
    memset(&rd, 0, sizeof(rd));
    rd.size = sizeof(text) - 1u;
    if (ask(FUSE_READ, node, &rd, sizeof(rd), NULL, 0) != 0) return "no file";
    memcpy(text, g_answer, g_answer_len);
    text[g_answer_len] = '\0';
    return text;
}

static struct fuse_attr attr_of(uint64_t node) {
    struct fuse_getattr_in in;
    struct fuse_attr_out out;
    memset(&in, 0, sizeof(in));
    assert(ask(FUSE_GETATTR, node, &in, sizeof(in), NULL, 0) == 0);
    memcpy(&out, g_answer, sizeof(out));
    return out.attr;
}

static void release(uint64_t node) {
    struct fuse_release_in in;
    memset(&in, 0, sizeof(in));
    assert(ask(FUSE_RELEASE, node, &in, sizeof(in), NULL, 0) == 0);
}

static void forget(uint64_t node, uint64_t times) {
    struct fuse_forget_in in = {.nlookup = times};
    (void)ask(FUSE_FORGET, node, &in, sizeof(in), NULL, 0);
}

static int remove_name(uint32_t opcode, uint64_t folder, const char *name) {
    return ask(opcode, folder, NULL, 0, name, strlen(name) + 1u);
}

static int move(uint64_t from, const char *old_name, uint64_t to, const char *new_name, uint32_t flags) {
    struct fuse_rename2_in in;
    char names[128];
    int n = snprintf(names, sizeof(names), "%s%c%s", old_name, '\0', new_name);
    memset(&in, 0, sizeof(in));
    in.newdir = to;
    in.flags = flags;
    return ask(FUSE_RENAME2, from, &in, sizeof(in), names, (size_t)n + 1u);
}

static uint64_t folder(uint64_t parent, const char *name) {
    struct fuse_mkdir_in mk = {.mode = 0755};
    struct fuse_entry_out entry;
    assert(ask(FUSE_MKDIR, parent, &mk, sizeof(mk), name, strlen(name) + 1u) == 0);
    memcpy(&entry, g_answer, sizeof(entry));
    return entry.nodeid;
}

static int listed(uint64_t node, const char *name) {
    struct fuse_read_in rd;
    memset(&rd, 0, sizeof(rd));
    rd.size = 4096;
    assert(ask(FUSE_READDIR, node, &rd, sizeof(rd), NULL, 0) == 0);
    for (size_t at = 0; at + sizeof(struct fuse_dirent) <= g_answer_len;) {
        struct fuse_dirent d;
        memcpy(&d, g_answer + at, sizeof(d));
        if (d.namelen == strlen(name) && memcmp(g_answer + at + sizeof(d), name, d.namelen) == 0) return 1;
        at += (sizeof(d) + d.namelen + 7u) & ~7u;
    }
    return 0;
}

#define KEPT "/home/" VFS_KEPT_DIR
static uint64_t g_home;

/* A database deletes its open file. A browser does it with a file that it only has mapped. */
static void deleted_file_lives_until_its_last_release(void) {
    uint64_t node = create(g_home, "data", "old text");
    open_node(node);
    assert(remove_name(FUSE_UNLINK, g_home, "data") == 0);
    assert(look(g_home, "data") == 0 && strcmp(text_of("/home/data"), "no file") == 0);
    assert(strcmp(read_node(node), "old text") == 0);
    assert(write_node(node, "new") == 0 && strcmp(read_node(node), "new text") == 0);

    struct fuse_attr attr = attr_of(node);
    assert(attr.nlink == 0 && attr.size == 8);
    struct fuse_setattr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.valid = FATTR_SIZE;
    sa.size = 3;
    assert(ask(FUSE_SETATTR, node, &sa, sizeof(sa), NULL, 0) == 0 && strcmp(read_node(node), "new") == 0);
    assert(save(node) == 0);

    /* No program sees the place of the file. */
    assert(count(KEPT) == 1 && !listed(g_home, VFS_KEPT_DIR) && look(g_home, VFS_KEPT_DIR) == 0);
    assert(remove_name(FUSE_RMDIR, g_home, VFS_KEPT_DIR) == -ENOENT);

    /* A new file with the same name is another file. */
    uint64_t next = create(g_home, "data", "next");
    assert(next != node && strcmp(read_node(node), "new") == 0 && strcmp(read_node(next), "next") == 0);

    release(node);
    assert(strcmp(read_node(node), "new") == 0);
    release(node);
    forget(node, 1);
    assert(count(KEPT) == -1 && strcmp(text_of("/home/data"), "next") == 0);

    /* A closed file goes at once. */
    release(next);
    assert(remove_name(FUSE_UNLINK, g_home, "data") == 0 && count(KEPT) == -1);
    assert(strcmp(read_node(next), "no file") == 0);
}

static void replaced_file_lives_and_its_name_never_goes(int exchange) {
    g_no_exchange = !exchange;
    uint64_t old = create(g_home, "settings", "old");
    release(create(g_home, "settings.new", "new"));
    if (exchange) g_name = "/home/settings", g_old = "old", g_new = "new";
    assert(move(g_home, "settings.new", g_home, "settings", 0) == 0);
    g_name = NULL;
    assert(strcmp(text_of("/home/settings"), "new") == 0 && look(g_home, "settings.new") == 0);
    uint64_t now = look(g_home, "settings");
    assert(now != 0 && now != old && strcmp(read_node(now), "new") == 0 && strcmp(read_node(old), "old") == 0);
    assert(count(KEPT) == 1);
    release(old);
    assert(count(KEPT) == -1);
    /* A failed step changes nothing. */
    open_node(now);
    assert(move(g_home, "missing", g_home, "settings", 0) == -ENOENT);
    assert(strcmp(read_node(now), "new") == 0 && strcmp(text_of("/home/settings"), "new") == 0);
    release(now);
    assert(remove_name(FUSE_UNLINK, g_home, "settings") == 0 && count(KEPT) == -1);
    g_no_exchange = 0;
}

static void open_file_follows_its_folder(void) {
    uint64_t one = folder(g_home, "one"), deep = folder(one, "deep");
    uint64_t file = create(deep, "file", "text"), gone = create(deep, "gone", "gone");
    assert(remove_name(FUSE_UNLINK, deep, "gone") == 0);
    assert(move(g_home, "one", g_home, "two", 0) == 0);
    assert(strcmp(read_node(file), "text") == 0 && strcmp(read_node(gone), "gone") == 0);
    assert(look(deep, "file") == file && strcmp(text_of("/home/two/deep/file"), "text") == 0);

    release(create(g_home, "other", "other"));
    uint64_t other = look(g_home, "other");
    assert(move(g_home, "other", deep, "file", RENAME_EXCHANGE) == 0);
    assert(strcmp(read_node(file), "text") == 0 && strcmp(read_node(other), "other") == 0);
    assert(look(g_home, "other") == file && look(deep, "file") == other);

    /* The folder can go while a program has its deleted files open. */
    open_node(other);
    assert(remove_name(FUSE_UNLINK, deep, "file") == 0 && count(KEPT) == 2);
    assert(remove_name(FUSE_RMDIR, one, "deep") == 0 && remove_name(FUSE_RMDIR, g_home, "two") == 0);
    assert(strcmp(read_node(other), "other") == 0);
    release(other);
    release(gone);
    release(file);
    assert(remove_name(FUSE_UNLINK, g_home, "other") == 0 && count(KEPT) == -1);
}

static void full_disk_still_deletes(void) {
    uint64_t node = create(g_home, "big", "text");
    g_disk_full = 1;
    assert(remove_name(FUSE_UNLINK, g_home, "big") == 0 && strcmp(text_of("/home/big"), "no file") == 0);
    g_disk_full = 0;
    release(node);
    /* Another guest removes the empty folder between two steps. */
    uint64_t first = create(g_home, "first", "first");
    assert(mkdir(on_disk(KEPT), 0700) == 0);
    g_folder_lost = 1;
    assert(remove_name(FUSE_UNLINK, g_home, "first") == 0 && !g_folder_lost);
    assert(strcmp(read_node(first), "first") == 0);
    release(first);
    assert(count(KEPT) == -1);
}

static void a_crash_puts_no_change_into_another_file(void) {
    put("/home/note", "old text");
    put("/home/open", "old text");
    uint64_t saved = create(g_home, "saved", "saved"), draft = create(g_home, "draft", "draft");
    uint64_t closed = create(g_home, "closed", "closed"), log = create(g_home, "log", "log");
    release(closed);
    g_now += 2 * VFS_WRITTEN_AFTER;
    assert(write_node(saved, "SAVED") == 0 && save(saved) == 0 && write_node(draft, "DRAFT") == 0);
    open_node(closed);
    assert(write_node(closed, "CLOSED") == 0);
    release(closed);
    /* The replaced file is open too. */
    uint64_t old = look(g_home, "open"), note = create(g_home, "note.new", "new text");
    uint64_t next = create(g_home, "open.new", "new text");
    open_node(old);
    assert(save(old) == 0 && save(note) == 0 && save(next) == 0);
    assert(move(g_home, "note.new", g_home, "note", 0) == 0 && move(g_home, "open.new", g_home, "open", 0) == 0);

    /* The service ends. The disk had the new names only in the memory of the service. */
    g_crash = g_now;
    g_now += 10;
    put("/home/note", "old text");
    put("/home/open", "old text");
    uint64_t lost[] = {note, next, old, draft};
    for (size_t i = 0; i < sizeof(lost) / sizeof(lost[0]); ++i) {
        assert(write_node(lost[i], "X") == -EIO && save(lost[i]) == -EIO && strcmp(read_node(lost[i]), "no file") == 0);
    }
    assert(strcmp(text_of("/home/note"), "old text") == 0 && strcmp(text_of("/home/open"), "old text") == 0);

    /* A saved file goes on. So does a file whose last change is old enough. */
    assert(write_node(saved, "more") == 0 && save(saved) == 0 && write_node(log, "LOG") == 0 && save(log) == 0);

    /* The program gets one error for a file that it closed before the crash. */
    open_node(closed);
    assert(strcmp(read_node(closed), "CLOSED") == 0 && write_node(closed, "again!") == 0 && save(closed) == -EIO);
    release(closed);
    open_node(closed);
    assert(write_node(closed, "again!") == 0 && save(closed) == 0);

    /* After the last close the program works with the file on the disk. */
    release(draft);
    open_node(draft);
    assert(write_node(draft, "again") == 0 && save(draft) == 0 && strcmp(text_of("/home/draft"), "again") == 0);
    for (size_t i = 0; i < sizeof(lost) / sizeof(lost[0]); ++i) release(lost[i]);
    release(closed), release(saved), release(log);
    static const char *const names[] = {"note", "open", "draft", "closed", "saved", "log"};
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); ++i) {
        assert(remove_name(FUSE_UNLINK, g_home, names[i]) == 0);
    }
    assert(count(KEPT) == -1);
}

static void next_start_cleans_the_home_but_not_a_shared_folder(void) {
    char old_name[80], new_name[80];
    unsigned long long now = (unsigned long long)time(NULL);
    snprintf(old_name, sizeof(old_name), "/mounts/docs/" VFS_KEPT_DIR "/%llx-ab-1", now - VFS_KEPT_MAX_AGE - 60);
    snprintf(new_name, sizeof(new_name), "/mounts/docs/" VFS_KEPT_DIR "/%llx-ab-2", now - VFS_KEPT_MAX_AGE + 600);
    assert(mkdir(on_disk(KEPT), 0700) == 0 && mkdir(on_disk("/mounts/docs/" VFS_KEPT_DIR), 0700) == 0);
    put(KEPT "/6766f2a0-1f-1", "left");
    put(KEPT "/6766f2a0-1f-2", "left");
    put(old_name, "left");
    put(new_name, "in use");
    clean_all_kept(&g_st);
    assert(count(KEPT) == -1 && count("/mounts/docs/" VFS_KEPT_DIR) == 1);
    assert(strcmp(text_of(new_name), "in use") == 0);
    /* A file with another name is not ours. */
    assert(mkdir(on_disk(KEPT), 0700) == 0);
    put(KEPT "/letter.txt", "mine");
    clean_all_kept(&g_st);
    assert(count(KEPT) == 1 && unlink(on_disk(KEPT "/letter.txt")) == 0 && rmdir(on_disk(KEPT)) == 0);
    int calls = g_calls;
    clean_all_kept(&g_st);
    assert(g_calls - calls <= 3);
}

static void mounted_folder_keeps_its_own_files(void) {
    uint64_t mounts = look(FUSE_ROOT_ID, "mounts"), docs = look(mounts, "docs");
    assert(unlink(on_disk("/mounts/docs/" VFS_KEPT_DIR "/x")) != 0);
    uint64_t node = create(docs, "page", "page");
    int before = count("/mounts/docs/" VFS_KEPT_DIR);
    assert(remove_name(FUSE_UNLINK, docs, "page") == 0 && strcmp(read_node(node), "page") == 0);
    assert(count("/mounts/docs/" VFS_KEPT_DIR) == before + 1 && count(KEPT) == -1);
    assert(!listed(docs, VFS_KEPT_DIR));
    release(node);
    assert(count("/mounts/docs/" VFS_KEPT_DIR) == before);
}

/* The program changes a home that only it uses. Returns the folder "/home/work" with known names. */
static uint64_t start_to_collect(void) {
    g_list = 0;
    gather_start(&g_st);
    uint64_t work = folder(g_home, "work");
    assert(look(work, "a") == 0 && look(work, "b") == 0 && count("/home/work") == 0);
    return work;
}

static void stop_to_collect(void) {
    gather_send();
    char command[96];
    snprintf(command, sizeof(command), "rm -rf '%s'", on_disk("/home/work"));
    assert(system(command) == 0);
    inode_remove_path(&g_st, "/home/work");
    g_list = -EOPNOTSUPP;
}

static void small_changes_leave_together(void) {
    uint64_t work = start_to_collect(), node;
    char name[32], path[64];
    int calls = g_calls;
    for (int i = 0; i < 80; ++i) {
        snprintf(name, sizeof(name), "file-%d", i);
        assert(look(work, name) == 0);
        node = create_with(work, name, name, O_EXCL);
        assert(write_node(node, name) == 0);
        release(node);
        forget(node, 1);
    }
    uint64_t deep = folder(work, "new");
    node = create(deep, "inside", "one");
    assert(g_calls == calls && count("/home/work") == 0);
    /* The program itself sees each change at once. */
    assert(attr_of(node).size == 3 && count("/home/work") == 81 && strcmp(read_node(node), "one") == 0);
    assert(g_calls - calls <= 3 && g_lists == 2);
    for (int i = 0; i < 80; ++i) {
        snprintf(path, sizeof(path), "/home/work/file-%d", i);
        assert(strcmp(text_of(path), path + 11) == 0);
    }
    /* One name, three changes in their order. */
    assert(look(work, "file-7") != 0);
    calls = g_calls;
    assert(remove_name(FUSE_UNLINK, work, "file-7") == 0 && look(work, "file-7") == 0);
    node = create(work, "file-7", "second");
    release(node);
    assert(remove_name(FUSE_UNLINK, work, "file-8") == 0);
    assert(g_calls == calls && strcmp(text_of("/home/work/file-7"), "file-7") == 0);
    assert(listed(work, "file-7") && !listed(work, "file-8"));
    assert(strcmp(text_of("/home/work/file-7"), "second") == 0);
    /* Pieces that follow each other become one request. */
    node = create(work, "long", "");
    for (uint32_t i = 0; i < 3000; ++i) {
        struct fuse_write_in wr = {.offset = 4u * i, .size = 4};
        assert(ask(FUSE_WRITE, node, &wr, sizeof(wr), "abcd", 4) == 0);
    }
    assert(g_gather.count == 2);
    g_ms += GATHER_RIGHT_MS + 1;
    assert(save(node) == 0 && strcmp(text_of("/home/work/long"), "no file") != 0);
    struct stat st;
    assert(stat(on_disk("/home/work/long"), &st) == 0 && st.st_size == 12000);
    release(node);
    stop_to_collect();
}

static void a_save_has_all_earlier_changes(void) {
    uint64_t work = start_to_collect();
    uint64_t journal = create(work, "journal", "old text"), base = create(work, "base", "new text");
    assert(count("/home/work") == 0 && save(journal) == 0);
    assert(strcmp(text_of("/home/work/journal"), "old text") == 0 && strcmp(text_of("/home/work/base"), "new text") == 0);
    /* A crash after the answer of the list, before the save. */
    assert(write_node(base, "NEW") == 0);
    gather_send();
    g_crash = g_now++;
    ++g_now;
    assert(save(base) == -EIO);
    g_now += VFS_WRITTEN_AFTER;
    release(journal);
    release(base);
    stop_to_collect();
}

static void others_in_the_folder_stay_safe(void) {
    uint64_t work = start_to_collect();
    /* Files puts a file there. The program can miss it for a moment. */
    put("/home/work/mine", "mine");
    ++g_others;
    uint64_t node = create_with(work, "mine", "yours", O_EXCL);
    assert(write_node(node, "yours") == 0 && save(node) == -EEXIST && write_node(node, "x") == -EEXIST);
    assert(strcmp(text_of("/home/work/mine"), "mine") == 0);
    assert(remove_name(FUSE_UNLINK, work, "mine") == 0 && strcmp(text_of("/home/work/mine"), "mine") == 0);
    release(node);
    forget(node, 1);
    /* Now each change goes alone, and the program sees each name. */
    assert(look(work, "mine") != 0);
    int lists = g_lists;
    release(create(work, "direct", "direct"));
    assert(strcmp(text_of("/home/work/direct"), "direct") == 0 && g_lists == lists);
    g_ms += GATHER_PAUSE_MS;
    assert(look(work, "c") == 0 && look(work, "d") == 0);
    release(create(work, "later", "later"));
    assert(strcmp(text_of("/home/work/later"), "no file") == 0);
    /* Another guest can write there now. The desktop takes no list. */
    g_list = -EBUSY;
    gather_send();
    assert(strcmp(text_of("/home/work/later"), "later") == 0);
    release(create(work, "alone", "alone"));
    assert(strcmp(text_of("/home/work/alone"), "alone") == 0);
    stop_to_collect();
}

static void a_resumed_copy_asks_again(void) {
    uint64_t work = start_to_collect();
    assert(save(create(work, "first", "first")) == 0);
    /* The memory of the guest was a file for a minute. Someone made a file, and the clock of the guest does
     * not know of the minute. */
    put("/home/work/mine", "mine");
    ++g_others;
    g_pause += 60000;
    assert(look(work, "mine") != 0);
    stop_to_collect();
}

static void long_writes_go_alone(void) {
    static uint8_t req[600u << 10], text[300u << 10];
    uint64_t work = start_to_collect(), node = create(work, "long", "start");
    struct fuse_write_in wr = {.offset = 5, .size = sizeof(text)};
    struct fuse_in_header in = {.len = (uint32_t)(sizeof(in) + sizeof(wr) + sizeof(text)), .opcode = FUSE_WRITE, .nodeid = node};
    memset(text, 'x', sizeof(text));
    memcpy(req, &in, sizeof(in));
    memcpy(req + sizeof(in), &wr, sizeof(wr));
    memcpy(req + sizeof(in) + sizeof(wr), text, sizeof(text));
    vfs_handle_fuse_msg(&g_st, req, in.len, g_answer, sizeof(g_answer), &g_answer_len);
    struct stat st;
    assert(g_gather.count == 0 && stat(on_disk("/home/work/long"), &st) == 0 && st.st_size == 5 + (off_t)sizeof(text));
    /* Many writes at different places need more than one list. */
    int lists = g_lists;
    for (uint32_t i = 0; i < 2 * GATHER_MOST; ++i) {
        wr = (struct fuse_write_in){.offset = 1000u * (i + 1u), .size = 4};
        assert(ask(FUSE_WRITE, node, &wr, sizeof(wr), "abcd", 4) == 0);
    }
    assert(g_lists == lists + 1 && save(node) == 0 && g_lists == lists + 2);
    assert(stat(on_disk("/home/work/long"), &st) == 0 && st.st_size == 1000 * 2 * GATHER_MOST + 4);
    release(node);
    stop_to_collect();
}

static void the_program_hears_of_a_late_error(void) {
    uint64_t work = start_to_collect(), node = create(work, "page", "text");
    g_write_error = -ENOSPC;
    assert(save(node) == -ENOSPC && save(node) == 0);
    assert(write_node(node, "text") == 0);
    gather_send();
    assert(write_node(node, "more") == -ENOSPC);
    g_write_error = 0;
    g_list = -EIO;
    assert(write_node(node, "text") == 0);
    gather_send();
    assert(save(node) == -EIO);
    release(node);
    /* With little free space the program must hear of it at once. */
    g_list = 0;
    g_free = 1u << 20;
    g_ms += GATHER_PAUSE_MS;
    node = create(work, "last", "last");
    assert(strcmp(text_of("/home/work/last"), "last") == 0);
    release(node);
    g_free = 1ULL << 30;
    stop_to_collect();
}

int main(void) {
    assert(mkdtemp(g_disk) != NULL);
    assert(mkdir(on_disk("/home"), 0755) == 0 && mkdir(on_disk("/mounts"), 0755) == 0);
    assert(mkdir(on_disk("/mounts/docs"), 0755) == 0);
    assert(vfs_state_init(&g_st) == 0);
    g_st.rw_enabled = 1;
    g_home = look(FUSE_ROOT_ID, "home");
    assert(g_home != 0);
    deleted_file_lives_until_its_last_release();
    replaced_file_lives_and_its_name_never_goes(1);
    replaced_file_lives_and_its_name_never_goes(0);
    open_file_follows_its_folder();
    full_disk_still_deletes();
    a_crash_puts_no_change_into_another_file();
    next_start_cleans_the_home_but_not_a_shared_folder();
    mounted_folder_keeps_its_own_files();
    small_changes_leave_together();
    a_save_has_all_earlier_changes();
    others_in_the_folder_stay_safe();
    the_program_hears_of_a_late_error();
    a_resumed_copy_asks_again();
    long_writes_go_alone();
    assert(count("/home") == 0);
    vfs_state_free(&g_st);
    char command[64];
    snprintf(command, sizeof(command), "rm -rf '%s'", g_disk);
    assert(system(command) == 0);
    printf("test_vfs_kept: open files keep their content (%d calls)\n", g_calls);
    return 0;
}
