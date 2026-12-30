/* Sends requests to the handler of the storage service. Each request holds what the kernel sends. */
#define _GNU_SOURCE
#include <assert.h>
#define STORAGE_ROOT "parts"
#define SERIALS "serials"
#define main service_main
#include <fcntl.h>
#include <sys/types.h>
/* The test does not run as root, so it notes the new owner of an entry. */
static int note_owner(int dir, const char *name, uid_t uid, gid_t gid, int flags);
static int note_owner_of(int fd, uid_t uid, gid_t gid);
#define fchownat note_owner
#define fchown note_owner_of
/* Only root can write this attribute, so the test keeps the text of one volume. */
#include <sys/xattr.h>
static int write_text(int fd, const char *name, const void *value, size_t size, int flags);
static int remove_text(int fd, const char *name);
static ssize_t read_text(const char *path, const char *name, void *value, size_t size);
#define fsetxattr write_text
#define fremovexattr remove_text
#define getxattr read_text
/* The test has no ext4 of its own, so it tells the blocks of a file and the pages of it in memory. */
#include <stdarg.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>
static int tell_blocks(int fd, unsigned long request, void *map);
static int tell_attributes(int fd, const char *name, int flags, unsigned mask, struct statx *out);
static long tell_pages(int fd, ...);
static int note_mount(const char *from, const char *to, const char *fs, unsigned long flags, const void *data);
/* The test decides when a disk has its data. */
static int wait_for_disk(int fd);
#define syncfs wait_for_disk
/* The test counts the waits for one file. */
static int wait_for_file(int fd);
static int write_content(int fd, off_t from, off_t bytes, unsigned flags);
#define fsync wait_for_file
#define sync_file_range write_content
/* The test gives the answers of the desktop. */
static uint64_t ask_desktop(uint64_t nr, uint64_t rbx, uint64_t rcx);
#define vmcall2 ask_desktop
#define ioctl tell_blocks
#define statx(...) tell_attributes(__VA_ARGS__)
#define syscall(nr, ...) ((nr) == SYS_cachestat ? tell_pages(__VA_ARGS__) : syscall(nr, __VA_ARGS__))
#define mount note_mount
#define CACHE_REST_S 1
#define CGROUPS "groups"
#define TASKS "tasks"
#define DISK_COUNTS "disk-counts"
#define STUCK_LOOKS 2
#include "storage_svc.c"
#undef mount
#undef syncfs
#undef fsync
#undef sync_file_range
#undef vmcall2
#undef syscall
#undef ioctl
#undef fchown
#undef fsetxattr
#undef fremovexattr
#undef getxattr
#undef fchownat
#undef main

#define HOME "/vol0/homes/app"
#define SPELLING "/vol0/homes/APP~1"
#define BASE ((uint32_t)strlen(HOME))

static uint8_t buf[VFS_BUF_BYTES];

static struct { int calls, error; ino_t entry; uid_t uid; gid_t gid; } owned;
static int note_owner(int dir, const char *name, uid_t uid, gid_t gid, int flags) {
    struct stat st;
    assert(flags == AT_SYMLINK_NOFOLLOW && fstatat(dir, name, &st, flags) == 0);
    owned.calls++;
    owned.entry = st.st_ino;
    owned.uid = uid;
    owned.gid = gid;
    errno = owned.error;
    return owned.error ? -1 : 0;
}

static int note_owner_of(int fd, uid_t uid, gid_t gid) {
    struct stat st;
    assert(fstat(fd, &st) == 0);
    owned.calls++;
    owned.entry = st.st_ino;
    owned.uid = uid;
    owned.gid = gid;
    errno = owned.error;
    return owned.error ? -1 : 0;
}

/* True when the last request gave `path` the owner of `folder`, and nothing else. */
static int took_owner(const char *path, const char *folder) {
    struct stat entry, from;
    assert(lstat(path, &entry) == 0 && stat(folder, &from) == 0);
    int ok = owned.calls == 1 && owned.entry == entry.st_ino && owned.uid == from.st_uid && owned.gid == from.st_gid;
    owned.calls = 0;
    return ok;
}

static int send(uint16_t op, uint32_t base, const char *path, const void *data, size_t len, uint32_t arg1) {
    size_t plen = strlen(path);
    memset(buf, 0, 8192);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, op);
    wr_u32(buf + 16, arg1);
    wr_u32(buf + 20, (uint32_t)(plen + len));
    wr_u32(buf + 24, data ? (uint32_t)plen : 0);
    wr_u32(buf + 28, base);
    memcpy(buf + VFS_HEADER_BYTES, path, plen);
    if (data) memcpy(buf + VFS_HEADER_BYTES + plen, data, len);
    handle_rpc(buf);
    return (int16_t)rd_u16(buf + 6);
}

/* A size for reads, a mode for new files. */
#define SIZE_OR_MODE 0700
static int guest(uint16_t op, const char *path) { return send(op, BASE, path, NULL, 0, SIZE_OR_MODE); }
static int guest_with(uint16_t op, const char *path, const char *data) {
    return send(op, BASE, path, data, strlen(data), 0);
}
static int host(uint16_t op, const char *path) { return send(op, 0, path, NULL, 0, SIZE_OR_MODE); }
static int renames(const char *from, uint32_t from_base, const char *to, uint32_t to_base) {
    return send(OP_RENAME, from_base | to_base << 16, from, to, strlen(to), 0);
}

static int replaces(const char *from, const char *to, uint32_t keep_old) {
    return send(OP_REPLACE, BASE | BASE << 16, from, to, strlen(to), keep_old);
}

static int reply_is(const char *text) {
    return rd_u32(buf + 20) == strlen(text) && memcmp(buf + VFS_HEADER_BYTES, text, strlen(text)) == 0;
}

static void put(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    assert(f && fputs(text, f) >= 0 && fclose(f) == 0);
}

static int holds(const char *path, const char *text) {
    char got[64] = "";
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    size_t n = fread(got, 1, sizeof(got) - 1, f);
    fclose(f);
    return n == strlen(text) && strcmp(got, text) == 0;
}

static mode_t mode_of(const char *path) {
    struct stat st;
    assert(stat(path, &st) == 0);
    return st.st_mode & 07777;
}

static int file_waits, content_writes, content_error;
static int wait_for_file(int fd) {
    file_waits++;
    return fsync(fd);
}
static int write_content(int fd, off_t from, off_t bytes, unsigned flags) {
    /* The old file still has its name at this moment. */
    assert(from == 0 && bytes == 0 && flags == SYNC_FILE_RANGE_WRITE_AND_WAIT);
    assert(access("parts" HOME "/.new", F_OK) == 0);
    content_writes++;
    errno = content_error;
    return content_error ? -1 : sync_file_range(fd, from, bytes, flags);
}

/* The content comes before the name in each case. Only a replace on a volume with a journal needs no flush for
 * that. */
static void test_replace_later(void) {
    const struct { uint32_t flags; int journal, writes, waits; } cases[] = {
        {REPLACE_LATER, 1, 1, 0},
        {REPLACE_LATER, 0, 0, 2},
        {REPLACE_LATER | REPLACE_KEEP_OLD, 1, 0, 2},
        {0, 1, 0, 2}};
    strcpy(g_parts[0].mp, "parts/vol0");
    g_part_count = 1;
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        put("parts" HOME "/letter", "old");
        put("parts" HOME "/.new", "new text");
        assert(chmod("parts" HOME "/letter", 0600) == 0);
        file_waits = content_writes = 0;
        g_parts[0].journal = cases[i].journal;
        assert(replaces(HOME "/.new", HOME "/letter", cases[i].flags) == 0);
        assert(file_waits == cases[i].waits && content_writes == cases[i].writes);
        assert(holds("parts" HOME "/letter", "new text") && mode_of("parts" HOME "/letter") == 0600);
        if (cases[i].flags & REPLACE_KEEP_OLD) assert(holds("parts" HOME "/.new", "old") && unlink("parts" HOME "/.new") == 0);
        assert(access("parts" HOME "/.new", F_OK) != 0);
    }
    g_parts[0].journal = 1;
    /* A failed write changes no name. A new name needs the content first too. */
    put("parts" HOME "/.new", "lost");
    content_error = EIO;
    assert(replaces(HOME "/.new", HOME "/letter", REPLACE_LATER) == -EIO && holds("parts" HOME "/letter", "new text"));
    content_error = content_writes = 0;
    assert(unlink("parts" HOME "/letter") == 0);
    assert(replaces(HOME "/.new", HOME "/letter", REPLACE_LATER) == 0 && content_writes == 1);
    assert(holds("parts" HOME "/letter", "lost") && unlink("parts" HOME "/letter") == 0);
    owned.calls = g_part_count = 0;
    g_parts[0] = (struct mounted_part){0};
}

/* A complete new file becomes the document. The document keeps its owner and its mode. */
static void test_replace(void) {
    const mode_t modes[] = {0600, 0644};
    for (int i = 0; i < 2; i++) {
        put("parts" HOME "/letter", "old");
        put("parts" HOME "/.new", "new text");
        assert(chmod("parts" HOME "/letter", modes[i]) == 0 && chmod("parts" HOME "/.new", 0666) == 0);
        struct stat old;
        assert(stat("parts" HOME "/letter", &old) == 0);
        owned.calls = 0;
        assert(replaces(HOME "/.new", HOME "/letter", 0) == 0 && rd_u64(buf + 8) == 0);
        assert(took_owner("parts" HOME "/letter", "parts" HOME) && owned.uid == old.st_uid);
        assert(holds("parts" HOME "/letter", "new text") && mode_of("parts" HOME "/letter") == modes[i]);
        assert(access("parts" HOME "/.new", F_OK) != 0);

        /* A program that keeps a backup gets the old content under the other name. */
        put("parts" HOME "/.new", "third");
        assert(replaces(HOME "/.new", HOME "/letter", REPLACE_KEEP_OLD) == 0 && rd_u64(buf + 8) == 1);
        assert(holds("parts" HOME "/letter", "third") && holds("parts" HOME "/.new", "new text"));
        assert(mode_of("parts" HOME "/letter") == modes[i]);
    }
    /* A volume without owners still takes the document. Another error leaves the old one. */
    owned.error = EPERM;
    assert(replaces(HOME "/.new", HOME "/letter", 0) == 0 && holds("parts" HOME "/letter", "new text"));
    put("parts" HOME "/.new", "lost");
    owned.error = EIO;
    assert(replaces(HOME "/.new", HOME "/letter", 0) == -EIO && holds("parts" HOME "/letter", "new text"));
    assert(holds("parts" HOME "/.new", "lost"));
    owned.error = 0;

    /* The document went away in the meantime. */
    assert(unlink("parts" HOME "/letter") == 0);
    assert(replaces(HOME "/.new", HOME "/letter", REPLACE_KEEP_OLD) == 0 && rd_u64(buf + 8) == 0);
    assert(holds("parts" HOME "/letter", "lost") && access("parts" HOME "/.new", F_OK) != 0);

    /* Only a file replaces a file, and only in a granted folder. */
    assert(replaces(HOME "/.new", HOME "/letter", 0) == -ENOENT);
    put("parts" HOME "/.new", "x");
    assert(mkdir("parts" HOME "/folder", 0755) == 0 && symlink("letter", "parts" HOME "/other") == 0);
    assert(replaces(HOME "/.new", HOME "/folder", 0) < 0 && replaces(HOME "/folder", HOME "/letter", 0) < 0);
    assert(replaces(HOME "/.new", HOME "/other", 0) < 0 && replaces(HOME "/other", HOME "/letter", 0) < 0);
    assert(send(OP_REPLACE, 0, HOME "/.new", HOME "/letter", strlen(HOME "/letter"), 0) == -EINVAL);
    assert(holds("parts" HOME "/letter", "lost") && holds("parts" HOME "/.new", "x"));
    assert(unlink("parts" HOME "/letter") == 0 && unlink("parts" HOME "/.new") == 0);
    assert(unlink("parts" HOME "/other") == 0 && rmdir("parts" HOME "/folder") == 0);
    owned.calls = 0;
}

static struct { char text[MARKS_TEXT + 1]; int len, error; } on_disk;
static int write_text(int fd, const char *name, const void *value, size_t size, int flags) {
    assert(fd >= 0 && flags == 0 && strncmp(name, "trusted.", 8) == 0 && size > 0 && size < MARKS_TEXT);
    if (on_disk.error) { errno = on_disk.error; return -1; }
    memcpy(on_disk.text, value, size);
    on_disk.len = (int)size;
    return 0;
}
static int remove_text(int fd, const char *name) {
    assert(fd >= 0 && strcmp(name, MARKS_ATTRIBUTE) == 0);
    errno = on_disk.error ? on_disk.error : ENODATA;
    if (on_disk.error || on_disk.len == 0) return -1;
    on_disk.len = 0;
    return 0;
}
static ssize_t read_text(const char *path, const char *name, void *value, size_t size) {
    assert(path && strcmp(name, MARKS_ATTRIBUTE) == 0 && size >= (size_t)on_disk.len);
    if (on_disk.len == 0) { errno = ENODATA; return -1; }
    memcpy(value, on_disk.text, (size_t)on_disk.len);
    return on_disk.len;
}

/* One request with the number of a guest, as the kernel sends it. 0 is the desktop. */
static int mark(uint32_t step, const char *folder, uint64_t number, uint16_t guest_id) {
    size_t len = strlen(folder);
    memset(buf, 0, 8192);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, OP_HOME_MARK);
    wr_u16(buf + 6, guest_id);
    wr_u64(buf + 8, number);
    wr_u32(buf + 16, step);
    wr_u32(buf + 20, (uint32_t)len);
    memcpy(buf + VFS_HEADER_BYTES, folder, len);
    handle_rpc(buf);
    return (int16_t)rd_u16(buf + 6);
}
static int asks(uint64_t number) { return mark(MARK_ASK, HOME, number, 0) == 0; }
/* This desktop asks again. */
static int question(uint64_t number) {
    size_t len = strlen(HOME);
    memset(buf, 0, 8192);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, OP_HOME_MARK);
    wr_u64(buf + 8, number);
    wr_u32(buf + 16, MARK_ASK);
    wr_u32(buf + 20, (uint32_t)len);
    wr_u32(buf + 24, 1);
    memcpy(buf + VFS_HEADER_BYTES, HOME, len);
    handle_rpc(buf);
    return (int16_t)rd_u16(buf + 6);
}

/* The end of a program without a change, and the mark on the disk. */
static void closes(uint64_t number) {
    assert(mark(MARK_WATCH, HOME, number, 5) == 0 && !asks(number));
    assert(mark(MARK_KEEP, HOME, number, 0) == 0 && asks(number) && (on_disk.len > 0) == g_parts[0].marked);
}

/* A write of the guest 5 or of the desktop. */
static int writes(const char *path, uint32_t base, uint16_t guest_id) {
    size_t len = strlen(path);
    memset(buf, 0, 8192);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, OP_WRITE);
    wr_u16(buf + 6, guest_id);
    wr_u32(buf + 20, (uint32_t)len + 1);
    wr_u32(buf + 24, (uint32_t)len);
    wr_u32(buf + 28, base);
    memcpy(buf + VFS_HEADER_BYTES, path, len);
    buf[VFS_HEADER_BYTES + len] = 'x';
    handle_rpc(buf);
    return (int16_t)rd_u16(buf + 6);
}

static void test_marks(void) {
    struct mounted_part *part = &g_parts[0];
    char *root = realpath("parts/vol0", NULL);
    assert(root && snprintf(part->root, sizeof(part->root), "%s", root) < (int)sizeof(part->root));
    free(root);
    strcpy(part->vol, "vol0");
    strcpy(part->fs, "ext4");
    strcpy(part->mp, "parts/vol0");
    part->rw = part->marked = part->stamped = 1;
    part->stamp = (struct mount_stamp){1000, 1, 3};
    g_part_count = 1;
    assert(guest(OP_CREATE, HOME "/f") == 0 && host(OP_MKDIR, "/vol0/homes/app2") == 0);
    assert(host(OP_CREATE, "/vol0/homes/app2/f") == 0);

    /* A close and a start without a change. Reading and the start of a program change nothing. */
    closes(1);
    assert(guest(OP_READ, HOME "/f") == 0 && guest(OP_STAT, HOME "/f") == 0 && guest(OP_READDIR, HOME) == 0);
    assert(guest(OP_FSYNC, HOME "/f") == 0 && guest(OP_STATFS, HOME) == 0);
    assert(host(OP_MKDIR, "/vol0/homes") == -EEXIST && host(OP_MKDIR, HOME) == -EEXIST);
    assert(writes("/vol0/homes/app2/f", 0, 0) == 0 && host(OP_MKDIR, "/vol0/homes/app3") == 0 && asks(1));
    assert(!asks(2) && mark(MARK_ASK, "/vol0/homes/app2", 1, 0) < 0 && mark(MARK_ASK, "/vol0/none", 1, 0) < 0);

    /* Every request that changes something in the home. */
    const uint16_t changes[] = {OP_WRITE, OP_CREATE, OP_MKDIR, OP_UNLINK, OP_RMDIR, OP_TRUNCATE, OP_CHMOD,
                                OP_SYMLINK, OP_UTIMENS, OP_FALLOCATE, OP_RENAME, OP_REPLACE, 77};
    for (size_t i = 0; i < sizeof(changes) / sizeof(changes[0]); i++) {
        for (uint32_t base = 0; base <= BASE; base += BASE) {
            uint16_t op = changes[i];
            closes(10 + i);
            if (op == OP_RENAME) (void)renames(HOME "/f", base, HOME "/f", base);
            else if (op == OP_REPLACE) {
                put("parts" HOME "/.new", "new");
                (void)send(op, base | base << 16, HOME "/.new", HOME "/f", strlen(HOME "/f"), 0);
            }
            else if (op == OP_WRITE || op == OP_SYMLINK) (void)send(op, base, HOME "/f", "x", 1, 0);
            else if (op == OP_FALLOCATE) (void)send(op, base, HOME "/f", "\10\0\0\0\0\0\0\0", 8, 0);
            else (void)send(op, base, op == OP_MKDIR || op == OP_RMDIR ? HOME "/new" : HOME "/f", NULL, 0, 0644);
            assert(!asks(10 + i) && on_disk.len == 0 && g_marks.count == 0);
            if (op == OP_UNLINK) assert(guest(OP_CREATE, HOME "/f") == 0);
            if (op == OP_MKDIR) assert(rmdir("parts" HOME "/new") == 0);
        }
    }

    /* A document of the person outside of the home. */
    const char *document = "/vol0/homes/app2/f";
    const uint32_t near = strlen("/vol0/homes/app2");
    closes(37);
    put("parts/vol0/homes/app2/.new", "new");
    assert(send(OP_REPLACE, near | near << 16, "/vol0/homes/app2/.new", document, strlen(document), 0) == 0);
    assert(asks(37) && holds("parts/vol0/homes/app2/f", "new"));

    /* A move into the home, out of it, and of a folder above it. */
    closes(30);
    assert(renames("/vol0/homes/app2/f", 0, HOME "/moved", 0) == 0 && !asks(30));
    closes(31);
    assert(renames(HOME "/moved", 0, "/vol0/homes/app2/f", 0) == 0 && !asks(31));
    closes(32);
    assert(renames("/vol0/homes", 0, "/vol0/other", 0) == 0 && renames("/vol0/other", 0, "/vol0/homes", 0) == 0);
    assert(!asks(32));

    /* A guest that got a folder above the home. */
    assert(host(OP_MKDIR, HOME "/deep") == 0 && host(OP_CREATE, HOME "/deep/f") == 0);
    closes(36);
    assert(writes("/vol0/homes/app2/f", strlen("/vol0"), 6) == 0 && asks(36));
    assert(writes(HOME "/deep/f", strlen("/vol0"), 6) == 0 && !asks(36));

    /* The desktop comes through a link, once in the middle and once at the end. The file has a second
     * name outside of the home. */
    assert(symlink("homes/app", "parts/vol0/way") == 0 && symlink("homes/app/f", "parts/vol0/file") == 0);
    closes(33);
    assert(asks(33) && mark(MARK_ASK, "/vol0/way", 33, 0) == 0);
    assert(writes("/vol0/way/f", 0, 0) == 0 && !asks(33));
    closes(34);
    assert(writes("/vol0/file", 0, 0) == 0 && !asks(34));
    assert(link("parts" HOME "/f", "parts/vol0/second") == 0);
    closes(35);
    assert(writes("/vol0/second", 0, 0) == 0 && !asks(35) && unlink("parts/vol0/second") == 0);

    /* The program writes while it ends. Then it stands still. Another guest or the desktop is wrong at
     * any time. */
    assert(mark(MARK_WATCH, HOME, 40, 5) == 0 && writes(HOME "/f", BASE, 5) == 0);
    assert(mark(MARK_KEEP, HOME, 40, 0) == 0 && asks(40) && writes(HOME "/f", BASE, 5) == 0 && !asks(40));
    for (uint16_t other = 0; other < 7; other += 6) {
        assert(mark(MARK_WATCH, HOME, 41, 5) == 0 && writes(HOME "/f", BASE, other) == 0);
        assert(mark(MARK_KEEP, HOME, 41, 0) == -ENOENT && !asks(41));
    }
    assert(mark(MARK_KEEP, HOME, 42, 0) < 0 && mark(MARK_WATCH, "/vol0/none", 42, 5) < 0);
    assert(mark(9, HOME, 42, 5) < 0 && mark(MARK_WATCH, HOME, 42, 0) < 0 && g_marks.count == 0);

    /* Two programs with one folder keep both marks. A mark that is used up leaves the disk. */
    closes(50);
    closes(51);
    assert(asks(50) && asks(51) && mark(MARK_FORGET, HOME, 50, 0) == 0 && !asks(50) && asks(51));
    assert(!strstr(on_disk.text, "0000000000000032") && mark(MARK_FORGET, HOME, 51, 0) == 0 && on_disk.len == 0);

    /* The disk does not take the lost mark: the change must not happen. The other disk still works. */
    char second[256];
    assert(mkdir("parts/vol1", 0755) == 0 && snprintf(second, sizeof(second), "%s", part->root) > 0);
    second[strlen(second) - 1] = '1';
    strcpy(g_parts[1].root, second);
    strcpy(g_parts[1].fs, "btrfs");
    g_parts[1].rw = 1;
    g_part_count = 2;
    assert(host(OP_CREATE, "/vol1/f") == 0);
    closes(52);
    on_disk.error = EIO;
    assert(asks(52) && writes("/vol1/f", 0, 0) == 0);
    assert(writes(HOME "/f", 0, 0) == -EIO && writes(HOME "/f", BASE, 5) == -EIO && on_disk.len > 0);
    assert(writes("/vol1/f", 0, 0) == 0);
    on_disk.error = 0;
    assert(writes(HOME "/f", 0, 0) == 0 && on_disk.len == 0);
    g_part_count = 1;

    /* An eject and the next mount. Only the last mount of this service counts. */
    g_marks.count = 0;
    closes(60);
    struct mount_stamp before = part->stamp;
    part->stamp = (struct mount_stamp){2000, 1, 4};
    g_marks.count = 0;
    load_marks(0, &before, 0);
    assert(asks(60) && strncmp(on_disk.text, "1 2000 1 4\n", 11) == 0);
    g_marks.count = 0;
    load_marks(0, &before, 1);
    assert(!asks(60) && on_disk.len == 0);
    closes(61);
    g_marks.count = 0;
    load_marks(0, NULL, 1);
    assert(!asks(61) && on_disk.len == 0);

    /* Without a stamp the mark lives until the eject. FAT gets none. */
    strcpy(part->fs, "btrfs");
    part->marked = part->stamped = 0;
    assert(mark(MARK_WATCH, HOME, 70, 5) == 0 && mark(MARK_KEEP, HOME, 70, 0) == 0 && asks(70) && on_disk.len == 0);
    assert(writes(HOME "/f", 0, 0) == 0 && !asks(70) && mark(MARK_ASK, HOME, 70, 0) == -ENOENT);
    /* The desktop writes disk files in these folders past the service. FAT volumes too. */
    assert(host(OP_MKDIR, "/vol0/cranos") == 0 && host(OP_MKDIR, "/vol0/cranos/homes") == 0);
    assert(host(OP_MKDIR, "/vol0/cranos/homes/a") == 0 && mark(MARK_WATCH, "/vol0/cranos/homes/a", 71, 5) == 0);
    assert(mark(MARK_WATCH, "/vol0/cranos/homes", 71, 5) == -EOPNOTSUPP);
    assert(mark(MARK_WATCH, "/vol0/cranos", 71, 5) == -EOPNOTSUPP && mark(MARK_WATCH, "/vol0", 71, 5) == -EOPNOTSUPP);
    strcpy(part->fs, "vfat");
    assert(mark(MARK_WATCH, HOME, 71, 5) == -EOPNOTSUPP && mark(MARK_FORGET, HOME, 71, 0) == 0);

    /* NTFS finds the home under another spelling. This test gives the folder another name behind the
     * service. The path of the mark misses such a change, and only the number of the folder tells it. */
    const uint32_t below = strlen(SPELLING);
    for (int exact = 1; exact >= 0; exact--) {
        strcpy(part->fs, exact ? "btrfs" : "ntfs3");
        part->marked = !exact;
        for (uint32_t base = 0; base <= below; base += below) {
            closes(80);
            assert(rename("parts" HOME, "parts" SPELLING) == 0);
            assert(writes(SPELLING "/deep/f", base, 0) == 0 && rename("parts" SPELLING, "parts" HOME) == 0);
            assert(asks(80) == exact);
        }
        /* A folder above gets another name through another spelling. */
        closes(81);
        assert(rename("parts/vol0/homes", "parts/vol0/HOMES") == 0);
        assert(renames("/vol0/HOMES", 0, "/vol0/moved", 0) == 0);
        assert(rename("parts/vol0/moved", "parts/vol0/homes") == 0 && asks(81) == exact);
    }
    /* On NTFS too, the last changes of the program itself are fine, and a neighbour changes nothing. */
    closes(82);
    assert(writes("/vol0/homes/app2/f", near, 6) == 0 && host(OP_CREATE, "/vol0/homes/new") == 0 && asks(82));
    assert(host(OP_MKDIR, HOME) == -EEXIST && asks(82));
    assert(host(OP_CREATE, HOME "/new") == 0 && !asks(82));
    assert(mark(MARK_WATCH, HOME, 83, 5) == 0 && writes(HOME "/f", BASE, 5) == 0);
    assert(mark(MARK_KEEP, HOME, 83, 0) == 0 && asks(83) && writes(HOME "/f", BASE, 5) == 0 && !asks(83));
    /* A home below too many folders gets no mark. A change there removes all marks of the volume. */
    char deep[16 + 2 * MAX_WAY] = "/vol0";
    for (int i = 0; i < MAX_WAY; i++) {
        strcat(deep, "/d");
        assert(host(OP_MKDIR, deep) == 0);
    }
    closes(84);
    assert(mark(MARK_WATCH, deep, 85, 6) == -ENAMETOOLONG && asks(84));
    strcat(deep, "/f");
    assert(host(OP_CREATE, deep) == 0 && !asks(84));
    part->rw = 0;
    assert(mark(MARK_WATCH, HOME, 71, 5) == -EROFS && g_marks.count == 0);
    g_part_count = 0;

    /* The superblock of an ext4 file system. */
    uint8_t image[2048] = {0};
    wr_u16(image + 1024 + 0x38, 0xEF53);
    wr_u32(image + 1024 + 0x2C, 0xFFFFFFFE);
    image[1024 + 0x275] = 1;
    wr_u16(image + 1024 + 0x34, 7);
    wr_u32(image + 1024 + 0x40, 99);
    FILE *f = fopen("image", "w");
    assert(f && fwrite(image, 1, sizeof(image), f) == sizeof(image) && fclose(f) == 0);
    struct mount_stamp stamp;
    int clean, journal = 1;
    assert(read_stamp("image", &stamp, &clean, &journal) && !journal && stamp.mounted == 0x1FFFFFFFEULL && stamp.checked == 99 && stamp.mounts == 7);
    /* The state, and the feature of a journal that somebody has to read first. */
    const struct { uint16_t state; uint32_t features; int clean; } states[] = {
        {1, 0x2C2, 1}, {1, 0x2C6, 0}, {0, 0x2C2, 0}, {3, 0x2C2, 0}, {5, 0x2C2, 1},
    };
    for (size_t i = 0; i < sizeof(states) / sizeof(states[0]); i++) {
        int fd = open("image", O_WRONLY);
        uint8_t field[4];
        wr_u16(field, states[i].state);
        assert(fd >= 0 && pwrite(fd, field, 2, 1024 + 0x3A) == 2);
        wr_u32(field, states[i].features);
        assert(pwrite(fd, field, 4, 1024 + 0x60) == 4 && close(fd) == 0);
        assert(read_stamp("image", &stamp, &clean, &journal) && clean == states[i].clean && !journal);
    }
    /* The other features of a volume from mkfs.ext4. */
    const struct { uint32_t features; int journal; } kinds[] = {{0x3C, 1}, {0x38, 0}, {0x4, 1}};
    for (size_t i = 0; i < sizeof(kinds) / sizeof(kinds[0]); i++) {
        int fd = open("image", O_WRONLY);
        uint8_t field[4];
        wr_u32(field, kinds[i].features);
        assert(fd >= 0 && pwrite(fd, field, 4, 1024 + 0x5C) == 4 && close(fd) == 0);
        assert(read_stamp("image", &stamp, &clean, &journal) && journal == kinds[i].journal);
    }
    assert(truncate("image", 2047) == 0 && !read_stamp("image", &stamp, &clean, &journal)
           && !read_stamp("none", &stamp, &clean, &journal));
    printf("PASS a change of the home removes the mark of a saved program\n");
}

static void finish(void) {
    while (work_on_sums()) {}
}

/* The next start of the service, after another system used the volume. NTFS has no stamp. */
static void comes_back(int clean) {
    static struct mount_stamp stamp = {5000, 1, 10};
    int ntfs = has_spellings(g_parts[0].fs);
    g_marks = (struct marks){0};
    sum_end(&g_sum);
    stamp.mounts++;
    if (!ntfs) g_parts[0].stamp = stamp;
    stamp.mounts++;
    load_marks(0, ntfs ? NULL : &stamp, clean);
}

/* What another system can do in the home. */
static void keeps_time(void) {
    struct stat st;
    assert(stat("parts" HOME "/sub/file", &st) == 0);
    put("parts" HOME "/sub/file", "BBBB");
    const struct timespec times[] = {st.st_atim, st.st_mtim};
    assert(utimensat(AT_FDCWD, "parts" HOME "/sub/file", times, 0) == 0);
}
static void adds_file(void) { put("parts" HOME "/sub/new", ""); }
static void adds_folder(void) { assert(mkdir("parts" HOME "/sub/folder", 0755) == 0); }
static void deletes_file(void) { assert(unlink("parts" HOME "/sub/new") == 0); }
static void deletes_folder(void) { assert(rmdir("parts" HOME "/sub/folder") == 0); }
static void renames_folder(void) { assert(rename("parts" HOME "/sub", "parts" HOME "/sub2") == 0); }
static void renames_back(void) { assert(rename("parts" HOME "/sub2", "parts" HOME "/sub") == 0); }
static void changes_mode(void) { assert(chmod("parts" HOME "/sub", 0700) == 0); }
static void moves_link(void) {
    assert(unlink("parts" HOME "/link") == 0 && symlink("sub/2", "parts" HOME "/link") == 0);
}
static void copies_home(void) {
    assert(system("mv parts" HOME " parts/vol0/homes/old && cp -a parts/vol0/homes/old parts" HOME) == 0);
    assert(system("rm -r parts/vol0/homes/old") == 0);
}

static void test_sums(const char *fs) {
    int ntfs = has_spellings(fs);
    strcpy(g_parts[0].fs, fs);
    g_part_count = 1;
    g_parts[0].rw = g_parts[0].marked = 1;
    g_parts[0].stamped = !ntfs;
    g_parts[0].stamp = (struct mount_stamp){0};
    g_marks = (struct marks){0};
    assert(mkdir("parts" HOME "/sub", 0755) == 0 && symlink("sub/1", "parts" HOME "/link") == 0);
    put("parts" HOME "/sub/file", "AAAA");
    for (int i = 0; i < 3 * SUM_ENTRIES; i++) {
        char name[64];
        snprintf(name, sizeof(name), "parts" HOME "/sub/%d", i);
        put(name, "x");
    }

    /* Without a change the program continues, at the first question of an older desktop too. The sum counts
     * for more than one start. */
    closes(100);
    finish();
    for (int i = 0; i < 3; i++) {
        comes_back(1);
        assert(g_marks.count == 1 && question(100) == -EAGAIN);
        int steps = 0;
        if (i == 1) assert(asks(100));
        else while (question(100) == -EAGAIN) assert(work_on_sums() && ++steps < 100);
        assert(i == 1 || steps > 3);
        /* The answer tells the time and the number of entries once. */
        assert(rd_u64(buf + 8) > 0 && rd_u32(buf + 16) >= 3 * SUM_ENTRIES);
        assert(question(100) == 0 && rd_u32(buf + 16) == 0 && !work_on_sums());
    }
    /* A file that came and went is no change. A neighbour is none. */
    comes_back(1);
    adds_file();
    deletes_file();
    put("parts/vol0/homes/app2/f", "other");
    assert(asks(100) && mark(MARK_FORGET, HOME, 100, 0) == 0);

    /* Every change by another system. The next close starts from the changed home. */
    void (*const changes[])(void) = {keeps_time, adds_file, deletes_file, adds_folder, deletes_folder, renames_folder,
                                     renames_back, changes_mode, moves_link, copies_home};
    for (size_t i = 0; i < sizeof(changes) / sizeof(changes[0]); i++) {
        for (int waits = 0; waits < 2; waits++) {
            /* The second time there is no change. */
            closes(110);
            finish();
            /* An older kernel changes the time of a file only every few milliseconds. */
            usleep(20000);
            if (waits == 0) changes[i]();
            comes_back(1);
            if (waits == 1) finish();
            assert(question(110) == (waits ? 0 : -EAGAIN) && mark(MARK_ASK, HOME, 110, 0) == (waits ? 0 : -ENOENT));
            assert((on_disk.len > 0) == waits);
            assert(mark(MARK_FORGET, HOME, 110, 0) == 0);
        }
    }

    /* The other system lost its power, so its change times can be old. */
    closes(120);
    finish();
    comes_back(0);
    assert(question(120) == -ESTALE && on_disk.len == 0);

    /* The power goes away before the sum is ready. */
    closes(121);
    assert(work_on_sums() && work_on_sums() && g_sum.home >= 0);
    comes_back(1);
    assert(question(121) == -ESTALE && on_disk.len == 0);

    /* A change by CranOS stops the work on the sum: by the desktop, and by another program. */
    for (uint16_t other = 0; other < 7; other += 6) {
        closes(122);
        assert(work_on_sums() && work_on_sums() && g_sum.home >= 0);
        assert(writes(HOME "/sub/file", BASE, other) == 0 && on_disk.len == 0);
        assert(!work_on_sums() && g_sum.home < 0 && on_disk.len == 0 && question(122) == -ENOENT);
        comes_back(1);
        assert(question(122) == -ESTALE);
    }
    /* The same after the sum and before the proof. */
    closes(123);
    finish();
    comes_back(1);
    assert(work_on_sums() && writes(HOME "/sub/file", 0, 0) == 0 && on_disk.len == 0);
    assert(question(123) == -ENOENT && !work_on_sums());

    /* A second start before the proof. The mark stays open. */
    closes(124);
    finish();
    comes_back(1);
    comes_back(1);
    assert(question(124) == -EAGAIN && asks(124));

    /* An eject gives the last sum its time. */
    closes(125);
    struct mounted_part part = g_parts[0];
    char failed[64];
    (void)sync_and_unmount_all(failed, sizeof(failed));
    g_parts[0] = part;
    g_part_count = 1;
    comes_back(1);
    assert(question(125) == -EAGAIN && asks(125) && mark(MARK_FORGET, HOME, 125, 0) == 0);

    /* The program that waits comes first. */
    closes(126);
    closes(127);
    finish();
    comes_back(1);
    assert(question(127) == -EAGAIN && work_on_sums() && g_sum_number == 127);
    while (question(127) == -EAGAIN) assert(work_on_sums());
    assert(question(127) == 0 && question(126) == -EAGAIN && asks(126));

    /* A service from before the sums left a text without them. */
    closes(128);
    comes_back(1);
    assert(question(128) == -ESTALE);

    /* A folder that this service cannot read. Root can read each one. */
    if (geteuid() != 0) {
        closes(129);
        assert(chmod("parts" HOME "/sub", 0) == 0);
        finish();
        assert(question(129) == 0 && !work_on_sums());
        comes_back(1);
        assert(question(129) == -ESTALE && chmod("parts" HOME "/sub", 0755) == 0);
        closes(130);
        finish();
        assert(chmod("parts" HOME "/sub", 0) == 0);
        comes_back(1);
        assert(mark(MARK_ASK, HOME, 130, 0) == -ESTALE && chmod("parts" HOME "/sub", 0755) == 0);
    }
    assert(system("rm -r parts" HOME "/sub parts" HOME "/link") == 0);
    g_marks = (struct marks){0};
    finish();
    g_part_count = 0;
    on_disk.len = 0;
    printf("PASS a home on %s has a sum\n", fs);
}

static struct {
    struct fiemap_extent list[100];
    uint32_t count;
    uint64_t pages, changed, leaving, known, hidden;
    int flags, no_flags, remounts;
} told;
static int tell_attributes(int fd, const char *name, int flags, unsigned mask, struct statx *out) {
    if (*name != '\0') return (statx)(fd, name, flags, mask, out);
    assert(fd >= 0 && flags == AT_EMPTY_PATH && mask == STATX_TYPE);
    out->stx_attributes_mask = told.known;
    out->stx_attributes = told.hidden;
    return 0;
}
static int tell_blocks(int fd, unsigned long request, void *map) {
    if (request == FS_IOC_GETFLAGS && told.no_flags) {
        errno = told.no_flags;
        return -1;
    }
    if (request == FS_IOC_GETFLAGS) {
        *(int *)map = told.flags;
        return 0;
    }
    struct fiemap *out = map;
    assert(fd >= 0 && request == FS_IOC_FIEMAP && out->fm_flags == FIEMAP_FLAG_SYNC);
    for (uint32_t i = 0; i < told.count && out->fm_mapped_extents < out->fm_extent_count; i++) {
        const struct fiemap_extent *e = &told.list[i];
        if (e->fe_logical + e->fe_length > out->fm_start && e->fe_logical < out->fm_start + out->fm_length)
            out->fm_extents[out->fm_mapped_extents++] = *e;
    }
    return 0;
}
static long tell_pages(int fd, ...) {
    va_list args;
    va_start(args, fd);
    uint64_t *range = va_arg(args, uint64_t *), *pages = va_arg(args, uint64_t *);
    va_end(args);
    assert(fd >= 0 && range[0] == 0 && range[1] == 0);
    pages[0] = told.pages;
    pages[1] = told.changed;
    pages[2] = told.leaving;
    return 0;
}
static struct { int calls, error; char from[300], to[96]; unsigned long flags; } late;
static int note_mount(const char *from, const char *to, const char *fs, unsigned long flags, const void *data) {
    if (from) {
        late.calls++;
        late.flags = flags;
        snprintf(late.from, sizeof(late.from), "%s", from);
        snprintf(late.to, sizeof(late.to), "%s", to);
        errno = late.error;
        return late.error ? -1 : 0;
    }
    assert(!from && !fs && !data && strcmp(to, "parts/vol0") == 0);
    assert((flags & (MS_REMOUNT | MS_RDONLY)) == (MS_REMOUNT | MS_RDONLY));
    told.remounts++;
    return 0;
}

#define IMAGE "/vol0/cranos/homes/one.img"
#define KIB4 4096ULL
static int claims(uint32_t step, const char *path, uint64_t bytes, const uint64_t *used, size_t used_len) {
    size_t len = strlen(path);
    memset(buf, 0, 8192);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, OP_CLAIM_FILE);
    wr_u64(buf + 8, bytes);
    wr_u32(buf + 16, step);
    wr_u32(buf + 20, (uint32_t)(len + used_len));
    wr_u32(buf + 24, (uint32_t)len);
    memcpy(buf + VFS_HEADER_BYTES, path, len);
    if (used_len) memcpy(buf + VFS_HEADER_BYTES + len, used, used_len);
    handle_rpc(buf);
    return (int16_t)rd_u16(buf + 6);
}
static int claims_image(void) { return claims(CLAIM_TAKE, IMAGE, 3 * KIB4, NULL, 0); }

/* Every request that reads, changes or moves the file `path`. */
static void refuses(const char *path, uint32_t base) {
    const uint16_t ops[] = {OP_READ, OP_CREATE, OP_TRUNCATE, OP_CHMOD};
    for (size_t i = 0; i < sizeof(ops) / sizeof(ops[0]); i++) assert(send(ops[i], base, path, NULL, 0, 0600) == -EBUSY);
    assert(send(OP_WRITE, base, path, "x", 1, 0) == -EBUSY);
    assert(send(OP_FALLOCATE, base, path, "\10\0\0\0\0\0\0\0", 8, 0) == -EBUSY);
}

/* The image of a program. It has a hole at the start, blocks without data in the middle and a hole at the end. */
static void test_claims_for_reading(void) {
    const uint64_t blocks[] = {CLAIM_HOLE, KIB4, 8 * KIB4, KIB4, CLAIM_HOLE, 2 * KIB4, 20 * KIB4, KIB4, CLAIM_HOLE, 2 * KIB4};
    const uint64_t bytes = 7 * KIB4;
    g_claim_count = 0;
    g_part_count = g_parts[0].rw = 1;
    assert(truncate("parts" IMAGE, (off_t)bytes) == 0);
    told.list[0] = (struct fiemap_extent){.fe_logical = KIB4, .fe_physical = 8 * KIB4, .fe_length = KIB4};
    told.list[1] = (struct fiemap_extent){.fe_logical = 2 * KIB4, .fe_physical = 9 * KIB4, .fe_length = KIB4,
                                          .fe_flags = FIEMAP_EXTENT_UNWRITTEN};
    told.list[2] = (struct fiemap_extent){.fe_logical = 4 * KIB4, .fe_physical = 20 * KIB4, .fe_length = KIB4,
                                          .fe_flags = FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_MERGED};
    told.count = 3;
    /* Other programs of the service can have the file in memory. */
    told.pages = 5;
    assert(claims(CLAIM_TAKE, IMAGE, bytes, NULL, 0) == -EBUSY);
    assert(claims(CLAIM_READ, IMAGE, bytes, NULL, 0) == 0 && rd_u32(buf + 20) == sizeof(blocks) && g_claim_count == 1);
    assert(memcmp(buf + VFS_HEADER_BYTES, blocks, sizeof(blocks)) == 0);
    assert(claims(CLAIM_READ, IMAGE, bytes, NULL, 0) == 0 && g_claim_count == 1);

    /* Everybody can read the file, and nobody can change it. */
    assert(host(OP_READ, IMAGE) == 0 && host(OP_STAT, IMAGE) == 0);
    assert(writes(IMAGE, 0, 0) == -EBUSY && host(OP_CREATE, IMAGE) == -EBUSY && host(OP_TRUNCATE, IMAGE) == -EBUSY);
    assert(host(OP_UNLINK, IMAGE) == -EBUSY && host(OP_CHMOD, IMAGE) == -EBUSY && host(OP_UTIMENS, IMAGE) == -EBUSY);
    assert(renames(IMAGE, 0, "/vol0/new.img", 0) == -EBUSY && renames("/vol0/cranos", 0, "/vol0/old", 0) == -EBUSY);
    assert(renames("/vol0/cranos/homes/one", 0, IMAGE, 0) == -EBUSY);

    /* A writer and a reader never share a file. Each release belongs to one kind of claim. */
    told.pages = 0;
    assert(claims(CLAIM_LEAVE, IMAGE, 0, NULL, 0) == 0 && g_claim_count == 1);
    assert(claims(CLAIM_LEAVE_READ, IMAGE, 0, NULL, 0) == 0 && g_claim_count == 0 && host(OP_CHMOD, IMAGE) == 0);
    assert(claims(CLAIM_TAKE, IMAGE, bytes, NULL, 0) == -EINVAL);
    told.list[0].fe_logical = 0;
    assert(claims(CLAIM_TAKE, IMAGE, KIB4, NULL, 0) == 0 && claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EBUSY);
    assert(claims(CLAIM_LEAVE_READ, IMAGE, 0, NULL, 0) == 0 && g_claim_count == 1 && host(OP_READ, IMAGE) == -EBUSY);
    assert(claims(CLAIM_LEAVE, IMAGE, 0, NULL, 0) == 0 && g_claim_count == 0);

    /* The file system still writes the file. */
    told.changed = 1;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EBUSY);
    told.changed = 0;
    told.leaving = 1;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EBUSY);
    told.leaving = 0;
    told.flags = FS_JOURNAL_DATA_FL;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EINVAL);
    told.flags = FS_EXTENT_FL;

    /* NTFS has no such flags. Its driver tells of a file whose blocks do not hold the bytes. */
    const uint64_t packed = STATX_ATTR_COMPRESSED | STATX_ATTR_ENCRYPTED;
    strcpy(g_parts[0].fs, "ntfs3");
    told.no_flags = ENOTTY;
    told.known = packed;
    assert(claims(CLAIM_TAKE, IMAGE, KIB4, NULL, 0) == -EROFS);
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == 0 && claims(CLAIM_LEAVE_READ, IMAGE, 0, NULL, 0) == 0);
    told.hidden = STATX_ATTR_COMPRESSED;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EINVAL);
    told.hidden = STATX_ATTR_ENCRYPTED;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EINVAL);
    told.hidden = 0;
    told.known = STATX_ATTR_COMPRESSED;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EINVAL);
    told.known = packed;
    told.no_flags = EIO;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EINVAL);
    told.no_flags = 0;
    strcpy(g_parts[0].fs, "xfs");
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EOPNOTSUPP);
    strcpy(g_parts[0].fs, "ext4");

    /* These parts have another place or no place of their own. */
    const uint32_t flags[] = {FIEMAP_EXTENT_SHARED, FIEMAP_EXTENT_DELALLOC, FIEMAP_EXTENT_NOT_ALIGNED,
                              FIEMAP_EXTENT_ENCODED, FIEMAP_EXTENT_UNKNOWN, FIEMAP_EXTENT_DATA_INLINE};
    for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); i++) {
        told.list[0].fe_flags = flags[i];
        assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EINVAL);
    }
    told.list[0].fe_flags = 0;
    g_parts[0].rw = 0;
    assert(claims(CLAIM_READ, IMAGE, KIB4, NULL, 0) == -EROFS);
    g_parts[0].rw = 1;
    assert(claims(CLAIM_READ, "/vol0/none", KIB4, NULL, 0) == -ENOENT);
    assert(claims(CLAIM_READ, IMAGE, 8 * KIB4, NULL, 0) == -EINVAL && g_claim_count == 0);

    /* A file without data, and a full table. */
    told.count = 0;
    assert(claims(CLAIM_READ, IMAGE, bytes, NULL, 0) == 0 && rd_u32(buf + 20) == 16);
    assert(claims(CLAIM_LEAVE_READ, IMAGE, 0, NULL, 0) == 0);
    memset(g_claims, 0, sizeof(g_claims));
    g_claim_count = MAX_CLAIMS;
    assert(claims(CLAIM_READ, IMAGE, bytes, NULL, 0) == -ENOSPC);
    g_claim_count = 0;
    assert(claims(CLAIM_READ, IMAGE, bytes, NULL, 0) == 0 && g_claim_count == 1);
    g_part_count = 0;
    printf("PASS the image of a program keeps its blocks and stays readable\n");
}

static void test_claims(void) {
    const uint64_t blocks[] = {2 * KIB4, 2 * KIB4, 10 * KIB4, KIB4};
    struct stat before, after;
    char text[3 * KIB4 + 1];
    memset(text, 'a', sizeof(text) - 1);
    text[sizeof(text) - 1] = '\0';
    g_part_count = 1;
    g_parts[0].rw = g_parts[0].marked = g_parts[0].stamped = 1;
    strcpy(g_parts[0].fs, "ext4");
    assert(host(OP_STAT, "/vol0/cranos/homes") == 0);
    put("parts" IMAGE, text);
    put("parts/vol0/cranos/homes/two.img", "two");
    assert(stat("parts" IMAGE, &before) == 0);

    /* Two parts lie beside each other. The desktop gets them as one part. */
    told.count = 3;
    for (uint64_t i = 0; i < 3; i++)
        told.list[i] = (struct fiemap_extent){.fe_logical = i * KIB4, .fe_physical = (i < 2 ? 2 + i : 10) * KIB4,
                                              .fe_length = KIB4, .fe_flags = i == 2 ? FIEMAP_EXTENT_LAST : 0};
    assert(claims_image() == 0 && rd_u32(buf + 20) == sizeof(blocks) && g_claim_count == 1);
    assert(memcmp(buf + VFS_HEADER_BYTES, blocks, sizeof(blocks)) == 0 && claims_image() == 0 && g_claim_count == 1);
    assert(claims(CLAIM_TAKE, IMAGE, 2 * KIB4, NULL, 0) == 0 && rd_u32(buf + 20) == 16 && g_claim_count == 1);

    /* The file under its own name, under a second name and through a link. A guest has a folder above. */
    assert(link("parts" IMAGE, "parts/vol0/second.img") == 0 && symlink("cranos/homes/one.img", "parts/vol0/way.img") == 0);
    refuses(IMAGE, 0);
    refuses(IMAGE, strlen("/vol0"));
    refuses("/vol0/second.img", 0);
    refuses("/vol0/second.img", strlen("/vol0"));
    refuses("/vol0/way.img", 0);
    assert(host(OP_UNLINK, IMAGE) == -EBUSY && host(OP_UTIMENS, IMAGE) == -EBUSY);
    assert(host(OP_UNLINK, "/vol0/second.img") == -EBUSY && host(OP_UTIMENS, "/vol0/second.img") == -EBUSY);
    assert(renames(IMAGE, 0, "/vol0/new.img", 0) == -EBUSY);
    assert(renames("/vol0/cranos/homes/two.img", 0, IMAGE, 0) == -EBUSY);
    assert(send(OP_RENAME, 0, "/vol0/homes/app2", IMAGE, strlen(IMAGE), RENAME_EXCHANGE) == -EBUSY);
    assert(renames("/vol0/cranos/homes", 0, "/vol0/cranos/old", 0) == -EBUSY);
    assert(renames("/vol0/cranos", 0, "/vol0/old", 0) == -EBUSY);
    assert(send(OP_RENAME, 0, "/vol0/homes", "/vol0/cranos", 12, RENAME_EXCHANGE) == -EBUSY);

    /* Everything beside the file works as before. */
    assert(host(OP_STAT, IMAGE) == 0 && rd_u64(buf + 8) == 3 * KIB4 && host(OP_READDIR, "/vol0/cranos/homes") == 0);
    assert(host(OP_FSYNC, IMAGE) == 0 && host(OP_MKDIR, "/vol0/cranos/homes") == -EEXIST);
    assert(host(OP_UNLINK, "/vol0/way.img") == 0 && host(OP_READ, "/vol0/cranos/homes/two.img") == 0 && reply_is("two"));
    assert(writes("/vol0/cranos/homes/two.img", 0, 0) == 0);
    assert(renames("/vol0/cranos/homes/two.img", 0, "/vol0/cranos/homes/one", 0) == 0);
    assert(renames("/vol0/homes/app2", 0, "/vol0/homes/app4", 0) == 0 && renames("/vol0/homes/app4", 0, "/vol0/homes/app2", 0) == 0);
    assert(stat("parts" IMAGE, &after) == 0 && holds("parts/vol0/cranos/homes/one", "xwo"));
    assert(before.st_ino == after.st_ino && before.st_mode == after.st_mode && before.st_size == after.st_size);
    assert(before.st_mtime == after.st_mtime);

    /* A refused request changes nothing, so the program of this home can still continue. */
    assert(link("parts" IMAGE, "parts" HOME "/image") == 0);
    closes(50);
    refuses(HOME "/image", 0);
    refuses(HOME "/image", BASE);
    assert(asks(50) && unlink("parts" HOME "/image") == 0);

    /* The release ends the protection. */
    assert(claims(0, IMAGE, 0, NULL, 0) == 0 && g_claim_count == 0);
    assert(host(OP_READ, IMAGE) == 0 && writes("/vol0/second.img", 0, 0) == 0);

    /* Files with moving blocks or with none. */
    struct fiemap_extent good = told.list[1];
    const uint32_t flags[] = {FIEMAP_EXTENT_UNWRITTEN, FIEMAP_EXTENT_SHARED, FIEMAP_EXTENT_DELALLOC,
                              FIEMAP_EXTENT_NOT_ALIGNED, FIEMAP_EXTENT_ENCODED, FIEMAP_EXTENT_UNKNOWN};
    for (size_t i = 0; i < sizeof(flags) / sizeof(flags[0]); i++) {
        told.list[1].fe_flags = flags[i];
        assert(claims_image() == -EINVAL);
    }
    told.list[1] = good;
    told.list[1].fe_logical++;
    assert(claims_image() == -EINVAL);
    told.list[1] = good;
    told.count = 2;
    assert(claims_image() == -EINVAL);
    told.count = 3;
    assert(claims(CLAIM_TAKE, IMAGE, 4 * KIB4, NULL, 0) == -EINVAL && claims(CLAIM_TAKE, IMAGE, 0, NULL, 0) == -EINVAL);
    assert(claims(CLAIM_TAKE, "/vol0/cranos", KIB4, NULL, 0) == -EINVAL);
    assert(claims(CLAIM_TAKE, "/vol0/none", KIB4, NULL, 0) == -ENOENT);
    told.flags = FS_JOURNAL_DATA_FL;
    assert(claims_image() == -EINVAL);
    told.flags = FS_EXTENT_FL;
    told.pages = 1;
    assert(claims_image() == -EBUSY);
    told.pages = 0;
    g_parts[0].rw = 0;
    assert(claims_image() == -EROFS);
    g_parts[0].rw = 1;
    strcpy(g_parts[0].fs, "btrfs");
    assert(claims_image() == -EROFS);
    strcpy(g_parts[0].fs, "ext4");
    assert(g_claim_count == 0);

    /* A file in many parts needs more than one call. */
    uint64_t many = sizeof(told.list) / sizeof(told.list[0]);
    assert(truncate("parts" IMAGE, (off_t)(many * KIB4)) == 0);
    for (uint64_t i = 0; i < many; i++)
        told.list[i] = (struct fiemap_extent){.fe_logical = i * KIB4, .fe_physical = 2 * i * KIB4, .fe_length = KIB4};
    told.count = (uint32_t)many;
    assert(claims(CLAIM_TAKE, IMAGE, many * KIB4, NULL, 0) == 0 && rd_u32(buf + 20) == many * 16);
    for (uint64_t i = 0; i < many; i++) assert(rd_u64(buf + VFS_HEADER_BYTES + 16 * i) == 2 * i * KIB4);

    /* After a start of the service the desktop tells the blocks in use. Only the same ones are right. */
    const uint64_t used[] = {0, KIB4, 2 * KIB4, KIB4}, wrong[] = {0, KIB4, 3 * KIB4, KIB4};
    g_claim_count = 0;
    assert(claims(CLAIM_TAKE, IMAGE, 2 * KIB4, used, sizeof(used)) == 0 && g_claim_count == 1 && told.remounts == 0);
    assert(claims(CLAIM_TAKE, IMAGE, 2 * KIB4, wrong, sizeof(wrong)) == -EIO && told.remounts == 1 && !g_parts[0].rw);
    g_parts[0].rw = 1;
    assert(claims(CLAIM_TAKE, IMAGE, KIB4, used, sizeof(used)) == -EIO && told.remounts == 2);
    g_parts[0].rw = 1;
    assert(claims(CLAIM_TAKE, "/vol0/none", KIB4, used, 16) == -EIO && told.remounts == 3);
    assert(send(OP_CLAIM_FILE, 0, "", "x", 1, CLAIM_TAKE) < 0);
    g_part_count = 0;
    g_marks.count = 0;
    refuses(IMAGE, 0);
    printf("PASS a file of the desktop keeps its blocks\n");
}

static struct { int calls, started, closed, error; } disk;
static int wait_for_disk(int fd) {
    struct stat st;
    assert(fstat(fd, &st) == 0 && S_ISDIR(st.st_mode));
    __atomic_add_fetch(&disk.calls, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&disk.started, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&disk.closed, __ATOMIC_SEQ_CST)) usleep(100);
    errno = disk.error;
    return disk.error ? -1 : 0;
}

static int syncs(const char *volume, uint64_t number) {
    size_t len = strlen(volume);
    memset(buf, 0, 8192);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, OP_SYNC_VOLUME);
    wr_u64(buf + 8, number);
    wr_u32(buf + 20, (uint32_t)len);
    memcpy(buf + VFS_HEADER_BYTES, volume, len);
    handle_rpc(buf);
    return (int16_t)rd_u16(buf + 6);
}
/* The desktop asks until the disk has everything. */
static int synced(const char *volume, uint64_t number) {
    int status;
    while ((status = syncs(volume, number)) == -EAGAIN) usleep(100);
    return status;
}
static void starts(const char *volume, uint64_t number) {
    disk.started = 0;
    disk.closed = 1;
    assert(syncs(volume, number) == -EAGAIN);
    while (!__atomic_load_n(&disk.started, __ATOMIC_SEQ_CST)) usleep(100);
}
static void opens(int error) {
    disk.error = error;
    __atomic_store_n(&disk.closed, 0, __ATOMIC_SEQ_CST);
}

static int opens_volume(const char *serial, uint32_t *rw) {
    size_t len = strlen(serial);
    memset(buf, 0, 8192);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, OP_OPEN_VOLUME);
    wr_u32(buf + 20, (uint32_t)len);
    memcpy(buf + VFS_HEADER_BYTES, serial, len);
    handle_rpc(buf);
    *rw = rd_u32(buf + 24);
    return (int16_t)rd_u16(buf + 6);
}

/* CranOS asks for the file cache. The look at the cache comes at once, and more requests make no more looks. */
static void test_give_cache(void) {
    int left;
    assert(sem_init(&g_look, 0, 0) == 0 && sem_init(&g_hurry, 0, 0) == 0);
    plan_look();
    assert(wait_for_look() == 0);
    for (int i = 0; i < 3; i++) {
        memset(buf, 0, VFS_HEADER_BYTES);
        wr_u32(buf, VFS2_MAGIC);
        wr_u16(buf + 4, OP_GIVE_CACHE);
        assert(handle_rpc(buf) == 0 && rd_u16(buf + 6) == 0);
        plan_look();
    }
    uint64_t began = now_ns();
    assert(wait_for_look() == 1 && now_ns() - began < 500000000);
    assert(sem_getvalue(&g_look, &left) == 0 && left == 0 && sem_getvalue(&g_hurry, &left) == 0 && left == 0);
    plan_look();
    assert(wait_for_look() == 0);
}

static int ask_for_cache(uint64_t how) {
    memset(buf, 0, VFS_HEADER_BYTES);
    wr_u32(buf, VFS2_MAGIC);
    wr_u16(buf + 4, OP_GIVE_CACHE);
    wr_u64(buf + 8, how);
    assert(handle_rpc(buf) == 0 && rd_u16(buf + 6) == 0);
    return follow_limit();
}

/* The cache gets a limit and loses it again. */
static void test_limit_cache(void) {
    const char *high = "groups/service/memory.high";
    char limit[32];
    snprintf(limit, sizeof(limit), "%lu\n", CACHE_LIMIT_MIB << 20);
    /* A Linux without groups. */
    assert(!has_groups());
    assert(mkdir("groups", 0755) == 0 && mkdir("groups/service", 0755) == 0);
    put(high, "");
    assert(!ask_for_cache(CACHE_LIMIT) && holds(high, ""));
    g_can_limit = has_groups();
    /* The mount fails. Then the service cannot enter the group. */
    late.error = ENODEV;
    assert(g_can_limit && !ask_for_cache(CACHE_ONCE) && holds(high, ""));
    late.error = 0;
    assert(!ask_for_cache(CACHE_ONCE) && holds(high, ""));
    put("groups/cgroup.subtree_control", "");
    put("groups/service/cgroup.procs", "");
    assert(ask_for_cache(CACHE_ONCE) && holds(high, limit));
    assert(holds("groups/cgroup.subtree_control", "+memory\n") && holds("groups/service/cgroup.procs", "0\n"));
    put(high, "");
    assert(!ask_for_cache(CACHE_LIMIT) && holds(high, ""));
    assert(!ask_for_cache(CACHE_GROWS) && holds(high, "max\n"));
    assert(ask_for_cache(CACHE_LIMIT) && holds(high, limit));
}

/* A disk gave no answer at the start of the service. It answers now. */
static void test_late_volume(void) {
    uint32_t rw = 9;
    memset(g_parts, 0, sizeof(g_parts));
    g_part_count = 0;
    assert(mkdir("serials", 0755) == 0 && mkdir("serials/vda", 0755) == 0 && mkdir("serials/vdb", 0755) == 0);
    put("serials/vda/serial", "p0:vol0:ext4:rw");
    put("serials/vdb/serial", "p1:vol1:ext4:rw");

    /* The disk still fails. The volume stays closed. */
    late.error = EIO;
    assert(opens_volume("p1:vol1:ext4:rw", &rw) == -EIO && rw == 0 && g_part_count == 0 && late.calls > 1);
    late.error = 0;
    late.calls = 0;
    assert(opens_volume("p1:vol1:ext4:rw", &rw) == 0 && rw == 1 && g_part_count == 1 && late.calls == 1);
    assert(strcmp(late.from, "/dev/vdb") == 0 && strcmp(late.to, "parts/vol1") == 0 && !(late.flags & MS_RDONLY));
    assert(strcmp(g_parts[0].vol, "vol1") == 0);
    /* The desktop did not get the answer. */
    assert(opens_volume("p1:vol1:ext4:rw", &rw) == 0 && rw == 1 && g_part_count == 1 && late.calls == 1);

    /* A Linux sleeps there. The disk of the guest still has the old text. */
    assert(opens_volume("p0:vol0:ext4:ro", &rw) == 0 && rw == 0 && g_part_count == 2);
    assert(strcmp(late.from, "/dev/vda") == 0 && (late.flags & MS_RDONLY));

    const char *wrong[] = {"", "p", "p2:vol2:ext4:rw", "p0:vol2:ext4:rw", "p0:vol2",
                           "p0:a-volume-with-a-name-that-is-longer-than-the-text-of-a-disk:ext4:rw"};
    for (size_t i = 0; i < sizeof(wrong) / sizeof(wrong[0]); i++) assert(opens_volume(wrong[i], &rw) < 0 && rw == 0);
    assert(g_part_count == 2);
}

/* A program ended. The disk gets its files while the other programs work on. */
static void test_volume_sync(void) {
    const char *names[] = {"vol0", "vol1"};
    memset(g_parts, 0, sizeof(g_parts));
    g_part_count = 2;
    assert(mkdir("parts/vol1", 0755) == 0 || errno == EEXIST);
    for (int i = 0; i < 2; i++) {
        struct mounted_part *part = &g_parts[i];
        strcpy(part->vol, names[i]);
        strcpy(part->fs, "ext4");
        snprintf(part->mp, sizeof(part->mp), "parts/%s", names[i]);
        char *root = realpath(part->mp, NULL);
        assert(root && snprintf(part->root, sizeof(part->root), "%s", root) < (int)sizeof(part->root));
        free(root);
        part->rw = 1;
    }
    /* A closed program keeps its memory. The end of another one leaves its mark there. */
    assert(mark(MARK_WATCH, HOME, 7, 5) == 0 && mark(MARK_KEEP, HOME, 7, 0) == 0);
    disk.calls = 0;

    starts("/vol0", 1);
    assert(syncs("/vol0", 1) == -EAGAIN && disk.calls == 1);
    /* The slow disk stops no request, and another disk is ready first. */
    assert(host(OP_CREATE, "/vol0/other") == 0 && writes("/vol0/other", 0, 0) == 0);
    assert(host(OP_READ, "/vol0/other") == 0 && host(OP_UNLINK, "/vol0/other") == 0);
    opens(0);
    assert(synced("/vol1", 2) == 0 && synced("/vol0", 1) == 0 && disk.calls == 2 && asks(7));

    /* The desktop stopped its wait for number 3. Its thread can miss the change before number 4. */
    starts("/vol0", 3);
    assert(syncs("/vol0", 4) == -EAGAIN && disk.calls == 3);
    opens(0);
    assert(synced("/vol0", 4) == 0 && disk.calls == 4 && asks(7));

    /* Linux tells an error once. The program and a later eject both hear of it. */
    starts("/vol0", 5);
    opens(ENOSPC);
    assert(synced("/vol0", 5) == -ENOSPC && g_parts[0].failed == ENOSPC);
    disk.error = 0;
    assert(synced("/vol0", 6) == 0);
    assert(syncs("/vol0", 0) == -EINVAL && syncs("/vol9", 8) == -ENOENT && syncs("/", 8) == -ENOENT);

    /* An eject waits for the thread and says which volume has an old file. The folders are not mounted, so
     * both fail. */
    starts("/vol1", 9);
    opens(0);
    assert(eject(&g_parts[0]) == ENOSPC && host(OP_SYNC_UNMOUNT, "") < 0 && g_syncs[1].number == 0);
}

static struct { uint64_t answer; int questions, console; } desktop = {.console = -1};
static uint64_t ask_desktop(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    assert(nr == HC_STORAGE_SVC_RECV && rbx == 0 && rcx == 0);
    desktop.questions++;
    /* The desktop always writes this byte. It must end a read, and a terminal gives it a meaning. */
    if (desktop.console >= 0) assert(write(desktop.console, "\0", 1) == 1);
    return desktop.answer;
}

static uint64_t wait_us(unsigned empty) {
    uint64_t began = now_ns();
    wait_for_request(empty);
    return (now_ns() - began) / 1000;
}

static void test_rest(void) {
    /* A desktop without the console: the service asks again after 2 ms, as before. */
    open_bell("missing");
    assert(g_bell < 0 && wait_us(512) >= 2000 && desktop.questions == 0);
    int console = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
    assert(console >= 0 && grantpt(console) == 0 && unlockpt(console) == 0);
    open_bell(ptsname(console));
    assert(g_bell >= 0);
    /* The next request often follows at once. */
    wait_for_request(1);
    assert(wait_us(64) >= 100 && desktop.questions == 0);
    /* The byte ends the sleep. The service takes it, so the next sleep needs its own. */
    desktop.console = console;
    wait_for_request(512);
    int left = -1;
    assert(desktop.questions == 1 && ioctl(g_bell, FIONREAD, &left) == 0 && left == 0);
    desktop.console = -1;
    /* A request came in this moment. */
    desktop.answer = 1;
    uint64_t shortest = UINT64_MAX;
    for (int i = 0; i < 50; i++) {
        uint64_t us = wait_us(512);
        if (us < shortest) shortest = us;
    }
    assert(shortest < 2000 && desktop.questions == 51);
    /* A desktop that does not know the question. */
    desktop.answer = UINT64_MAX;
    assert(wait_us(512) >= 2000 && desktop.questions == 52);
    /* A console that ends does not stop the service. */
    desktop.answer = 0;
    close(console);
    assert(wait_us(512) >= 2000 && desktop.questions == 53);
    close(g_bell);
    g_bell = -1;
}

/* What Linux tells about the thread of the requests and about the disks. */
static void tell_counts(char state, unsigned runs, unsigned done, unsigned running) {
    char text[300];
    snprintf(text, sizeof(text), "Name:\tinit\nState:\t%c (x)\nvoluntary_ctxt_switches:\t%u\nnonvoluntary_ctxt_switches:\t3\n", state, runs);
    put("tasks/7/status", text);
    snprintf(text, sizeof(text), " 254 0 vda 5 0 40 1 0 0 0 0 0 1 1\n 254 16 vdb 9 0 72 2 %u 0 8 1 %u 3 3 0 0 0 0 0 0\n", done, running);
    put("disk-counts", text);
}

static void *guard(void *looks) {
    rest_until_work();
    wait_for_stuck_work();
    __atomic_store_n((int *)looks, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

static void test_stuck_request(void) {
    assert(mkdir("tasks", 0755) == 0 && mkdir("tasks/7", 0755) == 0 && sem_init(&g_guard, 0, 0) == 0);
    g_work.thread = 7;
    tell_counts('D', 4, 6, 0);
    struct look none = take_look();
    assert(!is_stuck(&none, &none));

    /* The name of a request is its path and never the data after it. */
    size_t len = strlen("vol0/f");
    wr_u16(buf + 4, OP_WRITE);
    wr_u32(buf + 20, (uint32_t)len + 6);
    wr_u32(buf + 24, (uint32_t)len);
    memcpy(buf + VFS_HEADER_BYTES, "vol0/fsecret", len + 6);
    begin_work(OP_WRITE, buf + VFS_HEADER_BYTES, path_length(buf));
    assert(strcmp(g_work.name, "vol0/f") == 0 && g_work.op == OP_WRITE);
    char wide[400];
    memset(wide, 'w', sizeof(wide));
    end_work();
    begin_work(OP_READ, wide, sizeof(wide));
    assert(strlen(g_work.name) == sizeof(g_work.name) - 1);

    struct look first = take_look(), again = take_look();
    assert(is_stuck(&first, &again));
    /* The disk has a request, or it finished one. The thread works, or it worked. */
    tell_counts('D', 4, 6, 1);
    again = take_look();
    assert(!is_stuck(&first, &again) && !is_stuck(&again, &again));
    tell_counts('D', 4, 7, 0);
    again = take_look();
    assert(!is_stuck(&first, &again) && is_stuck(&again, &again));
    tell_counts('R', 4, 6, 0);
    again = take_look();
    assert(!is_stuck(&first, &again) && !is_stuck(&again, &again));
    tell_counts('D', 5, 6, 0);
    again = take_look();
    assert(!is_stuck(&first, &again));
    /* Without the counts nobody knows it. */
    tell_counts('D', 4, 6, 0);
    assert(rename("disk-counts", "away") == 0);
    again = take_look();
    assert(!is_stuck(&again, &again) && rename("away", "disk-counts") == 0);
    /* The next request looks the same, but it is another one. */
    end_work();
    begin_work(OP_READ, "vol0/f", len);
    again = take_look();
    assert(!is_stuck(&first, &again));
    end_work();

    /* The guard rests without work. It finds the work that never ends. */
    pthread_t thread;
    int found = 0;
    __atomic_store_n(&g_guarded, 1, __ATOMIC_SEQ_CST);
    assert(pthread_create(&thread, NULL, guard, &found) == 0);
    while (__atomic_load_n(&g_guarded, __ATOMIC_SEQ_CST)) usleep(1000);
    begin_work(OP_READ, "vol0/f", len);
    end_work();
    usleep(2500000);
    assert(!__atomic_load_n(&g_guarded, __ATOMIC_SEQ_CST) && !__atomic_load_n(&found, __ATOMIC_SEQ_CST));
    begin_work(OP_READ, "vol0/f", len);
    assert(pthread_join(thread, NULL) == 0 && found);
    end_work();
}

int main(void) {
    char top[] = "/tmp/storage-svc-XXXXXX";
    assert(mkdtemp(top) && chdir(top) == 0);
    assert(mkdir("parts", 0755) == 0 && mkdir("parts/vol0", 0755) == 0);
    assert(mkdir("parts/vol0/homes", 0755) == 0 && mkdir("parts" HOME, 0755) == 0);
    assert(mkdir("parts/vol0/private", 0755) == 0 && mkdir("parts/vol0/private/sub", 0755) == 0);
    put("parts/vol0/private/key", "secret");

    test_replace();
    test_replace_later();
    test_stuck_request();

    /* Ordinary work in the folder. */
    assert(guest(OP_MKDIR, HOME "/a") == 0 && guest(OP_CREATE, HOME "/a/f") == 0);
    struct stat written;
    assert(guest_with(OP_WRITE, HOME "/a/f", "hello") == 0 && stat("parts/" HOME "/a/f", &written) == 0);
    assert(rd_u32(buf + 24) == (uint32_t)written.st_mtime && guest(OP_READ, HOME "/a/f") == 0);
    assert(reply_is("hello") && guest(OP_FSYNC, HOME "/a/f") == 0 && guest(OP_FSYNC, HOME) == 0);
    assert(guest(OP_STATFS, HOME) == 0 && guest(OP_STATFS, HOME "/a/f") == 0);
    assert(guest(OP_READDIR, HOME) == 0 && rd_u32(buf + 20) == 13 && buf[VFS_HEADER_BYTES] == 1);
    assert(guest(OP_READDIR, HOME "/a") == 0 && rd_u64(buf + VFS_HEADER_BYTES + 4) == 5);
    assert(send(OP_CHMOD, BASE, HOME "/a/f", NULL, 0, 0600) == 0 && guest(OP_UTIMENS, HOME "/a/f") == 0);
    assert(guest(OP_STAT, HOME "/a/f") == 0 && (rd_u32(buf + 24) & 0777) == 0600 && rd_u32(buf + 20) == 0);

    /* A file keeps its mark after a change and a rename. A new file with the old name has another one. */
    uint8_t mark[FILE_MARK_BYTES];
    assert(send(OP_STAT, BASE, HOME "/a/f", NULL, 0, STAT_MARK) == 0 && (rd_u32(buf + 24) & 0777) == 0600);
    if (rd_u32(buf + 20) == FILE_MARK_BYTES) {
        memcpy(mark, buf + VFS_HEADER_BYTES, FILE_MARK_BYTES);
        assert(guest_with(OP_WRITE, HOME "/a/f", "other") == 0 && renames(HOME "/a/f", BASE, HOME "/a/g", BASE) == 0);
        assert(send(OP_STAT, BASE, HOME "/a/g", NULL, 0, STAT_MARK) == 0);
        assert(rd_u32(buf + 20) == FILE_MARK_BYTES && !memcmp(buf + VFS_HEADER_BYTES, mark, FILE_MARK_BYTES));
        assert(guest(OP_UNLINK, HOME "/a/g") == 0 && guest(OP_CREATE, HOME "/a/f") == 0);
        assert(send(OP_STAT, BASE, HOME "/a/f", NULL, 0, STAT_MARK) == 0);
        assert(rd_u32(buf + 20) == FILE_MARK_BYTES && memcmp(buf + VFS_HEADER_BYTES, mark, FILE_MARK_BYTES));
    } else {
        puts("SKIP this file system has no time of birth");
    }
    assert(send(OP_STAT, BASE, HOME "/a", NULL, 0, STAT_MARK) == 0 && rd_u32(buf + 20) == 0);
    assert(guest_with(OP_FALLOCATE, HOME "/a/f", "\1\1\1\1\1\1\1\1") != 0);
    assert(send(OP_FALLOCATE, BASE, HOME "/a/f", "\10\0\0\0\0\0\0\0", 8, 0) == 0);
    assert(renames(HOME "/a/f", BASE, HOME "/g", BASE) == 0 && guest(OP_TRUNCATE, HOME "/g") == 0);
    assert(guest(OP_READ, HOME "/g") == 0 && reply_is(""));

    /* A new entry gets the owner of its folder. An existing file keeps its own. */
    owned.calls = 0;
    assert(guest(OP_CREATE, HOME "/a/mine") == 0 && took_owner("parts" HOME "/a/mine", "parts" HOME "/a"));
    assert(guest(OP_MKDIR, HOME "/a/dir") == 0 && took_owner("parts" HOME "/a/dir", "parts" HOME "/a"));
    assert(guest_with(OP_SYMLINK, HOME "/a/link", "mine") == 0 && took_owner("parts" HOME "/a/link", "parts" HOME "/a"));
    assert(host(OP_CREATE, "/vol0/top") == 0 && took_owner("parts/vol0/top", "parts/vol0"));
    assert(guest(OP_CREATE, HOME "/a/mine") == 0 && host(OP_CREATE, "/vol0/top") == 0 && owned.calls == 0);
    assert(guest(OP_MKDIR, HOME "/a/dir") < 0 && guest(OP_CREATE, HOME "/none/f") < 0 && owned.calls == 0);
    owned.error = EPERM; /* FAT keeps no owner. The file is there all the same. */
    assert(guest(OP_CREATE, HOME "/a/fat") == 0 && access("parts" HOME "/a/fat", F_OK) == 0);
    owned.error = 0;

    /* Links work through the kernel of the guest: it reads the link and sends the real path. */
    assert(guest_with(OP_SYMLINK, HOME "/in", "a") == 0 && guest(OP_READLINK, HOME "/in") == 0);
    assert(reply_is("a") && guest(OP_STAT, HOME "/in") == 0 && rd_u32(buf + 16) == FLAG_IS_SYMLINK);
    assert(send(OP_STAT, BASE, HOME "/in", NULL, 0, STAT_MARK) == 0 && rd_u32(buf + 20) == 0);
    assert(renames(HOME "/in", BASE, HOME "/in2", BASE) == 0 && guest(OP_UNLINK, HOME "/in2") == 0);

    /* A link that leaves the folder, once as a folder in the middle and once at the end. */
    const char *outside[] = {"../../private", NULL};
    char absolute[128];
    snprintf(absolute, sizeof(absolute), "%s/parts/vol0/private", top);
    outside[1] = absolute;
    for (int i = 0; i < 2; i++) {
        char key[160];
        snprintf(key, sizeof(key), "%s/key", outside[i]);
        assert(guest_with(OP_SYMLINK, HOME "/dir", outside[i]) == 0);
        assert(guest_with(OP_SYMLINK, HOME "/key", key) == 0);
        const uint16_t reads[] = {OP_READ, OP_READDIR, OP_STATFS, OP_FSYNC, OP_TRUNCATE, OP_CREATE};
        for (size_t k = 0; k < sizeof(reads) / sizeof(reads[0]); k++) {
            assert(guest(reads[k], HOME "/key") < 0 && guest(reads[k], HOME "/dir") < 0);
            assert(guest(reads[k], HOME "/dir/key") < 0 && guest(reads[k], HOME "/dir/sub") < 0);
        }
        assert(guest(OP_STAT, HOME "/dir/key") < 0 && guest(OP_READLINK, HOME "/dir/key") < 0);
        assert(guest_with(OP_WRITE, HOME "/key", "x") < 0 && guest_with(OP_WRITE, HOME "/dir/key", "x") < 0);
        assert(send(OP_CHMOD, BASE, HOME "/key", NULL, 0, 0777) < 0);
        assert(send(OP_CHMOD, BASE, HOME "/dir/key", NULL, 0, 0777) < 0);
        assert(guest(OP_UTIMENS, HOME "/dir/key") < 0 && guest(OP_UNLINK, HOME "/dir/key") < 0);
        assert(guest(OP_MKDIR, HOME "/dir/new") < 0 && guest(OP_RMDIR, HOME "/dir/sub") < 0);
        assert(guest_with(OP_SYMLINK, HOME "/dir/new", "x") < 0);
        assert(renames(HOME "/dir/key", BASE, HOME "/taken", BASE) < 0);
        assert(renames(HOME "/g", BASE, HOME "/dir/key", BASE) < 0);
        /* The host names this path itself and still follows links. */
        assert(host(OP_READ, HOME "/dir/key") == 0 && reply_is("secret"));
        assert(guest(OP_UNLINK, HOME "/dir") == 0 && guest(OP_UNLINK, HOME "/key") == 0);
    }
    struct stat st;
    assert(holds("parts/vol0/private/key", "secret") && stat("parts/vol0/private/key", &st) == 0);
    assert((st.st_mode & 0777) != 0777 && access("parts/vol0/private/sub", F_OK) == 0);
    assert(access("parts/vol0/private/new", F_OK) != 0);

    /* The user can name a folder behind a link. A whole volume can also be the folder. */
    assert(symlink("homes/app", "parts/vol0/alias") == 0);
    assert(send(OP_STAT, strlen("/vol0/alias"), "/vol0/alias/g", NULL, 0, 0) == 0);
    assert(send(OP_READ, strlen("/vol0"), "/vol0/private/key", NULL, 0, 64) == 0 && reply_is("secret"));
    assert(send(OP_READ, strlen("/vol0"), "/vol0/alias/g", NULL, 0, 64) < 0);

    /* Broken requests. */
    assert(send(OP_READ, BASE - 1, HOME "/g", NULL, 0, 64) < 0);
    assert(send(OP_READ, 400, HOME "/g", NULL, 0, 64) < 0);
    assert(guest(OP_READ, HOME "/") < 0 && guest(OP_READ, HOME "/../../private/key") < 0);
    assert(send(OP_RENAME, BASE, HOME "/g", NULL, 0, 0) < 0 && guest(99, HOME "/g") == -ENOSYS);

    test_marks();
    test_sums("ext4");
    test_sums("ntfs3");
    test_claims();
    test_claims_for_reading();
    test_give_cache();
    test_limit_cache();
    test_late_volume();
    test_volume_sync();
    test_rest();

    /* Eject reports each volume with an error. These folders are not mounted, so both fail. */
    strcpy(g_parts[0].vol, "vol0");
    strcpy(g_parts[0].mp, "parts/vol0");
    strcpy(g_parts[1].vol, "vol1");
    strcpy(g_parts[1].mp, "parts/missing");
    g_part_count = 2;
    assert(host(OP_SYNC_UNMOUNT, "") < 0 && reply_is("vol1, vol0") && g_part_count == 0 && g_claim_count == 0);
    assert(host(OP_SYNC_UNMOUNT, "") == 0 && reply_is(""));
    char few[6];
    g_part_count = 2;
    assert(sync_and_unmount_all(few, sizeof(few)) != 0 && strlen(few) < sizeof(few));

    /* No request leaves a file open. */
    int next = open("/dev/null", O_RDONLY);
    assert(next == 3);
    printf("PASS the storage service keeps guests in their folder\n");
    char cleanup[96];
    snprintf(cleanup, sizeof(cleanup), "rm -rf '%s'", top);
    return system(cleanup) == 0 ? 0 : 1;
}
