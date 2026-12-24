/* Sends requests to the handler of the storage service. Each request holds what the kernel sends. */
#define _GNU_SOURCE
#include <assert.h>
#define STORAGE_ROOT "parts"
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
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <unistd.h>
static int tell_blocks(int fd, unsigned long request, void *map);
static long tell_pages(int fd, ...);
static int note_mount(const char *from, const char *to, const char *fs, unsigned long flags, const void *data);
#define ioctl tell_blocks
#define syscall(nr, ...) ((nr) == SYS_cachestat ? tell_pages(__VA_ARGS__) : syscall(nr, __VA_ARGS__))
#define mount note_mount
#include "storage_svc.c"
#undef mount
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

/* The end of a program without a change, and the mark on the disk. */
static void closes(uint64_t number) {
    assert(mark(MARK_WATCH, HOME, number, 5) == 0 && !asks(number));
    assert(mark(MARK_KEEP, HOME, number, 0) == 0 && asks(number) && (on_disk.len > 0) == g_parts[0].stamped);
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
    part->rw = part->stamped = 1;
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
    load_marks(0, &before);
    assert(asks(60) && strncmp(on_disk.text, "1 2000 1 4\n", 11) == 0);
    g_marks.count = 0;
    load_marks(0, &before);
    assert(!asks(60) && on_disk.len == 0);
    closes(61);
    g_marks.count = 0;
    load_marks(0, NULL);
    assert(!asks(61) && on_disk.len == 0);

    /* Without a stamp the mark lives until the eject. FAT gets none. */
    strcpy(part->fs, "btrfs");
    part->stamped = 0;
    assert(mark(MARK_WATCH, HOME, 70, 5) == 0 && mark(MARK_KEEP, HOME, 70, 0) == 0 && asks(70) && on_disk.len == 0);
    assert(writes(HOME "/f", 0, 0) == 0 && !asks(70) && mark(MARK_ASK, HOME, 70, 0) == -ESTALE);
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
    assert(read_stamp("image", &stamp) && stamp.mounted == 0x1FFFFFFFEULL && stamp.checked == 99 && stamp.mounts == 7);
    assert(truncate("image", 2047) == 0 && !read_stamp("image", &stamp) && !read_stamp("none", &stamp));
    printf("PASS a change of the home removes the mark of a saved program\n");
}

static struct { struct fiemap_extent list[100]; uint32_t count; uint64_t pages; int flags, remounts; } told;
static int tell_blocks(int fd, unsigned long request, void *map) {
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
    return 0;
}
static int note_mount(const char *from, const char *to, const char *fs, unsigned long flags, const void *data) {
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

static void test_claims(void) {
    const uint64_t blocks[] = {2 * KIB4, 2 * KIB4, 10 * KIB4, KIB4};
    struct stat before, after;
    char text[3 * KIB4 + 1];
    memset(text, 'a', sizeof(text) - 1);
    text[sizeof(text) - 1] = '\0';
    g_part_count = 1;
    g_parts[0].rw = g_parts[0].stamped = 1;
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

int main(void) {
    char top[] = "/tmp/storage-svc-XXXXXX";
    assert(mkdtemp(top) && chdir(top) == 0);
    assert(mkdir("parts", 0755) == 0 && mkdir("parts/vol0", 0755) == 0);
    assert(mkdir("parts/vol0/homes", 0755) == 0 && mkdir("parts" HOME, 0755) == 0);
    assert(mkdir("parts/vol0/private", 0755) == 0 && mkdir("parts/vol0/private/sub", 0755) == 0);
    put("parts/vol0/private/key", "secret");

    test_replace();

    /* Ordinary work in the folder. */
    assert(guest(OP_MKDIR, HOME "/a") == 0 && guest(OP_CREATE, HOME "/a/f") == 0);
    assert(guest_with(OP_WRITE, HOME "/a/f", "hello") == 0 && guest(OP_READ, HOME "/a/f") == 0);
    assert(reply_is("hello") && guest(OP_FSYNC, HOME "/a/f") == 0 && guest(OP_FSYNC, HOME) == 0);
    assert(guest(OP_STATFS, HOME) == 0 && guest(OP_STATFS, HOME "/a/f") == 0);
    assert(guest(OP_READDIR, HOME) == 0 && rd_u32(buf + 20) == 13 && buf[VFS_HEADER_BYTES] == 1);
    assert(guest(OP_READDIR, HOME "/a") == 0 && rd_u64(buf + VFS_HEADER_BYTES + 4) == 5);
    assert(send(OP_CHMOD, BASE, HOME "/a/f", NULL, 0, 0600) == 0 && guest(OP_UTIMENS, HOME "/a/f") == 0);
    assert(guest(OP_STAT, HOME "/a/f") == 0 && (rd_u32(buf + 24) & 0777) == 0600);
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
    test_claims();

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
