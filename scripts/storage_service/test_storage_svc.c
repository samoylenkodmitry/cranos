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
#include "storage_svc.c"
#undef fchown
#undef fsetxattr
#undef fremovexattr
#undef getxattr
#undef fchownat
#undef main

#define HOME "/vol0/homes/app"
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
    assert(mark(MARK_KEEP, HOME, number, 0) == 0 && asks(number) && on_disk.len > 0);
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
    assert(writes(HOME "/f", 0, 0) == 0 && !asks(70));
    /* The desktop writes disk files in these folders past the service. FAT volumes too. */
    assert(host(OP_MKDIR, "/vol0/cranos") == 0 && host(OP_MKDIR, "/vol0/cranos/homes") == 0);
    assert(host(OP_MKDIR, "/vol0/cranos/homes/a") == 0 && mark(MARK_WATCH, "/vol0/cranos/homes/a", 71, 5) == 0);
    assert(mark(MARK_WATCH, "/vol0/cranos/homes", 71, 5) == -EOPNOTSUPP);
    assert(mark(MARK_WATCH, "/vol0/cranos", 71, 5) == -EOPNOTSUPP && mark(MARK_WATCH, "/vol0", 71, 5) == -EOPNOTSUPP);
    strcpy(part->fs, "vfat");
    assert(mark(MARK_WATCH, HOME, 71, 5) == -EOPNOTSUPP && mark(MARK_FORGET, HOME, 71, 0) == 0);
    strcpy(part->fs, "ntfs3");
    assert(mark(MARK_WATCH, HOME, 71, 5) == -EOPNOTSUPP);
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

    /* Eject reports each volume with an error. These folders are not mounted, so both fail. */
    strcpy(g_parts[0].vol, "vol0");
    strcpy(g_parts[0].mp, "parts/vol0");
    strcpy(g_parts[1].vol, "vol1");
    strcpy(g_parts[1].mp, "parts/missing");
    g_part_count = 2;
    assert(host(OP_SYNC_UNMOUNT, "") < 0 && reply_is("vol1, vol0") && g_part_count == 0);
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
