/*
 * Checks files that lose their name while a program has them open or mapped. The host side of
 * vfs_ro.c is a folder with real files, so a wrong order of the steps loses real content. It also checks
 * the open files after a crash of the storage service.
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
#include "vfs_ro.c"
#ifdef __linux__
#include <sys/syscall.h>
#else
struct fuse_getattr_in { uint32_t getattr_flags, dummy; uint64_t fh; };
struct fuse_release_in { uint64_t fh; uint32_t flags, release_flags; uint64_t lock_owner; };
struct fuse_fsync_in { uint64_t fh; uint32_t fsync_flags, padding; };
#endif

#include "vfs_folder_host.h"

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

static uint64_t create(uint64_t folder, const char *name, const char *text) {
    struct fuse_create_in cr;
    struct fuse_entry_out entry;
    struct fuse_write_in wr;
    memset(&cr, 0, sizeof(cr));
    cr.flags = O_RDWR | O_CREAT | O_TRUNC;
    cr.mode = S_IFREG | 0600;
    assert(ask(FUSE_CREATE, folder, &cr, sizeof(cr), name, strlen(name) + 1u) == 0);
    memcpy(&entry, g_answer, sizeof(entry));
    memset(&wr, 0, sizeof(wr));
    wr.size = (uint32_t)strlen(text);
    assert(ask(FUSE_WRITE, entry.nodeid, &wr, sizeof(wr), text, wr.size) == 0);
    return entry.nodeid;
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

static int set_file(uint64_t node, uint32_t what, uint64_t size, uint64_t mtime) {
    struct fuse_setattr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.valid = what;
    sa.size = size;
    sa.mtime = mtime;
    return ask(FUSE_SETATTR, node, &sa, sizeof(sa), NULL, 0);
}

static uint64_t time_of(const char *path) {
    struct stat st;
    assert(stat(on_disk(path), &st) == 0);
    return (uint64_t)st.st_mtime;
}

static struct fuse_init_out hello(uint32_t flags) {
    struct fuse_init_in in = {.major = 7, .minor = 31, .max_readahead = 1u << 20, .flags = flags};
    struct fuse_init_out out;
    assert(ask(FUSE_INIT, 0, &in, sizeof(in), NULL, 0) == 0);
    memcpy(&out, g_answer, sizeof(out));
    return out;
}

/* Linux keeps the writes of the programs in its own memory. It believes its own size and time of a file. */
static void linux_hears_of_changes_by_others(void) {
    struct fuse_release_in flush;
    memset(&flush, 0, sizeof(flush));
    uint64_t node = create(g_home, "note", "one");
    /* All data came before this question, so Linux need not ask it again. */
    assert(ask(FUSE_FLUSH, node, &flush, sizeof(flush), NULL, 0) == -ENOSYS);

    /* The time of a write is the time in the memory of Linux. It costs one request. */
    int calls = g_calls;
    assert(set_file(node, FATTR_MTIME, 0, 1000000000) == 0 && g_calls == calls + 1);
    assert(write_node(node, "One") == 0 && time_of("/home/note") != 1000000000);
    open_node(node);
    release(node);
    assert(time_of("/home/note") != 1000000000);
    calls = g_calls;
    release(node);
    assert(time_of("/home/note") == 1000000000 && g_calls == calls + 1);
    open_node(node);
    calls = g_calls;
    release(node);
    assert(g_calls == calls);

    /* The disk gave the file this second at its last write. The next time and a cut file need a request. */
    assert(write_node(node, "ONE") == 0);
    uint64_t second = time_of("/home/note");
    calls = g_calls;
    assert(set_file(node, FATTR_MTIME, 0, second) == 0 && g_calls == calls);
    open_node(node);
    release(node);
    /* The open came without a search, so it asked the disk. The release sent nothing. */
    assert(g_calls == calls + 1 && look(g_home, "note") == node);
    assert(set_file(node, FATTR_MTIME, 0, second - 9) == 0 && time_of("/home/note") == second - 9);
    assert(write_node(node, "one") == 0 && set_file(node, FATTR_SIZE | FATTR_MTIME, 3, second - 8) == 0);
    assert(time_of("/home/note") == second - 8 && look(g_home, "note") == node);

    /* Nobody else changed the file. */
    assert(look(g_home, "note") == node && set_file(node, FATTR_SIZE | FATTR_MTIME, 2, 1000000001) == 0);
    assert(look(g_home, "note") == node && set_file(node, FATTR_MTIME, 0, 1000000002) == 0);
    assert(look(g_home, "note") == node);

    /* The desktop changes it while the program has it open. The program keeps its file until the last close.
     * Linux would show 2 bytes of the new text, so the program gets an error. */
    open_node(node);
    put("/home/note", "a longer text");
    assert(look(g_home, "note") == node && strcmp(read_node(node), "no file") == 0);
    release(node);
    uint64_t next = look(g_home, "note");
    assert(next != 0 && next != node && attr_of(next).size == 13 && look(g_home, "note") == next);

    /* Linux opens a file by its number for a second. An open some time after the search asks the disk. */
    struct fuse_open_in wish = {.flags = O_RDONLY};
    next = look(g_home, "note");
    calls = g_calls;
    open_node(next);
    release(next);
    assert(g_calls == calls);
    open_node(next);
    release(next);
    assert(g_calls == calls + 1);
    put("/home/note", "short");
    assert(ask(FUSE_OPEN, next, &wish, sizeof(wish), NULL, 0) == -ESTALE);
    uint64_t before = next;
    next = look(g_home, "note");
    assert(next != before && attr_of(next).size == 5);
    open_node(next);
    assert(strcmp(read_node(next), "short") == 0);
    release(next);
    forget(before, 100);
    put("/home/note", "a longer text");
    next = look(g_home, "note");
    usleep(VFS_FRESH_US + 5000);
    assert(unlink(on_disk("/home/note")) == 0 && ask(FUSE_OPEN, next, &wish, sizeof(wish), NULL, 0) == -ESTALE);
    put("/home/note", "a longer text");
    next = look(g_home, "note");

    /* The file gets another size after the open. Linux must not fill it with zeros or cut it. */
    open_node(next);
    struct fuse_read_in all = {.fh = next, .size = 4096};
    put("/home/note", "cut");
    assert(ask(FUSE_READ, next, &all, sizeof(all), NULL, 0) == -ESTALE);
    put("/home/note", "a text that is much longer");
    assert(ask(FUSE_READ, next, &all, sizeof(all), NULL, 0) == -ESTALE);
    put("/home/note", "a longer text");
    assert(ask(FUSE_READ, next, &all, sizeof(all), NULL, 0) == 0);
    release(next);
    next = look(g_home, "note");

    /* A late request for the old number changes nothing. Linux gives the number back. */
    assert(set_file(node, FATTR_MTIME, 0, 5) == -ESTALE && write_node(node, "lost") == -ESTALE);
    assert(strcmp(read_node(node), "no file") == 0 && time_of("/home/note") != 5);
    assert(strcmp(read_node(next), "a longer text") == 0);
    uint64_t sub = folder(g_home, "sub");
    assert(move(g_home, "note", sub, "note", 0) == 0 && look(sub, "note") == next);
    assert(set_file(node, FATTR_MTIME, 0, 5) == -ESTALE);
    assert(strcmp(inode_find_by_id(&g_st, node)->path, "/home/note") == 0);
    forget(node, 100);
    assert(inode_find_by_id(&g_st, node) == NULL && look(sub, "note") == next);

    /* The size is the same. The time tells it. */
    put("/home/sub/note", "A LONGER TEXT");
    struct timespec times[2] = {{.tv_sec = 1000000003}, {.tv_sec = 1000000003}};
    assert(utimensat(AT_FDCWD, on_disk("/home/sub/note"), times, 0) == 0);
    uint64_t last = look(sub, "note");
    assert(last != next && attr_of(last).mtime == 1000000003);

    /* A folder and a file change places. */
    assert(unlink(on_disk("/home/sub/note")) == 0 && mkdir(on_disk("/home/sub/note"), 0755) == 0);
    uint64_t changed = look(sub, "note");
    assert(changed != last && S_ISDIR(attr_of(changed).mode));
    assert(remove_name(FUSE_RMDIR, sub, "note") == 0 && remove_name(FUSE_RMDIR, g_home, "sub") == 0);
}

/* Linux looks only at the error of a write from its cache. A short count would lose the rest in silence. */
static void full_disk_gives_an_error_and_no_short_count(void) {
    uint64_t node = create(g_home, "movie", "12345");
    put("/space", "...");
    assert(write_node(node, "abcdef") == -ENOSPC && strcmp(text_of("/home/movie"), "abc45") == 0);
    put("/space", "......");
    assert(write_node(node, "abcdef") == 0 && strcmp(text_of("/home/movie"), "abcdef") == 0);
    assert(write_node(node, "abcdef") == -ENOSPC && unlink(on_disk("/space")) == 0);
    release(node);
    assert(remove_name(FUSE_UNLINK, g_home, "movie") == 0);
}

/* The home is the first folder of its own mount. */
static void the_home_has_its_own_mount(void) {
    VfsState tree = g_st;
    assert(vfs_state_init(&g_st, 1) == 0);
    g_st.rw_enabled = 1;
    struct fuse_init_out with = hello(FUSE_WRITEBACK_CACHE | FUSE_BIG_WRITES);
    assert((with.flags & FUSE_WRITEBACK_CACHE) != 0 && with.time_gran == 1000000000u && g_st.cached);
    release(create(FUSE_ROOT_ID, "first", "first"));
    assert(strcmp(text_of("/home/first"), "first") == 0 && S_ISDIR(attr_of(FUSE_ROOT_ID).mode));
    assert(listed(FUSE_ROOT_ID, "first"));
    uint64_t node = look(FUSE_ROOT_ID, "first");
    open_node(node);
    assert(remove_name(FUSE_UNLINK, FUSE_ROOT_ID, "first") == 0 && count(KEPT) == 1);
    assert(!listed(FUSE_ROOT_ID, VFS_KEPT_DIR) && look(FUSE_ROOT_ID, VFS_KEPT_DIR) == 0);
    release(node);
    assert(count("/home") == 0);
    /* A guest with an older Linux writes at once, as before. */
    struct fuse_init_out without = hello(FUSE_BIG_WRITES);
    assert((without.flags & FUSE_WRITEBACK_CACHE) == 0 && without.time_gran == 1 && !g_st.cached);
    vfs_state_free(&g_st);
    g_st = tree;
}

/* Linux sends the time of a deleted name again. An error here comes back from the next syncfs. */
static void a_deleted_name_takes_its_last_time(void) {
    uint64_t node = create(g_home, "short", "old");
    release(node);
    uint64_t empty = folder(g_home, "folder");
    assert(remove_name(FUSE_UNLINK, g_home, "short") == 0 && remove_name(FUSE_RMDIR, g_home, "folder") == 0);
    uint64_t other = create(g_home, "short", "new");
    release(other);
    uint64_t time = time_of("/home/short");
    assert(other != node && set_file(node, FATTR_MTIME | FATTR_CTIME, 0, 77) == 0);
    struct fuse_attr_out out;
    memcpy(&out, g_answer, sizeof(out));
    assert(out.attr.nlink == 0 && S_ISREG(out.attr.mode));
    assert(set_file(empty, FATTR_MTIME | FATTR_CTIME, 0, 77) == 0);
    assert(set_file(node, FATTR_SIZE, 0, 0) == -ENOENT && set_file(node, FATTR_MODE | FATTR_MTIME, 0, 77) == -ENOENT);
    assert(time_of("/home/short") == time && strcmp(text_of("/home/short"), "new") == 0);
    forget(node, 9);
    forget(empty, 9);
    assert(inode_find_by_id(&g_st, node) == NULL && inode_find_by_id(&g_st, empty) == NULL);
    assert(remove_name(FUSE_UNLINK, g_home, "short") == 0);
    forget(other, 9);
    assert(inode_find_by_id(&g_st, other) == NULL);
}

static void check_open_files(void) {
    deleted_file_lives_until_its_last_release();
    replaced_file_lives_and_its_name_never_goes(1);
    replaced_file_lives_and_its_name_never_goes(0);
    open_file_follows_its_folder();
    full_disk_still_deletes();
    a_crash_puts_no_change_into_another_file();
}

int main(void) {
    assert(mkdtemp(g_disk) != NULL);
    assert(mkdir(on_disk("/home"), 0755) == 0 && mkdir(on_disk("/mounts"), 0755) == 0);
    assert(mkdir(on_disk("/mounts/docs"), 0755) == 0);
    assert(vfs_state_init(&g_st, 0) == 0);
    g_st.rw_enabled = 1;
    g_home = look(FUSE_ROOT_ID, "home");
    assert(g_home != 0);
    check_open_files();
    next_start_cleans_the_home_but_not_a_shared_folder();
    mounted_folder_keeps_its_own_files();
    the_home_has_its_own_mount();
    g_st.cached = 1;
    linux_hears_of_changes_by_others();
    full_disk_gives_an_error_and_no_short_count();
    a_deleted_name_takes_its_last_time();
    check_open_files();
    assert(count("/home") == 0);
    vfs_state_free(&g_st);
    char command[64];
    snprintf(command, sizeof(command), "rm -rf '%s'", g_disk);
    assert(system(command) == 0);
    printf("test_vfs_kept: open files keep their content (%d calls)\n", g_calls);
    return 0;
}
