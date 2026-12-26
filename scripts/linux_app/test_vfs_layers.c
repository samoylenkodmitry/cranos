/*
 * Checks the changes of a home on top of a prepared folder of an image. The real overlayfs of Linux has its
 * upper folder in vfs_ro.c, and the host side of vfs_ro.c is a folder with real files. Needs root on Linux.
 * Another system runs only the requests of the marks.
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
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint64_t host_call(unsigned char *page, size_t len);
#define CRANOS_VFS_RO_CALL host_call
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/syscall.h>
#define main vfs_ro_main
#include "vfs_ro.c"
#undef main
#else
#define CRANOS_VFS_RO_TEST_LIB 1
#include "vfs_ro.c"
#endif
#include "vfs_folder_host.h"
#ifdef __linux__
#include "unsent_files.h"
#endif

static VfsState g_st;
static uint8_t g_answer[8192];

static int ask(uint32_t opcode, const void *head, size_t head_len, const char *names, size_t names_len) {
    uint8_t req[2048];
    size_t got = 0;
    struct fuse_in_header in = {.opcode = opcode, .nodeid = FUSE_ROOT_ID + 1};
    struct fuse_out_header out;
    in.len = (uint32_t)(sizeof(in) + head_len + names_len);
    memcpy(req, &in, sizeof(in));
    if (head_len) memcpy(req + sizeof(in), head, head_len);
    memcpy(req + sizeof(in) + head_len, names, names_len);
    vfs_handle_fuse_msg(&g_st, req, in.len, g_answer, sizeof(g_answer), &got);
    memcpy(&out, g_answer, sizeof(out));
    memmove(g_answer, g_answer + sizeof(out), sizeof(g_answer) - sizeof(out));
    return out.error;
}

static void test_requests(void) {
    struct fuse_mknod_in device = {.mode = S_IFCHR, .rdev = 0}, other = {.mode = S_IFCHR, .rdev = 5};
    struct fuse_getxattr_in size = {.size = 8};
    struct fuse_entry_out entry;
    const char opaque[] = "\1\0\0\0\0\0\0\0trusted.overlay.opaque\0y", hint[] = "\1\0\0\0\0\0\0\0trusted.overlay.impure\0y";
    const char *name = "trusted.overlay.opaque", *program = "user.program";
    assert(vfs_state_init(&g_st, 0) == 0);
    g_st.rw_enabled = 1;
    assert(inode_intern(&g_st, FUSE_ROOT_ID, "/home", 1, 0)->ino == FUSE_ROOT_ID + 1);

    /* Without an overlay nothing changes for a program. */
    assert(ask(FUSE_MKNOD, &device, sizeof(device), "gone", 5) == -EPERM);
    assert(ask(FUSE_GETXATTR, &size, sizeof(size), name, strlen(name) + 1u) == -ENOSYS);

    g_st.layers = 1;
    assert(ask(FUSE_MKNOD, &other, sizeof(other), "gone", 5) == -EPERM);
    assert(ask(FUSE_MKNOD, &device, sizeof(device), "gone", 5) == 0);
    assert(ask(FUSE_LOOKUP, NULL, 0, "gone", 5) == 0);
    memcpy(&entry, g_answer, sizeof(entry));
    assert(S_ISCHR(entry.attr.mode) && entry.attr.rdev == 0);
    /* A link of a program with another text of the same length stays a link. */
    assert(symlink("/dev/null/removed-by-person", on_disk("/home/link")) == 0);
    assert(ask(FUSE_LOOKUP, NULL, 0, "link", 5) == 0);
    memcpy(&entry, g_answer, sizeof(entry));
    assert(S_ISLNK(entry.attr.mode));

    assert(ask(FUSE_GETXATTR, &size, sizeof(size), name, strlen(name) + 1u) == -ENODATA);
    assert(ask(FUSE_SETXATTR, hint, sizeof(hint) - 1u, "", 0) == 0);
    assert(ask(FUSE_GETXATTR, &size, sizeof(size), name, strlen(name) + 1u) == -ENODATA);
    assert(ask(FUSE_SETXATTR, opaque, sizeof(opaque) - 1u, "", 0) == 0);
    assert(ask(FUSE_GETXATTR, &size, sizeof(size), name, strlen(name) + 1u) == 0 && g_answer[0] == 'y');
    assert(ask(FUSE_REMOVEXATTR, NULL, 0, name, strlen(name) + 1u) == 0);
    assert(ask(FUSE_GETXATTR, &size, sizeof(size), name, strlen(name) + 1u) == -ENODATA);
    assert(ask(FUSE_GETXATTR, &size, sizeof(size), program, strlen(program) + 1u) == -EOPNOTSUPP);
    clean_all_kept(&g_st);
    assert(unlink(on_disk("/home/gone")) == 0 && unlink(on_disk("/home/link")) == 0);
    vfs_state_free(&g_st);
}

#ifdef __linux__
static char g_image[] = "/tmp/cranos-image-XXXXXX", g_guest[] = "/tmp/cranos-guest-XXXXXX";
/* The folder of the service, its ready file and the folder that a program sees. */
static char g_files[64], g_ready[64], g_seen[64];
static const char *g_attributes;

/* Two folders in one path. The four texts live until the next four calls. */
__attribute__((noinline)) static const char *in(const char *folder, const char *name) {
    static char full[4][512];
    static int turn;
    turn = (turn + 1) % 4;
    snprintf(full[turn], sizeof(full[turn]), "%s/%s", folder, name);
    return full[turn];
}

static void write_file(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0 && write(fd, text, strlen(text)) == (ssize_t)strlen(text) && close(fd) == 0);
    assert(geteuid() != 0 || lchown(path, 1000, 1000) == 0);
}

/* The check of a log takes a zero for an old page. Each other wrong letter is a fault, also behind a zero. */
static void test_check_of_zeros(void) {
    int zeros = 0, file = open(on_disk("/letters"), O_RDWR | O_CREAT | O_EXCL, 0600);
    assert(file >= 0 && put_letters(file, 0, 100) == 0);
    assert(!is_wrong_beside_zeros(file, 0, 100, 1, &zeros) && zeros == 0);
    assert(pwrite(file, "\0", 1, 40) == 1);
    assert(!is_wrong_beside_zeros(file, 0, 100, 1, &zeros) && zeros == 1 && is_wrong(file, 0, 100, 1));
    assert(pwrite(file, "!", 1, 60) == 1);
    assert(is_wrong_beside_zeros(file, 0, 100, 1, &zeros) && errno == 0);
    assert(close(file) == 0 && unlink(on_disk("/letters")) == 0);
}

/* A program reads files while Linux has not sent all their writes. */
static void read_unsent_files(const char *kind, int cached) {
    fflush(stdout);
    pid_t program = fork();
    if (program == 0) {
        int reads = 0, zeros = 0;
        const char *fault = chdir(in(g_files, "home")) ? "the home" : check_unsent_files(&reads, cached ? NULL : &zeros);
        if (fault) fprintf(stderr, "test_vfs_layers: %s: %s: %s\n", kind, fault, strerror(errno));
        else printf("test_vfs_layers: %s: %d reads of a growing log, %d had zeros until a new open\n", kind, reads, zeros);
        fflush(stdout);
        _exit(fault != NULL);
    }
    int status = 0;
    assert(waitpid(program, &status, 0) == program && status == 0);
}

/* Opens the file and reads it once. Returns the length of its text or the error. */
static ssize_t read_once(const char *path, char text[64]) {
    memset(text, 0, 64);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -errno;
    ssize_t len = read(fd, text, 63);
    if (len < 0) len = -errno;
    assert(close(fd) == 0);
    return len;
}

static void make_folder(const char *path) {
    assert(mkdir(path, 0755) == 0 && chown(path, 1000, 1000) == 0);
}

static const char *read_file(const char *path) {
    static char text[2][64];
    static int turn;
    turn = !turn;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return errno == ENOENT ? "no file" : strerror(errno);
    ssize_t n = read(fd, text[turn], sizeof(text[turn]) - 1u);
    close(fd);
    text[turn][n < 0 ? 0 : n] = '\0';
    return text[turn];
}

#define SAME(path, text) \
    do { \
        const char *got = read_file(path); \
        if (strcmp(got, text) != 0) { \
            fprintf(stderr, "line %d: %s has \"%s\", not \"%s\"\n", __LINE__, path, got, text); \
            exit(1); \
        } \
    } while (0)

/* The names in a folder with one letter for the kind of each entry. */
static const char *names(const char *path) {
    static char text[256];
    struct dirent **found = NULL;
    int n = scandir(path, &found, NULL, alphasort);
    text[0] = '\0';
    for (int i = 0; i < n; ++i) {
        const struct dirent *e = found[i];
        if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0) {
            assert(strlen(text) + strlen(e->d_name) + 3u <= sizeof(text));
            if (text[0]) strcat(text, " ");
            strcat(text, e->d_name);
            strcat(text, e->d_type == DT_DIR ? "/" : e->d_type == DT_REG ? "" : "?");
        }
        free(found[i]);
    }
    free(found);
    return n < 0 ? strerror(errno) : text;
}

/* The disk of the person has only files, folders and links, and no attribute. */
static void check_disk(const char *folder) {
    struct dirent **found = NULL;
    int n = scandir(folder, &found, NULL, alphasort);
    for (int i = 0; i < n; ++i) {
        if (strcmp(found[i]->d_name, ".") != 0 && strcmp(found[i]->d_name, "..") != 0) {
            char path[1200], list[256];
            struct stat st;
            snprintf(path, sizeof(path), "%s/%s", folder, found[i]->d_name);
            assert(lstat(path, &st) == 0 && (S_ISREG(st.st_mode) || S_ISDIR(st.st_mode) || S_ISLNK(st.st_mode)));
            assert(syscall(SYS_llistxattr, path, list, sizeof(list)) <= 0);
            if (S_ISDIR(st.st_mode)) check_disk(path);
        }
        free(found[i]);
    }
    free(found);
}

/* Starts the service as a daemon. With one writer the home has the write cache of Linux. */
static void serve_files(void) {
    int status = 0;
    (void)unlink(g_ready);
    pid_t first = fork();
    assert(first >= 0);
    if (first == 0) {
        char *arguments[] = {"vfs_ro", "--rw", "--daemon", g_files, g_ready, NULL};
        assert(freopen("/dev/null", "w", stdout) != NULL);
        _exit(vfs_ro_main(5, arguments));
    }
    assert(waitpid(first, &status, 0) == first && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    assert(access(g_ready, F_OK) == 0);
}

/* Starts the service and puts the changes in `home/prefix` on top of the image. launch.sh does the same. */
static int start(int layers) {
    static char options[1024];
    if (layers) setenv(VFS_LAYERS_ENV, "1", 1); else unsetenv(VFS_LAYERS_ENV);
    serve_files();
    (void)mkdir(in(g_files, "home/prefix"), 0755);
    (void)rmdir(in(g_files, "home/.cran-overlay-work/work/work"));
    (void)rmdir(in(g_files, "home/.cran-overlay-work/work"));
    (void)rmdir(in(g_files, "home/.cran-overlay-work"));
    assert(mkdir(in(g_files, "home/.cran-overlay-work"), 0755) == 0);
    snprintf(options, sizeof(options), "lowerdir=%s,upperdir=%s/home/prefix,workdir=%s/home/.cran-overlay-work%s",
             g_image, g_files, g_files, g_attributes);
    return mount("overlay", g_seen, "overlay", 0, options) == 0 ? 0 : -errno;
}

static void stop(void) {
    int status = 0;
    (void)umount(g_seen);
    /* A home below an overlay has no write cache. */
    assert((umount(in(g_files, "home")) == 0) == (g_one_writer && getenv(VFS_LAYERS_ENV) == NULL));
    assert(umount(g_files) == 0);
    /* This process is the parent of the daemon now. */
    assert(waitpid(-1, &status, 0) > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    check_disk(g_disk);
}

static void test_home(void) {
    make_folder(in(g_image, "drive"));
    make_folder(in(g_image, "drive/program"));
    for (int i = 0; i < 6; ++i) {
        static const char *const FILES[] = {"settings", "drive/kept", "drive/changed", "drive/deleted", "drive/moved",
                                            "drive/program/data"};
        write_file(in(g_image, FILES[i]), "image 1");
    }

    /* A service without the marks refuses the overlay and leaves the home usable. */
    int refused = start(0);
    if (refused != -EINVAL) { fprintf(stderr, "without the marks: %d %s\n", refused, strerror(-refused)); exit(1); }
    stop();

    /* A new home. */
    assert(start(1) == 0);
    SAME(in(g_seen, "drive/kept"), "image 1");
    write_file(in(g_seen, "drive/changed"), "person");
    write_file(in(g_seen, "drive/own"), "person");
    int fd = open(in(g_seen, "settings"), O_RDWR);
    char *shared = mmap(NULL, 7, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    assert(fd >= 0 && shared != MAP_FAILED);
    memcpy(shared, "mapping", 7);
    assert(msync(shared, 7, MS_SYNC) == 0 && munmap(shared, 7) == 0 && fsync(fd) == 0 && close(fd) == 0);
    assert(unlink(in(g_seen, "drive/deleted")) == 0);
    assert(rename(in(g_seen, "drive/moved"), in(g_seen, "drive/new name")) == 0);
    /* The new folder of the person does not show the files of the old one. */
    assert(unlink(in(g_seen, "drive/program/data")) == 0 && rmdir(in(g_seen, "drive/program")) == 0);
    make_folder(in(g_seen, "drive/program"));
    write_file(in(g_seen, "drive/program/mine"), "person");
    make_folder(in(g_seen, "drive/short"));
    assert(rmdir(in(g_seen, "drive/short")) == 0);
    assert(strcmp(names(in(g_seen, "drive")), "changed kept new name own program/") == 0);
    stop();
    assert(strcmp(names(in(g_disk, "home/prefix/drive")),
                  "changed deleted? moved? new name own program/") == 0);

    /* The image has an update. The files of the home win. */
    write_file(in(g_image, "drive/kept"), "image 2");
    write_file(in(g_image, "drive/changed"), "image 2");
    write_file(in(g_image, "drive/deleted"), "image 2");
    write_file(in(g_image, "drive/added"), "image 2");
    write_file(in(g_image, "drive/program/data"), "image 2");
    assert(start(1) == 0);
    assert(strcmp(names(in(g_seen, "drive")), "added changed kept new name own program/") == 0);
    assert(strcmp(names(in(g_seen, "drive/program")), "mine") == 0);
    SAME(in(g_seen, "settings"), "mapping");
    SAME(in(g_seen, "drive/kept"), "image 2");
    SAME(in(g_seen, "drive/added"), "image 2");
    SAME(in(g_seen, "drive/changed"), "person");
    SAME(in(g_seen, "drive/own"), "person");
    SAME(in(g_seen, "drive/new name"), "image 1");
    /* The person can take a deleted name again and delete a folder of the home. */
    write_file(in(g_seen, "drive/deleted"), "person");
    assert(unlink(in(g_seen, "drive/program/mine")) == 0 && rmdir(in(g_seen, "drive/program")) == 0);
    assert(access(in(g_seen, "drive/program"), F_OK) != 0);
    stop();
    assert(start(1) == 0);
    SAME(in(g_seen, "drive/deleted"), "person");
    assert(strcmp(names(in(g_seen, "drive")), "added changed deleted kept new name own") == 0);
    stop();

    /* A home that a program filled before the overlay. */
    assert(rename(in(g_disk, "home/prefix"), in(g_disk, "home/first")) == 0);
    make_folder(in(g_disk, "home/prefix"));
    make_folder(in(g_disk, "home/prefix/drive"));
    write_file(in(g_disk, "home/prefix/settings"), "old home");
    write_file(in(g_disk, "home/prefix/drive/kept"), "old home");
    write_file(in(g_disk, "home/prefix/drive/old"), "old home");
    assert(start(1) == 0);
    SAME(in(g_seen, "settings"), "old home");
    SAME(in(g_seen, "drive/kept"), "old home");
    SAME(in(g_seen, "drive/old"), "old home");
    SAME(in(g_seen, "drive/added"), "image 2");
    stop();
    SAME(in(g_disk, "home/prefix/drive/old"), "old home");
}

static int64_t now_ms(void) { return clock_us() / 1000; }

/* Waits until the disk of the host has this text. Returns the time or -1 after 4 s. */
static int64_t ms_until(const char *path, const char *text) {
    int64_t start = now_ms();
    while (strcmp(read_file(on_disk(path)), text) != 0) {
        if (now_ms() - start > 4000) return -1;
        usleep(5000);
    }
    return now_ms() - start;
}

static void put_text(int fd, const char *text) { assert(write(fd, text, strlen(text)) == (ssize_t)strlen(text)); }

/* The programs write into the memory of Linux. The disk must have the text at the right moments. */
static void test_write_cache(int own_times) {
    struct stat home, files, seen, there;
    make_folder(on_disk("/mounts"));
    make_folder(on_disk("/mounts/docs"));
    unsetenv(VFS_LAYERS_ENV);
    serve_files();
    assert(stat(in(g_files, "home"), &home) == 0 && stat(g_files, &files) == 0 && home.st_dev != files.st_dev);

    /* An fsync and a close wait for the disk. */
    int fd = open(in(g_files, "home/draft"), O_RDWR | O_CREAT, 0644);
    assert(fd >= 0);
    put_text(fd, "one");
    SAME(on_disk("/home/draft"), "");
    assert(fsync(fd) == 0);
    SAME(on_disk("/home/draft"), "one");
    put_text(fd, " two");
    SAME(on_disk("/home/draft"), "one");
    assert(close(fd) == 0);
    SAME(on_disk("/home/draft"), "one two");
    assert(stat(in(g_files, "home/draft"), &seen) == 0 && stat(on_disk("/home/draft"), &there) == 0);
    assert(seen.st_size == 7 && seen.st_mtime == there.st_mtime);

    /* So does the end of a program without a close, and the end of a mapping. */
    pid_t program = fork();
    if (program == 0) {
        fd = open(in(g_files, "home/draft"), O_WRONLY | O_APPEND);
        put_text(fd, " end");
        _exit(0);
    }
    int status = 0;
    assert(waitpid(program, &status, 0) == program && status == 0);
    SAME(on_disk("/home/draft"), "one two end");
    fd = open(in(g_files, "home/draft"), O_RDWR);
    char *shared = mmap(NULL, 11, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    assert(fd >= 0 && shared != MAP_FAILED && close(fd) == 0);
    memcpy(shared, "ONE", 3);
    assert(munmap(shared, 11) == 0);
    SAME(on_disk("/home/draft"), "ONE two end");

    /* Linux writes the rest itself. The time is known. */
    fd = open(in(g_files, "home/draft"), O_WRONLY | O_TRUNC);
    put_text(fd, "later");
    if (own_times) {
        int64_t took = ms_until("/home/draft", "later");
        printf("test_vfs_layers: Linux writes an open file after %lld ms\n", (long long)took);
        assert(took >= 0 && took <= 2000);
        put_text(fd, " all");
        assert(send_all_writes() == 1);
        SAME(on_disk("/home/draft"), "later all");
    }
    assert(close(fd) == 0);

    /* The disk is full after three bytes. The program hears of it at the fsync or at the close. */
    for (int closes = 0; closes < 2; ++closes) {
        fd = open(in(g_files, "home/movie"), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        write_file(on_disk("/space"), "...");
        put_text(fd, "picture");
        errno = 0;
        assert((closes ? close(fd) : fsync(fd)) == -1 && errno == ENOSPC);
        assert(closes || close(fd) == 0);
        assert(unlink(on_disk("/space")) == 0);
        SAME(on_disk("/home/movie"), "pic");
        usleep(1100000);
        SAME(in(g_files, "home/movie"), "pic");
        assert(stat(in(g_files, "home/movie"), &seen) == 0 && seen.st_size == 3);
    }

    /* Another program of the desktop makes the file longer and shorter. Linux still has the old size then. An
     * open must not show a part of the new text or zeros after it. */
    static const char *const TEXTS[] = {"a much longer text", "short", "a much longer text", "short"};
    for (int i = 0; i < 4; ++i) {
        SAME(in(g_files, "home/movie"), i == 0 ? "pic" : TEXTS[i - 1]);
        write_file(on_disk("/home/movie"), TEXTS[i]);
        usleep(i < 2 ? 0 : 1100000);
        fd = open(in(g_files, "home/movie"), O_RDONLY);
        char text[64] = "";
        assert(fd >= 0 && read(fd, text, sizeof(text)) == (ssize_t)strlen(TEXTS[i]) && close(fd) == 0);
        SAME(in(g_files, "home/movie"), TEXTS[i]);
        assert(strcmp(text, TEXTS[i]) == 0);
    }
    /* The same at any moment of a read. The program sees no text, one whole text or an error, but no zeros.
     * After an error it opens the file again and gets the old or the new text. */
    pid_t person = fork();
    if (person == 0) {
        for (int i = 0;; ++i) {
            write_file(on_disk("/home/movie"), TEXTS[i % 2]);
            usleep(100);
        }
    }
    int reads = 0, refused = 0;
    for (time_t end = time(NULL) + 30; refused < 50; ++reads) {
        char text[64];
        ssize_t len = read_once(in(g_files, "home/movie"), text);
        /* The person can be between the cut and the write once more. */
        for (refused += len < 0; len <= 0; len = read_once(in(g_files, "home/movie"), text)) {
            assert(time(NULL) < end && (len == 0 || len == -ESTALE || len == -EIO));
        }
        assert((size_t)len == strlen(text) && (strcmp(text, TEXTS[0]) == 0 || strcmp(text, TEXTS[1]) == 0));
    }
    printf("test_vfs_layers: %d reads of a file that changes, %d got an error first\n", reads, refused);
    assert(kill(person, SIGKILL) == 0 && waitpid(person, &status, 0) == person);
    write_file(on_disk("/home/movie"), "short");
    sleep(1);
    SAME(in(g_files, "home/movie"), "short");
    fd = open(in(g_files, "home/movie"), O_WRONLY | O_APPEND);
    put_text(fd, " end");
    assert(close(fd) == 0);
    SAME(on_disk("/home/movie"), "short end");

    read_unsent_files("with the cache", 1);

    /* A folder outside the home has no cache for writes. */
    fd = open(in(g_files, "mounts/docs/letter"), O_WRONLY | O_CREAT, 0644);
    put_text(fd, "letter");
    SAME(on_disk("/mounts/docs/letter"), "letter");
    assert(close(fd) == 0);
    stop();

    /* Another guest can change the home. Then each write goes to the disk at once. */
    g_one_writer = 0;
    serve_files();
    assert(stat(in(g_files, "home"), &home) == 0 && stat(g_files, &files) == 0 && home.st_dev == files.st_dev);
    fd = open(in(g_files, "home/draft"), O_WRONLY | O_TRUNC);
    put_text(fd, "at once");
    SAME(on_disk("/home/draft"), "at once");
    assert(close(fd) == 0);
    for (const char **name = (const char *[]){"hole", "old", "mapped", "growing", NULL}; *name; ++name) {
        char path[64];
        snprintf(path, sizeof(path), "home/%s", *name);
        assert(unlink(in(g_files, path)) == 0);
    }
    read_unsent_files("without the cache", 0);
    stop();
}

/* The service changes these numbers of Linux. The machine of the test gets them back. */
static const char *const SETTINGS[] = {"/proc/sys/vm/dirty_writeback_centisecs", "/proc/sys/vm/dirty_expire_centisecs"};
static char g_settings[2][32];

static void put_settings_back(void) {
    for (int i = 0; i < 2; ++i) write_setting(SETTINGS[i], g_settings[i]);
}

/* The same steps again for a home with one writer. */
static void clean_folders(void) {
    char command[256];
    snprintf(command, sizeof(command), "rm -rf '%s' '%s'/*", on_disk("/home"), g_image);
    assert(system(command) == 0 && mkdir(on_disk("/home"), 0700) == 0);
    assert(chown(on_disk("/home"), 1000, 1000) == 0);
}
#endif

int main(void) {
    assert(mkdtemp(g_disk) != NULL && mkdir(on_disk("/home"), 0700) == 0);
    test_requests();
#ifdef __linux__
    if (geteuid() != 0) {
        fprintf(stderr, "test_vfs_layers: the overlay needs root\n");
        return 1;
    }
    /* A test in a user namespace has no "trusted" attributes. */
    g_attributes = access("/proc/self/uid_map", R_OK) == 0 && atoi(read_file("/proc/self/uid_map") + 11) != 0
                       ? ",userxattr" : "";
    assert(mkdtemp(g_image) != NULL && mkdtemp(g_guest) != NULL);
    assert(chmod(g_image, 0755) == 0 && chown(g_guest, 1000, 1000) == 0);
    assert(chmod(g_guest, 0755) == 0 && chown(g_disk, 1000, 1000) == 0);
    assert(chown(on_disk("/home"), 1000, 1000) == 0);
    snprintf(g_files, sizeof(g_files), "%s/files", g_guest);
    snprintf(g_ready, sizeof(g_ready), "%s/ready", g_guest);
    snprintf(g_seen, sizeof(g_seen), "%s/seen", g_guest);
    assert(mkdir(g_files, 0755) == 0 && mkdir(g_seen, 0755) == 0);
    assert(prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0);
    for (int i = 0; i < 2; ++i) snprintf(g_settings[i], sizeof(g_settings[i]), "%s", read_file(SETTINGS[i]));
    assert(atexit(put_settings_back) == 0);
    test_check_of_zeros();
    test_home();
    clean_folders();
    g_one_writer = 1;
    test_home();
    clean_folders();
    /* A user namespace cannot change these numbers. */
    test_write_cache(access(SETTINGS[0], W_OK) == 0);
    printf("test_vfs_layers: the disk has the writes of a home at the right moments\n");
    printf("test_vfs_layers: homes keep their changes on top of a prepared folder\n");
#else
    printf("test_vfs_layers: the requests of the marks\n");
#endif
    return 0;
}
