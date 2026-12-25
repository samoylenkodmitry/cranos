/*
 * Checks the changes of a home on top of a prepared folder of an image. The real overlayfs of Linux has its
 * upper folder in vfs_ro.c, and the host side of vfs_ro.c is a folder with real files. The second turn also
 * collects the changes. Needs root on Linux.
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
#include <sys/syscall.h>
#define main vfs_ro_main
#include "vfs_ro.c"
#undef main
#else
#define CRANOS_VFS_RO_TEST_LIB 1
#include "vfs_ro.c"
#endif
#include "vfs_folder_host.h"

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
    assert(vfs_state_init(&g_st) == 0);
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
static pid_t g_service;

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

/* Starts the service and puts the changes in `home/prefix` on top of the image. launch.sh does the same. */
static int start(int layers) {
    static char options[1024];
    (void)unlink(g_ready);
    if (layers) setenv(VFS_LAYERS_ENV, "1", 1); else unsetenv(VFS_LAYERS_ENV);
    g_service = fork();
    assert(g_service >= 0);
    if (g_service == 0) {
        char *arguments[] = {"vfs_ro", "--rw", g_files, g_ready, NULL};
        assert(freopen("/dev/null", "w", stdout) != NULL);
        _exit(vfs_ro_main(4, arguments));
    }
    for (int i = 0; i < 500 && access(g_ready, F_OK) != 0; ++i) usleep(10000);
    assert(access(g_ready, F_OK) == 0);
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
    assert(umount(g_files) == 0);
    assert(waitpid(g_service, &status, 0) == g_service && WIFEXITED(status) && WEXITSTATUS(status) == 0);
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

static void remove_all(const char *folder) {
    pid_t child = fork();
    int status = 0;
    if (child == 0) {
        execlp("find", "find", folder, "-mindepth", "1", "-delete", (char *)NULL);
        _exit(127);
    }
    assert(child > 0 && waitpid(child, &status, 0) == child && status == 0);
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
    test_home();
    remove_all(g_image);
    remove_all(on_disk("/home"));
    g_list = 0;
    test_home();
    printf("test_vfs_layers: homes keep their changes on top of a prepared folder\n");
#else
    printf("test_vfs_layers: the requests of the marks\n");
#endif
    return 0;
}
