/* Host test: images with other contents get the right mixture of tools. It uses its own mounts. */
#define CRANOS_TEST
#include "guest_tools.c"
#include <assert.h>
#include <sched.h>

static char g_root[] = "/tmp/cranos-tools-XXXXXX";

static const char *in(const char *path) {
    static char names[4][PATH_MAX];
    static int next;
    char *name = names[next++ % 4];
    snprintf(name, PATH_MAX, "%s/%s", g_root, path);
    return name;
}

static void file(const char *path, const char *text) {
    const char *full = in(path);
    int fd = open(full, O_WRONLY | O_CREAT | O_TRUNC, 0755);
    assert(fd >= 0 && write(fd, text, strlen(text)) == (ssize_t)strlen(text) && !close(fd));
}

static int is(const char *path, const char *text) {
    char found[64] = "";
    int fd = open(in(path), O_RDONLY);
    if (fd < 0) return !text;
    ssize_t n = read(fd, found, sizeof(found) - 1);
    close(fd);
    return text && n == (ssize_t)strlen(text) && !strcmp(found, text);
}

static int g_known, g_passed;

static int run(void) {
    char image[PATH_MAX], tools[PATH_MAX], out[PATH_MAX];
    snprintf(image, sizeof(image), "%s", in("image"));
    snprintf(tools, sizeof(tools), "%s", in("tools"));
    snprintf(out, sizeof(out), "%s", in("mnt"));
    assert(!mount("mnt", out, "tmpfs", 0, "mode=0755,size=1m"));
    return set_up(&(struct place){image, tools, out}, g_known, &g_passed);
}

static void fresh(void) {
    assert(!umount2(in("mnt"), MNT_DETACH));
}

static void write_id(const char *path, unsigned id) {
    char line[32];
    int n = snprintf(line, sizeof(line), "0 %u 1\n", id), fd = open(path, O_WRONLY);
    assert(fd >= 0 && write(fd, line, (size_t)n) == n && !close(fd));
}

/* Root has its own mounts. Another user needs a user namespace for them. */
static void own_mounts(void) {
    unsigned user = getuid(), group = getgid();
    if (user == 0) {
        assert(!unshare(CLONE_NEWNS));
    } else {
        assert(!unshare(CLONE_NEWNS | CLONE_NEWUSER));
        int fd = open("/proc/self/setgroups", O_WRONLY);
        assert(fd >= 0 && write(fd, "deny", 4) == 4 && !close(fd));
        write_id("/proc/self/uid_map", user);
        write_id("/proc/self/gid_map", group);
    }
    assert(!mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL));
}

static void clock_steps(void) {
    const int64_t second = CLOCK_SECOND, at = 1798079879;
    struct timespec now = {.tv_sec = at, .tv_nsec = 200000000}, right = {0};
    /* CranOS does not know the time, or it refuses. */
    assert(!clock_is_wrong(0, now, &right) && !clock_is_wrong(UINT64_MAX, now, &right));
    /* An answer in seconds has no part of a second. */
    assert(!clock_is_wrong(at + 1, now, &right) && !clock_is_wrong(at - 1, now, &right) && !right.tv_sec);
    assert(clock_is_wrong(at + 3, now, &right) && right.tv_sec == at + 3 && right.tv_nsec == 0);
    assert(clock_is_wrong(at - 86400, now, &right) && right.tv_sec == at - 86400);
    /* An exact answer corrects half a second. */
    assert(!clock_is_wrong(at * second + 600000000, now, &right));
    assert(!clock_is_wrong((at - 1) * second + 800000000, now, &right));
    assert(clock_is_wrong(at * second + 700000000, now, &right) && right.tv_sec == at && right.tv_nsec == 700000000);
    assert(clock_is_wrong((at + 157680000) * second + 5, now, &right) && right.tv_sec == at + 157680000 && right.tv_nsec == 5);
}

int main(void) {
    /* A computer without CranOS has no answer. The program goes on after each question. */
    assert(tell_tests(4, 1) != 1 && tell_tests(5, 1) != 1);
    clock_steps();
    own_mounts();
    assert(mkdtemp(g_root));
    const char *folders[] = {"image", "image/etc", "image/etc/fonts", "image/usr", "image/usr/bin", "image/apps",
                             "tools", "tools/etc", "tools/apps", "mnt"};
    for (size_t i = 0; i < sizeof(folders) / sizeof(*folders); i++) assert(!mkdir(in(folders[i]), 0755));
    file("image/launch.sh", "old launch");
    file("image/x11", "old x11");
    file("image/keeper", "old keeper");
    file("image/etc/cran-guest", "1");
    file("image/etc/hosts", "hosts");
    file("image/etc/fonts/one", "font");
    file("image/usr/bin/bash", "bash");
    file("image/apps/chrome.sh", "chrome");
    assert(!symlink("usr/bin", in("image/bin")));
    file("tools/launch.sh", "new launch");
    file("tools/open_again.sh", "again");
    file("tools/vfs_ro", "new vfs");
    file("tools/many", "one program");
    assert(!symlink(in("tools/many"), in("tools/keeper")));
    file("tools/x11", "#!/bin/sh\n[ \"$1\" = --self-test ] && [ \"$LD_BIND_NOW\" = 1 ]\n");
    file("tools/etc/cran-x11-v2", "1");
    file("tools/etc/cran-vfs-daemon-v1", "1");
    file("tools/etc/cran-guest", "2");
    file("tools/apps/shared.sh", "shared");
    file("tools/new", "#!/bin/sh\n");
    file("tools/etc/for-new", "1");
    file("tools/etc/for-one", "2");
    file("tools/etc/not-with-one", "3");
    file("tools/etc/not-with-two", "4");
    file("tools/list",
         "launch.sh launch.sh\nkeeper keeper\nx11 x11 test\netc/cran-x11-v2 x11\nvfs_ro vfs_ro\n"
         "etc/cran-vfs-daemon-v1 vfs_ro\nopen_again.sh -\napps/shared.sh launch.sh\netc/cran-guest etc/cran-guest\n"
         "new usr/bin/bash test\netc/for-new new\netc/for-one etc/fonts/two\n"
         "etc/not-with-one new !etc/fonts/one\netc/not-with-two new !etc/fonts/two\n");

    /* A tool replaces the copy of the image. An image without vfs_ro gets neither it nor its marker. */
    assert(run() == 0);
    assert(is("mnt/keeper", "one program") && is("image/keeper", "old keeper"));
    assert(is("mnt/launch.sh", "new launch") && is("mnt/open_again.sh", "again") && !is("mnt/x11", "old x11"));
    assert(is("mnt/etc/cran-x11-v2", "1") && is("mnt/etc/hosts", "hosts") && is("mnt/etc/cran-guest", "2"));
    assert(is("mnt/etc/fonts/one", "font") && is("mnt/vfs_ro", NULL) && is("mnt/etc/cran-vfs-daemon-v1", NULL));
    assert(is("mnt/usr/bin/bash", "bash") && is("mnt/bin/bash", "bash"));
    assert(is("mnt/apps/chrome.sh", "chrome") && is("mnt/apps/shared.sh", "shared"));
    assert(is("image/launch.sh", "old launch") && is("image/x11", "old x11") && is("image/etc/cran-guest", "1"));
    /* A file can need a tool that the image did not have. It can stay away from an image with another file. */
    assert(is("mnt/new", "#!/bin/sh\n") && is("mnt/etc/for-new", "1") && is("mnt/etc/for-one", NULL));
    assert(is("mnt/etc/not-with-one", NULL) && is("mnt/etc/not-with-two", "4"));
    /* A program finds itself below the old path. Its settings hold this path. */
    char real[PATH_MAX];
    assert(realpath(in("mnt/bin/bash"), real) && !strcmp(real, in("mnt/usr/bin/bash")));
    fresh();

    /* A tool that does not start leaves the copy of the image and takes its marker with it. */
    const char *broken[] = {"#!/bin/sh\nexit 1\n", "#!/no/loader\n", "#!/bin/sh\nkill -SEGV $$\n", "#!/bin/sh\nexec sleep 60\n"};
    for (size_t i = 0; i < sizeof(broken) / sizeof(*broken); i++) {
        file("tools/x11", broken[i]);
        assert(run() == 0);
        assert(is("mnt/x11", "old x11") && is("mnt/etc/cran-x11-v2", NULL) && is("mnt/launch.sh", "new launch"));
        assert(is("tools/kept", "CranOS keeps x11 of this image. The new one does not start.\n"));
        fresh();
    }

    /* The tests run beside each other. This one ends only after the test of a later tool. */
    char wait[PATH_MAX + 64], done[PATH_MAX + 64];
    snprintf(wait, sizeof(wait), "#!/bin/sh\nuntil [ -e %s ]; do sleep .01; done\n", in("tools/seen"));
    snprintf(done, sizeof(done), "#!/bin/sh\n: > %s\n", in("tools/seen"));
    file("tools/x11", wait);
    file("tools/new", done);
    assert(run() == 0);
    assert(!is("mnt/x11", "old x11") && is("mnt/etc/cran-x11-v2", "1") && is("mnt/etc/for-new", "1"));
    assert(g_passed);
    fresh();

    file("tools/new", "#!/bin/sh\nexit 1\n");
    assert(run() == 0);
    assert(is("mnt/new", NULL) && is("mnt/etc/for-new", NULL) && is("mnt/etc/not-with-two", NULL));
    /* One tool of the two does not start, so the next guest must test again. */
    assert(!g_passed);
    fresh();

    /* CranOS knows this image, so no tool starts for a test. */
    char seen[PATH_MAX + 64];
    snprintf(seen, sizeof(seen), "#!/bin/sh\n: > %s\nexit 1\n", in("tools/tested"));
    file("tools/new", seen);
    g_known = 1;
    assert(run() == 0);
    assert(!is("mnt/new", NULL) && is("mnt/etc/for-new", "1") && is("tools/tested", NULL) && !g_passed);
    fresh();
    g_known = 0;

    /* The name of the libraries stays the same until one of them changes. */
    file("image/etc/ld.so.cache", "list");
    uint64_t before = name_of_libraries(in("image"));
    if (before) {
        assert(before < 1ULL << 56 && before == name_of_libraries(in("image")));
        file("image/etc/ld.so.cache", "longer list");
        assert(name_of_libraries(in("image")) != before);
    }
    assert(!name_of_libraries(in("missing")) && !unlink(in("image/etc/ld.so.cache")));

    /* The look of the desktop is one digit. An answer without a look and a known look write nothing. */
    char shown = 0;
    file("tools/look-1", "dark settings");
    file("tools/look-2", "light settings");
    assert(!show_look(in("tools"), 1766600000, &shown));
    assert(is("tools/look", NULL) && is("tools/look.db", NULL) && !shown);
    assert(!show_look(in("tools"), 2, &shown));
    assert(is("tools/look", "2") && is("tools/look.db", "light settings") && shown == '2');
    /* A program with the open old file reads a zero there and opens the new one. */
    int old = open(in("tools/look.db"), O_RDONLY);
    char first = 'x';
    assert(show_look(in("tools"), 1, &shown) && pread(old, &first, 1, 0) == 1 && first == 0);
    close(old);
    assert(!show_look(in("tools"), 0, &shown));
    assert(is("tools/look", "1") && is("tools/look.db", "dark settings") && shown == '1');
    file("tools/look", "x");
    assert(!show_look(in("tools"), 1, &shown));
    assert(is("tools/look", "x"));
    /* A guest without the settings still learns the look. */
    assert(!unlink(in("tools/look-2")) && show_look(in("tools"), 2, &shown));
    assert(is("tools/look.db", "dark settings") && shown == '2');

    /* The package builder and a marked image keep their own tools. */
    const char *signs[] = {"image/arch_pkg.py", "image/etc/cran-own-tools"};
    for (size_t i = 0; i < sizeof(signs) / sizeof(*signs); i++) {
        assert(!keeps_own_tools(in("image")));
        file(signs[i], "1");
        assert(keeps_own_tools(in("image")));
        assert(!unlink(in(signs[i])));
    }
    assert(keeps_own_tools(in("mnt")));

    /* Without a list nothing is right. The caller then uses the image alone. */
    assert(!unlink(in("tools/list")) && run() != 0);
    fresh();
    char command[64];
    snprintf(command, sizeof(command), "rm -rf %s", g_root);
    assert(!system(command));
    puts("test_guest_tools: images get the tools that work");
    return 0;
}
