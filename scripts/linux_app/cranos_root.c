/* The first step of each Linux guest after its image is there: a root folder with /etc, /dev, /sys and the
 * environment of the programs.
 *
 *     cranos_root PROGRAM SCRIPT
 *
 * The start script of the kernel (linux_app.rs) or launch.sh starts it once with the path of launch.sh as
 * SCRIPT. Then it starts the program that goes on.
 *
 * One process does all of it. A shell needs a new process for each folder, link and mount. Each new process
 * costs a start 1 to 2 ms in the emulator.
 *
 * GTK starts bwrap for each image. The kernel rejects its pivot_root call on the initramfs root. bwrap also
 * needs a real /usr with the usual links to it. So the new root is a tmpfs over the old one, as
 * switch_root does it. A chroot without the move would disable user namespaces and the Chrome sandbox. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <net/if.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/sysinfo.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "x_server.h"

enum { PERSON = 1000, TMPFS = 0x01021994 };

_Noreturn static void stop(const char *step, const char *object) {
    fprintf(stderr, "cranos_root: %s %s: %s\n", step, object, strerror(errno));
    exit(1);
}

static void check(int bad, const char *step, const char *object) {
    if (bad) stop(step, object);
}

static void join(char *to, const char *folder, const char *name) {
    int n = snprintf(to, PATH_MAX, "%s/%s", folder, name);
    if (n < 0 || n >= PATH_MAX) {
        errno = ENAMETOOLONG;
        stop("path", name);
    }
}

static int is_folder(const char *path) {
    struct stat st;
    return !stat(path, &st) && S_ISDIR(st.st_mode);
}

/* Makes a folder and each missing one above it. */
static int make_folders(const char *path) {
    char part[PATH_MAX];
    if (snprintf(part, sizeof(part), "%s", path) >= (int)sizeof(part)) return -1;
    for (char *slash = strchr(part + 1, '/'); slash; slash = strchr(slash + 1, '/')) {
        *slash = '\0';
        if (mkdir(part, 0777) && errno != EEXIST) return -1;
        *slash = '/';
    }
    if (!mkdir(part, 0777) || (errno == EEXIST && is_folder(part))) return 0;
    return -1;
}

static void folder(const char *path) {
    check(make_folders(path), "folder", path);
}

/* Puts a link in the place of a file or of another link. A folder stays as it is. */
static int put_link(const char *target, const char *path) {
    struct stat st;
    if (!lstat(path, &st)) {
        if (S_ISDIR(st.st_mode)) return 0;
        if (unlink(path)) return -1;
    }
    return symlink(target, path);
}

static void make_link(const char *target, const char *path) {
    check(put_link(target, path), "link", path);
}

/* Calls `use` with the path and the name of each entry. */
static void each_entry(const char *from, void (*use)(const char *path, const char *name)) {
    char path[PATH_MAX];
    DIR *entries = opendir(from);
    check(!entries, "read", from);
    for (struct dirent *entry; (entry = readdir(entries));) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        join(path, strcmp(from, "/") ? from : "", entry->d_name);
        use(path, entry->d_name);
    }
    closedir(entries);
}

/* Shows an entry of the old root under the same name in the new one, which is the current folder. */
static void show_in_root(const char *path, const char *name) {
    static const char *const others[] = {"guest_root", "usr", "bin", "sbin", "lib", "lib64"};
    char target[PATH_MAX];
    struct stat st;
    for (size_t i = 0; i < sizeof(others) / sizeof(*others); i++)
        if (!strcmp(name, others[i])) return;
    if (*name == '.') return;
    check(lstat(path, &st), "read", path);
    if (S_ISLNK(st.st_mode)) {
        ssize_t n = readlink(path, target, sizeof(target) - 1);
        check(n <= 0, "read", path);
        target[n] = '\0';
        check(symlink(target, name), "link", path);
        return;
    }
    if (S_ISDIR(st.st_mode)) {
        check(mkdir(name, 0777), "folder", path);
    } else {
        int fd = open(name, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, st.st_mode & 0777);
        check(fd < 0, "file", path);
        close(fd);
    }
    check(mount(path, name, NULL, MS_BIND | MS_REC, NULL), "mount", path);
}

static void move_root(void) {
    check(mkdir("/guest_root", 0777), "folder", "/guest_root");
    check(mount("tmpfs", "/guest_root", "tmpfs", 0, "mode=0755"), "mount", "/guest_root");
    check(chdir("/guest_root"), "folder", "/guest_root");
    each_entry("/", show_in_root);
    check(mkdir("usr", 0777) || mount("/mnt/usr", "usr", NULL, MS_BIND | MS_REC, NULL), "mount", "/usr");
    check(symlink("usr/bin", "bin") || symlink("usr/bin", "sbin") || symlink("usr/lib", "lib") ||
          symlink("usr/lib", "lib64"), "link", "/bin");
    check(mount(".", "/", NULL, MS_MOVE, NULL) || chroot(".") || chdir("/"), "move", "the root");
    setenv("PWD", "/", 1);
    unsetenv("OLDPWD");
}

/* The identity of a machine is its own. No other entry of the image differs between two guests. */
static void show_in_etc(const char *path, const char *name) {
    char link[PATH_MAX];
    if (!strcmp(name, "machine-id")) return;
    join(link, "/etc", name);
    make_link(path, link);
}

static void show_in_fonts(const char *path, const char *name) {
    char link[PATH_MAX];
    join(link, "/etc/fonts", name);
    make_link(path, link);
}

/* Reads a short text without the ends of its last lines. */
static int read_text(const char *path, char *text, size_t size) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    ssize_t n = read(fd, text, size - 1);
    close(fd);
    if (n < 0) return -1;
    while (n > 0 && text[n - 1] == '\n') n--;
    text[n] = '\0';
    return 0;
}

static int write_text(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666);
    if (fd < 0) return -1;
    int bad = write(fd, text, strlen(text)) != (ssize_t)strlen(text);
    return close(fd) || bad;
}

/* Images from before the rules for the general font names have this one line. It gives one font for
 * sans-serif, serif and monospace. An image with other font settings keeps them. */
static void renew_fonts(void) {
    static const char *const old =
        "<fontconfig><dir>/usr/share/fonts</dir><cachedir>/tmp/fonts</cachedir></fontconfig>";
    char text[256];
    if (access("/mnt/cranos/fonts.conf", F_OK) || read_text("/mnt/etc/fonts/fonts.conf", text, sizeof(text)) ||
        strcmp(text, old)) return;
    check(unlink("/etc/fonts") || mkdir("/etc/fonts", 0777), "folder", "/etc/fonts");
    each_entry("/mnt/etc/fonts", show_in_fonts);
    make_link("/mnt/cranos/fonts.conf", "/etc/fonts/fonts.conf");
}

static void set_zone(void) {
    const char *folder_name = getenv("TZDIR"), *zone = getenv("TZ");
    char path[PATH_MAX];
    struct stat st;
    if (!folder_name || !*folder_name || !zone || !*zone) return;
    join(path, folder_name, zone);
    if (stat(path, &st) || !S_ISREG(st.st_mode)) return;
    make_link(path, "/etc/localtime");
    unsetenv("TZ");
    unsetenv("TZDIR");
}

static void name_machine(void) {
    char id[64], *to = id;
    check(read_text("/proc/sys/kernel/random/uuid", id, sizeof(id) - 1), "read", "the random number");
    for (const char *from = id; *from; from++)
        if (*from != '-') *to++ = *from;
    strcpy(to, "\n");
    check(write_text("/etc/machine-id", id), "write", "/etc/machine-id");
}

static void fill_etc(void) {
    folder("/etc");
    each_entry("/mnt/etc", show_in_etc);
    renew_fonts();
    set_zone();
    name_machine();
}

/* Parses CRANOS_MEMORY_MIB (64..=8192 MiB) into bytes, or returns 0 when unset or invalid. */
static unsigned long long configured_memory_bytes(void) {
    const char *raw = getenv("CRANOS_MEMORY_MIB");
    if (!raw || *raw < '0' || *raw > '9') return 0;
    for (const char *p = raw; *p; p++)
        if (*p < '0' || *p > '9') return 0;
    errno = 0;
    char *end = NULL;
    unsigned long long mib = strtoull(raw, &end, 10);
    if (errno || !end || *end != '\0' || mib < 64ULL || mib > 8192ULL) return 0;
    return mib * 1024ULL * 1024ULL;
}

/* The first program of the guest mounts /tmp with half of the memory. A stored Linux had less memory then,
 * or a container may carry an explicit CRANOS_MEMORY_MIB ceiling smaller than the common Linux. */
static void grow_tmp(unsigned long long limit_bytes) {
    struct statfs now;
    struct sysinfo memory;
    if (statfs("/tmp", &now) || now.f_type != TMPFS || !now.f_blocks || sysinfo(&memory)) return;
    unsigned long long total = (unsigned long long)memory.totalram * memory.mem_unit;
    unsigned long long current = (unsigned long long)now.f_blocks * (unsigned long long)now.f_bsize;
    if (limit_bytes > 0 && limit_bytes < total) {
        unsigned long long half_mib = (limit_bytes / 2) >> 20;
        if (half_mib < 32ULL) half_mib = 32ULL;
        char opts[48];
        snprintf(opts, sizeof(opts), "size=%llum", half_mib);
        check(mount(NULL, "/tmp", NULL, MS_REMOUNT, opts), "resize", "/tmp");
        return;
    }
    unsigned long long half = total / 2;
    if (half > current)
        check(mount(NULL, "/tmp", NULL, MS_REMOUNT, "size=50%"), "grow", "/tmp");
}

/* Places a dedicated container in /sys/fs/cgroup/container and applies memory.max when configured.
 * Leaves "zygote" (which creates per-app /sys/fs/cgroup/app-<id> children) and "base" untouched. */
static void setup_container_cgroup(const char *program, unsigned long long limit_bytes) {
    char buf[64];
    if (!strcmp(program, "zygote") || !strcmp(program, "base")) return;
    if (make_folders("/sys/fs/cgroup/container")) return;
    (void)!write_text("/sys/fs/cgroup/container/cgroup.procs", "0\n");
    /* The X server of the common Linux belongs to the container of its program. */
    pid_t number;
    int server = open_x_server(&number);
    if (server >= 0) {
        close(server);
        snprintf(buf, sizeof(buf), "%d\n", (int)number);
        (void)!write_text("/sys/fs/cgroup/container/cgroup.procs", buf);
    }
    if (access("/sys/fs/cgroup/container/memory.max", W_OK) != 0)
        (void)!write_text("/sys/fs/cgroup/cgroup.subtree_control", "+memory +pids\n");
    if (limit_bytes > 0) {
        snprintf(buf, sizeof(buf), "%llu\n", limit_bytes);
        (void)!write_text("/sys/fs/cgroup/container/memory.max", buf);
    }
}

static void set_up_devices(void) {
    static const char *const files[][2] = {{"/proc/self/fd", "/dev/fd"}, {"/proc/self/fd/0", "/dev/stdin"},
                                           {"/proc/self/fd/1", "/dev/stdout"}, {"/proc/self/fd/2", "/dev/stderr"}};
    struct stat pts, dev, clone;
    folder("/dev/shm");
    folder("/dev/pts");
    for (size_t i = 0; i < sizeof(files) / sizeof(*files); i++) make_link(files[i][0], files[i][1]);
    check(mount("tmpfs", "/dev/shm", "tmpfs", 0, "mode=1777,size=192m"), "mount", "/dev/shm");
    /* A program without a terminal can go on when the rest fails. */
    if (!stat("/dev/pts", &pts) && !stat("/dev", &dev) && pts.st_dev == dev.st_dev &&
        mount("devpts", "/dev/pts", "devpts", 0, "newinstance,ptmxmode=0666,mode=0620"))
        (void)!mount("devpts", "/dev/pts", "devpts", 0, NULL);
    if (!stat("/dev/pts/ptmx", &clone) && S_ISCHR(clone.st_mode)) (void)!put_link("/dev/pts/ptmx", "/dev/ptmx");
    (void)!chmod("/dev/ptmx", 0666);
    (void)!chmod("/dev/pts/ptmx", 0666);
    if (access("/dev/fuse", F_OK) && !access("/proc/modules", R_OK)) {
        int module = open("/mnt/fuse.ko", O_RDONLY | O_CLOEXEC);
        if (module >= 0) {
            if (syscall(SYS_finit_module, module, "", 0)) perror("cranos_root: /mnt/fuse.ko");
            close(module);
        }
    }
}

static void start_loopback(void) {
    struct ifreq request = {.ifr_name = "lo"};
    int fd = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    check(fd < 0 || ioctl(fd, SIOCGIFFLAGS, &request), "network", "lo");
    request.ifr_flags |= IFF_UP;
    check(ioctl(fd, SIOCSIFFLAGS, &request), "network", "lo");
    close(fd);
}

static void own_folder(const char *path) {
    folder(path);
    check(chown(path, PERSON, PERSON) || chmod(path, 0700), "owner", path);
}

static void set_up_folders(const char *program, unsigned long long limit_bytes) {
    folder("/var/tmp");
    folder("/var/cache");
    folder("/run");
    folder("/sys");
    folder("/tmp/.X11-unix");
    if (!access(X_SERVER_SOCKETS, F_OK))
        check(mount(X_SERVER_SOCKETS, "/tmp/.X11-unix", NULL, MS_BIND, NULL), "mount", "/tmp/.X11-unix");
    make_link("/mnt/opt", "/opt");
    check(mount("sysfs", "/sys", "sysfs", 0, NULL), "mount", "/sys");
    grow_tmp(limit_bytes);
    check(chmod("/var/tmp", 01777) || chmod("/tmp", 01777) || chmod("/tmp/.X11-unix", 01777), "rights", "/tmp");
    /* The private data of an overlay stays outside of the folders that a program can write. */
    check(mkdir("/tmp/volume", 0700), "folder", "/tmp/volume");
    own_folder("/tmp/home");
    own_folder("/tmp/run");
    if (!make_folders("/sys/fs/cgroup") && !mount("cgroup2", "/sys/fs/cgroup", "cgroup2", 0, NULL)) {
        (void)!write_text("/sys/fs/cgroup/cgroup.subtree_control", "+memory +pids\n");
        setup_container_cgroup(program, limit_bytes);
    }
}

/* Writes `before`, the value of a variable or its usual value, and `after` into the variable. */
static void extend(const char *name, const char *before, const char *usual, const char *after) {
    const char *now = getenv(name);
    char *text;
    check(asprintf(&text, "%s%s%s", before, now && *now ? now : usual, after) < 0 || setenv(name, text, 1), "set", name);
    free(text);
}

/* The X server compiles its first keyboard table at each start. An image from an older builder has no copy of
 * the result. The program of the guest tools has one and gives all other work to the program of the image. */
static void keep_keyboard_table(void) {
    if (!access("/mnt/cranos/xkb/xkbcomp", X_OK) && !access("/usr/bin/xkbcomp", X_OK))
        (void)!mount("/mnt/cranos/xkb/xkbcomp", "/usr/bin/xkbcomp", NULL, MS_BIND, NULL);
}

static void set_environment(void) {
    /* An image from an older builder has no program that gives a link to the desktop. */
    if (!access("/mnt/cranos/bin/xdg-open", X_OK) && access("/mnt/usr/share/applications/cranos-open.desktop", F_OK)) {
        extend("PATH", "/mnt/cranos/bin:", "/usr/bin", "");
        setenv("XDG_DATA_DIRS", "/mnt/cranos/share:/usr/share:/usr/local/share", 1);
    }
    /* The desktop draws the title bar with its buttons. These defaults tell a program that draws its own
     * title bar to put no buttons there. GTK reads the last folder last, then the home of the person. A
     * portal of the image finds the service with the look of the desktop there. */
    if (!is_folder("/mnt/cranos/window")) return;
    extend("XDG_CONFIG_DIRS", "", "/etc/xdg", ":/mnt/cranos/window");
    extend("XDG_DATA_DIRS", "", "/usr/share:/usr/local/share", ":/mnt/cranos/window");
    if (access("/etc/dconf/profile/user", F_OK)) {
        setenv("DCONF_PROFILE", "/mnt/cranos/window/dconf-profile", 1);
        /* The database "cranos_look" of the profile. An older desktop does not give the look. */
        folder("/tmp/run/dconf-service");
        make_link(access("/tools/look.db", F_OK) ? "/mnt/cranos/window/dconf" : "/tools/look.db",
                  "/tmp/run/dconf-service/cranos_look");
        check(chown("/tmp/run/dconf-service", PERSON, PERSON), "owner", "/tmp/run/dconf-service");
    }
    if (access("/etc/glib-2.0/settings/defaults", F_OK) && !make_folders("/etc/glib-2.0/settings"))
        (void)!symlink("/mnt/cranos/window/gsettings", "/etc/glib-2.0/settings/defaults");
}

int main(int argc, char **argv) {
    if (argc != 3) return 64;
    unsigned long long limit_bytes = configured_memory_bytes();
    move_root();
    fill_etc();
    set_up_folders(argv[1], limit_bytes);
    set_up_devices();
    start_loopback();
    keep_keyboard_table();
    set_environment();
    setenv("CRANOS_SKIP_BASE_INIT", "1", 1);
    /* A copy of the stored Linux has its image now. This program starts a session without a shell. It starts
     * launch.sh for a session that needs one. */
    const char *fork = getenv("CRANOS_LINUX_FORK");
    if (fork && !strcmp(fork, "1") && strcmp(argv[1], "base") && !access("/mnt/etc/cran-init-v1", F_OK))
        execl("/mnt/cranos_init", "/mnt/cranos_init", argv[1], (char *)NULL);
    end_x_server();
    execl("/usr/bin/bash", "/usr/bin/bash", argv[2], argv[1], (char *)NULL);
    stop("start", argv[2]);
}
