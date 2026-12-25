// Test-only initramfs PID 1 for a private QEMU microvm. The installed CranOS
// init uses VMMCALL. This probe reports to the guest serial console instead.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <glob.h>
#include <linux/fs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/klog.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static void fail(const char *step) {
    int e = errno;
    char messages[65536];
    int n = klogctl(3, messages, sizeof(messages) - 1);
    if (n > 0) {
        messages[n] = 0;
        for (char *msg = strtok(messages, "\n"); msg; msg = strtok(NULL, "\n"))
            if (strstr(msg, "virtio") || strstr(msg, "drm") || strstr(msg, "error")) puts(msg);
    }
    printf("PROBE-FAIL %s (%s)\n", step, strerror(e));
    for (;;) pause();
}

static void check(int result, const char *step) {
    if (result < 0) fail(step);
}

static void mark(const char *step) {
    struct timespec now;
    check(clock_gettime(CLOCK_BOOTTIME, &now), "clock");
    printf("PROBE-%s %ld\n", step, now.tv_sec * 1000 + now.tv_nsec / 1000000);
}

static void optional_modules(void) {
    FILE *list = fopen("/load", "r");
    if (!list) return;
    char line[4096], options[4096] = {0};
    FILE *cmdline = fopen("/proc/cmdline", "r");
    if (!cmdline || !fgets(line, sizeof(line), cmdline)) fail("command line");
    fclose(cmdline);
    for (char *word = strtok(line, " \n"); word; word = strtok(NULL, " \n")) {
        if (!strncmp(word, "virtio_mmio.device=", strlen("virtio_mmio.device="))) {
            if (strlen(options) + strlen(word) + 2 > sizeof(options)) fail("MMIO options");
            strcat(options, word + strlen("virtio_mmio."));
            strcat(options, " ");
        }
    }
    while (fgets(line, sizeof(line), list)) {
        line[strcspn(line, "\n")] = 0;
        int fd = open(line, O_RDONLY | O_CLOEXEC);
        check(fd, line);
        const char *args = !strcmp(line, "/virtio_mmio.ko") ? options :
            !strcmp(line, "/snd-aloop.ko") ? "index=0 id=Loopback pcm_substreams=1" : "";
        check(syscall(SYS_finit_module, fd, args, 0), line);
        close(fd);
    }
    fclose(list);
}

static int device(const char *path) {
    struct stat st;
    return !stat(path, &st) && S_ISCHR(st.st_mode);
}

// The launcher needs the port mapping when Linux omits the tty parent.
static void console_ports(void) {
    if (!device("/dev/hvc0") || !device("/dev/hvc1")) fail("virtio-console");
    check(mount("debugfs", "/sys/kernel/debug", "debugfs",
                MS_RDONLY | MS_NOSUID | MS_NODEV | MS_NOEXEC, NULL), "console metadata");
    glob_t ports = {0};
    if (glob("/sys/kernel/debug/virtio-ports/vport*p0", 0, NULL, &ports) || ports.gl_pathc != 2)
        fail("console port count");
    unsigned found = 0;
    for (size_t i = 0; i < ports.gl_pathc; i++) {
        FILE *f = fopen(ports.gl_pathv[i], "r");
        if (!f) fail("console port metadata");
        char line[256];
        unsigned number;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "console_vtermno: %u", &number) == 1 && (number == 1 || number == 2))
                found |= 1u << (number - 1);
        }
        fclose(f);
    }
    globfree(&ports);
    check(umount("/sys/kernel/debug"), "release console metadata");
    if (found != 3) fail("console numbers");
}

int main(void) {
    check(mount("devtmpfs", "/dev", "devtmpfs", 0, NULL), "devtmpfs");
    int fd = open("/dev/console", O_RDWR);
    check(fd, "console");
    for (int i = 0; i < 3; i++) check(dup2(fd, i), "dup");
    if (fd > 2) close(fd);
    setbuf(stdout, NULL);
    mark("INIT");
    check(mount("proc", "/proc", "proc", 0, NULL), "proc");
    check(access("/proc/self/io", R_OK), "written bytes of a process");
    check(mount("sysfs", "/sys", "sysfs", 0, NULL), "sysfs");
    check(mount("tmpfs", "/tmp", "tmpfs", 0, "mode=1777"), "tmpfs");
    optional_modules();
    for (unsigned i = 0; i < 200; ++i) {
        if (!access("/dev/vda", F_OK) && device("/dev/dri/card0") && device("/dev/hvc1")) break;
        usleep(5000);
    }
    fd = open("/dev/vda", O_RDONLY);
    check(fd, "virtio-blk");
    int ro = 0;
    check(ioctl(fd, BLKROGET, &ro), "block flags");
    close(fd);
    if (!ro) fail("expected read-only disk");
    check(mount("/dev/vda", "/mnt", "ext4", MS_RDONLY, "noload"), "ext4");
    if (access("/mnt/etc/cran-guest", R_OK))
        fail(errno == ENOENT ? "missing app marker" : "application image");
    if (!device("/dev/dri/card0")) fail("virtio-gpu");
    console_ports();
    if (!device("/dev/fuse")) fail("fuse");
    if (!device("/dev/net/tun")) fail("tun");
    int audio = !access("/audio.html", R_OK);
    // The packaged launcher loads its own sound modules in the audio test.
    if (!audio && (!device("/dev/snd/pcmC0D0p") || !device("/dev/snd/pcmC0D1c"))) fail("snd-aloop");
    check(mkdir("/tmp/upper", 0700), "upper");
    check(mkdir("/tmp/work", 0700), "work");
    check(mkdir("/tmp/view", 0700), "view");
    check(mount("overlay", "/tmp/view", "overlay", 0,
                "lowerdir=/mnt/etc,upperdir=/tmp/upper,workdir=/tmp/work"), "overlay");
    check(unlink("/tmp/view/cran-guest"), "overlay write");
    check(access("/mnt/etc/cran-guest", R_OK), "unchanged lower layer");
    check(umount("/tmp/view"), "release overlay");
    mark("READY");
    if (audio) {
        check(access("/mnt/etc/cran-audio-v1", R_OK), "missing audio support");
        check(access("/mnt/vr_audio", X_OK), "missing speaker bridge");
        check(mount("/listen", "/mnt/vr_audio", NULL, MS_BIND, NULL), "speaker observer");
        check(mount("/pixels", "/mnt/x11", NULL, MS_BIND, NULL), "click observer");
        check(setenv("CRANOS_AUDIO", "1", 1), "speaker grant");
    } else if (access("/mnt/page.html", F_OK)) {
        for (;;) pause();
    }
    check(umount("/sys"), "release sysfs");
    check(symlink("/mnt/usr", "/usr"), "usr");
    check(symlink("/usr/lib", "/lib"), "lib");
    check(symlink("/usr/lib", "/lib64"), "lib64");
    check(symlink("/usr/bin", "/bin"), "bin");
    check(setenv("PATH", "/usr/bin:/bin", 1), "PATH");
    check(setenv("CRANOS_OPEN_FILE", audio ? "/audio.html" : "/mnt/page.html", 1), "fixture");
    pid_t child = fork();
    check(child, "fork");
    if (!child) {
        execl("/usr/bin/bash", "bash", "/mnt/launch.sh", "chrome", NULL);
        _exit(127);
    }
    int status;
    check(waitpid(child, &status, 0), "launcher exit");
    printf("PROBE-FAIL launcher status=%d\n", status);
    for (;;) pause();
}
