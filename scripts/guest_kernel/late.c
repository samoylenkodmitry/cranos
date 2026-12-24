// Test-only first program of a guest without disks. The test stores the memory of this guest and
// loads it into a machine with two disks. The program then binds both and uses them.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static void stop(const char *step) {
    printf("LATE-FAIL %s (%s)\n", step, strerror(errno));
    for (;;) pause();
}

static void check(int failed, const char *step) {
    if (failed) stop(step);
}

/* The driver looks at the address again. The kernel answers after it made the disk. */
static int bind_device(const char *name) {
    int fd = open("/sys/bus/platform/drivers/virtio-mmio/bind", O_WRONLY);
    check(fd < 0, "driver");
    int failed = write(fd, name, strlen(name)) < 0;
    int error = errno;
    close(fd);
    errno = error;
    return failed;
}

static void wait_for(char want) {
    char got = 0;
    while (got != want) check(read(0, &got, 1) != 1, "serial line");
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    check(mount("proc", "/proc", "proc", 0, NULL), "proc");
    check(mount("sysfs", "/sys", "sysfs", 0, NULL), "sysfs");
    check(mount("devtmpfs", "/dev", "devtmpfs", 0, NULL) && errno != EBUSY, "devtmpfs");
    // The driver must know the addresses without a device behind them, and it must stay usable.
    check(access("/sys/bus/platform/devices/virtio-mmio.1", F_OK), "device names");
    check(!access("/dev/vda", F_OK) || !bind_device("virtio-mmio.0"), "a disk before the wake");
    puts("LATE-STORE");
    wait_for('w');
    struct timespec from, to;
    clock_gettime(CLOCK_MONOTONIC, &from);
    check(bind_device("virtio-mmio.0"), "image disk");
    check(bind_device("virtio-mmio.1"), "work disk");
    check(mount("/dev/vda", "/image", "ext4", MS_RDONLY, NULL), "mount of the image");
    check(mount("/dev/vdb", "/work", "ext4", 0, NULL), "mount of the work disk");
    clock_gettime(CLOCK_MONOTONIC, &to);
    char text[64] = {0};
    int in = open("/image/name", O_RDONLY);
    check(in < 0 || read(in, text, sizeof text - 1) < 1, "file of the image");
    check(open("/image/new", O_WRONLY | O_CREAT, 0600) >= 0, "write protection");
    int out = open("/work/copy", O_WRONLY | O_CREAT | O_EXCL, 0600);
    check(out < 0 || write(out, text, strlen(text)) != (ssize_t)strlen(text) || fsync(out), "file of the work disk");
    check(close(out) || umount("/work"), "end of the work disk");
    printf("LATE-DONE %ld\n", (to.tv_sec - from.tv_sec) * 1000000 + (to.tv_nsec - from.tv_nsec) / 1000);
    for (;;) pause();
}
