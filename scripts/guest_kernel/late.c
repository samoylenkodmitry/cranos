// Test-only first program of a guest without disks. The test stores the memory of this guest and
// loads it into a machine with two disks. The program then binds both and uses them.
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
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

/* The ticks of all processors since the boot. */
static long ticks(void) {
    char line[4096];
    long sum = -1;
    FILE *in = fopen("/proc/interrupts", "r");
    while (in && fgets(line, sizeof line, in)) {
        char *at = strstr(line, "LOC:"), *end = NULL;
        if (!at) continue;
        sum = 0;
        for (at += 4;; at = end) {
            long count = strtol(at, &end, 10);
            if (end == at) break;
            sum += count;
        }
    }
    if (in) fclose(in);
    return sum;
}

/* The finished read requests of a disk. */
static long reads(const char *stat_file) {
    long count = -1;
    FILE *in = fopen(stat_file, "r");
    check(!in || fscanf(in, "%ld", &count) != 1, "numbers of the disk");
    fclose(in);
    return count;
}

/* A program that sleeps while CranOS stores the guest. Its timer must fire after the wake. */
static volatile int *start_sleeper(void) {
    volatile int *woke = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    check(woke == MAP_FAILED, "shared memory");
    pid_t child = fork();
    check(child < 0, "second process");
    if (child == 0) {
        sleep(8);
        *woke = 1;
        _exit(0);
    }
    return woke;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    check(mount("proc", "/proc", "proc", 0, NULL), "proc");
    check(mount("sysfs", "/sys", "sysfs", 0, NULL), "sysfs");
    check(mount("devtmpfs", "/dev", "devtmpfs", 0, NULL) && errno != EBUSY, "devtmpfs");
    // The driver must know the addresses without a device behind them, and it must stay usable.
    check(access("/sys/bus/platform/devices/virtio-mmio.1", F_OK), "device names");
    check(!access("/dev/vda", F_OK) || !bind_device("virtio-mmio.0"), "a disk before the wake");
    volatile int *woke = start_sleeper();
    puts("LATE-STORE");
    wait_for('w');
    check(*woke, "a sleep that ended before the wake");
    struct timespec from, to;
    clock_gettime(CLOCK_MONOTONIC, &from);
    check(bind_device("virtio-mmio.0"), "image disk");
    check(bind_device("virtio-mmio.1"), "work disk");
    long mount_reads = -reads("/sys/block/vda/stat");
    check(mount("/dev/vda", "/image", "ext4", MS_RDONLY, NULL), "mount of the image");
    mount_reads += reads("/sys/block/vda/stat");
    check(mount("/dev/vdb", "/work", "ext4", 0, NULL), "mount of the work disk");
    clock_gettime(CLOCK_MONOTONIC, &to);
    char text[64] = {0};
    int in = open("/image/name", O_RDONLY);
    check(in < 0 || read(in, text, sizeof text - 1) < 1, "file of the image");
    check(open("/image/new", O_WRONLY | O_CREAT, 0600) >= 0, "write protection");
    int out = open("/work/copy", O_WRONLY | O_CREAT | O_EXCL, 0600);
    check(out < 0 || write(out, text, strlen(text)) != (ssize_t)strlen(text) || fsync(out), "file of the work disk");
    check(close(out) || umount("/work"), "end of the work disk");
    for (int i = 0; i < 200 && !*woke; i++) usleep(100000);
    check(!*woke, "the timer from before the wake");
    char clock[32] = {0};
    int source = open("/sys/devices/system/clocksource/clocksource0/current_clocksource", O_RDONLY);
    check(source < 0 || read(source, clock, sizeof clock - 1) < 1, "clock source");
    clock[strcspn(clock, "\n")] = 0;
    /* The serial line and the disks come to rest first. */
    sleep(2);
    long before = ticks();
    sleep(4);
    long rate = (ticks() - before) / 4 / sysconf(_SC_NPROCESSORS_ONLN);
    printf("LATE-DONE %ld %s %ld %ld\n", (to.tv_sec - from.tv_sec) * 1000000 + (to.tv_nsec - from.tv_nsec) / 1000, clock,
           rate, mount_reads);
    for (;;) pause();
}
