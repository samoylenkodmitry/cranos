// The guest reads less around the code of a program than around plain data.
// The disk asks for a window of 8 MiB. One touch of a library then read 8 MiB, and a program start touches a
// large library at about twenty places.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

#define PAGE_BYTES 4096UL
#define FILE_BYTES (32UL << 20)
#define FILE_PAGES (FILE_BYTES / PAGE_BYTES)
#define WINDOW_KIB 8192

static void stop(const char *step) {
    printf("LATE-FAIL %s (%s)\n", step, strerror(errno));
    for (;;) pause();
}

static void check(int failed, const char *step) {
    if (failed) stop(step);
}

static void set(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    check(fd < 0 || write(fd, text, strlen(text)) != (ssize_t)strlen(text) || close(fd), path);
}

// Counts the pages of the file in memory. The reads of one touch have a moment to end.
static size_t resident(int fd) {
    static unsigned char pages[FILE_PAGES];
    size_t count = 0, before;
    char *all = mmap(NULL, FILE_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    check(all == MAP_FAILED, "a view of the file");
    do {
        before = count;
        count = 0;
        usleep(50000);
        check(mincore(all, FILE_BYTES, pages), "mincore");
        for (size_t i = 0; i < FILE_PAGES; i++) count += pages[i] & 1;
    } while (count != before);
    munmap(all, FILE_BYTES);
    return count;
}

static int fresh(const char *path) {
    set("/proc/sys/vm/drop_caches", "3");
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    check(fd < 0, path);
    check(resident(fd) != 0, "the file must start outside the memory");
    return fd;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    check(mount("proc", "/proc", "proc", 0, NULL) || mount("sys", "/sys", "sysfs", 0, NULL) ||
              mount("dev", "/dev", "devtmpfs", 0, NULL), "mount");
    char text[32];
    snprintf(text, sizeof(text), "%d", WINDOW_KIB);
    set("/sys/block/vda/queue/read_ahead_kb", text);
    check(mount("/dev/vda", "/image", "ext4", MS_RDONLY, NULL), "the disk");
    volatile char *map;
    // The code of a library, touched at one place.
    int fd = fresh("/image/library");
    map = mmap(NULL, FILE_BYTES / 2, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
    check(map == MAP_FAILED, "a mapping of code");
    (void)map[FILE_BYTES / 4];
    size_t code = resident(fd);
    check(munmap((void *)map, FILE_BYTES / 2) || close(fd), "the end of the code");
    // The tables of a library have a mapping without code. The loader maps them from the same open file.
    fd = fresh("/image/library");
    char *program = mmap(NULL, FILE_BYTES / 2, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
    map = mmap(NULL, FILE_BYTES / 2, PROT_READ, MAP_PRIVATE, fd, FILE_BYTES / 2);
    check(program == MAP_FAILED || map == MAP_FAILED, "a mapping of tables");
    (void)map[FILE_BYTES / 4];
    size_t tables = resident(fd);
    check(munmap(program, FILE_BYTES / 2) || munmap((void *)map, FILE_BYTES / 2) || close(fd), "the end of the tables");
    // Data without code keeps the window of the disk.
    fd = fresh("/image/library");
    map = mmap(NULL, FILE_BYTES, PROT_READ, MAP_PRIVATE, fd, 0);
    check(map == MAP_FAILED, "a mapping of data");
    (void)map[FILE_BYTES / 2];
    size_t data = resident(fd);
    check(munmap((void *)map, FILE_BYTES) || close(fd), "the end of the data");
    // A read from the start to the end keeps it too.
    fd = fresh("/image/library");
    static char bytes[128 << 10];
    size_t at = 0;
    for (; at < FILE_BYTES / 4; at += sizeof(bytes)) check(read(fd, bytes, sizeof(bytes)) != sizeof(bytes), "read");
    size_t ahead = resident(fd) - at / PAGE_BYTES;
    printf("MAPPED-DONE %zu %zu %zu %zu\n", code * 4, tables * 4, data * 4, ahead * 4);
    for (;;) pause();
}
