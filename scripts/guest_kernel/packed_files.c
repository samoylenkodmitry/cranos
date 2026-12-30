// A guest reads a packed file of NTFS in each way: with a call, through a mapping, into a pipe,
// after a request to read ahead, and with two readers.
// The driver unpacks 16 pages at a time. It waited for ever for pages that its own reader had locked.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#define PIECE (256UL << 10)
#define FILE_BYTES (24UL << 20)
#define WORDS (PIECE / sizeof(uint32_t))
// Nobody writes the end of the file.
#define WRITTEN (FILE_BYTES - (2UL << 20))
#define NAME "/work/packed"
// The driver unpacks so many bytes at a time.
#define FRAME (64UL << 10)
#define ROUNDS 5

static uint32_t data[WORDS];

static void check(int failed, const char *step) {
    if (!failed) return;
    printf("LATE-FAIL %s (%s)\n", step, strerror(errno));
    for (;;) pause();
}

// Each second MiB has bytes that the driver cannot pack.
static uint32_t word(size_t at) {
    if (at >= WRITTEN) return 0;
    uint32_t number = at / sizeof(uint32_t) + 1;
    if (!(at >> 20 & 1)) return at / 4096 + 1;
    number = (number ^ number >> 16) * 0x45d9f3b;
    return (number ^ number >> 16) * 0x45d9f3b;
}

static void compare(const volatile uint32_t *found, size_t at, size_t bytes, const char *step) {
    for (size_t i = 0; i < bytes / sizeof(uint32_t); i++) check(found[i] != word(at + i * sizeof(uint32_t)), step);
}

static void mount_disk(void) {
    check(mount("/dev/vda", "/work", "ntfs3", MS_NOATIME, NULL), "the disk");
}

// A new mount has no page of the file in memory.
static int fresh(void) {
    check(umount("/work"), "the end of a mount");
    mount_disk();
    int fd = open(NAME, O_RDONLY | O_CLOEXEC);
    check(fd < 0, NAME);
    return fd;
}

// Two readers ask for different pages of the same frame at the same time.
static void two_readers(void) {
    atomic_uint *turns = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    check(turns == MAP_FAILED, "shared memory");
    for (int round = 0; round < ROUNDS; round++) {
        int fd = fresh();
        atomic_store(&turns[0], 0);
        atomic_store(&turns[1], 0);
        pid_t other = fork();
        check(other < 0, "a second reader");
        int me = other == 0;
        size_t page = me ? 11 * 4096 : 3 * 4096;
        for (size_t at = 0; at < FILE_BYTES; at += FRAME) {
            atomic_fetch_add(&turns[me], 1);
            while (atomic_load(&turns[!me]) < atomic_load(&turns[me]));
            check(pread(fd, data, 4096, at + page) != 4096, "a read beside another");
            compare(data, at + page, 4096, "the bytes of a read beside another");
        }
        if (me) _exit(0);
        int status;
        check(waitpid(other, &status, 0) != other || status, "the second reader");
        close(fd);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    check(mount("dev", "/dev", "devtmpfs", 0, NULL), "mount");
    mount_disk();
    int fd = open(NAME, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    check(fd < 0 || ftruncate(fd, FILE_BYTES), "a new file");
    for (size_t at = 0; at < WRITTEN; at += PIECE) {
        for (size_t i = 0; i < WORDS; i++) data[i] = word(at + i * sizeof(uint32_t));
        check(pwrite(fd, data, PIECE, at) != PIECE, "write");
    }
    check(fsync(fd) || close(fd), "the file on the disk");

    fd = fresh();
    struct statx st;
    check(statx(fd, "", AT_EMPTY_PATH, STATX_BASIC_STATS, &st) || !(st.stx_attributes & STATX_ATTR_COMPRESSED), "a packed file");
    puts("PACKED-READS");
    check(pread(fd, data, 4096, 0) != 4096, "a small read");
    compare(data, 0, 4096, "the bytes of a small read");
    for (size_t at = 0; at < FILE_BYTES; at += PIECE) {
        check(pread(fd, data, PIECE, at) != PIECE, "read");
        compare(data, at, PIECE, "the bytes of a read");
    }
    close(fd);

    fd = fresh();
    puts("PACKED-MAPS");
    const volatile uint32_t *map = mmap(NULL, FILE_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    check(map == MAP_FAILED, "a mapping");
    compare(map, 0, FILE_BYTES, "the bytes of a mapping");
    check(munmap((void *)map, FILE_BYTES) || close(fd), "the end of a mapping");

    fd = fresh();
    puts("PACKED-PIPES");
    int ends[2];
    check(pipe(ends), "a pipe");
    for (size_t at = 0; at < FILE_BYTES;) {
        ssize_t count = splice(fd, NULL, ends[1], NULL, 64 << 10, 0);
        check(count <= 0 || count % 4096, "a read into a pipe");
        for (ssize_t done = 0; done < count; done += 4096, at += 4096) {
            check(read(ends[0], data, 4096) != 4096, "a read from a pipe");
            compare(data, at, 4096, "the bytes of a pipe");
        }
    }
    close(fd);

    fd = fresh();
    puts("PACKED-AHEAD");
    check(posix_fadvise(fd, 0, FILE_BYTES, POSIX_FADV_WILLNEED), "a request to read ahead");
    for (size_t at = 0; at < FILE_BYTES; at += PIECE) {
        check(pread(fd, data, PIECE, at) != PIECE, "a read after a request");
        compare(data, at, PIECE, "the bytes after a request");
    }
    close(fd);

    puts("PACKED-TWO");
    two_readers();
    printf("PACKED-DONE %llu\n", (unsigned long long)st.stx_blocks / 2);
    for (;;) pause();
}
