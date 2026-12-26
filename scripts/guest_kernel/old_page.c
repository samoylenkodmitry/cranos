// The guest must keep disjoint updates from pwrite and a shared mapping.
// The file server of this test holds each write until somebody has read the file again. Linux drops
// the page of the write at the open of that reader and fills a new page with the old text.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/fuse.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#define PAGE_BYTES 4096
#define CAPACITY (2 * PAGE_BYTES)

// The server holds each write until the reader sets `seen`. The counter tracks reads of the first page.
static struct {
    char text[CAPACITY];
    size_t size;
    _Atomic int writes, reads, seen, requested, accept, flushes;
} *disk;

static void stop(const char *step) {
    printf("LATE-FAIL %s (%s)\n", step, strerror(errno));
    if (getpid() != 1) exit(1);
    for (;;) pause();
}

static void check(int failed, const char *step) {
    if (failed) stop(step);
}

static void answer(int device, unsigned long long unique, int error, const void *body, size_t len) {
    struct fuse_out_header head = {.len = sizeof(head) + len, .error = error, .unique = unique};
    struct iovec parts[] = {{&head, sizeof(head)}, {(void *)body, len}};
    // A program can end before its answer.
    check(writev(device, parts, 2) < 0 && errno != ENOENT, "an answer");
}

static struct fuse_attr about(unsigned long long node) {
    int file = node != FUSE_ROOT_ID;
    return (struct fuse_attr){.ino = node, .size = file ? disk->size : 0, .nlink = 1,
                              .mode = file ? S_IFREG | 0600 : S_IFDIR | 0700};
}

static void store(int device, unsigned long long unique, size_t at, const char *text, int count) {
    if (count < 0) {
        answer(device, unique, -EIO, NULL, 0);
        return;
    }
    struct fuse_write_out out = {.size = count};
    memcpy(disk->text + at, text, count);
    if (disk->size < at + count) disk->size = at + count;
    answer(device, unique, 0, &out, sizeof(out));
}

static void serve(int device) {
    static char ask[1 << 18] __attribute__((aligned(8)));
    size_t offset = 0;
    unsigned long long writer = 0;
    char text[sizeof(disk->text)];
    int waits = 0;
    for (;;) {
        int asked = poll(&(struct pollfd){.fd = device, .events = POLLIN}, 1, writer ? 10 : -1);
        // When Linux holds the page for the writer, the reader waits for this answer. The test then fails after 2 s.
        if (writer && disk->seen) {
            store(device, writer, offset, text, disk->accept);
            writer = 0;
        }
        check(writer && !asked && ++waits >= 200, "the reader did not finish during the write");
        if (!asked) continue;
        ssize_t len = read(device, ask, sizeof(ask));
        if (len < 0 && errno == ENODEV) exit(0);
        check(len < (ssize_t)sizeof(struct fuse_in_header), "a request");
        struct fuse_in_header *in = (void *)ask;
        void *body = in + 1;
        if (in->opcode == FUSE_INIT) {
            struct fuse_init_out out = {.major = FUSE_KERNEL_VERSION, .minor = 31,
                                        .max_write = CAPACITY, .flags = FUSE_BIG_WRITES};
            answer(device, in->unique, 0, &out, sizeof(out));
        } else if (in->opcode == FUSE_LOOKUP) {
            struct fuse_entry_out out = {.nodeid = 2, .attr = about(2), .entry_valid = 1000, .attr_valid = 1000};
            answer(device, in->unique, 0, &out, sizeof(out));
        } else if (in->opcode == FUSE_GETATTR) {
            struct fuse_attr_out out = {.attr = about(in->nodeid), .attr_valid = 1000};
            answer(device, in->unique, 0, &out, sizeof(out));
        } else if (in->opcode == FUSE_OPEN) {
            struct fuse_open_out out = {.fh = 1};
            answer(device, in->unique, 0, &out, sizeof(out));
        } else if (in->opcode == FUSE_WRITE) {
            struct fuse_write_in *write_in = body;
            const char *data = (const char *)(write_in + 1);
            check(write_in->offset + write_in->size > sizeof(text), "the size of a write");
            if (write_in->write_flags & FUSE_WRITE_CACHE) {
                disk->flushes++;
                store(device, in->unique, write_in->offset, data, write_in->size);
                continue;
            }
            check(writer || disk->requested != (int)write_in->size, "split or unexpected write");
            offset = write_in->offset;
            memcpy(text, data, write_in->size);
            writer = in->unique;
            waits = 0;
            disk->writes++;
        } else if (in->opcode == FUSE_READ) {
            struct fuse_read_in *read_in = body;
            size_t from = read_in->offset < disk->size ? read_in->offset : disk->size;
            size_t bytes = disk->size - from;
            if (bytes > read_in->size) bytes = read_in->size;
            answer(device, in->unique, 0, disk->text + from, bytes);
            if (writer && !from) disk->reads++;
        } else if (in->opcode != FUSE_FORGET && in->opcode != FUSE_BATCH_FORGET) {
            answer(device, in->unique, in->opcode == FUSE_RELEASE ? 0 : -ENOSYS, NULL, 0);
        }
    }
}

struct trial {
    const char *name;
    off_t at;
    const char *text;
    int accepted;
    char edit;  // A nonzero value changes byte 6 of each mapped page.
    const char *want;
};

// The writer waits for the server while the reader gets a new page with the old text.
static void run(int log, int file, const struct trial *test) {
    char seen[CAPACITY + 1] = "", old[CAPACITY + 1] = "";
    memcpy(old, disk->text, disk->size);
    const char *want = test->want;
    int mapped = test->edit != 0;
    int writes = disk->writes;
    disk->requested = strlen(test->text);
    disk->accept = test->accepted;
    disk->reads = disk->seen = disk->flushes = 0;
    pid_t writer = fork();
    check(writer < 0, "fork");
    if (writer == 0) {
        ssize_t result = pwrite(file, test->text, strlen(test->text), test->at);
        _exit(result != test->accepted || (result < 0 && errno != EIO));
    }
    for (int i = 0; i < 5000 && disk->writes == writes; i++) usleep(1000);
    check(disk->writes == writes, "the server did not receive the write");
    int other = open("/files/log", mapped ? O_RDWR : O_RDONLY), status = 0;
    check(other < 0, "second open");
    char *page = NULL;
    if (mapped) {
        page = mmap(NULL, CAPACITY, PROT_READ | PROT_WRITE, MAP_SHARED, other, 0);
        check(page == MAP_FAILED || memcmp(page, old, strlen(old)), "the mapping must see the old text");
        // Each mapped edit is outside the range of the pending write.
        for (size_t at = 6; at < disk->size; at += PAGE_BYTES) page[at] = test->edit;
    } else {
        check(pread(other, seen, sizeof(seen), 0) != (ssize_t)strlen(old) || strcmp(seen, old) || close(other),
              "the other reader must see the old text");
    }
    disk->seen = 1;
    check(waitpid(writer, &status, 0) != writer || status, "the writer");
    check(disk->reads != 1, "the server must read the first page once during the write");
    struct stat now;
    memset(seen, 0, sizeof(seen));
    check(fstat(log, &now) || now.st_size != (off_t)strlen(want), "the new size");
    ssize_t len = pread(log, seen, sizeof(seen) - 1, 0);
    if (mapped) {
        check(memcmp(page, want, strlen(want)), test->name);
        check(msync(page, CAPACITY, MS_SYNC) || munmap(page, CAPACITY) || fsync(other) || close(other),
              "sync the mapping");
        int again = open("/files/log", O_RDONLY);
        char fresh[CAPACITY + 1] = "";
        check(again < 0 || pread(again, fresh, sizeof(fresh), 0) != now.st_size || strcmp(fresh, want) || close(again),
              "the reopened file");
    }
    check((disk->flushes > 0) != mapped, "unexpected writeback count");
    check(disk->size != strlen(want) || memcmp(disk->text, want, strlen(want)), "the disk");
    if (len != now.st_size || strcmp(seen, want)) {
        for (ssize_t i = 0; i < len; i++) if (!seen[i]) seen[i] = '0';
        printf("the disk has \"%.64s\". The program sees \"%.64s\"\n", want, seen);
        errno = 0;
        stop(test->name);
    }
}

// The first two bytes belong to the first page. A short write can stop on either side of the boundary.
static void cross_pages(int log, int file) {
    char want[CAPACITY + 1] = "";
    memset(want, '-', CAPACITY);
    run(log, file, &(struct trial){"fill two pages", 0, want, CAPACITY, 0, want});
    const struct { const char *text; int accepted; } writes[] = {
        {"abcdef", 6}, {"ghijkl", 4}, {"mnopqr", 2}, {"stuvwx", 1}, {"yz0123", -1},
    };
    for (size_t i = 0; i < sizeof(writes) / sizeof(writes[0]); i++) {
        int count = writes[i].accepted;
        const char *text = writes[i].text;
        char edit = 'A' + i;
        want[6] = want[PAGE_BYTES + 6] = edit;
        if (count > 0) memcpy(want + PAGE_BYTES - 2, text, count);
        printf("OLD-PAGE two pages, accepted %d\n", count);
        run(log, file, &(struct trial){"two pages", PAGE_BYTES - 2, text, count, edit, want});
    }
}

int main(void) {
    char options[96], seen[8];
    setvbuf(stdout, NULL, _IONBF, 0);
    disk = mmap(NULL, sizeof(*disk), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    check(disk == MAP_FAILED, "memory");
    disk->size = strlen(strcpy(disk->text, "first "));
    if (getpid() == 1) check(mount("devtmpfs", "/dev", "devtmpfs", 0, NULL), "devices");
    mkdir("/files", 0755);
    int device = open("/dev/fuse", O_RDWR);
    check(device < 0, "the device of the file server");
    snprintf(options, sizeof(options), "fd=%d,rootmode=40000,user_id=%d,group_id=%d", device, getuid(), getgid());
    check(mount("old_page", "/files", "fuse", 0, options), "the mount");
    pid_t server = fork();
    check(server < 0, "fork the server");
    if (server == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        serve(device);
    }
    // An open drops the pages, so the writer opens the file before the first read.
    int file = open("/files/log", O_WRONLY), log = open("/files/log", O_RDONLY);
    check(file < 0 || log < 0 || pread(log, seen, sizeof(seen), 0) != 6, "the first read");
    const struct trial tests[] = {
        {"append", 6, "second", 6, 0, "first second"},
        {"overwrite", 0, "third", 5, 0, "third second"},
        {"mapped edit", 2, "ree", 3, 'S', "three Second"},
        {"short write", 2, "ird!", 3, 's', "third second"},
        {"failed write", 0, "error", -1, 'S', "third Second"},
        {"mapped append", 12, "!", 1, 's', "third second!"},
    };
    for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
        printf("OLD-PAGE %s\n", tests[i].name);
        run(log, file, &tests[i]);
    }
    cross_pages(log, file);
    printf("OLD-PAGE-DONE\n");
    if (getpid() != 1) return 0;
    for (;;) pause();
}
