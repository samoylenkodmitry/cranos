// Test-only first program of a guest. A write must win against a read of the old page.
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

// The writer copies into its page before the server gets the request. The server holds the request until `seen`:
// the reader then has the old text. `reads` counts its requests.
static struct { char text[64]; size_t size; volatile int writes, reads, seen; } *disk;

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

static void finish(int device, unsigned long long *writer, const struct fuse_write_in *held, const char *text) {
    struct fuse_write_out out = {.size = held->size};
    unsigned long long unique = *writer;
    if (!unique) return;
    memcpy(disk->text + held->offset, text, held->size);
    if (disk->size < held->offset + held->size) disk->size = held->offset + held->size;
    *writer = 0;
    answer(device, unique, 0, &out, sizeof(out));
}

static void serve(int device) {
    static char ask[1 << 18] __attribute__((aligned(8)));
    static struct fuse_write_in held;
    unsigned long long writer = 0;
    char text[sizeof(disk->text)];
    int waits = 0;
    for (;;) {
        int asked = poll(&(struct pollfd){.fd = device, .events = POLLIN}, 1, writer ? 10 : -1);
        // When Linux holds the page for the writer, the reader waits for this answer. The test then fails after 2 s.
        if (disk->seen || (!asked && ++waits >= 200)) finish(device, &writer, &held, text);
        if (!asked) continue;
        ssize_t len = read(device, ask, sizeof(ask));
        if (len < 0 && errno == ENODEV) exit(0);
        check(len < (ssize_t)sizeof(struct fuse_in_header), "a request");
        struct fuse_in_header *in = (void *)ask;
        void *body = in + 1;
        if (in->opcode == FUSE_INIT) {
            struct fuse_init_out out = {.major = FUSE_KERNEL_VERSION, .minor = 31, .max_write = 4096};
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
            held = *(struct fuse_write_in *)body;
            check(held.offset + held.size > sizeof(text), "the size of a write");
            memcpy(text, (char *)body + sizeof(held), held.size);
            writer = in->unique;
            waits = 0;
            disk->writes++;
        } else if (in->opcode == FUSE_READ) {
            struct fuse_read_in *read_in = body;
            size_t from = read_in->offset < disk->size ? read_in->offset : disk->size;
            answer(device, in->unique, 0, disk->text + from, disk->size - from);
            if (writer && !from) disk->reads++;
        } else if (in->opcode != FUSE_FORGET && in->opcode != FUSE_BATCH_FORGET) {
            answer(device, in->unique, in->opcode == FUSE_RELEASE ? 0 : -ENOSYS, NULL, 0);
        }
    }
}

// A second program opens and reads the file while the write is on its way. The first one keeps its open file.
static void write_beside_a_reader(int log, int file, off_t at, const char *text, const char *old, const char *want,
                                  const char *step) {
    char seen[64] = "";
    int writes = disk->writes;
    disk->reads = disk->seen = 0;
    pid_t writer = fork();
    if (writer == 0) _exit(pwrite(file, text, strlen(text), at) != (ssize_t)strlen(text));
    while (disk->writes == writes) usleep(1000);
    int other = open("/files/log", O_RDONLY), status = 0;
    check(other < 0 || pread(other, seen, sizeof(seen), 0) != (ssize_t)strlen(old) || strcmp(seen, old) || close(other),
          "the other reader must see the old text");
    disk->seen = 1;
    check(waitpid(writer, &status, 0) != writer || status, "the writer");
    check(disk->reads != 1, "one read must come to the server during the write");
    struct stat now;
    memset(seen, 0, sizeof(seen));
    check(fstat(log, &now) || now.st_size != (off_t)strlen(want), "the new size");
    ssize_t len = pread(log, seen, sizeof(seen) - 1, 0);
    check(memcmp(disk->text, want, strlen(want)), "the disk");
    if (len != now.st_size || strcmp(seen, want)) {
        for (ssize_t i = 0; i < len; i++) if (!seen[i]) seen[i] = '0';
        printf("the disk has \"%s\", and the program sees \"%s\"\n", want, seen);
        errno = 0;
        stop(step);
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
    if (server == 0) {
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        serve(device);
    }
    // An open drops the pages, so the writer opens the file before the first read.
    int file = open("/files/log", O_WRONLY), log = open("/files/log", O_RDONLY);
    check(file < 0 || log < 0 || pread(log, seen, sizeof(seen), 0) != 6, "the first read");
    write_beside_a_reader(log, file, 6, "second", "first ", "first second", "an append, then the old page");
    write_beside_a_reader(log, file, 0, "third", "first second", "third second", "a change, then the old page");
    printf("OLD-PAGE-DONE\n");
    if (getpid() != 1) return 0;
    for (;;) pause();
}
