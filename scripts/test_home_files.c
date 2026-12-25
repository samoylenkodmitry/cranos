// Checks of open and mapped files in a saved home. Browsers and SQLite use them all the time: a file
// can lose its name or get a new one while a program still has it open. Each check runs in its own
// process, because a page that cannot be read ends the program with SIGBUS.
//
// The program prints one line for each check and exits with 3. CranOS then logs the lines.
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

enum { SIZE = 256 << 10 };
static unsigned char old_text[SIZE], new_text[SIZE], found[SIZE];

static void need(int good, const char *step) {
    if (good)
        return;
    fprintf(stderr, "%s: %s; ", step, errno ? strerror(errno) : "other bytes");
    _exit(1);
}

// Write a file and drop its pages, so the next read comes from the home.
static int make(const char *name, const unsigned char *text) {
    int file = open(name, O_RDWR | O_CREAT | O_TRUNC, 0600);
    need(file >= 0, "create");
    need(write(file, text, SIZE) == SIZE, "write");
    need(!fsync(file), "fsync");
    return file;
}

static void drop(int file) {
    posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
    errno = 0;
}

static void same(int file, const unsigned char *text) {
    drop(file);
    memset(found, 0, SIZE);
    need(pread(file, found, SIZE, 0) == SIZE && !memcmp(found, text, SIZE), "read");
}

static unsigned char *map(int file) {
    unsigned char *memory = mmap(NULL, SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    need(memory != MAP_FAILED, "mmap");
    return memory;
}

static void plain(void) {
    same(make("plain", old_text), old_text);
}

static void deleted_read(void) {
    int file = make("deleted-read", old_text);
    need(!unlink("deleted-read"), "unlink");
    same(file, old_text);
}

static void deleted_write(void) {
    int file = make("deleted-write", old_text);
    need(!unlink("deleted-write"), "unlink");
    need(pwrite(file, new_text, SIZE, 0) == SIZE, "write after unlink");
    need(!fsync(file), "fsync after unlink");
    same(file, new_text);
}

static void deleted_map(void) {
    int file = make("deleted-map", old_text);
    unsigned char *memory = map(file);
    need(!unlink("deleted-map"), "unlink");
    madvise(memory, SIZE, MADV_DONTNEED);
    drop(file);
    need(!memcmp(memory, old_text, SIZE), "read of the mapped file");
}

static void replaced(void) {
    int file = make("replaced", old_text);
    close(make("replaced.new", new_text));
    need(!rename("replaced.new", "replaced"), "rename");
    same(file, old_text);
}

static void replaced_name(void) {
    close(make("name", old_text));
    close(make("name.new", new_text));
    need(!rename("name.new", "name"), "rename");
    int file = open("name", O_RDONLY);
    need(file >= 0, "open");
    same(file, new_text);
}

static void renamed(void) {
    int file = make("before", old_text);
    need(!rename("before", "after"), "rename");
    same(file, old_text);
}

static void mapped_write(void) {
    int file = make("mapped", old_text);
    unsigned char *memory = map(file);
    memcpy(memory, new_text, SIZE);
    need(!msync(memory, SIZE, MS_SYNC) && !munmap(memory, SIZE), "msync");
    same(file, new_text);
}

static void mapped_growth(void) {
    int file = open("growth", O_RDWR | O_CREAT | O_TRUNC, 0600);
    need(file >= 0 && !ftruncate(file, SIZE), "ftruncate");
    unsigned char *memory = map(file);
    memcpy(memory, new_text, SIZE);
    need(!msync(memory, SIZE, MS_SYNC) && !munmap(memory, SIZE), "msync");
    same(file, new_text);
}

// The file service sleeps before each request, and Linux counts these sleeps.
static long service_sleeps(void) {
    long sum = 0;
    DIR *processes = opendir("/proc");
    for (struct dirent *entry; processes && (entry = readdir(processes));) {
        char path[300], line[128] = "";
        long count;
        snprintf(path, sizeof(path), "/proc/%s/status", entry->d_name);
        FILE *status = *entry->d_name >= '0' && *entry->d_name <= '9' ? fopen(path, "r") : NULL;
        int service = status && fgets(line, sizeof(line), status) && !strcmp(line, "Name:\tvfs_ro\n");
        while (service && fgets(line, sizeof(line), status))
            if (sscanf(line, "voluntary_ctxt_switches: %ld", &count) == 1)
                sum += count;
        if (status)
            fclose(status);
    }
    if (processes)
        closedir(processes);
    return sum;
}

// One write of the program must not become one request for each page of 4 KiB.
static void large_write(void) {
    enum { MIB = 1 << 20 };
    unsigned char *text = malloc(MIB);
    int file = open("large", O_RDWR | O_CREAT | O_TRUNC, 0600);
    need(file >= 0 && text, "create");
    memset(text, 7, MIB);
    long before = service_sleeps();
    need(before > 0, "file service");
    need(write(file, text, MIB) == MIB && !fsync(file), "write");
    long requests = service_sleeps() - before;
    fprintf(stderr, "%ld requests for 1 MiB; ", requests);
    need(requests < MIB / 4096 / 4, "size of a request");
}

int main(void) {
    static const struct {
        const char *name;
        void (*check)(void);
    } checks[] = {
        {"plain", plain}, {"renamed", renamed}, {"replaced-name", replaced_name},
        {"replaced-open", replaced}, {"deleted-read", deleted_read}, {"deleted-write", deleted_write},
        {"deleted-map", deleted_map}, {"mapped-write", mapped_write}, {"mapped-growth", mapped_growth},
        {"large-write", large_write},
    };
    for (size_t i = 0; i < SIZE; i++)
        old_text[i] = (unsigned char)(i * 7 + i / 4096), new_text[i] = (unsigned char)(i * 11 + i / 4096 + 1);
    char folder[] = "home-files-XXXXXX";
    if (!mkdtemp(folder) || chdir(folder)) {
        fprintf(stderr, "REPORT no home\n");
        return 3;
    }
    for (size_t i = 0; i < sizeof(checks) / sizeof(*checks); i++) {
        int status = 0;
        fprintf(stderr, "REPORT %s=", checks[i].name);
        pid_t child = fork();
        if (!child) {
            checks[i].check();
            _exit(0);
        }
        if (child < 0 || waitpid(child, &status, 0) != child)
            return 4;
        if (WIFSIGNALED(status))
            fprintf(stderr, "%s\n", strsignal(WTERMSIG(status)));
        else
            fprintf(stderr, "%s\n", status ? "bad" : "ok");
    }
    return 3;
}
