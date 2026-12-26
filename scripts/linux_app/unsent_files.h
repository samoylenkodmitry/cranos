/* Checks the files of a home while Linux has writes that the disk does not have yet. The size in Linux is then ahead
 * of the disk, and no other program changed the file. Each check runs in the current folder and makes its own file. */
#ifndef CRANOS_UNSENT_FILES_H
#define CRANOS_UNSENT_FILES_H
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum { UNSENT_PAGE = 4096, UNSENT_MIB = 1 << 20 };

/* The letter depends on its place, so a text at a wrong place is a fault. */
static char letter_at(size_t at) {
    return (char)('a' + (at * 7 + at / UNSENT_PAGE) % 26);
}

static int put_letters(int file, size_t at, size_t end) {
    char text[UNSENT_PAGE];
    size_t len = end - at;
    for (size_t i = 0; i < len; i++) text[i] = letter_at(at + i);
    return pwrite(file, text, len, (off_t)at) != (ssize_t)len;
}

/* The place has its letters, or zeros when `letters` is 0. An errno of 0 means a wrong text, and ENODATA means an end
 * before the size of the file. With `zeros` a zero in the place of a letter counts there and is no fault. */
static int is_wrong_beside_zeros(int file, size_t at, size_t end, int letters, int *zeros) {
    char text[16 * UNSENT_PAGE];
    while (at < end) {
        errno = 0;
        ssize_t len = pread(file, text, end - at < sizeof(text) ? end - at : sizeof(text), (off_t)at);
        if (len == 0) errno = ENODATA;
        if (len <= 0) return 1;
        for (ssize_t i = 0; i < len; i++, at++) {
            if (text[i] == (letters ? letter_at(at) : 0)) continue;
            if (!zeros || text[i]) return 1;
            ++*zeros;
        }
    }
    return 0;
}

static int is_wrong(int file, size_t at, size_t end, int letters) {
    return is_wrong_beside_zeros(file, at, end, letters, NULL);
}

/* Linux forgets the pages that the disk has. It starts the writes of the other pages. */
static int drop_pages(int file) {
    errno = posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
    return errno != 0;
}

static const char *write_behind_a_hole(void) {
    int file = open("hole", O_RDWR | O_CREAT | O_EXCL, 0600);
    if (file < 0 || put_letters(file, UNSENT_MIB, UNSENT_MIB + UNSENT_PAGE)) return "a write behind a hole";
    for (int sent = 0; sent < 2; sent++) {
        if (is_wrong(file, 0, UNSENT_PAGE, 0) || is_wrong(file, UNSENT_MIB / 2, UNSENT_MIB / 2 + UNSENT_PAGE, 0) ||
            is_wrong(file, 0, UNSENT_MIB, 0) || is_wrong(file, UNSENT_MIB, UNSENT_MIB + UNSENT_PAGE, 1)) {
            return sent ? "a hole on the disk" : "a hole before the write is on the disk";
        }
        if (fsync(file) || drop_pages(file)) return "the save of a hole";
    }
    return close(file) ? "the close of a hole" : NULL;
}

static const char *append_to_an_old_file(void) {
    int file = open("old", O_RDWR | O_CREAT | O_EXCL, 0600);
    if (file < 0 || put_letters(file, 0, 10) || fsync(file) || close(file)) return "a file of 10 bytes";
    if ((file = open("old", O_RDWR | O_APPEND)) < 0) return "the open of an old file";
    for (size_t size = 10, turn = 0; size < 10 + 100 * 1024; size += 100, turn++) {
        if (put_letters(file, size, size + 100)) return "an append";
        /* In every second turn some pages are on the way to the disk or gone from the memory. */
        if (turn % 2 && drop_pages(file)) return "the drop of pages";
        if (is_wrong(file, 0, size + 100, 1)) return "an old file between two appends";
        nanosleep(&(struct timespec){0, 2000000}, NULL);
    }
    return close(file) ? "the close after the appends" : NULL;
}

static const char *write_to_the_last_page(void) {
    size_t last = UNSENT_MIB - UNSENT_PAGE;
    int file = open("mapped", O_RDWR | O_CREAT | O_EXCL, 0600);
    if (file < 0 || put_letters(file, 0, 10) || fsync(file) || ftruncate(file, UNSENT_MIB)) return "a larger size";
    char *map = mmap(NULL, UNSENT_MIB, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    if (map == MAP_FAILED) return "a mapping";
    for (size_t at = last; at < UNSENT_MIB; at++) map[at] = letter_at(at);
    for (int sent = 0; sent < 2; sent++) {
        errno = 0;
        for (size_t at = UNSENT_MIB / 2; at < UNSENT_MIB / 2 + UNSENT_PAGE; at++) {
            if (map[at]) return "the middle of a mapping";
        }
        if (is_wrong(file, 0, 10, 1) || is_wrong(file, 10, last, 0) || is_wrong(file, last, UNSENT_MIB, 1)) {
            return sent ? "a larger file on the disk" : "a larger file before the write is on the disk";
        }
        if (msync(map, UNSENT_MIB, MS_SYNC) || drop_pages(file)) return "the save of a mapping";
    }
    return munmap(map, UNSENT_MIB) || close(file) ? "the end of a mapping" : NULL;
}

/* The disk has this part of the log. A new open makes Linux read it again. */
static int is_right_after_an_open(size_t at, size_t end) {
    int file = open("growing", O_RDONLY), right = file >= 0 && !is_wrong(file, at, end, 1);
    if (file >= 0) close(file);
    return right;
}

/* A process writes a log for 4 s. This process reads it to the end all the time with an open file and with a new one.
 * Without the write cache Linux can keep zeros at the new end: another open drops the page between the copy of the
 * text and the request to the disk, and the next read brings the old page back (#415 point 140). `zeros` counts these
 * reads. NULL allows none. */
static const char *read_a_growing_log(int *reads, int *zeros) {
    int log = open("growing", O_RDONLY | O_CREAT | O_EXCL, 0600), status = 0, ended = 0;
    if (log < 0) return "a new log";
    pid_t writer = fork();
    if (writer == 0) {
        int file = open("growing", O_WRONLY | O_APPEND);
        for (size_t size = 0; size < 2000 * 50; size += 50) {
            if (file < 0 || put_letters(file, size, size + 50)) _exit(1);
            nanosleep(&(struct timespec){0, 2000000}, NULL);
        }
        _exit(close(file) != 0);
    }
    const char *fault = writer < 0 ? "a second process" : NULL;
    int old = 0;
    size_t size = 0;
    struct stat now;
    for (*reads = 0; !fault && !ended; (*reads)++) {
        /* The last turn reads after the end of the writer. */
        ended = waitpid(writer, &status, WNOHANG) == writer;
        if (fstat(log, &now) || (size_t)now.st_size < size) {
            fault = "the size of a growing log";
        } else if (is_wrong_beside_zeros(log, size, (size_t)now.st_size, 1, zeros ? &old : NULL)) {
            /* Without the write cache Linux can tell a new size just before it has the text. The next read has it. */
            if (errno == ENODATA && !ended) continue;
            fault = "the new end of a log";
        } else if (old) {
            old = 0;
            if (is_right_after_an_open(size, (size_t)now.st_size)) ++*zeros;
            else fault = "the new end of a log after an open";
        }
        size = (size_t)now.st_size;
        int again = open("growing", O_RDONLY);
        if (!fault && (again < 0 || (*reads % 2 && drop_pages(again)) || is_wrong(again, 0, size, 1))) {
            fault = "a log from its start";
        }
        if (again >= 0) close(again);
    }
    if (!ended && writer > 0) {
        int error = errno;
        kill(writer, SIGKILL);
        waitpid(writer, &status, 0);
        errno = error;
    } else if (!fault && (status || size != 2000 * 50)) {
        fault = "the end of a log";
    }
    close(log);
    return fault;
}

/* Linux sends the time of a deleted name again. An error in the answer would come back from the next syncfs. */
static const char *sync_after_a_delete(void) {
    int home = open(".", O_RDONLY | O_DIRECTORY);
    /* An error from before, as of a full disk, comes back here one time. */
    if (home < 0 || (syscall(SYS_syncfs, home) && syscall(SYS_syncfs, home))) return "a syncfs";
    for (int turn = 0; turn < 3; turn++) {
        int file = open("short", O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (file < 0 || put_letters(file, 0, 10) || close(file)) return "a short file";
        file = turn == 1 ? open("other", O_WRONLY | O_CREAT | O_EXCL, 0600) : -1;
        if (turn == 0 && unlink("short")) return "a delete";
        if (turn == 1 && (file < 0 || close(file) || rename("other", "short") || unlink("short"))) return "a new name";
        if (turn == 2 && (unlink("short") || mkdir("empty", 0700) || rmdir("empty"))) return "the delete of a folder";
        if (syscall(SYS_syncfs, home)) return "a syncfs after a delete";
    }
    return close(home) ? "the close of a folder" : NULL;
}

/* Returns NULL or the first fault. errno has its error. A folder with the write cache gives no `zeros`. */
static const char *check_unsent_files(int *reads, int *zeros) {
    const char *fault = write_behind_a_hole();
    fault = fault ? fault : append_to_an_old_file();
    fault = fault ? fault : write_to_the_last_page();
    fault = fault ? fault : sync_after_a_delete();
    return fault ? fault : read_a_growing_log(reads, zeros);
}
#endif
