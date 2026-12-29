/* Puts the guest tools of CranOS over the copies in an installed image. The first program of the
 * guest runs this before the start script. The image moves to /image and stays read-only. /mnt
 * becomes a small file system that shows the same entries. The tools take the place of the entries
 * with the same name. All paths below /mnt stay as they are. Programs keep such paths in their
 * settings, so a link to another place would not do.
 *
 * /tools/list has one line for each tool: `path need [test]`. The tool goes to `path` only when the
 * image has the entry `need`. The sign `-` needs nothing. A tool with `test` uses libraries of the
 * image, so it must start once first. If it does not start, the copy of the image stays. Then the
 * entries that need the new tool stay away too. CranOS remembers an image in which all tools start.
 * The next guest with the same libraries has no test. */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <setjmp.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#ifdef CRANOS_TEST
#define CRANOS_NO_HOST
#endif
#include "host_clock.h"
#include "x_server.h"

enum { MAX_FAILED = 8, MAX_TESTS = 8, TEST_MS = 3000 };

struct place { const char *image, *tools, *out; };

static int join(char *to, const char *folder, const char *name) {
    int n = snprintf(to, PATH_MAX, "%s/%s", folder, name);
    return n > 0 && n < PATH_MAX ? 0 : -1;
}

/* Shows the file, folder or link `from` at the path `to`. */
static int show(const char *from, const char *to) {
    struct stat st, old;
    if (lstat(from, &st)) return -1;
    if (S_ISLNK(st.st_mode)) {
        char target[PATH_MAX];
        ssize_t n = readlink(from, target, sizeof(target) - 1);
        if (n <= 0) return -1;
        target[n] = '\0';
        return symlink(target, to);
    }
    if (lstat(to, &old)) {
        int fd = S_ISDIR(st.st_mode) ? mkdir(to, 0755) : open(to, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd < 0) return -1;
        if (!S_ISDIR(st.st_mode)) close(fd);
    }
    return mount(from, to, NULL, MS_BIND, NULL);
}

static int show_all(const char *from, const char *to) {
    DIR *folder = opendir(from);
    if (!folder) return -1;
    int bad = 0;
    for (struct dirent *entry; !bad && (entry = readdir(folder));) {
        char old_path[PATH_MAX], new_path[PATH_MAX];
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, "..")) continue;
        bad = join(old_path, from, entry->d_name) || join(new_path, to, entry->d_name) || show(old_path, new_path);
    }
    closedir(folder);
    return bad;
}

/* Takes an entry of the image away. A folder stays there without its content. */
static int hide(const char *path) {
    struct stat st;
    if (lstat(path, &st)) return errno != ENOENT;
    if (!S_ISLNK(st.st_mode) && umount2(path, MNT_DETACH)) return -1;
    return S_ISDIR(st.st_mode) ? 0 : unlink(path);
}

/* Puts a tool at its path. A folder on the way shows its entries one by one from then on. */
static int put(const struct place *at, const char *name) {
    char target[PATH_MAX], path[PATH_MAX], image[PATH_MAX], part[PATH_MAX], folder[PATH_MAX];
    struct stat here, top;
    if (join(path, at->out, name) || join(target, at->tools, name) || stat(at->out, &top)) return -1;
    for (const char *slash = strchr(name, '/'); slash; slash = strchr(slash + 1, '/')) {
        snprintf(part, sizeof(part), "%.*s", (int)(slash - name), name);
        if (join(folder, at->out, part) || join(image, at->image, part)) return -1;
        int missing = lstat(folder, &here);
        /* This folder is ours already. */
        if (!missing && S_ISDIR(here.st_mode) && here.st_dev == top.st_dev) continue;
        if (hide(folder) || (mkdir(folder, 0755) && errno != EEXIST)) return -1;
        if (!missing && show_all(image, folder)) return -1;
    }
    return hide(path) || show(target, path);
}

/* Starts a tool with every symbol of its libraries. */
static pid_t start_test(const char *tool) {
    pid_t child = fork();
    if (child == 0) {
        setenv("LD_BIND_NOW", "1", 1);
        execl(tool, tool, "--self-test", (char *)NULL);
        _exit(127);
    }
    return child;
}

/* Waits for the end of a test. A tool that hangs fails too. */
static int passes(pid_t child) {
    if (child < 0) return 0;
    for (int ms = 0;; ms++) {
        int status;
        pid_t done = waitpid(child, &status, ms < TEST_MS ? WNOHANG : 0);
        if (done == child) return WIFEXITED(status) && WEXITSTATUS(status) == 0;
        if (done < 0 && errno != EINTR) return 0;
        if (ms == TEST_MS - 1) kill(child, SIGKILL);
        nanosleep(&(struct timespec){.tv_nsec = 1000000}, NULL);
    }
}

struct test { char name[256]; pid_t child; };

/* Starts the tests of all tools beside each other, because each one reads its libraries from the disk. */
static int start_tests(const struct place *at, FILE *list, struct test *tests) {
    char path[PATH_MAX], line[512], need[256], word[256];
    int count = 0;
    while (count < MAX_TESTS && fgets(line, sizeof(line), list)) {
        struct test *test = &tests[count];
        if (sscanf(line, "%255s %255s %255s", test->name, need, word) != 3 || strcmp(word, "test")) continue;
        if (join(path, at->image, need) || access(path, F_OK) || join(path, at->tools, test->name)) continue;
        test->child = start_test(path);
        count++;
    }
    rewind(list);
    return count;
}

static int starts(const struct test *tests, int count, const char *name, const char *tool) {
    for (int i = 0; i < count; i++)
        if (!strcmp(tests[i].name, name)) return passes(tests[i].child);
    return passes(start_test(tool));
}

static uint64_t mix(uint64_t sum, uint64_t word) {
    return (sum ^ word) * 0x100000001b3ULL;
}

/* A name for the libraries of an image: its file system, the folder of the libraries and the list of the
 * loader. It has 56 bits. Zero: this file system has no name of its own. */
static uint64_t name_of_libraries(const char *image) {
    const char *parts[] = {"usr/lib", "etc/ld.so.cache"};
    struct statfs fs;
    uint32_t id[2];
    if (statfs(image, &fs)) return 0;
    memcpy(id, &fs.f_fsid, sizeof(id));
    if (!id[0] && !id[1]) return 0;
    uint64_t sum = mix(mix(0xcbf29ce484222325ULL, id[0]), id[1]);
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        char path[PATH_MAX];
        struct stat st;
        if (join(path, image, parts[i]) || stat(path, &st)) {
            sum = mix(sum, i);
            continue;
        }
        const uint64_t words[] = {st.st_ino, (uint64_t)st.st_size, (uint64_t)st.st_mtim.tv_sec,
                                  (uint64_t)st.st_mtim.tv_nsec, (uint64_t)st.st_ctim.tv_sec,
                                  (uint64_t)st.st_ctim.tv_nsec};
        for (size_t w = 0; w < sizeof(words) / sizeof(words[0]); w++) sum = mix(sum, words[w]);
    }
    sum ^= sum >> 56;
    sum &= (1ULL << 56) - 1;
    return sum ? sum : 1;
}

/* `known`: all tools start in this image, so there is no test. `passed` gets 1 when all tests of this call
 * went well. */
static int set_up(const struct place *at, int known, int *passed) {
    char path[PATH_MAX], line[512], name[256], need[256], word[256];
    char failed[MAX_FAILED][256];
    struct test tests[MAX_TESTS];
    int bad = 0, failures = 0;
    if (show_all(at->image, at->out) || join(path, at->tools, "list")) return -1;
    FILE *list = fopen(path, "r");
    if (!list) return -1;
    int count = known ? 0 : start_tests(at, list, tests);
    /* launch.sh copies this file to the log of the program. */
    FILE *kept = join(path, at->tools, "kept") ? NULL : fopen(path, "w");
    while (!bad && fgets(line, sizeof(line), list)) {
        int words = sscanf(line, "%255s %255s %255s", name, need, word), skip = 0;
        if (words < 2) continue;
        for (int i = 0; i < failures; i++) skip |= !strcmp(need, failed[i]);
        /* The file that a tool needs can be an earlier tool of this list. */
        if (skip || (strcmp(need, "-") && (join(path, at->out, need) || access(path, F_OK)))) continue;
        /* "!" names a file. A tool stays away from an image that has this file. */
        if (words == 3 && *word == '!' && (join(path, at->image, word + 1) || !access(path, F_OK))) continue;
        if (words == 3 && !known && !strcmp(word, "test") &&
            (join(path, at->tools, name) || !starts(tests, count, name, path))) {
            if (kept) fprintf(kept, "CranOS keeps %s of this image. The new one does not start.\n", name);
            bad = failures == MAX_FAILED;
            if (!bad) strcpy(failed[failures++], name);
            continue;
        }
        bad = put(at, name);
    }
    fclose(list);
    if (kept) fclose(kept);
    *passed = !bad && count && !failures;
    return bad;
}

/* The package builder copies its scripts and tools into the images that it makes. They belong
 * together, so it keeps all of them. A test or a developer can keep the tools of another image. */
static int keeps_own_tools(const char *image) {
    const char *signs[] = {"etc/cran-own-tools", "arch_pkg.py"};
    char path[PATH_MAX];
    if (join(path, image, "etc/cran-guest") || access(path, F_OK)) return 1;
    for (size_t i = 0; i < sizeof(signs) / sizeof(signs[0]); i++)
        if (join(path, image, signs[i]) || !access(path, F_OK)) return 1;
    return 0;
}

/* Gives dconf the settings for one look: `look-1` or `look-2` becomes `look.db`. A program keeps the old file
 * open. A zero at its start tells the program to open the new one. */
static int show_settings(const char *tools, char digit) {
    char path[PATH_MAX], fresh[PATH_MAX], data[4096];
    snprintf(path, sizeof(path), "%s/look-%c", tools, digit);
    int from = open(path, O_RDONLY | O_CLOEXEC);
    if (from < 0) return -1;
    ssize_t size = read(from, data, sizeof(data));
    close(from);
    if (size <= 0 || join(fresh, tools, "look.new") || join(path, tools, "look.db")) return -1;
    int to = open(fresh, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (to < 0) return -1;
    int old = open(path, O_WRONLY | O_CLOEXEC);
    int bad = write(to, data, (size_t)size) != size || rename(fresh, path);
    close(to);
    if (old >= 0) {
        bad = bad || pwrite(old, "\0\0\0\0\0\0\0", 8, 0) != 8;
        close(old);
    }
    return bad;
}

/* The programs learn from `look` if the desktop is dark or light (cranos_look.c). It holds one digit.
 * A write only at a change lets them sleep. An older desktop answers with the time. Returns 1 for a change
 * of the look that programs saw before. */
static int show_look(const char *tools, uint64_t answer, char *shown) {
    char digit = (char)('0' + answer), path[PATH_MAX];
    if ((answer != 1 && answer != 2) || digit == *shown || join(path, tools, "look")) return 0;
    int fd = open(path, O_WRONLY | O_CREAT | O_CLOEXEC, 0644);
    if (fd < 0) return 0;
    int changed = 0;
    (void)show_settings(tools, digit);
    if (pwrite(fd, &digit, 1, 0) == 1) {
        changed = *shown != 0;
        *shown = digit;
    }
    close(fd);
    return changed;
}

static sigjmp_buf no_host;

static void leave_question(int sig) {
    (void)sig;
    siglongjmp(no_host, 1);
}

/* The question goes into the lowest byte: 4 asks if all tools start in the image, 5 says that they do.
 * A computer without CranOS stops the program at this call (`#UD` -> SIGILL on Intel, or `#GP` ->
 * SIGSEGV on AMD under Hyper-V). Then the answer is 0 and the tools get their tests. */
static uint64_t tell_tests(uint64_t question, uint64_t name) {
    struct sigaction leave = {.sa_handler = leave_question}, before_ill, before_segv;
    volatile uint64_t told = 0;
    if (sigaction(SIGILL, &leave, &before_ill)) return 0;
    if (sigaction(SIGSEGV, &leave, &before_segv)) {
        (void)sigaction(SIGILL, &before_ill, NULL);
        return 0;
    }
    if (!sigsetjmp(no_host, 1)) {
        uint64_t answer = HC_CLOCK;
        __asm__ volatile("vmmcall" : "+a"(answer) : "b"(0ULL), "c"(question | name << 8) : "memory", "cc");
        told = answer;
    }
    (void)sigaction(SIGSEGV, &before_segv, NULL);
    (void)sigaction(SIGILL, &before_ill, NULL);
    return told;
}

#ifndef CRANOS_TEST
/* The programs wait for a message of dconf on their bus. */
static void tell_programs(void) {
    if (access("/tmp/run/bus", F_OK) || fork() != 0) return;
    char *const environment[] = {"DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/run/bus", "GSETTINGS_BACKEND=memory", NULL};
    char *const command[] = {"/mnt/cranos_look", "--changed", NULL};
    for (int fd = 0; fd < 3; fd++) (void)!open("/dev/null", O_RDWR);
    if (!setgid(1000) && !setuid(1000)) execve(command[0], command, environment);
    _exit(127);
}

static void follow_look(char *shown) {
    uint64_t answer = HC_CLOCK;
    __asm__ volatile("vmmcall" : "+a"(answer) : "b"(0ULL), "c"(2ULL) : "memory", "cc");
    if (show_look("/tools", answer, shown)) tell_programs();
}

/* One small process sets the clock of the guest while programs run, also after a start from memory. It
 * asks for the look of the desktop in the same wake. */
static void follow_clock(void) {
    char shown = 0;
    int asked[2];
    int waits = pipe2(asked, O_CLOEXEC) == 0;
    pid_t child = fork();
    if (child != 0) {
        /* The programs start after the first answer. Outside of CranOS the call ends the child, and the pipe
         * closes too. */
        if (waits) {
            close(asked[1]);
            while (child > 0 && read(asked[0], &shown, 1) < 0 && errno == EINTR) {}
            close(asked[0]);
        }
        return;
    }
    follow_look(&shown);
    if (waits) {
        close(asked[0]);
        close(asked[1]);
    }
    setsid();
    prctl(PR_SET_NAME, "cranos-clock");
    signal(SIGCHLD, SIG_IGN);
    for (int fd = 0; fd < 3; fd++) close(fd);
    for (;;) {
        follow_host_clock();
        follow_look(&shown);
        sleep(1);
    }
}

/* The X server of the common Linux reads the fonts and the keyboards of the image (x_server.h). */
static void show_image_to_x_server(const char *image) {
    char usr[PATH_MAX];
    if (access(X_SERVER_SOCKETS, F_OK)) return;
    if (join(usr, image, "usr") || mount(usr, X_SERVER_ROOT "/usr", NULL, MS_BIND, NULL)) end_x_server();
}

int main(void) {
    follow_clock();
    const struct place at = {"/image", "/tools", "/mnt"};
    if (keeps_own_tools(at.out)) {
        end_x_server();
        return 0;
    }
    if (mkdir(at.image, 0755) || mount(at.out, at.image, NULL, MS_MOVE, NULL)) {
        perror("CranOS cannot move the image");
        end_x_server();
        return 0;
    }
    if (!mount("tools", at.out, "tmpfs", 0, "mode=0755,size=1m")) {
        uint64_t name = name_of_libraries(at.image);
        int known = name && tell_tests(4, name) == 1, passed = 0;
        if (!set_up(&at, known, &passed) && !mount(NULL, at.out, NULL, MS_REMOUNT | MS_RDONLY, NULL)) {
            if (name && passed) (void)tell_tests(5, name);
            show_image_to_x_server(at.image);
            return 0;
        }
        perror("CranOS uses the tools of the image");
        umount2(at.out, MNT_DETACH);
    }
    end_x_server();
    return mount(at.image, at.out, NULL, MS_MOVE, NULL) ? 1 : 0;
}
#endif
