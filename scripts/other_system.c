/* The first and only program of a small Linux beside CranOS. It mounts the volumes of the computer, does one
 * step of test_other_system_boot.py in the home of a program and unmounts them. The step, the time and the
 * number of files come from the command line of the kernel. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

static _Noreturn void end(const char *format, ...) {
    va_list rest;
    va_start(rest, format);
    vprintf(format, rest);
    va_end(rest);
    printf("\n");
    fflush(NULL);
    sync();
    reboot(RB_AUTOBOOT);
    for (;;) pause();
}

static void need(int ok, const char *what) {
    if (!ok) end("[other-system] failed: %s: %s", what, strerror(errno));
}

static void put(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    need(fd >= 0 && write(fd, text, strlen(text)) == (ssize_t)strlen(text) && fsync(fd) == 0 && close(fd) == 0, path);
}

/* The home of a program gets as many files as the profile of a browser. */
static void fill(int files) {
    char path[128];
    for (int i = 0; i < files; i++) {
        snprintf(path, sizeof(path), "homes/one/%02d", i % 40);
        need(mkdir(path, 0755) == 0 || errno == EEXIST, path);
        snprintf(path, sizeof(path), "homes/one/%02d/%d", i % 40, i);
        put(path, "a file of the profile\n");
    }
}

static void step(const char *name, int files) {
    struct stat note;
    char text[64] = "";
    if (strcmp(name, "fill") == 0) {
        need((mkdir("homes", 0755) == 0 || errno == EEXIST) && mkdir("homes/one", 0755) == 0, "folders");
        put("homes/one/note", "one");
        fill(files);
        return;
    }
    need(stat("homes/one/note", &note) == 0 && note.st_size == 3, "note");
    int fd = open("homes/one/note", O_RDWR);
    need(fd >= 0 && read(fd, text, sizeof(text)) == 3, "read of the note");
    if (strcmp(name, "look") == 0 || strcmp(name, "power") == 0) {
        /* The mount and the read are all. After "power" the ext4 volume gets no unmount. */
    } else if (strcmp(name, "beside") == 0) {
        put("homes/note", "beside the home");
    } else if (strcmp(name, "same-size") == 0) {
        /* The size and the date of the file say nothing about this change. */
        struct timespec dates[2] = {note.st_atim, note.st_mtim};
        need(pwrite(fd, "two", 3, 0) == 3 && futimens(fd, dates) == 0, "change of the note");
        struct stat now;
        need(fstat(fd, &now) == 0 && now.st_size == 3 && now.st_mtim.tv_sec == note.st_mtim.tv_sec, "old date");
    } else if (strcmp(name, "replace") == 0) {
        put("homes/one/new", "two");
        need(rename("homes/one/new", "homes/one/note") == 0, "new note");
    } else {
        end("[other-system] failed: unknown step %s", name);
    }
    close(fd);
}

int main(void) {
    char line[1024] = "", name[32] = "", fs[8];
    long when = 0;
    int files = 0;
    mkdir("/proc", 0755), mkdir("/dev", 0755), mkdir("/v", 0755);
    need(mount("proc", "/proc", "proc", 0, NULL) == 0, "proc");
    need(mount("dev", "/dev", "devtmpfs", 0, NULL) == 0 || errno == EBUSY, "dev");
    FILE *in = fopen("/proc/cmdline", "r");
    need(in && fgets(line, sizeof(line), in), "command line");
    const char *at = strstr(line, "other=");
    need(at && sscanf(at, "other=%31[^,],%ld,%d", name, &when, &files) == 3, "other=");
    struct timeval now = {.tv_sec = when};
    need(settimeofday(&now, NULL) == 0, "time");
    const char *disks[] = {"/dev/vda", "/dev/vdb"};
    need(access(disks[0], F_OK) == 0, disks[0]);
    for (int i = 0; i < 2 && access(disks[i], F_OK) == 0; i++) {
        snprintf(fs, sizeof(fs), "%s", i == 0 ? "ext4" : "ntfs3");
        need(mount(disks[i], "/v", fs, 0, "") == 0, fs);
        need(chdir("/v") == 0, "/v");
        step(name, files);
        need(chdir("/") == 0, "/");
        if (i > 0 || strcmp(name, "power") != 0) need(umount("/v") == 0, "unmount");
    }
    end("[other-system] done: %s", name);
}
