/* The commands of the start scripts that an image from an early builder lacks. launch.sh puts them
 * behind the commands of the image. Each one takes only the options that the scripts use.
 * test_script_commands.py compares the scripts with this list. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdio.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

enum { WRONG_USE = 64 };

static int failed(const char *command, const char *object) {
    fprintf(stderr, "%s: %s: %s\n", command, object, strerror(errno));
    return 1;
}

/* chroot FOLDER PROGRAM ARGUMENT... */
static int run_chroot(char **args) {
    if (!args[0] || !args[1]) return WRONG_USE;
    if (chroot(args[0]) || chdir("/")) {
        failed("chroot", args[0]);
        return 125;
    }
    execvp(args[1], args + 1);
    int missing = errno == ENOENT;
    failed("chroot", args[1]);
    return missing ? 127 : 126;
}

static int drop(const char *path, const struct stat *st, int kind, struct FTW *place) {
    (void)st, (void)kind, (void)place;
    return remove(path) ? failed("rm", path) : 0;
}

/* rm [-f] [-r] [--] PATH... */
static int run_rm(char **args) {
    int missing_is_fine = 0, folders = 0, bad = 0;
    for (; *args && **args == '-'; args++) {
        if (!strcmp(*args, "--")) {
            args++;
            break;
        }
        for (const char *option = *args + 1; *option; option++) {
            if (*option == 'f') missing_is_fine = 1;
            else if (*option == 'r') folders = 1;
            else return WRONG_USE;
        }
    }
    if (!*args && !missing_is_fine) return WRONG_USE;
    for (; *args; args++) {
        struct stat st;
        if (lstat(*args, &st)) {
            if (!missing_is_fine || errno != ENOENT) bad = failed("rm", *args);
        } else if (S_ISDIR(st.st_mode) && !folders) {
            errno = EISDIR;
            bad = failed("rm", *args);
        } else if (S_ISDIR(st.st_mode)) {
            bad |= nftw(*args, drop, 16, FTW_DEPTH | FTW_PHYS) != 0;
        } else if (unlink(*args)) {
            bad = failed("rm", *args);
        }
    }
    return bad;
}

/* umount [-n] PATH. No guest has a list of mounts in a file, so -n changes nothing. */
static int run_umount(char **args) {
    if (*args && !strcmp(*args, "-n")) args++;
    if (!args[0] || args[0][0] == '-' || args[1]) return WRONG_USE;
    return umount2(args[0], 0) ? failed("umount", args[0]) : 0;
}

/* insmod FILE [NAME=VALUE]... */
static int run_insmod(char **args) {
    char values[1024] = "";
    size_t used = 0;
    if (!args[0] || args[0][0] == '-') return WRONG_USE;
    for (char **value = args + 1; *value; value++) {
        int n = snprintf(values + used, sizeof(values) - used, "%s%s", used ? " " : "", *value);
        if (n < 0 || (size_t)n >= sizeof(values) - used) return WRONG_USE;
        used += (size_t)n;
    }
    int file = open(args[0], O_RDONLY | O_CLOEXEC);
    if (file < 0 || syscall(SYS_finit_module, file, values, 0)) return failed("insmod", args[0]);
    return 0;
}

int main(int argc, char **argv) {
    static const struct { const char *name; int (*run)(char **args); } commands[] = {
        {"chroot", run_chroot}, {"insmod", run_insmod}, {"rm", run_rm}, {"umount", run_umount},
    };
    const char *call = argc > 0 ? argv[0] : "", *slash = strrchr(call, '/');
    if (slash) call = slash + 1;
    for (size_t i = 0; i < sizeof(commands) / sizeof(*commands); i++) {
        if (strcmp(call, commands[i].name)) continue;
        int rc = commands[i].run(argv + 1);
        if (rc == WRONG_USE) fprintf(stderr, "%s of CranOS cannot do this\n", call);
        return rc;
    }
    fprintf(stderr, "CranOS has no tool %s\n", call);
    return 127;
}
