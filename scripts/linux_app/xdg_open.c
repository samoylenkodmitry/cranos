/*
 * /usr/bin/xdg-open of a CranOS guest. The desktop opens a web or a mail address in the program
 * that the person chose. That program can run in another container.
 *
 * A path of this guest means nothing to another container. The script of the package opens it.
 *
 * The exit codes are the codes of xdg-open: 1 syntax, 2 no file, 3 no program, 4 the action failed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#include "guest_request.h"

#ifndef CRANOS_PACKAGE_OPEN
#define CRANOS_PACKAGE_OPEN "/usr/bin/xdg-open.package"
#endif
#ifndef CRANOS_IMAGE_OPEN
#define CRANOS_IMAGE_OPEN "/usr/bin/xdg-open"
#endif
#define MAX_ADDRESS 2048

static int has_scheme(const char *text, const char *scheme) {
    return strncasecmp(text, scheme, strlen(scheme)) == 0;
}

/* An address has only printable ASCII characters. Programs also send readable letters and spaces.
 * Returns the length, or 0 when the address does not fit. */
static size_t address_of(const char *text, char *out, size_t cap) {
    static const char hex[] = "0123456789ABCDEF";
    size_t n = 0;
    for (const unsigned char *c = (const unsigned char *)text; *c; c++) {
        int plain = *c > 0x20 && *c < 0x7f;
        if (n + (plain ? 1 : 3) >= cap) return 0;
        if (plain) {
            out[n++] = (char)*c;
        } else {
            out[n++] = '%';
            out[n++] = hex[*c >> 4];
            out[n++] = hex[*c & 15];
        }
    }
    out[n] = '\0';
    return n;
}

/* An image from an older builder gets this program from CranOS at another path. The script of the
 * package still has its own name there. */
static int is_other_program(const char *path) {
    struct stat own, other;
    return !stat("/proc/self/exe", &own) && !stat(path, &other)
        && (own.st_dev != other.st_dev || own.st_ino != other.st_ino);
}

int main(int argc, char **argv) {
    if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "--manual"))) {
        puts("xdg-open { file | URL }");
        return 0;
    }
    if (argc == 2 && !strcmp(argv[1], "--version")) {
        puts("xdg-open of CranOS 1");
        return 0;
    }
    if (argc != 2 || argv[1][0] == '-' || argv[1][0] == '\0') {
        fputs("xdg-open: give one file or one address\n", stderr);
        return 1;
    }
    const char *target = argv[1];
    if (!has_scheme(target, "http://") && !has_scheme(target, "https://") && !has_scheme(target, "mailto:")) {
        execv(CRANOS_PACKAGE_OPEN, argv);
        if (is_other_program(CRANOS_IMAGE_OPEN)) execv(CRANOS_IMAGE_OPEN, argv);
        fprintf(stderr, "xdg-open: this container has no program for %s\n", target);
        return 3;
    }
    char address[MAX_ADDRESS + 1];
    size_t len = address_of(target, address, sizeof(address));
    static struct cranos_request request;
    cranos_request_begin(&request, CRANOS_REQUEST_LINK, (uint32_t)getpid());
    if (len == 0 || cranos_request_field(&request, CRANOS_FIELD_ADDRESS, address, len) != 0) {
        fputs("xdg-open: the address is too long\n", stderr);
        return 4;
    }
    uint64_t answer = cranos_request_send(&request);
    if (answer == CRANOS_ANSWER_TAKEN) return 0;
    fputs(answer == CRANOS_ANSWER_TOO_MANY    ? "xdg-open: too many links at once\n"
          : answer == CRANOS_ANSWER_NOT_ALLOWED ? "xdg-open: the desktop refused the address\n"
                                                : "xdg-open: this desktop cannot open links\n",
          stderr);
    return 4;
}
