// Reads a file of its image without the memory of Linux and compares each block. The window has another color after
// each pass: the green part counts the passes. After a fault the blue part is 0xa5. See test_image_places_boot.py.
//
// The arguments are the red part of the color, a file and a file with zeros. Block N of the first file holds N in each
// place, or it holds zeros in the ranges after these arguments: FIRST COUNT.
//
// With the word "copy" the program copies an image to other files: RED copy END FROM TO... It sets the size of each new
// file first and never writes its end.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define BLOCK 4096
#define PIECE (256 * BLOCK)

static Display *display;
static Window window;

static void show(int red, unsigned pass, int blue) {
    XSetForeground(display, DefaultGC(display, 0), red << 16 | (pass % 15 * 16 + 8) << 8 | blue);
    XFillRectangle(display, window, DefaultGC(display, 0), 0, 0, 400, 300);
    XSync(display, False);
}

static void stop(int red, const char *text) {
    for (;; sleep(1)) {
        show(red, 0, 0xa5);
        XSetForeground(display, DefaultGC(display, 0), 0xffffff);
        XDrawString(display, window, DefaultGC(display, 0), 20, 40, text, strlen(text));
        XSync(display, False);
    }
}

static void copy(int red, uint32_t *data, char **names) {
    long end = atol(names[0]);
    int from = open(names[1], O_RDONLY);
    struct stat st;
    if (from < 0 || fstat(from, &st))
        stop(red, "the image does not open");
    for (names += 2; *names; names++) {
        int to = open(*names, O_WRONLY | O_CREAT | O_EXCL, 0644);
        if (to < 0 || ftruncate(to, st.st_size))
            stop(red, "the new file does not open");
        for (long at = 0; at < st.st_size - end; at += PIECE)
            if (pread(from, data, PIECE, at) != PIECE || pwrite(to, data, PIECE, at) != PIECE)
                stop(red, "the copy failed");
        if (fsync(to) || close(to))
            stop(red, "the new file is not on the disk");
    }
    for (unsigned pass = 1;; pass++, usleep(300000))
        show(red, pass, 0x5a);
}

int main(int argc, char **argv) {
    struct stat st;
    uint32_t *data;
    if (argc < 4 || !(display = XOpenDisplay(NULL)) || posix_memalign((void **)&data, BLOCK, PIECE))
        return 3;
    int red = atoi(argv[1]);
    window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, 400, 300, 0, 0, 0);
    XMapWindow(display, window);
    show(red, 0, 0x5a);
    if (strcmp(argv[2], "copy") == 0)
        copy(red, data, argv + 3);
    if (argc % 2)
        return 3;
    int file = open(argv[2], O_RDONLY | O_DIRECT);
    int zeros = open(argv[3], O_RDONLY | O_DIRECT);
    if (file < 0 || fstat(file, &st) || zeros < 0)
        return 4;
    long pieces = st.st_size / PIECE;
    for (unsigned pass = 1;; pass++) {
        for (long i = 0; i < pieces; i++) {
            // A step of 7 pieces reads the file out of its order.
            long piece = pieces % 7 ? i * 7 % pieces : i;
            ssize_t len = pread(file, data, PIECE, piece * PIECE);
            for (long at = 0; at < PIECE / 4; at++) {
                uint32_t block = piece * (PIECE / BLOCK) + at / (BLOCK / 4), wanted = block;
                for (int range = 4; range < argc; range += 2) {
                    long from = atol(argv[range]);
                    if (block >= from && block < from + atol(argv[range + 1]))
                        wanted = 0;
                }
                if (len == PIECE && data[at] == wanted)
                    continue;
                char text[100];
                snprintf(text, sizeof(text), "block %u: length %zd, %#x", block, len, data[at]);
                stop(red, text);
            }
        }
        ssize_t len;
        for (long at = 0; (len = pread(zeros, data, PIECE, at)) != 0; at += PIECE)
            for (long i = 0; i < PIECE / 4; i++)
                if (len != PIECE || data[i])
                    stop(red, "the end of the image has data");
        show(red, pass, 0x5a);
    }
}
