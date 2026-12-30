// Reads a file of its image without the memory of Linux and compares each block. The window has another color after
// each pass: the green part counts the passes. After a fault the blue part is 0xa5. See test_image_places_boot.py.
//
// The arguments are the red part of the color and a file. Block N of the file holds N in each place, or it holds zeros
// in the ranges after the file: FIRST COUNT.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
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

int main(int argc, char **argv) {
    struct stat st;
    uint32_t *data;
    if (argc < 3 || argc % 2 == 0 || !(display = XOpenDisplay(NULL)) || posix_memalign((void **)&data, BLOCK, PIECE))
        return 3;
    int red = atoi(argv[1]);
    window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, 400, 300, 0, 0, 0);
    XMapWindow(display, window);
    show(red, 0, 0x5a);
    int file = open(argv[2], O_RDONLY | O_DIRECT);
    if (file < 0 || fstat(file, &st))
        return 4;
    long pieces = st.st_size / PIECE;
    for (unsigned pass = 1;; pass++) {
        for (long i = 0; i < pieces; i++) {
            // A step of 7 pieces reads the file out of its order.
            long piece = pieces % 7 ? i * 7 % pieces : i;
            ssize_t len = pread(file, data, PIECE, piece * PIECE);
            for (long at = 0; at < PIECE / 4; at++) {
                uint32_t block = piece * (PIECE / BLOCK) + at / (BLOCK / 4), wanted = block;
                for (int range = 3; range < argc; range += 2) {
                    long from = atol(argv[range]);
                    if (block >= from && block < from + atol(argv[range + 1]))
                        wanted = 0;
                }
                if (len == PIECE && data[at] == wanted)
                    continue;
                char text[100];
                int letters = snprintf(text, sizeof(text), "block %u: length %zd, %#x", block, len, data[at]);
                for (;; sleep(1)) {
                    show(red, pass, 0xa5);
                    XSetForeground(display, DefaultGC(display, 0), 0xffffff);
                    XDrawString(display, window, DefaultGC(display, 0), 20, 40, text, letters);
                    XSync(display, False);
                }
            }
        }
        show(red, pass, 0x5a);
    }
}
