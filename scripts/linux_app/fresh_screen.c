/* A library for the X server of a program (`LD_PRELOAD`). An X server paints its whole screen black at its
 * start. The screen has the largest size of a window, so the paint gives 32 MB of memory to each program.
 * This memory is new. Linux gives a page of zeros at the first use, so an unused page is black already.
 * The first paint of the server leaves these pages out here. Each later paint goes to the usual function.
 * A server that cannot load this library starts without it. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { PAGE = 4096, SOME_PAGES = 512, SCREEN_PIXELS = 1 << 18 };

typedef int fill_function(uint32_t *, int, int, int, int, int, int, uint32_t);

/* The programs that the server starts work without the library. */
__attribute__((constructor)) static void only_here(void) {
    (void)unsetenv("LD_PRELOAD");
}

static int read_all(int fd, void *to, size_t size, off_t at) {
    return pread(fd, to, size, at) == (ssize_t)size;
}

/* Writes zeros into the pages that this process has used. Returns 0 when Linux does not tell them. */
static int clear_used(uint8_t *from, size_t size) {
    uint64_t pages[SOME_PAGES];
    uint8_t *end = from + size;
    uint8_t *first = (uint8_t *)(((uintptr_t)from + PAGE - 1) & -(uintptr_t)PAGE);
    uint8_t *last = (uint8_t *)((uintptr_t)end & -(uintptr_t)PAGE);
    int fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    int good = 1;
    for (uint8_t *at = first; good && at < last;) {
        size_t count = (size_t)(last - at) / PAGE;
        if (count > SOME_PAGES) count = SOME_PAGES;
        good = read_all(fd, pages, count * sizeof(*pages), (off_t)((uintptr_t)at / PAGE * sizeof(*pages)));
        /* The two highest bits: the page is in memory, or it is in swap. */
        for (size_t i = 0; good && i < count; i++)
            if (pages[i] >> 62) memset(at + i * PAGE, 0, PAGE);
        at += count * PAGE;
    }
    close(fd);
    if (!good) return 0;
    memset(from, 0, (size_t)(first - from));
    memset(last, 0, (size_t)(end - last));
    return 1;
}

__attribute__((visibility("default")))
int pixman_fill(uint32_t *bits, int stride, int bpp, int x, int y, int width, int height, uint32_t color) {
    static fill_function *usual;
    static int painted;
    /* The first large paint is the empty screen. No program has a connection then, so the memory belongs to
     * the server alone. */
    if (!painted && bpp == 32 && !x && !y && width == stride && height > 0 && width >= SCREEN_PIXELS / height) {
        painted = 1;
        if (!color && clear_used((uint8_t *)bits, (size_t)width * (size_t)height * sizeof(*bits))) return 1;
    }
    if (!usual) usual = (fill_function *)dlsym(RTLD_NEXT, "pixman_fill");
    /* The server paints on its own after a zero. */
    return usual ? usual(bits, stride, bpp, x, y, width, height, color) : 0;
}
