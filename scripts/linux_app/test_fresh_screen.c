/* cc -O2 -Wall -Wextra -Werror scripts/linux_app/test_fresh_screen.c -o test-fresh-screen && ./test-fresh-screen */
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <sys/mman.h>
static void *next_function(void *after, const char *name);
#define dlsym next_function
#include "fresh_screen.c"
#undef dlsym

enum { WIDTH = 3840, HEIGHT = 2160 };
static const size_t SCREEN = (size_t)WIDTH * HEIGHT * 4;
static int usual_calls;

static int usual_fill(uint32_t *bits, int stride, int bpp, int x, int y, int width, int height, uint32_t color) {
    assert(bpp == 32);
    usual_calls++;
    for (int row = y; row < y + height; row++)
        for (int at = x; at < x + width; at++) bits[(size_t)row * (size_t)stride + (size_t)at] = color;
    return 1;
}

static void *next_function(void *after, const char *name) {
    assert(after == RTLD_NEXT && !strcmp(name, "pixman_fill"));
    return (void *)usual_fill;
}

static size_t used_pages(const uint8_t *from, size_t count) {
    size_t used = 0;
    int fd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    assert(fd >= 0);
    for (size_t i = 0; i < count; i++) {
        uint64_t page;
        assert(read_all(fd, &page, sizeof(page), (off_t)(((uintptr_t)from / PAGE + i) * sizeof(page))));
        used += page >> 62 != 0;
    }
    close(fd);
    return used;
}

int main(void) {
    size_t pages = SCREEN / PAGE + 1;
    uint8_t *memory = mmap(NULL, pages * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(memory != MAP_FAILED);
#ifdef MADV_NOHUGEPAGE
    (void)madvise(memory, pages * PAGE, MADV_NOHUGEPAGE);
#endif
    assert(!setenv("LD_PRELOAD", "/none", 1));
    only_here();
    assert(!getenv("LD_PRELOAD"));

    /* A small paint and a part of a screen go to the usual function. The start of the screen has no page
     * border, because the server keeps a header before it. */
    uint32_t *screen = (uint32_t *)(memory + 16), small[64];
    assert(pixman_fill(small, 8, 32, 0, 0, 8, 8, 7) && small[63] == 7 && usual_calls == 1);

    /* The first paint clears what somebody wrote. It leaves the other pages alone. */
    memset(memory, 0xee, 3 * PAGE);
    memory[700 * PAGE + 5] = 1;
    memset(memory + SCREEN, 0xee, 16);
    assert(used_pages(memory, pages) == 5);
    assert(pixman_fill(screen, WIDTH, 32, 0, 0, WIDTH, HEIGHT, 0) && usual_calls == 1);
    assert(used_pages(memory, pages) == 5);
    assert(memory[15] == 0xee);
    for (size_t i = 0; i < (size_t)WIDTH * HEIGHT; i++) assert(!screen[i]);

    /* Every later paint is a usual one. */
    assert(pixman_fill(screen, WIDTH, 32, 0, 0, WIDTH, HEIGHT, 0) && usual_calls == 2);
    assert(pixman_fill(screen, WIDTH, 32, 5, 6, 2, 1, 9) && usual_calls == 3);
    assert(screen[6 * WIDTH + 5] == 9 && screen[6 * WIDTH + 6] == 9 && !screen[6 * WIDTH + 7]);

    puts("test_fresh_screen: the first paint uses no new memory");
    return 0;
}
