/* An X server paints its whole screen black at its start. The screen has the largest size of a window, so this
 * paint gives 32 MB of memory to each program. `build.py` leads the painting function of the server through this
 * file. The first paint gives the pages back, and Linux shows a page of zeros at the next use. The memory of the
 * screen comes from `malloc`, so no other process has it. `scripts/linux_app/fresh_screen.c` does the same for the
 * X server of an image. */
#define _GNU_SOURCE
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

int __real_pixman_fill(uint32_t *, int, int, int, int, int, int, uint32_t);

static int
fresh(char *from, size_t size)
{
    uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    char *end = from + size;
    char *first = (char *) (((uintptr_t) from + page - 1) & -page);
    char *last = (char *) ((uintptr_t) end & -page);

    if (first >= last || madvise(first, (size_t) (last - first), MADV_DONTNEED))
        return 0;
    memset(from, 0, (size_t) (first - from));
    memset(last, 0, (size_t) (end - last));
    return 1;
}

int
__wrap_pixman_fill(uint32_t *bits, int stride, int bpp, int x, int y, int width, int height, uint32_t color)
{
    static int painted;

    /* The first paint of at least 2^18 pixels is the empty screen. No program has a connection then. */
    if (!painted && bpp == 32 && !x && !y && width == stride && height > 0 && width >= (1 << 18) / height) {
        painted = 1;
        if (!color && fresh((char *) bits, (size_t) width * (size_t) height * sizeof(*bits)))
            return 1;
    }
    return __real_pixman_fill(bits, stride, bpp, x, y, width, height, color);
}
