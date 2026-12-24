// A program with much memory for the test of a close. Each page has values that depend on its number,
// on a random number of this run and on the version of its block. The key F3 checks all pages, writes
// the result into the home and then changes every seventh block. The result shows if the memory is
// whole and if it belongs to the same run. Each letter counts as typed text. The second argument is a
// text for the memory. Each of its letters is one too high, so no file of the test holds the text.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <emmintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <time.h>
#include <unistd.h>

enum { PAGE = 4096, WORDS = PAGE / 8, BLOCK = 512 };

static uint64_t run;
static uint64_t *memory;
static uint8_t *versions;
static size_t pages;

static uint64_t first(size_t page) {
    return (run ^ (page + 1) * 0x9e3779b97f4a7c15u) + versions[page / BLOCK];
}

static void fill(size_t page) {
    uint64_t value = first(page), *words = memory + page * WORDS;
    for (int i = 0; i < WORDS; i++)
        words[i] = value += 0xd1b54a32d192ed03u;
}

// One wrong bit in one word points to the memory of the computer. Then a second read from the memory
// itself gives the same value. A whole wrong page is an old or a foreign one.
struct damage {
    size_t pages, words, last_page, last_place;
    uint64_t bits, right, first_read, second_read;
};

static void check(size_t page, struct damage *damage) {
    uint64_t value = first(page), *words = memory + page * WORDS;
    size_t before = damage->words;
    for (int i = 0; i < WORDS; i++) {
        uint64_t read = words[i], wrong = read ^ (value += 0xd1b54a32d192ed03u);
        damage->words += wrong != 0;
        damage->bits |= wrong;
        if (wrong) {
            _mm_mfence();
            _mm_clflush(&words[i]);
            _mm_mfence();
            damage->last_place = i * sizeof(*words);
            damage->right = value;
            damage->first_read = read;
            damage->second_read = *(volatile uint64_t *)&words[i];
        }
    }
    if (damage->words != before) {
        damage->pages++;
        damage->last_page = page;
    }
}

static int report(int checks, int keys, struct damage damage) {
    FILE *file = fopen("report.part", "w");
    if (!file)
        return 0;
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    fprintf(file, "run=%016llx checks=%d keys=%d pages=%zu bad=%zu words=%zu bits=%016llx last_page=%zu "
            "last_place=%zu right=%016llx first_read=%016llx second_read=%016llx ms=%lld\n",
            (unsigned long long)run, checks, keys, pages, damage.pages, damage.words,
            (unsigned long long)damage.bits, damage.last_page, damage.last_place,
            (unsigned long long)damage.right, (unsigned long long)damage.first_read,
            (unsigned long long)damage.second_read, now.tv_sec * 1000LL + now.tv_nsec / 1000000);
    return !fclose(file) && !rename("report.part", "report");
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3 || getrandom(&run, sizeof(run), 0) != sizeof(run))
        return 2;
    pages = strtoul(argv[1], NULL, 10) * 256;
    memory = mmap(NULL, pages * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    versions = calloc(pages / BLOCK + 1, 1);
    if (memory == MAP_FAILED || !versions)
        return 3;
    for (size_t page = 0; page < pages; page++)
        fill(page);
    volatile char *text = argc == 3 ? calloc(256, PAGE) : NULL;
    for (int i = 0; text && i < 256 * PAGE; i++)
        text[i] = argv[2][i % strlen(argv[2])] - 1;
    Display *display = XOpenDisplay(NULL);
    if (!display)
        return 4;
    Window window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, 1120, 700, 0, 0, 0x4080c0);
    XSelectInput(display, window, KeyPressMask | StructureNotifyMask);
    XMapWindow(display, window);
    for (int checks = 0, keys = 0;;) {
        XEvent event;
        XNextEvent(display, &event);
        if (event.type == MapNotify) {
            XSetInputFocus(display, window, RevertToPointerRoot, CurrentTime);
            if (!report(checks, keys, (struct damage){0}))
                return 5;
        } else if (event.type == KeyPress) {
            KeySym key = XLookupKeysym(&event.xkey, 0);
            if (key >= XK_a && key <= XK_z)
                keys++;
            if (key != XK_F3)
                continue;
            struct damage damage = {0};
            for (size_t page = 0; page < pages; page++)
                check(page, &damage);
            if (!report(++checks, keys, damage))
                return 5;
            for (size_t block = checks % 7; block * BLOCK < pages; block += 7) {
                versions[block]++;
                for (size_t page = block * BLOCK; page < (block + 1) * BLOCK && page < pages; page++)
                    fill(page);
            }
        }
    }
}
