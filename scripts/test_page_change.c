// Looks for old memory after the first write to a shared page (#415 point 137). CranOS keeps the memory of
// this program at its close. After the next start all pieces of 2 MiB are shared again. The first write to a
// piece makes CranOS copy it, see VMEXIT_NPF in svm_smp.rs.
//
// The key F3 tries many pages once. Three threads work on each page, each on a processor of its own.
// - The reader reads two words all the time, so its TLB has the shared page.
// - The first writer writes one word. CranOS copies the piece.
// - The second writer did not use the page before. It writes the other word when the copy is just ready.
// A writer tells the reader after its write. The reader must then see the new word.
//
// "bad" in the report is the number of old words. "copies" is the number of slow first writes. It must be
// more than 100 after a start with kept memory, else the check proves nothing. The file "reports" keeps the
// line of each check. The window is blue before a check. After it the window is green without an old word, red
// with one and yellow when the check proves nothing. The argument is the memory in MiB.
#define _GNU_SOURCE
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <pthread.h>
#include <sched.h>
#include <stdalign.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <unistd.h>
#include <x86intrin.h>

enum {
    PAGE = 4096,
    // The words of a page that the writers use, half a page apart.
    WORD = PAGE / 2 / 8,
    PAGES_APART = 64,
    THREADS = 3,
    // Ticks of the clock. A write with a copy takes longer than COPY. A write that left the guest takes
    // longer than EXIT.
    COPY = 60000,
    EXIT = 2500,
    STEP = 1000,
};

struct word {
    alignas(64) _Atomic uint64_t value;
};

static uint64_t run, tries;
static _Atomic uint64_t *memory;
static pthread_barrier_t begin, end;
static struct word ready, go, told[2], done;
static uint64_t started, ticks[2], delay;
static unsigned old[2], copies, early;

static uint64_t load(struct word *word) {
    return atomic_load_explicit(&word->value, memory_order_acquire);
}

static void store(struct word *word, uint64_t value) {
    atomic_store_explicit(&word->value, value, memory_order_release);
}

static void wait_for(struct word *word, uint64_t value) {
    while (load(word) < value)
        _mm_pause();
}

static void read_page(_Atomic uint64_t *page, uint64_t number) {
    for (int word = 0; word < 2; word++)
        atomic_load_explicit(&page[word * WORD], memory_order_relaxed);
    atomic_fetch_add(&ready.value, 1);
    for (unsigned seen = 0; seen != 3;) {
        for (int word = 0; word < 2; word++) {
            uint64_t is_told = load(&told[word]) == number;
            uint64_t value = atomic_load_explicit(&page[word * WORD], memory_order_relaxed);
            if (is_told && !(seen & 1u << word)) {
                seen |= 1u << word;
                old[word] += value != number;
            }
        }
    }
}

static void write_word(_Atomic uint64_t *page, int word, uint64_t number) {
    uint64_t start = __rdtsc();
    atomic_store_explicit(&page[word * WORD], number, memory_order_relaxed);
    store(&told[word], number);
    _mm_mfence();
    ticks[word] = __rdtsc() - start;
}

static void write_first(_Atomic uint64_t *page, uint64_t number) {
    wait_for(&ready, number * 2);
    started = __rdtsc();
    store(&go, number);
    write_word(page, 0, number);
}

static void write_second(_Atomic uint64_t *page, uint64_t number) {
    atomic_fetch_add(&ready.value, 1);
    wait_for(&go, number);
    while (__rdtsc() - started < delay)
        _mm_pause();
    write_word(page, 1, number);
}

// Move the second write to the moment when the copy is just ready. A write before it leaves the guest.
static void adapt(void) {
    if (ticks[0] <= COPY)
        return;
    copies++;
    if (!delay) {
        delay = ticks[0];
    } else if (ticks[1] > EXIT) {
        early++;
        delay += STEP;
    } else if (delay > STEP) {
        delay -= STEP;
    }
}

static void *work(void *argument) {
    long self = (long)argument;
    cpu_set_t processor;
    CPU_ZERO(&processor);
    CPU_SET(self, &processor);
    if (pthread_setaffinity_np(pthread_self(), sizeof(processor), &processor))
        exit(7);
    for (;;) {
        pthread_barrier_wait(&begin);
        for (uint64_t at = 0; at < tries; at++) {
            // Each number is new for all checks of this run.
            uint64_t number = load(&done) / THREADS + 1;
            _Atomic uint64_t *page = memory + at * PAGES_APART * (PAGE / 8);
            if (self == 0)
                write_first(page, number);
            else if (self == 1)
                write_second(page, number);
            else
                read_page(page, number);
            atomic_fetch_add(&done.value, 1);
            wait_for(&done, number * THREADS);
            if (self == 0)
                adapt();
        }
        pthread_barrier_wait(&end);
    }
}

static int write_line(const char *name, const char *mode, int checks, int keys) {
    FILE *file = fopen(name, mode);
    if (!file)
        return 0;
    fprintf(file, "run=%016llx checks=%d keys=%d bad=%u first=%u second=%u copies=%u early=%u delay=%llu\n",
            (unsigned long long)run, checks, keys, old[0] + old[1], old[0], old[1], copies, early,
            (unsigned long long)delay);
    return !fclose(file);
}

enum { BLUE = 0x4080c0, GREEN = 0x209040, YELLOW = 0xe0c020, RED = 0xd02020 };

static void paint(Display *display, Window window, unsigned long color) {
    XSetWindowBackground(display, window, color);
    XClearWindow(display, window);
    XFlush(display);
}

static int report(Display *display, Window window, int checks, int keys) {
    if (!write_line("reports", "a", checks, keys) || !write_line("report.part", "w", checks, keys)
        || rename("report.part", "report"))
        return 0;
    if (checks)
        paint(display, window, old[0] + old[1] ? RED : copies > 100 ? GREEN : YELLOW);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 2 || getrandom(&run, sizeof(run), 0) != sizeof(run))
        return 2;
    size_t bytes = strtoul(argv[1], NULL, 10) << 20;
    memory = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED)
        return 3;
    // No page is empty, so the kept memory has all of them.
    for (size_t word = 0; word < bytes / 8; word += PAGE / 8)
        memory[word + 1] = run + word;
    tries = bytes / PAGE / PAGES_APART;
    pthread_barrier_init(&begin, NULL, THREADS + 1);
    pthread_barrier_init(&end, NULL, THREADS + 1);
    for (long self = 0; self < THREADS; self++) {
        pthread_t thread;
        if (pthread_create(&thread, NULL, work, (void *)self))
            return 6;
    }
    Display *display = XOpenDisplay(NULL);
    if (!display)
        return 4;
    Window window = XCreateSimpleWindow(display, DefaultRootWindow(display), 0, 0, 1120, 700, 0, 0, BLUE);
    XSelectInput(display, window, KeyPressMask | StructureNotifyMask);
    XMapWindow(display, window);
    for (int checks = 0, keys = 0;;) {
        XEvent event;
        XNextEvent(display, &event);
        if (event.type == MapNotify) {
            XSetInputFocus(display, window, RevertToPointerRoot, CurrentTime);
            if (!report(display, window, checks, keys))
                return 5;
        } else if (event.type == KeyPress) {
            KeySym key = XLookupKeysym(&event.xkey, 0);
            if (key >= XK_a && key <= XK_z)
                keys++;
            if (key != XK_F3)
                continue;
            paint(display, window, BLUE);
            old[0] = old[1] = copies = early = 0;
            pthread_barrier_wait(&begin);
            pthread_barrier_wait(&end);
            if (!report(display, window, ++checks, keys))
                return 5;
        }
    }
}
