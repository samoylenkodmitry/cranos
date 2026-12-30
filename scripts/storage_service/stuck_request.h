/* One thread serves the requests for all disks, and Linux can hang in one of them for ever. A second thread looks
 * after the running request. When nothing can end it any more, the service ends as after a crash, and CranOS starts
 * it again.
 *
 * A slow disk is no reason. Linux waits for its answer then and counts the request to the disk as running. */
#ifndef CRANOS_STUCK_REQUEST_H
#define CRANOS_STUCK_REQUEST_H

#include <pthread.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* So many looks in a row must see no change. There is one second between them. */
#ifndef STUCK_LOOKS
#define STUCK_LOOKS 10
#endif
/* The other volumes get this time for the data that waits for a disk. */
#define STUCK_SAVE_S 5
#ifndef TASKS
#define TASKS "/proc/self/task"
#endif
#ifndef DISK_COUNTS
#define DISK_COUNTS "/proc/diskstats"
#endif

/* The work of the thread for requests. The number is odd while it works. */
static struct {
    unsigned number;
    pid_t thread;
    /* 0 is work without a request. */
    unsigned op;
    char name[200];
} g_work;
static sem_t g_guard;
static int g_guarded;

/* `name` is a path. It has no end mark. */
static void begin_work(unsigned op, const void *name, size_t len) {
    if (len >= sizeof(g_work.name)) len = sizeof(g_work.name) - 1;
    memcpy(g_work.name, name, len);
    g_work.name[len] = '\0';
    g_work.op = op;
    __atomic_fetch_add(&g_work.number, 1, __ATOMIC_SEQ_CST);
    /* The first work after a rest starts the looks. So a service without requests makes no wakes. */
    if (!__atomic_exchange_n(&g_guarded, 1, __ATOMIC_SEQ_CST)) sem_post(&g_guard);
}

static void end_work(void) {
    __atomic_fetch_add(&g_work.number, 1, __ATOMIC_SEQ_CST);
}

struct look {
    unsigned number;
    /* The thread waits, and it began to run so often. */
    int waits;
    unsigned long runs;
    /* No disk has a request, and this is the sum over all counts of the disks. */
    int quiet;
    uint64_t counts;
};

/* Returns the length, or 0 when the file does not fit. */
static size_t read_counts(const char *path, char *text, size_t size) {
    FILE *file = fopen(path, "re");
    if (!file) return 0;
    size_t len = fread(text, 1, size - 1, file);
    int whole = !ferror(file) && len < size - 1;
    fclose(file);
    text[len] = '\0';
    return whole ? len : 0;
}

static void look_at_thread(struct look *look) {
    char path[64], text[4096];
    snprintf(path, sizeof(path), TASKS "/%d/status", (int)g_work.thread);
    if (read_counts(path, text, sizeof(text)) == 0) return;
    const char *state = strstr(text, "\nState:\t");
    const char *own = strstr(text, "\nvoluntary_ctxt_switches:\t"), *other = strstr(text, "\nnonvoluntary_ctxt_switches:\t");
    if (!state || !own || !other) return;
    look->waits = state[8] == 'D' || state[8] == 'S';
    look->runs = strtoul(strchr(own, '\t'), NULL, 10) + strtoul(strchr(other, '\t'), NULL, 10);
}

static void look_at_disks(struct look *look) {
    static char text[32 << 10];
    if (read_counts(DISK_COUNTS, text, sizeof(text)) == 0) return;
    look->quiet = 1;
    look->counts = 14695981039346656037ULL;
    for (const char *at = text; *at; at++) look->counts = (look->counts ^ (unsigned char)*at) * 1099511628211ULL;
    for (char *line = text, *next; line && *line; line = next) {
        next = strchr(line, '\n');
        if (next) *next++ = '\0';
        unsigned long running;
        /* The number, the name, and the ninth count: the requests that the disk has now. */
        if (sscanf(line, "%*u %*u %*s %*u %*u %*u %*u %*u %*u %*u %*u %lu", &running) != 1 || running != 0) look->quiet = 0;
    }
}

static struct look take_look(void) {
    struct look look = {.number = __atomic_load_n(&g_work.number, __ATOMIC_SEQ_CST)};
    if (look.number % 2 == 0) return look;
    look_at_thread(&look);
    look_at_disks(&look);
    return look;
}

static int is_stuck(const struct look *old, const struct look *now) {
    return now->number % 2 == 1 && old->number == now->number && old->waits && now->waits && old->runs == now->runs &&
           old->quiet && now->quiet && old->counts == now->counts;
}

/* Waits for the next work. Returns when a look can be useful. */
static void rest_until_work(void) {
    __atomic_store_n(&g_guarded, 0, __ATOMIC_SEQ_CST);
    /* The other thread can have begun before it saw the change. */
    if (__atomic_load_n(&g_work.number, __ATOMIC_SEQ_CST) % 2 == 1 &&
        !__atomic_exchange_n(&g_guarded, 1, __ATOMIC_SEQ_CST)) return;
    while (sem_wait(&g_guard) != 0) {}
}

/* Returns when one work of the other thread stands still for ever. */
static void wait_for_stuck_work(void) {
    struct look old = take_look();
    for (unsigned same = 0; same < STUCK_LOOKS;) {
        sleep(1);
        struct look now = take_look();
        same = is_stuck(&old, &now) ? same + 1 : 0;
        /* No request came in this second. */
        if (now.number == old.number && now.number % 2 == 0) {
            rest_until_work();
            now = take_look();
        }
        old = now;
    }
}

#endif
