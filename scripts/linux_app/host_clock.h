/* The clock of a Linux guest follows the clock of CranOS. CranOS can get the right time from the
 * network after the start of the guest. */
#ifndef CRANOS_HOST_CLOCK_H
#define CRANOS_HOST_CLOCK_H
#include <stdint.h>
#include <time.h>

#define HC_CLOCK 0xC4A00005ULL
#define CLOCK_SECOND 1000000000LL

/* `answer` is the Unix time in nanoseconds. An older CranOS answers in seconds. The answer 0 says that
 * CranOS does not know the time, and -1 refuses. Returns 1 when `now` is wrong. `right` is the time to
 * set then. A small difference stays, so the clock of a running program does not jump for nothing. */
static int clock_is_wrong(uint64_t answer, struct timespec now, struct timespec *right) {
    if (answer == 0 || answer > INT64_MAX) return 0;
    int whole = answer < 1000ULL * CLOCK_SECOND;
    int64_t host = whole ? (int64_t)answer * CLOCK_SECOND : (int64_t)answer;
    int64_t off = host - ((int64_t)now.tv_sec * CLOCK_SECOND + now.tv_nsec);
    if (off < 0) off = -off;
    if (off < (whole ? 2 * CLOCK_SECOND : CLOCK_SECOND / 2)) return 0;
    *right = (struct timespec){.tv_sec = host / CLOCK_SECOND, .tv_nsec = host % CLOCK_SECOND};
    return 1;
}

#ifndef CRANOS_NO_HOST
static void follow_host_clock(void) {
    uint64_t answer = HC_CLOCK;
    struct timespec now, right;
    __asm__ volatile("vmmcall" : "+a"(answer) : "b"(0ULL), "c"(1ULL) : "memory", "cc");
    if (clock_gettime(CLOCK_REALTIME, &now) == 0 && clock_is_wrong(answer, now, &right))
        clock_settime(CLOCK_REALTIME, &right);
}
#endif
#endif
