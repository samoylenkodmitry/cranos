/*
 * The time that a program of CranOS in the guest sleeps between two questions to the desktop. The
 * desktop cannot wake the program for a packet or an input. Each sleep costs a wake of a virtual CPU
 * and of a core, so an idle guest asks less often. Its first packet or key waits for one frame at most.
 */
#ifndef CRANOS_IDLE_WAIT_H
#define CRANOS_IDLE_WAIT_H

#include <stdint.h>
#include <time.h>

#define CRANOS_LONGEST_WAIT_MS 16

static inline uint64_t cranos_clock_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000u + (uint64_t)now.tv_nsec / 1000000u;
}

/* `quiet_ms` is the time since the last packet, input or change of the picture. */
static inline int cranos_idle_wait_ms(uint64_t quiet_ms) {
    if (quiet_ms < 250) return 1;
    return quiet_ms < 2000 ? 4 : CRANOS_LONGEST_WAIT_MS;
}

/* Tells every `period_ms` that this time is over. This adds no wake of an idle guest. */
static inline int cranos_is_due(uint64_t *last, uint64_t now_ms, unsigned period_ms) {
    if (now_ms - *last < period_ms) return 0;
    *last = now_ms;
    return 1;
}

#endif
