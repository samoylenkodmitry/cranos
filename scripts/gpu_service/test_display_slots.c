#include <assert.h>
#include "display_link.h"

static void test_feedback(void) {
    int p[2];
    assert(!socketpair(AF_UNIX, SOCK_SEQPACKET, 0, p));
    struct display_link link = {.fd = p[0], .active = 7, .retired = 3};
    struct display_ack ack = {.serial = 8, .retired = 7};
    assert(display_wait(&link, 11, 0) < 0);
    assert(send(p[1], &ack, sizeof(ack), 0) == sizeof(ack));
    assert(display_wait(&link, 11, 0) < 0);
    ack.serial = 11;
    ack.retired = 3;
    assert(send(p[1], &ack, sizeof(ack), 0) == sizeof(ack));
    assert(display_wait(&link, 11, 0) < 0);
    ack.retired = 7;
    assert(send(p[1], &ack, 8, 0) == 8);
    assert(display_wait(&link, 11, 0) < 0);
    assert(link.active == 7 && link.retired == 3);
    assert(send(p[1], &ack, sizeof(ack), 0) == sizeof(ack));
    assert(!display_wait(&link, 11, 0));
    assert(link.active == 11 && link.retired == 7);
    close(p[1]);
    assert(display_finish(&link) < 0);
    assert(link.active == 11 && link.retired == 7);
}

int main(void) {
    test_feedback();
    struct display_slots a = {.generation = 7}, b = {.generation = 8};
    struct display_request r = {.frame = {1, 485, 319, 2048}, .generation = 7};
    assert(reserve_target(&a, &r) < 0); // zero serial
    r.serial = 1;
    assert(reserve_target(&b, &r) < 0);
    assert(reserve_target(&a, &r) == 0);
    assert(reserve_target(&a, &r) < 0); // replay
    r.serial = 2;
    r.released = 99;
    assert(reserve_target(&a, &r) < 0); // unknown release with a vacant slot
    r.released = 0;
    assert(reserve_target(&a, &r) == 1);
    r.serial = 3;
    assert(reserve_target(&a, &r) < 0); // occupied
    r.released = 2;
    r.frame.pitch = 0;
    assert(reserve_target(&a, &r) < 0);
    r.frame.pitch = 2048;
    r.reserved = 1;
    assert(reserve_target(&a, &r) < 0);
    r.reserved = 0;
    assert(reserve_target(&a, &r) == 1); // latest reader finished first
    ++r.serial;
    assert(reserve_target(&a, &r) < 0); // double release
    r.generation = 8;
    r.released = 0;
    r.serial = 1;
    assert(reserve_target(&b, &r) == 0);
    r.released = 1;
    r.serial = UINT64_MAX;
    assert(reserve_target(&a, &r) < 0); // same token, wrong owner
    assert(reserve_target(&b, &r) == 0);
    r.serial = 1;
    assert(reserve_target(&b, &r) < 0);
    assert(a.held[0] == 1 && a.held[1] == 3);
    r.generation = 7;
    r.serial = 4;
    assert(reserve_target(&a, &r) == 0);
}
