#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int fake_calls = 0;
static int fail_before_ok = 0;
static int permanent_fail = 0;
static unsigned char last_sent[64];
static size_t last_sent_len = 0;
static const unsigned char fake_rx[] = {0x45, 0x00, 0x00, 0x1c, 0xab, 0xcd};

static uint64_t fake_hypercall(uint64_t op, void *data, size_t len) {
    fake_calls++;
    if (permanent_fail)
        return UINT64_MAX;
    if (fail_before_ok > 0) {
        fail_before_ok--;
        return UINT64_MAX;
    }
    if (op == 0xc4a00006u) {
        last_sent_len = len < sizeof(last_sent) ? len : sizeof(last_sent);
        memcpy(last_sent, data, last_sent_len);
        return len;
    }
    if (op == 0xc4a00007u) {
        if (fake_calls == 2) {
            memcpy(data, fake_rx, sizeof(fake_rx));
            return sizeof(fake_rx);
        }
        return 0;
    }
    return UINT64_MAX;
}

#define CRANOS_NET_CALL fake_hypercall
#define CRANOS_NET_NO_MAIN 1
#include "../linux_app/net.c"

static void set_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    assert(flags >= 0);
    assert(fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0);
}

int main(void) {
    // An active guest gets its packets within a millisecond. A quiet one waits for one frame at most.
    assert(cranos_idle_wait_ms(0) == 1 && cranos_idle_wait_ms(249) == 1);
    for (uint64_t quiet = 250; quiet < 100000; quiet++) {
        int wait = cranos_idle_wait_ms(quiet);
        assert(wait >= cranos_idle_wait_ms(quiet - 1) && wait <= 16);
    }
    assert(cranos_idle_wait_ms(UINT64_MAX) == CRANOS_LONGEST_WAIT_MS);

    unsigned char *page = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(page != MAP_FAILED);

    int sv[2];
    assert(socketpair(AF_UNIX, SOCK_DGRAM, 0, sv) == 0);
    set_nonblock(sv[0]);
    set_nonblock(sv[1]);

    // 1. One transient UINT64_MAX on SEND recovers and preserves packet payload.
    const unsigned char tx[] = {0x45, 0x00, 0x00, 0x20, 0xde, 0xad};
    assert(write(sv[1], tx, sizeof(tx)) == (ssize_t)sizeof(tx));
    fake_calls = 0;
    fail_before_ok = 1;
    permanent_fail = 0;
    last_sent_len = 0;
    int busy = 0;
    assert(pump_iface(sv[0], page, MTU, SEND_OP, RECV_OP, &busy) == 0);
    assert(busy == 1);
    assert(fake_calls == 3); // 1 fail + 1 ok on send, 1 empty recv
    assert(last_sent_len == sizeof(tx));
    assert(memcmp(last_sent, tx, sizeof(tx)) == 0);

    // 2. One transient UINT64_MAX on RECV recovers and delivers frame to peer fd.
    fake_calls = 0;
    fail_before_ok = 1;
    permanent_fail = 0;
    busy = 0;
    assert(pump_iface(sv[0], page, MTU, SEND_OP, RECV_OP, &busy) == 0);
    assert(busy == 1);
    assert(fake_calls == 3); // 1 fail + 1 rx + 1 empty rx
    unsigned char got[32];
    assert(read(sv[1], got, sizeof(got)) == (ssize_t)sizeof(fake_rx));
    assert(memcmp(got, fake_rx, sizeof(fake_rx)) == 0);

    // 3. Permanent UINT64_MAX on SEND hits the 4-attempt bound and returns 3.
    assert(write(sv[1], tx, sizeof(tx)) == (ssize_t)sizeof(tx));
    fake_calls = 0;
    permanent_fail = 1;
    busy = 0;
    assert(pump_iface(sv[0], page, MTU, SEND_OP, RECV_OP, &busy) == 3);
    assert(fake_calls == 4);

    // 4. Permanent UINT64_MAX on RECV hits the 4-attempt bound and returns 4.
    fake_calls = 0;
    permanent_fail = 1;
    busy = 0;
    assert(pump_iface(sv[0], page, MTU, SEND_OP, RECV_OP, &busy) == 4);
    assert(fake_calls == 4);

    close(sv[0]);
    close(sv[1]);
    munmap(page, 4096);
    puts("NET_RETRY_TEST_OK");
    return 0;
}
