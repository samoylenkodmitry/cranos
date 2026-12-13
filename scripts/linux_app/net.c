// Linux side of the optional CranOS point-to-point network. There is no
// host socket in the guest. Linux owns IP routing, TCP and TLS clients.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/if.h>
#include <linux/if_tun.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

enum { MTU = 1500 };
#define CLOCK_OP 0xc4a00005u
#define SEND_OP  0xc4a00006u
#define RECV_OP  0xc4a00007u

static uint64_t call(uint64_t op, void *data, size_t len) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(data), "c"(len) : "memory");
    return op;
}

static void fail(const char *what) {
    perror(what);
    exit(1);
}

int main(void) {
    uint64_t clock = call(CLOCK_OP, NULL, 0);
    if (clock == UINT64_MAX)
        return 2;
    struct timespec now = {.tv_sec = clock};
    // A current initramfs already set UTC. Avoid moving its clock back
    // to the start of the second. Older guests still need this fallback.
    time_t current = time(NULL);
    if ((current < now.tv_sec - 1 || current > now.tv_sec + 1) && clock_settime(CLOCK_REALTIME, &now))
        fail("clock");
    int mod = open("/mnt/tun.ko", O_RDONLY);
    if (mod < 0 || (syscall(SYS_finit_module, mod, "", 0) && errno != EEXIST))
        fail("tun.ko");
    close(mod);
    int fd = open("/dev/net/tun", O_RDWR | O_NONBLOCK | O_CLOEXEC);
    struct ifreq iface = {.ifr_name = "cran0", .ifr_flags = IFF_TUN | IFF_NO_PI};
    if (fd < 0 || ioctl(fd, TUNSETIFF, &iface))
        fail("TUNSETIFF");
    if (setgroups(0, NULL) || setgid(65534) || setuid(65534))
        fail("drop credentials");
    // A dedicated writable page keeps one packet inside a single translation.
    unsigned char *packet = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (packet == MAP_FAILED)
        fail("packet");
    *(volatile unsigned char *)packet = 0;
    for (;;) {
        int busy = 0;
        for (int i = 0; i < 32; i++) {
            ssize_t n = read(fd, packet, MTU);
            if (n < 0 && (errno == EAGAIN || errno == EINTR))
                break;
            if (n < 0 && errno == EIO)
                break; // The launch script is still bringing up the link.
            if (n <= 0 || call(SEND_OP, packet, n) == UINT64_MAX)
                return 3;
            busy = 1;
        }
        for (int i = 0; i < 32; i++) {
            uint64_t n = call(RECV_OP, packet, MTU);
            if (n == 0)
                break;
            if (n > MTU)
                return 4;
            ssize_t w = write(fd, packet, n);
            if (w < 0 && errno == EIO)
                break; // The launch script is still bringing up cran0; drop early inbound packet.
            if (w != (ssize_t)n)
                return 4;
            busy = 1;
        }
        if (!busy)
            usleep(2000);
    }
}
