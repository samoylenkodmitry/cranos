// Linux side of the optional CranOS guest network interfaces:
// - cran0 (L3 TUN): scoped host-routed IPv4 web / VR LAN access
// - usb0  (L2 TAP): exclusive USB CDC-NCM Ethernet bridge for wired VR headsets
// There is no host socket in the guest. Linux owns IP/IPv6 routing, NDP, TCP, UDP and TLS.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/if.h>
#include <linux/if_tun.h>
#include <poll.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "idle_wait.h"

enum { MTU = 1500, ETH_MAX = 1518 };
#define CLOCK_OP    0xc4a00005u
#define SEND_OP     0xc4a00006u
#define RECV_OP     0xc4a00007u
#define USB_SEND_OP 0xc4a0000au
#define USB_RECV_OP 0xc4a0000bu

#ifndef CRANOS_NET_CALL
static uint64_t call(uint64_t op, void *data, size_t len) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(data), "c"(len) : "memory");
    return op;
}
#define CRANOS_NET_CALL call
#endif

// Under multi-vCPU SMP guests, concurrent kernel page migration or compaction
// can transiently clear PTE.PRESENT on the packet page during VMMCALL, causing
// packet_page() to return UINT64_MAX. Re-touching the page faults it back in
// across up to 4 bounded attempts; a genuinely revoked lease still returns
// UINT64_MAX and exits cleanly.
static uint64_t call_packet(uint64_t op, unsigned char *packet, size_t len) {
    for (int attempt = 0; attempt < 4; attempt++) {
        uint64_t r = CRANOS_NET_CALL(op, packet, len);
        if (r != UINT64_MAX)
            return r;
        volatile unsigned char *p = packet;
        unsigned char b = *p;
        *p = b;
        sched_yield();
    }
    return UINT64_MAX;
}

#ifndef CRANOS_NET_NO_MAIN
static void fail(const char *what) {
    perror(what);
    exit(1);
}

static int open_tun_tap(const char *name, short flags) {
    int fd = open("/dev/net/tun", O_RDWR | O_NONBLOCK | O_CLOEXEC);
    struct ifreq iface;
    memset(&iface, 0, sizeof(iface));
    strncpy(iface.ifr_name, name, IFNAMSIZ - 1);
    iface.ifr_flags = flags;
    if (fd < 0 || ioctl(fd, TUNSETIFF, &iface))
        fail(name);
    return fd;
}
#endif

static int pump_iface(int fd, unsigned char *packet, size_t max_len,
                      uint64_t send_op, uint64_t recv_op, int *busy) {
    for (int i = 0; i < 64; i++) {
        ssize_t n = read(fd, packet, max_len);
        if (n < 0 && (errno == EAGAIN || errno == EINTR || errno == EIO))
            break;
        if (n <= 0)
            return 3;
        if (call_packet(send_op, packet, (size_t)n) == UINT64_MAX)
            return 3;
        *busy = 1;
    }
    for (int i = 0; i < 64; i++) {
        uint64_t n = call_packet(recv_op, packet, max_len);
        if (n == 0)
            break;
        if (n == UINT64_MAX || n > max_len)
            return 4;
        ssize_t w = write(fd, packet, (size_t)n);
        if (w < 0 && errno == EIO)
            break; // Launch script is still bringing the link up; drop early inbound frame.
        if (w != (ssize_t)n)
            return 4;
        *busy = 1;
    }
    return 0;
}

#ifndef CRANOS_NET_NO_MAIN
int main(void) {
    uint64_t clock = CRANOS_NET_CALL(CLOCK_OP, NULL, 0);
    if (clock == UINT64_MAX)
        return 2;
    struct timespec now = {.tv_sec = (time_t)clock};
    // A current initramfs already set UTC. Avoid moving its clock back
    // to the start of the second. Older guests still need this fallback.
    time_t current = time(NULL);
    if ((current < now.tv_sec - 1 || current > now.tv_sec + 1) && clock_settime(CLOCK_REALTIME, &now))
        fail("clock");
    // A dedicated writable page keeps one packet inside a single translation.
    unsigned char *packet = mmap(NULL, 4096, PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (packet == MAP_FAILED)
        fail("packet");
    *(volatile unsigned char *)packet = 0;
    // Best-effort pin and disable THP collapse before dropping root privileges.
    (void)madvise(packet, 4096, MADV_NOHUGEPAGE);
    (void)mlock(packet, 4096);

    int usb_ok = CRANOS_NET_CALL(USB_RECV_OP, packet, ETH_MAX) != UINT64_MAX;
    int lan_ok = CRANOS_NET_CALL(RECV_OP, packet, MTU) != UINT64_MAX;
    if (!lan_ok && !usb_ok)
        return 2;

    if (access("/dev/net/tun", F_OK) != 0) {
        int mod = open("/mnt/tun.ko", O_RDONLY);
        if (mod < 0)
            fail("tun.ko");
        if (syscall(SYS_finit_module, mod, "", 0) && errno != EEXIST)
            fail("tun.ko");
        close(mod);
    }

    // Register all granted interfaces before publishing readiness so launch.sh never races
    // between usb0 and cran0 on a dual-interface VR guest.
    int usb_fd = usb_ok ? open_tun_tap("usb0", IFF_TAP | IFF_NO_PI) : -1;
    int lan_fd = lan_ok ? open_tun_tap("cran0", IFF_TUN | IFF_NO_PI) : -1;

    const char *ready_path = getenv("CRANOS_NET_READY");
    if (ready_path && ready_path[0]) {
        int rfd = open(ready_path, O_CREAT | O_WRONLY | O_TRUNC | O_CLOEXEC, 0644);
        if (rfd < 0)
            fail("ready");
        close(rfd);
    }

    if (setgroups(0, NULL) || setgid(65534) || setuid(65534))
        fail("drop credentials");

    struct pollfd pfds[2];
    nfds_t npfds = 0;
    if (lan_fd >= 0) {
        pfds[npfds].fd = lan_fd;
        pfds[npfds].events = POLLIN;
        npfds++;
    }
    if (usb_fd >= 0) {
        pfds[npfds].fd = usb_fd;
        pfds[npfds].events = POLLIN;
        npfds++;
    }

    uint64_t last_packet = cranos_clock_ms();
    for (;;) {
        int busy = 0;
        if (lan_fd >= 0) {
            int rc = pump_iface(lan_fd, packet, MTU, SEND_OP, RECV_OP, &busy);
            if (rc != 0)
                return rc;
        }
        if (usb_fd >= 0) {
            int rc = pump_iface(usb_fd, packet, ETH_MAX, USB_SEND_OP, USB_RECV_OP, &busy);
            if (rc != 0)
                return rc;
        }
        if (busy) {
            last_packet = cranos_clock_ms();
        } else {
            // A packet of the guest ends the wait.
            int ready = poll(pfds, npfds, cranos_idle_wait_ms(cranos_clock_ms() - last_packet));
            if (ready > 0) {
                int link_down = 0;
                for (nfds_t i = 0; i < npfds; i++) {
                    if (pfds[i].revents & (POLLERR | POLLHUP))
                        link_down = 1;
                }
                if (link_down)
                    usleep(2000);
            }
        }
    }
}
#endif
