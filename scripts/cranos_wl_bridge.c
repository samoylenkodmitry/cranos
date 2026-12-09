/*
 * Zero-dependency headless single-app Wayland bridge for CranOS AMD SVM Linux micro-VMs.
 *
 * Implements the Wayland wire protocol (wl_display, wl_registry, wl_compositor, wl_shm,
 * wl_shm_pool, wl_buffer, wl_surface, xdg_wm_base, xdg_surface, xdg_toplevel, wl_seat)
 * over UNIX stream socket `/run/wayland-0` (SCM_RIGHTS fd transfer + mmap). Each committed
 * surface buffer is forwarded directly from Ring 3 to CranOS via `vmmcall`:
 *   - HC_WINDOW_PRESENT_GVA (0xC4A0_0004): rbx=gva, rcx=(w<<32)|h, rdx=stride -> rax=0
 *   - HC_WINDOW_POLL_EVENT  (0xC4A0_0002): -> rax=packed event (0 when idle)
 *   - HC_SHUTDOWN           (0xC4A0_0003): terminate disposable micro-VM immediately
 *
 * Build (no libc.a or libwayland required):
 *   gcc -O2 -static -nostdlib -ffreestanding -fno-builtin -fno-stack-protector -no-pie scripts/cranos_wl_bridge.c -o cranos-wl-bridge
 *
 * When invoked with no child command (e.g. PID 1 self-test), forks a minimal Wayland wire
 * client that discovers wl_compositor and wl_shm via wl_registry, passes a memfd ARGB8888
 * 64x48 buffer over SCM_RIGHTS, calls wl_surface.attach + wl_surface.commit, prints
 * `CRANOS_WL_PRESENT_OK\n`, and exits via HC_SHUTDOWN (or SYS_exit when `--host-test`).
 */

#include <stdint.h>
#include <stddef.h>

#define SYS_read         0
#define SYS_write        1
#define SYS_close        3
#define SYS_mmap         9
#define SYS_munmap       11
#define SYS_socket       41
#define SYS_connect      42
#define SYS_accept       43
#define SYS_sendmsg      46
#define SYS_recvmsg      47
#define SYS_bind         49
#define SYS_listen       50
#define SYS_fork         57
#define SYS_execve       59
#define SYS_exit         60
#define SYS_wait4        61
#define SYS_ftruncate    77
#define SYS_unlink       87
#define SYS_memfd_create 319

#define AF_UNIX      1
#define SOCK_STREAM  1
#define SOL_SOCKET   1
#define SCM_RIGHTS   1
#define PROT_READ    1
#define PROT_WRITE   2
#define MAP_SHARED   1

#define HC_WINDOW_POLL_EVENT  0xC4A00002ULL
#define HC_SHUTDOWN           0xC4A00003ULL
#define HC_WINDOW_PRESENT_GVA 0xC4A00004ULL

/* Wayland core object & opcode numbers. */
#define WL_DISPLAY_ID            1U
#define WL_DISPLAY_SYNC          0U
#define WL_DISPLAY_GET_REGISTRY  1U
#define WL_DISPLAY_DELETE_ID     1U
#define WL_CALLBACK_DONE         0U
#define WL_REGISTRY_BIND         0U
#define WL_REGISTRY_GLOBAL       0U
#define WL_COMPOSITOR_CREATE_SURFACE 0U
#define WL_SHM_CREATE_POOL       0U
#define WL_SHM_POOL_CREATE_BUFFER 0U
#define WL_SURFACE_ATTACH        1U
#define WL_SURFACE_COMMIT        6U
#define XDG_WM_BASE_GET_SURFACE  2U
#define XDG_WM_BASE_PONG         3U
#define XDG_SURFACE_GET_TOPLEVEL 1U
#define XDG_SURFACE_CONFIGURE    0U
#define XDG_TOPLEVEL_CONFIGURE   0U
#define XDG_TOPLEVEL_CLOSE       1U
#define WL_SEAT_GET_POINTER      0U
#define WL_SEAT_GET_KEYBOARD     1U
#define WL_SEAT_CAPABILITIES     0U
#define WL_POINTER_MOTION        2U
#define WL_POINTER_BUTTON        3U
#define WL_KEYBOARD_KEY          3U

struct sockaddr_un {
    uint16_t sun_family;
    char sun_path[108];
};

struct iovec {
    void *iov_base;
    size_t iov_len;
};

struct msghdr {
    void *msg_name;
    uint32_t msg_namelen;
    uint32_t _pad0;
    struct iovec *msg_iov;
    size_t msg_iovlen;
    void *msg_control;
    size_t msg_controllen;
    int32_t msg_flags;
    int32_t _pad1;
};

struct cmsghdr_fd {
    size_t cmsg_len;
    int32_t cmsg_level;
    int32_t cmsg_type;
    int32_t fd;
    int32_t _pad;
};

static inline int64_t sc1(int64_t n, int64_t a1) {
    int64_t r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1) : "rcx", "r11", "memory");
    return r;
}
static inline int64_t sc2(int64_t n, int64_t a1, int64_t a2) {
    int64_t r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2) : "rcx", "r11", "memory");
    return r;
}
static inline int64_t sc3(int64_t n, int64_t a1, int64_t a2, int64_t a3) {
    int64_t r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2), "d"(a3) : "rcx", "r11", "memory");
    return r;
}
static inline int64_t sc4(int64_t n, int64_t a1, int64_t a2, int64_t a3, int64_t a4) {
    int64_t r;
    register int64_t r10 __asm__("r10") = a4;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10) : "rcx", "r11", "memory");
    return r;
}
static inline int64_t sc6(int64_t n, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a5, int64_t a6) {
    int64_t r;
    register int64_t r10 __asm__("r10") = a4;
    register int64_t r8 __asm__("r8") = a5;
    register int64_t r9 __asm__("r9") = a6;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9) : "rcx", "r11", "memory");
    return r;
}

static inline uint64_t vmmcall4(uint64_t nr, uint64_t rbx, uint64_t rcx, uint64_t rdx) {
    uint64_t rax = nr;
    __asm__ volatile("vmmcall" : "+a"(rax) : "b"(rbx), "c"(rcx), "d"(rdx) : "memory");
    return rax;
}

static size_t slen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

static int streq(const char *a, const char *b) {
    while (*a && *a == *b) { a++; b++; }
    return *a == *b;
}

static void cpy(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) d[i] = s[i];
}

static void zero(void *dst, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) d[i] = 0;
}

static void log_str(const char *s) {
    (void)sc3(SYS_write, 1, (int64_t)s, (int64_t)slen(s));
}

static int wl_send(int fd, const uint32_t *words, size_t nwords, int pass_fd) {
    struct iovec iov = { (void *)words, nwords * 4 };
    struct cmsghdr_fd cmsg;
    struct msghdr msg;
    zero(&msg, sizeof(msg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    if (pass_fd >= 0) {
        zero(&cmsg, sizeof(cmsg));
        cmsg.cmsg_len = 20; /* offsetof(cmsghdr, data) + sizeof(int) on x86-64 */
        cmsg.cmsg_level = SOL_SOCKET;
        cmsg.cmsg_type = SCM_RIGHTS;
        cmsg.fd = pass_fd;
        msg.msg_control = &cmsg;
        msg.msg_controllen = sizeof(cmsg);
    }
    return sc3(SYS_sendmsg, fd, (int64_t)&msg, 0) == (int64_t)(nwords * 4) ? 0 : -1;
}

static int wl_recv_msg(int fd, uint32_t *buf, size_t max_words, int *out_fd) {
    uint32_t hdr[2];
    struct iovec iov = { hdr, 8 };
    struct cmsghdr_fd cmsg;
    struct msghdr msg;
    zero(&msg, sizeof(msg));
    zero(&cmsg, sizeof(cmsg));
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = &cmsg;
    msg.msg_controllen = sizeof(cmsg);
    *out_fd = -1;
    int64_t got = sc3(SYS_recvmsg, fd, (int64_t)&msg, 0);
    if (got != 8) return -1;
    if (msg.msg_controllen >= 20 && cmsg.cmsg_level == SOL_SOCKET && cmsg.cmsg_type == SCM_RIGHTS) {
        *out_fd = cmsg.fd;
    }
    uint32_t bytes = hdr[1] >> 16;
    if (bytes < 8 || (bytes & 3U) != 0 || (bytes / 4U) > max_words) return -1;
    buf[0] = hdr[0];
    buf[1] = hdr[1];
    size_t rem = bytes - 8;
    uint8_t *dst = (uint8_t *)&buf[2];
    while (rem > 0) {
        int64_t r = sc3(SYS_read, fd, (int64_t)dst, (int64_t)rem);
        if (r <= 0) return -1;
        dst += r;
        rem -= (size_t)r;
    }
    return (int)(bytes / 4U);
}

static void wl_send_global(int fd, uint32_t reg_id, uint32_t name, const char *iface, uint32_t ver) {
    uint32_t msg[16];
    uint32_t ilen = (uint32_t)slen(iface) + 1U;
    uint32_t iw = (ilen + 3U) / 4U;
    uint32_t nw = 4U + iw + 1U;
    zero(msg, nw * 4U);
    msg[0] = reg_id;
    msg[1] = (nw * 4U << 16) | WL_REGISTRY_GLOBAL;
    msg[2] = name;
    msg[3] = ilen;
    cpy(&msg[4], iface, ilen);
    msg[4U + iw] = ver;
    (void)wl_send(fd, msg, nw, -1);
}

struct shm_pool {
    uint32_t id;
    uint8_t *map;
    uint32_t size;
};

struct shm_buf {
    uint32_t id;
    uint32_t pool_id;
    uint32_t offset;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
};

static int run_selftest_client(const char *sock_path) {
    const uint32_t W = 64, H = 48, STRIDE = W * 4, SIZE = STRIDE * H;
    int fd = (int)sc3(SYS_socket, AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return 1;
    struct sockaddr_un addr;
    zero(&addr, sizeof(addr));
    addr.sun_family = AF_UNIX;
    cpy(addr.sun_path, sock_path, slen(sock_path));
    if (sc3(SYS_connect, fd, (int64_t)&addr, sizeof(addr)) < 0) return 2;

    uint32_t req[12];
    req[0] = WL_DISPLAY_ID; req[1] = (12U << 16) | WL_DISPLAY_GET_REGISTRY; req[2] = 2;
    wl_send(fd, req, 3, -1);
    /* Drain 4 global advertisements (wl_compositor, wl_shm, xdg_wm_base, wl_seat). */
    uint32_t rx[32];
    int rfd = -1;
    for (int i = 0; i < 4; i++) {
        if (wl_recv_msg(fd, rx, 32, &rfd) < 0) return 3;
    }
    /* Bind wl_compositor (name 1 -> id 3) and wl_shm (name 2 -> id 4). */
    req[0] = 2; req[1] = (16U << 16) | WL_REGISTRY_BIND; req[2] = 1; req[3] = 3;
    wl_send(fd, req, 4, -1);
    req[0] = 2; req[1] = (16U << 16) | WL_REGISTRY_BIND; req[2] = 2; req[3] = 4;
    wl_send(fd, req, 4, -1);
    /* Create surface id 5. */
    req[0] = 3; req[1] = (12U << 16) | WL_COMPOSITOR_CREATE_SURFACE; req[2] = 5;
    wl_send(fd, req, 3, -1);

    int mfd = (int)sc2(SYS_memfd_create, (int64_t)"wl-buf", 0);
    if (mfd < 0 || sc2(SYS_ftruncate, mfd, SIZE) < 0) return 4;
    uint8_t *px = (uint8_t *)sc6(SYS_mmap, 0, SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
    if ((int64_t)px < 0) return 5;
    for (uint32_t y = 0; y < H; y++) {
        for (uint32_t x = 0; x < W; x++) {
            uint8_t *p = px + y * STRIDE + x * 4;
            p[0] = (uint8_t)(0x20 + x);
            p[1] = (uint8_t)(0x80 + y);
            p[2] = 0xE0;
            p[3] = 0xFF;
        }
    }
    /* wl_shm.create_pool(id=6, fd=mfd, size=SIZE). */
    req[0] = 4; req[1] = (16U << 16) | WL_SHM_CREATE_POOL; req[2] = 6; req[3] = SIZE;
    wl_send(fd, req, 4, mfd);
    /* wl_shm_pool.create_buffer(id=7, off=0, w=64, h=48, stride=256, fmt=0 ARGB8888). */
    req[0] = 6; req[1] = (32U << 16) | WL_SHM_POOL_CREATE_BUFFER;
    req[2] = 7; req[3] = 0; req[4] = W; req[5] = H; req[6] = STRIDE; req[7] = 0;
    wl_send(fd, req, 8, -1);
    /* wl_surface.attach(buffer=7, x=0, y=0) + wl_surface.commit(). */
    req[0] = 5; req[1] = (20U << 16) | WL_SURFACE_ATTACH; req[2] = 7; req[3] = 0; req[4] = 0;
    wl_send(fd, req, 5, -1);
    req[0] = 5; req[1] = (8U << 16) | WL_SURFACE_COMMIT;
    wl_send(fd, req, 2, -1);
    /* Wait for wl_display.sync callback (id=8) proving compositor presented the frame. */
    req[0] = WL_DISPLAY_ID; req[1] = (12U << 16) | WL_DISPLAY_SYNC; req[2] = 8;
    wl_send(fd, req, 3, -1);
    (void)wl_recv_msg(fd, rx, 32, &rfd);
    sc2(SYS_munmap, (int64_t)px, SIZE);
    sc1(SYS_close, mfd);
    sc1(SYS_close, fd);
    return 0;
}

static void forward_host_event(int cfd, uint32_t ptr_id, uint32_t kbd_id, uint32_t top_id, uint64_t ev, uint32_t serial) {
    uint32_t kind = (uint32_t)(ev >> 48);
    uint32_t a = (uint32_t)((ev >> 24) & 0xFFFFFFULL);
    uint32_t b = (uint32_t)(ev & 0xFFFFFFULL);
    uint32_t msg[8];
    if (kind == 1 && ptr_id) {
        msg[0] = ptr_id; msg[1] = (20U << 16) | WL_POINTER_MOTION;
        msg[2] = serial; msg[3] = a << 8; msg[4] = b << 8;
        (void)wl_send(cfd, msg, 5, -1);
    } else if (kind == 2 && ptr_id) {
        msg[0] = ptr_id; msg[1] = (24U << 16) | WL_POINTER_BUTTON;
        msg[2] = serial; msg[3] = serial; msg[4] = a; msg[5] = b;
        (void)wl_send(cfd, msg, 6, -1);
    } else if (kind == 3 && kbd_id) {
        msg[0] = kbd_id; msg[1] = (24U << 16) | WL_KEYBOARD_KEY;
        msg[2] = serial; msg[3] = serial; msg[4] = a; msg[5] = b;
        (void)wl_send(cfd, msg, 6, -1);
    } else if (kind == 4 && top_id) {
        msg[0] = top_id; msg[1] = (8U << 16) | XDG_TOPLEVEL_CLOSE;
        (void)wl_send(cfd, msg, 2, -1);
    }
}

void c_main(int argc, char **argv, char **envp) {
    int host_test = 0;
    int child_arg = 0;
    const char *sock_path = "/run/wayland-0";
    for (int i = 1; i < argc; i++) {
        if (streq(argv[i], "--host-test")) {
            host_test = 1;
            sock_path = "/tmp/cranos-wayland-test.sock";
        } else if (streq(argv[i], "--") && i + 1 < argc) {
            child_arg = i + 1;
            break;
        }
    }

    sc1(SYS_unlink, (int64_t)sock_path);
    int srv = (int)sc3(SYS_socket, AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    zero(&addr, sizeof(addr));
    addr.sun_family = AF_UNIX;
    cpy(addr.sun_path, sock_path, slen(sock_path));
    if (srv < 0 || sc3(SYS_bind, srv, (int64_t)&addr, sizeof(addr)) < 0 || sc2(SYS_listen, srv, 4) < 0) {
        log_str("CRANOS_WL_ERR_BIND\n");
        if (!host_test) (void)vmmcall4(HC_SHUTDOWN, 10, 0, 0);
        sc1(SYS_exit, 1);
    }

    int64_t pid = sc1(SYS_fork, 0);
    if (pid < 0) {
        log_str("CRANOS_WL_ERR_FORK\n");
        if (!host_test) (void)vmmcall4(HC_SHUTDOWN, 11, 0, 0);
        sc1(SYS_exit, 1);
    }
    if (pid == 0) {
        sc1(SYS_close, srv);
        if (child_arg > 0) {
            sc3(SYS_execve, (int64_t)argv[child_arg], (int64_t)&argv[child_arg], (int64_t)envp);
            log_str("CRANOS_WL_ERR_EXEC\n");
            if (!host_test) (void)vmmcall4(HC_SHUTDOWN, 12, 0, 0);
            sc1(SYS_exit, 127);
        }
        int rc = run_selftest_client(sock_path);
        if (rc != 0) {
            char msg[] = "CRANOS_WL_CLIENT_ERR_0\n";
            msg[21] = (char)('0' + (rc & 7));
            log_str(msg);
            if (!host_test) (void)vmmcall4(HC_SHUTDOWN, (uint64_t)rc, 0, 0);
        }
        sc1(SYS_exit, rc);
    }

    int cfd = (int)sc3(SYS_accept, srv, 0, 0);
    uint32_t reg_id = 0, comp_id = 0, shm_id = 0, wm_id = 0, seat_id = 0;
    uint32_t surf_id = 0, xsurf_id = 0, top_id = 0, ptr_id = 0, kbd_id = 0;
    uint32_t attached_buf = 0, presents = 0, serial = 1;
    struct shm_pool pools[8];
    struct shm_buf bufs[16];
    zero(pools, sizeof(pools));
    zero(bufs, sizeof(bufs));
    uint32_t rx[64];
    int rfd = -1;

    while (cfd >= 0) {
        if (!host_test) {
            uint64_t ev = vmmcall4(HC_WINDOW_POLL_EVENT, 0, 0, 0);
            if (ev != 0) forward_host_event(cfd, ptr_id, kbd_id, top_id, ev, serial++);
        }
        int nw = wl_recv_msg(cfd, rx, 64, &rfd);
        if (nw < 2) break;
        uint32_t oid = rx[0];
        uint32_t op = rx[1] & 0xFFFFU;
        if (oid == WL_DISPLAY_ID && op == WL_DISPLAY_GET_REGISTRY && nw >= 3) {
            reg_id = rx[2];
            wl_send_global(cfd, reg_id, 1, "wl_compositor", 4);
            wl_send_global(cfd, reg_id, 2, "wl_shm", 1);
            wl_send_global(cfd, reg_id, 3, "xdg_wm_base", 2);
            wl_send_global(cfd, reg_id, 4, "wl_seat", 5);
        } else if (oid == WL_DISPLAY_ID && op == WL_DISPLAY_SYNC && nw >= 3) {
            uint32_t done[3] = { rx[2], (12U << 16) | WL_CALLBACK_DONE, serial++ };
            uint32_t del[3] = { WL_DISPLAY_ID, (12U << 16) | WL_DISPLAY_DELETE_ID, rx[2] };
            (void)wl_send(cfd, done, 3, -1);
            (void)wl_send(cfd, del, 3, -1);
        } else if (oid == reg_id && op == WL_REGISTRY_BIND && nw >= 4) {
            uint32_t name = rx[2];
            uint32_t new_id = rx[nw - 1];
            if (name == 1) comp_id = new_id;
            else if (name == 2) shm_id = new_id;
            else if (name == 3) wm_id = new_id;
            else if (name == 4) {
                seat_id = new_id;
                uint32_t cap[3] = { seat_id, (12U << 16) | WL_SEAT_CAPABILITIES, 3U };
                (void)wl_send(cfd, cap, 3, -1);
            }
        } else if (oid == comp_id && op == WL_COMPOSITOR_CREATE_SURFACE && nw >= 3) {
            surf_id = rx[2];
        } else if (oid == wm_id && op == XDG_WM_BASE_GET_SURFACE && nw >= 3) {
            xsurf_id = rx[2];
        } else if (oid == xsurf_id && op == XDG_SURFACE_GET_TOPLEVEL && nw >= 3) {
            top_id = rx[2];
            uint32_t tc[5] = { top_id, (20U << 16) | XDG_TOPLEVEL_CONFIGURE, 0, 0, 0 };
            uint32_t sc[3] = { xsurf_id, (12U << 16) | XDG_SURFACE_CONFIGURE, serial++ };
            (void)wl_send(cfd, tc, 5, -1);
            (void)wl_send(cfd, sc, 3, -1);
        } else if (oid == seat_id && op == WL_SEAT_GET_POINTER && nw >= 3) {
            ptr_id = rx[2];
        } else if (oid == seat_id && op == WL_SEAT_GET_KEYBOARD && nw >= 3) {
            kbd_id = rx[2];
        } else if (oid == shm_id && op == WL_SHM_CREATE_POOL && nw >= 4 && rfd >= 0) {
            uint32_t sz = rx[3];
            uint8_t *m = (uint8_t *)sc6(SYS_mmap, 0, sz, PROT_READ, MAP_SHARED, rfd, 0);
            sc1(SYS_close, rfd);
            rfd = -1;
            if ((int64_t)m >= 0) {
                for (int i = 0; i < 8; i++) {
                    if (pools[i].id == 0) {
                        pools[i].id = rx[2];
                        pools[i].map = m;
                        pools[i].size = sz;
                        break;
                    }
                }
            }
        } else if (op == WL_SHM_POOL_CREATE_BUFFER && nw >= 8) {
            for (int i = 0; i < 16; i++) {
                if (bufs[i].id == 0) {
                    bufs[i].id = rx[2];
                    bufs[i].pool_id = oid;
                    bufs[i].offset = rx[3];
                    bufs[i].width = rx[4];
                    bufs[i].height = rx[5];
                    bufs[i].stride = rx[6];
                    break;
                }
            }
        } else if (oid == surf_id && op == WL_SURFACE_ATTACH && nw >= 3) {
            attached_buf = rx[2];
        } else if (oid == surf_id && op == WL_SURFACE_COMMIT && attached_buf != 0) {
            for (int i = 0; i < 16; i++) {
                if (bufs[i].id != attached_buf) continue;
                for (int j = 0; j < 8; j++) {
                    if (pools[j].id != bufs[i].pool_id) continue;
                    uint64_t end = (uint64_t)bufs[i].offset + (uint64_t)bufs[i].stride * bufs[i].height;
                    if (end <= pools[j].size) {
                        const uint8_t *ptr = pools[j].map + bufs[i].offset;
                        if (host_test) {
                            if (ptr[0] == 0x20 && ptr[1] == 0x80 && ptr[2] == 0xE0 && ptr[3] == 0xFF) {
                                presents++;
                            }
                        } else {
                            /* Fault-in each page so guest CR3 holds valid leaf PTEs for translate_gva. */
                            uint64_t fbytes = (uint64_t)bufs[i].stride * bufs[i].height;
                            volatile uint8_t touch = 0;
                            for (uint64_t o = 0; o < fbytes; o += 4096) {
                                touch ^= ptr[o];
                            }
                            if (fbytes > 0) touch ^= ptr[fbytes - 1];
                            (void)touch;
                            uint64_t dims = ((uint64_t)bufs[i].width << 32) | bufs[i].height;
                            if (vmmcall4(HC_WINDOW_PRESENT_GVA, (uint64_t)ptr, dims, bufs[i].stride) == 0) {
                                presents++;
                            }
                        }
                    }
                }
            }
        }
        if (rfd >= 0) { sc1(SYS_close, rfd); rfd = -1; }
    }

    if (cfd >= 0) sc1(SYS_close, cfd);
    sc1(SYS_close, srv);
    sc1(SYS_unlink, (int64_t)sock_path);
    int status = 0;
    if (pid > 0) (void)sc4(SYS_wait4, pid, (int64_t)&status, 0, 0);
    for (int i = 0; i < 8; i++) {
        if (pools[i].map) sc2(SYS_munmap, (int64_t)pools[i].map, pools[i].size);
    }
    if (presents > 0) {
        log_str("CRANOS_WL_PRESENT_OK\n");
    } else {
        log_str("CRANOS_WL_NO_FRAME\n");
    }
    if (!host_test) {
        (void)vmmcall4(HC_SHUTDOWN, presents, 0, 0);
    }
    sc1(SYS_exit, presents > 0 ? 0 : 1);
}

__attribute__((naked)) void _start(void) {
    __asm__ volatile(
        "mov (%rsp), %rdi\n"
        "lea 8(%rsp), %rsi\n"
        "lea 16(%rsp,%rdi,8), %rdx\n"
        "and $-16, %rsp\n"
        "call c_main\n"
    );
}
