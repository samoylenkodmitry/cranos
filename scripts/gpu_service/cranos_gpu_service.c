/* On-demand Linux GPU-service micro-VM daemon for CranOS (Option A).
 *
 * Architecture:
 * - Supervisor owns the framed control channel (`--device /dev/hvc0` or `--fd N` / stdio)
 *   and tracks up to CRANOS_GPU_MAX_CLIENTS mutually isolated app guests keyed by monotonic,
 *   non-reusable `client_generation` grants.
 * - Each `CLIENT_OPEN` forks an isolated per-client worker process with its own user
 *   (`worker_user.h`) running headless Venus `virglrenderer`
 *   (`VIRGL_RENDERER_VENUS | VIRGL_RENDERER_NO_VIRGL |
 *   VIRGL_RENDERER_USE_EXTERNAL_BLOB | VIRGL_RENDERER_RENDER_SERVER`) backed by the RTX 2070.
 * - All supervisor<->worker I/O (both request write and response read, plus capability probe
 *   child wait) is non-blocking and bounded by a single CLOCK_MONOTONIC deadline; worker death
 *   uses bounded WNOHANG reaping + slot quarantine (zero blocking waitpid).
 * - Host-visible Venus blobs (`OP_MAP_BLOB`) are exported by the worker (`FD_TYPE_SHM` or
 *   `FD_TYPE_DMABUF`) and passed via `SCM_RIGHTS` (`MSG_CMSG_CLOEXEC`) to the supervisor, which
 *   mmaps and pins the backing independently of worker lifetime, collects pagemap PFNs from its
 *   own mapping, and releases the fd/mapping ONLY after BOTH CranOS confirms NPT revocation via
 *   `OP_CONFIRM_REVOCATION(pin_id)` AND any dead/dying worker for that client is confirmed reaped.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

// libvirglrenderer 1.0 exports per-context polling behind this guard.
#ifndef VIRGL_RENDERER_UNSTABLE_APIS
#define VIRGL_RENDERER_UNSTABLE_APIS
#endif
#include <virgl/virglrenderer.h>

#include "cranos_pfnmap_uapi.h"
#include "nvenc_protocol.h"
#include "protocol.h"
#include "display_inventory.h"
#include "host_slots.h"
#include "display_modeset.h"
#include "display_sysfs.h"
#include "venus_display.h"
#include "display_link.h"
#include "worker_user.h"
#include "shader_store.h"
#include "shader_files.h"
#include "gpu_telemetry.h"

static struct gpu_telemetry_state g_telemetry;

_Static_assert(sizeof(struct cranos_pfnmap_run) == sizeof(struct cranos_gpu_pfn_run),
               "pfnmap run ABI size mismatch");
_Static_assert(CRANOS_PFNMAP_MAX_RUNS == 32768u, "pfnmap max runs mismatch");

#define MAX_FENCE_QUEUE          256u
#define MAX_PFN_RUNS             32768u
#define MAX_PINNED_BLOBS         4096u
_Static_assert(sizeof(struct cranos_gpu_map_blob_resp)
               + MAX_PFN_RUNS * sizeof(struct cranos_gpu_pfn_run) <= CRANOS_GPU_MAX_PAYLOAD,
               "map_blob PFN runs exceed max GPU payload");
#define WORKER_INIT_TIMEOUT_MS   10000
#define WORKER_REPLY_TIMEOUT_MS  5000
#define WORKER_CLOSE_TIMEOUT_MS  150

struct fence_ring {
    struct cranos_gpu_fence_event items[MAX_FENCE_QUEUE];
    uint32_t count;
};

static struct fence_ring g_fences;

static void cb_write_fence(void *cookie, uint32_t fence) {
    (void)cookie;
    if (g_fences.count < MAX_FENCE_QUEUE) {
        struct cranos_gpu_fence_event *ev = &g_fences.items[g_fences.count++];
        ev->ctx_id = 0;
        ev->ring_idx = 0;
        ev->fence_id = fence;
    }
}

static void cb_write_context_fence(void *cookie, uint32_t ctx_id, uint32_t ring_idx, uint64_t fence_id) {
    (void)cookie;
    if (g_fences.count < MAX_FENCE_QUEUE) {
        struct cranos_gpu_fence_event *ev = &g_fences.items[g_fences.count++];
        ev->ctx_id = ctx_id;
        ev->ring_idx = ring_idx;
        ev->fence_id = fence_id;
    }
}

#include "fence_wakeup.h"

static int64_t monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static int64_t deadline_after_ms(int timeout_ms) {
    return monotonic_ns() + (int64_t)timeout_ms * 1000000LL;
}

static bool set_nonblocking(int fd) {
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

static bool poll_until(int fd, short events, int64_t deadline_ns) {
    for (;;) {
        int wait_ms = -1;
        if (deadline_ns >= 0) {
            int64_t rem_ns = deadline_ns - monotonic_ns();
            if (rem_ns <= 0) return false;
            int64_t rem_ms = (rem_ns + 999999LL) / 1000000LL;
            wait_ms = (rem_ms > 60000) ? 60000 : (int)rem_ms;
        }
        struct pollfd pfd = { .fd = fd, .events = events, .revents = 0 };
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr == 0) {
            if (deadline_ns >= 0 && monotonic_ns() >= deadline_ns) return false;
            continue;
        }
        if ((pfd.revents & (POLLERR | POLLNVAL)) != 0) return false;
        if ((pfd.revents & (events | POLLHUP)) != 0) return true;
        return false;
    }
}

static bool read_exact_deadline(int fd, void *buf, size_t len, int64_t deadline_ns) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        if (deadline_ns >= 0 && !poll_until(fd, POLLIN, deadline_ns)) {
            return false;
        }
        ssize_t n = read(fd, p + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            if ((errno == EAGAIN || errno == EWOULDBLOCK) && deadline_ns >= 0) continue;
            return false;
        }
        if (n == 0) return false;
        got += (size_t)n;
    }
    return true;
}

static bool write_exact_deadline(int fd, const void *buf, size_t len, int64_t deadline_ns) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        if (deadline_ns >= 0 && !poll_until(fd, POLLOUT, deadline_ns)) {
            return false;
        }
        ssize_t n = write(fd, p + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            if ((errno == EAGAIN || errno == EWOULDBLOCK) && deadline_ns >= 0) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static uint8_t *g_tx_coalesce_buf = NULL;

#define CRANOS_HC_GPU_SVC_SEND  0xC4A0000FULL
#define CRANOS_HC_GPU_SVC_RECV  0xC4A00010ULL
#define CRANOS_HC_RECV_ARM_WAKE 1ULL

static int g_host_in_fd = -1;
static int g_host_out_fd = -1;
static bool g_use_hypercall = false;

#if defined(__x86_64__)
static inline uint64_t cranos_vmmcall3(uint64_t op, uint64_t a1, uint64_t a2, uint64_t a3) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(a1), "c"(a2), "d"(a3) : "memory");
    return op;
}

static bool probe_cranos_hypercall(void) {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
    if ((ecx & (1u << 31)) == 0) return false;
    /* __get_cpuid() clamps against basic leaf 0 and skips hypervisor leaf 0x40000000. */
    __cpuid(0x40000000u, eax, ebx, ecx, edx);
    if (ebx != 0x6E617243u || ecx != 0x694D534Fu || edx != 0x566F7263u) return false;
    return cranos_vmmcall3(CRANOS_HC_GPU_SVC_RECV, 0, 0, 0) == 0;
}

static bool hc_gpu_svc_send(const void *buf, size_t len) {
    const volatile uint8_t *p = (const volatile uint8_t *)buf;
    for (int attempt = 0; attempt < 4; attempt++) {
        uint64_t rc = cranos_vmmcall3(
            CRANOS_HC_GPU_SVC_SEND, (uint64_t)(uintptr_t)buf, (uint64_t)len, 0);
        if (rc == (uint64_t)len) return true;
        uint8_t sink = 0;
        for (size_t off = 0; off < len; off += 4096u) {
            sink ^= p[off];
        }
        if (len > 0) sink ^= p[len - 1u];
        (void)sink;
    }
    return false;
}

static uint64_t hc_gpu_svc_recv(void *buf, size_t cap, uint64_t flags) {
    if (cap == 0) {
        return cranos_vmmcall3(CRANOS_HC_GPU_SVC_RECV, 0, 0, flags);
    }
    volatile uint8_t *p = (volatile uint8_t *)buf;
    for (int attempt = 0; attempt < 4; attempt++) {
        uint64_t rc = cranos_vmmcall3(
            CRANOS_HC_GPU_SVC_RECV, (uint64_t)(uintptr_t)buf, (uint64_t)cap, flags);
        if (rc != UINT64_MAX) return rc;
        for (size_t off = 0; off < cap; off += 4096u) {
            p[off] = 0;
        }
        p[cap - 1u] = 0;
    }
    return UINT64_MAX;
}
#else
static bool probe_cranos_hypercall(void) { return false; }
static bool hc_gpu_svc_send(const void *buf, size_t len) { (void)buf; (void)len; return false; }
static uint64_t hc_gpu_svc_recv(void *buf, size_t cap, uint64_t flags) {
    (void)buf; (void)cap; (void)flags; return UINT64_MAX;
}
#endif

static void drain_wake_bytes(int fd) {
    uint8_t junk[64];
    for (;;) {
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1, 0);
        if (pr <= 0 || (pfd.revents & POLLIN) == 0) break;
        ssize_t n = read(fd, junk, sizeof(junk));
        if (n <= 0) break;
    }
}

static bool host_send_buf(int fd, const void *buf, size_t total, int64_t deadline_ns) {
    if (g_use_hypercall && fd == g_host_out_fd) {
        if (hc_gpu_svc_send(buf, total)) return true;
    }
    return write_exact_deadline(fd, buf, total, deadline_ns);
}

static bool send_msg_with_fd_deadline(int fd, uint16_t opcode, uint32_t status, uint32_t client_gen,
                                      uint64_t seq, const void *payload, uint32_t payload_len,
                                      int pass_fd, int64_t deadline_ns) {
    if (payload_len > CRANOS_GPU_MAX_PAYLOAD) return false;
    struct cranos_gpu_msg_hdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = CRANOS_GPU_MAGIC;
    hdr.version = CRANOS_GPU_PROTO_VERSION;
    hdr.opcode = opcode;
    hdr.status_or_flags = status;
    hdr.payload_len = payload_len;
    hdr.client_generation = client_gen;
    hdr.reserved = 0;
    hdr.seq = seq;

    if (pass_fd < 0) {
        if (payload_len == 0) {
            return host_send_buf(fd, &hdr, sizeof(hdr), deadline_ns);
        }
        size_t total = sizeof(hdr) + (size_t)payload_len;
        if (payload_len <= 4096u) {
            uint8_t stack_buf[sizeof(hdr) + 4096u];
            memcpy(stack_buf, &hdr, sizeof(hdr));
            memcpy(stack_buf + sizeof(hdr), payload, payload_len);
            return host_send_buf(fd, stack_buf, total, deadline_ns);
        }
        if (!g_tx_coalesce_buf) {
            g_tx_coalesce_buf = (uint8_t *)malloc(sizeof(hdr) + CRANOS_GPU_MAX_PAYLOAD);
        }
        if (g_tx_coalesce_buf) {
            memcpy(g_tx_coalesce_buf, &hdr, sizeof(hdr));
            memcpy(g_tx_coalesce_buf + sizeof(hdr), payload, payload_len);
            return host_send_buf(fd, g_tx_coalesce_buf, total, deadline_ns);
        }
        if (!write_exact_deadline(fd, &hdr, sizeof(hdr), deadline_ns)) return false;
        return write_exact_deadline(fd, payload, payload_len, deadline_ns);
    }
    {
        const uint8_t *hp = (const uint8_t *)&hdr;
        size_t sent = 0;
        bool fd_sent = false;
        while (sent < sizeof(hdr)) {
            if (deadline_ns >= 0 && !poll_until(fd, POLLOUT, deadline_ns)) return false;
            struct iovec iov = { .iov_base = (void *)(hp + sent), .iov_len = sizeof(hdr) - sent };
            struct msghdr msg;
            memset(&msg, 0, sizeof(msg));
            msg.msg_iov = &iov;
            msg.msg_iovlen = 1;
            union {
                char buf[CMSG_SPACE(sizeof(int))];
                struct cmsghdr align;
            } cmsg_u;
            if (!fd_sent) {
                memset(&cmsg_u, 0, sizeof(cmsg_u));
                msg.msg_control = cmsg_u.buf;
                msg.msg_controllen = sizeof(cmsg_u.buf);
                struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
                cm->cmsg_level = SOL_SOCKET;
                cm->cmsg_type = SCM_RIGHTS;
                cm->cmsg_len = CMSG_LEN(sizeof(int));
                memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));
            }
            ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                if ((errno == EAGAIN || errno == EWOULDBLOCK) && deadline_ns >= 0) continue;
                return false;
            }
            if (n == 0) return false;
            fd_sent = true;
            sent += (size_t)n;
        }
    }
    if (payload_len > 0 && !write_exact_deadline(fd, payload, payload_len, deadline_ns)) return false;
    return true;
}

static bool send_msg_deadline(int fd, uint16_t opcode, uint32_t status, uint32_t client_gen,
                              uint64_t seq, const void *payload, uint32_t payload_len,
                              int64_t deadline_ns) {
    return send_msg_with_fd_deadline(fd, opcode, status, client_gen, seq, payload, payload_len,
                                     -1, deadline_ns);
}

static bool send_msg(int fd, uint16_t opcode, uint32_t status, uint32_t client_gen,
                     uint64_t seq, const void *payload, uint32_t payload_len) {
    return send_msg_with_fd_deadline(fd, opcode, status, client_gen, seq, payload, payload_len,
                                     -1, -1);
}

static int recv_msg_with_fd_deadline(int fd, struct cranos_gpu_msg_hdr *hdr,
                                     uint8_t *payload_buf, size_t buf_cap,
                                     int *out_fd, int64_t deadline_ns) {
    if (out_fd) *out_fd = -1;
    if (!out_fd) {
        if (!read_exact_deadline(fd, hdr, sizeof(*hdr), deadline_ns)) return -1;
    } else {
        uint8_t *hp = (uint8_t *)hdr;
        size_t got = 0;
        while (got < sizeof(*hdr)) {
            if (deadline_ns >= 0 && !poll_until(fd, POLLIN, deadline_ns)) {
                if (*out_fd >= 0) { close(*out_fd); *out_fd = -1; }
                return -1;
            }
            struct iovec iov = { .iov_base = hp + got, .iov_len = sizeof(*hdr) - got };
            union {
                char buf[CMSG_SPACE(sizeof(int) * 4)];
                struct cmsghdr align;
            } cmsg_u;
            struct msghdr msg;
            memset(&msg, 0, sizeof(msg));
            msg.msg_iov = &iov;
            msg.msg_iovlen = 1;
            msg.msg_control = cmsg_u.buf;
            msg.msg_controllen = sizeof(cmsg_u.buf);
            ssize_t n = recvmsg(fd, &msg, MSG_CMSG_CLOEXEC);
            if (n < 0) {
                if (errno == EINTR) continue;
                if ((errno == EAGAIN || errno == EWOULDBLOCK) && deadline_ns >= 0) continue;
                if (*out_fd >= 0) { close(*out_fd); *out_fd = -1; }
                return -1;
            }
            if (n == 0) {
                if (*out_fd >= 0) { close(*out_fd); *out_fd = -1; }
                return -1;
            }
            for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
                if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
                    size_t nfds = (cm->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                    int *fds = (int *)CMSG_DATA(cm);
                    for (size_t i = 0; i < nfds; i++) {
                        if (*out_fd < 0) {
                            *out_fd = fds[i];
                        } else {
                            close(fds[i]);
                        }
                    }
                }
            }
            got += (size_t)n;
        }
    }
    if (hdr->magic != CRANOS_GPU_MAGIC || hdr->version != CRANOS_GPU_PROTO_VERSION
        || hdr->reserved != 0) {
        if (out_fd && *out_fd >= 0) { close(*out_fd); *out_fd = -1; }
        return -2;
    }
    if (hdr->payload_len > CRANOS_GPU_MAX_PAYLOAD || hdr->payload_len > buf_cap) {
        if (out_fd && *out_fd >= 0) { close(*out_fd); *out_fd = -1; }
        return -2;
    }
    if (hdr->payload_len > 0
        && !read_exact_deadline(fd, payload_buf, hdr->payload_len, deadline_ns)) {
        if (out_fd && *out_fd >= 0) { close(*out_fd); *out_fd = -1; }
        return -1;
    }
    return 0;
}

static int recv_msg_deadline(int fd, struct cranos_gpu_msg_hdr *hdr,
                             uint8_t *payload_buf, size_t buf_cap, int64_t deadline_ns) {
    return recv_msg_with_fd_deadline(fd, hdr, payload_buf, buf_cap, NULL, deadline_ns);
}

static int recv_msg(int fd, struct cranos_gpu_msg_hdr *hdr, uint8_t *payload_buf, size_t buf_cap) {
    return recv_msg_with_fd_deadline(fd, hdr, payload_buf, buf_cap, NULL, -1);
}

/* Read-faults every 4 KiB page of a supervisor mapping without modifying contents. */
static void read_fault_pages(const void *ptr, uint64_t size) {
    const volatile uint8_t *bytes = (const volatile uint8_t *)ptr;
    uint64_t pages = size / 4096u;
    for (uint64_t i = 0; i < pages; i++) {
        (void)bytes[i * 4096u];
    }
}

/* Faults each 4 KiB page of a supervisor-owned SHM mmap and reads coalesced guest PFNs from
 * /proc/self/pagemap. Returns 0 cleanly if pagemap PFNs are masked (unprivileged userspace). */
static uint32_t collect_supervisor_pfn_runs(const void *ptr, uint64_t size,
                                            struct cranos_gpu_pfn_run *runs, uint32_t max_runs) {
    if (!ptr || size == 0 || (size & 4095u) != 0 || ((uintptr_t)ptr & 4095u) != 0) return 0;
    read_fault_pages(ptr, size);
    uint64_t pages = size / 4096u;
    int pfd = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (pfd < 0) return 0;
    uint64_t va = (uint64_t)(uintptr_t)ptr;
    uint32_t count = 0;
    for (uint64_t i = 0; i < pages; i++) {
        uint64_t entry = 0;
        off_t off = (off_t)(((va + i * 4096u) >> 12) * sizeof(uint64_t));
        if (pread(pfd, &entry, sizeof(entry), off) != (ssize_t)sizeof(entry)) {
            count = 0;
            break;
        }
        if ((entry & (1ULL << 63)) == 0) {
            count = 0;
            break;
        }
        uint64_t pfn = entry & ((1ULL << 55) - 1ULL);
        if (pfn == 0) {
            count = 0;
            break;
        }
        if (count > 0 && runs[count - 1].guest_pfn + runs[count - 1].page_count == pfn) {
            runs[count - 1].page_count++;
        } else if (count < max_runs) {
            runs[count].guest_pfn = pfn;
            runs[count].page_count = 1;
            count++;
        } else {
            count = 0;
            break;
        }
    }
    close(pfd);
    return count;
}

/* Resolves static non-movable VM_PFNMAP DMA-BUF mappings (which Linux /proc/self/pagemap
 * skips) via the privileged GPU-service helper /dev/cranos_pfnmap. Caller has already
 * read-faulted every page in [ptr, ptr + size) without mutating buffer contents. */
static uint32_t collect_dmabuf_pfnmap_runs(int dmabuf_fd, const void *ptr, uint64_t size,
                                           struct cranos_gpu_pfn_run *runs, uint32_t max_runs,
                                           uint32_t *out_cache_mode) {
    if (out_cache_mode) *out_cache_mode = CRANOS_PFNMAP_CACHE_UNKNOWN;
    if (dmabuf_fd < 0 || !ptr || size == 0 || !runs || max_runs == 0) return 0;
    int fd = open(CRANOS_PFNMAP_DEV_PATH, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    struct cranos_pfnmap_resolve_req req;
    memset(&req, 0, sizeof(req));
    req.vaddr = (uint64_t)(uintptr_t)ptr;
    req.size = size;
    req.runs_ptr = (uint64_t)(uintptr_t)runs;
    req.dmabuf_fd = dmabuf_fd;
    req.max_runs = max_runs > CRANOS_PFNMAP_MAX_RUNS ? CRANOS_PFNMAP_MAX_RUNS : max_runs;
    int rc = ioctl(fd, CRANOS_PFNMAP_IOC_RESOLVE, &req);
    int saved_errno = errno;
    close(fd);
    if (rc != 0) {
        fprintf(stderr, "cranos_gpu_service: cranos_pfnmap ioctl failed size=0x%llx errno=%d (%s)\n",
                (unsigned long long)size, saved_errno, strerror(saved_errno));
        return 0;
    }
    if (req.out_runs == 0 || req.out_runs > req.max_runs) return 0;
    if ((req.flags & CRANOS_PFNMAP_FLAG_ALL_SPECIAL) == 0) {
        fprintf(stderr, "cranos_gpu_service: cranos_pfnmap rejected non-special mapping size=0x%llx\n",
                (unsigned long long)size);
        return 0;
    }
    if (out_cache_mode) *out_cache_mode = req.cache_mode;
    return req.out_runs;
}

static bool try_reap_pid(pid_t pid, int64_t deadline_ns) {
    if (pid <= 0) return true;
    int st = 0;
    while (monotonic_ns() < deadline_ns) {
        pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid || (r < 0 && errno == ECHILD)) return true;
        struct timespec slp = { .tv_sec = 0, .tv_nsec = 5000000L }; /* 5 ms */
        nanosleep(&slp, NULL);
    }
    kill(pid, SIGKILL);
    int64_t kill_grace = deadline_after_ms(50);
    while (monotonic_ns() < kill_grace) {
        pid_t r = waitpid(pid, &st, WNOHANG);
        if (r == pid || (r < 0 && errno == ECHILD)) return true;
        struct timespec slp = { .tv_sec = 0, .tv_nsec = 2000000L }; /* 2 ms */
        nanosleep(&slp, NULL);
    }
    /* Child is still alive (e.g. stuck in uninterruptible D-state inside a GPU driver call):
     * never block the supervisor here; caller quarantines the slot and pins until reaped. */
    return false;
}

static int init_venus_renderer(uint32_t *out_ver, uint32_t *out_size, bool threaded) {
    static struct virgl_renderer_callbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.version = 3;
    cb.write_fence = cb_write_fence;
    cb.write_context_fence = cb_write_context_fence;

    int flags = VIRGL_RENDERER_VENUS | VIRGL_RENDERER_NO_VIRGL
              | VIRGL_RENDERER_USE_EXTERNAL_BLOB | VIRGL_RENDERER_RENDER_SERVER;
    if (threaded) flags |= VIRGL_RENDERER_THREAD_SYNC;
    int rc = virgl_renderer_init(NULL, flags, &cb);
    if (rc != 0) return rc;

    uint32_t max_ver = 0, max_size = 0;
    virgl_renderer_get_cap_set(CRANOS_GPU_CAPSET_VENUS, &max_ver, &max_size);
    if (out_ver) *out_ver = max_ver;
    if (out_size) *out_size = max_size;
    return 0;
}

static struct display_link scanout = {.fd = -1};
static int display_receipt = -1;

static bool display_drained(void) {
    if (display_receipt < 0) return true;
    if (scanout.fd >= 0) {
        // The selected generation never ran. End its unused connection.
        close(scanout.fd);
        scanout.fd = -1;
    }
    char byte;
    // The host sends a single terminal request. Leave room for NVENC's
    // separate 350 ms deadline within its one-second shutdown budget.
    if (!read_exact_deadline(display_receipt, &byte, 1, deadline_after_ms(350)) ||
        byte != 'R') return false;
    close(display_receipt);
    display_receipt = -1;
    return true;
}

/* The files of one container on their way from CranOS or to it. The number 0 stands for the next start without a
 * container. */
struct moved_shaders {
    uint64_t container;
    size_t len;
    int fd;
};

static struct moved_shaders g_given = {.fd = -1}, g_taken = {.fd = -1};

static void drop_shaders(struct moved_shaders *files) {
    if (files->fd >= 0) close(files->fd);
    *files = (struct moved_shaders){.fd = -1};
}

static enum cranos_gpu_status give_shaders(const uint8_t *payload, size_t len) {
    struct cranos_gpu_shaders_give_req req;
    if (len < sizeof(req)) return CRANOS_GPU_ERR_INVALID;
    memcpy(&req, payload, sizeof(req));
    payload += sizeof(req);
    len -= sizeof(req);
    if (!g_shader_folder) return CRANOS_GPU_ERR_UNSUPPORTED;
    if (req.offset == 0) {
        drop_shaders(&g_given);
        g_given.fd = memfd_create("shaders", MFD_CLOEXEC);
        g_given.container = req.container;
    }
    if (g_given.fd < 0 || req.container != g_given.container || req.offset != g_given.len
        || len > CRANOS_GPU_MAX_SHADER_FILES - g_given.len
        || !write_exact_deadline(g_given.fd, payload, len, -1)) {
        drop_shaders(&g_given);
        return CRANOS_GPU_ERR_INVALID;
    }
    g_given.len += len;
    return CRANOS_GPU_OK;
}

/* The worker writes the files as the user of the folder. The files of an earlier start in this service are newer than
 * the stored ones of the container. */
static void write_shaders(const struct shader_store *shaders, struct moved_shaders *files) {
    char path[256];
    if (shader_store_path(shaders, path, sizeof(path)) && shader_files_drop_clean(path) && files->len) {
        void *data = mmap(NULL, files->len, PROT_READ, MAP_PRIVATE, files->fd, 0);
        if (data != MAP_FAILED) {
            shader_files_write(path, data, files->len, !shader_folder_is_empty(path));
            munmap(data, files->len);
        }
    }
    drop_shaders(files);
}

/* Puts the files from CranOS behind the ones of the service. */
static void add_shaders(struct moved_shaders *files, const struct moved_shaders *more) {
    void *data = mmap(NULL, more->len, PROT_READ, MAP_PRIVATE, more->fd, 0);
    if (data == MAP_FAILED) return;
    if (lseek(files->fd, (off_t)files->len, SEEK_SET) >= 0 && shader_file_copy(files->fd, data, more->len))
        files->len += more->len;
    munmap(data, more->len);
}

/* Reads the folder of a container without a worker. The user of the folder does this. */
static void read_shaders(uint64_t container, struct moved_shaders *files) {
    char path[256];
    struct shader_store *store = shader_store_find(container);
    drop_shaders(files);
    files->container = container;
    if (!store || shader_store_in_use(store) || !shader_store_path(store, path, sizeof(path))) return;
    files->fd = memfd_create("shaders", MFD_CLOEXEC);
    struct stat st;
    if (files->fd < 0) return;
    pid_t pid = fork();
    if (pid == 0) _exit(shader_store_take_user(store) && shader_files_pack(path, files->fd) ? 0 : 1);
    if (shader_store_wait(pid) && fstat(files->fd, &st) == 0
        && (uint64_t)st.st_size <= CRANOS_GPU_MAX_SHADER_FILES) files->len = (size_t)st.st_size;
}

/* The length of the answer in `out`, or 0 for a wrong request. */
static size_t take_shaders(const uint8_t *payload, size_t len, uint8_t *out) {
    struct cranos_gpu_shaders_take_req req;
    if (len != sizeof(req)) return 0;
    memcpy(&req, payload, sizeof(req));
    if (!req.container) return 0;
    if (req.offset == 0) read_shaders(req.container, &g_taken);
    if (req.container != g_taken.container || req.offset > g_taken.len) return 0;
    struct cranos_gpu_shaders_take_resp resp = {.size = g_taken.len};
    size_t part = g_taken.len - req.offset;
    if (part > CRANOS_GPU_MAX_PAYLOAD - sizeof(resp)) part = CRANOS_GPU_MAX_PAYLOAD - sizeof(resp);
    memcpy(out, &resp, sizeof(resp));
    if (part && pread(g_taken.fd, out + sizeof(resp), part, (off_t)req.offset) != (ssize_t)part) return 0;
    if (req.offset + part == g_taken.len) drop_shaders(&g_taken);
    return sizeof(resp) + part;
}

/* The service gives its program to the ready worker. False when the service ends the worker. */
static bool wait_for_program(int sock_fd, uint32_t *client_gen, uint32_t *offered, const struct shader_store *shaders) {
    struct cranos_gpu_msg_hdr open;
    struct moved_shaders files = {.fd = -1};
    uint64_t len = 0;
    if (recv_msg_with_fd_deadline(sock_fd, &open, (uint8_t *)&len, sizeof(len), &files.fd, -1) != 0
        || open.opcode != CRANOS_GPU_OP_CLIENT_OPEN) return false;
    /* A render server that ended during the wait gives no context. The service then starts another worker. */
    siginfo_t ended = {0};
    if (waitid(P_ALL, 0, &ended, WEXITED | WNOHANG | WNOWAIT) != 0 || ended.si_pid) return false;
    *client_gen = open.client_generation;
    *offered = open.status_or_flags;
    if (files.fd >= 0) files.len = len;
    write_shaders(shaders, &files);
    return true;
}

/* A worker with the number 0 has no program yet. */
static void run_client_worker(int sock_fd, uint32_t client_gen, int notify, uint32_t offered,
                              const struct shader_store *shaders) {
    if ((shaders && !shader_store_use(shaders, client_gen != 0))
        || !take_user(shaders ? shader_store_user(shaders) : WORKER_USER(client_gen))) {
        perror("cranos_gpu_service: user of a worker");
        _exit(3);
    }
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    signal(SIGPIPE, SIG_IGN);

    struct moved_shaders none = {.fd = -1};
    if (client_gen && shaders) write_shaders(shaders, shaders->container == g_given.container ? &g_given : &none);
    drop_shaders(&g_given);

    // The window server of a guest makes a context. A small program makes another one, and a large program makes
    // several in several processes. The renderer prepares a process with an instance of the driver for each, see
    // virgl-ready-instance.patch and virgl-ready-contexts.patch.
    setenv("VIRGL_RENDER_SPARES", "6", 0);
    // Each process also makes the device of the last start of this container, see virgl-ready-device.patch. A
    // worker without a program closes this pipe after it has the files of its container.
    int files[2] = {-1, -1};
    if (shaders) {
        char number[16];
        setenv("VIRGL_RENDER_AHEAD", "1", 0);
        if (!client_gen && pipe(files) == 0) {
            (void)fcntl(files[1], F_SETFD, FD_CLOEXEC);
            snprintf(number, sizeof(number), "%d", files[0]);
            setenv("VIRGL_RENDER_FILES_FD", number, 1);
        }
    }
    uint32_t max_ver = 0, max_size = 0;
    int rc = init_venus_renderer(&max_ver, &max_size, notify >= 0);
    if (!client_gen && (rc != 0 || !wait_for_program(sock_fd, &client_gen, &offered, shaders))) {
        if (rc == 0) virgl_renderer_cleanup(NULL);
        _exit(rc != 0);
    }
    if (files[0] >= 0) {
        close(files[0]);
        close(files[1]);
    }
    struct cranos_gpu_client_open_resp init_resp;
    memset(&init_resp, 0, sizeof(init_resp));
    init_resp.worker_pid = (uint32_t)getpid();
    init_resp.flags = CRANOS_GPU_CLIENT_FLAG_RENDERER_DRAIN;
    init_resp.flags |= offered & CRANOS_GPU_CLIENT_FLAG_SUBMIT_FENCED;
    if (notify >= 0) {
        init_resp.flags |= CRANOS_GPU_CLIENT_FLAG_FENCE_READY;
        init_resp.flags |= offered & CRANOS_GPU_CLIENT_FLAG_EVENT_FIRST;
    }
    init_resp.venus_capset_max_ver = max_ver;
    init_resp.venus_capset_max_size = max_size;
    if (rc != 0 || max_size == 0) {
        send_msg(sock_fd, CRANOS_GPU_OP_CLIENT_OPEN, CRANOS_GPU_ERR_RENDERER,
                 client_gen, 0, &init_resp, sizeof(init_resp));
        _exit(1);
    }
    if (!send_msg(sock_fd, CRANOS_GPU_OP_CLIENT_OPEN, CRANOS_GPU_OK,
                  client_gen, 0, &init_resp, sizeof(init_resp))) {
        virgl_renderer_cleanup(NULL);
        _exit(1);
    }

    uint8_t *req_buf = (uint8_t *)malloc(CRANOS_GPU_MAX_PAYLOAD);
    uint8_t *resp_buf = (uint8_t *)malloc(CRANOS_GPU_MAX_PAYLOAD);
    if (!req_buf || !resp_buf) _exit(2);

    struct renderer_display display = {.generation = client_gen};
    struct cranos_gpu_msg_hdr hdr;
    struct fence_watches watches = {0};
    while (worker_readable(&watches, sock_fd, notify) &&
           recv_msg(sock_fd, &hdr, req_buf, CRANOS_GPU_MAX_PAYLOAD) == 0) {
        if (hdr.opcode == CRANOS_GPU_OP_CLIENT_CLOSE) {
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, NULL, 0);
            break;
        }
        switch (hdr.opcode) {
        case CRANOS_GPU_OP_PING_WORKER:
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, NULL, 0);
            break;

        case CRANOS_GPU_OP_GET_CAPSET: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_get_capset_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_get_capset_req req;
            memcpy(&req, req_buf, sizeof(req));
            uint32_t cv = 0, cs = 0;
            virgl_renderer_get_cap_set(req.capset_id, &cv, &cs);
            if (req.capset_id != CRANOS_GPU_CAPSET_VENUS || req.capset_version > cv
                || cs == 0 || cs > CRANOS_GPU_MAX_PAYLOAD) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED, client_gen, hdr.seq, NULL, 0);
                break;
            }
            memset(resp_buf, 0, cs);
            virgl_renderer_fill_caps(req.capset_id, req.capset_version, resp_buf);
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, resp_buf, cs);
            break;
        }

        case CRANOS_GPU_OP_CTX_CREATE: {
            if (hdr.payload_len < sizeof(struct cranos_gpu_ctx_create_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_ctx_create_req req;
            memcpy(&req, req_buf, sizeof(req));
            if (req.name_len > hdr.payload_len - sizeof(req) || req.name_len > 256u) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            const char *name = (const char *)(req_buf + sizeof(req));
            int crc = virgl_renderer_context_create_with_flags(req.ctx_id, req.ctx_flags, req.name_len, name);
            send_msg(sock_fd, hdr.opcode, crc == 0 ? CRANOS_GPU_OK : CRANOS_GPU_ERR_RENDERER,
                     client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_CTX_DESTROY: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_ctx_destroy_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_ctx_destroy_req req;
            memcpy(&req, req_buf, sizeof(req));
            forget_context(&watches, req.ctx_id);
            virgl_renderer_context_destroy(req.ctx_id);
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_CTX_ATTACH_RESOURCE: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_ctx_resource_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_ctx_resource_req req;
            memcpy(&req, req_buf, sizeof(req));
            virgl_renderer_ctx_attach_resource((int)req.ctx_id, (int)req.res_handle);
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_CTX_DETACH_RESOURCE: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_ctx_resource_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_ctx_resource_req req;
            memcpy(&req, req_buf, sizeof(req));
            virgl_renderer_ctx_detach_resource((int)req.ctx_id, (int)req.res_handle);
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_SUBMIT_CMD: {
            if (hdr.payload_len < sizeof(struct cranos_gpu_submit_cmd_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_submit_cmd_req req;
            memcpy(&req, req_buf, sizeof(req));
            uint64_t cmd_bytes = (uint64_t)req.ndw * 4u;
            if (cmd_bytes != (uint64_t)(hdr.payload_len - sizeof(req))) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            /* Mesa Venus submits empty fenced EXECBUFFER commands (ndw == 0) to attach async ring fences. */
            int src = (req.ndw == 0)
                ? 0
                : virgl_renderer_submit_cmd(req_buf + sizeof(req), (int)req.ctx_id, (int)req.ndw);
            send_msg(sock_fd, hdr.opcode, src == 0 ? CRANOS_GPU_OK : CRANOS_GPU_ERR_RENDERER,
                     client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_CREATE_BLOB: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_create_blob_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_create_blob_req req;
            memcpy(&req, req_buf, sizeof(req));
            struct virgl_renderer_resource_create_blob_args args;
            memset(&args, 0, sizeof(args));
            args.res_handle = req.res_handle;
            args.ctx_id = req.ctx_id;
            args.blob_mem = req.blob_mem;
            args.blob_flags = req.blob_flags;
            args.blob_id = req.blob_id;
            args.size = req.size;
            int brc = virgl_renderer_resource_create_blob(&args);
            if (brc != 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            tag_display_blob(req.res_handle, hdr.seq);
            uint32_t map_info = 0;
            if (virgl_renderer_resource_get_map_info(req.res_handle, &map_info) != 0) {
                map_info = 0;
            }
            struct cranos_gpu_create_blob_resp resp = { .map_info = map_info, .reserved = 0 };
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, &resp, sizeof(resp));
            break;
        }

        case CRANOS_GPU_OP_MAP_BLOB: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_map_blob_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_map_blob_req req;
            memcpy(&req, req_buf, sizeof(req));
            if (req.reserved != 0 || req.pin_id == 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            void *map_ptr = NULL;
            uint64_t map_size = 0;
            int mrc = virgl_renderer_resource_map(req.res_handle, &map_ptr, &map_size);
            if (mrc != 0 || !map_ptr || map_size == 0
                || (map_size & 4095u) != 0 || ((uintptr_t)map_ptr & 4095u) != 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            uint32_t map_info = 0;
            int mirc = virgl_renderer_resource_get_map_info(req.res_handle, &map_info);
            uint32_t cache_cls = map_info & 0x0Fu;
            if (mirc != 0
                || (cache_cls != CRANOS_PFNMAP_CACHE_WB
                    && cache_cls != CRANOS_PFNMAP_CACHE_UC
                    && cache_cls != CRANOS_PFNMAP_CACHE_WC)) {
                (void)virgl_renderer_resource_unmap(req.res_handle);
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            uint32_t fd_type = 0;
            int exported_fd = -1;
            int erc = virgl_renderer_resource_export_blob(req.res_handle, &fd_type, &exported_fd);
            if (erc != 0 || exported_fd < 0
                || (fd_type != VIRGL_RENDERER_BLOB_FD_TYPE_SHM
                    && fd_type != VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF)) {
                if (exported_fd >= 0) close(exported_fd);
                (void)virgl_renderer_resource_unmap(req.res_handle);
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED, client_gen, hdr.seq, NULL, 0);
                break;
            }
            /* Pass exported_fd to the supervisor via SCM_RIGHTS so the supervisor owns the
             * backing lifetime independently of this worker process. */
            struct cranos_gpu_map_blob_resp resp;
            resp.mapped_size = map_size;
            resp.map_info = map_info;
            resp.pfn_run_count = fd_type; /* supervisor overwrites with collected PFN run count */
            bool ok = send_msg_with_fd_deadline(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen,
                                                hdr.seq, &resp, sizeof(resp), exported_fd, -1);
            close(exported_fd);
            if (!ok) _exit(3);
            break;
        }

        case CRANOS_GPU_OP_UNMAP_BLOB: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_resource_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_resource_req req;
            memcpy(&req, req_buf, sizeof(req));
            int urc = virgl_renderer_resource_unmap(req.res_handle);
            send_msg(sock_fd, hdr.opcode, urc == 0 ? CRANOS_GPU_OK : CRANOS_GPU_ERR_RENDERER,
                     client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_UNREF_RESOURCE: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_resource_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_resource_req req;
            memcpy(&req, req_buf, sizeof(req));
            virgl_renderer_resource_unref(req.res_handle);
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_SUBMIT_FENCED:
        case CRANOS_GPU_OP_CREATE_FENCE: {
            bool submit = hdr.opcode == CRANOS_GPU_OP_SUBMIT_FENCED;
            struct cranos_gpu_create_fence_req req;
            _Static_assert(sizeof(req) == 24, "fence wire prefix");
            if (hdr.payload_len < sizeof(req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            memcpy(&req, req_buf, sizeof(req));
            uint32_t bytes = hdr.payload_len - sizeof(req);
            if (submit ? (!(init_resp.flags & CRANOS_GPU_CLIENT_FLAG_SUBMIT_FENCED) ||
                          !bytes || bytes % 4 || !req.ctx_id || !req.fence_id ||
                          req.flags || req.reserved || hdr.status_or_flags) : bytes != 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            if (submit && virgl_renderer_submit_cmd(req_buf + sizeof(req), (int)req.ctx_id,
                                                    (int)(bytes / 4)) != 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            int frc = virgl_renderer_context_create_fence(req.ctx_id, req.flags, req.ring_idx, req.fence_id);
            if (frc != 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            if (notify < 0 || !watch_context(&watches, req.ctx_id)) {
                virgl_renderer_context_poll(req.ctx_id);
                virgl_renderer_poll();
            }
            uint32_t out_bytes = g_fences.count * (uint32_t)sizeof(struct cranos_gpu_fence_event);
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, g_fences.items, out_bytes);
            g_fences.count = 0;
            break;
        }

        case CRANOS_GPU_OP_POLL_FENCES: {
            virgl_renderer_poll();
            uint32_t out_bytes = g_fences.count * (uint32_t)sizeof(struct cranos_gpu_fence_event);
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, g_fences.items, out_bytes);
            g_fences.count = 0;
            break;
        }

        case CRANOS_GPU_OP_DISPLAY_COPY: {
            uint32_t status = CRANOS_GPU_ERR_INVALID;
            struct cranos_gpu_display_copy_req req;
            if (hdr.payload_len == sizeof(req)) {
                memcpy(&req, req_buf, sizeof(req));
                struct display_frame frame;
                int output[2];
                status = copy_display_blob(&display, hdr.client_generation, hdr.seq, &req, output, &frame);
                // The two targets alternate. Never start the next copy until
                // the owner confirms that the previous target left the CRTC.
                if (status == CRANOS_GPU_OK) {
                    if (scanout.fd >= 0 && display_submit(&scanout, frame, hdr.seq, output))
                        _exit(3);
                    close(output[1]);
                }
            }
            send_msg(sock_fd, hdr.opcode, status, client_gen, hdr.seq, NULL, 0);
            break;
        }

        case CRANOS_GPU_OP_EXPORT_BLOB_INFO: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_resource_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_resource_req req;
            memcpy(&req, req_buf, sizeof(req));
            uint32_t fd_type = 0;
            int exported_fd = -1;
            int erc = virgl_renderer_resource_export_blob(req.res_handle, &fd_type, &exported_fd);
            if (exported_fd >= 0) close(exported_fd);
            struct cranos_gpu_export_blob_resp resp = {
                .fd_type = erc == 0 ? fd_type : 0u,
                .exportable = (erc == 0 && exported_fd >= 0) ? 1u : 0u,
            };
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, &resp, sizeof(resp));
            break;
        }

        case CRANOS_GPU_OP_NVENC_BIND_RESOURCE: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_nvenc_bind_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_nvenc_bind_req req;
            memcpy(&req, req_buf, sizeof(req));
            if (req.reserved != 0 || req.slot_id >= CRANOS_NVENC_MAX_SLOTS
                || req.mem_size == 0 || req.offset >= req.mem_size) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            uint32_t fd_type = 0;
            int exported_fd = -1;
            int erc = virgl_renderer_resource_export_blob(req.res_handle, &fd_type, &exported_fd);
            if (erc != 0 || exported_fd < 0) {
                if (exported_fd >= 0) close(exported_fd);
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            uint32_t nvenc_fd_type = 0;
            if (fd_type == VIRGL_RENDERER_BLOB_FD_TYPE_OPAQUE) {
                nvenc_fd_type = CRANOS_NVENC_FD_OPAQUE;
            } else if (fd_type == VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF) {
                nvenc_fd_type = CRANOS_NVENC_FD_DMABUF;
            } else {
                fprintf(stderr, "cranos_gpu_service: NVENC bind unsupported fd_type=%u res=%u\n",
                        fd_type, req.res_handle);
                close(exported_fd);
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED, client_gen, hdr.seq, NULL, 0);
                break;
            }
            bool ok = send_msg_with_fd_deadline(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen,
                                                hdr.seq, &nvenc_fd_type, sizeof(nvenc_fd_type),
                                                exported_fd, -1);
            close(exported_fd);
            if (!ok) _exit(3);
            break;
        }

        default:
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED, client_gen, hdr.seq, NULL, 0);
            break;
        }
    }

    if (display_finish(&scanout)) _exit(3);
    release_display(display.targets);
    virgl_renderer_cleanup(NULL);
    free(req_buf);
    free(resp_buf);
    close(sock_fd);
    _exit(0);
}

/* One encoder connection per live generation. A stream has at most one
 * request in flight. The reply buffer doubles as its frame chunk cache. */
struct nvenc_link {
    int fd;
    uint32_t width, height;
    uint32_t host_slot_id;
    struct host_slot *pending_pin;
    uint16_t host_op;
    uint16_t worker_op;
    uint64_t host_seq;
    uint64_t worker_seq;
    int64_t deadline_ns;
    struct cranos_nvenc_hdr header;
    size_t received;
    uint8_t *payload;
    uint64_t frame_index;
    uint32_t cached_length;
};

struct client_slot {
    struct nvenc_link *encoder;
    struct shader_store *shaders;
    struct host_pool *host;
    bool in_use;
    bool dead;
    bool quarantined;
    bool closed_by_host;
    uint32_t generation;
    pid_t pid;
    int sock_fd;
    int events;
};

struct pinned_blob {
    bool in_use;
    bool host_revocation_confirmed;
    bool mlocked;
    uint32_t client_generation;
    uint32_t res_handle;
    uint32_t fd_type;
    uint64_t pin_id;
    int fd;
    void *map_ptr;
    uint64_t map_size;
};

/* The tail has no renderer or event pipe. Only the encoder poll and the
 * trusted CGPU dispatch include it. Guest allocation never visits it. */
#define ENCODER_COUNT (CRANOS_GPU_MAX_CLIENTS + CRANOS_GPU_HOST_CHANNELS)
static struct client_slot g_clients[ENCODER_COUNT];

/* A worker that has a renderer before its program starts, see "A ready worker" in docs/venus-guest.md. */
struct worker {
    pid_t pid;
    int sock_fd;
    int events;
};

static struct worker g_ready = {.sock_fd = -1, .events = -1};
static struct shader_store *g_ready_shaders;
/* The service makes the next one some time after the last start of a program, because two setups of the driver at once
 * take longer. A negative time stands for a service without a ready worker. */
static int g_ready_delay_ms = -1;
static int64_t g_ready_at;
static struct host_pool g_host_pools[CRANOS_GPU_HOST_CHANNELS];
static struct pinned_blob g_pins[MAX_PINNED_BLOBS];
static uint32_t g_highest_generation = 0;
static int g_worker_init_timeout_ms = WORKER_INIT_TIMEOUT_MS;
static int g_worker_reply_timeout_ms = WORKER_REPLY_TIMEOUT_MS;
static bool g_test_hang_probe = false;
static const char *g_nvenc_socket_path = NULL;
static uint64_t g_nvenc_seq = 0;

static void card_close_fds_in_child(void);

static void close_host_fds(void) {
    card_close_fds_in_child();
    for (unsigned i = CRANOS_GPU_MAX_CLIENTS; i < ENCODER_COUNT; i++) {
        struct client_slot *slot = &g_clients[i];
        if (slot->encoder) {
            close(slot->encoder->fd);
            if (slot->encoder->pending_pin) close(slot->encoder->pending_pin->pin);
        }
        for (unsigned j = 0; j < CRANOS_GPU_HOST_SLOTS; j++)
            if (slot->host->slots[j]) close(slot->host->slots[j]->pin);
    }
}

static void nvenc_drop_session(struct client_slot *slot) {
    struct nvenc_link *nv = slot->encoder;
    if (!nv) return;
    close(nv->fd);
    host_slot_release(&nv->pending_pin);
    free(nv->payload);
    free(nv);
    slot->encoder = NULL;
}

static uint32_t nvenc_map_status(uint32_t st) {
    switch (st) {
    case CRANOS_NVENC_OK:          return CRANOS_GPU_OK;
    case CRANOS_NVENC_ERR_INVALID:
    case CRANOS_NVENC_ERR_NOT_INIT: return CRANOS_GPU_ERR_INVALID;
    case CRANOS_NVENC_ERR_TOO_LARGE: return CRANOS_GPU_ERR_CAPACITY;
    default:                       return CRANOS_GPU_ERR_RENDERER;
    }
}

static bool nvenc_send_req_deadline(int fd, uint16_t opcode, uint64_t seq,
                                    const void *payload, uint32_t payload_len,
                                    int pass_fd, int64_t deadline_ns) {
    struct cranos_nvenc_hdr nhdr;
    memset(&nhdr, 0, sizeof(nhdr));
    nhdr.magic = CRANOS_NVENC_MAGIC;
    nhdr.version = CRANOS_NVENC_VERSION;
    nhdr.opcode = opcode;
    nhdr.status = 0;
    nhdr.payload_len = payload_len;
    nhdr.seq = seq;

    if (pass_fd < 0) {
        if (!write_exact_deadline(fd, &nhdr, sizeof(nhdr), deadline_ns)) return false;
    } else {
        const uint8_t *hp = (const uint8_t *)&nhdr;
        size_t sent = 0;
        bool fd_sent = false;
        while (sent < sizeof(nhdr)) {
            if (deadline_ns >= 0 && !poll_until(fd, POLLOUT, deadline_ns)) return false;
            struct iovec iov = { .iov_base = (void *)(hp + sent), .iov_len = sizeof(nhdr) - sent };
            struct msghdr msg;
            memset(&msg, 0, sizeof(msg));
            msg.msg_iov = &iov;
            msg.msg_iovlen = 1;
            union {
                char buf[CMSG_SPACE(sizeof(int))];
                struct cmsghdr align;
            } cmsg_u;
            if (!fd_sent) {
                memset(&cmsg_u, 0, sizeof(cmsg_u));
                msg.msg_control = cmsg_u.buf;
                msg.msg_controllen = sizeof(cmsg_u.buf);
                struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
                cm->cmsg_level = SOL_SOCKET;
                cm->cmsg_type = SCM_RIGHTS;
                cm->cmsg_len = CMSG_LEN(sizeof(int));
                memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));
            }
            ssize_t n = sendmsg(fd, &msg, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                if ((errno == EAGAIN || errno == EWOULDBLOCK) && deadline_ns >= 0) continue;
                return false;
            }
            if (n == 0) return false;
            fd_sent = true;
            sent += (size_t)n;
        }
    }
    if (payload_len > 0 && !write_exact_deadline(fd, payload, payload_len, deadline_ns)) return false;
    return true;
}

static bool nvenc_recv_resp_deadline(int fd, uint16_t expected_op, uint64_t expected_seq,
                                     struct cranos_nvenc_hdr *nhdr,
                                     uint8_t *buf, size_t cap, int64_t deadline_ns) {
    if (!read_exact_deadline(fd, nhdr, sizeof(*nhdr), deadline_ns)) return false;
    if (nhdr->magic != CRANOS_NVENC_MAGIC || nhdr->version != CRANOS_NVENC_VERSION
        || nhdr->opcode != expected_op || nhdr->seq != expected_seq
        || nhdr->payload_len > cap) {
        return false;
    }
    if (nhdr->payload_len > 0 && !read_exact_deadline(fd, buf, nhdr->payload_len, deadline_ns)) {
        return false;
    }
    return true;
}

static bool nvenc_rpc_deadline(int fd, uint16_t opcode, const void *payload, uint32_t payload_len,
                               int pass_fd, struct cranos_nvenc_hdr *out_hdr,
                               uint8_t *resp_buf, size_t resp_cap, int64_t deadline_ns) {
    uint64_t seq = ++g_nvenc_seq;
    if (!nvenc_send_req_deadline(fd, opcode, seq, payload, payload_len, pass_fd, deadline_ns)) {
        return false;
    }
    return nvenc_recv_resp_deadline(fd, opcode, seq, out_hdr, resp_buf, resp_cap, deadline_ns);
}

static int nvenc_connect_deadline(const char *path, int64_t deadline_ns) {
    if (!path || path[0] == '\0') return -1;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    if (strlen(path) >= sizeof(addr.sun_path)) return -1;
    addr.sun_family = AF_UNIX;
    memcpy(addr.sun_path, path, strlen(path) + 1);

    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
    if (fd < 0) return -1;
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        if (errno != EINPROGRESS) {
            close(fd);
            return -1;
        }
        if (!poll_until(fd, POLLOUT, deadline_ns)) {
            close(fd);
            return -1;
        }
        int err = 0;
        socklen_t elen = sizeof(err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) != 0 || err != 0) {
            close(fd);
            return -1;
        }
    }
    return fd;
}

static bool nvenc_finish(struct client_slot *slot, int out_fd, uint32_t status, bool drop) {
    struct nvenc_link *nv = slot->encoder;
    uint16_t op = nv->host_op;
    uint64_t seq = nv->host_seq;
    nv->worker_op = 0;
    if (drop) nvenc_drop_session(slot);
    return send_msg(out_fd, op, status, slot->generation, seq, NULL, 0);
}

/* Even a partial header or a stalled close must not block the supervisor.
 * Only tiny control requests cross this socket in the outbound direction. */
static bool nvenc_begin(struct client_slot *slot, int out_fd, uint16_t host_op, uint64_t seq,
                        uint16_t worker_op, const void *body, uint32_t size, int fd) {
    struct nvenc_link *nv = slot->encoder;
    nv->received = 0;
    nv->host_op = host_op;
    nv->host_seq = seq;
    nv->worker_seq = ++g_nvenc_seq;
    nv->worker_op = worker_op;
    nv->deadline_ns = deadline_after_ms(g_worker_reply_timeout_ms);
    if (!nvenc_send_req_deadline(nv->fd, worker_op, nv->worker_seq, body, size, fd,
                                 nv->deadline_ns))
        return nvenc_finish(slot, out_fd, CRANOS_GPU_ERR_RENDERER, true);
    return true;
}

/* A valid renderer error requires a release fence before reuse. A broken
 * connection instead fails immediately. The final worker drain still covers it. */
static bool nvenc_reply_status(struct client_slot *slot, int out_fd, uint16_t op,
                               uint32_t status, uint64_t seq) {
    if (status == CRANOS_GPU_ERR_RENDERER)
        return nvenc_begin(slot, out_fd, op, seq, CRANOS_NVENC_OP_CLOSE_SESSION, NULL, 0, -1);
    slot->encoder->worker_op = 0;
    return send_msg(out_fd, op, status, slot->generation, seq, NULL, 0);
}

static bool nvenc_complete(struct client_slot *slot, int out_fd, uint8_t *resp_buf) {
    struct nvenc_link *nv = slot->encoder;
    struct cranos_nvenc_hdr *h = &nv->header;
    bool encode = nv->worker_op == CRANOS_NVENC_OP_ENCODE_SLOT
               || nv->worker_op == CRANOS_NVENC_OP_ENCODE_SHM_SLOT;
    size_t max_payload = encode
        ? sizeof(struct cranos_nvenc_encode_resp) + CRANOS_NVENC_MAX_BITSTREAM : 0;
    for (;;) {
        if (monotonic_ns() >= nv->deadline_ns)
            return nvenc_finish(slot, out_fd, CRANOS_GPU_ERR_RENDERER, true);
        uint8_t *dst;
        size_t left;
        if (nv->received < sizeof(*h)) {
            dst = (uint8_t *)h + nv->received;
            left = sizeof(*h) - nv->received;
        } else {
            if (h->magic != CRANOS_NVENC_MAGIC || h->version != CRANOS_NVENC_VERSION
                || h->opcode != nv->worker_op || h->seq != nv->worker_seq
                || h->payload_len > max_payload || (h->status && h->payload_len))
                return nvenc_finish(slot, out_fd, CRANOS_GPU_ERR_RENDERER, true);
            size_t used = nv->received - sizeof(*h);
            left = h->payload_len - used;
            if (!left) break;
            dst = nv->payload + used;
        }
        ssize_t n = recv(nv->fd, dst, left, MSG_DONTWAIT);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EWOULDBLOCK || errno == EAGAIN)) return true;
        if (n <= 0) return nvenc_finish(slot, out_fd, CRANOS_GPU_ERR_RENDERER, true);
        nv->received += (size_t)n;
    }

    if (nv->worker_op == CRANOS_NVENC_OP_CLOSE_SESSION) {
        bool ok = !h->status && nv->host_op == CRANOS_GPU_OP_NVENC_SHUTDOWN;
        return nvenc_finish(slot, out_fd, ok ? CRANOS_GPU_OK : CRANOS_GPU_ERR_RENDERER, true);
    }
    if (nv->host_op == CRANOS_GPU_OP_NVENC_SHUTDOWN) {
        /* Discard the cancelled frame, then fence this very connection.
         * Opening a new socket cannot confirm another session's teardown. */
        return nvenc_begin(slot, out_fd, nv->host_op, nv->host_seq,
                           CRANOS_NVENC_OP_CLOSE_SESSION, NULL, 0, -1);
    }
    if (nv->worker_op == CRANOS_NVENC_OP_INIT)
        return nvenc_finish(slot, out_fd, nvenc_map_status(h->status), h->status != 0);
    if (nv->host_op == CRANOS_GPU_OP_ALLOC_HOST_SLOT) {
        if (!h->status) {
            struct host_slot *pin = nv->pending_pin;
            slot->host->slots[nv->host_slot_id] = pin;
            nv->pending_pin = NULL;
            nv->worker_op = 0;
            size_t bytes = pin->reply.map.pfn_run_count * sizeof(*pin->runs);
            memcpy(resp_buf, &pin->reply, sizeof(pin->reply));
            memcpy(resp_buf + sizeof(pin->reply), pin->runs, bytes);
            return send_msg(out_fd, nv->host_op, CRANOS_GPU_OK, slot->generation,
                            nv->host_seq, resp_buf, sizeof(pin->reply) + bytes);
        }
        host_slot_release(&nv->pending_pin);
    }
    if (nv->host_op == CRANOS_GPU_OP_FREE_HOST_SLOT && !h->status)
        host_slot_release(&slot->host->slots[nv->host_slot_id]);
    if (h->status || !encode)
        return nvenc_reply_status(slot, out_fd, nv->host_op, nvenc_map_status(h->status),
                                  nv->host_seq);

    struct cranos_nvenc_encode_resp frame;
    if (h->payload_len < sizeof(frame))
        return nvenc_finish(slot, out_fd, CRANOS_GPU_ERR_RENDERER, true);
    memcpy(&frame, nv->payload, sizeof(frame));
    if (frame.frame_index != nv->frame_index || !frame.bitstream_bytes
        || frame.bitstream_bytes != h->payload_len - sizeof(frame))
        return nvenc_finish(slot, out_fd, CRANOS_GPU_ERR_RENDERER, true);
    uint32_t chunk = CRANOS_GPU_MAX_PAYLOAD - sizeof(struct cranos_gpu_nvenc_encode_resp);
    if (chunk > frame.bitstream_bytes) chunk = frame.bitstream_bytes;
    if (frame.bitstream_bytes > chunk) nv->cached_length = frame.bitstream_bytes;
    struct cranos_gpu_nvenc_encode_resp result = {
        .frame_index = frame.frame_index, .total_bitstream_bytes = frame.bitstream_bytes,
        .chunk_bytes = chunk, .encode_us = frame.encode_us, .picture_type = frame.picture_type,
    };
    memcpy(resp_buf, &result, sizeof(result));
    memcpy(resp_buf + sizeof(result), nv->payload + sizeof(frame), chunk);
    nv->worker_op = 0;
    return send_msg(out_fd, nv->host_op, CRANOS_GPU_OK, slot->generation, nv->host_seq,
                    resp_buf, sizeof(result) + chunk);
}

static bool host_control(struct client_slot *slot, int out_fd,
                         const struct cranos_gpu_msg_hdr *h, const uint8_t *buf) {
    struct nvenc_link *nv = slot->encoder;
    uint32_t status = CRANOS_GPU_ERR_INVALID;
    if (nv && nv->worker_op) goto reject;
    if (h->opcode == CRANOS_GPU_OP_FREE_HOST_SLOT) {
        struct cranos_gpu_host_free_req req;
        if (h->payload_len != sizeof(req)) goto reject;
        memcpy(&req, buf, sizeof(req));
        if (req.reserved || !host_slot_matches(slot->host, req.slot_id, req.slot_generation))
            goto reject;
        if (!nv) {
            /* The kernel revoked its writers after a shutdown or worker loss. */
            host_slot_release(&slot->host->slots[req.slot_id]);
            return send_msg(out_fd, h->opcode, CRANOS_GPU_OK, slot->generation, h->seq, NULL, 0);
        }
        struct cranos_nvenc_unregister_slot_req unreg = {.slot_id = req.slot_id};
        nv->host_slot_id = req.slot_id;
        return nvenc_begin(slot, out_fd, h->opcode, h->seq, CRANOS_NVENC_OP_UNREGISTER_SLOT,
                           &unreg, sizeof(unreg), -1);
    }

    struct cranos_gpu_host_alloc_req req;
    if (!nv || h->payload_len != sizeof(req)) goto reject;
    memcpy(&req, buf, sizeof(req));
    if (req.slot_id >= CRANOS_GPU_HOST_SLOTS || slot->host->slots[req.slot_id]
        || req.pitch % 4 || req.pitch < (uint64_t)nv->width * 4) goto reject;
    int fd = -1;
    status = host_slot_create((uint64_t)req.pitch * nv->height, &nv->pending_pin, &fd);
    if (status != CRANOS_GPU_OK) goto reject;
    struct cranos_nvenc_register_slot_req reg = {
        .slot_id = req.slot_id, .pitch = req.pitch,
        .mem_size = nv->pending_pin->reply.map.mapped_size,
    };
    nv->host_slot_id = req.slot_id;
    bool ok = nvenc_begin(slot, out_fd, h->opcode, h->seq, CRANOS_NVENC_OP_REGISTER_SHM_SLOT,
                          &reg, sizeof(reg), fd);
    close(fd);
    return ok;
reject:
    return send_msg(out_fd, h->opcode, status, slot->generation, h->seq, NULL, 0);
}

static bool nvenc_drain_complete(void) {
    if (!g_nvenc_socket_path) return true;
    /* The socket may also host a native desktop encoder. Query the worker
     * even when all proxy sessions closed normally. Keep the terminal RPC
     * inside the host's one-second budget. */
    int64_t deadline = deadline_after_ms(350);
    int fd = nvenc_connect_deadline(g_nvenc_socket_path, deadline);
    if (fd < 0) return false;
    struct cranos_nvenc_hdr reply;
    bool ok = nvenc_rpc_deadline(fd, CRANOS_NVENC_OP_DRAIN, NULL, 0, -1,
                                 &reply, NULL, 0, deadline)
              && reply.status == CRANOS_NVENC_OK && reply.payload_len == 0;
    close(fd);
    return ok;
}

static bool shader_store_in_use(const struct shader_store *store) {
    if (g_ready.pid > 0 && g_ready_shaders == store) return true;
    for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        if (g_clients[i].in_use && g_clients[i].shaders == store) return true;
    }
    return false;
}

static bool client_has_quarantined_worker(uint32_t gen) {
    for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        if (g_clients[i].in_use && g_clients[i].generation == gen && g_clients[i].quarantined) {
            return true;
        }
    }
    return false;
}

static void release_pin_entry(struct pinned_blob *p) {
    if (!p->in_use) return;
    if (p->map_ptr && p->map_ptr != MAP_FAILED) {
        if (p->mlocked) {
            (void)munlock(p->map_ptr, (size_t)p->map_size);
        }
        (void)munmap(p->map_ptr, (size_t)p->map_size);
    }
    if (p->fd >= 0) {
        close(p->fd);
    }
    memset(p, 0, sizeof(*p));
    p->fd = -1;
}

/* Releases supervisor-pinned blobs ONLY when CranOS confirmed NPT revocation AND no un-reaped
 * quarantined worker for that client remains alive. */
static void release_ready_pins(void) {
    for (uint32_t i = 0; i < MAX_PINNED_BLOBS; i++) {
        if (g_pins[i].in_use
            && g_pins[i].host_revocation_confirmed
            && !client_has_quarantined_worker(g_pins[i].client_generation)) {
            release_pin_entry(&g_pins[i]);
        }
    }
}

static struct pinned_blob *find_pin(uint32_t gen, uint64_t pin_id) {
    for (uint32_t i = 0; i < MAX_PINNED_BLOBS; i++) {
        if (g_pins[i].in_use && g_pins[i].client_generation == gen && g_pins[i].pin_id == pin_id) {
            return &g_pins[i];
        }
    }
    return NULL;
}

static bool pin_id_exists(uint64_t pin_id) {
    for (uint32_t i = 0; i < MAX_PINNED_BLOBS; i++) {
        if (g_pins[i].in_use && g_pins[i].pin_id == pin_id) return true;
    }
    return false;
}

static struct pinned_blob *alloc_pin_slot(void) {
    for (uint32_t i = 0; i < MAX_PINNED_BLOBS; i++) {
        if (!g_pins[i].in_use) return &g_pins[i];
    }
    return NULL;
}

static void close_events(struct client_slot *slot) {
    if (slot->events >= 0) close(slot->events);
    slot->events = -1;
}

struct host_rx_buf {
    uint8_t buf[65536];
    size_t pos;
    size_t len;
};

static bool host_rx_read_exact(int fd, struct host_rx_buf *rx, void *dst, size_t want) {
    uint8_t *out = (uint8_t *)dst;
    size_t got = 0;
    while (got < want) {
        if (rx->pos < rx->len) {
            size_t avail = rx->len - rx->pos;
            size_t take = (want - got) < avail ? (want - got) : avail;
            memcpy(out + got, rx->buf + rx->pos, take);
            rx->pos += take;
            got += take;
            continue;
        }
        rx->pos = 0;
        rx->len = 0;
        if (g_use_hypercall && fd == g_host_in_fd) {
            uint64_t hc_n = hc_gpu_svc_recv(rx->buf, sizeof(rx->buf), 0);
            if (hc_n != UINT64_MAX && hc_n > 0) {
                rx->len = (size_t)hc_n;
                continue;
            }
            if (hc_gpu_svc_recv(NULL, 0, CRANOS_HC_RECV_ARM_WAKE) == 1u) {
                continue;
            }
            if (!poll_until(fd, POLLIN, -1)) return false;
            drain_wake_bytes(fd);
            continue;
        }
        if (want - got >= sizeof(rx->buf)) {
            return read_exact_deadline(fd, out + got, want - got, -1);
        }
        ssize_t n = read(fd, rx->buf, sizeof(rx->buf));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        rx->len = (size_t)n;
    }
    return true;
}

static int recv_host_msg(int fd, struct host_rx_buf *rx, struct cranos_gpu_msg_hdr *hdr,
                         uint8_t *payload_buf, size_t buf_cap) {
    if (!host_rx_read_exact(fd, rx, hdr, sizeof(*hdr))) return -1;
    if (hdr->magic != CRANOS_GPU_MAGIC || hdr->version != CRANOS_GPU_PROTO_VERSION
        || hdr->reserved != 0) {
        return -2;
    }
    if (hdr->payload_len > CRANOS_GPU_MAX_PAYLOAD || hdr->payload_len > buf_cap) {
        return -2;
    }
    if (hdr->payload_len > 0 && !host_rx_read_exact(fd, rx, payload_buf, hdr->payload_len)) {
        return -1;
    }
    return 0;
}

#include "card_supervisor.h"

// The supervisor owns the wire and assigns each generation from the
// private pipe. A renderer cannot provide another client's generation.
// Drain ready fence notifications and any completed async NVENC encode
// before servicing a ready host request, keeping Venus non-blocking while
// hardware NVENC runs.
static bool drain_aux_events(int out_fd, uint8_t *resp_buf, struct pollfd *fds, int nv_idx, int card_idx) {
    for (unsigned i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        if (!fds[i + 1].revents) continue;
        struct client_slot *slot = &g_clients[i];
        struct cranos_gpu_fence_event batch[MAX_FENCE_QUEUE];
        ssize_t n = read(slot->events, batch, sizeof(batch));
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0 || n % sizeof(batch[0])) {
            close_events(slot);
            continue;
        }
        if (!send_msg(out_fd, CRANOS_GPU_OP_FENCE_READY, CRANOS_GPU_OK,
                      slot->generation, 0, batch, (uint32_t)n))
            return false;
    }
    for (unsigned i = 0; i < ENCODER_COUNT; i++) {
        struct nvenc_link *nv = g_clients[i].encoder;
        if (nv && nv->worker_op
            && (fds[nv_idx + i].revents || monotonic_ns() >= nv->deadline_ns)
            && !nvenc_complete(&g_clients[i], out_fd, resp_buf)) return false;
    }
    if ((fds[card_idx].revents || g_card.pend_kind != CARD_PEND_NONE)
        && !card_poll_events(&g_card, out_fd, resp_buf, fds[card_idx].revents)) {
        return false;
    }
    return true;
}

static bool start_worker(struct worker *worker, uint32_t gen, uint32_t offered, const struct shader_store *shaders,
                         int in_fd, int out_fd) {
    int sv[2], pipefd[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) return false;
    if ((offered & CRANOS_GPU_CLIENT_FLAG_FENCE_READY) && pipe2(pipefd, O_NONBLOCK | O_CLOEXEC) < 0)
        pipefd[0] = pipefd[1] = -1;
    pid_t pid = fork();
    if (pid == 0) {
        g_use_hypercall = false;
        g_host_in_fd = -1;
        g_host_out_fd = -1;
        if (pipefd[0] >= 0) close(pipefd[0]);
        close(sv[0]);
        if (in_fd != STDIN_FILENO && in_fd != sv[1]) close(in_fd);
        if (out_fd != STDOUT_FILENO && out_fd != in_fd && out_fd != sv[1]) close(out_fd);
        close_host_fds();
        for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
            if (g_clients[i].events >= 0) close(g_clients[i].events);
            if (g_clients[i].encoder) close(g_clients[i].encoder->fd);
            if (g_clients[i].sock_fd >= 0) close(g_clients[i].sock_fd);
        }
        if (g_ready.events >= 0) close(g_ready.events);
        if (g_ready.sock_fd >= 0) close(g_ready.sock_fd);
        for (uint32_t i = 0; i < MAX_PINNED_BLOBS; i++) {
            if (g_pins[i].fd >= 0) close(g_pins[i].fd);
        }
        drop_shaders(&g_taken);
        if (display_receipt >= 0) close(display_receipt);
        if (scanout.fd >= 0 && scanout.generation != gen) {
            close(scanout.fd);
            scanout.fd = -1;
        }
        run_client_worker(sv[1], gen, pipefd[1], offered, shaders);
    }
    if (pipefd[1] >= 0) close(pipefd[1]);
    close(sv[1]);
    if (pid < 0) {
        if (pipefd[0] >= 0) close(pipefd[0]);
        close(sv[0]);
        return false;
    }
    int sndbuf = 65536;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    *worker = (struct worker){.pid = pid, .sock_fd = sv[0], .events = pipefd[0]};
    return true;
}

static void plan_ready_worker(void) {
    if (g_ready_delay_ms >= 0) g_ready_at = deadline_after_ms(g_ready_delay_ms);
}

static void start_ready_worker(int in_fd, int out_fd) {
    g_ready_at = 0;
    /* This also removes the files of programs without a container. */
    struct shader_store *shaders = shader_store_new();
    if (g_ready.pid > 0 || !shaders) return;
    struct worker worker;
    if (!start_worker(&worker, 0, CRANOS_GPU_CLIENT_FLAG_FENCE_READY, shaders, in_fd, out_fd)) return;
    g_ready = worker;
    g_ready_shaders = shaders;
}

static void forget_ready_worker(void) {
    if (g_ready.events >= 0) close(g_ready.events);
    if (g_ready.sock_fd >= 0) close(g_ready.sock_fd);
    g_ready = (struct worker){.sock_fd = -1, .events = -1};
}

/* The worker ends when its socket closes. A worker that stays in the driver keeps its folder. */
static bool end_ready_worker(void) {
    if (g_ready.sock_fd >= 0) close(g_ready.sock_fd);
    g_ready.sock_fd = -1;
    if (!try_reap_pid(g_ready.pid, deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS))) return false;
    forget_ready_worker();
    return true;
}

/* Gives a program to the ready worker. Its folder gets the files of the last start of the container and the ones from
 * CranOS. A start without a container gets only the files from CranOS. `named` tells that the container keeps the
 * folder. */
static bool take_ready_worker(struct worker *worker, uint32_t gen, uint32_t offered, uint64_t container, bool *named) {
    if (g_ready.sock_fd < 0 || !(offered & CRANOS_GPU_CLIENT_FLAG_FENCE_READY)
        || (scanout.fd >= 0 && scanout.generation == gen)) return false;
    struct shader_store *last = shader_store_find(container);
    struct moved_shaders files = {.fd = -1};
    *named = container && !(last && shader_store_in_use(last));
    if (*named && last) read_shaders(container, &files);
    const struct moved_shaders *from = files.len ? &files : NULL;
    if (g_given.len && g_given.container == container && (!container || *named)) {
        if (from) add_shaders(&files, &g_given);
        else from = &g_given;
    }
    uint64_t len = from ? from->len : 0;
    bool sent = send_msg_with_fd_deadline(g_ready.sock_fd, CRANOS_GPU_OP_CLIENT_OPEN, offered, gen, 0, &len, sizeof(len),
                                          len ? from->fd : -1, deadline_after_ms(g_worker_init_timeout_ms));
    drop_shaders(&files);
    if (!sent) {
        (void)end_ready_worker();
        return false;
    }
    *worker = g_ready;
    g_ready = (struct worker){.sock_fd = -1, .events = -1};
    g_ready_shaders->left = true;
    return true;
}

/* The first answer of a worker tells that its renderer works. */
static bool worker_answers(const struct worker *worker, uint32_t gen, struct cranos_gpu_msg_hdr *hdr, uint8_t *resp_buf) {
    return set_nonblocking(worker->sock_fd)
        && recv_msg_deadline(worker->sock_fd, hdr, resp_buf, CRANOS_GPU_MAX_PAYLOAD,
                             deadline_after_ms(g_worker_init_timeout_ms)) == 0
        && hdr->opcode == CRANOS_GPU_OP_CLIENT_OPEN
        && hdr->client_generation == gen
        && hdr->seq == 0
        && hdr->status_or_flags == CRANOS_GPU_OK
        && hdr->payload_len == sizeof(struct cranos_gpu_client_open_resp);
}

/* False when the process stays in the driver. */
static bool drop_worker(const struct worker *worker) {
    if (worker->events >= 0) close(worker->events);
    close(worker->sock_fd);
    return try_reap_pid(worker->pid, monotonic_ns());
}

static bool host_readable(int in_fd, struct host_rx_buf *in_rx, int out_fd, uint8_t *resp_buf) {
    for (;;) {
        if (g_ready_at && monotonic_ns() >= g_ready_at) start_ready_worker(in_fd, out_fd);
        bool have_buffered = in_rx && in_rx->pos < in_rx->len;
        if (!have_buffered && g_use_hypercall && in_fd == g_host_in_fd && in_rx) {
            uint64_t hc_n = hc_gpu_svc_recv(in_rx->buf, sizeof(in_rx->buf), 0);
            if (hc_n != UINT64_MAX && hc_n > 0) {
                in_rx->pos = 0;
                in_rx->len = (size_t)hc_n;
                have_buffered = true;
            }
        }
        struct pollfd fds[1 + CRANOS_GPU_MAX_CLIENTS + ENCODER_COUNT + 1];
        const nfds_t count = sizeof(fds) / sizeof(fds[0]);
        fds[0] = (struct pollfd){
            .fd = (have_buffered || (g_use_hypercall && in_fd == g_host_in_fd)) ? -1 : in_fd,
            .events = POLLIN,
        };
        for (unsigned i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++)
            fds[i + 1] = (struct pollfd){.fd = g_clients[i].events, .events = POLLIN};
        int nv_idx = 1 + CRANOS_GPU_MAX_CLIENTS;
        int card_idx = nv_idx + ENCODER_COUNT;
        int timeout_ms = -1;
        if (g_ready_at) {
            int64_t ns = g_ready_at - monotonic_ns();
            timeout_ms = ns <= 0 ? 0 : (int)((ns + 999999LL) / 1000000LL);
        }
        for (unsigned i = 0; i < ENCODER_COUNT; i++) {
            const struct nvenc_link *nv = g_clients[i].encoder;
            bool busy = nv && nv->worker_op;
            fds[nv_idx + i] = (struct pollfd){.fd = busy ? nv->fd : -1, .events = POLLIN};
            if (!busy) continue;
            int64_t ns = nv->deadline_ns - monotonic_ns();
            int64_t ms = ns <= 0 ? 0 : (ns + 999999LL) / 1000000LL;
            if (timeout_ms < 0 || ms < timeout_ms)
                timeout_ms = ms > 60000 ? 60000 : (int)ms;
        }
        fds[card_idx] = (struct pollfd){
            .fd = card_poll_fd(&g_card),
            .events = POLLIN,
        };
        int card_ms = card_poll_timeout_ms(&g_card);
        if (card_ms >= 0 && (timeout_ms < 0 || card_ms < timeout_ms)) {
            timeout_ms = card_ms;
        }
        if (have_buffered) {
            int rc = poll(fds, count, 0);
            if ((rc > 0 || timeout_ms == 0) && !drain_aux_events(out_fd, resp_buf, fds, nv_idx, card_idx)) return false;
            return true;
        }
        if (g_use_hypercall && in_fd == g_host_in_fd && in_rx) {
            int rc = poll(fds, count, 0);
            if (rc > 0 || timeout_ms == 0) {
                if (!drain_aux_events(out_fd, resp_buf, fds, nv_idx, card_idx)) return false;
                continue;
            }
            if (hc_gpu_svc_recv(NULL, 0, CRANOS_HC_RECV_ARM_WAKE) == 1u) {
                continue;
            }
            fds[0].fd = in_fd;
        }
        int rc = poll(fds, count, timeout_ms);
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0) return false;
        if (!drain_aux_events(out_fd, resp_buf, fds, nv_idx, card_idx)) return false;
        if (fds[0].revents) {
            if (g_use_hypercall && in_fd == g_host_in_fd) {
                drain_wake_bytes(in_fd);
                continue;
            }
            return true;
        }
    }
}

static void reap_workers(int out_fd) {
    int st = 0;
    pid_t dead_pid;
    while ((dead_pid = waitpid(-1, &st, WNOHANG)) > 0) {
        card_reap_pid(&g_card, dead_pid, out_fd);
        if (dead_pid == g_ready.pid) forget_ready_worker();
        for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
            if (g_clients[i].in_use && g_clients[i].pid == dead_pid) {
                struct nvenc_link *nv = g_clients[i].encoder;
                if (nv && nv->worker_op && out_fd >= 0 && !g_clients[i].closed_by_host)
                    (void)send_msg(out_fd, nv->host_op, CRANOS_GPU_ERR_RENDERER,
                                   g_clients[i].generation, nv->host_seq, NULL, 0);
                nvenc_drop_session(&g_clients[i]);
                close_events(&g_clients[i]);
                g_clients[i].dead = true;
                g_clients[i].pid = -1;
                if (g_clients[i].sock_fd >= 0) {
                    close(g_clients[i].sock_fd);
                    g_clients[i].sock_fd = -1;
                }
                if (g_clients[i].quarantined && g_clients[i].closed_by_host) {
                    memset(&g_clients[i], 0, sizeof(g_clients[i]));
                    g_clients[i].events = -1;
                    g_clients[i].sock_fd = -1;
                } else {
                    g_clients[i].quarantined = false;
                }
            }
        }
    }
    release_ready_pins();
}

static void kill_worker_slot(struct client_slot *slot) {
    close_events(slot);
    nvenc_drop_session(slot);
    if (slot->sock_fd >= 0) {
        close(slot->sock_fd);
        slot->sock_fd = -1;
    }
    slot->dead = true;
    if (slot->pid > 0) {
        if (try_reap_pid(slot->pid, monotonic_ns())) {
            slot->pid = -1;
            slot->quarantined = false;
        } else {
            slot->quarantined = true;
        }
    }
    reap_workers(-1);
}

static struct client_slot *find_client(uint32_t gen) {
    if (gen == 0) return NULL;
    for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        if (g_clients[i].in_use && !g_clients[i].closed_by_host && g_clients[i].generation == gen) {
            return &g_clients[i];
        }
    }
    return NULL;
}

static void close_client_slot(struct client_slot *slot) {
    if (!slot->in_use) return;
    nvenc_drop_session(slot);
    close_events(slot);
    slot->closed_by_host = true;
    int64_t close_deadline = deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS);
    if (slot->sock_fd >= 0) {
        if (!slot->dead) {
            (void)send_msg_deadline(slot->sock_fd, CRANOS_GPU_OP_CLIENT_CLOSE, 0,
                                    slot->generation, 0, NULL, 0, close_deadline);
        }
        close(slot->sock_fd);
        slot->sock_fd = -1;
    }
    if (slot->pid > 0) {
        if (!try_reap_pid(slot->pid, close_deadline)) {
            slot->dead = true;
            slot->quarantined = true;
            return;
        }
    }
    memset(slot, 0, sizeof(*slot));
    slot->sock_fd = slot->events = -1;
    release_ready_pins();
}

static void probe_service_caps(struct cranos_gpu_hello_resp *resp, bool self_test_mode) {
    memset(resp, 0, sizeof(*resp));
    resp->max_clients = CRANOS_GPU_MAX_CLIENTS;
    bool has_nvenc_lib = (access("/usr/lib/libnvidia-encode.so.1", R_OK) == 0);
    if (self_test_mode) {
        resp->nvenc_available = has_nvenc_lib ? 1u : 0u;
    } else {
        struct stat st;
        bool has_sock = (g_nvenc_socket_path != NULL
                         && stat(g_nvenc_socket_path, &st) == 0
                         && S_ISSOCK(st.st_mode));
        resp->nvenc_available = (has_nvenc_lib && has_sock) ? 1u : 0u;
    }

    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) return;
    pid_t pid = fork();
    if (pid == 0) {
        if (!take_user(PROBE_USER)) _exit(3);
        prctl(PR_SET_PDEATHSIG, SIGKILL);
        close(sv[0]);
        close_host_fds();
        if (scanout.fd >= 0) close(scanout.fd);
        if (display_receipt >= 0) close(display_receipt);
        if (g_test_hang_probe) {
            for (;;) pause();
        }
        uint32_t info[2] = {0, 0};
        if (init_venus_renderer(&info[0], &info[1], false) == 0) {
            virgl_renderer_cleanup(NULL);
        }
        (void)write_exact_deadline(sv[1], info, sizeof(info), -1);
        close(sv[1]);
        _exit(0);
    }
    close(sv[1]);
    if (pid > 0) {
        int64_t deadline = deadline_after_ms(g_worker_init_timeout_ms);
        if (set_nonblocking(sv[0])) {
            uint32_t info[2] = {0, 0};
            if (read_exact_deadline(sv[0], info, sizeof(info), deadline)) {
                resp->venus_capset_max_ver = info[0];
                resp->venus_capset_max_size = info[1];
            }
        }
        close(sv[0]);
        (void)try_reap_pid(pid, deadline);
        return;
    }
    close(sv[0]);
}

/* Standalone self-test used during Milestone 2b bare-metal GPU-service boot verification. */
static int run_self_test(void) {
    struct cranos_gpu_hello_resp hello;
    probe_service_caps(&hello, true);
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) return 1;
    pid_t pid = fork();
    if (pid < 0) { close(sv[0]); close(sv[1]); return 2; }
    if (pid == 0) {
        close(sv[0]);
        run_client_worker(sv[1], 1u, -1, 0, NULL);
    }
    close(sv[1]);
    int64_t deadline = deadline_after_ms(g_worker_init_timeout_ms);
    uint8_t *buf = (uint8_t *)malloc(CRANOS_GPU_MAX_PAYLOAD);
    if (!buf) { close(sv[0]); (void)try_reap_pid(pid, monotonic_ns()); return 3; }
    struct cranos_gpu_msg_hdr ihdr;
    int rc = 0;
    if (!set_nonblocking(sv[0])
        || recv_msg_deadline(sv[0], &ihdr, buf, CRANOS_GPU_MAX_PAYLOAD, deadline) != 0
        || ihdr.status_or_flags != CRANOS_GPU_OK) {
        rc = 4;
    } else {
        struct cranos_gpu_get_capset_req creq = { .capset_id = CRANOS_GPU_CAPSET_VENUS, .capset_version = 0 };
        struct cranos_gpu_msg_hdr chdr;
        int64_t cdl = deadline_after_ms(g_worker_reply_timeout_ms);
        if (!send_msg_deadline(sv[0], CRANOS_GPU_OP_GET_CAPSET, 0, 1u, 1u, &creq, sizeof(creq), cdl)
            || recv_msg_deadline(sv[0], &chdr, buf, CRANOS_GPU_MAX_PAYLOAD, cdl) != 0
            || chdr.status_or_flags != CRANOS_GPU_OK
            || chdr.payload_len < 8u) {
            rc = 5;
        } else {
            uint32_t wire_ver = 0, vk_ver = 0;
            memcpy(&wire_ver, buf, 4);
            memcpy(&vk_ver, buf + 4, 4);
            printf("CRANOS_GPU_SERVICE_SELFTEST max_clients=%u venus_ver=%u venus_size=%u nvenc=%u wire_ver=%u vk_xml_ver=0x%x\n",
                   hello.max_clients, hello.venus_capset_max_ver, hello.venus_capset_max_size,
                   hello.nvenc_available, wire_ver, vk_ver);
            fflush(stdout);
            if (hello.venus_capset_max_size == 0 || wire_ver == 0) rc = 6;
        }
        (void)send_msg_deadline(sv[0], CRANOS_GPU_OP_CLIENT_CLOSE, 0, 1u, 2u, NULL, 0,
                                deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS));
    }
    close(sv[0]);
    (void)try_reap_pid(pid, deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS));
    free(buf);
    return rc;
}

int main(int argc, char **argv) {
    int in_fd = STDIN_FILENO;
    int out_fd = STDOUT_FILENO;
    const char *device_path = NULL;
    const char *drm_card_path = NULL;
    struct display_inventory displays = {0};
    struct persistent_display_state disp_state = {.drm_fd = -1};
    bool have_displays = false;
    uint32_t hello_display_queries = 0;
    bool self_test = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_path = argv[++i];
        } else if (strcmp(argv[i], "--fd") == 0 && i + 1 < argc) {
            int fd = atoi(argv[++i]);
            in_fd = fd;
            out_fd = fd;
        } else if (strcmp(argv[i], "--init-timeout-ms") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 100) v = 100;
            if (v > 60000) v = 60000;
            g_worker_init_timeout_ms = v;
        } else if (strcmp(argv[i], "--worker-timeout-ms") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 100) v = 100;
            if (v > 60000) v = 60000;
            g_worker_reply_timeout_ms = v;
        } else if (!strcmp(argv[i], "--drm-card") && i + 1 < argc) {
            drm_card_path = argv[++i];
        } else if (!strcmp(argv[i], "--display-inventory") && i + 1 < argc) {
            FILE *file = fopen(argv[++i], "rb");
            have_displays = file && fread(&displays, sizeof(displays), 1, file) == 1 &&
                            fgetc(file) == EOF && !ferror(file) &&
                            !memcmp(displays.tag, DISPLAY_QUERY, 4);
            if (file) fclose(file);
        } else if (strcmp(argv[i], "--display-fd") == 0) {
            uint32_t fd;
            if (i + 3 >= argc || display_connect(&scanout, argv[i + 1], argv[i + 2]) ||
                display_number(argv[i + 3], &fd) || fd < 3 || fd > INT32_MAX ||
                (int)fd == scanout.fd || fcntl(fd, F_SETFD, FD_CLOEXEC) ||
                !set_nonblocking(fd)) return 1;
            display_receipt = (int)fd;
            i += 3;
        } else if (strcmp(argv[i], "--nvenc-socket") == 0 && i + 1 < argc) {
            g_nvenc_socket_path = argv[++i];
        } else if (strcmp(argv[i], "--compute-worker") == 0 && i + 1 < argc) {
            g_card.worker_path = argv[++i];
        } else if (strcmp(argv[i], "--compute-worker-arg") == 0 && i + 1 < argc) {
            if (g_card.worker_argc >= CARD_MAX_WORKER_ARGS) return 1;
            g_card.worker_args[g_card.worker_argc++] = argv[++i];
        } else if (strcmp(argv[i], "--shader-folder") == 0 && i + 1 < argc) {
            g_shader_folder = argv[++i];
        } else if (strcmp(argv[i], "--ready-worker") == 0 && i + 1 < argc) {
            g_ready_delay_ms = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--test-hang-probe") == 0) {
            g_test_hang_probe = true;
        } else if (strcmp(argv[i], "--self-test") == 0) {
            self_test = true;
        }
    }

    signal(SIGPIPE, SIG_IGN);
    for (uint32_t i = 0; i < ENCODER_COUNT; i++) {
        g_clients[i].sock_fd = g_clients[i].events = -1;
    }
    for (unsigned i = 0; i < CRANOS_GPU_HOST_CHANNELS; i++) {
        struct client_slot *slot = &g_clients[CRANOS_GPU_MAX_CLIENTS + i];
        slot->generation = CRANOS_GPU_HOST_BASE + i;
        slot->host = &g_host_pools[i];
    }
    for (uint32_t i = 0; i < MAX_PINNED_BLOBS; i++) {
        g_pins[i].fd = -1;
    }

    if (scanout.fd >= 0 && (self_test || scanout.fd == in_fd || scanout.fd == out_fd ||
                            display_receipt == in_fd || display_receipt == out_fd))
        return 1;
    if (self_test) {
        return run_self_test();
    }

    if (device_path) {
        int fd = open(device_path, O_RDWR | O_NOCTTY | O_CLOEXEC);
        if (fd < 0) {
            fprintf(stderr, "cranos_gpu_service: open(%s): %s\n", device_path, strerror(errno));
            return 1;
        }
        struct termios tio;
        if (tcgetattr(fd, &tio) == 0) {
            cfmakeraw(&tio);
            if (tcsetattr(fd, TCSANOW, &tio) != 0 || tcflush(fd, TCIOFLUSH) != 0) {
                fprintf(stderr, "cranos_gpu_service: failed to configure raw TTY on %s: %s\n",
                        device_path, strerror(errno));
                close(fd);
                return 1;
            }
            struct termios verify;
            if (tcgetattr(fd, &verify) != 0
                || (verify.c_lflag & (ECHO | ICANON | ISIG)) != 0
                || (verify.c_iflag & (IXON | ICRNL)) != 0
                || (verify.c_oflag & OPOST) != 0) {
                fprintf(stderr, "cranos_gpu_service: raw TTY verification failed on %s\n",
                        device_path);
                close(fd);
                return 1;
            }
        } else if (errno != ENOTTY && errno != EINVAL) {
            fprintf(stderr, "cranos_gpu_service: tcgetattr(%s): %s\n",
                    device_path, strerror(errno));
            close(fd);
            return 1;
        }
        in_fd = fd;
        out_fd = fd;
        g_host_in_fd = fd;
        g_host_out_fd = fd;
        if (probe_cranos_hypercall()) {
            g_use_hypercall = true;
            fprintf(stderr, "cranos_gpu_service: using direct VMMCALL transport on %s\n", device_path);
        }
        struct cranos_gpu_hello_resp hello;
        probe_service_caps(&hello, false);
        if (!send_msg(out_fd, CRANOS_GPU_OP_HELLO, CRANOS_GPU_OK, 0, 0, &hello, sizeof(hello))) {
            fprintf(stderr, "cranos_gpu_service: failed to send initial OP_HELLO on %s\n", device_path);
            close(fd);
            return 1;
        }
    }

    /* The first instance after a power-on waits for the disk, so the first worker does not wait for a program. */
    if (g_ready_delay_ms >= 0) g_ready_at = monotonic_ns();
    uint8_t *req_buf = (uint8_t *)malloc(CRANOS_GPU_MAX_PAYLOAD);
    uint8_t *resp_buf = (uint8_t *)malloc(CRANOS_GPU_MAX_PAYLOAD);
    struct host_rx_buf *in_rx = (struct host_rx_buf *)calloc(1, sizeof(*in_rx));
    if (!req_buf || !resp_buf || !in_rx) return 2;
    if (g_use_hypercall) {
        memset(in_rx->buf, 0, sizeof(in_rx->buf));
    }

    struct cranos_gpu_msg_hdr hdr;
    while (host_readable(in_fd, in_rx, out_fd, resp_buf) &&
           recv_host_msg(in_fd, in_rx, &hdr, req_buf, CRANOS_GPU_MAX_PAYLOAD) == 0) {
        reap_workers(out_fd);

        bool host = hdr.client_generation >= CRANOS_GPU_HOST_BASE;
        bool card_gen = hdr.client_generation == CRANOS_GPU_HOST_CARD_GEN;
        bool card_op = hdr.opcode == CRANOS_GPU_OP_CARD_OPEN
                    || hdr.opcode == CRANOS_GPU_OP_CARD_TAKE
                    || hdr.opcode == CRANOS_GPU_OP_CARD_GIVE
                    || hdr.opcode == CRANOS_GPU_OP_CARD_CLOSE;
        bool pixels = hdr.opcode == CRANOS_GPU_OP_ALLOC_HOST_SLOT
                   || hdr.opcode == CRANOS_GPU_OP_ENCODE_HOST_SLOT
                   || hdr.opcode == CRANOS_GPU_OP_FREE_HOST_SLOT;
        bool session = hdr.opcode == CRANOS_GPU_OP_NVENC_INIT
                    || hdr.opcode == CRANOS_GPU_OP_NVENC_READ_CHUNK
                    || hdr.opcode == CRANOS_GPU_OP_NVENC_SHUTDOWN;
        if ((host && ((!pixels && !session) || !hdr.seq || hdr.status_or_flags))
            || (!host && pixels)
            || (card_gen && (!card_op || !hdr.seq || hdr.status_or_flags))
            || (!card_gen && card_op)) {
            if (!send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                          hdr.client_generation, hdr.seq, NULL, 0)) break;
            continue;
        }
        if (card_gen) {
            if (!card_handle_msg(&g_card, out_fd, &hdr, req_buf, resp_buf)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_HELLO) {
            struct cranos_gpu_hello_resp hello;
            probe_service_caps(&hello, false);
            // Old hosts and unsolicited startup notifications always get
            // the original 16 bytes. Only a host query can request the tail.
            size_t size = sizeof(hello);
            memcpy(resp_buf, &hello, size);
            if (!hdr.client_generation && hdr.seq && !hdr.status_or_flags &&
                hdr.payload_len == 4 && !memcmp(req_buf, DISPLAY_QUERY, 4)) {
                bool refresh_live = (hello_display_queries++ > 0) || !have_displays;
                if (!refresh_live && have_displays) {
                    for (unsigned i = 0; i < displays.outputs && i < DISPLAY_OUTPUTS; ++i) {
                        if (displays.items[i].connection == 1 && displays.items[i].modes == 0) {
                            refresh_live = true;
                            break;
                        }
                    }
                }
                if (refresh_live && drm_card_path) {
                    if (disp_state.drm_fd >= 0) {
                        if (modeset_inventory(disp_state.drm_fd, &displays) == 0)
                            have_displays = true;
                    } else {
                        const char *card = strrchr(drm_card_path, '/');
                        card = card ? card + 1 : drm_card_path;
                        struct display_inventory fresh = {0};
                        if (strncmp(card, "card", 4) == 0 &&
                            inventory_sysfs_refresh(card, &fresh) == 0 &&
                            fresh.outputs > 0) {
                            displays = fresh;
                            have_displays = true;
                        }
                    }
                }
                if (have_displays) {
                    memcpy(resp_buf + size, &displays, sizeof(displays));
                    size += sizeof(displays);
                }
            }
            if (!send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, 0, hdr.seq, resp_buf, size)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_GPU_TELEMETRY) {
            uint32_t status = CRANOS_GPU_ERR_INVALID;
            struct cranos_gpu_telemetry_resp telem;
            size_t out_len = 0;
            if (!hdr.client_generation && hdr.seq && !hdr.status_or_flags && !hdr.payload_len) {
                memset(&telem, 0, sizeof(telem));
                status = gpu_telemetry_query(&g_telemetry, &telem);
                if (status == CRANOS_GPU_OK) {
                    out_len = sizeof(telem);
                }
            }
            if (!send_msg(out_fd, hdr.opcode, status, hdr.client_generation, hdr.seq,
                          out_len ? &telem : NULL, out_len)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_DISPLAY_SET_MODE) {
            uint32_t status = CRANOS_GPU_ERR_INVALID;
            size_t out_len = 0;
            if (!hdr.client_generation && hdr.seq && !hdr.status_or_flags &&
                hdr.payload_len == sizeof(struct cranos_gpu_display_set_mode_req)) {
                struct cranos_gpu_display_set_mode_req mreq;
                memcpy(&mreq, req_buf, sizeof(mreq));
                if (!drm_card_path) {
                    status = CRANOS_GPU_ERR_UNSUPPORTED;
                } else {
                    status = display_apply_mode(&disp_state, drm_card_path, &mreq,
                                                &displays, &have_displays);
                    if (status == CRANOS_GPU_OK && have_displays) {
                        memcpy(resp_buf, &displays, sizeof(displays));
                        out_len = sizeof(displays);
                    }
                }
            }
            if (!send_msg(out_fd, hdr.opcode, status, 0, hdr.seq,
                          out_len ? resp_buf : NULL, out_len)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_DISPLAY_SCANOUT_SETUP) {
            uint32_t status = CRANOS_GPU_ERR_INVALID;
            size_t out_len = 0;
            if (!hdr.client_generation && hdr.seq && !hdr.status_or_flags &&
                hdr.payload_len == sizeof(struct cranos_gpu_display_scanout_setup_req)) {
                struct cranos_gpu_display_scanout_setup_req sreq;
                memcpy(&sreq, req_buf, sizeof(sreq));
                status = display_scanout_setup(&disp_state, &sreq, resp_buf, &out_len);
            }
            if (!send_msg(out_fd, hdr.opcode, status, 0, hdr.seq,
                          out_len ? resp_buf : NULL, out_len)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_DISPLAY_SCANOUT_BLIT) {
            uint32_t status = CRANOS_GPU_ERR_INVALID;
            if (!hdr.client_generation && hdr.seq && !hdr.status_or_flags && !hdr.payload_len) {
                status = display_scanout_blit(&disp_state);
            }
            if (!send_msg(out_fd, hdr.opcode, status, 0, hdr.seq, NULL, 0)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_RENDERER_DRAIN) {
            // Only a service-wide terminal request can acknowledge the last
            // renderer exit. Never force an unpin or stop a sibling to reply.
            uint32_t status = CRANOS_GPU_OK;
            if (hdr.client_generation || hdr.payload_len || hdr.status_or_flags || !hdr.seq) {
                status = CRANOS_GPU_ERR_INVALID;
            } else {
                for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; ++i) {
                    if (g_clients[i].in_use) status = CRANOS_GPU_ERR_RENDERER;
                }
                for (unsigned i = CRANOS_GPU_MAX_CLIENTS; i < ENCODER_COUNT; i++) {
                    if (g_clients[i].encoder || host_pool_busy(g_clients[i].host))
                        status = CRANOS_GPU_ERR_RENDERER;
                }
                for (uint32_t i = 0; i < MAX_PINNED_BLOBS; ++i) {
                    if (g_pins[i].in_use) status = CRANOS_GPU_ERR_RENDERER;
                }
                if (card_busy(&g_card)) status = CRANOS_GPU_ERR_RENDERER;
                if (status == CRANOS_GPU_OK && !end_ready_worker()) status = CRANOS_GPU_ERR_RENDERER;
                if (status == CRANOS_GPU_OK && (!nvenc_drain_complete() || !display_drained())) {
                    status = CRANOS_GPU_ERR_RENDERER;
                }
                if (status == CRANOS_GPU_OK) {
                    gpu_telemetry_cleanup(&g_telemetry);
                }
            }
            if (!send_msg(out_fd, hdr.opcode, status, hdr.client_generation, hdr.seq, NULL, 0)
                || status == CRANOS_GPU_OK) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_CONFIRM_REVOCATION) {
            if (hdr.payload_len != sizeof(struct cranos_gpu_confirm_revocation_req)) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            struct cranos_gpu_confirm_revocation_req req;
            memcpy(&req, req_buf, sizeof(req));
            struct pinned_blob *pin = find_pin(hdr.client_generation, req.pin_id);
            if (!pin) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            pin->host_revocation_confirmed = true;
            release_ready_pins();
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_SHADERS_GIVE) {
            send_msg(out_fd, hdr.opcode, give_shaders(req_buf, hdr.payload_len), hdr.client_generation, hdr.seq,
                     NULL, 0);
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_SHADERS_TAKE) {
            size_t len = take_shaders(req_buf, hdr.payload_len, resp_buf);
            send_msg(out_fd, hdr.opcode, len ? CRANOS_GPU_OK : CRANOS_GPU_ERR_INVALID, hdr.client_generation,
                     hdr.seq, resp_buf, len);
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_CLIENT_OPEN) {
            uint32_t gen = hdr.client_generation;
            if (gen == 0 || gen <= g_highest_generation) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_DUPLICATE, gen, hdr.seq, NULL, 0);
                continue;
            }
            struct client_slot *free_slot = NULL;
            for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
                if (!g_clients[i].in_use) {
                    free_slot = &g_clients[i];
                    break;
                }
            }
            if (!free_slot) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_CAPACITY, gen, hdr.seq, NULL, 0);
                continue;
            }
            struct cranos_gpu_client_open_req open_req = {0};
            if (hdr.payload_len == sizeof(open_req)) memcpy(&open_req, req_buf, sizeof(open_req));
            uint64_t container = open_req.container;
            struct shader_store *shaders = NULL, *last = NULL;
            struct worker worker;
            struct cranos_gpu_msg_hdr init_hdr;
            bool named = false;
            bool ready = take_ready_worker(&worker, gen, hdr.status_or_flags, container, &named);
            plan_ready_worker();
            if (ready) {
                shaders = g_ready_shaders;
                if (named) last = shader_store_find(container);
                if (!worker_answers(&worker, gen, &init_hdr, resp_buf)) {
                    /* A process that stays in the driver keeps the folder. */
                    shaders->broken = !drop_worker(&worker);
                    ready = false;
                }
            }
            bool ok_open = ready;
            if (!ready) {
                bool given = !container && !g_given.container && g_given.len;
                shaders = given ? shader_store_new() : shader_store_open(container);
                if (given && shaders) shaders->left = true;
                named = container && shaders;
                if (!start_worker(&worker, gen, hdr.status_or_flags, shaders, in_fd, out_fd)) {
                    send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, gen, hdr.seq, NULL, 0);
                    continue;
                }
                if (scanout.fd >= 0 && scanout.generation == gen) {
                    close(scanout.fd);
                    scanout.fd = -1;
                }
                ok_open = worker_answers(&worker, gen, &init_hdr, resp_buf);
            }
            if ((named || !container) && g_given.container == container) drop_shaders(&g_given);
            if (!ok_open) {
                g_highest_generation = gen;
                if (!drop_worker(&worker)) {
                    free_slot->in_use = true;
                    free_slot->dead = true;
                    free_slot->quarantined = true;
                    free_slot->closed_by_host = true;
                    free_slot->generation = gen;
                    free_slot->pid = worker.pid;
                    free_slot->sock_fd = -1;
                    free_slot->shaders = shaders;
                }
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, gen, hdr.seq, NULL, 0);
                continue;
            }
            g_highest_generation = gen;
            free_slot->in_use = true;
            free_slot->dead = false;
            free_slot->quarantined = false;
            free_slot->closed_by_host = false;
            free_slot->generation = gen;
            free_slot->pid = worker.pid;
            free_slot->sock_fd = worker.sock_fd;
            free_slot->events = worker.events;
            free_slot->shaders = shaders;
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, gen, hdr.seq, resp_buf, init_hdr.payload_len);
            if (ready && named) {
                /* The files moved to the folder of this worker. */
                if (last) {
                    last->container = 0;
                    last->left = true;
                }
                shaders->left = false;
                shader_store_name(shaders, container);
            }
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_CLIENT_CLOSE) {
            struct client_slot *slot = find_client(hdr.client_generation);
            if (!slot) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_UNKNOWN_CLIENT,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            close_client_slot(slot);
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, hdr.client_generation, hdr.seq, NULL, 0);
            /* The next program often starts right after this end, so a planned worker keeps its time. With a ready worker
             * the plan only removes the files of this program, see start_ready_worker. */
            if (!g_ready_at) plan_ready_worker();
            continue;
        }

        struct client_slot *slot = host
            ? &g_clients[CRANOS_GPU_MAX_CLIENTS + (hdr.client_generation - CRANOS_GPU_HOST_BASE)]
            : find_client(hdr.client_generation);
        if (!slot) {
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_UNKNOWN_CLIENT,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }
        if (!host && (slot->dead || slot->sock_fd < 0)) {
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }

        /* A program that opens one more context still starts. */
        if (hdr.opcode == CRANOS_GPU_OP_CTX_CREATE && g_ready_at) plan_ready_worker();

        struct nvenc_link *nv = slot->encoder;
        if (hdr.opcode == CRANOS_GPU_OP_ALLOC_HOST_SLOT ||
            hdr.opcode == CRANOS_GPU_OP_FREE_HOST_SLOT) {
            if (!host_control(slot, out_fd, &hdr, req_buf)) break;
            continue;
        }
        if (hdr.opcode == CRANOS_GPU_OP_NVENC_INIT) {
            if (hdr.payload_len != sizeof(struct cranos_gpu_nvenc_init_req)) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            if (!g_nvenc_socket_path) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            if (nv || (host && host_pool_busy(slot->host))) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_DUPLICATE,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            int64_t nv_deadline = deadline_after_ms(g_worker_reply_timeout_ms);
            int nfd = nvenc_connect_deadline(g_nvenc_socket_path, nv_deadline);
            if (nfd < 0) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            slot->encoder = calloc(1, sizeof(*nv));
            if (!slot->encoder) {
                close(nfd);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_CAPACITY,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            slot->encoder->fd = nfd;
            struct cranos_gpu_nvenc_init_req init;
            memcpy(&init, req_buf, sizeof(init));
            slot->encoder->width = init.width;
            slot->encoder->height = init.height;
            if (!nvenc_begin(slot, out_fd, hdr.opcode, hdr.seq, CRANOS_NVENC_OP_INIT,
                             req_buf, hdr.payload_len, -1)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_NVENC_SHUTDOWN) {
            bool can_cancel = nv && ((nv->worker_op == CRANOS_NVENC_OP_ENCODE_SLOT
                               && nv->host_op == CRANOS_GPU_OP_NVENC_ENCODE_SLOT)
                               || (nv->worker_op == CRANOS_NVENC_OP_ENCODE_SHM_SLOT
                               && nv->host_op == CRANOS_GPU_OP_ENCODE_HOST_SLOT));
            if (hdr.payload_len || !nv || (nv->worker_op && !can_cancel)) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
            } else if (can_cancel) {
                nv->host_op = hdr.opcode;
                nv->host_seq = hdr.seq;
            } else if (!nvenc_begin(slot, out_fd, hdr.opcode, hdr.seq,
                                    CRANOS_NVENC_OP_CLOSE_SESSION, NULL, 0, -1)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_NVENC_UNBIND_SLOT) {
            if (hdr.payload_len != sizeof(struct cranos_gpu_nvenc_unbind_req)
                || !nv || nv->worker_op) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            struct cranos_gpu_nvenc_unbind_req ureq;
            memcpy(&ureq, req_buf, sizeof(ureq));
            if (ureq.reserved != 0 || ureq.slot_id >= CRANOS_NVENC_MAX_SLOTS) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            struct cranos_nvenc_unregister_slot_req nv_req = {
                .slot_id = ureq.slot_id,
                .reserved = 0,
            };
            if (!nvenc_begin(slot, out_fd, hdr.opcode, hdr.seq, CRANOS_NVENC_OP_UNREGISTER_SLOT,
                             &nv_req, sizeof(nv_req), -1)) break;
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_NVENC_READ_CHUNK) {
            if (hdr.payload_len != sizeof(struct cranos_gpu_nvenc_chunk_req)
                || !nv || nv->worker_op
                || !nv->cached_length) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            struct cranos_gpu_nvenc_chunk_req creq;
            memcpy(&creq, req_buf, sizeof(creq));
            if (creq.frame_index != nv->frame_index
                || creq.max_len == 0 || creq.offset >= nv->cached_length) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            uint32_t rem = nv->cached_length - creq.offset;
            uint32_t take = rem;
            if (take > creq.max_len) take = creq.max_len;
            if (take > CRANOS_GPU_MAX_PAYLOAD) take = CRANOS_GPU_MAX_PAYLOAD;
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, hdr.client_generation, hdr.seq,
                     nv->payload + sizeof(struct cranos_nvenc_encode_resp) + creq.offset, take);
            continue;
        }

        if (hdr.opcode == CRANOS_GPU_OP_NVENC_ENCODE_SLOT ||
            hdr.opcode == CRANOS_GPU_OP_ENCODE_HOST_SLOT) {
            struct cranos_gpu_host_encode_req req = {0};
            size_t size = host ? sizeof(req) : sizeof(req.frame);
            if (hdr.payload_len != size || !nv || nv->worker_op) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            memcpy(&req, req_buf, size);
            struct cranos_gpu_nvenc_encode_req ereq = req.frame;
            if (ereq.slot_id >= CRANOS_NVENC_MAX_SLOTS
                || (host && !host_slot_matches(slot->host, ereq.slot_id, req.slot_generation))
                || (ereq.flags & ~CRANOS_NVENC_FLAG_FORCE_IDR) != 0) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            size_t rx_cap = sizeof(struct cranos_nvenc_encode_resp) + CRANOS_NVENC_MAX_BITSTREAM;
            if (!nv->payload) {
                nv->payload = (uint8_t *)malloc(rx_cap);
                if (!nv->payload) {
                    send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_CAPACITY,
                             hdr.client_generation, hdr.seq, NULL, 0);
                    continue;
                }
            }
            nv->cached_length = 0;
            nv->frame_index = ereq.frame_index;
            struct cranos_nvenc_encode_slot_req nv_req = {
                .slot_id = ereq.slot_id,
                .flags = ereq.flags,
                .frame_index = ereq.frame_index,
            };
            uint16_t op = host ? CRANOS_NVENC_OP_ENCODE_SHM_SLOT : CRANOS_NVENC_OP_ENCODE_SLOT;
            if (!nvenc_begin(slot, out_fd, hdr.opcode, hdr.seq, op,
                             &nv_req, sizeof(nv_req), -1)) break;
            continue;
        }

        struct cranos_gpu_nvenc_bind_req bind_req;
        memset(&bind_req, 0, sizeof(bind_req));
        bool is_nvenc_bind = (hdr.opcode == CRANOS_GPU_OP_NVENC_BIND_RESOURCE);
        if (is_nvenc_bind) {
            if (hdr.payload_len != sizeof(bind_req)
                || !nv || nv->worker_op) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            memcpy(&bind_req, req_buf, sizeof(bind_req));
            if (bind_req.reserved != 0 || bind_req.slot_id >= CRANOS_NVENC_MAX_SLOTS
                || bind_req.mem_size == 0 || bind_req.offset >= bind_req.mem_size) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
        }

        struct cranos_gpu_map_blob_req map_req;
        memset(&map_req, 0, sizeof(map_req));
        bool is_map_blob = (hdr.opcode == CRANOS_GPU_OP_MAP_BLOB);
        if (is_map_blob) {
            if (hdr.payload_len != sizeof(map_req)) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            memcpy(&map_req, req_buf, sizeof(map_req));
            if (map_req.reserved != 0 || map_req.pin_id == 0 || pin_id_exists(map_req.pin_id)) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_DUPLICATE,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            if (!alloc_pin_slot()) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_CAPACITY,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
        }

        int64_t req_deadline = deadline_after_ms(g_worker_reply_timeout_ms);
        if (!send_msg_deadline(slot->sock_fd, hdr.opcode, hdr.status_or_flags,
                               hdr.client_generation, hdr.seq, req_buf, hdr.payload_len,
                               req_deadline)) {
            kill_worker_slot(slot);
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }
        struct cranos_gpu_msg_hdr whdr;
        int received_fd = -1;
        int rrc = recv_msg_with_fd_deadline(slot->sock_fd, &whdr, resp_buf, CRANOS_GPU_MAX_PAYLOAD,
                                            (is_map_blob || is_nvenc_bind) ? &received_fd : NULL,
                                            req_deadline);
        if (rrc != 0
            || whdr.opcode != hdr.opcode
            || whdr.seq != hdr.seq
            || whdr.client_generation != hdr.client_generation) {
            if (received_fd >= 0) close(received_fd);
            kill_worker_slot(slot);
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }

        if (is_map_blob && whdr.status_or_flags == CRANOS_GPU_OK) {
            if (whdr.payload_len != sizeof(struct cranos_gpu_map_blob_resp) || received_fd < 0) {
                if (received_fd >= 0) close(received_fd);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            struct cranos_gpu_map_blob_resp mresp;
            memcpy(&mresp, resp_buf, sizeof(mresp));
            uint32_t fd_type = mresp.pfn_run_count;
            if (mresp.mapped_size == 0 || (mresp.mapped_size & 4095u) != 0) {
                close(received_fd);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            void *smap = mmap(NULL, (size_t)mresp.mapped_size, PROT_READ | PROT_WRITE,
                              MAP_SHARED, received_fd, 0);
            if (smap == MAP_FAILED) {
                close(received_fd);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            bool mlocked = false;
            if (fd_type == VIRGL_RENDERER_BLOB_FD_TYPE_SHM && geteuid() == 0) {
                mlocked = (mlock(smap, (size_t)mresp.mapped_size) == 0);
            }
            struct cranos_gpu_pfn_run *runs =
                (struct cranos_gpu_pfn_run *)(resp_buf + sizeof(struct cranos_gpu_map_blob_resp));
            uint32_t run_count = 0;
            if (fd_type == VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF) {
                /* Always route privileged DMA-BUFs through /dev/cranos_pfnmap after read-faulting
                 * so exporter/VMA/special-page/PAT checks are never bypassed via /proc/self/pagemap. */
                read_fault_pages(smap, mresp.mapped_size);
                if (geteuid() == 0) {
                    uint32_t hw_cache_mode = CRANOS_PFNMAP_CACHE_UNKNOWN;
                    run_count = collect_dmabuf_pfnmap_runs(received_fd, smap, mresp.mapped_size,
                                                           runs, MAX_PFN_RUNS, &hw_cache_mode);
                    if (run_count > 0) {
                        /* Match the exact x86 PAT wire cache class from hardware PTEs so app-guest
                         * NPT never creates a PAT alias. Mode 2 is the uncached wire class (PAT
                         * UC/UC-, matching Linux virtgpu_vram.c). Reject unknown renderer mode 0
                         * and any cached (WB) vs non-cached (UC/WC) mismatch fail-closed. */
                        uint32_t renderer_cache = mresp.map_info & 0x0Fu;
                        bool cache_ok = false;
                        if (renderer_cache == CRANOS_PFNMAP_CACHE_WB) {
                            cache_ok = (hw_cache_mode == CRANOS_PFNMAP_CACHE_WB);
                        } else if (renderer_cache == CRANOS_PFNMAP_CACHE_UC
                                   || renderer_cache == CRANOS_PFNMAP_CACHE_WC) {
                            cache_ok = (hw_cache_mode == CRANOS_PFNMAP_CACHE_UC
                                        || hw_cache_mode == CRANOS_PFNMAP_CACHE_WC);
                        }
                        if (!cache_ok) {
                            fprintf(stderr,
                                    "cranos_gpu_service: DMABUF cache mode mismatch res=%u renderer=%u hw=%u\n",
                                    map_req.res_handle, renderer_cache, hw_cache_mode);
                            run_count = 0;
                        } else {
                            mresp.map_info = (mresp.map_info & ~0x0Fu) | hw_cache_mode;
                        }
                    }
                }
            } else {
                /* Reserve /proc/self/pagemap strictly for SHM (memfd) mappings. */
                run_count = collect_supervisor_pfn_runs(smap, mresp.mapped_size, runs, MAX_PFN_RUNS);
            }
            if (geteuid() == 0 && run_count == 0) {
                /* Inside the privileged GPU-service VM, pagemap MUST yield complete PFN runs;
                 * fail closed without leaking a pin slot if a blob cannot be translated. */
                fprintf(stderr, "cranos_gpu_service: map_blob failed res=%u fd_type=%u size=0x%llx\n",
                        map_req.res_handle, fd_type, (unsigned long long)mresp.mapped_size);
                if (mlocked) (void)munlock(smap, (size_t)mresp.mapped_size);
                munmap(smap, (size_t)mresp.mapped_size);
                close(received_fd);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }

            struct pinned_blob *pin = alloc_pin_slot();
            if (!pin) {
                if (mlocked) (void)munlock(smap, (size_t)mresp.mapped_size);
                munmap(smap, (size_t)mresp.mapped_size);
                close(received_fd);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_CAPACITY,
                         hdr.client_generation, hdr.seq, NULL, 0);
                continue;
            }
            pin->in_use = true;
            pin->host_revocation_confirmed = false;
            pin->mlocked = mlocked;
            pin->client_generation = hdr.client_generation;
            pin->res_handle = map_req.res_handle;
            pin->fd_type = fd_type;
            pin->pin_id = map_req.pin_id;
            pin->fd = received_fd;
            pin->map_ptr = smap;
            pin->map_size = mresp.mapped_size;

            mresp.pfn_run_count = run_count;
            memcpy(resp_buf, &mresp, sizeof(mresp));
            uint32_t total = (uint32_t)(sizeof(mresp) + (size_t)run_count * sizeof(struct cranos_gpu_pfn_run));
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, hdr.client_generation, hdr.seq, resp_buf, total);
            continue;
        }
        if (is_nvenc_bind) {
            if (whdr.status_or_flags != CRANOS_GPU_OK) {
                if (received_fd >= 0) close(received_fd);
                if (!nvenc_reply_status(slot, out_fd, hdr.opcode, whdr.status_or_flags,
                                        hdr.seq)) break;
                continue;
            }
            uint32_t nvenc_fd_type = 0;
            if (received_fd < 0 || whdr.payload_len != sizeof(nvenc_fd_type)) {
                if (received_fd >= 0) close(received_fd);
                if (!nvenc_reply_status(slot, out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER,
                                        hdr.seq)) break;
                continue;
            }
            memcpy(&nvenc_fd_type, resp_buf, sizeof(nvenc_fd_type));
            uint16_t reg_op = 0;
            if (nvenc_fd_type == CRANOS_NVENC_FD_OPAQUE) {
                reg_op = CRANOS_NVENC_OP_REGISTER_SLOT;
            } else if (nvenc_fd_type == CRANOS_NVENC_FD_DMABUF) {
                reg_op = CRANOS_NVENC_OP_REGISTER_DMABUF_SLOT;
            } else {
                close(received_fd);
                if (!nvenc_reply_status(slot, out_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED,
                                        hdr.seq)) break;
                continue;
            }
            struct cranos_nvenc_register_slot_req nv_req = {
                .slot_id = bind_req.slot_id,
                .pitch = bind_req.pitch,
                .mem_size = bind_req.mem_size,
                .offset = bind_req.offset,
            };
            bool ok = nvenc_begin(slot, out_fd, hdr.opcode, hdr.seq, reg_op,
                                  &nv_req, sizeof(nv_req), received_fd);
            close(received_fd);
            if (!ok) break;
            continue;
        }
        if (received_fd >= 0) close(received_fd);

        send_msg(out_fd, hdr.opcode, whdr.status_or_flags,
                 hdr.client_generation, hdr.seq, resp_buf, whdr.payload_len);
    }

    for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        close_client_slot(&g_clients[i]);
    }
    for (unsigned i = CRANOS_GPU_MAX_CLIENTS; i < ENCODER_COUNT; i++) {
        nvenc_drop_session(&g_clients[i]);
        for (unsigned j = 0; j < CRANOS_GPU_HOST_SLOTS; j++)
            host_slot_release(&g_clients[i].host->slots[j]);
    }
    for (uint32_t i = 0; i < MAX_PINNED_BLOBS; i++) {
        release_pin_entry(&g_pins[i]);
    }
    gpu_telemetry_cleanup(&g_telemetry);
    card_cleanup(&g_card);
    display_modeset_cleanup(&disp_state);
    free(req_buf);
    free(resp_buf);
    free(in_rx);
    free(g_tx_coalesce_buf);
    g_tx_coalesce_buf = NULL;
    return 0;
}
