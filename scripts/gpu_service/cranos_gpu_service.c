/* On-demand Linux GPU-service micro-VM daemon for CranOS (Option A).
 *
 * Architecture:
 * - Supervisor owns the framed control channel (`--device /dev/hvc0` or `--fd N` / stdio)
 *   and tracks up to CRANOS_GPU_MAX_CLIENTS mutually isolated app guests keyed by monotonic,
 *   non-reusable `client_generation` grants.
 * - Each `CLIENT_OPEN` forks an isolated per-client worker process running headless Venus
 *   `virglrenderer` (`VIRGL_RENDERER_VENUS | VIRGL_RENDERER_NO_VIRGL |
 *   VIRGL_RENDERER_USE_EXTERNAL_BLOB | VIRGL_RENDERER_RENDER_SERVER`) backed by the RTX 2070.
 * - If one app guest triggers a fatal GPU/Vulkan/worker crash, only that client's forked worker
 *   exits; sibling app guests keep their own isolated workers and Vulkan state untouched.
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
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <virgl/virglrenderer.h>

#include "protocol.h"

#define MAX_FENCE_QUEUE          256u
#define MAX_PFN_RUNS             1024u
#define WORKER_INIT_TIMEOUT_MS   10000
#define WORKER_REPLY_TIMEOUT_MS  5000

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

static bool read_exact_timeout(int fd, void *buf, size_t len, int timeout_ms) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        if (timeout_ms >= 0) {
            struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
            int pr = poll(&pfd, 1, timeout_ms);
            if (pr < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (pr == 0) return false; /* timed out */
        }
        ssize_t n = read(fd, p + got, len - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        got += (size_t)n;
    }
    return true;
}

static bool read_exact(int fd, void *buf, size_t len) {
    return read_exact_timeout(fd, buf, len, -1);
}

static bool write_exact(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = write(fd, p + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool send_msg(int fd, uint16_t opcode, uint32_t status, uint32_t client_gen,
                     uint64_t seq, const void *payload, uint32_t payload_len) {
    if (payload_len > CRANOS_GPU_MAX_PAYLOAD) return false;
    struct cranos_gpu_msg_hdr hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = CRANOS_GPU_MAGIC;
    hdr.version = CRANOS_GPU_PROTO_VERSION;
    hdr.opcode = opcode;
    hdr.status_or_flags = status;
    hdr.payload_len = payload_len;
    hdr.client_generation = client_gen;
    hdr.seq = seq;
    if (!write_exact(fd, &hdr, sizeof(hdr))) return false;
    if (payload_len > 0 && !write_exact(fd, payload, payload_len)) return false;
    return true;
}

static int recv_msg_timeout(int fd, struct cranos_gpu_msg_hdr *hdr,
                            uint8_t *payload_buf, size_t buf_cap, int timeout_ms) {
    if (!read_exact_timeout(fd, hdr, sizeof(*hdr), timeout_ms)) return -1;
    if (hdr->magic != CRANOS_GPU_MAGIC || hdr->version != CRANOS_GPU_PROTO_VERSION) return -2;
    if (hdr->payload_len > CRANOS_GPU_MAX_PAYLOAD || hdr->payload_len > buf_cap) return -2;
    if (hdr->payload_len > 0
        && !read_exact_timeout(fd, payload_buf, hdr->payload_len, timeout_ms)) {
        return -1;
    }
    return 0;
}

static int recv_msg(int fd, struct cranos_gpu_msg_hdr *hdr, uint8_t *payload_buf, size_t buf_cap) {
    return recv_msg_timeout(fd, hdr, payload_buf, buf_cap, -1);
}

static uint32_t collect_pfn_runs(const void *ptr, uint64_t size,
                                 struct cranos_gpu_pfn_run *runs, uint32_t max_runs) {
    int pfd = open("/proc/self/pagemap", O_RDONLY);
    if (pfd < 0) return 0;
    uint64_t va = (uint64_t)(uintptr_t)ptr;
    uint64_t pages = size / 4096u;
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
            /* Unprivileged pagemap masks PFNs to 0; report 0 runs cleanly. */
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

static int init_venus_renderer(uint32_t *out_ver, uint32_t *out_size) {
    static struct virgl_renderer_callbacks cb;
    memset(&cb, 0, sizeof(cb));
    cb.version = 3;
    cb.write_fence = cb_write_fence;
    cb.write_context_fence = cb_write_context_fence;

    int flags = VIRGL_RENDERER_VENUS | VIRGL_RENDERER_NO_VIRGL
              | VIRGL_RENDERER_USE_EXTERNAL_BLOB | VIRGL_RENDERER_RENDER_SERVER;
    int rc = virgl_renderer_init(NULL, flags, &cb);
    if (rc != 0) return rc;

    uint32_t max_ver = 0, max_size = 0;
    virgl_renderer_get_cap_set(CRANOS_GPU_CAPSET_VENUS, &max_ver, &max_size);
    if (out_ver) *out_ver = max_ver;
    if (out_size) *out_size = max_size;
    return 0;
}

static void run_client_worker(int sock_fd, uint32_t client_gen) {
    prctl(PR_SET_PDEATHSIG, SIGKILL);
    signal(SIGPIPE, SIG_IGN);

    uint32_t max_ver = 0, max_size = 0;
    int rc = init_venus_renderer(&max_ver, &max_size);
    struct cranos_gpu_client_open_resp init_resp;
    memset(&init_resp, 0, sizeof(init_resp));
    init_resp.worker_pid = (uint32_t)getpid();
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

    struct cranos_gpu_msg_hdr hdr;
    while (recv_msg(sock_fd, &hdr, req_buf, CRANOS_GPU_MAX_PAYLOAD) == 0) {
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
            virgl_renderer_context_destroy(req.ctx_id);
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
            int src = virgl_renderer_submit_cmd(req_buf + sizeof(req), (int)req.ctx_id, (int)req.ndw);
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
            uint32_t map_info = 0;
            (void)virgl_renderer_resource_get_map_info(req.res_handle, &map_info);
            struct cranos_gpu_create_blob_resp resp = { .map_info = map_info, .reserved = 0 };
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, &resp, sizeof(resp));
            break;
        }

        case CRANOS_GPU_OP_MAP_BLOB: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_resource_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_resource_req req;
            memcpy(&req, req_buf, sizeof(req));
            void *map_ptr = NULL;
            uint64_t map_size = 0;
            int mrc = virgl_renderer_resource_map(req.res_handle, &map_ptr, &map_size);
            if (mrc != 0 || !map_ptr || map_size == 0
                || (map_size & 4095u) != 0 || ((uintptr_t)map_ptr & 4095u) != 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            uint32_t map_info = 0;
            (void)virgl_renderer_resource_get_map_info(req.res_handle, &map_info);
            struct cranos_gpu_pfn_run *runs =
                (struct cranos_gpu_pfn_run *)(resp_buf + sizeof(struct cranos_gpu_map_blob_resp));
            uint32_t run_count = collect_pfn_runs(map_ptr, map_size, runs, MAX_PFN_RUNS);
            struct cranos_gpu_map_blob_resp resp;
            resp.mapped_size = map_size;
            resp.map_info = map_info;
            resp.pfn_run_count = run_count;
            memcpy(resp_buf, &resp, sizeof(resp));
            uint32_t total = (uint32_t)(sizeof(resp) + (size_t)run_count * sizeof(struct cranos_gpu_pfn_run));
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_OK, client_gen, hdr.seq, resp_buf, total);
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

        case CRANOS_GPU_OP_CREATE_FENCE: {
            if (hdr.payload_len != sizeof(struct cranos_gpu_create_fence_req)) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_INVALID, client_gen, hdr.seq, NULL, 0);
                break;
            }
            struct cranos_gpu_create_fence_req req;
            memcpy(&req, req_buf, sizeof(req));
            int frc = virgl_renderer_context_create_fence(req.ctx_id, req.flags, req.ring_idx, req.fence_id);
            if (frc != 0) {
                send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, client_gen, hdr.seq, NULL, 0);
                break;
            }
            virgl_renderer_context_poll(req.ctx_id);
            virgl_renderer_poll();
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

        default:
            send_msg(sock_fd, hdr.opcode, CRANOS_GPU_ERR_UNSUPPORTED, client_gen, hdr.seq, NULL, 0);
            break;
        }
    }

    virgl_renderer_cleanup(NULL);
    free(req_buf);
    free(resp_buf);
    close(sock_fd);
    _exit(0);
}

struct client_slot {
    bool in_use;
    bool dead;
    uint32_t generation;
    pid_t pid;
    int sock_fd;
};

static struct client_slot g_clients[CRANOS_GPU_MAX_CLIENTS];
static uint32_t g_highest_generation = 0;

static void reap_workers(void) {
    int st = 0;
    pid_t dead_pid;
    while ((dead_pid = waitpid(-1, &st, WNOHANG)) > 0) {
        for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
            if (g_clients[i].in_use && g_clients[i].pid == dead_pid) {
                g_clients[i].dead = true;
                if (g_clients[i].sock_fd >= 0) {
                    close(g_clients[i].sock_fd);
                    g_clients[i].sock_fd = -1;
                }
            }
        }
    }
}

static struct client_slot *find_client(uint32_t gen) {
    if (gen == 0) return NULL;
    for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        if (g_clients[i].in_use && g_clients[i].generation == gen) {
            return &g_clients[i];
        }
    }
    return NULL;
}

static void close_client_slot(struct client_slot *slot) {
    if (!slot->in_use) return;
    if (slot->sock_fd >= 0) {
        if (!slot->dead) {
            send_msg(slot->sock_fd, CRANOS_GPU_OP_CLIENT_CLOSE, 0, slot->generation, 0, NULL, 0);
        }
        close(slot->sock_fd);
        slot->sock_fd = -1;
    }
    if (!slot->dead && slot->pid > 0) {
        int st = 0;
        bool exited = false;
        for (int tries = 0; tries < 20; tries++) {
            if (waitpid(slot->pid, &st, WNOHANG) == slot->pid) {
                exited = true;
                break;
            }
            usleep(5000);
        }
        if (!exited) {
            kill(slot->pid, SIGKILL);
            (void)waitpid(slot->pid, &st, 0);
        }
    }
    memset(slot, 0, sizeof(*slot));
    slot->sock_fd = -1;
}

static void probe_service_caps(struct cranos_gpu_hello_resp *resp) {
    memset(resp, 0, sizeof(*resp));
    resp->max_clients = CRANOS_GPU_MAX_CLIENTS;
    resp->nvenc_available = (access("/usr/lib/libnvidia-encode.so.1", R_OK) == 0) ? 1u : 0u;

    /* Probe Venus capset in a short-lived child so the supervisor never loads Vulkan/driver state. */
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) return;
    pid_t pid = fork();
    if (pid == 0) {
        close(sv[0]);
        uint32_t info[2] = {0, 0};
        if (init_venus_renderer(&info[0], &info[1]) == 0) {
            virgl_renderer_cleanup(NULL);
        }
        (void)write_exact(sv[1], info, sizeof(info));
        close(sv[1]);
        _exit(0);
    }
    close(sv[1]);
    if (pid > 0) {
        uint32_t info[2] = {0, 0};
        if (read_exact(sv[0], info, sizeof(info))) {
            resp->venus_capset_max_ver = info[0];
            resp->venus_capset_max_size = info[1];
        }
        int st = 0;
        (void)waitpid(pid, &st, 0);
    }
    close(sv[0]);
}

static int g_worker_reply_timeout_ms = WORKER_REPLY_TIMEOUT_MS;

int main(int argc, char **argv) {
    int in_fd = STDIN_FILENO;
    int out_fd = STDOUT_FILENO;
    const char *device_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device_path = argv[++i];
        } else if (strcmp(argv[i], "--fd") == 0 && i + 1 < argc) {
            int fd = atoi(argv[++i]);
            in_fd = fd;
            out_fd = fd;
        } else if (strcmp(argv[i], "--worker-timeout-ms") == 0 && i + 1 < argc) {
            int v = atoi(argv[++i]);
            if (v < 100) v = 100;
            if (v > 60000) v = 60000;
            g_worker_reply_timeout_ms = v;
        }
    }
    if (device_path) {
        int fd = open(device_path, O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            fprintf(stderr, "cranos_gpu_service: open(%s): %s\n", device_path, strerror(errno));
            return 1;
        }
        in_fd = fd;
        out_fd = fd;
    }

    signal(SIGPIPE, SIG_IGN);
    for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        g_clients[i].sock_fd = -1;
    }

    uint8_t *req_buf = (uint8_t *)malloc(CRANOS_GPU_MAX_PAYLOAD);
    uint8_t *resp_buf = (uint8_t *)malloc(CRANOS_GPU_MAX_PAYLOAD);
    if (!req_buf || !resp_buf) return 2;

    struct cranos_gpu_msg_hdr hdr;
    while (recv_msg(in_fd, &hdr, req_buf, CRANOS_GPU_MAX_PAYLOAD) == 0) {
        reap_workers();

        if (hdr.opcode == CRANOS_GPU_OP_HELLO) {
            struct cranos_gpu_hello_resp hello;
            probe_service_caps(&hello);
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, 0, hdr.seq, &hello, sizeof(hello));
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
            int sv[2];
            if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) {
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, gen, hdr.seq, NULL, 0);
                continue;
            }
            pid_t pid = fork();
            if (pid < 0) {
                close(sv[0]);
                close(sv[1]);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, gen, hdr.seq, NULL, 0);
                continue;
            }
            if (pid == 0) {
                close(sv[0]);
                if (in_fd != STDIN_FILENO && in_fd != sv[1]) close(in_fd);
                if (out_fd != STDOUT_FILENO && out_fd != in_fd && out_fd != sv[1]) close(out_fd);
                for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
                    if (g_clients[i].sock_fd >= 0) close(g_clients[i].sock_fd);
                }
                run_client_worker(sv[1], gen);
            }
            close(sv[1]);

            struct cranos_gpu_msg_hdr init_hdr;
            if (recv_msg_timeout(sv[0], &init_hdr, resp_buf, CRANOS_GPU_MAX_PAYLOAD,
                                 WORKER_INIT_TIMEOUT_MS) != 0
                || init_hdr.status_or_flags != CRANOS_GPU_OK) {
                close(sv[0]);
                kill(pid, SIGKILL);
                int st = 0;
                (void)waitpid(pid, &st, 0);
                send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_RENDERER, gen, hdr.seq, NULL, 0);
                continue;
            }
            g_highest_generation = gen;
            free_slot->in_use = true;
            free_slot->dead = false;
            free_slot->generation = gen;
            free_slot->pid = pid;
            free_slot->sock_fd = sv[0];
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_OK, gen, hdr.seq, resp_buf, init_hdr.payload_len);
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
            continue;
        }

        /* Forward per-client command to that client's isolated worker process. */
        struct client_slot *slot = find_client(hdr.client_generation);
        if (!slot) {
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_UNKNOWN_CLIENT,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }
        if (slot->dead || slot->sock_fd < 0) {
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }
        if (!send_msg(slot->sock_fd, hdr.opcode, hdr.status_or_flags,
                      hdr.client_generation, hdr.seq, req_buf, hdr.payload_len)) {
            slot->dead = true;
            reap_workers();
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }
        struct cranos_gpu_msg_hdr whdr;
        if (recv_msg_timeout(slot->sock_fd, &whdr, resp_buf, CRANOS_GPU_MAX_PAYLOAD,
                             g_worker_reply_timeout_ms) != 0) {
            if (slot->pid > 0) kill(slot->pid, SIGKILL);
            slot->dead = true;
            if (slot->sock_fd >= 0) {
                close(slot->sock_fd);
                slot->sock_fd = -1;
            }
            reap_workers();
            send_msg(out_fd, hdr.opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                     hdr.client_generation, hdr.seq, NULL, 0);
            continue;
        }
        send_msg(out_fd, hdr.opcode, whdr.status_or_flags,
                 hdr.client_generation, hdr.seq, resp_buf, whdr.payload_len);
    }

    for (uint32_t i = 0; i < CRANOS_GPU_MAX_CLIENTS; i++) {
        close_client_slot(&g_clients[i]);
    }
    free(req_buf);
    free(resp_buf);
    return 0;
}
