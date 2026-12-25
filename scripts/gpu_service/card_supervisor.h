/* Supervisor-side lifecycle for the unprivileged compute worker (#415 point 117).
 *
 * The supervisor pins writable shmem pages through cranos_pfnmap and holds every
 * pin fd until BOTH (1) the worker has unmapped the memory / been reaped by the
 * kernel (so nvidia.ko has torn down the channel/mapping) and (2) CranOS has
 * explicitly released the memory via CARD_GIVE or CARD_CLOSE. */
#ifndef CRANOS_CARD_SUPERVISOR_H
#define CRANOS_CARD_SUPERVISOR_H

#include "card_worker.h"
#include "cranos_pfnmap_uapi.h"
#include "worker_user.h"

#define CARD_MAX_WORKER_ARGS 8u

struct card_pin {
    uint32_t id;
    int pin_fd;
    uint64_t mapped_size;
    uint32_t run_count;
    struct cranos_pfnmap_run *runs;
};

struct card_state {
    const char *worker_path;
    const char *worker_args[CARD_MAX_WORKER_ARGS];
    unsigned worker_argc;
    pid_t pid;
    int sock_fd;
    bool open;
    bool lost;
    bool quarantined;
    struct card_pin *pins;
    size_t pin_count;
    size_t pin_cap;
};

static struct card_state g_card = {
    .worker_path = "/usr/bin/cranos_compute_worker",
    .pid = -1,
    .sock_fd = -1,
};

static bool card_busy(const struct card_state *card) {
    return card->open || card->lost || card->quarantined || card->pid > 0 || card->pin_count > 0;
}

static void card_pin_free(struct card_pin *pin) {
    if (pin->pin_fd >= 0) {
        close(pin->pin_fd);
        pin->pin_fd = -1;
    }
    free(pin->runs);
    pin->runs = NULL;
    pin->run_count = 0;
    pin->mapped_size = 0;
}

static void card_release_all_pins(struct card_state *card) {
    for (size_t i = 0; i < card->pin_count; i++) {
        card_pin_free(&card->pins[i]);
    }
    card->pin_count = 0;
}

static bool card_store_pin(struct card_state *card, uint32_t id, struct card_pin *pin) {
    if (card->pin_count == card->pin_cap) {
        size_t next = card->pin_cap ? card->pin_cap * 2 : 16;
        struct card_pin *grown = realloc(card->pins, next * sizeof(*grown));
        if (!grown) return false;
        card->pins = grown;
        card->pin_cap = next;
    }
    pin->id = id;
    card->pins[card->pin_count++] = *pin;
    pin->pin_fd = -1;
    pin->runs = NULL;
    return true;
}

static bool card_has_pin_id(const struct card_state *card, uint32_t id) {
    for (size_t i = 0; i < card->pin_count; i++) {
        if (card->pins[i].id == id) return true;
    }
    return false;
}

static void card_release_pin_id(struct card_state *card, uint32_t id) {
    for (size_t i = 0; i < card->pin_count; i++) {
        if (card->pins[i].id == id) {
            card_pin_free(&card->pins[i]);
            card->pins[i] = card->pins[--card->pin_count];
            return;
        }
    }
}

static void card_close_fds_in_child(void) {
    if (g_card.sock_fd >= 0) close(g_card.sock_fd);
    for (size_t i = 0; i < g_card.pin_count; i++) {
        if (g_card.pins[i].pin_fd >= 0) close(g_card.pins[i].pin_fd);
    }
}

static uint32_t card_pin_memfd(uint64_t bytes, struct card_pin *out, int *out_memfd) {
    *out = (struct card_pin){.pin_fd = -1};
    *out_memfd = -1;
    if (!bytes || bytes > CRANOS_GPU_CARD_MOST_SHARED || (bytes & 4095u))
        return CRANOS_GPU_ERR_INVALID;
    uint32_t pages = (uint32_t)(bytes / 4096u);
    int pin_fd = open(CRANOS_PFNMAP_DEV_PATH, O_RDONLY | O_CLOEXEC);
    if (pin_fd < 0) return CRANOS_GPU_ERR_UNSUPPORTED;

    struct cranos_pfnmap_run *runs = calloc(pages, sizeof(*runs));
    if (!runs) {
        close(pin_fd);
        return CRANOS_GPU_ERR_CAPACITY;
    }
    int fd = memfd_create("cranos-card", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    int seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
    uint32_t status = CRANOS_GPU_ERR_CAPACITY;
    if (fd < 0 || ftruncate(fd, (off_t)bytes) != 0 || fcntl(fd, F_ADD_SEALS, seals) != 0)
        goto fail;

    struct cranos_pfnmap_pin_req req = {
        .size = bytes,
        .runs_ptr = (uintptr_t)runs,
        .memfd = fd,
        .max_runs = pages,
        .flags = CRANOS_PFNMAP_PIN_WRITABLE,
    };
    if (ioctl(pin_fd, CRANOS_PFNMAP_IOC_PIN, &req) != 0) {
        if (errno == ENOTTY || errno == EINVAL) status = CRANOS_GPU_ERR_UNSUPPORTED;
        goto fail;
    }
    if (!req.out_runs || req.out_runs > pages) goto fail;
    out->pin_fd = pin_fd;
    out->mapped_size = bytes;
    out->run_count = req.out_runs;
    out->runs = runs;
    *out_memfd = fd;
    return CRANOS_GPU_OK;
fail:
    if (fd >= 0) close(fd);
    free(runs);
    close(pin_fd);
    return status;
}

static bool card_wait_fd(int fd, short events, int64_t deadline_ns) {
    for (;;) {
        int timeout_ms = -1;
        if (deadline_ns >= 0) {
            int64_t rem = deadline_ns - monotonic_ns();
            if (rem <= 0) return false;
            int64_t ms = (rem + 999999LL) / 1000000LL;
            timeout_ms = ms > 60000 ? 60000 : (int)ms;
        }
        struct pollfd pfd = {.fd = fd, .events = events};
        int rc = poll(&pfd, 1, timeout_ms);
        if (rc < 0 && errno == EINTR) continue;
        return rc > 0;
    }
}

static bool card_worker_rpc(int sock_fd, const struct card_worker_req *req, int send_fd,
                            struct card_worker_resp *resp, int64_t deadline_ns) {
    struct iovec iov = {.iov_base = (void *)req, .iov_len = sizeof(*req)};
    union {
        struct cmsghdr align;
        char buf[CMSG_SPACE(sizeof(int))];
    } cmsg_buf = {0};
    struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1};
    if (send_fd >= 0) {
        msg.msg_control = cmsg_buf.buf;
        msg.msg_controllen = sizeof(cmsg_buf.buf);
        struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type = SCM_RIGHTS;
        cm->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cm), &send_fd, sizeof(int));
    }
    for (;;) {
        ssize_t n = sendmsg(sock_fd, &msg, MSG_NOSIGNAL);
        if (n == (ssize_t)sizeof(*req)) break;
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!card_wait_fd(sock_fd, POLLOUT, deadline_ns)) return false;
            continue;
        }
        return false;
    }
    for (;;) {
        if (!card_wait_fd(sock_fd, POLLIN, deadline_ns)) return false;
        ssize_t n = recv(sock_fd, resp, sizeof(*resp), MSG_DONTWAIT);
        if (n == (ssize_t)sizeof(*resp)) return true;
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return false;
    }
}

static bool card_mark_lost(struct card_state *card, int out_fd) {
    if (card->sock_fd >= 0) {
        close(card->sock_fd);
        card->sock_fd = -1;
    }
    if (card->pid > 0) {
        if (try_reap_pid(card->pid, monotonic_ns())) {
            card->pid = -1;
            card->quarantined = false;
        } else {
            card->quarantined = true;
        }
    }
    bool notify = card->open && !card->lost;
    card->lost = true;
    if (notify && out_fd >= 0) {
        return send_msg(out_fd, CRANOS_GPU_OP_CARD_LOST, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, 0, NULL, 0);
    }
    return true;
}

static void card_reap_pid(struct card_state *card, pid_t dead_pid, int out_fd) {
    if (card->pid != dead_pid) return;
    card->pid = -1;
    bool was_quarantined = card->quarantined;
    card->quarantined = false;
    if (!card->open && !card->lost && was_quarantined) {
        /* A previous CARD_CLOSE left pins held until this worker exited. */
        card_release_all_pins(card);
        return;
    }
    if (card->open && !card->lost) {
        (void)card_mark_lost(card, out_fd);
    }
}

static void card_cleanup(struct card_state *card) {
    if (card->sock_fd >= 0) {
        struct card_worker_req close_req = {.op = CARD_WORKER_CLOSE};
        struct card_worker_resp close_resp = {0};
        (void)card_worker_rpc(card->sock_fd, &close_req, -1, &close_resp,
                              deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS));
        close(card->sock_fd);
        card->sock_fd = -1;
    }
    if (card->pid > 0) {
        if (try_reap_pid(card->pid, deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS))) {
            card->pid = -1;
            card->quarantined = false;
        } else {
            card->quarantined = true;
        }
    }
    if (!card->quarantined) {
        card_release_all_pins(card);
        free(card->pins);
        card->pins = NULL;
        card->pin_cap = 0;
    }
    card->open = false;
    card->lost = false;
}

static size_t card_append_map(uint8_t *dst, const struct card_pin *pin) {
    struct cranos_gpu_map_blob_resp map = {
        .mapped_size = pin->mapped_size,
        .map_info = CRANOS_PFNMAP_CACHE_WB,
        .pfn_run_count = pin->run_count,
    };
    memcpy(dst, &map, sizeof(map));
    size_t runs_bytes = (size_t)pin->run_count * sizeof(*pin->runs);
    memcpy(dst + sizeof(map), pin->runs, runs_bytes);
    return sizeof(map) + runs_bytes;
}

static bool card_handle_take_window(struct card_state *card, int out_fd,
                                    const struct cranos_gpu_msg_hdr *hdr,
                                    uint64_t total_bytes, uint8_t *resp_buf) {
    if (total_bytes < CRANOS_GPU_CARD_WINDOW_ALIGN
        || total_bytes > CRANOS_GPU_CARD_MAX_WINDOW
        || (total_bytes & (CRANOS_GPU_CARD_WINDOW_ALIGN - 1u)) != 0) {
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }
    int dev_fd = open(CRANOS_PFNMAP_DEV_PATH, O_RDONLY | O_CLOEXEC);
    if (dev_fd < 0) {
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_UNSUPPORTED,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }
    struct card_worker_req begin_req = {
        .op = CARD_WORKER_WINDOW_BEGIN,
        .kind = 0,
        .arg = total_bytes,
    };
    struct card_worker_resp begin_resp = {0};
    bool rpc_ok = card_worker_rpc(card->sock_fd, &begin_req, -1, &begin_resp,
                                  deadline_after_ms(g_worker_reply_timeout_ms));
    if (!rpc_ok) {
        close(dev_fd);
        if (!card_mark_lost(card, out_fd)) return false;
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }
    if (begin_resp.status != CRANOS_GPU_OK) {
        close(dev_fd);
        return send_msg(out_fd, hdr->opcode, begin_resp.status,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }
    if (begin_resp.id == 0 || begin_resp.id > UINT32_MAX
        || card_has_pin_id(card, (uint32_t)begin_resp.id)
        || begin_resp.address == 0 || (begin_resp.address & 4095u) != 0
        || begin_resp.address > (1ull << 40) - total_bytes) {
        close(dev_fd);
        if (!card_mark_lost(card, out_fd)) return false;
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_RENDERER,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }

    uint32_t id = (uint32_t)begin_resp.id;
    uint64_t va = begin_resp.address;
    uint32_t err_status = CRANOS_GPU_OK;
    bool worker_dead = false;

    for (uint64_t off = 0; off < total_bytes; off += CRANOS_GPU_CARD_WINDOW_CHUNK) {
        uint64_t chunk = total_bytes - off;
        if (chunk > CRANOS_GPU_CARD_WINDOW_CHUNK) chunk = CRANOS_GPU_CARD_WINDOW_CHUNK;

        struct cranos_pfnmap_window_req wio = {
            .gpa = CRANOS_PFNMAP_WINDOW_GPA_BASE + off,
            .size = chunk,
            .dmabuf_fd = -1,
            .reserved = 0,
        };
        if (ioctl(dev_fd, CRANOS_PFNMAP_IOC_WINDOW, &wio) != 0 || wio.dmabuf_fd < 0) {
            err_status = (errno == ENOTTY || errno == EOPNOTSUPP)
                         ? CRANOS_GPU_ERR_UNSUPPORTED
                         : CRANOS_GPU_ERR_CAPACITY;
            break;
        }
        struct card_worker_req creq = {
            .op = CARD_WORKER_WINDOW_CHUNK,
            .kind = id,
            .arg = chunk,
        };
        struct card_worker_resp cresp = {0};
        bool chunk_ok = card_worker_rpc(card->sock_fd, &creq, wio.dmabuf_fd, &cresp,
                                        deadline_after_ms(g_worker_reply_timeout_ms));
        close(wio.dmabuf_fd);
        if (!chunk_ok) {
            worker_dead = true;
            err_status = CRANOS_GPU_ERR_WORKER_DEAD;
            break;
        }
        if (cresp.status != CRANOS_GPU_OK) {
            err_status = cresp.status;
            break;
        }
    }
    close(dev_fd);

    if (err_status != CRANOS_GPU_OK) {
        if (!worker_dead) {
            struct card_worker_req give_req = {.op = CARD_WORKER_GIVE, .kind = 0, .arg = id};
            struct card_worker_resp give_resp = {0};
            if (!card_worker_rpc(card->sock_fd, &give_req, -1, &give_resp,
                                 deadline_after_ms(g_worker_reply_timeout_ms))) {
                worker_dead = true;
            }
        }
        if (worker_dead && !card_mark_lost(card, out_fd)) return false;
        return send_msg(out_fd, hdr->opcode, worker_dead ? CRANOS_GPU_ERR_WORKER_DEAD : err_status,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }

    struct cranos_gpu_card_take_resp tresp = {
        .id = id,
        .address = va,
    };
    memcpy(resp_buf, &tresp, sizeof(tresp));
    return send_msg(out_fd, hdr->opcode, CRANOS_GPU_OK,
                    CRANOS_GPU_HOST_CARD_GEN, hdr->seq, resp_buf, sizeof(tresp));
}

static bool card_handle_msg(struct card_state *card, int out_fd,
                            const struct cranos_gpu_msg_hdr *hdr,
                            const uint8_t *req_buf, uint8_t *resp_buf) {
    if (hdr->opcode == CRANOS_GPU_OP_CARD_CLOSE) {
        if (hdr->payload_len != 0) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (card->sock_fd >= 0) {
            struct card_worker_req wreq = {.op = CARD_WORKER_CLOSE};
            struct card_worker_resp wresp = {0};
            (void)card_worker_rpc(card->sock_fd, &wreq, -1, &wresp,
                                  deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS));
            close(card->sock_fd);
            card->sock_fd = -1;
        }
        if (card->pid > 0) {
            if (try_reap_pid(card->pid, deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS))) {
                card->pid = -1;
                card->quarantined = false;
            } else {
                card->quarantined = true;
            }
        }
        card->open = false;
        card->lost = false;
        if (card->quarantined) {
            /* Keep all pins held until the kernel finishes tearing down the worker. */
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        card_release_all_pins(card);
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }

    if (hdr->opcode == CRANOS_GPU_OP_CARD_OPEN) {
        if (hdr->payload_len != 0) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (card_busy(card)) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_DUPLICATE,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (!card->worker_path || access(card->worker_path, X_OK) != 0) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_UNSUPPORTED,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        struct card_pin pin = {.pin_fd = -1};
        int memfd = -1;
        uint32_t st = card_pin_memfd(CRANOS_GPU_CARD_OPEN_BYTES, &pin, &memfd);
        if (st != CRANOS_GPU_OK) {
            return send_msg(out_fd, hdr->opcode, st,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sv) != 0) {
            close(memfd);
            card_pin_free(&pin);
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_CAPACITY,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        pid_t pid = fork();
        if (pid < 0) {
            close(sv[0]);
            close(sv[1]);
            close(memfd);
            card_pin_free(&pin);
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_CAPACITY,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (pid == 0) {
            if (!take_user(COMPUTE_USER)) _exit(3);
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (sv[1] == 0) {
                if (fcntl(0, F_SETFD, 0) != 0) _exit(4);
            } else if (dup2(sv[1], 0) != 0) {
                _exit(4);
            }
            /* Ensure stdout cannot collide with supervisor protocol fd 1. */
            (void)dup2(2, 1);
            if (close_range(3, ~0u, 0) != 0) {
                long max_fd = sysconf(_SC_OPEN_MAX);
                if (max_fd < 256 || max_fd > 65536) max_fd = 1024;
                for (int cfd = 3; cfd < (int)max_fd; cfd++) close(cfd);
            }
            const char *argv[CARD_MAX_WORKER_ARGS + 2];
            argv[0] = card->worker_path;
            for (unsigned i = 0; i < card->worker_argc; i++) argv[1 + i] = card->worker_args[i];
            argv[1 + card->worker_argc] = NULL;
            execv(card->worker_path, (char *const *)argv);
            _exit(127);
        }
        close(sv[1]);
        if (!set_nonblocking(sv[0])) {
            close(sv[0]);
            close(memfd);
            bool reaped = try_reap_pid(pid, deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS));
            if (reaped) {
                card_pin_free(&pin);
            } else {
                card->pid = pid;
                card->quarantined = true;
                (void)card_store_pin(card, 0, &pin);
            }
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_RENDERER,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }

        struct card_worker_req wreq = {
            .op = CARD_WORKER_OPEN,
            .kind = 0,
            .arg = CRANOS_GPU_CARD_OPEN_BYTES,
        };
        struct card_worker_resp wresp = {0};
        bool rpc_ok = card_worker_rpc(sv[0], &wreq, memfd, &wresp,
                                      deadline_after_ms(g_worker_init_timeout_ms));
        close(memfd);
        bool valid = rpc_ok && wresp.status == CRANOS_GPU_OK
                     && card_valid_token(wresp.compute_token)
                     && card_valid_token(wresp.copy_token)
                     && wresp.compute_token != wresp.copy_token
                     && wresp.flags <= 1u
                     && wresp.address != 0 && (wresp.address & 4095u) == 0
                     && wresp.address <= (1ull << 40) - CRANOS_GPU_CARD_OPEN_BYTES;
        if (!valid) {
            uint32_t err = (!rpc_ok || wresp.status == CRANOS_GPU_OK)
                           ? CRANOS_GPU_ERR_RENDERER
                           : wresp.status;
            close(sv[0]);
            if (try_reap_pid(pid, deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS))) {
                card_pin_free(&pin);
            } else {
                card->pid = pid;
                card->quarantined = true;
                (void)card_store_pin(card, 0, &pin);
            }
            return send_msg(out_fd, hdr->opcode, err,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (!card_store_pin(card, 0, &pin)) {
            close(sv[0]);
            if (try_reap_pid(pid, deadline_after_ms(WORKER_CLOSE_TIMEOUT_MS))) {
                card_pin_free(&pin);
            } else {
                card->pid = pid;
                card->quarantined = true;
            }
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_CAPACITY,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        card->pid = pid;
        card->sock_fd = sv[0];
        card->open = true;
        card->lost = false;
        card->quarantined = false;

        struct cranos_gpu_card_open_resp oresp = {
            .compute_token = wresp.compute_token,
            .copy_token = wresp.copy_token,
            .address = wresp.address,
            .flags = wresp.flags,
        };
        memcpy(resp_buf, &oresp, sizeof(oresp));
        size_t tail = card_append_map(resp_buf + sizeof(oresp), &card->pins[card->pin_count - 1]);
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, resp_buf, sizeof(oresp) + tail);
    }

    if (hdr->opcode == CRANOS_GPU_OP_CARD_TAKE) {
        if (hdr->payload_len != sizeof(struct cranos_gpu_card_take_req)) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (!card->open || card->lost || card->sock_fd < 0) {
            return send_msg(out_fd, hdr->opcode,
                            card->lost ? CRANOS_GPU_ERR_WORKER_DEAD : CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        struct cranos_gpu_card_take_req req;
        memcpy(&req, req_buf, sizeof(req));
        if (req.kind == CRANOS_GPU_CARD_KIND_WINDOW) {
            return card_handle_take_window(card, out_fd, hdr, req.bytes, resp_buf);
        }
        if (req.kind > CRANOS_GPU_CARD_KIND_SHARED || req.bytes == 0 || (req.bytes & 4095u) != 0) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if ((req.kind == CRANOS_GPU_CARD_KIND_SHARED && req.bytes > CRANOS_GPU_CARD_MOST_SHARED)
            || (req.kind == CRANOS_GPU_CARD_KIND_VRAM && req.bytes > (1ull << 40))) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_CAPACITY,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }

        struct card_pin pin = {.pin_fd = -1};
        int memfd = -1;
        if (req.kind == CRANOS_GPU_CARD_KIND_SHARED) {
            uint32_t st = card_pin_memfd(req.bytes, &pin, &memfd);
            if (st != CRANOS_GPU_OK) {
                return send_msg(out_fd, hdr->opcode, st,
                                CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
            }
        }
        struct card_worker_req wreq = {
            .op = CARD_WORKER_TAKE,
            .kind = (uint32_t)req.kind,
            .arg = req.bytes,
        };
        struct card_worker_resp wresp = {0};
        bool rpc_ok = card_worker_rpc(card->sock_fd, &wreq, memfd, &wresp,
                                      deadline_after_ms(g_worker_reply_timeout_ms));
        if (memfd >= 0) close(memfd);
        if (!rpc_ok) {
            if (!card_mark_lost(card, out_fd)) {
                if (!card->quarantined) card_pin_free(&pin);
                return false;
            }
            if (pin.pin_fd >= 0) {
                if (!card->quarantined) {
                    card_pin_free(&pin);
                } else {
                    (void)card_store_pin(card, UINT32_MAX, &pin);
                }
            }
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (wresp.status != CRANOS_GPU_OK) {
            card_pin_free(&pin);
            return send_msg(out_fd, hdr->opcode, wresp.status,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (wresp.id == 0 || wresp.id > UINT32_MAX || card_has_pin_id(card, (uint32_t)wresp.id)
            || wresp.address == 0 || (wresp.address & 4095u) != 0
            || wresp.address > (1ull << 40) - req.bytes) {
            if (pin.pin_fd >= 0) {
                (void)card_store_pin(card, UINT32_MAX, &pin);
            }
            if (!card_mark_lost(card, out_fd)) return false;
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_RENDERER,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }

        struct cranos_gpu_card_take_resp tresp = {
            .id = wresp.id,
            .address = wresp.address,
        };
        memcpy(resp_buf, &tresp, sizeof(tresp));
        size_t total = sizeof(tresp);
        if (req.kind == CRANOS_GPU_CARD_KIND_SHARED) {
            if (!card_store_pin(card, (uint32_t)wresp.id, &pin)) {
                card_pin_free(&pin);
                if (!card_mark_lost(card, out_fd)) return false;
                return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_CAPACITY,
                                CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
            }
            total += card_append_map(resp_buf + sizeof(tresp), &card->pins[card->pin_count - 1]);
        }
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, resp_buf, total);
    }

    if (hdr->opcode == CRANOS_GPU_OP_CARD_GIVE) {
        if (hdr->payload_len != sizeof(struct cranos_gpu_card_give_req)) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (!card->open || card->lost || card->sock_fd < 0) {
            return send_msg(out_fd, hdr->opcode,
                            card->lost ? CRANOS_GPU_ERR_WORKER_DEAD : CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        struct cranos_gpu_card_give_req req;
        memcpy(&req, req_buf, sizeof(req));
        if (req.id == 0 || req.id > UINT32_MAX) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        struct card_worker_req wreq = {
            .op = CARD_WORKER_GIVE,
            .kind = 0,
            .arg = req.id,
        };
        struct card_worker_resp wresp = {0};
        bool rpc_ok = card_worker_rpc(card->sock_fd, &wreq, -1, &wresp,
                                      deadline_after_ms(g_worker_reply_timeout_ms));
        if (!rpc_ok) {
            if (!card_mark_lost(card, out_fd)) return false;
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (wresp.status == CRANOS_GPU_OK) {
            /* Worker finished unmapping/freeing in nvidia.ko; safe to drop pin. */
            card_release_pin_id(card, (uint32_t)req.id);
        }
        return send_msg(out_fd, hdr->opcode, wresp.status,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }

    return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                    CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
}

#endif /* CRANOS_CARD_SUPERVISOR_H */
