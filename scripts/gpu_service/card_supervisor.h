/* Supervisor-side lifecycle for the unprivileged compute worker (#415 point 117).
 *
 * The supervisor pins writable shmem pages through cranos_pfnmap and holds every
 * pin fd until BOTH (1) the worker has unmapped the memory / been reaped by the
 * kernel (so nvidia.ko has torn down the channel/mapping) and (2) CranOS has
 * explicitly released the memory via CARD_GIVE or CARD_CLOSE.
 *
 * Every worker RPC (CARD_OPEN, CARD_TAKE including multi-chunk ReadWindow,
 * CARD_GIVE, and CARD_CLOSE/reap) runs asynchronously through host_readable()
 * and drain_aux_events() so Venus graphics and fence notifications never stall
 * while large IOMMU ReadWindows or VRAM slabs are mapped or torn down. */
#ifndef CRANOS_CARD_SUPERVISOR_H
#define CRANOS_CARD_SUPERVISOR_H

#include "card_worker.h"
#include "cranos_pfnmap_uapi.h"
#include "worker_user.h"

#define CARD_MAX_WORKER_ARGS     8u
#define CARD_CLOSE_RPC_MS        4000
#define CARD_CLOSE_KILL_REAP_MS  2000
#define CARD_SEND_FALLBACK_MS    250

enum card_pending_kind {
    CARD_PEND_NONE = 0,
    CARD_PEND_OPEN,
    CARD_PEND_TAKE,
    CARD_PEND_WINDOW_BEGIN,
    CARD_PEND_WINDOW_CHUNK,
    CARD_PEND_WINDOW_ROLLBACK,
    CARD_PEND_GIVE,
    CARD_PEND_CLOSE_RPC,
    CARD_PEND_CLOSE_REAP,
};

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

    /* Single in-flight async host card request (drives sock_fd via host_readable). */
    enum card_pending_kind pend_kind;
    uint16_t pend_opcode;
    uint64_t pend_seq;
    int64_t pend_deadline_ns;
    uint64_t pend_arg_kind;
    uint64_t pend_bytes;
    struct card_pin pend_pin;

    /* Multi-chunk ReadWindow mapping state (one 256 MiB chunk per event-loop turn). */
    int win_dev_fd;
    uint32_t win_id;
    uint64_t win_va;
    uint64_t win_total_bytes;
    uint64_t win_next_off;
    uint64_t win_cur_chunk;
    uint32_t win_err_status;

    /* Async worker reap state after CARD_CLOSE. */
    bool close_killed;
};

static struct card_state g_card = {
    .worker_path = "/usr/bin/cranos_compute_worker",
    .pid = -1,
    .sock_fd = -1,
    .pend_pin = {.pin_fd = -1},
    .win_dev_fd = -1,
};

static bool card_busy(const struct card_state *card) {
    return card->open || card->lost || card->quarantined || card->pid > 0
        || card->pin_count > 0 || card->pend_kind != CARD_PEND_NONE
        || card->pend_pin.pin_fd >= 0;
}

static int card_poll_fd(const struct card_state *card) {
    if (card->sock_fd < 0) return -1;
    if (card->pend_kind != CARD_PEND_NONE && card->pend_kind != CARD_PEND_CLOSE_REAP)
        return card->sock_fd;
    if (card->open && !card->lost)
        return card->sock_fd;
    return -1;
}

static int card_poll_timeout_ms(const struct card_state *card) {
    if (card->pend_kind == CARD_PEND_NONE) return -1;
    int64_t rem = card->pend_deadline_ns - monotonic_ns();
    if (rem <= 0) return 0;
    int64_t ms = (rem + 999999LL) / 1000000LL;
    if (card->pend_kind == CARD_PEND_CLOSE_REAP) {
        return ms > 10 ? 10 : (int)ms;
    }
    return ms > 60000 ? 60000 : (int)ms;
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
    pin->id = 0;
}

static void card_release_all_pins(struct card_state *card) {
    card_pin_free(&card->pend_pin);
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
    pin->run_count = 0;
    pin->mapped_size = 0;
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

static void card_clear_pending_win(struct card_state *card) {
    if (card->win_dev_fd >= 0) {
        close(card->win_dev_fd);
        card->win_dev_fd = -1;
    }
    card->win_id = 0;
    card->win_va = 0;
    card->win_total_bytes = 0;
    card->win_next_off = 0;
    card->win_cur_chunk = 0;
    card->win_err_status = CRANOS_GPU_OK;
}

static void card_keep_or_free_pend_pin(struct card_state *card) {
    if (card->pend_pin.pin_fd < 0) return;
    if (!card->quarantined && card->pid <= 0) {
        card_pin_free(&card->pend_pin);
    }
}

static void card_close_fds_in_child(void) {
    if (g_card.sock_fd >= 0) close(g_card.sock_fd);
    if (g_card.win_dev_fd >= 0) close(g_card.win_dev_fd);
    if (g_card.pend_pin.pin_fd >= 0) close(g_card.pend_pin.pin_fd);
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

static bool card_worker_send_nb(int sock_fd, const struct card_worker_req *req, int send_fd) {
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
    int64_t deadline_ns = deadline_after_ms(CARD_SEND_FALLBACK_MS);
    for (;;) {
        ssize_t n = sendmsg(sock_fd, &msg, MSG_NOSIGNAL);
        if (n == (ssize_t)sizeof(*req)) return true;
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!card_wait_fd(sock_fd, POLLOUT, deadline_ns)) return false;
            continue;
        }
        return false;
    }
}

static bool card_worker_rpc(int sock_fd, const struct card_worker_req *req, int send_fd,
                            struct card_worker_resp *resp, int64_t deadline_ns) {
    if (!card_worker_send_nb(sock_fd, req, send_fd)) return false;
    for (;;) {
        if (!card_wait_fd(sock_fd, POLLIN, deadline_ns)) return false;
        ssize_t n = recv(sock_fd, resp, sizeof(*resp), MSG_DONTWAIT);
        if (n == (ssize_t)sizeof(*resp)) return true;
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return false;
    }
}

static bool card_reap_now(struct card_state *card) {
    if (card->pid <= 0) return true;
    int st = 0;
    pid_t r = waitpid(card->pid, &st, WNOHANG);
    if (r == card->pid || (r < 0 && errno == ECHILD)) {
        card->pid = -1;
        card->quarantined = false;
        return true;
    }
    return false;
}

static bool card_mark_lost(struct card_state *card, int out_fd) {
    if (card->sock_fd >= 0) {
        close(card->sock_fd);
        card->sock_fd = -1;
    }
    if (card->pid > 0) {
        if (!card_reap_now(card)) {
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

static bool card_begin_close_reap(struct card_state *card, int out_fd, uint64_t seq, bool killed) {
    card->open = false;
    card->lost = false;
    if (card->pid <= 0 || card_reap_now(card)) {
        card->quarantined = false;
        card->pend_kind = CARD_PEND_NONE;
        card_release_all_pins(card);
        return send_msg(out_fd, CRANOS_GPU_OP_CARD_CLOSE, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
    }
    card->pend_kind = CARD_PEND_CLOSE_REAP;
    card->pend_opcode = CRANOS_GPU_OP_CARD_CLOSE;
    card->pend_seq = seq;
    card->close_killed = killed;
    card->pend_deadline_ns = deadline_after_ms(killed ? CARD_CLOSE_KILL_REAP_MS : WORKER_CLOSE_TIMEOUT_MS);
    return true;
}

static void card_reap_pid(struct card_state *card, pid_t dead_pid, int out_fd) {
    if (card->pid != dead_pid) return;
    card->pid = -1;
    bool was_quarantined = card->quarantined;
    card->quarantined = false;
    if (card->pend_kind == CARD_PEND_CLOSE_REAP) {
        uint64_t seq = card->pend_seq;
        card->pend_kind = CARD_PEND_NONE;
        card_release_all_pins(card);
        if (out_fd >= 0) {
            (void)send_msg(out_fd, CRANOS_GPU_OP_CARD_CLOSE, CRANOS_GPU_OK,
                           CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
        }
        return;
    }
    if (card->pend_kind != CARD_PEND_NONE) {
        /* Leave sock_fd intact so card_poll_events observes POLLHUP and delivers
         * OP_CARD_LOST + the in-flight request's error reply in strict order. */
        return;
    }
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
    card_clear_pending_win(card);
    card->pend_kind = CARD_PEND_NONE;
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
    if (!card->quarantined && card->pid <= 0) {
        card_release_all_pins(card);
        free(card->pins);
        card->pins = NULL;
        card->pin_cap = 0;
    }
    card->open = false;
    card->lost = false;
}

static bool card_fail_inflight_lost(struct card_state *card, int out_fd) {
    uint16_t op = card->pend_opcode;
    uint64_t seq = card->pend_seq;
    card_clear_pending_win(card);
    card->pend_kind = CARD_PEND_NONE;
    bool lost_ok = card_mark_lost(card, out_fd);
    card_keep_or_free_pend_pin(card);
    if (!lost_ok) return false;
    return send_msg(out_fd, op, CRANOS_GPU_ERR_WORKER_DEAD,
                    CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
}

static bool card_window_start_rollback(struct card_state *card, int out_fd, uint32_t err_status) {
    if (card->win_dev_fd >= 0) {
        close(card->win_dev_fd);
        card->win_dev_fd = -1;
    }
    card->win_err_status = err_status;
    struct card_worker_req give_req = {
        .op = CARD_WORKER_GIVE,
        .kind = 0,
        .arg = card->win_id,
    };
    if (!card_worker_send_nb(card->sock_fd, &give_req, -1)) {
        return card_fail_inflight_lost(card, out_fd);
    }
    card->pend_kind = CARD_PEND_WINDOW_ROLLBACK;
    card->pend_deadline_ns = deadline_after_ms(g_worker_reply_timeout_ms);
    return true;
}

static bool card_window_send_next_chunk(struct card_state *card, int out_fd) {
    uint64_t chunk = card->win_total_bytes - card->win_next_off;
    if (chunk > CRANOS_GPU_CARD_WINDOW_CHUNK) chunk = CRANOS_GPU_CARD_WINDOW_CHUNK;

    struct cranos_pfnmap_window_req wio = {
        .gpa = CRANOS_PFNMAP_WINDOW_GPA_BASE + card->win_next_off,
        .size = chunk,
        .dmabuf_fd = -1,
        .reserved = 0,
    };
    if (ioctl(card->win_dev_fd, CRANOS_PFNMAP_IOC_WINDOW, &wio) != 0 || wio.dmabuf_fd < 0) {
        uint32_t err = (errno == ENOTTY || errno == EOPNOTSUPP)
                       ? CRANOS_GPU_ERR_UNSUPPORTED
                       : CRANOS_GPU_ERR_CAPACITY;
        return card_window_start_rollback(card, out_fd, err);
    }
    struct card_worker_req creq = {
        .op = CARD_WORKER_WINDOW_CHUNK,
        .kind = card->win_id,
        .arg = chunk,
    };
    bool sent = card_worker_send_nb(card->sock_fd, &creq, wio.dmabuf_fd);
    close(wio.dmabuf_fd);
    if (!sent) {
        return card_fail_inflight_lost(card, out_fd);
    }
    card->win_cur_chunk = chunk;
    card->pend_kind = CARD_PEND_WINDOW_CHUNK;
    card->pend_deadline_ns = deadline_after_ms(g_worker_reply_timeout_ms);
    return true;
}

static bool card_fail_pending_open(struct card_state *card, int out_fd, uint32_t err) {
    uint64_t seq = card->pend_seq;
    card->pend_kind = CARD_PEND_NONE;
    if (card->sock_fd >= 0) {
        close(card->sock_fd);
        card->sock_fd = -1;
    }
    if (card->pid > 0) {
        kill(card->pid, SIGKILL);
        if (!card_reap_now(card)) {
            card->quarantined = true;
        }
    }
    card_keep_or_free_pend_pin(card);
    return send_msg(out_fd, CRANOS_GPU_OP_CARD_OPEN, err,
                    CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
}

/* Advances any in-flight async card RPC or detects idle worker death without
 * blocking Venus event processing in host_readable(). */
static bool card_poll_events(struct card_state *card, int out_fd, uint8_t *resp_buf, short revents) {
    if (card->pend_kind == CARD_PEND_NONE) {
        if (revents && card->open && !card->lost) {
            return card_mark_lost(card, out_fd);
        }
        return true;
    }

    if (card->pend_kind == CARD_PEND_CLOSE_REAP) {
        if (card_reap_now(card)) {
            uint64_t seq = card->pend_seq;
            card->pend_kind = CARD_PEND_NONE;
            card_release_all_pins(card);
            return send_msg(out_fd, CRANOS_GPU_OP_CARD_CLOSE, CRANOS_GPU_OK,
                            CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
        }
        if (monotonic_ns() >= card->pend_deadline_ns) {
            if (!card->close_killed) {
                kill(card->pid, SIGKILL);
                card->close_killed = true;
                card->pend_deadline_ns = deadline_after_ms(CARD_CLOSE_KILL_REAP_MS);
                if (card_reap_now(card)) {
                    uint64_t seq = card->pend_seq;
                    card->pend_kind = CARD_PEND_NONE;
                    card_release_all_pins(card);
                    return send_msg(out_fd, CRANOS_GPU_OP_CARD_CLOSE, CRANOS_GPU_OK,
                                    CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
                }
                return true;
            }
            card->quarantined = true;
            uint64_t seq = card->pend_seq;
            card->pend_kind = CARD_PEND_NONE;
            return send_msg(out_fd, CRANOS_GPU_OP_CARD_CLOSE, CRANOS_GPU_ERR_WORKER_DEAD,
                            CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
        }
        return true;
    }

    bool timed_out = monotonic_ns() >= card->pend_deadline_ns;
    bool got_resp = false;
    bool worker_dead = false;
    struct card_worker_resp wresp = {0};

    if (revents && card->sock_fd >= 0) {
        ssize_t n;
        do {
            n = recv(card->sock_fd, &wresp, sizeof(wresp), MSG_DONTWAIT);
        } while (n < 0 && errno == EINTR);
        if (n == (ssize_t)sizeof(wresp)) {
            got_resp = true;
        } else if (n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK)
                   || (revents & (POLLHUP | POLLERR | POLLNVAL))) {
            worker_dead = true;
        }
    }

    if (!got_resp) {
        if (!worker_dead && !timed_out) return true;
        if (card->pend_kind == CARD_PEND_OPEN) {
            return card_fail_pending_open(card, out_fd, CRANOS_GPU_ERR_RENDERER);
        }
        if (card->pend_kind == CARD_PEND_CLOSE_RPC) {
            uint64_t seq = card->pend_seq;
            if (card->sock_fd >= 0) {
                close(card->sock_fd);
                card->sock_fd = -1;
            }
            if (timed_out && card->pid > 0) {
                kill(card->pid, SIGKILL);
                return card_begin_close_reap(card, out_fd, seq, true);
            }
            return card_begin_close_reap(card, out_fd, seq, false);
        }
        return card_fail_inflight_lost(card, out_fd);
    }

    switch (card->pend_kind) {
    case CARD_PEND_OPEN: {
        bool valid = wresp.status == CRANOS_GPU_OK
                     && card_valid_token(wresp.compute_token)
                     && card_valid_token(wresp.copy_token)
                     && wresp.compute_token != wresp.copy_token
                     && wresp.flags <= 1u
                     && wresp.address != 0 && (wresp.address & 4095u) == 0
                     && wresp.address <= (1ull << 40) - CRANOS_GPU_CARD_OPEN_BYTES;
        if (!valid) {
            uint32_t err = (wresp.status == CRANOS_GPU_OK) ? CRANOS_GPU_ERR_RENDERER : wresp.status;
            return card_fail_pending_open(card, out_fd, err);
        }
        if (!card_store_pin(card, 0, &card->pend_pin)) {
            return card_fail_pending_open(card, out_fd, CRANOS_GPU_ERR_CAPACITY);
        }
        uint64_t seq = card->pend_seq;
        card->pend_kind = CARD_PEND_NONE;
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
        return send_msg(out_fd, CRANOS_GPU_OP_CARD_OPEN, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, seq, resp_buf, sizeof(oresp) + tail);
    }
    case CARD_PEND_TAKE: {
        uint64_t seq = card->pend_seq;
        uint64_t req_kind = card->pend_arg_kind;
        uint64_t req_bytes = card->pend_bytes;
        if (wresp.status != CRANOS_GPU_OK) {
            card_pin_free(&card->pend_pin);
            card->pend_kind = CARD_PEND_NONE;
            return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, wresp.status,
                            CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
        }
        if (wresp.id == 0 || wresp.id > UINT32_MAX || card_has_pin_id(card, (uint32_t)wresp.id)
            || wresp.address == 0 || (wresp.address & 4095u) != 0
            || wresp.address > (1ull << 40) - req_bytes) {
            card->pend_kind = CARD_PEND_NONE;
            bool lost_ok = card_mark_lost(card, out_fd);
            card_keep_or_free_pend_pin(card);
            if (!lost_ok) return false;
            return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, CRANOS_GPU_ERR_RENDERER,
                            CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
        }
        struct cranos_gpu_card_take_resp tresp = {
            .id = wresp.id,
            .address = wresp.address,
        };
        memcpy(resp_buf, &tresp, sizeof(tresp));
        size_t total = sizeof(tresp);
        if (req_kind == CRANOS_GPU_CARD_KIND_SHARED) {
            if (!card_store_pin(card, (uint32_t)wresp.id, &card->pend_pin)) {
                card->pend_kind = CARD_PEND_NONE;
                bool lost_ok = card_mark_lost(card, out_fd);
                card_keep_or_free_pend_pin(card);
                if (!lost_ok) return false;
                return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, CRANOS_GPU_ERR_CAPACITY,
                                CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
            }
            total += card_append_map(resp_buf + sizeof(tresp), &card->pins[card->pin_count - 1]);
        }
        card->pend_kind = CARD_PEND_NONE;
        return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, seq, resp_buf, total);
    }
    case CARD_PEND_WINDOW_BEGIN: {
        uint64_t seq = card->pend_seq;
        if (wresp.status != CRANOS_GPU_OK) {
            card_clear_pending_win(card);
            card->pend_kind = CARD_PEND_NONE;
            return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, wresp.status,
                            CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
        }
        if (wresp.id == 0 || wresp.id > UINT32_MAX
            || card_has_pin_id(card, (uint32_t)wresp.id)
            || wresp.address == 0 || (wresp.address & 4095u) != 0
            || wresp.address > (1ull << 40) - card->win_total_bytes) {
            card_clear_pending_win(card);
            card->pend_kind = CARD_PEND_NONE;
            if (!card_mark_lost(card, out_fd)) return false;
            return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, CRANOS_GPU_ERR_RENDERER,
                            CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
        }
        card->win_id = (uint32_t)wresp.id;
        card->win_va = wresp.address;
        card->win_next_off = 0;
        return card_window_send_next_chunk(card, out_fd);
    }
    case CARD_PEND_WINDOW_CHUNK: {
        if (wresp.status != CRANOS_GPU_OK) {
            return card_window_start_rollback(card, out_fd, wresp.status);
        }
        card->win_next_off += card->win_cur_chunk;
        if (card->win_next_off < card->win_total_bytes) {
            return card_window_send_next_chunk(card, out_fd);
        }
        uint64_t seq = card->pend_seq;
        struct cranos_gpu_card_take_resp tresp = {
            .id = card->win_id,
            .address = card->win_va,
        };
        card_clear_pending_win(card);
        card->pend_kind = CARD_PEND_NONE;
        memcpy(resp_buf, &tresp, sizeof(tresp));
        return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, CRANOS_GPU_OK,
                        CRANOS_GPU_HOST_CARD_GEN, seq, resp_buf, sizeof(tresp));
    }
    case CARD_PEND_WINDOW_ROLLBACK: {
        uint64_t seq = card->pend_seq;
        uint32_t err = card->win_err_status;
        card_clear_pending_win(card);
        card->pend_kind = CARD_PEND_NONE;
        return send_msg(out_fd, CRANOS_GPU_OP_CARD_TAKE, err,
                        CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
    }
    case CARD_PEND_GIVE: {
        uint64_t seq = card->pend_seq;
        uint32_t give_id = (uint32_t)card->pend_arg_kind;
        card->pend_kind = CARD_PEND_NONE;
        if (wresp.status == CRANOS_GPU_OK) {
            /* Worker finished unmapping/freeing in nvidia.ko; safe to drop pin. */
            card_release_pin_id(card, give_id);
        }
        return send_msg(out_fd, CRANOS_GPU_OP_CARD_GIVE, wresp.status,
                        CRANOS_GPU_HOST_CARD_GEN, seq, NULL, 0);
    }
    case CARD_PEND_CLOSE_RPC: {
        uint64_t seq = card->pend_seq;
        if (card->sock_fd >= 0) {
            close(card->sock_fd);
            card->sock_fd = -1;
        }
        return card_begin_close_reap(card, out_fd, seq, false);
    }
    default:
        return true;
    }
}

static bool card_start_take_window(struct card_state *card, int out_fd,
                                   const struct cranos_gpu_msg_hdr *hdr,
                                   uint64_t total_bytes) {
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
    if (!card_worker_send_nb(card->sock_fd, &begin_req, -1)) {
        close(dev_fd);
        if (!card_mark_lost(card, out_fd)) return false;
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_WORKER_DEAD,
                        CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
    }
    card->pend_kind = CARD_PEND_WINDOW_BEGIN;
    card->pend_opcode = hdr->opcode;
    card->pend_seq = hdr->seq;
    card->pend_deadline_ns = deadline_after_ms(g_worker_reply_timeout_ms);
    card->win_dev_fd = dev_fd;
    card->win_id = 0;
    card->win_va = 0;
    card->win_total_bytes = total_bytes;
    card->win_next_off = 0;
    card->win_cur_chunk = 0;
    card->win_err_status = CRANOS_GPU_OK;
    return true;
}

static bool card_handle_msg(struct card_state *card, int out_fd,
                            const struct cranos_gpu_msg_hdr *hdr,
                            const uint8_t *req_buf, uint8_t *resp_buf) {
    (void)resp_buf;
    if (hdr->opcode == CRANOS_GPU_OP_CARD_CLOSE) {
        if (hdr->payload_len != 0) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (card->pend_kind == CARD_PEND_CLOSE_RPC || card->pend_kind == CARD_PEND_CLOSE_REAP) {
            return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_DUPLICATE,
                            CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
        }
        if (card->pend_kind != CARD_PEND_NONE) {
            /* Cancel any in-flight OPEN / TAKE / WINDOW / GIVE immediately and
             * reap the worker asynchronously while keeping every pin (including
             * pend_pin) held directly with zero allocation until confirmed reap. */
            card_clear_pending_win(card);
            card->pend_kind = CARD_PEND_NONE;
            if (card->sock_fd >= 0) {
                close(card->sock_fd);
                card->sock_fd = -1;
            }
            if (card->pid > 0) {
                kill(card->pid, SIGKILL);
                return card_begin_close_reap(card, out_fd, hdr->seq, true);
            }
            return card_begin_close_reap(card, out_fd, hdr->seq, false);
        }
        if (card->sock_fd >= 0) {
            struct card_worker_req wreq = {.op = CARD_WORKER_CLOSE};
            if (card_worker_send_nb(card->sock_fd, &wreq, -1)) {
                card->open = false;
                card->lost = false;
                card->pend_kind = CARD_PEND_CLOSE_RPC;
                card->pend_opcode = hdr->opcode;
                card->pend_seq = hdr->seq;
                card->pend_deadline_ns = deadline_after_ms(CARD_CLOSE_RPC_MS);
                return true;
            }
            close(card->sock_fd);
            card->sock_fd = -1;
        }
        return card_begin_close_reap(card, out_fd, hdr->seq, false);
    }

    if (card->pend_kind != CARD_PEND_NONE) {
        return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_DUPLICATE,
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
            card->pid = pid;
            card->pend_pin = pin;
            card->pend_seq = hdr->seq;
            return card_fail_pending_open(card, out_fd, CRANOS_GPU_ERR_RENDERER);
        }

        struct card_worker_req wreq = {
            .op = CARD_WORKER_OPEN,
            .kind = 0,
            .arg = CRANOS_GPU_CARD_OPEN_BYTES,
        };
        bool sent = card_worker_send_nb(sv[0], &wreq, memfd);
        close(memfd);
        if (!sent) {
            close(sv[0]);
            card->pid = pid;
            card->pend_pin = pin;
            card->pend_seq = hdr->seq;
            return card_fail_pending_open(card, out_fd, CRANOS_GPU_ERR_RENDERER);
        }
        card->pid = pid;
        card->sock_fd = sv[0];
        card->pend_pin = pin;
        card->pend_kind = CARD_PEND_OPEN;
        card->pend_opcode = hdr->opcode;
        card->pend_seq = hdr->seq;
        card->pend_deadline_ns = deadline_after_ms(g_worker_init_timeout_ms);
        return true;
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
            return card_start_take_window(card, out_fd, hdr, req.bytes);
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
        bool sent = card_worker_send_nb(card->sock_fd, &wreq, memfd);
        if (memfd >= 0) close(memfd);
        if (!sent) {
            card->pend_pin = pin;
            card->pend_opcode = hdr->opcode;
            card->pend_seq = hdr->seq;
            return card_fail_inflight_lost(card, out_fd);
        }
        card->pend_pin = pin;
        card->pend_kind = CARD_PEND_TAKE;
        card->pend_opcode = hdr->opcode;
        card->pend_seq = hdr->seq;
        card->pend_arg_kind = req.kind;
        card->pend_bytes = req.bytes;
        card->pend_deadline_ns = deadline_after_ms(g_worker_reply_timeout_ms);
        return true;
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
        if (!card_worker_send_nb(card->sock_fd, &wreq, -1)) {
            card->pend_opcode = hdr->opcode;
            card->pend_seq = hdr->seq;
            return card_fail_inflight_lost(card, out_fd);
        }
        card->pend_kind = CARD_PEND_GIVE;
        card->pend_opcode = hdr->opcode;
        card->pend_seq = hdr->seq;
        card->pend_arg_kind = req.id;
        /* Unmapping large multi-chunk ReadWindows can exceed a single worker reply budget;
         * give CARD_GIVE generous async headroom since Venus stays fully responsive. */
        int64_t give_timeout_ms = (int64_t)g_worker_reply_timeout_ms * 4;
        if (give_timeout_ms < 4000) give_timeout_ms = 4000;
        if (give_timeout_ms > 30000) give_timeout_ms = 30000;
        card->pend_deadline_ns = deadline_after_ms((int)give_timeout_ms);
        return true;
    }

    return send_msg(out_fd, hdr->opcode, CRANOS_GPU_ERR_INVALID,
                    CRANOS_GPU_HOST_CARD_GEN, hdr->seq, NULL, 0);
}

#endif /* CRANOS_CARD_SUPERVISOR_H */
