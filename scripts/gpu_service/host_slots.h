/* Supervisor-only pixel storage. Published pins outlive every worker
 * connection. Only the kernel can retire a published slot with FREE. */
#ifndef CRANOS_HOST_SLOTS_H
#define CRANOS_HOST_SLOTS_H

#include "protocol.h"
#include "cranos_pfnmap_uapi.h"

struct host_slot {
    int pin;
    struct cranos_gpu_host_alloc_resp reply;
    struct cranos_pfnmap_run runs[];
};

struct host_pool {
    struct host_slot *slots[CRANOS_GPU_HOST_SLOTS];
};

_Static_assert(sizeof(struct cranos_gpu_host_alloc_resp) == 24, "host allocation ABI");
_Static_assert(sizeof(struct cranos_gpu_host_encode_req) == 24, "host encode ABI");
_Static_assert(sizeof(struct cranos_gpu_host_free_req) == 16, "host revoke ABI");
_Static_assert(sizeof(struct cranos_gpu_host_alloc_resp)
               + CRANOS_PFNMAP_MAX_RUNS * sizeof(struct cranos_pfnmap_run)
               <= CRANOS_GPU_MAX_PAYLOAD, "host slot PFN runs exceed wire limit");

static bool host_pool_busy(const struct host_pool *pool) {
    for (unsigned i = 0; i < CRANOS_GPU_HOST_SLOTS; i++)
        if (pool->slots[i]) return true;
    return false;
}

static bool host_slot_matches(const struct host_pool *pool, uint32_t id, uint64_t token) {
    return id < CRANOS_GPU_HOST_SLOTS && pool->slots[id]
        && pool->slots[id]->reply.slot_generation == token;
}

static void host_slot_release(struct host_slot **ptr) {
    if (!*ptr) return;
    close((*ptr)->pin);
    free(*ptr);
    *ptr = NULL;
}

/* A fresh object gives each allocation zeroed pages. No writable mapping or
 * writable file descriptor survives this call. The module holds the file. */
static uint32_t host_slot_create(uint64_t bytes, struct host_slot **pending, int *reader) {
    static uint64_t next_token;
    if (!bytes || bytes > CRANOS_PFNMAP_MAX_SLOT_BYTES || next_token == UINT64_MAX)
        return CRANOS_GPU_ERR_CAPACITY;
    bytes = (bytes + 4095u) & ~UINT64_C(4095);
    uint32_t pages = bytes / 4096;
    struct host_slot *s = calloc(1, sizeof(*s) + pages * sizeof(*s->runs));
    if (!s) return CRANOS_GPU_ERR_CAPACITY;
    s->pin = open(CRANOS_PFNMAP_DEV_PATH, O_RDONLY | O_CLOEXEC);
    if (s->pin < 0) {
        free(s);
        return CRANOS_GPU_ERR_UNSUPPORTED;
    }
    int fd = memfd_create("cranos-pixels", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    int seals = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL | F_SEAL_FUTURE_WRITE;
    uint32_t status = CRANOS_GPU_ERR_CAPACITY;
    if (fd < 0 || ftruncate(fd, (off_t)bytes) || fcntl(fd, F_ADD_SEALS, seals)) goto fail;
    struct cranos_pfnmap_pin_req req = {
        .memfd = fd, .size = bytes, .runs_ptr = (uintptr_t)s->runs, .max_runs = pages,
    };
    if (ioctl(s->pin, CRANOS_PFNMAP_IOC_PIN, &req)) {
        if (errno == ENOTTY) status = CRANOS_GPU_ERR_UNSUPPORTED;
        goto fail;
    }
    if (!req.out_runs || req.out_runs > pages) goto fail;
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    *reader = open(path, O_RDONLY | O_CLOEXEC);
    if (*reader < 0) goto fail;
    close(fd);
    s->reply.slot_generation = ++next_token;
    s->reply.map.mapped_size = bytes;
    s->reply.map.map_info = CRANOS_PFNMAP_CACHE_WB;
    s->reply.map.pfn_run_count = req.out_runs;
    *pending = s;
    return CRANOS_GPU_OK;
fail:
    if (fd >= 0) close(fd);
    host_slot_release(&s);
    return status;
}

#endif
