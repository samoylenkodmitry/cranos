/* Private SOCK_SEQPACKET protocol between cranos_gpu_service supervisor and
 * the unprivileged cranos_compute_worker child (#415 point 117). */
#ifndef CRANOS_CARD_WORKER_H
#define CRANOS_CARD_WORKER_H

#include <stdbool.h>
#include <stdint.h>
#include "protocol.h"

#define CRANOS_GPU_HOST_CARD_GEN    (CRANOS_GPU_HOST_BASE - 1u)
#define CRANOS_GPU_CARD_QUEUE_BYTES 0x10000u
#define CRANOS_GPU_CARD_OPEN_BYTES  (2u * (CRANOS_GPU_CARD_QUEUE_BYTES + 4096u))
#define CRANOS_GPU_CARD_MOST_SHARED (64u * 1024u * 1024u)
#define CRANOS_GPU_CARD_MAX_ALLOCS  1024u

#define CRANOS_GPU_CARD_KIND_VRAM   0u
#define CRANOS_GPU_CARD_KIND_SHARED 1u
#define CRANOS_GPU_CARD_KIND_WINDOW 2u

#define CRANOS_GPU_CARD_WINDOW_ALIGN      (2ull << 20)
#define CRANOS_GPU_CARD_WINDOW_CHUNK      (256ull << 20)
#define CRANOS_GPU_CARD_MAX_WINDOW        (64ull << 30)
#define CRANOS_GPU_CARD_MAX_WINDOW_CHUNKS 256u

struct cranos_gpu_card_open_resp {
    uint32_t compute_token;
    uint32_t copy_token;
    uint64_t address;
    uint64_t flags; /* 0 = hardware card, 1 = software */
    /* Followed by cranos_gpu_map_blob_resp + cranos_gpu_pfn_run[]. */
};

struct cranos_gpu_card_take_req {
    uint64_t kind;  /* 0 = card VRAM, 1 = shared RAM, 2 = read-only IOMMU weights window */
    uint64_t bytes; /* page-aligned (2 MiB-aligned for window), non-zero */
};

struct cranos_gpu_card_take_resp {
    uint64_t id;
    uint64_t address;
    /* Followed by cranos_gpu_map_blob_resp + cranos_gpu_pfn_run[] when kind == 1. */
};

struct cranos_gpu_card_give_req {
    uint64_t id;
};

_Static_assert(sizeof(struct cranos_gpu_card_open_resp) == 24, "card open ABI");
_Static_assert(sizeof(struct cranos_gpu_card_take_req) == 16, "card take req ABI");
_Static_assert(sizeof(struct cranos_gpu_card_take_resp) == 16, "card take resp ABI");
_Static_assert(sizeof(struct cranos_gpu_card_give_req) == 8, "card give req ABI");
_Static_assert(sizeof(struct cranos_gpu_card_open_resp)
               + sizeof(struct cranos_gpu_map_blob_resp)
               + (CRANOS_GPU_CARD_MOST_SHARED / 4096u) * sizeof(struct cranos_gpu_pfn_run)
               <= CRANOS_GPU_MAX_PAYLOAD, "card shared PFN runs exceed wire limit");

enum card_worker_op {
    CARD_WORKER_OPEN         = 1,
    CARD_WORKER_TAKE         = 2,
    CARD_WORKER_GIVE         = 3,
    CARD_WORKER_CLOSE        = 4,
    CARD_WORKER_WINDOW_BEGIN = 5,
    CARD_WORKER_WINDOW_CHUNK = 6,
};

struct card_worker_req {
    uint32_t op;
    uint32_t kind;
    uint64_t arg; /* bytes for OPEN/TAKE, allocation id for GIVE */
};

struct card_worker_resp {
    uint32_t status;
    uint32_t flags;         /* OPEN: 0 = hardware, 1 = software */
    uint32_t compute_token; /* OPEN */
    uint32_t copy_token;    /* OPEN */
    uint64_t id;            /* TAKE */
    uint64_t address;       /* OPEN / TAKE */
};

_Static_assert(sizeof(struct card_worker_req) == 16, "card worker req ABI");
_Static_assert(sizeof(struct card_worker_resp) == 32, "card worker resp ABI");

static inline bool card_valid_token(uint32_t token) {
    return (token & ~0x007F0FFFu) == 0u;
}

#endif /* CRANOS_CARD_WORKER_H */
