/* Unprivileged compute worker for CranOS's local LLM queues (#415 point 117).
 *
 * Launched on demand by cranos_gpu_service with stdin (fd 0) bound to a private
 * AF_UNIX SOCK_SEQPACKET socket and UID isolated via worker_user.h.
 *
 * Hardware mode (compiled with -DCRANOS_COMPUTE_NVIDIA, default when present):
 *   Opens private Turing compute (0xC5C0) and copy (0xC5B5) channels through
 *   NVIDIA's open RM ioctls using supervisor-pinned shared memfds for USERD,
 *   GPFIFO rings, semaphores, command slots, error notifiers, and staging.
 *   After CARD_WORKER_OPEN, CranOS submits work directly via shared memory and
 *   the GPU doorbell register without touching this process.
 *
 * Software mode (--software, or builds without -DCRANOS_COMPUTE_NVIDIA):
 *   Maps the same shared memfds RW and manages synthetic GPU VAs and optional
 *   VRAM limits so CI and software-gpu-service emulator tests exercise the exact
 *   wire protocol, pin retention across crashes, and OOM handling.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "card_worker.h"

#ifdef CRANOS_COMPUTE_NVIDIA
#include "nvtypes.h"
#include "nvmisc.h"
#include "nvos.h"
#include "nvstatus.h"
#include "nv_escape.h"
#include "nv-ioctl.h"
#include "nv-ioctl-numbers.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "alloc/alloc_channel.h"
#include "class/cl0070.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cl2080_notification.h"
#include "class/clc46f.h"
#include "ctrl/ctrla06c.h"
#include "ctrl/ctrlc36f.h"

#ifndef NV01_ROOT_CLIENT
#define NV01_ROOT_CLIENT 0x41
#endif
#ifndef NV01_MEMORY_LOCAL_USER
#define NV01_MEMORY_LOCAL_USER 0x40
#endif
#ifndef NV01_MEMORY_SYSTEM_OS_DESCRIPTOR
#define NV01_MEMORY_SYSTEM_OS_DESCRIPTOR 0x71
#endif
#ifndef KEPLER_CHANNEL_GROUP_A
#define KEPLER_CHANNEL_GROUP_A 0xa06c
#endif
#ifndef FERMI_CONTEXT_SHARE_A
#define FERMI_CONTEXT_SHARE_A 0x9067
#endif
#ifndef FERMI_VASPACE_A
#define FERMI_VASPACE_A 0x90f1
#endif
#endif /* CRANOS_COMPUTE_NVIDIA */

#define VA_BASE        0x2000000000ull /* 128 GiB; above driver-reserved 4..4.5 GiB */
#define VA_WINDOW_BASE 0x8000000000ull /* 512 GiB; disjoint partition for RO ReadWindow */
#define VA_LIMIT       (1ull << 40)    /* 1 TiB; matches card_link.rs MOST_ADDRESS */
#define VA_ALIGN       (2ull << 20)    /* 2 MiB alignment + 2 MiB guard gap */

struct window_chunk {
    uint32_t rm_handle;
    uint64_t offset;
    uint64_t bytes;
};

struct alloc_entry {
    bool in_use;
    bool is_shared;
    bool is_window;
    uint32_t id;
    uint32_t rm_handle;
    uint64_t va;
    uint64_t span;
    uint64_t bytes;
    void *cpu;
    struct window_chunk *window_chunks;
    uint32_t window_count;
    uint32_t window_cap;
    uint64_t window_mapped;
};

struct worker_ctx {
    bool software;
    bool opened;
    uint64_t vram_limit;
    uint64_t vram_used;
    uint32_t window_chunk_delay_ms;
    uint32_t next_id;
    void *open_cpu;
    uint64_t open_va;
    uint64_t open_span;
    struct alloc_entry allocs[CRANOS_GPU_CARD_MAX_ALLOCS];
#ifdef CRANOS_COMPUTE_NVIDIA
    int ctl_fd;
    int dev_fd;
    NvHandle client;
    NvHandle device;
    NvHandle subdevice;
    NvHandle vaspace;
    NvHandle dma;
    NvHandle next_handle;
#endif
};

static uint64_t align_up_u64(uint64_t v, uint64_t align) {
    uint64_t rem = v % align;
    return rem ? v + (align - rem) : v;
}

static uint64_t va_span_for(uint64_t bytes) {
    return align_up_u64(bytes, VA_ALIGN) + VA_ALIGN;
}

/* First-fit GPU VA allocator over disjoint partitions:
 * - RW queues, VRAM slabs, and shared RAM: [VA_BASE, VA_WINDOW_BASE) (384 GiB)
 * - RO host-weight ReadWindow mappings:    [VA_WINDOW_BASE, VA_LIMIT) (512 GiB)
 * Partitioning ensures RW slabs never reuse a GPU VA or GMMU PDE previously mapped
 * read-only for a multi-GiB weights window while keeping first-fit VRAM VA reuse. */
static bool alloc_va_range(const struct worker_ctx *ctx, uint64_t bytes, bool is_window,
                           uint64_t *out_va, uint64_t *out_span) {
    uint64_t part_base = is_window ? VA_WINDOW_BASE : VA_BASE;
    uint64_t part_limit = is_window ? VA_LIMIT : VA_WINDOW_BASE;
    uint64_t span = va_span_for(bytes);
    if (span < bytes || span > part_limit - part_base) return false;

    uint64_t cand = part_base;
    for (;;) {
        if (cand > part_limit - span) return false;
        uint64_t end = cand + span;
        uint64_t conflict_end = 0;

        if (!is_window && ctx->open_span && cand < ctx->open_va + ctx->open_span && end > ctx->open_va) {
            conflict_end = ctx->open_va + ctx->open_span;
        }
        for (unsigned i = 0; i < CRANOS_GPU_CARD_MAX_ALLOCS; i++) {
            const struct alloc_entry *e = &ctx->allocs[i];
            if (!e->in_use) continue;
            if (cand < e->va + e->span && end > e->va) {
                uint64_t e_end = e->va + e->span;
                if (e_end > conflict_end) conflict_end = e_end;
            }
        }
        if (!conflict_end) {
            *out_va = cand;
            *out_span = span;
            return true;
        }
        cand = align_up_u64(conflict_end, VA_ALIGN);
    }
}

static uint32_t alloc_next_id(struct worker_ctx *ctx) {
    for (unsigned tries = 0; tries < CRANOS_GPU_CARD_MAX_ALLOCS + 2u; tries++) {
        uint32_t id = ++ctx->next_id;
        if (id == 0) id = ++ctx->next_id;
        bool used = false;
        for (unsigned i = 0; i < CRANOS_GPU_CARD_MAX_ALLOCS; i++) {
            if (ctx->allocs[i].in_use && ctx->allocs[i].id == id) {
                used = true;
                break;
            }
        }
        if (!used) return id;
    }
    return 0;
}

static struct alloc_entry *find_free_slot(struct worker_ctx *ctx) {
    for (unsigned i = 0; i < CRANOS_GPU_CARD_MAX_ALLOCS; i++) {
        if (!ctx->allocs[i].in_use) return &ctx->allocs[i];
    }
    return NULL;
}

static struct alloc_entry *find_alloc(struct worker_ctx *ctx, uint32_t id) {
    for (unsigned i = 0; i < CRANOS_GPU_CARD_MAX_ALLOCS; i++) {
        if (ctx->allocs[i].in_use && ctx->allocs[i].id == id) return &ctx->allocs[i];
    }
    return NULL;
}

static bool map_received_memfd(int fd, uint64_t bytes, void **out_ptr) {
    *out_ptr = NULL;
    if (fd < 0 || !bytes || (bytes & 4095u) != 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (uint64_t)st.st_size != bytes)
        return false;
    void *ptr = mmap(NULL, (size_t)bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) return false;
    *out_ptr = ptr;
    return true;
}

#ifdef CRANOS_COMPUTE_NVIDIA
static int rm_ioctl(int fd, unsigned nr, void *data, size_t size) {
    int rc;
    do {
        rc = ioctl(fd, _IOC(_IOC_READ | _IOC_WRITE, NV_IOCTL_MAGIC, nr, size), data);
    } while (rc < 0 && errno == EINTR);
    return rc;
}

static NvU32 rm_alloc(struct worker_ctx *ctx, NvHandle parent, NvU32 cls,
                      void *params, size_t size, NvHandle *out_handle) {
    NVOS64_PARAMETERS p = {
        .hRoot = ctx->client,
        .hObjectParent = parent,
        .hObjectNew = ctx->next_handle++,
        .hClass = cls,
        .pAllocParms = (NvP64)(uintptr_t)params,
        .paramsSize = (NvU32)size,
    };
    if (rm_ioctl(ctx->ctl_fd, NV_ESC_RM_ALLOC, &p, sizeof(p)) < 0) return NV_ERR_OPERATING_SYSTEM;
    *out_handle = p.hObjectNew;
    return p.status;
}

static NvU32 rm_control(struct worker_ctx *ctx, NvHandle object, NvU32 cmd,
                        void *params, size_t size) {
    NVOS54_PARAMETERS p = {
        .hClient = ctx->client,
        .hObject = object,
        .cmd = cmd,
        .params = (NvP64)(uintptr_t)params,
        .paramsSize = (NvU32)size,
    };
    if (rm_ioctl(ctx->ctl_fd, NV_ESC_RM_CONTROL, &p, sizeof(p)) < 0) return NV_ERR_OPERATING_SYSTEM;
    return p.status;
}

static NvU32 rm_free(struct worker_ctx *ctx, NvHandle parent, NvHandle obj) {
    NVOS00_PARAMETERS p = {
        .hRoot = ctx->client,
        .hObjectParent = parent,
        .hObjectOld = obj,
    };
    if (rm_ioctl(ctx->ctl_fd, NV_ESC_RM_FREE, &p, sizeof(p)) < 0) return NV_ERR_OPERATING_SYSTEM;
    return p.status;
}

static NvU32 rm_map_dma_flags(struct worker_ctx *ctx, NvHandle mem, uint64_t va,
                              uint64_t size, NvU32 extra_flags) {
    NVOS46_PARAMETERS p = {
        .hClient = ctx->client,
        .hDevice = ctx->device,
        .hDma = ctx->dma,
        .hMemory = mem,
        .length = size,
        .dmaOffset = va,
        .flags = DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE)
               | DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE)
               | extra_flags,
    };
    if (rm_ioctl(ctx->ctl_fd, NV_ESC_RM_MAP_MEMORY_DMA, &p, sizeof(p)) < 0)
        return NV_ERR_OPERATING_SYSTEM;
    if (!p.status && p.dmaOffset != va) return NV_ERR_INVALID_ADDRESS;
    return p.status;
}

static NvU32 rm_map_dma(struct worker_ctx *ctx, NvHandle mem, uint64_t va, uint64_t size) {
    return rm_map_dma_flags(ctx, mem, va, size, 0);
}

static NvU32 rm_register_dmabuf_ro(struct worker_ctx *ctx, int dmabuf_fd, uint64_t size,
                                   NvHandle *out_handle) {
    NV_OS_DESC_MEMORY_ALLOCATION_PARAMS p = {
        .type = NVOS32_TYPE_IMAGE,
        .flags = NVOS32_ALLOC_FLAGS_DEVICE_READ_ONLY
               | NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED,
        .attr = DRF_DEF(OS32, _ATTR, _LOCATION, _PCI)
              | DRF_DEF(OS32, _ATTR, _COHERENCY, _CACHED)
              | DRF_DEF(OS32, _ATTR, _PHYSICALITY, _NONCONTIGUOUS),
        .attr2 = DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES)
               | DRF_DEF(OS32, _ATTR2, _PROTECTION_DEVICE, _READ_ONLY),
        .descriptor = (NvP64)(uint64_t)(uint32_t)dmabuf_fd,
        .limit = size - 1u,
        .descriptorType = NVOS32_DESCRIPTOR_TYPE_OS_FILE_HANDLE,
    };
    return rm_alloc(ctx, ctx->device, NV01_MEMORY_SYSTEM_OS_DESCRIPTOR, &p, sizeof(p), out_handle);
}

static void rm_unmap_dma(struct worker_ctx *ctx, NvHandle mem, uint64_t va, uint64_t size) {
    NVOS47_PARAMETERS p = {
        .hClient = ctx->client,
        .hDevice = ctx->device,
        .hDma = ctx->dma,
        .hMemory = mem,
        .dmaOffset = va,
        .size = size,
    };
    int rc = rm_ioctl(ctx->ctl_fd, NV_ESC_RM_UNMAP_MEMORY_DMA, &p, sizeof(p));
    if (rc < 0 || p.status != 0) {
        fprintf(stderr,
                "cranos_compute_worker: rm_unmap_dma(mem=0x%x va=0x%llx size=0x%llx) failed rc=%d status=0x%x\n",
                mem,
                (unsigned long long)va,
                (unsigned long long)size,
                rc,
                p.status);
    }
}

static NvU32 rm_register_os_desc(struct worker_ctx *ctx, void *ptr, uint64_t size,
                                 NvHandle *out_handle) {
    NvHandle handle = ctx->next_handle++;
    nv_ioctl_nvos02_parameters_with_fd p = {
        .fd = -1,
        .params = {
            .hRoot = ctx->client,
            .hObjectParent = ctx->device,
            .hObjectNew = handle,
            .hClass = NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
            .pMemory = (NvP64)(uintptr_t)ptr,
            .limit = size - 1u,
            .flags = DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS)
                   | DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED)
                   | DRF_DEF(OS02, _FLAGS, _MAPPING, _NO_MAP),
        },
    };
    if (rm_ioctl(ctx->dev_fd, NV_ESC_RM_ALLOC_MEMORY, &p, sizeof(p)) < 0)
        return NV_ERR_OPERATING_SYSTEM;
    if (!p.params.status) *out_handle = handle;
    return p.params.status;
}

static NvU32 rm_create_channel(struct worker_ctx *ctx, NvU32 engine, NvU32 cls,
                               NvHandle userd_mem, uint64_t userd_off,
                               uint64_t gpfifo_va, NvHandle err_mem,
                               bool low_priority, uint32_t *out_token) {
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS g = {
        .hVASpace = ctx->vaspace,
        .engineType = engine,
    };
    NvHandle group = 0;
    NvU32 st = rm_alloc(ctx, ctx->device, KEPLER_CHANNEL_GROUP_A, &g, sizeof(g), &group);
    if (st) return st;

    NV_CHANNEL_ALLOC_PARAMS c = {
        .hObjectError = err_mem,
        .gpFifoOffset = gpfifo_va,
        .gpFifoEntries = 1024,
        .hUserdMemory = {userd_mem},
        .userdOffset = {userd_off},
        .engineType = engine,
    };
    if (engine == NV2080_ENGINE_TYPE_GRAPHICS) {
        NV_CTXSHARE_ALLOCATION_PARAMETERS x = {
            .hVASpace = ctx->vaspace,
            .flags = NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC,
        };
        NvHandle ctx_share = 0;
        st = rm_alloc(ctx, group, FERMI_CONTEXT_SHARE_A, &x, sizeof(x), &ctx_share);
        if (st) return st;
        c.hContextShare = ctx_share;
    }

    NvHandle ch = 0;
    st = rm_alloc(ctx, group, 0xc46f, &c, sizeof(c), &ch);
    if (st) return st;

    NvHandle eng = 0;
    st = rm_alloc(ctx, ch, cls, NULL, 0, &eng);
    if (st) return st;

    if (low_priority) {
        NVA06C_CTRL_SET_INTERLEAVE_LEVEL_PARAMS il = {.tsgInterleaveLevel = 1};
        (void)rm_control(ctx, group, NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL, &il, sizeof(il));
        NVA06C_CTRL_SET_TIMESLICE_PARAMS ts = {.timesliceUs = 2000};
        (void)rm_control(ctx, group, NVA06C_CTRL_CMD_SET_TIMESLICE, &ts, sizeof(ts));
    }

    NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS go = {.bEnable = NV_TRUE};
    st = rm_control(ctx, group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &go, sizeof(go));
    if (st) return st;

    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS tok = {0};
    st = rm_control(ctx, ch, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &tok, sizeof(tok));
    if (st) return st;

    *out_token = tok.workSubmitToken;
    return 0;
}

static uint32_t nv_open(struct worker_ctx *ctx, void *open_cpu, struct card_worker_resp *resp) {
    ctx->ctl_fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (ctx->ctl_fd < 0) return CRANOS_GPU_ERR_UNSUPPORTED;
    ctx->dev_fd = open("/dev/nvidia0", O_RDWR | O_CLOEXEC);
    if (ctx->dev_fd < 0) return CRANOS_GPU_ERR_UNSUPPORTED;

    nv_ioctl_register_fd_t reg = {.ctl_fd = ctx->ctl_fd};
    if (rm_ioctl(ctx->dev_fd, NV_ESC_REGISTER_FD, &reg, sizeof(reg)) < 0)
        return CRANOS_GPU_ERR_RENDERER;

    NvHandle root = 0;
    NVOS64_PARAMETERS rp = {
        .hClass = NV01_ROOT_CLIENT,
        .pAllocParms = (NvP64)(uintptr_t)&root,
        .paramsSize = sizeof(root),
    };
    if (rm_ioctl(ctx->ctl_fd, NV_ESC_RM_ALLOC, &rp, sizeof(rp)) < 0 || rp.status)
        return CRANOS_GPU_ERR_RENDERER;
    ctx->client = rp.hObjectNew;
    ctx->next_handle = 0xcafe0001u;

    NV0080_ALLOC_PARAMETERS d = {
        .hClientShare = ctx->client,
        .vaMode = NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES,
    };
    if (rm_alloc(ctx, ctx->client, NV01_DEVICE_0, &d, sizeof(d), &ctx->device))
        return CRANOS_GPU_ERR_RENDERER;

    NV2080_ALLOC_PARAMETERS s = {0};
    if (rm_alloc(ctx, ctx->device, NV20_SUBDEVICE_0, &s, sizeof(s), &ctx->subdevice))
        return CRANOS_GPU_ERR_RENDERER;

    NV_VASPACE_ALLOCATION_PARAMETERS v = {.index = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW};
    if (rm_alloc(ctx, ctx->device, FERMI_VASPACE_A, &v, sizeof(v), &ctx->vaspace))
        return CRANOS_GPU_ERR_RENDERER;

    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS vm = {.hVASpace = ctx->vaspace};
    if (rm_alloc(ctx, ctx->device, NV01_MEMORY_VIRTUAL, &vm, sizeof(vm), &ctx->dma))
        return CRANOS_GPU_ERR_RENDERER;

    uint64_t va = 0, span = 0;
    if (!alloc_va_range(ctx, CRANOS_GPU_CARD_OPEN_BYTES, false, &va, &span))
        return CRANOS_GPU_ERR_CAPACITY;

    NvHandle queues_mem = 0, compute_err = 0, copy_err = 0;
    uint64_t queues_bytes = 2u * CRANOS_GPU_CARD_QUEUE_BYTES;
    if (rm_register_os_desc(ctx, open_cpu, queues_bytes, &queues_mem))
        return CRANOS_GPU_ERR_RENDERER;
    if (rm_map_dma(ctx, queues_mem, va, queues_bytes))
        return CRANOS_GPU_ERR_RENDERER;
    if (rm_register_os_desc(ctx, (char *)open_cpu + queues_bytes, 4096u, &compute_err))
        return CRANOS_GPU_ERR_RENDERER;
    if (rm_register_os_desc(ctx, (char *)open_cpu + queues_bytes + 4096u, 4096u, &copy_err))
        return CRANOS_GPU_ERR_RENDERER;

    uint32_t compute_tok = 0, copy_tok = 0;
    if (rm_create_channel(ctx, NV2080_ENGINE_TYPE_GRAPHICS, 0xc5c0,
                          queues_mem, 0, va + 0x4000u, compute_err, true, &compute_tok))
        return CRANOS_GPU_ERR_RENDERER;

    NvU32 copy_st = NV_ERR_GENERIC;
    for (int i = 2; i <= 4; i++) {
        copy_st = rm_create_channel(ctx, NV2080_ENGINE_TYPE_COPY(i), 0xc5b5,
                                    queues_mem, CRANOS_GPU_CARD_QUEUE_BYTES,
                                    va + CRANOS_GPU_CARD_QUEUE_BYTES + 0x4000u,
                                    copy_err, false, &copy_tok);
        if (!copy_st) break;
    }
    if (copy_st) return CRANOS_GPU_ERR_RENDERER;
    if (!card_valid_token(compute_tok) || !card_valid_token(copy_tok) || compute_tok == copy_tok)
        return CRANOS_GPU_ERR_RENDERER;

    ctx->open_va = va;
    ctx->open_span = span;
    resp->status = CRANOS_GPU_OK;
    resp->flags = 0;
    resp->compute_token = compute_tok;
    resp->copy_token = copy_tok;
    resp->address = va;
    return CRANOS_GPU_OK;
}

static uint32_t nv_take(struct worker_ctx *ctx, bool is_shared, uint64_t bytes,
                        void *cpu, struct alloc_entry *slot) {
    uint64_t va = 0, span = 0;
    if (!alloc_va_range(ctx, bytes, false, &va, &span)) return CRANOS_GPU_ERR_CAPACITY;

    NvHandle handle = 0;
    if (is_shared) {
        if (rm_register_os_desc(ctx, cpu, bytes, &handle)) return CRANOS_GPU_ERR_CAPACITY;
    } else {
        bool huge = bytes >= (2ull << 20) && (bytes & ((2ull << 20) - 1u)) == 0;
        NV_MEMORY_ALLOCATION_PARAMS p = {
            .owner = ctx->client,
            .type = NVOS32_TYPE_IMAGE,
            .size = bytes,
            .alignment = huge ? (2u << 20) : 4096u,
            .flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED
                   | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED
                   | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE
                   | NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM,
            .attr = (huge ? DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _HUGE) : 0u)
                  | DRF_DEF(OS32, _ATTR, _PHYSICALITY, _ALLOW_NONCONTIGUOUS),
            .attr2 = DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES)
                   | (huge ? DRF_DEF(OS32, _ATTR2, _PAGE_SIZE_HUGE, _2MB) : 0u),
        };
        if (rm_alloc(ctx, ctx->device, NV01_MEMORY_LOCAL_USER, &p, sizeof(p), &handle))
            return CRANOS_GPU_ERR_CAPACITY;
    }
    if (rm_map_dma(ctx, handle, va, bytes)) {
        (void)rm_free(ctx, ctx->device, handle);
        return CRANOS_GPU_ERR_CAPACITY;
    }
    slot->rm_handle = handle;
    slot->va = va;
    slot->span = span;
    return CRANOS_GPU_OK;
}

static uint32_t nv_map_window_chunk(struct worker_ctx *ctx, struct alloc_entry *slot,
                                    int dmabuf_fd, uint64_t offset, uint64_t bytes) {
    NvHandle handle = 0;
    if (rm_register_dmabuf_ro(ctx, dmabuf_fd, bytes, &handle))
        return CRANOS_GPU_ERR_RENDERER;
    if (rm_map_dma_flags(ctx, handle, slot->va + offset, bytes,
                         DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_ONLY))) {
        (void)rm_free(ctx, ctx->device, handle);
        return CRANOS_GPU_ERR_CAPACITY;
    }
    slot->window_chunks[slot->window_count++] = (struct window_chunk){
        .rm_handle = handle,
        .offset = offset,
        .bytes = bytes,
    };
    return CRANOS_GPU_OK;
}

static void nv_give(struct worker_ctx *ctx, struct alloc_entry *slot) {
    if (slot->is_window) {
        for (uint32_t i = 0; i < slot->window_count; i++) {
            rm_unmap_dma(ctx, slot->window_chunks[i].rm_handle,
                         slot->va + slot->window_chunks[i].offset,
                         slot->window_chunks[i].bytes);
            (void)rm_free(ctx, ctx->device, slot->window_chunks[i].rm_handle);
        }
        return;
    }
    rm_unmap_dma(ctx, slot->rm_handle, slot->va, slot->bytes);
    (void)rm_free(ctx, ctx->device, slot->rm_handle);
}

static void nv_close(struct worker_ctx *ctx) {
    if (ctx->ctl_fd >= 0 && ctx->client) {
        /* Freeing the root client synchronously marks both channels dead and
         * unpins all OS descriptors inside nvidia.ko before this ioctl returns. */
        (void)rm_free(ctx, ctx->client, ctx->client);
        ctx->client = 0;
    }
    if (ctx->dev_fd >= 0) {
        close(ctx->dev_fd);
        ctx->dev_fd = -1;
    }
    if (ctx->ctl_fd >= 0) {
        close(ctx->ctl_fd);
        ctx->ctl_fd = -1;
    }
}
#endif /* CRANOS_COMPUTE_NVIDIA */

static void teardown_all(struct worker_ctx *ctx) {
#ifdef CRANOS_COMPUTE_NVIDIA
    if (!ctx->software) nv_close(ctx);
#endif
    for (unsigned i = 0; i < CRANOS_GPU_CARD_MAX_ALLOCS; i++) {
        struct alloc_entry *e = &ctx->allocs[i];
        if (!e->in_use) continue;
        if (e->is_shared && e->cpu) munmap(e->cpu, (size_t)e->bytes);
        free(e->window_chunks);
        memset(e, 0, sizeof(*e));
    }
    if (ctx->open_cpu) {
        munmap(ctx->open_cpu, CRANOS_GPU_CARD_OPEN_BYTES);
        ctx->open_cpu = NULL;
    }
    ctx->open_va = 0;
    ctx->open_span = 0;
    ctx->vram_used = 0;
    ctx->opened = false;
}

static bool recv_req(int sock, struct card_worker_req *req, int *out_fd) {
    *out_fd = -1;
    struct iovec iov = {.iov_base = req, .iov_len = sizeof(*req)};
    union {
        struct cmsghdr align;
        char buf[CMSG_SPACE(sizeof(int))];
    } control = {0};
    struct msghdr msg = {
        .msg_iov = &iov,
        .msg_iovlen = 1,
        .msg_control = control.buf,
        .msg_controllen = sizeof(control.buf),
    };
    ssize_t n;
    do {
        n = recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return false;

    for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
            size_t count = (cm->cmsg_len - CMSG_LEN(0)) / sizeof(int);
            int *fds = (int *)CMSG_DATA(cm);
            for (size_t i = 0; i < count; i++) {
                if (*out_fd < 0) *out_fd = fds[i];
                else close(fds[i]);
            }
        }
    }
    if (n != (ssize_t)sizeof(*req) || (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC))) {
        if (*out_fd >= 0) {
            close(*out_fd);
            *out_fd = -1;
        }
        return false;
    }
    return true;
}

static bool send_resp(int sock, const struct card_worker_resp *resp) {
    ssize_t n;
    do {
        n = send(sock, resp, sizeof(*resp), MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
    return n == (ssize_t)sizeof(*resp);
}

int main(int argc, char **argv) {
    struct worker_ctx ctx = {
#ifdef CRANOS_COMPUTE_NVIDIA
        .software = false,
        .ctl_fd = -1,
        .dev_fd = -1,
#else
        .software = true,
#endif
    };
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--software") == 0) {
            ctx.software = true;
        } else if (strcmp(argv[i], "--vram-limit-bytes") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long long lim = strtoull(argv[++i], &end, 0);
            if (!end || *end != '\0') return 2;
            ctx.vram_limit = lim;
        } else if (strcmp(argv[i], "--window-chunk-delay-ms") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long long ms = strtoull(argv[++i], &end, 0);
            if (!end || *end != '\0' || ms > 10000ull) return 2;
            ctx.window_chunk_delay_ms = (uint32_t)ms;
        } else {
            return 2;
        }
    }
    if (!ctx.software) ctx.window_chunk_delay_ms = 0;

    int kind = 0;
    socklen_t klen = sizeof(kind);
    struct sockaddr_un peer;
    socklen_t plen = sizeof(peer);
    if (getsockopt(0, SOL_SOCKET, SO_TYPE, &kind, &klen) != 0 || kind != SOCK_SEQPACKET
        || getpeername(0, (struct sockaddr *)&peer, &plen) != 0 || peer.sun_family != AF_UNIX) {
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);

    struct card_worker_req req;
    int fd = -1;
    while (recv_req(0, &req, &fd)) {
        struct card_worker_resp resp = {.status = CRANOS_GPU_ERR_INVALID};

        if (req.op == CARD_WORKER_OPEN) {
            if (ctx.opened || req.arg != CRANOS_GPU_CARD_OPEN_BYTES || fd < 0) {
                if (fd >= 0) close(fd);
                resp.status = ctx.opened ? CRANOS_GPU_ERR_DUPLICATE : CRANOS_GPU_ERR_INVALID;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            void *ptr = NULL;
            bool mapped = map_received_memfd(fd, CRANOS_GPU_CARD_OPEN_BYTES, &ptr);
            close(fd);
            fd = -1;
            if (!mapped) {
                resp.status = CRANOS_GPU_ERR_INVALID;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            memset(ptr, 0, CRANOS_GPU_CARD_OPEN_BYTES);
            ctx.open_cpu = ptr;

            if (ctx.software) {
                uint64_t va = 0, span = 0;
                if (!alloc_va_range(&ctx, CRANOS_GPU_CARD_OPEN_BYTES, false, &va, &span)) {
                    teardown_all(&ctx);
                    resp.status = CRANOS_GPU_ERR_CAPACITY;
                } else {
                    ctx.open_va = va;
                    ctx.open_span = span;
                    ctx.opened = true;
                    resp.status = CRANOS_GPU_OK;
                    resp.flags = 1;
                    resp.compute_token = 0x00010001u;
                    resp.copy_token = 0x00010002u;
                    resp.address = va;
                }
            } else {
#ifdef CRANOS_COMPUTE_NVIDIA
                uint32_t st = nv_open(&ctx, ptr, &resp);
                if (st == CRANOS_GPU_OK) {
                    ctx.opened = true;
                } else {
                    teardown_all(&ctx);
                    resp.status = st;
                }
#else
                teardown_all(&ctx);
                resp.status = CRANOS_GPU_ERR_UNSUPPORTED;
#endif
            }
            if (!send_resp(0, &resp)) break;
            if (!ctx.opened) break;
            continue;
        }

        if (req.op == CARD_WORKER_CLOSE) {
            if (fd >= 0) close(fd);
            teardown_all(&ctx);
            resp.status = CRANOS_GPU_OK;
            (void)send_resp(0, &resp);
            return 0;
        }

        if (!ctx.opened) {
            if (fd >= 0) close(fd);
            resp.status = CRANOS_GPU_ERR_INVALID;
            if (!send_resp(0, &resp)) break;
            continue;
        }

        if (req.op == CARD_WORKER_TAKE) {
            bool is_shared = (req.kind == CRANOS_GPU_CARD_KIND_SHARED);
            bool valid_kind = (req.kind == CRANOS_GPU_CARD_KIND_VRAM || is_shared);
            bool valid_fd = is_shared ? (fd >= 0) : (fd < 0);
            if (!valid_kind || !valid_fd || req.arg == 0 || (req.arg & 4095u) != 0
                || (is_shared && req.arg > CRANOS_GPU_CARD_MOST_SHARED)
                || (!is_shared && req.arg > VA_LIMIT)) {
                if (fd >= 0) close(fd);
                resp.status = CRANOS_GPU_ERR_INVALID;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            struct alloc_entry *slot = find_free_slot(&ctx);
            uint32_t id = slot ? alloc_next_id(&ctx) : 0;
            if (!slot || id == 0) {
                if (fd >= 0) close(fd);
                resp.status = CRANOS_GPU_ERR_CAPACITY;
                if (!send_resp(0, &resp)) break;
                continue;
            }

            void *cpu = NULL;
            if (is_shared) {
                bool mapped = map_received_memfd(fd, req.arg, &cpu);
                close(fd);
                fd = -1;
                if (!mapped) {
                    resp.status = CRANOS_GPU_ERR_INVALID;
                    if (!send_resp(0, &resp)) break;
                    continue;
                }
            }

            memset(slot, 0, sizeof(*slot));
            uint32_t st = CRANOS_GPU_OK;
            if (ctx.software) {
                if (!is_shared && ctx.vram_limit && (req.arg > ctx.vram_limit || ctx.vram_used > ctx.vram_limit - req.arg)) {
                    st = CRANOS_GPU_ERR_CAPACITY;
                } else if (!alloc_va_range(&ctx, req.arg, false, &slot->va, &slot->span)) {
                    st = CRANOS_GPU_ERR_CAPACITY;
                }
            } else {
#ifdef CRANOS_COMPUTE_NVIDIA
                st = nv_take(&ctx, is_shared, req.arg, cpu, slot);
#else
                st = CRANOS_GPU_ERR_UNSUPPORTED;
#endif
            }
            if (st != CRANOS_GPU_OK) {
                if (cpu) munmap(cpu, (size_t)req.arg);
                memset(slot, 0, sizeof(*slot));
                resp.status = st;
            } else {
                slot->in_use = true;
                slot->is_shared = is_shared;
                slot->id = id;
                slot->bytes = req.arg;
                slot->cpu = cpu;
                if (!is_shared) ctx.vram_used += req.arg;
                resp.status = CRANOS_GPU_OK;
                resp.id = id;
                resp.address = slot->va;
            }
            if (!send_resp(0, &resp)) break;
            continue;
        }

        if (req.op == CARD_WORKER_WINDOW_BEGIN) {
            if (fd >= 0) close(fd);
            if (req.kind != 0 || req.arg < CRANOS_GPU_CARD_WINDOW_ALIGN
                || req.arg > CRANOS_GPU_CARD_MAX_WINDOW
                || (req.arg & (CRANOS_GPU_CARD_WINDOW_ALIGN - 1u)) != 0) {
                resp.status = CRANOS_GPU_ERR_INVALID;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            struct alloc_entry *slot = find_free_slot(&ctx);
            uint32_t id = slot ? alloc_next_id(&ctx) : 0;
            uint64_t cap = (req.arg + CRANOS_GPU_CARD_WINDOW_CHUNK - 1u) / CRANOS_GPU_CARD_WINDOW_CHUNK;
            if (!slot || id == 0 || cap == 0 || cap > CRANOS_GPU_CARD_MAX_WINDOW_CHUNKS) {
                resp.status = CRANOS_GPU_ERR_CAPACITY;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            uint64_t va = 0, span = 0;
            if (!alloc_va_range(&ctx, req.arg, true, &va, &span)) {
                resp.status = CRANOS_GPU_ERR_CAPACITY;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            struct window_chunk *chunks = calloc((size_t)cap, sizeof(*chunks));
            if (!chunks) {
                resp.status = CRANOS_GPU_ERR_CAPACITY;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            memset(slot, 0, sizeof(*slot));
            slot->in_use = true;
            slot->is_window = true;
            slot->id = id;
            slot->va = va;
            slot->span = span;
            slot->bytes = req.arg;
            slot->window_chunks = chunks;
            slot->window_cap = (uint32_t)cap;
            resp.status = CRANOS_GPU_OK;
            resp.id = id;
            resp.address = va;
            if (!send_resp(0, &resp)) break;
            continue;
        }

        if (req.op == CARD_WORKER_WINDOW_CHUNK) {
            struct alloc_entry *slot = req.kind ? find_alloc(&ctx, req.kind) : NULL;
            if (fd < 0 || !slot || !slot->is_window
                || req.arg < CRANOS_GPU_CARD_WINDOW_ALIGN
                || req.arg > CRANOS_GPU_CARD_WINDOW_CHUNK
                || (req.arg & (CRANOS_GPU_CARD_WINDOW_ALIGN - 1u)) != 0
                || slot->window_count >= slot->window_cap
                || req.arg > slot->bytes - slot->window_mapped) {
                if (fd >= 0) close(fd);
                resp.status = CRANOS_GPU_ERR_INVALID;
                if (!send_resp(0, &resp)) break;
                continue;
            }
            uint32_t st = CRANOS_GPU_OK;
            if (ctx.software) {
                if (ctx.window_chunk_delay_ms > 0) {
                    struct timespec slp = {
                        .tv_sec = ctx.window_chunk_delay_ms / 1000u,
                        .tv_nsec = (long)(ctx.window_chunk_delay_ms % 1000u) * 1000000L,
                    };
                    nanosleep(&slp, NULL);
                }
                slot->window_chunks[slot->window_count++] = (struct window_chunk){
                    .rm_handle = 0,
                    .offset = slot->window_mapped,
                    .bytes = req.arg,
                };
            } else {
#ifdef CRANOS_COMPUTE_NVIDIA
                st = nv_map_window_chunk(&ctx, slot, fd, slot->window_mapped, req.arg);
#else
                st = CRANOS_GPU_ERR_UNSUPPORTED;
#endif
            }
            close(fd);
            fd = -1;
            if (st == CRANOS_GPU_OK) {
                slot->window_mapped += req.arg;
            }
            resp.status = st;
            if (!send_resp(0, &resp)) break;
            continue;
        }

        if (req.op == CARD_WORKER_GIVE) {
            if (fd >= 0) close(fd);
            struct alloc_entry *slot = (req.arg > 0 && req.arg <= UINT32_MAX)
                                       ? find_alloc(&ctx, (uint32_t)req.arg)
                                       : NULL;
            if (!slot) {
                resp.status = CRANOS_GPU_ERR_INVALID;
                if (!send_resp(0, &resp)) break;
                continue;
            }
#ifdef CRANOS_COMPUTE_NVIDIA
            if (!ctx.software) nv_give(&ctx, slot);
#endif
            if (slot->is_shared) {
                if (slot->cpu) munmap(slot->cpu, (size_t)slot->bytes);
            } else if (slot->is_window) {
                free(slot->window_chunks);
            } else {
                ctx.vram_used -= slot->bytes;
            }
            memset(slot, 0, sizeof(*slot));
            resp.status = CRANOS_GPU_OK;
            if (!send_resp(0, &resp)) break;
            continue;
        }

        if (fd >= 0) close(fd);
        if (!send_resp(0, &resp)) break;
    }

    teardown_all(&ctx);
    return 0;
}
