/* Shared UAPI between cranos_pfnmap.ko (privileged GPU-service micro-VM helper)
 * and cranos_gpu_service supervisor for resolving static non-movable VM_PFNMAP
 * DMA-BUF mappings (e.g., nvidia-drm sysmem/BAR1 blobs) into guest PFNs and
 * hardware PAT cache modes. */
#ifndef CRANOS_PFNMAP_UAPI_H
#define CRANOS_PFNMAP_UAPI_H

#include <linux/types.h>
#ifdef __KERNEL__
#include <linux/ioctl.h>
#else
#include <sys/ioctl.h>
#endif

#define CRANOS_PFNMAP_DEV_PATH  "/dev/cranos_pfnmap"
#define CRANOS_PFNMAP_MAX_RUNS  32768u

/* Effective x86 PAT wire cache class observed directly from hardware page table entries.
 * Values match VIRGL_RENDERER_MAP_CACHE_* / BlobCacheMode (mode 2 is the uncached wire
 * class folding x86 PAT UC and UC- to match Linux virtgpu_vram.c). */
#define CRANOS_PFNMAP_CACHE_UNKNOWN 0u
#define CRANOS_PFNMAP_CACHE_WB      1u
#define CRANOS_PFNMAP_CACHE_UC      2u
#define CRANOS_PFNMAP_CACHE_WC      3u

struct cranos_pfnmap_run {
    __u64 guest_pfn;
    __u64 page_count;
};

struct cranos_pfnmap_resolve_req {
    __u64 vaddr;      /* input: 4 KiB aligned userspace VA inside mmap(dmabuf_fd) */
    __u64 size;       /* input: 4 KiB aligned non-zero byte length */
    __u64 runs_ptr;   /* input: userspace pointer to cranos_pfnmap_run[max_runs] */
    __s32 dmabuf_fd;  /* input: open DMA-BUF fd owning the VMA */
    __u32 max_runs;   /* input: capacity (1..=CRANOS_PFNMAP_MAX_RUNS) */
    __u32 out_runs;   /* output: number of coalesced runs written */
    __u32 cache_mode; /* output: CRANOS_PFNMAP_CACHE_* (homogeneous across range) */
    __u32 reserved;   /* input: must be 0 */
    __u32 flags;      /* output: bit 0 = all pages pte_special */
};

#define CRANOS_PFNMAP_FLAG_ALL_SPECIAL 1u

#define CRANOS_PFNMAP_IOC_MAGIC   'C'
#define CRANOS_PFNMAP_IOC_RESOLVE _IOWR(CRANOS_PFNMAP_IOC_MAGIC, 1, struct cranos_pfnmap_resolve_req)

/* One sealed, fixed-size shmem object per open control fd. Closing the
 * last reference to the control fd releases the long-term page pins.
 * Default flags (0) require F_SEAL_FUTURE_WRITE (host pixel slots).
 * CRANOS_PFNMAP_PIN_WRITABLE allows shared RW mappings (compute queues/staging)
 * while still sealing size/seals against shrink or growth. */
#define CRANOS_PFNMAP_MAX_SLOT_BYTES (64u * 1024u * 1024u)
#define CRANOS_PFNMAP_PIN_WRITABLE   1u
struct cranos_pfnmap_pin_req {
    __u64 size;
    __u64 runs_ptr;
    __s32 memfd;
    __u32 max_runs;
    __u32 out_runs;
    __u32 flags;
};

#define CRANOS_PFNMAP_IOC_PIN _IOWR(CRANOS_PFNMAP_IOC_MAGIC, 2, struct cranos_pfnmap_pin_req)

/* Read-only DMA-BUF exporter for CranOS's IOMMU ReadWindow ([64 GiB, 128 GiB)).
 * The returned fd refuses CPU mmap (-EPERM) and only permits DMA_TO_DEVICE SGT
 * mappings with sg_page == NULL (DMA-addr-only SGT supported by NVIDIA open-rm). */
#define CRANOS_PFNMAP_WINDOW_GPA_BASE   (64ULL << 30)
#define CRANOS_PFNMAP_WINDOW_GPA_LIMIT  (128ULL << 30)
#define CRANOS_PFNMAP_WINDOW_ALIGN      (2ULL << 20)
#define CRANOS_PFNMAP_WINDOW_MAX_CHUNK  (256ULL << 20)

struct cranos_pfnmap_window_req {
    __u64 gpa;       /* input: 2 MiB-aligned GPA inside [64 GiB, 128 GiB) */
    __u64 size;      /* input: 2 MiB-aligned non-zero byte length <= 256 MiB */
    __s32 dmabuf_fd; /* output: O_RDONLY|O_CLOEXEC dma_buf fd */
    __u32 reserved;  /* input: must be 0 */
};

#define CRANOS_PFNMAP_IOC_WINDOW _IOWR(CRANOS_PFNMAP_IOC_MAGIC, 3, struct cranos_pfnmap_window_req)

#endif
