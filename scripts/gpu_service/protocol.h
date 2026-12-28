/* Bounded binary wire protocol between CranOS hypervisor (0xD000_5000) and
 * the on-demand Linux GPU-service micro-VM daemon (`cranos_gpu_service`). */
#ifndef CRANOS_GPU_SERVICE_PROTOCOL_H
#define CRANOS_GPU_SERVICE_PROTOCOL_H

#include <stdint.h>

#define CRANOS_GPU_MAGIC            0x43475055u /* "CGPU" */
#define CRANOS_GPU_PROTO_VERSION    1u
#define CRANOS_GPU_MAX_PAYLOAD      (1024u * 1024u)
#define CRANOS_GPU_MAX_CLIENTS      8u
#define CRANOS_GPU_CAPSET_VENUS     4u

enum cranos_gpu_opcode {
    CRANOS_GPU_OP_HELLO            = 1,
    CRANOS_GPU_OP_CLIENT_OPEN      = 2,
    CRANOS_GPU_OP_CLIENT_CLOSE     = 3,
    CRANOS_GPU_OP_GET_CAPSET       = 4,
    CRANOS_GPU_OP_CTX_CREATE       = 5,
    CRANOS_GPU_OP_CTX_DESTROY      = 6,
    CRANOS_GPU_OP_SUBMIT_CMD       = 7,
    CRANOS_GPU_OP_CREATE_BLOB      = 8,
    CRANOS_GPU_OP_MAP_BLOB         = 9,
    CRANOS_GPU_OP_UNMAP_BLOB       = 10,
    CRANOS_GPU_OP_UNREF_RESOURCE   = 11,
    CRANOS_GPU_OP_CREATE_FENCE     = 12,
    CRANOS_GPU_OP_POLL_FENCES      = 13,
    CRANOS_GPU_OP_EXPORT_BLOB_INFO   = 14,
    CRANOS_GPU_OP_PING_WORKER        = 15,
    CRANOS_GPU_OP_CONFIRM_REVOCATION  = 16,
    CRANOS_GPU_OP_CTX_ATTACH_RESOURCE = 17,
    CRANOS_GPU_OP_CTX_DETACH_RESOURCE = 18,
    CRANOS_GPU_OP_NVENC_INIT          = 19,
    CRANOS_GPU_OP_NVENC_BIND_RESOURCE = 20,
    CRANOS_GPU_OP_NVENC_ENCODE_SLOT   = 21,
    CRANOS_GPU_OP_NVENC_UNBIND_SLOT   = 22,
    CRANOS_GPU_OP_NVENC_SHUTDOWN      = 23,
    CRANOS_GPU_OP_NVENC_READ_CHUNK    = 24,
    CRANOS_GPU_OP_RENDERER_DRAIN      = 25,
    CRANOS_GPU_OP_DISPLAY_COPY        = 26,
    CRANOS_GPU_OP_FENCE_READY         = 27,
    /* create_fence_req + nonempty word-aligned Venus stream. Reply as CREATE_FENCE. */
    CRANOS_GPU_OP_SUBMIT_FENCED       = 28,
    CRANOS_GPU_OP_ALLOC_HOST_SLOT     = 29,
    CRANOS_GPU_OP_ENCODE_HOST_SLOT    = 30,
    CRANOS_GPU_OP_FREE_HOST_SLOT         = 31,
    CRANOS_GPU_OP_DISPLAY_SET_MODE       = 32,
    CRANOS_GPU_OP_DISPLAY_SCANOUT_SETUP  = 33,
    CRANOS_GPU_OP_DISPLAY_SCANOUT_BLIT   = 34,
    CRANOS_GPU_OP_CARD_OPEN              = 35,
    CRANOS_GPU_OP_CARD_TAKE              = 36,
    CRANOS_GPU_OP_CARD_GIVE              = 37,
    CRANOS_GPU_OP_CARD_CLOSE             = 38,
    CRANOS_GPU_OP_CARD_LOST              = 39,
    CRANOS_GPU_OP_GPU_TELEMETRY          = 40,
    /* The files of a container from an earlier power-on. The next CLIENT_OPEN of this container uses them. The next
     * CLIENT_OPEN without a container uses the files for the number 0. An older service refuses them. */
    CRANOS_GPU_OP_SHADERS_GIVE           = 41,
    /* The files of a container after the end of its worker. */
    CRANOS_GPU_OP_SHADERS_TAKE           = 42,
};

enum cranos_gpu_status {
    CRANOS_GPU_OK                  = 0,
    CRANOS_GPU_ERR_INVALID         = 1,
    CRANOS_GPU_ERR_UNKNOWN_CLIENT  = 2,
    CRANOS_GPU_ERR_CAPACITY        = 3,
    CRANOS_GPU_ERR_DUPLICATE       = 4,
    CRANOS_GPU_ERR_WORKER_DEAD     = 5,
    CRANOS_GPU_ERR_RENDERER        = 6,
    CRANOS_GPU_ERR_UNSUPPORTED     = 7,
};

struct cranos_gpu_msg_hdr {
    uint32_t magic;
    uint16_t version;
    uint16_t opcode;
    uint32_t status_or_flags;
    uint32_t payload_len;
    uint32_t client_generation;
    uint32_t reserved;
    uint64_t seq;
};

struct cranos_gpu_hello_resp {
    uint32_t max_clients;
    uint32_t venus_capset_max_ver;
    uint32_t venus_capset_max_size;
    uint32_t nvenc_available;
};

#define CRANOS_GPU_CLIENT_FLAG_RENDERER_DRAIN 1u
/* CLIENT_OPEN request and response. Allow FENCE_READY with seq zero.
 * Ordinary POLL_FENCES requests and responses remain independent. */
#define CRANOS_GPU_CLIENT_FLAG_FENCE_READY 2u
#define CRANOS_GPU_CLIENT_FLAG_SUBMIT_FENCED 4u
/* Arm the renderer watch before replying. The host retains a timed safety poll. */
#define CRANOS_GPU_CLIENT_FLAG_EVENT_FIRST 8u

/* The request can be empty. Else it names the container of the guest, see shader_store.h. An older service
 * ignores it. */
struct cranos_gpu_client_open_req {
    uint64_t container;
};

/* The files of one container, see shader_files.h. A larger set stays only in the service. */
#define CRANOS_GPU_MAX_SHADER_FILES (32u * 1024u * 1024u)

/* The bytes follow. The offset 0 starts a new set. */
struct cranos_gpu_shaders_give_req {
    uint64_t container;
    uint64_t offset;
};

/* The offset 0 reads the files again. The answer has the size of the set and then its bytes from this offset. The
 * size is 0 when there is nothing, while a worker of the container runs and when the set is too large. */
struct cranos_gpu_shaders_take_req {
    uint64_t container;
    uint64_t offset;
};

struct cranos_gpu_shaders_take_resp {
    uint64_t size;
};

struct cranos_gpu_client_open_resp {
    uint32_t worker_pid;
    uint32_t venus_capset_max_ver;
    uint32_t venus_capset_max_size;
    uint32_t flags;
};

struct cranos_gpu_get_capset_req {
    uint32_t capset_id;
    uint32_t capset_version;
};

struct cranos_gpu_ctx_create_req {
    uint32_t ctx_id;
    uint32_t ctx_flags;
    uint32_t name_len;
    uint32_t reserved;
    /* Followed by name_len bytes of UTF-8 context name. */
};

struct cranos_gpu_ctx_destroy_req {
    uint32_t ctx_id;
};

struct cranos_gpu_ctx_resource_req {
    uint32_t ctx_id;
    uint32_t res_handle;
};

struct cranos_gpu_submit_cmd_req {
    uint32_t ctx_id;
    uint32_t ndw;
    /* Followed by ndw * 4 bytes of Venus command stream. */
};

struct cranos_gpu_create_blob_req {
    uint32_t res_handle;
    uint32_t ctx_id;
    uint32_t blob_mem;
    uint32_t blob_flags;
    uint64_t blob_id;
    uint64_t size;
};

struct cranos_gpu_create_blob_resp {
    uint32_t map_info;
    uint32_t reserved;
};

/* A completed, dedicated, single-plane BGRX image at offset zero.
 * The owning renderer compares create_seq with the live resource's tag. */
struct cranos_gpu_display_copy_req {
    uint32_t res_handle;
    uint32_t width, height, pitch;
    uint64_t create_seq;
};

struct cranos_gpu_resource_req {
    uint32_t res_handle;
};

struct cranos_gpu_map_blob_req {
    uint32_t res_handle;
    uint32_t reserved;
    uint64_t pin_id;
};

struct cranos_gpu_confirm_revocation_req {
    uint64_t pin_id;
};

struct cranos_gpu_map_blob_resp {
    uint64_t mapped_size;
    uint32_t map_info;
    uint32_t pfn_run_count;
    /* Followed by pfn_run_count entries of cranos_gpu_pfn_run collected from the
     * supervisor's own SCM_RIGHTS-pinned mmap (independent of worker lifetime until
     * CRANOS_GPU_OP_CONFIRM_REVOCATION is received and any dying worker is reaped). */
};

struct cranos_gpu_pfn_run {
    uint64_t guest_pfn;
    uint64_t page_count;
};

struct cranos_gpu_create_fence_req {
    uint32_t ctx_id;
    uint32_t flags;
    uint32_t ring_idx;
    uint32_t reserved;
    uint64_t fence_id;
};

struct cranos_gpu_fence_event {
    uint32_t ctx_id;
    uint32_t ring_idx;
    uint64_t fence_id;
};

struct cranos_gpu_export_blob_resp {
    uint32_t fd_type;
    uint32_t exportable;
};

struct cranos_gpu_nvenc_init_req {
    uint32_t width;
    uint32_t height;
    uint32_t fps_num;
    uint32_t fps_den;
    uint32_t bitrate_bps;
    uint32_t max_bitrate_bps;
    uint32_t codec;  /* enum cranos_nvenc_codec */
    uint32_t format; /* enum cranos_nvenc_format */
};

struct cranos_gpu_nvenc_bind_req {
    uint32_t res_handle;
    uint32_t slot_id;
    uint32_t pitch; /* 0 for tiled VK_IMAGE_TILING_OPTIMAL CUDAARRAY; >= width*4 for linear */
    uint32_t reserved;
    uint64_t mem_size;
    uint64_t offset;
};

struct cranos_gpu_nvenc_encode_req {
    uint32_t slot_id;
    uint32_t flags;
    uint64_t frame_index;
};

/* Only the kernel may assign these CGPU generations. No CLIENT_OPEN or
 * app-facing renderer. Use NVENC_INIT / READ_CHUNK / SHUTDOWN as usual.
 * An outstanding slot survives encoder loss until explicit FREE. */
#define CRANOS_GPU_HOST_CHANNELS 4u
#define CRANOS_GPU_HOST_BASE (UINT32_MAX - CRANOS_GPU_HOST_CHANNELS + 1u)
#define CRANOS_GPU_HOST_SLOTS 2u

struct cranos_gpu_host_alloc_req {
    uint32_t slot_id;
    uint32_t pitch; /* bytes per row, multiple of four */
};

struct cranos_gpu_host_alloc_resp {
    uint64_t slot_generation;
    struct cranos_gpu_map_blob_resp map; /* followed by write-back service RAM runs */
};

struct cranos_gpu_host_encode_req {
    struct cranos_gpu_nvenc_encode_req frame;
    uint64_t slot_generation;
};

/* The kernel stops all writes before FREE. Wait for the encode reply
 * before rewriting the slot. Invalidate every token on service VM loss. */
struct cranos_gpu_host_free_req {
    uint32_t slot_id;
    uint32_t reserved;
    uint64_t slot_generation;
};

struct cranos_gpu_nvenc_encode_resp {
    uint64_t frame_index;
    uint32_t total_bitstream_bytes;
    uint32_t chunk_bytes;
    uint32_t encode_us;
    uint32_t picture_type;
    /* Followed by chunk_bytes of Annex-B HEVC/H.264 bitstream; any remaining bytes
     * (total_bitstream_bytes > chunk_bytes) are fetched via CRANOS_GPU_OP_NVENC_READ_CHUNK. */
};

struct cranos_gpu_nvenc_unbind_req {
    uint32_t slot_id;
    uint32_t reserved;
};

struct cranos_gpu_nvenc_chunk_req {
    uint64_t frame_index;
    uint32_t offset;
    uint32_t max_len;
};

/* Service-level (client_generation=0) DRM modeset control for physical connectors.
 * flags bit 0 = enable (0 disables output), bits 1..2 = layout (0=Mirror, 1=ExtendRight, 2=ExtendLeft). */
struct cranos_gpu_display_set_mode_req {
    uint32_t connector_type;
    uint32_t connector_index;
    uint32_t width;
    uint32_t height;
    uint32_t millihz;
    uint32_t flags;
};

/* Allocates a pinned write-back host-RAM scanout source buffer (XRGB8888) shared with
 * CranOS kernel; replies with cranos_gpu_host_alloc_resp + cranos_gpu_pfn_run[]. */
struct cranos_gpu_display_scanout_setup_req {
    uint32_t width;
    uint32_t height;
    uint32_t pitch;
    uint32_t reserved;
};

#define CRANOS_GPU_TELEM_PSTATE     (1u << 0)
#define CRANOS_GPU_TELEM_POWER_MW   (1u << 1)
#define CRANOS_GPU_TELEM_TEMP_C     (1u << 2)
#define CRANOS_GPU_TELEM_VRAM       (1u << 3)
#define CRANOS_GPU_TELEM_UTIL       (1u << 4)
#define CRANOS_GPU_TELEM_VALID_MASK 0x1Fu

/* Service-level (client_generation=0) on-demand GPU telemetry queried lazily via NVML. */
struct cranos_gpu_telemetry_resp {
    uint32_t valid_flags;
    uint32_t pstate;
    uint32_t power_mw;
    uint32_t temp_c;
    uint32_t gpu_util_pct;
    uint32_t mem_util_pct;
    uint64_t vram_used_bytes;
    uint64_t vram_free_bytes;
    uint64_t vram_total_bytes;
};

#endif /* CRANOS_GPU_SERVICE_PROTOCOL_H */
