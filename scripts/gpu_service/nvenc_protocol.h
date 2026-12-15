/* Bounded UNIX-socket (SCM_RIGHTS) wire protocol for CranOS's isolated
 * hardware NVENC worker (`cranos_nvenc_worker`) inside the GPU-service VM.
 *
 * Streams exported RTX VRAM surfaces (Vulkan OPAQUE_FD / DMA-BUF) directly into
 * NVENC via CUDA external memory interop with zero CPU pixel readback, returning
 * raw Annex-B HEVC/H.264 bitstream units for CranVR UDP+FEC delivery to Quest. */
#ifndef CRANOS_NVENC_PROTOCOL_H
#define CRANOS_NVENC_PROTOCOL_H

#include <stdint.h>

#define CRANOS_NVENC_MAGIC         0x434E5645u /* "CNVE" */
#define CRANOS_NVENC_VERSION       1u
#define CRANOS_NVENC_MAX_BITSTREAM (4u * 1024u * 1024u)

#define CRANOS_NVENC_MAX_SLOTS     8u

enum cranos_nvenc_opcode {
    CRANOS_NVENC_OP_INIT          = 1,
    CRANOS_NVENC_OP_ENCODE_FD     = 2,
    CRANOS_NVENC_OP_RECONFIGURE   = 3,
    CRANOS_NVENC_OP_SHUTDOWN      = 4,
    CRANOS_NVENC_OP_REGISTER_SLOT = 5,
    CRANOS_NVENC_OP_ENCODE_SLOT   = 6,
    CRANOS_NVENC_OP_UNREGISTER_SLOT = 7,
    CRANOS_NVENC_OP_CLOSE_SESSION = 8,
    CRANOS_NVENC_OP_REGISTER_DMABUF_SLOT = 9,
    /* Local desktop clients pass one shrink-sealed memfd, using register_slot_req.
     * Do not modify pixels from ENCODE_SHM_SLOT until its reply. Same encode
     * request and response as ENCODE_SLOT. These slots never accept VRAM ops. */
    CRANOS_NVENC_OP_REGISTER_SHM_SLOT = 10,
    CRANOS_NVENC_OP_ENCODE_SHM_SLOT = 11,
    /* A fresh connection can check that all other clients finished teardown.
     * CLOSE_SESSION only fences resources on its own connection. */
    CRANOS_NVENC_OP_DRAIN = 12,
};

enum cranos_nvenc_status {
    CRANOS_NVENC_OK              = 0,
    CRANOS_NVENC_ERR_INVALID     = 1,
    CRANOS_NVENC_ERR_NOT_INIT    = 2,
    CRANOS_NVENC_ERR_CUDA        = 3,
    CRANOS_NVENC_ERR_ENCODE      = 4,
    CRANOS_NVENC_ERR_TOO_LARGE   = 5,
};

enum cranos_nvenc_codec {
    CRANOS_NVENC_CODEC_HEVC = 0,
    CRANOS_NVENC_CODEC_H264 = 1,
};

enum cranos_nvenc_format {
    CRANOS_NVENC_FMT_BGRA8 = 0, /* NV_ENC_BUFFER_FORMAT_ARGB (DXGI BGRA8) */
    CRANOS_NVENC_FMT_RGBA8 = 1, /* NV_ENC_BUFFER_FORMAT_ABGR (Vulkan RGBA8) */
};

enum cranos_nvenc_fd_type {
    CRANOS_NVENC_FD_OPAQUE = 0, /* Vulkan VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT */
    CRANOS_NVENC_FD_DMABUF = 1, /* Linux DRM DMA-BUF (VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF) */
};

struct cranos_nvenc_hdr {
    uint32_t magic;
    uint16_t version;
    uint16_t opcode;
    uint32_t status;
    uint32_t payload_len;
    uint64_t seq;
};

struct cranos_nvenc_init_req {
    uint32_t width;
    uint32_t height;
    uint32_t fps_num;
    uint32_t fps_den;
    uint32_t bitrate_bps;
    uint32_t max_bitrate_bps;
    uint32_t codec;  /* enum cranos_nvenc_codec */
    uint32_t format; /* enum cranos_nvenc_format */
};

struct cranos_nvenc_encode_req {
    uint64_t mem_size;
    uint64_t offset;
    uint32_t pitch; /* >= width*4 for linear CUDADEVICEPTR; 0 for tiled VK_IMAGE_TILING_OPTIMAL CUDAARRAY */
    uint32_t flags; /* bit 0: force IDR + SPS/PPS */
    uint64_t frame_index;
};

#define CRANOS_NVENC_FLAG_FORCE_IDR (1u << 0)

struct cranos_nvenc_encode_resp {
    uint64_t frame_index;
    uint32_t bitstream_bytes;
    uint32_t encode_us;
    uint32_t picture_type;
    uint32_t reserved;
    /* Followed by bitstream_bytes of Annex-B HEVC/H.264 NAL units. */
};

struct cranos_nvenc_reconfig_req {
    uint32_t bitrate_bps;
    uint32_t max_bitrate_bps;
    uint32_t fps_num;
    uint32_t fps_den;
};

struct cranos_nvenc_register_slot_req {
    uint32_t slot_id;
    uint32_t pitch; /* >= width*4 for linear; 0 for tiled OPAQUE_FD CUDAARRAY (OP_REGISTER_SLOT only) */
    uint64_t mem_size;
    uint64_t offset;
};

struct cranos_nvenc_encode_slot_req {
    uint32_t slot_id;
    uint32_t flags;
    uint64_t frame_index;
};

struct cranos_nvenc_unregister_slot_req {
    uint32_t slot_id;
    uint32_t reserved;
};

#endif /* CRANOS_NVENC_PROTOCOL_H */
