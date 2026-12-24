/* Dedicated hardware NVENC HEVC/H.264 encoder worker for CranOS GPU-service VM
 * (Option A, Milestone 8 — Beat Saber SteamVR -> CranVR Quest streaming).
 *
 * Imports exported RTX 2070 Vulkan VRAM surfaces (OPAQUE_FD) directly into CUDA
 * external memory (`cuImportExternalMemory`) and encodes them via hardware NVENC
 * (`NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY`, 0 B-frames, Preset P1) with zero CPU
 * pixel readback. Runs as an isolated process so encoder faults cannot affect
 * Venus client workers. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sys/prctl.h>
#include <sys/signalfd.h>
#include <sys/wait.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include <ffnvcodec/dynlink_cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>
#include <vulkan/vulkan.h>

#include "nvenc_protocol.h"
#include "worker_user.h"

#ifndef CUDA_EXTERNAL_MEMORY_DEDICATED
#define CUDA_EXTERNAL_MEMORY_DEDICATED 0x1u
#endif
#ifndef CUDA_ARRAY3D_COLOR_ATTACHMENT
#define CUDA_ARRAY3D_COLOR_ATTACHMENT 0x20u
#endif

/* CUDA driver entrypoints loaded dynamically from libcuda.so.1. */
typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef struct { char bytes[16]; } cranos_cu_uuid;
typedef CUresult (*fn_cuDeviceGetUuid)(cranos_cu_uuid *, CUdevice);
typedef CUresult (*fn_cuCtxPushCurrent_v2)(CUcontext);
typedef CUresult (*fn_cuCtxPopCurrent_v2)(CUcontext *);
typedef CUresult (*fn_cuImportExternalMemory)(CUexternalMemory *, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *);
typedef CUresult (*fn_cuExternalMemoryGetMappedBuffer)(CUdeviceptr *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *);
typedef CUresult (*fn_cuExternalMemoryGetMappedMipmappedArray)(CUmipmappedArray *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *);
typedef CUresult (*fn_cuMipmappedArrayGetLevel)(CUarray *, CUmipmappedArray, unsigned int);
typedef CUresult (*fn_cuMipmappedArrayDestroy)(CUmipmappedArray);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuDestroyExternalMemory)(CUexternalMemory);
typedef NVENCSTATUS (NVENCAPI *fn_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

struct cuda_api {
    void *lib_cuda;
    void *lib_nvenc;
    fn_cuInit init;
    fn_cuDeviceGet device_get;
    fn_cuDeviceGetUuid device_get_uuid;
    tcuDevicePrimaryCtxRetain *retain;
    tcuDevicePrimaryCtxRelease *release;
    tcuMemAllocPitch_v2 *alloc_pitch;
    tcuMemcpy2D_v2 *copy_2d;
    fn_cuCtxPushCurrent_v2 ctx_push;
    fn_cuCtxPopCurrent_v2 ctx_pop;
    fn_cuImportExternalMemory import_ext_mem;
    fn_cuExternalMemoryGetMappedBuffer map_ext_buf;
    fn_cuExternalMemoryGetMappedMipmappedArray map_ext_mip;
    fn_cuMipmappedArrayGetLevel mip_get_level;
    fn_cuMipmappedArrayDestroy mip_destroy;
    fn_cuMemFree_v2 mem_free;
    fn_cuDestroyExternalMemory destroy_ext_mem;
    NV_ENCODE_API_FUNCTION_LIST nvenc;
};

struct cached_slot {
    bool in_use;
    bool tiled;
    bool is_dmabuf;
    void *shm;
    uint32_t src_pitch;
    uint32_t pitch;
    uint64_t offset;
    uint64_t mem_size;
    CUexternalMemory ext_mem;
    CUdeviceptr dev_ptr;
    CUmipmappedArray mip_arr;
    CUarray cu_arr;
    NV_ENC_REGISTERED_PTR reg_ptr;
    VkBuffer vk_buf;
    VkImage vk_img;
    VkDeviceMemory vk_mem;
};

struct vk_dmabuf_ctx {
    bool ready;
    bool cmd_pending;
    void *lib_vk;
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd_buf;
    VkFence fence;
    VkPhysicalDeviceMemoryProperties mem_props;
    VkBuffer staging_buf;
    VkDeviceMemory staging_mem;
    VkDeviceSize staging_size;
    VkBufferCopy *row_copies;
    uint32_t row_copies_cap;
    PFN_vkDestroyInstance destroy_inst;
    PFN_vkDestroyDevice destroy_dev;
    PFN_vkGetDeviceQueue get_queue;
    PFN_vkCreateCommandPool create_cmd_pool;
    PFN_vkDestroyCommandPool destroy_cmd_pool;
    PFN_vkAllocateCommandBuffers alloc_cmd_bufs;
    PFN_vkResetCommandBuffer reset_cmd_buf;
    PFN_vkBeginCommandBuffer begin_cmd_buf;
    PFN_vkEndCommandBuffer end_cmd_buf;
    PFN_vkCmdCopyBuffer cmd_copy_buf;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier;
    PFN_vkCmdCopyImageToBuffer cmd_copy_img_to_buf;
    PFN_vkCreateFence create_fence;
    PFN_vkDestroyFence destroy_fence;
    PFN_vkWaitForFences wait_fences;
    PFN_vkResetFences reset_fences;
    PFN_vkQueueSubmit queue_submit;
    PFN_vkQueueWaitIdle queue_wait_idle;
    PFN_vkCreateBuffer create_buf;
    PFN_vkDestroyBuffer destroy_buf;
    PFN_vkGetBufferMemoryRequirements get_buf_reqs;
    PFN_vkCreateImage create_img;
    PFN_vkDestroyImage destroy_img;
    PFN_vkGetImageMemoryRequirements get_img_reqs;
    PFN_vkAllocateMemory alloc_mem;
    PFN_vkFreeMemory free_mem;
    PFN_vkBindBufferMemory bind_buf_mem;
    PFN_vkBindImageMemory bind_img_mem;
    PFN_vkGetMemoryFdKHR get_mem_fd;
    PFN_vkGetMemoryFdPropertiesKHR get_mem_fd_props;
};

struct nvenc_session {
    struct cuda_api api;
    CUcontext cu_ctx;
    CUdevice device;
    bool has_cu_uuid;
    cranos_cu_uuid cu_uuid;
    void *encoder;
    NV_ENC_OUTPUT_PTR bitstream_buf;
    NV_ENC_CONFIG encode_cfg;
    NV_ENC_INITIALIZE_PARAMS init_params;
    uint32_t width;
    uint32_t height;
    uint32_t codec;
    NV_ENC_BUFFER_FORMAT buffer_fmt;
    struct cached_slot slots[CRANOS_NVENC_MAX_SLOTS];
    struct cached_slot dmabuf_staging;
    struct vk_dmabuf_ctx vk;
    bool initialized;
};

static int64_t monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000LL + (int64_t)(ts.tv_nsec / 1000L);
}

static bool load_cuda_nvenc(struct cuda_api *api) {
    memset(api, 0, sizeof(*api));
    api->lib_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!api->lib_cuda) {
        fprintf(stderr, "nvenc: dlopen libcuda.so.1 failed: %s\n", dlerror());
        return false;
    }
    api->lib_nvenc = dlopen("libnvidia-encode.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!api->lib_nvenc) {
        fprintf(stderr, "nvenc: dlopen libnvidia-encode.so.1 failed: %s\n", dlerror());
        dlclose(api->lib_cuda);
        api->lib_cuda = NULL;
        return false;
    }

    api->init = (fn_cuInit)dlsym(api->lib_cuda, "cuInit");
    api->device_get = (fn_cuDeviceGet)dlsym(api->lib_cuda, "cuDeviceGet");
    api->device_get_uuid = (fn_cuDeviceGetUuid)dlsym(api->lib_cuda, "cuDeviceGetUuid");
    if (!api->device_get_uuid) {
        api->device_get_uuid = (fn_cuDeviceGetUuid)dlsym(api->lib_cuda, "cuDeviceGetUuid_v2");
    }
    api->retain = (tcuDevicePrimaryCtxRetain *)dlsym(api->lib_cuda, "cuDevicePrimaryCtxRetain");
    api->release = (tcuDevicePrimaryCtxRelease *)dlsym(api->lib_cuda, "cuDevicePrimaryCtxRelease_v2");
    api->alloc_pitch = (tcuMemAllocPitch_v2 *)dlsym(api->lib_cuda, "cuMemAllocPitch_v2");
    /* The per-thread stream keeps desktop uploads off the legacy default stream. */
    api->copy_2d = (tcuMemcpy2D_v2 *)dlsym(api->lib_cuda, "cuMemcpy2D_v2_ptds");
    api->ctx_push = (fn_cuCtxPushCurrent_v2)dlsym(api->lib_cuda, "cuCtxPushCurrent_v2");
    api->ctx_pop = (fn_cuCtxPopCurrent_v2)dlsym(api->lib_cuda, "cuCtxPopCurrent_v2");
    api->import_ext_mem = (fn_cuImportExternalMemory)dlsym(api->lib_cuda, "cuImportExternalMemory");
    api->map_ext_buf = (fn_cuExternalMemoryGetMappedBuffer)dlsym(api->lib_cuda, "cuExternalMemoryGetMappedBuffer");
    api->map_ext_mip = (fn_cuExternalMemoryGetMappedMipmappedArray)dlsym(api->lib_cuda, "cuExternalMemoryGetMappedMipmappedArray");
    api->mip_get_level = (fn_cuMipmappedArrayGetLevel)dlsym(api->lib_cuda, "cuMipmappedArrayGetLevel");
    api->mip_destroy = (fn_cuMipmappedArrayDestroy)dlsym(api->lib_cuda, "cuMipmappedArrayDestroy");
    api->mem_free = (fn_cuMemFree_v2)dlsym(api->lib_cuda, "cuMemFree_v2");
    if (!api->mem_free) {
        api->mem_free = (fn_cuMemFree_v2)dlsym(api->lib_cuda, "cuMemFree");
    }
    api->destroy_ext_mem = (fn_cuDestroyExternalMemory)dlsym(api->lib_cuda, "cuDestroyExternalMemory");

    fn_NvEncodeAPICreateInstance create_inst =
        (fn_NvEncodeAPICreateInstance)dlsym(api->lib_nvenc, "NvEncodeAPICreateInstance");

    if (!api->init || !api->device_get || !api->retain || !api->release
        || !api->ctx_push || !api->ctx_pop || !api->import_ext_mem || !api->map_ext_buf
        || !api->map_ext_mip || !api->mip_get_level || !api->mip_destroy
        || !api->mem_free || !api->destroy_ext_mem || !create_inst) {
        fprintf(stderr, "nvenc: missing CUDA/NVENC entrypoint\n");
        dlclose(api->lib_nvenc);
        dlclose(api->lib_cuda);
        memset(api, 0, sizeof(*api));
        return false;
    }

    memset(&api->nvenc, 0, sizeof(api->nvenc));
    api->nvenc.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENCSTATUS st = create_inst(&api->nvenc);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvenc: NvEncodeAPICreateInstance failed (%d)\n", (int)st);
        dlclose(api->lib_nvenc);
        dlclose(api->lib_cuda);
        memset(api, 0, sizeof(*api));
        return false;
    }
    return true;
}

static void unload_cuda_nvenc(struct cuda_api *api) {
    if (api->lib_nvenc) dlclose(api->lib_nvenc);
    if (api->lib_cuda) dlclose(api->lib_cuda);
    memset(api, 0, sizeof(*api));
}

static void vk_dmabuf_destroy(struct nvenc_session *s) {
    struct vk_dmabuf_ctx *vk = &s->vk;
    if (vk->dev != VK_NULL_HANDLE) {
        if (vk->queue != VK_NULL_HANDLE && vk->queue_wait_idle) {
            vk->queue_wait_idle(vk->queue);
        }
        if (vk->staging_buf != VK_NULL_HANDLE && vk->destroy_buf) {
            vk->destroy_buf(vk->dev, vk->staging_buf, NULL);
        }
        if (vk->staging_mem != VK_NULL_HANDLE && vk->free_mem) {
            vk->free_mem(vk->dev, vk->staging_mem, NULL);
        }
        if (vk->fence != VK_NULL_HANDLE && vk->destroy_fence) {
            vk->destroy_fence(vk->dev, vk->fence, NULL);
        }
        if (vk->cmd_pool != VK_NULL_HANDLE && vk->destroy_cmd_pool) {
            vk->destroy_cmd_pool(vk->dev, vk->cmd_pool, NULL);
        }
        if (vk->destroy_dev) {
            vk->destroy_dev(vk->dev, NULL);
        }
    }
    if (vk->inst != VK_NULL_HANDLE && vk->destroy_inst) {
        vk->destroy_inst(vk->inst, NULL);
    }
    free(vk->row_copies);
    if (vk->lib_vk) {
        dlclose(vk->lib_vk);
    }
    memset(vk, 0, sizeof(*vk));
}

static void nvenc_release_surface(struct nvenc_session *s, struct cached_slot *slot) {
    if (!slot->in_use) return;
    if (slot->is_dmabuf) {
        if (s->vk.dev != VK_NULL_HANDLE) {
            if (s->vk.queue != VK_NULL_HANDLE && s->vk.queue_wait_idle) {
                s->vk.queue_wait_idle(s->vk.queue);
            }
            if (slot->vk_img != VK_NULL_HANDLE && s->vk.destroy_img) {
                s->vk.destroy_img(s->vk.dev, slot->vk_img, NULL);
            }
            if (slot->vk_buf != VK_NULL_HANDLE && s->vk.destroy_buf) {
                s->vk.destroy_buf(s->vk.dev, slot->vk_buf, NULL);
            }
            if (slot->vk_mem != VK_NULL_HANDLE && s->vk.free_mem) {
                s->vk.free_mem(s->vk.dev, slot->vk_mem, NULL);
            }
        }
        memset(slot, 0, sizeof(*slot));
        return;
    }
    if (s->encoder && slot->reg_ptr) {
        s->api.nvenc.nvEncUnregisterResource(s->encoder, slot->reg_ptr);
    }
    if (slot->mip_arr) {
        s->api.mip_destroy(slot->mip_arr);
    }
    if (slot->dev_ptr) {
        s->api.mem_free(slot->dev_ptr);
    }
    if (slot->shm) munmap(slot->shm, slot->mem_size);
    if (slot->ext_mem) {
        s->api.destroy_ext_mem(slot->ext_mem);
    }
    memset(slot, 0, sizeof(*slot));
}

static void nvenc_unregister_slot(struct nvenc_session *s, uint32_t slot_id) {
    if (slot_id >= CRANOS_NVENC_MAX_SLOTS) return;
    nvenc_release_surface(s, &s->slots[slot_id]);
}

static void nvenc_close(struct nvenc_session *s) {
    for (uint32_t i = 0; i < CRANOS_NVENC_MAX_SLOTS; i++) {
        nvenc_unregister_slot(s, i);
    }
    nvenc_release_surface(s, &s->dmabuf_staging);
    vk_dmabuf_destroy(s);
    if (s->encoder) {
        if (s->bitstream_buf) {
            s->api.nvenc.nvEncDestroyBitstreamBuffer(s->encoder, s->bitstream_buf);
            s->bitstream_buf = NULL;
        }
        s->api.nvenc.nvEncDestroyEncoder(s->encoder);
        s->encoder = NULL;
    }
    if (s->cu_ctx) {
        CUcontext previous;
        s->api.ctx_pop(&previous);
        s->api.release(s->device);
        s->cu_ctx = NULL;
    }
    s->has_cu_uuid = false;
    s->initialized = false;
}

static int nvenc_init_session(struct nvenc_session *s, const struct cranos_nvenc_init_req *req) {
    if (req->width < 64 || req->width > 4096 || req->height < 64 || req->height > 4096
        || (req->width & 1u) != 0 || (req->height & 1u) != 0
        || req->fps_num == 0 || req->fps_den == 0
        || req->codec > CRANOS_NVENC_CODEC_H264 || req->format > CRANOS_NVENC_FMT_RGBA8
        || req->bitrate_bps < 500000u || req->bitrate_bps > 500000000u) {
        return CRANOS_NVENC_ERR_INVALID;
    }
    nvenc_close(s);

    if (s->api.init(0) != CUDA_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    CUdevice dev = 0;
    if (s->api.device_get(&dev, 0) != CUDA_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    s->has_cu_uuid = (s->api.device_get_uuid != NULL
                      && s->api.device_get_uuid(&s->cu_uuid, dev) == CUDA_SUCCESS);
    /* A session owns the primary context in its own process. */
    CUcontext ctx;
    if (s->api.retain(&ctx, dev) != CUDA_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    if (s->api.ctx_push(ctx) != CUDA_SUCCESS) {
        s->api.release(dev);
        return CRANOS_NVENC_ERR_CUDA;
    }
    s->cu_ctx = ctx;
    s->device = dev;

    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open_params;
    memset(&open_params, 0, sizeof(open_params));
    open_params.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
    open_params.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
    open_params.device = s->cu_ctx;
    open_params.apiVersion = NVENCAPI_VERSION;
    NVENCSTATUS st = s->api.nvenc.nvEncOpenEncodeSessionEx(&open_params, &s->encoder);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvenc: OpenEncodeSessionEx failed (%d)\n", (int)st);
        nvenc_close(s);
        return CRANOS_NVENC_ERR_ENCODE;
    }

    GUID codec_guid = (req->codec == CRANOS_NVENC_CODEC_H264)
        ? NV_ENC_CODEC_H264_GUID
        : NV_ENC_CODEC_HEVC_GUID;
    GUID preset_guid = NV_ENC_PRESET_P1_GUID;
    NV_ENC_TUNING_INFO tuning = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;

    NV_ENC_PRESET_CONFIG preset_cfg;
    memset(&preset_cfg, 0, sizeof(preset_cfg));
    preset_cfg.version = NV_ENC_PRESET_CONFIG_VER;
    preset_cfg.presetCfg.version = NV_ENC_CONFIG_VER;
    st = s->api.nvenc.nvEncGetEncodePresetConfigEx(
        s->encoder, codec_guid, preset_guid, tuning, &preset_cfg);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvenc: GetEncodePresetConfigEx failed (%d)\n", (int)st);
        nvenc_close(s);
        return CRANOS_NVENC_ERR_ENCODE;
    }

    memcpy(&s->encode_cfg, &preset_cfg.presetCfg, sizeof(s->encode_cfg));
    s->encode_cfg.version = NV_ENC_CONFIG_VER;
    s->encode_cfg.gopLength = NVENC_INFINITE_GOPLENGTH;
    s->encode_cfg.frameIntervalP = 1; /* 0 B-frames for minimum VR motion-to-photon latency */
    s->encode_cfg.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
    s->encode_cfg.rcParams.averageBitRate = req->bitrate_bps;
    s->encode_cfg.rcParams.maxBitRate = req->max_bitrate_bps >= req->bitrate_bps
        ? req->max_bitrate_bps
        : req->bitrate_bps;
    s->encode_cfg.rcParams.vbvBufferSize = req->bitrate_bps / (req->fps_num / req->fps_den ? (req->fps_num / req->fps_den) : 60u);
    s->encode_cfg.rcParams.vbvInitialDelay = s->encode_cfg.rcParams.vbvBufferSize;
    s->encode_cfg.rcParams.lowDelayKeyFrameScale = 1;
    if (req->codec == CRANOS_NVENC_CODEC_H264) {
        s->encode_cfg.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
        s->encode_cfg.encodeCodecConfig.h264Config.idrPeriod = NVENC_INFINITE_GOPLENGTH;
    } else {
        s->encode_cfg.encodeCodecConfig.hevcConfig.repeatSPSPPS = 1;
        s->encode_cfg.encodeCodecConfig.hevcConfig.idrPeriod = NVENC_INFINITE_GOPLENGTH;
    }

    memset(&s->init_params, 0, sizeof(s->init_params));
    s->init_params.version = NV_ENC_INITIALIZE_PARAMS_VER;
    s->init_params.encodeGUID = codec_guid;
    s->init_params.presetGUID = preset_guid;
    s->init_params.tuningInfo = tuning;
    s->init_params.encodeWidth = req->width;
    s->init_params.encodeHeight = req->height;
    s->init_params.darWidth = req->width;
    s->init_params.darHeight = req->height;
    s->init_params.frameRateNum = req->fps_num;
    s->init_params.frameRateDen = req->fps_den;
    s->init_params.enablePTD = 1;
    s->init_params.encodeConfig = &s->encode_cfg;
    s->init_params.maxEncodeWidth = req->width;
    s->init_params.maxEncodeHeight = req->height;

    st = s->api.nvenc.nvEncInitializeEncoder(s->encoder, &s->init_params);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvenc: InitializeEncoder failed (%d)\n", (int)st);
        nvenc_close(s);
        return CRANOS_NVENC_ERR_ENCODE;
    }

    NV_ENC_CREATE_BITSTREAM_BUFFER bs_params;
    memset(&bs_params, 0, sizeof(bs_params));
    bs_params.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
    st = s->api.nvenc.nvEncCreateBitstreamBuffer(s->encoder, &bs_params);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvenc: CreateBitstreamBuffer failed (%d)\n", (int)st);
        nvenc_close(s);
        return CRANOS_NVENC_ERR_ENCODE;
    }
    s->bitstream_buf = bs_params.bitstreamBuffer;
    s->width = req->width;
    s->height = req->height;
    s->codec = req->codec;
    s->buffer_fmt = (req->format == CRANOS_NVENC_FMT_RGBA8)
        ? NV_ENC_BUFFER_FORMAT_ABGR
        : NV_ENC_BUFFER_FORMAT_ARGB;
    s->initialized = true;
    return CRANOS_NVENC_OK;
}

static int nvenc_reconfigure(struct nvenc_session *s, const struct cranos_nvenc_reconfig_req *req) {
    if (!s->initialized) return CRANOS_NVENC_ERR_NOT_INIT;
    if (req->fps_num == 0 || req->fps_den == 0 || req->bitrate_bps < 500000u) {
        return CRANOS_NVENC_ERR_INVALID;
    }
    s->encode_cfg.rcParams.averageBitRate = req->bitrate_bps;
    s->encode_cfg.rcParams.maxBitRate = req->max_bitrate_bps >= req->bitrate_bps
        ? req->max_bitrate_bps
        : req->bitrate_bps;
    uint32_t fps = req->fps_num / req->fps_den;
    if (fps == 0) fps = 60u;
    s->encode_cfg.rcParams.vbvBufferSize = req->bitrate_bps / fps;
    s->encode_cfg.rcParams.vbvInitialDelay = s->encode_cfg.rcParams.vbvBufferSize;
    s->init_params.frameRateNum = req->fps_num;
    s->init_params.frameRateDen = req->fps_den;

    NV_ENC_RECONFIGURE_PARAMS reconf;
    memset(&reconf, 0, sizeof(reconf));
    reconf.version = NV_ENC_RECONFIGURE_PARAMS_VER;
    reconf.reInitEncodeParams = s->init_params;
    NVENCSTATUS st = s->api.nvenc.nvEncReconfigureEncoder(s->encoder, &reconf);
    return (st == NV_ENC_SUCCESS) ? CRANOS_NVENC_OK : CRANOS_NVENC_ERR_ENCODE;
}

/* Imports `ext_fd` (taking ownership on all paths) as either a linear CUDA buffer
 * (`pitch >= width * 4`) or a dedicated tiled VK_IMAGE_TILING_OPTIMAL CUDA array
 * (`pitch == 0`) and registers it with NVENC. */
static int nvenc_import_surface(
    struct nvenc_session *s,
    int ext_fd,
    uint32_t pitch,
    uint64_t mem_size,
    uint64_t offset,
    struct cached_slot *out
) {
    memset(out, 0, sizeof(*out));
    if (!s->initialized) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_NOT_INIT;
    }
    bool tiled = (pitch == 0);
    uint64_t min_bytes = tiled
        ? ((uint64_t)s->width * (uint64_t)s->height * 4ULL)
        : ((uint64_t)pitch * (uint64_t)s->height);
    if ((!tiled && pitch < s->width * 4u) || mem_size == 0
        || offset > mem_size || min_bytes > mem_size - offset) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC hdesc;
    memset(&hdesc, 0, sizeof(hdesc));
    hdesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    hdesc.handle.fd = ext_fd;
    hdesc.size = mem_size;
    if (tiled) {
        hdesc.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
    }

    CUexternalMemory ext_mem = NULL;
    CUresult crc = s->api.import_ext_mem(&ext_mem, &hdesc);
    if (crc != CUDA_SUCCESS) {
        close(ext_fd);
        fprintf(stderr, "nvenc: cuImportExternalMemory failed (%d)\n", (int)crc);
        return CRANOS_NVENC_ERR_CUDA;
    }
    /* CUDA takes ownership of `ext_fd` upon successful cuImportExternalMemory. */

    CUdeviceptr dev_ptr = 0;
    CUmipmappedArray mip_arr = NULL;
    CUarray cu_arr = NULL;
    NV_ENC_REGISTER_RESOURCE reg;
    memset(&reg, 0, sizeof(reg));
    reg.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg.width = s->width;
    reg.height = s->height;
    reg.bufferFormat = s->buffer_fmt;
    reg.bufferUsage = NV_ENC_INPUT_IMAGE;

    if (tiled) {
        CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC adesc;
        memset(&adesc, 0, sizeof(adesc));
        adesc.offset = offset;
        adesc.numLevels = 1;
        adesc.arrayDesc.Width = s->width;
        adesc.arrayDesc.Height = s->height;
        adesc.arrayDesc.Depth = 0;
        adesc.arrayDesc.Format = CU_AD_FORMAT_UNSIGNED_INT8;
        adesc.arrayDesc.NumChannels = 4;
        adesc.arrayDesc.Flags = CUDA_ARRAY3D_COLOR_ATTACHMENT;
        crc = s->api.map_ext_mip(&mip_arr, ext_mem, &adesc);
        if (crc != CUDA_SUCCESS || !mip_arr) {
            s->api.destroy_ext_mem(ext_mem);
            fprintf(stderr, "nvenc: cuExternalMemoryGetMappedMipmappedArray failed (%d)\n", (int)crc);
            return CRANOS_NVENC_ERR_CUDA;
        }
        crc = s->api.mip_get_level(&cu_arr, mip_arr, 0);
        if (crc != CUDA_SUCCESS || !cu_arr) {
            s->api.mip_destroy(mip_arr);
            s->api.destroy_ext_mem(ext_mem);
            fprintf(stderr, "nvenc: cuMipmappedArrayGetLevel failed (%d)\n", (int)crc);
            return CRANOS_NVENC_ERR_CUDA;
        }
        reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDAARRAY;
        reg.pitch = 0;
        reg.resourceToRegister = (void *)cu_arr;
    } else {
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC bdesc;
        memset(&bdesc, 0, sizeof(bdesc));
        bdesc.offset = offset;
        bdesc.size = min_bytes;
        crc = s->api.map_ext_buf(&dev_ptr, ext_mem, &bdesc);
        if (crc != CUDA_SUCCESS || dev_ptr == 0) {
            s->api.destroy_ext_mem(ext_mem);
            fprintf(stderr, "nvenc: cuExternalMemoryGetMappedBuffer failed (%d)\n", (int)crc);
            return CRANOS_NVENC_ERR_CUDA;
        }
        reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        reg.pitch = pitch;
        reg.resourceToRegister = (void *)(uintptr_t)dev_ptr;
    }

    NVENCSTATUS st = s->api.nvenc.nvEncRegisterResource(s->encoder, &reg);
    if (st != NV_ENC_SUCCESS) {
        if (mip_arr) s->api.mip_destroy(mip_arr);
        if (dev_ptr) s->api.mem_free(dev_ptr);
        s->api.destroy_ext_mem(ext_mem);
        fprintf(stderr, "nvenc: nvEncRegisterResource failed (%d)\n", (int)st);
        return CRANOS_NVENC_ERR_ENCODE;
    }

    out->in_use = true;
    out->tiled = tiled;
    out->pitch = pitch;
    out->ext_mem = ext_mem;
    out->dev_ptr = dev_ptr;
    out->mip_arr = mip_arr;
    out->cu_arr = cu_arr;
    out->reg_ptr = reg.registeredResource;
    return CRANOS_NVENC_OK;
}

static int nvenc_encode_registered(
    struct nvenc_session *s,
    const struct cached_slot *slot,
    uint64_t frame_index,
    uint32_t flags,
    int64_t t0,
    uint8_t *out_buf,
    size_t out_cap,
    struct cranos_nvenc_encode_resp *resp
) {
    NV_ENC_MAP_INPUT_RESOURCE map;
    memset(&map, 0, sizeof(map));
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = slot->reg_ptr;
    if (s->api.nvenc.nvEncMapInputResource(s->encoder, &map) != NV_ENC_SUCCESS) {
        return CRANOS_NVENC_ERR_ENCODE;
    }

    NV_ENC_PIC_PARAMS pic;
    memset(&pic, 0, sizeof(pic));
    pic.version = NV_ENC_PIC_PARAMS_VER;
    pic.inputWidth = s->width;
    pic.inputHeight = s->height;
    pic.inputPitch = slot->tiled ? 0u : slot->pitch;
    pic.inputBuffer = map.mappedResource;
    pic.outputBitstream = s->bitstream_buf;
    pic.bufferFmt = map.mappedBufferFmt;
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.frameIdx = (uint32_t)frame_index;
    pic.inputTimeStamp = frame_index;
    if ((flags & CRANOS_NVENC_FLAG_FORCE_IDR) != 0) {
        pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    }

    int rc = CRANOS_NVENC_OK;
    if (s->api.nvenc.nvEncEncodePicture(s->encoder, &pic) != NV_ENC_SUCCESS) {
        rc = CRANOS_NVENC_ERR_ENCODE;
    } else {
        NV_ENC_LOCK_BITSTREAM lock;
        memset(&lock, 0, sizeof(lock));
        lock.version = NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream = s->bitstream_buf;
        if (s->api.nvenc.nvEncLockBitstream(s->encoder, &lock) != NV_ENC_SUCCESS) {
            rc = CRANOS_NVENC_ERR_ENCODE;
        } else {
            if (lock.bitstreamSizeInBytes > out_cap) {
                rc = CRANOS_NVENC_ERR_TOO_LARGE;
            } else {
                memcpy(out_buf, lock.bitstreamBufferPtr, lock.bitstreamSizeInBytes);
                memset(resp, 0, sizeof(*resp));
                resp->frame_index = frame_index;
                resp->bitstream_bytes = lock.bitstreamSizeInBytes;
                resp->encode_us = (uint32_t)(monotonic_us() - t0);
                resp->picture_type = (uint32_t)lock.pictureType;
            }
            s->api.nvenc.nvEncUnlockBitstream(s->encoder, s->bitstream_buf);
        }
    }
    s->api.nvenc.nvEncUnmapInputResource(s->encoder, map.mappedResource);
    return rc;
}

static int nvenc_encode_external_fd(
    struct nvenc_session *s,
    int ext_fd,
    const struct cranos_nvenc_encode_req *req,
    uint8_t *out_buf,
    size_t out_cap,
    struct cranos_nvenc_encode_resp *resp
) {
    int64_t t0 = monotonic_us();
    struct cached_slot tmp;
    int rc = nvenc_import_surface(s, ext_fd, req->pitch, req->mem_size, req->offset, &tmp);
    if (rc != CRANOS_NVENC_OK) return rc;
    rc = nvenc_encode_registered(s, &tmp, req->frame_index, req->flags, t0, out_buf, out_cap, resp);
    nvenc_release_surface(s, &tmp);
    return rc;
}

static int vk_find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                            uint32_t type_bits,
                            VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) != 0
            && (mp->memoryTypes[i].propertyFlags & req) == req) {
            return (int)i;
        }
    }
    return -1;
}

static int vk_dmabuf_ensure(struct nvenc_session *s) {
    if (s->vk.ready) return CRANOS_NVENC_OK;
    if (!s->initialized) return CRANOS_NVENC_ERR_NOT_INIT;

    struct vk_dmabuf_ctx *vk = &s->vk;
    vk->lib_vk = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!vk->lib_vk) {
        fprintf(stderr, "nvenc: dlopen libvulkan.so.1 failed for DMA-BUF import\n");
        return CRANOS_NVENC_ERR_CUDA;
    }
    PFN_vkGetInstanceProcAddr get_inst_proc =
        (PFN_vkGetInstanceProcAddr)dlsym(vk->lib_vk, "vkGetInstanceProcAddr");
    if (!get_inst_proc) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    PFN_vkCreateInstance create_inst =
        (PFN_vkCreateInstance)get_inst_proc(NULL, "vkCreateInstance");
    if (!create_inst) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "cranos-nvenc-worker",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (create_inst(&ici, NULL, &vk->inst) != VK_SUCCESS) {
        fprintf(stderr, "nvenc: vkCreateInstance failed\n");
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }

    vk->destroy_inst = (PFN_vkDestroyInstance)get_inst_proc(vk->inst, "vkDestroyInstance");
    PFN_vkEnumeratePhysicalDevices enum_devs =
        (PFN_vkEnumeratePhysicalDevices)get_inst_proc(vk->inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceProperties2 get_props2 =
        (PFN_vkGetPhysicalDeviceProperties2)get_inst_proc(vk->inst, "vkGetPhysicalDeviceProperties2");
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props =
        (PFN_vkGetPhysicalDeviceMemoryProperties)get_inst_proc(vk->inst, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qfam_props =
        (PFN_vkGetPhysicalDeviceQueueFamilyProperties)get_inst_proc(vk->inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    PFN_vkCreateDevice create_dev =
        (PFN_vkCreateDevice)get_inst_proc(vk->inst, "vkCreateDevice");
    PFN_vkGetDeviceProcAddr get_dev_proc =
        (PFN_vkGetDeviceProcAddr)get_inst_proc(vk->inst, "vkGetDeviceProcAddr");
    if (!vk->destroy_inst || !enum_devs || !get_mem_props || !get_qfam_props
        || !create_dev || !get_dev_proc) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }

    uint32_t pcount = 0;
    if (enum_devs(vk->inst, &pcount, NULL) != VK_SUCCESS || pcount == 0) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    if (pcount > 16) pcount = 16;
    VkPhysicalDevice pdevs[16];
    if (enum_devs(vk->inst, &pcount, pdevs) != VK_SUCCESS || pcount == 0) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    vk->phys = VK_NULL_HANDLE;
    if (!s->has_cu_uuid || !get_props2) {
        fprintf(stderr, "nvenc: cannot verify CUDA/Vulkan GPU UUID match for DMA-BUF\n");
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    for (uint32_t i = 0; i < pcount; i++) {
        VkPhysicalDeviceIDProperties idp;
        memset(&idp, 0, sizeof(idp));
        idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 p2;
        memset(&p2, 0, sizeof(p2));
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &idp;
        get_props2(pdevs[i], &p2);
        if (memcmp(idp.deviceUUID, s->cu_uuid.bytes, 16) == 0) {
            vk->phys = pdevs[i];
            break;
        }
    }
    if (vk->phys == VK_NULL_HANDLE) {
        fprintf(stderr, "nvenc: no Vulkan physical device matched CUDA device 0 UUID\n");
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    get_mem_props(vk->phys, &vk->mem_props);

    uint32_t qcount = 0;
    get_qfam_props(vk->phys, &qcount, NULL);
    if (qcount == 0) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    if (qcount > 32) qcount = 32;
    VkQueueFamilyProperties qprops[32];
    get_qfam_props(vk->phys, &qcount, qprops);
    vk->qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; i++) {
        if ((qprops[i].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0) {
            vk->qfam = i;
            break;
        }
    }
    if (vk->qfam == UINT32_MAX) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = vk->qfam,
        .queueCount = 1,
        .pQueuePriorities = &qprio,
    };
    const char *dev_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = dev_exts,
    };
    if (create_dev(vk->phys, &dci, NULL, &vk->dev) != VK_SUCCESS) {
        fprintf(stderr, "nvenc: vkCreateDevice(DMA_BUF) failed\n");
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }

    vk->destroy_dev = (PFN_vkDestroyDevice)get_dev_proc(vk->dev, "vkDestroyDevice");
    vk->get_queue = (PFN_vkGetDeviceQueue)get_dev_proc(vk->dev, "vkGetDeviceQueue");
    vk->create_cmd_pool = (PFN_vkCreateCommandPool)get_dev_proc(vk->dev, "vkCreateCommandPool");
    vk->destroy_cmd_pool = (PFN_vkDestroyCommandPool)get_dev_proc(vk->dev, "vkDestroyCommandPool");
    vk->alloc_cmd_bufs = (PFN_vkAllocateCommandBuffers)get_dev_proc(vk->dev, "vkAllocateCommandBuffers");
    vk->reset_cmd_buf = (PFN_vkResetCommandBuffer)get_dev_proc(vk->dev, "vkResetCommandBuffer");
    vk->begin_cmd_buf = (PFN_vkBeginCommandBuffer)get_dev_proc(vk->dev, "vkBeginCommandBuffer");
    vk->end_cmd_buf = (PFN_vkEndCommandBuffer)get_dev_proc(vk->dev, "vkEndCommandBuffer");
    vk->cmd_copy_buf = (PFN_vkCmdCopyBuffer)get_dev_proc(vk->dev, "vkCmdCopyBuffer");
    vk->cmd_pipeline_barrier = (PFN_vkCmdPipelineBarrier)get_dev_proc(vk->dev, "vkCmdPipelineBarrier");
    vk->cmd_copy_img_to_buf = (PFN_vkCmdCopyImageToBuffer)get_dev_proc(vk->dev, "vkCmdCopyImageToBuffer");
    vk->create_fence = (PFN_vkCreateFence)get_dev_proc(vk->dev, "vkCreateFence");
    vk->destroy_fence = (PFN_vkDestroyFence)get_dev_proc(vk->dev, "vkDestroyFence");
    vk->wait_fences = (PFN_vkWaitForFences)get_dev_proc(vk->dev, "vkWaitForFences");
    vk->reset_fences = (PFN_vkResetFences)get_dev_proc(vk->dev, "vkResetFences");
    vk->queue_submit = (PFN_vkQueueSubmit)get_dev_proc(vk->dev, "vkQueueSubmit");
    vk->queue_wait_idle = (PFN_vkQueueWaitIdle)get_dev_proc(vk->dev, "vkQueueWaitIdle");
    vk->create_buf = (PFN_vkCreateBuffer)get_dev_proc(vk->dev, "vkCreateBuffer");
    vk->destroy_buf = (PFN_vkDestroyBuffer)get_dev_proc(vk->dev, "vkDestroyBuffer");
    vk->get_buf_reqs = (PFN_vkGetBufferMemoryRequirements)get_dev_proc(vk->dev, "vkGetBufferMemoryRequirements");
    vk->create_img = (PFN_vkCreateImage)get_dev_proc(vk->dev, "vkCreateImage");
    vk->destroy_img = (PFN_vkDestroyImage)get_dev_proc(vk->dev, "vkDestroyImage");
    vk->get_img_reqs = (PFN_vkGetImageMemoryRequirements)get_dev_proc(vk->dev, "vkGetImageMemoryRequirements");
    vk->alloc_mem = (PFN_vkAllocateMemory)get_dev_proc(vk->dev, "vkAllocateMemory");
    vk->free_mem = (PFN_vkFreeMemory)get_dev_proc(vk->dev, "vkFreeMemory");
    vk->bind_buf_mem = (PFN_vkBindBufferMemory)get_dev_proc(vk->dev, "vkBindBufferMemory");
    vk->bind_img_mem = (PFN_vkBindImageMemory)get_dev_proc(vk->dev, "vkBindImageMemory");
    vk->get_mem_fd = (PFN_vkGetMemoryFdKHR)get_dev_proc(vk->dev, "vkGetMemoryFdKHR");
    vk->get_mem_fd_props = (PFN_vkGetMemoryFdPropertiesKHR)get_dev_proc(vk->dev, "vkGetMemoryFdPropertiesKHR");
    if (!vk->destroy_dev || !vk->get_queue || !vk->create_cmd_pool || !vk->destroy_cmd_pool
        || !vk->alloc_cmd_bufs || !vk->reset_cmd_buf || !vk->begin_cmd_buf || !vk->end_cmd_buf
        || !vk->cmd_copy_buf || !vk->cmd_pipeline_barrier || !vk->cmd_copy_img_to_buf
        || !vk->create_fence || !vk->destroy_fence || !vk->wait_fences
        || !vk->reset_fences || !vk->queue_submit || !vk->queue_wait_idle || !vk->create_buf
        || !vk->destroy_buf || !vk->get_buf_reqs || !vk->create_img || !vk->destroy_img
        || !vk->get_img_reqs || !vk->alloc_mem || !vk->free_mem
        || !vk->bind_buf_mem || !vk->bind_img_mem || !vk->get_mem_fd || !vk->get_mem_fd_props) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }

    vk->get_queue(vk->dev, vk->qfam, 0, &vk->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = vk->qfam,
    };
    if (vk->create_cmd_pool(vk->dev, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = vk->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vk->alloc_cmd_bufs(vk->dev, &cbai, &vk->cmd_buf) != VK_SUCCESS) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vk->create_fence(vk->dev, &fci, NULL, &vk->fence) != VK_SUCCESS) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }

    /* Allocate ONE session-owned packed linear DEVICE_LOCAL VRAM buffer exported as a genuine
     * OPAQUE_FD and registered once with CUDA + NVENC. Each DMA-BUF encode performs a GPU-local
     * VRAM-to-VRAM vkCmdCopyBuffer into this staging buffer with zero host RAM copy. */
    uint32_t packed_pitch = s->width * 4u;
    VkDeviceSize packed_bytes = (VkDeviceSize)packed_pitch * (VkDeviceSize)s->height;
    VkExternalMemoryBufferCreateInfo embi = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &embi,
        .size = packed_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vk->create_buf(vk->dev, &bci, NULL, &vk->staging_buf) != VK_SUCCESS) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    VkMemoryRequirements bmr;
    vk->get_buf_reqs(vk->dev, vk->staging_buf, &bmr);
    int smt = vk_find_mem_type(&vk->mem_props, bmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (smt < 0) {
        fprintf(stderr, "nvenc: no DEVICE_LOCAL memory type for DMA-BUF staging (bits=0x%x)\n",
                bmr.memoryTypeBits);
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    VkExportMemoryAllocateInfo eai = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &eai,
        .allocationSize = bmr.size,
        .memoryTypeIndex = (uint32_t)smt,
    };
    if (vk->alloc_mem(vk->dev, &mai, NULL, &vk->staging_mem) != VK_SUCCESS
        || vk->bind_buf_mem(vk->dev, vk->staging_buf, vk->staging_mem, 0) != VK_SUCCESS) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    vk->staging_size = bmr.size;

    VkMemoryGetFdInfoKHR gfi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = vk->staging_mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    int opaque_fd = -1;
    if (vk->get_mem_fd(vk->dev, &gfi, &opaque_fd) != VK_SUCCESS || opaque_fd < 0) {
        vk_dmabuf_destroy(s);
        return CRANOS_NVENC_ERR_CUDA;
    }
    int irc = nvenc_import_surface(s, opaque_fd, packed_pitch, (uint64_t)vk->staging_size, 0,
                                   &s->dmabuf_staging);
    if (irc != CRANOS_NVENC_OK) {
        vk_dmabuf_destroy(s);
        return irc;
    }

    vk->ready = true;
    return CRANOS_NVENC_OK;
}

static int nvenc_import_dmabuf_slot(
    struct nvenc_session *s,
    int ext_fd,
    uint32_t pitch,
    uint64_t mem_size,
    uint64_t offset,
    struct cached_slot *out
) {
    memset(out, 0, sizeof(*out));
    if (!s->initialized) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_NOT_INIT;
    }
    bool tiled = (pitch == 0);
    if (tiled) {
        /* Dedicated VK_IMAGE_TILING_OPTIMAL DMA-BUF imports bind at offset 0. */
        if (offset != 0) {
            close(ext_fd);
            return CRANOS_NVENC_ERR_INVALID;
        }
    } else if (pitch < s->width * 4u) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }
    uint64_t min_bytes = tiled
        ? ((uint64_t)s->width * (uint64_t)s->height * 4ULL)
        : ((uint64_t)pitch * (uint64_t)s->height);
    if (mem_size == 0 || offset > mem_size || min_bytes > mem_size - offset) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }
    off_t fd_sz = lseek(ext_fd, 0, SEEK_END);
    if (fd_sz <= 0 || mem_size > (uint64_t)fd_sz) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }

    int vrc = vk_dmabuf_ensure(s);
    if (vrc != CRANOS_NVENC_OK) {
        close(ext_fd);
        return vrc;
    }
    struct vk_dmabuf_ctx *vk = &s->vk;

    VkMemoryFdPropertiesKHR fdp;
    memset(&fdp, 0, sizeof(fdp));
    fdp.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR;
    if (vk->get_mem_fd_props(vk->dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                             ext_fd, &fdp) != VK_SUCCESS) {
        fprintf(stderr, "nvenc: vkGetMemoryFdPropertiesKHR(DMA_BUF) failed\n");
        close(ext_fd);
        return CRANOS_NVENC_ERR_CUDA;
    }

    if (tiled) {
        VkExternalMemoryImageCreateInfo emi = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkImageCreateInfo ici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = &emi,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = (s->buffer_fmt == NV_ENC_BUFFER_FORMAT_ABGR)
                ? VK_FORMAT_R8G8B8A8_UNORM
                : VK_FORMAT_B8G8R8A8_UNORM,
            .extent = { s->width, s->height, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImage img = VK_NULL_HANDLE;
        if (vk->create_img(vk->dev, &ici, NULL, &img) != VK_SUCCESS) {
            close(ext_fd);
            return CRANOS_NVENC_ERR_CUDA;
        }
        VkMemoryRequirements imr;
        vk->get_img_reqs(vk->dev, img, &imr);
        VkDeviceSize alloc_size = (mem_size >= (uint64_t)imr.size) ? mem_size : imr.size;
        if ((uint64_t)alloc_size > (uint64_t)fd_sz) {
            vk->destroy_img(vk->dev, img, NULL);
            close(ext_fd);
            return CRANOS_NVENC_ERR_INVALID;
        }
        uint32_t valid_bits = imr.memoryTypeBits & fdp.memoryTypeBits;
        int mt = vk_find_mem_type(&vk->mem_props, valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt < 0) {
            fprintf(stderr, "nvenc: no DEVICE_LOCAL tiled DMA-BUF memory type (img=0x%x fd=0x%x)\n",
                    imr.memoryTypeBits, fdp.memoryTypeBits);
            vk->destroy_img(vk->dev, img, NULL);
            close(ext_fd);
            return CRANOS_NVENC_ERR_CUDA;
        }
        VkMemoryDedicatedAllocateInfo dai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            .image = img,
        };
        VkImportMemoryFdInfoKHR imp = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .pNext = &dai,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            .fd = ext_fd,
        };
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &imp,
            .allocationSize = alloc_size,
            .memoryTypeIndex = (uint32_t)mt,
        };
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vk->alloc_mem(vk->dev, &mai, NULL, &mem) != VK_SUCCESS) {
            fprintf(stderr, "nvenc: vkAllocateMemory(tiled DMA_BUF import) failed\n");
            vk->destroy_img(vk->dev, img, NULL);
            close(ext_fd);
            return CRANOS_NVENC_ERR_CUDA;
        }
        if (vk->bind_img_mem(vk->dev, img, mem, 0) != VK_SUCCESS) {
            vk->free_mem(vk->dev, mem, NULL);
            vk->destroy_img(vk->dev, img, NULL);
            return CRANOS_NVENC_ERR_CUDA;
        }

        out->in_use = true;
        out->tiled = true;
        out->is_dmabuf = true;
        out->pitch = 0;
        out->offset = 0;
        out->mem_size = mem_size;
        out->vk_img = img;
        out->vk_mem = mem;
        return CRANOS_NVENC_OK;
    }

    VkExternalMemoryBufferCreateInfo embi = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &embi,
        .size = mem_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    if (vk->create_buf(vk->dev, &bci, NULL, &buf) != VK_SUCCESS) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_CUDA;
    }
    VkMemoryRequirements bmr;
    vk->get_buf_reqs(vk->dev, buf, &bmr);
    VkDeviceSize alloc_size = (mem_size >= (uint64_t)bmr.size) ? mem_size : bmr.size;
    if ((uint64_t)alloc_size > (uint64_t)fd_sz) {
        vk->destroy_buf(vk->dev, buf, NULL);
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }
    uint32_t valid_bits = bmr.memoryTypeBits & fdp.memoryTypeBits;
    int mt = vk_find_mem_type(&vk->mem_props, valid_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) {
        fprintf(stderr, "nvenc: no DEVICE_LOCAL DMA-BUF memory type (buf=0x%x fd=0x%x)\n",
                bmr.memoryTypeBits, fdp.memoryTypeBits);
        vk->destroy_buf(vk->dev, buf, NULL);
        close(ext_fd);
        return CRANOS_NVENC_ERR_CUDA;
    }

    VkImportMemoryFdInfoKHR imp = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = ext_fd,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &imp,
        .allocationSize = alloc_size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vk->alloc_mem(vk->dev, &mai, NULL, &mem) != VK_SUCCESS) {
        fprintf(stderr, "nvenc: vkAllocateMemory(DMA_BUF import) failed\n");
        vk->destroy_buf(vk->dev, buf, NULL);
        close(ext_fd);
        return CRANOS_NVENC_ERR_CUDA;
    }
    /* Vulkan takes ownership of `ext_fd` upon successful vkAllocateMemory. */
    if (vk->bind_buf_mem(vk->dev, buf, mem, 0) != VK_SUCCESS) {
        vk->free_mem(vk->dev, mem, NULL);
        vk->destroy_buf(vk->dev, buf, NULL);
        return CRANOS_NVENC_ERR_CUDA;
    }

    out->in_use = true;
    out->tiled = false;
    out->is_dmabuf = true;
    out->pitch = pitch;
    out->offset = offset;
    out->mem_size = mem_size;
    out->vk_buf = buf;
    out->vk_mem = mem;
    return CRANOS_NVENC_OK;
}

static int nvenc_copy_dmabuf_to_staging(struct nvenc_session *s, const struct cached_slot *slot) {
    struct vk_dmabuf_ctx *vk = &s->vk;
    if (!vk->ready || !s->dmabuf_staging.in_use) return CRANOS_NVENC_ERR_CUDA;
    if (vk->cmd_pending) {
        if (vk->wait_fences(vk->dev, 1, &vk->fence, VK_TRUE, 0ULL) != VK_SUCCESS) {
            return CRANOS_NVENC_ERR_CUDA;
        }
        vk->cmd_pending = false;
    }
    if (vk->reset_cmd_buf(vk->cmd_buf, 0) != VK_SUCCESS) return CRANOS_NVENC_ERR_CUDA;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vk->begin_cmd_buf(vk->cmd_buf, &bi) != VK_SUCCESS) return CRANOS_NVENC_ERR_CUDA;

    if (slot->tiled) {
        VkImageMemoryBarrier to_src = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = slot->vk_img,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        vk->cmd_pipeline_barrier(vk->cmd_buf, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, NULL, 0, NULL, 1, &to_src);
        VkBufferImageCopy region = {
            .bufferOffset = 0,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageOffset = { 0, 0, 0 },
            .imageExtent = { s->width, s->height, 1 },
        };
        vk->cmd_copy_img_to_buf(vk->cmd_buf, slot->vk_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                vk->staging_buf, 1, &region);
        VkImageMemoryBarrier to_gen = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = slot->vk_img,
            .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
        };
        vk->cmd_pipeline_barrier(vk->cmd_buf, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                                 0, NULL, 0, NULL, 1, &to_gen);
    } else {
        uint32_t row_bytes = s->width * 4u;
        if (slot->pitch == row_bytes) {
            VkBufferCopy reg = {
                .srcOffset = slot->offset,
                .dstOffset = 0,
                .size = (VkDeviceSize)row_bytes * (VkDeviceSize)s->height,
            };
            vk->cmd_copy_buf(vk->cmd_buf, slot->vk_buf, vk->staging_buf, 1, &reg);
        } else {
            if (vk->row_copies_cap < s->height) {
                VkBufferCopy *nc = (VkBufferCopy *)realloc(
                    vk->row_copies, (size_t)s->height * sizeof(VkBufferCopy));
                if (!nc) return CRANOS_NVENC_ERR_CUDA;
                vk->row_copies = nc;
                vk->row_copies_cap = s->height;
            }
            for (uint32_t y = 0; y < s->height; y++) {
                vk->row_copies[y].srcOffset = slot->offset + (VkDeviceSize)y * (VkDeviceSize)slot->pitch;
                vk->row_copies[y].dstOffset = (VkDeviceSize)y * (VkDeviceSize)row_bytes;
                vk->row_copies[y].size = row_bytes;
            }
            vk->cmd_copy_buf(vk->cmd_buf, slot->vk_buf, vk->staging_buf, s->height, vk->row_copies);
        }
    }

    if (vk->end_cmd_buf(vk->cmd_buf) != VK_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    if (vk->reset_fences(vk->dev, 1, &vk->fence) != VK_SUCCESS) return CRANOS_NVENC_ERR_CUDA;

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &vk->cmd_buf,
    };
    if (vk->queue_submit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    vk->cmd_pending = true;
    if (vk->wait_fences(vk->dev, 1, &vk->fence, VK_TRUE, 2000000000ULL) != VK_SUCCESS) {
        return CRANOS_NVENC_ERR_CUDA;
    }
    vk->cmd_pending = false;
    return CRANOS_NVENC_OK;
}

/* The source may include row padding and a subrectangle offset. Allocate
 * only visible pixels on the device and reuse that allocation for every frame.
 * Validate seals before fstat so another thread cannot shrink the file under us. */
static int register_shm_slot(struct nvenc_session *s, int fd,
                             const struct cranos_nvenc_register_slot_req *req) {
    if (!s->initialized) return CRANOS_NVENC_ERR_NOT_INIT;
    if (!s->api.alloc_pitch || !s->api.copy_2d) return CRANOS_NVENC_ERR_CUDA;
    struct stat st;
    int seals = fcntl(fd, F_GET_SEALS);
    uint64_t span = (uint64_t)req->pitch * s->height;
    if (req->slot_id >= CRANOS_NVENC_MAX_SLOTS || req->pitch < s->width * 4u
        || req->mem_size > 128u * 1024u * 1024u
        || span > req->mem_size || req->offset > req->mem_size - span
        || seals < 0 || !(seals & F_SEAL_SHRINK)
        || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)req->mem_size)
        return CRANOS_NVENC_ERR_INVALID;

    void *src = mmap(NULL, req->mem_size, PROT_READ, MAP_SHARED, fd, 0);
    if (src == MAP_FAILED) return CRANOS_NVENC_ERR_INVALID;
    struct cached_slot tmp = {
        .in_use = true, .shm = src, .mem_size = req->mem_size,
        .offset = req->offset, .src_pitch = req->pitch,
    };
    size_t pitch;
    if (s->api.alloc_pitch(&tmp.dev_ptr, &pitch, s->width * 4u, s->height, 4) != CUDA_SUCCESS
        || pitch > UINT32_MAX) {
        nvenc_release_surface(s, &tmp);
        return CRANOS_NVENC_ERR_CUDA;
    }
    tmp.pitch = (uint32_t)pitch;
    NV_ENC_REGISTER_RESOURCE reg = {
        .version = NV_ENC_REGISTER_RESOURCE_VER,
        .resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR,
        .resourceToRegister = (void *)(uintptr_t)tmp.dev_ptr,
        .width = s->width, .height = s->height, .pitch = tmp.pitch,
        .bufferFormat = s->buffer_fmt, .bufferUsage = NV_ENC_INPUT_IMAGE,
    };
    if (s->api.nvenc.nvEncRegisterResource(s->encoder, &reg) != NV_ENC_SUCCESS) {
        nvenc_release_surface(s, &tmp);
        return CRANOS_NVENC_ERR_ENCODE;
    }
    tmp.reg_ptr = reg.registeredResource;
    nvenc_unregister_slot(s, req->slot_id);
    s->slots[req->slot_id] = tmp;
    return CRANOS_NVENC_OK;
}

static int nvenc_register_slot(
    struct nvenc_session *s,
    int ext_fd,
    const struct cranos_nvenc_register_slot_req *req,
    bool is_dmabuf
) {
    if (!s->initialized) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_NOT_INIT;
    }
    if (req->slot_id >= CRANOS_NVENC_MAX_SLOTS) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }
    struct cached_slot tmp;
    int rc = is_dmabuf
        ? nvenc_import_dmabuf_slot(s, ext_fd, req->pitch, req->mem_size, req->offset, &tmp)
        : nvenc_import_surface(s, ext_fd, req->pitch, req->mem_size, req->offset, &tmp);
    if (rc != CRANOS_NVENC_OK) {
        return rc;
    }
    nvenc_unregister_slot(s, req->slot_id);
    s->slots[req->slot_id] = tmp;
    return CRANOS_NVENC_OK;
}

static int nvenc_encode_slot(
    struct nvenc_session *s,
    const struct cranos_nvenc_encode_slot_req *req,
    uint8_t *out_buf,
    size_t out_cap,
    struct cranos_nvenc_encode_resp *resp
) {
    if (!s->initialized) return CRANOS_NVENC_ERR_NOT_INIT;
    if (req->slot_id >= CRANOS_NVENC_MAX_SLOTS || !s->slots[req->slot_id].in_use) {
        return CRANOS_NVENC_ERR_INVALID;
    }
    int64_t t0 = monotonic_us();
    const struct cached_slot *slot = &s->slots[req->slot_id];
    if (slot->shm) {
        CUDA_MEMCPY2D copy = {
            .srcMemoryType = CU_MEMORYTYPE_HOST,
            .srcHost = (const uint8_t *)slot->shm + slot->offset,
            .srcPitch = slot->src_pitch,
            .dstMemoryType = CU_MEMORYTYPE_DEVICE, .dstDevice = slot->dev_ptr,
            .dstPitch = slot->pitch, .WidthInBytes = s->width * 4u, .Height = s->height,
        };
        if (s->api.copy_2d(&copy) != CUDA_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    }
    if (slot->is_dmabuf) {
        int crc = nvenc_copy_dmabuf_to_staging(s, slot);
        if (crc != CRANOS_NVENC_OK) return crc;
        return nvenc_encode_registered(s, &s->dmabuf_staging, req->frame_index, req->flags,
                                       t0, out_buf, out_cap, resp);
    }
    return nvenc_encode_registered(s, slot, req->frame_index, req->flags,
                                   t0, out_buf, out_cap, resp);
}

/* Self-test: allocates a real 2048x1024 VR stereo surface in RTX VRAM via Vulkan
 * (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`), exports its fd, imports it zero-copy
 * into CUDA + NVENC HEVC (90 Hz, 80 Mbps, P1 ultra-low-latency), and encodes 5 frames. */
static int run_self_test(void) {
    struct nvenc_session sess;
    memset(&sess, 0, sizeof(sess));
    if (!load_cuda_nvenc(&sess.api)) return 1;

    void *lib_vk = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib_vk) {
        fprintf(stderr, "nvenc self-test: dlopen libvulkan.so.1 failed\n");
        return 1;
    }
    PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr =
        (PFN_vkGetInstanceProcAddr)dlsym(lib_vk, "vkGetInstanceProcAddr");
    PFN_vkCreateInstance vkCreateInstance = (PFN_vkCreateInstance)vkGetInstanceProcAddr(NULL, "vkCreateInstance");
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_2,
    };
    const char *inst_exts[] = { "VK_KHR_external_memory_capabilities" };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = inst_exts,
    };
    VkInstance inst = VK_NULL_HANDLE;
    VkResult vkr = vkCreateInstance(&ici, NULL, &inst);
    if (vkr != VK_SUCCESS) {
        fprintf(stderr, "nvenc self-test: vkCreateInstance failed: %d\n", (int)vkr);
        return 2;
    }

    PFN_vkEnumeratePhysicalDevices enum_devs = (PFN_vkEnumeratePhysicalDevices)vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDevices");
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = (PFN_vkGetPhysicalDeviceMemoryProperties)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceMemoryProperties");
    PFN_vkCreateDevice create_dev = (PFN_vkCreateDevice)vkGetInstanceProcAddr(inst, "vkCreateDevice");
    PFN_vkGetDeviceProcAddr get_dev_proc = (PFN_vkGetDeviceProcAddr)vkGetInstanceProcAddr(inst, "vkGetDeviceProcAddr");
    PFN_vkDestroyInstance destroy_inst = (PFN_vkDestroyInstance)vkGetInstanceProcAddr(inst, "vkDestroyInstance");

    uint32_t pcount = 1;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    if (enum_devs(inst, &pcount, &phys) != VK_SUCCESS || pcount == 0) return 3;

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &qprio,
    };
    const char *dev_exts[] = {
        "VK_KHR_external_memory",
        "VK_KHR_external_memory_fd",
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 3,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (create_dev(phys, &dci, NULL, &dev) != VK_SUCCESS) return 4;

    PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)get_dev_proc(dev, "vkAllocateMemory");
    PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)get_dev_proc(dev, "vkFreeMemory");
    PFN_vkCreateImage create_img = (PFN_vkCreateImage)get_dev_proc(dev, "vkCreateImage");
    PFN_vkDestroyImage destroy_img = (PFN_vkDestroyImage)get_dev_proc(dev, "vkDestroyImage");
    PFN_vkGetImageMemoryRequirements get_img_req = (PFN_vkGetImageMemoryRequirements)get_dev_proc(dev, "vkGetImageMemoryRequirements");
    PFN_vkGetImageSubresourceLayout get_img_lay = (PFN_vkGetImageSubresourceLayout)get_dev_proc(dev, "vkGetImageSubresourceLayout");
    PFN_vkBindImageMemory bind_img = (PFN_vkBindImageMemory)get_dev_proc(dev, "vkBindImageMemory");
    PFN_vkGetMemoryFdKHR get_mem_fd = (PFN_vkGetMemoryFdKHR)get_dev_proc(dev, "vkGetMemoryFdKHR");
    PFN_vkDestroyDevice destroy_dev = (PFN_vkDestroyDevice)get_dev_proc(dev, "vkDestroyDevice");

    VkPhysicalDeviceMemoryProperties mp;
    get_mem_props(phys, &mp);
    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            mem_idx = i;
            break;
        }
    }
    if (mem_idx == UINT32_MAX) return 5;

    const uint32_t W = 2048, H = 1024, PITCH = W * 4;
    const VkDeviceSize SZ = (VkDeviceSize)PITCH * H;
    VkExportMemoryAllocateInfo exp_ai = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &exp_ai,
        .allocationSize = SZ,
        .memoryTypeIndex = mem_idx,
    };
    VkDeviceMemory vram = VK_NULL_HANDLE;
    if (alloc_mem(dev, &mai, NULL, &vram) != VK_SUCCESS) return 6;

    struct cranos_nvenc_init_req ireq = {
        .width = W,
        .height = H,
        .fps_num = 90,
        .fps_den = 1,
        .bitrate_bps = 80000000u,
        .max_bitrate_bps = 100000000u,
        .codec = CRANOS_NVENC_CODEC_HEVC,
        .format = CRANOS_NVENC_FMT_BGRA8,
    };
    int rc = nvenc_init_session(&sess, &ireq);
    if (rc != CRANOS_NVENC_OK) return 7;

    uint8_t *bs = (uint8_t *)malloc(CRANOS_NVENC_MAX_BITSTREAM);
    if (!bs) return 8;

    int test_ok = 1;
    /* Register the VR stereo VRAM surface ONCE in swapchain slot 0, then encode 5 frames. */
    VkMemoryGetFdInfoKHR gfi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = vram,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    int fd = -1;
    if (get_mem_fd(dev, &gfi, &fd) != VK_SUCCESS || fd < 0) {
        test_ok = 0;
    } else {
        struct cranos_nvenc_register_slot_req rreq = {
            .slot_id = 0,
            .pitch = PITCH,
            .mem_size = SZ,
            .offset = 0,
        };
        if (nvenc_register_slot(&sess, fd, &rreq, false) != CRANOS_NVENC_OK) {
            test_ok = 0;
        }
    }
    for (uint64_t f = 0; test_ok && f < 5; f++) {
        struct cranos_nvenc_encode_slot_req sreq = {
            .slot_id = 0,
            .flags = (f == 0) ? CRANOS_NVENC_FLAG_FORCE_IDR : 0,
            .frame_index = f,
        };
        struct cranos_nvenc_encode_resp eresp;
        rc = nvenc_encode_slot(&sess, &sreq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp);
        if (rc != CRANOS_NVENC_OK || eresp.bitstream_bytes < 16) {
            fprintf(stderr, "nvenc self-test frame %llu failed rc=%d\n", (unsigned long long)f, rc);
            test_ok = 0;
            break;
        }
        bool annex_b = (bs[0] == 0 && bs[1] == 0 && bs[2] == 0 && bs[3] == 1);
        uint8_t nal_type = (bs[4] >> 1) & 0x3F;
        printf("NVENC_SELFTEST frame=%llu bytes=%u encode_us=%u pic_type=%u annex_b=%d first_nal=%u\n",
               (unsigned long long)f, eresp.bitstream_bytes, eresp.encode_us,
               eresp.picture_type, (int)annex_b, (unsigned)nal_type);
        if (!annex_b || (f == 0 && nal_type != 32)) {
            test_ok = 0;
            break;
        }
    }

    /* Repeated register/unregister churn test verifying cuMemFree_v2 + cuDestroyExternalMemory. */
    for (int cycle = 0; test_ok && cycle < 16; cycle++) {
        nvenc_unregister_slot(&sess, 0);
        int cfd = -1;
        if (get_mem_fd(dev, &gfi, &cfd) != VK_SUCCESS || cfd < 0) {
            test_ok = 0;
            break;
        }
        struct cranos_nvenc_register_slot_req rreq = {
            .slot_id = 0,
            .pitch = PITCH,
            .mem_size = SZ,
            .offset = 0,
        };
        if (nvenc_register_slot(&sess, cfd, &rreq, false) != CRANOS_NVENC_OK) {
            test_ok = 0;
            break;
        }
        struct cranos_nvenc_encode_slot_req sreq = {
            .slot_id = 0,
            .flags = 0,
            .frame_index = 100u + (uint64_t)cycle,
        };
        struct cranos_nvenc_encode_resp eresp;
        if (nvenc_encode_slot(&sess, &sreq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp) != CRANOS_NVENC_OK) {
            test_ok = 0;
            break;
        }
    }
    if (test_ok) {
        nvenc_unregister_slot(&sess, 0);
        printf("NVENC_SELFTEST_CYCLES cycles=16 ok=1\n");
    }

    /* Tiled VK_IMAGE_TILING_OPTIMAL COLOR_ATTACHMENT zero-copy CUDAARRAY self-test + 16 cycles. */
    if (test_ok && create_img && destroy_img && get_img_req && bind_img) {
        VkExternalMemoryImageCreateInfo emi = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        VkImageCreateInfo imci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = &emi,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_B8G8R8A8_UNORM,
            .extent = { W, H, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImage tiled_img = VK_NULL_HANDLE;
        VkDeviceMemory tiled_mem = VK_NULL_HANDLE;
        if (create_img(dev, &imci, NULL, &tiled_img) != VK_SUCCESS) {
            test_ok = 0;
        } else {
            VkMemoryRequirements treq;
            get_img_req(dev, tiled_img, &treq);
            uint32_t tmt = UINT32_MAX;
            for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
                if ((treq.memoryTypeBits & (1u << i)) != 0
                    && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
                    tmt = i;
                    break;
                }
            }
            VkMemoryDedicatedAllocateInfo ded_ai = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                .pNext = &exp_ai,
                .image = tiled_img,
            };
            VkMemoryAllocateInfo tmai = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .pNext = &ded_ai,
                .allocationSize = treq.size,
                .memoryTypeIndex = tmt,
            };
            if (tmt == UINT32_MAX
                || alloc_mem(dev, &tmai, NULL, &tiled_mem) != VK_SUCCESS
                || bind_img(dev, tiled_img, tiled_mem, 0) != VK_SUCCESS) {
                test_ok = 0;
            } else {
                VkMemoryGetFdInfoKHR tgfi = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
                    .memory = tiled_mem,
                    .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
                };
                for (int cycle = 0; test_ok && cycle < 16; cycle++) {
                    nvenc_unregister_slot(&sess, 1);
                    int tfd = -1;
                    if (get_mem_fd(dev, &tgfi, &tfd) != VK_SUCCESS || tfd < 0) {
                        test_ok = 0;
                        break;
                    }
                    struct cranos_nvenc_register_slot_req treg = {
                        .slot_id = 1,
                        .pitch = 0, /* tiled VK_IMAGE_TILING_OPTIMAL CUDAARRAY */
                        .mem_size = treq.size,
                        .offset = 0,
                    };
                    if (nvenc_register_slot(&sess, tfd, &treg, false) != CRANOS_NVENC_OK) {
                        test_ok = 0;
                        break;
                    }
                    struct cranos_nvenc_encode_slot_req tsreq = {
                        .slot_id = 1,
                        .flags = (cycle == 0) ? CRANOS_NVENC_FLAG_FORCE_IDR : 0,
                        .frame_index = 200u + (uint64_t)cycle,
                    };
                    struct cranos_nvenc_encode_resp eresp;
                    if (nvenc_encode_slot(&sess, &tsreq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp) != CRANOS_NVENC_OK
                        || eresp.bitstream_bytes < 16) {
                        test_ok = 0;
                        break;
                    }
                    if (cycle == 0) {
                        printf("NVENC_SELFTEST_TILED bytes=%u encode_us=%u\n",
                               eresp.bitstream_bytes, eresp.encode_us);
                    }
                }
                if (test_ok) {
                    nvenc_unregister_slot(&sess, 1);
                    printf("NVENC_SELFTEST_TILED_CYCLES cycles=16 ok=1\n");
                }
            }
            if (tiled_mem) free_mem(dev, tiled_mem, NULL);
            destroy_img(dev, tiled_img, NULL);
        }
    }

    /* Linear DMA-BUF self-test (matches real Mesa Venus / virglrenderer VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF):
     * verifies pitch==0 DMABUF fail-closed ERR_INVALID, linear VRAM DMA-BUF import, VRAM copy + NVENC
     * encode, and 8 register/unregister cycles. */
    if (test_ok && create_img && destroy_img && get_img_req && bind_img) {
        VkExternalMemoryImageCreateInfo demi = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkImageCreateInfo dimci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = &demi,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_B8G8R8A8_UNORM,
            .extent = { W, H, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_LINEAR,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImage db_img = VK_NULL_HANDLE;
        VkDeviceMemory db_mem = VK_NULL_HANDLE;
        if (create_img(dev, &dimci, NULL, &db_img) != VK_SUCCESS) {
            test_ok = 0;
        } else {
            VkMemoryRequirements dreq;
            get_img_req(dev, db_img, &dreq);
            int dmt = vk_find_mem_type(&mp, dreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkExportMemoryAllocateInfo dexp = {
                .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            VkMemoryDedicatedAllocateInfo dded = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                .pNext = &dexp,
                .image = db_img,
            };
            VkMemoryAllocateInfo dmai = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .pNext = &dded,
                .allocationSize = dreq.size,
                .memoryTypeIndex = (uint32_t)dmt,
            };
            if (dmt < 0 || alloc_mem(dev, &dmai, NULL, &db_mem) != VK_SUCCESS
                || bind_img(dev, db_img, db_mem, 0) != VK_SUCCESS) {
                test_ok = 0;
            } else {
                VkMemoryGetFdInfoKHR dgfi = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
                    .memory = db_mem,
                    .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                };
                VkImageSubresource dsub = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .arrayLayer = 0 };
                VkSubresourceLayout dlay;
                memset(&dlay, 0, sizeof(dlay));
                if (get_img_lay) {
                    get_img_lay(dev, db_img, &dsub, &dlay);
                }
                uint32_t db_pitch = dlay.rowPitch ? (uint32_t)dlay.rowPitch : PITCH;
                uint64_t db_off = dlay.offset;
                /* Verify linear DMA-BUF registration, encode, rejected rebind preserving the live
                 * slot, and 8 register/unregister cycles. */
                for (int cycle = 0; test_ok && cycle < 8; cycle++) {
                    nvenc_unregister_slot(&sess, 2);
                    int dfd = -1;
                    if (get_mem_fd(dev, &dgfi, &dfd) != VK_SUCCESS || dfd < 0) {
                        test_ok = 0;
                        break;
                    }
                    struct cranos_nvenc_register_slot_req dreg = {
                        .slot_id = 2, .pitch = db_pitch, .mem_size = dreq.size, .offset = db_off,
                    };
                    if (nvenc_register_slot(&sess, dfd, &dreg, true) != CRANOS_NVENC_OK) {
                        test_ok = 0;
                        break;
                    }
                    if (cycle == 0) {
                        /* Negative controls on a LIVE slot: undersized pitch and non-zero tiled
                         * offset must fail closed with ERR_INVALID AND leave slot 2 intact. */
                        int bad_fd = -1;
                        if (get_mem_fd(dev, &dgfi, &bad_fd) != VK_SUCCESS || bad_fd < 0) {
                            test_ok = 0;
                            break;
                        }
                        struct cranos_nvenc_register_slot_req bad_pitch = {
                            .slot_id = 2, .pitch = 4, .mem_size = dreq.size, .offset = db_off,
                        };
                        if (nvenc_register_slot(&sess, bad_fd, &bad_pitch, true) != CRANOS_NVENC_ERR_INVALID) {
                            fprintf(stderr, "nvenc self-test: undersized pitch DMABUF was not rejected\n");
                            test_ok = 0;
                            break;
                        }
                        bad_fd = -1;
                        if (get_mem_fd(dev, &dgfi, &bad_fd) != VK_SUCCESS || bad_fd < 0) {
                            test_ok = 0;
                            break;
                        }
                        struct cranos_nvenc_register_slot_req bad_off = {
                            .slot_id = 2, .pitch = 0, .mem_size = dreq.size, .offset = 4096,
                        };
                        if (nvenc_register_slot(&sess, bad_fd, &bad_off, true) != CRANOS_NVENC_ERR_INVALID) {
                            fprintf(stderr, "nvenc self-test: non-zero offset tiled DMABUF was not rejected\n");
                            test_ok = 0;
                            break;
                        }
                    }
                    struct cranos_nvenc_encode_slot_req dsreq = {
                        .slot_id = 2,
                        .flags = (cycle == 0) ? CRANOS_NVENC_FLAG_FORCE_IDR : 0,
                        .frame_index = 300u + (uint64_t)cycle,
                    };
                    struct cranos_nvenc_encode_resp eresp;
                    if (nvenc_encode_slot(&sess, &dsreq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp) != CRANOS_NVENC_OK
                        || eresp.bitstream_bytes < 16
                        || !(bs[0] == 0 && bs[1] == 0 && bs[2] == 0 && bs[3] == 1)) {
                        test_ok = 0;
                        break;
                    }
                    if (cycle == 0) {
                        printf("NVENC_SELFTEST_DMABUF bytes=%u encode_us=%u\n",
                               eresp.bitstream_bytes, eresp.encode_us);
                    }
                }
                if (test_ok) {
                    nvenc_unregister_slot(&sess, 2);
                    printf("NVENC_SELFTEST_DMABUF_CYCLES cycles=8 ok=1\n");
                }
            }
            if (db_mem) free_mem(dev, db_mem, NULL);
            destroy_img(dev, db_img, NULL);
        }
    }

    /* Tiled VK_IMAGE_TILING_OPTIMAL DMA-BUF self-test (matches real DXVK/Vulkan render targets
     * exported by Mesa Venus / virglrenderer as VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF). */
    if (test_ok && create_img && destroy_img && get_img_req && bind_img) {
        VkExternalMemoryImageCreateInfo temi = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkImageCreateInfo timci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = &temi,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_B8G8R8A8_UNORM,
            .extent = { W, H, 1 },
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                | VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | VK_IMAGE_USAGE_SAMPLED_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImage tdb_img = VK_NULL_HANDLE;
        VkDeviceMemory tdb_mem = VK_NULL_HANDLE;
        if (create_img(dev, &timci, NULL, &tdb_img) != VK_SUCCESS) {
            test_ok = 0;
        } else {
            VkMemoryRequirements tdreq;
            get_img_req(dev, tdb_img, &tdreq);
            int tdmt = vk_find_mem_type(&mp, tdreq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkExportMemoryAllocateInfo tdexp = {
                .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            };
            VkMemoryDedicatedAllocateInfo tdded = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                .pNext = &tdexp,
                .image = tdb_img,
            };
            VkMemoryAllocateInfo tdmai = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                .pNext = &tdded,
                .allocationSize = tdreq.size,
                .memoryTypeIndex = (uint32_t)tdmt,
            };
            if (tdmt < 0 || alloc_mem(dev, &tdmai, NULL, &tdb_mem) != VK_SUCCESS
                || bind_img(dev, tdb_img, tdb_mem, 0) != VK_SUCCESS) {
                test_ok = 0;
            } else {
                VkMemoryGetFdInfoKHR tdgfi = {
                    .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
                    .memory = tdb_mem,
                    .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                };
                for (int cycle = 0; test_ok && cycle < 8; cycle++) {
                    nvenc_unregister_slot(&sess, 3);
                    int tdfd = -1;
                    if (get_mem_fd(dev, &tdgfi, &tdfd) != VK_SUCCESS || tdfd < 0) {
                        test_ok = 0;
                        break;
                    }
                    struct cranos_nvenc_register_slot_req tdreg = {
                        .slot_id = 3, .pitch = 0, .mem_size = tdreq.size, .offset = 0,
                    };
                    if (nvenc_register_slot(&sess, tdfd, &tdreg, true) != CRANOS_NVENC_OK) {
                        test_ok = 0;
                        break;
                    }
                    if (cycle == 0) {
                        int bad_fd = -1;
                        if (get_mem_fd(dev, &tdgfi, &bad_fd) != VK_SUCCESS || bad_fd < 0) {
                            test_ok = 0;
                            break;
                        }
                        struct cranos_nvenc_register_slot_req bad_sz = {
                            .slot_id = 3, .pitch = 0, .mem_size = 4096, .offset = 0,
                        };
                        if (nvenc_register_slot(&sess, bad_fd, &bad_sz, true) != CRANOS_NVENC_ERR_INVALID) {
                            fprintf(stderr, "nvenc self-test: undersized tiled DMABUF was not rejected\n");
                            test_ok = 0;
                            break;
                        }
                    }
                    struct cranos_nvenc_encode_slot_req tdsreq = {
                        .slot_id = 3,
                        .flags = (cycle == 0) ? CRANOS_NVENC_FLAG_FORCE_IDR : 0,
                        .frame_index = 400u + (uint64_t)cycle,
                    };
                    struct cranos_nvenc_encode_resp eresp;
                    if (nvenc_encode_slot(&sess, &tdsreq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp) != CRANOS_NVENC_OK
                        || eresp.bitstream_bytes < 16
                        || !(bs[0] == 0 && bs[1] == 0 && bs[2] == 0 && bs[3] == 1)) {
                        test_ok = 0;
                        break;
                    }
                    if (cycle == 0) {
                        printf("NVENC_SELFTEST_DMABUF_TILED bytes=%u encode_us=%u\n",
                               eresp.bitstream_bytes, eresp.encode_us);
                    }
                }
                if (test_ok) {
                    nvenc_unregister_slot(&sess, 3);
                    printf("NVENC_SELFTEST_DMABUF_TILED_CYCLES cycles=8 ok=1\n");
                }
            }
            if (tdb_mem) free_mem(dev, tdb_mem, NULL);
            destroy_img(dev, tdb_img, NULL);
        }
    }

    free(bs);
    nvenc_close(&sess);
    unload_cuda_nvenc(&sess.api);
    free_mem(dev, vram, NULL);
    destroy_dev(dev, NULL);
    destroy_inst(inst, NULL);
    dlclose(lib_vk);
    return test_ok ? 0 : 9;
}

/* Separate CUDA contexts in one process still share driver threads. On
 * the RTX 2070 a driver thread faulted after one of two encoders closed.
 * Fork from the single-threaded listener before loading any driver. Only
 * the listener updates the count, including after a child crashes. */
#define MAX_CONNECTIONS 16
#define EXIT_SHUTDOWN 42
static atomic_uint *clients;
static volatile sig_atomic_t g_stop;
static int g_stop_pipe[2] = { -1, -1 };

static void on_stop_signal(int sig) {
    (void)sig;
    g_stop = 1;
    if (g_stop_pipe[1] >= 0) {
        unsigned char b = 1;
        ssize_t r = write(g_stop_pipe[1], &b, 1);
        (void)r;
    }
}

static bool wait_fd_or_stop(int fd, short events) {
    while (!g_stop) {
        struct pollfd pfds[2] = {
            { .fd = fd, .events = events, .revents = 0 },
            { .fd = g_stop_pipe[0], .events = POLLIN, .revents = 0 },
        };
        nfds_t nfds = (g_stop_pipe[0] >= 0) ? 2 : 1;
        int r = poll(pfds, nfds, -1);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (nfds == 2 && (pfds[1].revents & (POLLIN | POLLERR | POLLHUP)) != 0) {
            return false;
        }
        if ((pfds[0].revents & (POLLERR | POLLNVAL)) != 0) {
            return false;
        }
        if ((pfds[0].revents & (events | POLLHUP)) != 0) {
            return true;
        }
    }
    return false;
}

static bool recv_all_with_fd(int sock, void *buf, size_t n, int *out_fd, bool *bad_cmsg) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    if (out_fd) *out_fd = -1;
    if (bad_cmsg) *bad_cmsg = false;
    bool cmsg_error = false;
    while (got < n) {
        if (!wait_fd_or_stop(sock, POLLIN)) {
            if (out_fd && *out_fd >= 0) {
                close(*out_fd);
                *out_fd = -1;
            }
            return false;
        }
        struct iovec iov = { .iov_base = p + got, .iov_len = n - got };
        union {
            char buf[CMSG_SPACE(sizeof(int) * 8)];
            struct cmsghdr align;
        } u;
        struct msghdr msg;
        memset(&msg, 0, sizeof(msg));
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        msg.msg_control = u.buf;
        msg.msg_controllen = sizeof(u.buf);
        ssize_t r = recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
        if (r < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (r <= 0) {
            if (out_fd && *out_fd >= 0) {
                close(*out_fd);
                *out_fd = -1;
            }
            return false;
        }
        if ((msg.msg_flags & MSG_CTRUNC) != 0) {
            cmsg_error = true;
        }
        for (struct cmsghdr *c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
            if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS
                && c->cmsg_len >= CMSG_LEN(0)) {
                size_t data_bytes = c->cmsg_len - CMSG_LEN(0);
                size_t n_fds = data_bytes / sizeof(int);
                const uint8_t *data = CMSG_DATA(c);
                for (size_t i = 0; i < n_fds; i++) {
                    int rx = -1;
                    memcpy(&rx, data + i * sizeof(int), sizeof(rx));
                    if (rx < 0) continue;
                    if (!cmsg_error && out_fd && *out_fd < 0) {
                        *out_fd = rx;
                    } else {
                        close(rx);
                        cmsg_error = true;
                    }
                }
            }
        }
        if (cmsg_error && out_fd && *out_fd >= 0) {
            close(*out_fd);
            *out_fd = -1;
        }
        got += (size_t)r;
    }
    if (bad_cmsg) *bad_cmsg = cmsg_error;
    return true;
}

static bool send_all(int sock, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < n) {
        if (!wait_fd_or_stop(sock, POLLOUT)) return false;
        ssize_t w = send(sock, p + sent, n - sent, MSG_NOSIGNAL);
        if (w < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        if (w <= 0) return false;
        sent += (size_t)w;
    }
    return true;
}

static bool send_reply(int sock, uint16_t op, uint32_t status, uint64_t seq,
                       const void *hdr_extra, size_t hdr_extra_len,
                       const void *body, size_t body_len) {
    struct cranos_nvenc_hdr h = {
        .magic = CRANOS_NVENC_MAGIC,
        .version = CRANOS_NVENC_VERSION,
        .opcode = op,
        .status = status,
        .payload_len = (uint32_t)(hdr_extra_len + body_len),
        .seq = seq,
    };
    if (!send_all(sock, &h, sizeof(h))) return false;
    if (hdr_extra_len > 0 && !send_all(sock, hdr_extra, hdr_extra_len)) return false;
    if (body_len > 0 && !send_all(sock, body, body_len)) return false;
    return true;
}

/* Only the final service drain waits for other connections. A dedicated
 * connection may not acknowledge it while a sibling still has work. */
static bool drain_clients(void) {
    int64_t deadline = monotonic_us() + 250000;
    while (atomic_load(clients) > 1 && !g_stop) {
        if (monotonic_us() >= deadline) return false;
        struct pollfd wake = { .fd = g_stop_pipe[0], .events = POLLIN };
        if (poll(&wake, 1, 1) > 0) return false;
    }
    return !g_stop && atomic_load(clients) == 1;
}

static int serve_client(int fd, bool *out_shutdown) {
    *out_shutdown = false;
    struct nvenc_session sess;
    memset(&sess, 0, sizeof(sess));
    if (!load_cuda_nvenc(&sess.api)) return 1;
    uint8_t *bs = (uint8_t *)malloc(CRANOS_NVENC_MAX_BITSTREAM);
    if (!bs) {
        unload_cuda_nvenc(&sess.api);
        return 2;
    }

    uint8_t req_buf[256];
    for (;;) {
        struct cranos_nvenc_hdr hdr;
        int rx_fd = -1;
        bool bad_cmsg = false;
        if (!recv_all_with_fd(fd, &hdr, sizeof(hdr), &rx_fd, &bad_cmsg)) break;
        if (hdr.magic != CRANOS_NVENC_MAGIC || hdr.version != CRANOS_NVENC_VERSION
            || hdr.payload_len > sizeof(req_buf)) {
            if (rx_fd >= 0) close(rx_fd);
            break;
        }
        if (hdr.payload_len > 0) {
            int extra_fd = -1;
            bool payload_bad_cmsg = false;
            if (!recv_all_with_fd(fd, req_buf, hdr.payload_len, rx_fd < 0 ? &extra_fd : NULL,
                                  &payload_bad_cmsg)) {
                if (rx_fd >= 0) close(rx_fd);
                if (extra_fd >= 0) close(extra_fd);
                break;
            }
            if (payload_bad_cmsg) {
                bad_cmsg = true;
                if (rx_fd >= 0) {
                    close(rx_fd);
                    rx_fd = -1;
                }
                if (extra_fd >= 0) {
                    close(extra_fd);
                    extra_fd = -1;
                }
            } else if (rx_fd < 0) {
                rx_fd = extra_fd;
            }
        }
        if (bad_cmsg) {
            if (rx_fd >= 0) close(rx_fd);
            send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
            continue;
        }
        if (hdr.opcode == CRANOS_NVENC_OP_DRAIN) {
            if (rx_fd >= 0) close(rx_fd);
            bool ok = rx_fd < 0 && !hdr.payload_len && !sess.initialized && drain_clients();
            send_reply(fd, hdr.opcode, ok ? CRANOS_NVENC_OK : CRANOS_NVENC_ERR_INVALID,
                       hdr.seq, NULL, 0, NULL, 0);
            break;
        } else if (hdr.opcode == CRANOS_NVENC_OP_SHUTDOWN) {
            if (rx_fd >= 0) close(rx_fd);
            nvenc_close(&sess);
            send_reply(fd, hdr.opcode, CRANOS_NVENC_OK, hdr.seq, NULL, 0, NULL, 0);
            *out_shutdown = true;
            break;
        } else if (hdr.opcode == CRANOS_NVENC_OP_INIT) {
            if (rx_fd >= 0) close(rx_fd);
            if (hdr.payload_len != sizeof(struct cranos_nvenc_init_req)) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_init_req ireq;
            memcpy(&ireq, req_buf, sizeof(ireq));
            int rc = nvenc_init_session(&sess, &ireq);
            send_reply(fd, hdr.opcode, (uint32_t)rc, hdr.seq, NULL, 0, NULL, 0);
        } else if (hdr.opcode == CRANOS_NVENC_OP_RECONFIGURE) {
            if (rx_fd >= 0) close(rx_fd);
            if (hdr.payload_len != sizeof(struct cranos_nvenc_reconfig_req)) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_reconfig_req rreq;
            memcpy(&rreq, req_buf, sizeof(rreq));
            int rc = nvenc_reconfigure(&sess, &rreq);
            send_reply(fd, hdr.opcode, (uint32_t)rc, hdr.seq, NULL, 0, NULL, 0);
        } else if (hdr.opcode == CRANOS_NVENC_OP_ENCODE_FD) {
            if (hdr.payload_len != sizeof(struct cranos_nvenc_encode_req) || rx_fd < 0) {
                if (rx_fd >= 0) close(rx_fd);
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_encode_req ereq;
            memcpy(&ereq, req_buf, sizeof(ereq));
            struct cranos_nvenc_encode_resp eresp;
            int rc = nvenc_encode_external_fd(&sess, rx_fd, &ereq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp);
            if (rc == CRANOS_NVENC_OK) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_OK, hdr.seq,
                           &eresp, sizeof(eresp), bs, eresp.bitstream_bytes);
            } else {
                send_reply(fd, hdr.opcode, (uint32_t)rc, hdr.seq, NULL, 0, NULL, 0);
            }
        } else if (hdr.opcode == CRANOS_NVENC_OP_REGISTER_SLOT
                   || hdr.opcode == CRANOS_NVENC_OP_REGISTER_SHM_SLOT
                   || hdr.opcode == CRANOS_NVENC_OP_REGISTER_DMABUF_SLOT) {
            if (hdr.payload_len != sizeof(struct cranos_nvenc_register_slot_req) || rx_fd < 0) {
                if (rx_fd >= 0) close(rx_fd);
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_register_slot_req rreq;
            memcpy(&rreq, req_buf, sizeof(rreq));
            int rc;
            if (hdr.opcode == CRANOS_NVENC_OP_REGISTER_SHM_SLOT) {
                rc = register_shm_slot(&sess, rx_fd, &rreq);
                close(rx_fd);
            } else {
                rc = nvenc_register_slot(&sess, rx_fd, &rreq,
                                         hdr.opcode == CRANOS_NVENC_OP_REGISTER_DMABUF_SLOT);
            }
            send_reply(fd, hdr.opcode, (uint32_t)rc, hdr.seq, NULL, 0, NULL, 0);
        } else if (hdr.opcode == CRANOS_NVENC_OP_ENCODE_SLOT
                   || hdr.opcode == CRANOS_NVENC_OP_ENCODE_SHM_SLOT) {
            if (rx_fd >= 0) close(rx_fd);
            if (rx_fd >= 0 || hdr.payload_len != sizeof(struct cranos_nvenc_encode_slot_req)) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_encode_slot_req sreq;
            memcpy(&sreq, req_buf, sizeof(sreq));
            struct cranos_nvenc_encode_resp eresp;
            bool shm = hdr.opcode == CRANOS_NVENC_OP_ENCODE_SHM_SLOT;
            int rc = CRANOS_NVENC_ERR_INVALID;
            if (sreq.slot_id < CRANOS_NVENC_MAX_SLOTS
                && (sess.slots[sreq.slot_id].shm != NULL) == shm) {
                rc = nvenc_encode_slot(&sess, &sreq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp);
            }
            if (rc == CRANOS_NVENC_OK) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_OK, hdr.seq,
                           &eresp, sizeof(eresp), bs, eresp.bitstream_bytes);
            } else {
                send_reply(fd, hdr.opcode, (uint32_t)rc, hdr.seq, NULL, 0, NULL, 0);
            }
        } else if (hdr.opcode == CRANOS_NVENC_OP_UNREGISTER_SLOT) {
            if (rx_fd >= 0) close(rx_fd);
            if (hdr.payload_len != sizeof(struct cranos_nvenc_unregister_slot_req)) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_unregister_slot_req ureq;
            memcpy(&ureq, req_buf, sizeof(ureq));
            nvenc_unregister_slot(&sess, ureq.slot_id);
            send_reply(fd, hdr.opcode, CRANOS_NVENC_OK, hdr.seq, NULL, 0, NULL, 0);
        } else if (hdr.opcode == CRANOS_NVENC_OP_CLOSE_SESSION) {
            if (rx_fd >= 0) close(rx_fd);
            if (hdr.payload_len != 0) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            /* Synchronously destroy the NVENC session and every imported CUexternalMemory
             * surface BEFORE acknowledging so callers can treat OK as a hardware release
             * fence while keeping the worker daemon alive in accept() for future sessions. */
            nvenc_close(&sess);
            send_reply(fd, hdr.opcode, CRANOS_NVENC_OK, hdr.seq, NULL, 0, NULL, 0);
            break;
        } else {
            if (rx_fd >= 0) close(rx_fd);
            send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
        }
    }

    nvenc_close(&sess);
    unload_cuda_nvenc(&sess.api);
    free(bs);
    return 0;
}

static void start_client(int fd, int srv, int child_events, const sigset_t *old_mask) {
    if (atomic_load(clients) >= MAX_CONNECTIONS) return;
    static uint32_t sessions;
    pid_t listener = getpid();
    sessions++;
    atomic_fetch_add(clients, 1);
    pid_t pid = fork();
    if (pid < 0) {
        atomic_fetch_sub(clients, 1);
        return;
    }
    if (pid != 0) return;
    close(srv);
    close(child_events);
    close(g_stop_pipe[1]);
    g_stop_pipe[1] = -1;
    if (!take_user(ENCODER_USER(sessions))) {
        perror("nvenc: user of a session");
        _exit(1);
    }
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != listener ||
        sigprocmask(SIG_SETMASK, old_mask, NULL)) _exit(1);
    bool shutdown_req = false;
    int rc = serve_client(fd, &shutdown_req);
    close(fd);
    _exit(shutdown_req ? EXIT_SHUTDOWN : rc);
}

static void reap_clients(void) {
    int status;
    while (waitpid(-1, &status, WNOHANG) > 0) {
        unsigned before = atomic_fetch_sub(clients, 1);
        if (WIFSIGNALED(status))
            fprintf(stderr, "nvenc: session exited on signal %d\n", WTERMSIG(status));
        /* Legacy SHUTDOWN only stops a standalone daemon. */
        if (before == 1 && WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SHUTDOWN)
            on_stop_signal(0);
    }
}

static int accept_clients(int srv) {
    sigset_t blocked, old_mask;
    sigemptyset(&blocked);
    sigaddset(&blocked, SIGCHLD);
    if (sigprocmask(SIG_BLOCK, &blocked, &old_mask)) return 3;
    int child_events = signalfd(-1, &blocked, SFD_CLOEXEC | SFD_NONBLOCK);
    if (child_events < 0) return 3;
    clients = mmap(NULL, sizeof(*clients), PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (clients == MAP_FAILED) {
        close(child_events);
        return 3;
    }
    atomic_init(clients, 0);
    struct pollfd fds[] = {
        { .fd = srv, .events = POLLIN },
        { .fd = child_events, .events = POLLIN },
        { .fd = g_stop_pipe[0], .events = POLLIN },
    };
    int rc = 0;
    while (!g_stop) {
        if (poll(fds, 3, -1) < 0) {
            if (errno == EINTR) continue;
            rc = 3;
            break;
        }
        if (fds[1].revents) {
            struct signalfd_siginfo event;
            while (read(child_events, &event, sizeof(event)) > 0) {}
            reap_clients();
        }
        if (g_stop || fds[2].revents) break;
        if (!fds[0].revents) continue;
        int fd = accept4(srv, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            rc = 3;
            break;
        }
        start_client(fd, srv, child_events, &old_mask);
        close(fd);
    }
    /* No reader consumes this byte. All idle sockets wake at once. The
     * parent death signal covers a child stuck inside the driver. */
    on_stop_signal(0);
    int64_t deadline = monotonic_us() + 1500000;
    while (atomic_load(clients) && monotonic_us() < deadline) {
        reap_clients();
        if (atomic_load(clients)) usleep(1000);
    }
    if (atomic_load(clients)) rc = 3;
    close(child_events);
    munmap(clients, sizeof(*clients));
    return rc;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        return run_self_test();
    }
    if (argc == 3 && strcmp(argv[1], "--socket") == 0) {
        const char *path = argv[2];
        if (pipe2(g_stop_pipe, O_NONBLOCK | O_CLOEXEC) != 0) return 1;
        unlink(path);
        int srv = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (srv < 0) {
            close(g_stop_pipe[0]);
            close(g_stop_pipe[1]);
            return 1;
        }
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
        if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 4) != 0) {
            close(srv);
            close(g_stop_pipe[0]);
            close(g_stop_pipe[1]);
            return 2;
        }
        struct sigaction sa;
        memset(&sa, 0, sizeof(sa));
        sa.sa_handler = on_stop_signal;
        sigaction(SIGTERM, &sa, NULL);
        sigaction(SIGINT, &sa, NULL);
        signal(SIGPIPE, SIG_IGN);

        int rc = accept_clients(srv);
        close(srv);
        close(g_stop_pipe[0]);
        close(g_stop_pipe[1]);
        g_stop_pipe[0] = -1;
        g_stop_pipe[1] = -1;
        unlink(path);
        return rc;
    }
    fprintf(stderr, "Usage: %s --self-test | --socket <unix-path>\n", argv[0]);
    return 2;
}
