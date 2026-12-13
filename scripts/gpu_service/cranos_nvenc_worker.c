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

/* CUDA driver entrypoints loaded dynamically from libcuda.so.1. */
typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuCtxCreate_v2)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxDestroy_v2)(CUcontext);
typedef CUresult (*fn_cuCtxPushCurrent_v2)(CUcontext);
typedef CUresult (*fn_cuCtxPopCurrent_v2)(CUcontext *);
typedef CUresult (*fn_cuImportExternalMemory)(CUexternalMemory *, const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *);
typedef CUresult (*fn_cuExternalMemoryGetMappedBuffer)(CUdeviceptr *, CUexternalMemory, const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuDestroyExternalMemory)(CUexternalMemory);
typedef NVENCSTATUS (NVENCAPI *fn_NvEncodeAPICreateInstance)(NV_ENCODE_API_FUNCTION_LIST *);

struct cuda_api {
    void *lib_cuda;
    void *lib_nvenc;
    fn_cuInit init;
    fn_cuDeviceGet device_get;
    fn_cuCtxCreate_v2 ctx_create;
    fn_cuCtxDestroy_v2 ctx_destroy;
    fn_cuCtxPushCurrent_v2 ctx_push;
    fn_cuCtxPopCurrent_v2 ctx_pop;
    fn_cuImportExternalMemory import_ext_mem;
    fn_cuExternalMemoryGetMappedBuffer map_ext_buf;
    fn_cuMemFree_v2 mem_free;
    fn_cuDestroyExternalMemory destroy_ext_mem;
    NV_ENCODE_API_FUNCTION_LIST nvenc;
};

struct cached_slot {
    bool in_use;
    uint32_t pitch;
    CUexternalMemory ext_mem;
    CUdeviceptr dev_ptr;
    NV_ENC_REGISTERED_PTR reg_ptr;
};

struct nvenc_session {
    struct cuda_api api;
    CUcontext cu_ctx;
    void *encoder;
    NV_ENC_OUTPUT_PTR bitstream_buf;
    NV_ENC_CONFIG encode_cfg;
    NV_ENC_INITIALIZE_PARAMS init_params;
    uint32_t width;
    uint32_t height;
    uint32_t codec;
    NV_ENC_BUFFER_FORMAT buffer_fmt;
    struct cached_slot slots[CRANOS_NVENC_MAX_SLOTS];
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
    api->ctx_create = (fn_cuCtxCreate_v2)dlsym(api->lib_cuda, "cuCtxCreate_v2");
    api->ctx_destroy = (fn_cuCtxDestroy_v2)dlsym(api->lib_cuda, "cuCtxDestroy_v2");
    api->ctx_push = (fn_cuCtxPushCurrent_v2)dlsym(api->lib_cuda, "cuCtxPushCurrent_v2");
    api->ctx_pop = (fn_cuCtxPopCurrent_v2)dlsym(api->lib_cuda, "cuCtxPopCurrent_v2");
    api->import_ext_mem = (fn_cuImportExternalMemory)dlsym(api->lib_cuda, "cuImportExternalMemory");
    api->map_ext_buf = (fn_cuExternalMemoryGetMappedBuffer)dlsym(api->lib_cuda, "cuExternalMemoryGetMappedBuffer");
    api->mem_free = (fn_cuMemFree_v2)dlsym(api->lib_cuda, "cuMemFree_v2");
    if (!api->mem_free) {
        api->mem_free = (fn_cuMemFree_v2)dlsym(api->lib_cuda, "cuMemFree");
    }
    api->destroy_ext_mem = (fn_cuDestroyExternalMemory)dlsym(api->lib_cuda, "cuDestroyExternalMemory");

    fn_NvEncodeAPICreateInstance create_inst =
        (fn_NvEncodeAPICreateInstance)dlsym(api->lib_nvenc, "NvEncodeAPICreateInstance");

    if (!api->init || !api->device_get || !api->ctx_create || !api->ctx_destroy
        || !api->ctx_push || !api->ctx_pop || !api->import_ext_mem || !api->map_ext_buf
        || !api->mem_free || !api->destroy_ext_mem || !create_inst) {
        fprintf(stderr, "nvenc: missing CUDA/NVENC entrypoint\n");
        return false;
    }

    memset(&api->nvenc, 0, sizeof(api->nvenc));
    api->nvenc.version = NV_ENCODE_API_FUNCTION_LIST_VER;
    NVENCSTATUS st = create_inst(&api->nvenc);
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvenc: NvEncodeAPICreateInstance failed (%d)\n", (int)st);
        return false;
    }
    return true;
}

static void nvenc_unregister_slot(struct nvenc_session *s, uint32_t slot_id) {
    if (slot_id >= CRANOS_NVENC_MAX_SLOTS || !s->slots[slot_id].in_use) return;
    if (s->encoder && s->slots[slot_id].reg_ptr) {
        s->api.nvenc.nvEncUnregisterResource(s->encoder, s->slots[slot_id].reg_ptr);
    }
    if (s->slots[slot_id].dev_ptr) {
        s->api.mem_free(s->slots[slot_id].dev_ptr);
    }
    if (s->slots[slot_id].ext_mem) {
        s->api.destroy_ext_mem(s->slots[slot_id].ext_mem);
    }
    memset(&s->slots[slot_id], 0, sizeof(s->slots[slot_id]));
}

static void nvenc_close(struct nvenc_session *s) {
    for (uint32_t i = 0; i < CRANOS_NVENC_MAX_SLOTS; i++) {
        nvenc_unregister_slot(s, i);
    }
    if (s->encoder) {
        if (s->bitstream_buf) {
            s->api.nvenc.nvEncDestroyBitstreamBuffer(s->encoder, s->bitstream_buf);
            s->bitstream_buf = NULL;
        }
        s->api.nvenc.nvEncDestroyEncoder(s->encoder);
        s->encoder = NULL;
    }
    if (s->cu_ctx) {
        s->api.ctx_destroy(s->cu_ctx);
        s->cu_ctx = NULL;
    }
    s->initialized = false;
}

static int nvenc_init_session(struct nvenc_session *s, const struct cranos_nvenc_init_req *req) {
    if (req->width < 64 || req->width > 4096 || req->height < 64 || req->height > 4096
        || (req->width & 1u) != 0 || (req->height & 1u) != 0
        || req->fps_num == 0 || req->fps_den == 0
        || req->bitrate_bps < 500000u || req->bitrate_bps > 500000000u) {
        return CRANOS_NVENC_ERR_INVALID;
    }
    nvenc_close(s);

    if (s->api.init(0) != CUDA_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    CUdevice dev = 0;
    if (s->api.device_get(&dev, 0) != CUDA_SUCCESS) return CRANOS_NVENC_ERR_CUDA;
    if (s->api.ctx_create(&s->cu_ctx, 0, dev) != CUDA_SUCCESS) return CRANOS_NVENC_ERR_CUDA;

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

/* Imports `ext_fd` (taking ownership — caller must dup if keeping) as a CUDA VRAM buffer,
 * encodes one frame directly on RTX NVENC hardware with zero CPU pixel copies, and copies
 * only the compressed Annex-B bitstream into `out_buf`. */
static int nvenc_encode_external_fd(
    struct nvenc_session *s,
    int ext_fd,
    const struct cranos_nvenc_encode_req *req,
    uint8_t *out_buf,
    size_t out_cap,
    struct cranos_nvenc_encode_resp *resp
) {
    if (!s->initialized) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_NOT_INIT;
    }
    uint64_t need_bytes = (uint64_t)req->pitch * (uint64_t)s->height;
    if (req->pitch < s->width * 4u || req->mem_size == 0
        || req->offset > req->mem_size || need_bytes > req->mem_size - req->offset) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }

    int64_t t0 = monotonic_us();
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC hdesc;
    memset(&hdesc, 0, sizeof(hdesc));
    hdesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    hdesc.handle.fd = ext_fd;
    hdesc.size = req->mem_size;

    CUexternalMemory ext_mem = NULL;
    CUresult crc = s->api.import_ext_mem(&ext_mem, &hdesc);
    if (crc != CUDA_SUCCESS) {
        close(ext_fd);
        fprintf(stderr, "nvenc: cuImportExternalMemory failed (%d)\n", (int)crc);
        return CRANOS_NVENC_ERR_CUDA;
    }
    /* CUDA takes ownership of `ext_fd` upon successful cuImportExternalMemory. */

    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.offset = req->offset;
    bdesc.size = need_bytes;
    CUdeviceptr dev_ptr = 0;
    crc = s->api.map_ext_buf(&dev_ptr, ext_mem, &bdesc);
    if (crc != CUDA_SUCCESS || dev_ptr == 0) {
        s->api.destroy_ext_mem(ext_mem);
        fprintf(stderr, "nvenc: cuExternalMemoryGetMappedBuffer failed (%d)\n", (int)crc);
        return CRANOS_NVENC_ERR_CUDA;
    }

    NV_ENC_REGISTER_RESOURCE reg;
    memset(&reg, 0, sizeof(reg));
    reg.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width = s->width;
    reg.height = s->height;
    reg.pitch = req->pitch;
    reg.resourceToRegister = (void *)(uintptr_t)dev_ptr;
    reg.bufferFormat = s->buffer_fmt;
    reg.bufferUsage = NV_ENC_INPUT_IMAGE;

    NVENCSTATUS st = s->api.nvenc.nvEncRegisterResource(s->encoder, &reg);
    if (st != NV_ENC_SUCCESS) {
        s->api.mem_free(dev_ptr);
        s->api.destroy_ext_mem(ext_mem);
        fprintf(stderr, "nvenc: nvEncRegisterResource failed (%d)\n", (int)st);
        return CRANOS_NVENC_ERR_ENCODE;
    }

    NV_ENC_MAP_INPUT_RESOURCE map;
    memset(&map, 0, sizeof(map));
    map.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
    map.registeredResource = reg.registeredResource;
    st = s->api.nvenc.nvEncMapInputResource(s->encoder, &map);
    if (st != NV_ENC_SUCCESS) {
        s->api.nvenc.nvEncUnregisterResource(s->encoder, reg.registeredResource);
        s->api.mem_free(dev_ptr);
        s->api.destroy_ext_mem(ext_mem);
        fprintf(stderr, "nvenc: nvEncMapInputResource failed (%d)\n", (int)st);
        return CRANOS_NVENC_ERR_ENCODE;
    }

    NV_ENC_PIC_PARAMS pic;
    memset(&pic, 0, sizeof(pic));
    pic.version = NV_ENC_PIC_PARAMS_VER;
    pic.inputWidth = s->width;
    pic.inputHeight = s->height;
    pic.inputPitch = req->pitch;
    pic.inputBuffer = map.mappedResource;
    pic.outputBitstream = s->bitstream_buf;
    pic.bufferFmt = map.mappedBufferFmt;
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.frameIdx = (uint32_t)req->frame_index;
    pic.inputTimeStamp = req->frame_index;
    if ((req->flags & CRANOS_NVENC_FLAG_FORCE_IDR) != 0) {
        pic.encodePicFlags = NV_ENC_PIC_FLAG_FORCEIDR | NV_ENC_PIC_FLAG_OUTPUT_SPSPPS;
    }

    st = s->api.nvenc.nvEncEncodePicture(s->encoder, &pic);
    int rc = CRANOS_NVENC_OK;
    if (st != NV_ENC_SUCCESS) {
        fprintf(stderr, "nvenc: nvEncEncodePicture failed (%d)\n", (int)st);
        rc = CRANOS_NVENC_ERR_ENCODE;
    } else {
        NV_ENC_LOCK_BITSTREAM lock;
        memset(&lock, 0, sizeof(lock));
        lock.version = NV_ENC_LOCK_BITSTREAM_VER;
        lock.outputBitstream = s->bitstream_buf;
        st = s->api.nvenc.nvEncLockBitstream(s->encoder, &lock);
        if (st != NV_ENC_SUCCESS) {
            fprintf(stderr, "nvenc: nvEncLockBitstream failed (%d)\n", (int)st);
            rc = CRANOS_NVENC_ERR_ENCODE;
        } else {
            if (lock.bitstreamSizeInBytes > out_cap) {
                rc = CRANOS_NVENC_ERR_TOO_LARGE;
            } else {
                memcpy(out_buf, lock.bitstreamBufferPtr, lock.bitstreamSizeInBytes);
                memset(resp, 0, sizeof(*resp));
                resp->frame_index = req->frame_index;
                resp->bitstream_bytes = lock.bitstreamSizeInBytes;
                resp->encode_us = (uint32_t)(monotonic_us() - t0);
                resp->picture_type = (uint32_t)lock.pictureType;
            }
            s->api.nvenc.nvEncUnlockBitstream(s->encoder, s->bitstream_buf);
        }
    }

    s->api.nvenc.nvEncUnmapInputResource(s->encoder, map.mappedResource);
    s->api.nvenc.nvEncUnregisterResource(s->encoder, reg.registeredResource);
    s->api.mem_free(dev_ptr);
    s->api.destroy_ext_mem(ext_mem);
    return rc;
}

static int nvenc_register_slot(
    struct nvenc_session *s,
    int ext_fd,
    const struct cranos_nvenc_register_slot_req *req
) {
    if (!s->initialized) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_NOT_INIT;
    }
    uint64_t need_bytes = (uint64_t)req->pitch * (uint64_t)s->height;
    if (req->slot_id >= CRANOS_NVENC_MAX_SLOTS || req->pitch < s->width * 4u
        || req->mem_size == 0 || req->offset > req->mem_size
        || need_bytes > req->mem_size - req->offset) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_INVALID;
    }
    nvenc_unregister_slot(s, req->slot_id);

    CUDA_EXTERNAL_MEMORY_HANDLE_DESC hdesc;
    memset(&hdesc, 0, sizeof(hdesc));
    hdesc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    hdesc.handle.fd = ext_fd;
    hdesc.size = req->mem_size;
    CUexternalMemory ext_mem = NULL;
    if (s->api.import_ext_mem(&ext_mem, &hdesc) != CUDA_SUCCESS) {
        close(ext_fd);
        return CRANOS_NVENC_ERR_CUDA;
    }
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bdesc;
    memset(&bdesc, 0, sizeof(bdesc));
    bdesc.offset = req->offset;
    bdesc.size = need_bytes;
    CUdeviceptr dev_ptr = 0;
    if (s->api.map_ext_buf(&dev_ptr, ext_mem, &bdesc) != CUDA_SUCCESS || dev_ptr == 0) {
        s->api.destroy_ext_mem(ext_mem);
        return CRANOS_NVENC_ERR_CUDA;
    }
    NV_ENC_REGISTER_RESOURCE reg;
    memset(&reg, 0, sizeof(reg));
    reg.version = NV_ENC_REGISTER_RESOURCE_VER;
    reg.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
    reg.width = s->width;
    reg.height = s->height;
    reg.pitch = req->pitch;
    reg.resourceToRegister = (void *)(uintptr_t)dev_ptr;
    reg.bufferFormat = s->buffer_fmt;
    reg.bufferUsage = NV_ENC_INPUT_IMAGE;
    if (s->api.nvenc.nvEncRegisterResource(s->encoder, &reg) != NV_ENC_SUCCESS) {
        s->api.mem_free(dev_ptr);
        s->api.destroy_ext_mem(ext_mem);
        return CRANOS_NVENC_ERR_ENCODE;
    }
    s->slots[req->slot_id].in_use = true;
    s->slots[req->slot_id].pitch = req->pitch;
    s->slots[req->slot_id].ext_mem = ext_mem;
    s->slots[req->slot_id].dev_ptr = dev_ptr;
    s->slots[req->slot_id].reg_ptr = reg.registeredResource;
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
    struct cached_slot *slot = &s->slots[req->slot_id];
    int64_t t0 = monotonic_us();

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
    pic.inputPitch = slot->pitch;
    pic.inputBuffer = map.mappedResource;
    pic.outputBitstream = s->bitstream_buf;
    pic.bufferFmt = map.mappedBufferFmt;
    pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
    pic.frameIdx = (uint32_t)req->frame_index;
    pic.inputTimeStamp = req->frame_index;
    if ((req->flags & CRANOS_NVENC_FLAG_FORCE_IDR) != 0) {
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
                resp->frame_index = req->frame_index;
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
    if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) return 2;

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
    const char *dev_exts[] = { "VK_KHR_external_memory", "VK_KHR_external_memory_fd" };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (create_dev(phys, &dci, NULL, &dev) != VK_SUCCESS) return 4;

    PFN_vkAllocateMemory alloc_mem = (PFN_vkAllocateMemory)get_dev_proc(dev, "vkAllocateMemory");
    PFN_vkFreeMemory free_mem = (PFN_vkFreeMemory)get_dev_proc(dev, "vkFreeMemory");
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
        if (nvenc_register_slot(&sess, fd, &rreq) != CRANOS_NVENC_OK) {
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
        if (nvenc_register_slot(&sess, cfd, &rreq) != CRANOS_NVENC_OK) {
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

    free(bs);
    nvenc_close(&sess);
    free_mem(dev, vram, NULL);
    destroy_dev(dev, NULL);
    destroy_inst(inst, NULL);
    dlclose(lib_vk);
    return test_ok ? 0 : 9;
}

static bool recv_all_with_fd(int sock, void *buf, size_t n, int *out_fd, bool *bad_cmsg) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    if (out_fd) *out_fd = -1;
    if (bad_cmsg) *bad_cmsg = false;
    bool cmsg_error = false;
    while (got < n) {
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
        if (r < 0 && errno == EINTR) continue;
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
        ssize_t w = send(sock, p + sent, n - sent, MSG_NOSIGNAL);
        if (w < 0 && errno == EINTR) continue;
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

static int serve_client(int fd) {
    struct nvenc_session sess;
    memset(&sess, 0, sizeof(sess));
    if (!load_cuda_nvenc(&sess.api)) return 1;
    uint8_t *bs = (uint8_t *)malloc(CRANOS_NVENC_MAX_BITSTREAM);
    if (!bs) return 2;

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
        if (hdr.opcode == CRANOS_NVENC_OP_SHUTDOWN) {
            if (rx_fd >= 0) close(rx_fd);
            send_reply(fd, hdr.opcode, CRANOS_NVENC_OK, hdr.seq, NULL, 0, NULL, 0);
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
        } else if (hdr.opcode == CRANOS_NVENC_OP_REGISTER_SLOT) {
            if (hdr.payload_len != sizeof(struct cranos_nvenc_register_slot_req) || rx_fd < 0) {
                if (rx_fd >= 0) close(rx_fd);
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_register_slot_req rreq;
            memcpy(&rreq, req_buf, sizeof(rreq));
            int rc = nvenc_register_slot(&sess, rx_fd, &rreq);
            send_reply(fd, hdr.opcode, (uint32_t)rc, hdr.seq, NULL, 0, NULL, 0);
        } else if (hdr.opcode == CRANOS_NVENC_OP_ENCODE_SLOT) {
            if (rx_fd >= 0) close(rx_fd);
            if (hdr.payload_len != sizeof(struct cranos_nvenc_encode_slot_req)) {
                send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
                continue;
            }
            struct cranos_nvenc_encode_slot_req sreq;
            memcpy(&sreq, req_buf, sizeof(sreq));
            struct cranos_nvenc_encode_resp eresp;
            int rc = nvenc_encode_slot(&sess, &sreq, bs, CRANOS_NVENC_MAX_BITSTREAM, &eresp);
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
        } else {
            if (rx_fd >= 0) close(rx_fd);
            send_reply(fd, hdr.opcode, CRANOS_NVENC_ERR_INVALID, hdr.seq, NULL, 0, NULL, 0);
        }
    }

    nvenc_close(&sess);
    free(bs);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        return run_self_test();
    }
    if (argc == 3 && strcmp(argv[1], "--socket") == 0) {
        const char *path = argv[2];
        unlink(path);
        int srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (srv < 0) return 1;
        struct sockaddr_un addr;
        memset(&addr, 0, sizeof(addr));
        addr.sun_family = AF_UNIX;
        strncpy(addr.sun_path, path, sizeof(addr.sun_path) - 1);
        if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 2) != 0) {
            close(srv);
            return 2;
        }
        int cli = accept4(srv, NULL, NULL, SOCK_CLOEXEC);
        close(srv);
        if (cli < 0) return 3;
        int rc = serve_client(cli);
        close(cli);
        unlink(path);
        return rc;
    }
    fprintf(stderr, "Usage: %s --self-test | --socket <unix-path>\n", argv[0]);
    return 2;
}
