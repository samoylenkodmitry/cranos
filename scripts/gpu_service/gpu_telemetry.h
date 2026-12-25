/* Lazy on-demand NVML telemetry loader for cranos_gpu_service.
 * Zero work happens at boot or while idle: libnvidia-ml.so.1 is opened only
 * on the first CRANOS_GPU_OP_GPU_TELEMETRY request and closed before drain. */
#ifndef CRANOS_GPU_TELEMETRY_H
#define CRANOS_GPU_TELEMETRY_H

#include <dlfcn.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "protocol.h"

_Static_assert(sizeof(struct cranos_gpu_telemetry_resp) == 48u,
               "cranos_gpu_telemetry_resp ABI size mismatch");

typedef int cranos_nvml_return_t;
typedef struct cranos_nvml_device_st *cranos_nvml_device_t;

typedef struct {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} cranos_nvml_memory_t;

typedef struct {
    unsigned int gpu;
    unsigned int memory;
} cranos_nvml_utilization_t;

typedef cranos_nvml_return_t (*fn_nvml_init)(void);
typedef cranos_nvml_return_t (*fn_nvml_shutdown)(void);
typedef cranos_nvml_return_t (*fn_nvml_get_handle)(unsigned int, cranos_nvml_device_t *);
typedef cranos_nvml_return_t (*fn_nvml_get_pstate)(cranos_nvml_device_t, unsigned int *);
typedef cranos_nvml_return_t (*fn_nvml_get_power)(cranos_nvml_device_t, unsigned int *);
typedef cranos_nvml_return_t (*fn_nvml_get_temp)(cranos_nvml_device_t, unsigned int, unsigned int *);
typedef cranos_nvml_return_t (*fn_nvml_get_memory)(cranos_nvml_device_t, cranos_nvml_memory_t *);
typedef cranos_nvml_return_t (*fn_nvml_get_util)(cranos_nvml_device_t, cranos_nvml_utilization_t *);

#define CRANOS_NVML_SUCCESS         0
#define CRANOS_NVML_TEMPERATURE_GPU 0u

struct gpu_telemetry_state {
    bool initialized;
    bool unavailable;
    void *lib;
    cranos_nvml_device_t dev;
    fn_nvml_shutdown shutdown;
    fn_nvml_get_pstate get_pstate;
    fn_nvml_get_power get_power;
    fn_nvml_get_temp get_temp;
    fn_nvml_get_memory get_memory;
    fn_nvml_get_util get_util;
};

static inline void gpu_telemetry_cleanup(struct gpu_telemetry_state *st) {
    if (!st) return;
    if (st->initialized && st->shutdown) {
        (void)st->shutdown();
    }
    if (st->lib) {
        dlclose(st->lib);
    }
    memset(st, 0, sizeof(*st));
}

static inline bool gpu_telemetry_ensure_init(struct gpu_telemetry_state *st) {
    if (st->initialized) return true;
    if (st->unavailable) return false;

    void *lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        st->unavailable = true;
        return false;
    }

    fn_nvml_init init_fn = (fn_nvml_init)dlsym(lib, "nvmlInit_v2");
    if (!init_fn) init_fn = (fn_nvml_init)dlsym(lib, "nvmlInit");
    fn_nvml_shutdown shutdown_fn = (fn_nvml_shutdown)dlsym(lib, "nvmlShutdown");
    fn_nvml_get_handle get_handle =
        (fn_nvml_get_handle)dlsym(lib, "nvmlDeviceGetHandleByIndex_v2");
    if (!get_handle) {
        get_handle = (fn_nvml_get_handle)dlsym(lib, "nvmlDeviceGetHandleByIndex");
    }

    if (!init_fn || !shutdown_fn || !get_handle) {
        dlclose(lib);
        st->unavailable = true;
        return false;
    }
    if (init_fn() != CRANOS_NVML_SUCCESS) {
        dlclose(lib);
        st->unavailable = true;
        return false;
    }

    cranos_nvml_device_t dev = NULL;
    if (get_handle(0u, &dev) != CRANOS_NVML_SUCCESS || !dev) {
        (void)shutdown_fn();
        dlclose(lib);
        st->unavailable = true;
        return false;
    }

    st->lib = lib;
    st->dev = dev;
    st->shutdown = shutdown_fn;
    st->get_pstate = (fn_nvml_get_pstate)dlsym(lib, "nvmlDeviceGetPerformanceState");
    st->get_power = (fn_nvml_get_power)dlsym(lib, "nvmlDeviceGetPowerUsage");
    st->get_temp = (fn_nvml_get_temp)dlsym(lib, "nvmlDeviceGetTemperature");
    st->get_memory = (fn_nvml_get_memory)dlsym(lib, "nvmlDeviceGetMemoryInfo");
    st->get_util = (fn_nvml_get_util)dlsym(lib, "nvmlDeviceGetUtilizationRates");
    st->initialized = true;
    return true;
}

static inline uint32_t gpu_telemetry_query(struct gpu_telemetry_state *st,
                                           struct cranos_gpu_telemetry_resp *out) {
    memset(out, 0, sizeof(*out));
    if (!gpu_telemetry_ensure_init(st)) {
        return CRANOS_GPU_ERR_UNSUPPORTED;
    }

    if (st->get_pstate) {
        unsigned int ps = 32u;
        if (st->get_pstate(st->dev, &ps) == CRANOS_NVML_SUCCESS && ps <= 15u) {
            out->pstate = (uint32_t)ps;
            out->valid_flags |= CRANOS_GPU_TELEM_PSTATE;
        }
    }
    if (st->get_power) {
        unsigned int mw = 0u;
        if (st->get_power(st->dev, &mw) == CRANOS_NVML_SUCCESS) {
            out->power_mw = (uint32_t)mw;
            out->valid_flags |= CRANOS_GPU_TELEM_POWER_MW;
        }
    }
    if (st->get_temp) {
        unsigned int tc = 0u;
        if (st->get_temp(st->dev, CRANOS_NVML_TEMPERATURE_GPU, &tc) == CRANOS_NVML_SUCCESS
            && tc <= 255u) {
            out->temp_c = (uint32_t)tc;
            out->valid_flags |= CRANOS_GPU_TELEM_TEMP_C;
        }
    }
    if (st->get_memory) {
        cranos_nvml_memory_t mem;
        memset(&mem, 0, sizeof(mem));
        if (st->get_memory(st->dev, &mem) == CRANOS_NVML_SUCCESS && mem.total > 0ULL) {
            out->vram_used_bytes = (uint64_t)mem.used;
            out->vram_free_bytes = (uint64_t)mem.free;
            out->vram_total_bytes = (uint64_t)mem.total;
            out->valid_flags |= CRANOS_GPU_TELEM_VRAM;
        }
    }
    if (st->get_util) {
        cranos_nvml_utilization_t util;
        memset(&util, 0, sizeof(util));
        if (st->get_util(st->dev, &util) == CRANOS_NVML_SUCCESS
            && util.gpu <= 100u && util.memory <= 100u) {
            out->gpu_util_pct = (uint32_t)util.gpu;
            out->mem_util_pct = (uint32_t)util.memory;
            out->valid_flags |= CRANOS_GPU_TELEM_UTIL;
        }
    }

    return out->valid_flags ? CRANOS_GPU_OK : CRANOS_GPU_ERR_UNSUPPORTED;
}

#endif /* CRANOS_GPU_TELEMETRY_H */
