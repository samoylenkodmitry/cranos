// Explicit diagnostic layer for disposable Linux guests. The observer reads
// the client's stderr. Neither the Wayland server nor the desktop contributes.
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <time.h>
#include <vulkan/vk_layer.h>

struct dispatch {
    void *key;
    struct dispatch *next;
    VkInstance instance;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkDestroyDevice destroy;
    PFN_vkQueueSubmit submit;
    PFN_vkQueueSubmit2 submit2;
    PFN_vkQueueSubmit2KHR submit2_khr;
    int hardware;
};

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static struct dispatch *tables;

// Vulkan's loader shares the instance dispatch key with physical devices
// and the device key with its queues. Destruction requires caller quiescence.
static void install(struct dispatch *d, void *handle) {
    memcpy(&d->key, handle, sizeof(d->key));
    pthread_mutex_lock(&lock);
    d->next = tables;
    tables = d;
    pthread_mutex_unlock(&lock);
}

static struct dispatch *lookup(void *handle, int remove_entry) {
    void *key;
    memcpy(&key, handle, sizeof(key));
    pthread_mutex_lock(&lock);
    struct dispatch **p = &tables;
    while (*p && (*p)->key != key)
        p = &(*p)->next;
    struct dispatch *found = *p;
    if (found && remove_entry)
        *p = found->next;
    pthread_mutex_unlock(&lock);
    return found;
}

static VkResult create_instance(const VkInstanceCreateInfo *info,
                                const VkAllocationCallbacks *alloc, VkInstance *out) {
    VkLayerInstanceCreateInfo *link = (void *)info->pNext;
    while (link && (link->sType != VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO ||
                    link->function != VK_LAYER_LINK_INFO))
        link = (void *)link->pNext;
    if (!link || !link->u.pLayerInfo)
        return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    if (!create)
        return VK_ERROR_INITIALIZATION_FAILED;
    struct dispatch *d = calloc(1, sizeof(*d));
    if (!d)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult result = create(info, alloc, out);
    if (result == VK_SUCCESS) {
        d->instance = *out;
        d->gipa = gipa;
        install(d, *out);
    } else {
        free(d);
    }
    return result;
}

static void destroy_instance(VkInstance instance, const VkAllocationCallbacks *alloc) {
    if (!instance)
        return;
    struct dispatch *d = lookup(instance, 1);
    PFN_vkDestroyInstance destroy = (PFN_vkDestroyInstance)d->gipa(instance, "vkDestroyInstance");
    destroy(instance, alloc);
    free(d);
}

static VkResult create_device(VkPhysicalDevice phys, const VkDeviceCreateInfo *info,
                              const VkAllocationCallbacks *alloc, VkDevice *out) {
    VkLayerDeviceCreateInfo *link = (void *)info->pNext;
    while (link && (link->sType != VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO ||
                    link->function != VK_LAYER_LINK_INFO))
        link = (void *)link->pNext;
    struct dispatch *parent = lookup(phys, 0);
    if (!link || !link->u.pLayerInfo || !parent)
        return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(parent->instance, "vkCreateDevice");
    if (!create || !gdpa)
        return VK_ERROR_INITIALIZATION_FAILED;
    struct dispatch *d = calloc(1, sizeof(*d));
    if (!d)
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult result = create(phys, info, alloc, out);
    if (result != VK_SUCCESS) {
        free(d);
        return result;
    }
    PFN_vkGetPhysicalDeviceProperties props =
        (PFN_vkGetPhysicalDeviceProperties)gipa(parent->instance, "vkGetPhysicalDeviceProperties");
    VkPhysicalDeviceProperties p;
    props(phys, &p);
    d->hardware = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
                   p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) &&
                  strstr(p.deviceName, "Venus");
    d->gdpa = gdpa;
    d->destroy = (PFN_vkDestroyDevice)gdpa(*out, "vkDestroyDevice");
    d->submit = (PFN_vkQueueSubmit)gdpa(*out, "vkQueueSubmit");
    d->submit2 = (PFN_vkQueueSubmit2)gdpa(*out, "vkQueueSubmit2");
    d->submit2_khr = (PFN_vkQueueSubmit2KHR)gdpa(*out, "vkQueueSubmit2KHR");
    install(d, *out);
    return result;
}

static void destroy_device(VkDevice dev, const VkAllocationCallbacks *alloc) {
    if (!dev)
        return;
    struct dispatch *d = lookup(dev, 1);
    d->destroy(dev, alloc);
    free(d);
}

// One short line per successful nonempty submission, bounded per process.
// These are command buffers accepted by the driver, not fence completions.
static void record(uint64_t buffers) {
    static _Atomic uint32_t records;
    if (!buffers || atomic_load(&records) >= 16384 || atomic_fetch_add(&records, 1) >= 16384)
        return;
    int saved_errno = errno;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    unsigned long long when = (unsigned long long)ts.tv_sec * 1000000000ULL + ts.tv_nsec;
    char line[80];
    int len = snprintf(line, sizeof(line), "VENUS_SUBMIT %ld %llu %llu\n", (long)getpid(),
                       (unsigned long long)buffers, when);
    // Stop on a lost or partial record. Never retry a suffix that might
    // be interleaved with Chrome output from another process.
    if (len <= 0 || (size_t)len >= sizeof(line) ||
        write(STDERR_FILENO, line, (size_t)len) != len)
        atomic_store(&records, 16384);
    errno = saved_errno;
}

static VkResult submit(VkQueue q, uint32_t n, const VkSubmitInfo *ops, VkFence fence) {
    struct dispatch *d = lookup(q, 0);
    VkResult r = d->submit(q, n, ops, fence);
    if (r == VK_SUCCESS && d->hardware) {
        uint64_t buffers = 0;
        for (uint32_t i = 0; i < n; ++i)
            buffers += ops[i].commandBufferCount;
        record(buffers);
    }
    return r;
}

static VkResult submit2_impl(VkQueue q, uint32_t n, const VkSubmitInfo2 *ops, VkFence fence, int khr) {
    struct dispatch *d = lookup(q, 0);
    VkResult r = (khr ? d->submit2_khr : d->submit2)(q, n, ops, fence);
    if (r == VK_SUCCESS && d->hardware) {
        uint64_t buffers = 0;
        for (uint32_t i = 0; i < n; ++i)
            buffers += ops[i].commandBufferInfoCount;
        record(buffers);
    }
    return r;
}

static VkResult submit2(VkQueue q, uint32_t n, const VkSubmitInfo2 *ops, VkFence fence) {
    return submit2_impl(q, n, ops, fence, 0);
}

static VkResult submit2_khr(VkQueue q, uint32_t n, const VkSubmitInfo2 *ops, VkFence fence) {
    return submit2_impl(q, n, ops, fence, 1);
}

static PFN_vkVoidFunction intercept(const char *name, PFN_vkVoidFunction next) {
    if (!next) return NULL;
    if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)destroy_device;
    if (!strcmp(name, "vkQueueSubmit")) return (PFN_vkVoidFunction)submit;
    if (!strcmp(name, "vkQueueSubmit2")) return (PFN_vkVoidFunction)submit2;
    if (!strcmp(name, "vkQueueSubmit2KHR")) return (PFN_vkVoidFunction)submit2_khr;
    return next;
}

static PFN_vkVoidFunction device_proc(VkDevice dev, const char *name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)device_proc;
    if (!dev) return NULL;
    return intercept(name, lookup(dev, 0)->gdpa(dev, name));
}

static PFN_vkVoidFunction instance_proc(VkInstance instance, const char *name) {
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)instance_proc;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)create_instance;
    if (!instance) return NULL;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)device_proc;
    if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)create_device;
    if (!strcmp(name, "vkDestroyInstance")) return (PFN_vkVoidFunction)destroy_instance;
    return intercept(name, lookup(instance, 0)->gipa(instance, name));
}

VkResult vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v) {
    if (!v || v->loaderLayerInterfaceVersion < 2)
        return VK_ERROR_INITIALIZATION_FAILED;
    v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = instance_proc;
    v->pfnGetDeviceProcAddr = device_proc;
    v->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
