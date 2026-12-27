/* A graphics driver for tests. `LD_PRELOAD` puts it before the real loader. Its instance comes only after
 * the file `CARD_GATE` exists. `CARD_FAILS` makes the instance fail. It draws nothing. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define HANDLE(type) ((type)(uintptr_t)1)

VKAPI_ATTR VkResult VKAPI_CALL vkCreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *a,
                                                VkInstance *out) {
    (void)info; (void)a;
    while (access(getenv("CARD_GATE"), F_OK) != 0) usleep(1000);
    if (getenv("CARD_FAILS")) return VK_ERROR_INITIALIZATION_FAILED;
    *out = HANDLE(VkInstance);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyInstance(VkInstance i, const VkAllocationCallbacks *a) { (void)i; (void)a; }
VKAPI_ATTR VkResult VKAPI_CALL vkEnumeratePhysicalDevices(VkInstance i, uint32_t *count, VkPhysicalDevice *out) {
    (void)i;
    *count = 1;
    if (out) *out = HANDLE(VkPhysicalDevice);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceProperties(VkPhysicalDevice d, VkPhysicalDeviceProperties *p) {
    (void)d;
    memset(p, 0, sizeof(*p));
    p->apiVersion = VK_API_VERSION_1_2;
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice d, uint32_t *count,
                                                                    VkQueueFamilyProperties *out) {
    (void)d;
    *count = 1;
    if (out) *out = (VkQueueFamilyProperties){.queueFlags = VK_QUEUE_GRAPHICS_BIT, .queueCount = 1};
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateDevice(VkPhysicalDevice d, const VkDeviceCreateInfo *info,
                                              const VkAllocationCallbacks *a, VkDevice *out) {
    (void)d; (void)info; (void)a;
    *out = HANDLE(VkDevice);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyDevice(VkDevice d, const VkAllocationCallbacks *a) { (void)d; (void)a; }
VKAPI_ATTR VkResult VKAPI_CALL vkDeviceWaitIdle(VkDevice d) { (void)d; return VK_SUCCESS; }
VKAPI_ATTR void VKAPI_CALL vkGetDeviceQueue(VkDevice d, uint32_t f, uint32_t i, VkQueue *out) {
    (void)d; (void)f; (void)i;
    *out = HANDLE(VkQueue);
}
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceMemoryProperties(VkPhysicalDevice d, VkPhysicalDeviceMemoryProperties *p) {
    (void)d;
    memset(p, 0, sizeof(*p));
    p->memoryTypeCount = p->memoryHeapCount = 1;
    p->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                      VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
}
static VKAPI_ATTR VkResult VKAPI_CALL fd_properties(VkDevice d, VkExternalMemoryHandleTypeFlagBits t, int fd,
                                                    VkMemoryFdPropertiesKHR *p) {
    (void)d; (void)t; (void)fd; (void)p;
    return VK_ERROR_INVALID_EXTERNAL_HANDLE;
}
VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vkGetDeviceProcAddr(VkDevice d, const char *name) {
    (void)d;
    return strcmp(name, "vkGetMemoryFdPropertiesKHR") ? NULL : (PFN_vkVoidFunction)fd_properties;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateCommandPool(VkDevice d, const VkCommandPoolCreateInfo *info,
                                                   const VkAllocationCallbacks *a, VkCommandPool *out) {
    (void)d; (void)info; (void)a;
    *out = HANDLE(VkCommandPool);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyCommandPool(VkDevice d, VkCommandPool p, const VkAllocationCallbacks *a) {
    (void)d; (void)p; (void)a;
}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo *info,
                                                        VkCommandBuffer *out) {
    (void)d; (void)info;
    *out = HANDLE(VkCommandBuffer);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkFreeCommandBuffers(VkDevice d, VkCommandPool p, uint32_t n, const VkCommandBuffer *b) {
    (void)d; (void)p; (void)n; (void)b;
}
VKAPI_ATTR VkResult VKAPI_CALL vkCreateFence(VkDevice d, const VkFenceCreateInfo *info, const VkAllocationCallbacks *a,
                                             VkFence *out) {
    (void)d; (void)info; (void)a;
    *out = HANDLE(VkFence);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyFence(VkDevice d, VkFence f, const VkAllocationCallbacks *a) { (void)d; (void)f; (void)a; }
VKAPI_ATTR VkResult VKAPI_CALL vkCreateBuffer(VkDevice d, const VkBufferCreateInfo *info, const VkAllocationCallbacks *a,
                                              VkBuffer *out) {
    (void)d; (void)info; (void)a;
    *out = HANDLE(VkBuffer);
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkDestroyBuffer(VkDevice d, VkBuffer b, const VkAllocationCallbacks *a) { (void)d; (void)b; (void)a; }
VKAPI_ATTR void VKAPI_CALL vkGetBufferMemoryRequirements(VkDevice d, VkBuffer b, VkMemoryRequirements *r) {
    (void)d; (void)b;
    *r = (VkMemoryRequirements){.size = 1 << 24, .alignment = 4096, .memoryTypeBits = 1};
}
VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(VkDevice d, const VkMemoryAllocateInfo *info,
                                                const VkAllocationCallbacks *a, VkDeviceMemory *out) {
    (void)d; (void)a;
    void *memory = calloc(1, info->allocationSize);
    memcpy(out, &memory, sizeof(memory));
    return memory ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
}
VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice d, VkDeviceMemory m, const VkAllocationCallbacks *a) {
    (void)d; (void)a;
    void *memory;
    memcpy(&memory, &m, sizeof(memory));
    free(memory);
}
VKAPI_ATTR VkResult VKAPI_CALL vkBindBufferMemory(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) {
    (void)d; (void)b; (void)m; (void)o;
    return VK_SUCCESS;
}
VKAPI_ATTR VkResult VKAPI_CALL vkMapMemory(VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize n,
                                           VkMemoryMapFlags f, void **out) {
    (void)d; (void)o; (void)n; (void)f;
    memcpy(out, &m, sizeof(*out));
    return VK_SUCCESS;
}
VKAPI_ATTR void VKAPI_CALL vkUnmapMemory(VkDevice d, VkDeviceMemory m) { (void)d; (void)m; }
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceExternalSemaphoreProperties(
    VkPhysicalDevice d, const VkPhysicalDeviceExternalSemaphoreInfo *info, VkExternalSemaphoreProperties *p) {
    (void)d; (void)info;
    p->externalSemaphoreFeatures = VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT |
                                   VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT;
}
VKAPI_ATTR VkResult VKAPI_CALL vkGetPhysicalDeviceImageFormatProperties2(
    VkPhysicalDevice d, const VkPhysicalDeviceImageFormatInfo2 *info, VkImageFormatProperties2 *p) {
    (void)d; (void)info;
    VkExternalImageFormatProperties *shared = p->pNext;
    shared->externalMemoryProperties.externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT |
                                                              VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    return VK_SUCCESS;
}
/* Two modifiers for each format: linear and one more. */
VKAPI_ATTR void VKAPI_CALL vkGetPhysicalDeviceFormatProperties2(VkPhysicalDevice d, VkFormat f, VkFormatProperties2 *p) {
    (void)d; (void)f;
    VkDrmFormatModifierPropertiesListEXT *list = p->pNext;
    list->drmFormatModifierCount = 2;
    for (unsigned i = 0; list->pDrmFormatModifierProperties && i < 2; i++)
        list->pDrmFormatModifierProperties[i] = (VkDrmFormatModifierPropertiesEXT){
            .drmFormatModifier = i * 77, .drmFormatModifierPlaneCount = 1,
            .drmFormatModifierTilingFeatures = VK_FORMAT_FEATURE_TRANSFER_SRC_BIT};
}
