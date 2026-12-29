/* A Vulkan layer for tests: a graphics card made of software says that it is a virtual card.
 *
 * The OpenGL driver of Mesa on Vulkan refuses a software card, unless the program asks for software drawing. That request
 * also skips the code for a real card. With this layer a test without a real card reaches this code. */
#include <string.h>
#include <vulkan/vk_layer.h>
#include <vulkan/vulkan.h>

#define PUBLIC __attribute__((visibility("default")))

/* A test program has one instance. */
static PFN_vkGetInstanceProcAddr next_address;
static VkInstance instance_in_use;

static PFN_vkVoidFunction next(const char *name) {
    return next_address(instance_in_use, name);
}

static void change(VkPhysicalDeviceProperties *properties) {
    if (properties->deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) properties->deviceType = VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU;
}

static VKAPI_ATTR void VKAPI_CALL properties(VkPhysicalDevice card, VkPhysicalDeviceProperties *out) {
    ((PFN_vkGetPhysicalDeviceProperties)next("vkGetPhysicalDeviceProperties"))(card, out);
    change(out);
}

static VKAPI_ATTR void VKAPI_CALL properties2(VkPhysicalDevice card, VkPhysicalDeviceProperties2 *out) {
    ((PFN_vkGetPhysicalDeviceProperties2)next("vkGetPhysicalDeviceProperties2"))(card, out);
    change(&out->properties);
}

static VKAPI_ATTR VkResult VKAPI_CALL create_instance(
    const VkInstanceCreateInfo *info, const VkAllocationCallbacks *allocator, VkInstance *instance) {
    VkLayerInstanceCreateInfo *link = (VkLayerInstanceCreateInfo *)info->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerInstanceCreateInfo *)link->pNext;
    if (!link) return VK_ERROR_INITIALIZATION_FAILED;
    next_address = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    instance_in_use = VK_NULL_HANDLE;
    VkResult result = ((PFN_vkCreateInstance)next("vkCreateInstance"))(info, allocator, instance);
    if (result == VK_SUCCESS) instance_in_use = *instance;
    return result;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL address(VkInstance instance, const char *name) {
    if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)address;
    if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)create_instance;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties")) return (PFN_vkVoidFunction)properties;
    if (!strcmp(name, "vkGetPhysicalDeviceProperties2") || !strcmp(name, "vkGetPhysicalDeviceProperties2KHR"))
        return (PFN_vkVoidFunction)properties2;
    return next_address ? next_address(instance, name) : NULL;
}

PUBLIC VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *layer) {
    if (layer->loaderLayerInterfaceVersion > 2) layer->loaderLayerInterfaceVersion = 2;
    layer->pfnGetInstanceProcAddr = address;
    layer->pfnGetDeviceProcAddr = NULL;
    layer->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
