#pragma once
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <vulkan/vulkan.h>

// The loader may list an integrated GPU or a software ICD first. Never
// select by ordinal or by a driver-supplied product name.
static inline VkPhysicalDevice find_render_device(VkInstance instance, dev_t node) {
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, NULL) != VK_SUCCESS || !count)
        return VK_NULL_HANDLE;
    VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
    if (!devices) return VK_NULL_HANDLE;
    VkPhysicalDevice selected = VK_NULL_HANDLE;
    if (vkEnumeratePhysicalDevices(instance, &count, devices) == VK_SUCCESS) {
        for (uint32_t i = 0; i < count; ++i) {
            VkPhysicalDeviceDrmPropertiesEXT drm = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
#ifdef CRANOS_TEST_VENUS
            VkPhysicalDeviceDriverProperties driver = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
            drm.pNext = &driver;
#endif
            VkPhysicalDeviceProperties2 props = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drm};
            vkGetPhysicalDeviceProperties2(devices[i], &props);
            if (!drm.hasRender) continue;
            int matches = drm.renderMajor == major(node) && drm.renderMinor == minor(node);
#ifdef CRANOS_TEST_VENUS
            // Only the single-device KVM fixture can report a virtual 0:0 node.
            if (driver.driverID != VK_DRIVER_ID_MESA_VENUS) continue;
            matches |= count == 1 && drm.renderMajor == 0 && drm.renderMinor == 0;
#endif
            if (matches) {
                selected = devices[i];
                break;
            }
        }
    }
    free(devices);
    return selected;
}

static inline VkPhysicalDevice default_render_device(VkInstance instance) {
    struct stat node;
    if (stat("/dev/dri/renderD128", &node) || !S_ISCHR(node.st_mode)) return VK_NULL_HANDLE;
    return find_render_device(instance, node.st_rdev);
}
