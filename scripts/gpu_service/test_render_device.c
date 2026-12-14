// Exercise Vulkan enumeration without relying on the GPUs in the CI runner.
#include <assert.h>
#include "render_device.h"

static int handles[4];
static uint32_t available = 4;
static int changed;

VkResult vkEnumeratePhysicalDevices(VkInstance instance, uint32_t *count, VkPhysicalDevice *devices) {
    (void)instance;
    if (!devices) {
        *count = available;
        return VK_SUCCESS;
    }
    uint32_t i = 0;
    for (; i < *count && i < available; ++i)
        devices[i] = (VkPhysicalDevice)&handles[i];
    *count = i;
    return i < available || changed ? VK_INCOMPLETE : VK_SUCCESS;
}

void vkGetPhysicalDeviceProperties2(VkPhysicalDevice device, VkPhysicalDeviceProperties2 *props) {
    VkPhysicalDeviceDrmPropertiesEXT *drm = props->pNext;
    assert(drm->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT);
    drm->hasRender = device != (VkPhysicalDevice)&handles[0];
    drm->renderMajor = device == (VkPhysicalDevice)&handles[1] ? 225 : 226;
    drm->renderMinor = device == (VkPhysicalDevice)&handles[2] ? 129 : 128;
}

int main(void) {
    dev_t node = makedev(226, 128);
    assert(find_render_device(NULL, node) == (VkPhysicalDevice)&handles[3]);
    assert(find_render_device(NULL, makedev(226, 129)) == (VkPhysicalDevice)&handles[2]);
    assert(!find_render_device(NULL, makedev(226, 130)));
    changed = 1;
    assert(!find_render_device(NULL, node));
    changed = 0;
    available = 3;
    assert(!find_render_device(NULL, node));
    available = 0;
    assert(!find_render_device(NULL, node));
    return 0;
}
