// Before the first Wayland client connects, a newly started Venus service
// can have a render node while the loader still reports no compatible ICD.
#pragma once
#include <stdio.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

static inline VkResult open_instance(PFN_vkCreateInstance create, const VkInstanceCreateInfo *info,
                                     int venus, VkInstance *out) {
    // Keep the normal fast path and the caller's loader selection. Never
    // publish a failed call's undefined output or retry a running device.
    static const unsigned backoff_ms[] = {50, 200};
    for (unsigned attempt = 0;; ++attempt) {
        VkInstance instance = VK_NULL_HANDLE;
        VkResult rc = create(info, NULL, &instance);
        if (rc == VK_SUCCESS) {
            *out = instance;
            return rc;
        }
        if (!venus || rc != VK_ERROR_INCOMPATIBLE_DRIVER ||
            attempt == sizeof(backoff_ms) / sizeof(backoff_ms[0]))
            return rc;
        fprintf(stderr, "wl_headless: Venus vkCreateInstance failed (%d), retry in %u ms\n",
                rc, backoff_ms[attempt]);
        if (usleep(backoff_ms[attempt] * 1000))
            return rc;
    }
}

// The patched ICD can expose binary semaphore exchange even when the host
// rejects optimal images. Check the same contract as share.c's optimal test.
static inline int supports_opaque_images(VkPhysicalDevice dev,
                                        PFN_vkGetPhysicalDeviceExternalSemaphoreProperties semaphore,
                                        PFN_vkGetPhysicalDeviceImageFormatProperties2 image) {
    VkPhysicalDeviceExternalSemaphoreInfo si = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT};
    VkExternalSemaphoreProperties sp = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    semaphore(dev, &si, &sp);
    const unsigned sem = VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT |
                         VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT;
    if ((sp.externalSemaphoreFeatures & sem) != sem)
        return 0;

    VkPhysicalDeviceExternalImageFormatInfo ext = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT};
    VkPhysicalDeviceImageFormatInfo2 ii = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .pNext = &ext,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .type = VK_IMAGE_TYPE_2D,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                 VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT};
    VkExternalImageFormatProperties out = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 ip = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &out};
    const unsigned mem = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT |
                         VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    return image(dev, &ii, &ip) == VK_SUCCESS &&
           (out.externalMemoryProperties.externalMemoryFeatures & mem) == mem;
}
