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
