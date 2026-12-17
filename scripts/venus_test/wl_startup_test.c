#include <assert.h>
#include <stdint.h>
#include "../linux_app/wl_startup.h"

static unsigned calls, failures;
static VkResult error;
static const VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};

static VKAPI_ATTR VkResult VKAPI_CALL create(const VkInstanceCreateInfo *request,
                                              const VkAllocationCallbacks *alloc, VkInstance *out) {
    assert(request == &info && !alloc && *out == VK_NULL_HANDLE);
    ++calls;
    *out = (VkInstance)(uintptr_t)calls;
    return calls <= failures ? error : VK_SUCCESS;
}

static void check(int venus, VkResult failure, unsigned misses, unsigned tries, VkResult expected) {
    calls = 0;
    failures = misses;
    error = failure;
    VkInstance instance = VK_NULL_HANDLE;
    assert(open_instance(create, &info, venus, &instance) == expected);
    assert(calls == tries);
    assert((uintptr_t)instance == (expected == VK_SUCCESS ? tries : 0));
}

static VkExternalSemaphoreFeatureFlags semaphore_features;
static VkExternalMemoryFeatureFlags memory_features;
static VkResult image_result;

static VKAPI_ATTR void VKAPI_CALL semaphore(VkPhysicalDevice dev,
                                            const VkPhysicalDeviceExternalSemaphoreInfo *si,
                                            VkExternalSemaphoreProperties *out) {
    assert(dev == VK_NULL_HANDLE && si->handleType == VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT);
    out->externalSemaphoreFeatures = semaphore_features;
}

static VKAPI_ATTR VkResult VKAPI_CALL image(VkPhysicalDevice dev,
                                            const VkPhysicalDeviceImageFormatInfo2 *ii,
                                            VkImageFormatProperties2 *ip) {
    const VkPhysicalDeviceExternalImageFormatInfo *ext = ii->pNext;
    VkExternalImageFormatProperties *out = ip->pNext;
    assert(dev == VK_NULL_HANDLE && ext->handleType == VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT);
    assert(ii->format == VK_FORMAT_B8G8R8A8_UNORM && ii->type == VK_IMAGE_TYPE_2D);
    assert(ii->tiling == VK_IMAGE_TILING_OPTIMAL);
    assert(ii->usage == (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                         VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                         VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT));
    out->externalMemoryProperties.externalMemoryFeatures = memory_features;
    return image_result;
}

static void check_exchange(void) {
    semaphore_features = VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT;
    memory_features = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    assert(!supports_opaque_images(VK_NULL_HANDLE, semaphore, image));
    semaphore_features |= VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
    assert(supports_opaque_images(VK_NULL_HANDLE, semaphore, image));
    image_result = VK_ERROR_FORMAT_NOT_SUPPORTED;
    assert(!supports_opaque_images(VK_NULL_HANDLE, semaphore, image));
    image_result = VK_SUCCESS;
    memory_features = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
    assert(!supports_opaque_images(VK_NULL_HANDLE, semaphore, image));
}

int main(void) {
    check_exchange();
    VkResult unavailable = VK_ERROR_INCOMPATIBLE_DRIVER;
    check(1, unavailable, 0, 1, VK_SUCCESS);
    check(1, unavailable, 1, 2, VK_SUCCESS);
    check(1, unavailable, 2, 3, VK_SUCCESS);
    check(1, unavailable, 3, 3, unavailable);
    check(0, unavailable, 1, 1, unavailable);
    check(1, VK_ERROR_DEVICE_LOST, 1, 1, VK_ERROR_DEVICE_LOST);
    check(1, VK_ERROR_OUT_OF_HOST_MEMORY, 1, 1, VK_ERROR_OUT_OF_HOST_MEMORY);
    puts("PASS Venus image exchange capability and startup recovery");
}
