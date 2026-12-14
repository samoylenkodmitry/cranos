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

int main(void) {
    VkResult unavailable = VK_ERROR_INCOMPATIBLE_DRIVER;
    check(1, unavailable, 0, 1, VK_SUCCESS);
    check(1, unavailable, 1, 2, VK_SUCCESS);
    check(1, unavailable, 2, 3, VK_SUCCESS);
    check(1, unavailable, 3, 3, unavailable);
    check(0, unavailable, 1, 1, unavailable);
    check(1, VK_ERROR_DEVICE_LOST, 1, 1, VK_ERROR_DEVICE_LOST);
    check(1, VK_ERROR_OUT_OF_HOST_MEMORY, 1, 1, VK_ERROR_OUT_OF_HOST_MEMORY);
    puts("PASS Venus startup recovery and permanent failure");
}
