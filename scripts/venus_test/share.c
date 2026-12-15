// Two independent Vulkan devices in separate processes. Pass only exported Linux FDs.
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include "../gpu_service/render_device.h"
#include "../gpu_service/display_frame.h"

#define CHECK(x)                                                                                        \
    do {                                                                                                \
        if (!(x)) {                                                                                     \
            fprintf(stderr, "failed: %s\n", #x);                                                        \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)
#define VK(x)                                                                                           \
    do {                                                                                                \
        VkResult r = (x);                                                                               \
        if (r) {                                                                                        \
            fprintf(stderr, "%s: VkResult=%d\n", #x, r);                                                \
            exit(1);                                                                                    \
        }                                                                                               \
    } while (0)
#define PROC(name) ((PFN_vk##name)vkGetDeviceProcAddr(dev, "vk" #name))
#define SYNC VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT
#define EXT VK_QUEUE_FAMILY_EXTERNAL

static VkInstance instance;
static VkDevice dev;
static VkPhysicalDevice phys;
static VkQueue queue;
static uint32_t family;
static VkExternalMemoryHandleTypeFlagBits handle;
static const VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
static int optimal;
static int display_fd = -1;
static int host_test;
static int scanout, cancel;
static unsigned client;
static uint64_t released;
#define RING_FRAMES 6
static unsigned width = 64, height = 64, sequence;

static uint32_t pattern(unsigned i) {
    return 0xff000000u | ((i * 0x4321u + sequence * 0x123457u + client * 0x98765u) & 0xffffffu);
}
static VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

static void select_device(void) {
    VkApplicationInfo info = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                              .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                               .pApplicationInfo = &info};
    VK(vkCreateInstance(&ci, NULL, &instance));
    uint32_t count = 1;
    if (host_test) {
        phys = default_render_device(instance);
        CHECK(phys);
    } else {
        VK(vkEnumeratePhysicalDevices(instance, &count, &phys));
        CHECK(count == 1);
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(phys, &props);
    printf("pid=%d device=%s\n", getpid(), props.deviceName);
    CHECK(host_test || strstr(props.deviceName, "Venus"));
    VkQueueFamilyProperties families[32];
    count = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &count, families);
    for (family = 0; family < count; ++family)
        if (families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT)
            break;
    CHECK(family < count);
}

static void setup(void) {
    select_device();
    VkPhysicalDeviceExternalFenceInfo fi = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_FENCE_INFO, .handleType = SYNC};
    VkExternalFenceProperties fp = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_FENCE_PROPERTIES};
    vkGetPhysicalDeviceExternalFenceProperties(phys, &fi, &fp);
    VkPhysicalDeviceExternalSemaphoreInfo si = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT};
    VkExternalSemaphoreProperties sp = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    vkGetPhysicalDeviceExternalSemaphoreProperties(phys, &si, &sp);
    printf("SYNC_FD fence=%#x semaphore=%#x\n", fp.externalFenceFeatures, sp.externalSemaphoreFeatures);
    // Linux Vulkan clients can require opaque semaphore FDs independently
    // of the opaque memory FD and the sync file used in this image exchange.
    si.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    vkGetPhysicalDeviceExternalSemaphoreProperties(phys, &si, &sp);
    printf("OPAQUE_FD semaphore=%#x import=%d export=%d\n", sp.externalSemaphoreFeatures,
           !!(sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT),
           !!(sp.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT));
    VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        .drmFormatModifier = 0};
    VkPhysicalDeviceExternalImageFormatInfo ext = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        .pNext = optimal ? NULL : &modifier,
        .handleType = handle};
    VkPhysicalDeviceImageFormatInfo2 ii = {.sType =
                                               VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
                                           .pNext = &ext,
                                           .format = format,
                                           .type = VK_IMAGE_TYPE_2D,
                                           .tiling = optimal ? VK_IMAGE_TILING_OPTIMAL : VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                                           .usage = usage};
    VkExternalImageFormatProperties out = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 ip = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &out};
    VK(vkGetPhysicalDeviceImageFormatProperties2(phys, &ii, &ip));
    VkExternalMemoryFeatureFlags features = out.externalMemoryProperties.externalMemoryFeatures;
    printf("image handle=%#x features=%#x\n", handle, features);
    const unsigned both =
        VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
    CHECK((features & both) == both);
    const unsigned sync =
        VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT;
    CHECK((fp.externalFenceFeatures & sync) == sync);
    const char *extensions[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf",
                                "VK_KHR_external_fence_fd", "VK_EXT_image_drm_format_modifier",
                                "VK_KHR_external_semaphore_fd"};
    float priority = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                  .queueFamilyIndex = family,
                                  .queueCount = 1,
                                  .pQueuePriorities = &priority};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                             .queueCreateInfoCount = 1,
                             .pQueueCreateInfos = &qi,
                             .enabledExtensionCount = sizeof(extensions) / sizeof(*extensions),
                             .ppEnabledExtensionNames = extensions};
    VK(vkCreateDevice(phys, &di, NULL, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);
    CHECK(PROC(GetMemoryFdKHR) && PROC(GetFenceFdKHR) && PROC(ImportFenceFdKHR));
}

static VkDeviceMemory allocate(VkMemoryRequirements req, VkMemoryPropertyFlags flags, void *next) {
    VkPhysicalDeviceMemoryProperties props;
    vkGetPhysicalDeviceMemoryProperties(phys, &props);
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if (!(req.memoryTypeBits & (1u << i)) || (props.memoryTypes[i].propertyFlags & flags) != flags)
            continue;
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                   .pNext = next,
                                   .allocationSize = req.size,
                                   .memoryTypeIndex = i};
        VkDeviceMemory mem;
        VK(vkAllocateMemory(dev, &ai, NULL, &mem));
        return mem;
    }
    fprintf(stderr, "no matching Vulkan memory type\n");
    exit(1);
}

static void transfer(int socket, int *fds, int producer, struct display_frame *frame) {
    union {
        struct cmsghdr header;
        char bytes[CMSG_SPACE(2 * sizeof(int))];
    } control = {0};
    // A SYNC_FD of -1 means already signalled. Require an actual FD for this test.
    char count = 2;
    struct iovec io = {.iov_base = &count, .iov_len = 1};
    struct display_request request = {0};
    if (frame) {
        request = (struct display_request){*frame, client, 0, sequence, released};
        io = (struct iovec){&request, client ? sizeof(request) : sizeof(*frame)};
    }
    struct msghdr msg = {.msg_iov = &io,
                         .msg_iovlen = 1,
                         .msg_control = control.bytes,
                         .msg_controllen = sizeof(control.bytes)};
    struct cmsghdr *hdr = CMSG_FIRSTHDR(&msg);
    if (producer) {
        CHECK(fds[0] >= 0 && fds[1] >= 0);
        hdr->cmsg_level = SOL_SOCKET;
        hdr->cmsg_type = SCM_RIGHTS;
        hdr->cmsg_len = CMSG_LEN(count * sizeof(int));
        memcpy(CMSG_DATA(hdr), fds, count * sizeof(int));
        CHECK(sendmsg(socket, &msg, 0) == (ssize_t)io.iov_len);
        for (int i = 0; i < count; ++i)
            close(fds[i]);
    } else {
        CHECK(recvmsg(socket, &msg, MSG_CMSG_CLOEXEC) == (ssize_t)io.iov_len);
        CHECK(!(msg.msg_flags & (MSG_CTRUNC | MSG_TRUNC)));
        if (frame) {
            *frame = request.frame;
            CHECK(valid_display_frame(*frame) && frame->width == width && frame->height == height);
            if (client) {
                CHECK(request.generation == client && !request.reserved && request.serial == sequence);
                CHECK(request.released == (sequence > 2 ? sequence - 2 : 0));
            }
        }
        CHECK(count == 2 && CMSG_FIRSTHDR(&msg));
        CHECK(hdr->cmsg_level == SOL_SOCKET && hdr->cmsg_type == SCM_RIGHTS &&
              hdr->cmsg_len == CMSG_LEN(count * sizeof(int)));
        memcpy(fds, CMSG_DATA(hdr), count * sizeof(int));
    }
}

#ifdef CRANOS_TEST_FLIPS
#include "scanout_test.h"
#endif

static void receive_release(int socket, uint64_t expected) {
    CHECK(recv(socket, &released, sizeof(released), MSG_TRUNC) == sizeof(released));
    CHECK(released == expected);
}

static int same_allocation(struct stat a, struct stat b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

static void run(int socket, int producer) {
    if (sequence && !scanout) {
        width = sequence >= (client ? 4u : 3u) ? 485 : 1024;
        height = sequence >= (client ? 4u : 3u) ? 319 : 640;
    }
    struct display_frame frame = {1, width, height, width * 4};
    setup();
    int fds[] = {-1, -1};
    VkExportFenceCreateInfo ef = {.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
                                  .handleTypes = SYNC};
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                            .pNext = producer ? &ef : NULL};
    VkFence fence;
    VK(vkCreateFence(dev, &fi, NULL, &fence));
    if (!producer) {
        transfer(socket, fds, 0, sequence ? &frame : NULL);
        if (client && sequence < RING_FRAMES) {
            // Deliberately hold this image until the next one is ready.
            // A writer that recycles early will corrupt our pattern.
            struct pollfd p = {.fd = socket, .events = POLLIN};
            CHECK(poll(&p, 1, 10000) == 1 && (p.revents & POLLIN));
        }
        printf("received memory fd=%d sync fd=%d\n", fds[0], fds[1]);
        VkImportFenceFdInfoKHR in = {.sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
                                     .fence = fence,
                                     .flags = VK_FENCE_IMPORT_TEMPORARY_BIT,
                                     .handleType = SYNC,
                                     .fd = fds[1]};
        VK(PROC(ImportFenceFdKHR)(dev, &in));
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL));
    }
    uint64_t linear = 0;
    VkImageDrmFormatModifierListCreateInfoEXT list = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        .drmFormatModifierCount = 1,
        .pDrmFormatModifiers = &linear};
    VkSubresourceLayout layout = {.rowPitch = frame.pitch};
    VkImageDrmFormatModifierExplicitCreateInfoEXT explicit = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        .drmFormatModifierPlaneCount = 1,
        .pPlaneLayouts = &layout};
    VkExternalMemoryImageCreateInfo e = {.pNext = optimal ? NULL : producer ? (void *)&list : (void *)&explicit,
                                         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
                                         .handleTypes = handle};
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                            .pNext = &e,
                            .imageType = VK_IMAGE_TYPE_2D,
                            .format = format,
                            .tiling = optimal ? VK_IMAGE_TILING_OPTIMAL : VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
                            .extent = {width, height, 1},
                            .mipLevels = 1,
                            .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT,
                            .usage = usage};
    VkImage image;
    VK(vkCreateImage(dev, &ci, NULL, &image));
    if (producer && !optimal) {
        VkImageSubresource sub = {.aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT};
        vkGetImageSubresourceLayout(dev, image, &sub, &layout);
        printf("linear pitch=%lu offset=%lu\n", layout.rowPitch, layout.offset);
        CHECK(!layout.offset && layout.rowPitch <= UINT32_MAX);
        frame.pitch = (uint32_t)layout.rowPitch;
        CHECK(valid_display_frame(frame) && (sequence || frame.pitch == width * 4));
    }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, image, &req);
    VkExportMemoryAllocateInfo ex = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
                                     .handleTypes = handle};
    VkImportMemoryFdInfoKHR im = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, .handleType = handle, .fd = fds[0]};
    VkMemoryDedicatedAllocateInfo dedicated = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
                                               .pNext = producer ? (void *)&ex : (void *)&im,
                                               .image = image};
    if (!producer && handle == VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT) {
        VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        CHECK(PROC(GetMemoryFdPropertiesKHR));
        VK(PROC(GetMemoryFdPropertiesKHR)(dev, handle, fds[0], &props));
        req.memoryTypeBits &= props.memoryTypeBits;
    }
    VkDeviceMemory mem = allocate(req, 0, &dedicated);
    VK(vkBindImageMemory(dev, image, mem, 0));
    VkCommandPoolCreateInfo pool_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                         .queueFamilyIndex = family};
    VkCommandPool pool;
    VK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                      .commandPool = pool,
                                      .commandBufferCount = 1};
    VkCommandBuffer cmd;
    VK(vkAllocateCommandBuffers(dev, &ai, &cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK(vkBeginCommandBuffer(cmd, &begin));
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .image = image,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = producer ? family : EXT,
        .dstQueueFamilyIndex = family,
        .oldLayout = producer ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
        .dstAccessMask = producer ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         NULL, 0, NULL, 1, &barrier);
    VkDeviceMemory staging = VK_NULL_HANDLE;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (!producer || sequence) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                 .size = width * height * 4,
                                 .usage = producer ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VK(vkCreateBuffer(dev, &bi, NULL, &buffer));
        vkGetBufferMemoryRequirements(dev, buffer, &req);
        staging = allocate(
            req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, NULL);
        VK(vkBindBufferMemory(dev, buffer, staging, 0));
    }
    if (producer && sequence) {
        uint32_t *pixels;
        VK(vkMapMemory(dev, staging, 0, VK_WHOLE_SIZE, 0, (void **)&pixels));
        for (unsigned i = 0; i < width * height; i++)
            pixels[i] = pattern(i);
        vkUnmapMemory(dev, staging);
        VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                    .imageExtent = {width, height, 1}};
        vkCmdCopyBufferToImage(cmd, buffer, image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    } else if (producer) {
        const VkClearColorValue color = {.float32 = {1, 0, 1, 1}};
        vkCmdClearColorImage(cmd, image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &barrier.subresourceRange);
    }
    if (producer) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = 0;
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.dstQueueFamilyIndex = EXT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, NULL, 0, NULL, 1, &barrier);
    } else {
        VkBufferImageCopy region = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                    .imageExtent = {width, height, 1}};
        vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, buffer, 1, &region);
        VkMemoryBarrier host = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                             &host, 0, NULL, 0, NULL);
    }
    if (!producer && client) {
        barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.dstAccessMask = 0;
        barrier.srcQueueFamilyIndex = family;
        barrier.dstQueueFamilyIndex = EXT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, NULL, 0, NULL, 1, &barrier);
    }
    VK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    VK(vkQueueSubmit(queue, 1, &submit, producer ? fence : VK_NULL_HANDLE));
    if (producer) {
        VkFenceGetFdInfoKHR get = {
            .sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR, .fence = fence, .handleType = SYNC};
        VK(PROC(GetFenceFdKHR)(dev, &get, &fds[1]));
        VkMemoryGetFdInfoKHR m = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .memory = mem, .handleType = handle};
        VK(PROC(GetMemoryFdKHR)(dev, &m, &fds[0]));
        if (display_fd >= 0) {
            struct stat src, dst;
            CHECK(!fstat(fds[0], &src));
            if (client && sequence > 2) receive_release(socket, sequence - 2);
            transfer(display_fd, fds, 1, &frame);
            transfer(display_fd, fds, 0, &frame);
            CHECK(!fstat(fds[0], &dst));
            // A relayed source fd is not a service-owned copy.
            CHECK(!same_allocation(src, dst));
            if (client) {
                static struct stat previous[2];
                unsigned index = (sequence - 1) % 2;
                if (sequence > 1) CHECK(!same_allocation(previous[1 - index], dst));
                if (sequence == 3 || sequence == 6) CHECK(same_allocation(previous[index], dst));
                previous[index] = dst;
            }
        }
        transfer(socket, fds, 1, sequence ? &frame : NULL);
    }
    VK(vkQueueWaitIdle(queue));
    if (!producer) {
        uint32_t *pixels;
        VK(vkMapMemory(dev, staging, 0, VK_WHOLE_SIZE, 0, (void **)&pixels));
        for (unsigned i = 0; i < width * height; ++i)
            CHECK(pixels[i] == (sequence ? pattern(i) : 0xffff00ff));
        vkUnmapMemory(dev, staging);
    }
    if (buffer) {
        vkDestroyBuffer(dev, buffer, NULL);
        vkFreeMemory(dev, staging, NULL);
    }
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyFence(dev, fence, NULL);
    vkDestroyImage(dev, image, NULL);
    vkFreeMemory(dev, mem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    if (client && !producer) {
        uint64_t id = sequence;
        CHECK(send(socket, &id, sizeof(id), MSG_NOSIGNAL) == sizeof(id));
    }
}

// Export before either signal. Import two references into a single peer
// semaphore and consume the temporary one first. Further cycles must use
// the permanent object. A copied or reset-on-export fence cannot pass.
static void semaphore_test(int socket, int producer) {
    setup();
    const VkExternalSemaphoreHandleTypeFlagBits opaque = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkPhysicalDeviceExternalSemaphoreInfo query = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO, .handleType = opaque};
    VkExternalSemaphoreProperties caps = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    vkGetPhysicalDeviceExternalSemaphoreProperties(phys, &query, &caps);
    const unsigned both = VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT |
                          VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT;
    CHECK((caps.externalSemaphoreFeatures & both) == both);
    VkSemaphoreTypeCreateInfo timeline = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                           .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    query.pNext = &timeline;
    vkGetPhysicalDeviceExternalSemaphoreProperties(phys, &query, &caps);
    CHECK(!caps.externalSemaphoreFeatures);
    VkExportSemaphoreCreateInfo export = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, .handleTypes = opaque};
    VkSemaphoreCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
                                .pNext = producer ? &export : NULL};
    VkSemaphore sem[2];
    int fds[2];
    VK(vkCreateSemaphore(dev, &ci, NULL, &sem[0]));
    if (producer) {
        VK(vkCreateSemaphore(dev, &ci, NULL, &sem[1]));
        for (int i = 0; i < 2; ++i) {
            VkSemaphoreGetFdInfoKHR get = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
                                           .semaphore = sem[i], .handleType = opaque};
            VK(PROC(GetSemaphoreFdKHR)(dev, &get, &fds[i]));
        }
        transfer(socket, fds, 1, NULL);
    } else {
        transfer(socket, fds, 0, NULL);
        VkImportSemaphoreFdInfoKHR in = {.sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
                                         .semaphore = sem[0], .handleType = opaque};
        for (int i = 0; i < 2; ++i) {
            in.fd = fds[i];
            in.flags = i ? VK_SEMAPHORE_IMPORT_TEMPORARY_BIT : 0;
            VK(PROC(ImportSemaphoreFdKHR)(dev, &in));
        }
        // A failed import leaves both the caller's fd and old payload intact.
        in.fd = dup(socket);
        CHECK(in.fd >= 0 && PROC(ImportSemaphoreFdKHR)(dev, &in) == VK_ERROR_INVALID_EXTERNAL_HANDLE);
        CHECK(close(in.fd) == 0);
    }

    for (int i = 0; i < 6; ++i) {
        VkSemaphore *target = &sem[producer && i == 0];
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo signal = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .signalSemaphoreCount = 1,
                               .pSignalSemaphores = target};
        VkSubmitInfo wait = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = 1,
                             .pWaitSemaphores = target, .pWaitDstStageMask = &stage};
        char token;
        if (producer) {
            VK(vkQueueSubmit(queue, 1, &signal, VK_NULL_HANDLE));
            CHECK(write(socket, "S", 1) == 1 && read(socket, &token, 1) == 1 && token == 'W');
        } else {
            CHECK(read(socket, &token, 1) == 1 && token == 'S');
            VK(vkQueueSubmit(queue, 1, &wait, VK_NULL_HANDLE));
            VK(vkQueueWaitIdle(queue));
            CHECK(write(socket, "W", 1) == 1);
        }
    }
    VK(vkQueueWaitIdle(queue));
    vkDestroySemaphore(dev, sem[0], NULL);
    if (producer)
        vkDestroySemaphore(dev, sem[1], NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
}

static uint64_t now_ns(void) {
    struct timespec ts;
    CHECK(!clock_gettime(CLOCK_MONOTONIC, &ts));
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}

static int compare_ns(const void *x, const void *y) {
    uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

enum { WARM = 20, N = 200 };

struct timeline_waiter {
    pthread_barrier_t barrier;
    VkSemaphore semaphore;
    uint64_t entered, finished;
    unsigned timeouts;
};

static void *wait_ahead(void *arg) {
    struct timeline_waiter *w = arg;
    uint64_t target = WARM + N + 1;
    VkSemaphoreWaitInfo info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1, .pSemaphores = &w->semaphore, .pValues = &target};
    for (int i = 0; i < N; ++i, ++target) {
        pthread_barrier_wait(&w->barrier);
        w->entered = now_ns();
        VkResult result = vkWaitSemaphores(dev, &info, 10000000);
        if (result == VK_TIMEOUT) {
            ++w->timeouts;
            VK(vkWaitSemaphores(dev, &info, 2000000000ULL));
        } else {
            CHECK(result == VK_SUCCESS);
        }
        w->finished = now_ns();
        pthread_barrier_wait(&w->barrier);
    }
    return NULL;
}

// A local timeline needs no exported semaphore FD. Keep one signal in
// flight and wait for exactly that value, without any rendering workload.
static void timeline_test(void) {
    select_device();
    float priority = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    VkPhysicalDeviceTimelineSemaphoreFeatures features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        .timelineSemaphore = VK_TRUE};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi};
    VK(vkCreateDevice(phys, &di, NULL, &dev));
    vkGetDeviceQueue(dev, family, 0, &queue);
    VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
    VkSemaphore sem;
    VK(vkCreateSemaphore(dev, &ci, NULL, &sem));
    uint64_t value = 1;
    VkTimelineSemaphoreSubmitInfo signal = {.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &value};
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &signal,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &sem};
    VkSemaphoreWaitInfo wait = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1, .pSemaphores = &sem, .pValues = &value};
    CHECK(vkWaitSemaphores(dev, &wait, 0) == VK_TIMEOUT);
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    VK(vkCreateFence(dev, &fi, NULL, &fence));
    CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 0) == VK_TIMEOUT);
    VkSubmitInfo empty = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
    uint64_t submit_ns[N], wait_ns[N], total_ns[N], fence_ns[N], fence_wait_ns[N];
    for (int i = -WARM; i < N; ++i, ++value) {
        VK(vkResetFences(dev, 1, &fence));
        uint64_t f_begin = now_ns();
        VK(vkQueueSubmit(queue, 1, &empty, fence));
        uint64_t f_sent = now_ns();
        VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 2000000000ULL));
        uint64_t f_end = now_ns();
        uint64_t begin = now_ns();
        VK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        uint64_t sent = now_ns();
        VK(vkWaitSemaphores(dev, &wait, 2000000000ULL));
        uint64_t end = now_ns();
        if (i < 0) continue;
        fence_ns[i] = f_end - f_begin;
        fence_wait_ns[i] = f_end - f_sent;
        submit_ns[i] = sent - begin;
        wait_ns[i] = end - sent;
        total_ns[i] = end - begin;
    }
    uint64_t counter;
    VK(vkGetSemaphoreCounterValue(dev, sem, &counter));
    CHECK(counter == N + WARM && vkWaitSemaphores(dev, &wait, 0) == VK_TIMEOUT);
    // A separate waiter can already be asleep when another thread submits.
    // Exclude the deliberate head start from submit-to-wakeup measurements.
    struct timeline_waiter waiter = {.semaphore = sem};
    pthread_t thread;
    CHECK(!pthread_barrier_init(&waiter.barrier, NULL, 2));
    CHECK(!pthread_create(&thread, NULL, wait_ahead, &waiter));
    uint64_t wake_ns[N];
    unsigned early = 0;
    for (int i = 0; i < N; ++i, ++value) {
        pthread_barrier_wait(&waiter.barrier);
        usleep(500);
        uint64_t begin = now_ns();
        VK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
        pthread_barrier_wait(&waiter.barrier);
        CHECK(waiter.finished >= begin);
        if (waiter.entered < begin) ++early;
        wake_ns[i] = waiter.finished - begin;
    }
    CHECK(!pthread_join(thread, NULL));
    CHECK(!pthread_barrier_destroy(&waiter.barrier));
    VK(vkGetSemaphoreCounterValue(dev, sem, &counter));
    CHECK(counter == N * 2 + WARM);
    VK(vkQueueWaitIdle(queue));
    vkDestroyFence(dev, fence, NULL);
    vkDestroySemaphore(dev, sem, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    qsort(submit_ns, N, sizeof(uint64_t), compare_ns);
    qsort(wait_ns, N, sizeof(uint64_t), compare_ns);
    qsort(total_ns, N, sizeof(uint64_t), compare_ns);
    qsort(fence_ns, N, sizeof(uint64_t), compare_ns);
    qsort(fence_wait_ns, N, sizeof(uint64_t), compare_ns);
    qsort(wake_ns, N, sizeof(uint64_t), compare_ns);
    printf("PASS_WAIT_AHEAD n=%d early=%u timeouts=%u total_ns=%llu p95_ns=%llu\n",
           N, early, waiter.timeouts, (unsigned long long)wake_ns[N/2-1],
           (unsigned long long)wake_ns[N*95/100-1]);
    printf("PASS_FENCE n=%d wait_ns=%llu total_ns=%llu p95_ns=%llu\n", N,
           (unsigned long long)fence_wait_ns[N/2-1], (unsigned long long)fence_ns[N/2-1],
           (unsigned long long)fence_ns[N*95/100-1]);
    printf("PASS_TIMELINE n=%d submit_ns=%llu wait_ns=%llu total_ns=%llu p95_ns=%llu\n",
           N, (unsigned long long)submit_ns[N/2-1], (unsigned long long)wait_ns[N/2-1],
           (unsigned long long)total_ns[N/2-1], (unsigned long long)total_ns[N*95/100-1]);
}

int main(int argc, char **argv) {
    if (argc == 2 && (!strcmp(argv[1], "timeline") || !strcmp(argv[1], "host-timeline"))) {
        host_test = !strcmp(argv[1], "host-timeline");
        timeline_test();
        return 0;
    }
    int display = (argc == 3 || argc == 4) &&
                  (!strcmp(argv[1], "display") || !strcmp(argv[1], "host-display"));
#ifdef CRANOS_TEST_FLIPS
    if (argc == 2 && !strcmp(argv[1], "display-owner")) {
        setbuf(stdout, NULL);
        width = 1280;
        height = 800;
        client = 31;
        scanout_test(198, 0);
        client = 32;
        scanout_test(198, 1);
        return 0;
    }
    cancel = argc == 4 && !strcmp(argv[1], "cancel");
    scanout = cancel || (argc == 4 && !strcmp(argv[1], "flip"));
    if (scanout) {
        display = 1;
        width = 1280;
        height = 800;
    }
#endif
    CHECK(argc == 2 || display);
    if (argc == 4) {
        client = strtoul(argv[3], NULL, 10);
        CHECK(client);
        alarm(45);
    }
    unsigned frames = cancel ? 2 : client ? RING_FRAMES : 3;
    host_test = display && !strcmp(argv[1], "host-display");
    int semaphore = !strcmp(argv[1], "semaphore");
    if (display || semaphore || !strcmp(argv[1], "dma-buf"))
        handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    else {
        optimal = !strcmp(argv[1], "optimal");
        CHECK(optimal || !strcmp(argv[1], "opaque-fd"));
        if (optimal)
            usage |= VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                     VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT;
        handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    }
    setbuf(stdout, NULL);
    int sockets[2] = {198, -1};
    pid_t child = -1;
    if (!scanout) {
        CHECK(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets) == 0);
        child = fork();
        CHECK(child >= 0);
        if (!child) {
            close(sockets[0]);
            if (display) {
                for (sequence = 1; sequence <= frames; sequence++)
                    run(sockets[1], 0);
            } else {
                (semaphore ? semaphore_test : run)(sockets[1], 0);
            }
            return 0;
        }
        close(sockets[1]);
    }
    if (display) {
        int pair[2];
        CHECK(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair) == 0);
        pid_t worker = fork();
        CHECK(worker >= 0);
        if (!worker) {
            close(sockets[0]);
            close(pair[0]);
            CHECK(dup2(pair[1], STDIN_FILENO) >= 0);
            close(pair[1]);
            if (client)
                execl(argv[2], argv[2], "--client", argv[3], (char *)NULL);
            else
                execl(argv[2], argv[2], (char *)NULL);
            _exit(127);
        }
        close(pair[1]);
        display_fd = pair[0];
        for (sequence = 1; sequence <= frames; sequence++)
            run(sockets[0], 1);
        if (cancel) {
            CHECK(!shutdown(sockets[0], SHUT_WR));
            receive_release(sockets[0], frames - 1);
        } else if (client) {
            receive_release(sockets[0], frames - 1);
            receive_release(sockets[0], frames);
        }
        close(display_fd);
        int result;
        CHECK(waitpid(worker, &result, 0) == worker && !result);
    } else {
        (semaphore ? semaphore_test : run)(sockets[0], 1);
    }
    if (scanout) return 0;
    int status;
    CHECK(waitpid(child, &status, 0) == child);
    CHECK(status == 0);
    if (client)
        printf("PASS_DISPLAY_RING client=%u frames=6 pixels=2430225 reused=2\n", client);
    else if (display)
        puts("PASS_DISPLAY_TRANSFER frames=3 pixels=1465435");
    else if (semaphore)
        puts("PASS_OPAQUE_SEMAPHORE cycles=6");
    else
        printf("PASS_SHARED_IMAGE_SYNC_FD %s\n", argv[1]);
    return 0;
}
