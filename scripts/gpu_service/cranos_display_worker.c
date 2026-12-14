// Private GPU service path for fenced, single-plane linear BGRX frames.
// The launcher gives each client a separate
// SOCK_SEQPACKET pair. No display ownership, mode change or CPU pixel mapping.
#define _GNU_SOURCE
#include <linux/sync_file.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/un.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include "render_device.h"
#include "display_frame.h"

#define DMA VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
#define SYNC VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT
#define EXTERNAL VK_QUEUE_FAMILY_EXTERNAL
#define PROC(name) ((PFN_vk##name)vkGetDeviceProcAddr(device, "vk" #name))

// Fail closed in this client process. In particular, never destroy an
// allocation under an unfinished GPU submission after a fence timeout.
#define REQUIRE(expr) do { if (!(expr)) { \
    fprintf(stderr, "display worker: %s failed at %d\n", #expr, __LINE__); _exit(1); \
} } while (0)
#define VK(call) do { VkResult result = (call); if (result != VK_SUCCESS) { \
    fprintf(stderr, "display worker: %s returned %d\n", #call, result); _exit(1); \
} } while (0)

static VkInstance instance;
static VkDevice device;
static VkPhysicalDevice gpu;
static VkQueue queue;
static uint32_t family;
static VkCommandPool pool;
static VkCommandBuffer cmd;
static VkExtent3D extent, limit;
static const VkImageSubresourceRange color = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

struct frame {
    VkImage image;
    VkDeviceMemory memory;
};

static void setup(void) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                             .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VK(vkCreateInstance(&ci, NULL, &instance));
    gpu = default_render_device(instance);
    REQUIRE(gpu);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(gpu, &props);
    fprintf(stderr, "display worker: renderD128 %s\n", props.deviceName);
    uint64_t linear = 0;
    VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        .drmFormatModifier = linear};
    VkPhysicalDeviceExternalImageFormatInfo external = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        .pNext = &modifier, .handleType = DMA};
    VkPhysicalDeviceImageFormatInfo2 query = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .pNext = &external, .format = VK_FORMAT_B8G8R8A8_UNORM, .type = VK_IMAGE_TYPE_2D,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VkExternalImageFormatProperties caps = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 formats = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &caps};
    VK(vkGetPhysicalDeviceImageFormatProperties2(gpu, &query, &formats));
    unsigned both = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    REQUIRE((caps.externalMemoryProperties.externalMemoryFeatures & both) == both);
    limit = formats.imageFormatProperties.maxExtent;
    VkQueueFamilyProperties families[32];
    uint32_t count = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(gpu, &count, families);
    for (family = 0; family < count; family++)
        if (families[family].queueFlags & VK_QUEUE_GRAPHICS_BIT) break;
    REQUIRE(family < count);
    float priority = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
    const char *extensions[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf",
        "VK_KHR_external_fence_fd", "VK_EXT_image_drm_format_modifier"};
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
        .enabledExtensionCount = sizeof(extensions) / sizeof(*extensions), .ppEnabledExtensionNames = extensions};
    VK(vkCreateDevice(gpu, &di, NULL, &device));
    vkGetDeviceQueue(device, family, 0, &queue);
    REQUIRE(PROC(GetMemoryFdKHR) && PROC(GetMemoryFdPropertiesKHR) &&
            PROC(ImportFenceFdKHR) && PROC(GetFenceFdKHR));
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = family};
    VK(vkCreateCommandPool(device, &pi, NULL, &pool));
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .commandBufferCount = 1};
    VK(vkAllocateCommandBuffers(device, &ai, &cmd));
}

static struct frame create_image(int fd, struct display_frame *frame) {
    uint64_t linear = 0;
    VkSubresourceLayout layout = {.rowPitch = frame->pitch};
    VkImageDrmFormatModifierExplicitCreateInfoEXT import = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        .drmFormatModifierPlaneCount = 1, .pPlaneLayouts = &layout};
    VkImageDrmFormatModifierListCreateInfoEXT export = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        .drmFormatModifierCount = 1, .pDrmFormatModifiers = &linear};
    VkExternalMemoryImageCreateInfo ext = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .pNext = fd >= 0 ? (void *)&import : (void *)&export, .handleTypes = DMA};
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &ext,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM, .extent = extent,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    struct frame f;
    VK(vkCreateImage(device, &ci, NULL, &f.image));
    VkImageSubresource plane = {.aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT};
    vkGetImageSubresourceLayout(device, f.image, &plane, &layout);
    REQUIRE(!layout.offset && layout.rowPitch <= UINT32_MAX);
    if (fd >= 0) REQUIRE(layout.rowPitch == frame->pitch);
    frame->pitch = (uint32_t)layout.rowPitch;
    REQUIRE(valid_display_frame(*frame));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, f.image, &req);
    if (fd >= 0) {
        VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
        VK(PROC(GetMemoryFdPropertiesKHR)(device, DMA, fd, &props));
        req.memoryTypeBits &= props.memoryTypeBits;
        REQUIRE(lseek(fd, 0, SEEK_END) >= (off_t)req.size && lseek(fd, 0, SEEK_SET) == 0);
    }
    VkImportMemoryFdInfoKHR in = {.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .handleType = DMA, .fd = fd};
    VkExportMemoryAllocateInfo out = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = DMA};
    VkMemoryDedicatedAllocateInfo dedicated = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .pNext = fd >= 0 ? (void *)&in : (void *)&out, .image = f.image};
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
    uint32_t i;
    for (i = 0; i < mp.memoryTypeCount; i++)
        if ((req.memoryTypeBits & (1u << i)) &&
            (fd >= 0 || (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))) break;
    REQUIRE(i < mp.memoryTypeCount);
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &dedicated, .allocationSize = req.size, .memoryTypeIndex = i};
    VK(vkAllocateMemory(device, &alloc, NULL, &f.memory));
    VK(vkBindImageMemory(device, f.image, f.memory, 0));
    return f;
}

static void release_image(struct frame f) {
    vkDestroyImage(device, f.image, NULL);
    vkFreeMemory(device, f.memory, NULL);
}

struct target {
    struct frame frame;
    uint32_t width, height, pitch;
    int fd;
};

static void discard(struct target *t) {
    if (!t->frame.image) return;
    close(t->fd);
    release_image(t->frame);
    *t = (struct target){0};
}

static void barrier(VkImage image, int write, int release, int fresh) {
    VkAccessFlags access = write ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT;
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .image = image, .subresourceRange = color,
        .oldLayout = fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = release || fresh ? family : EXTERNAL,
        .dstQueueFamilyIndex = release ? EXTERNAL : family,
        .srcAccessMask = release ? access : 0, .dstAccessMask = release ? 0 : access};
    vkCmdPipelineBarrier(cmd, release ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        release ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, NULL, 0, NULL, 1, &b);
}

static void transfer(int fds[2], struct display_frame *frame, struct target *target) {
    REQUIRE(frame->width <= limit.width && frame->height <= limit.height);
    extent = (VkExtent3D){frame->width, frame->height, 1};
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence acquire, done, exported;
    VK(vkCreateFence(device, &fi, NULL, &acquire));
    VK(vkCreateFence(device, &fi, NULL, &done));
    VkImportFenceFdInfoKHR input = {.sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
        .fence = acquire, .flags = VK_FENCE_IMPORT_TEMPORARY_BIT, .handleType = SYNC, .fd = fds[1]};
    VK(PROC(ImportFenceFdKHR)(device, &input));
    VK(vkWaitForFences(device, 1, &acquire, VK_TRUE, 1000000000ULL));
    vkDestroyFence(device, acquire, NULL);

    struct frame source = create_image(fds[0], frame);
    if (target->width != frame->width || target->height != frame->height)
        discard(target);
    int fresh = !target->frame.image;
    if (fresh) {
        target->frame = create_image(-1, frame);
        target->width = frame->width;
        target->height = frame->height;
        target->pitch = frame->pitch;
    }
    frame->pitch = target->pitch;
    VkExportFenceCreateInfo ef = {.sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO, .handleTypes = SYNC};
    fi.pNext = &ef;
    VK(vkCreateFence(device, &fi, NULL, &exported));
    VK(vkResetCommandPool(device, pool, 0));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    VK(vkBeginCommandBuffer(cmd, &begin));
    barrier(source.image, 0, 0, 0);
    barrier(target->frame.image, 1, 0, fresh);
    VkImageSubresourceLayers layer = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .layerCount = 1};
    VkImageCopy copy = {.srcSubresource = layer, .dstSubresource = layer, .extent = extent};
    vkCmdCopyImage(cmd, source.image, VK_IMAGE_LAYOUT_GENERAL, target->frame.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    barrier(source.image, 0, 1, 0);
    barrier(target->frame.image, 1, 1, 0);
    VK(vkEndCommandBuffer(cmd));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    VK(vkQueueSubmit(queue, 1, &submit, exported));
    // A SYNC_FD export resets its VkFence. Retain a separate completion
    // fence so that neither image can be destroyed during the copy.
    VK(vkQueueSubmit(queue, 0, NULL, done));
    VkFenceGetFdInfoKHR sync = {.sType = VK_STRUCTURE_TYPE_FENCE_GET_FD_INFO_KHR,
        .fence = exported, .handleType = SYNC};
    VK(PROC(GetFenceFdKHR)(device, &sync, &fds[1]));
    REQUIRE(fds[1] >= 0);
    VK(vkWaitForFences(device, 1, &done, VK_TRUE, 1000000000ULL));
    if (fresh) {
        VkMemoryGetFdInfoKHR output = {.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
            .memory = target->frame.memory, .handleType = DMA};
        VK(PROC(GetMemoryFdKHR)(device, &output, &target->fd));
    }
    // sendmsg duplicates this reference for the consumer. Keep our own
    // reference stable across submissions until a released target resizes.
    fds[0] = target->fd;
    release_image(source);
    vkDestroyFence(device, exported, NULL);
    vkDestroyFence(device, done, NULL);
}

int main(int argc, char **argv) {
    struct display_slots slots = {0};
    struct target targets[DISPLAY_TARGETS] = {0};
    if (argc != 1) {
        REQUIRE(argc == 3 && !strcmp(argv[1], "--client"));
        REQUIRE(*argv[2] && !argv[2][strspn(argv[2], "0123456789")]);
        unsigned long long value = strtoull(argv[2], NULL, 10);
        REQUIRE(value && value <= UINT32_MAX);
        slots.generation = (uint32_t)value;
    }
    // Legacy peers use one-off allocations and cannot opt into recycling
    // by changing the packet size mid-stream.
    size_t bytes = slots.generation ? sizeof(struct display_request) : sizeof(struct display_frame);
    // stdin is a private socket, never a device node or a public listener.
    int kind;
    socklen_t size = sizeof(kind);
    REQUIRE(!getsockopt(0, SOL_SOCKET, SO_TYPE, &kind, &size) && kind == SOCK_SEQPACKET);
    struct sockaddr_un peer;
    size = sizeof(peer);
    REQUIRE(!getpeername(0, (struct sockaddr *)&peer, &size) && peer.sun_family == AF_UNIX);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGALRM, SIG_DFL);
    for (int initialized = 0;; initialized = 1) {
        int fds[2];
        struct display_request request = {0};
        struct iovec iov = {&request, bytes};
        union { struct cmsghdr header; char buf[CMSG_SPACE(sizeof(fds))]; } control = {0};
        struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1,
            .msg_control = control.buf, .msg_controllen = sizeof(control.buf)};
        ssize_t n = recvmsg(0, &msg, MSG_CMSG_CLOEXEC);
        if (!n && !msg.msg_controllen) {
            if (initialized) {
                for (int i = 0; i < DISPLAY_TARGETS; i++) discard(&targets[i]);
                vkDestroyCommandPool(device, pool, NULL);
                vkDestroyDevice(device, NULL);
                vkDestroyInstance(instance, NULL);
            }
            return 0;
        }
        struct cmsghdr *hdr = CMSG_FIRSTHDR(&msg);
        REQUIRE(n == (ssize_t)bytes && valid_display_frame(request.frame) &&
                !(msg.msg_flags & (MSG_CTRUNC | MSG_TRUNC)));
        int slot = slots.generation ? reserve_target(&slots, &request) : 0;
        REQUIRE(slot >= 0);
        REQUIRE(hdr && hdr->cmsg_level == SOL_SOCKET && hdr->cmsg_type == SCM_RIGHTS &&
                hdr->cmsg_len == CMSG_LEN(sizeof(fds)) && !CMSG_NXTHDR(&msg, hdr));
        memcpy(fds, CMSG_DATA(hdr), sizeof(fds));
        alarm(5);
        struct sync_file_info sync = {0};
        REQUIRE(!ioctl(fds[1], SYNC_IOC_FILE_INFO, &sync) && sync.status >= 0);
        if (!initialized) setup();
        transfer(fds, &request.frame, &targets[slot]);
        memcpy(CMSG_DATA(hdr), fds, sizeof(fds));
        REQUIRE(sendmsg(0, &msg, MSG_NOSIGNAL) == (ssize_t)bytes);
        if (!slots.generation) discard(&targets[slot]);
        close(fds[1]);
        alarm(0);
    }
}
