#pragma once
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include "../gpu_service/display_frame.h"

// The optional display owner supplies a private, fresh socket at exec.
// Sockets never carry application allocations. Each slot has its own
// dedicated linear image and remains live until the following flip.
#define OUTPUT_SOCKET 198
#define OUTPUT_SLOTS (DISPLAY_TARGETS + 1)
struct output_image {
    VkImage image;
    VkDeviceMemory memory;
    struct display_frame frame;
    int fd, external;
    struct surface_state *owner;
    int width, height;
    uint32_t format, samples[5];
    uint64_t age;
};

struct venus_output {
    struct output_image images[OUTPUT_SLOTS], *shown, *recorded;
    uint32_t width, height;
    uint64_t submitted, age;
    int enabled, waiting, probe;
};

static void output_disable(struct venus_output *out) {
    if (out->enabled) {
        close(OUTPUT_SOCKET);
        out->enabled = 0;
    }
}

static void output_cleanup(struct venus_output *out, VkDevice device) {
    output_disable(out);
    for (int i = 0; i < OUTPUT_SLOTS; i++) {
        struct output_image *t = &out->images[i];
        if (t->image) vkDestroyImage(device, t->image, NULL);
        if (t->memory) vkFreeMemory(device, t->memory, NULL);
        if (t->fd >= 0 && t->frame.version) close(t->fd);
    }
}

static int output_create(struct output_image *t, VkDevice device, uint32_t width, uint32_t height) {
    PFN_vkGetMemoryFdKHR export_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(device, "vkGetMemoryFdKHR");
    if (!export_fd) return -1;
    const VkExternalMemoryHandleTypeFlagBits dma = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
    uint64_t linear = 0;
    VkImageDrmFormatModifierListCreateInfoEXT list = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        .drmFormatModifierCount = 1, .pDrmFormatModifiers = &linear};
    VkExternalMemoryImageCreateInfo ext = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .pNext = &list, .handleTypes = dma};
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &ext,
        .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM, .extent = {width, height, 1},
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    if (vkCreateImage(device, &ci, NULL, &t->image) != VK_SUCCESS) return -1;
    VkImageSubresource plane = {.aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT};
    VkSubresourceLayout layout;
    vkGetImageSubresourceLayout(device, t->image, &plane, &layout);
    if (layout.offset || layout.rowPitch > UINT32_MAX) return -1;
    t->fd = -1;
    t->frame = (struct display_frame){1, width, height, (uint32_t)layout.rowPitch};
    if (!valid_display_frame(t->frame)) return -1;
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(device, t->image, &req);
    if (!req.memoryTypeBits) return -1;
    VkExportMemoryAllocateInfo ex = {.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, .handleTypes = dma};
    VkMemoryDedicatedAllocateInfo dedicated = {.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .pNext = &ex, .image = t->image};
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &dedicated,
        .allocationSize = req.size, .memoryTypeIndex = __builtin_ctz(req.memoryTypeBits)};
    VkMemoryGetFdInfoKHR info = {.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR, .handleType = dma};
    if (vkAllocateMemory(device, &alloc, NULL, &t->memory) != VK_SUCCESS ||
        vkBindImageMemory(device, t->image, t->memory, 0) != VK_SUCCESS) return -1;
    info.memory = t->memory;
    return export_fd(device, &info, &t->fd) == VK_SUCCESS && t->fd >= 0 ? 0 : -1;
}

static int output_ready(struct venus_output *out) {
    if (!out->enabled || out->recorded) return 0;
    if (!out->waiting) return 1;
    uint64_t released;
    ssize_t n = recv(OUTPUT_SOCKET, &released, sizeof(released), MSG_DONTWAIT | MSG_TRUNC);
    if (n < 0 && (errno == EAGAIN || errno == EINTR)) return 0;
    if (n != sizeof(released) || released != out->submitted - 1) {
        fprintf(stderr, "wl_headless: invalid display release\n");
        output_disable(out);
        return 0;
    }
    out->waiting = 0;
    return 1;
}

static void output_forget(struct venus_output *out, struct surface_state *owner) {
    for (int i = 0; i < OUTPUT_SLOTS; i++)
        if (out->images[i].owner == owner) out->images[i].owner = NULL;
}

// Keep a sleeping window's last GPU image across focus changes. The pool
// grows by at most one slot for a group. No application buffer stays held.
static struct output_image *output_next(struct venus_output *out, int group) {
    struct output_image *best = NULL;
    for (int i = 0; i < (group ? OUTPUT_SLOTS : DISPLAY_TARGETS); i++) {
        struct output_image *t = &out->images[i];
        if (t == out->shown) continue;
        if (!t->owner) return t;
        if (!best || t->age < best->age) best = t;
    }
    return best;
}

// The disposable comparison can inspect five pixels of the actual target
// after scaling. Ordinary sessions never read it back.
#define OUTPUT_SAMPLE_BYTES (5 * sizeof(uint32_t))

// The source has already been acquired by the compositor. Record a second
// GPU destination in the same submission. Do not sample the staging buffer.
static void output_record(struct venus_output *out, VkDevice device, VkCommandBuffer cmd,
                          uint32_t family, VkImage source, int width, int height, int canvas_w, int canvas_h,
                          VkBuffer staging, VkDeviceSize offset, int group) {
    if (!out->enabled || (int)out->width * width < canvas_w || (int)out->height * height < canvas_h) return;
    if (!output_ready(out)) return;
    struct output_image *t = output_next(out, group);
    t->owner = NULL;
    if (!t->image && output_create(t, device, out->width, out->height)) goto failed;
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = t->external ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = t->external ? VK_QUEUE_FAMILY_EXTERNAL : VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = t->external ? family : VK_QUEUE_FAMILY_IGNORED,
        .image = t->image, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &barrier);
    int right = (int)out->width * width / canvas_w;
    int bottom = (int)out->height * height / canvas_h;
    if (width != canvas_w || height != canvas_h) {
        // Match present_canvas for a single unscaled window at the origin.
        VkClearColorValue bg = {.float32 = {16.f / 255, 20.f / 255, 28.f / 255, 1.f}};
        vkCmdClearColorImage(cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &bg,
                             1, &barrier.subresourceRange);
        VkMemoryBarrier writes = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &writes, 0, NULL, 0, NULL);
    }
    VkImageBlit blit = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        .srcOffsets[1] = {width, height, 1}, .dstOffsets[1] = {right, bottom, 1}};
    vkCmdBlitImage(cmd, source, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    if (out->probe) {
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, NULL, 0, NULL, 1, &barrier);
        VkBufferImageCopy areas[5];
        for (int i = 0; i < 5; i++) {
            int x = i == 4 ? out->width / 2 : out->width * (1 + 2 * (i & 1)) / 16;
            int y = i == 4 ? out->height / 2 : out->height * (1 + 2 * (i >> 1)) / 16;
            areas[i] = (VkBufferImageCopy){.bufferOffset = offset + i * sizeof(uint32_t),
                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                .imageOffset = {x, y, 0}, .imageExtent = {1, 1, 1}};
        }
        vkCmdCopyImageToBuffer(cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging, 5, areas);
    }
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | (out->probe ? VK_ACCESS_TRANSFER_READ_BIT : 0);
    barrier.dstAccessMask = 0;
    barrier.oldLayout = out->probe ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = family;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, NULL, 0, NULL, 1, &barrier);
    out->recorded = t;
    return;
failed:
    fprintf(stderr, "wl_headless: output allocation or release failed\n");
    output_disable(out);
}

static void output_present(struct venus_output *out, struct output_image *t) {
    if (t == out->shown || !output_ready(out)) return;
    const uint32_t *pixels = t->samples;
    struct dma_buf_export_sync_file sync = {.flags = DMA_BUF_SYNC_READ, .fd = -1};
    if (ioctl(t->fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &sync)) goto failed;
    struct display_request request = {t->frame, 1, 0, out->submitted + 1,
                                      out->submitted ? out->submitted - 1 : 0};
    union { struct cmsghdr hdr; char buf[CMSG_SPACE(2 * sizeof(int))]; } control = {0};
    struct iovec vec = {&request, sizeof(request)};
    struct msghdr msg = {.msg_iov = &vec, .msg_iovlen = 1, .msg_control = control.buf,
                         .msg_controllen = sizeof(control.buf)};
    struct cmsghdr *c = CMSG_FIRSTHDR(&msg);
    int fds[] = {t->fd, sync.fd};
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(fds));
    memcpy(CMSG_DATA(c), fds, sizeof(fds));
    ssize_t n = sendmsg(OUTPUT_SOCKET, &msg, MSG_DONTWAIT | MSG_NOSIGNAL);
    close(sync.fd);
    if (n != sizeof(request)) goto failed;
    out->shown = t;
    out->submitted++;
    out->waiting = 1;
    if (out->probe)
        fprintf(stderr, "OUTPUT_SAMPLE %llu %06x %06x %06x %06x %06x\n",
                (unsigned long long)out->submitted, pixels[0] & 0xffffff, pixels[1] & 0xffffff,
                pixels[2] & 0xffffff, pixels[3] & 0xffffff, pixels[4] & 0xffffff);
    return;
failed:
    fprintf(stderr, "wl_headless: output submission failed\n");
    output_disable(out);
}
