/*
 * CranOS Milestone 7 guest-side E2E verification probe.
 *
 * Runs inside an opt-in `render=venus+nvenc` isolated Linux app guest:
 * 1. Opens `/dev/hvc0` (or `CRANOS_NVENC_DEVICE`, CranOS `0xD000_5000` NVENC side channel) in verified raw TTY mode.
 * 2. Renders stereo 2048x1024 BGRA8 frames (including a high-entropy noise frame to force
 *    multi-chunk `> 256 KiB` `OP_NVENC_READ_CHUNK` reassembly) into a `DEVICE_LOCAL` Vulkan
 *    `OPAQUE_FD` surface on Mesa Venus (`NVIDIA GeForce RTX 2070`).
 * 3. Resolves the guest `virtio-gpu` `res_handle` via `DRM_IOCTL_VIRTGPU_RESOURCE_INFO`.
 * 4. Exercises `"CNVG"` v1 `OP_HELLO`, `OP_INIT`, `OP_BIND_RESOURCE`, `OP_ENCODE_SLOT`,
 *    stale-generation rejection, post-`vkFreeMemory` `STALE_SLOT` invalidation + recovery,
 *    `OP_UNBIND_SLOT`, and `OP_SHUTDOWN`, verifying Annex-B HEVC NAL structure.
 */

#define _GNU_SOURCE
#include <drm/drm.h>
#include <drm/virtgpu_drm.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define CNVG_MAGIC   0x434E5647u
#define CNVG_VERSION 1u

#define OP_HELLO         1u
#define OP_INIT          2u
#define OP_BIND_RESOURCE 3u
#define OP_ENCODE_SLOT   4u
#define OP_UNBIND_SLOT   5u
#define OP_SHUTDOWN      6u

#define STATUS_OK         0u
#define STATUS_STALE_SLOT 4u

#define MAX_BITSTREAM (4u * 1024u * 1024u)
#define STEREO_W      2048u
#define STEREO_H      1024u

struct __attribute__((packed)) cnvg_hdr {
    uint32_t magic;
    uint16_t version;
    uint16_t opcode;
    uint32_t status_or_flags;
    uint32_t payload_len;
    uint64_t seq;
};

struct __attribute__((packed)) cnvg_hello_resp {
    uint32_t max_slots;
    uint32_t max_bitstream_bytes;
    uint32_t nvenc_available;
    uint32_t reserved;
};

struct __attribute__((packed)) cnvg_init_req {
    uint32_t width;
    uint32_t height;
    uint32_t fps_num;
    uint32_t fps_den;
    uint32_t bitrate_bps;
    uint32_t max_bitrate_bps;
    uint32_t codec;
    uint32_t format;
};

struct __attribute__((packed)) cnvg_bind_req {
    uint32_t res_handle;
    uint32_t slot_id;
    uint32_t pitch;
    uint32_t reserved;
    uint64_t mem_size;
    uint64_t offset;
};

struct __attribute__((packed)) cnvg_encode_req {
    uint32_t slot_id;
    uint32_t flags;
    uint64_t slot_generation;
    uint64_t frame_index;
};

struct __attribute__((packed)) cnvg_encode_resp {
    uint64_t frame_index;
    uint32_t bitstream_bytes;
    uint32_t encode_us;
    uint32_t picture_type;
    uint32_t reserved;
};

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static bool poll_until(int fd, short events, int64_t deadline_ms) {
    for (;;) {
        int64_t rem = deadline_ms - now_ms();
        if (rem <= 0) {
            errno = ETIMEDOUT;
            return false;
        }
        struct pollfd pfd = { .fd = fd, .events = events, .revents = 0 };
        int rc = poll(&pfd, 1, (int)(rem > 30000 ? 30000 : rem));
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) continue;
        if (pfd.revents & (POLLERR | POLLNVAL)) {
            errno = EPIPE;
            return false;
        }
        if (pfd.revents & (events | POLLHUP)) return true;
    }
}

static bool write_all_deadline(int fd, const void *buf, size_t len, int64_t deadline_ms) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        if (!poll_until(fd, POLLOUT, deadline_ms)) return false;
        ssize_t n = write(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += (size_t)n;
    }
    return true;
}

static bool read_all_deadline(int fd, void *buf, size_t len, int64_t deadline_ms) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        if (!poll_until(fd, POLLIN, deadline_ms)) return false;
        ssize_t n = read(fd, p + done, len - done);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += (size_t)n;
    }
    return true;
}

static int open_raw_device(const char *path) {
    int fd = open(path, O_RDWR | O_NOCTTY);
    if (fd < 0) {
        fprintf(stderr, "open(%s) failed: %s\n", path, strerror(errno));
        return -1;
    }
    struct termios tio;
    if (tcgetattr(fd, &tio) == 0) {
        cfmakeraw(&tio);
        if (tcsetattr(fd, TCSANOW, &tio) != 0) {
            fprintf(stderr, "tcsetattr(%s) failed: %s\n", path, strerror(errno));
            close(fd);
            return -1;
        }
        tcflush(fd, TCIOFLUSH);
        struct termios ver;
        if (tcgetattr(fd, &ver) != 0
            || (ver.c_lflag & (ECHO | ICANON | ISIG)) != 0
            || (ver.c_iflag & (IXON | ICRNL)) != 0
            || (ver.c_oflag & OPOST) != 0) {
            fprintf(stderr, "failed to verify raw TTY on %s\n", path);
            close(fd);
            return -1;
        }
    }
    return fd;
}

static uint64_t g_seq = 0;

static bool cnvg_rpc(int fd, uint16_t opcode, const void *req, uint32_t req_len,
                     uint32_t *out_status, void *resp, uint32_t resp_cap,
                     uint32_t *out_resp_len, int timeout_ms) {
    int64_t deadline = now_ms() + timeout_ms;
    uint64_t seq = ++g_seq;
    struct cnvg_hdr hdr = {
        .magic = CNVG_MAGIC,
        .version = CNVG_VERSION,
        .opcode = opcode,
        .status_or_flags = 0,
        .payload_len = req_len,
        .seq = seq,
    };
    if (!write_all_deadline(fd, &hdr, sizeof(hdr), deadline)) return false;
    if (req_len > 0 && !write_all_deadline(fd, req, req_len, deadline)) return false;

    struct cnvg_hdr rhdr;
    if (!read_all_deadline(fd, &rhdr, sizeof(rhdr), deadline)) return false;
    if (rhdr.magic != CNVG_MAGIC || rhdr.version != CNVG_VERSION
        || rhdr.opcode != opcode || rhdr.seq != seq) {
        fprintf(stderr, "CNVG reply mismatch op=%u seq=%llu got op=%u seq=%llu\n",
                opcode, (unsigned long long)seq, rhdr.opcode, (unsigned long long)rhdr.seq);
        return false;
    }
    *out_status = rhdr.status_or_flags;
    *out_resp_len = rhdr.payload_len;
    if (rhdr.payload_len > resp_cap) {
        fprintf(stderr, "CNVG reply len %u > cap %u\n", rhdr.payload_len, resp_cap);
        return false;
    }
    if (rhdr.payload_len > 0 && !read_all_deadline(fd, resp, rhdr.payload_len, deadline)) {
        return false;
    }
    return true;
}

static uint32_t resolve_res_handle(const char *drm_node, int prime_fd) {
    int drm = open(drm_node, O_RDWR | O_CLOEXEC);
    if (drm < 0) {
        fprintf(stderr, "open(%s) failed: %s\n", drm_node, strerror(errno));
        return 0;
    }
    struct drm_prime_handle ph = { .handle = 0, .flags = 0, .fd = prime_fd };
    if (ioctl(drm, DRM_IOCTL_PRIME_FD_TO_HANDLE, &ph) != 0) {
        fprintf(stderr, "PRIME_FD_TO_HANDLE failed: %s\n", strerror(errno));
        close(drm);
        return 0;
    }
    struct drm_virtgpu_resource_info info;
    memset(&info, 0, sizeof(info));
    info.bo_handle = ph.handle;
    uint32_t res_handle = 0;
    if (ioctl(drm, DRM_IOCTL_VIRTGPU_RESOURCE_INFO, &info) == 0) {
        res_handle = info.res_handle;
    } else {
        fprintf(stderr, "VIRTGPU_RESOURCE_INFO failed: %s\n", strerror(errno));
    }
    struct drm_gem_close gc = { .handle = ph.handle, .pad = 0 };
    (void)ioctl(drm, DRM_IOCTL_GEM_CLOSE, &gc);
    close(drm);
    return res_handle;
}

struct vk_ctx {
    VkInstance inst;
    VkPhysicalDevice pdev;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkCommandPool pool;
    PFN_vkGetMemoryFdKHR get_mem_fd;
    VkPhysicalDeviceMemoryProperties mem_props;
};

struct vk_surface {
    VkImage image;
    VkDeviceMemory mem;
    VkDeviceSize size;
    VkDeviceSize offset;
    uint32_t pitch;
    uint32_t res_handle;
};

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                         VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req) {
            return (int)i;
        }
    }
    return -1;
}

static bool vk_init(struct vk_ctx *ctx) {
    memset(ctx, 0, sizeof(*ctx));
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "cranos-nvenc-probe",
        .apiVersion = VK_API_VERSION_1_1,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &ctx->inst) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed\n");
        return false;
    }
    uint32_t count = 1;
    if (vkEnumeratePhysicalDevices(ctx->inst, &count, &ctx->pdev) != VK_SUCCESS || count == 0) {
        fprintf(stderr, "no Vulkan physical device\n");
        return false;
    }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(ctx->pdev, &props);
    printf("NVENC_GUEST_GPU=%s api=%u.%u.%u\n", props.deviceName,
           VK_VERSION_MAJOR(props.apiVersion),
           VK_VERSION_MINOR(props.apiVersion),
           VK_VERSION_PATCH(props.apiVersion));
    vkGetPhysicalDeviceMemoryProperties(ctx->pdev, &ctx->mem_props);

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->pdev, &qcount, NULL);
    VkQueueFamilyProperties *qprops = calloc(qcount, sizeof(*qprops));
    vkGetPhysicalDeviceQueueFamilyProperties(ctx->pdev, &qcount, qprops);
    ctx->qfam = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; i++) {
        if (qprops[i].queueFlags & VK_QUEUE_TRANSFER_BIT) {
            ctx->qfam = i;
            break;
        }
    }
    free(qprops);
    if (ctx->qfam == UINT32_MAX) return false;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = ctx->qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *exts[] = { VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = exts,
    };
    if (vkCreateDevice(ctx->pdev, &dci, NULL, &ctx->dev) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateDevice failed\n");
        return false;
    }
    vkGetDeviceQueue(ctx->dev, ctx->qfam, 0, &ctx->queue);
    ctx->get_mem_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(ctx->dev, "vkGetMemoryFdKHR");
    if (!ctx->get_mem_fd) {
        fprintf(stderr, "vkGetMemoryFdKHR unavailable\n");
        return false;
    }
    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->qfam,
    };
    return vkCreateCommandPool(ctx->dev, &pci, NULL, &ctx->pool) == VK_SUCCESS;
}

static bool vk_create_export_surface(struct vk_ctx *ctx, const char *drm_node,
                                     struct vk_surface *out) {
    memset(out, 0, sizeof(*out));
    VkExternalMemoryImageCreateInfo emi = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &emi,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_B8G8R8A8_UNORM,
        .extent = { STEREO_W, STEREO_H, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_LINEAR,
        .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (vkCreateImage(ctx->dev, &ici, NULL, &out->image) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateImage failed\n");
        return false;
    }
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(ctx->dev, out->image, &mr);
    int mt = find_mem_type(&ctx->mem_props, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt < 0) mt = find_mem_type(&ctx->mem_props, mr.memoryTypeBits, 0);
    if (mt < 0) return false;

    VkMemoryDedicatedAllocateInfo dai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .image = out->image,
    };
    VkExportMemoryAllocateInfo eai = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .pNext = &dai,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &eai,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    if (vkAllocateMemory(ctx->dev, &mai, NULL, &out->mem) != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateMemory failed\n");
        return false;
    }
    if (vkBindImageMemory(ctx->dev, out->image, out->mem, 0) != VK_SUCCESS) {
        fprintf(stderr, "vkBindImageMemory failed\n");
        return false;
    }
    VkImageSubresource sub = { .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .arrayLayer = 0 };
    VkSubresourceLayout lay;
    vkGetImageSubresourceLayout(ctx->dev, out->image, &sub, &lay);
    out->size = mr.size;
    out->offset = lay.offset;
    out->pitch = (uint32_t)lay.rowPitch;

    VkMemoryGetFdInfoKHR gfi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = out->mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    int prime_fd = -1;
    if (ctx->get_mem_fd(ctx->dev, &gfi, &prime_fd) != VK_SUCCESS || prime_fd < 0) {
        fprintf(stderr, "vkGetMemoryFdKHR(OPAQUE_FD) failed\n");
        return false;
    }
    out->res_handle = resolve_res_handle(drm_node, prime_fd);
    close(prime_fd);
    if (out->res_handle == 0) return false;
    printf("NVENC_GUEST_SURFACE res_handle=%u pitch=%u size=%llu offset=%llu\n",
           out->res_handle, out->pitch, (unsigned long long)out->size,
           (unsigned long long)out->offset);
    return true;
}

static bool vk_upload_frame(struct vk_ctx *ctx, struct vk_surface *surf,
                            VkBuffer staging, void *mapped, uint32_t frame_id, bool noise) {
    uint32_t *px = (uint32_t *)mapped;
    uint32_t s = 0x13579BDFu ^ (frame_id * 0x9E3779B9u);
    for (uint32_t y = 0; y < STEREO_H; y++) {
        for (uint32_t x = 0; x < STEREO_W; x++) {
            uint8_t b, g, r;
            if (noise) {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                b = (uint8_t)(s & 0xFFu);
                g = (uint8_t)((s >> 8) & 0xFFu);
                r = (uint8_t)((s >> 16) & 0xFFu);
            } else if (x < STEREO_W / 2) {
                uint32_t bar = ((x + frame_id * 48u) & 255u) < 32u ? 255u : 0u;
                b = (uint8_t)(220u - (y >> 3));
                g = (uint8_t)(bar ? 255u : ((x >> 2) & 255u));
                r = (uint8_t)(bar ? 255u : 24u);
            } else {
                uint32_t bar = ((y + frame_id * 48u) & 255u) < 32u ? 255u : 0u;
                b = (uint8_t)(bar ? 255u : 24u);
                g = (uint8_t)(bar ? 255u : ((y >> 2) & 255u));
                r = (uint8_t)(220u - ((x - STEREO_W / 2) >> 3));
            }
            px[y * STEREO_W + x] = 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | b;
        }
    }

    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(ctx->dev, &cbai, &cmd) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(cmd, &bi);

    VkImageMemoryBarrier to_dst = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = surf->image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &to_dst);

    VkBufferImageCopy region = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { STEREO_W, STEREO_H, 1 },
    };
    vkCmdCopyBufferToImage(cmd, staging, surf->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier to_gen = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = surf->image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, NULL, 0, NULL, 1, &to_gen);

    vkEndCommandBuffer(cmd);
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
    };
    bool ok = vkQueueSubmit(ctx->queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS
           && vkQueueWaitIdle(ctx->queue) == VK_SUCCESS;
    vkFreeCommandBuffers(ctx->dev, ctx->pool, 1, &cmd);
    return ok;
}

static bool has_annex_b_hevc(const uint8_t *bs, uint32_t len, bool expect_idr) {
    if (len < 16) return false;
    bool got_vcl = false, got_vps = false, got_sps = false, got_pps = false, got_idr = false;
    uint32_t i = 0;
    while (i + 4 < len) {
        uint32_t hdr_off = 0;
        if (bs[i] == 0 && bs[i + 1] == 0 && bs[i + 2] == 0 && bs[i + 3] == 1) {
            hdr_off = i + 4;
        } else if (bs[i] == 0 && bs[i + 1] == 0 && bs[i + 2] == 1) {
            hdr_off = i + 3;
        } else {
            i++;
            continue;
        }
        /* HEVC NAL unit header is 2 bytes (forbidden_zero_bit=0, nuh_layer_id/temporal_id). */
        if (hdr_off + 2 > len) break;
        if ((bs[hdr_off] & 0x80u) == 0) {
            uint8_t nal_type = (uint8_t)((bs[hdr_off] >> 1) & 0x3Fu);
            if (nal_type <= 31) got_vcl = true;
            if (nal_type == 32) got_vps = true;
            if (nal_type == 33) got_sps = true;
            if (nal_type == 34) got_pps = true;
            if (nal_type == 19 || nal_type == 20) got_idr = true;
        }
        i = hdr_off + 2;
    }
    if (!got_vcl) return false;
    return !expect_idr || (got_vps && got_sps && got_pps && got_idr);
}

static uint64_t fnv1a64(const uint8_t *data, uint32_t len) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

static bool validate_encode_reply(const uint8_t *rx_buf, uint32_t rlen,
                                  uint64_t expected_frame_index, bool expect_idr,
                                  struct cnvg_encode_resp *out_resp) {
    if (rlen <= sizeof(*out_resp)) return false;
    memcpy(out_resp, rx_buf, sizeof(*out_resp));
    if (out_resp->frame_index != expected_frame_index
        || out_resp->bitstream_bytes == 0
        || out_resp->bitstream_bytes != rlen - sizeof(*out_resp)) {
        return false;
    }
    const uint8_t *bs = rx_buf + sizeof(*out_resp);
    return has_annex_b_hevc(bs, out_resp->bitstream_bytes, expect_idr);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    const char *env_dev = getenv("CRANOS_NVENC_DEVICE");
    const char *dev_path = (argc > 1) ? argv[1]
                         : (env_dev && env_dev[0] != '\0') ? env_dev
                         : "/dev/hvc0";
    const char *drm_node = (argc > 2) ? argv[2] : "/dev/dri/renderD128";
    const char *out_path = (argc > 3) ? argv[3] : "/tmp/nvenc_probe.h265";

    int fd = open_raw_device(dev_path);
    if (fd < 0) return 2;

    uint32_t status = 0, rlen = 0;
    struct cnvg_hello_resp hello;
    if (!cnvg_rpc(fd, OP_HELLO, NULL, 0, &status, &hello, sizeof(hello), &rlen, 10000)
        || status != STATUS_OK || rlen != sizeof(hello) || hello.nvenc_available == 0) {
        fprintf(stderr, "OP_HELLO failed status=%u rlen=%u avail=%u\n",
                status, rlen, hello.nvenc_available);
        close(fd);
        return 3;
    }
    printf("NVENC_GUEST_HELLO max_slots=%u max_bs=%u avail=%u\n",
           hello.max_slots, hello.max_bitstream_bytes, hello.nvenc_available);

    struct vk_ctx vk;
    if (!vk_init(&vk)) return 4;

    VkDeviceSize stage_bytes = (VkDeviceSize)STEREO_W * STEREO_H * 4u;
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory stage_mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = stage_bytes,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(vk.dev, &bci, NULL, &staging) != VK_SUCCESS) return 5;
    VkMemoryRequirements smr;
    vkGetBufferMemoryRequirements(vk.dev, staging, &smr);
    int smt = find_mem_type(&vk.mem_props, smr.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (smt < 0) return 5;
    VkMemoryAllocateInfo smai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = smr.size,
        .memoryTypeIndex = (uint32_t)smt,
    };
    if (vkAllocateMemory(vk.dev, &smai, NULL, &stage_mem) != VK_SUCCESS) return 5;
    vkBindBufferMemory(vk.dev, staging, stage_mem, 0);
    void *mapped = NULL;
    if (vkMapMemory(vk.dev, stage_mem, 0, stage_bytes, 0, &mapped) != VK_SUCCESS) return 5;

    /* 240 Mbps @ 60 fps sets a 500 KB CBR VBV budget so the high-entropy noise
     * IDR frame reliably exceeds the 256 KiB single-frame transport cap and
     * exercises OP_NVENC_READ_CHUNK multi-chunk reassembly end-to-end. */
    struct cnvg_init_req ireq = {
        .width = STEREO_W,
        .height = STEREO_H,
        .fps_num = 60,
        .fps_den = 1,
        .bitrate_bps = 240000000u,
        .max_bitrate_bps = 240000000u,
        .codec = 0,
        .format = 0,
    };
    if (!cnvg_rpc(fd, OP_INIT, &ireq, sizeof(ireq), &status, NULL, 0, &rlen, 15000)
        || status != STATUS_OK) {
        fprintf(stderr, "OP_INIT failed status=%u\n", status);
        return 6;
    }

    struct vk_surface surf;
    if (!vk_create_export_surface(&vk, drm_node, &surf)) return 7;

    struct cnvg_bind_req breq = {
        .res_handle = surf.res_handle,
        .slot_id = 0,
        .pitch = surf.pitch,
        .reserved = 0,
        .mem_size = surf.size,
        .offset = surf.offset,
    };
    uint64_t slot_gen = 0;
    if (!cnvg_rpc(fd, OP_BIND_RESOURCE, &breq, sizeof(breq), &status,
                  &slot_gen, sizeof(slot_gen), &rlen, 10000)
        || status != STATUS_OK || rlen != sizeof(slot_gen) || slot_gen == 0) {
        fprintf(stderr, "OP_BIND_RESOURCE failed status=%u rlen=%u\n", status, rlen);
        return 8;
    }

    const uint32_t rx_cap = (uint32_t)(sizeof(struct cnvg_encode_resp) + MAX_BITSTREAM);
    uint8_t *rx_buf = (uint8_t *)malloc(rx_cap);
    if (!rx_buf) return 9;
    FILE *out_fp = fopen(out_path, "wb");
    uint32_t max_frame_bytes = 0;
    uint64_t frame_hashes[4] = { 0, 0, 0, 0 };

    for (uint32_t f = 0; f < 4; f++) {
        bool is_noise = (f == 3);
        bool force_idr = (f == 0 || f == 3);
        if (!vk_upload_frame(&vk, &surf, staging, mapped, f, is_noise)) {
            fprintf(stderr, "vk_upload_frame %u failed\n", f);
            return 10;
        }
        struct cnvg_encode_req ereq = {
            .slot_id = 0,
            .flags = force_idr ? 1u : 0u,
            .slot_generation = slot_gen,
            .frame_index = f,
        };
        struct cnvg_encode_resp eresp;
        if (!cnvg_rpc(fd, OP_ENCODE_SLOT, &ereq, sizeof(ereq), &status, rx_buf,
                      rx_cap, &rlen, 15000)
            || status != STATUS_OK) {
            fprintf(stderr, "OP_ENCODE_SLOT frame %u failed status=%u rlen=%u\n", f, status, rlen);
            return 11;
        }
        if (!validate_encode_reply(rx_buf, rlen, f, force_idr, &eresp)) {
            fprintf(stderr, "frame %u invalid HEVC Annex-B reply rlen=%u\n", f, rlen);
            return 12;
        }
        const uint8_t *bs = rx_buf + sizeof(eresp);
        frame_hashes[f] = fnv1a64(bs, eresp.bitstream_bytes);
        if (eresp.bitstream_bytes > max_frame_bytes) max_frame_bytes = eresp.bitstream_bytes;
        if (out_fp) fwrite(bs, 1, eresp.bitstream_bytes, out_fp);
        printf("NVENC_GUEST_FRAME idx=%u bytes=%u encode_us=%u pic=%u multichunk=%d fnv=%016llx\n",
               f, eresp.bitstream_bytes, eresp.encode_us, eresp.picture_type,
               eresp.bitstream_bytes > 262144u ? 1 : 0,
               (unsigned long long)frame_hashes[f]);
    }
    for (uint32_t i = 0; i < 4; i++) {
        for (uint32_t j = i + 1; j < 4; j++) {
            if (frame_hashes[i] == frame_hashes[j]) {
                fprintf(stderr, "expected distinct encoded frames across changing eye patterns (%u == %u)\n", i, j);
                return 12;
            }
        }
    }
    bool crossed_256k = (max_frame_bytes > 262144u);
    if (!crossed_256k) {
        fprintf(stderr, "expected multi-chunk frame > 262144 bytes, got max=%u\n", max_frame_bytes);
        return 12;
    }

    /* Negative control 1: wrong slot_generation must fail with STALE_SLOT. */
    struct cnvg_encode_req bad_gen = {
        .slot_id = 0,
        .flags = 0,
        .slot_generation = slot_gen ^ 1ull,
        .frame_index = 4,
    };
    if (!cnvg_rpc(fd, OP_ENCODE_SLOT, &bad_gen, sizeof(bad_gen), &status, rx_buf, rx_cap, &rlen, 5000)
        || status != STATUS_STALE_SLOT || rlen != 0) {
        fprintf(stderr, "expected STALE_SLOT (rlen=0) on bad gen, got status=%u rlen=%u\n",
                status, rlen);
        return 13;
    }

    /* Negative control 2: destroying Vulkan memory invalidates slot_gen -> STALE_SLOT.
     * Linux virtio_gpu_gem_object_close holds a temporary GEM reference across the
     * async VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE ctrlq round-trip and emits
     * VIRTIO_GPU_CMD_RESOURCE_UNREF from the detach completion callback, on a
     * separate virtio-mmio device from /dev/hvc0. Wait briefly within a strict
     * 2000 ms deadline for that async detach->unref pipeline to drain. */
    vkDestroyImage(vk.dev, surf.image, NULL);
    vkFreeMemory(vk.dev, surf.mem, NULL);
    if (vkDeviceWaitIdle(vk.dev) != VK_SUCCESS) {
        fprintf(stderr, "vkDeviceWaitIdle failed after vkFreeMemory\n");
        return 14;
    }
    int64_t stale_start = now_ms();
    int64_t stale_deadline = stale_start + 2000;
    struct timespec wait_ts = { .tv_sec = 0, .tv_nsec = 50000000L };
    nanosleep(&wait_ts, NULL);
    uint32_t stale_attempts = 0;
    int64_t stale_elapsed_ms = -1;
    bool got_stale_after_free = false;
    while (true) {
        int64_t rem = stale_deadline - now_ms();
        if (rem <= 0) break;
        struct cnvg_encode_req post_free = {
            .slot_id = 0,
            .flags = 0,
            .slot_generation = slot_gen,
            .frame_index = 5,
        };
        stale_attempts++;
        if (!cnvg_rpc(fd, OP_ENCODE_SLOT, &post_free, sizeof(post_free), &status,
                      rx_buf, rx_cap, &rlen, (int)rem)) {
            fprintf(stderr, "post-free OP_ENCODE_SLOT transport/timeout error on attempt %u\n",
                    stale_attempts);
            return 14;
        }
        int64_t now = now_ms();
        if (now > stale_deadline) break;
        if (status == STATUS_STALE_SLOT) {
            if (rlen != 0) {
                fprintf(stderr, "expected empty STALE_SLOT payload after vkFreeMemory, got rlen=%u\n",
                        rlen);
                return 14;
            }
            got_stale_after_free = true;
            stale_elapsed_ms = now - stale_start;
            break;
        }
        if (status != STATUS_OK) {
            fprintf(stderr, "expected STALE_SLOT after vkFreeMemory, got status=%u (attempt %u)\n",
                    status, stale_attempts);
            return 14;
        }
        struct cnvg_encode_resp transient_resp;
        if (!validate_encode_reply(rx_buf, rlen, 5, false, &transient_resp)) {
            fprintf(stderr, "post-free transient OK reply invalid rlen=%u (attempt %u)\n",
                    rlen, stale_attempts);
            return 14;
        }
        int64_t sleep_ms = stale_deadline - now;
        if (sleep_ms <= 0) break;
        if (sleep_ms > 25) sleep_ms = 25;
        struct timespec retry_ts = {
            .tv_sec = 0,
            .tv_nsec = (long)(sleep_ms * 1000000L),
        };
        nanosleep(&retry_ts, NULL);
    }
    if (!got_stale_after_free) {
        fprintf(stderr, "timed out waiting for STALE_SLOT after vkFreeMemory (attempts=%u)\n",
                stale_attempts);
        return 14;
    }

    /* Recovery: allocate fresh surface, rebind, encode frame 6 cleanly. */
    struct vk_surface surf2;
    if (!vk_create_export_surface(&vk, drm_node, &surf2)) return 15;
    if (!vk_upload_frame(&vk, &surf2, staging, mapped, 6, false)) return 15;
    struct cnvg_bind_req breq2 = {
        .res_handle = surf2.res_handle,
        .slot_id = 0,
        .pitch = surf2.pitch,
        .reserved = 0,
        .mem_size = surf2.size,
        .offset = surf2.offset,
    };
    uint64_t slot_gen2 = 0;
    if (!cnvg_rpc(fd, OP_BIND_RESOURCE, &breq2, sizeof(breq2), &status,
                  &slot_gen2, sizeof(slot_gen2), &rlen, 10000)
        || status != STATUS_OK || rlen != sizeof(slot_gen2) || slot_gen2 <= slot_gen) {
        fprintf(stderr, "recovery OP_BIND_RESOURCE failed status=%u rlen=%u gen2=%llu\n",
                status, rlen, (unsigned long long)slot_gen2);
        return 16;
    }
    struct cnvg_encode_req ereq2 = {
        .slot_id = 0,
        .flags = 1,
        .slot_generation = slot_gen2,
        .frame_index = 6,
    };
    if (!cnvg_rpc(fd, OP_ENCODE_SLOT, &ereq2, sizeof(ereq2), &status, rx_buf,
                  sizeof(struct cnvg_encode_resp) + MAX_BITSTREAM, &rlen, 15000)
        || status != STATUS_OK) {
        fprintf(stderr, "recovery OP_ENCODE_SLOT failed status=%u rlen=%u\n", status, rlen);
        return 17;
    }
    struct cnvg_encode_resp eresp2;
    if (!validate_encode_reply(rx_buf, rlen, 6, true, &eresp2)) {
        fprintf(stderr, "recovery frame 6 invalid HEVC Annex-B reply rlen=%u\n", rlen);
        return 17;
    }
    uint64_t rec_hash = fnv1a64(rx_buf + sizeof(eresp2), eresp2.bitstream_bytes);
    printf("NVENC_GUEST_RECOVERY idx=6 bytes=%u encode_us=%u pic=%u fnv=%016llx\n",
           eresp2.bitstream_bytes, eresp2.encode_us, eresp2.picture_type,
           (unsigned long long)rec_hash);
    if (out_fp) {
        fwrite(rx_buf + sizeof(eresp2), 1, eresp2.bitstream_bytes, out_fp);
        fclose(out_fp);
    }

    uint32_t unbind_req[2] = { 0, 0 };
    if (!cnvg_rpc(fd, OP_UNBIND_SLOT, unbind_req, sizeof(unbind_req), &status, NULL, 0, &rlen, 5000)
        || status != STATUS_OK) {
        fprintf(stderr, "OP_UNBIND_SLOT failed status=%u\n", status);
        return 18;
    }
    if (!cnvg_rpc(fd, OP_SHUTDOWN, NULL, 0, &status, NULL, 0, &rlen, 5000)
        || status != STATUS_OK) {
        fprintf(stderr, "OP_SHUTDOWN failed status=%u\n", status);
        return 19;
    }

    printf("NVENC_GUEST_E2E_PASS frames=5 max_frame_bytes=%u multichunk=%d stale_rejected=2 stale_attempts=%u stale_ms=%lld gen1=%llu gen2=%llu\n",
           max_frame_bytes, crossed_256k ? 1 : 0, stale_attempts,
           (long long)stale_elapsed_ms, (unsigned long long)slot_gen,
           (unsigned long long)slot_gen2);

    free(rx_buf);
    vkDestroyImage(vk.dev, surf2.image, NULL);
    vkFreeMemory(vk.dev, surf2.mem, NULL);
    vkUnmapMemory(vk.dev, stage_mem);
    vkDestroyBuffer(vk.dev, staging, NULL);
    vkFreeMemory(vk.dev, stage_mem, NULL);
    vkDestroyCommandPool(vk.dev, vk.pool, NULL);
    vkDestroyDevice(vk.dev, NULL);
    vkDestroyInstance(vk.inst, NULL);
    close(fd);
    return 0;
}
