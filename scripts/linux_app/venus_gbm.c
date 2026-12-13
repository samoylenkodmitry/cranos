// Pure-Vulkan libgbm backend plugin (`venus_gbm.so`, selected via GBM_BACKEND=venus).
// Dynamically negotiates Vulkan-supported single-plane DMA-BUF format modifiers
// through the active Vulkan ICD (Mesa Venus `libvulkan_virtio.so`) so Wayland
// clients such as Chromium Ozone/Wayland + ANGLE-Vulkan share real Venus blobs
// with the pure-Vulkan Wayland compositor without VirGL, Zink GBM, or Xwayland.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <gbm.h>
#include <gbm_backend_abi.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define DRM_FORMAT_MOD_LINEAR 0ULL
#define DRM_FORMAT_MOD_INVALID 0x00ffffffffffffffULL

static const struct gbm_core *g_core = NULL;

struct venus_gbm_device {
    struct gbm_device base;
    pthread_mutex_t lock;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    VkPhysicalDeviceMemoryProperties mem_props;
    PFN_vkGetMemoryFdKHR get_mem_fd;
    PFN_vkGetImageDrmFormatModifierPropertiesEXT get_img_mod;
    int vk_ready;
};

struct venus_gbm_bo {
    struct gbm_bo base;
    struct venus_gbm_device *vdev;
    int dmabuf_fd;
    uint32_t offset;
    uint32_t stride;
    uint64_t modifier;
    VkImage image;
    VkDeviceMemory memory;
    VkDeviceSize alloc_size;
    int host_visible;
    int host_coherent;
    void *mapped;
};

static uint32_t canon_format(uint32_t fmt) {
    if (g_core && g_core->v0.format_canonicalize)
        return g_core->v0.format_canonicalize(fmt);
    if (fmt == GBM_BO_FORMAT_XRGB8888)
        return GBM_FORMAT_XRGB8888;
    if (fmt == GBM_BO_FORMAT_ARGB8888)
        return GBM_FORMAT_ARGB8888;
    return fmt;
}

static int gbm_format_to_vk(uint32_t fmt, VkFormat *out_vk, uint32_t *out_bpp) {
    switch (canon_format(fmt)) {
    case GBM_FORMAT_XRGB8888:
    case GBM_FORMAT_ARGB8888:
        *out_vk = VK_FORMAT_B8G8R8A8_UNORM;
        *out_bpp = 4;
        return 0;
    case GBM_FORMAT_XBGR8888:
    case GBM_FORMAT_ABGR8888:
        *out_vk = VK_FORMAT_R8G8B8A8_UNORM;
        *out_bpp = 4;
        return 0;
    default:
        return -1;
    }
}

static int ensure_vk(struct venus_gbm_device *vdev) {
    if (vdev->vk_ready)
        return 0;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "venus_gbm",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ici, NULL, &vdev->instance) != VK_SUCCESS)
        return -1;

    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(vdev->instance, &count, NULL) != VK_SUCCESS || count == 0)
        goto fail;
    VkPhysicalDevice devs[16];
    if (count > 16)
        count = 16;
    if (vkEnumeratePhysicalDevices(vdev->instance, &count, devs) != VK_SUCCESS || count == 0)
        goto fail;
    vdev->phys = devs[0];

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vdev->phys, &qcount, NULL);
    if (qcount == 0)
        goto fail;
    VkQueueFamilyProperties qprops[32];
    if (qcount > 32)
        qcount = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(vdev->phys, &qcount, qprops);
    uint32_t qfam = 0;
    for (uint32_t i = 0; i < qcount; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            qfam = i;
            break;
        }
    }

    static const char *const k_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfam,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = (uint32_t)(sizeof(k_exts) / sizeof(k_exts[0])),
        .ppEnabledExtensionNames = k_exts,
    };
    if (vkCreateDevice(vdev->phys, &dci, NULL, &vdev->device) != VK_SUCCESS)
        goto fail;

    vkGetPhysicalDeviceMemoryProperties(vdev->phys, &vdev->mem_props);
    vdev->get_mem_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(vdev->device, "vkGetMemoryFdKHR");
    vdev->get_img_mod = (PFN_vkGetImageDrmFormatModifierPropertiesEXT)
        vkGetDeviceProcAddr(vdev->device, "vkGetImageDrmFormatModifierPropertiesEXT");
    if (!vdev->get_mem_fd || !vdev->get_img_mod)
        goto fail;

    vdev->vk_ready = 1;
    return 0;

fail:
    if (vdev->device) {
        vkDestroyDevice(vdev->device, NULL);
        vdev->device = VK_NULL_HANDLE;
    }
    if (vdev->instance) {
        vkDestroyInstance(vdev->instance, NULL);
        vdev->instance = VK_NULL_HANDLE;
    }
    return -1;
}

static uint32_t pick_mem_type(const VkPhysicalDeviceMemoryProperties *props,
                              uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < props->memoryTypeCount; ++i) {
        if ((bits & (1U << i)) && (props->memoryTypes[i].propertyFlags & req) == req)
            return i;
    }
    return UINT32_MAX;
}

static void venus_destroy(struct gbm_device *gbm) {
    struct venus_gbm_device *vdev = (struct venus_gbm_device *)gbm;
    if (vdev->device)
        vkDestroyDevice(vdev->device, NULL);
    if (vdev->instance)
        vkDestroyInstance(vdev->instance, NULL);
    pthread_mutex_destroy(&vdev->lock);
    free(vdev);
}

static int venus_is_format_supported(struct gbm_device *gbm, uint32_t format, uint32_t usage) {
    (void)gbm;
    (void)usage;
    VkFormat vk_fmt;
    uint32_t bpp;
    return gbm_format_to_vk(format, &vk_fmt, &bpp) == 0;
}

static int venus_get_format_modifier_plane_count(struct gbm_device *gbm,
                                                 uint32_t format, uint64_t modifier) {
    struct venus_gbm_device *vdev = (struct venus_gbm_device *)gbm;
    VkFormat vk_fmt;
    uint32_t bpp;
    if (gbm_format_to_vk(format, &vk_fmt, &bpp) != 0)
        return 0;
    if (modifier == DRM_FORMAT_MOD_INVALID || modifier == DRM_FORMAT_MOD_LINEAR)
        return 1;
    if (!vdev->vk_ready)
        return 0;
    VkDrmFormatModifierPropertiesListEXT list = {
        .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
    };
    VkFormatProperties2 fp2 = {
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        .pNext = &list,
    };
    vkGetPhysicalDeviceFormatProperties2(vdev->phys, vk_fmt, &fp2);
    VkDrmFormatModifierPropertiesEXT mods[32];
    uint32_t cnt = list.drmFormatModifierCount < 32 ? list.drmFormatModifierCount : 32;
    list.drmFormatModifierCount = cnt;
    list.pDrmFormatModifierProperties = mods;
    vkGetPhysicalDeviceFormatProperties2(vdev->phys, vk_fmt, &fp2);
    for (uint32_t i = 0; i < list.drmFormatModifierCount; ++i) {
        if (mods[i].drmFormatModifier == modifier)
            return (int)mods[i].drmFormatModifierPlaneCount;
    }
    return 0;
}

static void venus_bo_destroy(struct gbm_bo *bo) {
    struct venus_gbm_bo *vbo = (struct venus_gbm_bo *)bo;
    if (vbo->base.v0.destroy_user_data)
        vbo->base.v0.destroy_user_data(bo, vbo->base.v0.user_data);
    pthread_mutex_lock(&vbo->vdev->lock);
    if (vbo->mapped && vbo->vdev->device && vbo->memory)
        vkUnmapMemory(vbo->vdev->device, vbo->memory);
    if (vbo->image && vbo->vdev->device)
        vkDestroyImage(vbo->vdev->device, vbo->image, NULL);
    if (vbo->memory && vbo->vdev->device)
        vkFreeMemory(vbo->vdev->device, vbo->memory, NULL);
    pthread_mutex_unlock(&vbo->vdev->lock);
    if (vbo->dmabuf_fd >= 0)
        close(vbo->dmabuf_fd);
    free(vbo);
}

static int caller_accepts_modifier(const uint64_t *modifiers, unsigned int count, uint64_t mod) {
    if (count == 0 || !modifiers)
        return 1;
    for (unsigned int j = 0; j < count; ++j) {
        if (modifiers[j] == mod || modifiers[j] == DRM_FORMAT_MOD_INVALID)
            return 1;
    }
    return 0;
}

static uint32_t collect_candidates(VkPhysicalDevice phys, VkFormat vk_fmt,
                                   const VkDrmFormatModifierPropertiesEXT *qmods, uint32_t qcnt,
                                   int want_host, int require_color_att,
                                   const uint64_t *modifiers, unsigned int count,
                                   uint64_t *out, uint32_t max_out) {
    VkFormatFeatureFlags req_feat = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                    VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
    VkImageUsageFlags test_usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (require_color_att) {
        req_feat |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        test_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }

    uint32_t n = 0;
    for (uint32_t i = 0; i < qcnt && n < max_out; ++i) {
        if (qmods[i].drmFormatModifierPlaneCount != 1)
            continue;
        if ((qmods[i].drmFormatModifierTilingFeatures & req_feat) != req_feat)
            continue;
        uint64_t m = qmods[i].drmFormatModifier;
        if (want_host && m != DRM_FORMAT_MOD_LINEAR)
            continue;
        if (!caller_accepts_modifier(modifiers, count, m))
            continue;

        VkPhysicalDeviceImageDrmFormatModifierInfoEXT mi = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
            .drmFormatModifier = m,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VkPhysicalDeviceExternalImageFormatInfo ei = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
            .pNext = &mi,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        VkPhysicalDeviceImageFormatInfo2 ifi = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
            .pNext = &ei,
            .format = vk_fmt,
            .type = VK_IMAGE_TYPE_2D,
            .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
            .usage = test_usage,
        };
        VkExternalImageFormatProperties eout = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
        };
        VkImageFormatProperties2 iout = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
            .pNext = &eout,
        };
        if (vkGetPhysicalDeviceImageFormatProperties2(phys, &ifi, &iout) != VK_SUCCESS)
            continue;
        if (!(eout.externalMemoryProperties.externalMemoryFeatures &
              VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
            continue;
        out[n++] = m;
    }
    return n;
}

static struct gbm_bo *venus_bo_create(struct gbm_device *gbm,
                                      uint32_t width, uint32_t height,
                                      uint32_t format, uint32_t usage,
                                      const uint64_t *modifiers,
                                      const unsigned int count) {
    struct venus_gbm_device *vdev = (struct venus_gbm_device *)gbm;
    VkFormat vk_fmt;
    uint32_t bpp;
    if (width == 0 || height == 0 || gbm_format_to_vk(format, &vk_fmt, &bpp) != 0) {
        errno = EINVAL;
        return NULL;
    }
    pthread_mutex_lock(&vdev->lock);
    if (ensure_vk(vdev) != 0) {
        pthread_mutex_unlock(&vdev->lock);
        errno = ENODEV;
        return NULL;
    }

    int want_host = (usage & (GBM_BO_USE_WRITE | GBM_BO_USE_LINEAR)) != 0;

    VkDrmFormatModifierPropertiesListEXT qlist = {
        .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
    };
    VkFormatProperties2 fp2 = {
        .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
        .pNext = &qlist,
    };
    vkGetPhysicalDeviceFormatProperties2(vdev->phys, vk_fmt, &fp2);
    VkDrmFormatModifierPropertiesEXT qmods[32];
    uint32_t qcnt = qlist.drmFormatModifierCount < 32 ? qlist.drmFormatModifierCount : 32;
    qlist.drmFormatModifierCount = qcnt;
    qlist.pDrmFormatModifierProperties = qmods;
    if (qcnt > 0)
        vkGetPhysicalDeviceFormatProperties2(vdev->phys, vk_fmt, &fp2);

    /* Prefer COLOR_ATTACHMENT-capable modifiers unless linear/host-writable was requested.
     * Keep every candidate in cand[] compatible with img_usage so vkCreateImage is valid. */
    uint64_t cand[32];
    uint32_t cand_count = 0;
    int use_color_att = 0;
    if (!want_host) {
        cand_count = collect_candidates(vdev->phys, vk_fmt, qmods, qlist.drmFormatModifierCount,
                                        0, 1, modifiers, count, cand, 32);
        if (cand_count > 0)
            use_color_att = 1;
    }
    if (cand_count == 0) {
        cand_count = collect_candidates(vdev->phys, vk_fmt, qmods, qlist.drmFormatModifierCount,
                                        want_host, 0, modifiers, count, cand, 32);
    }
    if (cand_count == 0 && caller_accepts_modifier(modifiers, count, DRM_FORMAT_MOD_LINEAR)) {
        cand[cand_count++] = DRM_FORMAT_MOD_LINEAR;
    }
    if (cand_count == 0) {
        pthread_mutex_unlock(&vdev->lock);
        errno = EINVAL;
        return NULL;
    }

    VkImageUsageFlags img_usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (use_color_att)
        img_usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    VkImageDrmFormatModifierListCreateInfoEXT mod_list = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        .drmFormatModifierCount = cand_count,
        .pDrmFormatModifiers = cand,
    };
    VkExternalMemoryImageCreateInfo ext_img = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .pNext = &mod_list,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &ext_img,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = vk_fmt,
        .extent = { width, height, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        .usage = img_usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage img = VK_NULL_HANDLE;
    if (vkCreateImage(vdev->device, &ici, NULL, &img) != VK_SUCCESS) {
        pthread_mutex_unlock(&vdev->lock);
        errno = ENOMEM;
        return NULL;
    }

    VkImageDrmFormatModifierPropertiesEXT chosen = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
    };
    if (vdev->get_img_mod(vdev->device, img, &chosen) != VK_SUCCESS)
        chosen.drmFormatModifier = cand[0];

    VkImageSubresource sub = { .aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT };
    VkSubresourceLayout layout;
    memset(&layout, 0, sizeof(layout));
    vkGetImageSubresourceLayout(vdev->device, img, &sub, &layout);

    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(vdev->device, img, &req);

    uint32_t mtype = UINT32_MAX;
    int is_host = 0;
    int is_coherent = 0;
    if (want_host) {
        mtype = pick_mem_type(&vdev->mem_props, req.memoryTypeBits,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mtype != UINT32_MAX) {
            is_host = 1;
            is_coherent = 1;
        }
    }
    if (mtype == UINT32_MAX) {
        mtype = pick_mem_type(&vdev->mem_props, req.memoryTypeBits,
                              VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }
    if (mtype == UINT32_MAX) {
        mtype = pick_mem_type(&vdev->mem_props, req.memoryTypeBits, 0);
    }
    if (mtype == UINT32_MAX) {
        vkDestroyImage(vdev->device, img, NULL);
        pthread_mutex_unlock(&vdev->lock);
        errno = ENOMEM;
        return NULL;
    }
    VkMemoryPropertyFlags mflags = vdev->mem_props.memoryTypes[mtype].propertyFlags;
    if (mflags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        is_host = 1;
    if ((mflags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
        (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
        is_coherent = 1;

    VkExportMemoryAllocateInfo exp_info = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkMemoryDedicatedAllocateInfo ded_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .pNext = &exp_info,
        .image = img,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &ded_info,
        .allocationSize = req.size,
        .memoryTypeIndex = mtype,
    };
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(vdev->device, &mai, NULL, &mem) != VK_SUCCESS) {
        vkDestroyImage(vdev->device, img, NULL);
        pthread_mutex_unlock(&vdev->lock);
        errno = ENOMEM;
        return NULL;
    }
    if (vkBindImageMemory(vdev->device, img, mem, 0) != VK_SUCCESS) {
        vkFreeMemory(vdev->device, mem, NULL);
        vkDestroyImage(vdev->device, img, NULL);
        pthread_mutex_unlock(&vdev->lock);
        errno = ENOMEM;
        return NULL;
    }

    int dmabuf_fd = -1;
    VkMemoryGetFdInfoKHR gfi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    if (vdev->get_mem_fd(vdev->device, &gfi, &dmabuf_fd) != VK_SUCCESS || dmabuf_fd < 0) {
        vkFreeMemory(vdev->device, mem, NULL);
        vkDestroyImage(vdev->device, img, NULL);
        pthread_mutex_unlock(&vdev->lock);
        errno = ENOENT;
        return NULL;
    }
    pthread_mutex_unlock(&vdev->lock);

    struct venus_gbm_bo *vbo = calloc(1, sizeof(*vbo));
    if (!vbo) {
        close(dmabuf_fd);
        pthread_mutex_lock(&vdev->lock);
        vkFreeMemory(vdev->device, mem, NULL);
        vkDestroyImage(vdev->device, img, NULL);
        pthread_mutex_unlock(&vdev->lock);
        errno = ENOMEM;
        return NULL;
    }
    vbo->base.gbm = gbm;
    vbo->base.v0.width = width;
    vbo->base.v0.height = height;
    vbo->base.v0.stride = (uint32_t)layout.rowPitch;
    vbo->base.v0.format = canon_format(format);
    vbo->vdev = vdev;
    vbo->dmabuf_fd = dmabuf_fd;
    vbo->offset = (uint32_t)layout.offset;
    vbo->stride = (uint32_t)layout.rowPitch;
    vbo->modifier = chosen.drmFormatModifier;
    vbo->image = img;
    vbo->memory = mem;
    vbo->alloc_size = req.size;
    vbo->host_visible = is_host;
    vbo->host_coherent = is_coherent;
    if (getenv("VENUS_GBM_DEBUG")) {
        fprintf(stderr, "venus_gbm: bo_create %ux%u fmt=0x%x mod=0x%llx usage=0x%x stride=%u off=%u fd=%d\n",
                width, height, vbo->base.v0.format, (unsigned long long)vbo->modifier,
                usage, vbo->stride, vbo->offset, dmabuf_fd);
    }
    return &vbo->base;
}

static struct gbm_bo *venus_bo_import(struct gbm_device *gbm, uint32_t type,
                                      void *buffer, uint32_t usage) {
    (void)usage;
    struct venus_gbm_device *vdev = (struct venus_gbm_device *)gbm;
    if (!buffer) {
        errno = EINVAL;
        return NULL;
    }
    int fd = -1;
    uint32_t w = 0, h = 0, stride = 0, offset = 0, fmt = 0;
    uint64_t mod = DRM_FORMAT_MOD_LINEAR;

    if (type == GBM_BO_IMPORT_FD) {
        const struct gbm_import_fd_data *d = buffer;
        fd = d->fd;
        w = d->width;
        h = d->height;
        stride = d->stride;
        fmt = d->format;
    } else if (type == GBM_BO_IMPORT_FD_MODIFIER) {
        const struct gbm_import_fd_modifier_data *d = buffer;
        if (d->num_fds != 1) {
            errno = EINVAL;
            return NULL;
        }
        fd = d->fds[0];
        w = d->width;
        h = d->height;
        stride = d->strides[0];
        offset = d->offsets[0];
        fmt = d->format;
        mod = d->modifier;
    } else {
        errno = ENOSYS;
        return NULL;
    }

    VkFormat vk_fmt;
    uint32_t bpp = 0;
    if (fd < 0 || w == 0 || h == 0 || gbm_format_to_vk(fmt, &vk_fmt, &bpp) != 0) {
        errno = EINVAL;
        return NULL;
    }
    if ((uint64_t)stride < (uint64_t)w * (uint64_t)bpp) {
        errno = EINVAL;
        return NULL;
    }
    uint64_t eff_mod = (mod == DRM_FORMAT_MOD_INVALID) ? DRM_FORMAT_MOD_LINEAR : mod;
    if (venus_get_format_modifier_plane_count(gbm, fmt, eff_mod) != 1) {
        errno = EINVAL;
        return NULL;
    }

    int dup_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (dup_fd < 0)
        return NULL;

    struct venus_gbm_bo *vbo = calloc(1, sizeof(*vbo));
    if (!vbo) {
        close(dup_fd);
        return NULL;
    }
    vbo->base.gbm = gbm;
    vbo->base.v0.width = w;
    vbo->base.v0.height = h;
    vbo->base.v0.stride = stride;
    vbo->base.v0.format = canon_format(fmt);
    vbo->vdev = vdev;
    vbo->dmabuf_fd = dup_fd;
    vbo->offset = offset;
    vbo->stride = stride;
    vbo->modifier = eff_mod;
    return &vbo->base;
}

static void *venus_bo_map(struct gbm_bo *bo, uint32_t x, uint32_t y,
                          uint32_t w, uint32_t h, uint32_t flags,
                          uint32_t *stride, void **map_data) {
    (void)flags;
    struct venus_gbm_bo *vbo = (struct venus_gbm_bo *)bo;
    if (!vbo->host_visible || !vbo->host_coherent || !vbo->memory ||
        vbo->modifier != DRM_FORMAT_MOD_LINEAR) {
        errno = ENOSYS;
        return NULL;
    }
    uint32_t bw = vbo->base.v0.width;
    uint32_t bh = vbo->base.v0.height;
    if (w == 0 || h == 0 || x >= bw || y >= bh || w > bw - x || h > bh - y) {
        errno = EINVAL;
        return NULL;
    }
    if ((uint64_t)vbo->stride < (uint64_t)bw * 4ULL || vbo->offset > vbo->alloc_size) {
        errno = EINVAL;
        return NULL;
    }
    uint64_t avail = (uint64_t)vbo->alloc_size - (uint64_t)vbo->offset;
    uint64_t last_row = (uint64_t)(y + h - 1);
    uint64_t row_bytes = (uint64_t)(x + w) * 4ULL;
    if (vbo->stride > 0 && last_row > avail / (uint64_t)vbo->stride) {
        errno = EINVAL;
        return NULL;
    }
    uint64_t end_off = last_row * (uint64_t)vbo->stride + row_bytes;
    if (end_off > avail) {
        errno = EINVAL;
        return NULL;
    }
    pthread_mutex_lock(&vbo->vdev->lock);
    if (!vbo->mapped) {
        if (vkMapMemory(vbo->vdev->device, vbo->memory, 0, vbo->alloc_size, 0, &vbo->mapped) != VK_SUCCESS) {
            vbo->mapped = NULL;
            pthread_mutex_unlock(&vbo->vdev->lock);
            errno = ENOMEM;
            return NULL;
        }
    }
    pthread_mutex_unlock(&vbo->vdev->lock);
    if (stride)
        *stride = vbo->stride;
    if (map_data)
        *map_data = vbo->mapped;
    return (unsigned char *)vbo->mapped + vbo->offset + (size_t)y * vbo->stride + (size_t)x * 4;
}

static void venus_bo_unmap(struct gbm_bo *bo, void *map_data) {
    (void)bo;
    (void)map_data;
}

static int venus_bo_write(struct gbm_bo *bo, const void *buf, size_t count) {
    struct venus_gbm_bo *vbo = (struct venus_gbm_bo *)bo;
    if (!buf) {
        errno = EINVAL;
        return -1;
    }
    if (vbo->offset > vbo->alloc_size || (uint64_t)count > (uint64_t)vbo->alloc_size - (uint64_t)vbo->offset) {
        errno = EINVAL;
        return -1;
    }
    uint32_t st = 0;
    void *md = NULL;
    void *ptr = venus_bo_map(bo, 0, 0, vbo->base.v0.width, vbo->base.v0.height,
                             GBM_BO_TRANSFER_WRITE, &st, &md);
    if (!ptr)
        return -1;
    memcpy(ptr, buf, count);
    venus_bo_unmap(bo, md);
    return 0;
}

static int venus_bo_get_fd(struct gbm_bo *bo) {
    struct venus_gbm_bo *vbo = (struct venus_gbm_bo *)bo;
    if (vbo->dmabuf_fd < 0)
        return -1;
    return fcntl(vbo->dmabuf_fd, F_DUPFD_CLOEXEC, 0);
}

static int venus_bo_get_planes(struct gbm_bo *bo) {
    (void)bo;
    return 1;
}

static union gbm_bo_handle venus_bo_get_handle(struct gbm_bo *bo, int plane) {
    union gbm_bo_handle h;
    memset(&h, 0, sizeof(h));
    if (plane == 0)
        h = bo->v0.handle;
    return h;
}

static int venus_bo_get_plane_fd(struct gbm_bo *bo, int plane) {
    if (plane != 0)
        return -1;
    return venus_bo_get_fd(bo);
}

static uint32_t venus_bo_get_stride(struct gbm_bo *bo, int plane) {
    struct venus_gbm_bo *vbo = (struct venus_gbm_bo *)bo;
    return plane == 0 ? vbo->stride : 0;
}

static uint32_t venus_bo_get_offset(struct gbm_bo *bo, int plane) {
    struct venus_gbm_bo *vbo = (struct venus_gbm_bo *)bo;
    return plane == 0 ? vbo->offset : 0;
}

static uint64_t venus_bo_get_modifier(struct gbm_bo *bo) {
    struct venus_gbm_bo *vbo = (struct venus_gbm_bo *)bo;
    return vbo->modifier;
}

static struct gbm_surface *venus_surface_create(struct gbm_device *gbm,
                                                uint32_t w, uint32_t h,
                                                uint32_t fmt, uint32_t flags,
                                                const uint64_t *mods, unsigned count) {
    (void)gbm; (void)w; (void)h; (void)fmt; (void)flags; (void)mods; (void)count;
    errno = ENOSYS;
    return NULL;
}

static struct gbm_bo *venus_surface_lock(struct gbm_surface *s) { (void)s; return NULL; }
static void venus_surface_release(struct gbm_surface *s, struct gbm_bo *b) { (void)s; (void)b; }
static int venus_surface_has_free(struct gbm_surface *s) { (void)s; return 0; }
static void venus_surface_destroy(struct gbm_surface *s) { (void)s; }

static struct gbm_device *venus_create_device(int fd, uint32_t gbm_backend_version) {
    struct venus_gbm_device *vdev = calloc(1, sizeof(*vdev));
    if (!vdev)
        return NULL;
    pthread_mutex_init(&vdev->lock, NULL);
    vdev->base.v0.backend_version = gbm_backend_version;
    vdev->base.v0.fd = fd;
    vdev->base.v0.name = "venus";
    vdev->base.v0.destroy = venus_destroy;
    vdev->base.v0.is_format_supported = venus_is_format_supported;
    vdev->base.v0.get_format_modifier_plane_count = venus_get_format_modifier_plane_count;
    vdev->base.v0.bo_create = venus_bo_create;
    vdev->base.v0.bo_import = venus_bo_import;
    vdev->base.v0.bo_map = venus_bo_map;
    vdev->base.v0.bo_unmap = venus_bo_unmap;
    vdev->base.v0.bo_write = venus_bo_write;
    vdev->base.v0.bo_get_fd = venus_bo_get_fd;
    vdev->base.v0.bo_get_planes = venus_bo_get_planes;
    vdev->base.v0.bo_get_handle = venus_bo_get_handle;
    vdev->base.v0.bo_get_plane_fd = venus_bo_get_plane_fd;
    vdev->base.v0.bo_get_stride = venus_bo_get_stride;
    vdev->base.v0.bo_get_offset = venus_bo_get_offset;
    vdev->base.v0.bo_get_modifier = venus_bo_get_modifier;
    vdev->base.v0.bo_destroy = venus_bo_destroy;
    vdev->base.v0.surface_create = venus_surface_create;
    vdev->base.v0.surface_lock_front_buffer = venus_surface_lock;
    vdev->base.v0.surface_release_buffer = venus_surface_release;
    vdev->base.v0.surface_has_free_buffers = venus_surface_has_free;
    vdev->base.v0.surface_destroy = venus_surface_destroy;
    /* Initialize Vulkan eagerly before callers such as Chromium engage seccomp. */
    if (ensure_vk(vdev) != 0) {
        venus_destroy(&vdev->base);
        return NULL;
    }
    return &vdev->base;
}

static const struct gbm_backend k_venus_backend = {
    .v0 = {
        .backend_version = GBM_BACKEND_ABI_VERSION,
        .backend_name = "venus",
        .create_device = venus_create_device,
    },
};

__attribute__((visibility("default")))
const struct gbm_backend *gbmint_get_backend(const struct gbm_core *gbm_core) {
    g_core = gbm_core;
    return &k_venus_backend;
}
