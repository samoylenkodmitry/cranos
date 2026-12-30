// Pure-Vulkan Wayland compositor and CranOS hypercall display/input bridge.
// Serves wl_compositor, wl_subcompositor, wl_shm, wl_output, wl_seat (pointer +
// XKB keyboard), wl_data_device_manager, xdg_wm_base (toplevel + popup),
// wp_viewporter, and zwp_linux_dmabuf_v1 (v4, dynamic Vulkan DRM modifiers).
//
// Queries vkGetPhysicalDeviceFormatProperties2 to advertise and import client
// dmabuf buffers directly via Vulkan (libvulkan_virtio.so under Venus or host
// Vulkan) using VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT, composites toplevels,
// subsurfaces, and popups into a guest-RAM XRGB8888 canvas, and presents to
// CranOS via vmmcall (0xc4a00008 / 0xc4a00004) while polling CranOS input
// (0xc4a00002) when --hypercall is enabled.
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/input-event-codes.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/timerfd.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <wayland-server-core.h>
#include <wayland-server-protocol.h>
#include <xkbcommon/xkbcommon.h>

#include "linux-dmabuf-v1-server-protocol.h"
#include "fractional-scale-v1-server-protocol.h"
#include "viewporter-server-protocol.h"
#include "xdg-decoration-unstable-v1-server-protocol.h"
#include "xdg-shell-server-protocol.h"
#include "cranos_wm_v2.h"
#include "frame_probe.h"
#include "idle_wait.h"
#include "desktop_mirror.h"
#include "keyboard_event.h"
#include "clipboard_wire.h"
#include "open_inbox.h"
#include "wl_startup.h"
#include "wl_timing.h"
#include "wl_late_buffer.h"
#include "session_end.h"
#include "venus_output.h"

#define DRM_FORMAT_XRGB8888 0x34325258U
#define DRM_FORMAT_ARGB8888 0x34325241U
#define DRM_FORMAT_XBGR8888 0x34324258U
#define DRM_FORMAT_ABGR8888 0x34324241U
#define DRM_FORMAT_MOD_LINEAR 0ULL
#define DRM_FORMAT_MOD_INVALID 0x00ffffffffffffffULL

#define HC_CLOCK 0xc4a00005ULL
#define CLOCK_ASKS_LOOK 2
#define CLOCK_ASKS_SCALE 3
#define SCALE_ONE 120
#include "wine_registry_sync.h"
#define MAX_CANVAS_W 1920
#define MAX_CANVAS_H 1080
/* The desktop accepts a picture of this size for one window (`MAX_SURFACE_W` in cranos-runtime). */
#define MAX_PICTURE_W 3840
#define MAX_PICTURE_H 2160
// A program with whole scales only draws with 2 for a screen with 1.75. Its picture gets smaller here.
#define MAX_BUFFER_W (MAX_PICTURE_W + MAX_PICTURE_W / 4)
#define MAX_BUFFER_H (MAX_PICTURE_H + MAX_PICTURE_H / 4)
#define MAX_FRAME_CBS 16

#define HC_POLL_EVENT 0xc4a00002ULL
#define HC_PRESENT_RGBA 0xc4a00004ULL
#define HC_PRESENT_XRGB 0xc4a00008ULL
#define HC_VENUS_PRESENT 0xc4a0000dULL
#define HC_SURFACE_META 0xc4a00021ULL
#define SURFACE_META_START_MOVE 2ULL
// Each window comes back once after the start from saved memory. An older desktop ignores the flag.
#define SURFACE_META_RESTORES 16ULL

struct dmabuf_format_entry {
    uint32_t format;
    uint32_t pad;
    uint64_t modifier;
};

struct transfer_buffer {
    VkBuffer buf;
    VkDeviceMemory mem;
    void *ptr;
    VkDeviceSize size;
    int coherent;
};

struct vk_state {
    struct venus_output output;
    int enabled;
    int initialized;
    int lost;
    int detached;
    VkInstance instance;
    VkPhysicalDevice phys;
    VkDevice device;
    uint32_t queue_family;
    VkQueue queue;
    VkCommandPool cmd_pool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkQueryPool timestamps;
    PFN_vkGetCalibratedTimestampsEXT calibrate;
    float timestamp_period;
    VkPhysicalDeviceMemoryProperties mem_props;
    PFN_vkGetMemoryFdPropertiesKHR get_fd_props;
    PFN_vkGetImageMemoryRequirements2 get_img_mem_req2;
    struct transfer_buffer staging, retained;
    struct surface_state *retained_owner;
    uint32_t retained_format;
    int direct;
    int scalar_readback;
};

struct dmabuf_params {
    struct server_state *server;
    int fd;
    uint32_t offset;
    uint32_t stride;
    uint64_t modifier;
    int has_plane0;
    int invalid;
    int used;
};

struct dmabuf_buffer {
    struct server_state *server;
    int sync_fd;
    int32_t width;
    int32_t height;
    uint32_t format;
    uint32_t offset;
    uint32_t stride;
    uint64_t modifier;
    VkImage image;
    VkDeviceMemory memory;
    int imported;
    struct wl_resource *resource;
    unsigned readers;
    struct wl_list link;
};

struct seat_resource {
    struct wl_resource *res;
    struct wl_list link;
};

struct region_state {
    int has_rect;
};

struct positioner_state {
    int32_t width;
    int32_t height;
    int has_rect;
    uint32_t anchor, gravity, adjustment;
    int32_t anchor_x;
    int32_t anchor_y;
    int32_t anchor_w;
    int32_t anchor_h;
    int32_t offset_x;
    int32_t offset_y;
};

struct launch_socket {
    struct server_state *server;
    uint32_t launch_id;
    int listen_fd;
    struct wl_event_source *src;
    char path[160];
    struct wl_list link;
};

struct client_launch {
    struct wl_client *client;
    uint32_t launch_id;
    struct wl_listener destroy_listener;
    struct wl_list link;
};

struct surface_state {
    struct server_state *server;
    struct wl_resource *resource;
    struct wl_list all_link;

    /* Wire ABI v2 per-window identity, geometry, and composited buffer. */
    uint32_t local_win_id;
    uint64_t host_token;
    uint64_t commit_seq;
    uint32_t v2_launch_id;
    int v2_mapped;
    int is_activated;
    int is_maximized;
    int wants_maximized; /* the last request of the program, or the state from the desktop */
    int is_fullscreen;
    int wants_fullscreen;
    int is_resizing;
    int popup_grab;
    int32_t geom_w, geom_h, pending_geom_w, pending_geom_h;
    int has_geom, pending_has_geom;
    int32_t target_w, target_h;
    /* Number of the last size request, and the serial of its first configure. An acknowledged
     * number stays with the commit, and each present names the number of its picture. */
    uint32_t request, request_serial, acked, queued_answer, answered;
    uint32_t ping; /* The program of this window has not answered this question. 0: no question. */
    int32_t shown_w, shown_h; /* Size of the last picture. */
    int32_t place_x, place_y; /* Place of the window in the work area of the desktop. */
    int32_t min_w, min_h, max_w, max_h;
    struct surface_state *toplevel_parent;
    char title[64];
    char app_id[48];
    uint32_t *win_pixels;
    size_t win_pixels_cap;

    // At most one unsubmitted dma-buf. Only ready surfaces join the FIFO.
    struct late_buffer late;
    struct dmabuf_buffer *queued;
    struct wl_list ready_link;
    uint64_t wait_start;
    int latched;
    struct wl_resource *pending_buffer;
    struct wl_listener pending_destroy;
    int has_pending_buffer;
    int pending_input_empty;
    int input_empty;
    int32_t pending_scale;
    int32_t scale;

    struct wl_resource *frame_cbs[MAX_FRAME_CBS];
    struct wl_listener frame_destroy[MAX_FRAME_CBS];

    struct wl_resource *xdg_surface;
    struct wl_resource *xdg_toplevel;
    struct wl_resource *xdg_dialog;
    int is_modal;
    struct wl_resource *xdg_popup;
    struct surface_state *popup_parent;
    int32_t geom_x, geom_y, pending_geom_x, pending_geom_y;
    int32_t popup_rel_x, popup_rel_y; // Configure relative to the parent's window.
    int32_t popup_x; // Surface origin on the canvas, including decoration margins.
    int32_t popup_y;
    int32_t popup_w;
    int32_t popup_h;
    int configured; // The program has its first size. A surface that comes back needs a new one.

    struct wl_resource *subsurface;
    struct surface_state *parent;
    struct wl_list children;
    struct wl_list sub_link;
    int32_t sub_x;
    int32_t sub_y;
    int32_t pending_sub_x;
    int32_t pending_sub_y;
    int sub_sync;

    struct wl_resource *viewport;
    struct wl_resource *fractional;
    int entered; // The program knows the screen of this surface.
    int32_t pending_vp_w;
    int32_t pending_vp_h;
    int32_t vp_w;
    int32_t vp_h;

    uint32_t *pixels;
    int32_t buf_w;
    int32_t buf_h;
    int has_alpha;
    int mapped;
    enum { MAP_UNCHANGED, MAP_SHOW, MAP_HIDE } pending_map;
    int is_cursor;
};

// One command buffer, staging allocation and fence belong to this transfer.
// The image survives both wl_buffer destruction and a cancelled surface.
struct readback {
    struct surface_state *surface;
    struct dmabuf_buffer *buffer;
    uint64_t start, submitted, due, commit, observed;
    uint32_t answer; // Size request that the commit of this buffer answers.
    struct poll_history history;
    int latched, expired;
};

struct server_state {
    struct wl_display *display;
    struct wl_event_source *input_timer;
    int32_t width;
    int32_t height;
    int32_t scale; // Pixels of the screen for one point, times SCALE_ONE.
    int32_t work_w, work_h; // Work area of the desktop. 0 before the first window has its place.
    const char *drm_path;
    dev_t drm_rdev;
    struct dmabuf_format_entry format_entries[128];
    int blit_source[128], blit_target;
    int format_table_fd;
    uint32_t format_table_size;
    uint16_t format_count;
    uint32_t serial;

    int hypercall;
    int wm_v2;
    bool ending;
    bool pinged; /* The desktop waits for the answers of all programs. */
    int disable_wm_v2;
    uint32_t next_local_win_id;
    int ctl_fd;
    struct wl_event_source *ctl_src;
    char ctl_buf[256];
    size_t ctl_len;
    struct wl_list launch_sockets;
    struct wl_list client_launches;
    int native_xrgb;
    int verbose;
    const char *dump_path;
    struct timing_log timing;
    const char *event_fifo_path;
    int event_fifo_fd;
    struct wl_event_source *event_fifo_src;
    unsigned char event_partial[8];
    size_t event_partial_len;
    const char *clipboard_path;
    int clip_fd;
    struct wl_event_source *clip_src;
    unsigned char *clip_buf;
    size_t clip_len;
    size_t clip_cap;
    struct wl_resource *clip_source;
    struct wl_listener clip_source_destroy;
    struct clip_bundle clip_capture;
    unsigned clip_capture_idx;
    struct clip_bundle host_clip;
    struct wl_list data_devices;
    uint64_t frame_count;
    uint64_t last_activity_ns;
    uint64_t last_commit_ns;
    uint64_t inbox_ms;
    struct frame_probe probe;
    struct desktop_mirror mirror;
    int canvas_pending;

    struct vk_state vk;
    struct readback transfer;
    struct wl_event_source *fence_timer;
    int fence_timer_fd;
    struct wl_list ready;

    uint32_t *canvas;
    uint32_t *rgba_scratch;
    size_t canvas_pixels;
    int started;
    int shutting_down;

    struct wl_list surfaces;
    struct wl_list dmabufs;
    struct wl_list outputs;
    struct wl_list pointers;
    struct wl_list keyboards;
    int first_present_written;
    struct wl_event_source *sighup_src;
    struct wl_event_source *sigusr1_src;
    struct wl_event_source *sigusr2_src;

    struct surface_state *focused_surface;
    struct surface_state *pointer_surface;
    int32_t pointer_x;
    int32_t pointer_y;
    uint32_t pressed_buttons;
    uint32_t button_window_id;
    unsigned char pressed_keys[256];
    int seat_focused;
    int last_meta_wins;
    int switch_windows;
    int switch_alt;
    int switch_tab;

    struct xkb_context *xkb_ctx;
    struct xkb_keymap *xkb_keymap;
    struct xkb_state *xkb_state;
    int keymap_fd;
    uint32_t keymap_size;
    bool no_keyboard; // CRANOS_WL_KEYBOARD=0: the keys do not come through this server.
    char layouts[12]; // xkb names of the groups in the keymap.
    uint32_t mods_depressed;
    uint32_t mods_latched;
    uint32_t mods_locked;
    uint32_t mods_group;
};

static struct wl_display *g_display = NULL;

static void take_card(struct server_state *srv);

static void on_signal(int sig) {
    (void)sig;
    if (g_display)
        wl_display_terminate(g_display);
}

static uint32_t now_msec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint32_t)((uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL);
}

#if defined(CRANOS_TEST_VMMCALL)
static uint64_t cranos_vmmcall(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride);
static uint64_t cranos_vmmcall_poll_v2(uint64_t *out_rdx, uint64_t *out_r8,
                                       uint64_t *out_r9, uint64_t *out_r10);
#elif defined(__x86_64__)
static uint64_t cranos_vmmcall(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(ptr), "c"(dims), "d"(stride) : "memory");
    return op;
}

static uint64_t cranos_vmmcall_poll_v2(uint64_t *out_rdx, uint64_t *out_r8,
                                       uint64_t *out_r9, uint64_t *out_r10) {
    uint64_t rax = CRANOS_HC_WINDOW_POLL_V2;
    uint64_t rdx = 0;
    register uint64_t r8 __asm__("r8") = 0;
    register uint64_t r9 __asm__("r9") = 0;
    register uint64_t r10 __asm__("r10") = 0;
    __asm__ volatile("vmmcall"
                     : "+a"(rax), "=d"(rdx), "+r"(r8), "+r"(r9), "+r"(r10)
                     :
                     : "memory");
    if (out_rdx) *out_rdx = rdx;
    if (out_r8)  *out_r8  = r8;
    if (out_r9)  *out_r9  = r9;
    if (out_r10) *out_r10 = r10;
    return rax;
}
#else
static uint64_t cranos_vmmcall(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)op; (void)ptr; (void)dims; (void)stride;
    return ~0ULL;
}

static uint64_t cranos_vmmcall_poll_v2(uint64_t *out_rdx, uint64_t *out_r8,
                                       uint64_t *out_r9, uint64_t *out_r10) {
    if (out_rdx) *out_rdx = 0;
    if (out_r8)  *out_r8  = 0;
    if (out_r9)  *out_r9  = 0;
    if (out_r10) *out_r10 = 0;
    return 0;
}
#endif

static void destroy_resource_cb(struct wl_client *client, struct wl_resource *res) {
    (void)client;
    wl_resource_destroy(res);
}

static int drm_format_to_vk(uint32_t fmt, VkFormat *out_fmt, int *out_swap_rb, int *out_alpha) {
    switch (fmt) {
    case DRM_FORMAT_XRGB8888:
        *out_fmt = VK_FORMAT_B8G8R8A8_UNORM;
        *out_swap_rb = 0;
        *out_alpha = 0;
        return 0;
    case DRM_FORMAT_ARGB8888:
        *out_fmt = VK_FORMAT_B8G8R8A8_UNORM;
        *out_swap_rb = 0;
        *out_alpha = 1;
        return 0;
    case DRM_FORMAT_XBGR8888:
        *out_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        *out_swap_rb = 1;
        *out_alpha = 0;
        return 0;
    case DRM_FORMAT_ABGR8888:
        *out_fmt = VK_FORMAT_R8G8B8A8_UNORM;
        *out_swap_rb = 1;
        *out_alpha = 1;
        return 0;
    default:
        return -1;
    }
}

/* ---- Vulkan dmabuf reader ---- */

static uint32_t vk_find_mem_type(const VkPhysicalDeviceMemoryProperties *props,
                                 uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < props->memoryTypeCount; ++i) {
        if ((bits & (1U << i)) && (props->memoryTypes[i].propertyFlags & req) == req)
            return i;
    }
    return UINT32_MAX;
}

static void release_transfer(VkDevice device, struct transfer_buffer *b) {
    if (b->ptr)
        vkUnmapMemory(device, b->mem);
    if (b->buf)
        vkDestroyBuffer(device, b->buf, NULL);
    if (b->mem)
        vkFreeMemory(device, b->mem, NULL);
    *b = (struct transfer_buffer){0};
}

static int vk_ensure_staging(struct server_state *srv, VkDeviceSize needed) {
    struct vk_state *vk = &srv->vk;
    if (vk->staging.buf && vk->staging.size >= needed)
        return 0;

    release_transfer(vk->device, &vk->staging);

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = needed,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(vk->device, &bci, NULL, &vk->staging.buf) != VK_SUCCESS) {
        vk->staging.buf = VK_NULL_HANDLE;
        return -1;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk->device, vk->staging.buf, &req);

    uint32_t idx = vk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                    VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    int coherent = 1;
    if (idx == UINT32_MAX) {
        idx = vk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (idx == UINT32_MAX) {
        coherent = 0;
        idx = vk_find_mem_type(&vk->mem_props, req.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (idx == UINT32_MAX) {
        vkDestroyBuffer(vk->device, vk->staging.buf, NULL);
        vk->staging.buf = VK_NULL_HANDLE;
        return -1;
    }

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = idx,
    };
    if (vkAllocateMemory(vk->device, &mai, NULL, &vk->staging.mem) != VK_SUCCESS) {
        vk->staging.mem = VK_NULL_HANDLE;
        vkDestroyBuffer(vk->device, vk->staging.buf, NULL);
        vk->staging.buf = VK_NULL_HANDLE;
        return -1;
    }
    if (vkBindBufferMemory(vk->device, vk->staging.buf, vk->staging.mem, 0) != VK_SUCCESS ||
        vkMapMemory(vk->device, vk->staging.mem, 0, req.size, 0, &vk->staging.ptr) != VK_SUCCESS) {
        vkDestroyBuffer(vk->device, vk->staging.buf, NULL);
        vkFreeMemory(vk->device, vk->staging.mem, NULL);
        vk->staging.mem = VK_NULL_HANDLE;
        vk->staging.buf = VK_NULL_HANDLE;
        vk->staging.ptr = NULL;
        return -1;
    }

    vk->staging.size = needed;
    vk->scalar_readback = getenv("CRANOS_WL_SCALAR_READBACK") != NULL;
    vk->staging.coherent = coherent;
    return 0;
}

static void vk_cleanup(struct vk_state *vk);

static int vk_init(struct server_state *srv) {
    struct vk_state *vk = &srv->vk;
    if (!vk->enabled)
        return 0;
    if (vk->initialized)
        return 0;

    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "wl_headless",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_2,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    const char *venus = getenv("CRANOS_VENUS");
    VkResult res = open_instance(vkCreateInstance, &ici, venus && !strcmp(venus, "1"), &vk->instance);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "wl_headless: vkCreateInstance failed (%d)\n", res);
        return -1;
    }

    uint32_t dev_count = 0;
    if (vkEnumeratePhysicalDevices(vk->instance, &dev_count, NULL) != VK_SUCCESS || dev_count == 0) {
        fprintf(stderr, "wl_headless: no Vulkan physical devices found\n");
        goto fail;
    }
    VkPhysicalDevice devs[16];
    if (dev_count > 16)
        dev_count = 16;
    if (vkEnumeratePhysicalDevices(vk->instance, &dev_count, devs) != VK_SUCCESS || dev_count == 0)
        goto fail;
    vk->phys = devs[0];

    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(vk->phys, &props);
    if (srv->verbose) {
        fprintf(stderr, "wl_headless: Vulkan device: %s (api %u.%u.%u)\n",
                props.deviceName,
                VK_VERSION_MAJOR(props.apiVersion),
                VK_VERSION_MINOR(props.apiVersion),
                VK_VERSION_PATCH(props.apiVersion));
    }

    uint32_t qcount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &qcount, NULL);
    if (qcount == 0)
        goto fail;
    VkQueueFamilyProperties qprops[32];
    if (qcount > 32)
        qcount = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &qcount, qprops);

    vk->queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < qcount; ++i) {
        if (qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            vk->queue_family = i;
            break;
        }
    }
    if (vk->queue_family == UINT32_MAX) {
        for (uint32_t i = 0; i < qcount; ++i) {
            if (qprops[i].queueFlags & VK_QUEUE_TRANSFER_BIT) {
                vk->queue_family = i;
                break;
            }
        }
    }
    if (vk->queue_family == UINT32_MAX) {
        fprintf(stderr, "wl_headless: no transfer/graphics queue family\n");
        goto fail;
    }

    if (!(qprops[vk->queue_family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
        output_disable(&vk->output);

    // Only the disposable latency run requests this extension. Keep production
    // and shared sessions independent of query support and readback overhead.
    int measure = srv->timing.fd >= 0 && getenv("CRANOS_WL_GPU_TIMING");
    if (measure) {
        PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT domains =
            (PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT)
                vkGetInstanceProcAddr(vk->instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT");
        VkTimeDomainEXT list[16];
        uint32_t n = 16;
        int gpu = 0, mono = 0;
        if (!domains || domains(vk->phys, &n, list) != VK_SUCCESS ||
            qprops[vk->queue_family].timestampValidBits != 64)
            goto fail;
        for (uint32_t i = 0; i < n; i++) {
            gpu |= list[i] == VK_TIME_DOMAIN_DEVICE_EXT;
            mono |= list[i] == VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT;
        }
        if (!gpu || !mono)
            goto fail;
        vk->timestamp_period = props.limits.timestampPeriod;
    }
    static const char *const k_exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
        VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME,
    };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = vk->queue_family,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = (uint32_t)(sizeof(k_exts) / sizeof(k_exts[0])) - !measure,
        .ppEnabledExtensionNames = k_exts,
    };
    res = vkCreateDevice(vk->phys, &dci, NULL, &vk->device);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "wl_headless: vkCreateDevice failed (%d)\n", res);
        goto fail;
    }

    if (measure) {
        vk->calibrate = (PFN_vkGetCalibratedTimestampsEXT)
            vkGetDeviceProcAddr(vk->device, "vkGetCalibratedTimestampsEXT");
        VkQueryPoolCreateInfo pool = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2,
        };
        if (!vk->calibrate || vkCreateQueryPool(vk->device, &pool, NULL, &vk->timestamps) != VK_SUCCESS)
            goto fail;
    }
    vkGetDeviceQueue(vk->device, vk->queue_family, 0, &vk->queue);
    vkGetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);
    vk->get_fd_props = (PFN_vkGetMemoryFdPropertiesKHR)
        vkGetDeviceProcAddr(vk->device, "vkGetMemoryFdPropertiesKHR");
    vk->get_img_mem_req2 = (PFN_vkGetImageMemoryRequirements2)
        vkGetDeviceProcAddr(vk->device, "vkGetImageMemoryRequirements2");
    if (!vk->get_fd_props) {
        fprintf(stderr, "wl_headless: missing vkGetMemoryFdPropertiesKHR\n");
        goto fail;
    }

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = vk->queue_family,
    };
    if (vkCreateCommandPool(vk->device, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS)
        goto fail;

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = vk->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(vk->device, &cbai, &vk->cmd) != VK_SUCCESS)
        goto fail;

    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    };
    if (vkCreateFence(vk->device, &fci, NULL, &vk->fence) != VK_SUCCESS)
        goto fail;

    if (vk_ensure_staging(srv, (VkDeviceSize)srv->width * (VkDeviceSize)srv->height * 4ULL) != 0) {
        fprintf(stderr, "wl_headless: failed to allocate staging buffer\n");
        goto fail;
    }

    vk->initialized = 1;
    return 0;

fail:
    vk_cleanup(vk);
    vk->enabled = 1;
    return -1;
}

static void vk_cleanup(struct vk_state *vk) {
    output_cleanup(&vk->output, vk->device);
    release_transfer(vk->device, &vk->staging);
    release_transfer(vk->device, &vk->retained);
    if (vk->timestamps)
        vkDestroyQueryPool(vk->device, vk->timestamps, NULL);
    if (vk->fence)
        vkDestroyFence(vk->device, vk->fence, NULL);
    if (vk->cmd_pool)
        vkDestroyCommandPool(vk->device, vk->cmd_pool, NULL);
    if (vk->device)
        vkDestroyDevice(vk->device, NULL);
    if (vk->instance)
        vkDestroyInstance(vk->instance, NULL);
    memset(vk, 0, sizeof(*vk));
}

static int vk_import_dmabuf(struct server_state *srv, struct dmabuf_buffer *db, int *fd_inout) {
    struct vk_state *vk = &srv->vk;
    if (!vk->enabled) {
        if (*fd_inout >= 0) {
            close(*fd_inout);
            *fd_inout = -1;
        }
        return 0;
    }
    if (vk->lost || vk->detached)
        return -1;
    if (!vk->initialized && vk_init(srv) != 0)
        return -1;

    VkFormat vk_fmt;
    int swap_rb = 0, has_alpha = 0;
    if (drm_format_to_vk(db->format, &vk_fmt, &swap_rb, &has_alpha) != 0) {
        fprintf(stderr, "wl_headless: unsupported dmabuf format 0x%x\n", db->format);
        return -1;
    }
    if (db->width <= 0 || db->height <= 0 || db->width > MAX_BUFFER_W || db->height > MAX_BUFFER_H) {
        fprintf(stderr, "wl_headless: invalid dmabuf dims %dx%d\n", db->width, db->height);
        return -1;
    }
    uint64_t use_mod = (db->modifier == DRM_FORMAT_MOD_INVALID) ? DRM_FORMAT_MOD_LINEAR : db->modifier;

    int fd = *fd_inout;
    if (fd < 0)
        return -1;

    /* Duplicate FD for mandatory implicit kernel dma-buf fence wait via poll(POLLIN). */
    int sync_fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (sync_fd < 0) {
        fprintf(stderr, "wl_headless: dup(dmabuf sync_fd) failed: %s\n", strerror(errno));
        return -1;
    }

    VkSubresourceLayout plane = {
        .offset = db->offset,
        .size = 0,
        .rowPitch = db->stride,
        .arrayPitch = 0,
        .depthPitch = 0,
    };
    VkExternalMemoryImageCreateInfo ext_info = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
        .pNext = &ext_info,
        .drmFormatModifier = use_mod,
        .drmFormatModifierPlaneCount = 1,
        .pPlaneLayouts = &plane,
    };
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .pNext = &mod_info,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = vk_fmt,
        .extent = { (uint32_t)db->width, (uint32_t)db->height, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult res = vkCreateImage(vk->device, &ici, NULL, &db->image);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "wl_headless: vkCreateImage(dmabuf %dx%d pitch=%u) failed (%d)\n",
                db->width, db->height, db->stride, res);
        if (sync_fd >= 0)
            close(sync_fd);
        return -1;
    }

    VkMemoryRequirements mem_req;
    int need_dedicated = 1;
    if (vk->get_img_mem_req2) {
        VkMemoryDedicatedRequirements ded_req = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS,
        };
        VkMemoryRequirements2 req2 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
            .pNext = &ded_req,
        };
        VkImageMemoryRequirementsInfo2 info2 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
            .image = db->image,
        };
        vk->get_img_mem_req2(vk->device, &info2, &req2);
        mem_req = req2.memoryRequirements;
        need_dedicated = ded_req.prefersDedicatedAllocation || ded_req.requiresDedicatedAllocation;
    } else {
        vkGetImageMemoryRequirements(vk->device, db->image, &mem_req);
    }

    VkMemoryFdPropertiesKHR fd_props = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
    };
    res = vk->get_fd_props(vk->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &fd_props);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "wl_headless: vkGetMemoryFdPropertiesKHR failed (%d)\n", res);
        vkDestroyImage(vk->device, db->image, NULL);
        db->image = VK_NULL_HANDLE;
        if (sync_fd >= 0)
            close(sync_fd);
        return -1;
    }

    uint32_t mask = mem_req.memoryTypeBits & fd_props.memoryTypeBits;
    uint32_t mem_type = vk_find_mem_type(&vk->mem_props, mask, 0);
    if (mem_type == UINT32_MAX) {
        fprintf(stderr, "wl_headless: no compatible memory type (req=0x%x fd=0x%x)\n",
                mem_req.memoryTypeBits, fd_props.memoryTypeBits);
        vkDestroyImage(vk->device, db->image, NULL);
        db->image = VK_NULL_HANDLE;
        if (sync_fd >= 0)
            close(sync_fd);
        return -1;
    }

    VkMemoryDedicatedAllocateInfo ded_alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
        .image = db->image,
    };
    VkImportMemoryFdInfoKHR import_info = {
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = need_dedicated ? &ded_alloc : NULL,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = fd,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = mem_req.size,
        .memoryTypeIndex = mem_type,
    };
    res = vkAllocateMemory(vk->device, &mai, NULL, &db->memory);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "wl_headless: vkAllocateMemory(import dmabuf) failed (%d)\n", res);
        vkDestroyImage(vk->device, db->image, NULL);
        db->image = VK_NULL_HANDLE;
        if (sync_fd >= 0)
            close(sync_fd);
        return -1;
    }
    /* Vulkan takes ownership of fd strictly on VK_SUCCESS. */
    *fd_inout = -1;

    res = vkBindImageMemory(vk->device, db->image, db->memory, 0);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "wl_headless: vkBindImageMemory failed (%d)\n", res);
        vkFreeMemory(vk->device, db->memory, NULL);
        vkDestroyImage(vk->device, db->image, NULL);
        db->memory = VK_NULL_HANDLE;
        db->image = VK_NULL_HANDLE;
        if (sync_fd >= 0)
            close(sync_fd);
        return -1;
    }

    db->sync_fd = sync_fd;
    db->imported = 1;
    if (srv->verbose) {
        fprintf(stderr, "wl_headless: imported dmabuf %dx%d fmt=0x%x mod=0x%llx off=%u pitch=%u\n",
                db->width, db->height, db->format, (unsigned long long)db->modifier,
                db->offset, db->stride);
    }
    return 0;
}

static enum outcome buffer_status(int fd) {
    struct pollfd pfd = { .fd = fd, .events = POLLIN };
    int r;
    do {
        r = poll(&pfd, 1, 0);
    } while (r < 0 && errno == EINTR);
    if (!r)
        return EXPIRED;
    return r > 0 && pfd.revents == POLLIN ? FINISHED : FAILED;
}

static uint64_t vk_readback_fence_timeout_ns(void) {
    const char *env = getenv("WL_HEADLESS_FENCE_TIMEOUT_NS");
    if (env && *env) {
        char *end = NULL;
        unsigned long long v = strtoull(env, &end, 10);
        if (end && *end == '\0')
            return (uint64_t)v;
    }
    return 2000000000ULL;
}

static int vk_readback_sync_timeout_ms(void) {
    const char *env = getenv("WL_HEADLESS_SYNC_TIMEOUT_MS");
    if (env && *env) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end && *end == '\0' && v >= 0 && v <= 60000)
            return (int)v;
    }
    return 500;
}

static int submit_readback(struct server_state *srv, struct dmabuf_buffer *db) {
    struct vk_state *vk = &srv->vk;
    vk->output.recorded = NULL;
    VkDeviceSize byte_size = (VkDeviceSize)db->width * (VkDeviceSize)db->height * 4ULL;
    VkDeviceSize sample_bytes = vk->output.probe ? OUTPUT_SAMPLE_BYTES : 0;
    if (vk_ensure_staging(srv, byte_size + sample_bytes) != 0)
        return -1;

    if (vkResetCommandBuffer(vk->cmd, 0) != VK_SUCCESS)
        return -1;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    if (vkBeginCommandBuffer(vk->cmd, &bi) != VK_SUCCESS)
        return -1;

    if (vk->timestamps) {
        vkCmdResetQueryPool(vk->cmd, vk->timestamps, 0, 2);
        vkCmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk->timestamps, 0);
    }
    VkImageMemoryBarrier acquire = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL,
        .dstQueueFamilyIndex = vk->queue_family,
        .image = db->image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(vk->cmd,
                         VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &acquire);

    VkBufferImageCopy region = {
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageOffset = { 0, 0, 0 },
        .imageExtent = { (uint32_t)db->width, (uint32_t)db->height, 1 },
    };
    vkCmdCopyImageToBuffer(vk->cmd, db->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           vk->staging.buf, 1, &region);

    if (vk->output.enabled && srv->blit_target &&
        db->width <= srv->width && db->height <= srv->height) {
        uint64_t modifier = db->modifier == DRM_FORMAT_MOD_INVALID ? DRM_FORMAT_MOD_LINEAR : db->modifier;
        for (uint16_t i = 0; i < srv->format_count; i++) {
            if (srv->blit_source[i] && srv->format_entries[i].format == db->format &&
                srv->format_entries[i].modifier == modifier) {
                output_record(&vk->output, vk->device, vk->cmd, vk->queue_family,
                              db->image, db->width, db->height, srv->width, srv->height,
                              vk->staging.buf, byte_size, srv->switch_windows);
                break;
            }
        }
    }

    VkBufferMemoryBarrier host_bar = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = vk->staging.buf,
        .offset = 0,
        .size = byte_size + sample_bytes,
    };
    VkImageMemoryBarrier release = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
        .dstAccessMask = 0,
        .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
        .srcQueueFamilyIndex = vk->queue_family,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL,
        .image = db->image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(vk->cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                         0, 0, NULL, 1, &host_bar, 1, &release);

    if (vk->timestamps)
        vkCmdWriteTimestamp(vk->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk->timestamps, 1);
    if (vkEndCommandBuffer(vk->cmd) != VK_SUCCESS)
        return -1;

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &vk->cmd,
    };
    if (vkResetFences(vk->device, 1, &vk->fence) != VK_SUCCESS)
        return -1;
    uint64_t start = monotonic_ns();
    VkResult sub_res = vkQueueSubmit(vk->queue, 1, &si, vk->fence);
    uint64_t submitted = monotonic_ns();
    timing_record_phase(&srv->timing, SUBMISSION, start, submitted,
                        sub_res == VK_SUCCESS ? FINISHED : FAILED);
    if (sub_res != VK_SUCCESS) {
        timing_record_phase(&srv->timing, READBACK, start, submitted, FAILED);
        if (sub_res == VK_ERROR_DEVICE_LOST) {
            fprintf(stderr, "wl_headless: vkQueueSubmit device lost\n");
            vk->lost = 1;
        }
        return -1;
    }
    srv->transfer.start = start;
    srv->transfer.submitted = submitted;
    return 0;
}

#if defined(__x86_64__)
#include <smmintrin.h>

// Read a whole cache line before touching the next one. Consecutive
// MOVNTDQA loads can share the buffer for write-combining mappings.
__attribute__((target("sse4.1")))
static size_t read_lines(uint32_t *dst, const uint32_t *src, size_t count, int swap_rb, int alpha) {
    const __m128i opaque = _mm_set1_epi32(alpha ? 0 : (int)0xff000000U);
    const __m128i order = _mm_setr_epi8(2,1,0,3, 6,5,4,7, 10,9,8,11, 14,13,12,15);
    // The device wrote this allocation. Keep WC loads inside the
    // interval between the Vulkan fence and staging buffer reuse.
    _mm_mfence();
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m128i line[4];
        for (int k = 0; k < 4; ++k)
            line[k] = _mm_stream_load_si128((__m128i *)(src + i + k * 4));
        for (int k = 0; k < 4; ++k) {
            __m128i v = swap_rb ? _mm_shuffle_epi8(line[k], order) : line[k];
            _mm_storeu_si128((__m128i *)(dst + i + k * 4), _mm_or_si128(v, opaque));
        }
    }
    _mm_mfence();
    return i;
}
#endif

static int copy_readback(struct vk_state *vk, struct dmabuf_buffer *db,
                         uint32_t *dst_xrgb, int *out_has_alpha) {
    VkFormat fmt;
    int swap_rb, has_alpha;
    if (drm_format_to_vk(db->format, &fmt, &swap_rb, &has_alpha))
        return -1;
    *out_has_alpha = has_alpha;
    if (!vk->staging.coherent) {
        VkMappedMemoryRange rng = {
            .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
            .memory = vk->staging.mem,
            .offset = 0,
            .size = VK_WHOLE_SIZE,
        };
        if (vkInvalidateMappedMemoryRanges(vk->device, 1, &rng) != VK_SUCCESS)
            return -1;
    }

    size_t count = (size_t)db->width * (size_t)db->height;
    const uint32_t *src = (const uint32_t *)vk->staging.ptr;
#if defined(__x86_64__)
    if (!vk->scalar_readback && count >= 16 && !((uintptr_t)src & 63) &&
        __builtin_cpu_supports("sse4.1") && __builtin_cpu_supports("ssse3")) {
        size_t done = read_lines(dst_xrgb, src, count, swap_rb, has_alpha);
        count -= done;
        src += done;
        dst_xrgb += done;
    }
#endif
    if (!swap_rb) {
        if (has_alpha) {
            memcpy(dst_xrgb, src, count * 4);
        } else {
            for (size_t i = 0; i < count; ++i)
                dst_xrgb[i] = src[i] | 0xff000000U;
        }
    } else {
        for (size_t i = 0; i < count; ++i) {
            uint32_t p = src[i];
            uint32_t a = has_alpha ? (p & 0xff000000U) : 0xff000000U;
            dst_xrgb[i] = a | ((p & 0x000000ffU) << 16) | (p & 0x0000ff00U) | ((p >> 16) & 0x000000ffU);
        }
    }
    return 0;
}

/* ---- Canvas allocation, compositing, and presentation ---- */

static int ensure_canvas(struct server_state *srv, int32_t w, int32_t h) {
    if (w < 64)
        w = 64;
    if (h < 64)
        h = 64;
    if (w > MAX_CANVAS_W)
        w = MAX_CANVAS_W;
    if (h > MAX_CANVAS_H)
        h = MAX_CANVAS_H;
    struct frame_probe probe = {.events = srv->probe.events};
    if (probe_init(&probe, getenv("CRANOS_INPUT_PROBE"), w, h))
        return -1;
    size_t n = (size_t)w * (size_t)h;
    if (srv->canvas && srv->canvas_pixels >= n) {
        srv->probe = probe;
        srv->width = w;
        srv->height = h;
        return 0;
    }
    uint32_t *c = calloc(n, sizeof(uint32_t));
    if (!c)
        return -1;
    uint32_t *r = NULL;
    if (!srv->native_xrgb) {
        r = calloc(n, sizeof(uint32_t));
        if (!r) {
            free(c);
            return -1;
        }
    }
    free(srv->canvas);
    free(srv->rgba_scratch);
    srv->probe = probe;
    srv->canvas = c;
    srv->rgba_scratch = r;
    srv->canvas_pixels = n;
    srv->width = w;
    srv->height = h;
    return 0;
}

static void surface_effective_size(const struct surface_state *s, int32_t *out_w, int32_t *out_h) {
    if (s->vp_w > 0 && s->vp_h > 0) {
        *out_w = s->vp_w;
        *out_h = s->vp_h;
    } else {
        int32_t sc = s->scale > 0 ? s->scale : 1;
        *out_w = s->buf_w / sc;
        *out_h = s->buf_h / sc;
    }
}

static inline uint32_t blend_premul_xrgb(uint32_t dst, uint32_t src) {
    uint32_t a = src >> 24;
    if (a == 255)
        return src;
    if (a == 0)
        return dst;
    uint32_t inv = 255 - a;
    uint32_t sr = (src >> 16) & 0xff, sg = (src >> 8) & 0xff, sb = src & 0xff;
    uint32_t dr = (dst >> 16) & 0xff, dg = (dst >> 8) & 0xff, db = dst & 0xff;
    uint32_t r = sr + ((dr * inv + 127) / 255);
    uint32_t g = sg + ((dg * inv + 127) / 255);
    uint32_t b = sb + ((db * inv + 127) / 255);
    if (r > 255) r = 255;
    if (g > 255) g = 255;
    if (b > 255) b = 255;
    return 0xff000000U | (r << 16) | (g << 8) | b;
}

static void blit_surface(struct server_state *srv, const struct surface_state *s,
                         int32_t ox, int32_t oy, int opaque_override) {
    if (!s->mapped || !s->pixels || s->buf_w <= 0 || s->buf_h <= 0)
        return;
    int32_t dw, dh;
    surface_effective_size(s, &dw, &dh);
    if (dw <= 0 || dh <= 0)
        return;

    int32_t x0 = ox < 0 ? 0 : ox;
    int32_t y0 = oy < 0 ? 0 : oy;
    int32_t x1 = (int64_t)ox + dw > srv->width ? srv->width : ox + dw;
    int32_t y1 = (int64_t)oy + dh > srv->height ? srv->height : oy + dh;
    if (x0 >= x1 || y0 >= y1)
        return;

    int use_blend = s->has_alpha && !opaque_override;
    if (dw == s->buf_w && dh == s->buf_h) {
        size_t row_px = (size_t)(x1 - x0);
        int32_t sx0 = x0 - ox;
        for (int32_t y = y0; y < y1; ++y) {
            const uint32_t *src = s->pixels + (size_t)(y - oy) * (size_t)s->buf_w + (size_t)sx0;
            uint32_t *dst = srv->canvas + (size_t)y * (size_t)srv->width + (size_t)x0;
            if (!use_blend) {
                memcpy(dst, src, row_px * sizeof(uint32_t));
            } else {
                for (size_t i = 0; i < row_px; ++i)
                    dst[i] = blend_premul_xrgb(dst[i], src[i]);
            }
        }
        return;
    }

    for (int32_t y = y0; y < y1; ++y) {
        int32_t sy = (int32_t)(((int64_t)(y - oy) * s->buf_h) / dh);
        if (sy < 0) sy = 0;
        if (sy >= s->buf_h) sy = s->buf_h - 1;
        const uint32_t *src_row = s->pixels + (size_t)sy * (size_t)s->buf_w;
        uint32_t *dst_row = srv->canvas + (size_t)y * (size_t)srv->width;
        for (int32_t x = x0; x < x1; ++x) {
            int32_t sx = (int32_t)(((int64_t)(x - ox) * s->buf_w) / dw);
            if (sx < 0) sx = 0;
            if (sx >= s->buf_w) sx = s->buf_w - 1;
            uint32_t p = src_row[sx];
            dst_row[x] = use_blend ? blend_premul_xrgb(dst_row[x], p) : (p | 0xff000000U);
        }
    }
}

static int32_t coordinate(int64_t value) {
    return value > INT32_MAX ? INT32_MAX : value < INT32_MIN ? INT32_MIN : (int32_t)value;
}

static void composite_tree(struct server_state *srv, const struct surface_state *s,
                           int32_t ox, int32_t oy, int is_root) {
    blit_surface(srv, s, ox, oy, is_root);
    const struct surface_state *child;
    wl_list_for_each(child, &s->children, sub_link) {
        composite_tree(srv, child, coordinate((int64_t)ox + child->sub_x),
                       coordinate((int64_t)oy + child->sub_y), 0);
    }
}

static int write_ppm_dump(struct server_state *srv) {
    if (!srv->dump_path)
        return 0;
    char tmp[512];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", srv->dump_path);
    if (n <= 0 || (size_t)n >= sizeof(tmp))
        return 0;
    FILE *f = fopen(tmp, "wb");
    if (!f)
        return 0;
    fprintf(f, "P6\n%d %d\n255\n", srv->width, srv->height);
    size_t row_bytes = (size_t)srv->width * 3;
    unsigned char *row = malloc(row_bytes);
    int ok = row != NULL;
    if (ok) {
        for (int32_t y = 0; y < srv->height; ++y) {
            const uint32_t *src = srv->canvas + (size_t)y * (size_t)srv->width;
            for (int32_t x = 0; x < srv->width; ++x) {
                uint32_t p = src[x];
                row[x * 3 + 0] = (unsigned char)((p >> 16) & 0xff);
                row[x * 3 + 1] = (unsigned char)((p >> 8) & 0xff);
                row[x * 3 + 2] = (unsigned char)(p & 0xff);
            }
            if (fwrite(row, 1, row_bytes, f) != row_bytes) {
                ok = 0;
                break;
            }
        }
        free(row);
    }
    ok = !ferror(f) && ok;
    if (fclose(f) || !ok || rename(tmp, srv->dump_path)) {
        unlink(tmp);
        return 0;
    }
    return 1;
}

static struct surface_state *surface_root(struct surface_state *s) {
    while (s->parent)
        s = s->parent;
    return s;
}

// A client can put every pixel in a subsurface. An empty child alone
// must not take focus or become an Alt+Tab destination.
static int tree_mapped(const struct surface_state *s) {
    if (s->mapped)
        return 1;
    const struct surface_state *child;
    wl_list_for_each(child, &s->children, sub_link) {
        if (tree_mapped(child))
            return 1;
    }
    return 0;
}

static int window_ready(const struct surface_state *s) {
    return s && s->xdg_toplevel && tree_mapped(s);
}

// A shared guest uses one maximized toplevel at a time. A background
// client may keep rendering. Its popups must not intercept input.
static int popup_visible(const struct server_state *srv, const struct surface_state *s) {
    if (!s->xdg_popup || !s->mapped)
        return 0;
    if (!srv->switch_windows)
        return 1;
    if (!srv->focused_surface)
        return 0;
    if (s->popup_parent && s->popup_parent->xdg_toplevel)
        return s->popup_parent == srv->focused_surface;
    return wl_resource_get_client(s->resource) == wl_resource_get_client(srv->focused_surface->resource);
}

static void swap_transfers(struct vk_state *vk) {
    struct transfer_buffer tmp = vk->staging;
    vk->staging = vk->retained;
    vk->retained = tmp;
}

static int display_ready(struct server_state *srv) {
    return !srv->mirror.interval || mirror_ready(&srv->mirror, monotonic_ns());
}

static void display_presented(struct server_state *srv) {
    srv->canvas_pending = 0;
    if (srv->mirror.streaming)
        mirror_presented(&srv->mirror, monotonic_ns());
    ++srv->frame_count;
}

// Only an unchanged opaque cover may skip the CPU compositor. The first
// frame follows the regular path to establish focus and allocate fallback
// pixels. The last presented transfer remains immutable during the next one.
static int single_surface(struct surface_state *s, struct readback *job, int backdrop) {
    struct server_state *srv = s->server;
    struct dmabuf_buffer *db = job->buffer;
    int full = db->width == srv->width && db->height == srv->height;
    if ((!full && !backdrop) || !s->mapped || !s->pixels || s->is_cursor || s->xdg_popup ||
        !wl_list_empty(&s->children) ||
        s->buf_w != db->width || s->buf_h != db->height)
        return 0;
    int32_t dw, dh;
    surface_effective_size(s, &dw, &dh);
    if (dw != db->width || dh != db->height || dw > srv->width || dh > srv->height)
        return 0;
    VkFormat fmt;
    int swap, alpha;
    if (drm_format_to_vk(db->format, &fmt, &swap, &alpha))
        return 0;
    if (s->parent) {
        if (!full && (s->parent->buf_w > dw || s->parent->buf_h > dh))
            return 0;
        if (s->parent != srv->focused_surface || s->sub_x || s->sub_y || alpha ||
            wl_list_length(&s->parent->children) != 1 || (s->sub_sync && !job->latched))
            return 0;
    } else if (s != srv->focused_surface || !s->xdg_toplevel) {
        return 0;
    }
    struct surface_state *other;
    wl_list_for_each(other, &srv->surfaces, all_link) {
        if (!full && !srv->switch_windows && other != srv->focused_surface &&
            other->xdg_toplevel && window_ready(other))
            return 0;
        if (popup_visible(srv, other))
            return 0;
    }
    return 1;
}

static void output_focus(struct server_state *srv) {
    struct venus_output *out = &srv->vk.output;
    if (!out->enabled || out->recorded || !srv->focused_surface) return;
    for (int i = 0; i < OUTPUT_SLOTS; i++) {
        struct output_image *t = &out->images[i];
        if (!t->owner) continue;
        struct dmabuf_buffer db = {.width = t->width, .height = t->height, .format = t->format};
        struct readback job = {.buffer = &db, .latched = 1};
        if (single_surface(t->owner, &job, 1)) {
            output_present(out, t);
            return;
        }
    }
}

static int present_transfer(struct surface_state *s, struct readback *job, probe_call call) {
    struct server_state *srv = s->server;
    if (srv->wm_v2)
        return 0;
    struct vk_state *vk = &srv->vk;
    struct dmabuf_buffer *db = job->buffer;
    if (!vk->direct || !srv->hypercall || !display_ready(srv) || srv->dump_path || !vk->staging.coherent ||
        (vk->retained_owner && vk->retained_owner != s) || !single_surface(s, job, 0))
        return 0;
    int32_t dw = srv->width, dh = srv->height;
    VkFormat fmt;
    int swap, alpha;
    if (drm_format_to_vk(db->format, &fmt, &swap, &alpha))
        return 0;
    size_t size = (size_t)dw * dh * 4;
    if (vk->retained.size < size) {
        if (vk->retained_owner)
            return 0;
        swap_transfers(vk);
        int failed = vk_ensure_staging(srv, size);
        swap_transfers(vk);
        if (failed) {
            vk->direct = 0;
            return 0;
        }
    }

    // Populate lazy user PTEs before VMMCALL. The host validates every page.
    uint64_t start = timing_begin(&srv->timing);
    const volatile unsigned char *src = vk->staging.ptr;
    for (size_t off = 0; off < size; off += 4096)
        (void)src[off];
    (void)src[size - 1];
    if (srv->probe.enabled) {
        // Keep the same sample pixel for input probes on both paths.
        uint32_t pixel = ((const uint32_t *)vk->staging.ptr)[srv->probe.pixel];
        if (swap)
            pixel = (pixel & 0xff00) | ((pixel & 255) << 16) | ((pixel >> 16) & 255);
        srv->canvas[srv->probe.pixel] = pixel;
        if (probe_frame(&srv->probe, srv->canvas, job->commit, job->submitted,
                        job->observed, call) < 0)
            fprintf(stderr, "frame probe rejected a response\n");
    }
    uint64_t dims = ((uint64_t)dw << 32) | (uint32_t)dh;
    if (call(HC_VENUS_PRESENT, (uintptr_t)src, dims, swap)) {
        vk->direct = 0;
        return 0;
    }
    swap_transfers(vk);
    vk->retained_owner = s;
    vk->retained_format = db->format;
    s->has_alpha = alpha;
    display_presented(srv);
    timing_end(&srv->timing, DISPLAY, start, FINISHED);
    return 1;
}

// A popup, resize or focus change needs the last pixels again. The retained
// buffer is coherent and its fence completed before presentation.
static void restore_transfer(struct vk_state *vk) {
    struct surface_state *s = vk->retained_owner;
    if (!s)
        return;
    struct dmabuf_buffer db = {.width = s->buf_w, .height = s->buf_h, .format = vk->retained_format};
    swap_transfers(vk);
    copy_readback(vk, &db, s->pixels, &s->has_alpha);
    swap_transfers(vk);
    vk->retained_owner = NULL;
}

/* ---- Wire ABI v2 per-window lifecycle, compositing, and launch sockets ---- */

static void touch_guest_pages(const void *ptr, size_t len) {
    if (!ptr || len == 0)
        return;
    const volatile unsigned char *p = (const volatile unsigned char *)ptr;
    for (size_t off = 0; off < len; off += 4096)
        (void)p[off];
    (void)p[len - 1];
}

static uint32_t lookup_client_launch_id(struct server_state *srv, struct wl_client *client) {
    if (!srv || !client)
        return 0;
    struct client_launch *cl;
    wl_list_for_each(cl, &srv->client_launches, link) {
        if (cl->client == client)
            return cl->launch_id;
    }
    return 0;
}

static struct surface_state *find_surface_by_local_win_id(struct server_state *srv, uint32_t id) {
    if (!srv || id == 0)
        return NULL;
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (s->v2_mapped && s->local_win_id == id)
            return s;
    }
    return NULL;
}

static void wm_v2_fill_meta(struct surface_state *s, uint32_t op, uint64_t serial,
                            CranosWindowMetaV2 *meta) {
    memset(meta, 0, sizeof(*meta));
    meta->version = CRANOS_WM_V2_VERSION;
    meta->op = op;
    meta->local_win_id = s->local_win_id;
    if (s->xdg_popup && s->popup_parent && s->popup_parent->v2_mapped)
        meta->parent_local_id = s->popup_parent->local_win_id;
    else if (s->toplevel_parent && s->toplevel_parent->v2_mapped)
        meta->parent_local_id = s->toplevel_parent->local_win_id;
    meta->launch_id = s->v2_launch_id;
    if (s->xdg_popup) {
        meta->kind = CRANOS_WIN_KIND_POPUP;
    } else if (s->toplevel_parent) {
        meta->kind = CRANOS_WIN_KIND_DIALOG;
    } else {
        meta->kind = CRANOS_WIN_KIND_NORMAL;
    }
    meta->modal_scope =
        (s->is_modal && !s->xdg_popup && s->toplevel_parent && s->toplevel_parent->v2_mapped)
            ? CRANOS_MODAL_PARENT_WINDOW
            : CRANOS_MODAL_NONE;
    uint32_t flags = 0;
    if (!s->xdg_popup)
        flags |= CRANOS_META_FLAG_RESIZABLE;
    if (s->xdg_popup && s->popup_grab)
        flags |= CRANOS_META_FLAG_GRAB_INPUT;
    if (s->xdg_popup) {
        flags |= CRANOS_META_FLAG_ANCHOR_RECT;
        meta->anchor_x = s->popup_rel_x;
        meta->anchor_y = s->popup_rel_y;
        meta->anchor_w = s->popup_w > 0 ? (uint32_t)s->popup_w : 1U;
        meta->anchor_h = s->popup_h > 0 ? (uint32_t)s->popup_h : 1U;
    }
    meta->flags = flags;
    meta->min_w = s->min_w > 0 ? (uint32_t)s->min_w : 0U;
    meta->min_h = s->min_h > 0 ? (uint32_t)s->min_h : 0U;
    meta->max_w = s->max_w > 0 ? (uint32_t)s->max_w : 0U;
    meta->max_h = s->max_h > 0 ? (uint32_t)s->max_h : 0U;
    meta->host_token = s->host_token;
    meta->configure_serial = serial;
    memcpy(meta->title, s->title, sizeof(meta->title));
    meta->title[sizeof(meta->title) - 1] = '\0';
    memcpy(meta->app_id, s->app_id, sizeof(meta->app_id));
    meta->app_id[sizeof(meta->app_id) - 1] = '\0';
}

static uint64_t wm_v2_send_meta(struct surface_state *s, uint32_t op, uint64_t serial) {
    if (!s || !s->server || !s->server->wm_v2 || !s->server->hypercall || s->local_win_id == 0)
        return UINT64_MAX;
    CranosWindowMetaV2 meta;
    wm_v2_fill_meta(s, op, serial, &meta);
    touch_guest_pages(&meta, sizeof(meta));
    return cranos_vmmcall(CRANOS_HC_WINDOW_META_V2, (uintptr_t)&meta, sizeof(meta), 0);
}

static int wm_v2_ensure_mapped(struct surface_state *s) {
    if (!s || !s->server || !s->server->wm_v2 || !s->server->hypercall)
        return 0;
    if (s->v2_mapped)
        return 1;
    if (!s->xdg_toplevel && !s->xdg_popup)
        return 0;
    struct server_state *srv = s->server;
    if (srv->next_local_win_id == 0)
        srv->next_local_win_id = 1;
    s->local_win_id = srv->next_local_win_id++;
    if (srv->next_local_win_id == 0)
        srv->next_local_win_id = 1;
    s->host_token = 0;
    s->commit_seq = 0;
    s->v2_launch_id = s->resource ? lookup_client_launch_id(srv, wl_resource_get_client(s->resource)) : 0;
    uint64_t tok = wm_v2_send_meta(s, CRANOS_META_OP_MAP, 0);
    if (tok == 0 || tok == UINT64_MAX) {
        s->local_win_id = 0;
        return 0;
    }
    s->host_token = tok;
    s->v2_mapped = 1;
    // Some programs take the scale only from the screen that their window entered.
    struct seat_resource *out;
    wl_list_for_each(out, &srv->outputs, link) {
        if (!s->entered && wl_resource_get_client(out->res) == wl_resource_get_client(s->resource))
            wl_surface_send_enter(s->resource, out->res);
    }
    s->entered = 1;
    s->request = s->acked = s->queued_answer = s->answered = 0;
    if (srv->transfer.surface == s)
        srv->transfer.answer = 0;
    if (s->wants_maximized)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_SET_MAXIMIZED, 1);
    if (s->wants_fullscreen)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_SET_FULLSCREEN, 1);
    return 1;
}

static void wm_v2_unmap_surface(struct surface_state *s) {
    if (!s || !s->v2_mapped)
        return;
    if (s->server && s->server->wm_v2 && s->server->hypercall && !s->server->shutting_down)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UNMAP, 0);
    s->v2_mapped = 0;
    s->local_win_id = 0;
    s->host_token = 0;
    s->commit_seq = 0;
}

static inline uint32_t blend_premul_argb(uint32_t dst, uint32_t src) {
    uint32_t sa = src >> 24;
    if (sa == 255)
        return src;
    if (sa == 0)
        return dst;
    uint32_t inv = 255 - sa;
    uint32_t da = dst >> 24;
    uint32_t oa = sa + ((da * inv + 127) / 255);
    uint32_t sr = (src >> 16) & 0xff, sg = (src >> 8) & 0xff, sb = src & 0xff;
    uint32_t dr = (dst >> 16) & 0xff, dg = (dst >> 8) & 0xff, db = dst & 0xff;
    uint32_t r = sr + ((dr * inv + 127) / 255);
    uint32_t g = sg + ((dg * inv + 127) / 255);
    uint32_t b = sb + ((db * inv + 127) / 255);
    if (oa > 255) oa = 255;
    if (r > 255) r = 255;
    if (g > 255) g = 255;
    if (b > 255) b = 255;
    return (oa << 24) | (r << 16) | (g << 8) | b;
}

/* A place in points as a place in pixels. The nearest pixel counts. */
static int32_t to_pixels(int32_t points, int32_t scale) {
    int64_t twice = (int64_t)points * scale * 2 + SCALE_ONE;
    int64_t whole = twice / (2 * SCALE_ONE);
    return (int32_t)(twice < 0 && twice % (2 * SCALE_ONE) ? whole - 1 : whole);
}

/* Mixes two pixels. `part` says from 0 to 256 how much of the second one counts. */
static inline uint32_t mix_pixels(uint32_t a, uint32_t b, uint32_t part) {
    const uint32_t odd = 0x00ff00ffU, half = 0x00800080U;
    uint32_t low = (a & odd) * (256 - part) + (b & odd) * part + half;
    uint32_t high = (a >> 8 & odd) * (256 - part) + (b >> 8 & odd) * part + half;
    return (low >> 8 & odd) | (high & ~odd);
}

/* The way through the pixels of a picture that gets another size. The places count 1/65536 pixels. */
struct way {
    int64_t at, step, last;
};

static struct way way_through(int32_t from, int32_t to, int32_t first) {
    struct way way = {.step = ((int64_t)from << 16) / to, .last = (int64_t)(from - 1) << 16};
    way.at = way.step / 2 - (1 << 15) + way.step * first;
    return way;
}

static inline int32_t next_place(struct way *way, uint32_t *part) {
    int64_t at = way->at < 0 ? 0 : way->at > way->last ? way->last : way->at;
    way->at += way->step;
    *part = (uint32_t)(at >> 8 & 0xff);
    return (int32_t)(at >> 16);
}

static void wm_v2_blit_buf(uint32_t *dst_buf, int32_t dst_w, int32_t dst_h,
                           const struct surface_state *s, int32_t ox, int32_t oy,
                           int keep_alpha, int32_t scale) {
    if (!s->mapped || !s->pixels || s->buf_w <= 0 || s->buf_h <= 0)
        return;
    int32_t dw, dh;
    surface_effective_size(s, &dw, &dh);
    if (dw <= 0 || dh <= 0)
        return;
    dw = to_pixels(coordinate((int64_t)ox + dw), scale);
    dh = to_pixels(coordinate((int64_t)oy + dh), scale);
    ox = to_pixels(ox, scale);
    oy = to_pixels(oy, scale);
    dw -= ox;
    dh -= oy;
    // The program rounds the size of its picture. The place on the screen can move it by one pixel.
    if (scale != SCALE_ONE && abs(dw - s->buf_w) <= 1 && abs(dh - s->buf_h) <= 1) {
        dw = s->buf_w;
        dh = s->buf_h;
    }
    int32_t x0 = ox < 0 ? 0 : ox;
    int32_t y0 = oy < 0 ? 0 : oy;
    int32_t x1 = (int64_t)ox + dw > dst_w ? dst_w : ox + dw;
    int32_t y1 = (int64_t)oy + dh > dst_h ? dst_h : oy + dh;
    if (x0 >= x1 || y0 >= y1)
        return;
    int use_blend = s->has_alpha;
    if (dw == s->buf_w && dh == s->buf_h) {
        size_t row_px = (size_t)(x1 - x0);
        int32_t sx0 = x0 - ox;
        for (int32_t y = y0; y < y1; ++y) {
            const uint32_t *src = s->pixels + (size_t)(y - oy) * (size_t)s->buf_w + (size_t)sx0;
            uint32_t *dst = dst_buf + (size_t)y * (size_t)dst_w + (size_t)x0;
            if (!use_blend) {
                for (size_t i = 0; i < row_px; ++i)
                    dst[i] = src[i] | 0xff000000U;
            } else if (keep_alpha) {
                for (size_t i = 0; i < row_px; ++i)
                    dst[i] = blend_premul_argb(dst[i], src[i]);
            } else {
                for (size_t i = 0; i < row_px; ++i)
                    dst[i] = blend_premul_xrgb(dst[i], src[i]);
            }
        }
        return;
    }
    struct way down = way_through(s->buf_h, dh, y0 - oy);
    for (int32_t y = y0; y < y1; ++y) {
        uint32_t below, beside;
        int32_t sy = next_place(&down, &below);
        const uint32_t *row = s->pixels + (size_t)sy * (size_t)s->buf_w;
        const uint32_t *next = below ? row + s->buf_w : row;
        uint32_t *dst = dst_buf + (size_t)y * (size_t)dst_w;
        struct way across = way_through(s->buf_w, dw, x0 - ox);
        for (int32_t x = x0; x < x1; ++x) {
            int32_t left = next_place(&across, &beside);
            int32_t right = left + (beside != 0);
            uint32_t p = mix_pixels(mix_pixels(row[left], row[right], beside),
                                    mix_pixels(next[left], next[right], beside), below);
            if (!use_blend)
                dst[x] = p | 0xff000000U;
            else if (keep_alpha)
                dst[x] = blend_premul_argb(dst[x], p);
            else
                dst[x] = blend_premul_xrgb(dst[x], p);
        }
    }
}

static void wm_v2_composite_tree_buf(uint32_t *dst_buf, int32_t dst_w, int32_t dst_h,
                                     const struct surface_state *s, int32_t ox, int32_t oy,
                                     int keep_alpha, int32_t scale) {
    wm_v2_blit_buf(dst_buf, dst_w, dst_h, s, ox, oy, keep_alpha, scale);
    const struct surface_state *child;
    wl_list_for_each(child, &s->children, sub_link) {
        wm_v2_composite_tree_buf(dst_buf, dst_w, dst_h, child,
                                 coordinate((int64_t)ox + child->sub_x),
                                 coordinate((int64_t)oy + child->sub_y),
                                 keep_alpha, scale);
    }
}

/* A window with a picture for the large scale goes to the desktop with this scale. The desktop makes
 * the picture of any other program larger. */
static int32_t wm_v2_tree_scale(const struct surface_state *s) {
    if (s->mapped && s->pixels) {
        int32_t dw, dh;
        surface_effective_size(s, &dw, &dh);
        if (s->buf_w > dw || s->buf_h > dh)
            return s->server->scale;
    }
    int32_t scale = SCALE_ONE;
    const struct surface_state *child;
    wl_list_for_each(child, &s->children, sub_link) {
        int32_t found = wm_v2_tree_scale(child);
        if (found > scale) scale = found;
    }
    return scale;
}

static void wm_v2_tree_bounds(const struct surface_state *s, int32_t ox, int32_t oy,
                              int32_t *max_x, int32_t *max_y, int *any_alpha) {
    if (s->mapped && s->pixels && s->buf_w > 0 && s->buf_h > 0) {
        int32_t dw, dh;
        surface_effective_size(s, &dw, &dh);
        if (ox + dw > *max_x) *max_x = ox + dw;
        if (oy + dh > *max_y) *max_y = oy + dh;
        if (s->has_alpha) *any_alpha = 1;
    }
    const struct surface_state *child;
    wl_list_for_each(child, &s->children, sub_link) {
        wm_v2_tree_bounds(child, coordinate((int64_t)ox + child->sub_x),
                          coordinate((int64_t)oy + child->sub_y),
                          max_x, max_y, any_alpha);
    }
}

static void wm_v2_present_window(struct surface_state *root) {
    struct server_state *srv = root ? root->server : NULL;
    if (!srv || !srv->wm_v2 || !srv->hypercall || srv->shutting_down)
        return;
    if (!wm_v2_ensure_mapped(root))
        return;

    int32_t rw = 0, rh = 0;
    int any_alpha = 0;
    wm_v2_tree_bounds(root, 0, 0, &rw, &rh, &any_alpha);
    if (rw <= 0 || rh <= 0)
        return;
    int32_t scale = wm_v2_tree_scale(root);
    if (rw > MAX_PICTURE_W * SCALE_ONE / scale) rw = MAX_PICTURE_W * SCALE_ONE / scale;
    if (rh > MAX_PICTURE_H * SCALE_ONE / scale) rh = MAX_PICTURE_H * SCALE_ONE / scale;
    int32_t pw = to_pixels(rw, scale), ph = to_pixels(rh, scale);

    const uint32_t *src_pixels = NULL;
    int keep_alpha = any_alpha || root->xdg_popup != NULL;
    int direct_root = root->mapped && root->pixels && wl_list_empty(&root->children) &&
                      root->buf_w == pw && root->buf_h == ph;
    if (direct_root) {
        src_pixels = root->pixels;
    } else {
        size_t need = (size_t)pw * (size_t)ph;
        if (root->win_pixels_cap < need) {
            uint32_t *nb = realloc(root->win_pixels, need * sizeof(uint32_t));
            if (!nb)
                return;
            root->win_pixels = nb;
            root->win_pixels_cap = need;
        }
        if (keep_alpha) {
            memset(root->win_pixels, 0, need * sizeof(uint32_t));
        } else {
            for (size_t i = 0; i < need; ++i)
                root->win_pixels[i] = 0xff10141cU;
        }
        wm_v2_composite_tree_buf(root->win_pixels, pw, ph, root, 0, 0, keep_alpha, scale);
        src_pixels = root->win_pixels;
    }

    int32_t gx = root->has_geom ? root->geom_x : 0;
    int32_t gy = root->has_geom ? root->geom_y : 0;
    int32_t gw = root->has_geom ? root->geom_w : rw;
    int32_t gh = root->has_geom ? root->geom_h : rh;
    if (gx < 0) gx = 0;
    if (gy < 0) gy = 0;
    if (gx >= rw) gx = 0;
    if (gy >= rh) gy = 0;
    if (gw <= 0 || gx + gw > rw) gw = rw - gx;
    if (gh <= 0 || gy + gh > rh) gh = rh - gy;
    if (gw <= 0 || gh <= 0)
        return;

    size_t byte_len = (size_t)pw * (size_t)ph * 4U;
    touch_guest_pages(src_pixels, byte_len);

    CranosPresentV2 pres;
    memset(&pres, 0, sizeof(pres));
    pres.version = CRANOS_WM_V2_VERSION;
    pres.local_win_id = root->local_win_id;
    pres.host_token = root->host_token;
    pres.commit_seq = ++root->commit_seq;
    pres.pixels_gva = (uint64_t)(uintptr_t)src_pixels;
    pres.pixel_format = keep_alpha ? CRANOS_FMT_ARGB8888_PREMUL : CRANOS_FMT_XRGB8888;
    pres.stride_bytes = (uint32_t)pw * 4U;
    pres.raster_w = (uint32_t)pw;
    pres.raster_h = (uint32_t)ph;
    pres.logical_buffer_w = (uint32_t)rw;
    pres.logical_buffer_h = (uint32_t)rh;
    pres.geom_x = gx;
    pres.geom_y = gy;
    pres.geom_w = (uint32_t)gw;
    pres.geom_h = (uint32_t)gh;
    uint32_t oflags = 0;
    if (!keep_alpha)
        oflags |= CRANOS_PRESENT_OPAQUE;
    if (gx > 0 || gy > 0 || gw < rw || gh < rh)
        oflags |= CRANOS_PRESENT_SHADOW_OUTER;
    pres.opaque_flags = oflags;
    pres.request = root->answered;
    root->shown_w = gw;
    root->shown_h = gh;
    touch_guest_pages(&pres, sizeof(pres));

    uint64_t rc = cranos_vmmcall(CRANOS_HC_WINDOW_PRESENT_V2, (uintptr_t)&pres, sizeof(pres), 0);
    if (rc == 0) {
        srv->started = 1;
        ++srv->frame_count;
        if (!srv->first_present_written) {
            srv->first_present_written = 1;
            int mfd = open("/tmp/cranos-first-present", O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (mfd >= 0)
                close(mfd);
        }
    }
}

static void present_canvas(struct server_state *srv) {
    if (srv->shutting_down)
        return;
    if (srv->wm_v2) {
        struct surface_state *s;
        wl_list_for_each(s, &srv->surfaces, all_link) {
            if (s->parent || s->is_cursor)
                continue;
            if ((s->xdg_toplevel && window_ready(s)) || (s->xdg_popup && s->mapped))
                wm_v2_present_window(s);
        }
        return;
    }
    size_t n = (size_t)srv->width * (size_t)srv->height;
    if (!srv->canvas || n == 0)
        return;

    if (srv->started && !display_ready(srv)) {
        srv->canvas_pending = 1;
        return;
    }
    restore_transfer(&srv->vk);

    /* Fill backdrop when root does not cover the entire canvas. */
    const uint32_t bg = 0xff10141cU;
    int full_cover = srv->focused_surface && srv->focused_surface->xdg_toplevel &&
                     srv->focused_surface->mapped &&
                     srv->focused_surface->buf_w == srv->width &&
                     srv->focused_surface->buf_h == srv->height &&
                     srv->focused_surface->vp_w == 0 &&
                     wl_list_empty(&srv->focused_surface->children);
    if (!full_cover) {
        for (size_t i = 0; i < n; ++i)
            srv->canvas[i] = bg;
    }

    int any_mapped = 0;
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (!window_ready(s) || s->parent || s->xdg_popup || s->is_cursor)
            continue;
        /* Render non-focused toplevels first, focused toplevel on top below. */
        if (srv->switch_windows || s == srv->focused_surface)
            continue;
        composite_tree(srv, s, 0, 0, 1);
        any_mapped = 1;
    }
    if (window_ready(srv->focused_surface)) {
        composite_tree(srv, srv->focused_surface, 0, 0, 1);
        any_mapped = 1;
    }
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (!popup_visible(srv, s))
            continue;
        composite_tree(srv, s, s->popup_x, s->popup_y, 0);
        any_mapped = 1;
    }

    if (!any_mapped && !srv->started)
        return;
    if (any_mapped)
        srv->started = 1;

    uint64_t start = timing_begin(&srv->timing);
    display_presented(srv);
    struct readback *job = &srv->transfer;
    if (srv->probe.press && job->observed &&
        probe_frame(&srv->probe, srv->canvas, job->commit, job->submitted,
                    job->observed, srv->hypercall ? cranos_vmmcall : NULL) < 0)
        fprintf(stderr, "frame probe rejected a response\n");
    output_focus(srv);
    int ok = !srv->dump_path || write_ppm_dump(srv);

    if (srv->hypercall) {
        uint64_t dims = ((uint64_t)(uint32_t)srv->width << 32) | (uint32_t)srv->height;
        uint64_t stride = (uint64_t)(uint32_t)srv->width * 4ULL;
        if (srv->native_xrgb) {
            ok &= cranos_vmmcall(HC_PRESENT_XRGB, (uintptr_t)srv->canvas, dims, stride) == 0;
        } else if (srv->rgba_scratch) {
            for (size_t i = 0; i < n; ++i) {
                uint32_t p = srv->canvas[i];
                srv->rgba_scratch[i] = 0xff000000U | ((p & 0xffU) << 16) |
                                       (p & 0xff00U) | ((p >> 16) & 0xffU);
            }
            ok &= cranos_vmmcall(HC_PRESENT_RGBA, (uintptr_t)srv->rgba_scratch, dims, stride) == 0;
        } else {
            ok = 0;
        }
        if (ok && srv->hypercall && !srv->first_present_written) {
            srv->first_present_written = 1;
            int mfd = open("/tmp/cranos-first-present", O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (mfd >= 0)
                close(mfd);
        }
    }
    timing_end(&srv->timing, DISPLAY, start, ok ? FINISHED : FAILED);
}

/* ---- Seat focus and XKB input delivery ---- */

static void send_selection_to_client(struct server_state *srv, struct wl_client *client);

static void send_keyboard_enter(struct server_state *srv, struct surface_state *target) {
    if (!target || !target->resource)
        return;
    struct wl_client *client = wl_resource_get_client(target->resource);
    struct wl_array keys;
    wl_array_init(&keys);
    uint32_t ser = ++srv->serial;
    struct seat_resource *sr;
    wl_list_for_each(sr, &srv->keyboards, link) {
        if (wl_resource_get_client(sr->res) != client)
            continue;
        wl_keyboard_send_enter(sr->res, ser, target->resource, &keys);
        wl_keyboard_send_modifiers(sr->res, ++srv->serial,
                                   srv->mods_depressed, srv->mods_latched,
                                   srv->mods_locked, srv->mods_group);
    }
    wl_array_release(&keys);
    send_selection_to_client(srv, client);
}

static void send_keyboard_leave(struct server_state *srv, struct surface_state *target) {
    if (!target || !target->resource)
        return;
    struct wl_client *client = wl_resource_get_client(target->resource);
    uint32_t ser = ++srv->serial;
    struct seat_resource *sr;
    wl_list_for_each(sr, &srv->keyboards, link) {
        if (wl_resource_get_client(sr->res) == client)
            wl_keyboard_send_leave(sr->res, ser, target->resource);
    }
}

static void send_pointer_enter(struct server_state *srv, struct surface_state *target,
                               int32_t sx, int32_t sy) {
    if (!target || !target->resource)
        return;
    struct wl_client *client = wl_resource_get_client(target->resource);
    uint32_t ser = ++srv->serial;
    struct seat_resource *sr;
    wl_list_for_each(sr, &srv->pointers, link) {
        if (wl_resource_get_client(sr->res) != client)
            continue;
        wl_pointer_send_enter(sr->res, ser, target->resource,
                              wl_fixed_from_int(sx), wl_fixed_from_int(sy));
        if (wl_resource_get_version(sr->res) >= WL_POINTER_FRAME_SINCE_VERSION)
            wl_pointer_send_frame(sr->res);
    }
}

static void send_pointer_leave(struct server_state *srv, struct surface_state *target) {
    if (!target || !target->resource)
        return;
    struct wl_client *client = wl_resource_get_client(target->resource);
    uint32_t ser = ++srv->serial;
    struct seat_resource *sr;
    wl_list_for_each(sr, &srv->pointers, link) {
        if (wl_resource_get_client(sr->res) != client)
            continue;
        wl_pointer_send_leave(sr->res, ser, target->resource);
        if (wl_resource_get_version(sr->res) >= WL_POINTER_FRAME_SINCE_VERSION)
            wl_pointer_send_frame(sr->res);
    }
}

static void send_host_surface_meta(struct server_state *srv, uint64_t request) {
    int active_wins = 0;
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (s->xdg_toplevel && window_ready(s))
            ++active_wins;
    }
    if (active_wins < 1)
        active_wins = 1;
    if (!request && active_wins == srv->last_meta_wins)
        return;
    srv->last_meta_wins = active_wins;
    request |= srv->wm_v2 ? SURFACE_META_RESTORES | SURFACE_META_PINGS : 0ULL;
    (void)cranos_vmmcall(HC_SURFACE_META, request, (uint64_t)active_wins, 0);
}

static void sync_host_surface_meta(struct server_state *srv, int start_move) {
    if (srv && srv->hypercall && !srv->wm_v2)
        send_host_surface_meta(srv, start_move ? SURFACE_META_START_MOVE : 0);
}

// Say that this guest takes the keyboard layouts of the desktop. An older desktop ignores the flag.
static void offer_layouts(struct server_state *srv, uint64_t more) {
    if (srv->hypercall && srv->xkb_state)
        send_host_surface_meta(srv, SURFACE_META_LAYOUTS | more);
}

// Tell the desktop when each program has answered. A program without a window counts as answering.
static void tell_answers(struct server_state *srv) {
    if (!srv->pinged)
        return;
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (s->ping && s->xdg_toplevel)
            return;
    }
    srv->pinged = false;
    send_host_surface_meta(srv, SURFACE_META_ANSWERED);
}

static void set_focused_surface(struct server_state *srv, struct surface_state *next) {
    if (srv->focused_surface == next) {
        sync_host_surface_meta(srv, 0);
        return;
    }
    if (srv->focused_surface && srv->seat_focused)
        send_keyboard_leave(srv, srv->focused_surface);
    if (srv->pointer_surface && srv->seat_focused)
        send_pointer_leave(srv, srv->pointer_surface);
    srv->pointer_surface = NULL;
    srv->focused_surface = next;
    if (srv->focused_surface && srv->seat_focused) {
        send_keyboard_enter(srv, srv->focused_surface);
        srv->pointer_surface = next;
        send_pointer_enter(srv, next, srv->pointer_x, srv->pointer_y);
    }
    sync_host_surface_meta(srv, 0);
}

static struct surface_state *next_window(struct server_state *srv, struct surface_state *from) {
    // Walk in creation order and wrap once. A disappearing window still
    // belongs to the list until its destroy handler finishes.
    struct wl_list *start = from ? &from->all_link : &srv->surfaces;
    for (struct wl_list *link = start->next; link != start; link = link->next) {
        if (link == &srv->surfaces)
            continue;
        struct surface_state *s = wl_container_of(link, s, all_link);
        if (window_ready(s))
            return s;
    }
    return NULL;
}

static struct surface_state *pick_pointer_target(struct server_state *srv,
                                                 int32_t x, int32_t y,
                                                 int32_t *out_sx, int32_t *out_sy) {
    struct surface_state *s;
    wl_list_for_each_reverse(s, &srv->surfaces, all_link) {
        if (!popup_visible(srv, s) || s->input_empty)
            continue;
        int32_t w, h;
        surface_effective_size(s, &w, &h);
        if (x >= s->popup_x && x < (int64_t)s->popup_x + w &&
            y >= s->popup_y && y < (int64_t)s->popup_y + h) {
            *out_sx = x - s->popup_x;
            *out_sy = y - s->popup_y;
            return s;
        }
    }
    struct surface_state *root = srv->focused_surface;
    if (!root)
        return NULL;
    struct surface_state *child;
    wl_list_for_each_reverse(child, &root->children, sub_link) {
        if (!child->mapped || child->input_empty)
            continue;
        int32_t w, h;
        surface_effective_size(child, &w, &h);
        if (x >= child->sub_x && x < child->sub_x + w && y >= child->sub_y && y < child->sub_y + h) {
            *out_sx = x - child->sub_x;
            *out_sy = y - child->sub_y;
            return child;
        }
    }
    *out_sx = x;
    *out_sy = y;
    return root;
}

static void send_xdg_configure(struct surface_state *s);

static int32_t screen_size(const struct server_state *srv, int vertical) {
    int32_t work = vertical ? srv->work_h : srv->work_w;
    return work ? work : vertical ? srv->height : srv->width;
}

/* The scale for a program that knows whole numbers only. */
static int32_t whole_scale(const struct server_state *srv) {
    return (srv->scale + SCALE_ONE - 1) / SCALE_ONE;
}

/* Some programs limit their menus to the size of the screen. They divide the size by the whole scale. */
static void send_output(struct server_state *srv, struct wl_resource *out) {
    int32_t scale = wl_resource_get_version(out) >= 2 ? whole_scale(srv) : 1;
    wl_output_send_mode(out, WL_OUTPUT_MODE_CURRENT | WL_OUTPUT_MODE_PREFERRED,
                        screen_size(srv, 0) * scale, screen_size(srv, 1) * scale, 60000);
    if (wl_resource_get_version(out) >= 2) {
        wl_output_send_scale(out, scale);
        wl_output_send_done(out);
    }
}

static void send_screen_size(struct server_state *srv) {
    struct seat_resource *out;
    wl_list_for_each(out, &srv->outputs, link)
        send_output(srv, out->res);
}

static void sync_wine_prefix(const struct server_state *srv) {
    const char *prefix = getenv("WINEPREFIX");
    if (!prefix || !prefix[0])
        return;
    unsigned look = WINE_SYNC_LOOK_UNKNOWN;
    if (srv->hypercall) {
        uint64_t ans = cranos_vmmcall(HC_CLOCK, 0, CLOCK_ASKS_LOOK, 0);
        if (ans == WINE_SYNC_LOOK_DARK || ans == WINE_SYNC_LOOK_LIGHT)
            look = (unsigned)ans;
    }
    if (look == WINE_SYNC_LOOK_UNKNOWN) {
        const char *path = getenv("CRANOS_TEST_LOOK");
        int fd = open((path && path[0]) ? path : "/tools/look", O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char ch = '\0';
            if (read(fd, &ch, 1) == 1)
                look = (ch == '1') ? WINE_SYNC_LOOK_DARK
                                   : (ch == '2') ? WINE_SYNC_LOOK_LIGHT : WINE_SYNC_LOOK_UNKNOWN;
            close(fd);
        }
    }
    unsigned scale = (srv->scale >= SCALE_ONE && srv->scale <= 4 * SCALE_ONE)
                         ? (unsigned)srv->scale
                         : WINE_SYNC_SCALE_UNKNOWN;
    (void)wine_registry_sync_prefix(prefix, look, scale);
}

/* Asks the desktop for its scale. A program from saved memory can come back on another screen. An older
 * desktop answers with the time. */
static int follow_scale(struct server_state *srv) {
    uint64_t answer = srv->hypercall ? cranos_vmmcall(HC_CLOCK, 0, CLOCK_ASKS_SCALE, 0) : SCALE_ONE;
    int32_t scale = answer >= SCALE_ONE && answer <= 4 * SCALE_ONE ? (int32_t)answer : SCALE_ONE;
    if (scale == srv->scale)
        return 0;
    srv->scale = scale;
    sync_wine_prefix(srv);
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (s->fractional)
            wp_fractional_scale_v1_send_preferred_scale(s->fractional, (uint32_t)scale);
    }
    send_screen_size(srv);
    return 1;
}

static void handle_resize_event(struct server_state *srv, int32_t new_w, int32_t new_h) {
    /* Align width down to 64 px (256-byte linear pitch alignment for NVIDIA Turing). */
    new_w = (new_w / 64) * 64;
    if (new_w < 64)
        new_w = 64;
    if (new_h < 64)
        new_h = 64;
    if (new_w > MAX_CANVAS_W)
        new_w = MAX_CANVAS_W;
    if (new_h > MAX_CANVAS_H)
        new_h = MAX_CANVAS_H;
    if (new_w == srv->width && new_h == srv->height)
        return;
    if (ensure_canvas(srv, new_w, new_h) != 0)
        return;

    send_screen_size(srv);
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (s->xdg_toplevel)
            send_xdg_configure(s);
    }
}

// Compile a keymap with one group for each layout. The old keymap stays when this fails.
static int load_keymap(struct server_state *srv, const char *layouts) {
    struct xkb_rule_names names = {
        .rules = "evdev",
        .model = "pc105",
        .layout = layouts,
        .variant = "",
        .options = "",
    };
    struct xkb_keymap *keymap = xkb_keymap_new_from_names(srv->xkb_ctx, &names, XKB_KEYMAP_COMPILE_NO_FLAGS);
    struct xkb_state *state = keymap ? xkb_state_new(keymap) : NULL;
    char *text = keymap ? xkb_keymap_get_as_string(keymap, XKB_KEYMAP_FORMAT_TEXT_V1) : NULL;
    size_t size = text ? strlen(text) + 1 : 0;
    int fd = state && text ? memfd_create("cranos-xkb-keymap", MFD_CLOEXEC) : -1;
    if (fd < 0 || write(fd, text, size) != (ssize_t)size) {
        if (fd >= 0)
            close(fd);
        free(text);
        xkb_state_unref(state);
        xkb_keymap_unref(keymap);
        return -1;
    }
    free(text);
    for (uint32_t key = 0; key < 248; ++key) {
        if (srv->pressed_keys[key])
            xkb_state_update_key(state, key + 8, XKB_KEY_DOWN);
    }
    xkb_state_unref(srv->xkb_state);
    xkb_keymap_unref(srv->xkb_keymap);
    if (srv->keymap_fd >= 0)
        close(srv->keymap_fd);
    srv->xkb_state = state;
    srv->xkb_keymap = keymap;
    srv->keymap_fd = fd;
    srv->keymap_size = (uint32_t)size;
    snprintf(srv->layouts, sizeof(srv->layouts), "%s", layouts);
    return 0;
}

static int read_modifiers(struct server_state *srv) {
    uint32_t dep = xkb_state_serialize_mods(srv->xkb_state, XKB_STATE_MODS_DEPRESSED);
    uint32_t lat = xkb_state_serialize_mods(srv->xkb_state, XKB_STATE_MODS_LATCHED);
    uint32_t loc = xkb_state_serialize_mods(srv->xkb_state, XKB_STATE_MODS_LOCKED);
    uint32_t grp = xkb_state_serialize_layout(srv->xkb_state, XKB_STATE_LAYOUT_EFFECTIVE);
    if (dep == srv->mods_depressed && lat == srv->mods_latched && loc == srv->mods_locked && grp == srv->mods_group)
        return 0;
    srv->mods_depressed = dep;
    srv->mods_latched = lat;
    srv->mods_locked = loc;
    srv->mods_group = grp;
    return 1;
}

static void send_modifiers(struct server_state *srv) {
    if (!srv->focused_surface || !srv->focused_surface->resource)
        return;
    struct wl_client *client = wl_resource_get_client(srv->focused_surface->resource);
    struct seat_resource *sr;
    wl_list_for_each(sr, &srv->keyboards, link) {
        if (wl_resource_get_client(sr->res) == client)
            wl_keyboard_send_modifiers(sr->res, ++srv->serial, srv->mods_depressed, srv->mods_latched,
                                       srv->mods_locked, srv->mods_group);
    }
}

// Take the layouts and the lock keys of the desktop.
static void set_keyboard(struct server_state *srv, uint32_t a, uint32_t b) {
    struct keyboard_event event;
    if (!srv->xkb_state || !read_keyboard_event(a, b, &event))
        return;
    if (strcmp(event.layouts, srv->layouts)) {
        if (load_keymap(srv, event.layouts) != 0) {
            fprintf(stderr, "wl_headless: no keymap for %s\n", event.layouts);
            return;
        }
        struct seat_resource *sr;
        wl_list_for_each(sr, &srv->keyboards, link)
            wl_keyboard_send_keymap(sr->res, WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1, srv->keymap_fd, srv->keymap_size);
    }
    // The desktop has no Num Lock. Its number block gives digits.
    const char *locks[] = {XKB_MOD_NAME_NUM, event.caps_lock ? XKB_MOD_NAME_CAPS : NULL};
    uint32_t locked = 0;
    for (unsigned i = 0; i < 2; ++i) {
        xkb_mod_index_t mod = locks[i] ? xkb_keymap_mod_get_index(srv->xkb_keymap, locks[i]) : XKB_MOD_INVALID;
        if (mod < 32)
            locked |= 1u << mod;
    }
    xkb_state_update_mask(srv->xkb_state, xkb_state_serialize_mods(srv->xkb_state, XKB_STATE_MODS_DEPRESSED),
                          0, locked, 0, 0, event.active);
    if (read_modifiers(srv))
        send_modifiers(srv);
}

static void dispatch_key_event(struct server_state *srv, uint32_t key, uint32_t state, uint32_t t) {
    if (key >= 248)
        return;
    srv->pressed_keys[key] = (unsigned char)(!!state);

    int mods_changed = 0;
    if (srv->xkb_state) {
        xkb_state_update_key(srv->xkb_state, key + 8, state ? XKB_KEY_DOWN : XKB_KEY_UP);
        mods_changed = read_modifiers(srv);
    }

    if (!srv->focused_surface || !srv->focused_surface->resource)
        return;
    struct wl_client *client = wl_resource_get_client(srv->focused_surface->resource);
    uint32_t ser = ++srv->serial;
    struct seat_resource *sr;
    wl_list_for_each(sr, &srv->keyboards, link) {
        if (wl_resource_get_client(sr->res) == client)
            wl_keyboard_send_key(sr->res, ser, t, key,
                                 state ? WL_KEYBOARD_KEY_STATE_PRESSED : WL_KEYBOARD_KEY_STATE_RELEASED);
    }
    if (mods_changed)
        send_modifiers(srv);
}

static int switch_window_key(struct server_state *srv, uint32_t key, uint32_t down, uint32_t t) {
    if (!srv->switch_windows)
        return 0;
    // Keep the shortcut local, including both releases and repeated
    // Tab presses while the same Alt key is held.
    if (srv->switch_alt && key == KEY_LEFTALT) {
        if (!down)
            srv->switch_alt = 0;
        return 1;
    }
    if (key != KEY_TAB)
        return 0;
    if (srv->switch_tab) {
        if (!down)
            srv->switch_tab = 0;
        return 1;
    }
    if (!down || srv->pressed_buttons || !srv->focused_surface)
        return 0;
    if (!srv->switch_alt && !srv->pressed_keys[KEY_LEFTALT])
        return 0;
    struct surface_state *next = next_window(srv, srv->focused_surface);
    if (!next)
        return 0;
    if (!srv->switch_alt)
        dispatch_key_event(srv, KEY_LEFTALT, 0, t);
    srv->switch_alt = 1;
    srv->switch_tab = 1;
    set_focused_surface(srv, next);
    present_canvas(srv);
    return 1;
}

static void dispatch_button_event(struct server_state *srv, struct surface_state *window,
                                  uint32_t btn, uint32_t state, uint32_t t) {
    if (btn < 272 || btn > 279)
        return;
    uint32_t bit = 1U << (btn - 272);
    // Blur releases held buttons. A late up must not move the pointer or
    // release a button held by a new drag in another window.
    if (!state && (!(srv->pressed_buttons & bit) || (window && window->local_win_id != srv->button_window_id)))
        return;
    if (window) {
        // The host captures all held buttons for one window.
        srv->button_window_id = window->local_win_id;
        if (!srv->pointer_surface || surface_root(srv->pointer_surface) != window) {
            if (srv->pointer_surface)
                send_pointer_leave(srv, srv->pointer_surface);
            srv->pointer_surface = window;
            send_pointer_enter(srv, window, srv->pointer_x, srv->pointer_y);
        }
    }
    if (state)
        srv->pressed_buttons |= bit;
    else
        srv->pressed_buttons &= ~bit;

    struct surface_state *target = srv->pointer_surface ? srv->pointer_surface : srv->focused_surface;
    if (!target || !target->resource)
        return;
    struct wl_client *client = wl_resource_get_client(target->resource);
    uint32_t ser = ++srv->serial;
    struct seat_resource *sr;
    wl_list_for_each(sr, &srv->pointers, link) {
        if (wl_resource_get_client(sr->res) != client)
            continue;
        wl_pointer_send_button(sr->res, ser, t, btn,
                               state ? WL_POINTER_BUTTON_STATE_PRESSED : WL_POINTER_BUTTON_STATE_RELEASED);
        if (wl_resource_get_version(sr->res) >= WL_POINTER_FRAME_SINCE_VERSION)
            wl_pointer_send_frame(sr->res);
    }
}

static void dispatch_input_event(struct server_state *srv, uint64_t e) {
    if (srv->mirror.interval)
        mirror_input(&srv->mirror, monotonic_ns());
    probe_event(&srv->probe, e, srv->canvas);
    uint32_t t = now_msec();
    uint32_t kind = (uint32_t)(e >> 48);
    uint32_t a = (uint32_t)((e >> 24) & 0xffffffU);
    uint32_t b = (uint32_t)(e & 0xffffffU);

    switch (kind) {
    case 1: {
        int32_t x = (int32_t)a;
        int32_t y = (int32_t)b;
        if (x >= srv->width) x = srv->width - 1;
        if (y >= srv->height) y = srv->height - 1;
        srv->pointer_x = x;
        srv->pointer_y = y;
        int32_t sx = x, sy = y;
        struct surface_state *target = pick_pointer_target(srv, x, y, &sx, &sy);
        if (target != srv->pointer_surface) {
            if (srv->pointer_surface)
                send_pointer_leave(srv, srv->pointer_surface);
            srv->pointer_surface = target;
            if (target)
                send_pointer_enter(srv, target, sx, sy);
        }
        if (target && target->resource) {
            struct wl_client *client = wl_resource_get_client(target->resource);
            struct seat_resource *sr;
            wl_list_for_each(sr, &srv->pointers, link) {
                if (wl_resource_get_client(sr->res) != client)
                    continue;
                wl_pointer_send_motion(sr->res, t, wl_fixed_from_int(sx), wl_fixed_from_int(sy));
                if (wl_resource_get_version(sr->res) >= WL_POINTER_FRAME_SINCE_VERSION)
                    wl_pointer_send_frame(sr->res);
            }
        }
        break;
    }
    case 2:
        dispatch_button_event(srv, NULL, a, !!b, t);
        break;
    case 3:
        if (!switch_window_key(srv, a, !!b, t))
            dispatch_key_event(srv, a, !!b, t);
        break;
    case CRANOS_EV_KEYBOARD:
        set_keyboard(srv, a, b);
        break;
    case 4: {
        if (a < 4 || a > 7 || b == 0 || b > 32)
            break;
        uint32_t axis = (a == 4 || a == 5)
            ? WL_POINTER_AXIS_VERTICAL_SCROLL
            : WL_POINTER_AXIS_HORIZONTAL_SCROLL;
        int32_t dir = (a == 4 || a == 6) ? -1 : 1;
        wl_fixed_t val = wl_fixed_from_int(dir * 15);
        struct surface_state *target = srv->pointer_surface ? srv->pointer_surface : srv->focused_surface;
        if (target && target->resource) {
            struct wl_client *client = wl_resource_get_client(target->resource);
            struct seat_resource *sr;
            wl_list_for_each(sr, &srv->pointers, link) {
                if (wl_resource_get_client(sr->res) != client)
                    continue;
                int ver = wl_resource_get_version(sr->res);
                // Match XTest's one wheel action per notch. Chrome can
                // treat a single large axis value as just one scroll.
                for (uint32_t i = 0; i < b; ++i) {
                    if (ver >= WL_POINTER_AXIS_SOURCE_SINCE_VERSION)
                        wl_pointer_send_axis_source(sr->res, WL_POINTER_AXIS_SOURCE_WHEEL);
                    if (ver >= WL_POINTER_AXIS_DISCRETE_SINCE_VERSION)
                        wl_pointer_send_axis_discrete(sr->res, axis, dir);
                    wl_pointer_send_axis(sr->res, t, axis, val);
                    if (ver >= WL_POINTER_FRAME_SINCE_VERSION)
                        wl_pointer_send_frame(sr->res);
                }
            }
        }
        break;
    }
    case 5:
        handle_resize_event(srv, (int32_t)a, (int32_t)b);
        break;
    case 6:
        if (!a) {
            srv->switch_alt = 0;
            srv->switch_tab = 0;
            for (uint32_t i = 0; i < 8; ++i) {
                if (srv->pressed_buttons & (1U << i))
                    dispatch_button_event(srv, NULL, 272 + i, 0, t);
            }
            for (uint32_t k = 0; k < 248; ++k) {
                if (srv->pressed_keys[k])
                    dispatch_key_event(srv, k, 0, t);
            }
            if (srv->seat_focused) {
                srv->seat_focused = 0;
                if (srv->focused_surface)
                    send_keyboard_leave(srv, srv->focused_surface);
                if (srv->pointer_surface) {
                    send_pointer_leave(srv, srv->pointer_surface);
                    srv->pointer_surface = NULL;
                }
            }
        } else if (!srv->seat_focused) {
            srv->seat_focused = 1;
            if (srv->focused_surface) {
                send_keyboard_enter(srv, srv->focused_surface);
                srv->pointer_surface = srv->focused_surface;
                send_pointer_enter(srv, srv->pointer_surface, srv->pointer_x, srv->pointer_y);
            }
        }
        break;
    case 8: {
        /* Host container bar control event: b == 1 cycles windows, b == 0 writes
         * launch/relaunch index (`a`: 0 = primary, 1..N = sorted app scripts) to FIFO. */
        if (b == 1) {
            struct surface_state *next = next_window(srv, srv->focused_surface);
            if (next) {
                set_focused_surface(srv, next);
                present_canvas(srv);
            }
        } else {
            int cfd = open("/tmp/cranos-ctl.fifo", O_WRONLY | O_NONBLOCK | O_CLOEXEC);
            if (cfd >= 0) {
                char msg[32];
                int n = snprintf(msg, sizeof(msg), "%u\n", a);
                if (n > 0) {
                    ssize_t wr = write(cfd, msg, (size_t)n);
                    (void)wr;
                }
                close(cfd);
            }
        }
        break;
    }
    default:
        break;
    }
}

static void start_next_readback(struct server_state *srv);

static void retry_mirror(struct server_state *srv) {
    // A final commit may have no successor. Revisit it on the input timer
    // even if the encoder closes or the client stops drawing.
    if (!wl_list_empty(&srv->ready))
        start_next_readback(srv);
    if (srv->canvas_pending)
        present_canvas(srv);
}

static void poll_open_inbox(struct server_state *srv) {
    if (srv->hypercall && cranos_is_due(&srv->inbox_ms, cranos_clock_ms(), 100) && cranos_inbox_poll(cranos_vmmcall))
        srv->last_activity_ns = monotonic_ns();
}

static void ping_programs(struct server_state *srv);

static int surface_is_shown(const struct surface_state *s) {
    return s && s->xdg_toplevel && (s->mapped || s->v2_mapped);
}

// Returns the deepest mapped child dialog (`xdg_toplevel.set_parent`) belonging to `owner`, or NULL.
static struct surface_state *find_mapped_child_dialog(struct server_state *srv,
                                                      const struct surface_state *owner) {
    const struct surface_state *cur = owner;
    struct surface_state *found = NULL;
    for (unsigned depth = 0; depth < 16; ++depth) {
        struct surface_state *next = NULL;
        struct surface_state *s;
        wl_list_for_each(s, &srv->surfaces, all_link) {
            if (s != cur && surface_is_shown(s) && s->toplevel_parent == cur)
                next = s;
        }
        if (!next || next == owner)
            break;
        found = next;
        cur = next;
    }
    return found;
}

static int is_child_dialog_of_mapped_parent(const struct surface_state *s) {
    return surface_is_shown(s) && s->toplevel_parent && surface_is_shown(s->toplevel_parent);
}

static void surface_dialog_to_front(struct server_state *srv, struct surface_state *dlg) {
    if (!dlg)
        return;
    srv->seat_focused = 1;
    dlg->is_activated = 1;
    set_focused_surface(srv, dlg);
    if (dlg->xdg_toplevel)
        send_xdg_configure(dlg);
}

static void wm_v2_dispatch_event(struct server_state *srv, uint64_t packed,
                                 uint64_t local_win_id, uint64_t serial_r8,
                                 uint64_t scale_r9, uint64_t state_r10) {
    (void)serial_r8;
    (void)scale_r9;
    uint32_t t = now_msec();
    uint32_t kind = (uint32_t)(packed >> 48);
    uint32_t a = (uint32_t)((packed >> 24) & 0xffffffU);
    uint32_t b = (uint32_t)(packed & 0xffffffU);
    if (kind == CRANOS_EV_KEYBOARD) {
        // The layouts belong to all windows of the guest.
        set_keyboard(srv, a, b);
        return;
    }
    if (kind == CRANOS_EV_PING) {
        ping_programs(srv);
        return;
    }
    struct surface_state *target = find_surface_by_local_win_id(srv, (uint32_t)local_win_id);
    if (!target)
        return;

    switch (kind) {
    case 1: { /* MOTION (window-local visible geometry coords) */
        int32_t lx = (int32_t)a + (target->has_geom ? target->geom_x : 0);
        int32_t ly = (int32_t)b + (target->has_geom ? target->geom_y : 0);
        srv->pointer_x = lx;
        srv->pointer_y = ly;
        int32_t sx = lx, sy = ly;
        struct surface_state *hit = target;
        struct surface_state *child;
        wl_list_for_each_reverse(child, &target->children, sub_link) {
            if (!child->mapped || child->input_empty)
                continue;
            int32_t w, h;
            surface_effective_size(child, &w, &h);
            if (lx >= child->sub_x && lx < child->sub_x + w &&
                ly >= child->sub_y && ly < child->sub_y + h) {
                sx = lx - child->sub_x;
                sy = ly - child->sub_y;
                hit = child;
                break;
            }
        }
        if (hit != srv->pointer_surface) {
            if (srv->pointer_surface)
                send_pointer_leave(srv, srv->pointer_surface);
            srv->pointer_surface = hit;
            if (hit)
                send_pointer_enter(srv, hit, sx, sy);
        }
        if (hit && hit->resource) {
            struct wl_client *client = wl_resource_get_client(hit->resource);
            struct seat_resource *sr;
            wl_list_for_each(sr, &srv->pointers, link) {
                if (wl_resource_get_client(sr->res) != client)
                    continue;
                wl_pointer_send_motion(sr->res, t, wl_fixed_from_int(sx), wl_fixed_from_int(sy));
                if (wl_resource_get_version(sr->res) >= WL_POINTER_FRAME_SINCE_VERSION)
                    wl_pointer_send_frame(sr->res);
            }
        }
        break;
    }
    case 2: /* BUTTON */
        dispatch_button_event(srv, target, a, !!b, t);
        break;
    case 3: /* KEY */
        if (srv->focused_surface != target) {
            // Blur already released this window's keys. A late key-up must
            // leave the new window's focus and pressed keys intact.
            if (!b)
                break;
            set_focused_surface(srv, target);
        }
        dispatch_key_event(srv, a, !!b, t);
        break;
    case 4: { /* WHEEL */
        if (a < 4 || a > 7 || b == 0 || b > 32)
            break;
        uint32_t axis = (a == 4 || a == 5)
            ? WL_POINTER_AXIS_VERTICAL_SCROLL
            : WL_POINTER_AXIS_HORIZONTAL_SCROLL;
        int32_t dir = (a == 4 || a == 6) ? -1 : 1;
        wl_fixed_t val = wl_fixed_from_int(dir * 15);
        struct surface_state *pt = (srv->pointer_surface && surface_root(srv->pointer_surface) == target)
            ? srv->pointer_surface : target;
        if (pt && pt->resource) {
            struct wl_client *client = wl_resource_get_client(pt->resource);
            struct seat_resource *sr;
            wl_list_for_each(sr, &srv->pointers, link) {
                if (wl_resource_get_client(sr->res) != client)
                    continue;
                int ver = wl_resource_get_version(sr->res);
                for (uint32_t i = 0; i < b; ++i) {
                    if (ver >= WL_POINTER_AXIS_SOURCE_SINCE_VERSION)
                        wl_pointer_send_axis_source(sr->res, WL_POINTER_AXIS_SOURCE_WHEEL);
                    if (ver >= WL_POINTER_AXIS_DISCRETE_SINCE_VERSION)
                        wl_pointer_send_axis_discrete(sr->res, axis, dir);
                    wl_pointer_send_axis(sr->res, t, axis, val);
                    if (ver >= WL_POINTER_FRAME_SINCE_VERSION)
                        wl_pointer_send_frame(sr->res);
                }
            }
        }
        break;
    }
    case 5: /* RESIZE (per-window logical dimensions) */
        if (a >= 64 && b >= 64 && a <= MAX_PICTURE_W && b <= MAX_PICTURE_H) {
            target->target_w = (int32_t)a;
            target->target_h = (int32_t)b;
            target->is_activated = (state_r10 & CRANOS_STATE_ACTIVATED) != 0;
            target->is_maximized = (state_r10 & CRANOS_STATE_MAXIMIZED) != 0;
            target->wants_maximized = target->is_maximized;
            target->is_fullscreen = (state_r10 & CRANOS_STATE_FULLSCREEN) != 0;
            target->wants_fullscreen = target->is_fullscreen;
            target->is_resizing = (state_r10 & CRANOS_STATE_RESIZING) != 0;
            if (target->xdg_toplevel)
                send_xdg_configure(target);
            uint32_t number = (uint32_t)(state_r10 >> CRANOS_REQUEST_SHIFT);
            if (number) {
                if (!target->request)
                    (void)wm_v2_send_meta(target, CRANOS_META_OP_ACK_CONFIGURE,
                                          (uint64_t)number << CRANOS_REQUEST_SHIFT);
                target->request = number;
                target->request_serial = srv->serial;
            }
        }
        break;
    case 6: /* FOCUS */
        if (!a) {
            if (srv->focused_surface == target) {
                for (uint32_t i = 0; i < 8; ++i) {
                    if (srv->pressed_buttons & (1U << i))
                        dispatch_button_event(srv, NULL, 272 + i, 0, t);
                }
                for (uint32_t k = 0; k < 248; ++k) {
                    if (srv->pressed_keys[k])
                        dispatch_key_event(srv, k, 0, t);
                }
                send_keyboard_leave(srv, target);
                srv->focused_surface = NULL;
            }
            target->is_activated = 0;
            if (target->xdg_toplevel)
                send_xdg_configure(target);
        } else {
            srv->seat_focused = 1;
            target->is_activated = 1;
            set_focused_surface(srv, target);
            if (target->xdg_toplevel)
                send_xdg_configure(target);
        }
        break;
    case CRANOS_EV_CLOSE_REQUEST:
        if (a & CRANOS_CLOSE_SESSION)
            person_quits();
        if (target->xdg_toplevel) {
            struct surface_state *child = find_mapped_child_dialog(srv, target);
            if (child) {
                /* This toplevel already has an open child dialog (e.g. unsaved-work prompt):
                 * focus the dialog instead of re-sending close to the blocked parent. */
                surface_dialog_to_front(srv, child);
            } else if ((a & CRANOS_CLOSE_SESSION) && is_child_dialog_of_mapped_parent(target)) {
                /* Quit/reboot must preserve open child dialogs instead of dismissing them as Cancel. */
                surface_dialog_to_front(srv, target);
            } else {
                xdg_toplevel_send_close(target->xdg_toplevel);
            }
        } else if (target->xdg_popup) {
            xdg_popup_send_popup_done(target->xdg_popup);
        }
        break;
    case CRANOS_EV_PLACE: {
        int32_t w = (int32_t)(state_r10 & 0xffff), h = (int32_t)(state_r10 >> 16 & 0xffff);
        if (w < 64 || h < 64)
            break;
        target->place_x = (int32_t)a - (int32_t)CRANOS_PLACE_ZERO;
        target->place_y = (int32_t)b - (int32_t)CRANOS_PLACE_ZERO;
        follow_scale(srv);
        if (w != srv->work_w || h != srv->work_h) {
            srv->work_w = w;
            srv->work_h = h;
            send_screen_size(srv);
        }
        break;
    }
    case CRANOS_EV_POINTER_LEAVE:
        if (srv->pointer_surface && surface_root(srv->pointer_surface) == target) {
            send_pointer_leave(srv, srv->pointer_surface);
            srv->pointer_surface = NULL;
        }
        break;
    default:
        break;
    }
}

static int drain_hypercall_input(struct server_state *srv) {
    int any = 0;
    if (srv->wm_v2) {
        while (srv->hypercall && !srv->ending) {
            uint64_t rdx = 0, r8 = 0, r9 = 0, r10 = 0;
            uint64_t e = cranos_vmmcall_poll_v2(&rdx, &r8, &r9, &r10);
            if (!e)
                break;
            if (e == UINT64_MAX) {
                srv->ending = true;
                if (!ask_session_to_end() && srv->display)
                    wl_display_terminate(srv->display);
                break;
            }
            wm_v2_dispatch_event(srv, e, rdx, r8, r9, r10);
            any = 1;
        }
        if (any)
            srv->last_activity_ns = monotonic_ns();
        return any;
    }
    while (srv->hypercall) {
        uint64_t e = cranos_vmmcall(HC_POLL_EVENT, 0, 0, 0);
        if (!e)
            break;
        dispatch_input_event(srv, e);
        any = 1;
    }
    if (any)
        srv->last_activity_ns = monotonic_ns();
    return any;
}

static void poll_host_clipboard(struct server_state *srv);

static int has_window(const struct server_state *srv) {
    const struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (s->v2_mapped || (s->xdg_toplevel && s->mapped))
            return 1;
    }
    return 0;
}

static int on_input_timer(void *data) {
    struct server_state *srv = data;
    if (srv->first_present_written)
        tell_windows(has_window(srv));
    (void)drain_hypercall_input(srv);
    tell_answers(srv);
    poll_open_inbox(srv);
    poll_host_clipboard(srv);

    retry_mirror(srv);
    wl_display_flush_clients(srv->display);
    probe_flush(&srv->probe);
    uint64_t now = monotonic_ns();
    int wait = cranos_idle_wait_ms((now - srv->last_activity_ns) / 1000000u);
    // A program that draws all the time needs no question each millisecond. Each commit asks too.
    if (wait > 4 && now - srv->last_commit_ns < 250000000u)
        wait = 4;
    if ((srv->ready.next && !wl_list_empty(&srv->ready)) || srv->canvas_pending)
        wait = 1;
    wl_event_source_timer_update(srv->input_timer, wait);
    return 0;
}

static int on_event_fifo(int fd, uint32_t mask, void *data) {
    (void)mask;
    struct server_state *srv = data;
    unsigned char buf[256];
    int any = 0;
    for (;;) {
        ssize_t n = read(fd, buf, sizeof(buf));
        if (n <= 0)
            break;
        for (ssize_t i = 0; i < n; ++i) {
            srv->event_partial[srv->event_partial_len++] = buf[i];
            if (srv->event_partial_len == sizeof(uint64_t)) {
                uint64_t e = 0;
                memcpy(&e, srv->event_partial, sizeof(e));
                srv->event_partial_len = 0;
                if (e) {
                    dispatch_input_event(srv, e);
                    any = 1;
                }
            }
        }
    }
    if (any) {
        wl_display_flush_clients(srv->display);
        probe_flush(&srv->probe);
    }
    return 0;
}

/* ---- wl_buffer (dmabuf-backed) ---- */

static void dmabuf_buffer_free(struct dmabuf_buffer *db) {
    if (!db)
        return;
    if (db->link.next) {
        wl_list_remove(&db->link);
        db->link.next = NULL;
        db->link.prev = NULL;
    }
    struct vk_state *vk = &db->server->vk;
    if (vk->device && (db->image || db->memory)) {
        if (db->image)
            vkDestroyImage(vk->device, db->image, NULL);
        if (db->memory)
            vkFreeMemory(vk->device, db->memory, NULL);
    }
    if (db->sync_fd >= 0)
        close(db->sync_fd);
    free(db);
}

static void release_reader(struct dmabuf_buffer *db) {
    if (--db->readers)
        return;
    if (!db->resource)
        dmabuf_buffer_free(db);
    else if (!db->server->shutting_down)
        wl_buffer_send_release(db->resource);
}

static void cancel_queued(struct surface_state *s) {
    if (!s->queued)
        return;
    clear_late_buffer(&s->late);
    wl_list_remove(&s->ready_link);
    wl_list_init(&s->ready_link);
    release_reader(s->queued);
    s->queued = NULL;
}

static void dmabuf_buffer_destroy_handler(struct wl_resource *res) {
    struct dmabuf_buffer *db = wl_resource_get_user_data(res);
    db->resource = NULL;
    if (!db->readers) {
        dmabuf_buffer_free(db);
        return;
    }

    // Keep the image alive while removing queued references. Only a submitted
    // transfer may retain the image beyond the lifetime of the resource.
    ++db->readers;
    struct surface_state *s;
    wl_list_for_each(s, &db->server->surfaces, all_link) {
        if (s->queued == db)
            cancel_queued(s);
    }
    release_reader(db);
}

static const struct wl_buffer_interface dmabuf_buffer_impl = {
    .destroy = destroy_resource_cb,
};

/* ---- wl_region ---- */

static void region_add(struct wl_client *c, struct wl_resource *r,
                       int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c; (void)x; (void)y;
    struct region_state *reg = wl_resource_get_user_data(r);
    if (reg && w > 0 && h > 0)
        reg->has_rect = 1;
}

static void region_subtract(struct wl_client *c, struct wl_resource *r,
                            int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c; (void)r; (void)x; (void)y; (void)w; (void)h;
}

static void region_destroy_handler(struct wl_resource *r) {
    free(wl_resource_get_user_data(r));
}

static const struct wl_region_interface region_impl = {
    .destroy = destroy_resource_cb,
    .add = region_add,
    .subtract = region_subtract,
};

/* ---- wl_surface / wl_compositor ---- */

static void on_pending_buffer_destroy(struct wl_listener *listener, void *data) {
    (void)data;
    struct surface_state *s = wl_container_of(listener, s, pending_destroy);
    s->pending_buffer = NULL;
    s->has_pending_buffer = 0;
}

static void clear_pending_buffer(struct surface_state *s) {
    if (s->pending_buffer) {
        wl_list_remove(&s->pending_destroy.link);
        s->pending_buffer = NULL;
    }
    s->has_pending_buffer = 0;
}

static void on_frame_cb_destroy(struct wl_listener *listener, void *data) {
    struct wl_resource *res = data;
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s)
        return;
    for (int i = 0; i < MAX_FRAME_CBS; ++i) {
        if (s->frame_cbs[i] == res) {
            s->frame_cbs[i] = NULL;
            wl_list_remove(&listener->link);
            return;
        }
    }
}

static int ingest_shm_buffer(struct surface_state *s, struct wl_shm_buffer *shm) {
    int32_t w = wl_shm_buffer_get_width(shm);
    int32_t h = wl_shm_buffer_get_height(shm);
    int32_t stride = wl_shm_buffer_get_stride(shm);
    uint32_t fmt = wl_shm_buffer_get_format(shm);
    if (w <= 0 || h <= 0 || w > MAX_BUFFER_W || h > MAX_BUFFER_H)
        return -1;
    if (fmt != WL_SHM_FORMAT_XRGB8888 && fmt != WL_SHM_FORMAT_ARGB8888)
        return -1;
    if (stride < w * 4)
        return -1;

    uint32_t *target = s->pixels;
    int new_alloc = 0;
    if (!target || s->buf_w != w || s->buf_h != h) {
        target = malloc((size_t)w * (size_t)h * sizeof(uint32_t));
        if (!target)
            return -1;
        new_alloc = 1;
    }

    int has_alpha = (fmt == WL_SHM_FORMAT_ARGB8888);
    wl_shm_buffer_begin_access(shm);
    const unsigned char *base = wl_shm_buffer_get_data(shm);
    for (int32_t y = 0; y < h; ++y) {
        const uint32_t *src = (const uint32_t *)(base + (size_t)y * (size_t)stride);
        uint32_t *dst = target + (size_t)y * (size_t)w;
        if (has_alpha) {
            memcpy(dst, src, (size_t)w * sizeof(uint32_t));
        } else {
            for (int32_t x = 0; x < w; ++x)
                dst[x] = src[x] | 0xff000000U;
        }
    }
    wl_shm_buffer_end_access(shm);
    if (new_alloc) {
        free(s->pixels);
        s->pixels = target;
        s->buf_w = w;
        s->buf_h = h;
    }
    if (s->server->vk.retained_owner == s)
        s->server->vk.retained_owner = NULL;
    s->has_alpha = has_alpha;
    return 0;
}

static int apply_readback(struct surface_state *s, struct dmabuf_buffer *db) {
    /* Keep the previous surface buffer intact until Vulkan readback succeeds. */
    uint32_t *target = s->pixels;
    int new_alloc = 0;
    if (!target || s->buf_w != db->width || s->buf_h != db->height) {
        target = malloc((size_t)db->width * (size_t)db->height * sizeof(uint32_t));
        if (!target)
            return -1;
        new_alloc = 1;
    }
    int has_alpha = 0;
    int rc = copy_readback(&s->server->vk, db, target, &has_alpha);
    if (rc) {
        if (new_alloc)
            free(target);
        return rc;
    }
    if (new_alloc) {
        free(s->pixels);
        s->pixels = target;
        s->buf_w = db->width;
        s->buf_h = db->height;
    }
    if (s->server->vk.retained_owner == s)
        s->server->vk.retained_owner = NULL;
    s->has_alpha = has_alpha;
    return 0;
}

static void surface_destroy_handler(struct wl_resource *res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s)
        return;
    struct server_state *srv = s->server;
    if (srv->vk.retained_owner == s)
        srv->vk.retained_owner = NULL;
    output_forget(&srv->vk.output, s);
    int was_visible = !s->is_cursor &&
                      ((s->mapped && (s->xdg_toplevel != NULL || s->xdg_popup != NULL || s->parent != NULL)) ||
                       (s->xdg_toplevel != NULL && !wl_list_empty(&s->children)));

    if (s->xdg_dialog) {
        wl_resource_set_user_data(s->xdg_dialog, NULL);
        s->xdg_dialog = NULL;
    }
    s->is_modal = 0;
    if (s->xdg_toplevel) {
        wl_resource_set_user_data(s->xdg_toplevel, NULL);
        s->xdg_toplevel = NULL;
    }
    if (s->xdg_popup) {
        wl_resource_set_user_data(s->xdg_popup, NULL);
        s->xdg_popup = NULL;
    }
    if (s->xdg_surface) {
        wl_resource_set_user_data(s->xdg_surface, NULL);
        s->xdg_surface = NULL;
    }
    if (s->subsurface) {
        wl_resource_set_user_data(s->subsurface, NULL);
        s->subsurface = NULL;
    }
    if (s->fractional) {
        wl_resource_set_user_data(s->fractional, NULL);
        s->fractional = NULL;
    }
    if (s->viewport) {
        wl_resource_set_user_data(s->viewport, NULL);
        s->viewport = NULL;
    }
    if (s->parent) {
        wl_list_remove(&s->sub_link);
        wl_list_init(&s->sub_link);
        s->parent = NULL;
    }
    struct surface_state *child, *tmp;
    wl_list_for_each_safe(child, tmp, &s->children, sub_link) {
        wl_list_remove(&child->sub_link);
        wl_list_init(&child->sub_link);
        child->parent = NULL;
    }
    struct surface_state *other;
    wl_list_for_each(other, &srv->surfaces, all_link) {
        if (other->popup_parent == s)
            other->popup_parent = NULL;
        if (other->toplevel_parent == s) {
            other->toplevel_parent = NULL;
            other->is_modal = 0;
        }
    }
    wm_v2_unmap_surface(s);

    if (srv->pointer_surface == s)
        srv->pointer_surface = NULL;
    if (srv->focused_surface == s)
        srv->focused_surface = NULL;
    if (!srv->wm_v2 && !srv->shutting_down && !window_ready(srv->focused_surface))
        set_focused_surface(srv, next_window(srv, s));

    wl_list_remove(&s->all_link);
    cancel_queued(s);
    if (srv->transfer.surface == s)
        srv->transfer.surface = NULL;
    clear_pending_buffer(s);
    for (int i = 0; i < MAX_FRAME_CBS; ++i) {
        if (s->frame_cbs[i]) {
            wl_list_remove(&s->frame_destroy[i].link);
            wl_resource_set_user_data(s->frame_cbs[i], NULL);
            s->frame_cbs[i] = NULL;
        }
    }
    free(s->win_pixels);
    free(s->pixels);
    free(s);
    if (was_visible && !srv->wm_v2)
        present_canvas(srv);
}

static void surface_attach(struct wl_client *client, struct wl_resource *res,
                           struct wl_resource *buffer, int32_t x, int32_t y) {
    (void)client; (void)x; (void)y;
    struct surface_state *s = wl_resource_get_user_data(res);
    clear_pending_buffer(s);
    s->has_pending_buffer = 1;
    if (buffer) {
        s->pending_buffer = buffer;
        s->pending_destroy.notify = on_pending_buffer_destroy;
        wl_resource_add_destroy_listener(buffer, &s->pending_destroy);
    }
}

static void surface_damage(struct wl_client *client, struct wl_resource *res,
                           int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)client; (void)res; (void)x; (void)y; (void)w; (void)h;
}

static void surface_frame(struct wl_client *client, struct wl_resource *res, uint32_t cb_id) {
    struct surface_state *s = wl_resource_get_user_data(res);
    struct wl_resource *cb = wl_resource_create(client, &wl_callback_interface, 1, cb_id);
    if (!cb) {
        wl_client_post_no_memory(client);
        return;
    }
    for (int i = 0; i < MAX_FRAME_CBS; ++i) {
        if (!s->frame_cbs[i]) {
            s->frame_cbs[i] = cb;
            wl_resource_set_user_data(cb, s);
            s->frame_destroy[i].notify = on_frame_cb_destroy;
            wl_resource_add_destroy_listener(cb, &s->frame_destroy[i]);
            return;
        }
    }
    wl_callback_send_done(cb, now_msec());
    wl_resource_destroy(cb);
}

static void surface_set_opaque_region(struct wl_client *c, struct wl_resource *r,
                                      struct wl_resource *reg) {
    (void)c; (void)r; (void)reg;
}

static void surface_set_input_region(struct wl_client *c, struct wl_resource *r,
                                     struct wl_resource *reg) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!reg) {
        s->pending_input_empty = 0;
    } else {
        struct region_state *rs = wl_resource_get_user_data(reg);
        s->pending_input_empty = (rs && !rs->has_rect) ? 1 : 0;
    }
}

static void send_xdg_configure(struct surface_state *s) {
    if (!s->xdg_surface)
        return;
    if (s->xdg_toplevel) {
        struct wl_array states;
        wl_array_init(&states);
        if (s->server && s->server->wm_v2) {
            if (s->is_activated) {
                uint32_t *st = wl_array_add(&states, sizeof(*st));
                if (st) *st = XDG_TOPLEVEL_STATE_ACTIVATED;
            }
            if (s->is_maximized) {
                uint32_t *st = wl_array_add(&states, sizeof(*st));
                if (st) *st = XDG_TOPLEVEL_STATE_MAXIMIZED;
            }
            if (s->is_fullscreen) {
                uint32_t *st = wl_array_add(&states, sizeof(*st));
                if (st) *st = XDG_TOPLEVEL_STATE_FULLSCREEN;
            }
            if (s->is_resizing) {
                uint32_t *st = wl_array_add(&states, sizeof(*st));
                if (st) *st = XDG_TOPLEVEL_STATE_RESIZING;
            }
            // The title bar of the desktop lies directly over the picture and the desktop draws the edge
            // and the shadow. A program with neighbors at all sides draws square corners and no shadow.
            if (wl_resource_get_version(s->xdg_toplevel) >= XDG_TOPLEVEL_STATE_TILED_LEFT_SINCE_VERSION) {
                static const uint32_t sides[] = { XDG_TOPLEVEL_STATE_TILED_LEFT, XDG_TOPLEVEL_STATE_TILED_RIGHT,
                                                  XDG_TOPLEVEL_STATE_TILED_TOP, XDG_TOPLEVEL_STATE_TILED_BOTTOM };
                void *st = wl_array_add(&states, sizeof(sides));
                if (st) memcpy(st, sides, sizeof(sides));
            }
            xdg_toplevel_send_configure(s->xdg_toplevel, s->target_w, s->target_h, &states);
        } else {
            uint32_t *st = wl_array_add(&states, 2 * sizeof(*st));
            if (st) {
                st[0] = XDG_TOPLEVEL_STATE_ACTIVATED;
                st[1] = XDG_TOPLEVEL_STATE_MAXIMIZED;
            }
            xdg_toplevel_send_configure(s->xdg_toplevel, s->server->width, s->server->height, &states);
        }
        wl_array_release(&states);
        xdg_surface_send_configure(s->xdg_surface, ++s->server->serial);
        s->configured = 1;
    } else if (s->xdg_popup) {
        xdg_popup_send_configure(s->xdg_popup, s->popup_rel_x, s->popup_rel_y, s->popup_w, s->popup_h);
        xdg_surface_send_configure(s->xdg_surface, ++s->server->serial);
        s->configured = 1;
    }
}

static void fire_frame_callbacks(struct surface_state *s, uint32_t t) {
    for (int i = 0; i < MAX_FRAME_CBS; ++i) {
        if (s->frame_cbs[i]) {
            struct wl_resource *cb = s->frame_cbs[i];
            s->frame_cbs[i] = NULL;
            wl_list_remove(&s->frame_destroy[i].link);
            wl_resource_set_user_data(cb, NULL);
            wl_callback_send_done(cb, t);
            wl_resource_destroy(cb);
        }
    }
}

// A synchronized child changes visibility on the parent commit.
// The GPU fence can complete on either side of that commit.
static void set_mapped(struct surface_state *s, int mapped, int latched) {
    if (s->parent && s->sub_sync && !latched) {
        s->pending_map = mapped ? MAP_SHOW : MAP_HIDE;
        return;
    }
    s->mapped = mapped;
    s->pending_map = MAP_UNCHANGED;
}

static void latch_mapping(struct surface_state *s) {
    if (s->pending_map != MAP_UNCHANGED)
        set_mapped(s, s->pending_map == MAP_SHOW, 1);
}

static void update_surface(struct surface_state *s, int active, int was_ready, int updated, int latched) {
    struct server_state *srv = s->server;
    struct surface_state *root = surface_root(s);
    if (srv->wm_v2) {
        int should_present = updated && (!s->parent || !s->sub_sync || latched);
        if (!s->parent && !wl_list_empty(&s->children))
            should_present = 1;
        if (root->xdg_toplevel) {
            int ready = window_ready(root);
            if (!ready && root->v2_mapped) {
                wm_v2_unmap_surface(root);
            } else if (ready && (should_present || !root->v2_mapped)) {
                if (!root->v2_mapped) {
                    root->is_activated = 1;
                    set_focused_surface(srv, root);
                }
                wm_v2_present_window(root);
            }
        } else if (root->xdg_popup) {
            if (!root->mapped && root->v2_mapped) {
                wm_v2_unmap_surface(root);
            } else if (root->mapped && (should_present || !root->v2_mapped)) {
                wm_v2_present_window(root);
            }
        }
        return;
    }
    if (srv->switch_windows && root->xdg_toplevel) {
        int ready = window_ready(root);
        if (ready && (!srv->focused_surface || !was_ready))
            set_focused_surface(srv, root);
        else if (!ready && srv->focused_surface == root)
            set_focused_surface(srv, next_window(srv, root));
    } else if (!srv->focused_surface && window_ready(root)) {
        set_focused_surface(srv, root);
    }

    /* Composite immediately for roots, popups, and desync subsurfaces. */
    int should_present = updated && (!s->parent || !s->sub_sync || latched);
    if (!s->parent && !wl_list_empty(&s->children))
        should_present = 1;
    // Keep the background client's buffers and frame callbacks current.
    // Only an active tree or a focus change needs a new desktop frame.
    if (should_present && (!srv->switch_windows || active ||
                           root == srv->focused_surface || popup_visible(srv, root)))
        present_canvas(srv);
}

static int poll_readback(void *data);
static void buffer_ready(struct late_buffer *late, enum outcome result);

static void stop_readback(struct server_state *srv) {
    srv->vk.lost = 1;
    wl_display_terminate(srv->display);
}

static int watch_producer(struct surface_state *s) {
    uint64_t elapsed_ms = (monotonic_ns() - s->wait_start) / 1000000;
    unsigned limit = vk_readback_sync_timeout_ms() + 2000;
    return elapsed_ms < limit &&
           defer_buffer(&s->late, wl_display_get_event_loop(s->server->display),
                        s->queued->sync_fd, limit - elapsed_ms, buffer_ready);
}

static int on_fence_timerfd(int fd, uint32_t mask, void *data) {
    (void)mask;
    uint64_t expirations = 0;
    ssize_t n = read(fd, &expirations, sizeof(expirations));
    (void)n;
    return poll_readback(data);
}

static int arm_fence_timer(struct server_state *srv, uint64_t delay_ns) {
    if (!srv->fence_timer) {
        int tfd = timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC);
        if (tfd >= 0) {
            srv->fence_timer = wl_event_loop_add_fd(
                wl_display_get_event_loop(srv->display), tfd, WL_EVENT_READABLE,
                on_fence_timerfd, srv);
            if (srv->fence_timer) {
                srv->fence_timer_fd = tfd + 1;
            } else {
                close(tfd);
                return -1;
            }
        } else {
            srv->fence_timer_fd = 0;
            srv->fence_timer = wl_event_loop_add_timer(
                wl_display_get_event_loop(srv->display), poll_readback, srv);
            if (!srv->fence_timer)
                return -1;
        }
    }
    if (srv->fence_timer_fd > 0) {
        struct itimerspec its = {
            .it_value = {
                .tv_sec = (time_t)(delay_ns / 1000000000ULL),
                .tv_nsec = (long)(delay_ns % 1000000000ULL),
            },
        };
        return timerfd_settime(srv->fence_timer_fd - 1, 0, &its, NULL);
    }
    int ms = (int)((delay_ns + 999999ULL) / 1000000ULL);
    if (ms < 1)
        ms = 1;
    return wl_event_source_timer_update(srv->fence_timer, ms);
}

static void start_next_readback(struct server_state *srv) {
    while (!srv->transfer.buffer && !wl_list_empty(&srv->ready) && !srv->vk.lost) {
        // Leave one replaceable commit per surface in the existing queue.
        // The normal commit path still fires callbacks and releases superseded
        // buffers. An in-flight transfer always runs to its fence.
        if (srv->started && !display_ready(srv))
            return;
        struct surface_state *s = wl_container_of(srv->ready.next, s, ready_link);
        struct dmabuf_buffer *db = s->queued;
        wl_list_remove(&s->ready_link);
        wl_list_init(&s->ready_link);
        // Recheck just before submission. A different producer may have
        // acquired the image while this surface waited behind another.
        enum outcome ready = buffer_status(db->sync_fd);
        if (ready != FINISHED) {
            if (ready == EXPIRED && watch_producer(s))
                continue;
            timing_end(&srv->timing, BUFFER_READY, s->wait_start, ready);
            cancel_queued(s);
            continue;
        }
        s->queued = NULL;
        const uint64_t poll_ns = 200000ULL;
        srv->transfer.due = monotonic_ns() + poll_ns;
        // Arm before submitting. Failure must leave the image safe to release.
        if (arm_fence_timer(srv, poll_ns) < 0) {
            release_reader(db);
            stop_readback(srv);
            return;
        }
        if (submit_readback(srv, db)) {
            srv->vk.output.recorded = NULL;
            release_reader(db);
            if (srv->vk.lost)
                stop_readback(srv);
            continue;
        }
        srv->transfer.commit = s->wait_start;
        srv->transfer.buffer = db;
        srv->transfer.surface = s;
        srv->transfer.latched = s->latched;
        srv->transfer.answer = s->queued_answer;
    }
}

// The fence already signalled. Neither query retrieval nor clock calibration
// belongs to the interval ending at the first successful vkGetFenceStatus.
static struct gpu_sample gpu_sample(struct vk_state *vk, const struct readback *job,
                                    uint64_t polled, uint64_t observed) {
    struct gpu_sample sample = {0};
    VkCalibratedTimestampInfoEXT domains[2] = {
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, NULL, VK_TIME_DOMAIN_DEVICE_EXT},
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, NULL, VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT},
    };
    uint64_t ticks[2], pair[2], deviation;
    if (vkGetQueryPoolResults(vk->device, vk->timestamps, 0, 2, sizeof(ticks), ticks,
                              sizeof(*ticks), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS ||
        vk->calibrate(vk->device, 2, domains, pair, &deviation) != VK_SUCCESS ||
        !split_fence(&sample, job->start, observed, job->due, polled, ticks, pair,
                     deviation, vk->timestamp_period)) {
        fprintf(stderr, "wl_headless: missing or inconsistent GPU timestamp pair\n");
    }
    if (sample.work_ns)
        finish_sample(&sample, &job->history, job->submitted, polled, observed);
    return sample;
}

static int poll_readback(void *data) {
    struct server_state *srv = data;
    struct readback *job = &srv->transfer;
    if (!job->buffer)
        return 0;
    uint64_t polled = srv->vk.timestamps ? monotonic_ns() : 0;
    VkResult status = vkGetFenceStatus(srv->vk.device, srv->vk.fence);
    uint64_t now = monotonic_ns();
    if (srv->vk.timestamps) {
        // The first timer was armed before submission. Exclude time spent
        // inside vkQueueSubmit from the fence observation interval.
        uint64_t due = job->due > job->submitted ? job->due : job->submitted;
        record_poll(&job->history, due, polled, now, status == VK_NOT_READY);
    }
    if (status == VK_NOT_READY) {
        if (!job->expired && now - job->submitted >= vk_readback_fence_timeout_ns()) {
            // Discard the overdue frame but keep polling until it is safe to
            // reuse its resources. A blocked queue must not block input.
            job->expired = 1;
            job->surface = NULL;
            timing_record_phase(&srv->timing, FENCE_WAIT, job->submitted, now, EXPIRED);
            timing_record_phase(&srv->timing, READBACK, job->start, now, EXPIRED);
            fprintf(stderr, "wl_headless: readback fence timed out\n");
        }
        uint64_t retry_ns = job->expired ? 16000000ULL : 200000ULL;
        job->due = now + retry_ns;
        if (arm_fence_timer(srv, retry_ns) == 0)
            return 0;
        status = VK_ERROR_UNKNOWN;
    }
    if (!job->expired) {
        enum outcome result = status == VK_SUCCESS ? FINISHED : FAILED;
        struct timing_record fence = {job->submitted, now - job->submitted, FENCE_WAIT, result, {0}};
        if (srv->vk.timestamps && status == VK_SUCCESS)
            fence.gpu = gpu_sample(&srv->vk, job, polled, now);
        timing_write(&srv->timing, fence);
        timing_record_phase(&srv->timing, READBACK, job->start, now, result);
    }
    if (status != VK_SUCCESS) {
        // Keep all references until shutdown drains the device.
        fprintf(stderr, "wl_headless: readback fence failed (%d)\n", status);
        stop_readback(srv);
        return 0;
    }
    job->observed = now;
    struct surface_state *s = job->surface;
    if (s) {
        struct surface_state *root = surface_root(s);
        int was_ready = window_ready(root);
        int active = root == srv->focused_surface || popup_visible(srv, root);
        if (!present_transfer(s, job, cranos_vmmcall) && !apply_readback(s, job->buffer)) {
            s->answered = job->answer;
            set_mapped(s, 1, job->latched);
            update_surface(s, active, was_ready, 1, job->latched);
        }
    }
    struct venus_output *out = &srv->vk.output;
    if (out->recorded) {
        // Completion returns the dedicated image to external ownership
        // even when the original surface disappeared during submission.
        struct output_image *t = out->recorded;
        out->recorded = NULL;
        t->external = 1;
        if (s && (!s->parent || !s->sub_sync || job->latched)) {
            output_forget(out, s);
            t->owner = s;
            t->age = ++out->age;
            t->width = job->buffer->width;
            t->height = job->buffer->height;
            t->format = job->buffer->format;
            if (out->probe) {
                const uint32_t *samples = srv->vk.staging.ptr;
                memcpy(t->samples, samples + (size_t)t->width * t->height, sizeof(t->samples));
            }
        }
        output_focus(srv);
    }
    release_reader(job->buffer);
    *job = (struct readback){0};
    start_next_readback(srv);
    return 0;
}

static void buffer_ready(struct late_buffer *late, enum outcome result) {
    struct surface_state *s = wl_container_of(late, s, late);
    struct server_state *srv = s->server;
    uint64_t now = monotonic_ns();
    // Preserve the original slow-buffer diagnostic during the extra grace period.
    enum outcome measured = result;
    if (result == FINISHED && now - s->wait_start > (uint64_t)vk_readback_sync_timeout_ms() * 1000000)
        measured = EXPIRED;
    timing_record_phase(&srv->timing, BUFFER_READY, s->wait_start, now, measured);
    if (result != FINISHED) {
        cancel_queued(s);
        return;
    }
    wl_list_insert(srv->ready.prev, &s->ready_link);
    start_next_readback(srv);
}

static void queue_readback(struct surface_state *s, struct dmabuf_buffer *db) {
    struct server_state *srv = s->server;
    if (srv->vk.lost || srv->vk.detached || !db->imported || db->sync_fd < 0) {
        release_reader(db);
        return;
    }
    s->queued = db;
    s->latched = !s->parent || !s->sub_sync;
    s->wait_start = monotonic_ns();
    enum outcome ready = buffer_status(db->sync_fd);
    if (ready == EXPIRED) {
        if (watch_producer(s))
            return;
        ready = FAILED;
    }
    buffer_ready(&s->late, ready);
}

// Toplevel surfaces fill the canvas. A popup's window can be inset
// from its surface by the width of a shadow on each side.
static int64_t window_origin(const struct surface_state *s, int vertical) {
    if (!s)
        return 0;
    return vertical ? (int64_t)s->popup_y + s->geom_y : (int64_t)s->popup_x + s->geom_x;
}

static void commit_geometry(struct surface_state *s) {
    s->geom_x = s->pending_geom_x;
    s->geom_y = s->pending_geom_y;
    s->geom_w = s->pending_geom_w;
    s->geom_h = s->pending_geom_h;
    s->has_geom = s->pending_has_geom;
    if (s->xdg_popup) {
        s->popup_x = coordinate(window_origin(s->popup_parent, 0) + s->popup_rel_x - s->geom_x);
        s->popup_y = coordinate(window_origin(s->popup_parent, 1) + s->popup_rel_y - s->geom_y);
    }
}

/* An older picture can still wait for the GPU. It must not pass as the answer of this commit.
 * Returns 1 when the picture on the screen is the answer and has the requested size. The program
 * may then draw no other picture, so this one goes to the desktop again. */
static int commit_answer(struct surface_state *s) {
    struct readback *job = &s->server->transfer;
    if (s->queued || s->has_pending_buffer) {
        s->queued_answer = s->acked;
    } else if (job->surface == s) {
        job->answer = s->acked;
    } else if (s->answered != s->acked) {
        s->answered = s->acked;
        return s->shown_w == s->target_w && s->shown_h == s->target_h;
    }
    return 0;
}

static void surface_commit(struct wl_client *client, struct wl_resource *res) {
    (void)client;
    struct surface_state *s = wl_resource_get_user_data(res);
    struct server_state *srv = s->server;
    srv->last_commit_ns = monotonic_ns();
    if (srv->hypercall)
        (void)drain_hypercall_input(srv);

    commit_geometry(s);
    if ((s->xdg_toplevel || s->xdg_popup) && !s->configured)
        send_xdg_configure(s);

    s->input_empty = s->pending_input_empty;
    s->scale = s->pending_scale;
    s->vp_w = s->pending_vp_w;
    s->vp_h = s->pending_vp_h;

    struct surface_state *root = surface_root(s);
    int was_ready = window_ready(root);
    /* Apply double-buffered subsurface positions on parent commit. */
    struct surface_state *child;
    wl_list_for_each(child, &s->children, sub_link) {
        latch_mapping(child);
        if (child->queued)
            child->latched = 1;
        if (srv->transfer.surface == child)
            srv->transfer.latched = 1;
        child->sub_x = child->pending_sub_x;
        child->sub_y = child->pending_sub_y;
    }

    int active = root == srv->focused_surface || popup_visible(srv, root);
    int updated = commit_answer(s);
    if (s->has_pending_buffer) {
        output_forget(&srv->vk.output, s);
        struct wl_resource *buf = s->pending_buffer;
        struct dmabuf_buffer *db = NULL;
        if (buf && wl_resource_instance_of(buf, &wl_buffer_interface, &dmabuf_buffer_impl))
            db = wl_resource_get_user_data(buf);
        // Acquire before dropping a previous use of the same wl_buffer.
        if (db) {
            db->resource = buf;
            ++db->readers;
        }
        cancel_queued(s);
        // A completed older GPU frame can still precede a queued one. Never
        // paint over a newer synchronous commit or an explicit unmap.
        if (!db && srv->transfer.surface == s)
            srv->transfer.surface = NULL;
        clear_pending_buffer(s);
        if (!buf || (db && !srv->vk.enabled)) {
            if (db)
                release_reader(db);
            // A window or a menu without a picture is closed. Its next commit opens it again.
            if (!buf && s->mapped && !s->parent)
                s->configured = 0;
            set_mapped(s, 0, 0);
            updated = 1;
        } else {
            struct wl_shm_buffer *shm = wl_shm_buffer_get(buf);
            if (shm) {
                if (srv->verbose) {
                    fprintf(stderr, "wl_headless: commit shm %dx%d sub=%d sync=%d vp=%dx%d\n",
                            wl_shm_buffer_get_width(shm), wl_shm_buffer_get_height(shm),
                            s->parent != NULL, s->sub_sync, s->vp_w, s->vp_h);
                }
                if (ingest_shm_buffer(s, shm) == 0) {
                    set_mapped(s, 1, 0);
                    s->answered = s->acked;
                    updated = 1;
                }
            } else if (db) {
                queue_readback(s, db);
            }
            if (!db)
                wl_buffer_send_release(buf);
        }
    }

    update_surface(s, active, was_ready, updated, 0);

    uint32_t t = now_msec();
    fire_frame_callbacks(s, t);
    if (!s->parent) {
        wl_list_for_each(child, &s->children, sub_link)
            fire_frame_callbacks(child, t);
    }
}

static void surface_set_buffer_transform(struct wl_client *c, struct wl_resource *r, int32_t t) {
    (void)c; (void)r; (void)t;
}

static void surface_set_buffer_scale(struct wl_client *c, struct wl_resource *r, int32_t sc) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (sc > 0)
        s->pending_scale = sc;
}

static void surface_damage_buffer(struct wl_client *c, struct wl_resource *r,
                                  int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c; (void)r; (void)x; (void)y; (void)w; (void)h;
}

static void surface_offset(struct wl_client *c, struct wl_resource *r, int32_t x, int32_t y) {
    (void)c; (void)r; (void)x; (void)y;
}

static const struct wl_surface_interface surface_impl = {
    .destroy = destroy_resource_cb,
    .attach = surface_attach,
    .damage = surface_damage,
    .frame = surface_frame,
    .set_opaque_region = surface_set_opaque_region,
    .set_input_region = surface_set_input_region,
    .commit = surface_commit,
    .set_buffer_transform = surface_set_buffer_transform,
    .set_buffer_scale = surface_set_buffer_scale,
    .damage_buffer = surface_damage_buffer,
    .offset = surface_offset,
};

static void compositor_create_surface(struct wl_client *client, struct wl_resource *res,
                                      uint32_t id) {
    struct server_state *srv = wl_resource_get_user_data(res);
    struct surface_state *s = calloc(1, sizeof(*s));
    if (!s) {
        wl_client_post_no_memory(client);
        return;
    }
    s->server = srv;
    s->scale = 1;
    s->pending_scale = 1;
    s->sub_sync = 1;
    wl_list_init(&s->ready_link);
    wl_list_init(&s->children);
    wl_list_init(&s->sub_link);
    struct wl_resource *sr = wl_resource_create(client, &wl_surface_interface,
                                                wl_resource_get_version(res), id);
    if (!sr) {
        free(s);
        wl_client_post_no_memory(client);
        return;
    }
    s->resource = sr;
    wl_list_insert(srv->surfaces.prev, &s->all_link);
    wl_resource_set_implementation(sr, &surface_impl, s, surface_destroy_handler);
}

static void compositor_create_region(struct wl_client *client, struct wl_resource *res,
                                     uint32_t id) {
    struct region_state *reg = calloc(1, sizeof(*reg));
    if (!reg) {
        wl_client_post_no_memory(client);
        return;
    }
    struct wl_resource *rr = wl_resource_create(client, &wl_region_interface,
                                                wl_resource_get_version(res), id);
    if (!rr) {
        free(reg);
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(rr, &region_impl, reg, region_destroy_handler);
}

static const struct wl_compositor_interface compositor_impl = {
    .create_surface = compositor_create_surface,
    .create_region = compositor_create_region,
};

static void bind_compositor(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 4 ? version : 4;
    struct wl_resource *res = wl_resource_create(client, &wl_compositor_interface, (int)v, id);
    if (res)
        wl_resource_set_implementation(res, &compositor_impl, data, NULL);
}

/* ---- wl_subcompositor / wl_subsurface ---- */

static void subsurface_set_position(struct wl_client *c, struct wl_resource *r,
                                    int32_t x, int32_t y) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (s) {
        s->pending_sub_x = x;
        s->pending_sub_y = y;
        if (!s->sub_sync) {
            s->sub_x = x;
            s->sub_y = y;
        }
    }
}

static void subsurface_place_above(struct wl_client *c, struct wl_resource *r,
                                   struct wl_resource *sib_res) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    struct surface_state *sib = sib_res ? wl_resource_get_user_data(sib_res) : NULL;
    if (!s || !s->parent || !sib)
        return;
    if (sib == s->parent) {
        wl_list_remove(&s->sub_link);
        wl_list_insert(&s->parent->children, &s->sub_link);
    } else if (sib->parent == s->parent && sib != s) {
        wl_list_remove(&s->sub_link);
        wl_list_insert(&sib->sub_link, &s->sub_link);
    }
}

static void subsurface_place_below(struct wl_client *c, struct wl_resource *r,
                                   struct wl_resource *sib_res) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    struct surface_state *sib = sib_res ? wl_resource_get_user_data(sib_res) : NULL;
    if (!s || !s->parent || !sib)
        return;
    if (sib == s->parent) {
        wl_list_remove(&s->sub_link);
        wl_list_insert(&s->parent->children, &s->sub_link);
    } else if (sib->parent == s->parent && sib != s) {
        wl_list_remove(&s->sub_link);
        wl_list_insert(sib->sub_link.prev, &s->sub_link);
    }
}

static void subsurface_set_sync(struct wl_client *c, struct wl_resource *r) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (s)
        s->sub_sync = 1;
}

static void subsurface_set_desync(struct wl_client *c, struct wl_resource *r) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    s->sub_sync = 0;
    if (s->pending_map != MAP_UNCHANGED) {
        struct surface_state *root = surface_root(s);
        int was_ready = window_ready(root);
        latch_mapping(s);
        update_surface(s, root == s->server->focused_surface, was_ready, 1, 1);
    }
}

static void subsurface_destroy_handler(struct wl_resource *r) {
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    int was_visible = s->mapped && s->parent != NULL;
    struct server_state *srv = s->server;
    if (s->subsurface == r)
        s->subsurface = NULL;
    if (s->parent) {
        wl_list_remove(&s->sub_link);
        wl_list_init(&s->sub_link);
        s->parent = NULL;
    }
    set_mapped(s, 0, 1);
    if (srv->switch_windows && !srv->shutting_down && !window_ready(srv->focused_surface))
        set_focused_surface(srv, next_window(srv, s));
    if (was_visible)
        present_canvas(srv);
}

static const struct wl_subsurface_interface subsurface_impl = {
    .destroy = destroy_resource_cb,
    .set_position = subsurface_set_position,
    .place_above = subsurface_place_above,
    .place_below = subsurface_place_below,
    .set_sync = subsurface_set_sync,
    .set_desync = subsurface_set_desync,
};

static void subcompositor_get_subsurface(struct wl_client *client, struct wl_resource *res,
                                         uint32_t id, struct wl_resource *surf_res,
                                         struct wl_resource *parent_res) {
    struct surface_state *s = wl_resource_get_user_data(surf_res);
    struct surface_state *parent = wl_resource_get_user_data(parent_res);
    if (!s || !parent || s == parent || s->subsurface || s->xdg_surface) {
        wl_resource_post_error(res, WL_SUBCOMPOSITOR_ERROR_BAD_SURFACE, "invalid subsurface");
        return;
    }
    if (surface_root(parent) == s) {
        wl_resource_post_error(res, WL_SUBCOMPOSITOR_ERROR_BAD_SURFACE, "cyclic subsurface");
        return;
    }
    struct wl_resource *sr = wl_resource_create(client, &wl_subsurface_interface, 1, id);
    if (!sr) {
        wl_client_post_no_memory(client);
        return;
    }
    s->subsurface = sr;
    s->parent = parent;
    s->sub_sync = 1;
    wl_list_insert(parent->children.prev, &s->sub_link);
    wl_resource_set_implementation(sr, &subsurface_impl, s, subsurface_destroy_handler);
}

static const struct wl_subcompositor_interface subcompositor_impl = {
    .destroy = destroy_resource_cb,
    .get_subsurface = subcompositor_get_subsurface,
};

static void bind_subcompositor(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    (void)version;
    struct wl_resource *res = wl_resource_create(client, &wl_subcompositor_interface, 1, id);
    if (res)
        wl_resource_set_implementation(res, &subcompositor_impl, data, NULL);
}

/* ---- wp_viewporter / wp_viewport ---- */

static void viewport_set_source(struct wl_client *c, struct wl_resource *r,
                                wl_fixed_t x, wl_fixed_t y, wl_fixed_t w, wl_fixed_t h) {
    (void)c; (void)r; (void)x; (void)y; (void)w; (void)h;
}

static void viewport_set_destination(struct wl_client *c, struct wl_resource *r,
                                     int32_t w, int32_t h) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    if (w == -1 && h == -1) {
        s->pending_vp_w = 0;
        s->pending_vp_h = 0;
    } else if (w > 0 && h > 0) {
        s->pending_vp_w = w;
        s->pending_vp_h = h;
    }
}

static void viewport_destroy_handler(struct wl_resource *r) {
    struct surface_state *s = wl_resource_get_user_data(r);
    if (s && s->viewport == r) {
        s->viewport = NULL;
        s->pending_vp_w = 0;
        s->pending_vp_h = 0;
    }
}

static const struct wp_viewport_interface viewport_impl = {
    .destroy = destroy_resource_cb,
    .set_source = viewport_set_source,
    .set_destination = viewport_set_destination,
};

static void viewporter_get_viewport(struct wl_client *client, struct wl_resource *res,
                                    uint32_t id, struct wl_resource *surf_res) {
    struct surface_state *s = wl_resource_get_user_data(surf_res);
    if (!s)
        return;
    if (s->viewport) {
        wl_resource_post_error(res, WP_VIEWPORTER_ERROR_VIEWPORT_EXISTS, "viewport already exists");
        return;
    }
    struct wl_resource *vr = wl_resource_create(client, &wp_viewport_interface, 1, id);
    if (!vr) {
        wl_client_post_no_memory(client);
        return;
    }
    s->viewport = vr;
    wl_resource_set_implementation(vr, &viewport_impl, s, viewport_destroy_handler);
}

static const struct wp_viewporter_interface viewporter_impl = {
    .destroy = destroy_resource_cb,
    .get_viewport = viewporter_get_viewport,
};

static void bind_viewporter(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    (void)version;
    struct wl_resource *res = wl_resource_create(client, &wp_viewporter_interface, 1, id);
    if (res)
        wl_resource_set_implementation(res, &viewporter_impl, data, NULL);
}

/* ---- wp_fractional_scale ---- */

static void fractional_destroy_handler(struct wl_resource *r) {
    struct surface_state *s = wl_resource_get_user_data(r);
    if (s && s->fractional == r)
        s->fractional = NULL;
}

static const struct wp_fractional_scale_v1_interface fractional_impl = {
    .destroy = destroy_resource_cb,
};

static void fractional_get(struct wl_client *client, struct wl_resource *res, uint32_t id,
                           struct wl_resource *surf_res) {
    struct surface_state *s = wl_resource_get_user_data(surf_res);
    if (!s)
        return;
    if (s->fractional) {
        wl_resource_post_error(res, WP_FRACTIONAL_SCALE_MANAGER_V1_ERROR_FRACTIONAL_SCALE_EXISTS,
                               "the surface has a fractional scale already");
        return;
    }
    struct wl_resource *fr = wl_resource_create(client, &wp_fractional_scale_v1_interface, 1, id);
    if (!fr) {
        wl_client_post_no_memory(client);
        return;
    }
    follow_scale(s->server);
    s->fractional = fr;
    wl_resource_set_implementation(fr, &fractional_impl, s, fractional_destroy_handler);
    wp_fractional_scale_v1_send_preferred_scale(fr, (uint32_t)s->server->scale);
}

static const struct wp_fractional_scale_manager_v1_interface fractional_mgr_impl = {
    .destroy = destroy_resource_cb,
    .get_fractional_scale = fractional_get,
};

static void bind_fractional(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    (void)version;
    struct wl_resource *res = wl_resource_create(client, &wp_fractional_scale_manager_v1_interface, 1, id);
    if (res)
        wl_resource_set_implementation(res, &fractional_mgr_impl, data, NULL);
}

/* ---- wl_output ---- */

static void seat_resource_destroy(struct wl_resource *res) {
    struct seat_resource *sr = wl_resource_get_user_data(res);
    if (!sr)
        return;
    wl_list_remove(&sr->link);
    free(sr);
}

static const struct wl_output_interface output_impl = {
    .release = destroy_resource_cb,
};

static void bind_output(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    struct server_state *srv = data;
    uint32_t v = version < 3 ? version : 3;
    struct seat_resource *sr = calloc(1, sizeof(*sr));
    if (!sr) {
        wl_client_post_no_memory(client);
        return;
    }
    struct wl_resource *res = wl_resource_create(client, &wl_output_interface, (int)v, id);
    if (!res) {
        free(sr);
        return;
    }
    sr->res = res;
    follow_scale(srv);
    wl_list_insert(&srv->outputs, &sr->link);
    wl_resource_set_implementation(res, &output_impl, sr, seat_resource_destroy);
    wl_output_send_geometry(res, 0, 0, 300, 190, WL_OUTPUT_SUBPIXEL_UNKNOWN,
                            "CranOS", "Venus", WL_OUTPUT_TRANSFORM_NORMAL);
    send_output(srv, res);
}

/* ---- wl_seat ---- */

static void pointer_set_cursor(struct wl_client *c, struct wl_resource *r, uint32_t s,
                               struct wl_resource *surf, int32_t hx, int32_t hy) {
    (void)c; (void)r; (void)s; (void)hx; (void)hy;
    if (surf) {
        struct surface_state *st = wl_resource_get_user_data(surf);
        if (st)
            st->is_cursor = 1;
    }
}

static const struct wl_pointer_interface pointer_impl = {
    .set_cursor = pointer_set_cursor,
    .release = destroy_resource_cb,
};

static const struct wl_keyboard_interface keyboard_impl = {
    .release = destroy_resource_cb,
};

static void seat_get_pointer(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct server_state *srv = wl_resource_get_user_data(res);
    struct seat_resource *sr = calloc(1, sizeof(*sr));
    if (!sr) {
        wl_client_post_no_memory(client);
        return;
    }
    struct wl_resource *pr = wl_resource_create(client, &wl_pointer_interface,
                                                wl_resource_get_version(res), id);
    if (!pr) {
        free(sr);
        wl_client_post_no_memory(client);
        return;
    }
    sr->res = pr;
    wl_list_insert(&srv->pointers, &sr->link);
    wl_resource_set_implementation(pr, &pointer_impl, sr, seat_resource_destroy);
    if (srv->seat_focused && srv->pointer_surface && srv->pointer_surface->resource &&
        wl_resource_get_client(srv->pointer_surface->resource) == client) {
        wl_pointer_send_enter(pr, ++srv->serial, srv->pointer_surface->resource,
                              wl_fixed_from_int(srv->pointer_x), wl_fixed_from_int(srv->pointer_y));
        if (wl_resource_get_version(pr) >= WL_POINTER_FRAME_SINCE_VERSION)
            wl_pointer_send_frame(pr);
    }
}

static void seat_get_keyboard(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct server_state *srv = wl_resource_get_user_data(res);
    struct seat_resource *sr = calloc(1, sizeof(*sr));
    if (!sr) {
        wl_client_post_no_memory(client);
        return;
    }
    struct wl_resource *kr = wl_resource_create(client, &wl_keyboard_interface,
                                                wl_resource_get_version(res), id);
    if (!kr) {
        free(sr);
        wl_client_post_no_memory(client);
        return;
    }
    sr->res = kr;
    wl_list_insert(&srv->keyboards, &sr->link);
    wl_resource_set_implementation(kr, &keyboard_impl, sr, seat_resource_destroy);
    if (srv->keymap_fd >= 0) {
        wl_keyboard_send_keymap(kr, WL_KEYBOARD_KEYMAP_FORMAT_XKB_V1,
                                srv->keymap_fd, srv->keymap_size);
    }
    if (wl_resource_get_version(kr) >= WL_KEYBOARD_REPEAT_INFO_SINCE_VERSION)
        wl_keyboard_send_repeat_info(kr, 25, 400);
    if (srv->seat_focused && srv->focused_surface && srv->focused_surface->resource &&
        wl_resource_get_client(srv->focused_surface->resource) == client) {
        struct wl_array keys;
        wl_array_init(&keys);
        wl_keyboard_send_enter(kr, ++srv->serial, srv->focused_surface->resource, &keys);
        wl_keyboard_send_modifiers(kr, ++srv->serial,
                                   srv->mods_depressed, srv->mods_latched,
                                   srv->mods_locked, srv->mods_group);
        wl_array_release(&keys);
    }
}

static void seat_get_touch(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct wl_resource *tr = wl_resource_create(client, &wl_touch_interface,
                                                wl_resource_get_version(res), id);
    if (tr)
        wl_resource_set_implementation(tr, NULL, NULL, NULL);
}

static const struct wl_seat_interface seat_impl = {
    .get_pointer = seat_get_pointer,
    .get_keyboard = seat_get_keyboard,
    .get_touch = seat_get_touch,
    .release = destroy_resource_cb,
};

static void bind_seat(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 5 ? version : 5;
    struct wl_resource *res = wl_resource_create(client, &wl_seat_interface, (int)v, id);
    if (!res)
        return;
    wl_resource_set_implementation(res, &seat_impl, data, NULL);
    struct server_state *srv = data;
    wl_seat_send_capabilities(res, WL_SEAT_CAPABILITY_POINTER | (srv->no_keyboard ? 0 : WL_SEAT_CAPABILITY_KEYBOARD));
    if (v >= 2)
        wl_seat_send_name(res, "seat0");
}

/* ---- wl_data_device_manager (multi-MIME bidirectional clipboard + DnD globals) ---- */

struct data_source_state {
    unsigned mime_count;
    char mimes[CLIP_MAX_OFFERINGS][CLIP_MAX_MIME + 1];
};

struct data_device_resource {
    struct server_state *server;
    struct wl_resource *res;
    struct wl_list link;
};

static void data_device_destroy(struct wl_resource *res) {
    struct data_device_resource *ddr = wl_resource_get_user_data(res);
    if (!ddr)
        return;
    wl_list_remove(&ddr->link);
    free(ddr);
}

static void data_offer_accept(struct wl_client *c, struct wl_resource *r, uint32_t ser, const char *mime) {
    (void)c; (void)r; (void)ser; (void)mime;
}

static void data_offer_receive(struct wl_client *c, struct wl_resource *r, const char *mime, int32_t fd) {
    (void)c;
    struct server_state *srv = wl_resource_get_user_data(r);
    if (fd < 0)
        return;
    if (srv) {
        const struct clip_offering *off = clip_bundle_find(&srv->host_clip, mime);
        if (off && off->data && off->len > 0) {
            size_t sent = 0;
            while (sent < off->len) {
                ssize_t w = write(fd, off->data + sent, off->len - sent);
                if (w > 0) {
                    sent += (size_t)w;
                } else if (w < 0 && errno == EINTR) {
                    continue;
                } else {
                    break;
                }
            }
        }
    }
    close(fd);
}

static void data_offer_finish(struct wl_client *c, struct wl_resource *r) {
    (void)c; (void)r;
}

static void data_offer_set_actions(struct wl_client *c, struct wl_resource *r, uint32_t dnd, uint32_t pref) {
    (void)c; (void)r; (void)dnd; (void)pref;
}

static const struct wl_data_offer_interface data_offer_impl = {
    .accept = data_offer_accept,
    .receive = data_offer_receive,
    .destroy = destroy_resource_cb,
    .finish = data_offer_finish,
    .set_actions = data_offer_set_actions,
};

static void send_selection_to_device(struct server_state *srv, struct wl_resource *dd) {
    if (!srv || !dd)
        return;
    if (srv->host_clip.count == 0) {
        wl_data_device_send_selection(dd, NULL);
        return;
    }
    struct wl_client *client = wl_resource_get_client(dd);
    struct wl_resource *offer = wl_resource_create(client, &wl_data_offer_interface,
                                                   wl_resource_get_version(dd), 0);
    if (!offer)
        return;
    wl_resource_set_implementation(offer, &data_offer_impl, srv, NULL);
    wl_data_device_send_data_offer(dd, offer);
    for (unsigned i = 0; i < srv->host_clip.count; ++i)
        wl_data_offer_send_offer(offer, srv->host_clip.items[i].mime);
    wl_data_device_send_selection(dd, offer);
}

static void send_selection_to_client(struct server_state *srv, struct wl_client *client) {
    if (!srv || !client || !srv->data_devices.next || srv->host_clip.count == 0)
        return;
    struct data_device_resource *ddr;
    wl_list_for_each(ddr, &srv->data_devices, link) {
        if (wl_resource_get_client(ddr->res) == client)
            send_selection_to_device(srv, ddr->res);
    }
}

static void broadcast_host_clipboard(struct server_state *srv) {
    if (!srv || !srv->data_devices.next)
        return;
    struct data_device_resource *ddr;
    wl_list_for_each(ddr, &srv->data_devices, link) {
        send_selection_to_device(srv, ddr->res);
    }
    wl_display_flush_clients(srv->display);
}

static void poll_host_clipboard(struct server_state *srv) {
    if (!srv || !srv->hypercall)
        return;
    uint64_t info = cranos_vmmcall(HC_CLIPBOARD_POLL, 0, 0, 0);
    if (!info || info == UINT64_MAX)
        return;
    size_t total = (size_t)(info >> 32);
    if (total < 8 || total > CLIP_MAX_BYTES) {
        (void)cranos_vmmcall(HC_CLIPBOARD_GET, 0, UINT64_MAX, 0);
        return;
    }
    unsigned char *wire = malloc(total);
    if (!wire)
        return;
    for (size_t p = 0; p < total; p += 4096)
        ((volatile unsigned char *)wire)[p] = 0;
    ((volatile unsigned char *)wire)[total - 1] = 0;
    size_t off = 0;
    int ok = 1;
    while (off < total) {
        size_t want = total - off;
        if (want > 65536)
            want = 65536;
        uint64_t got = cranos_vmmcall(HC_CLIPBOARD_GET, (uint64_t)(uintptr_t)(wire + off),
                                      (uint64_t)off, (uint64_t)want);
        if (!got || got == UINT64_MAX || got > want) {
            ok = 0;
            break;
        }
        off += (size_t)got;
    }
    (void)cranos_vmmcall(HC_CLIPBOARD_GET, 0, UINT64_MAX, 0);
    if (ok) {
        struct clip_bundle decoded;
        memset(&decoded, 0, sizeof(decoded));
        if (clip_decode_wire(wire, total, &decoded) == 0) {
            clip_bundle_clear(&srv->host_clip);
            srv->host_clip = decoded;
            broadcast_host_clipboard(srv);
        }
    }
    free(wire);
}

static void clip_cancel_pipe(struct server_state *srv) {
    if (srv->clip_src) {
        wl_event_source_remove(srv->clip_src);
        srv->clip_src = NULL;
    }
    if (srv->clip_fd >= 0) {
        close(srv->clip_fd);
        srv->clip_fd = -1;
    }
    free(srv->clip_buf);
    srv->clip_buf = NULL;
    srv->clip_len = 0;
    srv->clip_cap = 0;
}

static void clip_cancel(struct server_state *srv) {
    clip_cancel_pipe(srv);
    if (srv->clip_source) {
        wl_list_remove(&srv->clip_source_destroy.link);
        srv->clip_source = NULL;
    }
    clip_bundle_clear(&srv->clip_capture);
    srv->clip_capture_idx = 0;
}

static void clip_finish_capture(struct server_state *srv) {
    if (srv->clip_capture.count > 0) {
        if (srv->clipboard_path) {
            const struct clip_offering *txt = clip_bundle_find(&srv->clip_capture, "text/plain;charset=utf-8");
            if (txt) {
                char tmp[512];
                int n = snprintf(tmp, sizeof(tmp), "%s.tmp", srv->clipboard_path);
                if (n > 0 && (size_t)n < sizeof(tmp)) {
                    FILE *f = fopen(tmp, "wb");
                    if (f) {
                        if (txt->len > 0)
                            (void)fwrite(txt->data, 1, txt->len, f);
                        fclose(f);
                        (void)rename(tmp, srv->clipboard_path);
                    }
                }
            }
        }
        if (srv->hypercall) {
            size_t wlen = 0;
            unsigned char *wire = clip_encode_wire(&srv->clip_capture, &wlen);
            if (wire && wlen >= 8) {
                for (size_t p = 0; p < wlen; p += 4096)
                    (void)((const volatile unsigned char *)wire)[p];
                (void)((const volatile unsigned char *)wire)[wlen - 1];
                (void)cranos_vmmcall(HC_CLIPBOARD_PUT, (uint64_t)(uintptr_t)wire, (uint64_t)wlen, 0);
                free(wire);
            }
        }
        /* Keep the latest copied bundle available to sibling clients in this container too. */
        clip_bundle_clear(&srv->host_clip);
        srv->host_clip = srv->clip_capture;
        memset(&srv->clip_capture, 0, sizeof(srv->clip_capture));
        broadcast_host_clipboard(srv);
    }
    clip_cancel(srv);
}

static int clip_start_next_mime(struct server_state *srv);

static int on_clip_readable(int fd, uint32_t mask, void *data) {
    struct server_state *srv = data;
    int done = 0;
    for (;;) {
        if (srv->clip_len >= CLIP_MAX_BYTES) {
            done = 1;
            break;
        }
        if (srv->clip_len == srv->clip_cap) {
            size_t next_cap = srv->clip_cap ? srv->clip_cap * 2 : 65536;
            if (next_cap > CLIP_MAX_BYTES)
                next_cap = CLIP_MAX_BYTES;
            unsigned char *grown = realloc(srv->clip_buf, next_cap);
            if (!grown) {
                done = 1;
                break;
            }
            srv->clip_buf = grown;
            srv->clip_cap = next_cap;
        }
        ssize_t n = read(fd, srv->clip_buf + srv->clip_len, srv->clip_cap - srv->clip_len);
        if (n > 0) {
            srv->clip_len += (size_t)n;
        } else if (n == 0) {
            done = 1;
            break;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            done = 1;
            break;
        }
    }
    if (done || (mask & (WL_EVENT_HANGUP | WL_EVENT_ERROR))) {
        if (srv->clip_source) {
            struct data_source_state *ds = wl_resource_get_user_data(srv->clip_source);
            if (ds && srv->clip_capture_idx < ds->mime_count) {
                (void)clip_bundle_add(&srv->clip_capture,
                                      ds->mimes[srv->clip_capture_idx],
                                      srv->clip_buf, srv->clip_len);
            }
        }
        clip_cancel_pipe(srv);
        ++srv->clip_capture_idx;
        if (!clip_start_next_mime(srv))
            clip_finish_capture(srv);
    }
    return 0;
}

static int clip_start_next_mime(struct server_state *srv) {
    if (!srv->clip_source)
        return 0;
    struct data_source_state *ds = wl_resource_get_user_data(srv->clip_source);
    if (!ds || srv->clip_capture_idx >= ds->mime_count)
        return 0;
    int pfd[2];
    if (pipe2(pfd, O_NONBLOCK | O_CLOEXEC) != 0)
        return 0;
    srv->clip_buf = malloc(65536);
    if (!srv->clip_buf) {
        close(pfd[0]);
        close(pfd[1]);
        return 0;
    }
    srv->clip_len = 0;
    srv->clip_cap = 65536;
    srv->clip_fd = pfd[0];
    struct wl_event_loop *loop = wl_display_get_event_loop(srv->display);
    srv->clip_src = wl_event_loop_add_fd(loop, pfd[0], WL_EVENT_READABLE | WL_EVENT_HANGUP,
                                         on_clip_readable, srv);
    if (!srv->clip_src) {
        close(pfd[1]);
        clip_cancel_pipe(srv);
        return 0;
    }
    wl_data_source_send_send(srv->clip_source, ds->mimes[srv->clip_capture_idx], pfd[1]);
    close(pfd[1]);
    wl_display_flush_clients(srv->display);
    return 1;
}

static void on_clip_source_destroy(struct wl_listener *listener, void *data) {
    (void)data;
    struct server_state *srv = wl_container_of(listener, srv, clip_source_destroy);
    srv->clip_source = NULL;
    clip_finish_capture(srv);
}

static void data_source_offer(struct wl_client *c, struct wl_resource *r, const char *mime) {
    (void)c;
    struct data_source_state *ds = wl_resource_get_user_data(r);
    if (!ds || !clip_is_valid_mime(mime) || ds->mime_count >= CLIP_MAX_OFFERINGS)
        return;
    for (unsigned i = 0; i < ds->mime_count; ++i) {
        if (!strcmp(ds->mimes[i], mime))
            return;
    }
    snprintf(ds->mimes[ds->mime_count++], CLIP_MAX_MIME + 1, "%s", mime);
}

static void data_source_set_actions(struct wl_client *c, struct wl_resource *r, uint32_t acts) {
    (void)c; (void)r; (void)acts;
}

static void data_source_destroy_handler(struct wl_resource *r) {
    free(wl_resource_get_user_data(r));
}

static const struct wl_data_source_interface data_source_impl = {
    .offer = data_source_offer,
    .destroy = destroy_resource_cb,
    .set_actions = data_source_set_actions,
};

static void data_device_start_drag(struct wl_client *c, struct wl_resource *r,
                                   struct wl_resource *src, struct wl_resource *orig,
                                   struct wl_resource *icon, uint32_t ser) {
    (void)c; (void)r; (void)src; (void)orig; (void)icon; (void)ser;
}

static void data_device_set_selection(struct wl_client *c, struct wl_resource *r,
                                      struct wl_resource *src, uint32_t ser) {
    (void)c; (void)ser;
    struct data_device_resource *ddr = wl_resource_get_user_data(r);
    struct server_state *srv = ddr ? ddr->server : NULL;
    if (!srv || (!srv->clipboard_path && !srv->hypercall))
        return;
    clip_cancel(srv);
    if (!src)
        return;
    struct data_source_state *ds = wl_resource_get_user_data(src);
    if (!ds || ds->mime_count == 0)
        return;
    srv->clip_source = src;
    srv->clip_source_destroy.notify = on_clip_source_destroy;
    wl_resource_add_destroy_listener(src, &srv->clip_source_destroy);
    srv->clip_capture_idx = 0;
    if (!clip_start_next_mime(srv))
        clip_cancel(srv);
}

static const struct wl_data_device_interface data_device_impl = {
    .start_drag = data_device_start_drag,
    .set_selection = data_device_set_selection,
    .release = destroy_resource_cb,
};

static void ddm_create_data_source(struct wl_client *c, struct wl_resource *r, uint32_t id) {
    struct data_source_state *ds = calloc(1, sizeof(*ds));
    if (!ds) {
        wl_client_post_no_memory(c);
        return;
    }
    struct wl_resource *res = wl_resource_create(c, &wl_data_source_interface,
                                                 wl_resource_get_version(r), id);
    if (!res) {
        free(ds);
        wl_client_post_no_memory(c);
        return;
    }
    wl_resource_set_implementation(res, &data_source_impl, ds, data_source_destroy_handler);
}

static void ddm_get_data_device(struct wl_client *c, struct wl_resource *r,
                                uint32_t id, struct wl_resource *seat) {
    (void)seat;
    struct server_state *srv = wl_resource_get_user_data(r);
    struct wl_resource *dd = wl_resource_create(c, &wl_data_device_interface,
                                                wl_resource_get_version(r), id);
    if (!dd)
        return;
    struct data_device_resource *ddr = calloc(1, sizeof(*ddr));
    if (!ddr) {
        wl_client_post_no_memory(c);
        wl_resource_destroy(dd);
        return;
    }
    ddr->server = srv;
    ddr->res = dd;
    if (srv->data_devices.next)
        wl_list_insert(&srv->data_devices, &ddr->link);
    else
        wl_list_init(&ddr->link);
    wl_resource_set_implementation(dd, &data_device_impl, ddr, data_device_destroy);
    if (srv->host_clip.count > 0)
        send_selection_to_device(srv, dd);
}

static const struct wl_data_device_manager_interface ddm_impl = {
    .create_data_source = ddm_create_data_source,
    .get_data_device = ddm_get_data_device,
};

static void bind_ddm(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 3 ? version : 3;
    struct wl_resource *res = wl_resource_create(client, &wl_data_device_manager_interface, (int)v, id);
    if (res)
        wl_resource_set_implementation(res, &ddm_impl, data, NULL);
}

/* ---- xdg_wm_base / xdg_toplevel / xdg_popup / xdg_positioner ---- */

static void positioner_set_size(struct wl_client *c, struct wl_resource *r, int32_t w, int32_t h) {
    (void)c;
    struct positioner_state *p = wl_resource_get_user_data(r);
    if (w <= 0 || h <= 0) {
        wl_resource_post_error(r, XDG_POSITIONER_ERROR_INVALID_INPUT, "invalid popup size");
        return;
    }
    p->width = w;
    p->height = h;
}
static void positioner_set_anchor_rect(struct wl_client *c, struct wl_resource *r,
                                       int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c;
    struct positioner_state *p = wl_resource_get_user_data(r);
    if (w < 0 || h < 0) {
        wl_resource_post_error(r, XDG_POSITIONER_ERROR_INVALID_INPUT, "negative anchor extent");
        return;
    }
    p->has_rect = 1;
    p->anchor_x = x;
    p->anchor_y = y;
    p->anchor_w = w;
    p->anchor_h = h;
}
static void positioner_set_anchor(struct wl_client *c, struct wl_resource *r, uint32_t v) {
    (void)c;
    struct positioner_state *p = wl_resource_get_user_data(r);
    if (v > XDG_POSITIONER_ANCHOR_BOTTOM_RIGHT)
        wl_resource_post_error(r, XDG_POSITIONER_ERROR_INVALID_INPUT, "invalid anchor");
    else
        p->anchor = v;
}
static void positioner_set_gravity(struct wl_client *c, struct wl_resource *r, uint32_t v) {
    (void)c;
    struct positioner_state *p = wl_resource_get_user_data(r);
    if (v > XDG_POSITIONER_GRAVITY_BOTTOM_RIGHT)
        wl_resource_post_error(r, XDG_POSITIONER_ERROR_INVALID_INPUT, "invalid gravity");
    else
        p->gravity = v;
}
static void positioner_set_adjustment(struct wl_client *c, struct wl_resource *r, uint32_t v) {
    (void)c;
    struct positioner_state *p = wl_resource_get_user_data(r);
    p->adjustment = v;
}
static void positioner_set_offset(struct wl_client *c, struct wl_resource *r, int32_t x, int32_t y) {
    (void)c;
    struct positioner_state *p = wl_resource_get_user_data(r);
    if (p) { p->offset_x = x; p->offset_y = y; }
}
static void positioner_destroy_handler(struct wl_resource *r) {
    free(wl_resource_get_user_data(r));
}

static const struct xdg_positioner_interface positioner_impl = {
    .destroy = destroy_resource_cb,
    .set_size = positioner_set_size,
    .set_anchor_rect = positioner_set_anchor_rect,
    .set_anchor = positioner_set_anchor,
    .set_gravity = positioner_set_gravity,
    .set_constraint_adjustment = positioner_set_adjustment,
    .set_offset = positioner_set_offset,
};

static void popup_grab(struct wl_client *c, struct wl_resource *r,
                       struct wl_resource *seat, uint32_t ser) {
    (void)c; (void)seat; (void)ser;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (s) {
        s->popup_grab = 1;
        if (s->v2_mapped)
            (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
    }
}

static void xdg_popup_destroy_handler(struct wl_resource *r) {
    struct surface_state *s = wl_resource_get_user_data(r);
    if (s && s->xdg_popup == r) {
        int was_visible = s->mapped;
        struct server_state *srv = s->server;
        wm_v2_unmap_surface(s);
        s->xdg_popup = NULL;
        s->popup_parent = NULL;
        s->popup_grab = 0;
        s->configured = 0;
        s->mapped = 0;
        if (was_visible && !srv->wm_v2)
            present_canvas(srv);
    }
}

static const struct xdg_popup_interface popup_impl = {
    .destroy = destroy_resource_cb,
    .grab = popup_grab,
};

static void toplevel_set_parent(struct wl_client *c, struct wl_resource *r, struct wl_resource *p) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    struct surface_state *parent = p ? wl_resource_get_user_data(p) : NULL;
    if (parent == s)
        return;
    s->toplevel_parent = parent;
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
}
static void toplevel_set_title(struct wl_client *c, struct wl_resource *r, const char *title) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    snprintf(s->title, sizeof(s->title), "%s", title ? title : "");
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
}
static void toplevel_set_app_id(struct wl_client *c, struct wl_resource *r, const char *app_id) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    snprintf(s->app_id, sizeof(s->app_id), "%s", app_id ? app_id : "");
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
}
static void toplevel_show_menu(struct wl_client *c, struct wl_resource *r, struct wl_resource *s,
                               uint32_t ser, int32_t x, int32_t y) {
    (void)c; (void)r; (void)s; (void)ser; (void)x; (void)y;
}
static void toplevel_move(struct wl_client *c, struct wl_resource *r, struct wl_resource *s,
                          uint32_t ser) {
    (void)c; (void)s; (void)ser;
    struct surface_state *surf = wl_resource_get_user_data(r);
    if (!surf || !surf->server)
        return;
    if (surf->server->wm_v2 && surf->v2_mapped)
        (void)wm_v2_send_meta(surf, CRANOS_META_OP_START_MOVE, 0);
    else
        sync_host_surface_meta(surf->server, 1);
}
static void toplevel_resize(struct wl_client *c, struct wl_resource *r, struct wl_resource *s,
                            uint32_t ser, uint32_t e) {
    (void)c; (void)s; (void)ser;
    struct surface_state *surf = wl_resource_get_user_data(r);
    if (surf && surf->server && surf->server->wm_v2 && surf->v2_mapped)
        (void)wm_v2_send_meta(surf, CRANOS_META_OP_START_RESIZE, (uint64_t)e);
}
static void toplevel_set_min_size(struct wl_client *c, struct wl_resource *r, int32_t w, int32_t h) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    s->min_w = w;
    s->min_h = h;
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
}
static void toplevel_set_max_size(struct wl_client *c, struct wl_resource *r, int32_t w, int32_t h) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s)
        return;
    s->max_w = w;
    s->max_h = h;
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
}
static void set_fullscreen(struct surface_state *s, int on) {
    if (!s)
        return;
    s->wants_fullscreen = on;
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_SET_FULLSCREEN, (uint64_t)on);
    /* The program waits for an answer. The full-screen size follows when the desktop agrees. */
    send_xdg_configure(s);
}
static void toplevel_set_fullscreen(struct wl_client *c, struct wl_resource *r, struct wl_resource *o) {
    (void)c; (void)o;
    set_fullscreen(wl_resource_get_user_data(r), 1);
}
static void toplevel_unset_fullscreen(struct wl_client *c, struct wl_resource *r) {
    (void)c;
    set_fullscreen(wl_resource_get_user_data(r), 0);
}
static void set_maximized(struct surface_state *s, int on) {
    if (!s)
        return;
    s->wants_maximized = on;
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_SET_MAXIMIZED, (uint64_t)on);
    /* The program waits for an answer. The new size follows when the desktop agrees. */
    send_xdg_configure(s);
}
static void toplevel_set_maximized(struct wl_client *c, struct wl_resource *r) {
    (void)c;
    set_maximized(wl_resource_get_user_data(r), 1);
}
static void toplevel_unset_maximized(struct wl_client *c, struct wl_resource *r) {
    (void)c;
    set_maximized(wl_resource_get_user_data(r), 0);
}
static void toplevel_set_minimized(struct wl_client *c, struct wl_resource *r) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (s && s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_MINIMIZE, 0);
}

static const struct xdg_toplevel_interface toplevel_impl = {
    .destroy = destroy_resource_cb,
    .set_parent = toplevel_set_parent,
    .set_title = toplevel_set_title,
    .set_app_id = toplevel_set_app_id,
    .show_window_menu = toplevel_show_menu,
    .move = toplevel_move,
    .resize = toplevel_resize,
    .set_max_size = toplevel_set_max_size,
    .set_min_size = toplevel_set_min_size,
    .set_maximized = toplevel_set_maximized,
    .unset_maximized = toplevel_unset_maximized,
    .set_fullscreen = toplevel_set_fullscreen,
    .unset_fullscreen = toplevel_unset_fullscreen,
    .set_minimized = toplevel_set_minimized,
};

static void xdg_toplevel_destroy_handler(struct wl_resource *res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (s && s->xdg_toplevel == res) {
        int was_visible = window_ready(s);
        struct server_state *srv = s->server;
        wm_v2_unmap_surface(s);
        if (s->xdg_dialog) {
            wl_resource_set_user_data(s->xdg_dialog, NULL);
            s->xdg_dialog = NULL;
        }
        s->is_modal = 0;
        s->xdg_toplevel = NULL;
        s->target_w = s->target_h = 0;
        s->configured = 0;
        s->mapped = 0;
        if (!srv->wm_v2 && srv->switch_windows && !srv->shutting_down && srv->focused_surface == s)
            set_focused_surface(srv, next_window(srv, s));
        if (was_visible && !srv->wm_v2)
            present_canvas(srv);
    }
}

static void xdg_surface_get_toplevel(struct wl_client *client, struct wl_resource *res,
                                     uint32_t id) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_DEFUNCT_SURFACES,
                               "xdg_surface outlived its wl_surface");
        return;
    }
    if (s->xdg_toplevel || s->xdg_popup) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_ROLE,
                               "xdg_surface already has a role");
        return;
    }
    struct wl_resource *tr = wl_resource_create(client, &xdg_toplevel_interface,
                                                wl_resource_get_version(res), id);
    if (!tr) {
        wl_client_post_no_memory(client);
        return;
    }
    s->xdg_toplevel = tr;
    s->wants_maximized = 0;
    s->is_fullscreen = 0;
    s->wants_fullscreen = 0;
    wl_resource_set_implementation(tr, &toplevel_impl, s, xdg_toplevel_destroy_handler);
}

/* ---- Title bars ---- */

// The desktop draws the title bar of each window. Two protocols tell this to a program: the one of
// Wayland, for example for Qt and SDL, and the one of KDE, which GTK 3 and GTK 4 read.

static void xdg_deco_answer(struct wl_client *client, struct wl_resource *res) {
    (void)client;
    zxdg_toplevel_decoration_v1_send_configure(res, ZXDG_TOPLEVEL_DECORATION_V1_MODE_SERVER_SIDE);
}

static void xdg_deco_set_mode(struct wl_client *client, struct wl_resource *res, uint32_t mode) {
    (void)mode;
    xdg_deco_answer(client, res);
}

static const struct zxdg_toplevel_decoration_v1_interface xdg_deco_impl = {
    .destroy = destroy_resource_cb,
    .set_mode = xdg_deco_set_mode,
    .unset_mode = xdg_deco_answer,
};

static void xdg_deco_mgr_get_toplevel_decoration(struct wl_client *client, struct wl_resource *res,
                                                 uint32_t id, struct wl_resource *toplevel) {
    (void)res; (void)toplevel;
    struct wl_resource *dr = wl_resource_create(client, &zxdg_toplevel_decoration_v1_interface, 1, id);
    if (!dr) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(dr, &xdg_deco_impl, NULL, NULL);
    xdg_deco_answer(client, dr);
}

static const struct zxdg_decoration_manager_v1_interface xdg_deco_mgr_impl = {
    .destroy = destroy_resource_cb,
    .get_toplevel_decoration = xdg_deco_mgr_get_toplevel_decoration,
};

static void bind_xdg_deco_mgr(struct wl_client *client, void *data, uint32_t ver, uint32_t id) {
    (void)ver;
    struct wl_resource *res = wl_resource_create(client, &zxdg_decoration_manager_v1_interface, 1, id);
    if (!res) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(res, &xdg_deco_mgr_impl, data, NULL);
}

// org_kde_kwin_server_decoration: 0 is no title bar, 1 is one of the program, 2 is one of the desktop.
#define KDE_DECORATION_SERVER 2u

struct kde_decoration_interface {
    void (*release)(struct wl_client *client, struct wl_resource *resource);
    void (*request_mode)(struct wl_client *client, struct wl_resource *resource, uint32_t mode);
};

struct kde_decoration_manager_interface {
    void (*create)(struct wl_client *client, struct wl_resource *resource, uint32_t id,
                   struct wl_resource *surface);
};

static const struct wl_interface *kde_decoration_mode_types[] = { NULL };

static const struct wl_message kde_decoration_requests[] = {
    { "release", "", kde_decoration_mode_types },
    { "request_mode", "u", kde_decoration_mode_types },
};

static const struct wl_message kde_decoration_events[] = {
    { "mode", "u", kde_decoration_mode_types },
};

static const struct wl_interface kde_decoration_interface_def = {
    "org_kde_kwin_server_decoration", 1,
    2, kde_decoration_requests,
    1, kde_decoration_events,
};

static const struct wl_interface *kde_decoration_create_types[] = {
    &kde_decoration_interface_def,
    &wl_surface_interface,
};

static const struct wl_message kde_decoration_manager_requests[] = {
    { "create", "no", kde_decoration_create_types },
};

static const struct wl_message kde_decoration_manager_events[] = {
    { "default_mode", "u", kde_decoration_mode_types },
};

static const struct wl_interface kde_decoration_manager_interface_def = {
    "org_kde_kwin_server_decoration_manager", 1,
    1, kde_decoration_manager_requests,
    1, kde_decoration_manager_events,
};

static void kde_decoration_request_mode(struct wl_client *client, struct wl_resource *res, uint32_t mode) {
    (void)client; (void)mode;
    wl_resource_post_event(res, 0, KDE_DECORATION_SERVER);
}

static const struct kde_decoration_interface kde_decoration_impl = {
    .release = destroy_resource_cb,
    .request_mode = kde_decoration_request_mode,
};

static void kde_decoration_create(struct wl_client *client, struct wl_resource *res, uint32_t id,
                                  struct wl_resource *surface) {
    (void)res; (void)surface;
    struct wl_resource *dr = wl_resource_create(client, &kde_decoration_interface_def, 1, id);
    if (!dr) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(dr, &kde_decoration_impl, NULL, NULL);
    wl_resource_post_event(dr, 0, KDE_DECORATION_SERVER);
}

static const struct kde_decoration_manager_interface kde_decoration_manager_impl = {
    .create = kde_decoration_create,
};

static void bind_kde_decoration_mgr(struct wl_client *client, void *data, uint32_t ver, uint32_t id) {
    (void)ver;
    struct wl_resource *res = wl_resource_create(client, &kde_decoration_manager_interface_def, 1, id);
    if (!res) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(res, &kde_decoration_manager_impl, data, NULL);
    wl_resource_post_event(res, 0, KDE_DECORATION_SERVER);
}

/* ---- xdg_wm_dialog_v1 / xdg_dialog_v1 (Wayland staging modal dialog protocol) ---- */

struct cranos_xdg_dialog_v1_interface {
    void (*destroy)(struct wl_client *client, struct wl_resource *resource);
    void (*set_modal)(struct wl_client *client, struct wl_resource *resource);
    void (*unset_modal)(struct wl_client *client, struct wl_resource *resource);
};

struct cranos_xdg_wm_dialog_v1_interface {
    void (*destroy)(struct wl_client *client, struct wl_resource *resource);
    void (*get_xdg_dialog)(struct wl_client *client, struct wl_resource *resource,
                           uint32_t id, struct wl_resource *toplevel);
};

static const struct wl_interface *cranos_xdg_dialog_empty_types[] = { NULL };

static const struct wl_message cranos_xdg_dialog_v1_requests[] = {
    { "destroy", "", cranos_xdg_dialog_empty_types },
    { "set_modal", "", cranos_xdg_dialog_empty_types },
    { "unset_modal", "", cranos_xdg_dialog_empty_types },
};

static const struct wl_interface cranos_xdg_dialog_v1_interface_def = {
    "xdg_dialog_v1", 1,
    3, cranos_xdg_dialog_v1_requests,
    0, NULL,
};

static const struct wl_interface *cranos_xdg_wm_dialog_get_types[] = {
    &cranos_xdg_dialog_v1_interface_def,
    &xdg_toplevel_interface,
};

static const struct wl_message cranos_xdg_wm_dialog_v1_requests[] = {
    { "destroy", "", cranos_xdg_dialog_empty_types },
    { "get_xdg_dialog", "no", cranos_xdg_wm_dialog_get_types },
};

static const struct wl_interface cranos_xdg_wm_dialog_v1_interface_def = {
    "xdg_wm_dialog_v1", 1,
    2, cranos_xdg_wm_dialog_v1_requests,
    0, NULL,
};

static void xdg_dialog_destroy_handler(struct wl_resource *res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (s && s->xdg_dialog == res) {
        int was_modal = s->is_modal;
        s->xdg_dialog = NULL;
        s->is_modal = 0;
        if (was_modal && s->v2_mapped)
            (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
    }
}

static void xdg_dialog_set_modal(struct wl_client *client, struct wl_resource *res) {
    (void)client;
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s)
        return;
    s->is_modal = 1;
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
}

static void xdg_dialog_unset_modal(struct wl_client *client, struct wl_resource *res) {
    (void)client;
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s)
        return;
    s->is_modal = 0;
    if (s->v2_mapped)
        (void)wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0);
}

static const struct cranos_xdg_dialog_v1_interface xdg_dialog_v1_impl = {
    .destroy = destroy_resource_cb,
    .set_modal = xdg_dialog_set_modal,
    .unset_modal = xdg_dialog_unset_modal,
};

static void xdg_wm_dialog_get_xdg_dialog(struct wl_client *client, struct wl_resource *res,
                                         uint32_t id, struct wl_resource *toplevel) {
    struct surface_state *s = wl_resource_get_user_data(toplevel);
    if (s && s->xdg_dialog) {
        wl_resource_post_error(res, 0, "xdg_toplevel already has an xdg_dialog_v1 object");
        return;
    }
    struct wl_resource *dr = wl_resource_create(client, &cranos_xdg_dialog_v1_interface_def, 1, id);
    if (!dr) {
        wl_client_post_no_memory(client);
        return;
    }
    if (s)
        s->xdg_dialog = dr;
    wl_resource_set_implementation(dr, &xdg_dialog_v1_impl, s, xdg_dialog_destroy_handler);
}

static const struct cranos_xdg_wm_dialog_v1_interface xdg_wm_dialog_v1_impl = {
    .destroy = destroy_resource_cb,
    .get_xdg_dialog = xdg_wm_dialog_get_xdg_dialog,
};

static void bind_xdg_wm_dialog_v1(struct wl_client *client, void *data, uint32_t ver, uint32_t id) {
    (void)ver;
    struct wl_resource *res = wl_resource_create(client, &cranos_xdg_wm_dialog_v1_interface_def, 1, id);
    if (!res) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(res, &xdg_wm_dialog_v1_impl, data, NULL);
}

// Anchor and gravity use the same nine xdg-shell directions.
static int direction(uint32_t edge, int vertical) {
    static const signed char axes[][2] = {
        [XDG_POSITIONER_ANCHOR_NONE] = {0, 0},
        [XDG_POSITIONER_ANCHOR_TOP] = {0, -1},
        [XDG_POSITIONER_ANCHOR_BOTTOM] = {0, 1},
        [XDG_POSITIONER_ANCHOR_LEFT] = {-1, 0},
        [XDG_POSITIONER_ANCHOR_RIGHT] = {1, 0},
        [XDG_POSITIONER_ANCHOR_TOP_LEFT] = {-1, -1},
        [XDG_POSITIONER_ANCHOR_BOTTOM_LEFT] = {-1, 1},
        [XDG_POSITIONER_ANCHOR_TOP_RIGHT] = {1, -1},
        [XDG_POSITIONER_ANCHOR_BOTTOM_RIGHT] = {1, 1},
    };
    return axes[edge][vertical];
}

static int32_t edge_distance(int direction, int32_t size) {
    return direction < 0 ? 0 : direction > 0 ? size : size / 2;
}

static int32_t place_axis(const struct positioner_state *p, int vertical, int64_t parent,
                          int32_t limit, int32_t *size) {
    int anchor = direction(p->anchor, vertical);
    int gravity = direction(p->gravity, vertical);
    int32_t span = vertical ? p->anchor_h : p->anchor_w;
    int64_t base = parent + (vertical ? p->anchor_y : p->anchor_x)
                          + (vertical ? p->offset_y : p->offset_x);
    int64_t pos = base + edge_distance(anchor, span) - edge_distance(-gravity, *size);
    // Each X flag is followed by its Y flag. Apply flip, slide, resize in order.
    uint32_t flags = p->adjustment >> vertical;
    if ((pos < 0 || pos + *size > limit) && (flags & XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_FLIP_X)) {
        int64_t flip = base + edge_distance(-anchor, span) - edge_distance(gravity, *size);
        if (flip >= 0 && flip + *size <= limit)
            pos = flip;
    }
    if (flags & XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_SLIDE_X) {
        int64_t end = (int64_t)limit - *size;
        if (end < 0)
            pos = gravity < 0 ? end : 0;
        else
            pos = pos < 0 ? 0 : pos > end ? end : pos;
    }
    if (flags & XDG_POSITIONER_CONSTRAINT_ADJUSTMENT_RESIZE_X) {
        int64_t end = pos + *size;
        if (end > limit)
            end = limit;
        if (pos < 0)
            pos = 0;
        if (pos >= limit)
            pos = limit - 1;
        *size = end > pos ? (int32_t)(end - pos) : 1;
    }
    return coordinate(pos - parent);
}

// The menu stays on the desktop. Its window can lie anywhere there.
static void place_popup(struct surface_state *s, const struct positioner_state *p) {
    const struct surface_state *window = s->popup_parent;
    while (window && window->xdg_popup && window->popup_parent)
        window = window->popup_parent;
    int64_t x = window_origin(s->popup_parent, 0), y = window_origin(s->popup_parent, 1);
    if (window && s->server->work_w) {
        x += window->place_x - window_origin(window, 0);
        y += window->place_y - window_origin(window, 1);
    }
    s->popup_w = p->width;
    s->popup_h = p->height;
    s->popup_rel_x = place_axis(p, 0, x, screen_size(s->server, 0), &s->popup_w);
    s->popup_rel_y = place_axis(p, 1, y, screen_size(s->server, 1), &s->popup_h);
}

static void xdg_surface_get_popup(struct wl_client *client, struct wl_resource *res,
                                  uint32_t id, struct wl_resource *parent_xdg,
                                  struct wl_resource *pos_res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (!s) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_DEFUNCT_SURFACES,
                               "xdg_surface outlived its wl_surface");
        return;
    }
    if (s->xdg_toplevel || s->xdg_popup) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_ROLE,
                               "xdg_surface already has a role");
        return;
    }
    struct positioner_state *pos = pos_res ? wl_resource_get_user_data(pos_res) : NULL;
    if (!pos || !pos->has_rect || !pos->width || !pos->height) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_INVALID_POSITIONER, "incomplete popup positioner");
        return;
    }
    struct wl_resource *pr = wl_resource_create(client, &xdg_popup_interface,
                                                wl_resource_get_version(res), id);
    if (!pr) {
        wl_client_post_no_memory(client);
        return;
    }
    s->xdg_popup = pr;
    s->popup_parent = parent_xdg ? wl_resource_get_user_data(parent_xdg) : NULL;
    place_popup(s, pos);
    wl_resource_set_implementation(pr, &popup_impl, s, xdg_popup_destroy_handler);
}

static void xdg_surface_set_geom(struct wl_client *c, struct wl_resource *r,
                                 int32_t x, int32_t y, int32_t w, int32_t h) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (w <= 0 || h <= 0) {
        wl_resource_post_error(r, XDG_SURFACE_ERROR_INVALID_SIZE, "invalid window geometry");
        return;
    }
    if (s) {
        s->pending_geom_x = x;
        s->pending_geom_y = y;
        s->pending_geom_w = w;
        s->pending_geom_h = h;
        s->pending_has_geom = 1;
    }
}
static void xdg_surface_ack(struct wl_client *c, struct wl_resource *r, uint32_t ser) {
    (void)c;
    struct surface_state *s = wl_resource_get_user_data(r);
    if (!s || !s->v2_mapped)
        return;
    if (s->request && (int32_t)(ser - s->request_serial) >= 0)
        s->acked = s->request;
    (void)wm_v2_send_meta(s, CRANOS_META_OP_ACK_CONFIGURE, (uint64_t)ser);
}

static const struct xdg_surface_interface xdg_surface_impl = {
    .destroy = destroy_resource_cb,
    .get_toplevel = xdg_surface_get_toplevel,
    .get_popup = xdg_surface_get_popup,
    .set_window_geometry = xdg_surface_set_geom,
    .ack_configure = xdg_surface_ack,
};

static void xdg_surface_destroy_handler(struct wl_resource *res) {
    struct surface_state *s = wl_resource_get_user_data(res);
    if (s && s->xdg_surface == res)
        s->xdg_surface = NULL;
}

static void wm_base_create_positioner(struct wl_client *c, struct wl_resource *r, uint32_t id) {
    struct positioner_state *p = calloc(1, sizeof(*p));
    if (!p) {
        wl_client_post_no_memory(c);
        return;
    }
    struct wl_resource *pr = wl_resource_create(c, &xdg_positioner_interface,
                                                wl_resource_get_version(r), id);
    if (!pr) {
        free(p);
        wl_client_post_no_memory(c);
        return;
    }
    wl_resource_set_implementation(pr, &positioner_impl, p, positioner_destroy_handler);
}

static void wm_base_get_xdg_surface(struct wl_client *client, struct wl_resource *res,
                                    uint32_t id, struct wl_resource *surf_res) {
    struct surface_state *s = wl_resource_get_user_data(surf_res);
    if (!s) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_DEFUNCT_SURFACES,
                               "wl_surface is defunct");
        return;
    }
    if (s->xdg_surface || s->subsurface) {
        wl_resource_post_error(res, XDG_WM_BASE_ERROR_ROLE,
                               "wl_surface already has a role");
        return;
    }
    struct wl_resource *xr = wl_resource_create(client, &xdg_surface_interface,
                                                wl_resource_get_version(res), id);
    if (!xr) {
        wl_client_post_no_memory(client);
        return;
    }
    s->xdg_surface = xr;
    wl_resource_set_implementation(xr, &xdg_surface_impl, s, xdg_surface_destroy_handler);
}

static void wm_base_pong(struct wl_client *c, struct wl_resource *r, uint32_t ser) {
    struct server_state *srv = wl_resource_get_user_data(r);
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        if (s->ping == ser && wl_resource_get_client(s->resource) == c)
            s->ping = 0;
    }
    tell_answers(srv);
}

static const struct xdg_wm_base_interface wm_base_impl = {
    .destroy = destroy_resource_cb,
    .create_positioner = wm_base_create_positioner,
    .get_xdg_surface = wm_base_get_xdg_surface,
    .pong = wm_base_pong,
};

static void bind_wm_base(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    uint32_t v = version < 2 ? version : 2;
    struct wl_resource *res = wl_resource_create(client, &xdg_wm_base_interface, (int)v, id);
    if (res)
        wl_resource_set_implementation(res, &wm_base_impl, data, NULL);
}

static enum wl_iterator_result find_wm_base(struct wl_resource *res, void *found) {
    if (!wl_resource_instance_of(res, &xdg_wm_base_interface, &wm_base_impl))
        return WL_ITERATOR_CONTINUE;
    *(struct wl_resource **)found = res;
    return WL_ITERATOR_STOP;
}

// Ask each program with a window if it still answers.
static void ping_programs(struct server_state *srv) {
    uint32_t serial = ++srv->serial;
    struct surface_state *s, *other;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        s->ping = 0;
        // After a restore a window waits for its place on the desktop, but its program must answer too.
        if (!s->xdg_toplevel || !(s->v2_mapped || s->mapped))
            continue;
        struct wl_client *client = wl_resource_get_client(s->resource);
        struct wl_resource *base = NULL;
        wl_client_for_each_resource(client, find_wm_base, &base);
        if (!base)
            continue;
        s->ping = serial;
        int asked = 0;
        wl_list_for_each(other, &srv->surfaces, all_link) {
            if (other == s)
                break;
            asked |= other->ping == serial && wl_resource_get_client(other->resource) == client;
        }
        if (!asked)
            xdg_wm_base_send_ping(base, serial);
    }
    srv->pinged = true;
    tell_answers(srv);
}

/* ---- zwp_linux_dmabuf_v1 ---- */

static void params_destroy_handler(struct wl_resource *res) {
    struct dmabuf_params *p = wl_resource_get_user_data(res);
    if (!p)
        return;
    if (p->fd >= 0)
        close(p->fd);
    free(p);
}

static void params_add(struct wl_client *c, struct wl_resource *r, int32_t fd, uint32_t plane,
                       uint32_t off, uint32_t stride, uint32_t mod_hi, uint32_t mod_lo) {
    (void)c;
    struct dmabuf_params *p = wl_resource_get_user_data(r);
    if (!p || p->used) {
        if (fd >= 0)
            close(fd);
        wl_resource_post_error(r, ZWP_LINUX_BUFFER_PARAMS_V1_ERROR_ALREADY_USED,
                               "params already used");
        return;
    }
    if (plane != 0 || p->has_plane0) {
        if (fd >= 0)
            close(fd);
        p->invalid = 1;
        return;
    }
    p->fd = fd;
    p->offset = off;
    p->stride = stride;
    p->modifier = ((uint64_t)mod_hi << 32) | (uint64_t)mod_lo;
    p->has_plane0 = 1;
}

static struct dmabuf_buffer *params_build_buffer(struct dmabuf_params *p,
                                                 int32_t w, int32_t h, uint32_t fmt) {
    if (!p || p->used)
        return NULL;
    p->used = 1;
    if (p->invalid || !p->has_plane0 || p->fd < 0) {
        if (p->fd >= 0) {
            close(p->fd);
            p->fd = -1;
        }
        return NULL;
    }
    struct dmabuf_buffer *db = calloc(1, sizeof(*db));
    if (!db) {
        close(p->fd);
        p->fd = -1;
        return NULL;
    }
    db->server = p->server;
    db->sync_fd = -1;
    db->width = w;
    db->height = h;
    db->format = fmt;
    db->offset = p->offset;
    db->stride = p->stride;
    db->modifier = p->modifier;

    if (vk_import_dmabuf(p->server, db, &p->fd) != 0) {
        if (p->fd >= 0) {
            close(p->fd);
            p->fd = -1;
        }
        free(db);
        return NULL;
    }
    wl_list_insert(&p->server->dmabufs, &db->link);
    return db;
}

static void params_create(struct wl_client *client, struct wl_resource *res,
                          int32_t w, int32_t h, uint32_t fmt, uint32_t flags) {
    (void)flags;
    struct dmabuf_params *p = wl_resource_get_user_data(res);
    if (!p || p->used) {
        wl_resource_post_error(res, ZWP_LINUX_BUFFER_PARAMS_V1_ERROR_ALREADY_USED,
                               "params already used");
        return;
    }
    struct dmabuf_buffer *db = params_build_buffer(p, w, h, fmt);
    if (!db) {
        zwp_linux_buffer_params_v1_send_failed(res);
        return;
    }
    struct wl_resource *buf = wl_resource_create(client, &wl_buffer_interface, 1, 0);
    if (!buf) {
        dmabuf_buffer_free(db);
        zwp_linux_buffer_params_v1_send_failed(res);
        return;
    }
    wl_resource_set_implementation(buf, &dmabuf_buffer_impl, db, dmabuf_buffer_destroy_handler);
    zwp_linux_buffer_params_v1_send_created(res, buf);
}

static void params_create_immed(struct wl_client *client, struct wl_resource *res,
                                uint32_t buf_id, int32_t w, int32_t h,
                                uint32_t fmt, uint32_t flags) {
    (void)flags;
    struct dmabuf_params *p = wl_resource_get_user_data(res);
    if (!p || p->used) {
        wl_resource_post_error(res, ZWP_LINUX_BUFFER_PARAMS_V1_ERROR_ALREADY_USED,
                               "params already used");
        return;
    }
    struct dmabuf_buffer *db = params_build_buffer(p, w, h, fmt);
    if (!db) {
        wl_resource_post_error(res, ZWP_LINUX_BUFFER_PARAMS_V1_ERROR_INVALID_WL_BUFFER,
                               "failed to import dmabuf into Vulkan");
        return;
    }
    struct wl_resource *buf = wl_resource_create(client, &wl_buffer_interface, 1, buf_id);
    if (!buf) {
        dmabuf_buffer_free(db);
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(buf, &dmabuf_buffer_impl, db, dmabuf_buffer_destroy_handler);
}

static const struct zwp_linux_buffer_params_v1_interface params_impl = {
    .destroy = destroy_resource_cb,
    .add = params_add,
    .create = params_create,
    .create_immed = params_create_immed,
};

static const struct zwp_linux_dmabuf_feedback_v1_interface feedback_impl = {
    .destroy = destroy_resource_cb,
};

static void send_dmabuf_feedback(struct server_state *srv, struct wl_resource *fb) {
    struct wl_array dev_arr;
    wl_array_init(&dev_arr);
    dev_t *dp = wl_array_add(&dev_arr, sizeof(dev_t));
    if (dp)
        *dp = srv->drm_rdev;
    zwp_linux_dmabuf_feedback_v1_send_main_device(fb, &dev_arr);
    zwp_linux_dmabuf_feedback_v1_send_format_table(fb, srv->format_table_fd, srv->format_table_size);
    zwp_linux_dmabuf_feedback_v1_send_tranche_target_device(fb, &dev_arr);
    zwp_linux_dmabuf_feedback_v1_send_tranche_flags(fb, 0);

    struct wl_array idx_arr;
    wl_array_init(&idx_arr);
    uint16_t *idx = wl_array_add(&idx_arr, (size_t)srv->format_count * sizeof(uint16_t));
    if (idx) {
        for (uint16_t i = 0; i < srv->format_count; ++i)
            idx[i] = i;
    }
    zwp_linux_dmabuf_feedback_v1_send_tranche_formats(fb, &idx_arr);
    zwp_linux_dmabuf_feedback_v1_send_tranche_done(fb);
    zwp_linux_dmabuf_feedback_v1_send_done(fb);

    wl_array_release(&idx_arr);
    wl_array_release(&dev_arr);
}

static void dmabuf_create_params(struct wl_client *client, struct wl_resource *res, uint32_t id) {
    struct server_state *srv = wl_resource_get_user_data(res);
    take_card(srv);
    struct dmabuf_params *p = calloc(1, sizeof(*p));
    if (!p) {
        wl_client_post_no_memory(client);
        return;
    }
    p->server = srv;
    p->fd = -1;
    struct wl_resource *pr = wl_resource_create(client, &zwp_linux_buffer_params_v1_interface,
                                                wl_resource_get_version(res), id);
    if (!pr) {
        free(p);
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(pr, &params_impl, p, params_destroy_handler);
}

static void dmabuf_get_default_feedback(struct wl_client *client, struct wl_resource *res,
                                        uint32_t id) {
    struct server_state *srv = wl_resource_get_user_data(res);
    struct wl_resource *fb = wl_resource_create(client, &zwp_linux_dmabuf_feedback_v1_interface,
                                                wl_resource_get_version(res), id);
    if (!fb) {
        wl_client_post_no_memory(client);
        return;
    }
    wl_resource_set_implementation(fb, &feedback_impl, NULL, NULL);
    take_card(srv);
    send_dmabuf_feedback(srv, fb);
}

static void dmabuf_get_surface_feedback(struct wl_client *client, struct wl_resource *res,
                                        uint32_t id, struct wl_resource *surface) {
    (void)surface;
    dmabuf_get_default_feedback(client, res, id);
}

static const struct zwp_linux_dmabuf_v1_interface dmabuf_impl = {
    .destroy = destroy_resource_cb,
    .create_params = dmabuf_create_params,
    .get_default_feedback = dmabuf_get_default_feedback,
    .get_surface_feedback = dmabuf_get_surface_feedback,
};

static const uint32_t k_formats[] = {
    DRM_FORMAT_XRGB8888,
    DRM_FORMAT_ARGB8888,
    DRM_FORMAT_XBGR8888,
    DRM_FORMAT_ABGR8888,
};

static void bind_dmabuf(struct wl_client *client, void *data, uint32_t version, uint32_t id) {
    struct server_state *srv = data;
    uint32_t v = version < 4 ? version : 4;
    struct wl_resource *res = wl_resource_create(client, &zwp_linux_dmabuf_v1_interface,
                                                 (int)v, id);
    if (!res)
        return;
    wl_resource_set_implementation(res, &dmabuf_impl, data, NULL);
    if (v < 4) {
        for (size_t i = 0; i < sizeof(k_formats) / sizeof(k_formats[0]); ++i)
            zwp_linux_dmabuf_v1_send_format(res, k_formats[i]);
        if (v >= 3) {
            take_card(srv);
            for (uint16_t k = 0; k < srv->format_count; ++k) {
                uint64_t m = srv->format_entries[k].modifier;
                zwp_linux_dmabuf_v1_send_modifier(res, srv->format_entries[k].format,
                                                  (uint32_t)(m >> 32),
                                                  (uint32_t)(m & 0xffffffffU));
            }
        }
    }
}

static int vk_modifier_importable(struct vk_state *vk, VkFormat vk_fmt, uint64_t mod) {
    VkPhysicalDeviceImageDrmFormatModifierInfoEXT mod_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
        .drmFormatModifier = mod,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkPhysicalDeviceExternalImageFormatInfo ext_info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
        .pNext = &mod_info,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkPhysicalDeviceImageFormatInfo2 info = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
        .pNext = &ext_info,
        .format = vk_fmt,
        .type = VK_IMAGE_TYPE_2D,
        .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
    };
    VkExternalImageFormatProperties ext_out = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
    };
    VkImageFormatProperties2 out = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
        .pNext = &ext_out,
    };
    if (vkGetPhysicalDeviceImageFormatProperties2(vk->phys, &info, &out) != VK_SUCCESS)
        return 0;
    return (ext_out.externalMemoryProperties.externalMemoryFeatures &
            VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0;
}

static int init_format_table(struct server_state *srv) {
    size_t nf = sizeof(k_formats) / sizeof(k_formats[0]);
    size_t k = 0;

    for (size_t i = 0; i < nf && k < 128; ++i) {
        int added = 0;
        if (srv->vk.enabled && srv->vk.initialized) {
            VkFormat vk_fmt;
            int swap_rb = 0, has_alpha = 0;
            if (drm_format_to_vk(k_formats[i], &vk_fmt, &swap_rb, &has_alpha) == 0) {
                VkDrmFormatModifierPropertiesListEXT list = {
                    .sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT,
                };
                VkFormatProperties2 fp2 = {
                    .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
                    .pNext = &list,
                };
                vkGetPhysicalDeviceFormatProperties2(srv->vk.phys, vk_fmt, &fp2);
                VkDrmFormatModifierPropertiesEXT mods[32];
                uint32_t cnt = list.drmFormatModifierCount < 32 ? list.drmFormatModifierCount : 32;
                if (cnt > 0) {
                    list.drmFormatModifierCount = cnt;
                    list.pDrmFormatModifierProperties = mods;
                    vkGetPhysicalDeviceFormatProperties2(srv->vk.phys, vk_fmt, &fp2);
                    for (uint32_t j = 0; j < list.drmFormatModifierCount && k < 128; ++j) {
                        if (mods[j].drmFormatModifierPlaneCount != 1)
                            continue;
                        if (!(mods[j].drmFormatModifierTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT))
                            continue;
                        if (!vk_modifier_importable(&srv->vk, vk_fmt, mods[j].drmFormatModifier))
                            continue;
                        VkFormatFeatureFlags features = mods[j].drmFormatModifierTilingFeatures;
                        srv->blit_source[k] = !!(features & VK_FORMAT_FEATURE_BLIT_SRC_BIT);
                        if (vk_fmt == VK_FORMAT_B8G8R8A8_UNORM && !mods[j].drmFormatModifier &&
                            (features & VK_FORMAT_FEATURE_BLIT_DST_BIT))
                            srv->blit_target = 1;
                        srv->format_entries[k].format = k_formats[i];
                        srv->format_entries[k].pad = 0;
                        srv->format_entries[k].modifier = mods[j].drmFormatModifier;
                        ++k;
                        added = 1;
                    }
                }
            }
        }
        if (!added && k < 128) {
            srv->format_entries[k].format = k_formats[i];
            srv->format_entries[k].pad = 0;
            srv->format_entries[k].modifier = DRM_FORMAT_MOD_LINEAR;
            ++k;
            if (!srv->vk.enabled && k < 128) {
                srv->format_entries[k].format = k_formats[i];
                srv->format_entries[k].pad = 0;
                srv->format_entries[k].modifier = DRM_FORMAT_MOD_INVALID;
                ++k;
            }
        }
    }

    size_t bytes = k * sizeof(struct dmabuf_format_entry);
    int fd = memfd_create("cranos-dmabuf-fmt", MFD_CLOEXEC);
    if (fd < 0)
        return -1;
    if (write(fd, srv->format_entries, bytes) != (ssize_t)bytes) {
        close(fd);
        return -1;
    }
    srv->format_table_fd = fd;
    srv->format_table_size = (uint32_t)bytes;
    srv->format_count = (uint16_t)k;
    if (srv->verbose)
        fprintf(stderr, "wl_headless: advertised %u dmabuf format/modifier pairs\n", srv->format_count);
    return 0;
}

/* The first instance and the first device of a process take 200 ms and more on a graphics card. A
 * thread makes them on its own copy of the state. In this time a program connects, loads its parts
 * and draws a picture without the card. The main thread takes the copy before the first request that
 * needs the card. */
static struct card_start {
    struct server_state srv;
    pthread_t thread;
    int running, threaded, failed;
    int done[2];
    struct wl_event_source *source;
    const char *opaque;
    char later[256];
} card;

static void *make_card(void *data) {
    struct card_start *c = data;
    struct server_state *srv = &c->srv;
    c->failed = 1;
    if (vk_init(srv) != 0) {
        fprintf(stderr, "wl_headless: Vulkan init failed\n");
    } else {
        if (c->opaque && srv->vk.initialized &&
            supports_opaque_images(srv->vk.phys, vkGetPhysicalDeviceExternalSemaphoreProperties,
                                   vkGetPhysicalDeviceImageFormatProperties2)) {
            int fd = open(c->opaque, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (fd >= 0)
                close(fd);
        }
        if (init_format_table(srv) != 0)
            perror("wl_headless: format_table");
        else
            c->failed = 0;
    }
    if (c->later[0])
        unlink(c->later);
    if (c->done[1] >= 0)
        close(c->done[1]);
    return NULL;
}

static void take_card(struct server_state *srv) {
    if (!card.running)
        return;
    card.running = 0;
    if (card.threaded)
        pthread_join(card.thread, NULL);
    if (card.source)
        wl_event_source_remove(card.source);
    if (card.done[0] >= 0)
        close(card.done[0]);
    /* The session reports the end of the display process. */
    if (card.failed)
        _exit(1);
    srv->vk = card.srv.vk;
    memcpy(srv->format_entries, card.srv.format_entries, sizeof(srv->format_entries));
    memcpy(srv->blit_source, card.srv.blit_source, sizeof(srv->blit_source));
    srv->blit_target = card.srv.blit_target;
    srv->format_table_fd = card.srv.format_table_fd;
    srv->format_table_size = card.srv.format_table_size;
    srv->format_count = card.srv.format_count;
}

static int on_card(int fd, uint32_t mask, void *data) {
    (void)fd;
    (void)mask;
    take_card(data);
    return 0;
}

/* The file at `opaque` says that the card shares optimal images. Its absence says no only after the
 * file with the ending `.later` is gone. A reader that sees the socket of the display sees this rule. */
static int say_later(const char *opaque) {
    int n = snprintf(card.later, sizeof(card.later), "%s.later", opaque);
    int fd = n < (int)sizeof(card.later)
        ? open(card.later, O_CREAT | O_WRONLY | O_CLOEXEC | O_NOFOLLOW, 0600) : -1;
    if (fd < 0) {
        card.later[0] = '\0';
        return -1;
    }
    return close(fd);
}

static void start_card(struct server_state *srv) {
    card.srv = *srv;
    card.opaque = getenv("CRANOS_WL_OPAQUE_FD_FILE");
    card.running = 1;
    if (pipe2(card.done, O_CLOEXEC) != 0)
        card.done[0] = card.done[1] = -1;
    /* The event loop reads the signals. No other thread may take one. */
    sigset_t all, before;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &before);
    card.threaded = card.done[0] >= 0 && (!card.opaque || say_later(card.opaque) == 0) &&
                    pthread_create(&card.thread, NULL, make_card, &card) == 0;
    pthread_sigmask(SIG_SETMASK, &before, NULL);
    if (!card.threaded) {
        make_card(&card);
        take_card(srv);
    }
}

static void configure_desktop(struct server_state *srv) {
    // A VR guest can start a launcher before its companion window.
    // Window selection also applies before connection and with pacing off.
    if (vr_session())
        srv->switch_windows = 1;
    srv->mirror = mirror_watch();
}

static void touch_marker(const char *path) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd >= 0)
        close(fd);
}

/* Image.compositor() writes etc/cran-restored-windows-v1 only when this marker is present in the binary. */
__attribute__((used)) static const char RESTORED_WINDOWS_MARKER[] = "cran-restored-windows-v1";

// Shows a window again. Its parent comes first, because the desktop refuses a window whose parent
// it does not know.
static void show_again(struct surface_state *s, int depth) {
    struct surface_state *parent = s->xdg_popup ? s->popup_parent : s->toplevel_parent;
    if (parent && !parent->v2_mapped && depth < 16)
        show_again(parent, depth + 1);
    if ((s->xdg_toplevel && window_ready(s)) || (s->xdg_popup && s->mapped))
        wm_v2_present_window(s);
}

static void present_cached_canvas(struct server_state *srv) {
    if (srv->wm_v2 && srv->hypercall && !srv->shutting_down) {
        /* After a restore the desktop has a new and empty table of windows. The guest gets two signals
         * then, and it gets the same signals after a checkpoint, where the desktop still has its table.
         * So a window that the desktop knows keeps its number and only gets its picture again. */
        struct surface_state *s;
        wl_list_for_each(s, &srv->surfaces, all_link) {
            if (s->v2_mapped && wm_v2_send_meta(s, CRANOS_META_OP_UPDATE, 0) == UINT64_MAX) {
                s->v2_mapped = 0;
                s->host_token = 0;
                s->commit_seq = 0;
            }
        }
        wl_list_for_each_reverse(s, &srv->surfaces, all_link) {
            if (!s->parent && !s->is_cursor)
                show_again(s, 0);
        }
        return;
    }
    if (srv->hypercall && srv->canvas && srv->started && srv->width > 0 && srv->height > 0) {
        uint64_t dims = ((uint64_t)(uint32_t)srv->width << 32) | (uint32_t)srv->height;
        uint64_t stride = (uint64_t)(uint32_t)srv->width * 4ULL;
        if (srv->native_xrgb) {
            (void)cranos_vmmcall(HC_PRESENT_XRGB, (uintptr_t)srv->canvas, dims, stride);
        } else if (srv->rgba_scratch) {
            size_t n = (size_t)srv->width * (size_t)srv->height;
            for (size_t i = 0; i < n; ++i) {
                uint32_t p = srv->canvas[i];
                srv->rgba_scratch[i] = 0xff000000U | ((p & 0xffU) << 16) |
                                       (p & 0xff00U) | ((p >> 16) & 0xffU);
            }
            (void)cranos_vmmcall(HC_PRESENT_RGBA, (uintptr_t)srv->rgba_scratch, dims, stride);
        }
    }
}

static int on_instant_present(int sig, void *data) {
    (void)sig;
    struct server_state *srv = data;
    // The desktop may have other layouts than at the time of the snapshot.
    offer_layouts(srv, SURFACE_META_WOKE);
    present_cached_canvas(srv);
    if (!follow_scale(srv))
        sync_wine_prefix(srv);
    return 0;
}

static int on_venus_detach(int sig, void *data) {
    (void)sig;
    struct server_state *srv = data;
    take_card(srv);
    if (srv->fence_timer_fd > 0) {
        struct itimerspec its = {0};
        (void)timerfd_settime(srv->fence_timer_fd - 1, 0, &its, NULL);
        uint64_t dummy = 0;
        ssize_t drained = read(srv->fence_timer_fd - 1, &dummy, sizeof(dummy));
        (void)drained;
    } else if (srv->fence_timer) {
        wl_event_source_timer_update(srv->fence_timer, 0);
    }
    if (srv->transfer.buffer) {
        if (srv->vk.device)
            vkDeviceWaitIdle(srv->vk.device);
        release_reader(srv->transfer.buffer);
        srv->transfer = (struct readback){0};
    }
    struct surface_state *s;
    wl_list_for_each(s, &srv->surfaces, all_link) {
        cancel_queued(s);
    }
    struct dmabuf_buffer *db;
    wl_list_for_each(db, &srv->dmabufs, link) {
        if (srv->vk.device) {
            if (db->image) {
                vkDestroyImage(srv->vk.device, db->image, NULL);
                db->image = VK_NULL_HANDLE;
            }
            if (db->memory) {
                vkFreeMemory(srv->vk.device, db->memory, NULL);
                db->memory = VK_NULL_HANDLE;
            }
        }
        if (db->sync_fd >= 0) {
            close(db->sync_fd);
            db->sync_fd = -1;
        }
        if (db->resource && !srv->shutting_down) {
            wl_buffer_send_release(db->resource);
        }
        db->imported = 0;
    }
    if (srv->vk.enabled) {
        int prev_direct = srv->vk.direct;
        int prev_scalar = srv->vk.scalar_readback;
        int prev_out_enabled = srv->vk.output.enabled;
        uint32_t prev_out_w = srv->vk.output.width;
        uint32_t prev_out_h = srv->vk.output.height;
        int prev_out_probe = srv->vk.output.probe;
        if (srv->vk.device)
            vkDeviceWaitIdle(srv->vk.device);
        vk_cleanup(&srv->vk);
        srv->vk.enabled = 1;
        srv->vk.initialized = 0;
        srv->vk.detached = 1;
        srv->vk.direct = prev_direct;
        srv->vk.scalar_readback = prev_scalar;
        srv->vk.output.enabled = prev_out_enabled;
        srv->vk.output.width = prev_out_w;
        srv->vk.output.height = prev_out_h;
        srv->vk.output.probe = prev_out_probe;
    }
    touch_marker("/tmp/cranos-venus-detached");
    return 0;
}

static int on_venus_reattach(int sig, void *data) {
    (void)sig;
    struct server_state *srv = data;
    take_card(srv);
    /* Present cached live canvas (<1 ms) so restored window appears immediately even if
     * SIGHUP was coalesced before reattach. */
    present_cached_canvas(srv);
    if (srv->drm_path) {
        struct stat st;
        if (stat(srv->drm_path, &st) == 0)
            srv->drm_rdev = st.st_rdev;
    }
    int ok = 1;
    if (srv->vk.enabled) {
        srv->vk.detached = 0;
        srv->vk.lost = 0;
        ok = 0;
        for (int attempt = 0; attempt < 20; ++attempt) {
            if (vk_init(srv) == 0) {
                ok = 1;
                break;
            }
            usleep(25000);
        }
        if (!ok) {
            fprintf(stderr, "wl_headless: Venus reattach vk_init failed after 20 attempts\n");
        }
    }
    if (ok) {
        touch_marker("/tmp/cranos-venus-reattached");
    }
    return 0;
}

/* ---- Per-launch Wayland sockets over private --ctl-fd socketpair ---- */

static void on_client_launch_destroy(struct wl_listener *listener, void *data) {
    (void)data;
    struct client_launch *cl = wl_container_of(listener, cl, destroy_listener);
    wl_list_remove(&cl->link);
    free(cl);
}

static int on_launch_accept(int fd, uint32_t mask, void *data) {
    (void)mask;
    struct launch_socket *ls = data;
    struct server_state *srv = ls->server;
    for (;;) {
        int cfd = accept4(fd, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (cfd < 0)
            break;
        struct wl_client *client = wl_client_create(srv->display, cfd);
        if (!client) {
            close(cfd);
            continue;
        }
        struct client_launch *cl = calloc(1, sizeof(*cl));
        if (cl) {
            cl->client = client;
            cl->launch_id = ls->launch_id;
            cl->destroy_listener.notify = on_client_launch_destroy;
            wl_client_add_destroy_listener(client, &cl->destroy_listener);
            wl_list_insert(&srv->client_launches, &cl->link);
        }
    }
    return 0;
}

static void ctl_reply(int fd, const char *line) {
    if (fd < 0 || !line)
        return;
    size_t len = strlen(line);
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, line + off, len - off);
        if (w <= 0)
            break;
        off += (size_t)w;
    }
}

static void ctl_del_launch(struct server_state *srv, uint32_t launch_id) {
    struct launch_socket *ls, *tmp;
    wl_list_for_each_safe(ls, tmp, &srv->launch_sockets, link) {
        if (ls->launch_id == launch_id) {
            if (ls->src)
                wl_event_source_remove(ls->src);
            if (ls->listen_fd >= 0)
                close(ls->listen_fd);
            if (ls->path[0])
                unlink(ls->path);
            wl_list_remove(&ls->link);
            free(ls);
        }
    }
}

static int ctl_add_launch(struct server_state *srv, uint32_t launch_id) {
    if (launch_id == 0)
        return -1;
    ctl_del_launch(srv, launch_id);
    const char *rt = getenv("XDG_RUNTIME_DIR");
    if (!rt || !rt[0])
        rt = "/tmp/run";
    struct launch_socket *ls = calloc(1, sizeof(*ls));
    if (!ls)
        return -1;
    ls->server = srv;
    ls->launch_id = launch_id;
    ls->listen_fd = -1;
    int n = snprintf(ls->path, sizeof(ls->path), "%s/wayland-l%u", rt, launch_id);
    if (n <= 0 || (size_t)n >= sizeof(ls->path)) {
        free(ls);
        return -1;
    }
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) {
        free(ls);
        return -1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if ((size_t)n >= sizeof(addr.sun_path)) {
        close(fd);
        free(ls);
        return -1;
    }
    memcpy(addr.sun_path, ls->path, (size_t)n + 1);
    unlink(ls->path);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 ||
        chmod(ls->path, 0600) != 0 ||
        listen(fd, 16) != 0) {
        unlink(ls->path);
        close(fd);
        free(ls);
        return -1;
    }
    struct wl_event_loop *loop = wl_display_get_event_loop(srv->display);
    ls->listen_fd = fd;
    ls->src = wl_event_loop_add_fd(loop, fd, WL_EVENT_READABLE, on_launch_accept, ls);
    if (!ls->src) {
        unlink(ls->path);
        close(fd);
        free(ls);
        return -1;
    }
    wl_list_insert(&srv->launch_sockets, &ls->link);
    return 0;
}

static int on_ctl_fd(int fd, uint32_t mask, void *data) {
    struct server_state *srv = data;
    if (mask & (WL_EVENT_HANGUP | WL_EVENT_ERROR)) {
        if (srv->ctl_src) {
            wl_event_source_remove(srv->ctl_src);
            srv->ctl_src = NULL;
        }
        return 0;
    }
    for (;;) {
        if (srv->ctl_len >= sizeof(srv->ctl_buf) - 1)
            srv->ctl_len = 0;
        ssize_t n = read(fd, srv->ctl_buf + srv->ctl_len, sizeof(srv->ctl_buf) - 1 - srv->ctl_len);
        if (n <= 0)
            break;
        srv->ctl_len += (size_t)n;
        srv->ctl_buf[srv->ctl_len] = '\0';
        char *nl;
        while ((nl = strchr(srv->ctl_buf, '\n')) != NULL) {
            *nl = '\0';
            unsigned int lid = 0;
            char resp[64];
            if (sscanf(srv->ctl_buf, "ADD_LAUNCH %u", &lid) == 1) {
                if (ctl_add_launch(srv, lid) == 0)
                    snprintf(resp, sizeof(resp), "READY %u\n", lid);
                else
                    snprintf(resp, sizeof(resp), "ERR %u\n", lid);
                ctl_reply(fd, resp);
            } else if (sscanf(srv->ctl_buf, "DEL_LAUNCH %u", &lid) == 1) {
                ctl_del_launch(srv, lid);
                snprintf(resp, sizeof(resp), "OK %u\n", lid);
                ctl_reply(fd, resp);
            }
            size_t rem = srv->ctl_len - (size_t)((nl + 1) - srv->ctl_buf);
            memmove(srv->ctl_buf, nl + 1, rem);
            srv->ctl_len = rem;
            srv->ctl_buf[srv->ctl_len] = '\0';
        }
    }
    return 0;
}

static void cleanup_launch_sockets(struct server_state *srv) {
    struct launch_socket *ls, *tmp;
    wl_list_for_each_safe(ls, tmp, &srv->launch_sockets, link) {
        if (ls->src)
            wl_event_source_remove(ls->src);
        if (ls->listen_fd >= 0)
            close(ls->listen_fd);
        if (ls->path[0])
            unlink(ls->path);
        wl_list_remove(&ls->link);
        free(ls);
    }
    struct client_launch *cl, *ctmp;
    wl_list_for_each_safe(cl, ctmp, &srv->client_launches, link) {
        wl_list_remove(&cl->destroy_listener.link);
        wl_list_remove(&cl->link);
        free(cl);
    }
}

int main(int argc, char **argv) {
    /* A guest asks a new copy of this program if it starts with the libraries of its image. */
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return 0;
    unlink("/tmp/cranos-ctl.fifo");
    (void)mkfifo("/tmp/cranos-ctl.fifo", 0600);
    struct server_state srv;
    memset(&srv, 0, sizeof(srv));
    /* Default 1280x720 keeps width 64-px / 256-byte aligned (5120 B/row) for linear dmabufs. */
    srv.width = 1280;
    srv.height = 720;
    srv.last_activity_ns = monotonic_ns();
    srv.format_table_fd = -1;
    srv.keymap_fd = -1;
    srv.event_fifo_fd = -1;
    srv.clip_fd = -1;
    srv.ctl_fd = -1;
    srv.next_local_win_id = 1;
    srv.vk.enabled = 1;
    srv.seat_focused = 1;
    const char *xrgb_env = getenv("CRANOS_XRGB");
    const char *direct = getenv("CRANOS_WL_DIRECT");
    srv.vk.direct = direct && !strcmp(direct, "1");
    srv.native_xrgb = xrgb_env && !strcmp(xrgb_env, "1");
    if (getenv("WL_HEADLESS_DEBUG"))
        srv.verbose = 1;

    const char *drm_path = "/dev/dri/renderD128";
    const char *sock_name = "wayland-0";

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--width") && i + 1 < argc)
            srv.width = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--height") && i + 1 < argc)
            srv.height = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--drm") && i + 1 < argc)
            drm_path = argv[++i];
        else if (!strcmp(argv[i], "--socket") && i + 1 < argc)
            sock_name = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc)
            srv.dump_path = argv[++i];
        else if (!strcmp(argv[i], "--event-fifo") && i + 1 < argc)
            srv.event_fifo_path = argv[++i];
        else if (!strcmp(argv[i], "--clipboard-out") && i + 1 < argc)
            srv.clipboard_path = argv[++i];
        else if (!strcmp(argv[i], "--ctl-fd") && i + 1 < argc)
            srv.ctl_fd = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--switch-windows"))
            srv.switch_windows = 1;
        else if (!strcmp(argv[i], "--hypercall"))
            srv.hypercall = 1;
        else if (!strcmp(argv[i], "--no-wm-v2"))
            srv.disable_wm_v2 = 1;
        else if (!strcmp(argv[i], "--no-vulkan"))
            srv.vk.enabled = 0;
        else if (!strcmp(argv[i], "--verbose"))
            srv.verbose = 1;
    }

    if (srv.hypercall && !srv.disable_wm_v2 && !vr_session() && !srv.dump_path &&
        !getenv("CRANOS_INPUT_PROBE") && !getenv("CRANOS_WL_OUTPUT")) {
        uint64_t magic = cranos_vmmcall(CRANOS_HC_SURFACE_META,
                                        CRANOS_WM_V2_PROBE_RBX,
                                        CRANOS_WM_V2_PROBE_RCX, 0);
        if (magic == CRANOS_WM_V2_MAGIC)
            srv.wm_v2 = 1;
    }

    srv.timing.fd = -1;
    const char *trace = getenv("CRANOS_WL_TIMING");
    if (trace && *trace) {
        srv.timing.fd = open(trace, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (srv.timing.fd < 0) {
            perror("wl_headless: create timing log");
            return 1;
        }
    }

    wl_list_init(&srv.ready);
    wl_list_init(&srv.surfaces);
    wl_list_init(&srv.dmabufs);
    wl_list_init(&srv.outputs);
    wl_list_init(&srv.pointers);
    wl_list_init(&srv.keyboards);
    wl_list_init(&srv.data_devices);
    wl_list_init(&srv.launch_sockets);
    wl_list_init(&srv.client_launches);

    if (ensure_canvas(&srv, srv.width, srv.height) != 0)
        return 1;

    srv.drm_path = drm_path;
    struct stat st;
    if (stat(drm_path, &st) != 0) {
        fprintf(stderr, "wl_headless: stat(%s) failed: %s\n", drm_path, strerror(errno));
        return 1;
    }
    srv.drm_rdev = st.st_rdev;
    const char *size = getenv("CRANOS_WL_OUTPUT");
    if (size) {
        struct venus_output *out = &srv.vk.output;
        if (sscanf(size, "%ux%u", &out->width, &out->height) != 2 ||
            !out->width || out->width > 4096 || !out->height || out->height > 2160 ||
            fcntl(OUTPUT_SOCKET, F_SETFD, FD_CLOEXEC))
            return 1;
        out->enabled = 1;
        out->probe = srv.dump_path && getenv("CRANOS_WL_OUTPUT_SAMPLES");
    }
    if (srv.vk.enabled) {
        start_card(&srv);
    } else if (init_format_table(&srv) != 0) {
        perror("wl_headless: format_table");
        return 1;
    }
    const char *keyboard = getenv("CRANOS_WL_KEYBOARD");
    srv.no_keyboard = keyboard && !strcmp(keyboard, "0");
    if (!srv.no_keyboard) {
        srv.xkb_ctx = xkb_context_new(XKB_CONTEXT_NO_FLAGS);
        if (srv.xkb_ctx && load_keymap(&srv, "us") == 0)
            offer_layouts(&srv, 0);
        else
            fprintf(stderr, "wl_headless: warning: xkb keymap init failed\n");
    }

    srv.display = wl_display_create();
    if (!srv.display)
        _exit(1);
    g_display = srv.display;
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    signal(SIGPIPE, SIG_IGN);
    signal(SIGCHLD, SIG_IGN);

    if (wl_display_init_shm(srv.display) != 0)
        _exit(1);
    wl_display_add_shm_format(srv.display, WL_SHM_FORMAT_XRGB8888);
    wl_display_add_shm_format(srv.display, WL_SHM_FORMAT_ARGB8888);

    srv.scale = SCALE_ONE;
    if (!follow_scale(&srv))
        sync_wine_prefix(&srv);
    wl_global_create(srv.display, &wl_compositor_interface, 4, &srv, bind_compositor);
    wl_global_create(srv.display, &wl_subcompositor_interface, 1, &srv, bind_subcompositor);
    wl_global_create(srv.display, &wl_output_interface, 3, &srv, bind_output);
    wl_global_create(srv.display, &wl_seat_interface, 5, &srv, bind_seat);
    wl_global_create(srv.display, &wl_data_device_manager_interface, 3, &srv, bind_ddm);
    srv.last_meta_wins = -1;
    wl_global_create(srv.display, &xdg_wm_base_interface, 2, &srv, bind_wm_base);
    wl_global_create(srv.display, &zxdg_decoration_manager_v1_interface, 1, &srv, bind_xdg_deco_mgr);
    wl_global_create(srv.display, &kde_decoration_manager_interface_def, 1, &srv, bind_kde_decoration_mgr);
    wl_global_create(srv.display, &cranos_xdg_wm_dialog_v1_interface_def, 1, &srv, bind_xdg_wm_dialog_v1);
    wl_global_create(srv.display, &wp_viewporter_interface, 1, &srv, bind_viewporter);
    wl_global_create(srv.display, &wp_fractional_scale_manager_v1_interface, 1, &srv, bind_fractional);
    wl_global_create(srv.display, &zwp_linux_dmabuf_v1_interface, 4, &srv, bind_dmabuf);

    if (wl_display_add_socket(srv.display, sock_name) != 0) {
        perror("wl_headless: wl_display_add_socket");
        _exit(1);
    }

    struct wl_event_loop *loop = wl_display_get_event_loop(srv.display);
    srv.sighup_src = wl_event_loop_add_signal(loop, SIGHUP, on_instant_present, &srv);
    srv.sigusr1_src = wl_event_loop_add_signal(loop, SIGUSR1, on_venus_detach, &srv);
    srv.sigusr2_src = wl_event_loop_add_signal(loop, SIGUSR2, on_venus_reattach, &srv);
    if (card.running)
        card.source = wl_event_loop_add_fd(loop, card.done[0], WL_EVENT_READABLE, on_card, &srv);
    configure_desktop(&srv);
    if (srv.hypercall || srv.mirror.interval) {
        srv.input_timer = wl_event_loop_add_timer(loop, on_input_timer, &srv);
        if (!srv.input_timer)
            _exit(1);
        wl_event_source_timer_update(srv.input_timer, 2);
    }
    if (srv.event_fifo_path) {
        srv.event_fifo_fd = open(srv.event_fifo_path, O_RDWR | O_NONBLOCK | O_CLOEXEC);
        if (srv.event_fifo_fd < 0) {
            perror("wl_headless: open event-fifo");
            _exit(1);
        }
        srv.event_fifo_src = wl_event_loop_add_fd(loop, srv.event_fifo_fd,
                                                  WL_EVENT_READABLE, on_event_fifo, &srv);
        if (!srv.event_fifo_src)
            _exit(1);
    }

    if (srv.ctl_fd >= 0) {
        int fl = fcntl(srv.ctl_fd, F_GETFL, 0);
        if (fl >= 0)
            (void)fcntl(srv.ctl_fd, F_SETFL, fl | O_NONBLOCK);
        (void)fcntl(srv.ctl_fd, F_SETFD, FD_CLOEXEC);
        srv.ctl_src = wl_event_loop_add_fd(loop, srv.ctl_fd, WL_EVENT_READABLE, on_ctl_fd, &srv);
    }

    wl_display_run(srv.display);

    take_card(&srv);
    srv.shutting_down = 1;
    clip_cancel(&srv);
    clip_bundle_clear(&srv.host_clip);
    if (srv.ctl_src)
        wl_event_source_remove(srv.ctl_src);
    if (srv.ctl_fd >= 0)
        close(srv.ctl_fd);
    cleanup_launch_sockets(&srv);
    if (srv.sighup_src)
        wl_event_source_remove(srv.sighup_src);
    if (srv.sigusr1_src)
        wl_event_source_remove(srv.sigusr1_src);
    if (srv.sigusr2_src)
        wl_event_source_remove(srv.sigusr2_src);
    if (srv.event_fifo_src)
        wl_event_source_remove(srv.event_fifo_src);
    if (srv.event_fifo_fd >= 0)
        close(srv.event_fifo_fd);
    if (srv.input_timer)
        wl_event_source_remove(srv.input_timer);
    if (srv.mirror.fd >= 0)
        close(srv.mirror.fd);
    if (srv.fence_timer)
        wl_event_source_remove(srv.fence_timer);
    if (srv.fence_timer_fd > 0)
        close(srv.fence_timer_fd - 1);
    if (srv.transfer.buffer) {
        // Only shutdown can block. No GPU object may be destroyed early.
        vkDeviceWaitIdle(srv.vk.device);
        release_reader(srv.transfer.buffer);
        srv.transfer = (struct readback){0};
    }
    wl_display_destroy_clients(srv.display);
    wl_display_destroy(srv.display);
    vk_cleanup(&srv.vk);
    if (srv.xkb_state)
        xkb_state_unref(srv.xkb_state);
    if (srv.xkb_keymap)
        xkb_keymap_unref(srv.xkb_keymap);
    if (srv.xkb_ctx)
        xkb_context_unref(srv.xkb_ctx);
    if (srv.keymap_fd >= 0)
        close(srv.keymap_fd);
    if (srv.format_table_fd >= 0)
        close(srv.format_table_fd);
    if (srv.timing.fd >= 0)
        close(srv.timing.fd);
    free(srv.canvas);
    free(srv.rgba_scratch);
    return 0;
}
