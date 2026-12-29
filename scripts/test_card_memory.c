// Fills memory of the graphics card once and compares it again and again. The title of its window names the
// run, the round, the number of wrong words and the time to read them. The content is only on the card, so a
// program that wakes with another card finds wrong words. See test_kept_card_boot.py. Built with NO_WINDOW it
// prints the same text for gpu_service/suspend_test.sh.
#define _GNU_SOURCE
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/random.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#ifndef BYTES
#define BYTES (32u << 20)
#endif
#define WIDTH 320
#define HEIGHT 80
#define CHECK(call) do { VkResult r = (call); if (r) { say(#call " = %d", r); sleep(60); return 1; } } while (0)

// With the argument "stay" the program does not close on a request, like a program with an open question. With
// "full" its window fills the screen.
static int stays, full;

#ifdef NO_WINDOW
static int open_window(void) { return full; }
static void show(const char *text) {
    puts(text);
    fflush(stdout);
}
#else
#include <wayland-client.h>
#include "xdg-shell-client-protocol.h"

static struct wl_display *display;
static struct wl_compositor *compositor;
static struct wl_shm *shm;
static struct xdg_wm_base *base;
static struct wl_surface *surface;
static struct xdg_toplevel *window;

static void on_global(void *data, struct wl_registry *registry, uint32_t name, const char *kind, uint32_t version) {
    (void)data;
    (void)version;
    if (!strcmp(kind, wl_compositor_interface.name))
        compositor = wl_registry_bind(registry, name, &wl_compositor_interface, 4);
    else if (!strcmp(kind, wl_shm_interface.name))
        shm = wl_registry_bind(registry, name, &wl_shm_interface, 1);
    else if (!strcmp(kind, xdg_wm_base_interface.name))
        base = wl_registry_bind(registry, name, &xdg_wm_base_interface, 1);
}
static void on_global_remove(void *data, struct wl_registry *registry, uint32_t name) {
    (void)data;
    (void)registry;
    (void)name;
}
static void on_ping(void *data, struct xdg_wm_base *from, uint32_t serial) {
    (void)data;
    xdg_wm_base_pong(from, serial);
}
static void on_surface_configure(void *data, struct xdg_surface *from, uint32_t serial) {
    (void)data;
    xdg_surface_ack_configure(from, serial);
}
static void on_configure(void *data, struct xdg_toplevel *from, int32_t w, int32_t h, struct wl_array *states) {
    (void)data;
    (void)from;
    (void)w;
    (void)h;
    (void)states;
}
static void on_close(void *data, struct xdg_toplevel *from) {
    (void)data;
    (void)from;
    if (!stays)
        exit(0);
}

static int open_window(void) {
    static const struct wl_registry_listener globals = {on_global, on_global_remove};
    static const struct xdg_wm_base_listener pings = {on_ping};
    static const struct xdg_surface_listener surfaces = {on_surface_configure};
    static const struct xdg_toplevel_listener toplevels = {.configure = on_configure, .close = on_close};
    if (!(display = wl_display_connect(NULL)))
        return 1;
    wl_registry_add_listener(wl_display_get_registry(display), &globals, NULL);
    wl_display_roundtrip(display);
    int file = memfd_create("picture", 0);
    size_t bytes = WIDTH * HEIGHT * 4;
    if (!compositor || !shm || !base || file < 0 || ftruncate(file, bytes))
        return 1;
    xdg_wm_base_add_listener(base, &pings, NULL);
    surface = wl_compositor_create_surface(compositor);
    struct xdg_surface *role = xdg_wm_base_get_xdg_surface(base, surface);
    xdg_surface_add_listener(role, &surfaces, NULL);
    window = xdg_surface_get_toplevel(role);
    xdg_toplevel_add_listener(window, &toplevels, NULL);
    if (full)
        xdg_toplevel_set_fullscreen(window, NULL);
    wl_surface_commit(surface);
    wl_display_roundtrip(display);
    struct wl_shm_pool *pool = wl_shm_create_pool(shm, file, bytes);
    wl_surface_attach(surface, wl_shm_pool_create_buffer(pool, 0, WIDTH, HEIGHT, WIDTH * 4, WL_SHM_FORMAT_XRGB8888), 0, 0);
    wl_surface_damage(surface, 0, 0, WIDTH, HEIGHT);
    wl_surface_commit(surface);
    return wl_display_roundtrip(display) < 0;
}

static void show(const char *text) {
    xdg_toplevel_set_title(window, text);
    wl_display_roundtrip(display);
}
#endif

static __attribute__((format(printf, 1, 2))) void say(const char *format, ...) {
    char text[200];
    va_list words;
    va_start(words, format);
    vsnprintf(text, sizeof text, format, words);
    va_end(words);
    show(text);
}

static double now_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return now.tv_sec * 1e3 + now.tv_nsec / 1e6;
}

static VkPhysicalDevice physical;
static VkDevice device;

static int make_buffer(VkMemoryPropertyFlags want, VkBuffer *buffer, VkDeviceMemory *memory) {
    VkBufferCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = BYTES,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    CHECK(vkCreateBuffer(device, &info, NULL, buffer));
    VkMemoryRequirements needs;
    VkPhysicalDeviceMemoryProperties kinds;
    vkGetBufferMemoryRequirements(device, *buffer, &needs);
    vkGetPhysicalDeviceMemoryProperties(physical, &kinds);
    uint32_t kind = 0;
    while (kind < kinds.memoryTypeCount
           && (!(needs.memoryTypeBits >> kind & 1) || (kinds.memoryTypes[kind].propertyFlags & want) != want))
        kind++;
    VkMemoryAllocateInfo allocate = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = needs.size, .memoryTypeIndex = kind,
    };
    CHECK(vkAllocateMemory(device, &allocate, NULL, memory));
    CHECK(vkBindBufferMemory(device, *buffer, *memory, 0));
    return 0;
}

int main(int argc, char **argv) {
    stays = argc > 1 && !strcmp(argv[1], "stay");
    full = argc > 1 && !strcmp(argv[1], "full");
    uint32_t run = 0;
    if (open_window() || getrandom(&run, sizeof run, 0) != sizeof run)
        return 1;
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1};
    VkInstanceCreateInfo start = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance instance;
    CHECK(vkCreateInstance(&start, NULL, &instance));
    uint32_t count = 1;
    VkResult found = vkEnumeratePhysicalDevices(instance, &count, &physical);
    if ((found && found != VK_INCOMPLETE) || !count) {
        say("no card, %d", found);
        sleep(60);
        return 1;
    }
    float priority = 1;
    VkDeviceQueueCreateInfo queues = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &priority,
    };
    VkDeviceCreateInfo open = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &queues,
    };
    CHECK(vkCreateDevice(physical, &open, NULL, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, 0, 0, &queue);
    VkBuffer card, copy;
    VkDeviceMemory card_memory, copy_memory;
    if (make_buffer(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &card, &card_memory)
        || make_buffer(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &copy, &copy_memory))
        return 1;
    uint32_t *seen;
    CHECK(vkMapMemory(device, copy_memory, 0, VK_WHOLE_SIZE, 0, (void **)&seen));
    // A page of another program would have its content here.
    size_t foreign = 0;
    for (size_t i = 0; i < BYTES / 4; i++)
        foreign += seen[i] != 0;
    VkCommandPoolCreateInfo pool_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(device, &pool_info, NULL, &pool));
    VkCommandBufferAllocateInfo two = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 2,
    };
    VkCommandBuffer work[2];
    CHECK(vkAllocateCommandBuffers(device, &two, work));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VkBufferCopy all = {.size = BYTES};
    CHECK(vkBeginCommandBuffer(work[0], &begin));
    vkCmdFillBuffer(work[0], card, 0, BYTES, run);
    CHECK(vkEndCommandBuffer(work[0]));
    CHECK(vkBeginCommandBuffer(work[1], &begin));
    vkCmdCopyBuffer(work[1], card, copy, 1, &all);
    CHECK(vkEndCommandBuffer(work[1]));
    VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence;
    CHECK(vkCreateFence(device, &fence_info, NULL, &fence));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1};
    for (unsigned round = 0;; round++) {
        submit.pCommandBuffers = &work[round > 0];
        CHECK(vkQueueSubmit(queue, 1, &submit, fence));
        CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX));
        CHECK(vkResetFences(device, 1, &fence));
        size_t bad = 0;
        double began = now_ms();
        for (size_t i = 0; round && i < BYTES / 4; i++)
            bad += seen[i] != run;
        if (round)
            say("run=%08x round=%u bad=%zu foreign=%zu read=%.0f ms", run, round, bad, foreign, now_ms() - began);
        memset(seen, 0, BYTES);
        usleep(500000);
    }
}
