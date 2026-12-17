// Run as the producer under cranos_display_owner on a private vkms card.
// The two dumb buffers stand in for the exported Vulkan copy targets.
#define _GNU_SOURCE
#include <assert.h>
#include <linux/dma-buf.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <xf86drm.h>
#include <xf86drmMode.h>
#include "display_link.h"

// The two vkms controllers may start on the same fbcon framebuffer.
// Resolve the selected connector independently of the owner's choice.
static uint32_t target;
static drmModeCrtc *sibling;

static void select_output(int fd, const char *connector) {
    drmModeRes *r = drmModeGetResources(fd);
    assert(r && r->count_crtcs == (connector ? 2 : 1));
    target = r->crtcs[0];
    if (connector) {
        uint32_t id;
        assert(!display_number(connector, &id));
        drmModeConnector *out = drmModeGetConnectorCurrent(fd, id);
        assert(out && out->connection == DRM_MODE_CONNECTED);
        drmModeEncoder *e = drmModeGetEncoder(fd, out->encoder_id);
        assert(e && (e->crtc_id == r->crtcs[0] || e->crtc_id == r->crtcs[1]));
        target = e->crtc_id;
        sibling = drmModeGetCrtc(fd, r->crtcs[target == r->crtcs[0]]);
        assert(sibling && sibling->mode_valid && sibling->buffer_id);
        drmModeFreeEncoder(e);
        drmModeFreeConnector(out);
    }
    drmModeFreeResources(r);
}

static uint32_t current(int fd, uint32_t *width, uint32_t *height) {
    if (sibling) {
        drmModeCrtc *other = drmModeGetCrtc(fd, sibling->crtc_id);
        assert(other && other->mode_valid && other->buffer_id == sibling->buffer_id &&
               other->x == sibling->x && other->y == sibling->y &&
               !memcmp(&other->mode, &sibling->mode, sizeof(other->mode)));
        drmModeFreeCrtc(other);
    }
    drmModeCrtc *c = drmModeGetCrtc(fd, target);
    assert(c && c->mode_valid && c->buffer_id);
    *width = c->width;
    *height = c->height;
    uint32_t fb = c->buffer_id;
    drmModeFreeCrtc(c);
    return fb;
}

int main(int argc, char **argv) {
    assert((argc == 7 || argc == 8) && !strcmp(argv[1], "--display-fd"));
    struct display_link link = {.fd = -1};
    assert(!display_connect(&link, argv[2], argv[3]));
    int fd = open(argv[5], O_RDWR | O_CLOEXEC);
    drmVersion *v = drmGetVersion(fd);
    assert(v && !strcmp(v->name, "vkms") && !drmIsMaster(fd));
    drmFreeVersion(v);
    select_output(fd, argc == 8 ? argv[7] : NULL);
    uint32_t w, h;
    uint32_t original = current(fd, &w, &h), prev = original;
    struct drm_mode_create_dumb buf[2] = {0};
    uint32_t *pixels[2];
    int dma[2];
    for (unsigned i = 0; i < 2; i++) {
        buf[i] = (struct drm_mode_create_dumb){.width = w, .height = h, .bpp = 32};
        assert(!ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &buf[i]));
        assert(!drmPrimeHandleToFD(fd, buf[i].handle, DRM_CLOEXEC | DRM_RDWR, &dma[i]));
        struct drm_mode_map_dumb map = {.handle = buf[i].handle};
        assert(!ioctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &map));
        pixels[i] = mmap(NULL, buf[i].size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, map.offset);
        assert(pixels[i] != MAP_FAILED);
    }
    for (unsigned i = 0; i < 6; ++i) {
        int slot = i % 2;
        if (i >= 2) assert(link.retired == 100 + 7 * (i - 2));
        memset(pixels[slot], 31 * (i + 1), buf[slot].size);
        struct dma_buf_export_sync_file fence = {.flags = DMA_BUF_SYNC_READ, .fd = -1};
        assert(!ioctl(dma[slot], DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &fence));
        int fds[2] = {dma[slot], fence.fd};
        struct display_frame frame = {1, w, h, buf[slot].pitch};
        if (i == 2) {
            if (!strcmp(argv[6], "cancel")) _exit(0);
            if (!strcmp(argv[6], "stale")) link.generation++;
            if (!strcmp(argv[6], "size")) --frame.width;
        }
        int rc = display_submit(&link, frame, 100 + 7 * i, fds);
        close(fence.fd);
        if (i == 2 && strcmp(argv[6], "normal")) {
            assert(rc && link.active == 107 && link.retired == 100);
            return 0;
        }
        assert(!rc);
        uint32_t now = current(fd, &w, &h);
        assert(now != prev && now != original);
        prev = now;
    }
    assert(!display_finish(&link));
    char byte;
    assert(read(atoi(argv[4]), &byte, 1) == 1 && byte == 'R');
    assert(link.retired == 135 && current(fd, &w, &h) == original);
    if (sibling) drmModeFreeCrtc(sibling);
    puts("PASS six flips, previous target retirement and original console");
}
