#pragma once
#include <string.h>
#include "display_scanout.h"

struct property {
    const char *name;
    uint64_t value;
    uint32_t id;
};

// Atomic properties expose cropping and scaling that GETCRTC omits.
static int match_properties(int fd, uint32_t object, uint32_t type,
                            struct property *expected, size_t count) {
    drmModeObjectProperties *props = drmModeObjectGetProperties(fd, object, type);
    if (!props) return -1;
    size_t matches = 0;
    for (uint32_t i = 0; i < props->count_props; ++i) {
        drmModePropertyRes *p = drmModeGetProperty(fd, props->props[i]);
        if (!p) goto fail;
        int ok = strcmp(p->name, "rotation") || props->prop_values[i] == DRM_MODE_ROTATE_0;
        for (size_t j = 0; j < count; ++j) {
            if (strcmp(expected[j].name, p->name)) continue;
            ok = !expected[j].id && props->prop_values[i] == expected[j].value;
            expected[j].id = p->prop_id;
            ++matches;
            break;
        }
        drmModeFreeProperty(p);
        if (!ok) goto fail;
    }
    drmModeFreeObjectProperties(props);
    return matches == count ? 0 : -1;
fail:
    drmModeFreeObjectProperties(props);
    return -1;
}

static int check_return(struct display_scanout *s) {
    drmModePlaneRes *planes = drmModeGetPlaneResources(s->fd);
    if (!planes) return -1;
    uint32_t primary = 0;
    uint32_t i;
    for (i = 0; i < planes->count_planes; ++i) {
        drmModePlane *p = drmModeGetPlane(s->fd, planes->planes[i]);
        if (!p) break;
        int busy = p->crtc_id || p->fb_id;
        int valid = !busy || (!primary && p->crtc_id == s->crtc && p->fb_id == s->original);
        if (busy) primary = p->plane_id;
        drmModeFreePlane(p);
        if (!valid) break;
    }
    int complete = i == planes->count_planes;
    drmModeFreePlaneResources(planes);
    struct property active = {"ACTIVE", 1, 0};
    struct property props[] = {
        {"FB_ID", s->original, 0}, {"type", DRM_PLANE_TYPE_PRIMARY, 0},
        {"CRTC_ID", s->crtc, 0}, {"CRTC_X", 0, 0}, {"CRTC_Y", 0, 0},
        {"CRTC_W", s->width, 0}, {"CRTC_H", s->height, 0},
        {"SRC_X", 0, 0}, {"SRC_Y", 0, 0},
        {"SRC_W", s->width << 16, 0}, {"SRC_H", s->height << 16, 0},
    };
    if (!complete || !primary || match_properties(s->fd, s->crtc, DRM_MODE_OBJECT_CRTC, &active, 1) ||
        match_properties(s->fd, primary, DRM_MODE_OBJECT_PLANE, props,
                         sizeof(props) / sizeof(*props))) return -1;

    // Legacy page flips cannot switch the pixel format. GETFB2 can
    // allocate a new handle for each distinct buffer in the response.
    drmModeFB2 *fb = drmModeGetFB2(s->fd, s->original);
    if (!fb) return -1;
    int ok = fb->pixel_format == DRM_FORMAT_XRGB8888 &&
             fb->width == s->width && fb->height == s->height;
    for (int i = 0; i < 4; ++i) {
        int unique = fb->handles[i] != 0;
        for (int j = 0; j < i; ++j)
            if (fb->handles[j] == fb->handles[i]) unique = 0;
        if (unique && drmCloseBufferHandle(s->fd, fb->handles[i])) ok = 0;
    }
    drmModeFreeFB2(fb);
    if (!ok) return -1;

    // Ask the driver to validate the existing return target without
    // changing the output. This alone cannot prove a future page flip.
    drmModeAtomicReq *req = drmModeAtomicAlloc();
    if (!req) return -1;
    ok = drmModeAtomicAddProperty(req, primary, props[0].id, s->original) >= 0 &&
         !drmModeAtomicCommit(s->fd, req, DRM_MODE_ATOMIC_TEST_ONLY, NULL);
    drmModeAtomicFree(req);
    if (!ok) return -1;
    drmModeCrtc *live = drmModeGetCrtc(s->fd, s->crtc);
    if (!live) return -1;
    ok = live->mode_valid && live->buffer_id == s->original && !live->x && !live->y &&
         live->width == s->width && live->height == s->height &&
         !memcmp(&live->mode, s->mode, sizeof(live->mode));
    drmModeFreeCrtc(live);
    return ok ? 0 : -1;
}

// Accept one existing, unscaled console. Never guess a mode, take over
// another DRM master, or enable a panel without a return framebuffer.
static int find_console(struct display_scanout *s, drmModeModeInfo *mode) {
    if (!drmIsMaster(s->fd) || drmSetClientCap(s->fd, DRM_CLIENT_CAP_ATOMIC, 1)) return -1;
    drmModeRes *r = drmModeGetResources(s->fd);
    if (!r) return -1;
    int ok = 0;
    for (int i = 0; i < r->count_crtcs; ++i) {
        drmModeCrtc *c = drmModeGetCrtc(s->fd, r->crtcs[i]);
        if (!c) goto done;
        if (c->mode_valid || c->buffer_id) {
            if (s->crtc || !c->mode_valid || !c->buffer_id || c->x || c->y) {
                drmModeFreeCrtc(c);
                goto done;
            }
            s->crtc = c->crtc_id;
            s->original = c->buffer_id;
            s->width = c->width;
            s->height = c->height;
            *mode = c->mode;
            s->mode = mode;
        }
        drmModeFreeCrtc(c);
    }
    if (!s->crtc || !s->width || !s->height || s->width > 4096 || s->height > 2160)
        goto done;
    for (int i = 0; i < r->count_connectors; ++i) {
        drmModeConnector *out = drmModeGetConnectorCurrent(s->fd, r->connectors[i]);
        if (!out) goto done;
        uint32_t encoder = out->encoder_id;
        int connected = out->connection == DRM_MODE_CONNECTED;
        drmModeFreeConnector(out);
        if (!encoder) continue;
        drmModeEncoder *e = drmModeGetEncoder(s->fd, encoder);
        if (!e) goto done;
        int attached = e->crtc_id == s->crtc;
        drmModeFreeEncoder(e);
        if (attached) {
            if (!connected || s->connector) goto done;
            s->connector = r->connectors[i];
        }
    }
    ok = s->connector && !check_return(s);
done:
    drmModeFreeResources(r);
    return ok ? 0 : -1;
}

// The receipt belongs to the original connector and mode. Equal sizes
// alone cannot distinguish a changed refresh rate or a hotplug.
static int console_restored(const struct display_scanout *s) {
    struct display_scanout live = {.fd = s->fd};
    drmModeModeInfo returned;
    return !find_console(&live, &returned) && live.original == s->original &&
           live.crtc == s->crtc && live.connector == s->connector &&
           !memcmp(&returned, s->mode, sizeof(returned));
}
