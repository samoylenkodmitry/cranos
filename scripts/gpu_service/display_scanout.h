#pragma once
#include <linux/sync_file.h>
#include <poll.h>
#include <stdint.h>
#include <sys/ioctl.h>
#include <xf86drm.h>
#include <xf86drmMode.h>
#include <drm_fourcc.h>
#include "display_frame.h"

// The owner supplies an exclusive KMS fd and a CRTC. An idle virtual
// output also needs its connector and mode. Preserve an existing FB.
// A timeout leaves both buffers pinned until the owner recovers the CRTC.
struct display_scanout {
    int fd;
    uint32_t crtc, original, width, height;
    uint32_t connector;
    drmModeModeInfo *mode;
    uint32_t active, pending;
    uint64_t active_serial, newest;
    int completed;
};

static void display_flip_done(int fd, unsigned seq, unsigned sec, unsigned us, void *cookie) {
    (void)seq;
    (void)sec;
    (void)us;
    struct display_scanout *s = cookie;
    if (s->fd == fd && s->pending)
        s->completed = 1;
}

static int display_is_current(struct display_scanout *s, uint32_t fb) {
    drmModeCrtc *c = drmModeGetCrtc(s->fd, s->crtc);
    if (!c) return 0;
    int ok = !fb ? !c->mode_valid && !c->buffer_id : c->mode_valid && c->buffer_id == fb &&
             c->width == s->width && c->height == s->height && !c->x && !c->y;
    drmModeFreeCrtc(c);
    return ok;
}

// The application may release the PREVIOUS image only after the matching
// flip event and a check of the live CRTC. A successful ioctl is too early.
static int display_flip(struct display_scanout *s, uint32_t fb, uint64_t serial,
                        uint64_t *retired) {
    *retired = 0;
    if (s->pending || fb == s->active || (serial && !fb) ||
        (serial ? fb == s->original || serial <= s->newest : fb != s->original || !s->active) ||
        !display_is_current(s, s->active ? s->active : s->original))
        return -1;
    s->completed = 0;
    // A previously disabled virtual output has no console framebuffer.
    // A synchronous modeset starts it. Disable it before the final release.
    if (!s->original && (!s->active || !serial)) {
        if (!s->connector || !s->mode ||
            drmModeSetCrtc(s->fd, s->crtc, fb, 0, 0, fb ? &s->connector : NULL,
                           fb ? 1 : 0, fb ? s->mode : NULL)) return -1;
        s->pending = fb ? fb : s->active;
        if (!display_is_current(s, fb)) return -1;
    } else {
        if (drmModePageFlip(s->fd, s->crtc, fb, DRM_MODE_PAGE_FLIP_EVENT, s))
            return -1;
        s->pending = fb;
        drmEventContext ev = {.version = 2, .page_flip_handler = display_flip_done};
        struct pollfd p = {.fd = s->fd, .events = POLLIN};
        if (poll(&p, 1, 1000) != 1 || p.revents != POLLIN || drmHandleEvent(s->fd, &ev) ||
            !s->completed || !display_is_current(s, fb))
            return -1;
    }
    if (s->active && drmModeRmFB(s->fd, s->active)) return -1;
    *retired = s->active_serial;
    s->active_serial = serial;
    if (serial) s->newest = serial;
    s->active = serial ? fb : 0;
    s->pending = 0;
    return 0;
}

static inline int display_present(struct display_scanout *s, struct display_frame frame,
                                  int dmabuf, int sync, uint64_t serial, uint64_t *retired) {
    *retired = 0;
    if (!serial || serial <= s->newest || s->pending || !valid_display_frame(frame) ||
        frame.width != s->width || frame.height != s->height)
        return -1;
    struct pollfd p = {.fd = sync, .events = POLLIN};
    struct sync_file_info info = {0};
    if (poll(&p, 1, 1000) != 1 || p.revents != POLLIN ||
        ioctl(sync, SYNC_IOC_FILE_INFO, &info) || info.status <= 0)
        return -1;
    uint32_t handles[4] = {0}, pitches[4] = {frame.pitch}, offsets[4] = {0}, fb;
    if (drmPrimeFDToHandle(s->fd, dmabuf, handles)) return -1;
    int rc = drmModeAddFB2(s->fd, frame.width, frame.height, DRM_FORMAT_XRGB8888,
                           handles, pitches, offsets, &fb, 0);
    // This dedicated import fd has no other users of the GEM handle.
    drmCloseBufferHandle(s->fd, handles[0]);
    if (rc) return -1;
    rc = display_flip(s, fb, serial, retired);
    if (rc && !s->pending) drmModeRmFB(s->fd, fb);
    return rc;
}
