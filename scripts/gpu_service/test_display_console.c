// Exercise initial selection and the recovery receipt without a DRM device.
// The real vkms test also exercises the driver's atomic check and page flips.
#include <assert.h>
#include <stdlib.h>
#include "display_console.h"

static enum { OK, BUSY, GOP_ONLY, OVERLAY, INACTIVE, ROTATED, CROPPED, SCALED,
              FORMAT, REJECTED, RACE, HOTPLUG, REFRESH } fault;
static unsigned commits, closed;

int drmIsMaster(int fd) {
    assert(fd == 9);
    return fault != BUSY;
}

int drmSetClientCap(int fd, uint64_t cap, uint64_t value) {
    assert(fd == 9 && cap == DRM_CLIENT_CAP_ATOMIC && value == 1);
    return 0;
}

drmModeRes *drmModeGetResources(int fd) {
    assert(fd == 9);
    drmModeRes *r = calloc(1, sizeof(*r));
    r->count_crtcs = r->count_connectors = 1;
    r->crtcs = malloc(sizeof(uint32_t));
    r->connectors = malloc(sizeof(uint32_t));
    *r->crtcs = 7;
    *r->connectors = fault == HOTPLUG ? 10 : 8;
    return r;
}

drmModeCrtc *drmModeGetCrtc(int fd, uint32_t crtc) {
    assert(fd == 9 && crtc == 7);
    drmModeCrtc *c = calloc(1, sizeof(*c));
    c->crtc_id = crtc;
    c->mode_valid = fault != GOP_ONLY;
    c->buffer_id = fault == GOP_ONLY ? 0 : (fault == RACE && commits ? 6 : 5);
    c->width = 1280;
    c->height = 800;
    c->mode.clock = fault == REFRESH ? 84000 : 72000;
    return c;
}

drmModeConnector *drmModeGetConnectorCurrent(int fd, uint32_t id) {
    assert(fd == 9 && (id == 8 || id == 10));
    drmModeConnector *out = calloc(1, sizeof(*out));
    out->connection = DRM_MODE_CONNECTED;
    out->encoder_id = 12;
    return out;
}

drmModeEncoder *drmModeGetEncoder(int fd, uint32_t id) {
    assert(fd == 9 && id == 12);
    drmModeEncoder *e = calloc(1, sizeof(*e));
    e->crtc_id = 7;
    return e;
}

drmModePlaneRes *drmModeGetPlaneResources(int fd) {
    assert(fd == 9);
    drmModePlaneRes *r = calloc(1, sizeof(*r));
    r->count_planes = 2;
    r->planes = calloc(2, sizeof(uint32_t));
    r->planes[0] = 20;
    r->planes[1] = 21;
    return r;
}

drmModePlane *drmModeGetPlane(int fd, uint32_t id) {
    assert(fd == 9 && (id == 20 || id == 21));
    drmModePlane *p = calloc(1, sizeof(*p));
    p->plane_id = id;
    if (id == 20 || fault == OVERLAY) {
        p->crtc_id = 7;
        p->fb_id = id == 20 ? 5 : 6;
    }
    return p;
}

static const char *names[] = {"ACTIVE", "type", "CRTC_ID", "FB_ID", "CRTC_X", "CRTC_Y",
    "CRTC_W", "CRTC_H", "SRC_X", "SRC_Y", "SRC_W", "SRC_H", "rotation"};

drmModeObjectProperties *drmModeObjectGetProperties(int fd, uint32_t id, uint32_t type) {
    assert(fd == 9 && ((id == 7 && type == DRM_MODE_OBJECT_CRTC) ||
                       (id == 20 && type == DRM_MODE_OBJECT_PLANE)));
    uint64_t values[] = {fault != INACTIVE, DRM_PLANE_TYPE_PRIMARY, 7, 5, 0, 0, 1280, 800,
        fault == CROPPED, 0, (fault == SCALED ? 640u : 1280u) << 16, 800u << 16,
        fault == ROTATED ? DRM_MODE_ROTATE_180 : DRM_MODE_ROTATE_0};
    drmModeObjectProperties *p = calloc(1, sizeof(*p));
    p->count_props = id == 7 ? 1 : sizeof(values)/sizeof(*values) - 1;
    p->props = calloc(p->count_props, sizeof(uint32_t));
    p->prop_values = calloc(p->count_props, sizeof(uint64_t));
    for (uint32_t i = 0; i < p->count_props; ++i) {
        p->props[i] = i + 1 + (id != 7);
        p->prop_values[i] = values[p->props[i] - 1];
    }
    return p;
}

drmModePropertyRes *drmModeGetProperty(int fd, uint32_t id) {
    assert(fd == 9 && id && id <= sizeof(names)/sizeof(*names));
    drmModePropertyRes *p = calloc(1, sizeof(*p));
    p->prop_id = id;
    strcpy(p->name, names[id - 1]);
    return p;
}

drmModeFB2 *drmModeGetFB2(int fd, uint32_t id) {
    assert(fd == 9 && id == 5);
    drmModeFB2 *fb = calloc(1, sizeof(*fb));
    fb->width = 1280;
    fb->height = 800;
    fb->pixel_format = fault == FORMAT ? DRM_FORMAT_NV12 : DRM_FORMAT_XRGB8888;
    fb->handles[0] = 44;
    if (fault == FORMAT) fb->handles[1] = 44;
    return fb;
}

int drmCloseBufferHandle(int fd, uint32_t handle) {
    assert(fd == 9 && handle == 44 && !closed++);
    return 0;
}

int drmModeAtomicAddProperty(drmModeAtomicReq *req, uint32_t id, uint32_t property, uint64_t value) {
    assert(req && id == 20 && property == 4 && value == 5);
    drmModeAtomicSetCursor(req, 1);
    return 1;
}

int drmModeAtomicCommit(int fd, drmModeAtomicReq *req, uint32_t flags, void *data) {
    assert(fd == 9 && drmModeAtomicGetCursor(req) == 1 && flags == DRM_MODE_ATOMIC_TEST_ONLY);
    assert(!data && closed == 1 && !commits++);
    return fault == REJECTED ? -1 : 0;
}

int main(void) {
    struct display_scanout s = {.fd = 9};
    drmModeModeInfo mode;
    assert(!find_console(&s, &mode) && commits == 1);
    for (fault = OK; fault <= REFRESH; fault++) {
        commits = closed = 0;
        assert(console_restored(&s) == (fault == OK));
        assert(commits == (fault == OK || fault >= REJECTED));
        assert(closed == (fault == OK || fault >= FORMAT));
    }
}
