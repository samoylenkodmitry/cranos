// Exercise initial selection and the recovery receipt without a DRM device.
// The real vkms test also exercises the driver's atomic check and page flips.
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "display_console.h"

static enum { OK, BUSY, GOP_ONLY, OVERLAY, INACTIVE, ROTATED, CROPPED, SCALED,
              FORMAT, REJECTED, RACE, HOTPLUG, REFRESH } fault;
static unsigned commits, closed;
static int dual, clone_route, sibling_changed, unplug, reordering;
static uint32_t selected = 7, flipped;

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
    r->count_crtcs = r->count_connectors = dual ? 2 : 1;
    r->crtcs = calloc(2, sizeof(uint32_t));
    r->connectors = calloc(2, sizeof(uint32_t));
    r->crtcs[reordering] = 7;
    r->crtcs[!reordering] = 9;
    r->connectors[1] = 11;
    *r->connectors = fault == HOTPLUG ? 10 : 8;
    return r;
}

drmModeCrtc *drmModeGetCrtc(int fd, uint32_t crtc) {
    assert(fd == 9 && (crtc == 7 || crtc == 9));
    drmModeCrtc *c = calloc(1, sizeof(*c));
    c->crtc_id = crtc;
    c->mode_valid = fault != GOP_ONLY;
    c->buffer_id = fault == GOP_ONLY ? 0 : (fault == RACE && commits ? 6 : 5);
    if (flipped && crtc == 7) c->buffer_id = flipped;
    if (crtc == 9) c->buffer_id = sibling_changed ? 15 : 6;
    c->mode.hdisplay = c->width = crtc == 7 ? 1280 : 3840;
    c->mode.vdisplay = c->height = crtc == 7 ? 800 : 2160;
    c->mode.vrefresh = 60;
    c->mode.clock = fault == REFRESH ? 84000 : 72000;
    return c;
}

drmModeConnector *drmModeGetConnectorCurrent(int fd, uint32_t id) {
    assert(fd == 9 && (id == 8 || id == 10 || id == 11));
    drmModeConnector *out = calloc(1, sizeof(*out));
    out->connection = unplug && id == 11 ? DRM_MODE_DISCONNECTED : DRM_MODE_CONNECTED;
    out->encoder_id = id == 11 ? 13 : 12;
    out->connector_type = id == 11 ? DRM_MODE_CONNECTOR_HDMIA : DRM_MODE_CONNECTOR_eDP;
    out->connector_type_id = 1;
    out->count_modes = 20;
    out->modes = calloc(20, sizeof(*out->modes));
    for (int i = 0; i < 20; ++i)
        out->modes[i] = (drmModeModeInfo){.hdisplay = 1920, .vdisplay = 1080,
            .clock = 148500, .htotal = 2200, .vtotal = 1125, .type = DRM_MODE_TYPE_PREFERRED};
    return out;
}

drmModeEncoder *drmModeGetEncoder(int fd, uint32_t id) {
    assert(fd == 9 && (id == 12 || id == 13));
    drmModeEncoder *e = calloc(1, sizeof(*e));
    e->crtc_id = id == 12 || clone_route ? 7 : 9;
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
    if (id == 21 && dual) {
        p->crtc_id = 9;
        p->fb_id = 6;
    }
    return p;
}

static const char *names[] = {"ACTIVE", "type", "CRTC_ID", "FB_ID", "CRTC_X", "CRTC_Y",
    "CRTC_W", "CRTC_H", "SRC_X", "SRC_Y", "SRC_W", "SRC_H", "rotation"};

drmModeObjectProperties *drmModeObjectGetProperties(int fd, uint32_t id, uint32_t type) {
    unsigned w = selected == 7 ? 1280 : 3840, h = selected == 7 ? 800 : 2160;
    assert(fd == 9 && ((id == selected && type == DRM_MODE_OBJECT_CRTC) ||
                       (id == (selected == 7 ? 20u : 21u) && type == DRM_MODE_OBJECT_PLANE)));
    uint64_t values[] = {fault != INACTIVE, DRM_PLANE_TYPE_PRIMARY, selected, selected == 7 ? 5u : 6u, 0, 0, w, h,
        fault == CROPPED, 0, (fault == SCALED ? 640u : w) << 16, h << 16,
        fault == ROTATED ? DRM_MODE_ROTATE_180 : DRM_MODE_ROTATE_0};
    drmModeObjectProperties *p = calloc(1, sizeof(*p));
    p->count_props = id == selected ? 1 : sizeof(values)/sizeof(*values) - 1;
    p->props = calloc(p->count_props, sizeof(uint32_t));
    p->prop_values = calloc(p->count_props, sizeof(uint64_t));
    for (uint32_t i = 0; i < p->count_props; ++i) {
        p->props[i] = i + 1 + (id != selected);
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
    assert(fd == 9 && id == (selected == 7 ? 5u : 6u));
    drmModeFB2 *fb = calloc(1, sizeof(*fb));
    fb->width = id == 5 ? 1280 : 3840;
    fb->height = id == 5 ? 800 : 2160;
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
    assert(req && id == (selected == 7 ? 20u : 21u) && property == 4 &&
           value == (selected == 7 ? 5u : 6u));
    drmModeAtomicSetCursor(req, 1);
    return 1;
}

int drmModeAtomicCommit(int fd, drmModeAtomicReq *req, uint32_t flags, void *data) {
    assert(fd == 9 && drmModeAtomicGetCursor(req) == 1 && flags == DRM_MODE_ATOMIC_TEST_ONLY);
    assert(!data && closed == 1 && !commits++);
    return fault == REJECTED ? -1 : 0;
}

int main(int argc, char **argv) {
    struct display_scanout s = {.fd = 9};
    struct console_layout layout;
    assert(!find_console(&s, 0, &layout) && commits == 1);
    for (fault = OK; fault <= REFRESH; fault++) {
        commits = closed = 0;
        assert(console_restored(&s, &layout) == (fault == OK));
        assert(commits == (fault == OK || (fault >= REJECTED && fault != HOTPLUG)));
        assert(closed == (fault == OK || (fault >= FORMAT && fault != HOTPLUG)));
    }

    fault = OK;
    dual = 1;
    commits = closed = 0;
    struct display_inventory report;
    assert(!inventory(9, &report) && report.outputs == 2 && !commits);
    assert(!memcmp(report.tag, DISPLAY_QUERY, 4));
    assert(report.items[0].connector == 8 && report.items[1].connector == 11);
    assert(report.items[0].current.width == 1280 && report.items[1].current.width == 3840);
    assert(report.items[1].modes == 20 && report.items[1].advertised[15].millihz == 60000);
    if (argc == 2 && !strcmp(argv[1], "--fixture"))
        return fwrite(&report, sizeof(report), 1, stdout) != 1;
    assert(find_console(&s, 0, &layout) && find_console(&s, 12, &layout) && !commits);
    clone_route = 1;
    assert(find_console(&s, 8, &layout) && !commits);
    clone_route = 0;
    assert(!find_console(&s, 8, &layout) && s.crtc == 7);
    reordering = 1;
    commits = closed = 0;
    assert(console_restored(&s, &layout));
    flipped = s.active = 16;
    assert(layout_matches(&s, &layout, 1) && target_attached(&s));
    assert(!layout_matches(&s, &layout, 0));
    flipped = 17;
    assert(!layout_matches(&s, &layout, 1) && !target_attached(&s));
    flipped = s.active = 0;
    sibling_changed = 1;
    assert(!layout_matches(&s, &layout, 1));
    commits = closed = 0;
    assert(target_attached(&s) && !console_restored(&s, &layout));
    sibling_changed = 0;
    unplug = 1;
    commits = closed = 0;
    assert(target_attached(&s) && !console_restored(&s, &layout));
    unplug = 0;
    clone_route = 1;
    assert(!target_attached(&s));
    clone_route = 0;
    commits = closed = 0;
    selected = 9;
    assert(!find_console(&s, 11, &layout) && s.crtc == 9 && s.width == 3840);
    unplug = 1;
    assert(!target_attached(&s) && !console_restored(&s, &layout));
}
