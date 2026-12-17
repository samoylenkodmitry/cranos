#pragma once
#include <string.h>
#include "display_scanout.h"
#include "display_inventory.h"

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
        // The selected CRTC must have a single primary plane. Other
        // controllers own their own planes, even on the same card.
        if (p->crtc_id && p->crtc_id != s->crtc && p->fb_id) {
            drmModeFreePlane(p);
            continue;
        }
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

static struct display_mode describe_mode(const drmModeModeInfo *m) {
    uint64_t hz = (uint64_t)m->vrefresh * 1000;
    if (m->clock && m->htotal && m->vtotal) {
        uint64_t pixels = (uint64_t)m->htotal * m->vtotal;
        uint64_t clock = (uint64_t)m->clock * 1000000;
        if (m->flags & DRM_MODE_FLAG_INTERLACE) clock *= 2;
        if (m->flags & DRM_MODE_FLAG_DBLSCAN) pixels *= 2;
        if (m->vscan > 1) pixels *= m->vscan;
        hz = (clock + pixels / 2) / pixels;
    }
    return (struct display_mode){m->hdisplay, m->vdisplay, hz <= UINT32_MAX ? (uint32_t)hz : 0,
        ((m->type & DRM_MODE_TYPE_PREFERRED) ? 1u : 0u) | ((m->flags & DRM_MODE_FLAG_INTERLACE) ? 2u : 0u)};
}

static int routing(int fd, drmModeConnector *out, uint32_t *crtc) {
    *crtc = 0;
    if (!out->encoder_id) return 0;
    drmModeEncoder *e = drmModeGetEncoder(fd, out->encoder_id);
    if (!e) return -1;
    *crtc = e->crtc_id;
    drmModeFreeEncoder(e);
    return 0;
}

// Read the cached modes. No forced connector probe, master request or modeset.
static int inventory(int fd, struct display_inventory *report) {
    drmModeRes *r = drmModeGetResources(fd);
    if (!r) return -1;
    int ok = r->count_connectors >= 0;
    *report = (struct display_inventory){.outputs = r->count_connectors};
    memcpy(report->tag, DISPLAY_QUERY, 4);
    for (unsigned i = 0; ok && i < report->outputs && i < DISPLAY_OUTPUTS; ++i) {
        struct display_output *d = &report->items[i];
        d->connector = r->connectors[i];
        drmModeConnector *out = drmModeGetConnectorCurrent(fd, d->connector);
        if (!out) { ok = 0; break; }
        d->type = out->connector_type;
        d->index = out->connector_type_id;
        d->connection = out->connection;
        d->modes = out->count_modes;
        ok = out->count_modes >= 0 && !routing(fd, out, &d->crtc);
        for (unsigned j = 0; ok && j < d->modes && j < DISPLAY_MODES; ++j)
            d->advertised[j] = describe_mode(&out->modes[j]);
        drmModeFreeConnector(out);
        if (ok && d->crtc) {
            drmModeCrtc *c = drmModeGetCrtc(fd, d->crtc);
            if (!c) { ok = 0; break; }
            if (c->mode_valid) d->current = describe_mode(&c->mode);
            drmModeFreeCrtc(c);
        }
    }
    drmModeFreeResources(r);
    return ok ? 0 : -1;
}

struct console_head {
    uint32_t crtc, connector, fb, x, y, width, height;
    drmModeModeInfo mode;
};

struct console_layout {
    unsigned count;
    struct console_head heads[DISPLAY_OUTPUTS];
};

// A single owner never clones, enables or reroutes a connector.
// A nonzero filter limits emergency recovery to the original controller.
// Normal selection and the final receipt always require the full layout.
static int read_layout(int fd, struct console_layout *layout, uint32_t filter) {
    drmModeRes *r = drmModeGetResources(fd);
    if (!r) return -1;
    int ok = 0;
    layout->count = 0;
    for (int i = 0; i < r->count_crtcs; ++i) {
        if (filter && filter != r->crtcs[i]) continue;
        drmModeCrtc *c = drmModeGetCrtc(fd, r->crtcs[i]);
        if (!c) goto done;
        if (c->mode_valid || c->buffer_id) {
            if (!c->mode_valid || !c->buffer_id || layout->count == DISPLAY_OUTPUTS) {
                drmModeFreeCrtc(c);
                goto done;
            }
            layout->heads[layout->count++] = (struct console_head){
                c->crtc_id, 0, c->buffer_id, c->x, c->y, c->width, c->height, c->mode};
        }
        drmModeFreeCrtc(c);
    }
    if (!layout->count) goto done;
    for (int i = 0; i < r->count_connectors; ++i) {
        drmModeConnector *out = drmModeGetConnectorCurrent(fd, r->connectors[i]);
        if (!out) goto done;
        uint32_t crtc;
        int connected = out->connection == DRM_MODE_CONNECTED;
        int err = routing(fd, out, &crtc);
        drmModeFreeConnector(out);
        if (err) goto done;
        if (!crtc || (filter && filter != crtc)) continue;
        unsigned j = 0;
        while (j < layout->count && layout->heads[j].crtc != crtc) ++j;
        if (!connected || j == layout->count || layout->heads[j].connector) goto done;
        layout->heads[j].connector = r->connectors[i];
    }
    for (unsigned j = 0; j < layout->count; ++j)
        if (!layout->heads[j].connector) goto done;
    ok = 1;
done:
    drmModeFreeResources(r);
    return ok ? 0 : -1;
}

static int layout_matches(const struct display_scanout *s, const struct console_layout *saved,
                          int allow_flip) {
    struct console_layout live;
    if (read_layout(s->fd, &live, 0) || live.count != saved->count) return 0;
    for (unsigned i = 0; i < live.count; ++i) {
        const struct console_head *a = &live.heads[i];
        unsigned j = 0;
        while (j < saved->count && saved->heads[j].crtc != a->crtc) ++j;
        if (j == saved->count) return 0;
        const struct console_head *b = &saved->heads[j];
        if (a->connector != b->connector || a->x != b->x || a->y != b->y ||
            a->width != b->width || a->height != b->height ||
            memcmp(&a->mode, &b->mode, sizeof(a->mode))) return 0;
        if (a->fb != b->fb && !(allow_flip && a->crtc == s->crtc &&
            (a->fb == s->active || a->fb == s->pending))) return 0;
    }
    return 1;
}

static int find_console(struct display_scanout *s, uint32_t selected, struct console_layout *layout) {
    if (!drmIsMaster(s->fd) || drmSetClientCap(s->fd, DRM_CLIENT_CAP_ATOMIC, 1) ||
        read_layout(s->fd, layout, 0) || (!selected && layout->count != 1)) return -1;
    for (unsigned i = 0; i < layout->count; ++i) {
        struct console_head *head = &layout->heads[i];
        if (selected && selected != head->connector) continue;
        if (head->x || head->y || !head->width || !head->height ||
            head->width > 4096 || head->height > 2160) return -1;
        s->crtc = head->crtc;
        s->original = head->fb;
        s->width = head->width;
        s->height = head->height;
        s->connector = head->connector;
        s->mode = &head->mode;
        return !check_return(s) && layout_matches(s, layout, 0) ? 0 : -1;
    }
    return -1;
}

// A sibling may have changed while the renderer was alive. Restore our
// own output if still attached, then withhold the receipt on any change.
static int target_attached(const struct display_scanout *s) {
    struct console_layout live;
    if (read_layout(s->fd, &live, s->crtc)) return 0;
    for (unsigned i = 0; i < live.count; ++i) {
        const struct console_head *a = &live.heads[i];
        if (a->crtc == s->crtc && a->connector == s->connector && !a->x && !a->y &&
            !memcmp(&a->mode, s->mode, sizeof(a->mode)) &&
            (a->fb == s->original || a->fb == s->active || a->fb == s->pending)) return 1;
    }
    return 0;
}

static int console_restored(const struct display_scanout *s, const struct console_layout *saved) {
    struct display_scanout live = {.fd = s->fd};
    struct console_layout current;
    return !find_console(&live, s->connector, &current) &&
           live.crtc == s->crtc && live.original == s->original &&
           !memcmp(live.mode, s->mode, sizeof(*live.mode)) && layout_matches(&live, saved, 0);
}
