#pragma once
// Persistent DRM/KMS mode controller for CranOS GPU service.
// Holds /dev/dri/card* open once acquired so nvidia-drm (fbdev=0) never runs
// nv_drm_lastclose() and never blanks the boot eDP panel.
#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <xf86drm.h>
#include <xf86drmMode.h>
#include "display_inventory.h"
#include "protocol.h"

static struct display_mode modeset_describe_mode(const drmModeModeInfo *m) {
    uint64_t hz = (uint64_t)m->vrefresh * 1000u;
    if (m->clock && m->htotal && m->vtotal) {
        uint64_t pixels = (uint64_t)m->htotal * (uint64_t)m->vtotal;
        uint64_t clock = (uint64_t)m->clock * 1000000ULL;
        if (m->flags & DRM_MODE_FLAG_INTERLACE) clock *= 2;
        if (m->flags & DRM_MODE_FLAG_DBLSCAN) pixels *= 2;
        if (m->vscan > 1) pixels *= m->vscan;
        hz = (clock + pixels / 2) / pixels;
    }
    return (struct display_mode){
        m->hdisplay,
        m->vdisplay,
        hz <= UINT32_MAX ? (uint32_t)hz : 0u,
        ((m->type & DRM_MODE_TYPE_PREFERRED) ? 1u : 0u) |
            ((m->flags & DRM_MODE_FLAG_INTERLACE) ? 2u : 0u),
    };
}

static int modeset_routing(int fd, drmModeConnector *out, uint32_t *crtc) {
    *crtc = 0;
    if (!out->encoder_id) return 0;
    drmModeEncoder *e = drmModeGetEncoder(fd, out->encoder_id);
    if (!e) return -1;
    *crtc = e->crtc_id;
    drmModeFreeEncoder(e);
    return 0;
}

static int modeset_inventory(int fd, struct display_inventory *report) {
    drmModeRes *r = drmModeGetResources(fd);
    if (!r) return -1;
    int ok = r->count_connectors >= 0;
    memset(report, 0, sizeof(*report));
    memcpy(report->tag, DISPLAY_QUERY, 4);
    report->outputs = (uint32_t)r->count_connectors;
    for (unsigned i = 0; ok && i < report->outputs && i < DISPLAY_OUTPUTS; ++i) {
        struct display_output *d = &report->items[i];
        d->connector = r->connectors[i];
        drmModeConnector *out = drmModeGetConnectorCurrent(fd, d->connector);
        if (!out) { ok = 0; break; }
        d->type = out->connector_type;
        d->index = out->connector_type_id;
        d->connection = out->connection;
        d->modes = (uint32_t)(out->count_modes > 0 ? out->count_modes : 0);
        ok = out->count_modes >= 0 && !modeset_routing(fd, out, &d->crtc);
        for (unsigned j = 0; ok && j < d->modes && j < DISPLAY_MODES; ++j)
            d->advertised[j] = modeset_describe_mode(&out->modes[j]);
        drmModeFreeConnector(out);
        if (ok && d->crtc) {
            drmModeCrtc *c = drmModeGetCrtc(fd, d->crtc);
            if (!c) { ok = 0; break; }
            if (c->mode_valid) d->current = modeset_describe_mode(&c->mode);
            drmModeFreeCrtc(c);
        }
    }
    drmModeFreeResources(r);
    return ok ? 0 : -1;
}

struct display_dumb_fb {
    uint32_t connector_id;
    uint32_t crtc_id;
    uint32_t handle;
    uint32_t fb_id;
    uint32_t pitch;
    uint32_t width;
    uint32_t height;
    uint64_t size;
    void *map;
};

struct persistent_display_state {
    int drm_fd;
    struct display_dumb_fb outputs[DISPLAY_OUTPUTS];
    unsigned output_count;
};

static void display_dumb_destroy(int fd, struct display_dumb_fb *fb) {
    if (!fb || fd < 0)
        return;
    if (fb->map && fb->map != MAP_FAILED && fb->size > 0)
        munmap(fb->map, (size_t)fb->size);
    if (fb->fb_id)
        drmModeRmFB(fd, fb->fb_id);
    if (fb->handle) {
        struct drm_mode_destroy_dumb d = {.handle = fb->handle};
        (void)drmIoctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &d);
    }
    memset(fb, 0, sizeof(*fb));
}

static int display_dumb_create(int fd, uint32_t w, uint32_t h, struct display_dumb_fb *out) {
    memset(out, 0, sizeof(*out));
    struct drm_mode_create_dumb creq = {.width = w, .height = h, .bpp = 32};
    if (drmIoctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &creq) != 0)
        return -1;
    out->handle = creq.handle;
    out->pitch = creq.pitch;
    out->size = creq.size;
    out->width = w;
    out->height = h;
    if (drmModeAddFB(fd, w, h, 24, 32, creq.pitch, creq.handle, &out->fb_id) != 0) {
        display_dumb_destroy(fd, out);
        return -1;
    }
    struct drm_mode_map_dumb mreq = {.handle = creq.handle};
    if (drmIoctl(fd, DRM_IOCTL_MODE_MAP_DUMB, &mreq) != 0) {
        display_dumb_destroy(fd, out);
        return -1;
    }
    void *map = mmap(NULL, (size_t)creq.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd,
                     (off_t)mreq.offset);
    if (map == MAP_FAILED) {
        display_dumb_destroy(fd, out);
        return -1;
    }
    out->map = map;
    // Fill with CranOS dark desktop slate (#0b1220) so the monitor locks onto a clean frame.
    uint32_t *px = (uint32_t *)map;
    size_t count = (size_t)creq.size / 4u;
    for (size_t i = 0; i < count; ++i)
        px[i] = 0x000b1220u;
    return 0;
}

static uint32_t display_mode_millihz(const drmModeModeInfo *m) {
    return modeset_describe_mode(m).millihz;
}

static int display_pick_mode(const drmModeConnector *conn, uint32_t w, uint32_t h,
                             uint32_t millihz, drmModeModeInfo *out_mode) {
    if (!conn || conn->count_modes <= 0)
        return -1;
    int best = -1;
    uint64_t best_diff = UINT64_MAX;
    for (int i = 0; i < conn->count_modes; ++i) {
        const drmModeModeInfo *m = &conn->modes[i];
        if (w > 0 && h > 0) {
            if (m->hdisplay != w || m->vdisplay != h)
                continue;
            uint32_t mhz = display_mode_millihz(m);
            uint64_t diff = millihz == 0
                ? (uint64_t)(UINT32_MAX - mhz)
                : (mhz > millihz ? (uint64_t)(mhz - millihz) : (uint64_t)(millihz - mhz));
            if (diff < best_diff) {
                best_diff = diff;
                best = i;
            }
        } else if (m->type & DRM_MODE_TYPE_PREFERRED) {
            best = i;
            break;
        }
    }
    if (best < 0 && w == 0 && h == 0)
        best = 0;
    if (best < 0)
        return -1;
    *out_mode = conn->modes[best];
    return 0;
}

static uint32_t display_pick_crtc(int fd, const drmModeRes *res, const drmModeConnector *conn,
                                  const struct persistent_display_state *st) {
    if (conn->encoder_id) {
        drmModeEncoder *enc = drmModeGetEncoder(fd, conn->encoder_id);
        if (enc) {
            uint32_t current = enc->crtc_id;
            drmModeFreeEncoder(enc);
            if (current) {
                bool used_by_other = false;
                for (unsigned k = 0; k < st->output_count; ++k) {
                    if (st->outputs[k].crtc_id == current &&
                        st->outputs[k].connector_id != conn->connector_id) {
                        used_by_other = true;
                        break;
                    }
                }
                if (!used_by_other)
                    return current;
            }
        }
    }
    // Collect CRTCs currently bound to OTHER connectors.
    uint32_t busy_crtcs[DISPLAY_OUTPUTS * 2];
    unsigned busy_count = 0;
    for (int i = 0; i < res->count_connectors && busy_count < DISPLAY_OUTPUTS * 2; ++i) {
        if (res->connectors[i] == conn->connector_id)
            continue;
        drmModeConnector *other = drmModeGetConnectorCurrent(fd, res->connectors[i]);
        if (!other)
            continue;
        if (other->encoder_id) {
            drmModeEncoder *e = drmModeGetEncoder(fd, other->encoder_id);
            if (e) {
                if (e->crtc_id)
                    busy_crtcs[busy_count++] = e->crtc_id;
                drmModeFreeEncoder(e);
            }
        }
        drmModeFreeConnector(other);
    }
    for (int e = 0; e < conn->count_encoders; ++e) {
        drmModeEncoder *enc = drmModeGetEncoder(fd, conn->encoders[e]);
        if (!enc)
            continue;
        uint32_t mask = enc->possible_crtcs;
        drmModeFreeEncoder(enc);
        for (int c = 0; c < res->count_crtcs && c < 32; ++c) {
            if (!(mask & (1u << c)))
                continue;
            uint32_t cid = res->crtcs[c];
            bool busy = false;
            for (unsigned b = 0; b < busy_count; ++b) {
                if (busy_crtcs[b] == cid) {
                    busy = true;
                    break;
                }
            }
            if (!busy)
                return cid;
        }
    }
    return 0;
}

static struct display_dumb_fb *display_find_or_alloc_slot(struct persistent_display_state *st,
                                                          uint32_t conn_id) {
    for (unsigned i = 0; i < st->output_count; ++i) {
        if (st->outputs[i].connector_id == conn_id)
            return &st->outputs[i];
    }
    if (st->output_count < DISPLAY_OUTPUTS)
        return &st->outputs[st->output_count++];
    return NULL;
}

static uint32_t display_apply_mode(struct persistent_display_state *st,
                                   const char *card_path,
                                   const struct cranos_gpu_display_set_mode_req *req,
                                   struct display_inventory *out_inv,
                                   bool *have_inv) {
    if (!st || !card_path || !req || !out_inv)
        return CRANOS_GPU_ERR_INVALID;
    if (req->connector_type == 0 || req->connector_index == 0)
        return CRANOS_GPU_ERR_INVALID;
    if (st->drm_fd < 0) {
        st->drm_fd = open(card_path, O_RDWR | O_CLOEXEC);
        if (st->drm_fd < 0) {
            fprintf(stderr, "cranos_gpu_service: open(%s) for modeset failed: %s\n",
                    card_path, strerror(errno));
            return CRANOS_GPU_ERR_UNSUPPORTED;
        }
    }
    drmModeRes *res = drmModeGetResources(st->drm_fd);
    if (!res)
        return CRANOS_GPU_ERR_RENDERER;

    drmModeConnector *target = NULL;
    for (int i = 0; i < res->count_connectors; ++i) {
        drmModeConnector *c = drmModeGetConnector(st->drm_fd, res->connectors[i]);
        if (!c)
            continue;
        if (c->connector_type == req->connector_type &&
            c->connector_type_id == req->connector_index) {
            target = c;
            break;
        }
        drmModeFreeConnector(c);
    }
    if (!target) {
        drmModeFreeResources(res);
        return CRANOS_GPU_ERR_INVALID;
    }

    uint32_t status = CRANOS_GPU_OK;
    bool enable = (req->flags & 1u) != 0;
    if (!enable) {
        uint32_t crtc = 0;
        if (modeset_routing(st->drm_fd, target, &crtc) == 0 && crtc != 0) {
            if (drmModeSetCrtc(st->drm_fd, crtc, 0, 0, 0, NULL, 0, NULL) != 0)
                status = CRANOS_GPU_ERR_RENDERER;
        }
        for (unsigned i = 0; i < st->output_count; ++i) {
            if (st->outputs[i].connector_id == target->connector_id) {
                display_dumb_destroy(st->drm_fd, &st->outputs[i]);
                break;
            }
        }
    } else {
        if (target->connection != DRM_MODE_CONNECTED) {
            status = CRANOS_GPU_ERR_INVALID;
        } else {
            drmModeModeInfo mode;
            if (display_pick_mode(target, req->width, req->height, req->millihz, &mode) != 0) {
                status = CRANOS_GPU_ERR_INVALID;
            } else {
                uint32_t crtc = display_pick_crtc(st->drm_fd, res, target, st);
                struct display_dumb_fb *slot = display_find_or_alloc_slot(st, target->connector_id);
                if (!crtc || !slot) {
                    status = CRANOS_GPU_ERR_CAPACITY;
                } else {
                    struct display_dumb_fb next_fb;
                    if (display_dumb_create(st->drm_fd, mode.hdisplay, mode.vdisplay, &next_fb) != 0) {
                        status = CRANOS_GPU_ERR_RENDERER;
                    } else {
                        next_fb.connector_id = target->connector_id;
                        next_fb.crtc_id = crtc;
                        if (drmModeSetCrtc(st->drm_fd, crtc, next_fb.fb_id, 0, 0,
                                           &target->connector_id, 1, &mode) != 0) {
                            fprintf(stderr,
                                    "cranos_gpu_service: drmModeSetCrtc(conn=%u crtc=%u %ux%u) failed: %s\n",
                                    target->connector_id, crtc, mode.hdisplay, mode.vdisplay,
                                    strerror(errno));
                            display_dumb_destroy(st->drm_fd, &next_fb);
                            status = CRANOS_GPU_ERR_RENDERER;
                        } else {
                            display_dumb_destroy(st->drm_fd, slot);
                            *slot = next_fb;
                            fprintf(stderr,
                                    "cranos_gpu_service: modeset conn=%u crtc=%u -> %ux%u @ %u mHz\n",
                                    target->connector_id, crtc, mode.hdisplay, mode.vdisplay,
                                    display_mode_millihz(&mode));
                        }
                    }
                }
            }
        }
    }
    drmModeFreeConnector(target);
    drmModeFreeResources(res);
    if (status == CRANOS_GPU_OK && modeset_inventory(st->drm_fd, out_inv) == 0) {
        if (have_inv)
            *have_inv = true;
    }
    return status;
}
