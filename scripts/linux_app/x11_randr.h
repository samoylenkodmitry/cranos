/* Dynamic XRandR 1.2 display resizing for the CranOS X11 bridge.
 *
 * Loaded via dlopen("libXrandr.so.2") so `x11` never has a DT_NEEDED edge on libXrandr.
 * Installed images without libXrandr.so.2 still pass `LD_BIND_NOW=1 x11 --self-test` and
 * keep their fixed display size unchanged. */
#pragma once

#include <X11/Xlib.h>
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Matches cranos_runtime::surface::{MAX_SURFACE_W, MAX_SURFACE_H}. */
#define X11_MAX_SURFACE_W 3840U
#define X11_MAX_SURFACE_H 2160U
#define X11_MIN_SURFACE_W 64U
#define X11_MIN_SURFACE_H 64U

#define X11_RR_SCREEN_CHANGE_NOTIFY      0
#define X11_RR_SCREEN_CHANGE_NOTIFY_MASK 1L
#define X11_RR_ROTATE_0                  1U
#define X11_RR_SET_CONFIG_SUCCESS        0

typedef XID x11_rr_output;
typedef XID x11_rr_crtc;
typedef XID x11_rr_mode;
typedef unsigned short x11_rr_rotation;
typedef unsigned long x11_rr_mode_flags;

struct x11_rr_mode_info {
    x11_rr_mode id;
    unsigned int width;
    unsigned int height;
    unsigned long dot_clock;
    unsigned int h_sync_start;
    unsigned int h_sync_end;
    unsigned int h_total;
    unsigned int h_skew;
    unsigned int v_sync_start;
    unsigned int v_sync_end;
    unsigned int v_total;
    char *name;
    unsigned int name_length;
    x11_rr_mode_flags mode_flags;
};

struct x11_rr_screen_resources {
    Time timestamp;
    Time config_timestamp;
    int ncrtc;
    x11_rr_crtc *crtcs;
    int noutput;
    x11_rr_output *outputs;
    int nmode;
    struct x11_rr_mode_info *modes;
};

struct x11_rr_crtc_info {
    Time timestamp;
    int x;
    int y;
    unsigned int width;
    unsigned int height;
    x11_rr_mode mode;
    x11_rr_rotation rotation;
    int noutput;
    x11_rr_output *outputs;
    x11_rr_rotation rotations;
    int npossible;
    x11_rr_output *possible;
};

#if defined(__x86_64__)
_Static_assert(sizeof(struct x11_rr_mode_info) == 80, "XRRModeInfo ABI size");
_Static_assert(offsetof(struct x11_rr_mode_info, name) == 56, "XRRModeInfo.name ABI offset");
_Static_assert(offsetof(struct x11_rr_mode_info, mode_flags) == 72, "XRRModeInfo.modeFlags ABI offset");
_Static_assert(sizeof(struct x11_rr_screen_resources) == 64, "XRRScreenResources ABI size");
_Static_assert(offsetof(struct x11_rr_screen_resources, modes) == 56, "XRRScreenResources.modes ABI offset");
_Static_assert(sizeof(struct x11_rr_crtc_info) == 64, "XRRCrtcInfo ABI size");
_Static_assert(offsetof(struct x11_rr_crtc_info, mode) == 24, "XRRCrtcInfo.mode ABI offset");
_Static_assert(offsetof(struct x11_rr_crtc_info, outputs) == 40, "XRRCrtcInfo.outputs ABI offset");
#endif

struct x11_randr {
    void *handle;
    int ready;
    int event_base;
    int error_base;
    unsigned min_w;
    unsigned min_h;
    unsigned max_w;
    unsigned max_h;
    x11_rr_mode owned_mode;

    Bool (*query_extension)(Display *, int *, int *);
    Status (*get_screen_size_range)(Display *, Window, int *, int *, int *, int *);
    struct x11_rr_screen_resources *(*get_screen_resources)(Display *, Window);
    void (*free_screen_resources)(struct x11_rr_screen_resources *);
    struct x11_rr_crtc_info *(*get_crtc_info)(Display *, struct x11_rr_screen_resources *, x11_rr_crtc);
    void (*free_crtc_info)(struct x11_rr_crtc_info *);
    x11_rr_mode (*create_mode)(Display *, Window, struct x11_rr_mode_info *);
    void (*destroy_mode)(Display *, x11_rr_mode);
    void (*add_output_mode)(Display *, x11_rr_output, x11_rr_mode);
    void (*delete_output_mode)(Display *, x11_rr_output, x11_rr_mode);
    void (*set_screen_size)(Display *, Window, int, int, int, int);
    Status (*set_crtc_config)(Display *, struct x11_rr_screen_resources *, x11_rr_crtc, Time,
                              int, int, x11_rr_mode, x11_rr_rotation, x11_rr_output *, int);
    void (*select_input)(Display *, Window, int);
    int (*update_configuration)(XEvent *);
};

static inline int x11_rr_load_sym(void *handle, void *dst, size_t size, const char *name) {
    void *sym = dlsym(handle, name);
    if (!sym)
        return 0;
    memcpy(dst, &sym, size);
    return 1;
}

static inline void x11_randr_fini(struct x11_randr *rr) {
    if (rr->handle)
        dlclose(rr->handle);
    memset(rr, 0, sizeof(*rr));
}

static inline int x11_randr_init(struct x11_randr *rr, Display *d, Window root) {
    memset(rr, 0, sizeof(*rr));
    const char *override = getenv("CRANOS_XRANDR_LIB");
    if (override && !override[0])
        return 0;
    const char *path = override ? override : "libXrandr.so.2";
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h)
        return 0;
    rr->handle = h;
    int ok = x11_rr_load_sym(h, &rr->query_extension, sizeof(rr->query_extension), "XRRQueryExtension") &&
             x11_rr_load_sym(h, &rr->get_screen_size_range, sizeof(rr->get_screen_size_range), "XRRGetScreenSizeRange") &&
             x11_rr_load_sym(h, &rr->get_screen_resources, sizeof(rr->get_screen_resources), "XRRGetScreenResourcesCurrent") &&
             x11_rr_load_sym(h, &rr->free_screen_resources, sizeof(rr->free_screen_resources), "XRRFreeScreenResources") &&
             x11_rr_load_sym(h, &rr->get_crtc_info, sizeof(rr->get_crtc_info), "XRRGetCrtcInfo") &&
             x11_rr_load_sym(h, &rr->free_crtc_info, sizeof(rr->free_crtc_info), "XRRFreeCrtcInfo") &&
             x11_rr_load_sym(h, &rr->create_mode, sizeof(rr->create_mode), "XRRCreateMode") &&
             x11_rr_load_sym(h, &rr->destroy_mode, sizeof(rr->destroy_mode), "XRRDestroyMode") &&
             x11_rr_load_sym(h, &rr->add_output_mode, sizeof(rr->add_output_mode), "XRRAddOutputMode") &&
             x11_rr_load_sym(h, &rr->delete_output_mode, sizeof(rr->delete_output_mode), "XRRDeleteOutputMode") &&
             x11_rr_load_sym(h, &rr->set_screen_size, sizeof(rr->set_screen_size), "XRRSetScreenSize") &&
             x11_rr_load_sym(h, &rr->set_crtc_config, sizeof(rr->set_crtc_config), "XRRSetCrtcConfig") &&
             x11_rr_load_sym(h, &rr->select_input, sizeof(rr->select_input), "XRRSelectInput") &&
             x11_rr_load_sym(h, &rr->update_configuration, sizeof(rr->update_configuration), "XRRUpdateConfiguration");
    int min_w = 0, min_h = 0, max_w = 0, max_h = 0;
    if (!ok || !rr->query_extension(d, &rr->event_base, &rr->error_base) ||
        !rr->get_screen_size_range(d, root, &min_w, &min_h, &max_w, &max_h) ||
        max_w < (int)X11_MIN_SURFACE_W || max_h < (int)X11_MIN_SURFACE_H) {
        x11_randr_fini(rr);
        return 0;
    }
    rr->min_w = min_w > (int)X11_MIN_SURFACE_W ? (unsigned)min_w : X11_MIN_SURFACE_W;
    rr->min_h = min_h > (int)X11_MIN_SURFACE_H ? (unsigned)min_h : X11_MIN_SURFACE_H;
    rr->max_w = max_w < (int)X11_MAX_SURFACE_W ? (unsigned)max_w : X11_MAX_SURFACE_W;
    rr->max_h = max_h < (int)X11_MAX_SURFACE_H ? (unsigned)max_h : X11_MAX_SURFACE_H;
    if (rr->min_w > rr->max_w || rr->min_h > rr->max_h) {
        x11_randr_fini(rr);
        return 0;
    }
    rr->select_input(d, root, (int)X11_RR_SCREEN_CHANGE_NOTIFY_MASK);
    rr->ready = 1;
    return 1;
}

static inline int x11_randr_parse_mode(const char *spec, unsigned *out_w, unsigned *out_h) {
    if (!spec || !spec[0])
        return 0;
    unsigned w = 0, h = 0;
    char extra = 0;
    if (sscanf(spec, "%4ux%4u%c", &w, &h, &extra) != 2)
        return 0;
    if (w < X11_MIN_SURFACE_W || h < X11_MIN_SURFACE_H || w > X11_MAX_SURFACE_W || h > X11_MAX_SURFACE_H)
        return 0;
    *out_w = w;
    *out_h = h;
    return 1;
}

static inline int x11_rr_mm_96dpi(unsigned px) {
    unsigned mm = (px * 254U + 480U) / 960U;
    return mm > 0 ? (int)mm : 1;
}

static inline void x11_randr_on_event(struct x11_randr *rr, XEvent *ev) {
    if (rr->ready && ev->type == rr->event_base + X11_RR_SCREEN_CHANGE_NOTIFY)
        (void)rr->update_configuration(ev);
}

/* Resizes the X11 root screen via RandR 1.2. Returns 1 if the screen dimensions changed,
 * updating *cur_w and *cur_h. Deletes the previously created temporary mode so continuous
 * window drags never accumulate stale modes in the X server. */
static inline int x11_randr_resize(struct x11_randr *rr, Display *d, Window root,
                                   unsigned req_w, unsigned req_h,
                                   unsigned *cur_w, unsigned *cur_h) {
    if (!rr->ready || !req_w || !req_h)
        return 0;
    if (req_w < rr->min_w)
        req_w = rr->min_w;
    if (req_w > rr->max_w)
        req_w = rr->max_w;
    if (req_h < rr->min_h)
        req_h = rr->min_h;
    if (req_h > rr->max_h)
        req_h = rr->max_h;
    if (req_w == *cur_w && req_h == *cur_h)
        return 0;

    struct x11_rr_screen_resources *res = rr->get_screen_resources(d, root);
    if (!res || res->ncrtc < 1 || res->noutput < 1) {
        if (res)
            rr->free_screen_resources(res);
        return 0;
    }
    x11_rr_crtc crtc = res->crtcs[0];
    x11_rr_output output = res->outputs[0];
    struct x11_rr_crtc_info *ci = rr->get_crtc_info(d, res, crtc);

    x11_rr_mode mode = None;
    int created = 0;
    for (int i = 0; i < res->nmode; ++i) {
        if (res->modes[i].width == req_w && res->modes[i].height == req_h) {
            mode = res->modes[i].id;
            break;
        }
    }
    if (mode == None) {
        char name[32];
        int nlen = snprintf(name, sizeof(name), "%ux%u", req_w, req_h);
        if (nlen <= 0 || (size_t)nlen >= sizeof(name)) {
            if (ci)
                rr->free_crtc_info(ci);
            rr->free_screen_resources(res);
            return 0;
        }
        struct x11_rr_mode_info mi;
        memset(&mi, 0, sizeof(mi));
        mi.width = req_w;
        mi.height = req_h;
        mi.h_sync_start = req_w + 48U;
        mi.h_sync_end = req_w + 80U;
        mi.h_total = req_w + 160U;
        mi.v_sync_start = req_h + 3U;
        mi.v_sync_end = req_h + 9U;
        mi.v_total = req_h + 45U;
        mi.dot_clock = (unsigned long)mi.h_total * (unsigned long)mi.v_total * 60UL;
        mi.name = name;
        mi.name_length = (unsigned int)nlen;
        mode = rr->create_mode(d, root, &mi);
        if (mode == None) {
            if (ci)
                rr->free_crtc_info(ci);
            rr->free_screen_resources(res);
            return 0;
        }
        rr->add_output_mode(d, output, mode);
        created = 1;
    }

    (void)rr->set_crtc_config(d, res, crtc, CurrentTime, 0, 0, None, X11_RR_ROTATE_0, NULL, 0);
    rr->set_screen_size(d, root, (int)req_w, (int)req_h, x11_rr_mm_96dpi(req_w), x11_rr_mm_96dpi(req_h));
    Status st = rr->set_crtc_config(d, res, crtc, CurrentTime, 0, 0, mode, X11_RR_ROTATE_0, &output, 1);
    XSync(d, False);

    XWindowAttributes rat;
    int ok = (st == X11_RR_SET_CONFIG_SUCCESS) &&
             XGetWindowAttributes(d, root, &rat) &&
             (unsigned)rat.width == req_w && (unsigned)rat.height == req_h;
    if (!ok) {
        if (ci && ci->mode != None && *cur_w > 0 && *cur_h > 0) {
            (void)rr->set_crtc_config(d, res, crtc, CurrentTime, 0, 0, None, X11_RR_ROTATE_0, NULL, 0);
            rr->set_screen_size(d, root, (int)*cur_w, (int)*cur_h,
                                x11_rr_mm_96dpi(*cur_w), x11_rr_mm_96dpi(*cur_h));
            (void)rr->set_crtc_config(d, res, crtc, CurrentTime, 0, 0, ci->mode,
                                      ci->rotation ? ci->rotation : X11_RR_ROTATE_0, &output, 1);
            XSync(d, False);
        }
        if (created) {
            rr->delete_output_mode(d, output, mode);
            rr->destroy_mode(d, mode);
        }
        if (ci)
            rr->free_crtc_info(ci);
        rr->free_screen_resources(res);
        return 0;
    }

    if (rr->owned_mode != None && rr->owned_mode != mode) {
        rr->delete_output_mode(d, output, rr->owned_mode);
        rr->destroy_mode(d, rr->owned_mode);
        rr->owned_mode = None;
    }
    if (created)
        rr->owned_mode = mode;

    if (ci)
        rr->free_crtc_info(ci);
    rr->free_screen_resources(res);
    *cur_w = req_w;
    *cur_h = req_h;
    return 1;
}
