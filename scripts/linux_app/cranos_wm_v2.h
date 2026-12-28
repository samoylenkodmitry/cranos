/* Shared CranOS Multi-Window Display ABI v2 header (guest C <-> host Rust).
 * Layout offsets and total sizes are verified by both C _Static_assert and
 * Rust core::mem::offset_of! integration tests.
 */
#ifndef CRANOS_WM_V2_H
#define CRANOS_WM_V2_H

#include <stdint.h>

#define CRANOS_HC_SURFACE_META       0xC4A00021ULL
#define CRANOS_HC_WINDOW_META_V2     0xC4A00022ULL
#define CRANOS_HC_WINDOW_POLL_V2     0xC4A00023ULL
#define CRANOS_HC_WINDOW_PRESENT_V2  0xC4A00024ULL

#define CRANOS_WM_V2_PROBE_RBX       (1ULL << 63)
#define CRANOS_WM_V2_PROBE_RCX       1ULL
#define CRANOS_WM_V2_MAGIC           0x43574D02ULL /* "CWM\x02" */
#define CRANOS_WM_V2_VERSION         2U

/* CranosWindowMetaV2.op */
#define CRANOS_META_OP_MAP           1U
#define CRANOS_META_OP_UPDATE        2U
#define CRANOS_META_OP_UNMAP         3U
#define CRANOS_META_OP_START_MOVE    4U
#define CRANOS_META_OP_START_RESIZE  5U
#define CRANOS_META_OP_ACK_CONFIGURE 6U
/* The buttons of a title bar that the program draws. An older desktop rejects both. */
#define CRANOS_META_OP_MINIMIZE       7U
#define CRANOS_META_OP_SET_MAXIMIZED  8U /* configure_serial: 1 fills the desktop, 0 returns */
#define CRANOS_META_OP_SET_FULLSCREEN 9U /* configure_serial: 1 covers screen, 0 returns */

/* CranosWindowMetaV2.kind */
#define CRANOS_WIN_KIND_NORMAL       0U
#define CRANOS_WIN_KIND_DIALOG       1U
#define CRANOS_WIN_KIND_POPUP        2U
#define CRANOS_WIN_KIND_TOOLTIP      3U

/* CranosWindowMetaV2.modal_scope */
#define CRANOS_MODAL_NONE            0U
#define CRANOS_MODAL_PARENT_WINDOW   1U
#define CRANOS_MODAL_RUN             2U

/* CranosWindowMetaV2.flags */
/* Bit 0 belongs to Windows: the picture has the title bar of Windows. */
#define CRANOS_META_FLAG_RESIZABLE   (1U << 1)
#define CRANOS_META_FLAG_GRAB_INPUT  (1U << 2)
#define CRANOS_META_FLAG_ANCHOR_RECT (1U << 3)

/* CranosPresentV2.pixel_format */
#define CRANOS_FMT_XRGB8888          0U
#define CRANOS_FMT_ARGB8888_PREMUL   1U
#define CRANOS_FMT_VENUS_RES_ID      2U

/* CranosPresentV2.opaque_flags */
#define CRANOS_PRESENT_OPAQUE        (1U << 0)
#define CRANOS_PRESENT_SHADOW_OUTER  (1U << 1)

/* Additional POLL_V2 event kinds (1..8 match v1 surface.rs) */
#define CRANOS_EV_CLOSE_REQUEST      9U
/* Optional `a` payload flag on CRANOS_EV_CLOSE_REQUEST:
 * 0 = explicit close of this window; 1 = session/program-wide quit/reboot (preserve child dialogs). */
#define CRANOS_CLOSE_SESSION         1U
#define CRANOS_EV_POINTER_LEAVE      10U
/* Place of the picture of a window in the work area of the desktop. a and b hold the left and the
 * upper distance plus CRANOS_PLACE_ZERO, because a window can lie partly outside. r10 holds the
 * width of the work area and its height << 16. The guest keeps menus inside of the work area. */
#define CRANOS_EV_PLACE              12U
#define CRANOS_PLACE_ZERO            (1U << 20)
/* 11 and 13 are CRANOS_EV_KEYBOARD and CRANOS_EV_SHOW. */
#define CRANOS_EV_PING               14U /* Ask all programs if they still answer. */

/* POLL_V2 r10 state flags */
#define CRANOS_STATE_ACTIVATED       (1ULL << 0)
#define CRANOS_STATE_MAXIMIZED       (1ULL << 1)
#define CRANOS_STATE_RESIZING        (1ULL << 2)
#define CRANOS_STATE_FULLSCREEN      (1ULL << 3)

/* A RESIZE event has a request number above its state flags. Each picture of the window names the
 * newest request that the program had acknowledged with this picture. An answer to a request also
 * answers all requests before it. 0 means no number: an older desktop sends none, and it rejects
 * a picture with a number. The guest returns its first number at once in the upper half of the
 * serial of an ACK_CONFIGURE. The desktop then does not take it for an older image. */
#define CRANOS_REQUEST_SHIFT         32

typedef struct {
    uint32_t version;          /*   0 */
    uint32_t op;               /*   4 */
    uint32_t local_win_id;     /*   8 */
    uint32_t parent_local_id;  /*  12 */
    uint32_t launch_id;        /*  16 */
    uint32_t kind;             /*  20 */
    uint32_t modal_scope;      /*  24 */
    uint32_t flags;            /*  28 */
    uint32_t min_w;            /*  32 */
    uint32_t min_h;            /*  36 */
    uint32_t max_w;            /*  40 */
    uint32_t max_h;            /*  44 */
    int32_t  anchor_x;         /*  48 */
    int32_t  anchor_y;         /*  52 */
    uint32_t anchor_w;         /*  56 */
    uint32_t anchor_h;         /*  60 */
    uint64_t host_token;       /*  64 */
    uint64_t configure_serial; /*  72 */
    char     title[64];        /*  80 */
    char     app_id[48];       /* 144 */
    uint8_t  reserved[8];      /* 192 */
} CranosWindowMetaV2;

typedef struct {
    uint32_t version;          /*  0 */
    uint32_t local_win_id;     /*  4 */
    uint64_t host_token;       /*  8 */
    uint64_t commit_seq;       /* 16 */
    uint64_t pixels_gva;       /* 24 */
    uint32_t pixel_format;     /* 32 */
    uint32_t stride_bytes;     /* 36 */
    uint32_t raster_w;         /* 40 */
    uint32_t raster_h;         /* 44 */
    uint32_t logical_buffer_w; /* 48 */
    uint32_t logical_buffer_h; /* 52 */
    int32_t  geom_x;           /* 56 */
    int32_t  geom_y;           /* 60 */
    uint32_t geom_w;           /* 64 */
    uint32_t geom_h;           /* 68 */
    uint32_t opaque_flags;     /* 72 */
    uint32_t request;          /* 76 */
} CranosPresentV2;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(CranosWindowMetaV2) == 200, "CranosWindowMetaV2 must be 200 bytes");
_Static_assert(sizeof(CranosPresentV2) == 80, "CranosPresentV2 must be 80 bytes");
#endif

#endif /* CRANOS_WM_V2_H */
