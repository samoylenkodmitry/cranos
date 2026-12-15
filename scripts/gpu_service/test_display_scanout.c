// Exercise the DRM event boundary without a graphics device or a DRM master.
#include <assert.h>
#include <poll.h>
#define poll test_poll
static int test_poll(struct pollfd *fds, nfds_t n, int ms);
#include "display_scanout.h"
#undef poll

static drmModeCrtc live = {.mode_valid = 1, .buffer_id = 5, .width = 1280, .height = 800};
static struct display_scanout *queued;
static uint32_t next_fb, removed;
static enum { OK, REJECT, TIMEOUT, NO_EVENT, WRONG_CRTC_FB, REMOVE_FAILED } fault;

drmModeCrtcPtr drmModeGetCrtc(int fd, uint32_t crtc) {
    assert(fd == 9 && crtc == 7);
    return &live;
}

void drmModeFreeCrtc(drmModeCrtcPtr c) {
    assert(c == &live);
}

int drmModePageFlip(int fd, uint32_t crtc, uint32_t fb, uint32_t flags, void *cookie) {
    assert(fd == 9 && crtc == 7 && flags == DRM_MODE_PAGE_FLIP_EVENT && !queued);
    if (fault == REJECT) return -1;
    queued = cookie;
    next_fb = fb;
    return 0;
}

int drmModeSetCrtc(int fd, uint32_t crtc, uint32_t fb, uint32_t x, uint32_t y,
                   uint32_t *connectors, int count, drmModeModeInfoPtr mode) {
    assert(fd == 9 && crtc == 7 && !x && !y && !queued);
    if (fb) assert(connectors && *connectors == 8 && count == 1 && mode);
    else assert(!connectors && !count && !mode);
    live.mode_valid = !!fb;
    live.buffer_id = fb;
    return 0;
}

static int test_poll(struct pollfd *fds, nfds_t n, int ms) {
    assert(n == 1 && fds->fd == 9 && fds->events == POLLIN && ms > 0 && ms <= 1000);
    assert(queued && queued->pending == next_fb && !removed);
    if (fault == TIMEOUT) return 0;
    fds->revents = POLLIN;
    return 1;
}

int drmHandleEvent(int fd, drmEventContextPtr event) {
    assert(queued && !removed && event->version == 2);
    if (fault != WRONG_CRTC_FB) live.buffer_id = next_fb;
    if (fault != NO_EVENT) event->page_flip_handler(fd, 1, 0, 0, queued);
    queued = NULL;
    return 0;
}

int drmModeRmFB(int fd, uint32_t fb) {
    assert(fd == 9 && !queued && !removed && fb != 5 && fb != live.buffer_id);
    if (fault == REMOVE_FAILED) return -1;
    removed = fb;
    return 0;
}

int main(void) {
    struct display_scanout s = {.fd = 9, .original = 5, .crtc = 7, .width = 1280, .height = 800};
    uint64_t retired = 99;
    assert(display_flip(&s, 5, 0, &retired) < 0 && !retired);
    assert(!display_flip(&s, 11, 1, &retired) && !retired && !removed);
    assert(display_flip(&s, 12, 1, &retired) < 0 && !retired);
    assert(display_flip(&s, 11, 2, &retired) < 0 && !retired);
    assert(display_flip(&s, 5, 2, &retired) < 0 && !retired);
    fault = REJECT;
    assert(display_flip(&s, 12, 2, &retired) < 0 && !retired && !s.pending && !removed);
    for (fault = TIMEOUT; fault <= REMOVE_FAILED; fault++) {
        struct display_scanout failed = s;
        live.buffer_id = 11;
        queued = NULL;
        retired = 99;
        assert(display_flip(&failed, 12, 2, &retired) < 0 && !retired && !removed);
        assert(failed.pending == 12 && failed.active == 11 && failed.active_serial == 1);
        assert(display_flip(&failed, 5, 0, &retired) < 0 && !retired && !removed);
    }
    fault = OK;
    live.buffer_id = 11;
    assert(!display_flip(&s, 12, 2, &retired) && retired == 1 && removed == 11);
    removed = 0;
    assert(!display_flip(&s, 5, 0, &retired) && retired == 2 && removed == 12);
    assert(!s.active && !s.pending && live.buffer_id == s.original);
    assert(display_flip(&s, 13, 2, &retired) < 0 && !retired);

    live.buffer_id = live.mode_valid = removed = 0;
    s = (struct display_scanout){.fd = 9, .crtc = 7, .width = 1280, .height = 800,
                                 .connector = 8, .mode = &live.mode};
    assert(!display_flip(&s, 11, 1, &retired) && !retired && !s.completed && live.mode_valid);
    assert(!display_flip(&s, 12, 2, &retired) && retired == 1 && s.completed && removed == 11);
    removed = 0;
    assert(!display_flip(&s, 0, 0, &retired) && retired == 2 && removed == 12);
    assert(!live.mode_valid && !s.pending && !s.active);
}
