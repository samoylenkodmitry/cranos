#pragma once
#include "../gpu_service/display_scanout.h"

// Only the disposable QEMU init supplies this fd. Refuse every other driver.
// The compositor and the producer keep their ordinary render-node access.
static void scanout_test(int sock, int expect_disconnect) {
    int fd = 197;
    alarm(55);
    drmVersion *v = drmGetVersion(fd);
    CHECK(v && !strcmp(v->name, "virtio_gpu") && drmIsMaster(fd));
    drmFreeVersion(v);
    drmModeRes *res = drmModeGetResources(fd);
    CHECK(res && res->count_crtcs == 1 && res->count_connectors == 1);
    uint32_t crtc = res->crtcs[0], connector = res->connectors[0];
    drmModeConnector *out = drmModeGetConnector(fd, connector);
    drmModeCrtc *old = drmModeGetCrtc(fd, crtc);
    CHECK(out && old && out->connection == DRM_MODE_CONNECTED);
    drmModeModeInfo *mode = NULL;
    for (int i = 0; i < out->count_modes; i++)
        if (out->modes[i].hdisplay == width && out->modes[i].vdisplay == height)
            mode = &out->modes[i];
    CHECK(mode);
    struct display_scanout s = {.fd = fd, .crtc = crtc, .width = width, .height = height};
    struct drm_mode_create_dumb base = {.width = width, .height = height, .bpp = 32};
    if (old->mode_valid) {
        s.original = old->buffer_id;
    } else {
        // With no guest console the harness owns a blank baseline.
        CHECK(!ioctl(fd, DRM_IOCTL_MODE_CREATE_DUMB, &base));
        CHECK(!drmModeAddFB(fd, width, height, 24, 32, base.pitch, base.handle, &s.original));
        CHECK(!drmModeSetCrtc(fd, crtc, s.original, 0, 0, &connector, 1, mode));
    }
    CHECK(s.original && display_is_current(&s, s.original));
    uint64_t retired = 0;
    unsigned frames = 0, events = 0;
    int disconnected = 0;
    for (sequence = 1; sequence <= RING_FRAMES; sequence++) {
        char byte;
        ssize_t n = recv(sock, &byte, 1, MSG_PEEK);
        CHECK(n >= 0);
        if (!n) {
            disconnected = 1;
            break;
        }
        int fds[2];
        struct display_frame frame = {0};
        transfer(sock, fds, 0, &frame);
        if (sequence == 1) {
            struct display_frame bad = frame;
            bad.pitch = 1;
            CHECK(display_present(&s, bad, fds[0], fds[1], sequence, &retired) < 0 && !retired);
            CHECK(display_present(&s, frame, fds[0], fds[0], sequence, &retired) < 0 && !retired);
        } else {
            CHECK(display_present(&s, frame, fds[0], fds[1], sequence - 1, &retired) < 0 && !retired);
        }
        CHECK(!display_present(&s, frame, fds[0], fds[1], sequence, &retired));
        close(fds[0]);
        close(fds[1]);
        frames++;
        events += s.completed;
        CHECK(retired == sequence - 1);
        if (retired)
            CHECK(send(sock, &retired, sizeof(retired), MSG_NOSIGNAL) == sizeof(retired));
    }
    CHECK(s.active && !s.pending && !display_flip(&s, s.original, 0, &retired));
    events += s.completed;
    CHECK(retired == frames && !s.active && !s.pending && display_is_current(&s, s.original));
    CHECK(disconnected == expect_disconnect && frames == (disconnected ? 2u : RING_FRAMES));
    if (!disconnected)
        CHECK(send(sock, &retired, sizeof(retired), MSG_NOSIGNAL) == sizeof(retired));
    if (base.handle) {
        CHECK(!drmModeSetCrtc(fd, crtc, 0, 0, 0, NULL, 0, NULL));
        CHECK(!drmModeRmFB(fd, s.original));
        struct drm_mode_destroy_dumb drop = {.handle = base.handle};
        CHECK(!ioctl(fd, DRM_IOCTL_MODE_DESTROY_DUMB, &drop));
    }
    drmModeFreeConnector(out);
    drmModeFreeCrtc(old);
    drmModeFreeResources(res);
    printf("PASS_VENUS_FLIP frames=%u events=%u retired=%u cancel=%d restored=1\n",
           frames, events, (unsigned)retired, disconnected);
}
