/* Offscreen Linux DRM test. Use the installed virtio_gpu driver without a
 * custom kernel module. A clear checks the render queue, not GL support. */
#include <fcntl.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <virtgpu_drm.h>

static void check(int ok, const char *op) {
    if (!ok) {
        perror(op);
        exit(1);
    }
}

static void render(int fd, uint32_t width, uint32_t height, uint32_t rgba) {
    struct drm_virtgpu_resource_create tex = {
        .target = 2, .format = 67, .bind = 2, /* 2D RGBA8 render target */
        .width = width, .height = height, .depth = 1, .array_size = 1,
        .stride = width * 4, .size = width * height * 4,
    };
    check(ioctl(fd, DRM_IOCTL_VIRTGPU_RESOURCE_CREATE, &tex) == 0, "create texture");
    struct drm_virtgpu_map map = {.handle = tex.bo_handle};
    check(ioctl(fd, DRM_IOCTL_VIRTGPU_MAP, &map) == 0, "map offset");
    uint32_t *pixels = mmap(NULL, tex.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, map.offset);
    check(pixels != MAP_FAILED, "map texture");
    for (size_t i = 0; i < width * height; i++) pixels[i] = ~rgba;

    /* VIRGL_CCMD_CLEAR_TEXTURE with the full level-zero box. */
    uint32_t cmd[] = {(12u << 16) | 47, tex.res_handle, 0,
                      0, 0, 0, width, height, 1, rgba, 0, 0, 0};
    struct drm_virtgpu_execbuffer submit = {
        .flags = VIRTGPU_EXECBUF_FENCE_FD_OUT, .fence_fd = -1,
        .command = (uintptr_t)cmd, .size = sizeof(cmd),
        .bo_handles = (uintptr_t)&tex.bo_handle, .num_bo_handles = 1,
    };
    check(ioctl(fd, DRM_IOCTL_VIRTGPU_EXECBUFFER, &submit) == 0, "submit");
    struct pollfd fence = {.fd = submit.fence_fd, .events = POLLIN};
    int ready = poll(&fence, 1, 3000);
    check(ready >= 0, "poll render fence");
    if (ready == 0) {
        fprintf(stderr, "render fence timed out after 3000 ms\n");
        exit(1);
    }
    if (fence.revents != POLLIN) {
        fprintf(stderr, "render fence returned events %#x\n", (unsigned)fence.revents);
        exit(1);
    }
    close(fence.fd);
    struct drm_virtgpu_3d_transfer_from_host read = {
        .bo_handle = tex.bo_handle, .box = {.w = width, .h = height, .d = 1},
    };
    check(ioctl(fd, DRM_IOCTL_VIRTGPU_TRANSFER_FROM_HOST, &read) == 0, "readback");
    struct drm_virtgpu_3d_wait wait = {.handle = tex.bo_handle};
    check(ioctl(fd, DRM_IOCTL_VIRTGPU_WAIT, &wait) == 0, "readback fence");
    for (size_t i = 0; i < width * height; i++) {
        if (pixels[i] != rgba) {
            fprintf(stderr, "Pixel %zu was %08x, expected %08x\n", i, pixels[i], rgba);
            exit(1);
        }
    }
    printf("PASS virtio_gpu fence and %ux%u RGBA8 readback %08x\n", width, height, rgba);
    munmap(pixels, tex.size);
    struct drm_gem_close release = {.handle = tex.bo_handle};
    check(ioctl(fd, DRM_IOCTL_GEM_CLOSE, &release) == 0, "close texture");
}

int main(void) {
    check(getuid() != 0, "unprivileged client");
    int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    check(fd >= 0, "render node");
    render(fd, 64, 64, 0xffff8040);
    render(fd, 128, 96, 0x804060ff);
    close(fd);
    return 0;
}
