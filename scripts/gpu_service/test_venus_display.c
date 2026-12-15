// share.c supplies a new producer allocation for every frame and delays
// checking the copied target until the following frame has arrived.
#define _GNU_SOURCE
#include <sys/socket.h>
#include <stdlib.h>
#include "venus_display.h"

int main(int argc, char **argv) {
    REQUIRE(argc == 3 && !strcmp(argv[1], "--client"));
    uint32_t gen = strtoul(argv[2], NULL, 10);
    struct renderer_display display = {.generation = gen};
    struct display_slots held = {.generation = gen};
    struct virgl_renderer_callbacks cb = {.version = 3};
    int flags = VIRGL_RENDERER_VENUS | VIRGL_RENDERER_NO_VIRGL |
                VIRGL_RENDERER_USE_EXTERNAL_BLOB | VIRGL_RENDERER_RENDER_SERVER;
    REQUIRE(!virgl_renderer_init(NULL, flags, &cb));
    uint32_t version = 0, bytes = 0;
    virgl_renderer_get_cap_set(CRANOS_GPU_CAPSET_VENUS, &version, &bytes);
    REQUIRE(bytes && !virgl_renderer_context_create_with_flags(1, CRANOS_GPU_CAPSET_VENUS, 7, "display"));
    for (;;) {
        int fds[2];
        struct display_request r;
        struct iovec iov = {&r, sizeof(r)};
        union { struct cmsghdr hdr; char buf[CMSG_SPACE(sizeof(fds))]; } control = {0};
        struct msghdr msg = {.msg_iov = &iov, .msg_iovlen = 1,
            .msg_control = control.buf, .msg_controllen = sizeof(control.buf)};
        ssize_t n = recvmsg(0, &msg, MSG_CMSG_CLOEXEC);
        if (!n) break;
        struct cmsghdr *hdr = CMSG_FIRSTHDR(&msg);
        REQUIRE(n == sizeof(r) && !(msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)));
        REQUIRE(hdr && hdr->cmsg_level == SOL_SOCKET && hdr->cmsg_type == SCM_RIGHTS &&
                hdr->cmsg_len == CMSG_LEN(sizeof(fds)) && !CMSG_NXTHDR(&msg, hdr));
        REQUIRE(reserve_target(&held, &r) == (int)display.next);
        memcpy(fds, CMSG_DATA(hdr), sizeof(fds));

        struct dma_buf_import_sync_file producer = {.flags = DMA_BUF_SYNC_WRITE, .fd = fds[1]};
        REQUIRE(!ioctl(fds[0], DMA_BUF_IOCTL_IMPORT_SYNC_FILE, &producer));
        close(fds[1]);
        off_t size = lseek(fds[0], 0, SEEK_END);
        REQUIRE(size > 0 && !lseek(fds[0], 0, SEEK_SET));
        // Deliberately reuse the handle after each UNREF.
        struct virgl_renderer_resource_import_blob_args blob = {
            .res_handle = 7, .blob_mem = VIRGL_RENDERER_BLOB_MEM_HOST3D,
            .fd_type = VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF, .fd = fds[0], .size = size};
        REQUIRE(!virgl_renderer_resource_import_blob(&blob));
        virgl_renderer_ctx_attach_resource(1, 7);
        uint64_t seq = r.serial * 2;
        tag_display_blob(7, seq);
        struct cranos_gpu_display_copy_req req = {7, r.frame.width, r.frame.height, r.frame.pitch, seq - 2};
        struct display_frame frame;
        REQUIRE(copy_display_blob(&display, gen, seq + 1, &req, fds, &frame) == CRANOS_GPU_ERR_INVALID);
        req.create_seq = seq;
        REQUIRE(copy_display_blob(&display, gen + 1, seq + 1, &req, fds, &frame) == CRANOS_GPU_ERR_INVALID);
        REQUIRE(copy_display_blob(&display, gen, seq + 1, &req, fds, &frame) == CRANOS_GPU_OK);
        // The host harness can stop this fixture before handing the first
        // target to its reader, with both source and destination still live.
        if (r.serial == 1 && getenv("CRANOS_TEST_HOLD")) {
            int control_fd = atoi(getenv("CRANOS_TEST_HOLD"));
            char byte;
            REQUIRE(write(control_fd, "H", 1) == 1);
            REQUIRE(read(control_fd, &byte, 1) == 1 && byte == 'R');
            close(control_fd);
        }
        r.frame = frame;
        virgl_renderer_ctx_detach_resource(1, 7);
        virgl_renderer_resource_unref(7);
        REQUIRE(copy_display_blob(&display, gen, seq + 2, &req, fds, &frame) == CRANOS_GPU_ERR_INVALID);
        memcpy(CMSG_DATA(hdr), fds, sizeof(fds));
        REQUIRE(sendmsg(0, &msg, MSG_NOSIGNAL) == sizeof(r));
        close(fds[1]);
    }
    release_display(display.targets);
    virgl_renderer_context_destroy(1);
    virgl_renderer_cleanup(NULL);
    return 0;
}
