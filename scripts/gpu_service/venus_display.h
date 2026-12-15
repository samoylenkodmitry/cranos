#pragma once
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <virgl/virglrenderer.h>
#include "display_copy.h"
#include "protocol.h"

// A worker owns a single renderer for its entire lifetime. CREATE_BLOB's
// nonzero service sequence tags that particular virgl resource, even if the
// same guest reuses the numeric handle after UNREF.
static inline void tag_display_blob(uint32_t handle, uint64_t seq) {
    _Static_assert(sizeof(uintptr_t) >= sizeof(seq), "64-bit renderer required");
    virgl_renderer_resource_set_priv(handle, (void *)(uintptr_t)seq);
}

struct renderer_display {
    uint32_t generation;
    uint64_t newest;
    struct target targets[DISPLAY_TARGETS];
    unsigned next;
};

// The producer has released this dedicated linear image to the external
// queue family. The renderer also waits on the DMA-BUF reservation fence.
// No descriptor numbers or pixel bytes cross the VM control stream.
static uint32_t copy_display_blob(struct renderer_display *d, uint32_t generation,
                                  uint64_t serial, const struct cranos_gpu_display_copy_req *req,
                                  int output[2], struct display_frame *frame) {
    *frame = (struct display_frame){1, req->width, req->height, req->pitch};
    if (!generation || generation != d->generation || serial <= d->newest ||
        !valid_display_frame(*frame) || !req->res_handle || !req->create_seq ||
        req->create_seq >= serial ||
        (uintptr_t)virgl_renderer_resource_get_priv(req->res_handle) != req->create_seq)
        return CRANOS_GPU_ERR_INVALID;

    uint32_t type = 0;
    int source = -1;
    if (virgl_renderer_resource_export_blob(req->res_handle, &type, &source) ||
        source < 0 || type != VIRGL_RENDERER_BLOB_FD_TYPE_DMABUF) {
        if (source >= 0) close(source);
        return CRANOS_GPU_ERR_UNSUPPORTED;
    }
    struct dma_buf_export_sync_file fence = {.flags = DMA_BUF_SYNC_READ, .fd = -1};
    if (lseek(source, 0, SEEK_END) < (off_t)frame->height * frame->pitch ||
        lseek(source, 0, SEEK_SET) || ioctl(source, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &fence)) {
        close(source);
        return CRANOS_GPU_ERR_INVALID;
    }
    if (!device) setup();
    output[0] = source;
    output[1] = fence.fd;
    transfer(output, frame, &d->targets[d->next]);
    d->newest = serial;
    d->next = (d->next + 1) % DISPLAY_TARGETS;
    return CRANOS_GPU_OK;
}
