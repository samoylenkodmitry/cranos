/* A private compute queue on the graphics card through the open interface of the NVIDIA driver, without CUDA.
 * The ring, the commands, the QMDs and the semaphore lie in memory of this process. The driver only makes the
 * queue. After that no request goes through it. The headers come from the source of the driver (MIT). */
#pragma once
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <sched.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "nvtypes.h"
#include "nvmisc.h"
#include "nvos.h"
#include "nvstatus.h"
#include "nv_escape.h"
#include "nv-ioctl.h"
#include "nv-ioctl-numbers.h"
#include "nv-unix-nvos-params-wrappers.h"
#include "alloc/alloc_channel.h"
#include "class/cl0070.h"
#include "class/cl0080.h"
#include "class/cl2080.h"
#include "class/cl2080_notification.h"
#include "class/clc46f.h"
#include "ctrl/ctrla06c.h"
#include "ctrl/ctrlc36f.h"

#ifndef NV01_ROOT_CLIENT
#define NV01_ROOT_CLIENT 0x41
#endif
#ifndef NV01_MEMORY_LOCAL_USER
#define NV01_MEMORY_LOCAL_USER 0x40
#endif
#ifndef NV01_MEMORY_SYSTEM
#define NV01_MEMORY_SYSTEM 0x3e
#endif
#ifndef NV01_MEMORY_SYSTEM_OS_DESCRIPTOR
#define NV01_MEMORY_SYSTEM_OS_DESCRIPTOR 0x71
#endif
#ifndef KEPLER_CHANNEL_GROUP_A
#define KEPLER_CHANNEL_GROUP_A 0xa06c
#endif
#ifndef FERMI_CONTEXT_SHARE_A
#define FERMI_CONTEXT_SHARE_A 0x9067
#endif
#ifndef FERMI_VASPACE_A
#define FERMI_VASPACE_A 0x90f1
#endif

#define die(...) do { fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); exit(1); } while (0)

static int ctl_fd = -1;
static NvHandle client, device, subdevice, vaspace, dma, next_handle = 0xcafe0001;
static volatile uint32_t *doorbell;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void rm(int fd, unsigned nr, void *data, size_t size, const char *what) {
    int rc;
    do rc = ioctl(fd, _IOC(_IOC_READ | _IOC_WRITE, NV_IOCTL_MAGIC, nr, size), data); while (rc < 0 && errno == EINTR);
    if (rc < 0) die("%s: %s", what, strerror(errno));
}

static NvU32 try_alloc(NvHandle parent, NvU32 class, void *params, size_t size, NvHandle *made) {
    NVOS64_PARAMETERS p = {.hRoot = client, .hObjectParent = parent, .hObjectNew = next_handle++, .hClass = class,
                           .pAllocParms = (NvP64)params, .paramsSize = size};
    rm(ctl_fd, NV_ESC_RM_ALLOC, &p, sizeof p, "alloc");
    *made = p.hObjectNew;
    return p.status;
}

static NvHandle make(NvHandle parent, NvU32 class, void *params, size_t size, const char *what) {
    NvHandle made;
    NvU32 status = try_alloc(parent, class, params, size, &made);
    if (status) die("%s: class 0x%x gives status 0x%x", what, class, status);
    return made;
}

static NvU32 try_control(NvHandle object, NvU32 cmd, void *params, size_t size) {
    NVOS54_PARAMETERS p = {.hClient = client, .hObject = object, .cmd = cmd, .params = (NvP64)params,
                           .paramsSize = size};
    rm(ctl_fd, NV_ESC_RM_CONTROL, &p, sizeof p, "control");
    return p.status;
}

static void control(NvHandle object, NvU32 cmd, void *params, size_t size, const char *what) {
    NvU32 status = try_control(object, cmd, params, size);
    if (status) die("%s: command 0x%x gives status 0x%x", what, cmd, status);
}

static int card_file(void) {
    int fd = open("/dev/nvidia0", O_RDWR | O_CLOEXEC);
    if (fd < 0) die("/dev/nvidia0: %s", strerror(errno));
    nv_ioctl_register_fd_t p = {.ctl_fd = ctl_fd};
    rm(fd, NV_ESC_REGISTER_FD, &p, sizeof p, "register");
    return fd;
}

static void *cpu_map(NvHandle parent, NvHandle memory, size_t size, bool card) {
    int fd = card ? card_file() : open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    nv_ioctl_nvos33_parameters_with_fd p = {.fd = fd, .params = {.hClient = client, .hDevice = parent,
                                            .hMemory = memory, .length = size}};
    rm(ctl_fd, NV_ESC_RM_MAP_MEMORY, &p, sizeof p, "map");
    if (p.params.status) die("map: status 0x%x", p.params.status);
    void *at = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (at == MAP_FAILED) die("mmap: %s", strerror(errno));
    return at;
}

struct memory {
    NvHandle handle;
    uint64_t size, va;
    void *cpu;
};

/* The addresses for the card. The driver keeps 4 GiB to 4.5 GiB for itself. */
static uint64_t next_va = 0x2000000000ull;

static NvU32 card_map(struct memory *m, bool read_only) {
    m->va = next_va;
    next_va += (m->size + (4 << 20) - 1) & ~((uint64_t)(2 << 20) - 1);
    NVOS46_PARAMETERS p = {.hClient = client, .hDevice = device, .hDma = dma, .hMemory = m->handle,
                           .length = m->size, .dmaOffset = m->va,
                           .flags = DRF_DEF(OS46, _FLAGS, _CACHE_SNOOP, _ENABLE)
                               | DRF_DEF(OS46, _FLAGS, _DMA_OFFSET_FIXED, _TRUE)
                               | (read_only ? DRF_DEF(OS46, _FLAGS, _ACCESS, _READ_ONLY) : 0)};
    rm(ctl_fd, NV_ESC_RM_MAP_MEMORY_DMA, &p, sizeof p, "map for the card");
    if (!p.status && p.dmaOffset != m->va) die("map for the card: other address");
    return p.status;
}

static NvU32 try_memory(struct memory *m, uint64_t size, bool card) {
    *m = (struct memory){.size = size};
    NV_MEMORY_ALLOCATION_PARAMS p = {
        .owner = client, .type = NVOS32_TYPE_IMAGE, .size = size, .alignment = card ? 2 << 20 : 4096,
        .flags = NVOS32_ALLOC_FLAGS_MAP_NOT_REQUIRED | NVOS32_ALLOC_FLAGS_MEMORY_HANDLE_PROVIDED
            | NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE | (card ? NVOS32_ALLOC_FLAGS_PERSISTENT_VIDMEM : 0),
        .attr = card ? DRF_DEF(OS32, _ATTR, _PAGE_SIZE, _HUGE) | DRF_DEF(OS32, _ATTR, _PHYSICALITY, _ALLOW_NONCONTIGUOUS)
                     : DRF_DEF(OS32, _ATTR, _LOCATION, _PCI) | DRF_DEF(OS32, _ATTR, _COHERENCY, _CACHED)
                         | DRF_DEF(OS32, _ATTR, _PHYSICALITY, _ALLOW_NONCONTIGUOUS),
        .attr2 = card ? DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _YES) | DRF_DEF(OS32, _ATTR2, _PAGE_SIZE_HUGE, _2MB)
                      : DRF_DEF(OS32, _ATTR2, _GPU_CACHEABLE, _NO),
    };
    NvU32 status = try_alloc(device, card ? NV01_MEMORY_LOCAL_USER : NV01_MEMORY_SYSTEM, &p, sizeof p, &m->handle);
    return status ? status : card_map(m, false);
}

static struct memory memory(uint64_t size, bool card, const char *what) {
    struct memory m;
    NvU32 status = try_memory(&m, size, card);
    if (status) die("%s: %llu bytes give status 0x%x", what, (unsigned long long)size, status);
    if (!card) m.cpu = cpu_map(device, m.handle, size, false);
    return m;
}

static void give_back(struct memory *m) {
    NVOS00_PARAMETERS p = {.hRoot = client, .hObjectParent = device, .hObjectOld = m->handle};
    rm(ctl_fd, NV_ESC_RM_FREE, &p, sizeof p, "free");
    if (p.status) die("free: status 0x%x", p.status);
}

static void open_card(void) {
    ctl_fd = open("/dev/nvidiactl", O_RDWR | O_CLOEXEC);
    if (ctl_fd < 0) die("/dev/nvidiactl: %s", strerror(errno));
    card_file();
    NvHandle root = 0;
    NVOS64_PARAMETERS p = {.hClass = NV01_ROOT_CLIENT, .pAllocParms = (NvP64)&root, .paramsSize = sizeof root};
    rm(ctl_fd, NV_ESC_RM_ALLOC, &p, sizeof p, "client");
    if (p.status) die("client: status 0x%x", p.status);
    client = p.hObjectNew;
    NV0080_ALLOC_PARAMETERS d = {.hClientShare = client, .vaMode = NV_DEVICE_ALLOCATION_VAMODE_OPTIONAL_MULTIPLE_VASPACES};
    device = make(client, NV01_DEVICE_0, &d, sizeof d, "device");
    NV2080_ALLOC_PARAMETERS s = {0};
    subdevice = make(device, NV20_SUBDEVICE_0, &s, sizeof s, "subdevice");
    NV_VASPACE_ALLOCATION_PARAMETERS v = {.index = NV_VASPACE_ALLOCATION_INDEX_GPU_NEW};
    vaspace = make(device, FERMI_VASPACE_A, &v, sizeof v, "address space");
    NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS m = {.hVASpace = vaspace};
    dma = make(device, NV01_MEMORY_VIRTUAL, &m, sizeof m, "virtual memory");
    NvHandle user = make(subdevice, 0xc461, NULL, 0, "doorbell");
    doorbell = (volatile uint32_t *)((char *)cpu_map(subdevice, user, 0x10000, true) + 0x90);
}

enum { ENTRIES = 1024, SLOTS = 128, SLOT_WORDS = 64, QMD_PLACE = 0x20000 };

/* One channel in a group of its own. */
struct queue {
    NvHandle group, channel;
    struct memory shared, errors;
    uint32_t token, put, last;
};

static volatile uint32_t *semaphore(struct queue *q) { return (volatile uint32_t *)((char *)q->shared.cpu + 0x2000); }
static uint64_t semaphore_va(struct queue *q) { return q->shared.va + 0x2000; }

static NvU32 try_queue(struct queue *q, NvU32 engine, NvU32 class, uint64_t bytes) {
    *q = (struct queue){.shared = memory(bytes, false, "shared memory")};
    memset(q->shared.cpu, 0, bytes);
    NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS g = {.hVASpace = vaspace, .engineType = engine};
    NvU32 status = try_alloc(device, KEPLER_CHANNEL_GROUP_A, &g, sizeof g, &q->group);
    if (status) return status;
    q->errors = memory(4096, false, "errors");
    memset(q->errors.cpu, 0, 4096);
    NV_CHANNEL_ALLOC_PARAMS c = {
        .hObjectError = q->errors.handle, .gpFifoOffset = q->shared.va + 0x4000, .gpFifoEntries = ENTRIES,
        .hUserdMemory = {q->shared.handle}, .userdOffset = {0}, .engineType = engine,
    };
    if (engine == NV2080_ENGINE_TYPE_GRAPHICS) {
        NV_CTXSHARE_ALLOCATION_PARAMETERS x = {.hVASpace = vaspace, .flags = NV_CTXSHARE_ALLOCATION_FLAGS_SUBCONTEXT_ASYNC};
        c.hContextShare = make(q->group, FERMI_CONTEXT_SHARE_A, &x, sizeof x, "context");
    }
    status = try_alloc(q->group, 0xc46f, &c, sizeof c, &q->channel);
    if (status) return status;
    make(q->channel, class, NULL, 0, "engine");
    NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS go = {.bEnable = NV_TRUE};
    control(q->group, NVA06C_CTRL_CMD_GPFIFO_SCHEDULE, &go, sizeof go, "schedule");
    NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN_PARAMS t = {0};
    control(q->channel, NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN, &t, sizeof t, "token");
    q->token = t.workSubmitToken;
    return 0;
}

static uint32_t header(uint32_t sub, uint32_t method, uint32_t count) {
    return 1u << 29 | count << 16 | sub << 13 | method >> 2;
}

static void submit(struct queue *q, const uint32_t *words, unsigned count) {
    if (count > SLOT_WORDS) die("too many words");
    char *base = q->shared.cpu;
    uint64_t place = 0x8000 + (uint64_t)(q->put % SLOTS) * SLOT_WORDS * 4;
    memcpy(base + place, words, count * 4);
    ((volatile uint64_t *)(base + 0x4000))[q->put % ENTRIES] = (q->shared.va + place) | (uint64_t)count << 42;
    q->put++;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *(volatile uint32_t *)(base + 0x8c) = q->put % ENTRIES;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    *doorbell = q->token;
}

static bool finished(struct queue *q, uint32_t number) { return (int32_t)(*semaphore(q) - number) >= 0; }

static void wait_for(struct queue *q, uint32_t number, const char *what) {
    double end = now() + 3;
    while (!finished(q, number)) {
        if (now() > end) {
            char *base = q->shared.cpu;
            const NvNotification *error = q->errors.cpu;
            die("%s does not end: semaphore %u, wanted %u, get %u, put %u, error %u (0x%x)", what, *semaphore(q),
                number, *(volatile uint32_t *)(base + 0x88), *(volatile uint32_t *)(base + 0x8c), error->info32,
                error->status);
        }
        sched_yield();  /* The test guest has one processor for the model and the window. */
    }
}
