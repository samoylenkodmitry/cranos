/*
 * Clean-room MIT Paravirtual Vulkan 1.0 Guest ICD Shim over AF_VSOCK for CranOS.
 *
 * Designed strictly from public Khronos Vulkan 1.0 Loader/ICD interface specifications and
 * Linux AF_VSOCK / UNIX stream socket ABI (zero GPL-2.0 code). Frames standard CranOS
 * Venus/Vulkan binary commands inside `PVVK` v1 envelopes (`24`-byte LE header, port `0x564B`
 * on `VMADDR_CID_HOST = 2`) so Linux guest apps can share CranOS's native NVIDIA GPU engine
 * alongside active Qwen4 LLM inference without PCIe passthrough handoff.
 *
 * Build shared ICD library:
 *   cc -O2 -shared -fPIC -DCRANOS_PV_VK_ICD_LIB scripts/cranos_pv_vk_icd.c -o libcranos_pv_vk.so
 *
 * Build & run standalone host loopback self-test (no Vulkan loader required):
 *   cc -O2 -Wall -Wextra -Werror scripts/cranos_pv_vk_icd.c -o /tmp/cranos_pv_vk_test
 *   /tmp/cranos_pv_vk_test --host-test
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <unistd.h>
#include <sys/socket.h>

#ifdef __linux__
#include <linux/vm_sockets.h>
#endif

#ifndef AF_VSOCK
#define AF_VSOCK 40
#endif

#ifndef VMADDR_CID_HOST
#define VMADDR_CID_HOST 2U
#endif

#define PVVK_VERSION            1U
#define PVVK_HEADER_BYTES       24U
#define PVVK_VSOCK_PORT         0x564BU
#define PVVK_FLAG_REQUEST       (1U << 0)
#define PVVK_FLAG_REPLY         (1U << 1)
#define PVVK_FLAG_SHARING_YIELD (1U << 2)
#define PVVK_MAX_PAYLOAD_BYTES  131072U

/* Bit-exact CranOS Venus/Vulkan command opcodes matching crates/cranos-runtime/src/vulkan.rs */
#define VN_CMD_FLAG_GENERATE_REPLY                 1U
#define VN_CMD_CREATE_INSTANCE                     0U
#define VN_CMD_DESTROY_INSTANCE                    1U
#define VN_CMD_ENUMERATE_PHYSICAL_DEVICES          2U
#define VN_CMD_GET_PHYSICAL_DEVICE_PROPERTIES      4U
#define VN_CMD_CREATE_DEVICE                       7U
#define VN_CMD_DESTROY_DEVICE                      8U
#define VN_CMD_QUEUE_SUBMIT                        11U
#define VN_CMD_DEVICE_WAIT_IDLE                    13U
#define VN_CMD_ALLOCATE_MEMORY                     14U
#define VN_CMD_FREE_MEMORY                         15U
#define VN_CMD_CREATE_FENCE                        18U
#define VN_CMD_DESTROY_FENCE                       19U
#define VN_CMD_WAIT_FOR_FENCES                     21U
#define VN_CMD_CREATE_SEMAPHORE                    22U
#define VN_CMD_DESTROY_SEMAPHORE                   23U
#define VN_CMD_CREATE_BUFFER                       27U
#define VN_CMD_DESTROY_BUFFER                      28U
#define VN_CMD_BIND_BUFFER_MEMORY                  29U

#define VK_SUCCESS                        0
#define VK_ERROR_OUT_OF_DEVICE_MEMORY    -2
#define VK_ERROR_INITIALIZATION_FAILED   -3
#define VK_ERROR_DEVICE_LOST             -4
#define VK_MAKE_VERSION(maj, min, pat)   (((uint32_t)(maj) << 22) | ((uint32_t)(min) << 12) | (uint32_t)(pat))

typedef int32_t VkResult;
typedef void (*PFN_vkVoidFunction)(void);

static void put_u16_le(uint8_t *dst, uint16_t v) {
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static void put_u32_le(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFU);
    dst[1] = (uint8_t)((v >> 8) & 0xFFU);
    dst[2] = (uint8_t)((v >> 16) & 0xFFU);
    dst[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void put_u64_le(uint8_t *dst, uint64_t v) {
    put_u32_le(dst, (uint32_t)(v & 0xFFFFFFFFULL));
    put_u32_le(dst + 4, (uint32_t)(v >> 32));
}

static uint16_t get_u16_le(const uint8_t *src) {
    return (uint16_t)src[0] | ((uint16_t)src[1] << 8);
}

static uint32_t get_u32_le(const uint8_t *src) {
    return (uint32_t)src[0]
        | ((uint32_t)src[1] << 8)
        | ((uint32_t)src[2] << 16)
        | ((uint32_t)src[3] << 24);
}

static uint64_t get_u64_le(const uint8_t *src) {
    return (uint64_t)get_u32_le(src) | ((uint64_t)get_u32_le(src + 4) << 32);
}

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n <= 0) {
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

static int read_all(int fd, uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = read(fd, buf + off, len - off);
        if (n <= 0) {
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

typedef struct {
    int fd;
    uint64_t session_id;
    uint32_t next_seq;
    uint64_t next_handle;
    uint32_t last_reply_flags;
} PvVkClient;

static PvVkClient g_client = { -1, 1ULL, 1U, 100ULL, 0U };

static int pvvk_connect_vsock(PvVkClient *c) {
    if (c->fd >= 0) {
        return 0;
    }
#ifdef __linux__
    int fd = socket(AF_VSOCK, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    struct sockaddr_vm addr;
    memset(&addr, 0, sizeof(addr));
    addr.svm_family = AF_VSOCK;
    addr.svm_cid = VMADDR_CID_HOST;
    addr.svm_port = PVVK_VSOCK_PORT;
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    c->fd = fd;
    return 0;
#else
    (void)c;
    return -1;
#endif
}

static VkResult pvvk_roundtrip(
    PvVkClient *c,
    const uint8_t *cmd_payload,
    uint32_t cmd_len,
    uint8_t *reply_payload,
    uint32_t reply_cap,
    uint32_t *reply_len_out
) {
    if (c->fd < 0 && pvvk_connect_vsock(c) != 0) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (cmd_len == 0U || cmd_len > PVVK_MAX_PAYLOAD_BYTES) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint32_t seq = c->next_seq++;
    uint8_t hdr[PVVK_HEADER_BYTES];
    hdr[0] = 'P';
    hdr[1] = 'V';
    hdr[2] = 'V';
    hdr[3] = 'K';
    put_u16_le(hdr + 4, (uint16_t)PVVK_VERSION);
    put_u16_le(hdr + 6, (uint16_t)PVVK_FLAG_REQUEST);
    put_u32_le(hdr + 8, seq);
    put_u64_le(hdr + 12, c->session_id);
    put_u32_le(hdr + 20, cmd_len);

    if (write_all(c->fd, hdr, PVVK_HEADER_BYTES) != 0 || write_all(c->fd, cmd_payload, cmd_len) != 0) {
        return VK_ERROR_DEVICE_LOST;
    }

    uint8_t rhdr[PVVK_HEADER_BYTES];
    if (read_all(c->fd, rhdr, PVVK_HEADER_BYTES) != 0) {
        return VK_ERROR_DEVICE_LOST;
    }
    if (rhdr[0] != 'P' || rhdr[1] != 'V' || rhdr[2] != 'V' || rhdr[3] != 'K') {
        return VK_ERROR_DEVICE_LOST;
    }
    uint16_t rver = get_u16_le(rhdr + 4);
    uint16_t rflags = get_u16_le(rhdr + 6);
    uint32_t rseq = get_u32_le(rhdr + 8);
    uint64_t rsess = get_u64_le(rhdr + 12);
    uint32_t rlen = get_u32_le(rhdr + 20);
    if (rver != PVVK_VERSION || (rflags & PVVK_FLAG_REPLY) == 0 || rseq != seq || rsess != c->session_id) {
        return VK_ERROR_DEVICE_LOST;
    }
    if (rlen > reply_cap || rlen > PVVK_MAX_PAYLOAD_BYTES) {
        return VK_ERROR_DEVICE_LOST;
    }
    if (rlen > 0U && read_all(c->fd, reply_payload, rlen) != 0) {
        return VK_ERROR_DEVICE_LOST;
    }
    c->last_reply_flags = rflags;
    if (reply_len_out != NULL) {
        *reply_len_out = rlen;
    }
    if (rlen >= 12U) {
        return (VkResult)get_u32_le(reply_payload + 4);
    }
    return VK_SUCCESS;
}

static size_t encode_vn_create_instance(uint8_t *out, uint64_t instance_id, uint32_t api_version) {
    put_u32_le(out + 0, VN_CMD_CREATE_INSTANCE);
    put_u32_le(out + 4, VN_CMD_FLAG_GENERATE_REPLY);
    put_u64_le(out + 8, instance_id);
    put_u32_le(out + 16, api_version);
    return 20U;
}

static size_t encode_vn_create_device(uint8_t *out, uint64_t phys_dev_id, uint64_t device_id) {
    put_u32_le(out + 0, VN_CMD_CREATE_DEVICE);
    put_u32_le(out + 4, VN_CMD_FLAG_GENERATE_REPLY);
    put_u64_le(out + 8, phys_dev_id);
    put_u64_le(out + 16, device_id);
    return 24U;
}

static size_t encode_vn_alloc_memory(
    uint8_t *out,
    uint64_t device_id,
    uint64_t memory_id,
    uint64_t size_bytes,
    uint32_t memory_type_index
) {
    put_u32_le(out + 0, VN_CMD_ALLOCATE_MEMORY);
    put_u32_le(out + 4, VN_CMD_FLAG_GENERATE_REPLY);
    put_u64_le(out + 8, device_id);
    put_u64_le(out + 16, memory_id);
    put_u64_le(out + 24, size_bytes);
    put_u32_le(out + 32, memory_type_index);
    return 36U;
}

static size_t encode_vn_create_buffer(
    uint8_t *out,
    uint64_t device_id,
    uint64_t buffer_id,
    uint64_t size_bytes,
    uint32_t usage
) {
    put_u32_le(out + 0, VN_CMD_CREATE_BUFFER);
    put_u32_le(out + 4, VN_CMD_FLAG_GENERATE_REPLY);
    put_u64_le(out + 8, device_id);
    put_u64_le(out + 16, buffer_id);
    put_u64_le(out + 24, size_bytes);
    put_u32_le(out + 32, usage);
    return 36U;
}

static size_t encode_vn_bind_buffer_memory(
    uint8_t *out,
    uint64_t device_id,
    uint64_t buffer_id,
    uint64_t memory_id,
    uint64_t offset
) {
    put_u32_le(out + 0, VN_CMD_BIND_BUFFER_MEMORY);
    put_u32_le(out + 4, VN_CMD_FLAG_GENERATE_REPLY);
    put_u64_le(out + 8, device_id);
    put_u64_le(out + 16, buffer_id);
    put_u64_le(out + 24, memory_id);
    put_u64_le(out + 32, offset);
    return 40U;
}

static size_t encode_vn_queue_submit(
    uint8_t *out,
    uint64_t queue_id,
    uint64_t fence_id,
    uint64_t signal_sem_id,
    uint64_t signal_value
) {
    put_u32_le(out + 0, VN_CMD_QUEUE_SUBMIT);
    put_u32_le(out + 4, VN_CMD_FLAG_GENERATE_REPLY);
    put_u64_le(out + 8, queue_id);
    put_u64_le(out + 16, fence_id);
    put_u64_le(out + 24, signal_sem_id);
    put_u64_le(out + 32, signal_value);
    return 40U;
}

static size_t encode_vn_device_wait_idle(uint8_t *out, uint64_t device_id) {
    put_u32_le(out + 0, VN_CMD_DEVICE_WAIT_IDLE);
    put_u32_le(out + 4, VN_CMD_FLAG_GENERATE_REPLY);
    put_u64_le(out + 8, device_id);
    return 16U;
}

/* Khronos Vulkan ICD Loader Interface v5 negotiation & dispatch entry points. */
static VkResult cranos_vkCreateInstance(const void *pCreateInfo, const void *pAllocator, void **pInstance) {
    (void)pCreateInfo;
    (void)pAllocator;
    if (pInstance == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    uint64_t inst_id = g_client.next_handle++;
    uint8_t cmd[20];
    uint8_t rep[64];
    uint32_t rlen = 0;
    size_t clen = encode_vn_create_instance(cmd, inst_id, VK_MAKE_VERSION(1, 0, 0));
    VkResult res = pvvk_roundtrip(&g_client, cmd, (uint32_t)clen, rep, sizeof(rep), &rlen);
    if (res == VK_SUCCESS) {
        *pInstance = (void *)(uintptr_t)inst_id;
    }
    return res;
}

static VkResult cranos_vkDeviceWaitIdle(void *device) {
    uint8_t cmd[16];
    uint8_t rep[64];
    uint32_t rlen = 0;
    size_t clen = encode_vn_device_wait_idle(cmd, (uint64_t)(uintptr_t)device);
    return pvvk_roundtrip(&g_client, cmd, (uint32_t)clen, rep, sizeof(rep), &rlen);
}

VkResult vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *pSupportedVersion) {
    if (pSupportedVersion == NULL) {
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (*pSupportedVersion > 5U) {
        *pSupportedVersion = 5U;
    }
    return VK_SUCCESS;
}

PFN_vkVoidFunction vk_icdGetInstanceProcAddr(void *instance, const char *pName) {
    (void)instance;
    if (pName == NULL) {
        return NULL;
    }
    if (strcmp(pName, "vkCreateInstance") == 0) {
        return (PFN_vkVoidFunction)cranos_vkCreateInstance;
    }
    if (strcmp(pName, "vkDeviceWaitIdle") == 0) {
        return (PFN_vkVoidFunction)cranos_vkDeviceWaitIdle;
    }
    return NULL;
}

#ifndef CRANOS_PV_VK_ICD_LIB
#include <stdio.h>
#include <sys/wait.h>

static int run_mock_host_responder(int fd) {
    for (int frame = 0; frame < 2; frame++) {
        uint8_t hdr[PVVK_HEADER_BYTES];
        if (read_all(fd, hdr, PVVK_HEADER_BYTES) != 0) {
            return 1;
        }
        if (hdr[0] != 'P' || hdr[1] != 'V' || hdr[2] != 'V' || hdr[3] != 'K') {
            return 2;
        }
        uint16_t ver = get_u16_le(hdr + 4);
        uint16_t flags = get_u16_le(hdr + 6);
        uint32_t seq = get_u32_le(hdr + 8);
        uint64_t sess = get_u64_le(hdr + 12);
        uint32_t plen = get_u32_le(hdr + 20);
        if (ver != PVVK_VERSION || (flags & PVVK_FLAG_REQUEST) == 0 || plen == 0 || plen > 1024U) {
            return 3;
        }
        uint8_t payload[1024];
        if (read_all(fd, payload, plen) != 0) {
            return 4;
        }
        uint32_t first_op = get_u32_le(payload);

        /* Emit one 12-byte Venus reply record (opcode, VkResult, word_count=0). */
        uint8_t rep[12];
        put_u32_le(rep + 0, first_op);
        put_u32_le(rep + 4, (uint32_t)VK_SUCCESS);
        put_u32_le(rep + 8, 0U);

        uint8_t rhdr[PVVK_HEADER_BYTES];
        rhdr[0] = 'P';
        rhdr[1] = 'V';
        rhdr[2] = 'V';
        rhdr[3] = 'K';
        put_u16_le(rhdr + 4, (uint16_t)PVVK_VERSION);
        put_u16_le(rhdr + 6, (uint16_t)(PVVK_FLAG_REPLY | PVVK_FLAG_SHARING_YIELD));
        put_u32_le(rhdr + 8, seq);
        put_u64_le(rhdr + 12, sess);
        put_u32_le(rhdr + 20, (uint32_t)sizeof(rep));

        if (write_all(fd, rhdr, PVVK_HEADER_BYTES) != 0 || write_all(fd, rep, sizeof(rep)) != 0) {
            return 5;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--host-test") != 0) {
        fprintf(stderr, "usage: %s --host-test\n", argv[0]);
        return 2;
    }

    uint32_t icd_ver = 7U;
    if (vk_icdNegotiateLoaderICDInterfaceVersion(&icd_ver) != VK_SUCCESS || icd_ver != 5U) {
        fprintf(stderr, "ICD version negotiation failed\n");
        return 10;
    }
    if (vk_icdGetInstanceProcAddr(NULL, "vkCreateInstance") == NULL
        || vk_icdGetInstanceProcAddr(NULL, "vkDeviceWaitIdle") == NULL
        || vk_icdGetInstanceProcAddr(NULL, "vkNonExistent") != NULL) {
        fprintf(stderr, "ICD proc lookup failed\n");
        return 11;
    }

    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) {
        perror("socketpair");
        return 12;
    }

    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        return 13;
    }
    if (pid == 0) {
        close(sv[0]);
        int rc = run_mock_host_responder(sv[1]);
        close(sv[1]);
        _exit(rc);
    }

    close(sv[1]);
    g_client.fd = sv[0];
    g_client.session_id = 7ULL;
    g_client.next_seq = 1U;

    /* Frame 1: ICD entry point vkCreateInstance */
    void *inst = NULL;
    if (cranos_vkCreateInstance(NULL, NULL, &inst) != VK_SUCCESS || inst == NULL) {
        fprintf(stderr, "vkCreateInstance over PVVK failed\n");
        return 14;
    }
    if ((g_client.last_reply_flags & PVVK_FLAG_SHARING_YIELD) == 0U) {
        fprintf(stderr, "missing PVVK_FLAG_SHARING_YIELD\n");
        return 15;
    }

    /* Frame 2: multi-command Vulkan 1.0 batch (CreateDevice + Alloc + Buffer + Bind + Submit + Wait) */
    uint8_t batch[256];
    size_t off = 0;
    off += encode_vn_create_device(batch + off, 1ULL, 10ULL);
    off += encode_vn_alloc_memory(batch + off, 10ULL, 20ULL, 65536ULL, 0U);
    off += encode_vn_create_buffer(batch + off, 10ULL, 30ULL, 65536ULL, 0x0080U);
    off += encode_vn_bind_buffer_memory(batch + off, 10ULL, 30ULL, 20ULL, 0ULL);
    off += encode_vn_queue_submit(batch + off, 1ULL, 50ULL, 40ULL, 1ULL);
    off += encode_vn_device_wait_idle(batch + off, 10ULL);

    uint8_t reply[64];
    uint32_t rlen = 0;
    if (pvvk_roundtrip(&g_client, batch, (uint32_t)off, reply, sizeof(reply), &rlen) != VK_SUCCESS
        || rlen != 12U) {
        fprintf(stderr, "multi-command PVVK batch roundtrip failed\n");
        return 16;
    }

    close(sv[0]);
    g_client.fd = -1;

    int status = 0;
    if (waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "mock host responder failed: status=%d\n", status);
        return 17;
    }

    printf("CRANOS_PV_VK_ICD_HOST_TEST_OK batch_bytes=%zu reply_flags=0x%x\n",
           off, g_client.last_reply_flags);
    return 0;
}
#endif
