/* Runs two kernels of the local model of CranOS on a private queue, as the model would do beside the windows.
 * It compares the result with the processor first. `model_kernels.h` comes from build_card_test.py. */
#include "compute_queue.h"
#include "model_kernels.h"
#include <math.h>

enum { ROWS = 8192, COLUMNS = 4096, AHEAD = 64, CHAINS_OF_A_STEP = 81 };
#define LOCAL_WINDOW 0x729300000000ull
#define SHARED_WINDOW 0x729400000000ull

static struct queue compute, copy;
static struct memory code, local, weights, vectors, staging;
static uint64_t program[2];

static void bits(uint8_t *q, unsigned high, unsigned low, uint64_t value) {
    for (unsigned bit = low; bit <= high; bit++, value >>= 1)
        q[bit / 8] = (q[bit / 8] & ~(1u << bit % 8)) | (value & 1) << bit % 8;
}

/* The same words as QmdV203::build_kernel in nvgpu_exec.rs. The constants lie behind the QMD. */
static void build(uint8_t *at, uint64_t va, const struct kernel *k, uint64_t entry, uint32_t grid, const void *params,
                  size_t size) {
    uint64_t constants = va + 256, shared = (0x400 + k->shared + 255) & ~255ull;
    uint64_t bytes = ((k->bytes < 0x180 ? 0x180 : k->bytes) + 255) & ~255ull;
    memset(at, 0, 768);
    bits(at, 133, 128, 0x3f); bits(at, 134, 134, 1); bits(at, 189, 189, 1); bits(at, 191, 191, 1);
    bits(at, 287, 256, entry >> 8); bits(at, 366, 366, 1); bits(at, 369, 368, 3); bits(at, 378, 378, 1);
    bits(at, 382, 382, 1); bits(at, 415, 384, grid); bits(at, 431, 416, 1); bits(at, 463, 448, 1);
    bits(at, 561, 544, shared); bits(at, 568, 562, 0x09); bits(at, 575, 569, 0x11); bits(at, 579, 576, 3);
    bits(at, 583, 580, 2); bits(at, 607, 592, 128); bits(at, 623, 608, 1); bits(at, 639, 624, 1);
    bits(at, 640, 640, 1); bits(at, 656, 648, k->registers); bits(at, 663, 657, 0x09); bits(at, 959, 955, 1);
    bits(at, 983, 960, 0x240); bits(at, 991, 984, k->registers); bits(at, 1000, 992, entry >> 40);
    bits(at, 1009, 1001, ((k->size + 255) & ~255u) >> 8); bits(at, 1023, 1016, 0x75);
    bits(at, 1055, 1024, constants); bits(at, 1072, 1056, constants >> 32); bits(at, 1074, 1074, 1);
    bits(at, 1087, 1075, bytes >> 4); bits(at, 1567, 1536, entry); bits(at, 1584, 1568, entry >> 32);
    uint32_t *c = (uint32_t *)(at + 256);
    c[0] = 128; c[1] = c[2] = 1; c[3] = grid; c[4] = c[5] = 1;
    memcpy(c + 6, &(uint64_t){SHARED_WINDOW}, 8);
    memcpy(c + 8, &(uint64_t){LOCAL_WINDOW}, 8);
    memcpy(c + 10, &(uint64_t){0x00fffdc0}, 8);
    memcpy((char *)c + k->params, params, size);
}

static void then(uint8_t *at, uint64_t next) {
    bits(at, 141, 141, 1); bits(at, 142, 142, 1); bits(at, 511, 480, next >> 8);
}

static void release(uint8_t *at, uint64_t va, uint32_t number) {
    bits(at, 138, 138, 1); bits(at, 369, 368, 1); bits(at, 767, 736, va); bits(at, 775, 768, va >> 32);
    bits(at, 799, 799, 1); bits(at, 831, 800, number);
}

static void copy_bytes(uint64_t to, uint64_t from, uint32_t bytes) {
    uint64_t sem = semaphore_va(&copy);
    uint32_t words[] = {
        header(4, 0x400, 4), from >> 32, from, to >> 32, to, header(4, 0x418, 1), bytes,
        header(4, 0x240, 3), sem >> 32, sem, ++copy.last,
        /* Not pipelined, flush, release of one word, pitch layout on both sides. */
        header(4, 0x300, 1), 2 | 1 << 2 | 1 << 3 | 1 << 7 | 1 << 8,
    };
    submit(&copy, words, sizeof words / 4);
}

struct chain { uint8_t *at; uint64_t va; };
static struct chain place(unsigned slot) {
    return (struct chain){(uint8_t *)compute.shared.cpu + QMD_PLACE + slot * 1536, compute.shared.va + QMD_PLACE + slot * 1536};
}

/* A matrix with one token, then an addition. The second kernel starts after the first one by itself. */
static void build_chain(unsigned slot, uint64_t w) {
    struct chain c = place(slot);
    struct { uint64_t w, x, out; uint32_t rows, columns, tokens; } __attribute__((packed)) m =
        {w, vectors.va, vectors.va + 0x10000, ROWS, COLUMNS, 1};
    struct { uint64_t a, b; uint32_t count; } __attribute__((packed)) a = {vectors.va + 0x10000, vectors.va + 0x20000, ROWS};
    build(c.at, c.va, &K_MATMUL_BF16_B, program[0], ROWS / 8, &m, sizeof m);
    build(c.at + 768, c.va + 768, &K_Q4_F32_ADD_B, program[1], ROWS / 128, &a, sizeof a);
    then(c.at, c.va + 768);
}

/* `after`: the card first ends the chain before it. The next chain of the model needs its result. */
static uint32_t send_chain(unsigned slot, bool after) {
    struct chain c = place(slot);
    release(c.at + 768, semaphore_va(&compute), ++compute.last);
    uint32_t words[] = {header(1, 0x110, 1), 0, header(1, 0x1698, 1), 0x1011, header(1, 0x2b4, 1), c.va >> 8,
                        header(1, 0x2bc, 1), 3};
    unsigned skip = after ? 0 : 2;
    submit(&compute, words + skip, sizeof words / 4 - skip);
    return compute.last;
}

static void set_up(void) {
    open_card();
    NvU32 status = try_queue(&compute, NV2080_ENGINE_TYPE_GRAPHICS, 0xc5c0, 0x40000);
    if (status) die("compute channel: status 0x%x", status);
    for (int i = 2; ; i++) {
        status = try_queue(&copy, NV2080_ENGINE_TYPE_COPY(i), 0xc5b5, 0x40000);
        if (!status) break;
        if (i == 4) die("copy channel: status 0x%x", status);
    }
    code = memory(2 << 20, true, "code");
    local = memory(32 << 20, true, "local memory");
    weights = memory((uint64_t)ROWS * COLUMNS * 2, true, "weights");
    vectors = memory(2 << 20, true, "vectors");
    staging = memory(weights.size, false, "staging");
    uint64_t sem = semaphore_va(&compute), window = 0x120000;
    uint32_t start[] = {
        header(1, 0, 1), 0xc5c0, header(1, 0x7b0, 2), LOCAL_WINDOW >> 32, (uint32_t)LOCAL_WINDOW,
        header(1, 0x2a0, 2), SHARED_WINDOW >> 32, (uint32_t)SHARED_WINDOW, header(1, 0x310, 1), 0x0705,
        header(1, 0x790, 2), local.va >> 32, (uint32_t)local.va,
        header(1, 0x2e4, 3), window >> 32, (uint32_t)window, 0xff,
        /* The host releases the semaphore after the engine is idle. */
        header(0, 0x5c, 5), (uint32_t)sem, sem >> 32, 1, 0, 0x01100001,
    };
    compute.last = 1;
    submit(&compute, start, sizeof start / 4);
    wait_for(&compute, 1, "start of the compute queue");
    uint32_t object[] = {header(4, 0, 1), 0xc5b5};
    submit(&copy, object, 2);
    const struct kernel *list[] = {&K_MATMUL_BF16_B, &K_Q4_F32_ADD_B};
    uint64_t end = 0;
    for (int i = 0; i < 2; i++) {
        memcpy((char *)staging.cpu + end, list[i]->code, list[i]->size);
        program[i] = code.va + end;
        end = (end + list[i]->size + 0xfff) & ~0xfffull;
    }
    copy_bytes(code.va, staging.va, end);
    wait_for(&copy, copy.last, "copy of the code");
}

static float value(unsigned i) { return ((i * 2654435761u >> 20) & 255) / 64.0f - 2.0f; }

static float want[ROWS];

/* The rows of the last chain that agree with the processor. */
static unsigned good_rows(float *worst) {
    float *v = staging.cpu;
    unsigned good = 0;
    memset(v, 0xff, 0x30000);
    copy_bytes(staging.va, vectors.va, 0x30000);
    wait_for(&copy, copy.last, "copy of the result");
    *worst = 0;
    for (unsigned r = 0; r < ROWS; r++) {
        float off = fabsf(v[0x10000 / 4 + r] - want[r]);
        good += off < 0.01f;
        if (!(off <= *worst)) *worst = off;
    }
    return good;
}

static void check(void) {
    uint16_t *w = staging.cpu;
    for (unsigned i = 0; i < ROWS * COLUMNS; i++) {
        float f = value(i);
        uint32_t u;
        memcpy(&u, &f, 4);
        w[i] = u >> 16;
    }
    copy_bytes(weights.va, staging.va, weights.size);
    wait_for(&copy, copy.last, "copy of the weights");
    static float x[COLUMNS];
    for (unsigned i = 0; i < COLUMNS; i++) x[i] = value(i + 77) / 8;
    for (unsigned r = 0; r < ROWS; r++) {
        double sum = 0;
        for (unsigned c = 0; c < COLUMNS; c++) {
            uint32_t u = (uint32_t)w[r * COLUMNS + c] << 16;
            float f;
            memcpy(&f, &u, 4);
            sum += (double)f * x[c];
        }
        want[r] = sum + r;
    }
    float *v = staging.cpu;
    memset(v, 0, 0x30000);
    memcpy(v, x, sizeof x);
    for (unsigned r = 0; r < ROWS; r++) v[0x20000 / 4 + r] = r;
    copy_bytes(vectors.va, staging.va, 0x30000);
    wait_for(&copy, copy.last, "copy of the vectors");
    build_chain(0, weights.va);
    wait_for(&compute, send_chain(0, false), "the first chain");
    float worst;
    unsigned good = good_rows(&worst);
    printf("result: %u of %u rows agree with the processor, largest difference %g\n", good, ROWS, worst);
    if (good != ROWS) exit(1);
}

static int up(const void *a, const void *b) { return (*(float *)a > *(float *)b) - (*(float *)a < *(float *)b); }

/* The median, the limit of 99 percent and the worst. */
static void numbers(const char *what, float *list, unsigned count, const char *unit) {
    if (!count) return;
    qsort(list, count, sizeof *list, up);
    printf("%s %.1f / %.1f / %.1f %s", what, list[count / 2], list[(uint64_t)count * 99 / 100], list[count - 1], unit);
}

/* `ahead`: chains that the card has at a time. 1 is the engine of today: it waits for each one. */
static void run(double seconds, unsigned ahead, bool print) {
    static float waits[4000000], steps[100000];
    static double sent[AHEAD];
    unsigned count = 0, step_count = 0;
    for (unsigned i = 0; i < AHEAD; i++) build_chain(i, weights.va);
    uint32_t first = compute.last;
    double begin = now(), step = begin, end = begin + seconds;
    while (now() < end && count < 4000000) {
        while (compute.last - (first + count) < ahead) {
            unsigned slot = (compute.last - first) % AHEAD;
            sent[slot] = now();
            send_chain(slot, ahead > 1);
        }
        wait_for(&compute, first + count + 1, "a chain");
        double at = now();
        waits[count] = (at - sent[count % AHEAD]) * 1e6;
        if (++count % CHAINS_OF_A_STEP == 0) {
            steps[step_count++] = (at - step) * 1e3;
            step = at;
        }
    }
    double time = now() - begin;
    wait_for(&compute, compute.last, "the last chain");
    if (!print) return;
    printf("model: %.0f chains per second, ", count / time);
    numbers("wait", waits, count, "us");
    printf(", ");
    numbers("step", steps, step_count, "ms");
    printf("\n");
}

/* A chain reads a matrix that is not there. The card must stop this queue and nothing else. */
static void broken(void) {
    const volatile NvNotification *error = compute.errors.cpu;
    build_chain(0, 0x1000000000ull);
    double begin = now();
    uint32_t number = send_chain(0, false);
    while (!error->status && now() < begin + 5) sched_yield();
    printf("broken chain: error %u, status 0x%x after %.0f ms, chain %s\n", error->info32, error->status,
           (now() - begin) * 1e3, finished(&compute, number) ? "ended" : "did not end");
}

/* Blocks of the expert cache that the model gives back and takes again. */
static void blocks(void) {
    struct memory list[6];
    int count = 0;
    double begin = now();
    for (; count < 6; count++)
        if (try_memory(&list[count], 256 << 20, true)) break;
    double taken = now();
    for (int i = 0; i < count; i++) give_back(&list[i]);
    if (!count) die("blocks: no card memory");
    printf("blocks: %d of 256 MiB, take %.2f ms each, give back %.2f ms each\n", count, (taken - begin) * 1e3 / count,
           (now() - taken) * 1e3 / count);
}

/* The card reads memory of the processor that it cannot write. A copy goes first, then the kernels read their
 * matrix there, as they would do with an expert that is not in the memory of the card. */
static void window(void) {
    enum { COPIES = 4 };
    size_t size = COPIES * weights.size;
    char *data = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (data == MAP_FAILED) die("window: %s", strerror(errno));
    copy_bytes(staging.va, weights.va, weights.size);
    wait_for(&copy, copy.last, "copy of the weights back");
    for (int i = 0; i < COPIES; i++) memcpy(data + i * weights.size, staging.cpu, weights.size);
    struct memory m = {.handle = next_handle++, .size = size};
    nv_ioctl_nvos02_parameters_with_fd p = {.fd = -1, .params = {
        .hRoot = client, .hObjectParent = device, .hObjectNew = m.handle, .hClass = NV01_MEMORY_SYSTEM_OS_DESCRIPTOR,
        .pMemory = (NvP64)data, .limit = size - 1,
        .flags = DRF_DEF(OS02, _FLAGS, _PHYSICALITY, _NONCONTIGUOUS) | DRF_DEF(OS02, _FLAGS, _COHERENCY, _CACHED)
            | DRF_DEF(OS02, _FLAGS, _MAPPING, _NO_MAP) | DRF_DEF(OS02, _FLAGS, _ALLOC_DEVICE_READ_ONLY, _YES)}};
    int fd = card_file();
    rm(fd, NV_ESC_RM_ALLOC_MEMORY, &p, sizeof p, "window");
    if (p.params.status) die("window: status 0x%x", p.params.status);
    NvU32 status = card_map(&m, true);
    if (status) die("window for the card: status 0x%x", status);
    struct memory to = memory(size, true, "copy of the window");
    double begin = now();
    copy_bytes(to.va, m.va, size);
    wait_for(&copy, copy.last, "copy out of the window");
    double time = now() - begin;
    copy_bytes(staging.va, to.va + size - staging.size, staging.size);
    wait_for(&copy, copy.last, "copy back");
    bool same = !memcmp(staging.cpu, data + size - staging.size, staging.size);
    printf("window: copy %.1f GB/s, content %s, ", size / time / 1e9, same ? "right" : "WRONG");
    begin = now();
    for (int i = 0; i < COPIES; i++) {
        build_chain(0, m.va + i * weights.size);
        wait_for(&compute, send_chain(0, false), "a chain through the window");
    }
    time = now() - begin;
    unsigned good = good_rows(&(float){0});
    printf("kernels %.1f GB/s, %u of %u rows agree\n", size / time / 1e9, good, ROWS);
    if (!same || good != ROWS) exit(1);
}

int main(int count, char **argument) {
    double seconds = 4;
    unsigned ahead = 1, level = 0, slice = 0;
    bool more = false, breaks = false;
    if (count % 2 == 0) die("each option needs a value");
    for (int i = 1; i + 1 < count; i += 2) {
        double v = atof(argument[i + 1]);
        if (!strcmp(argument[i], "--seconds")) seconds = v;
        else if (!strcmp(argument[i], "--ahead")) ahead = v;
        else if (!strcmp(argument[i], "--level")) level = v;
        else if (!strcmp(argument[i], "--slice")) slice = v;
        else if (!strcmp(argument[i], "--more")) more = v;
        else if (!strcmp(argument[i], "--broken")) breaks = v;
        else die("unknown option %s", argument[i]);
    }
    if (ahead < 1 || ahead > AHEAD) die("--ahead 1 to %d", AHEAD);
    setvbuf(stdout, NULL, _IOLBF, 0);
    set_up();
    if (level) {
        NVA06C_CTRL_SET_INTERLEAVE_LEVEL_PARAMS p = {.tsgInterleaveLevel = level};
        printf("interleave level %u: status 0x%x\n", level,
               try_control(compute.group, NVA06C_CTRL_CMD_SET_INTERLEAVE_LEVEL, &p, sizeof p));
    }
    if (slice) {
        NVA06C_CTRL_SET_TIMESLICE_PARAMS p = {.timesliceUs = slice};
        printf("time slice %u us: status 0x%x\n", slice,
               try_control(compute.group, NVA06C_CTRL_CMD_SET_TIMESLICE, &p, sizeof p));
    }
    check();
    if (more) {
        window();
        blocks();
    }
    run(1, 1, false);
    puts("go");
    if (breaks) broken();
    else run(seconds, ahead, true);
}
