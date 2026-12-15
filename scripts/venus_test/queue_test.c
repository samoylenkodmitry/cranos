// Driver-free checks for the explicit guest test layer.
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include "queue_layer.c"
#include "queue_sample.h"
#include "../linux_app/wl_timing.h"

static void check_samples(const char *name) {
    FILE *f = fopen(name, "w");
    assert(f);
    fputs("VENUS_SUBMIT 9 4 99\nVENUS_SUBMIT 8 1 150\nVENUS_SUBMIT 9 3 100\n", f);
    assert(!fclose(f));
    struct sample sample;
    uint64_t first;
    assert(sample_after(name, &sample, 100, &first) && first == 100);
    assert(sample.calls == 3 && sample.buffers == 8);
    assert(sample_after(name, &sample, 151, &first) && first == 0);
    f = fopen(name, "a");
    assert(f);
    fputs("VENUS_SUBMIT 1 1 15", f);
    assert(!fclose(f) && !sample_client(name, &sample));
}

static void check_trace(const char *name) {
    struct gpu_sample g;
    uint64_t epoch = 1797261060109124640ULL;
    uint64_t ticks[] = {epoch, epoch + 4}, cal[] = {epoch + 12, 130};
    // 8 ns of GPU work, completion at 114, guest poll at 123 and observation at 125.
    assert(split_fence(&g, 105, 125, 117, 123, ticks, cal, 1, 2));
    assert(g.work_ns == 8 && g.post_ns == 11 && g.late_ns == 6 && g.uncertainty_ns == 1);
    assert(split_fence(&g, 105, 125, 109, 123, ticks, cal, 2, 2));
    assert(g.late_ns == 7);
    struct poll_history history = {0};
    record_poll(&history, 110, 112, 113, 1);
    record_poll(&history, 114, 118, 119, 1);
    record_poll(&history, 120, 123, 125, 0);
    finish_sample(&g, &history, 105, 123, 125);
    assert(g.first_ns == 1 && g.polls == 3 && g.call_ns == 4 && g.final_ns == 2);
    assert(g.negative_ns == 2 && g.timer_ns == 9);
    // Both GPU markers may precede the return from QueueSubmit.
    assert(split_fence(&g, 105, 125, 122, 123, ticks, cal, 2, 2));
    finish_sample(&g, &history, 120, 123, 125);
    assert(!g.first_ns && g.post_ns == 5 && !g.negative_ns);
    assert(!split_fence(&g, 116, 125, 117, 123, ticks, cal, 1, 2));
    assert(!split_fence(&g, 105, 111, 107, 110, ticks, cal, 1, 2));
    assert(!split_fence(&g, 105, 125, 117, 123, ticks, cal, 1, 0));
    assert(!split_fence(&g, 105, 125, 117, 123, cal, ticks, 1, 2));
    const struct timing_record trace[] = {
        {10, 111, BUFFER_READY, FINISHED, {0}}, {20, 5, BUFFER_READY, FINISHED, {0}},
        {21, 8, BUFFER_READY, EXPIRED, {0}}, {25, 7, READBACK, FAILED, {0}},
        {25, 1, SUBMISSION, FINISHED, {0}}, {26, 6, FENCE_WAIT, EXPIRED, {0}},
        {32, 2, DISPLAY, FINISHED, {0}}, {40, 222, DISPLAY, FINISHED, {0}},
    };
    int fd = open(name, O_WRONLY | O_TRUNC);
    assert(fd >= 0 && write(fd, trace, sizeof(trace)) == sizeof(trace));
    struct phase_stats stats[PHASES] = {0};
    assert(timing_summary(name, 20, 40, stats));
    assert(stats[BUFFER_READY].count == 2 && stats[BUFFER_READY].expired == 1);
    assert(stats[BUFFER_READY].max_ns == 8 && !stats[BUFFER_READY].failed);
    assert(stats[READBACK].failed == 1 && !stats[READBACK].expired);
    assert(stats[SUBMISSION].max_ns == 1 && stats[SUBMISSION].count == 1);
    assert(stats[FENCE_WAIT].max_ns == 6 && stats[FENCE_WAIT].expired == 1);
    assert(stats[DISPLAY].max_ns == 2);
    assert(write(fd, trace, 1) == 1 && !timing_summary(name, 0, 40, stats));
    assert(!ftruncate(fd, 0) && !timing_summary(name, 0, 40, stats));
    struct timing_record bad = {1, 1, PHASES, FINISHED, {0}};
    assert(pwrite(fd, &bad, sizeof(bad), 0) == sizeof(bad));
    assert(!timing_summary(name, 0, 40, stats));
    assert(!ftruncate(fd, 0) && !ftruncate(fd, MAX_RECORDS * sizeof(bad)));
    assert(!timing_summary(name, 0, 40, stats));
    close(fd);
}

static VkResult result;
static unsigned calls[3];

static VkResult legacy(VkQueue q, uint32_t count, const VkSubmitInfo *ops, VkFence fence) {
    assert(q && count == 2 && ops && !fence);
    ++calls[0];
    return result;
}

static VkResult modern(VkQueue q, uint32_t count, const VkSubmitInfo2 *ops, VkFence fence) {
    assert(q && count == 1 && ops && !fence);
    ++calls[1];
    return result;
}

static VkResult extension(VkQueue q, uint32_t count, const VkSubmitInfo2 *ops, VkFence fence) {
    assert(q && count == 1 && ops && !fence);
    ++calls[2];
    return result;
}

int main(void) {
    destroy_instance(VK_NULL_HANDLE, NULL);
    destroy_device(VK_NULL_HANDLE, NULL);
    char name[] = "/tmp/venus-queue-test.XXXXXX";
    int file = mkstemp(name);
    assert(file >= 0);
    int saved = dup(STDERR_FILENO);
    assert(saved >= 0 && dup2(file, STDERR_FILENO) >= 0);
    close(file);
    struct dispatch a = {.submit = legacy, .submit2 = modern, .submit2_khr = extension, .hardware = 1};
    struct dispatch b = {.submit = legacy};
    void *key_a = &a, *key_b = &b;
    install(&a, &key_a);
    install(&b, &key_b);
    void *queue_key = key_a;
    VkQueue q = (VkQueue)&queue_key;
    const VkSubmitInfo batches[] = {{.commandBufferCount = 2}, {.commandBufferCount = 3}};
    VkSubmitInfo2 op = {0};
    assert(submit(q, 2, batches, NULL) == VK_SUCCESS);
    assert(submit((VkQueue)&key_b, 2, batches, NULL) == VK_SUCCESS);
    assert(submit2(q, 1, &op, NULL) == VK_SUCCESS);
    struct sample start, idle, end;
    assert(sample_client(name, &start) && start.calls == 1 && start.buffers == 5);
    result = VK_ERROR_DEVICE_LOST;
    op.commandBufferInfoCount = 6;
    assert(submit2_khr(q, 1, &op, NULL) == result);
    assert(submit(q, 2, batches, NULL) == result);
    assert(sample_client(name, &idle) && !scroll_activity(start, idle, idle));
    result = VK_SUCCESS;
    assert(submit2(q, 1, &op, NULL) == VK_SUCCESS);
    assert(submit2_khr(q, 1, &op, NULL) == VK_SUCCESS);
    assert(sample_client(name, &end) && scroll_activity(start, idle, end));
    // A broken log must not change driver results or resume with a gap.
    assert(!close(STDERR_FILENO));
    errno = 0;
    assert(submit2(q, 1, &op, NULL) == VK_SUCCESS);
    assert(!errno);
    int append = open(name, O_WRONLY | O_APPEND);
    assert(append == STDERR_FILENO);
    record(2);
    struct sample final;
    assert(sample_client(name, &final) && final.calls == end.calls);
    assert(dup2(saved, STDERR_FILENO) >= 0);
    close(saved);
    assert(idle.calls == 1 && idle.buffers == 5);
    assert(end.calls == 3 && end.buffers == 17);
    assert(calls[0] == 3 && calls[1] == 3 && calls[2] == 2);
    assert(!scroll_activity(start, (struct sample){2, 11}, end));
    assert(!scroll_activity(start, end, idle));
    assert(!intercept("vkQueueSubmit2KHR", NULL));
    assert(lookup(&key_a, 1) == &a && !lookup(&key_a, 0));
    assert(lookup(&key_b, 1) == &b && !tables);
    check_samples(name);
    check_trace(name);
    assert(!unlink(name));
    puts("PASS queue dispatch, driver errors and idle control");
}
