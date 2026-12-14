// Driver-free checks for the explicit guest test layer.
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include "queue_layer.c"
#include "queue_sample.h"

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
    assert(!unlink(name));
    puts("PASS queue dispatch, driver errors and idle control");
}
