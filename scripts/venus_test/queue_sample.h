// Read only the application output redirected by session.sh. The compositor
// runs outside that redirection even when the same loader layer observes it.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct sample {
    uint64_t calls, buffers;
};

static int sample_after(const char *path, struct sample *out, uint64_t since, uint64_t *first) {
    if (first)
        *first = 0;
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    *out = (struct sample){0};
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VENUS_SUBMIT ", 13))
            continue;
        long pid;
        unsigned long long count, when;
        char tail;
        if (sscanf(line + 13, "%ld %llu %llu%c", &pid, &count, &when, &tail) != 4 ||
            tail != '\n' || pid <= 0 || !when || !count || count > UINT32_MAX) {
            fclose(f);
            return 0;
        }
        if (first && when >= since && (!*first || when < *first))
            *first = when;
        ++out->calls;
        out->buffers += count;
    }
    int ok = !ferror(f);
    fclose(f);
    return ok;
}

static int sample_client(const char *path, struct sample *out) {
    return sample_after(path, out, 0, NULL);
}

static int scroll_activity(struct sample start, struct sample idle, struct sample end) {
    if (!start.calls || idle.calls < start.calls || idle.buffers < start.buffers ||
        end.calls <= idle.calls || end.buffers <= idle.buffers)
        return 0;
    return end.buffers - idle.buffers > idle.buffers - start.buffers;
}
