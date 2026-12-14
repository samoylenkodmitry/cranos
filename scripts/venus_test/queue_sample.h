// Read only the application output redirected by session.sh. The compositor
// runs outside that redirection even when the same loader layer observes it.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct sample {
    uint64_t calls, buffers;
};

static int sample_client(const char *path, struct sample *out) {
    FILE *f = fopen(path, "r");
    if (!f)
        return 0;
    *out = (struct sample){0};
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VENUS_SUBMIT ", 13))
            continue;
        long pid;
        unsigned long long count;
        char tail;
        if (sscanf(line + 13, "%ld %llu%c", &pid, &count, &tail) != 3 ||
            tail != '\n' || pid <= 0 || !count || count > UINT32_MAX) {
            fclose(f);
            return 0;
        }
        ++out->calls;
        out->buffers += count;
    }
    int ok = !ferror(f);
    fclose(f);
    return ok;
}

static int scroll_activity(struct sample start, struct sample idle, struct sample end) {
    if (!start.calls || idle.calls < start.calls || idle.buffers < start.buffers ||
        end.calls <= idle.calls || end.buffers <= idle.buffers)
        return 0;
    return end.buffers - idle.buffers > idle.buffers - start.buffers;
}
