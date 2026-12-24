/*
 * The start data of a program that starts from the stored container of its image.
 *
 * `cranos_snap_wait` takes these items after the wake and before the program starts. An item is a
 * file for `open_dir`. The item `@start` has values for the environment, each one as `NAME=value` and
 * a zero byte. `start_items.rs` in cranos-runtime is the side of the desktop.
 */
#ifndef CRANOS_START_ITEMS_H
#define CRANOS_START_ITEMS_H

#include "open_inbox.h"

#define CRANOS_INBOX_START 8ULL
#define CRANOS_START_MAX_ITEMS 8
#define CRANOS_START_MAX_VALUES 65536
/* The wake helper sets this bit in the `flags` of its page. */
#define CRANOS_PAGE_TAKES_ITEMS 1U

static inline int cranos_start_name(const char *name, size_t len) {
    if (len < 8 || (strncmp(name, "CRANOS_", 7) && strncmp(name, "CRANVR_", 7))) return 0;
    return strspn(name, "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == len;
}

/* Sets each value. Returns 0 for a damaged block. */
static inline int cranos_start_values(char *block, size_t len) {
    char *end = block + len;
    if (len == 0 || end[-1]) return 0;
    for (char *entry = block; entry < end; entry += strlen(entry) + 1) {
        char *value = strchr(entry, '=');
        if (!value || !cranos_start_name(entry, (size_t)(value - entry))) return 0;
        *value++ = '\0';
        if (setenv(entry, value, 1) != 0) return 0;
        entry = value;
    }
    return 1;
}

/* Takes all start items. Returns 0 when one of them is lost. The program must not start then. */
static inline int cranos_take_start_items(cranos_inbox_call call, const char *open_dir) {
    for (int i = 0; i < CRANOS_START_MAX_ITEMS; i++) {
        char name[CRANOS_INBOX_MAX_NAME + 1], path[512];
        for (size_t at = 0; at < sizeof(name); at++) ((volatile char *)name)[at] = 0;
        uint64_t info = call(CRANOS_HC_INBOX_POLL, (uintptr_t)name, sizeof(name), CRANOS_INBOX_START);
        if (!info) return 1;
        uint64_t total = info >> 32, len = info & 0xffffffffULL;
        if (info == UINT64_MAX || len > CRANOS_INBOX_MAX_NAME) return 0;
        name[len] = '\0';
        if (strcmp(name, "@start")) {
            /* An empty file is no error. */
            if (!cranos_inbox_save(call, name, total, open_dir, path, sizeof(path))) return 0;
            continue;
        }
        char *block = total <= CRANOS_START_MAX_VALUES ? malloc(total + 1) : NULL;
        int ok = block && cranos_inbox_read(call, total, -1, block) == 0 && cranos_start_values(block, total);
        free(block);
        if (!ok) return 0;
    }
    return 0;
}

#endif /* CRANOS_START_ITEMS_H */
