/*
 * Sends a request of this guest to the desktop: open a link, show a message.
 * `crates/cranos-runtime/src/guest_request.rs` holds the format and reads the frame.
 *
 * The frame uses the hypercall of the clipboard. A desktop stops a guest that uses an unknown
 * hypercall number, so a new image must not try a new number on an older desktop. An older desktop
 * reads the frame as a broken bundle and answers with CRANOS_ANSWER_UNKNOWN.
 */
#ifndef CRANOS_GUEST_REQUEST_H
#define CRANOS_GUEST_REQUEST_H

#include <stdint.h>
#include <string.h>

#define CRANOS_HC_REQUEST 0xc4a0001cULL
#define CRANOS_REQUEST_MAX (48u * 1024u)
#define CRANOS_REQUEST_LINK 1
#define CRANOS_REQUEST_NOTICE 2
#define CRANOS_REQUEST_NOTICE_BACK 3
#define CRANOS_REQUEST_NOTICE_ASK 4
#define CRANOS_FIELD_ADDRESS 1
#define CRANOS_FIELD_LAUNCH 2
#define CRANOS_FIELD_TITLE 3
#define CRANOS_FIELD_TEXT 4
#define CRANOS_FIELD_PICTURE 5
#define CRANOS_ANSWER_TAKEN 1ULL
#define CRANOS_ANSWER_NOT_ALLOWED 2ULL
#define CRANOS_ANSWER_TOO_MANY 3ULL
#define CRANOS_ANSWER_UNKNOWN UINT64_MAX

struct cranos_request {
    size_t len;
    unsigned char bytes[CRANOS_REQUEST_MAX] __attribute__((aligned(4096)));
};

static inline void cranos_put16(unsigned char *p, size_t v) {
    p[0] = (unsigned char)v;
    p[1] = (unsigned char)(v >> 8);
}

static inline void cranos_put32(unsigned char *p, size_t v) {
    cranos_put16(p, v & 0xffff);
    cranos_put16(p + 2, v >> 16);
}

static inline void cranos_request_begin(struct cranos_request *r, unsigned kind, uint32_t number) {
    /* This also creates every page that the host reads. */
    memset(r, 0, sizeof(*r));
    memcpy(r->bytes, "GRQ1", 4);
    cranos_put16(r->bytes + 4, 1);
    cranos_put16(r->bytes + 6, kind);
    cranos_put32(r->bytes + 8, number);
    r->len = 16;
}

/* Returns 0, or -1 when the frame has no room. */
static inline int cranos_request_field(struct cranos_request *r, unsigned tag, const void *data, size_t len) {
    if (len > 0xffff || len + 4 > sizeof(r->bytes) - r->len) return -1;
    cranos_put16(r->bytes + r->len, tag);
    cranos_put16(r->bytes + r->len + 2, len);
    if (len) memcpy(r->bytes + r->len + 4, data, len);
    r->len += len + 4;
    cranos_put32(r->bytes + 12, r->len - 16);
    return 0;
}

#ifdef CRANOS_REQUEST_TEST
static uint64_t cranos_request_send(struct cranos_request *r);
#elif defined(__x86_64__)
static inline uint64_t cranos_request_send(struct cranos_request *r) {
    uint64_t op = CRANOS_HC_REQUEST;
    __asm__ volatile("vmmcall" : "+a"(op) : "b"(r->bytes), "c"((uint64_t)r->len), "d"(0ULL) : "memory");
    return op;
}
#else
static inline uint64_t cranos_request_send(struct cranos_request *r) {
    (void)r;
    return CRANOS_ANSWER_UNKNOWN;
}
#endif

#endif /* CRANOS_GUEST_REQUEST_H */
