#pragma once
/* Shared CLP1 multi-MIME clipboard wire format for wl_headless.c and x11.c.
 * Matches crates/cranos-runtime/src/clipboard.rs byte for byte. */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define HC_CLIPBOARD_PUT  0xc4a0001cULL
#define HC_CLIPBOARD_POLL 0xc4a0001dULL
#define HC_CLIPBOARD_GET  0xc4a0001eULL

#define CLIP_MAX_OFFERINGS 16u
#define CLIP_MAX_MIME      128u
#define CLIP_MAX_BYTES     (4u * 1024u * 1024u)

struct clip_offering {
    char mime[CLIP_MAX_MIME + 1];
    unsigned char *data;
    size_t len;
};

struct clip_bundle {
    unsigned count;
    struct clip_offering items[CLIP_MAX_OFFERINGS];
};

static inline void clip_bundle_clear(struct clip_bundle *b) {
    for (unsigned i = 0; i < b->count && i < CLIP_MAX_OFFERINGS; ++i) {
        free(b->items[i].data);
        b->items[i].data = NULL;
        b->items[i].len = 0;
        b->items[i].mime[0] = '\0';
    }
    b->count = 0;
}

static inline int clip_is_valid_mime(const char *mime) {
    if (!mime || !mime[0])
        return 0;
    size_t n = strlen(mime);
    if (n == 0 || n > CLIP_MAX_MIME)
        return 0;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)mime[i];
        if (c < 0x21 || c > 0x7e)
            return 0;
    }
    /* Skip X11/Wayland meta-targets that are never real data payloads. */
    if (!strcmp(mime, "TARGETS") || !strcmp(mime, "TIMESTAMP") ||
        !strcmp(mime, "SAVE_TARGETS") || !strcmp(mime, "MULTIPLE") ||
        !strcmp(mime, "DELETE"))
        return 0;
    return 1;
}

static inline int clip_bundle_add(struct clip_bundle *b, const char *mime,
                                  const unsigned char *data, size_t len) {
    if (b->count >= CLIP_MAX_OFFERINGS || !clip_is_valid_mime(mime))
        return 0;
    for (unsigned i = 0; i < b->count; ++i) {
        if (!strcmp(b->items[i].mime, mime))
            return 0;
    }
    size_t total = 8;
    for (unsigned i = 0; i < b->count; ++i)
        total += 6 + strlen(b->items[i].mime) + b->items[i].len;
    size_t mlen = strlen(mime);
    if (len > CLIP_MAX_BYTES || total + 6 + mlen + len > CLIP_MAX_BYTES)
        return 0;
    unsigned char *copy = NULL;
    if (len > 0) {
        copy = malloc(len);
        if (!copy)
            return 0;
        memcpy(copy, data, len);
    }
    struct clip_offering *dst = &b->items[b->count++];
    memcpy(dst->mime, mime, mlen + 1);
    dst->data = copy;
    dst->len = len;
    return 1;
}

static inline unsigned char *clip_encode_wire(const struct clip_bundle *b, size_t *out_len) {
    if (!b || b->count == 0 || b->count > CLIP_MAX_OFFERINGS)
        return NULL;
    size_t total = 8;
    for (unsigned i = 0; i < b->count; ++i) {
        size_t mlen = strlen(b->items[i].mime);
        if (mlen == 0 || mlen > CLIP_MAX_MIME)
            return NULL;
        if (b->items[i].len > CLIP_MAX_BYTES || total + 6 + mlen + b->items[i].len > CLIP_MAX_BYTES)
            return NULL;
        total += 6 + mlen + b->items[i].len;
    }
    unsigned char *buf = malloc(total);
    if (!buf)
        return NULL;
    buf[0] = 'C'; buf[1] = 'L'; buf[2] = 'P'; buf[3] = '1';
    buf[4] = (unsigned char)(b->count & 0xffu);
    buf[5] = (unsigned char)((b->count >> 8) & 0xffu);
    buf[6] = 0; buf[7] = 0;
    size_t off = 8;
    for (unsigned i = 0; i < b->count; ++i) {
        uint16_t mlen = (uint16_t)strlen(b->items[i].mime);
        uint32_t dlen = (uint32_t)b->items[i].len;
        buf[off + 0] = (unsigned char)(mlen & 0xffu);
        buf[off + 1] = (unsigned char)((mlen >> 8) & 0xffu);
        buf[off + 2] = (unsigned char)(dlen & 0xffu);
        buf[off + 3] = (unsigned char)((dlen >> 8) & 0xffu);
        buf[off + 4] = (unsigned char)((dlen >> 16) & 0xffu);
        buf[off + 5] = (unsigned char)((dlen >> 24) & 0xffu);
        off += 6;
        memcpy(buf + off, b->items[i].mime, mlen);
        off += mlen;
        if (dlen > 0) {
            memcpy(buf + off, b->items[i].data, dlen);
            off += dlen;
        }
    }
    *out_len = total;
    return buf;
}

static inline int clip_decode_wire(const unsigned char *raw, size_t len, struct clip_bundle *out) {
    clip_bundle_clear(out);
    if (!raw || len < 8 || len > CLIP_MAX_BYTES)
        return -1;
    if (raw[0] != 'C' || raw[1] != 'L' || raw[2] != 'P' || raw[3] != '1')
        return -1;
    uint16_t count = (uint16_t)raw[4] | ((uint16_t)raw[5] << 8);
    uint16_t reserved = (uint16_t)raw[6] | ((uint16_t)raw[7] << 8);
    if (reserved != 0 || count == 0 || count > CLIP_MAX_OFFERINGS)
        return -1;
    size_t off = 8;
    for (unsigned i = 0; i < count; ++i) {
        if (off + 6 > len) {
            clip_bundle_clear(out);
            return -1;
        }
        uint16_t mlen = (uint16_t)raw[off] | ((uint16_t)raw[off + 1] << 8);
        uint32_t dlen = (uint32_t)raw[off + 2] | ((uint32_t)raw[off + 3] << 8) |
                        ((uint32_t)raw[off + 4] << 16) | ((uint32_t)raw[off + 5] << 24);
        off += 6;
        if (mlen == 0 || mlen > CLIP_MAX_MIME || off + mlen > len || dlen > len - (off + mlen)) {
            clip_bundle_clear(out);
            return -1;
        }
        char mime[CLIP_MAX_MIME + 1];
        memcpy(mime, raw + off, mlen);
        mime[mlen] = '\0';
        off += mlen;
        if (!clip_bundle_add(out, mime, raw + off, dlen)) {
            clip_bundle_clear(out);
            return -1;
        }
        off += dlen;
    }
    if (off != len) {
        clip_bundle_clear(out);
        return -1;
    }
    return 0;
}

static inline const struct clip_offering *clip_bundle_find(const struct clip_bundle *b,
                                                           const char *mime) {
    if (!b || !mime)
        return NULL;
    for (unsigned i = 0; i < b->count; ++i) {
        if (!strcmp(b->items[i].mime, mime))
            return &b->items[i];
    }
    /* Friendly alias fallback across standard UTF-8 plain text targets. */
    int want_text = !strcmp(mime, "text/plain;charset=utf-8") ||
                    !strcmp(mime, "text/plain") ||
                    !strcmp(mime, "UTF8_STRING") ||
                    !strcmp(mime, "STRING");
    if (want_text) {
        static const char *const k_text_mimes[] = {
            "text/plain;charset=utf-8", "UTF8_STRING", "text/plain", "STRING"
        };
        for (size_t k = 0; k < sizeof(k_text_mimes) / sizeof(k_text_mimes[0]); ++k) {
            for (unsigned i = 0; i < b->count; ++i) {
                if (!strcmp(b->items[i].mime, k_text_mimes[k]))
                    return &b->items[i];
            }
        }
    }
    return NULL;
}
