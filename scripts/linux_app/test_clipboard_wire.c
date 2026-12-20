#include <assert.h>
#include <stdio.h>
#include "clipboard_wire.h"

int main(void) {
    struct clip_bundle in;
    memset(&in, 0, sizeof(in));

    const unsigned char txt[] = "hello CranOS clipboard";
    const unsigned char html[] = "<b>hello</b>";
    const unsigned char png[] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x7f};

    assert(clip_bundle_add(&in, "text/plain;charset=utf-8", txt, sizeof(txt) - 1));
    assert(clip_bundle_add(&in, "text/html", html, sizeof(html) - 1));
    assert(clip_bundle_add(&in, "image/png", png, sizeof(png)));
    /* Meta-targets and duplicates must be rejected. */
    assert(!clip_bundle_add(&in, "TARGETS", txt, 1));
    assert(!clip_bundle_add(&in, "text/html", html, 1));
    assert(!clip_bundle_add(&in, "invalid mime", txt, 1));
    assert(in.count == 3);

    size_t wire_len = 0;
    unsigned char *wire = clip_encode_wire(&in, &wire_len);
    assert(wire != NULL && wire_len > 8);
    assert(wire[0] == 'C' && wire[1] == 'L' && wire[2] == 'P' && wire[3] == '1');

    struct clip_bundle out;
    memset(&out, 0, sizeof(out));
    assert(clip_decode_wire(wire, wire_len, &out) == 0);
    assert(out.count == 3);

    const struct clip_offering *o_txt = clip_bundle_find(&out, "text/plain");
    assert(o_txt != NULL && o_txt->len == sizeof(txt) - 1);
    assert(memcmp(o_txt->data, txt, o_txt->len) == 0);

    const struct clip_offering *o_png = clip_bundle_find(&out, "image/png");
    assert(o_png != NULL && o_png->len == sizeof(png));
    assert(memcmp(o_png->data, png, o_png->len) == 0);

    /* Truncated or corrupt wire payloads fail closed. */
    assert(clip_decode_wire(wire, wire_len - 1, &out) != 0);
    wire[0] = 'X';
    assert(clip_decode_wire(wire, wire_len, &out) != 0);

    free(wire);
    clip_bundle_clear(&in);
    clip_bundle_clear(&out);
    puts("PASS clipboard_wire CLP1 multi-MIME encode/decode");
    return 0;
}
