#define ZYGOTE_HOST_TEST 1
#include <assert.h>
#include "cranos_zygote.c"

static void append_str(uint8_t *dst, size_t *pos, const char *s) {
    uint16_t n = (uint16_t)strlen(s);
    wr_u16(dst + *pos, n);
    *pos += 2;
    memcpy(dst + *pos, s, n);
    *pos += n;
}

int main(void) {
    uint8_t frame[512];
    memset(frame, 0, sizeof(frame));
    size_t pay = 0;
    uint8_t *p = frame + ZYGOTE_HEADER_BYTES;
    append_str(p, &pay, "chrome");
    append_str(p, &pay, "chrome");
    append_str(p, &pay, "steamwin:cow,ntfs2:rw");
    append_str(p, &pay, "/grants/1/doc.pdf");
    wr_u32(p + pay, 2048U);
    pay += 4;

    wr_u32(frame + 0, ZYGOTE_MAGIC);
    wr_u16(frame + 4, CMD_SPAWN);
    wr_u16(frame + 6, (uint16_t)pay);
    wr_u32(frame + 8, 9U);
    wr_u32(frame + 12, SPAWN_FLAG_WAYLAND | SPAWN_FLAG_VENUS);
    wr_u64(frame + 16, 42ULL);

    struct zygote_spawn_req req;
    assert(decode_spawn_req(frame, ZYGOTE_HEADER_BYTES + pay, &req) == 0);
    assert(req.app_id == 9U);
    assert(req.surface_id == 42ULL);
    assert(req.flags == (SPAWN_FLAG_WAYLAND | SPAWN_FLAG_VENUS));
    assert(req.mem_limit_mib == 2048U);
    assert(strcmp(req.program, "chrome") == 0);
    assert(strcmp(req.home_subpath, "chrome") == 0);
    assert(strcmp(req.mounts_csv, "steamwin:cow,ntfs2:rw") == 0);
    assert(strcmp(req.open_file, "/grants/1/doc.pdf") == 0);
    assert(req.wine_exe[0] == '\0');

    /* Extended Wine spawn with separate exe/workdir/args + document */
    pay = 0;
    append_str(p, &pay, "wine");
    append_str(p, &pay, "");
    append_str(p, &pay, "winapp:cow");
    append_str(p, &pay, "/grants/2/notes.txt");
    wr_u32(p + pay, 1024U);
    pay += 4;
    append_str(p, &pay, "/host/winapp/Editor.exe");
    append_str(p, &pay, "/host/winapp");
    append_str(p, &pay, "--fast");
    wr_u16(frame + 6, (uint16_t)pay);
    assert(decode_spawn_req(frame, ZYGOTE_HEADER_BYTES + pay, &req) == 0);
    assert(strcmp(req.program, "wine") == 0);
    assert(strcmp(req.open_file, "/grants/2/notes.txt") == 0);
    assert(strcmp(req.wine_exe, "/host/winapp/Editor.exe") == 0);
    assert(strcmp(req.wine_workdir, "/host/winapp") == 0);
    assert(strcmp(req.wine_args, "--fast") == 0);

    /* Reject traversal program name */
    pay = 0;
    append_str(p, &pay, "../sh");
    append_str(p, &pay, "");
    append_str(p, &pay, "");
    append_str(p, &pay, "");
    wr_u32(p + pay, 512U);
    pay += 4;
    wr_u16(frame + 6, (uint16_t)pay);
    assert(decode_spawn_req(frame, ZYGOTE_HEADER_BYTES + pay, &req) == -EINVAL);

    /* Verify event encoding */
    uint8_t ev[64];
    size_t elen = encode_event_frame(ev, sizeof(ev), EVT_SPAWNED, 9U, 555ULL, 14200U, NULL);
    assert(elen == ZYGOTE_HEADER_BYTES);
    assert(rd_u32(ev + 0) == ZYGOTE_MAGIC);
    assert(rd_u16(ev + 4) == EVT_SPAWNED);
    assert(rd_u32(ev + 8) == 9U);
    assert(rd_u32(ev + 12) == 14200U);
    assert(rd_u64(ev + 16) == 555ULL);

    printf("test_zygote: all protocol & validation assertions passed\n");
    return 0;
}
