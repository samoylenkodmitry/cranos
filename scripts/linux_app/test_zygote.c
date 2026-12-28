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

int main(int argc, char **argv) {
    if (argc == 4 && strcmp(argv[1], "--spawn-open") == 0) {
        const char *tmp_dir = argv[2];
        const char *grants_dir = argv[3];
        const char *raw = getenv("CRANOS_OPEN_FILE");
        char staged[512];
        staged[0] = '\0';
        if (raw && raw[0]) {
            int rc = stage_zygote_open_file(raw, grants_dir, tmp_dir, 0, staged, sizeof(staged));
            if (rc < 0) return 1;
        }
        printf("STAGED=%s\n", staged[0] ? staged : "UNSET");
        return 0;
    }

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

    /* Open-file staging parity (including same-basename atomic replace) */
    char td_tmpl[] = "/tmp/cranos-zygote-open-XXXXXX";
    char *td = mkdtemp(td_tmpl);
    assert(td != NULL);

    char grants[256], tmpdir[256], d1[256], d2[256], probe[384], out[512];
    snprintf(grants, sizeof(grants), "%s/grants", td);
    snprintf(tmpdir, sizeof(tmpdir), "%s/tmp", td);
    snprintf(d1, sizeof(d1), "%s/d1", td);
    snprintf(d2, sizeof(d2), "%s/d2", td);
    assert(mkdir(grants, 0755) == 0);
    assert(mkdir(tmpdir, 0755) == 0);
    assert(mkdir(d1, 0755) == 0);
    assert(mkdir(d2, 0755) == 0);

    /* /grants file and directory passthrough */
    char gfile[320], gdir[320], glink[320];
    snprintf(gfile, sizeof(gfile), "%s/doc.pdf", grants);
    snprintf(gdir, sizeof(gdir), "%s/folder", grants);
    snprintf(glink, sizeof(glink), "%s/link.pdf", grants);
    int fd = open(gfile, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0 && write(fd, "%PDF", 4) == 4 && close(fd) == 0);
    assert(mkdir(gdir, 0755) == 0);
    assert(symlink(gfile, glink) == 0);

    assert(stage_zygote_open_file(gfile, grants, tmpdir, 0, out, sizeof(out)) == 1);
    /* The next program must not get the link of the one before it. */
    assert(set_open_link("https://example.org/?a=1") == 1);
    assert(strcmp(getenv("CRANOS_OPEN_URL"), "https://example.org/?a=1") == 0);
    assert(set_open_link(gfile) == 0 && getenv("CRANOS_OPEN_URL") == NULL);
    assert(set_open_link("https://a b/") == 0 && set_open_link("") == 0);
    assert(strcmp(out, gfile) == 0);
    assert(stage_zygote_open_file(gdir, grants, tmpdir, 0, out, sizeof(out)) == 1);
    assert(strcmp(out, gdir) == 0);
    assert(stage_zygote_open_file(glink, grants, tmpdir, 0, out, sizeof(out)) == 0);
    assert(out[0] == '\0');
    snprintf(probe, sizeof(probe), "%s/sub/../nope.pdf", grants);
    assert(stage_zygote_open_file(probe, grants, tmpdir, 0, out, sizeof(out)) == 0);

    /* Unsafe basenames & symlinks outside /grants rejected */
    char bad_space[320], bad_dot[320], bad_link[320];
    snprintf(bad_space, sizeof(bad_space), "%s/bad space.txt", d1);
    fd = open(bad_space, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0 && write(fd, "x", 1) == 1 && close(fd) == 0);
    assert(stage_zygote_open_file(bad_space, grants, tmpdir, 0, out, sizeof(out)) == 0);

    snprintf(bad_dot, sizeof(bad_dot), "%s/.hidden", d1);
    fd = open(bad_dot, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0 && write(fd, "x", 1) == 1 && close(fd) == 0);
    assert(stage_zygote_open_file(bad_dot, grants, tmpdir, 0, out, sizeof(out)) == 0);

    /* Same-basename second open preserves open fd inode while updating path atomically */
    char f1[320], f2[320];
    snprintf(f1, sizeof(f1), "%s/report.txt", d1);
    snprintf(f2, sizeof(f2), "%s/report.txt", d2);
    fd = open(f1, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0 && write(fd, "first-body", 10) == 10 && close(fd) == 0);
    fd = open(f2, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0 && write(fd, "second-body", 11) == 11 && close(fd) == 0);
    snprintf(bad_link, sizeof(bad_link), "%s/sym.txt", d1);
    assert(symlink(f1, bad_link) == 0);
    assert(stage_zygote_open_file(bad_link, grants, tmpdir, 0, out, sizeof(out)) == 0);

    assert(stage_zygote_open_file(f1, grants, tmpdir, 0, out, sizeof(out)) == 1);
    char staged_expect[384];
    snprintf(staged_expect, sizeof(staged_expect), "%s/open/report.txt", tmpdir);
    assert(strcmp(out, staged_expect) == 0);
    struct stat st1, st2;
    assert(stat(out, &st1) == 0 && (st1.st_mode & 0777) == 0444);
    int held_fd = open(out, O_RDONLY);
    assert(held_fd >= 0);

    assert(stage_zygote_open_file(f2, grants, tmpdir, 0, out, sizeof(out)) == 1);
    assert(strcmp(out, staged_expect) == 0);
    assert(stat(out, &st2) == 0 && (st2.st_mode & 0777) == 0444 && st2.st_ino != st1.st_ino);

    char rbuf[32];
    ssize_t rn1 = read(held_fd, rbuf, sizeof(rbuf));
    assert(rn1 == 10 && memcmp(rbuf, "first-body", 10) == 0);
    close(held_fd);

    int new_fd = open(out, O_RDONLY);
    assert(new_fd >= 0);
    ssize_t rn2 = read(new_fd, rbuf, sizeof(rbuf));
    assert(rn2 == 11 && memcmp(rbuf, "second-body", 11) == 0);
    close(new_fd);

    /* Symlinked <tmp>/open directory must fail closed with -1 */
    char bad_tmp[256], bad_open[320];
    snprintf(bad_tmp, sizeof(bad_tmp), "%s/badtmp", td);
    snprintf(bad_open, sizeof(bad_open), "%s/open", bad_tmp);
    assert(mkdir(bad_tmp, 0755) == 0);
    assert(symlink(d2, bad_open) == 0);
    assert(stage_zygote_open_file(f1, grants, bad_tmp, 0, out, sizeof(out)) == -1);
    (void)unlink(bad_open);
    (void)rmdir(bad_tmp);

    /* Verify apply_child_cgroup_in_root writes hard memory.max for 64..=8192 MiB and leaves
     * out-of-range limits untouched (mimicking kernel cgroup2 pseudo-files). */
    char cg_root[256];
    snprintf(cg_root, sizeof(cg_root), "%s/cg", td);
    assert(mkdir(cg_root, 0755) == 0);
    struct {
        uint32_t app_id;
        uint32_t limit_mib;
        const char *expect_max;
    } cg_cases[] = {
        {77U, 1024U, "1073741824\n"},
        {78U, 64U, "67108864\n"},
        {79U, 8192U, "8589934592\n"},
        {80U, 0U, "max\n"},
        {81U, 63U, "max\n"},
        {82U, 8193U, "max\n"},
    };
    char cg_dir[300], cg_out[300], cg_file[340], cg_buf[64];
    for (size_t i = 0; i < sizeof(cg_cases) / sizeof(cg_cases[0]); i++) {
        uint32_t aid = cg_cases[i].app_id;
        snprintf(cg_dir, sizeof(cg_dir), "%s/app-%u", cg_root, aid);
        assert(mkdir(cg_dir, 0755) == 0);
        const char *stubs[][2] = {
            {"memory.max", "max\n"},
            {"pids.max", "max\n"},
            {"cgroup.procs", ""},
        };
        for (size_t j = 0; j < 3; j++) {
            snprintf(cg_file, sizeof(cg_file), "%s/%s", cg_dir, stubs[j][0]);
            int sfd = open(cg_file, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            assert(sfd >= 0);
            size_t slen = strlen(stubs[j][1]);
            assert(slen == 0 || write(sfd, stubs[j][1], slen) == (ssize_t)slen);
            assert(close(sfd) == 0);
        }
        apply_child_cgroup_in_root(cg_root, aid, cg_cases[i].limit_mib, cg_out, sizeof(cg_out));
        assert(strcmp(cg_out, cg_dir) == 0);

        snprintf(cg_file, sizeof(cg_file), "%s/memory.max", cg_dir);
        int rfd = open(cg_file, O_RDONLY);
        assert(rfd >= 0);
        ssize_t rn = read(rfd, cg_buf, sizeof(cg_buf) - 1);
        close(rfd);
        assert(rn > 0);
        cg_buf[rn] = '\0';
        assert(strcmp(cg_buf, cg_cases[i].expect_max) == 0);

        snprintf(cg_file, sizeof(cg_file), "%s/pids.max", cg_dir);
        rfd = open(cg_file, O_RDONLY);
        assert(rfd >= 0);
        rn = read(rfd, cg_buf, sizeof(cg_buf) - 1);
        close(rfd);
        assert(rn > 0);
        cg_buf[rn] = '\0';
        assert(strcmp(cg_buf, "512\n") == 0);

        for (size_t j = 0; j < 3; j++) {
            snprintf(cg_file, sizeof(cg_file), "%s/%s", cg_dir, stubs[j][0]);
            (void)unlink(cg_file);
        }
        (void)rmdir(cg_dir);
    }
    (void)rmdir(cg_root);

    /* Clean up temporary fixture directory */
    char open_dir[320];
    snprintf(open_dir, sizeof(open_dir), "%s/open", tmpdir);
    (void)unlink(staged_expect);
    (void)rmdir(open_dir);
    (void)unlink(bad_link);
    (void)unlink(bad_space);
    (void)unlink(bad_dot);
    (void)unlink(f1);
    (void)unlink(f2);
    (void)unlink(glink);
    (void)unlink(gfile);
    (void)rmdir(gdir);
    (void)rmdir(grants);
    (void)rmdir(tmpdir);
    (void)rmdir(d1);
    (void)rmdir(d2);
    (void)rmdir(td);

    printf("test_zygote: all protocol & validation assertions passed\n");
    return 0;
}
