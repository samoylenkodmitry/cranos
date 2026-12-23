/*
 * Test driver for `cranos_init.c` (#252 Phase 1).
 *
 * Exposes `cranos_init.c`'s eligibility decision, home/bookmark seeding, and X11 keep-alive
 * supervisor against isolated temp directories so `test_launch.py` can execute the exact same
 * behavioral parity suite against both `launch.sh`/`session.sh` and `cranos_init`.
 */
#define CRANOS_INIT_TEST 1
#include "cranos_init.c"

#include <assert.h>

static void run_self_tests(void) {
    /* 1. Mount CSV parser parity with launch.sh regex. */
    struct mount_spec specs[MAX_MOUNTS];
    assert(parse_mounts_csv(NULL, specs, MAX_MOUNTS) == 0);
    assert(parse_mounts_csv("", specs, MAX_MOUNTS) == 0);
    assert(parse_mounts_csv("alpha:ro,beta_2:rw,gam-ma:cow", specs, MAX_MOUNTS) == 3);
    assert(strcmp(specs[0].alias, "alpha") == 0 && specs[0].rw == 0 && specs[0].cow == 0);
    assert(strcmp(specs[1].alias, "beta_2") == 0 && specs[1].rw == 1 && specs[1].cow == 0);
    assert(strcmp(specs[2].alias, "gam-ma") == 0 && specs[2].rw == 0 && specs[2].cow == 1);
    assert(parse_mounts_csv("alpha:ro,", specs, MAX_MOUNTS) == 1);
    assert(parse_mounts_csv(",alpha:ro,,beta:rw", specs, MAX_MOUNTS) == 2);
    assert(parse_mounts_csv("badmode:exec", specs, MAX_MOUNTS) == -1);
    assert(parse_mounts_csv("alpha:ro:extra", specs, MAX_MOUNTS) == -1);
    assert(parse_mounts_csv("../escape:ro", specs, MAX_MOUNTS) == -1);
    assert(parse_mounts_csv("-dashstart:ro", specs, MAX_MOUNTS) == -1);
    assert(parse_mounts_csv("no_colon", specs, MAX_MOUNTS) == -1);
    assert(parse_mounts_csv("a12345678901234567890123456789012:ro", specs, MAX_MOUNTS) == -1); /* 33 chars */
    assert(parse_mounts_csv("a1234567890123456789012345678901:ro", specs, MAX_MOUNTS) == 1);   /* 32 chars */

    /* 2. Strict non-negative decimal parser for ctl FIFO indices. */
    long v = -1;
    assert(parse_nonneg_decimal("0", &v) == 0 && v == 0);
    assert(parse_nonneg_decimal("12", &v) == 0 && v == 12);
    assert(parse_nonneg_decimal("", &v) == -1);
    assert(parse_nonneg_decimal(" 1", &v) == -1);
    assert(parse_nonneg_decimal("+1", &v) == -1);
    assert(parse_nonneg_decimal("-1", &v) == -1);
    assert(parse_nonneg_decimal("1a", &v) == -1);

    /* 3. Program name validation matches launch.sh regex. */
    assert(valid_prog_name("zygote") == 1);
    assert(valid_prog_name("app_ga-1") == 1);
    assert(valid_prog_name("") == 0);
    assert(valid_prog_name("-bad") == 0);
    assert(valid_prog_name("../bad") == 0);
    assert(valid_prog_name("has.dot") == 0);

    printf("TEST_CRANOS_INIT_SELF_OK\n");
}

static int run_check_elig_cli(const char *mnt_dir, const char *prog) {
    struct cranos_init_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mnt_dir = mnt_dir;
    cfg.check_fuse_dev = 0;

    struct mount_spec mounts[MAX_MOUNTS];
    int mcnt = 0;
    int need_scoped = 0;
    enum init_elig elig = check_hot_path_eligibility(&cfg, prog, mounts, &mcnt, &need_scoped);
    const char *label = "UNKNOWN";
    switch (elig) {
        case ELIG_NATIVE: label = "NATIVE"; break;
        case ELIG_FALLBACK_SHELL: label = "FALLBACK"; break;
        case ELIG_BAD_ARG: label = "BAD_ARG"; break;
        case ELIG_BAD_MOUNT: label = "BAD_MOUNT"; break;
    }
    printf("ELIG=%s NEED_SCOPED=%d MOUNTS=%d\n", label, need_scoped, mcnt);
    return (int)elig;
}

static int run_seed_home_cli(const char *home_dir, const char *host_dir) {
    struct cranos_init_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.home_dir = home_dir;
    cfg.host_dir = host_dir;
    cfg.drop_privs = 0;

    struct mount_spec mounts[MAX_MOUNTS];
    int mcnt = parse_mounts_csv(getenv("CRANOS_MOUNTS"), mounts, MAX_MOUNTS);
    if (mcnt < 0) return 79;
    seed_home_and_bookmarks(&cfg, mounts, mcnt);
    return 0;
}

static int run_session_cli(const char *td, const char *prog) {
    char sock[320], ctl[320], fp[320], out[320], xpid[320], apid[320], mode[320];
    char xvfb[320], x11[320];
    snprintf(sock, sizeof(sock), "%s/Xvfb.socket", td);
    snprintf(ctl, sizeof(ctl), "%s/cranos-ctl.fifo", td);
    snprintf(fp, sizeof(fp), "%s/cranos-first-present", td);
    snprintf(out, sizeof(out), "%s/output", td);
    snprintf(xpid, sizeof(xpid), "%s/cranos-x11.pid", td);
    snprintf(apid, sizeof(apid), "%s/cranos-app.pid", td);
    snprintf(mode, sizeof(mode), "%s/cranos-init.mode", td);
    snprintf(xvfb, sizeof(xvfb), "%s/Xvfb", td);
    snprintf(x11, sizeof(x11), "%s/x11", td);

    struct cranos_init_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mnt_dir = td;
    cfg.tmp_dir = td;
    cfg.run_dir = td;
    cfg.home_dir = td;
    cfg.x11_sock_path = sock;
    cfg.ctl_fifo_path = ctl;
    cfg.first_present_path = fp;
    cfg.output_path = out;
    cfg.x11_pid_path = xpid;
    cfg.app_pid_path = apid;
    cfg.mode_marker_path = mode;
    cfg.xvfb_bin = xvfb;
    cfg.x11_bin = x11;
    cfg.bash_bin = "/bin/bash";
    cfg.drop_privs = 0;
    cfg.check_fuse_dev = 0;

    return run_native_x11_session(&cfg, prog);
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        run_self_tests();
        return 0;
    }
    if (argc == 4 && strcmp(argv[1], "--check-elig") == 0) {
        return run_check_elig_cli(argv[2], argv[3]);
    }
    if (argc == 4 && strcmp(argv[1], "--seed-home") == 0) {
        return run_seed_home_cli(argv[2], argv[3]);
    }
    if (argc == 4 && strcmp(argv[1], "--session") == 0) {
        return run_session_cli(argv[2], argv[3]);
    }
    fprintf(stderr, "usage: test_cranos_init --self-test | --check-elig <mnt> <prog> | --seed-home <home> <host> | --session <td> <prog>\n");
    return 64;
}
