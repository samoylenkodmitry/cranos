/*
 * Test driver for `cranos_init.c` (#252).
 *
 * Exposes `cranos_init.c`'s eligibility decision, home/bookmark seeding, `CRANOS_OPEN_FILE`
 * staging, `CRANOS_WEB` net setup, `venus-output`/`--live-session` handoff, and X11/Wayland
 * keep-alive supervisor against isolated temp directories so `test_launch.py` can execute the
 * exact same behavioral parity suite against both `launch.sh`/`session.sh` and `cranos_init`.
 */
#define CRANOS_INIT_TEST 1
/* The test counts the writes. Another program of this computer can write at any time. */
static const char *test_path(const char *name);
#define CRANOS_DISKSTATS_PATH test_path("diskstats")
#define CRANOS_VFS_CHANGES_PATH test_path("vfs-changes")
#define CRANOS_BLOCK_DIR getenv("HOME")
#include "cranos_init.c"

static const char *no_window_path;
#define CRANOS_NO_WINDOW_PATH no_window_path
#include "session_end.h"

#include <assert.h>

static const char *test_path(const char *name) {
    static char path[256];
    snprintf(path, sizeof(path), "%s/%s", getenv("HOME"), name);
    return path;
}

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

    /* 4. Open-file basename validation matches launch.sh regex. */
    assert(cranos_valid_open_basename("_photo.png") == 1);
    assert(cranos_valid_open_basename("-report.pdf") == 1);
    assert(cranos_valid_open_basename("f__DSC1234.jpg") == 1);
    assert(cranos_valid_open_basename(".") == 0);
    assert(cranos_valid_open_basename("..") == 0);
    assert(cranos_valid_open_basename(".hidden") == 0);
    assert(cranos_valid_open_basename("bad space.txt") == 0);
    assert(cranos_valid_open_basename("bad/slash.txt") == 0);
    assert(cranos_valid_open_basename("bad$meta.txt") == 0);
    char ok96[97], bad97[98];
    memset(ok96, 'a', 96);
    ok96[96] = '\0';
    memset(bad97, 'a', 97);
    bad97[97] = '\0';
    assert(cranos_valid_open_basename(ok96) == 1);
    assert(cranos_valid_open_basename(bad97) == 0);

    printf("TEST_CRANOS_INIT_SELF_OK\n");
}

static int run_check_elig_cli(const char *mnt_dir, const char *prog) {
    char net_bin[320], wl_bin[320], render_path[320];
    snprintf(net_bin, sizeof(net_bin), "%s/net", mnt_dir);
    snprintf(wl_bin, sizeof(wl_bin), "%s/wl_headless", mnt_dir);
    snprintf(render_path, sizeof(render_path), "%s/dri/renderD128", mnt_dir);

    struct cranos_init_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mnt_dir = mnt_dir;
    cfg.net_bin = net_bin;
    cfg.wl_headless_bin = wl_bin;
    cfg.dri_render_path = render_path;
    char sound_dir[320];
    snprintf(sound_dir, sizeof(sound_dir), "%s/snd", mnt_dir);
    cfg.sound_dir = sound_dir;
    cfg.check_fuse_dev = 0;
    cfg.check_dri_char_dev = 0;

    struct mount_spec mounts[MAX_MOUNTS];
    int mcnt = 0;
    int need_scoped = 0;
    int use_wayland = 0;
    enum init_elig elig = check_hot_path_eligibility(
        &cfg, prog, mounts, &mcnt, &need_scoped, &use_wayland
    );
    const char *label = "UNKNOWN";
    switch (elig) {
        case ELIG_NATIVE: label = "NATIVE"; break;
        case ELIG_FALLBACK_SHELL: label = "FALLBACK"; break;
        case ELIG_BAD_ARG: label = "BAD_ARG"; break;
        case ELIG_BAD_NET: label = "BAD_NET"; break;
        case ELIG_BAD_MOUNT: label = "BAD_MOUNT"; break;
    }
    printf("ELIG=%s NEED_SCOPED=%d MOUNTS=%d WAYLAND=%d REASON=%s\n", label, need_scoped, mcnt, use_wayland,
           g_shell_reason);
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

static int run_stage_open_cli(const char *tmp_dir, const char *grants_dir) {
    struct cranos_init_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.tmp_dir = tmp_dir;
    cfg.grants_dir = grants_dir;
    cfg.drop_privs = 0;

    int rc = stage_open_file(&cfg);
    if (rc != 0) return 1;
    const char *out = getenv("CRANOS_OPEN_FILE");
    printf("OUT=%s\n", (out && out[0]) ? out : "UNSET");
    return 0;
}

static int run_setup_web_cli(const char *mnt_dir, const char *sys_net_dir, const char *tmp_dir) {
    char net_bin[320], net_ready[320], net_log[320];
    snprintf(net_bin, sizeof(net_bin), "%s/net", mnt_dir);
    snprintf(net_ready, sizeof(net_ready), "%s/cranos-net.ready", tmp_dir);
    snprintf(net_log, sizeof(net_log), "%s/net.log", tmp_dir);

    struct cranos_init_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mnt_dir = mnt_dir;
    cfg.tmp_dir = tmp_dir;
    cfg.sys_net_dir = sys_net_dir;
    cfg.net_bin = net_bin;
    cfg.net_ready_default = net_ready;
    cfg.net_log_path = net_log;
    cfg.configure_net_ioctl = 0;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_init_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);

    pid_t net_pid = -1;
    int rc = setup_web_network(&cfg, &net_pid);
    if (net_pid > 1) {
        terminate_and_reap_child(net_pid, 200);
    }
    return rc;
}

struct session_paths {
    char sock[320];
    char ctl[320];
    char fp[320];
    char no_window[320];
    char proc[320];
    char out[320];
    char xpid[320];
    char wlpid[320];
    char apid[320];
    char programs[320];
    char mode[320];
    char xvfb[320];
    char x11[320];
    char wl[320];
    char xwl[320];
    char render[320];
    char card[320];
    char root_owner[320];
    char snap_wait[320];
};

static void fill_session_cfg(
    const char *self_bin,
    const char *td,
    struct session_paths *p,
    struct cranos_init_cfg *cfg
) {
    snprintf(p->sock, sizeof(p->sock), "%s/Xvfb.socket", td);
    snprintf(p->ctl, sizeof(p->ctl), "%s/cranos-ctl.fifo", td);
    snprintf(p->fp, sizeof(p->fp), "%s/cranos-first-present", td);
    snprintf(p->no_window, sizeof(p->no_window), "%s/cranos-no-window", td);
    snprintf(p->proc, sizeof(p->proc), "%s/proc", td);
    snprintf(p->out, sizeof(p->out), "%s/output", td);
    snprintf(p->xpid, sizeof(p->xpid), "%s/cranos-x11.pid", td);
    snprintf(p->wlpid, sizeof(p->wlpid), "%s/cranos-wl.pid", td);
    snprintf(p->apid, sizeof(p->apid), "%s/cranos-app.pid", td);
    snprintf(p->programs, sizeof(p->programs), "%s/cranos-programs", td);
    snprintf(p->mode, sizeof(p->mode), "%s/cranos-init.mode", td);
    snprintf(p->xvfb, sizeof(p->xvfb), "%s/Xvfb", td);
    snprintf(p->x11, sizeof(p->x11), "%s/x11", td);
    snprintf(p->wl, sizeof(p->wl), "%s/wl_headless", td);
    snprintf(p->xwl, sizeof(p->xwl), "%s/Xwayland", td);
    snprintf(p->render, sizeof(p->render), "%s/dri/renderD128", td);
    snprintf(p->card, sizeof(p->card), "%s/dri/card0", td);
    snprintf(p->root_owner, sizeof(p->root_owner), "%s/root-venus-output", td);
    snprintf(p->snap_wait, sizeof(p->snap_wait), "%s/cranos_snap_wait", td);

    memset(cfg, 0, sizeof(*cfg));
    cfg->self_bin = self_bin;
    cfg->mnt_dir = td;
    cfg->tmp_dir = td;
    cfg->run_dir = td;
    cfg->home_dir = td;
    cfg->dri_render_path = p->render;
    cfg->dri_card_path = p->card;
    cfg->venus_output_root_bin = p->root_owner;
    cfg->snap_wait_bin = p->snap_wait;
    cfg->wl_headless_bin = p->wl;
    cfg->xwayland_bin = p->xwl;
    cfg->x11_sock_path = p->sock;
    cfg->x11_randr_lib = getenv("CRANOS_TEST_XRANDR_LIB");
    cfg->ctl_fifo_path = p->ctl;
    cfg->first_present_path = p->fp;
    cfg->no_window_path = p->no_window;
    cfg->proc_dir = p->proc;
    cfg->output_path = p->out;
    cfg->x11_pid_path = p->xpid;
    cfg->wl_pid_path = p->wlpid;
    cfg->app_pid_path = p->apid;
    cfg->programs_path = p->programs;
    cfg->mode_marker_path = p->mode;
    cfg->xvfb_bin = p->xvfb;
    cfg->x11_bin = p->x11;
    cfg->bash_bin = "/bin/bash";
    cfg->drop_privs = 0;
    cfg->check_fuse_dev = 0;
    cfg->check_dri_char_dev = 0;
    cfg->configure_net_ioctl = 0;
}

static int run_session_cli(const char *self_bin, const char *td, const char *prog, int handoff_mode) {
    struct session_paths p;
    struct cranos_init_cfg cfg;
    fill_session_cfg(self_bin, td, &p, &cfg);
    setenv("CRANOS_INIT_TEST_TD", td, 1);
    int use_wl = should_use_wayland(&cfg, prog);
    if (handoff_mode) {
        return launch_native_session_handoff(&cfg, prog, use_wl);
    }
    return use_wl ? run_native_wayland_session(&cfg, prog) : run_native_x11_session(&cfg, prog);
}

/* Use this binary in place of bash so we see the signal state right after exec. */
static void probe_child_signals(void) {
    sigset_t mask;
    assert(sigprocmask(SIG_SETMASK, NULL, &mask) == 0);
    for (int sig = 1; sig < NSIG; sig++) {
        struct sigaction action;
        if (sigaction(sig, NULL, &action) < 0) {
            assert(errno == EINVAL);
            continue;
        }
        assert(action.sa_handler == SIG_DFL);
        assert(sigismember(&mask, sig) == 0);
    }
    int fds[2];
    assert(pipe(fds) == 0);
    close(fds[0]);
    assert(write(fds[1], "x", 1) == -1);
    _exit(1); /* SIGPIPE should have ended the program. */
}

static void test_child_signals(const char *self, const char *td) {
    struct session_paths paths;
    struct cranos_init_cfg cfg;
    fill_session_cfg(self, td, &paths, &cfg);
    cfg.bash_bin = self;
    assert(prepare_session_process(&cfg) == 0);
    assert(signal(SIGUSR1, SIG_IGN) != SIG_ERR);
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGTERM);
    sigaddset(&mask, SIGPIPE);
    assert(sigprocmask(SIG_BLOCK, &mask, NULL) == 0);
    pid_t child = spawn_client_app(&cfg, "probe", 0, 0);
    assert(child > 0);
    int status;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGPIPE);
    struct sigaction action;
    assert(sigaction(SIGPIPE, NULL, &action) == 0 && action.sa_handler == SIG_IGN);
    assert(sigprocmask(SIG_SETMASK, NULL, &mask) == 0 && sigismember(&mask, SIGTERM) == 1);
}

static void wait_ms(long ms) {
    struct timespec left = {ms / 1000, ms % 1000 * 1000000};
    while (nanosleep(&left, &left) != 0 && errno == EINTR) {}
}

static void put_file(const char *path, const char *text) {
    FILE *file = fopen(path, "w");
    assert(file && fputs(text, file) >= 0 && fclose(file) == 0);
}

/* The display process writes the file and this supervisor reads it. */
static void test_quit_mark(const struct cranos_init_cfg *cfg) {
    no_window_path = cfg->no_window_path;
    assert(unsetenv("CRANOS_SESSION_PID") == 0 && ask_session_to_end() == 0);
    tell_windows(0);
    assert(access(no_window_path, F_OK) == 0 && !read_last_window(cfg, 0).quit);
    /* The last window can go away before the Quit or after it. */
    person_quits();
    assert(read_last_window(cfg, 0).quit);
    tell_windows(1);
    assert(access(no_window_path, F_OK) != 0 && !read_last_window(cfg, 0).quit);
    tell_windows(0);
    assert(read_last_window(cfg, 0).quit);
    /* A program can ask a question. The person goes on with it and closes it later. */
    tell_windows(1);
    session_windows.quit_until -= QUIT_SECONDS;
    tell_windows(0);
    assert(!read_last_window(cfg, 0).quit);
    tell_windows(1);
}

static void test_empty_session(const char *self, const char *td) {
    static const char editor[] = "700 (editor) S 1 700 700 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 500008 0\n";
    static const char bus[] = "700 (dbus-daemon) S 1 700 700 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 500008 0\n";
    struct session_paths paths;
    struct cranos_init_cfg cfg;
    fill_session_cfg(self, td, &paths, &cfg);
    char folder[640], process[660], envpath[660];
    snprintf(folder, sizeof(folder), "%s/700", paths.proc);
    snprintf(process, sizeof(process), "%s/stat", folder);
    snprintf(envpath, sizeof(envpath), "%s/environ", folder);
    assert(mkdir(paths.proc, 0700) == 0 && mkdir(folder, 0700) == 0);
    test_quit_mark(&cfg);

    /* The message bus is no program. */
    {
        struct session_supervisor sess = {.seen_first_present = 1, .failed_status = 0};
        put_file(paths.no_window, "");
        put_file(process, bus);
        put_file(envpath, "DBUS_STARTER_BUS_TYPE=session");
        assert(!is_empty_session(&cfg, &sess));
        wait_ms(EMPTY_SESSION_MS + 10);
        assert(is_empty_session(&cfg, &sess));
        /* The number 7 is no part of the number 71. The bus adds its own number after a comma. */
        put_file(envpath, "DBUS_STARTER_ADDRESS=unix:path=/bus,guid=1");
        assert(has_entry(paths.proc, "700", (const char *const[]){"", "DBUS_STARTER_ADDRESS=unix:path=/bus", NULL}));
        assert(!has_entry(paths.proc, "700", (const char *const[]){"DBUS_STARTER_ADDRESS=unix:path=/bu", NULL}));
        put_file(envpath, "CRANOS_SESSION_PID=71");
        assert(has_entry(paths.proc, "700", (const char *const[]){"CRANOS_SESSION_PID=71", NULL}));
        assert(!has_entry(paths.proc, "700", (const char *const[]){"CRANOS_SESSION_PID=7", "", NULL}));
        assert(has_entry(paths.proc, "700", (const char *const[]){"CRANOS_SESSION_PID=", NULL}));
        assert(!has_entry(paths.proc, "701", (const char *const[]){"CRANOS_SESSION_PID=", NULL}));
        assert(unlink(envpath) == 0 && unlink(process) == 0 && unlink(paths.no_window) == 0);
    }

    /* The status of a program that a person closes is often not 0. */
    for (int status = 0; status < 2; status++) {
        struct session_supervisor sess = {.seen_first_present = 1, .failed_status = status};
        put_file(paths.no_window, "");
        assert(!is_empty_session(&cfg, &sess));
        /* The message bus starts the process with the next window a moment later. */
        put_file(process, editor);
        wait_ms(EMPTY_SESSION_MS + 10);
        assert(!is_empty_session(&cfg, &sess));
        assert(unlink(process) == 0);
        assert(!is_empty_session(&cfg, &sess));
        wait_ms(EMPTY_SESSION_MS + 10);
        assert(is_empty_session(&cfg, &sess));
        /* A window is there. */
        assert(unlink(paths.no_window) == 0);
        assert(!is_empty_session(&cfg, &sess));
        /* A process stays. Only a program that failed ends with it. */
        put_file(paths.no_window, "");
        put_file(process, editor);
        assert(!is_empty_session(&cfg, &sess));
        char names[8] = "";
        struct last_window last = read_last_window(&cfg, 0);
        assert(find_programs(&cfg, &last, names, sizeof(names)) && strcmp(names, "editor") == 0);
        assert(find_programs(&cfg, &last, names, sizeof(names)) && strcmp(names, "editor ") == 0);
        wait_ms(FAILED_SESSION_MS + 10);
        assert(is_empty_session(&cfg, &sess) == status);
        assert(unlink(process) == 0);
    }
}

static int run_speakers_cli(const char *mnt_dir) {
    char sound_dir[320];
    snprintf(sound_dir, sizeof(sound_dir), "%s/snd", mnt_dir);
    struct cranos_init_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.mnt_dir = mnt_dir;
    cfg.sound_dir = sound_dir;
    if (start_speakers(&cfg) != 0) return 78;
    int status = 0;
    return wait(&status) > 0 ? status_to_code(status) : 1;
}

int main(int argc, char **argv) {
    if (argc == 2 && strstr(argv[1], "/apps/probe.sh")) probe_child_signals();
    if (argc == 3 && strcmp(argv[1], "--test-child-signals") == 0) {
        test_child_signals(argv[0], argv[2]);
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--test-empty-session") == 0) {
        test_empty_session(argv[0], argv[2]);
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        run_self_tests();
        return 0;
    }
    if (argc == 3 && strcmp(argv[1], "--session-only") == 0) {
        const char *td = getenv("CRANOS_INIT_TEST_TD");
        if (!td || !td[0]) return 64;
        struct session_paths p;
        struct cranos_init_cfg cfg;
        fill_session_cfg(argv[0], td, &p, &cfg);
        return run_session_only(&cfg, argv[2]);
    }
    if (argc == 4 && strcmp(argv[1], "--check-elig") == 0) {
        return run_check_elig_cli(argv[2], argv[3]);
    }
    if (argc == 3 && strcmp(argv[1], "--speakers") == 0) {
        return run_speakers_cli(argv[2]);
    }
    if (argc == 4 && strcmp(argv[1], "--seed-home") == 0) {
        return run_seed_home_cli(argv[2], argv[3]);
    }
    if (argc == 4 && strcmp(argv[1], "--stage-open") == 0) {
        return run_stage_open_cli(argv[2], argv[3]);
    }
    if (argc == 5 && strcmp(argv[1], "--setup-web") == 0) {
        return run_setup_web_cli(argv[2], argv[3], argv[4]);
    }
    if (argc == 4 && strcmp(argv[1], "--session") == 0) {
        return run_session_cli(argv[0], argv[2], argv[3], 0);
    }
    if (argc == 4 && strcmp(argv[1], "--handoff") == 0) {
        return run_session_cli(argv[0], argv[2], argv[3], 1);
    }
    fprintf(stderr, "usage: test_cranos_init --self-test | --check-elig <mnt> <prog> | --speakers <mnt> | "
                    "--seed-home <home> <host> | --stage-open <tmp> <grants> | "
                    "--setup-web <mnt> <sys_net> <tmp> | --session <td> <prog> | "
                    "--handoff <td> <prog> | --session-only <prog>\n");
    return 64;
}
