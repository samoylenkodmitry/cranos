/* Host test: the guest goes on when it cannot save. It needs root for its own mounts and processes. The
 * test answers the calls in the place of CranOS. */
#define CRANOS_TEST
#define _GNU_SOURCE
#include <sys/wait.h>
#include <unistd.h>
/* A child ends just after a look for ended children. */
static int g_ends_late;
static pid_t late_waitpid(pid_t pid, int *status, int options) {
    pid_t ended = waitpid(pid, status, options);
    if (!ended && g_ends_late) usleep(100000);
    return ended;
}
#define waitpid(pid, status, options) late_waitpid(pid, status, options)
#define main cranos_snap_wait_main
#define CRANOS_MEMINFO_PATH "/tmp/meminfo"
#define CRANOS_STAT_REFRESH_PATH "/tmp/none/stat_refresh"
#define CRANOS_CGROUP_MEM_MAX_PATH "/tmp/cgroup_memory_max"
#define FILES_WAIT_MS 100
#include "cranos_snap_wait.c"
#undef main
#undef waitpid
#include <assert.h>
#include <sched.h>
#include <sys/prctl.h>

enum { OLD_DESKTOP = 2, NEW_DESKTOP = SNAP_GOES_ON };

/* What the desktop and the display of the guest see. */
static struct {
    uint64_t order, answer, reason, flags;
    char name[9];
    int count_at_report, went_on, copied;
    /* What CranOS answers to a guest that wants to leave its card, and how long the card works. */
    uint64_t card_answer;
    int asked_for_card, busy_turns, tries, moved;
    volatile sig_atomic_t detached, attached, shown, bridge_shown;
} *g_seen;

/* The program writes here how often it has worked. */
static int count(void) {
    int value = 0, fd = open("/tmp/count", O_RDONLY | O_CLOEXEC);
    assert(fd >= 0 && read(fd, &value, sizeof(value)) >= 0 && !close(fd));
    return value;
}

/* The state of a process: 'T' is a stopped one. */
static char state_of(pid_t pid) {
    char state = '?';
    assert(parse_proc_stat(pid, &state, NULL, NULL) == 0);
    return state;
}

static uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    if (nr == HC_SNAPSHOT_READY) {
        g_seen->flags = rcx;
        if (!(rcx & SNAP_FLAG_CARD)) {
            g_seen->copied = 1;
            _exit(0);
        }
        /* Nothing can use the card after this moment. */
        assert(state_of(read_pid_file("/tmp/cranos-wl.pid")) == 'T');
        int before = count();
        usleep(5000);
        g_seen->moved |= count() != before;
        if (g_seen->tries++ < g_seen->busy_turns) return SNAP_CARD_BUSY;
        g_seen->copied = 1;
        /* The next start wakes the guest here. */
        ((struct cranos_snap_cookie *)(uintptr_t)rbx)->version = SNAPSHOT_COOKIE_VERSION;
        g_seen->count_at_report = before;
        g_seen->reason = SNAP_KEEPS_CARD;
        return 1;
    }
    assert(nr == HC_SNAPSHOT_POLL);
    if (rbx == SNAP_ASKS_FOR_CARD) {
        g_seen->asked_for_card++;
        return g_seen->card_answer;
    }
    if (rbx) {
        assert(!g_seen->reason);
        g_seen->reason = rbx;
        memcpy(g_seen->name, &rcx, sizeof(rcx));
        g_seen->count_at_report = count();
        return g_seen->answer;
    }
    if (g_seen->reason) {
        if (count() < g_seen->count_at_report + 20) return 0;
        g_seen->went_on = 1;
        _exit(0);
    }
    return count() < 5 ? 0 : g_seen->order;
}

static void put(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
    assert(fd >= 0 && write(fd, text, strlen(text)) == (ssize_t)strlen(text) && !close(fd));
}

static volatile sig_atomic_t g_end;

static void on_term(int number) {
    (void)number;
    g_end = 1;
}

/* A program with unsaved work. */
static int program(int holds_card) {
    assert(!prctl(PR_SET_NAME, "draws-itself"));
    assert(!holds_card || open("/dev/dri/renderD128", O_RDONLY) >= 0);
    signal(SIGTERM, on_term);
    int fd = open("/tmp/count", O_WRONLY);
    assert(fd >= 0);
    for (int value = 1; !g_end; value++) {
        assert(pwrite(fd, &value, sizeof(value), 0) == sizeof(value));
        usleep(1000);
    }
    put("/tmp/ended", "1");
    return 0;
}

/* The display server draws with the card and gives it back. */
static int g_display_card = -1;

static void on_display(int number) {
    if (number == SIGHUP) {
        g_seen->shown = 1;
        return;
    }
    if (number == SIGUSR2) {
        g_seen->attached = 1;
        return;
    }
    (void)close(g_display_card);
    g_seen->detached = 1;
    int fd = open("/tmp/cranos-venus-detached", O_WRONLY | O_CREAT, 0666);
    if (fd >= 0) close(fd);
}

/* The X11 bridge stops with the programs. It sees a signal only after it goes on. */
static void on_bridge(int number) {
    (void)number;
    g_seen->bridge_shown = 1;
}

static int has_text(const char *path) {
    struct stat info;
    return !stat(path, &info) && info.st_size > 0;
}

/* Closes the program. `drops_card`: the driver takes the card away when the guest wants this. */
static void run_with(int holds_card, int drops_card, uint64_t order, uint64_t answer, uint64_t card_answer,
                     int busy_turns) {
    memset(g_seen, 0, sizeof(*g_seen));
    g_seen->card_answer = card_answer;
    g_seen->busy_turns = busy_turns;
    g_seen->order = order;
    g_seen->answer = answer;
    const char *old[] = {"/tmp/ended", "/tmp/cranos-venus-detached"};
    for (size_t i = 0; i < sizeof(old) / sizeof(*old); i++) (void)unlink(old[i]);
    const char *files[] = {"/tmp/count", "/dev/dri/renderD128", "/sys/bus/virtio/drivers/virtio_gpu/bind",
                           "/sys/bus/virtio/drivers/virtio_gpu/unbind"};
    for (size_t i = 0; i < sizeof(files) / sizeof(*files); i++) put(files[i], "");

    /* The real display server keeps its table of formats open too. */
    int table = memfd_create("cranos-dmabuf-fmt", MFD_CLOEXEC);
    pid_t display = fork();
    if (display == 0) {
        g_display_card = open(files[1], O_RDONLY);
        for (;;) pause();
    }
    assert(table >= 0 && !close(table));
    char number[16];
    snprintf(number, sizeof(number), "%d\n", (int)display);
    put("/tmp/cranos-wl.pid", number);
    pid_t bridge = fork();
    if (bridge == 0) {
        signal(SIGHUP, on_bridge);
        raise(SIGSTOP);
        for (;;) pause();
    }
    int stopped = 0;
    assert(waitpid(bridge, &stopped, WUNTRACED) == bridge && WIFSTOPPED(stopped));
    snprintf(number, sizeof(number), "%d\n", (int)bridge);
    put("/tmp/cranos-x11.pid", number);
    pid_t driver = fork();
    if (driver == 0) {
        while (!drops_card || !has_text(files[3])) usleep(200);
        _exit(unlink(files[1]));
    }
    pid_t guest = fork();
    if (guest == 0) {
        alarm(20);
        char *words[] = {"/proc/self/exe", "program", holds_card ? "card" : "none", NULL};
        _exit(run_live_session(3, words, 0));
    }
    assert(display > 0 && driver > 0 && guest > 0);
    int status = 0;
    assert(waitpid(guest, &status, 0) == guest && WIFEXITED(status) && !WEXITSTATUS(status));
    /* This process has the number 1 here, so the signal reaches the processes of the test only. */
    assert(getpid() == 1);
    kill(-1, SIGKILL);
    while (waitpid(-1, NULL, 0) > 0) {}
}

/* CranOS does not keep the card. */
static void run(int holds_card, int drops_card, uint64_t order, uint64_t answer) {
    run_with(holds_card, drops_card, order, answer, 0, 0);
    assert(g_seen->detached && g_seen->asked_for_card == (holds_card && order == 2));
}

/* The guest left the card alone. */
static void check_card_stayed(void) {
    assert(!g_seen->detached && !g_seen->attached && !g_seen->moved && g_seen->went_on);
    assert(access("/tmp/ended", F_OK) && !has_text("/sys/bus/virtio/drivers/virtio_gpu/unbind"));
    assert(g_seen->flags == (SNAP_FLAG_LIVE_SESSION | SNAP_FLAG_EXIT_AFTER_CAPTURE | SNAP_FLAG_CARD));
}

/* The session ends between two looks for ended children. */
static void check_end(void) {
    memset(g_seen, 0, sizeof(*g_seen));
    put("/tmp/count", "");
    pid_t guest = fork();
    if (guest == 0) {
        alarm(5);
        g_ends_late = 1;
        char *words[] = {"/proc/self/exe", "end", NULL};
        _exit(run_live_session(2, words, 0));
    }
    int status = 0;
    assert(guest > 0 && waitpid(guest, &status, 0) == guest);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 7);
}

static void read_file_text(const char *path, char *out, size_t cap) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    assert(fd >= 0);
    ssize_t n = read(fd, out, cap - 1);
    assert(n >= 0 && !close(fd));
    out[n] = '\0';
}

static void check_cookie_memory_limit(void) {
    struct cranos_snap_cookie cookie;
    char buf[64];

    /* Missing cgroup file must fail closed without creating one. */
    (void)unlink(CRANOS_CGROUP_MEM_MAX_PATH);
    memset(&cookie, 0, sizeof(cookie));
    snprintf(cookie.launch_flags, sizeof(cookie.launch_flags), "mem=512");
    apply_memory_limit_from_cookie(&cookie);
    assert(access(CRANOS_CGROUP_MEM_MAX_PATH, F_OK) != 0);

    put(CRANOS_CGROUP_MEM_MAX_PATH, "max\n");

    /* Valid MiB caps and multi-token flags update memory.max in bytes. */
    snprintf(cookie.launch_flags, sizeof(cookie.launch_flags), "mem=1024");
    apply_memory_limit_from_cookie(&cookie);
    read_file_text(CRANOS_CGROUP_MEM_MAX_PATH, buf, sizeof(buf));
    assert(strcmp(buf, "1073741824\n") == 0);

    snprintf(cookie.launch_flags, sizeof(cookie.launch_flags), "web,mem=64,audio");
    apply_memory_limit_from_cookie(&cookie);
    read_file_text(CRANOS_CGROUP_MEM_MAX_PATH, buf, sizeof(buf));
    assert(strcmp(buf, "67108864\n") == 0);

    snprintf(cookie.launch_flags, sizeof(cookie.launch_flags), "mem=8192");
    apply_memory_limit_from_cookie(&cookie);
    read_file_text(CRANOS_CGROUP_MEM_MAX_PATH, buf, sizeof(buf));
    assert(strcmp(buf, "8589934592\n") == 0);

    /* Switching back to Automatic / clamped clears the cap back to max. */
    snprintf(cookie.launch_flags, sizeof(cookie.launch_flags), "mem=max");
    apply_memory_limit_from_cookie(&cookie);
    read_file_text(CRANOS_CGROUP_MEM_MAX_PATH, buf, sizeof(buf));
    assert(strcmp(buf, "max\n") == 0);

    /* Out-of-range, malformed, or absent flags leave memory.max unchanged. */
    snprintf(cookie.launch_flags, sizeof(cookie.launch_flags), "mem=512");
    apply_memory_limit_from_cookie(&cookie);
    const char *bad[] = {"", "web,audio", "mem=", "mem=0", "mem=63", "mem=8193", "mem=-1", "mem=abc", "mem=512m"};
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        memset(&cookie, 0, sizeof(cookie));
        snprintf(cookie.launch_flags, sizeof(cookie.launch_flags), "%s", bad[i]);
        apply_memory_limit_from_cookie(&cookie);
        read_file_text(CRANOS_CGROUP_MEM_MAX_PATH, buf, sizeof(buf));
        assert(strcmp(buf, "536870912\n") == 0);
    }
    (void)unlink(CRANOS_CGROUP_MEM_MAX_PATH);
}

static int tests(void) {
    assert(!mount(NULL, "/", NULL, MS_REC | MS_PRIVATE, NULL) && !mount("proc", "/proc", "proc", 0, NULL));
    const char *places[] = {"/sys", "/dev", "/tmp"};
    for (size_t i = 0; i < sizeof(places) / sizeof(*places); i++)
        assert(!mount("test", places[i], "tmpfs", 0, "mode=0755,size=1m"));
    const char *folders[] = {"/dev/dri", "/sys/bus", "/sys/bus/virtio", "/sys/bus/virtio/drivers",
                             "/sys/bus/virtio/drivers/virtio_gpu", "/sys/bus/virtio/drivers/virtio_gpu/virtio9"};
    for (size_t i = 0; i < sizeof(folders) / sizeof(*folders); i++) assert(!mkdir(folders[i], 0755));
    g_seen = mmap(NULL, sizeof(*g_seen), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    assert(g_seen != MAP_FAILED);
    signal(SIGUSR1, on_display);
    signal(SIGUSR2, on_display);
    signal(SIGHUP, on_display);

    assert(is_card_file("/dev/dri/renderD128") && is_card_file("/dev/dri/card0"));
    assert(is_card_file("/dmabuf:") && is_card_file("/dmabuf:picture"));
    assert(!is_card_file("/memfd:cranos-dmabuf-fmt (deleted)") && !is_card_file("/home/person/dmabuf.txt"));

    check_cookie_memory_limit();
    check_end();

    /* The program holds the card at a close, and at a copy of an open program. */
    for (uint64_t order = 1; order <= 2; order++) {
        run(1, 1, order, NEW_DESKTOP);
        assert(g_seen->went_on && !g_seen->copied && access("/tmp/ended", F_OK));
        assert(g_seen->reason == SNAP_CANNOT_GRAPHICS && !strcmp(g_seen->name, "draws-it"));
        assert(g_seen->attached && has_text("/sys/bus/virtio/drivers/virtio_gpu/bind"));
    }
    /* An older CranOS answers with the order again and waits for the end. */
    run(1, 1, 2, OLD_DESKTOP);
    assert(!g_seen->went_on && !g_seen->copied && !access("/tmp/ended", F_OK));

    /* The driver keeps the card. No process is in the way. */
    run(0, 0, 2, NEW_DESKTOP);
    assert(g_seen->went_on && g_seen->reason == SNAP_CANNOT_GRAPHICS && !g_seen->name[0]);

    /* CranOS can copy the memory. */
    run(0, 1, 2, NEW_DESKTOP);
    assert(g_seen->copied && !g_seen->reason && access("/tmp/ended", F_OK));
    assert(g_seen->flags == (SNAP_FLAG_LIVE_SESSION | SNAP_FLAG_EXIT_AFTER_CAPTURE));

    /* CranOS keeps the card. It works for some time first. Then the next start wakes the guest. */
    for (int turns = 0; turns <= 7; turns += 7) {
        run_with(1, 1, 2, NEW_DESKTOP, SNAP_KEEPS_CARD, turns);
        check_card_stayed();
        assert(g_seen->copied && g_seen->shown && g_seen->bridge_shown && g_seen->tries == turns + 1);
    }
    /* The card never comes to an end. The program goes on, and the desktop asks it to close. */
    run_with(1, 1, 2, NEW_DESKTOP, SNAP_KEEPS_CARD, 1 << 30);
    check_card_stayed();
    assert(!g_seen->copied && !g_seen->shown && !g_seen->bridge_shown && g_seen->reason == SNAP_CANNOT_GRAPHICS);
    /* A disk does not take the last writes. The program keeps them and goes on. */
    put("/tmp/meminfo", "MemTotal: 1024 kB\nDirty: 0 kB\nWriteback: 4 kB\nWritebackTmp: 0 kB\n");
    assert(unsent_kib() == 4);
    run(0, 1, 2, NEW_DESKTOP);
    assert(g_seen->went_on && !g_seen->copied && g_seen->reason == SNAP_CANNOT_GRAPHICS);
    assert(g_seen->attached && has_text("/sys/bus/virtio/drivers/virtio_gpu/bind"));
    run_with(1, 1, 2, NEW_DESKTOP, SNAP_KEEPS_CARD, 0);
    assert(g_seen->asked_for_card && !g_seen->tries && !g_seen->flags && !g_seen->copied);
    assert(g_seen->went_on && g_seen->reason == SNAP_CANNOT_GRAPHICS);
    put("/tmp/meminfo", "MemTotal: 1024 kB\nDirty: 0 kB\nWriteback: 0 kB\nWritebackTmp: 0 kB\n");
    run(0, 1, 2, NEW_DESKTOP);
    assert(g_seen->copied && !g_seen->reason);
    puts("test_snap_wait: a program goes on when CranOS cannot keep its memory");
    puts("test_snap_wait: a program that holds the card stops and wakes with it");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2) return 7;
    if (argc == 3) return program(!strcmp(argv[2], "card"));
    assert(!unshare(CLONE_NEWNS | CLONE_NEWPID));
    pid_t first = fork();
    if (first == 0) _exit(tests());
    int status = 0;
    assert(waitpid(first, &status, 0) == first);
    return !(WIFEXITED(status) && !WEXITSTATUS(status));
}
