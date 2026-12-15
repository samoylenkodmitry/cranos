// PID 1 for a disposable Linux comparison guest. No host mounts or network.
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef CLOSE_FIRST
#define CLOSE_FIRST "chrome"
#endif

#ifndef WAYLAND
#define WAYLAND 0
#endif

static void check(int result, const char *action) {
    if (result < 0) {
        perror(action);
        reboot(RB_POWER_OFF);
        _exit(1);
    }
}

int main(void) {
    if (getpid() != 1)
        return 1;
    check(mount("devtmpfs", "/dev", "devtmpfs", 0, NULL), "devtmpfs");
    int console = open("/dev/console", O_RDWR);
    check(console, "console");
    for (int i = 0; i <= 2; ++i)
        check(dup2(console, i), "console stream");
    setbuf(stdout, NULL);
    check(mount("proc", "/proc", "proc", 0, NULL), "proc");
    check(mount("tmpfs", "/tmp", "tmpfs", 0, "mode=1777,size=2G"), "tmpfs");
    for (int i = 0;; ++i) {
        char path[32];
        snprintf(path, sizeof(path), "/mod%d", i);
        int fd = open(path, O_RDONLY);
        if (fd < 0)
            break;
        check(syscall(SYS_finit_module, fd, "", 0), path);
        close(fd);
    }
    for (int i = 0; i < 100 && access("/dev/dri/renderD128", F_OK); ++i)
        usleep(50000);
    check(chmod("/dev/dri/renderD128", 0666), "DRM render node");
    check(mount("/dev/vda", "/mnt", "ext4", MS_RDONLY, "noload"), "desktop image");
#if WAYLAND
#if !STAGED
    check(mkfifo("/tmp/wl_events", 0666), "wl_events fifo");
    check(chmod("/tmp/wl_events", 0666), "wl_events chmod");
#endif
#else
    check(mount("/observer", "/mnt/x11", NULL, MS_BIND, NULL), "observer");
#endif
#if TEST_OUTPUT
    check(mount("/launch.sh", "/mnt/launch.sh", NULL, MS_BIND, NULL), "output launcher");
    check(mount("/session.sh", "/mnt/session.sh", NULL, MS_BIND, NULL), "output session");
    check(mount("/wl_headless", "/mnt/wl_headless", NULL, MS_BIND, NULL), "output compositor");
#endif
    int share = !strcmp(APP, "share");
    int pair = !strcmp(APP, "shared-wine");
    if (share)
        check(mount("/share.sh", "/mnt/apps/venuscheck.sh", NULL, MS_BIND, NULL), "sharing probe");
#if TEST_FLIPS
    // The producer only gets a socket. The test display owner retains
    // the only primary fd, even while the application launcher runs.
    int flips[2];
    check(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, flips), "flip socket");
    pid_t owner = fork();
    check(owner, "display owner");
    if (!owner) {
        close(flips[0]);
        int card = open("/dev/dri/card0", O_RDWR);
        check(card, "test KMS node");
        check(dup2(card, 197), "test KMS descriptor");
        check(dup2(flips[1], 198), "test display socket");
        close(card);
        close(flips[1]);
        execl("/share", "/share", "display-owner", NULL);
        perror("display owner");
        _exit(1);
    }
    close(flips[1]);
#endif
    pid_t child = fork();
    check(child, "fork");
    if (!child) {
#if TEST_FLIPS
        check(dup2(flips[0], 198), "test producer socket");
        close(flips[0]);
#endif
        char *env[] = {
            "PATH=/testbin:/usr/bin:/bin", "CRANOS_VENUS=1",      "HOME=/tmp",         "TEST_APP=" APP,
            "DXVK_LOG_PATH=none",          "DXVK_LOG_LEVEL=info", "CRANOS_TEST_D3D=1",
#if WAYLAND
#if QUEUE_COUNTS && !STAGED
            "VK_LAYER_PATH=/layers", "VK_INSTANCE_LAYERS=VK_LAYER_CRANOS_queue_counts",
            "CRANOS_TEST_QUEUES=1",
#endif
#if TEST_OUTPUT
            "CRANOS_WL_OUTPUT_SAMPLES=1",
#endif
            "CLOSE_FIRST=" CLOSE_FIRST,
            "CRANOS_WAYLAND=1",            "CRANOS_WAYLAND_HYPERCALL=0",
            "CRANOS_WL_DUMP=/tmp/wl_frame.ppm",
            "CRANOS_WL_EVENTS=/tmp/wl_events",
            "CRANOS_WL_CLIPBOARD=/tmp/wl_clip.txt",
            "CRANOS_WL_OBSERVER=/wl_observer",
#endif
            NULL};
        char *program = share ? "venuscheck" : pair ? "shared" : APP;
        // The staged scroll image keeps the original launcher under /queues.
        char *launcher = share && !access("/mnt/queues/launch.sh", R_OK)
            ? "/mnt/queues/launch.sh" : "/mnt/launch.sh";
        char *args[] = {"/usr/bin/bash", launcher, program, NULL};
        execve(args[0], args, env);
        perror("launch");
        _exit(1);
    }
    int status;
#if TEST_FLIPS
    close(flips[0]);
#endif
    check(waitpid(child, &status, 0), "wait");
#if TEST_FLIPS
    int display_status;
    check(waitpid(owner, &display_status, 0), "display exit");
    if (display_status) status = display_status;
#endif
    // session.sh prints the tail. The DXVK adapter name is near the start.
    // The share probe also needs early pass markers beyond the session tail.
    int log = (share || pair || !strcmp(APP, "wine") || (STAGED && strcmp(APP, "chrometest"))) ? open("/tmp/output", O_RDONLY) : -1;
    char buf[4096];
    int n;
    while (log >= 0 && (n = read(log, buf, sizeof(buf))) > 0)
        if (write(1, buf, n) != n)
            break;
    kill(-1, SIGKILL);
    usleep(200000);
    printf("GUEST_EXIT=%d\n", status);
    reboot(RB_POWER_OFF);
    return 1;
}
