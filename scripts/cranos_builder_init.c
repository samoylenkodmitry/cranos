/*
 * Minimal freestanding PID 1 init for CranOS disposable AMD SVM offline Slot B builder VM.
 * Loads virtio_mmio.ko, mounts read-only ext4 /dev/vda on /mnt, runs
 * /mnt/scripts/offline_rebuild_slot_b.sh (plus optional /mnt/run_builder.sh), prints
 * /tmp/slot_b/SLOTB.MET, and shuts down immediately via vmmcall(HC_SHUTDOWN).
 */
#include <stdint.h>
#include <stddef.h>

#define SYS_read         0
#define SYS_write        1
#define SYS_openat       257
#define SYS_close        3
#define SYS_nanosleep    35
#define SYS_fork         57
#define SYS_execve       59
#define SYS_exit         60
#define SYS_wait4        61
#define SYS_mkdir        83
#define SYS_symlink      88
#define SYS_dup2         33
#define SYS_mount        165
#define SYS_finit_module 313

#define AT_FDCWD   (-100)
#define O_RDONLY   0
#define O_WRONLY   1
#define MS_RDONLY  1UL
#define HC_SHUTDOWN 0xC4A00003ULL

struct timespec {
    long tv_sec;
    long tv_nsec;
};

static long sc0(long n) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n) : "rcx", "r11", "memory");
    return r;
}

static long sc1(long n, long a1) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1) : "rcx", "r11", "memory");
    return r;
}

static long sc2(long n, long a1, long a2) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2) : "rcx", "r11", "memory");
    return r;
}

static long sc3(long n, long a1, long a2, long a3) {
    long r;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2), "d"(a3) : "rcx", "r11", "memory");
    return r;
}

static long sc4(long n, long a1, long a2, long a3, long a4) {
    long r;
    register long r10 __asm__("r10") = a4;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10) : "rcx", "r11", "memory");
    return r;
}

static long sc5(long n, long a1, long a2, long a3, long a4, long a5) {
    long r;
    register long r10 __asm__("r10") = a4;
    register long r8 __asm__("r8") = a5;
    __asm__ volatile("syscall" : "=a"(r) : "a"(n), "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8) : "rcx", "r11", "memory");
    return r;
}

static void puts_raw(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    sc3(SYS_write, 1, (long)s, (long)n);
}

static void put_num(long v) {
    char buf[32];
    int i = 0;
    unsigned long u;
    if (v < 0) {
        puts_raw("-");
        u = (unsigned long)(-(v + 1)) + 1UL;
    } else {
        u = (unsigned long)v;
    }
    if (u == 0) {
        buf[i++] = '0';
    } else {
        while (u > 0) {
            buf[i++] = (char)('0' + (u % 10UL));
            u /= 10UL;
        }
    }
    while (i > 0) {
        i--;
        sc3(SYS_write, 1, (long)&buf[i], 1);
    }
}

static void dump_file(const char *path) {
    long fd = sc4(SYS_openat, AT_FDCWD, (long)path, O_RDONLY, 0);
    if (fd < 0) {
        puts_raw("DUMP_ERR ");
        puts_raw(path);
        puts_raw(" rc=");
        put_num(fd);
        puts_raw("\n");
        return;
    }
    char buf[512];
    for (;;) {
        long n = sc3(SYS_read, fd, (long)buf, sizeof(buf));
        if (n <= 0) break;
        sc3(SYS_write, 1, (long)buf, n);
    }
    sc1(SYS_close, fd);
}

static void sleep_ms(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    sc2(SYS_nanosleep, (long)&ts, 0);
}

static void shutdown_vm(long code) {
    register long rax __asm__("rax") = (long)HC_SHUTDOWN;
    register long rbx __asm__("rbx") = code;
    __asm__ volatile("vmmcall" : "+a"(rax) : "b"(rbx) : "memory");
    sc1(SYS_exit, code);
    for (;;) __asm__ volatile("hlt");
}

void _start(void) {
    puts_raw("CRANOS_BUILDER_INIT\n");
    sc2(SYS_mkdir, (long)"/dev", 0755);
    sc2(SYS_mkdir, (long)"/mnt", 0755);
    sc2(SYS_mkdir, (long)"/tmp", 0755);
    sc2(SYS_mkdir, (long)"/proc", 0755);

    long rc_dev = sc5(SYS_mount, (long)"devtmpfs", (long)"/dev", (long)"devtmpfs", 0, 0);
    long kmsg = sc4(SYS_openat, AT_FDCWD, (long)"/dev/kmsg", O_WRONLY, 0);
    if (kmsg >= 0) {
        sc2(SYS_dup2, kmsg, 1);
        sc2(SYS_dup2, kmsg, 2);
        if (kmsg > 2) sc1(SYS_close, kmsg);
    }
    long rc_tmp = sc5(SYS_mount, (long)"tmpfs", (long)"/tmp", (long)"tmpfs", 0, (long)"size=256M");
    long rc_proc = sc5(SYS_mount, (long)"proc", (long)"/proc", (long)"proc", 0, 0);
    puts_raw("MOUNTS dev="); put_num(rc_dev);
    puts_raw(" tmp="); put_num(rc_tmp);
    puts_raw(" proc="); put_num(rc_proc);
    puts_raw("\n");

    long mod_fd = sc4(SYS_openat, AT_FDCWD, (long)"/virtio_mmio.ko", O_RDONLY, 0);
    long rc_mod = -1;
    if (mod_fd >= 0) {
        rc_mod = sc3(SYS_finit_module, mod_fd, (long)"device=4K@0xd0001000:5", 0);
        sc1(SYS_close, mod_fd);
    }
    puts_raw("VIRTIO_MMIO_MOD fd="); put_num(mod_fd);
    puts_raw(" rc="); put_num(rc_mod);
    puts_raw("\n");

    long rc_mnt = -1;
    for (int i = 0; i < 80; i++) {
        rc_mnt = sc5(SYS_mount, (long)"/dev/vda", (long)"/mnt", (long)"ext4", MS_RDONLY, 0);
        if (rc_mnt == 0) break;
        sleep_ms(10);
    }
    puts_raw("MOUNT_VDA rc="); put_num(rc_mnt);
    puts_raw("\n");
    if (rc_mnt != 0) {
        sleep_ms(50);
        shutdown_vm(1);
    }

    sc2(SYS_symlink, (long)"/mnt/usr", (long)"/usr");
    sc2(SYS_symlink, (long)"/mnt/usr/lib", (long)"/lib");
    sc2(SYS_symlink, (long)"/mnt/usr/lib", (long)"/lib64");
    sc2(SYS_symlink, (long)"/mnt/usr/bin", (long)"/bin");

    long pid = sc0(SYS_fork);
    if (pid == 0) {
        char *argv[] = {
            "/usr/bin/bash",
            "/mnt/run_builder.sh",
            NULL
        };
        char *envp[] = {
            "PATH=/usr/bin:/bin",
            "HOME=/tmp",
            "TMPDIR=/tmp",
            "CARGO_NET_OFFLINE=true",
            "RUSTUP_HOME=/tmp/rustup",
            NULL
        };
        long erc = sc3(SYS_execve, (long)argv[0], (long)argv, (long)envp);
        puts_raw("EXEC_ERR rc="); put_num(erc); puts_raw("\n");
        sc1(SYS_exit, 127);
    }
    int status = 0;
    sc4(SYS_wait4, pid, (long)&status, 0, 0);
    puts_raw("BUILDER_STATUS="); put_num(status); puts_raw("\n");
    dump_file("/tmp/slot_b/SLOTB.MET");
    puts_raw("CRANOS_BUILDER_DONE\n");
    sleep_ms(20);
    shutdown_vm(status == 0 ? 0 : 2);
}
