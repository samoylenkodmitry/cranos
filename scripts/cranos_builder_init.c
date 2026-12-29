/*
 * Minimal freestanding PID 1 init for CranOS disposable AMD SVM Linux micro-VM.
 * Loads virtio_mmio.ko with block windows and optional devices:
 *   - 0xD000_1000 IRQ 5: read-only rootfs/builder ext4 image (serial: cranos-virtio-blk)
 *   - 0xD000_2000 IRQ 6: optional read-write raw workspace transport disk (CRWS0001, serial: cranos-blk-rw)
 *   - 0xD000_3000 IRQ 7: headless virtio-gpu when granted by the launcher
 *   - 0xD000_4000 IRQ 3: optional writable block volume (app home, or builder cache serial: cranos-bld-cache)
 *   - 0xD000_5000 IRQ 3/7: optional GPU-service control or read-only offline toolchain (serial: cranos-bld-tc)
 * When the companion disk starts with "CRWS0001", unpacks all files into dynamic tmpfs /work,
 * optionally mounts persistent rw /cache and ro /opt/toolchain, runs /usr/bin/bash /work/.cmd.sh,
 * packs regular files under /work/out (up to 4096 files, depth 16, up to disk capacity / 256 MiB)
 * back to the companion disk as CRWS0001, flushes and unmounts /cache, and shuts down via HC_SHUTDOWN.
 * Otherwise falls back to /mnt/run_builder.sh and dumps /tmp/slot_b/SLOTB.MET.
 */
#include <stdint.h>
#include <stddef.h>

#define SYS_read         0
#define SYS_write        1
#define SYS_close        3
#define SYS_clock_settime 227
#define SYS_umount2      166
#define SYS_ioctl        16
#define BLKROGET         0x125e
#define BLKGETSIZE64     0x80081272UL
#define SYS_lseek        8
#define SYS_dup2         33
#define SYS_nanosleep    35
#define SYS_fork         57
#define SYS_execve       59
#define SYS_exit         60
#define SYS_wait4        61
#define SYS_fsync        74
#define SYS_chdir        80
#define SYS_mkdir        83
#define SYS_symlink      88
#define SYS_sync         162
#define SYS_mount        165
#define SYS_getdents64   217
#define SYS_openat       257
#define SYS_finit_module 313

#define AT_FDCWD     (-100)
#define O_RDONLY     0
#define O_WRONLY     1
#define O_CREAT      0100
#define O_TRUNC      01000
#define O_DIRECTORY  0200000
#define O_NOFOLLOW   0400000
#define SEEK_SET     0
#define SEEK_END     2
#define DT_DIR       4
#define DT_REG       8
#define MS_RDONLY    1UL
#define HC_SHUTDOWN  0xC4A00003ULL
#define HC_CLOCK     0xC4A00005ULL
#define MAX_PATH     240
#define MAX_FILES    4096
#define MAX_DEPTH    16
#define MAX_FILE_BYTES (256ULL << 20)

struct timespec {
    long tv_sec;
    long tv_nsec;
};

struct linux_dirent64 {
    uint64_t d_ino;
    int64_t  d_off;
    uint16_t d_reclen;
    uint8_t  d_type;
    char     d_name[];
};

static uint8_t io_buf[65536];
static int cache_mounted = 0;
static int tc_mounted = 0;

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

static size_t slen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

/* The kernel of a program guest prints only messages with this mark. */
#define ALWAYS "<0>"

static void puts_raw(const char *s) {
    sc3(SYS_write, 1, (long)s, (long)slen(s));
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

static int read_exact(long fd, uint8_t *dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        long r = sc3(SYS_read, fd, (long)(dst + got), (long)(n - got));
        if (r <= 0) return 0;
        got += (size_t)r;
    }
    return 1;
}

static int write_exact(long fd, const uint8_t *src, size_t n, uint64_t *pos) {
    size_t sent = 0;
    while (sent < n) {
        long w = sc3(SYS_write, fd, (long)(src + sent), (long)(n - sent));
        if (w <= 0) return 0;
        sent += (size_t)w;
        if (pos) *pos += (uint64_t)w;
    }
    return 1;
}

static uint32_t get_le32(const uint8_t *p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static void put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF);
    p[3] = (uint8_t)((v >> 24) & 0xFF);
}

/* Device identity comes from the VMM. Never execute a workspace script
 * selected by the contents of the persistent volume. */
static int has_serial(int index, const char *expected) {
    char path[] = "/sys/class/block/vda/serial";
    path[sizeof("/sys/class/block/vd") - 1] = (char)('a' + index);
    long fd = sc4(SYS_openat, AT_FDCWD, (long)path, O_RDONLY, 0);
    if (fd < 0) return 0;
    char buf[32];
    long n = sc3(SYS_read, fd, (long)buf, sizeof(buf));
    sc1(SYS_close, fd);
    if (n > 0 && buf[n - 1] == '\n') n--;
    size_t elen = slen(expected);
    if (n != (long)elen) return 0;
    for (long i = 0; i < n; i++) {
        if (buf[i] != expected[i]) return 0;
    }
    return 1;
}

static int is_workspace(int index) {
    return has_serial(index, "cranos-blk-rw");
}

static int has_magic(const uint8_t *b) {
    const char *m = "CRWS0001";
    for (int i = 0; i < 8; i++) {
        if (b[i] != (uint8_t)m[i]) return 0;
    }
    return 1;
}

static int safe_rel_path(const char *p, size_t len) {
    if (len == 0 || len > MAX_PATH || p[0] == '/') return 0;
    size_t seg_start = 0;
    int depth = 0;
    for (size_t i = 0; i <= len; i++) {
        if (i == len || p[i] == '/') {
            size_t seg_len = i - seg_start;
            if (seg_len == 0) return 0;
            if (seg_len == 1 && p[seg_start] == '.') return 0;
            if (seg_len == 2 && p[seg_start] == '.' && p[seg_start + 1] == '.') return 0;
            if (i < len) {
                depth++;
                if (depth > MAX_DEPTH) return 0;
            }
            seg_start = i + 1;
        }
    }
    return 1;
}

static void mkdir_parents(char *full_path) {
    for (size_t i = 6; full_path[i]; i++) {
        if (full_path[i] == '/') {
            full_path[i] = '\0';
            sc2(SYS_mkdir, (long)full_path, 0755);
            full_path[i] = '/';
        }
    }
}

static int join_path(char *dst, size_t cap, const char *a, const char *b) {
    size_t la = slen(a);
    size_t lb = slen(b);
    int need_sep = (la > 0 && a[la - 1] != '/') ? 1 : 0;
    if (la + (size_t)need_sep + lb + 1 > cap) return 0;
    size_t k = 0;
    for (size_t i = 0; i < la; i++) dst[k++] = a[i];
    if (need_sep) dst[k++] = '/';
    for (size_t i = 0; i < lb; i++) dst[k++] = b[i];
    dst[k] = '\0';
    return 1;
}

static int is_dot_entry(const char *s) {
    return (s[0] == '.' && s[1] == '\0') || (s[0] == '.' && s[1] == '.' && s[2] == '\0');
}

static void skip_bytes(long fd, uint32_t rem) {
    while (rem > 0) {
        size_t chunk = rem > sizeof(io_buf) ? sizeof(io_buf) : rem;
        if (!read_exact(fd, io_buf, chunk)) return;
        rem -= (uint32_t)chunk;
    }
}

static int unpack_workspace(long ws_fd, uint32_t count) {
    if (count > MAX_FILES) return -1;
    int unpacked = 0;
    for (uint32_t i = 0; i < count; i++) {
        uint8_t meta[8];
        if (!read_exact(ws_fd, meta, 8)) break;
        uint32_t plen = get_le32(meta);
        uint32_t dlen = get_le32(meta + 4);
        if (plen == 0 || plen > MAX_PATH || (uint64_t)dlen > MAX_FILE_BYTES) {
            return -1;
        }
        char rel[MAX_PATH + 1];
        if (!read_exact(ws_fd, (uint8_t *)rel, plen)) break;
        rel[plen] = '\0';
        char full[MAX_PATH + 16];
        if (!safe_rel_path(rel, plen) || !join_path(full, sizeof(full), "/work", rel)) {
            skip_bytes(ws_fd, dlen);
            continue;
        }
        mkdir_parents(full);
        long out = sc4(SYS_openat, AT_FDCWD, (long)full, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0755);
        uint32_t rem = dlen;
        int ok = out >= 0;
        while (rem > 0) {
            size_t chunk = rem > sizeof(io_buf) ? sizeof(io_buf) : rem;
            if (!read_exact(ws_fd, io_buf, chunk)) {
                ok = 0;
                break;
            }
            if (ok && !write_exact(out, io_buf, chunk, NULL)) {
                ok = 0;
            }
            rem -= (uint32_t)chunk;
        }
        if (out >= 0) sc1(SYS_close, out);
        if (ok) unpacked++;
    }
    return unpacked;
}

static void pack_dir(long ws_fd, uint64_t ws_cap, const char *dir_path, const char *rel_prefix, int depth, uint32_t *count, uint64_t *pos, int *err) {
    if (*err) return;
    if (depth > MAX_DEPTH) { *err = 1; return; }
    long dfd = sc4(SYS_openat, AT_FDCWD, (long)dir_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW, 0);
    if (dfd < 0) { *err = 1; return; }
    uint8_t dbuf[1024];
    while (!*err) {
        long n = sc3(SYS_getdents64, dfd, (long)dbuf, sizeof(dbuf));
        if (n < 0) *err = 1;
        if (n <= 0) break;
        long off = 0;
        while (off < n && !*err) {
            struct linux_dirent64 *de = (struct linux_dirent64 *)(dbuf + off);
            off += de->d_reclen;
            if (is_dot_entry(de->d_name)) continue;
            char child_full[MAX_PATH + 16];
            char child_rel[MAX_PATH + 1];
            if (!join_path(child_full, sizeof(child_full), dir_path, de->d_name)) { *err = 1; break; }
            if (rel_prefix[0]) {
                if (!join_path(child_rel, sizeof(child_rel), rel_prefix, de->d_name)) { *err = 1; break; }
            } else {
                if (!join_path(child_rel, sizeof(child_rel), "", de->d_name)) { *err = 1; break; }
            }
            if (de->d_type == DT_DIR) {
                pack_dir(ws_fd, ws_cap, child_full, child_rel, depth + 1, count, pos, err);
            } else if (de->d_type == DT_REG) {
                if (*count >= MAX_FILES) { *err = 1; break; }
                long ffd = sc4(SYS_openat, AT_FDCWD, (long)child_full, O_RDONLY | O_NOFOLLOW, 0);
                if (ffd < 0) { *err = 1; break; }
                long sz = sc3(SYS_lseek, ffd, 0, SEEK_END);
                uint32_t plen = (uint32_t)slen(child_rel);
                if (sz < 0
                    || (uint64_t)sz > MAX_FILE_BYTES
                    || plen == 0
                    || plen > MAX_PATH
                    || (*pos) + 8ULL + (uint64_t)plen + (uint64_t)sz > ws_cap
                    || sc3(SYS_lseek, ffd, 0, SEEK_SET) != 0) {
                    *err = 1;
                    sc1(SYS_close, ffd);
                    break;
                }
                uint32_t dlen = (uint32_t)sz;
                uint8_t meta[8];
                put_le32(meta, plen);
                put_le32(meta + 4, dlen);
                if (!write_exact(ws_fd, meta, 8, pos) || !write_exact(ws_fd, (const uint8_t *)child_rel, plen, pos)) {
                    *err = 1;
                    sc1(SYS_close, ffd);
                    break;
                }
                uint32_t rem = dlen;
                while (rem > 0) {
                    size_t chunk = rem > sizeof(io_buf) ? sizeof(io_buf) : rem;
                    if (!read_exact(ffd, io_buf, chunk) || !write_exact(ws_fd, io_buf, chunk, pos)) {
                        *err = 1;
                        break;
                    }
                    rem -= (uint32_t)chunk;
                }
                sc1(SYS_close, ffd);
                if (!*err) (*count)++;
            } else {
                *err = 1;
            }
        }
    }
    sc1(SYS_close, dfd);
}

static int pack_workspace(const char *ws_dev) {
    long ws_fd = sc4(SYS_openat, AT_FDCWD, (long)ws_dev, O_WRONLY, 0);
    if (ws_fd < 0) {
        puts_raw("VM_WS_OPEN_WR_ERR rc="); put_num(ws_fd); puts_raw("\n");
        return 1;
    }
    uint64_t ws_cap = 0;
    if (sc3(SYS_ioctl, ws_fd, (long)BLKGETSIZE64, (long)&ws_cap) != 0 || ws_cap < 4096ULL) {
        long end = sc3(SYS_lseek, ws_fd, 0, SEEK_END);
        ws_cap = end > 0 ? (uint64_t)end : (32ULL << 20);
        sc3(SYS_lseek, ws_fd, 0, SEEK_SET);
    }
    if (ws_cap > MAX_FILE_BYTES) ws_cap = MAX_FILE_BYTES;
    uint8_t hdr[12] = {'C','R','W','S','0','0','0','1',0,0,0,0};
    uint64_t pos = 0;
    uint32_t count = 0;
    int err = 0;
    if (!write_exact(ws_fd, hdr, 12, &pos)) {
        err = 1;
    } else {
        pack_dir(ws_fd, ws_cap, "/work/out", "", 0, &count, &pos, &err);
    }
    size_t rem_pad = (size_t)((4096ULL - (pos & 4095ULL)) & 4095ULL);
    if (!err && rem_pad > 0 && pos + (uint64_t)rem_pad <= ws_cap) {
        for (size_t i = 0; i < rem_pad; i++) io_buf[i] = 0;
        if (!write_exact(ws_fd, io_buf, rem_pad, &pos)) err = 1;
    }
    put_le32(hdr + 8, count);
    if (sc3(SYS_lseek, ws_fd, 0, SEEK_SET) != 0 || !write_exact(ws_fd, hdr, 12, NULL)) err = 1;
    if (sc1(SYS_fsync, ws_fd) < 0) err = 1;
    sc1(SYS_close, ws_fd);
    sc0(SYS_sync);
    puts_raw("VM_OUT_FILES="); put_num((long)count);
    puts_raw(" err="); put_num(err);
    puts_raw(" bytes="); put_num((long)pos);
    puts_raw(" cap="); put_num((long)ws_cap);
    puts_raw("\n");
    return err;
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
    for (;;) {
        long n = sc3(SYS_read, fd, (long)io_buf, 512);
        if (n <= 0) break;
        sc3(SYS_write, 1, (long)io_buf, n);
    }
    sc1(SYS_close, fd);
}

static void sleep_ms(long ms) {
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    sc2(SYS_nanosleep, (long)&ts, 0);
}

/* The writes in the memory of the guest, in KiB. */
static uint64_t unsent_kib(void) {
    static const char *const NAMES[] = {"\nDirty:", "\nWriteback:", "\nWritebackTmp:"};
    static char text[4096];
    size_t len = 0;
    uint64_t all = 0;
    /* Each processor has a part of these numbers. A write to this file adds them. */
    long fd = sc4(SYS_openat, AT_FDCWD, (long)"/proc/sys/vm/stat_refresh", O_WRONLY, 0);
    if (fd >= 0) {
        sc3(SYS_write, fd, (long)"1\n", 2);
        sc1(SYS_close, fd);
    }
    fd = sc4(SYS_openat, AT_FDCWD, (long)"/proc/meminfo", O_RDONLY, 0);
    if (fd < 0) return 0;
    for (long n; len < sizeof(text) - 1 && (n = sc3(SYS_read, fd, (long)(text + len), (long)(sizeof(text) - 1 - len))) > 0;) {
        len += (size_t)n;
    }
    sc1(SYS_close, fd);
    text[len] = '\0';
    for (size_t i = 0; i < sizeof(NAMES) / sizeof(NAMES[0]); i++) {
        size_t size = slen(NAMES[i]);
        for (size_t at = 0; at + size < len; at++) {
            size_t same = 0;
            while (same < size && text[at + same] == NAMES[i][same]) same++;
            if (same < size) continue;
            uint64_t part = 0;
            for (at += size; text[at] == ' '; at++) {}
            for (; text[at] >= '0' && text[at] <= '9'; at++) part = part * 10 + (uint64_t)(text[at] - '0');
            all += part;
            break;
        }
    }
    return all;
}

/* A service can outlive its program with an open file. sync() waits for a disk. It only starts the writes to
 * a folder of the host. files_written.h does the same for a copy of the memory. */
static void send_all_writes(void) {
    for (int i = 0; i < 1000; i++) {
        sc0(SYS_sync);
        if (unsent_kib() == 0) return;
        sleep_ms(5);
    }
    puts_raw(ALWAYS "FILES_LEFT\n");
}

static int is_intel_cpu(void) {
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
    __asm__ volatile("cpuid" : "+a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx));
    return ebx == 0x756e6547U; /* "Genu" from "GenuineIntel" */
}

static long hypercall(long nr, long a1, long a2) {
    register long rax __asm__("rax") = nr;
    register long rbx __asm__("rbx") = a1;
    register long rcx __asm__("rcx") = a2;
    if (is_intel_cpu()) {
        __asm__ volatile("vmcall" : "+a"(rax) : "b"(rbx), "c"(rcx) : "memory");
    } else {
        __asm__ volatile("vmmcall" : "+a"(rax) : "b"(rbx), "c"(rcx) : "memory");
    }
    return rax;
}

static void shutdown_vm(long code) {
    (void)hypercall((long)HC_SHUTDOWN, code, 0L);
    sc1(SYS_exit, code);
    for (;;) __asm__ volatile("hlt");
}

static int run(char *argv[], const char *home_env, const char *log_path) {
    long pid = sc0(SYS_fork);
    if (pid < 0) return 125;
    if (pid == 0) {
        if (log_path) {
            long lfd = sc4(SYS_openat, AT_FDCWD, (long)log_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
            if (lfd >= 0) {
                sc2(SYS_dup2, lfd, 1);
                sc2(SYS_dup2, lfd, 2);
                if (lfd > 2) sc1(SYS_close, lfd);
            }
        }
        char *envp[14];
        int ei = 0;
        envp[ei++] = tc_mounted
            ? "PATH=/opt/toolchain/rust/bin:/opt/toolchain/bin:/mnt/rust/bin:/usr/local/bin:/usr/bin:/bin"
            : "PATH=/mnt/rust/bin:/usr/local/bin:/usr/bin:/bin";
        envp[ei++] = tc_mounted
            ? "LD_LIBRARY_PATH=/opt/toolchain/rust/lib:/opt/toolchain/lib:/mnt/rust/lib:/mnt/usr/lib"
            : "LD_LIBRARY_PATH=/mnt/rust/lib:/mnt/usr/lib";
        envp[ei++] = (char *)home_env;
        envp[ei++] = "TMPDIR=/tmp";
        envp[ei++] = "CARGO_NET_OFFLINE=true";
        envp[ei++] = "RUSTUP_HOME=/tmp/rustup";
        if (cache_mounted) {
            envp[ei++] = "CRANOS_BUILDER_CACHE=/cache";
            envp[ei++] = "CARGO_HOME=/cache/cargo";
            envp[ei++] = "CARGO_TARGET_DIR=/cache/target";
            envp[ei++] = "CRANOS_CACHE_ATTACHED=1";
        } else {
            envp[ei++] = "CRANOS_CACHE_ATTACHED=0";
        }
        if (tc_mounted) {
            envp[ei++] = "CRANOS_TOOLCHAIN_DIR=/opt/toolchain";
            envp[ei++] = "CRANOS_TOOLCHAIN_ATTACHED=1";
        } else {
            envp[ei++] = "CRANOS_TOOLCHAIN_ATTACHED=0";
        }
        envp[ei] = NULL;
        long erc = sc3(SYS_execve, (long)argv[0], (long)argv, (long)envp);
        puts_raw("EXEC_ERR rc="); put_num(erc); puts_raw("\n");
        sc1(SYS_exit, 127);
    }
    int status = 0;
    long waited;
    do {
        waited = sc4(SYS_wait4, pid, (long)&status, 0, 0);
    } while (waited == -4); /* EINTR */
    if (waited != pid) return 125;
    return (status & 0x7F) == 0 ? ((status >> 8) & 0xFF) : (128 + (status & 0x7F));
}

static int run_bash(const char *script_path, const char *home_env, const char *log_path) {
    char *argv[] = {"/usr/bin/bash", (char *)script_path, NULL};
    return run(argv, home_env, log_path);
}

/* The kernel can add newer guest tools to this start disk. They take the place of the copies in the
 * image. See scripts/linux_app/guest_tools.c. */
static int take_guest_tools(void) {
    char *argv[] = {"/tools/guest_tools", NULL};
    long fd = sc4(SYS_openat, AT_FDCWD, (long)argv[0], O_RDONLY, 0);
    if (fd < 0) return 0;
    sc1(SYS_close, fd);
    return run(argv, "HOME=/tmp", NULL);
}

void _start(void) {
    puts_raw("CRANOS_BUILDER_INIT\n");
    // Set the application clock before mounting any writable filesystem.
    // Older hosts and non-application workspaces can decline the request.
    long utc = hypercall((long)HC_CLOCK, 0L, 0L);
    if (utc > 0) {
        long now[2] = {utc, 0};
        sc2(SYS_clock_settime, 0, (long)now);
    }
    sc2(SYS_mkdir, (long)"/dev", 0755);
    sc2(SYS_mkdir, (long)"/mnt", 0755);
    sc2(SYS_mkdir, (long)"/tmp", 0755);
    sc2(SYS_mkdir, (long)"/work", 0755);
    sc2(SYS_mkdir, (long)"/proc", 0755);

    long rc_dev = sc5(SYS_mount, (long)"devtmpfs", (long)"/dev", (long)"devtmpfs", 0, 0);
    long kmsg = sc4(SYS_openat, AT_FDCWD, (long)"/dev/kmsg", O_WRONLY, 0);
    if (kmsg >= 0) {
        sc2(SYS_dup2, kmsg, 1);
        sc2(SYS_dup2, kmsg, 2);
        if (kmsg > 2) sc1(SYS_close, kmsg);
    }
    long rc_tmp = sc5(SYS_mount, (long)"tmpfs", (long)"/tmp", (long)"tmpfs", 0, (long)"size=50%");
    long rc_work = sc5(SYS_mount, (long)"tmpfs", (long)"/work", (long)"tmpfs", 0, (long)"size=75%");
    long rc_proc = sc5(SYS_mount, (long)"proc", (long)"/proc", (long)"proc", 0, 0);
    puts_raw("MOUNTS dev="); put_num(rc_dev);
    puts_raw(" tmp="); put_num(rc_tmp);
    puts_raw(" work="); put_num(rc_work);
    puts_raw(" proc="); put_num(rc_proc);
    puts_raw("\n");

    long mod_fd = sc4(SYS_openat, AT_FDCWD, (long)"/virtio_mmio.ko", O_RDONLY, 0);
    long rc_mod = -1;
    if (mod_fd >= 0) {
        rc_mod = sc3(SYS_finit_module, mod_fd, (long)"device=4K@0xd0001000:5 device=4K@0xd0002000:6 device=4K@0xd0003000:7 device=4K@0xd0004000:3 device=4K@0xd0005000:3 device=4K@0xd0006000:3 device=4K@0xd0007000:3", 0);
        sc1(SYS_close, mod_fd);
    }
    puts_raw("VIRTIO_MMIO_MOD fd="); put_num(mod_fd);
    puts_raw(" rc="); put_num(rc_mod);
    puts_raw("\n");

    // Probe by role. A writable ext4 home must never become the root image,
    // even if Linux assigns it vda before the read-only installation.
    sc2(SYS_mkdir, (long)"/sys", 0755);
    if (sc5(SYS_mount, (long)"sysfs", (long)"/sys", (long)"sysfs", 0, 0) != 0) {
        shutdown_vm(1);
        return;
    }
    const char *disks[] = {"/dev/vda", "/dev/vdb", "/dev/vdc", "/dev/vdd", "/dev/vde", "/dev/vdf"};
    const char *ws_dev = "";
    const char *cache_dev = "";
    const char *tc_dev = "";
    long rc_mnt = -1;
    long rc_cache = -1;
    long rc_tc = -1;
    for (int i = 0; i < 80; i++) {
        for (int j = 0; j < 6; j++) {
            long fd = sc4(SYS_openat, AT_FDCWD, (long)disks[j], O_RDONLY, 0);
            if (fd < 0) continue;
            int ro = 0;
            long check = sc3(SYS_ioctl, fd, BLKROGET, (long)&ro);
            if (check == 0 && ro && has_serial(j, "cranos-bld-tc")) {
                if (rc_tc != 0) {
                    /* Only a guest with a toolchain gets this folder. In all others cranos_root puts a link to
                     * the programs of the image at /opt. */
                    sc2(SYS_mkdir, (long)"/opt", 0755);
                    sc2(SYS_mkdir, (long)"/opt/toolchain", 0755);
                    rc_tc = sc5(SYS_mount, (long)disks[j], (long)"/opt/toolchain", (long)"ext4", MS_RDONLY, 0);
                    if (rc_tc == 0) {
                        tc_mounted = 1;
                        tc_dev = disks[j];
                    }
                }
            } else if (check == 0 && ro && rc_mnt != 0) {
                rc_mnt = sc5(SYS_mount, (long)disks[j], (long)"/mnt", (long)"ext4", MS_RDONLY, 0);
            } else if (check == 0 && !ro && is_workspace(j)) {
                ws_dev = disks[j];
            } else if (check == 0 && !ro && has_serial(j, "cranos-bld-cache")) {
                if (rc_cache != 0) {
                    sc2(SYS_mkdir, (long)"/cache", 0755);
                    rc_cache = sc5(SYS_mount, (long)disks[j], (long)"/cache", (long)"ext4", 0, 0);
                    if (rc_cache == 0) {
                        cache_mounted = 1;
                        cache_dev = disks[j];
                        sc2(SYS_mkdir, (long)"/cache/cargo", 0755);
                        sc2(SYS_mkdir, (long)"/cache/target", 0755);
                        sc2(SYS_mkdir, (long)"/cache/tmp", 0755);
                    }
                }
            }
            sc1(SYS_close, fd);
        }
        /* Linux adds every disk before this program starts, so the first pass finds all of them. One more pass
         * would let each program wait for 10 ms. */
        if (rc_mnt == 0 && (ws_dev[0] || i >= 3)) break;
        sleep_ms(10);
    }
    sc2(SYS_umount2, (long)"/sys", 0);
    puts_raw("MOUNT_ROOT rc="); put_num(rc_mnt);
    puts_raw(" ws="); puts_raw(ws_dev);
    puts_raw(" cache="); puts_raw(cache_dev);
    puts_raw(" tc="); puts_raw(tc_dev);
    puts_raw("\n");
    if (rc_mnt != 0) {
        puts_raw(ALWAYS "MOUNT_ROOT_FAILED\n");
        sleep_ms(50);
        shutdown_vm(1);
    }

    sc2(SYS_symlink, (long)"/mnt/usr", (long)"/usr");
    sc2(SYS_symlink, (long)"/mnt/usr/lib", (long)"/lib");
    sc2(SYS_symlink, (long)"/mnt/usr/lib", (long)"/lib64");
    sc2(SYS_symlink, (long)"/mnt/usr/bin", (long)"/bin");
    if (take_guest_tools() != 0) {
        puts_raw(ALWAYS "GUEST_TOOLS_FAILED\n");
        sleep_ms(50);
        shutdown_vm(1);
    }

    long ws_fd = -1;
    for (int i = 0; i < 30; i++) {
        ws_fd = sc4(SYS_openat, AT_FDCWD, (long)ws_dev, O_RDONLY, 0);
        if (ws_fd >= 0) break;
        sleep_ms(10);
    }
    uint8_t hdr[12] = {0};
    int ws_mode = 0;
    uint32_t ws_count = 0;
    if (ws_fd >= 0) {
        if (read_exact(ws_fd, hdr, 12) && has_magic(hdr)) {
            ws_mode = 1;
            ws_count = get_le32(hdr + 8);
        } else {
            sc1(SYS_close, ws_fd);
        }
    }

    if (ws_mode) {
        sc2(SYS_mkdir, (long)"/work/out", 0755);
        int unpacked = unpack_workspace(ws_fd, ws_count);
        sc1(SYS_close, ws_fd);
        puts_raw("VM_WS_UNPACKED="); put_num(unpacked); puts_raw("\n");
        if (ws_count != (uint32_t)unpacked || sc1(SYS_chdir, (long)"/work") < 0) {
            puts_raw(ALWAYS "VM_WORKSPACE_INPUT_FAILED\n");
            shutdown_vm(3);
            return;
        }
        int code = run_bash("/work/.cmd.sh", "HOME=/work", "/work/out/.vm_log.txt");
        long sfd = sc4(SYS_openat, AT_FDCWD, (long)"/work/out/.vm_status.txt", O_WRONLY | O_CREAT | O_TRUNC, 0644);
        int status_err = sfd < 0;
        if (sfd >= 0) {
            char sb[16];
            int si = 0;
            int v = code;
            if (v <= 0) {
                sb[si++] = '0';
            } else {
                char rev[16];
                int ri = 0;
                while (v > 0 && ri < 15) {
                    rev[ri++] = (char)('0' + (v % 10));
                    v /= 10;
                }
                while (ri > 0) sb[si++] = rev[--ri];
            }
            sb[si++] = '\n';
            status_err = !write_exact(sfd, (const uint8_t *)sb, si, NULL);
            sc1(SYS_close, sfd);
        }
        puts_raw("VM_EXEC_STATUS="); put_num(code); puts_raw("\n");
        int pack_err = pack_workspace(ws_dev);
        if (cache_mounted) {
            send_all_writes();
            long um_rc = sc2(SYS_umount2, (long)"/cache", 0);
            sc0(SYS_sync);
            puts_raw("VM_CACHE_UMOUNT rc="); put_num(um_rc); puts_raw("\n");
        }
        puts_raw("CRANOS_VM_EXEC_DONE\n");
        sleep_ms(20);
        shutdown_vm((pack_err || status_err) ? 3 : (code == 0 ? 0 : 2));
    }

    int code = run_bash("/mnt/run_builder.sh", "HOME=/tmp", NULL);
    send_all_writes();
    puts_raw("BUILDER_STATUS="); put_num(code); puts_raw("\n");
    dump_file("/tmp/slot_b/SLOTB.MET");
    puts_raw("CRANOS_BUILDER_DONE\n");
    sleep_ms(20);
    shutdown_vm(code == 0 ? 0 : 2);
}
