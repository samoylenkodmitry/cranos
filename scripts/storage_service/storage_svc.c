/*
 * CranOS isolated single-owner multi-FS storage-service daemon (`/init`).
 *
 * Mounts exclusively leased VirtIO-blk partitions (`/sys/block/vd*` whose serial
 * follows `p<slot>:<vol>:<fs>:<rw|ro>`) under `/srv/parts/<vol>` using native
 * Linux filesystem drivers (ext4, ntfs3, btrfs, xfs, exfat, vfat, f2fs, iso9660),
 * announces mounted volumes via HC_STORAGE_SVC_HELLO, and serves host-validated
 * VFS2 POSIX RO+RW RPCs over a 1 MiB bulk shared buffer via HC_STORAGE_SVC_RECV
 * and HC_STORAGE_SVC_SEND.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#define HC_SHUTDOWN          0xC4A00003ULL
#define HC_STORAGE_SVC_HELLO 0xC4A00015ULL
#define HC_STORAGE_SVC_RECV  0xC4A00016ULL
#define HC_STORAGE_SVC_SEND  0xC4A00017ULL

#define VFS2_MAGIC       0x56465332U
#define VFS_HEADER_BYTES 32U
#define VFS_BUF_BYTES    (1024U * 1024U)
#define VFS_MAX_PAYLOAD  (VFS_BUF_BYTES - VFS_HEADER_BYTES)

#define OP_STAT         1U
#define OP_READDIR      2U
#define OP_READ         3U
#define OP_WRITE        4U
#define OP_CREATE       5U
#define OP_MKDIR        6U
#define OP_UNLINK       7U
#define OP_RMDIR        8U
#define OP_RENAME       9U
#define OP_TRUNCATE     10U
#define OP_CHMOD        11U
#define OP_SYMLINK      12U
#define OP_READLINK     13U
#define OP_STATFS       14U
#define OP_FSYNC        15U
#define OP_UTIMENS      16U
#define OP_FALLOCATE    17U
#define OP_SYNC_UNMOUNT 250U

#define FLAG_IS_DIR     (1U << 0)
#define FLAG_IS_SYMLINK (1U << 1)
#define FLAG_WRITABLE   (1U << 2)

#define MAX_PARTS 16

struct mounted_part {
    char vol[32];
    char fs[16];
    char mp[96];
    int rw;
};

static struct mounted_part g_parts[MAX_PARTS];
static int g_part_count = 0;

static inline uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    uint64_t ret = nr;
    __asm__ volatile(
        "vmmcall"
        : "+a"(ret)
        : "b"(rbx), "c"(rcx)
        : "memory", "cc");
    return ret;
}

#ifdef STORAGE_TEST_FAULTS
#include <signal.h>
#include <sys/mman.h>

/* A page fault in a hypercall gives back one page, so every page of a frame interrupts the call. */
static void give_page_back(int sig, siginfo_t *info, void *context) {
    (void)sig;
    (void)context;
    void *page = (void *)((uintptr_t)info->si_addr & ~(uintptr_t)4095);
    if (mprotect(page, 4096, PROT_READ | PROT_WRITE) != 0) _exit(1);
}

static uint64_t buffer_call(uint64_t nr, uint8_t *buf, uint64_t len) {
    struct sigaction action = {.sa_sigaction = give_page_back, .sa_flags = SA_SIGINFO};
    if (sigaction(SIGSEGV, &action, NULL) != 0 || mprotect(buf, VFS_BUF_BYTES, PROT_NONE) != 0) _exit(1);
    uint64_t ret = vmcall2(nr, (uint64_t)(uintptr_t)buf, len);
    if (mprotect(buf, VFS_BUF_BYTES, PROT_READ | PROT_WRITE) != 0) _exit(1);
    return ret;
}
#else
static uint64_t buffer_call(uint64_t nr, uint8_t *buf, uint64_t len) {
    return vmcall2(nr, (uint64_t)(uintptr_t)buf, len);
}
#endif

static inline uint16_t rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static inline uint32_t rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t rd_u64(const uint8_t *p) {
    return (uint64_t)rd_u32(p) | ((uint64_t)rd_u32(p + 4) << 32);
}

static inline void wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
}

static inline void wr_i16(uint8_t *p, int16_t v) {
    wr_u16(p, (uint16_t)v);
}

static inline void wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF);
    p[3] = (uint8_t)((v >> 24) & 0xFF);
}

static inline void wr_u64(uint8_t *p, uint64_t v) {
    wr_u32(p, (uint32_t)(v & 0xFFFFFFFFU));
    wr_u32(p + 4, (uint32_t)(v >> 32));
}

static int16_t errno_to_status(int e) {
    if (e <= 0 || e > 4096) return -5;
    return (int16_t)(-e);
}

static void write_reply_hdr(
    uint8_t *buf,
    uint16_t op,
    int16_t status,
    uint64_t arg0,
    uint32_t arg1,
    uint32_t payload_len,
    uint32_t aux0,
    uint32_t aux1
) {
    wr_u32(buf + 0, VFS2_MAGIC);
    wr_u16(buf + 4, op);
    wr_i16(buf + 6, status);
    wr_u64(buf + 8, arg0);
    wr_u32(buf + 16, arg1);
    wr_u32(buf + 20, payload_len);
    wr_u32(buf + 24, aux0);
    wr_u32(buf + 28, aux1);
}

static int build_local_path(const char *svc_path, size_t len, char *out, size_t out_cap) {
    if (len == 0 || svc_path[0] != '/' || len > 512) return -EINVAL;
    for (size_t i = 0; i < len; i++) {
        if (svc_path[i] == '\0') return -EINVAL;
        if (svc_path[i] == '.' && i + 1 < len && svc_path[i + 1] == '.'
            && (i == 0 || svc_path[i - 1] == '/')
            && (i + 2 == len || svc_path[i + 2] == '/')) {
            return -EACCES;
        }
    }
    int n = snprintf(out, out_cap, "/srv/parts%.*s", (int)len, svc_path);
    if (n <= 0 || (size_t)n >= out_cap) return -ENAMETOOLONG;
    return 0;
}

static void mount_all_leased_partitions(char *report, size_t report_cap) {
    mkdir("/srv", 0755);
    mkdir("/srv/parts", 0755);
    report[0] = '\0';
    size_t rlen = 0;

    DIR *d = opendir("/sys/block");
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && g_part_count < MAX_PARTS) {
        if (strncmp(de->d_name, "vd", 2) != 0) continue;
        char serial_path[300];
        snprintf(serial_path, sizeof(serial_path), "/sys/block/%s/serial", de->d_name);
        int fd = open(serial_path, O_RDONLY);
        if (fd < 0) continue;
        char serial[64];
        ssize_t n = read(fd, serial, sizeof(serial) - 1);
        close(fd);
        if (n <= 0) continue;
        while (n > 0 && (serial[n - 1] == '\n' || serial[n - 1] == '\r' || serial[n - 1] == '\0')) n--;
        serial[n] = '\0';

        /* Expected serial format: p<slot>:<vol>:<fs>:<rw|ro> */
        if (serial[0] != 'p') continue;
        char *c1 = strchr(serial, ':');
        if (!c1) continue;
        char *vol = c1 + 1;
        char *c2 = strchr(vol, ':');
        if (!c2) continue;
        *c2 = '\0';
        char *fs = c2 + 1;
        char *c3 = strchr(fs, ':');
        if (!c3) continue;
        *c3 = '\0';
        char *mode = c3 + 1;
        int want_rw = (strcmp(mode, "rw") == 0);

        char dev_path[300];
        snprintf(dev_path, sizeof(dev_path), "/dev/%s", de->d_name);
        char mp[96];
        snprintf(mp, sizeof(mp), "/srv/parts/%s", vol);
        mkdir(mp, 0755);

        unsigned long mflags = MS_NOATIME | MS_NODEV | MS_NOSUID | (want_rw ? 0UL : MS_RDONLY);
        const char *opts = "";
        const char *ro_opts = "";
        if (strcmp(fs, "ext4") == 0) {
            if (want_rw) {
                opts = "commit=1,errors=remount-ro";
            } else {
                opts = "noload";
            }
            ro_opts = "noload";
        } else if (strcmp(fs, "ntfs3") == 0) {
            opts = "iocharset=utf8";
            ro_opts = "iocharset=utf8";
        } else if (strcmp(fs, "vfat") == 0 || strcmp(fs, "exfat") == 0) {
            opts = "iocharset=utf8";
            ro_opts = "iocharset=utf8";
        }

        int actual_rw = want_rw;
        int rc = mount(dev_path, mp, fs, mflags, opts);
        if (rc != 0 && opts[0] != '\0') {
            rc = mount(dev_path, mp, fs, mflags, "");
        }
        if (rc != 0 && want_rw) {
            /* Graceful read-only fallback (e.g. dirty NTFS Windows fast-startup flag). */
            actual_rw = 0;
            rc = mount(dev_path, mp, fs, MS_NOATIME | MS_NODEV | MS_NOSUID | MS_RDONLY, ro_opts);
            if (rc != 0 && ro_opts[0] != '\0') {
                rc = mount(dev_path, mp, fs, MS_NOATIME | MS_NODEV | MS_NOSUID | MS_RDONLY, "");
            }
        }
        if (rc != 0) {
            fprintf(stderr, "[storage-svc] mount %s (%s) -> %s failed: %s\n",
                    dev_path, fs, mp, strerror(errno));
            continue;
        }
        struct mounted_part *p = &g_parts[g_part_count++];
        snprintf(p->vol, sizeof(p->vol), "%s", vol);
        snprintf(p->fs, sizeof(p->fs), "%s", fs);
        snprintf(p->mp, sizeof(p->mp), "%s", mp);
        p->rw = actual_rw;
        fprintf(stderr, "[storage-svc] mounted %s (%s %s) at %s\n",
                dev_path, fs, actual_rw ? "rw" : "ro", mp);
        int wrote = snprintf(report + rlen, report_cap - rlen, "%s:%s\n",
                             vol, actual_rw ? "rw" : "ro");
        if (wrote > 0 && rlen + (size_t)wrote < report_cap) {
            rlen += (size_t)wrote;
        }
    }
    closedir(d);
}

static void sync_and_unmount_all(void) {
    if (g_part_count == 0) {
        return;
    }
    sync();
    for (int i = g_part_count - 1; i >= 0; i--) {
        if (umount2(g_parts[i].mp, 0) != 0) {
            umount2(g_parts[i].mp, MNT_DETACH);
        }
    }
    sync();
    fprintf(stderr, "[storage-svc] cleanly synced and unmounted %d partition(s)\n", g_part_count);
    fflush(stderr);
    g_part_count = 0;
}

static int compare_dirent_names(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static int handle_rpc(uint8_t *buf) {
    uint16_t op = rd_u16(buf + 4);
    uint64_t arg0 = rd_u64(buf + 8);
    uint32_t arg1 = rd_u32(buf + 16);
    uint32_t pay_len = rd_u32(buf + 20);
    uint32_t aux0 = rd_u32(buf + 24);
    uint8_t *pay = buf + VFS_HEADER_BYTES;

    if (op == OP_SYNC_UNMOUNT) {
        sync_and_unmount_all();
        write_reply_hdr(buf, op, 0, 0, 0, 0, 0, 0);
        return 1; /* request clean exit after sending reply */
    }

    char path1[640];
    char path2[640];

    switch (op) {
    case OP_STAT: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        struct stat st;
        if (lstat(path1, &st) != 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        uint32_t flags = 0;
        if (S_ISDIR(st.st_mode)) flags |= FLAG_IS_DIR;
        if (S_ISLNK(st.st_mode)) flags |= FLAG_IS_SYMLINK;
        uint32_t mtime_u32 = (st.st_mtime > 0) ? (uint32_t)st.st_mtime : 0U;
        write_reply_hdr(buf, op, 0, (uint64_t)st.st_size, flags, 0, (uint32_t)st.st_mode, mtime_u32);
        return 0;
    }
    case OP_READDIR: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        DIR *d = opendir(path1);
        if (!d) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        size_t cap = 64, cnt = 0;
        char **names = malloc(cap * sizeof(char *));
        if (!names) { closedir(d); write_reply_hdr(buf, op, -ENOMEM, 0, 0, 0, 0, 0); return 0; }
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0) continue;
            if (cnt == cap) {
                cap *= 2;
                char **nn = realloc(names, cap * sizeof(char *));
                if (!nn) break;
                names = nn;
            }
            names[cnt] = strdup(de->d_name);
            if (names[cnt]) cnt++;
        }
        closedir(d);
        qsort(names, cnt, sizeof(char *), compare_dirent_names);

        uint32_t limit = arg1;
        if (limit == 0 || limit > VFS_MAX_PAYLOAD) limit = VFS_MAX_PAYLOAD;
        uint32_t out_off = 0;
        uint32_t next_cursor = 0;
        size_t start = (arg0 < (uint64_t)cnt) ? (size_t)arg0 : cnt;
        for (size_t i = start; i < cnt; i++) {
            size_t nlen = strlen(names[i]);
            if (nlen > 0xFFFFU) continue;
            uint32_t rec_len = 12U + (uint32_t)nlen;
            if (out_off + rec_len > limit) {
                next_cursor = (uint32_t)i;
                break;
            }
            char child[1024];
            snprintf(child, sizeof(child), "%.*s/%.*s", 640, path1, 380, names[i]);
            struct stat st;
            uint8_t is_dir = 0;
            uint64_t sz = 0;
            if (lstat(child, &st) == 0) {
                is_dir = S_ISDIR(st.st_mode) ? 1U : 0U;
                sz = (uint64_t)st.st_size;
            }
            pay[out_off] = is_dir;
            pay[out_off + 1] = 0;
            wr_u16(pay + out_off + 2, (uint16_t)nlen);
            wr_u64(pay + out_off + 4, sz);
            memcpy(pay + out_off + 12, names[i], nlen);
            out_off += rec_len;
        }
        for (size_t i = 0; i < cnt; i++) free(names[i]);
        free(names);
        write_reply_hdr(buf, op, 0, 0, next_cursor, out_off, 0, 0);
        return 0;
    }
    case OP_READ: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        uint32_t want = arg1;
        if (want > VFS_MAX_PAYLOAD) want = VFS_MAX_PAYLOAD;
        int fd = open(path1, O_RDONLY);
        if (fd < 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        ssize_t n = pread(fd, pay, want, (off_t)arg0);
        int saved_err = errno;
        close(fd);
        if (n < 0) {
            write_reply_hdr(buf, op, errno_to_status(saved_err), 0, 0, 0, 0, 0);
            return 0;
        }
        write_reply_hdr(buf, op, 0, (uint64_t)n, 0, (uint32_t)n, 0, 0);
        return 0;
    }
    case OP_WRITE: {
        if (aux0 == 0 || aux0 > pay_len) {
            write_reply_hdr(buf, op, -EINVAL, 0, 0, 0, 0, 0);
            return 0;
        }
        int rc = build_local_path((const char *)pay, aux0, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        int fd = open(path1, O_WRONLY);
        if (fd < 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        size_t wlen = pay_len - aux0;
        ssize_t n = pwrite(fd, pay + aux0, wlen, (off_t)arg0);
        int saved_err = errno;
        close(fd);
        if (n < 0) {
            write_reply_hdr(buf, op, errno_to_status(saved_err), 0, 0, 0, 0, 0);
            return 0;
        }
        write_reply_hdr(buf, op, 0, (uint64_t)n, 0, 0, 0, 0);
        return 0;
    }
    case OP_CREATE: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        int oflags = O_CREAT | O_RDWR;
        if (aux0 & O_EXCL) oflags |= O_EXCL;
        if (aux0 & O_TRUNC) oflags |= O_TRUNC;
        mode_t mode = (mode_t)(arg1 ? (arg1 & 07777U) : 0644U);
        int fd = open(path1, oflags, mode);
        if (fd < 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        struct stat st;
        int st_rc = fstat(fd, &st);
        close(fd);
        if (st_rc != 0) {
            write_reply_hdr(buf, op, 0, 0, FLAG_WRITABLE, 0, (uint32_t)(S_IFREG | mode), 0);
            return 0;
        }
        write_reply_hdr(buf, op, 0, (uint64_t)st.st_size, FLAG_WRITABLE, 0,
                        (uint32_t)st.st_mode, (uint32_t)st.st_mtime);
        return 0;
    }
    case OP_MKDIR: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        mode_t mode = (mode_t)(arg1 ? (arg1 & 07777U) : 0755U);
        if (mkdir(path1, mode) != 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        write_reply_hdr(buf, op, 0, 0, FLAG_IS_DIR | FLAG_WRITABLE, 0, (uint32_t)(S_IFDIR | mode), 0);
        return 0;
    }
    case OP_UNLINK: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        int err = (unlink(path1) == 0) ? 0 : errno_to_status(errno);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_RMDIR: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        int err = (rmdir(path1) == 0) ? 0 : errno_to_status(errno);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_RENAME: {
        if (aux0 == 0 || aux0 >= pay_len) {
            write_reply_hdr(buf, op, -EINVAL, 0, 0, 0, 0, 0);
            return 0;
        }
        int r1 = build_local_path((const char *)pay, aux0, path1, sizeof(path1));
        int r2 = build_local_path((const char *)(pay + aux0), pay_len - aux0, path2, sizeof(path2));
        if (r1 < 0) { write_reply_hdr(buf, op, (int16_t)r1, 0, 0, 0, 0, 0); return 0; }
        if (r2 < 0) { write_reply_hdr(buf, op, (int16_t)r2, 0, 0, 0, 0, 0); return 0; }
        int err = (renameat2(AT_FDCWD, path1, AT_FDCWD, path2, arg1) == 0)
                      ? 0
                      : errno_to_status(errno);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_TRUNCATE: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        int err = (truncate(path1, (off_t)arg0) == 0) ? 0 : errno_to_status(errno);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_CHMOD: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        int err = (chmod(path1, (mode_t)(arg1 & 07777U)) == 0) ? 0 : errno_to_status(errno);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_SYMLINK: {
        if (aux0 == 0 || aux0 >= pay_len) {
            write_reply_hdr(buf, op, -EINVAL, 0, 0, 0, 0, 0);
            return 0;
        }
        int r1 = build_local_path((const char *)pay, aux0, path1, sizeof(path1));
        if (r1 < 0) { write_reply_hdr(buf, op, (int16_t)r1, 0, 0, 0, 0, 0); return 0; }
        size_t tlen = pay_len - aux0;
        if (tlen >= sizeof(path2)) { write_reply_hdr(buf, op, -ENAMETOOLONG, 0, 0, 0, 0, 0); return 0; }
        memcpy(path2, pay + aux0, tlen);
        path2[tlen] = '\0';
        int err = (symlink(path2, path1) == 0) ? 0 : errno_to_status(errno);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_READLINK: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        ssize_t n = readlink(path1, (char *)pay, VFS_MAX_PAYLOAD);
        if (n < 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        write_reply_hdr(buf, op, 0, (uint64_t)n, 0, (uint32_t)n, 0, 0);
        return 0;
    }
    case OP_STATFS: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        struct statvfs sv;
        if (statvfs(path1, &sv) != 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        wr_u64(pay + 0, (uint64_t)sv.f_blocks);
        wr_u64(pay + 8, (uint64_t)sv.f_bfree);
        wr_u64(pay + 16, (uint64_t)sv.f_bavail);
        wr_u64(pay + 24, (uint64_t)sv.f_files);
        wr_u64(pay + 32, (uint64_t)sv.f_ffree);
        wr_u64(pay + 40, (uint64_t)(sv.f_frsize ? sv.f_frsize : sv.f_bsize));
        write_reply_hdr(buf, op, 0, 0, 0, 48U, 0, 0);
        return 0;
    }
    case OP_FSYNC: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        int fd = open(path1, O_RDONLY);
        if (fd < 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        int err = (fsync(fd) == 0) ? 0 : errno_to_status(errno);
        close(fd);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_UTIMENS: {
        int rc = build_local_path((const char *)pay, pay_len, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        struct timespec ts[2];
        ts[0].tv_sec = (time_t)arg0;
        ts[0].tv_nsec = (long)arg1;
        ts[1].tv_sec = (time_t)arg0;
        ts[1].tv_nsec = (long)arg1;
        int err = (utimensat(AT_FDCWD, path1, ts, AT_SYMLINK_NOFOLLOW) == 0)
                      ? 0
                      : errno_to_status(errno);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_FALLOCATE: {
        if (aux0 == 0 || aux0 + 8 != pay_len) {
            write_reply_hdr(buf, op, -EINVAL, 0, 0, 0, 0, 0);
            return 0;
        }
        int rc = build_local_path((const char *)pay, aux0, path1, sizeof(path1));
        if (rc < 0) { write_reply_hdr(buf, op, (int16_t)rc, 0, 0, 0, 0, 0); return 0; }
        uint64_t flen = rd_u64(pay + aux0);
        int fd = open(path1, O_WRONLY);
        if (fd < 0) {
            write_reply_hdr(buf, op, errno_to_status(errno), 0, 0, 0, 0, 0);
            return 0;
        }
        int err = (fallocate(fd, (int)arg1, (off_t)arg0, (off_t)flen) == 0)
                      ? 0
                      : errno_to_status(errno);
        close(fd);
        write_reply_hdr(buf, op, (int16_t)err, 0, 0, 0, 0, 0);
        return 0;
    }
    default:
        write_reply_hdr(buf, op, -ENOSYS, 0, 0, 0, 0, 0);
        return 0;
    }
}

int main(void) {
    mkdir("/proc", 0755);
    mkdir("/sys", 0755);
    mkdir("/dev", 0755);
    mount("proc", "/proc", "proc", 0, "");
    mount("sysfs", "/sys", "sysfs", 0, "");
    mount("devtmpfs", "/dev", "devtmpfs", 0, "");

    char report[2048];
    mount_all_leased_partitions(report, sizeof(report));

    uint64_t confirmed = vmcall2(HC_STORAGE_SVC_HELLO, (uint64_t)(uintptr_t)report, strlen(report));
    fprintf(stderr, "[storage-svc] HELLO confirmed=%llu\n", (unsigned long long)confirmed);
    fflush(stderr);

    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, 4096, VFS_BUF_BYTES) != 0 || !buf) {
        fprintf(stderr, "[storage-svc] OOM allocating 1 MiB RPC buffer\n");
        vmcall2(HC_SHUTDOWN, 1, 0);
        return 1;
    }
    /* Linux can still move a page later. The hypercall then raises a normal page fault. */
    memset(buf, 0, VFS_BUF_BYTES);

    unsigned idle_spins = 0;
    for (;;) {
        uint64_t got = buffer_call(HC_STORAGE_SVC_RECV, buf, VFS_BUF_BYTES);
        if (got == 0) {
            idle_spins++;
            if (idle_spins < 64) {
                __asm__ volatile("pause");
            } else if (idle_spins < 512) {
                struct timespec ts = {0, 100000}; /* 100 us hot-burst sleep */
                nanosleep(&ts, NULL);
            } else {
                struct timespec ts = {0, 2000000}; /* 2 ms low-overhead idle sleep */
                nanosleep(&ts, NULL);
            }
            continue;
        }
        if (got == UINT64_MAX) {
            break;
        }
        idle_spins = 0;
#ifdef STORAGE_TEST_EXIT_AFTER
        static unsigned requests;
        if (++requests > STORAGE_TEST_EXIT_AFTER) break;
#endif
        int should_exit = handle_rpc(buf);
        uint32_t out_pay = rd_u32(buf + 20);
        buffer_call(HC_STORAGE_SVC_SEND, buf, VFS_HEADER_BYTES + out_pay);
        if (should_exit) {
            break;
        }
    }

    sync_and_unmount_all();
    vmcall2(HC_SHUTDOWN, 0, 0);
    return 0;
}
