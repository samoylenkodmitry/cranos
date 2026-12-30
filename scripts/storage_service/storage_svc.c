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
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/openat2.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/xattr.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

#include "file_claims.h"
#include "stuck_request.h"
#include "home_marks.h"
#include "home_sum.h"
#include "../linux_app/host_clock.h"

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
#define OP_HOME_MARK    18U
#define OP_CLAIM_FILE   19U
#define OP_REPLACE      20U
#define OP_SYNC_VOLUME  21U
#define OP_OPEN_VOLUME  22U
#define OP_GIVE_CACHE   23U
/* `arg0` of OP_GIVE_CACHE: give the memory once, stay below a limit from now on, or grow again from now on. */
#define CACHE_ONCE  0U
#define CACHE_LIMIT 1U
#define CACHE_GROWS 2U
#define OP_SYNC_UNMOUNT 250U

#define FLAG_IS_DIR     (1U << 0)
#define FLAG_IS_SYMLINK (1U << 1)
#define FLAG_WRITABLE   (1U << 2)

/* The steps of OP_HOME_MARK. */
#define MARK_ASK    0U
#define MARK_WATCH  1U
#define MARK_KEEP   2U
#define MARK_FORGET 3U

/* The steps of OP_CLAIM_FILE. The last two are for a file that the desktop only reads. An older service answers
 * them without a place, so the desktop reads the file with OP_READ. */
#define CLAIM_LEAVE      0U
#define CLAIM_TAKE       1U
#define CLAIM_READ       2U
#define CLAIM_LEAVE_READ 3U
/* On the top folder of a volume. Only the administrator sees it. */
#define MARKS_ATTRIBUTE "trusted.cranos.homes"

#define GUEST_BASE_FEATURE "guest-base-v1"
#define FOLDER_OWNER_FEATURE "folder-owner-v1"
#define HOME_MARK_FEATURE "home-mark-v1"
#define HOME_SUM_FEATURE "home-sum-v1"
#define FILE_CLAIM_FEATURE "file-claim-v1"
#define REPLACE_FEATURE "replace-v1"
#define VOLUME_SYNC_FEATURE "volume-sync-v1"
#define GIVE_CACHE_FEATURE "give-cache-v1"
#define LIMIT_CACHE_FEATURE "limit-cache-v1"
#define OPEN_VOLUME_FEATURE "open-volume-v1"

/* OP_REPLACE: the old content gets the name of the new file. */
#define REPLACE_KEEP_OLD 1U
/* OP_REPLACE: the answer can come before a flush of the disk. */
#define REPLACE_LATER 2U
/* OP_STAT with this flag also gives the mark of a normal file. */
#define STAT_MARK 1U
#define FILE_MARK_BYTES 20U

#define MAX_PARTS 16

#ifndef STORAGE_ROOT
#define STORAGE_ROOT "/srv/parts"
#endif
#ifndef SERIALS
#define SERIALS "/sys/block"
#endif
/* The text of a disk: p<slot>:<vol>:<fs>:<mode>. */
#define SERIAL_BYTES 64

struct mounted_part {
    char vol[32];
    char fs[16];
    char device[300];
    char mp[96];
    int rw;
    /* The real path of `mp`. */
    char root[128];
    /* The marks lie on this volume, so they survive an eject. */
    int marked;
    /* Only ext4 tells whether another system mounted the volume. Other marks need the sum over the home. */
    int stamped;
    struct mount_stamp stamp;
    /* An ext4 volume with a journal. Linux mounts ext2 as ext4 too. */
    int journal;
    /* The disk refused changes, so a file can be old. An errno. */
    int failed;
};

static struct mounted_part g_parts[MAX_PARTS];
static int g_part_count = 0;
static struct marks g_marks;

/* A thread that brings the changes of one volume to the disk. A slow disk can need seconds, and the
 * requests of the programs go on in this time. */
struct volume_sync {
    pthread_t thread;
    /* The number from the request that started the thread. 0 means that there is no thread. */
    uint64_t number;
    int fd;
    int rw;
    int error;
    int done;
};
static struct volume_sync g_syncs[MAX_PARTS];

/* The looks at the file cache, see `give_cache_back`. */
static sem_t g_look, g_hurry;
static int g_looks, g_hurries;
/* This Linux can limit the cache, and CranOS wants the limit. */
static int g_can_limit, g_limit;

/* The first request after a look starts the next one. So a service without requests makes no wakes. */
static void plan_look(void) {
    if (!__atomic_exchange_n(&g_looks, 1, __ATOMIC_ACQ_REL)) sem_post(&g_look);
}

/* CranOS needs the memory now. The look has its own thread, so the next requests do not wait for it. */
static void hurry_look(void) {
    if (!__atomic_exchange_n(&g_hurries, 1, __ATOMIC_ACQ_REL)) sem_post(&g_hurry);
    plan_look();
}

#ifndef vmcall2
static inline uint64_t vmcall2(uint64_t nr, uint64_t rbx, uint64_t rcx) {
    uint64_t ret = nr;
    __asm__ volatile(
        "vmmcall"
        : "+a"(ret)
        : "b"(rbx), "c"(rcx)
        : "memory", "cc");
    return ret;
}
#endif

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
    int n = snprintf(out, out_cap, STORAGE_ROOT "%.*s", (int)len, svc_path);
    if (n <= 0 || (size_t)n >= out_cap) return -ENAMETOOLONG;
    return 0;
}

/*
 * The file of a request. `name` is relative to the open folder `dir`. A guest chooses the part of
 * the path below its granted folder, and it can create links there. No request of a guest follows
 * such a link, because the link can point out of the folder. The kernel of the guest resolves links
 * with OP_READLINK in its own tree.
 */
struct place {
    int dir;
    int guest;
    char *name;
    char path[640];
};

static int open_beneath(int dir, const char *name, int flags, mode_t mode) {
    struct open_how how = {
        .flags = (uint64_t)(unsigned)(flags | O_CLOEXEC),
        .mode = (flags & O_CREAT) ? mode : 0,
        .resolve = RESOLVE_BENEATH | RESOLVE_NO_SYMLINKS | RESOLVE_NO_MAGICLINKS,
    };
    return (int)syscall(SYS_openat2, dir, name, &how, sizeof(how));
}

/* `base` is the length of the granted folder in the path, or 0 for a request of the host. */
static int find_place(const uint8_t *svc_path, size_t len, uint32_t base, struct place *p) {
    p->dir = AT_FDCWD;
    p->guest = 0;
    p->name = p->path;
    int rc = build_local_path((const char *)svc_path, len, p->path, sizeof(p->path));
    if (rc < 0 || base == 0 || base == len) return rc;
    if (base > len || svc_path[base] != '/') return -EINVAL;

    char *below = p->path + strlen(STORAGE_ROOT) + base;
    char *leaf = strrchr(below, '/');
    if (leaf[1] == '\0') return -EINVAL;
    *below++ = '\0';
    p->dir = open(p->path, O_PATH | O_DIRECTORY | O_CLOEXEC);
    if (p->dir >= 0 && leaf >= below) {
        *leaf = '\0';
        int folder = open_beneath(p->dir, below, O_PATH | O_DIRECTORY, 0);
        int saved_err = errno;
        close(p->dir);
        errno = saved_err;
        p->dir = folder;
    }
    if (p->dir < 0) return errno_to_status(errno);
    p->guest = 1;
    p->name = leaf + 1;
    return 0;
}

static int open_place(const struct place *p, int flags, mode_t mode) {
    if (p->guest) return open_beneath(p->dir, p->name, flags, mode);
    return openat(p->dir, p->name, flags | O_CLOEXEC, mode);
}

static void leave_place(const struct place *p) {
    if (p->guest) close(p->dir);
}

/* The service runs as root. A new entry gets the user and the group of its folder, so that the
 * person can change it in another system too. FAT and NTFS volumes keep no owner. */
static void take_folder_owner(const struct place *p) {
    struct stat folder;
    char path[sizeof(p->path)] = ".";
    const char *leaf = strrchr(p->name, '/');
    if (leaf && leaf != p->name) snprintf(path, sizeof(path), "%.*s", (int)(leaf - p->name), p->name);
    if (fstatat(p->dir, path, &folder, 0) == 0
        && fchownat(p->dir, p->name, folder.st_uid, folder.st_gid, AT_SYMLINK_NOFOLLOW) != 0
        && errno != EPERM && errno != EOPNOTSUPP && errno != EINVAL)
        fprintf(stderr, "[storage-svc] a new entry stays with root: %s\n", strerror(errno));
}

/* Tells if the file is on a volume with a journal of ext4. */
static int has_journal(const struct stat *file) {
    struct stat root;
    for (int i = 0; i < g_part_count; i++) {
        if (g_parts[i].journal && stat(g_parts[i].mp, &root) == 0 && root.st_dev == file->st_dev) return 1;
    }
    return 0;
}

/* Gives the document `to` the complete content of the file `from`. The document has its old or its
 * new content at every moment, also after a power loss. It keeps its owner and its permissions.
 * `later`: the answer does not wait for a flush of the disk. The service writes the content before it
 * changes the name. ext4 then puts the size and the blocks of the file into its journal not later than
 * the name, and a commit of the journal flushes the disk. ext4 alone does not promise this order. Its
 * early write at a rename starts only when the name exists, and nobody waits for its end. A volume
 * without this journal gets an fsync. An exchange with the old content gets one too.
 * `*kept` tells if the old content now has the name of `from`. Returns 0 or an errno. */
static int replace_document(const struct place *from, const struct place *to, int keep_old, int later, int *kept) {
    *kept = 0;
    int fd = open_place(from, O_RDONLY, 0);
    if (fd < 0) return errno;
    struct stat file, old;
    int error = 0;
    if (fstat(fd, &file) != 0) {
        error = errno;
    } else if (!S_ISREG(file.st_mode)) {
        error = EINVAL;
    } else if (fstatat(to->dir, to->name, &old, AT_SYMLINK_NOFOLLOW) == 0) {
        if (!S_ISREG(old.st_mode)) {
            error = EINVAL;
        } else {
            /* FAT and NTFS volumes keep no owner. */
            int owner = fchown(fd, old.st_uid, old.st_gid);
            if (owner != 0 && errno != EPERM && errno != EOPNOTSUPP && errno != EINVAL) error = errno;
            if (error == 0 && fchmod(fd, old.st_mode & 07777) != 0 && errno != EPERM && errno != EOPNOTSUPP)
                error = errno;
        }
    } else if (errno != ENOENT) {
        error = errno;
    } else {
        keep_old = 0;
    }
    later = later && !keep_old && error == 0 && has_journal(&file);
    /* A full disk can show only now. The new name must not come before the content. */
    if (error == 0 && (later ? sync_file_range(fd, 0, 0, SYNC_FILE_RANGE_WRITE_AND_WAIT) : fsync(fd)) != 0)
        error = errno;
    close(fd);
    if (error != 0) return error;
    if (keep_old && renameat2(from->dir, from->name, to->dir, to->name, RENAME_EXCHANGE) == 0) {
        *kept = 1;
    } else if (renameat2(from->dir, from->name, to->dir, to->name, 0) != 0) {
        return errno;
    }
    int folder = later ? -1 : openat(to->dir, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (folder >= 0) {
        if (fsync(folder) != 0 && errno != EINVAL) error = errno;
        close(folder);
    }
    return error;
}

/* Reads the superblock of an ext4 file system, mounted or not. `clean`: the last system unmounted it. */
static int read_stamp(const char *device, struct mount_stamp *stamp, int *clean, int *journal) {
    uint8_t sb[1024];
    int fd = open(device, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    ssize_t n = pread(fd, sb, sizeof(sb), 1024);
    close(fd);
    if (n != (ssize_t)sizeof(sb) || rd_u16(sb + 0x38) != 0xEF53) return 0;
    stamp->mounted = (uint64_t)rd_u32(sb + 0x2C) | (uint64_t)sb[0x275] << 32;
    stamp->checked = rd_u32(sb + 0x40);
    stamp->mounts = rd_u16(sb + 0x34);
    /* An open journal, a volume without a journal that is in use, and a volume with an error. */
    *clean = !(rd_u32(sb + 0x60) & 4) && (rd_u16(sb + 0x3A) & 3) == 1;
    *journal = (rd_u32(sb + 0x5C) & 4) != 0;
    return 1;
}

/* NTFS finds a folder under other spellings too. The number of a folder is always the same. */
static int has_spellings(const char *fs) {
    return strcmp(fs, "ntfs3") == 0;
}

/* Adds the numbers of `folder` and of the folders around it, up to the root of the volume. */
static int climb(const char *folder, const struct mounted_part *part, struct way *way) {
    struct stat root, st;
    int fd = open(folder, O_PATH | O_DIRECTORY | O_CLOEXEC);
    int status = fd >= 0 && stat(part->mp, &root) == 0 ? 0 : -errno;
    while (status == 0) {
        if (fstat(fd, &st) != 0) status = -errno;
        else if (st.st_dev != root.st_dev) status = -EXDEV;
        else if (way->count == MAX_WAY) status = -ENAMETOOLONG;
        if (status != 0) break;
        way->number[way->count++] = st.st_ino;
        if (st.st_ino == root.st_ino) break;
        int above = openat(fd, "..", O_PATH | O_DIRECTORY | O_CLOEXEC);
        if (above < 0) status = -errno;
        else close(fd), fd = above;
    }
    if (fd >= 0) close(fd);
    return status;
}

/* Brings the disk to the state of the list. `wait` returns after the disk has it. */
static int save_marks(const struct mounted_part *part, int wait) {
    char text[MARKS_TEXT];
    size_t len = marks_to_text(&g_marks, (int)(part - g_parts), part->root, &part->stamp, text);
    int fd = open(part->mp, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) return -errno;
    int rc = -1;
    if (len > 0) rc = fsetxattr(fd, MARKS_ATTRIBUTE, text, len, 0);
    /* An old text on the disk would hold marks that are wrong now. */
    if (rc != 0) rc = fremovexattr(fd, MARKS_ATTRIBUTE);
    if (rc != 0 && errno == ENODATA) rc = 0;
    if (rc == 0 && wait) rc = fsync(fd);
    int status = rc == 0 ? 0 : -errno;
    close(fd);
    return status;
}

/* Volumes whose disk still holds a mark that is gone from the list. */
static unsigned g_unsaved;

/* `lost` has a bit for each volume with a lost mark. The result is an error of a volume in `needed`. A
 * broken disk must not stop the changes on the other ones. */
static int save_lost(unsigned lost, unsigned needed) {
    int status = 0;
    g_unsaved |= lost;
    for (int i = 0; i < g_part_count; i++) {
        if (!(g_unsaved & 1U << i)) continue;
        int rc = g_parts[i].marked ? save_marks(&g_parts[i], 1) : 0;
        if (rc == 0) g_unsaved &= ~(1U << i);
        else if (status == 0 && (needed & 1U << i)) status = rc;
    }
    return status;
}

/* The work on one sum, and the number of its mark. */
static struct home_sum g_sum = {.home = -1, .table.disk = -1};
static uint64_t g_sum_number;
static uint64_t g_sum_began;
/* A program waits for the sum of this mark. */
static uint64_t g_sum_wanted;
/* The last comparison. The answer to the program has its size and its time. */
static struct { uint64_t number, us; uint32_t entries; } g_compared;

/* One step. Another request waits for its end. */
#define SUM_ENTRIES 32
/* An eject gives the sums this time. The desktop waits 15 s for an eject. */
#define EJECT_SUM_NS 3000000000ULL
/* An older desktop cannot ask again, so its question waits here. */
#define ASK_SUM_NS 10000000000ULL

static uint64_t now_ns(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000000ULL + (uint64_t)now.tv_nsec;
}

/* Does one step for a mark without a proof or without a sum. A change of the home removes its mark, so the
 * work on it ends here too. Returns 0 without work. */
static int work_on_sums(void) {
    struct mark *mark = next_for_sum(&g_marks, g_sum_wanted);
    if (!mark) {
        sum_end(&g_sum);
        g_sum_wanted = 0;
        return 0;
    }
    int rc = 0;
    if (g_sum.home < 0 || g_sum_number != mark->number) {
        sum_end(&g_sum);
        g_sum_number = mark->number;
        g_sum_began = now_ns();
        struct file_table table = {.disk = -1};
        const struct mounted_part *home = &g_parts[mark->part];
        if (has_spellings(home->fs)) table_open(&table, home->device, home->mp);
        rc = sum_begin(&g_sum, mark->folder, table);
    }
    if (rc == 0) rc = sum_step(&g_sum, SUM_ENTRIES);
    if (rc == 0) return 1;
    int part = mark->part, proves = mark->kept == MARK_OPEN;
    uint64_t us = (now_ns() - g_sum_began) / 1000;
    unsigned lost = take_sum(&g_marks, mark, g_sum.sum, rc < 0 ? rc : 0);
    fprintf(stderr, "[storage-svc] home %016" PRIx64 ": %s, %u entries in %llu us\n", g_sum_number,
            rc < 0 ? strerror(-rc) : lost ? "its files changed" : proves ? "no file changed" : "has a sum",
            g_sum.entries, (unsigned long long)us);
    if (proves) {
        g_compared.number = g_sum_number;
        g_compared.us = us;
        g_compared.entries = g_sum.entries;
    }
    sum_end(&g_sum);
    if (g_sum_wanted == g_sum_number) g_sum_wanted = 0;
    if (lost) (void)save_lost(lost, 0);
    else (void)save_marks(&g_parts[part], 0);
    return 1;
}

/* Works until the sum of `number` is ready. 0 means every sum. */
static void finish_sums(uint64_t number, uint64_t limit_ns) {
    uint64_t end = now_ns() + limit_ns;
    g_sum_wanted = number;
    while (now_ns() < end && work_on_sums() && (number == 0 || g_sum_wanted != 0)) {}
    g_sum_wanted = 0;
}

/* Takes the marks that this service left on the volume. See `marks_from_text`. */
static void load_marks(int index, const struct mount_stamp *before, int clean) {
    struct mounted_part *part = &g_parts[index];
    char text[MARKS_TEXT + 1];
    ssize_t n = getxattr(part->mp, MARKS_ATTRIBUTE, text, MARKS_TEXT);
    if (n < 0) return;
    text[n] = '\0';
    marks_from_text(&g_marks, index, part->root, before, clean, text);
    for (int i = g_marks.count - 1; i >= 0; i--) {
        struct mark *mark = &g_marks.list[i];
        /* Without the numbers of the folders a change could miss this mark. */
        if (mark->part == index && has_spellings(part->fs) && climb(mark->folder, part, &mark->way) != 0)
            (void)remove_mark(&g_marks, i);
    }
    (void)save_marks(part, 0);
}

/* Reads the text that the desktop gave to this disk of the guest. Returns 0 without one. */
static int read_serial(const char *name, char *serial, size_t cap) {
    if (strncmp(name, "vd", 2) != 0) return 0;
    char serial_path[300];
    snprintf(serial_path, sizeof(serial_path), SERIALS "/%s/serial", name);
    int fd = open(serial_path, O_RDONLY);
    if (fd < 0) return 0;
    ssize_t n = read(fd, serial, cap - 1);
    close(fd);
    while (n > 0 && (serial[n - 1] == '\n' || serial[n - 1] == '\r' || serial[n - 1] == '\0')) n--;
    if (n <= 0) return 0;
    serial[n] = '\0';
    return 1;
}

/* Mounts the disk `name` as its serial text tells. Returns its place in `g_parts` or a negative errno. */
static int mount_part(const char *name, char *serial) {
    if (g_part_count >= MAX_PARTS) return -ENOSPC;
    /* Expected serial format: p<slot>:<vol>:<fs>:<rw|rc|ro>. A volume with `rc` has a claimed file.
     * A service that knows no claims mounts it read-only. */
    if (serial[0] != 'p') return -EINVAL;
    char *c1 = strchr(serial, ':');
    if (!c1) return -EINVAL;
    char *vol = c1 + 1;
    char *c2 = strchr(vol, ':');
    if (!c2) return -EINVAL;
    *c2 = '\0';
    char *fs = c2 + 1;
    char *c3 = strchr(fs, ':');
    if (!c3) return -EINVAL;
    *c3 = '\0';
    char *mode = c3 + 1;
    int want_rw = strcmp(mode, "rw") == 0 || strcmp(mode, "rc") == 0;

    char dev_path[300];
    snprintf(dev_path, sizeof(dev_path), "/dev/%s", name);
    char mp[96];
    snprintf(mp, sizeof(mp), STORAGE_ROOT "/%s", vol);
    mkdir(mp, 0755);

    unsigned long mflags = MS_NOATIME | MS_NODEV | MS_NOSUID | (want_rw ? 0UL : MS_RDONLY);
    const char *opts = "";
    const char *ro_opts = "";
    if (strcmp(fs, "ext4") == 0) {
        if (want_rw) {
            /* The superblock can ask for a journal with the bytes of all files. */
            opts = "commit=1,errors=remount-ro,data=ordered";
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

    struct mount_stamp before;
    int clean = 0, still = 0, journal = 0;
    int known = strcmp(fs, "ext4") == 0 && read_stamp(dev_path, &before, &clean, &journal);
    int actual_rw = want_rw;
    int rc = mount(dev_path, mp, fs, mflags, opts);
    if (rc != 0 && opts[0] != '\0') {
        rc = mount(dev_path, mp, fs, mflags, "");
    }
    if (rc != 0 && want_rw) {
        /* Graceful read-only fallback (e.g. dirty NTFS Windows fast-startup flag). */
        actual_rw = 0;
        /* Without "noload" Linux first brings the changes of the journal to their place. */
        if (strcmp(fs, "ext4") == 0)
            rc = mount(dev_path, mp, fs, MS_NOATIME | MS_NODEV | MS_NOSUID | MS_RDONLY, "");
        if (rc != 0) rc = mount(dev_path, mp, fs, MS_NOATIME | MS_NODEV | MS_NOSUID | MS_RDONLY, ro_opts);
        if (rc != 0 && ro_opts[0] != '\0') {
            rc = mount(dev_path, mp, fs, MS_NOATIME | MS_NODEV | MS_NOSUID | MS_RDONLY, "");
        }
    }
    if (rc != 0) {
        int error = errno;
        fprintf(stderr, "[storage-svc] mount %s (%s) -> %s failed: %s\n",
                dev_path, fs, mp, strerror(error));
        return -error;
    }
    /* Linux mounts an ext4 volume with the feature "read-only" without an error. */
    struct statvfs volume;
    if (actual_rw && statvfs(mp, &volume) == 0 && (volume.f_flag & ST_RDONLY)) actual_rw = 0;
    struct mounted_part *p = &g_parts[g_part_count++];
    snprintf(p->vol, sizeof(p->vol), "%s", vol);
    snprintf(p->fs, sizeof(p->fs), "%s", fs);
    snprintf(p->mp, sizeof(p->mp), "%s", mp);
    snprintf(p->device, sizeof(p->device), "%s", dev_path);
    p->rw = actual_rw;
    char *root = realpath(mp, NULL);
    snprintf(p->root, sizeof(p->root), "%s", root ? root : mp);
    free(root);
    p->stamped = actual_rw && strcmp(fs, "ext4") == 0 && read_stamp(dev_path, &p->stamp, &still, &journal);
    p->journal = p->stamped && journal;
    /* The desktop gives an NTFS volume for writing only when the last system unmounted it. */
    int ntfs = actual_rw && has_spellings(fs);
    p->marked = p->stamped || ntfs;
    if (p->marked) load_marks(g_part_count - 1, known ? &before : NULL, clean || ntfs);
    fprintf(stderr, "[storage-svc] mounted %s (%s %s) at %s\n",
            dev_path, fs, actual_rw ? "rw" : "ro", mp);
    return g_part_count - 1;
}

static void mount_all_leased_partitions(char *report, size_t report_cap) {
    mkdir("/srv", 0755);
    mkdir(STORAGE_ROOT, 0755);
    /* The kernel reads what this service can do: requests of guests stay in their folder, a new entry
     * gets the owner of its folder, a change of a home folder removes its marks, a sum proves a mark after
     * another system used the volume, a file of the desktop keeps its blocks, a new file can replace a
     * document in one step, a volume gets its changes to the disk at the end of a program, a volume can
     * open after the start, the file cache gives its memory back at once and it stays below a limit. */
    size_t rlen = (size_t)snprintf(report, report_cap, "%s\n%s\n%s\n%s\n%s\n%s\n%s\n%s\n%s\n%s", GUEST_BASE_FEATURE,
                                   FOLDER_OWNER_FEATURE, HOME_MARK_FEATURE, HOME_SUM_FEATURE, FILE_CLAIM_FEATURE,
                                   REPLACE_FEATURE, VOLUME_SYNC_FEATURE, OPEN_VOLUME_FEATURE, GIVE_CACHE_FEATURE,
                                   g_can_limit ? LIMIT_CACHE_FEATURE "\n" : "");

    DIR *d = opendir(SERIALS);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && g_part_count < MAX_PARTS) {
        char serial[SERIAL_BYTES];
        if (!read_serial(de->d_name, serial, sizeof(serial))) continue;
        int part = mount_part(de->d_name, serial);
        if (part < 0) continue;
        int wrote = snprintf(report + rlen, report_cap - rlen, "%s:%s\n",
                             g_parts[part].vol, g_parts[part].rw ? "rw" : "ro");
        if (wrote > 0 && rlen + (size_t)wrote < report_cap) {
            rlen += (size_t)wrote;
        }
    }
    closedir(d);
}

/* Mounts a disk that gave no answer at the start. `wanted` is its serial text from now: its mode can be
 * "ro", because the desktop can find a sleeping system on this disk. Returns as `mount_part`. */
static int open_volume(const uint8_t *wanted, size_t len) {
    char serial[SERIAL_BYTES], text[SERIAL_BYTES];
    if (len >= sizeof(text) || memchr(wanted, '\0', len)) return -EINVAL;
    memcpy(text, wanted, len);
    text[len] = '\0';
    const char *mode = strrchr(text, ':');
    if (!mode) return -EINVAL;
    size_t same = (size_t)(mode + 1 - text);
    const char *vol = strchr(text, ':') + 1;
    size_t vol_len = strcspn(vol, ":");
    /* The desktop can ask again when it did not get the answer. */
    for (int i = 0; i < g_part_count; i++)
        if (strlen(g_parts[i].vol) == vol_len && memcmp(g_parts[i].vol, vol, vol_len) == 0) return i;
    DIR *d = opendir(SERIALS);
    if (!d) return -errno;
    int status = -ENOENT;
    struct dirent *de;
    while (status == -ENOENT && (de = readdir(d)) != NULL) {
        if (read_serial(de->d_name, serial, sizeof(serial)) && strncmp(serial, text, same) == 0)
            status = mount_part(de->d_name, text);
    }
    closedir(d);
    return status;
}

/* Brings all changes of the volume with this open folder to the disk. Returns 0 or an errno. */
static int write_changes(int fd, int rw) {
    /* sync() reports no error. syncfs() also reports a write that failed earlier. */
    if (syncfs(fd) != 0) return errno;
    struct statvfs sv;
    /* Linux makes a file system read-only when its journal cannot reach the disk. */
    return rw && fstatvfs(fd, &sv) == 0 && (sv.f_flag & ST_RDONLY) ? EROFS : 0;
}

/* Writes everything to the disk of one volume and unmounts it. Returns 0 or the first error. */
static int eject(const struct mounted_part *part) {
    int fd = open(part->mp, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    int error = fd >= 0 ? write_changes(fd, part->rw) : errno;
    if (error == 0) error = part->failed;
    if (fd >= 0) close(fd);
    if (umount2(part->mp, 0) != 0) {
        if (error == 0) error = errno;
        umount2(part->mp, MNT_DETACH);
    }
    return error;
}

static void *sync_volume(void *arg) {
    struct volume_sync *sync = arg;
    sync->error = write_changes(sync->fd, sync->rw);
    __atomic_store_n(&sync->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

/* Returns 0 or an errno. Linux tells an error of the disk once, so an eject later gets it from the part. */
static int end_sync(int part) {
    struct volume_sync *sync = &g_syncs[part];
    close(sync->fd);
    sync->number = 0;
    if (sync->error != 0) g_parts[part].failed = sync->error;
    return sync->error;
}

/* Returns 0 or the first error. `failed` gets the names of the volumes with an error. */
static int sync_and_unmount_all(char *failed, size_t cap) {
    int first = 0;
    size_t len = 0;
    if (cap > 0) failed[0] = '\0';
    if (g_part_count == 0) return 0;
    finish_sums(0, EJECT_SUM_NS);
    sum_end(&g_sum);
    /* The open folder of a sync keeps its volume mounted. */
    for (int i = 0; i < g_part_count; i++) {
        if (g_syncs[i].number == 0) continue;
        pthread_join(g_syncs[i].thread, NULL);
        (void)end_sync(i);
    }
    for (int i = g_part_count - 1; i >= 0; i--) {
        int error = eject(&g_parts[i]);
        if (error == 0) continue;
        fprintf(stderr, "[storage-svc] %s did not take all its data: %s\n", g_parts[i].vol, strerror(error));
        if (first == 0) first = error;
        int wrote = snprintf(failed + len, cap - len, "%s%s", len ? ", " : "", g_parts[i].vol);
        if (wrote > 0 && (size_t)wrote < cap - len) len += (size_t)wrote;
    }
    sync();
    fprintf(stderr, "[storage-svc] %s %d partition(s)\n",
            first ? "unmounted with errors" : "cleanly synced and unmounted", g_part_count);
    fflush(stderr);
    g_part_count = 0;
    g_marks.count = 0;
    g_unsaved = 0;
    g_claim_count = 0;
    return first;
}

/* The volume of a real path, or -1. */
static int part_of(const char *path) {
    for (int i = 0; i < g_part_count; i++)
        if (is_within(path, g_parts[i].root)) return i;
    return -1;
}

/* The real path of the entry itself. A link at the end stays a link. */
static int real_place(const struct place *p, char *out, size_t cap) {
    char folder[PATH_MAX];
    const char *leaf = p->name;
    if (p->guest) {
        char fd_path[40];
        snprintf(fd_path, sizeof(fd_path), "/proc/self/fd/%d", p->dir);
        ssize_t n = readlink(fd_path, folder, sizeof(folder) - 1);
        if (n < 0) {
            /* The folder is open, so it exists. ENOENT would mean the opposite to the caller. */
            errno = EIO;
            return -1;
        }
        folder[n] = '\0';
    } else {
        char parent[sizeof(p->path)];
        size_t len = strlen(p->name);
        while (len > 1 && p->name[len - 1] == '/') len--;
        while (len > 1 && p->name[len - 1] != '/') len--;
        leaf = p->name + len;
        snprintf(parent, sizeof(parent), "%.*s", (int)len, p->name);
        if (!realpath(parent, folder)) return -1;
    }
    int n = snprintf(out, cap, "%s/%.*s", folder, (int)strcspn(leaf, "/"), leaf);
    if (n > 0 && (size_t)n < cap) return 0;
    errno = ENAMETOOLONG;
    return -1;
}

/* Removes the marks that a change of the entry at this real path makes wrong. `number` is 0 for a new
 * entry. */
static unsigned drop_place(const char *path, uint64_t number, int renamed, uint16_t origin) {
    int part = part_of(path);
    if (part < 0 || !has_spellings(g_parts[part].fs)) return drop_changed(&g_marks, path, renamed, origin);
    char folder[PATH_MAX];
    snprintf(folder, sizeof(folder), "%.*s", (int)(strrchr(path, '/') - path), path);
    struct way way = {.count = 1, .number = {number}};
    /* Without the numbers a change could miss its mark. */
    if (climb(folder, &g_parts[part], &way) != 0) return drop_part(&g_marks, part);
    return drop_on_way(&g_marks, part, &way, renamed, origin);
}

/* Requests that change nothing. A new request that is not on one of these two lists removes every
 * mark, so a forgotten entry costs a fresh start and never old memory. */
static int only_reads(uint16_t op) {
    switch (op) {
    case OP_STAT: case OP_READDIR: case OP_READ: case OP_READLINK: case OP_STATFS: case OP_FSYNC:
    case OP_HOME_MARK: case OP_CLAIM_FILE: case OP_SYNC_UNMOUNT: case OP_SYNC_VOLUME:
    case OP_OPEN_VOLUME: case OP_GIVE_CACHE:
        return 1;
    default:
        return 0;
    }
}

/* Requests that change only the places that they give to `before_change`. */
static int changes_places(uint16_t op) {
    switch (op) {
    case OP_WRITE: case OP_CREATE: case OP_MKDIR: case OP_UNLINK: case OP_RMDIR: case OP_RENAME:
    case OP_TRUNCATE: case OP_CHMOD: case OP_SYMLINK: case OP_UTIMENS: case OP_FALLOCATE: case OP_REPLACE:
        return 1;
    default:
        return 0;
    }
}

/* Removes the marks that a change makes wrong, and waits until the disk knows it. The change must not
 * happen after an error. A repeated request tries to save again. */
static int before_change(const struct place *p, uint16_t op, uint16_t origin) {
    if ((g_marks.count == 0 && g_unsaved == 0) || only_reads(op)) return 0;
    char path[PATH_MAX];
    struct stat st;
    int exists = fstatat(p->dir, p->name, &st, AT_SYMLINK_NOFOLLOW) == 0;
    /* The desktop makes the folders of each home at each start. They are there already. */
    if (op == OP_MKDIR && exists) return 0;
    if (real_place(p, path, sizeof(path)) != 0) {
        /* Without the folder of this place the request fails and changes nothing. */
        return errno == ENOENT ? 0 : save_lost(drop_part(&g_marks, -1), ~0U);
    }
    int part = part_of(path);
    unsigned parts = drop_place(path, exists ? st.st_ino : 0, op == OP_RENAME, origin);
    /* The desktop follows a link at the end. */
    if (!p->guest && realpath(p->name, path)) {
        exists = stat(path, &st) == 0;
        parts |= drop_place(path, exists ? st.st_ino : 0, 0, origin);
    }
    /* The other name of this file can be in a home. The requests for a folder do not change the file. */
    int in_folder = op == OP_UNLINK || op == OP_RENAME || op == OP_SYMLINK || op == OP_MKDIR || op == OP_RMDIR
        || op == OP_REPLACE;
    if (exists && S_ISREG(st.st_mode) && st.st_nlink > 1 && !in_folder)
        parts |= drop_part(&g_marks, part_of(path));
    return save_lost(parts, part < 0 ? ~0U : parts | 1U << part);
}

/* A file has one path here. FAT finds a file under other spellings too, so a change could miss its mark.
 * The desktop also writes FAT volumes by itself, past this service. */
static int has_exact_names(const char *fs) {
    return strcmp(fs, "ext4") == 0 || strcmp(fs, "btrfs") == 0 || strcmp(fs, "xfs") == 0 || strcmp(fs, "f2fs") == 0;
}

/* The desktop sends `watch` before the program stops, `keep` when it stands still and `ask` before it
 * continues. */
static int handle_mark(const struct place *p, uint32_t step, uint64_t number, uint16_t origin, int asks_again) {
    char folder[PATH_MAX];
    if (step == MARK_FORGET) return save_lost(forget_mark(&g_marks, number), ~0U);
    if (!realpath(p->name, folder)) return -errno;
    struct mark *mark = find_mark(&g_marks, number);
    int found = mark && strcmp(mark->folder, folder) == 0;
    int part = part_of(folder);
    if (step == MARK_ASK) {
        if (found && mark->kept == MARK_OPEN) {
            g_sum_wanted = number;
            if (asks_again) return -EAGAIN;
            finish_sums(number, ASK_SUM_NS);
            mark = find_mark(&g_marks, number);
        }
        if (found && mark && mark->kept == MARK_KEPT) return 0;
        /* A mark can also be lost without a change. */
        return has_changed(&g_marks, number) ? -ENOENT : -ESTALE;
    }
    if (part < 0 || !g_parts[part].rw) return -EROFS;
    if (step == MARK_WATCH) {
        int by_number = has_spellings(g_parts[part].fs);
        /* The desktop writes the disk files in this folder by itself, past this service. */
        if ((!by_number && !has_exact_names(g_parts[part].fs))
            || is_within("/cranos/homes", folder + strlen(g_parts[part].root)))
            return -EOPNOTSUPP;
        struct way way = {0};
        int status = by_number ? climb(folder, &g_parts[part], &way) : 0;
        if (status != 0) return status;
        int lost = watch_folder(&g_marks, part, folder, number, origin);
        if (lost < 0) return -EINVAL;
        find_mark(&g_marks, number)->way = way;
        return save_lost((unsigned)lost, (unsigned)lost);
    }
    if (step != MARK_KEEP || !found || mark->kept) return -ENOENT;
    /* The files come first. After a power loss a mark without them would be wrong. */
    int fd = open(g_parts[part].mp, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    int status = fd >= 0 && syncfs(fd) == 0 ? 0 : -errno;
    if (fd >= 0) close(fd);
    if (status == 0) {
        mark->kept = MARK_KEPT;
        if (g_parts[part].marked) status = save_marks(&g_parts[part], 0);
    }
    if (status != 0) (void)forget_mark(&g_marks, number);
    return status;
}

/* Brings all changes from before the first request with this `number` to the disk. The desktop asks again
 * until the answer is not -EAGAIN. */
static int handle_sync(const struct place *p, uint64_t number) {
    char folder[PATH_MAX];
    if (number == 0) return -EINVAL;
    int part = realpath(p->name, folder) ? part_of(folder) : -1;
    if (part < 0) return -ENOENT;
    struct volume_sync *sync = &g_syncs[part];
    if (sync->number != 0) {
        if (!__atomic_load_n(&sync->done, __ATOMIC_ACQUIRE)) return -EAGAIN;
        /* The desktop left an older thread. It can have started before the newest change. */
        int same = sync->number == number;
        pthread_join(sync->thread, NULL);
        int error = end_sync(part);
        if (same) return -error;
    }
    sync->fd = open(g_parts[part].mp, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (sync->fd < 0) return -errno;
    sync->number = number;
    sync->rw = g_parts[part].rw;
    sync->done = 0;
    if (pthread_create(&sync->thread, NULL, sync_volume, sync) == 0) return -EAGAIN;
    (void)sync_volume(sync);
    return -end_sync(part);
}

/* The answer to a request on a file that the desktop uses, or 0. */
static int check_claims(const struct place *p, uint16_t op) {
    char path[PATH_MAX];
    struct stat st;
    if (g_claim_count == 0) return 0;
    switch (op) {
    /* These only read the entry of the file, or they fail on each file. */
    case OP_STAT: case OP_READDIR: case OP_READLINK: case OP_STATFS: case OP_FSYNC:
    case OP_MKDIR: case OP_RMDIR: case OP_SYMLINK:
        return 0;
    }
    int link_itself = p->guest || op == OP_UNLINK || op == OP_RENAME || op == OP_UTIMENS;
    const struct claim *claim =
        fstatat(p->dir, p->name, &st, link_itself ? AT_SYMLINK_NOFOLLOW : 0) == 0 ? find_claim(&st) : NULL;
    if (claim && !(claim->only_reads && op == OP_READ)) return -EBUSY;
    if (op != OP_RENAME) return 0;
    /* After a restart of the service the desktop finds the file by its path. */
    if (real_place(p, path, sizeof(path)) != 0) return errno == ENOENT ? 0 : -errno;
    for (int i = 0; i < g_claim_count; i++)
        if (is_within(g_claims[i].path, path)) return -EBUSY;
    return 0;
}

/* Returns the number of parts in `g_claim_parts` or an error. After a start of the service the desktop
 * sends the blocks that it already uses. Another place in the file system is a fault, and only an
 * unchanged volume keeps the other files safe. */
static int handle_claim(const struct place *p, uint32_t step, uint64_t bytes, const uint8_t *used, size_t used_len) {
    char path[PATH_MAX];
    int count = realpath(p->name, path) ? 0 : -errno;
    int only_reads = step == CLAIM_READ || step == CLAIM_LEAVE_READ;
    if (step != CLAIM_TAKE && step != CLAIM_READ) {
        if (count == 0) leave_claim(path, only_reads);
        return count;
    }
    int part = count == 0 ? part_of(path) : -1;
    if (count == 0 && (part < 0 || !g_parts[part].rw)) count = -EROFS;
    if (count == 0 && strcmp(g_parts[part].fs, "ext4") != 0 && !(only_reads && strcmp(g_parts[part].fs, "ntfs3") == 0))
        count = only_reads ? -EOPNOTSUPP : -EROFS;
    if (count == 0) count = take_claim(path, bytes, only_reads);
    size_t len = count > 0 ? (size_t)count * sizeof(g_claim_parts[0]) : 0;
    if (used_len == 0 || (len == used_len && memcmp(g_claim_parts, used, len) == 0)) return count;
    fprintf(stderr, "[storage-svc] fault: %s is not where the desktop writes it (%d). Its volume is read-only now.\n",
            p->name, count);
    for (int i = 0; i < g_part_count; i++) {
        if (!is_within(p->name, g_parts[i].mp)) continue;
        g_parts[i].rw = 0;
        if (mount(NULL, g_parts[i].mp, NULL, MS_REMOUNT | MS_RDONLY | MS_NOATIME | MS_NODEV | MS_NOSUID, NULL) != 0)
            fprintf(stderr, "[storage-svc] %s stays writable: %s\n", g_parts[i].mp, strerror(errno));
    }
    return -EIO;
}

static int compare_dirent_names(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

/* Writes the mark of a file: its number in the file system and the time of its birth. A new file can get the
 * number of a deleted one, so the number alone does not tell if a file is still the same. Returns the
 * length of the mark. It is 0 for a place that is no normal file and for a file system without this time. */
static uint32_t file_mark(const struct place *p, uint8_t *out) {
    struct statx st;
    if (statx(p->dir, p->name, AT_SYMLINK_NOFOLLOW, STATX_TYPE | STATX_INO | STATX_BTIME, &st) != 0) return 0;
    if (!S_ISREG(st.stx_mode) || !(st.stx_mask & STATX_INO) || !(st.stx_mask & STATX_BTIME)) return 0;
    wr_u64(out, st.stx_ino);
    wr_u64(out + 8, (uint64_t)st.stx_btime.tv_sec);
    wr_u32(out + 16, st.stx_btime.tv_nsec);
    return FILE_MARK_BYTES;
}

/* Handles every request that names one file. `len` is the length of the path in the payload. */
static void handle_file(uint8_t *buf, uint16_t op, const struct place *p, size_t len) {
    uint64_t arg0 = rd_u64(buf + 8);
    uint32_t arg1 = rd_u32(buf + 16);
    uint32_t pay_len = rd_u32(buf + 20);
    uint32_t aux0 = rd_u32(buf + 24);
    uint8_t *pay = buf + VFS_HEADER_BYTES;
    int fd = -1;
    int rc = -1;

    switch (op) {
    case OP_STAT: {
        struct stat st;
        if (fstatat(p->dir, p->name, &st, AT_SYMLINK_NOFOLLOW) != 0) break;
        uint32_t flags = 0;
        if (S_ISDIR(st.st_mode)) flags |= FLAG_IS_DIR;
        if (S_ISLNK(st.st_mode)) flags |= FLAG_IS_SYMLINK;
        uint32_t mtime_u32 = (st.st_mtime > 0) ? (uint32_t)st.st_mtime : 0U;
        uint32_t mark = (arg1 & STAT_MARK) != 0 ? file_mark(p, buf + VFS_HEADER_BYTES) : 0;
        write_reply_hdr(buf, op, 0, (uint64_t)st.st_size, flags, mark, (uint32_t)st.st_mode, mtime_u32);
        return;
    }
    case OP_READDIR: {
        fd = open_place(p, O_RDONLY | O_DIRECTORY, 0);
        if (fd < 0) break;
        DIR *d = fdopendir(fd);
        if (!d) break;
        size_t cap = 64, cnt = 0;
        char **names = malloc(cap * sizeof(char *));
        if (!names) { closedir(d); write_reply_hdr(buf, op, -ENOMEM, 0, 0, 0, 0, 0); return; }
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
            struct stat st;
            uint8_t is_dir = 0;
            uint64_t sz = 0;
            if (fstatat(dirfd(d), names[i], &st, AT_SYMLINK_NOFOLLOW) == 0) {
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
        closedir(d);
        write_reply_hdr(buf, op, 0, 0, next_cursor, out_off, 0, 0);
        return;
    }
    case OP_READ: {
        uint32_t want = arg1;
        if (want > VFS_MAX_PAYLOAD) want = VFS_MAX_PAYLOAD;
        fd = open_place(p, O_RDONLY, 0);
        if (fd < 0) break;
        ssize_t n = pread(fd, pay, want, (off_t)arg0);
        if (n < 0) break;
        close(fd);
        write_reply_hdr(buf, op, 0, (uint64_t)n, 0, (uint32_t)n, 0, 0);
        return;
    }
    case OP_WRITE: {
        fd = open_place(p, O_WRONLY, 0);
        if (fd < 0) break;
        ssize_t n = pwrite(fd, pay + len, pay_len - len, (off_t)arg0);
        if (n < 0) break;
        /* A guest with its own cache sends the time of a file after its writes. It can leave that request out
         * when the file already has this time. */
        struct stat st;
        uint32_t mtime = fstat(fd, &st) == 0 ? (uint32_t)st.st_mtime : 0;
        close(fd);
        write_reply_hdr(buf, op, 0, (uint64_t)n, 0, 0, mtime, 0);
        return;
    }
    case OP_CREATE: {
        int oflags = O_CREAT | O_RDWR;
        if (aux0 & O_TRUNC) oflags |= O_TRUNC;
        mode_t mode = (mode_t)(arg1 ? (arg1 & 07777U) : 0644U);
        fd = open_place(p, oflags | O_EXCL, mode);
        if (fd >= 0) {
            take_folder_owner(p);
        } else if (errno == EEXIST && !(aux0 & O_EXCL)) {
            fd = open_place(p, oflags, mode);
        }
        if (fd < 0) break;
        struct stat st;
        int st_rc = fstat(fd, &st);
        close(fd);
        if (st_rc != 0) {
            write_reply_hdr(buf, op, 0, 0, FLAG_WRITABLE, 0, (uint32_t)(S_IFREG | mode), 0);
            return;
        }
        write_reply_hdr(buf, op, 0, (uint64_t)st.st_size, FLAG_WRITABLE, 0,
                        (uint32_t)st.st_mode, (uint32_t)st.st_mtime);
        return;
    }
    case OP_MKDIR: {
        mode_t mode = (mode_t)(arg1 ? (arg1 & 07777U) : 0755U);
        if (mkdirat(p->dir, p->name, mode) != 0) break;
        take_folder_owner(p);
        write_reply_hdr(buf, op, 0, 0, FLAG_IS_DIR | FLAG_WRITABLE, 0, (uint32_t)(S_IFDIR | mode), 0);
        return;
    }
    case OP_UNLINK:
        rc = unlinkat(p->dir, p->name, 0);
        break;
    case OP_RMDIR:
        rc = unlinkat(p->dir, p->name, AT_REMOVEDIR);
        break;
    case OP_TRUNCATE:
        fd = open_place(p, O_WRONLY, 0);
        if (fd >= 0) rc = ftruncate(fd, (off_t)arg0);
        break;
    case OP_CHMOD:
        rc = fchmodat(p->dir, p->name, (mode_t)(arg1 & 07777U), p->guest ? AT_SYMLINK_NOFOLLOW : 0);
        break;
    case OP_SYMLINK: {
        char target[640];
        size_t tlen = pay_len - len;
        if (tlen >= sizeof(target)) { errno = ENAMETOOLONG; break; }
        memcpy(target, pay + len, tlen);
        target[tlen] = '\0';
        rc = symlinkat(target, p->dir, p->name);
        if (rc == 0) take_folder_owner(p);
        break;
    }
    case OP_READLINK: {
        ssize_t n = readlinkat(p->dir, p->name, (char *)pay, VFS_MAX_PAYLOAD);
        if (n < 0) break;
        write_reply_hdr(buf, op, 0, (uint64_t)n, 0, (uint32_t)n, 0, 0);
        return;
    }
    case OP_STATFS: {
        struct statvfs sv;
        fd = open_place(p, O_PATH, 0);
        if (fd < 0 || fstatvfs(fd, &sv) != 0) break;
        close(fd);
        wr_u64(pay + 0, (uint64_t)sv.f_blocks);
        wr_u64(pay + 8, (uint64_t)sv.f_bfree);
        wr_u64(pay + 16, (uint64_t)sv.f_bavail);
        wr_u64(pay + 24, (uint64_t)sv.f_files);
        wr_u64(pay + 32, (uint64_t)sv.f_ffree);
        wr_u64(pay + 40, (uint64_t)(sv.f_frsize ? sv.f_frsize : sv.f_bsize));
        write_reply_hdr(buf, op, 0, 0, 0, 48U, 0, 0);
        return;
    }
    case OP_FSYNC:
        fd = open_place(p, O_RDONLY, 0);
        if (fd >= 0) rc = fsync(fd);
        break;
    case OP_UTIMENS: {
        struct timespec ts[2];
        ts[0].tv_sec = (time_t)arg0;
        ts[0].tv_nsec = (long)arg1;
        ts[1] = ts[0];
        rc = utimensat(p->dir, p->name, ts, AT_SYMLINK_NOFOLLOW);
        break;
    }
    case OP_FALLOCATE:
        fd = open_place(p, O_WRONLY, 0);
        if (fd >= 0) rc = fallocate(fd, (int)arg1, (off_t)arg0, (off_t)rd_u64(pay + len));
        break;
    }
    int status = rc == 0 ? 0 : errno_to_status(errno);
    if (fd >= 0) close(fd);
    write_reply_hdr(buf, op, (int16_t)status, 0, 0, 0, 0, 0);
}

static int handle_rpc(uint8_t *buf) {
    uint16_t op = rd_u16(buf + 4);
    uint32_t arg1 = rd_u32(buf + 16);
    uint32_t pay_len = rd_u32(buf + 20);
    uint32_t aux0 = rd_u32(buf + 24);
    /* The length of the granted folder. A rename holds two of them, each in 16 bits. */
    uint32_t base = rd_u32(buf + 28);
    uint8_t *pay = buf + VFS_HEADER_BYTES;
    size_t len = pay_len;
    /* The guest behind this request. The desktop sends 0. */
    uint16_t origin = rd_u16(buf + 6);
    struct place from, to;

    if (!only_reads(op) && !changes_places(op)) (void)save_lost(drop_part(&g_marks, -1), 0);
    switch (op) {
    case OP_HOME_MARK: {
        uint64_t number = rd_u64(buf + 8);
        int status = find_place(pay, len, 0, &from);
        if (status == 0) status = handle_mark(&from, arg1, number, origin, aux0 != 0);
        int compared = arg1 == MARK_ASK && status != -EAGAIN && number != 0 && g_compared.number == number;
        write_reply_hdr(buf, op, (int16_t)status, compared ? g_compared.us : 0, compared ? g_compared.entries : 0, 0, 0, 0);
        if (compared) g_compared.number = 0;
        return 0;
    }
    case OP_CLAIM_FILE: {
        /* The path, then the blocks in use. */
        int status = aux0 <= pay_len ? find_place(pay, aux0, 0, &from) : -EINVAL;
        if (status == 0) status = handle_claim(&from, arg1, rd_u64(buf + 8), pay + aux0, pay_len - aux0);
        uint32_t size = status > 0 ? (uint32_t)status * (uint32_t)sizeof(g_claim_parts[0]) : 0;
        memcpy(pay, g_claim_parts, size);
        write_reply_hdr(buf, op, (int16_t)(status < 0 ? status : 0), 0, 0, size, 0, 0);
        return 0;
    }
    case OP_SYNC_VOLUME: {
        int status = find_place(pay, len, 0, &from);
        if (status == 0) status = handle_sync(&from, rd_u64(buf + 8));
        write_reply_hdr(buf, op, (int16_t)status, 0, 0, 0, 0, 0);
        return 0;
    }
    case OP_OPEN_VOLUME: {
        int part = open_volume(pay, len);
        int rw = part >= 0 && g_parts[part].rw;
        write_reply_hdr(buf, op, part < 0 ? errno_to_status(-part) : 0, 0, 0, 0, (uint32_t)rw, 0);
        return 0;
    }
    case OP_GIVE_CACHE:
        if (rd_u64(buf + 8) != CACHE_ONCE)
            __atomic_store_n(&g_limit, rd_u64(buf + 8) == CACHE_LIMIT, __ATOMIC_RELEASE);
        hurry_look();
        write_reply_hdr(buf, op, 0, 0, 0, 0, 0, 0);
        return 0;
    case OP_SYNC_UNMOUNT: {
        int error = sync_and_unmount_all((char *)pay, 1024);
        uint32_t names = error ? (uint32_t)strlen((char *)pay) : 0;
        write_reply_hdr(buf, op, error ? errno_to_status(error) : 0, 0, 0, names, 0, 0);
        return 1; /* request clean exit after sending reply */
    }
    case OP_REPLACE:
    case OP_RENAME: {
        uint64_t answer = 0;
        if (aux0 == 0 || aux0 >= pay_len) {
            write_reply_hdr(buf, op, -EINVAL, 0, 0, 0, 0, 0);
            return 0;
        }
        int status = find_place(pay, aux0, base & 0xFFFFU, &from);
        if (status == 0) {
            status = find_place(pay + aux0, pay_len - aux0, base >> 16, &to);
            if (status == 0) {
                status = check_claims(&from, op);
                if (status == 0) status = check_claims(&to, op);
                if (status == 0) status = before_change(&from, op, origin);
                if (status == 0) status = before_change(&to, op, origin);
                if (status == 0 && op == OP_REPLACE) {
                    int kept = 0;
                    int error = from.guest && to.guest
                        ? replace_document(&from, &to, (arg1 & REPLACE_KEEP_OLD) != 0, (arg1 & REPLACE_LATER) != 0,
                                           &kept) : EINVAL;
                    if (error != 0) status = errno_to_status(error);
                    answer = (uint64_t)kept;
                } else if (status == 0 && renameat2(from.dir, from.name, to.dir, to.name, arg1) != 0) {
                    status = errno_to_status(errno);
                }
                leave_place(&to);
            }
            leave_place(&from);
        }
        write_reply_hdr(buf, op, (int16_t)status, answer, 0, 0, 0, 0);
        return 0;
    }
    case OP_WRITE:
    case OP_SYMLINK:
    case OP_FALLOCATE:
        /* More data follows the path. */
        len = aux0;
        if (len == 0 || len > pay_len || (op == OP_SYMLINK && len == pay_len)
            || (op == OP_FALLOCATE && len + 8 != pay_len)) {
            write_reply_hdr(buf, op, -EINVAL, 0, 0, 0, 0, 0);
            return 0;
        }
        break;
    case OP_STAT:
    case OP_READDIR:
    case OP_READ:
    case OP_CREATE:
    case OP_MKDIR:
    case OP_UNLINK:
    case OP_RMDIR:
    case OP_TRUNCATE:
    case OP_CHMOD:
    case OP_READLINK:
    case OP_STATFS:
    case OP_FSYNC:
    case OP_UTIMENS:
        break;
    default:
        write_reply_hdr(buf, op, -ENOSYS, 0, 0, 0, 0, 0);
        return 0;
    }

    int status = find_place(pay, len, base, &from);
    if (status < 0) {
        write_reply_hdr(buf, op, (int16_t)status, 0, 0, 0, 0, 0);
        return 0;
    }
    status = check_claims(&from, op);
    if (status == 0) status = before_change(&from, op, origin);
    if (status < 0) write_reply_hdr(buf, op, (int16_t)status, 0, 0, 0, 0, 0);
    else handle_file(buf, op, &from, len);
    leave_place(&from);
    return 0;
}

/* Linux keeps each file that it read in memory until the memory is full. The programs keep the same files in their
 * own guests, so the service gives a large cache back. CranOS takes free memory in pieces of 2 MiB. */
#ifndef CACHE_KEEPS_MIB
#define CACHE_KEEPS_MIB 64UL
#endif
/* The limit while CranOS has little memory. The service grew by up to 10 MiB with it and by up to 12 MiB
 * with 32 MiB. A read took twice the time with 16 MiB. */
#ifndef CACHE_LIMIT_MIB
#define CACHE_LIMIT_MIB 24UL
#endif
#ifndef CACHE_REST_S
#define CACHE_REST_S 60
#endif

/* The value of one line of /proc/meminfo in MiB. */
static unsigned long memory_line(const char *text, const char *name) {
    const char *line = strstr(text, name);
    return line ? strtoul(line + strlen(name), NULL, 10) >> 10 : 0;
}

/* The files in memory. `waiting` gets the part that waits for a disk. */
static unsigned long cached_mib(unsigned long *waiting) {
    char text[4096];
    int fd = open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    *waiting = 0;
    ssize_t len = fd < 0 ? -1 : read(fd, text, sizeof(text) - 1);
    if (fd >= 0) close(fd);
    if (len <= 0) return 0;
    text[len] = '\0';
    *waiting = memory_line(text, "\nDirty:") + memory_line(text, "\nWriteback:");
    return memory_line(text, "\nBuffers:") + memory_line(text, "\nCached:");
}

static int write_setting(const char *path, const char *value) {
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    int written = fd >= 0 && write(fd, value, strlen(value)) >= 0;
    if (!written) perror(path);
    if (fd >= 0) close(fd);
    return written;
}

/* The memory groups of Linux. The start only looks for them, because the mount makes it 18 ms longer. */
#ifndef CGROUPS
#define CGROUPS "/sys/fs/cgroup"
#endif
#define CACHE_GROUP CGROUPS "/service"
static int has_groups(void) {
#ifdef STORAGE_TEST_NO_LIMIT
    return 0;
#endif
    return access(CGROUPS, F_OK) == 0;
}

static int enter_group(void) {
    static int mounted, entered;
    if (entered) return 1;
    if (!mounted && mount("cgroup2", CGROUPS, "cgroup2", 0, "") != 0) {
        perror(CGROUPS);
        return 0;
    }
    mounted = 1;
    if (!write_setting(CGROUPS "/cgroup.subtree_control", "+memory\n")) return 0;
    if (mkdir(CACHE_GROUP, 0755) != 0 && errno != EEXIST) return 0;
    entered = write_setting(CACHE_GROUP "/cgroup.procs", "0\n");
    return entered;
}

/* Linux drops old files for new ones at the limit. So a read takes no new memory from CranOS. A cache without a limit
 * makes the next read of a file fast. Only the thread of the looks calls this. Returns 1 when the limit is new. Linux
 * counts a page for the group that reads it first, so the older pages have to go then. */
static int follow_limit(void) {
    static int has;
    int wants = __atomic_load_n(&g_limit, __ATOMIC_ACQUIRE);
    if (!g_can_limit || wants == has || !enter_group()) return 0;
    char high[32] = "max\n";
    if (wants) snprintf(high, sizeof(high), "%lu\n", CACHE_LIMIT_MIB << 20);
    if (!write_setting(CACHE_GROUP "/memory.high", high)) return 0;
    has = wants;
    return has;
}

/* Waits for the time of the look. Returns 1 when CranOS needs the memory before it. */
static int wait_for_look(void) {
    while (sem_wait(&g_look) != 0) {}
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    end.tv_sec += CACHE_REST_S;
    int hurries;
    do hurries = sem_clockwait(&g_hurry, CLOCK_MONOTONIC, &end) == 0;
    while (!hurries && errno == EINTR);
    __atomic_store_n(&g_looks, 0, __ATOMIC_RELEASE);
    if (hurries) __atomic_store_n(&g_hurries, 0, __ATOMIC_RELEASE);
    return hurries;
}

static void *give_cache_back(void *arg) {
    (void)arg;
    for (;;) {
        int hurries = wait_for_look();
        unsigned long waiting, before = cached_mib(&waiting);
        /* Linux gives no page back that waits for a disk. */
        if (hurries && waiting > 0 && before > CACHE_KEEPS_MIB) sync();
        if (!follow_limit() && before <= CACHE_KEEPS_MIB) continue;
        /* Linux keeps the data that waits for a disk. It is on the disk at the next look. */
        if (waiting > 0) plan_look();
        uint64_t began = now_ns();
        write_setting("/proc/sys/vm/drop_caches", "1\n");
        write_setting("/proc/sys/vm/compact_memory", "1\n");
        uint64_t took = (now_ns() - began) / 1000000;
        fprintf(stderr, "[storage-svc] the file cache had %lu MiB and has %lu MiB after %llu ms\n", before,
                cached_mib(&waiting), (unsigned long long)took);
    }
    return NULL;
}

/* The threads that save the volumes before the end of a stuck service. */
static sem_t g_saved;
static void *save_volume(void *mount) {
    int fd = open(mount, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd >= 0) {
        (void)syncfs(fd);
        close(fd);
    }
    sem_post(&g_saved);
    return NULL;
}

/* A write that waits for a disk is lost at the end of the service. The stuck volume can hold its thread too. */
static void save_volumes(void) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    end.tv_sec += STUCK_SAVE_S;
    int threads = 0;
    for (int i = 0; i < g_part_count; i++) {
        pthread_t thread;
        if (!g_parts[i].rw || pthread_create(&thread, NULL, save_volume, g_parts[i].mp) != 0) continue;
        pthread_detach(thread);
        threads++;
    }
    while (threads > 0) {
        if (sem_clockwait(&g_saved, CLOCK_MONOTONIC, &end) == 0) threads--;
        else if (errno != EINTR) return;
    }
}

/* CranOS keeps the console of a service that ended. Only the messages of the kernel reach it at once. */
static void note_stuck_request(void) {
    char text[320];
    int len = snprintf(text, sizeof(text), "<2>storage-svc: request %u for %s stands still, and no disk works\n", g_work.op,
                       g_work.name);
    int log = open("/dev/kmsg", O_WRONLY | O_CLOEXEC);
    if (log < 0) return;
    if (write(log, text, (size_t)len) != len) fprintf(stderr, "[storage-svc] %s", text + 3);
    close(log);
}

static void *guard_requests(void *arg) {
    (void)arg;
    rest_until_work();
    for (;;) {
        wait_for_stuck_work();
        unsigned number = __atomic_load_n(&g_work.number, __ATOMIC_SEQ_CST);
        note_stuck_request();
        save_volumes();
        /* With a 2 CranOS never gives this request to a service again. */
        if (__atomic_load_n(&g_work.number, __ATOMIC_SEQ_CST) == number) vmcall2(HC_SHUTDOWN, g_work.op ? 2 : 1, 0);
        fprintf(stderr, "[storage-svc] the request ended after all\n");
    }
    return NULL;
}

/* The path in the payload of a request. Some requests have more data after it. */
static size_t path_length(const uint8_t *buf) {
    uint32_t pay_len = rd_u32(buf + 20), aux0 = rd_u32(buf + 24);
    switch (rd_u16(buf + 4)) {
    case OP_WRITE: case OP_SYMLINK: case OP_FALLOCATE: case OP_RENAME: case OP_REPLACE: case OP_CLAIM_FILE:
        return aux0 < pay_len ? aux0 : pay_len;
    }
    return pay_len;
}

/* The desktop writes a byte to this console when a sleeping service gets a request. */
static int g_bell = -1;

static void open_bell(const char *console) {
    int fd = open(console, O_RDWR | O_NOCTTY | O_CLOEXEC);
    struct termios mode;
    /* A desktop of an earlier version has no such console. */
    if (fd < 0) return;
    if (tcgetattr(fd, &mode) == 0) {
        cfmakeraw(&mode);
        if (tcsetattr(fd, TCSANOW, &mode) == 0) {
            g_bell = fd;
            return;
        }
    }
    close(fd);
}

/* Waits after `empty` questions without a request. The next request often follows at once, so the
 * service first asks again soon. */
static void wait_for_request(unsigned empty) {
    if (empty < 64) {
        __asm__ volatile("pause");
        return;
    }
    struct timespec pause = {0, 100000};
    if (empty >= 512) {
        uint64_t came = g_bell < 0 ? UINT64_MAX : vmcall2(HC_STORAGE_SVC_RECV, 0, 0);
        if (came == 1) return;
        /* Linux runs its own work meanwhile, for example a save of a journal. */
        char byte[16];
        if (came == 0 && read(g_bell, byte, sizeof(byte)) > 0) return;
        pause.tv_nsec = 2000000;
    }
    nanosleep(&pause, NULL);
}

#ifdef STORAGE_TEST_CRASH_ASLEEP
#include <signal.h>

static void crash_now(int sig) {
    (void)sig;
    vmcall2(HC_SHUTDOWN, 1, 0);
}
#endif

/* The sums read files of a person, so they can hang as a request can. */
static int look_at_sums(void) {
    static const char name[] = "the sum of a home";
    begin_work(0, name, sizeof(name) - 1);
    int more = work_on_sums();
    end_work();
    return more;
}

int main(void) {
    mkdir("/proc", 0755);
    mkdir("/sys", 0755);
    mkdir("/dev", 0755);
    mount("proc", "/proc", "proc", 0, "");
    mount("sysfs", "/sys", "sysfs", 0, "");
    mount("devtmpfs", "/dev", "devtmpfs", 0, "");

    /* An app guest keeps a write for 1.5 s at the longest. Linux looks at old writes each 5 s. With 30 s for
     * the age here, a power cut could take more than the 35 s of a normal Linux. */
    int age = open("/proc/sys/vm/dirty_expire_centisecs", O_WRONLY | O_CLOEXEC);
    if (age >= 0) {
        if (write(age, "2800\n", 5) != 5) perror("[storage-svc] dirty_expire_centisecs");
        close(age);
    }

    g_can_limit = has_groups();
    char report[2048];
    mount_all_leased_partitions(report, sizeof(report));

#ifdef STORAGE_TEST_CRASH_STARTS
    /* The file has one byte for each start that ends here. */
    int left = open(STORAGE_ROOT "/" STORAGE_TEST_CRASH_STARTS, O_RDWR | O_CLOEXEC);
    struct stat starts;
    if (left >= 0 && fstat(left, &starts) == 0 && starts.st_size > 0) {
        if (ftruncate(left, starts.st_size - 1) == 0) fsync(left);
        vmcall2(HC_SHUTDOWN, 1, 0);
    }
#endif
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

    open_bell("/dev/hvc0");
    pthread_t cache;
    if (sem_init(&g_look, 0, 0) != 0 || sem_init(&g_hurry, 0, 0) != 0 ||
        pthread_create(&cache, NULL, give_cache_back, NULL) != 0)
        fprintf(stderr, "[storage-svc] the file cache keeps its memory\n");
    pthread_t guard;
    g_work.thread = gettid();
    if (sem_init(&g_guard, 0, 0) != 0 || sem_init(&g_saved, 0, 0) != 0 ||
        pthread_create(&guard, NULL, guard_requests, NULL) != 0)
        fprintf(stderr, "[storage-svc] nobody looks after the requests\n");
#ifdef STORAGE_TEST_CRASH_ASLEEP
    signal(SIGALRM, crash_now);
    alarm(STORAGE_TEST_CRASH_ASLEEP);
#endif
    unsigned empty = 0;
    for (;;) {
        uint64_t got = buffer_call(HC_STORAGE_SVC_RECV, buf, VFS_BUF_BYTES);
        if (got == 0) {
            if (look_at_sums()) continue;
            if (empty < 512) empty++;
            wait_for_request(empty);
            continue;
        }
        if (got == UINT64_MAX) {
            break;
        }
        empty = 0;
        plan_look();
        begin_work(rd_u16(buf + 4), buf + VFS_HEADER_BYTES, path_length(buf));
#ifdef STORAGE_TEST_EXIT_AFTER
        static unsigned requests;
        if (++requests > STORAGE_TEST_EXIT_AFTER) break;
#endif
#ifdef STORAGE_TEST_CRASH_NAME
        /* The disk keeps what a crash leaves there. The payload of the request has the path. */
        if (memmem(buf + VFS_HEADER_BYTES, rd_u32(buf + 20), STORAGE_TEST_CRASH_NAME,
                   sizeof(STORAGE_TEST_CRASH_NAME) - 1)) vmcall2(HC_SHUTDOWN, 1, 0);
#endif
#ifdef STORAGE_TEST_STUCK_NAME
        while (memmem(buf + VFS_HEADER_BYTES, rd_u32(buf + 20), STORAGE_TEST_STUCK_NAME,
                      sizeof(STORAGE_TEST_STUCK_NAME) - 1)) pause();
#endif
        /* The dates of new files come from the clock of this service. */
        if (!only_reads(rd_u16(buf + 4))) follow_host_clock();
        int should_exit = handle_rpc(buf);
        end_work();
        uint32_t out_pay = rd_u32(buf + 20);
        buffer_call(HC_STORAGE_SVC_SEND, buf, VFS_HEADER_BYTES + out_pay);
        if (should_exit) {
            break;
        }
        /* Other programs can keep the service busy. The program that waits still gets its sum. */
        if (g_sum_wanted != 0) (void)look_at_sums();
    }

    char failed[256];
    static const char all[] = "all volumes";
    begin_work(0, all, sizeof(all) - 1);
    (void)sync_and_unmount_all(failed, sizeof(failed));
    vmcall2(HC_SHUTDOWN, 0, 0);
    return 0;
}
