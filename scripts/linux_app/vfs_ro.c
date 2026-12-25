/*
 * FUSE 7.x bridge between CranOS file systems and a container. The desktop
 * decides for each path if the container can read or change it. A document that
 * the person opened can be writable in a mount that is read-only otherwise.
 *
 * Uses zero external libraries: speaks the Linux kernel /dev/fuse wire ABI
 * directly and fetches metadata/directory pages/file slices via HC_VFS_RO.
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <sched.h>
#include <signal.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "files_written.h"

#ifdef __linux__
#include <grp.h>
#include <linux/fuse.h>
#include <sys/mount.h>
#include <sys/sysmacros.h>
#include <sys/wait.h>
#else
/* Host-portable Linux FUSE 7.23+ ABI definitions for unit testing on non-Linux hosts. */
#define FUSE_KERNEL_VERSION 7
#define FUSE_KERNEL_MINOR_VERSION 31
#define FUSE_ROOT_ID 1

#define FUSE_LOOKUP 1
#define FUSE_FORGET 2
#define FUSE_GETATTR 3
#define FUSE_SETATTR 4
#define FUSE_READLINK 5
#define FUSE_SYMLINK 6
#define FUSE_MKNOD 8
#define FUSE_MKDIR 9
#define FUSE_UNLINK 10
#define FUSE_RMDIR 11
#define FUSE_RENAME 12
#define FUSE_LINK 13
#define FUSE_OPEN 14
#define FUSE_READ 15
#define FUSE_WRITE 16
#define FUSE_STATFS 17
#define FUSE_RELEASE 18
#define FUSE_FSYNC 20
#define FUSE_SETXATTR 21
#define FUSE_GETXATTR 22
#define FUSE_LISTXATTR 23
#define FUSE_REMOVEXATTR 24
#define FUSE_FLUSH 25
#define FUSE_INIT 26
#define FUSE_OPENDIR 27
#define FUSE_READDIR 28
#define FUSE_RELEASEDIR 29
#define FUSE_FSYNCDIR 30
#define FUSE_ACCESS 34
#define FUSE_CREATE 35
#define FUSE_DESTROY 38
#define FUSE_IOCTL 39
#define FUSE_BATCH_FORGET 42
#define FUSE_FALLOCATE 43
#define FUSE_READDIRPLUS 44
#define FUSE_RENAME2 45
#define FUSE_LSEEK 46
#define FUSE_COPY_FILE_RANGE 47

struct fuse_in_header {
    uint32_t len;
    uint32_t opcode;
    uint64_t unique;
    uint64_t nodeid;
    uint32_t uid;
    uint32_t gid;
    uint32_t pid;
    uint16_t total_extlen;
    uint16_t padding;
};

struct fuse_out_header {
    uint32_t len;
    int32_t error;
    uint64_t unique;
};

struct fuse_attr {
    uint64_t ino;
    uint64_t size;
    uint64_t blocks;
    uint64_t atime;
    uint64_t mtime;
    uint64_t ctime;
    uint32_t atimensec;
    uint32_t mtimensec;
    uint32_t ctimensec;
    uint32_t mode;
    uint32_t nlink;
    uint32_t uid;
    uint32_t gid;
    uint32_t rdev;
    uint32_t blksize;
    uint32_t flags;
};

struct fuse_entry_out {
    uint64_t nodeid;
    uint64_t generation;
    uint64_t entry_valid;
    uint64_t attr_valid;
    uint32_t entry_valid_nsec;
    uint32_t attr_valid_nsec;
    struct fuse_attr attr;
};

struct fuse_attr_out {
    uint64_t attr_valid;
    uint64_t attr_valid_nsec_pad; /* low32=attr_valid_nsec, high32=dummy */
    struct fuse_attr attr;
};

struct fuse_open_in {
    uint32_t flags;
    uint32_t open_flags;
};

struct fuse_open_out {
    uint64_t fh;
    uint32_t open_flags;
    uint32_t padding;
};

struct fuse_read_in {
    uint64_t fh;
    uint64_t offset;
    uint32_t size;
    uint32_t read_flags;
    uint64_t lock_owner;
    uint32_t flags;
    uint32_t padding;
};

struct fuse_forget_in {
    uint64_t nlookup;
};

struct fuse_batch_forget_in {
    uint32_t count;
    uint32_t dummy;
};

struct fuse_forget_one {
    uint64_t nodeid;
    uint64_t nlookup;
};

struct fuse_access_in {
    uint32_t mask;
    uint32_t padding;
};

struct fuse_init_in {
    uint32_t major;
    uint32_t minor;
    uint32_t max_readahead;
    uint32_t flags;
};

struct fuse_init_out {
    uint32_t major;
    uint32_t minor;
    uint32_t max_readahead;
    uint32_t flags;
    uint16_t max_background;
    uint16_t congestion_threshold;
    uint32_t max_write;
    uint32_t time_gran;
    uint16_t max_pages;
    uint16_t map_alignment;
    uint32_t flags2;
    uint32_t unused[7];
};

struct fuse_kstatfs {
    uint64_t blocks;
    uint64_t bfree;
    uint64_t bavail;
    uint64_t files;
    uint64_t ffree;
    uint32_t bsize;
    uint32_t namelen;
    uint32_t frsize;
    uint32_t padding;
    uint32_t spare[6];
};

struct fuse_statfs_out {
    struct fuse_kstatfs st;
};

struct fuse_write_in {
    uint64_t fh;
    uint64_t offset;
    uint32_t size;
    uint32_t write_flags;
    uint64_t lock_owner;
    uint32_t flags;
    uint32_t padding;
};

struct fuse_write_out {
    uint32_t size;
    uint32_t padding;
};

struct fuse_create_in {
    uint32_t flags;
    uint32_t mode;
    uint32_t umask;
    uint32_t open_flags;
};

struct fuse_mknod_in {
    uint32_t mode;
    uint32_t rdev;
    uint32_t umask;
    uint32_t padding;
};

struct fuse_getxattr_in {
    uint32_t size;
    uint32_t padding;
};

struct fuse_getxattr_out {
    uint32_t size;
    uint32_t padding;
};

struct fuse_mkdir_in {
    uint32_t mode;
    uint32_t umask;
};

struct fuse_rename_in {
    uint64_t newdir;
};

struct fuse_rename2_in {
    uint64_t newdir;
    uint32_t flags;
    uint32_t padding;
};

struct fuse_setattr_in {
    uint32_t valid;
    uint32_t padding;
    uint64_t fh;
    uint64_t size;
    uint64_t lock_owner;
    uint64_t atime;
    uint64_t mtime;
    uint64_t ctime;
    uint32_t atimensec;
    uint32_t mtimensec;
    uint32_t ctimensec;
    uint32_t mode;
    uint32_t unused4;
    uint32_t uid;
    uint32_t gid;
    uint32_t unused5;
};

struct fuse_fallocate_in {
    uint64_t fh;
    uint64_t offset;
    uint64_t length;
    uint32_t mode;
    uint32_t padding;
};

#define FATTR_MODE  (1U << 0)
#define FATTR_UID   (1U << 1)
#define FATTR_GID   (1U << 2)
#define FATTR_SIZE  (1U << 3)
#define FATTR_MTIME (1U << 5)

struct fuse_dirent {
    uint64_t ino;
    uint64_t off;
    uint32_t namelen;
    uint32_t type;
    char name[];
};

#define FUSE_NAME_OFFSET offsetof(struct fuse_dirent, name)
#define FUSE_DIRENT_ALIGN(x) (((x) + sizeof(uint64_t) - 1) & ~(sizeof(uint64_t) - 1))
#define FUSE_DIRENT_SIZE(d) FUSE_DIRENT_ALIGN(FUSE_NAME_OFFSET + (d)->namelen)
#endif

#ifndef DT_DIR
#define DT_DIR 4
#endif
#ifndef DT_REG
#define DT_REG 8
#endif

#define VFS_HC_NUM 0xc4a00012ULL
#define VFS_MAGIC 0x56465331U
#define VFS2_MAGIC 0x56465332U
#define VFS_HEADER_BYTES 32U
#define VFS_BUF_BYTES 4096U
#define VFS_BULK_BUF_BYTES (1024U * 1024U)
#define VFS_MAX_PAYLOAD (VFS_BULK_BUF_BYTES - VFS_HEADER_BYTES)
#define VFS_READDIR_BUF_BYTES 65536U
#define VFS_MAX_PATH 512U

#define VFS_OP_STAT      1U
#define VFS_OP_READDIR   2U
#define VFS_OP_READ      3U
#define VFS_OP_WRITE     4U
#define VFS_OP_CREATE    5U
#define VFS_OP_MKDIR     6U
#define VFS_OP_UNLINK    7U
#define VFS_OP_RMDIR     8U
#define VFS_OP_RENAME    9U
#define VFS_OP_TRUNCATE  10U
#define VFS_OP_CHMOD     11U
#define VFS_OP_SYMLINK   12U
#define VFS_OP_READLINK  13U
#define VFS_OP_STATFS    14U
#define VFS_OP_FSYNC     15U
#define VFS_OP_UTIMENS   16U
#define VFS_OP_FALLOCATE 17U
/* A fallocate with this mode leaves the size of the file. */
#define VFS_KEEP_SIZE 1U

/* This bridge can save a document. The desktop asks each running bridge and not the image. */
#ifndef VFS_STAT_CAN_SAVE
#define VFS_STAT_CAN_SAVE 1U
#endif

#define VFS_FLAG_IS_DIR     (1U << 0)
#define VFS_FLAG_IS_SYMLINK (1U << 1)
#define VFS_FLAG_WRITABLE   (1U << 2)
/* The home: no other guest and no other folder of this guest can change it. */
#define VFS_FLAG_ONE_WRITER (1U << 3)

#define VFS_MAX_READ_REPLY (1024U * 1024U)
#define VFS_MAX_WRITE_REQ  (512U * 1024U)
#define VFS_MAX_INODES 65536U

/* A file that lost its name lives on in this folder while a program has it open or mapped. The
 * folder is at the top of the home or of the mounted folder, so the old folder of the file can go
 * too. No program sees it. The name starts like the other hidden files of CranOS. */
#define VFS_KEPT_DIR ".cran-save-open"
#define VFS_KEPT_MAX_AGE (30ULL * 24U * 3600U)

/* An image can bring a prepared folder of the home. launch.sh then puts the changes of the home on top of it
 * with overlayfs, and the folder of the changes is in this file system. The kernel needs two marks there.
 * Each is a normal entry on the disk of the person, so any file system and any copy of the home keeps it.
 * A deleted name of the image is a link to a place that no computer has. The guest sees it as the
 * character device 0:0. */
#define VFS_REMOVED "/dev/null/removed-by-cranos"
/* A folder with this file in it does not show the folder of the image with the same name. */
#define VFS_OWN_FOLDER ".cran-own-folder"
#define VFS_LAYERS_ENV "CRANOS_VFS_LAYERS"

#ifndef RENAME_EXCHANGE
#define RENAME_EXCHANGE (1U << 1)
#endif

#ifndef RENAME_WHITEOUT
#define RENAME_WHITEOUT (1U << 2)
#endif

/* The size and the flags of a FUSE_SETXATTR without FUSE_SETXATTR_EXT. */
#define VFS_SETXATTR_HEAD 8U

#ifndef FUSE_MAX_PAGES
#define FUSE_MAX_PAGES (1U << 22)
#endif

#ifndef FUSE_WRITEBACK_CACHE
#define FUSE_WRITEBACK_CACHE (1U << 16)
#endif
#ifndef FUSE_BIG_WRITES
#define FUSE_BIG_WRITES (1U << 5)
#endif

_Static_assert(sizeof(struct fuse_in_header) == 40, "fuse_in_header ABI size");
_Static_assert(sizeof(struct fuse_out_header) == 16, "fuse_out_header ABI size");
_Static_assert(sizeof(struct fuse_attr) == 88, "fuse_attr ABI size");
_Static_assert(sizeof(struct fuse_entry_out) == 128, "fuse_entry_out ABI size");
_Static_assert(sizeof(struct fuse_attr_out) == 104, "fuse_attr_out ABI size");
_Static_assert(sizeof(struct fuse_open_out) == 16, "fuse_open_out ABI size");
_Static_assert(sizeof(struct fuse_statfs_out) == 80, "fuse_statfs_out ABI size");

#ifndef CRANOS_VFS_RO_CALL
static uint64_t vfs_hypercall(unsigned char *page, size_t len) {
#if defined(__x86_64__)
    uint64_t result = VFS_HC_NUM;
    __asm__ volatile("vmmcall" : "+a"(result) : "b"(page), "c"(len) : "memory");
    return result;
#else
    (void)page;
    (void)len;
    return UINT64_MAX;
#endif
}
#define CRANOS_VFS_RO_CALL vfs_hypercall
#endif

static alignas(4096) unsigned char g_rpc_page[VFS_BULK_BUF_BYTES];
static size_t g_rpc_faulted_len = 0;

static void prefault_rpc_buf(size_t len) {
    if (len > VFS_BULK_BUF_BYTES) {
        len = VFS_BULK_BUF_BYTES;
    }
    for (size_t off = 0; off < len; off += 4096u) {
        volatile unsigned char *p = g_rpc_page + off;
        *p = *p;
    }
    if (len > 0) {
        volatile unsigned char *last = g_rpc_page + len - 1u;
        *last = *last;
    }
    if (len > g_rpc_faulted_len) {
        g_rpc_faulted_len = len;
    }
}

static void put_le16(unsigned char *p, uint16_t v) {
    p[0] = (unsigned char)(v & 0xffu);
    p[1] = (unsigned char)((v >> 8) & 0xffu);
}

static void put_le32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xffu);
    p[1] = (unsigned char)((v >> 8) & 0xffu);
    p[2] = (unsigned char)((v >> 16) & 0xffu);
    p[3] = (unsigned char)((v >> 24) & 0xffu);
}

static void put_le64(unsigned char *p, uint64_t v) {
    put_le32(p, (uint32_t)(v & 0xffffffffu));
    put_le32(p + 4, (uint32_t)(v >> 32));
}

static uint16_t get_le16(const unsigned char *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t get_le32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t get_le64(const unsigned char *p) {
    return (uint64_t)get_le32(p) | ((uint64_t)get_le32(p + 4) << 32);
}

/* The next request says that its file has a change of this time. */
static uint32_t g_rpc_unsaved;
/* The time of the last change of a content or a name, from the answer of the desktop. */
static uint32_t g_rpc_changed;
/* The time that the file has after the last write, in seconds. 0 comes from an older service. */
static uint32_t g_rpc_mtime;

static int vfs_rpc_ex(uint32_t magic, uint16_t op, uint64_t arg0, uint32_t arg1,
                      uint32_t aux0, const char *path,
                      const unsigned char *extra_in, size_t extra_in_len,
                      uint64_t *out_arg0, uint32_t *out_arg1,
                      uint32_t *out_aux0, uint32_t *out_aux1,
                      unsigned char *out_payload, size_t out_cap,
                      size_t *out_payload_len) {
    size_t path_len = strlen(path);
    uint32_t unsaved = g_rpc_unsaved;
    g_rpc_unsaved = 0;
    if (path_len == 0 || path_len > VFS_MAX_PATH) {
        return -EINVAL;
    }
    if (extra_in_len > VFS_MAX_PAYLOAD - path_len) {
        return -EINVAL;
    }
    size_t req_pay_len = path_len + extra_in_len;

    size_t call_len = VFS_BUF_BYTES;
    if (VFS_HEADER_BYTES + req_pay_len > call_len) {
        call_len = ((VFS_HEADER_BYTES + req_pay_len) + 4095u) & ~4095u;
    }
    if (op == VFS_OP_READ && arg1 > 0) {
        size_t need = VFS_HEADER_BYTES + (size_t)arg1;
        size_t rd_len = (need + 4095u) & ~4095u;
        if (rd_len > call_len) {
            call_len = rd_len;
        }
    } else if (op == VFS_OP_READDIR) {
        size_t dir_len = VFS_READDIR_BUF_BYTES;
        if (out_cap > 0 && VFS_HEADER_BYTES + out_cap < dir_len) {
            dir_len = ((VFS_HEADER_BYTES + out_cap) + 4095u) & ~4095u;
        }
        if (dir_len > call_len) {
            call_len = dir_len;
        }
    }
    if (call_len < VFS_BUF_BYTES) {
        call_len = VFS_BUF_BYTES;
    }
    if (call_len > VFS_BULK_BUF_BYTES) {
        call_len = VFS_BULK_BUF_BYTES;
    }
    if (call_len > g_rpc_faulted_len) {
        prefault_rpc_buf(call_len);
    }

    uint64_t rc = UINT64_MAX;
    for (int attempt = 0; attempt < 4; ++attempt) {
        memset(g_rpc_page, 0, VFS_HEADER_BYTES);
        put_le32(g_rpc_page + 0, magic);
        put_le16(g_rpc_page + 4, op);
        put_le16(g_rpc_page + 6, 0);
        put_le64(g_rpc_page + 8, op == VFS_OP_STAT ? VFS_STAT_CAN_SAVE : arg0);
        put_le32(g_rpc_page + 16, arg1);
        put_le32(g_rpc_page + 20, (uint32_t)req_pay_len);
        put_le32(g_rpc_page + 24, aux0);
        put_le32(g_rpc_page + 28, unsaved);
        memcpy(g_rpc_page + VFS_HEADER_BYTES, path, path_len);
        if (extra_in && extra_in_len > 0) {
            memcpy(g_rpc_page + VFS_HEADER_BYTES + path_len, extra_in, extra_in_len);
        }

        rc = CRANOS_VFS_RO_CALL(g_rpc_page, call_len);
        if (rc != UINT64_MAX) {
            break;
        }
        prefault_rpc_buf(call_len);
        sched_yield();
    }
    if (rc == UINT64_MAX) {
        return -EIO;
    }

    if (get_le32(g_rpc_page + 0) != magic) {
        return -EIO;
    }
    int16_t status = (int16_t)get_le16(g_rpc_page + 6);
    if (status < 0) {
        return (int)status;
    }
    uint32_t payload_len = get_le32(g_rpc_page + 20);
    if (payload_len > call_len - VFS_HEADER_BYTES) {
        return -EIO;
    }
    if (out_arg0) {
        *out_arg0 = get_le64(g_rpc_page + 8);
    }
    if (out_arg1) {
        *out_arg1 = get_le32(g_rpc_page + 16);
    }
    if (out_aux0) {
        *out_aux0 = get_le32(g_rpc_page + 24);
    }
    if (out_aux1) {
        *out_aux1 = get_le32(g_rpc_page + 28);
    }
    if (out_payload_len) {
        *out_payload_len = payload_len;
    }
    if (op == VFS_OP_WRITE || op == VFS_OP_TRUNCATE || op == VFS_OP_FALLOCATE || op == VFS_OP_RENAME) {
        g_rpc_changed = get_le32(g_rpc_page + 28);
        g_rpc_mtime = op == VFS_OP_WRITE ? get_le32(g_rpc_page + 24) : 0;
    } else if (op == VFS_OP_CREATE && payload_len == 4u) {
        /* The header has the time of the file here. */
        g_rpc_changed = get_le32(g_rpc_page + VFS_HEADER_BYTES);
    }
    if (out_payload && payload_len > 0) {
        if (payload_len > out_cap) {
            return -EIO;
        }
        memcpy(out_payload, g_rpc_page + VFS_HEADER_BYTES, payload_len);
    }
    return 0;
}

static int vfs_rpc(uint16_t op, uint64_t arg0, uint32_t arg1, const char *path,
                   uint64_t *out_arg0, uint32_t *out_arg1,
                   unsigned char *out_payload, size_t out_cap,
                   size_t *out_payload_len) {
    return vfs_rpc_ex(VFS_MAGIC, op, arg0, arg1, 0, path, NULL, 0,
                      out_arg0, out_arg1, NULL, NULL,
                      out_payload, out_cap, out_payload_len);
}

typedef struct {
    uint64_t ino;
    uint64_t parent;
    uint64_t nlookup;
    uint64_t size;
    uint32_t mode;
    uint32_t mtime;
    int is_dir;
    int is_symlink;
    int writable;
    int dirty;
    int created;
    /* The times of the changes that no save to the drive followed, as the desktop counts them. A crash
     * of the storage service can take such a change. 0 means none. */
    uint32_t unsaved_first, unsaved_last;
    /* The last such change since the first open. The desktop refuses requests for an open file that a
     * crash changed. */
    uint32_t open_change;
    /* The program heard of an error of this file. */
    int told;
    int used;
    /* Open files of this node. The kernel sends a release after the last close and unmap. */
    uint32_t opens;
    /* The file has no name any more. Its last release deletes it. */
    int kept;
    /* The next node with the same bucket. A free slot has the next free slot in `ino_next`. */
    uint32_t ino_next, path_next;
    /* A mark for a deleted name of the image. */
    int removed;
    /* The size and the time that Linux has for this file, see `cached`. */
    uint64_t seen_size;
    uint64_t seen_mtime;
    uint32_t seen_mtime_ns;
    /* A write came after the last time from Linux. The disk gave the file this time then, or 0. */
    int wrote;
    uint32_t wrote_at;
    /* The bridge told Linux the size and the time at this moment. The first open after it sets 0. */
    int64_t looked_us;
    /* Somebody else changed the file. The next search for its name gets a new number. Linux only gives this
     * one back. */
    int old;
    /* The name of this old node is deleted. */
    int gone;
    char path[VFS_MAX_PATH + 1];
} VfsInode;

typedef struct {
    VfsInode *nodes;
    size_t cap;
    uint64_t next_ino;
    /* The nodes in use by their number and by their path. A program can use a home with thousands of
     * files, and each request looks for its node. Both tables have `cap` buckets, a power of two. */
    uint32_t *by_ino, *by_path;
    uint32_t free_slot;
    int rw_enabled;
    int destroyed;
    /* An overlay of this guest has its changes here. */
    int layers;
    /* This mount is the home of the only guest that changes it. Linux keeps the writes of the programs for a
     * moment and sends them together. It trusts its own size and time of each file then, and it does not
     * look at the answers of this bridge. */
    int cached;
    /* Makes the names of the kept files unique among all guests. */
    uint64_t kept_tag;
    uint32_t kept_count;
} VfsState;

#define NO_NODE UINT32_MAX

static uint32_t *ino_bucket(const VfsState *st, uint64_t ino) {
    return &st->by_ino[ino & (st->cap - 1u)];
}

static uint32_t *path_bucket(const VfsState *st, const char *path) {
    uint32_t hash = 2166136261u;
    for (const char *p = path; *p; ++p) {
        hash = (hash ^ (unsigned char)*p) * 16777619u;
    }
    return &st->by_path[(hash ^ (hash >> 16)) & (uint32_t)(st->cap - 1u)];
}

static void put_in_path_table(VfsState *st, VfsInode *node) {
    uint32_t *bucket = path_bucket(st, node->path);
    node->path_next = *bucket;
    *bucket = (uint32_t)(node - st->nodes);
}

static void take_from_path_table(VfsState *st, const VfsInode *node) {
    uint32_t slot = (uint32_t)(node - st->nodes);
    uint32_t *at = path_bucket(st, node->path);
    while (*at != slot) {
        at = &st->nodes[*at].path_next;
    }
    *at = node->path_next;
}

static void inode_index(VfsState *st, VfsInode *node) {
    uint32_t *bucket = ino_bucket(st, node->ino);
    node->used = 1;
    node->ino_next = *bucket;
    *bucket = (uint32_t)(node - st->nodes);
    if (!node->old) {
        put_in_path_table(st, node);
    }
}

/* The node is not in use any more. */
static void inode_free(VfsState *st, VfsInode *node) {
    uint32_t slot = (uint32_t)(node - st->nodes);
    uint32_t *at = ino_bucket(st, node->ino);
    while (*at != slot) {
        at = &st->nodes[*at].ino_next;
    }
    *at = node->ino_next;
    if (!node->old) {
        take_from_path_table(st, node);
    }
    node->used = 0;
    node->nlookup = 0;
    node->ino_next = st->free_slot;
    st->free_slot = slot;
}

static void inode_set_path(VfsState *st, VfsInode *node, const char *path) {
    size_t len = strnlen(path, VFS_MAX_PATH);
    take_from_path_table(st, node);
    memcpy(node->path, path, len);
    node->path[len] = '\0';
    put_in_path_table(st, node);
}

/* Makes room for `cap` nodes. The nodes move, so no caller may keep a pointer to a node. */
static int vfs_state_grow(VfsState *st, size_t cap) {
    uint32_t *by_ino = malloc(cap * sizeof(uint32_t)), *by_path = malloc(cap * sizeof(uint32_t));
    VfsInode *nodes = by_ino && by_path ? realloc(st->nodes, cap * sizeof(VfsInode)) : NULL;
    if (!nodes) {
        free(by_ino);
        free(by_path);
        return -ENOMEM;
    }
    memset(nodes + st->cap, 0, (cap - st->cap) * sizeof(VfsInode));
    memset(by_ino, 0xff, cap * sizeof(uint32_t));
    memset(by_path, 0xff, cap * sizeof(uint32_t));
    free(st->by_ino);
    free(st->by_path);
    st->nodes = nodes;
    st->by_ino = by_ino;
    st->by_path = by_path;
    st->cap = cap;
    st->free_slot = NO_NODE;
    for (size_t slot = cap; slot-- > 0;) {
        if (nodes[slot].used) {
            inode_index(st, &nodes[slot]);
        } else {
            nodes[slot].ino_next = st->free_slot;
            st->free_slot = (uint32_t)slot;
        }
    }
    return 0;
}

/* Linux has each change on the disk after 90 s. `unsaved_files.rs` has the same number. */
#define VFS_WRITTEN_AFTER 900u

/* An open mostly follows the search for its name at once. A later open must look at the disk again. */
#ifndef VFS_FRESH_US
#define VFS_FRESH_US 2000
#endif

/* Notes the last change for this file. */
static void node_changed(VfsInode *node) {
    uint32_t at = g_rpc_changed;
    if (at == 0) {
        return;
    }
    if (node->unsaved_last == 0 || at - node->unsaved_last > VFS_WRITTEN_AFTER) {
        node->unsaved_first = at;
    }
    node->unsaved_last = at;
    if (node->opens > 0) {
        node->open_change = at;
    }
}

static void node_saved(VfsInode *node) {
    node->unsaved_first = node->unsaved_last = node->open_change = 0;
    node->told = 0;
}

/* The file has a new user. The program reads what the disk has now, so an older change does not
 * matter for its requests. */
static void node_open(VfsInode *node) {
    if (node->opens++ == 0) {
        node->open_change = 0;
    }
}

/* A request for the content of an open file. */
static int node_rpc(VfsInode *node, uint32_t magic, uint16_t op, uint64_t arg0, uint32_t arg1, uint32_t aux0,
                    const unsigned char *extra, size_t extra_len, uint64_t *out_arg0,
                    unsigned char *out, size_t out_cap, size_t *out_len) {
    g_rpc_unsaved = op == VFS_OP_FSYNC ? node->unsaved_last : node->open_change;
    int err = vfs_rpc_ex(magic, op, arg0, arg1, aux0, node->path, extra, extra_len, out_arg0, NULL, NULL,
                         NULL, out, out_cap, out_len);
    if (err == 0 && op != VFS_OP_READ && op != VFS_OP_FSYNC) {
        node_changed(node);
    }
    node->told |= err == -EIO;
    return err;
}

/* The first folder of a mount with the cache is the home. */
static int vfs_state_init(VfsState *st, int cached) {
    memset(st, 0, sizeof(*st));
    if (vfs_state_grow(st, 256) != 0) {
        return -ENOMEM;
    }
    VfsInode *root = &st->nodes[0];
    st->free_slot = root->ino_next;
    root->ino = FUSE_ROOT_ID;
    root->parent = FUSE_ROOT_ID;
    root->nlookup = 1;
    root->is_dir = 1;
    snprintf(root->path, sizeof(root->path), "%s", cached ? "/home" : "/");
    st->cached = cached;
    inode_index(st, root);
    st->next_ino = FUSE_ROOT_ID + 1;
    st->kept_tag = ((uint64_t)time(NULL) << 24) ^ (uint64_t)getpid();
    int random = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (random >= 0) {
        ssize_t got = read(random, &st->kept_tag, sizeof(st->kept_tag));
        (void)got;
        close(random);
    }
    return 0;
}

static void vfs_state_free(VfsState *st) {
    free(st->nodes);
    free(st->by_ino);
    free(st->by_path);
    st->nodes = NULL;
    st->by_ino = st->by_path = NULL;
    st->cap = 0;
}

static VfsInode *inode_find_by_id(VfsState *st, uint64_t ino) {
    for (uint32_t slot = *ino_bucket(st, ino); slot != NO_NODE; slot = st->nodes[slot].ino_next) {
        if (st->nodes[slot].ino == ino) {
            return &st->nodes[slot];
        }
    }
    return NULL;
}

static VfsInode *inode_find_by_path(VfsState *st, const char *path) {
    for (uint32_t slot = *path_bucket(st, path); slot != NO_NODE; slot = st->nodes[slot].path_next) {
        if (strcmp(st->nodes[slot].path, path) == 0) {
            return &st->nodes[slot];
        }
    }
    return NULL;
}

static VfsInode *inode_intern(VfsState *st, uint64_t parent, const char *path,
                              int is_dir, uint64_t size) {
    VfsInode *node = inode_find_by_path(st, path);
    if (node) {
        node->is_dir = is_dir;
        node->size = size;
        node->parent = parent;
        node->nlookup += 1;
        return node;
    }
    if (st->free_slot == NO_NODE &&
        (st->cap >= VFS_MAX_INODES || vfs_state_grow(st, st->cap * 2u) != 0)) {
        return NULL;
    }
    node = &st->nodes[st->free_slot];
    st->free_slot = node->ino_next;
    memset(node, 0, sizeof(*node));
    node->ino = st->next_ino++;
    node->parent = parent;
    node->nlookup = 1;
    node->size = size;
    node->is_dir = is_dir;
    snprintf(node->path, sizeof(node->path), "%s", path);
    inode_index(st, node);
    return node;
}

static int64_t clock_us(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)now.tv_sec * 1000000 + now.tv_nsec / 1000;
}

/* Linux has these facts of a file from now on. */
static void node_seen(VfsInode *node) {
    node->looked_us = clock_us();
    node->seen_size = node->size;
    node->seen_mtime = node->mtime;
    node->seen_mtime_ns = 0;
    node->wrote = 0;
}

/* Gives the file the time that Linux has for it. The mount with the cache counts whole seconds. The disk mostly
 * gave the file the same second at the last write, so most new files need no request. */
static int node_send_time(const VfsState *st, VfsInode *node, uint64_t mtime, uint32_t mtime_ns) {
    int has_it = st->cached && node->wrote && node->wrote_at != 0 && node->wrote_at == mtime;
    int err = has_it ? 0 : vfs_rpc_ex(VFS2_MAGIC, VFS_OP_UTIMENS, mtime, mtime_ns, 0, node->path, NULL, 0, NULL,
                                      NULL, NULL, NULL, NULL, 0, NULL);
    if (err == 0) {
        node->seen_mtime = mtime;
        node->seen_mtime_ns = mtime_ns;
        node->wrote = 0;
    }
    return err;
}

/* Looks at the facts that the disk has for a name. Linux sends all changes of a file before its last close.
 * When the disk has another size or time after that, somebody else changed the file. Linux would keep its
 * own size, so the name gets a new number. */
static void inode_renew(VfsState *st, const char *path, int is_file, uint64_t size, uint32_t mtime) {
    VfsInode *node = st->cached ? inode_find_by_path(st, path) : NULL;
    if (!node || node->is_dir || node->is_symlink || node->opens > 0 ||
        (is_file && node->seen_size == size && (uint32_t)node->seen_mtime == mtime)) {
        return;
    }
    take_from_path_table(st, node);
    node->old = 1;
}

static void inode_forget(VfsState *st, uint64_t ino, uint64_t nlookup) {
    VfsInode *node = ino == FUSE_ROOT_ID ? NULL : inode_find_by_id(st, ino);
    if (!node) {
        return;
    }
    if (nlookup < node->nlookup) {
        node->nlookup -= nlookup;
    } else if (node->opens > 0) {
        node->nlookup = 0;
    } else {
        inode_free(st, node);
    }
}

static uint64_t synthetic_child_ino(const char *parent_path, const char *name,
                                    size_t name_len) {
    uint64_t h = 1469598103934665603ULL;
    for (const char *p = parent_path; *p; ++p) {
        h ^= (uint64_t)(unsigned char)*p;
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)'/';
    h *= 1099511628211ULL;
    for (size_t i = 0; i < name_len; ++i) {
        h ^= (uint64_t)(unsigned char)name[i];
        h *= 1099511628211ULL;
    }
    return (h & 0x3fffffffffffffffULL) | 0x4000000000000000ULL;
}

static void fill_attr_ex(struct fuse_attr *a, const VfsInode *node) {
    memset(a, 0, sizeof(*a));
    a->ino = node->ino;
    a->size = node->is_dir ? 0 : node->size;
    a->blocks = node->is_dir ? 0 : ((node->size + 511ULL) / 512ULL);
    if (node->mode != 0) {
        a->mode = node->mode;
    } else if (node->is_symlink) {
        a->mode = (uint32_t)(S_IFLNK | 0777);
    } else if (node->is_dir) {
        a->mode = (uint32_t)(S_IFDIR | (node->writable ? 0755 : 0555));
    } else {
        a->mode = (uint32_t)(S_IFREG | (node->writable ? 0644 : 0444));
    }
    a->mtime = node->mtime;
    a->atime = node->mtime;
    a->ctime = node->mtime;
    a->nlink = node->kept || node->gone ? 0u : (node->is_dir ? 2u : 1u);
    a->uid = 1000u;
    a->gid = 1000u;
    a->blksize = 4096u;
    if (node->removed) {
        a->mode = (uint32_t)(S_IFCHR | 0600);
        a->size = 0;
        a->blocks = 0;
    }
}

static void inode_remove_path(VfsState *st, const char *path) {
    VfsInode *node = inode_find_by_path(st, path);
    if (!node) {
        return;
    }
    if (!st->cached || node->nlookup == 0) {
        inode_free(st, node);
        return;
    }
    /* With its own cache Linux sends the time of a file or a folder again after the delete. */
    take_from_path_table(st, node);
    node->old = node->gone = 1;
    node->wrote = node->dirty = 0;
}

/* Moves the node of a file or a folder with every node below it. */
static void inode_move_path(VfsState *st, const char *old_path, const char *new_path) {
    size_t old_len = strlen(old_path);
    for (size_t i = 1; i < st->cap; ++i) {
        VfsInode *node = &st->nodes[i];
        if (!node->used || node->old || strncmp(node->path, old_path, old_len) != 0 ||
            (node->path[old_len] != '\0' && node->path[old_len] != '/')) {
            continue;
        }
        char moved[2 * VFS_MAX_PATH + 2];
        int n = snprintf(moved, sizeof(moved), "%s%s", new_path, node->path + old_len);
        if (n < 0 || (size_t)n > VFS_MAX_PATH) {
            inode_free(st, node);
            continue;
        }
        inode_set_path(st, node, moved);
        node_changed(node);
    }
}

static void inode_set_parent(VfsState *st, const char *path, uint64_t parent) {
    VfsInode *node = inode_find_by_path(st, path);
    if (node) {
        node->parent = parent;
    }
}

static int host_path_op(uint16_t op, uint32_t arg1, const char *path) {
    return vfs_rpc_ex(VFS2_MAGIC, op, 0, arg1, 0, path, NULL, 0,
                      NULL, NULL, NULL, NULL, NULL, 0, NULL);
}

static int host_rename(const char *old_path, const char *new_path, uint32_t flags) {
    return vfs_rpc_ex(VFS2_MAGIC, VFS_OP_RENAME, 0, flags, (uint32_t)strlen(old_path),
                      old_path, (const unsigned char *)new_path, strlen(new_path),
                      NULL, NULL, NULL, NULL, NULL, 0, NULL);
}

/* `size` is the length of the text in a link. Only an entry with the right length needs a question. */
static int is_removed(const VfsState *st, const char *path, uint64_t size) {
    char target[sizeof(VFS_REMOVED)];
    size_t len = 0;
    return st->layers && size == sizeof(VFS_REMOVED) - 1u &&
           vfs_rpc_ex(VFS2_MAGIC, VFS_OP_READLINK, 0, 0, 0, path, NULL, 0, NULL, NULL, NULL, NULL,
                      (unsigned char *)target, sizeof(target), &len) == 0 &&
           len == sizeof(VFS_REMOVED) - 1u && memcmp(target, VFS_REMOVED, len) == 0;
}

static int host_mark_removed(const char *path) {
    return vfs_rpc_ex(VFS2_MAGIC, VFS_OP_SYMLINK, 0, 0, (uint32_t)strlen(path), path,
                      (const unsigned char *)VFS_REMOVED, sizeof(VFS_REMOVED) - 1u, NULL, NULL, NULL, NULL,
                      NULL, 0, NULL);
}

static int own_folder_mark(const char *folder, char *mark) {
    return snprintf(mark, VFS_MAX_PATH + 1u, "%s/" VFS_OWN_FOLDER, folder) <= (int)VFS_MAX_PATH ? 0 : -ENAMETOOLONG;
}

/* Returns the name of an attribute of overlayfs without its prefix, or NULL. */
static const char *layer_attribute(const VfsState *st, const char *name) {
    static const char *const PREFIXES[] = {"trusted.overlay.", "user.overlay."};
    for (size_t i = 0; st->layers && i < sizeof(PREFIXES) / sizeof(PREFIXES[0]); ++i) {
        if (strncmp(name, PREFIXES[i], strlen(PREFIXES[i])) == 0) {
            return name + strlen(PREFIXES[i]);
        }
    }
    return NULL;
}

/* Overlayfs keeps only one fact that it cannot find again: an "opaque" folder. The numbers of the files
 * in the image and the like are a help for the current mount. */
static int set_layer_attribute(const VfsInode *node, const char *name, const uint8_t *value, size_t len) {
    char mark[VFS_MAX_PATH + 1];
    if (strcmp(name, "redirect") == 0 || strcmp(name, "metacopy") == 0) {
        return -EOPNOTSUPP;
    }
    if (strcmp(name, "opaque") != 0 || len != 1u || value[0] != 'y') {
        return 0;
    }
    int err = node->is_dir ? own_folder_mark(node->path, mark) : -ENOTDIR;
    return err < 0 ? err : host_path_op(VFS_OP_CREATE, 0600u, mark);
}

static int remove_folder(const VfsState *st, const char *path) {
    char mark[VFS_MAX_PATH + 1];
    int err = host_path_op(VFS_OP_RMDIR, 0, path);
    if (err == -ENOTEMPTY && st->layers && own_folder_mark(path, mark) == 0 &&
        host_path_op(VFS_OP_UNLINK, 0, mark) == 0) {
        err = host_path_op(VFS_OP_RMDIR, 0, path);
        if (err < 0) {
            (void)host_path_op(VFS_OP_CREATE, 0600u, mark);
        }
    }
    return err;
}

/* Returns the length of the home or of the mounted folder at the start of a path, or 0. */
static size_t top_folder_len(const char *path) {
    static const char HOME[] = "/home", MOUNTS[] = "/mounts/";
    if (strncmp(path, HOME, sizeof(HOME) - 1u) == 0 &&
        (path[sizeof(HOME) - 1u] == '\0' || path[sizeof(HOME) - 1u] == '/')) {
        return sizeof(HOME) - 1u;
    }
    if (strncmp(path, MOUNTS, sizeof(MOUNTS) - 1u) == 0) {
        size_t name = strcspn(path + sizeof(MOUNTS) - 1u, "/");
        return name == 0 ? 0 : sizeof(MOUNTS) - 1u + name;
    }
    return 0;
}

static int is_kept_dir(const char *parent, const char *name, size_t name_len) {
    return name_len == sizeof(VFS_KEPT_DIR) - 1u && memcmp(name, VFS_KEPT_DIR, name_len) == 0 &&
           parent[0] == '/' && parent[1] != '\0' && top_folder_len(parent) == strlen(parent);
}

/* Moves a file that a program has open to a name that nobody else uses. `kept` gets this name. */
static int host_keep_file(VfsState *st, const char *path, char *kept) {
    size_t top = top_folder_len(path);
    char folder[VFS_MAX_PATH + 1];
    if (top == 0 || top + sizeof(VFS_KEPT_DIR) + 48u > VFS_MAX_PATH) {
        return -EXDEV;
    }
    snprintf(folder, sizeof(folder), "%.*s/%s", (int)top, path, VFS_KEPT_DIR);
    snprintf(kept, VFS_MAX_PATH + 1u, "%.*s/%s/%llx-%llx-%x", (int)top, path, VFS_KEPT_DIR,
             (unsigned long long)time(NULL), (unsigned long long)st->kept_tag, ++st->kept_count);
    int err = host_rename(path, kept, 0);
    /* Another guest with the same folder can remove the empty folder between the two steps. */
    for (int attempt = 0; err == -ENOENT && attempt < 3; ++attempt) {
        err = host_path_op(VFS_OP_MKDIR, 0700u, folder);
        if (err < 0 && err != -EEXIST) {
            return err;
        }
        err = host_rename(path, kept, 0);
    }
    if (err < 0) {
        (void)host_path_op(VFS_OP_RMDIR, 0, folder);
    }
    return err;
}

static void inode_keep(VfsState *st, VfsInode *node, const char *kept) {
    node->kept = 1;
    inode_set_path(st, node, kept);
    node_changed(node);
}

/* Deletes a kept file after its last use, and the folder with the last file in it. */
static void inode_drop_kept(VfsState *st, VfsInode *node) {
    char folder[VFS_MAX_PATH + 1];
    memcpy(folder, node->path, sizeof(folder));
    *strrchr(folder, '/') = '\0';
    (void)host_path_op(VFS_OP_UNLINK, 0, node->path);
    node->kept = 0;
    inode_free(st, node);
    size_t len = strlen(folder);
    for (size_t i = 1; i < st->cap; ++i) {
        const VfsInode *other = &st->nodes[i];
        if (other->used && other->kept && strncmp(other->path, folder, len) == 0) {
            return;
        }
    }
    (void)host_path_op(VFS_OP_RMDIR, 0, folder);
}

static void inode_release(VfsState *st, uint64_t ino) {
    VfsInode *node = inode_find_by_id(st, ino);
    if (!node || node->opens == 0 || --node->opens > 0) {
        return;
    }
    if (st->cached && node->wrote && !node->kept) {
        /* The last write overtook the time of the file on its way here. */
        (void)node_send_time(st, node, node->seen_mtime, node->seen_mtime_ns);
        node->wrote = 0;
    }
    if (node->told) {
        node_saved(node);
    }
    if (node->kept) {
        inode_drop_kept(st, node);
    } else if (node->nlookup == 0) {
        inode_free(st, node);
    }
}

/* Deletes a name. The file lives on while a program has it open or mapped. */
static int unlink_file(VfsState *st, const char *path) {
    VfsInode *node = inode_find_by_path(st, path);
    char kept[VFS_MAX_PATH + 1];
    if (node && node->opens > 0 && host_keep_file(st, path, kept) == 0) {
        inode_keep(st, node, kept);
        return 0;
    }
    /* A full disk can refuse a new folder. The person must still be able to delete the file. */
    int err = host_path_op(VFS_OP_UNLINK, 0, path);
    if (err == 0) {
        inode_remove_path(st, path);
    }
    return err;
}

/* Replaces a file that a program has open. The name leads to the old or to the new file at every
 * moment. When the machine stops between two steps, the name leads to the new file and the old
 * text stays under the old name of the new file. */
static int rename_over_open(VfsState *st, const char *old_path, const char *new_path,
                            VfsInode *target) {
    char kept[VFS_MAX_PATH + 1];
    int err = host_rename(old_path, new_path, RENAME_EXCHANGE);
    if (err == 0) {
        if (host_keep_file(st, old_path, kept) == 0) {
            inode_keep(st, target, kept);
        } else {
            (void)host_path_op(VFS_OP_UNLINK, 0, old_path);
        }
        return 0;
    }
    /* EINVAL: this file system cannot exchange two names. */
    if (err != -EINVAL || host_keep_file(st, new_path, kept) < 0) {
        return host_rename(old_path, new_path, 0);
    }
    err = host_rename(old_path, new_path, 0);
    if (err == 0) {
        inode_keep(st, target, kept);
    } else {
        (void)host_rename(kept, new_path, 0);
        *strrchr(kept, '/') = '\0';
        (void)host_path_op(VFS_OP_RMDIR, 0, kept);
    }
    return err;
}

static int rename_path(VfsState *st, const char *old_path, const char *new_path,
                       uint64_t old_parent, uint64_t new_parent, uint32_t flags) {
    VfsInode *target = inode_find_by_path(st, new_path);
    int err;
    if (flags == 0 && target && target->opens > 0 && !target->is_dir && top_folder_len(new_path) > 0) {
        err = rename_over_open(st, old_path, new_path, target);
    } else {
        err = host_rename(old_path, new_path, flags);
    }
    if (err < 0) {
        return err;
    }
    if ((flags & RENAME_EXCHANGE) != 0) {
        static const char ASIDE[] = "?";
        inode_move_path(st, new_path, ASIDE);
        inode_move_path(st, old_path, new_path);
        inode_move_path(st, ASIDE, old_path);
        inode_set_parent(st, old_path, old_parent);
    } else {
        inode_remove_path(st, new_path);
        inode_move_path(st, old_path, new_path);
    }
    inode_set_parent(st, new_path, new_parent);
    return 0;
}

/* Reads the time in the name of a kept file. Returns 0 for any other name. */
static uint64_t kept_since(const char *name, size_t len) {
    char text[64];
    unsigned long long since, tag;
    unsigned count;
    int end = 0;
    if (len >= sizeof(text)) {
        return 0;
    }
    memcpy(text, name, len);
    text[len] = '\0';
    if (sscanf(text, "%llx-%llx-%x%n", &since, &tag, &count, &end) != 3 || (size_t)end != len) {
        return 0;
    }
    return since;
}

/* Deletes the kept files of guests that ended without a release. Only one guest at a time has a
 * home, so nobody uses a kept file in it before this guest starts. Another guest can use the same
 * mounted folder now. There only a file of a month ago goes. */
static void clean_kept(const char *top, int only_old) {
    static unsigned char page[VFS_READDIR_BUF_BYTES];
    char folder[VFS_MAX_PATH + 1];
    if (snprintf(folder, sizeof(folder), "%s/%s", top, VFS_KEPT_DIR) >= (int)sizeof(folder)) {
        return;
    }
    uint64_t now = (uint64_t)time(NULL), cursor = 0;
    int left = 0;
    for (int pages = 0; pages < 4096; ++pages) {
        uint32_t next = 0;
        size_t len = 0;
        if (vfs_rpc(VFS_OP_READDIR, cursor, 0, folder, NULL, &next, page, sizeof(page), &len) < 0) {
            return;
        }
        int deleted = 0;
        for (size_t pos = 0; pos + 12u <= len;) {
            size_t name_len = get_le16(page + pos + 2);
            const char *name = (const char *)page + pos + 12u;
            pos += 12u + name_len;
            if (pos > len) {
                break;
            }
            uint64_t since = kept_since(name, name_len);
            char path[VFS_MAX_PATH + 1];
            if (since == 0 || (only_old && since + VFS_KEPT_MAX_AGE > now) ||
                snprintf(path, sizeof(path), "%s/%.*s", folder, (int)name_len, name) >= (int)sizeof(path) ||
                host_path_op(VFS_OP_UNLINK, 0, path) != 0) {
                left += 1;
                continue;
            }
            deleted += 1;
        }
        if (deleted > 0) {
            cursor = 0;
            left = 0;
        } else if (next != 0) {
            cursor = next;
        } else {
            break;
        }
    }
    if (left == 0) {
        (void)host_path_op(VFS_OP_RMDIR, 0, folder);
    }
}

/* A guest calls this at its first start only. A guest that goes on from its saved memory still has
 * its kept files open. */
static void clean_all_kept(VfsState *st) {
    static unsigned char mounts[VFS_READDIR_BUF_BYTES];
    size_t len = 0;
    if (!st->rw_enabled) {
        return;
    }
    clean_kept("/home", 0);
    if (vfs_rpc(VFS_OP_READDIR, 0, 0, "/mounts", NULL, NULL, mounts, sizeof(mounts), &len) < 0) {
        return;
    }
    for (size_t pos = 0; pos + 12u <= len;) {
        size_t name_len = get_le16(mounts + pos + 2);
        const char *name = (const char *)mounts + pos + 12u;
        pos += 12u + name_len;
        char top[VFS_MAX_PATH + 1];
        if (pos > len || snprintf(top, sizeof(top), "/mounts/%.*s", (int)name_len, name) >= (int)sizeof(top)) {
            break;
        }
        clean_kept(top, 1);
    }
}

static void write_reply(uint8_t *resp_buf, size_t resp_cap, uint64_t unique,
                        int32_t err, const void *body, size_t body_len,
                        size_t *resp_len_out) {
    size_t total = sizeof(struct fuse_out_header) + body_len;
    if (total > resp_cap) {
        *resp_len_out = 0;
        return;
    }
    struct fuse_out_header hdr;
    hdr.len = (uint32_t)total;
    hdr.error = err;
    hdr.unique = unique;
    memcpy(resp_buf, &hdr, sizeof(hdr));
    if (body_len > 0 && body != NULL) {
        memcpy(resp_buf + sizeof(hdr), body, body_len);
    }
    *resp_len_out = total;
}

static int append_dirent(uint8_t *dst, size_t cap, size_t *used, uint64_t ino,
                         uint64_t off, uint32_t type, const char *name,
                         size_t name_len) {
    size_t ent_size = (sizeof(struct fuse_dirent) + name_len + 7u) & ~7u;
    if (*used + ent_size > cap) {
        return 0;
    }
    memset(dst + *used, 0, ent_size);
    struct fuse_dirent d;
    d.ino = ino;
    d.off = off;
    d.namelen = (uint32_t)name_len;
    d.type = type;
    memcpy(dst + *used, &d, sizeof(d));
    memcpy(dst + *used + sizeof(d), name, name_len);
    *used += ent_size;
    return 1;
}

static int build_child_path(const char *parent, const char *name, char *out,
                            size_t out_cap) {
    if (!name || name[0] == '\0' || strcmp(name, ".") == 0 ||
        strcmp(name, "..") == 0 || strchr(name, '/') != NULL) {
        return -EACCES;
    }
    if (is_kept_dir(parent, name, strlen(name))) {
        return -ENOENT;
    }
    int n;
    if (strcmp(parent, "/") == 0) {
        n = snprintf(out, out_cap, "/%s", name);
    } else {
        n = snprintf(out, out_cap, "%s/%s", parent, name);
    }
    if (n <= 0 || (size_t)n >= out_cap || (size_t)n > VFS_MAX_PATH) {
        return -ENAMETOOLONG;
    }
    return 0;
}

static int flush_node(VfsInode *node) {
    int err = node_rpc(node, VFS2_MAGIC, VFS_OP_FSYNC, 0, 0, node->unsaved_first, NULL, 0, NULL, NULL, 0,
                       NULL);
    if (err == 0) {
        node->dirty = node->created = 0;
        node_saved(node);
    }
    return err;
}

/* A document that the person opened reaches the disk when the program closes it.
 * The program gets the error of this flush. A new empty file waits for the last close: a shell
 * closes its first descriptor of `> file` before the command writes. The old document would go. */
static int flush_document(VfsInode *node, int last) {
    if (!node || !(node->dirty || (last && node->created)) || strncmp(node->path, "/grants/", 8) != 0) {
        return 0;
    }
    return flush_node(node);
}

/* Only the close of a document has work here. Without this question a close costs the program no wait. */
#ifndef FOPEN_NOFLUSH
#define FOPEN_NOFLUSH (1u << 5)
#endif

static uint32_t open_flags(const VfsInode *node) {
    return strncmp(node->path, "/grants/", 8) == 0 ? 0 : FOPEN_NOFLUSH;
}

static void vfs_handle_fuse_msg(VfsState *st, const uint8_t *req_buf,
                                size_t req_len, uint8_t *resp_buf,
                                size_t resp_cap, size_t *resp_len_out) {
    *resp_len_out = 0;
    if (req_len < sizeof(struct fuse_in_header)) {
        return;
    }
    struct fuse_in_header in;
    memcpy(&in, req_buf, sizeof(in));
    const uint8_t *body = req_buf + sizeof(in);
    size_t body_len = req_len - sizeof(in);

    if (st->cached && in.opcode != FUSE_FORGET && in.opcode != FUSE_BATCH_FORGET && in.opcode != FUSE_RELEASE) {
        const VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (node && node->gone) {
            struct fuse_setattr_in sa = {0};
            memcpy(&sa, body, in.opcode == FUSE_SETATTR && body_len >= sizeof(sa) ? sizeof(sa) : 0);
            /* Nobody can see this time. Linux would give an error to the next syncfs of a program. */
            int only_time = (sa.valid & FATTR_MTIME) != 0 && (sa.valid & (FATTR_SIZE | FATTR_MODE | FATTR_UID | FATTR_GID)) == 0;
            struct fuse_attr_out out;
            memset(&out, 0, sizeof(out));
            fill_attr_ex(&out.attr, node);
            write_reply(resp_buf, resp_cap, in.unique, only_time ? 0 : -ENOENT, &out, only_time ? sizeof(out) : 0,
                        resp_len_out);
            return;
        }
        if (node && node->old) {
            /* Linux then searches the name again. */
            write_reply(resp_buf, resp_cap, in.unique, -ESTALE, NULL, 0, resp_len_out);
            return;
        }
    }

    switch (in.opcode) {
    case FUSE_INIT: {
        if (body_len < sizeof(struct fuse_init_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0,
                        resp_len_out);
            return;
        }
        struct fuse_init_in init_in;
        memcpy(&init_in, body, sizeof(init_in));
        struct fuse_init_out out;
        memset(&out, 0, sizeof(out));
        out.major = FUSE_KERNEL_VERSION;
        out.minor = init_in.minor < 31u ? init_in.minor : 31u;
        out.max_readahead = init_in.max_readahead < VFS_MAX_READ_REPLY
                                ? init_in.max_readahead
                                : VFS_MAX_READ_REPLY;
        /* Without big writes the guest cuts each write into requests of 4 KiB. */
        out.flags = (init_in.flags & (FUSE_MAX_PAGES | FUSE_BIG_WRITES));
        st->cached &= (init_in.flags & FUSE_WRITEBACK_CACHE) != 0;
        out.flags |= st->cached ? FUSE_WRITEBACK_CACHE : 0;
        /* Linux stops the writes of its cache at the second number of requests on their way. */
        out.max_background = st->cached ? 64 : 4;
        out.congestion_threshold = st->cached ? 48 : 2;
        out.max_write = st->rw_enabled ? VFS_MAX_WRITE_REQ : 4096u;
        /* The answers of this bridge have whole seconds. The time of a file must not change when Linux
         * forgets its own. */
        out.time_gran = st->cached ? 1000000000u : 1u;
        out.max_pages = 256u;
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out),
                    resp_len_out);
        return;
    }

    case FUSE_FORGET: {
        if (body_len >= sizeof(struct fuse_forget_in)) {
            struct fuse_forget_in f;
            memcpy(&f, body, sizeof(f));
            inode_forget(st, in.nodeid, f.nlookup);
        }
        return;
    }

    case FUSE_BATCH_FORGET: {
        if (body_len >= sizeof(struct fuse_batch_forget_in)) {
            struct fuse_batch_forget_in bf;
            memcpy(&bf, body, sizeof(bf));
            const uint8_t *p = body + sizeof(bf);
            size_t rem = body_len - sizeof(bf);
            for (uint32_t i = 0; i < bf.count && rem >= sizeof(struct fuse_forget_one);
                 ++i) {
                struct fuse_forget_one one;
                memcpy(&one, p, sizeof(one));
                inode_forget(st, one.nodeid, one.nlookup);
                p += sizeof(one);
                rem -= sizeof(one);
            }
        }
        return;
    }

    case FUSE_DESTROY: {
        st->destroyed = 1;
        write_reply(resp_buf, resp_cap, in.unique, 0, NULL, 0, resp_len_out);
        return;
    }

    case FUSE_LOOKUP: {
        VfsInode *parent = inode_find_by_id(st, in.nodeid);
        if (!parent || !parent->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0,
                        resp_len_out);
            return;
        }
        const void *nul = memchr(body, '\0', body_len);
        if (!nul) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0,
                        resp_len_out);
            return;
        }
        const char *name = (const char *)body;
        char child_path[VFS_MAX_PATH + 1];
        int err = build_child_path(parent->path, name, child_path,
                                   sizeof(child_path));
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0,
                        resp_len_out);
            return;
        }
        uint64_t size = 0;
        uint32_t flags = 0;
        uint32_t mode = 0;
        uint32_t mtime = 0;
        uint32_t magic = st->rw_enabled ? VFS2_MAGIC : VFS_MAGIC;
        err = vfs_rpc_ex(magic, VFS_OP_STAT, 0, 0, 0, child_path, NULL, 0,
                         &size, &flags, &mode, &mtime, NULL, 0, NULL);
        if (err == -ENOENT && top_folder_len(child_path) > 0) {
            /* An answer without a node: the guest keeps it as long as it keeps a found name. A granted
             * file can appear at any time, so the guest asks for it again. */
            struct fuse_entry_out none;
            memset(&none, 0, sizeof(none));
            none.entry_valid = 1;
            write_reply(resp_buf, resp_cap, in.unique, 0, &none, sizeof(none), resp_len_out);
            return;
        }
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0,
                        resp_len_out);
            return;
        }
        int is_dir = (flags & VFS_FLAG_IS_DIR) != 0;
        uint64_t parent_ino = parent->ino;
        inode_renew(st, child_path, (flags & (VFS_FLAG_IS_DIR | VFS_FLAG_IS_SYMLINK)) == 0, size, mtime);
        VfsInode *child =
            inode_intern(st, parent_ino, child_path, is_dir, size);
        if (!child) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOMEM, NULL, 0,
                        resp_len_out);
            return;
        }
        child->is_symlink = (flags & VFS_FLAG_IS_SYMLINK) != 0;
        child->removed = child->is_symlink && is_removed(st, child_path, size);
        child->writable = st->rw_enabled && ((flags & VFS_FLAG_WRITABLE) != 0);
        child->mode = st->rw_enabled ? mode : 0;
        child->mtime = mtime;
        if (child->opens == 0) {
            node_seen(child);
        }
        struct fuse_entry_out out;
        memset(&out, 0, sizeof(out));
        out.nodeid = child->ino;
        out.generation = 1;
        out.entry_valid = 1;
        out.attr_valid = 1;
        fill_attr_ex(&out.attr, child);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out),
                    resp_len_out);
        return;
    }

    case FUSE_GETATTR: {
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0,
                        resp_len_out);
            return;
        }
        uint64_t size = 0;
        uint32_t flags = 0;
        uint32_t mode = 0;
        uint32_t mtime = 0;
        uint32_t magic = st->rw_enabled ? VFS2_MAGIC : VFS_MAGIC;
        int err = vfs_rpc_ex(magic, VFS_OP_STAT, 0, 0, 0, node->path, NULL, 0,
                             &size, &flags, &mode, &mtime, NULL, 0, NULL);
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0,
                        resp_len_out);
            return;
        }
        node->is_dir = (flags & VFS_FLAG_IS_DIR) != 0;
        node->is_symlink = (flags & VFS_FLAG_IS_SYMLINK) != 0;
        node->removed = node->is_symlink && is_removed(st, node->path, size);
        node->writable = st->rw_enabled && ((flags & VFS_FLAG_WRITABLE) != 0);
        node->mode = st->rw_enabled ? mode : 0;
        node->mtime = mtime;
        node->size = size;
        struct fuse_attr_out out;
        memset(&out, 0, sizeof(out));
        out.attr_valid = 1;
        fill_attr_ex(&out.attr, node);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out),
                    resp_len_out);
        return;
    }

    case FUSE_OPENDIR: {
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0,
                        resp_len_out);
            return;
        }
        if (!node->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOTDIR, NULL, 0,
                        resp_len_out);
            return;
        }
        struct fuse_open_out out;
        memset(&out, 0, sizeof(out));
        out.fh = node->ino;
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out),
                    resp_len_out);
        return;
    }

    case FUSE_READDIR: {
        if (body_len < sizeof(struct fuse_read_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0,
                        resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node || !node->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOTDIR, NULL, 0,
                        resp_len_out);
            return;
        }
        struct fuse_read_in rd;
        memcpy(&rd, body, sizeof(rd));
        size_t max_out = rd.size;
        size_t body_cap = resp_cap > sizeof(struct fuse_out_header)
                              ? resp_cap - sizeof(struct fuse_out_header)
                              : 0;
        if (max_out > VFS_MAX_READ_REPLY) {
            max_out = VFS_MAX_READ_REPLY;
        }
        if (max_out > body_cap) {
            max_out = body_cap;
        }
        uint8_t *dst = resp_buf + sizeof(struct fuse_out_header);
        size_t used = 0;
        uint64_t off = rd.offset;

        if (off == 0) {
            if (!append_dirent(dst, max_out, &used, node->ino, 1, DT_DIR, ".",
                               1)) {
                write_reply(resp_buf, resp_cap, in.unique, 0, NULL, 0,
                            resp_len_out);
                return;
            }
            off = 1;
        }
        if (off == 1) {
            if (!append_dirent(dst, max_out, &used, node->parent, 2, DT_DIR,
                               "..", 2)) {
                struct fuse_out_header hdr = {(uint32_t)(sizeof(hdr) + used), 0,
                                              in.unique};
                memcpy(resp_buf, &hdr, sizeof(hdr));
                *resp_len_out = sizeof(hdr) + used;
                return;
            }
            off = 2;
        }

        uint64_t host_idx = off - 2;
        static unsigned char page_buf[VFS_READDIR_BUF_BYTES];
        int stop = 0;
        while (!stop) {
            uint32_t next_cursor = 0;
            size_t page_len = 0;
            int err = vfs_rpc(VFS_OP_READDIR, host_idx, 0, node->path, NULL,
                              &next_cursor, page_buf, sizeof(page_buf),
                              &page_len);
            if (err < 0) {
                if (used > 0) {
                    break;
                }
                write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0,
                            resp_len_out);
                return;
            }
            if (page_len == 0) {
                break;
            }
            size_t pos = 0;
            while (pos + 12u <= page_len) {
                int entry_dir = page_buf[pos] != 0;
                uint16_t name_len = get_le16(page_buf + pos + 2);
                if (pos + 12u + name_len > page_len) {
                    stop = 1;
                    break;
                }
                const char *ename = (const char *)(page_buf + pos + 12u);
                uint64_t dino =
                    synthetic_child_ino(node->path, ename, name_len);
                uint64_t next_off = 3u + host_idx;
                if (is_kept_dir(node->path, ename, name_len) ||
                    (st->layers && name_len == sizeof(VFS_OWN_FOLDER) - 1u &&
                     memcmp(ename, VFS_OWN_FOLDER, name_len) == 0)) {
                    host_idx += 1;
                    pos += 12u + name_len;
                    continue;
                }
                uint32_t type = entry_dir ? DT_DIR : DT_REG;
                uint64_t entry_size = get_le64(page_buf + pos + 4);
                char entry_path[VFS_MAX_PATH + 1];
                if (!entry_dir && st->layers && entry_size == sizeof(VFS_REMOVED) - 1u &&
                    snprintf(entry_path, sizeof(entry_path), "%s/%.*s", node->path, (int)name_len, ename) <=
                        (int)VFS_MAX_PATH &&
                    is_removed(st, entry_path, entry_size)) {
                    type = DT_CHR;
                }
                if (!append_dirent(dst, max_out, &used, dino, next_off, type, ename,
                                   name_len)) {
                    stop = 1;
                    break;
                }
                host_idx += 1;
                pos += 12u + name_len;
            }
            if (next_cursor == 0) {
                break;
            }
        }
        struct fuse_out_header hdr = {(uint32_t)(sizeof(hdr) + used), 0,
                                      in.unique};
        memcpy(resp_buf, &hdr, sizeof(hdr));
        *resp_len_out = sizeof(hdr) + used;
        return;
    }

    case FUSE_OPEN: {
        if (body_len < sizeof(struct fuse_open_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0,
                        resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0,
                        resp_len_out);
            return;
        }
        if (node->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -EISDIR, NULL, 0,
                        resp_len_out);
            return;
        }
        /* Linux keeps a name for a second. When somebody else changed the file meanwhile, an open would read the
         * new text with the old size and fill the rest with zeros. This error makes Linux look for the name again. */
        int64_t looked_us = node->looked_us;
        node->looked_us = 0;
        if (st->cached && node->opens == 0 && clock_us() - looked_us > VFS_FRESH_US) {
            uint64_t size = 0;
            uint32_t flags = 0, mode = 0, mtime = 0;
            int err = vfs_rpc_ex(VFS2_MAGIC, VFS_OP_STAT, 0, 0, 0, node->path, NULL, 0, &size, &flags, &mode, &mtime,
                                 NULL, 0, NULL);
            if (err == 0) {
                inode_renew(st, node->path, (flags & (VFS_FLAG_IS_DIR | VFS_FLAG_IS_SYMLINK)) == 0, size, mtime);
            }
            if (err == -ENOENT || node->old) {
                write_reply(resp_buf, resp_cap, in.unique, -ESTALE, NULL, 0, resp_len_out);
                return;
            }
        }
        struct fuse_open_in op;
        memcpy(&op, body, sizeof(op));
        int acc = (int)(op.flags & O_ACCMODE);
        int wants_write =
            (acc != O_RDONLY) || ((op.flags & (O_CREAT | O_TRUNC | O_APPEND)) != 0);
        if (wants_write && (!st->rw_enabled || !node->writable)) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0,
                        resp_len_out);
            return;
        }
        if (wants_write && (op.flags & O_TRUNC) != 0) {
            int terr = vfs_rpc_ex(VFS2_MAGIC, VFS_OP_TRUNCATE, 0, 0, 0, node->path,
                                  NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL);
            if (terr < 0) {
                write_reply(resp_buf, resp_cap, in.unique, terr, NULL, 0,
                            resp_len_out);
                return;
            }
            node->size = 0;
            node->dirty = 1;
        }
        node_open(node);
        if (wants_write && (op.flags & O_TRUNC) != 0) {
            /* The file has nothing of its old content. */
            node_saved(node);
            node_changed(node);
        }
        struct fuse_open_out out;
        memset(&out, 0, sizeof(out));
        out.fh = node->ino;
        out.open_flags = open_flags(node);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out),
                    resp_len_out);
        return;
    }

    case FUSE_READ: {
        if (body_len < sizeof(struct fuse_read_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0,
                        resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0,
                        resp_len_out);
            return;
        }
        if (node->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -EISDIR, NULL, 0,
                        resp_len_out);
            return;
        }
        struct fuse_read_in rd;
        memcpy(&rd, body, sizeof(rd));
        size_t want = rd.size;
        size_t body_cap = resp_cap > sizeof(struct fuse_out_header)
                              ? resp_cap - sizeof(struct fuse_out_header)
                              : 0;
        if (want > VFS_MAX_READ_REPLY) {
            want = VFS_MAX_READ_REPLY;
        }
        if (want > body_cap) {
            want = body_cap;
        }
        uint8_t *dst = resp_buf + sizeof(struct fuse_out_header);
        size_t got = 0;
        while (got < want) {
            uint32_t chunk = (uint32_t)(want - got);
            if (chunk > VFS_MAX_PAYLOAD) {
                chunk = VFS_MAX_PAYLOAD;
            }
            size_t n = 0;
            int err = node_rpc(node, VFS_MAGIC, VFS_OP_READ, rd.offset + got, chunk, 0, NULL, 0, NULL,
                               dst + got, want - got, &n);
            if (err < 0) {
                /* A short answer means the end of the file. The guest would cut its size there, and a
                 * program with a map of the file would end with a bus error. After an error the guest
                 * reads the missing page again. */
                write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0,
                            resp_len_out);
                return;
            }
            got += n;
            if (n < chunk) {
                break;
            }
        }
        /* Somebody else changed the file after the open. Linux keeps the old size. It would put zeros in the
         * place of a missing text, or cut a longer text there. */
        uint64_t end = rd.offset + got;
        if (st->cached && ((got < want && end < node->seen_size) || (got > 0 && end > node->seen_size))) {
            write_reply(resp_buf, resp_cap, in.unique, -ESTALE, NULL, 0, resp_len_out);
            return;
        }
        struct fuse_out_header hdr = {(uint32_t)(sizeof(hdr) + got), 0,
                                      in.unique};
        memcpy(resp_buf, &hdr, sizeof(hdr));
        *resp_len_out = sizeof(hdr) + got;
        return;
    }

    case FUSE_RELEASE:
    case FUSE_FLUSH: {
        if (st->cached && in.opcode == FUSE_FLUSH) {
            /* Linux sends the writes of a file before this question, so nothing is left. It asks only once. */
            write_reply(resp_buf, resp_cap, in.unique, -ENOSYS, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        int err = flush_document(node, in.opcode == FUSE_RELEASE && node && node->opens <= 1);
        if (in.opcode == FUSE_RELEASE) {
            inode_release(st, in.nodeid);
        }
        write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
        return;
    }

    case FUSE_RELEASEDIR: {
        write_reply(resp_buf, resp_cap, in.unique, 0, NULL, 0, resp_len_out);
        return;
    }

    case FUSE_ACCESS: {
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (body_len >= sizeof(struct fuse_access_in)) {
            struct fuse_access_in acc;
            memcpy(&acc, body, sizeof(acc));
            if ((acc.mask & W_OK) != 0 && (!st->rw_enabled || !node || !node->writable)) {
                write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0,
                            resp_len_out);
                return;
            }
        }
        write_reply(resp_buf, resp_cap, in.unique, 0, NULL, 0, resp_len_out);
        return;
    }

    case FUSE_STATFS: {
        struct fuse_statfs_out out;
        memset(&out, 0, sizeof(out));
        out.st.bsize = 4096u;
        out.st.frsize = 4096u;
        out.st.namelen = 255u;
        if (st->rw_enabled) {
            VfsInode *node = inode_find_by_id(st, in.nodeid);
            const char *p = node ? node->path : "/";
            unsigned char sbuf[48];
            size_t slen = 0;
            if (vfs_rpc_ex(VFS2_MAGIC, VFS_OP_STATFS, 0, 0, 0, p, NULL, 0,
                           NULL, NULL, NULL, NULL, sbuf, sizeof(sbuf), &slen) == 0 &&
                slen == 48u) {
                out.st.blocks = get_le64(sbuf + 0);
                out.st.bfree = get_le64(sbuf + 8);
                out.st.bavail = get_le64(sbuf + 16);
                out.st.files = get_le64(sbuf + 24);
                out.st.ffree = get_le64(sbuf + 32);
                uint64_t bs = get_le64(sbuf + 40);
                if (bs >= 512u && bs <= 1048576u) {
                    out.st.bsize = (uint32_t)bs;
                    out.st.frsize = (uint32_t)bs;
                }
            }
        }
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out),
                    resp_len_out);
        return;
    }

    case FUSE_WRITE: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        if (body_len < sizeof(struct fuse_write_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        struct fuse_write_in wr;
        memcpy(&wr, body, sizeof(wr));
        if (wr.size > body_len - sizeof(wr)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        const unsigned char *src = body + sizeof(wr);
        size_t path_len = strlen(node->path);
        uint64_t written = 0;
        int err = 0;
        do {
            uint64_t part = 0;
            err = node_rpc(node, VFS2_MAGIC, VFS_OP_WRITE, wr.offset + written, wr.flags, (uint32_t)path_len,
                           src + written, wr.size - written, &part, NULL, 0, NULL);
            written += err < 0 ? 0 : part;
            /* A disk can be full after a part. A program looks at the count and asks again. The cache of Linux
             * looks only at the error, so the program would lose the rest and never hear of it. */
            err = st->cached && err == 0 && part == 0 && wr.size > 0 ? -ENOSPC : err;
        } while (st->cached && err == 0 && written < wr.size);
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        node->dirty = 1;
        if (wr.offset + written > node->size) {
            node->size = wr.offset + written;
        }
        node->seen_size = node->size > node->seen_size ? node->size : node->seen_size;
        node->wrote = 1;
        node->wrote_at = g_rpc_mtime;
        struct fuse_write_out out;
        memset(&out, 0, sizeof(out));
        out.size = (uint32_t)written;
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out), resp_len_out);
        return;
    }

    case FUSE_CREATE: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        if (body_len <= sizeof(struct fuse_create_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *parent = inode_find_by_id(st, in.nodeid);
        if (!parent || !parent->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        struct fuse_create_in cr;
        memcpy(&cr, body, sizeof(cr));
        const char *name = (const char *)(body + sizeof(cr));
        if (!memchr(name, '\0', body_len - sizeof(cr))) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        char child_path[VFS_MAX_PATH + 1];
        int err = build_child_path(parent->path, name, child_path, sizeof(child_path));
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        uint64_t size = 0;
        uint32_t flags = 0, mode = 0, mtime = 0;
        err = vfs_rpc_ex(VFS2_MAGIC, VFS_OP_CREATE, 0, cr.mode, cr.flags, child_path,
                         NULL, 0, &size, &flags, &mode, &mtime, NULL, 0, NULL);
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        uint64_t parent_ino = parent->ino;
        inode_renew(st, child_path, 1, size, mtime);
        VfsInode *child = inode_intern(st, parent_ino, child_path, 0, size);
        if (!child) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOMEM, NULL, 0, resp_len_out);
            return;
        }
        child->writable = 1;
        child->created = 1;
        child->mode = mode;
        child->mtime = mtime;
        if (child->opens == 0) {
            node_seen(child);
        }
        node_open(child);
        node_changed(child);
        struct {
            struct fuse_entry_out ent;
            struct fuse_open_out op;
        } out;
        memset(&out, 0, sizeof(out));
        out.ent.nodeid = child->ino;
        out.ent.generation = 1;
        out.ent.entry_valid = 1;
        out.ent.attr_valid = 1;
        fill_attr_ex(&out.ent.attr, child);
        out.op.fh = child->ino;
        out.op.open_flags = open_flags(child);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out), resp_len_out);
        return;
    }

    case FUSE_MKDIR: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        if (body_len <= sizeof(struct fuse_mkdir_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *parent = inode_find_by_id(st, in.nodeid);
        if (!parent || !parent->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        struct fuse_mkdir_in mk;
        memcpy(&mk, body, sizeof(mk));
        const char *name = (const char *)(body + sizeof(mk));
        if (!memchr(name, '\0', body_len - sizeof(mk))) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        char child_path[VFS_MAX_PATH + 1];
        int err = build_child_path(parent->path, name, child_path, sizeof(child_path));
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        uint32_t flags = 0, mode = 0;
        err = vfs_rpc_ex(VFS2_MAGIC, VFS_OP_MKDIR, 0, mk.mode, 0, child_path,
                         NULL, 0, NULL, &flags, &mode, NULL, NULL, 0, NULL);
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *child = inode_intern(st, parent->ino, child_path, 1, 0);
        if (!child) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOMEM, NULL, 0, resp_len_out);
            return;
        }
        child->writable = 1;
        child->mode = mode;
        struct fuse_entry_out out;
        memset(&out, 0, sizeof(out));
        out.nodeid = child->ino;
        out.generation = 1;
        out.entry_valid = 1;
        out.attr_valid = 1;
        fill_attr_ex(&out.attr, child);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out), resp_len_out);
        return;
    }

    case FUSE_UNLINK:
    case FUSE_RMDIR: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *parent = inode_find_by_id(st, in.nodeid);
        if (!parent || !parent->is_dir || !memchr(body, '\0', body_len)) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        char child_path[VFS_MAX_PATH + 1];
        int err = build_child_path(parent->path, (const char *)body, child_path, sizeof(child_path));
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        if (in.opcode == FUSE_UNLINK) {
            err = unlink_file(st, child_path);
        } else {
            err = remove_folder(st, child_path);
            if (err == 0) {
                inode_remove_path(st, child_path);
            }
        }
        write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
        return;
    }

    case FUSE_RENAME:
    case FUSE_RENAME2: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        size_t hdr_sz = (in.opcode == FUSE_RENAME2) ? sizeof(struct fuse_rename2_in)
                                                    : sizeof(struct fuse_rename_in);
        if (body_len <= hdr_sz) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        uint64_t newdir_ino = 0;
        uint32_t rflags = 0;
        if (in.opcode == FUSE_RENAME2) {
            struct fuse_rename2_in r2;
            memcpy(&r2, body, sizeof(r2));
            newdir_ino = r2.newdir;
            rflags = r2.flags;
        } else {
            struct fuse_rename_in r1;
            memcpy(&r1, body, sizeof(r1));
            newdir_ino = r1.newdir;
        }
        VfsInode *old_dir = inode_find_by_id(st, in.nodeid);
        VfsInode *new_dir = inode_find_by_id(st, newdir_ino);
        if (!old_dir || !new_dir || !old_dir->is_dir || !new_dir->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        const char *old_name = (const char *)(body + hdr_sz);
        const char *nul1 = memchr(old_name, '\0', body_len - hdr_sz);
        if (!nul1) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        const char *new_name = nul1 + 1;
        size_t rem_after = body_len - (size_t)(new_name - (const char *)body);
        if (rem_after == 0 || !memchr(new_name, '\0', rem_after)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        char old_path[VFS_MAX_PATH + 1];
        char new_path[VFS_MAX_PATH + 1];
        int e1 = build_child_path(old_dir->path, old_name, old_path, sizeof(old_path));
        int e2 = build_child_path(new_dir->path, new_name, new_path, sizeof(new_path));
        if (e1 < 0 || e2 < 0) {
            write_reply(resp_buf, resp_cap, in.unique, e1 < 0 ? e1 : e2, NULL, 0, resp_len_out);
            return;
        }
        uint32_t leaves_mark = st->layers ? rflags & RENAME_WHITEOUT : 0;
        int err = rename_path(st, old_path, new_path, old_dir->ino, new_dir->ino, rflags & ~leaves_mark);
        /* After a power loss between the two steps the image shows its file at the old name again. */
        if (err == 0 && leaves_mark && (err = host_mark_removed(old_path)) < 0) {
            (void)rename_path(st, new_path, old_path, new_dir->ino, old_dir->ino, 0);
        }
        write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
        return;
    }

    case FUSE_SETATTR: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        if (body_len < sizeof(struct fuse_setattr_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        struct fuse_setattr_in sa;
        memcpy(&sa, body, sizeof(sa));
        if ((sa.valid & FATTR_SIZE) != 0) {
            int err = node_rpc(node, VFS2_MAGIC, VFS_OP_TRUNCATE, sa.size, 0, 0, NULL, 0, NULL, NULL, 0,
                               NULL);
            if (err < 0) {
                write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
                return;
            }
            node->size = node->seen_size = sa.size;
            node->dirty = node->wrote = 1;
            node->wrote_at = 0;
        }
        if ((sa.valid & FATTR_MODE) != 0) {
            int err = vfs_rpc_ex(VFS2_MAGIC, VFS_OP_CHMOD, 0, sa.mode & 07777u, 0, node->path,
                                 NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL);
            if (err < 0) {
                write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
                return;
            }
        }
        if ((sa.valid & FATTR_MTIME) != 0) {
            int err = node_send_time(st, node, sa.mtime, sa.mtimensec);
            if (err < 0) {
                write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
                return;
            }
        }
        uint64_t size = node->size;
        uint32_t flags = 0, mode = node->mode, mtime = node->mtime;
        /* With its own cache Linux sends the time after each group of writes. It knows the rest. */
        int only_time = st->cached && (sa.valid & (FATTR_SIZE | FATTR_MODE | FATTR_UID | FATTR_GID)) == 0;
        if (only_time) {
            node->mtime = (uint32_t)node->seen_mtime;
        } else if (vfs_rpc_ex(VFS2_MAGIC, VFS_OP_STAT, 0, 0, 0, node->path, NULL, 0,
                       &size, &flags, &mode, &mtime, NULL, 0, NULL) == 0) {
            node->size = size;
            node->mode = mode;
            node->mtime = mtime;
            node->writable = (flags & VFS_FLAG_WRITABLE) != 0;
        }
        struct fuse_attr_out out;
        memset(&out, 0, sizeof(out));
        out.attr_valid = 1;
        fill_attr_ex(&out.attr, node);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out), resp_len_out);
        return;
    }

    case FUSE_SYMLINK: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *parent = inode_find_by_id(st, in.nodeid);
        if (!parent || !parent->is_dir) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        const char *name = (const char *)body;
        const char *nul1 = memchr(name, '\0', body_len);
        if (!nul1) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        const char *target = nul1 + 1;
        size_t rem_after = body_len - (size_t)(target - (const char *)body);
        if (rem_after == 0 || !memchr(target, '\0', rem_after)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        char link_path[VFS_MAX_PATH + 1];
        int err = build_child_path(parent->path, name, link_path, sizeof(link_path));
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        err = vfs_rpc_ex(VFS2_MAGIC, VFS_OP_SYMLINK, 0, 0, (uint32_t)strlen(link_path),
                         link_path, (const unsigned char *)target, strlen(target),
                         NULL, NULL, NULL, NULL, NULL, 0, NULL);
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *child = inode_intern(st, parent->ino, link_path, 0, strlen(target));
        if (!child) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOMEM, NULL, 0, resp_len_out);
            return;
        }
        child->is_symlink = 1;
        child->writable = 1;
        child->mode = (uint32_t)(S_IFLNK | 0777);
        struct fuse_entry_out out;
        memset(&out, 0, sizeof(out));
        out.nodeid = child->ino;
        out.generation = 1;
        out.entry_valid = 1;
        out.attr_valid = 1;
        fill_attr_ex(&out.attr, child);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out), resp_len_out);
        return;
    }

    case FUSE_READLINK: {
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        unsigned char tbuf[VFS_MAX_PATH + 1];
        size_t tlen = 0;
        int err = vfs_rpc_ex(VFS2_MAGIC, VFS_OP_READLINK, 0, 0, 0, node->path, NULL, 0,
                             NULL, NULL, NULL, NULL, tbuf, VFS_MAX_PATH, &tlen);
        if (err < 0) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        write_reply(resp_buf, resp_cap, in.unique, 0, tbuf, tlen, resp_len_out);
        return;
    }

    case FUSE_FSYNC:
    case FUSE_FSYNCDIR: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        write_reply(resp_buf, resp_cap, in.unique, flush_node(node), NULL, 0, resp_len_out);
        return;
    }

    case FUSE_FALLOCATE: {
        if (!st->rw_enabled) {
            write_reply(resp_buf, resp_cap, in.unique, -EROFS, NULL, 0, resp_len_out);
            return;
        }
        if (body_len < sizeof(struct fuse_fallocate_in)) {
            write_reply(resp_buf, resp_cap, in.unique, -EINVAL, NULL, 0, resp_len_out);
            return;
        }
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        if (!node) {
            write_reply(resp_buf, resp_cap, in.unique, -ENOENT, NULL, 0, resp_len_out);
            return;
        }
        struct fuse_fallocate_in fa;
        memcpy(&fa, body, sizeof(fa));
        unsigned char len_le[8];
        put_le64(len_le, fa.length);
        int err = node_rpc(node, VFS2_MAGIC, VFS_OP_FALLOCATE, fa.offset, fa.mode,
                           (uint32_t)strlen(node->path), len_le, 8u, NULL, NULL, 0, NULL);
        node->dirty |= err == 0;
        if (err == 0) {
            uint64_t end = fa.offset + fa.length;
            node->seen_size = (fa.mode & VFS_KEEP_SIZE) == 0 && end > node->seen_size ? end : node->seen_size;
            node->wrote = 1;
            node->wrote_at = 0;
        }
        write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
        return;
    }

    case FUSE_SETXATTR:
    case FUSE_REMOVEXATTR:
    case FUSE_GETXATTR: {
        size_t head = in.opcode == FUSE_SETXATTR ? VFS_SETXATTR_HEAD
                      : in.opcode == FUSE_GETXATTR ? sizeof(struct fuse_getxattr_in) : 0;
        VfsInode *node = inode_find_by_id(st, in.nodeid);
        const char *name = (const char *)(body + head);
        const char *nul = body_len > head ? memchr(name, '\0', body_len - head) : NULL;
        /* After ENOSYS the kernel never asks again, and it reports the attribute as unsupported. */
        int err = !st->layers ? -ENOSYS : !node || !nul ? -EINVAL : -EOPNOTSUPP;
        const char *layer = err == -EOPNOTSUPP ? layer_attribute(st, name) : NULL;
        char mark[VFS_MAX_PATH + 1];
        if (!layer) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        if (in.opcode == FUSE_SETXATTR) {
            const uint8_t *value = (const uint8_t *)nul + 1;
            err = set_layer_attribute(node, layer, value, body_len - (size_t)(value - body));
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
            return;
        }
        err = node->is_dir && strcmp(layer, "opaque") == 0 ? own_folder_mark(node->path, mark) : -ENODATA;
        if (err == 0) {
            err = host_path_op(in.opcode == FUSE_GETXATTR ? VFS_OP_STAT : VFS_OP_UNLINK, 0, mark);
            err = err == -ENOENT ? -ENODATA : err;
        }
        struct fuse_getxattr_in want = {0};
        struct fuse_getxattr_out size = {.size = 1u};
        if (in.opcode == FUSE_GETXATTR) {
            memcpy(&want, body, sizeof(want));
        }
        if (err < 0 || in.opcode == FUSE_REMOVEXATTR) {
            write_reply(resp_buf, resp_cap, in.unique, err, NULL, 0, resp_len_out);
        } else if (want.size == 0) {
            write_reply(resp_buf, resp_cap, in.unique, 0, &size, sizeof(size), resp_len_out);
        } else {
            write_reply(resp_buf, resp_cap, in.unique, 0, "y", 1, resp_len_out);
        }
        return;
    }

    case FUSE_MKNOD: {
        VfsInode *parent = inode_find_by_id(st, in.nodeid);
        struct fuse_mknod_in mk = {0};
        char path[VFS_MAX_PATH + 1];
        if (body_len > sizeof(mk)) {
            memcpy(&mk, body, sizeof(mk));
        }
        /* The host has no request for a special file. EPERM tells a program that the file system has none.
         * Overlayfs makes normal files with this request too. */
        int is_file = S_ISREG(mk.mode);
        int err = is_file || (st->layers && S_ISCHR(mk.mode) && mk.rdev == 0) ? 0 : -EPERM;
        if (err == 0 && !st->rw_enabled) {
            err = -EROFS;
        }
        if (err == 0 && (!parent || !parent->is_dir || !memchr(body + sizeof(mk), '\0', body_len - sizeof(mk)))) {
            err = -ENOENT;
        }
        if (err == 0) {
            err = build_child_path(parent->path, (const char *)(body + sizeof(mk)), path, sizeof(path));
        }
        uint32_t mode = 0, mtime = 0;
        if (err == 0) {
            err = is_file ? vfs_rpc_ex(VFS2_MAGIC, VFS_OP_CREATE, 0, mk.mode, O_EXCL, path, NULL, 0, NULL, NULL,
                                       &mode, &mtime, NULL, 0, NULL)
                          : host_mark_removed(path);
        }
        VfsInode *child = err == 0 ? inode_intern(st, parent->ino, path, 0, 0) : NULL;
        if (!child) {
            write_reply(resp_buf, resp_cap, in.unique, err < 0 ? err : -ENOMEM, NULL, 0, resp_len_out);
            return;
        }
        child->removed = !is_file;
        child->is_symlink = !is_file;
        child->mode = mode;
        child->mtime = mtime;
        child->writable = 1;
        if (is_file) {
            child->created = 1;
            node_changed(child);
            node_seen(child);
        }
        struct fuse_entry_out out;
        memset(&out, 0, sizeof(out));
        out.nodeid = child->ino;
        out.generation = 1;
        out.entry_valid = 1;
        out.attr_valid = 1;
        fill_attr_ex(&out.attr, child);
        write_reply(resp_buf, resp_cap, in.unique, 0, &out, sizeof(out), resp_len_out);
        return;
    }

    /* The host has no request for this. EPERM tells a program that the file
     * system has no hard links. */
    case FUSE_LINK: {
        write_reply(resp_buf, resp_cap, in.unique, -EPERM, NULL, 0,
                    resp_len_out);
        return;
    }

    /* After ENOSYS the kernel copies a file range with reads and writes. It
     * reports a list of extended attributes as unsupported. */
    default: {
        write_reply(resp_buf, resp_cap, in.unique, -ENOSYS, NULL, 0,
                    resp_len_out);
        return;
    }
    }
}

#if defined(__linux__) && !defined(CRANOS_VFS_RO_TEST_LIB)
static volatile sig_atomic_t g_stop = 0;

static void on_signal(int sig) {
    (void)sig;
    g_stop = 1;
}

static int write_all(int fd, const uint8_t *buf, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t n = write(fd, buf + off, len - off);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        off += (size_t)n;
    }
    return 0;
}

/* Image.vfs_ro() writes etc/cran-vfs-daemon-v1 only when this marker is present in the binary. */
__attribute__((used)) static const char VFS_DAEMON_MARKER[] = "cran-vfs-daemon-v1";
/* The desktop lets a program change an opened document only when the image names this. */
__attribute__((used)) static const char DOCUMENT_WRITE_MARKER[] = "cran-document-write-v1";

static int changes_files(uint32_t opcode) {
    switch (opcode) {
    case FUSE_WRITE:
    case FUSE_FSYNC:
    case FUSE_FSYNCDIR:
    case FUSE_SETATTR:
    case FUSE_FALLOCATE:
    case FUSE_CREATE:
    case FUSE_MKDIR:
    case FUSE_MKNOD:
    case FUSE_SETXATTR:
    case FUSE_REMOVEXATTR:
    case FUSE_SYMLINK:
    case FUSE_UNLINK:
    case FUSE_RMDIR:
    case FUSE_RENAME:
    case FUSE_RENAME2:
        return 1;
    default:
        return 0;
    }
}

/* Counts the start and the end of a change for the program that ends the session. */
static void count_change(int fd, uint64_t *count) {
    char text[24];
    int len = snprintf(text, sizeof(text), "%llu\n", (unsigned long long)++*count);
    ssize_t written = pwrite(fd, text, (size_t)len, 0);
    (void)written;
}

static int write_ready_file(const char *ready_path) {
    if (!ready_path) {
        return 0;
    }
    int rfd = open(ready_path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (rfd < 0) {
        perror("vfs_ro: open ready");
        return -1;
    }
    ssize_t wr = write(rfd, "1\n", 2);
    int saved = wr < 0 ? errno : EIO;
    close(rfd);
    if (wr != 2) {
        (void)unlink(ready_path);
        errno = saved;
        perror("vfs_ro: write ready");
        return -1;
    }
    return 0;
}

/* The part of the memory that can hold writes of a home with the cache, in percent of the limit of Linux. */
#ifndef VFS_CACHE_PERCENT
#define VFS_CACHE_PERCENT "10"
#endif
/* The tree with documents and folders, then the home with the write cache. */
#define VFS_CHANNELS 2

/* A mount of this bridge. */
struct channel {
    int fd;
    VfsState st;
};

static int open_fuse(void) {
    int fd = open("/dev/fuse", O_RDWR | O_CLOEXEC);
    if (fd < 0 && errno == ENOENT && mknod("/dev/fuse", S_IFCHR | 0600, makedev(10, 229)) == 0) {
        fd = open("/dev/fuse", O_RDWR | O_CLOEXEC);
    }
    if (fd < 0) {
        perror("vfs_ro: open /dev/fuse");
    }
    return fd;
}

static int mount_fuse(int fd, const char *mountpoint, int rw_mode) {
    char opts[160];
    snprintf(opts, sizeof(opts), "fd=%d,rootmode=40000,user_id=1000,group_id=1000,allow_other", fd);
    /* The desktop refuses each change that it did not allow. A mount flag for the whole tree would
     * also refuse the document of the person. */
    unsigned long mflags = MS_NOSUID | MS_NODEV | (rw_mode ? 0UL : MS_NOEXEC);
    const char *fstype = rw_mode ? "fuse.cranos-vfs" : "fuse.cranos-vfs-ro";
    if (mount("cranos-vfs", mountpoint, fstype, mflags, opts) != 0) {
        perror("vfs_ro: mount fuse");
        return -1;
    }
    return 0;
}

static void write_setting(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CLOEXEC);
    if (fd >= 0) {
        ssize_t written = write(fd, text, strlen(text));
        (void)written;
        close(fd);
    }
}

/* Mounts the home once more, with the write cache of Linux. Linux sends a write after 1.5 s at the latest, as
 * for a home in an image. It sends it before the end of a close or an fsync. Returns the open device or -1. */
static int mount_cached_home(const char *place) {
    uint32_t flags = 0;
    /* Overlayfs keeps the number of a file that it knows. A new number would end in an error for the program. */
    if (getenv(VFS_LAYERS_ENV) != NULL ||
        vfs_rpc_ex(VFS2_MAGIC, VFS_OP_STAT, 0, 0, 0, "/home", NULL, 0, NULL, &flags, NULL, NULL, NULL, 0,
                   NULL) != 0 ||
        (flags & VFS_FLAG_ONE_WRITER) == 0 || (mkdir(place, 0700) != 0 && errno != EEXIST)) {
        return -1;
    }
    int fd = open_fuse();
    if (fd >= 0 && mount_fuse(fd, place, 1) != 0) {
        close(fd);
        fd = -1;
    }
    return fd;
}

/* The bridge serves both mounts now. The home with the cache takes the place of the other one. */
static void show_cached_home(const char *place, const char *mountpoint) {
    char home[VFS_MAX_PATH + 1], setting[96];
    struct stat st;
    snprintf(home, sizeof(home), "%s/home", mountpoint);
    if (stat(place, &st) == 0 && mount(place, home, NULL, MS_BIND, NULL) == 0) {
        write_setting("/proc/sys/vm/dirty_writeback_centisecs", "50");
        write_setting("/proc/sys/vm/dirty_expire_centisecs", "100");
        /* Linux gives a FUSE mount 1 % of the memory for writes. A program with a large file then waits often. */
        snprintf(setting, sizeof(setting), "/sys/class/bdi/%u:%u/max_ratio", major(st.st_dev), minor(st.st_dev));
        write_setting(setting, VFS_CACHE_PERCENT);
    }
    (void)umount2(place, MNT_DETACH);
    (void)rmdir(place);
}

/* Answers the requests of all mounts until the last one ends. */
static int serve(struct channel *channels, size_t count, int changes_fd) {
    const size_t io_cap = VFS_MAX_READ_REPLY + 65536u;
    uint8_t *req_buf = malloc(io_cap);
    uint8_t *resp_buf = malloc(io_cap);
    uint64_t changes = 0;
    if (!req_buf || !resp_buf) {
        free(req_buf);
        free(resp_buf);
        return -1;
    }
    /* A program that ends can take its request back between the poll and the read. A read that waits would then
     * stop the other mount. */
    for (size_t i = 0; count > 1 && i < count; ++i) {
        (void)fcntl(channels[i].fd, F_SETFL, O_NONBLOCK);
    }
    size_t left = count, turn = 0;
    while (!g_stop && left > 0) {
        struct pollfd requests[VFS_CHANNELS];
        for (size_t i = 0; i < count; ++i) {
            requests[i] = (struct pollfd){.fd = channels[i].fd, .events = POLLIN};
        }
        if (count > 1 && poll(requests, count, -1) < 0) {
            continue;
        }
        /* With one mount the read itself waits. Two busy mounts take turns. */
        do {
            turn = (turn + 1) % count;
        } while (channels[turn].fd < 0 || (count > 1 && requests[turn].revents == 0));
        struct channel *at = &channels[turn];
        ssize_t n = read(at->fd, req_buf, io_cap);
        if (n < 0 && errno != ENODEV && errno != ECONNABORTED) {
            continue;
        }
        size_t resp_len = 0;
        if (n >= 0) {
            struct fuse_in_header head = {0};
            if ((size_t)n >= sizeof(head)) {
                memcpy(&head, req_buf, sizeof(head));
            }
            int counts = changes_fd >= 0 && changes_files(head.opcode);
            if (counts) count_change(changes_fd, &changes);
            vfs_handle_fuse_msg(&at->st, req_buf, (size_t)n, resp_buf, io_cap, &resp_len);
            if (counts) count_change(changes_fd, &changes);
        }
        if (n < 0 || at->st.destroyed ||
            (resp_len > 0 && write_all(at->fd, resp_buf, resp_len) != 0 && errno == ENODEV)) {
            close(at->fd);
            at->fd = -1;
            left -= 1;
        }
    }
    free(req_buf);
    free(resp_buf);
    return 0;
}

int main(int argc, char **argv) {
    int rw_mode = 0;
    int daemon_mode = 0;
    const char *mountpoint = NULL;
    const char *ready_path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--rw") == 0) {
            rw_mode = 1;
        } else if (strcmp(argv[i], "--daemon") == 0) {
            daemon_mode = 1;
        } else if (!mountpoint) {
            mountpoint = argv[i];
        } else if (!ready_path) {
            ready_path = argv[i];
        } else {
            fprintf(stderr, "usage: %s [--rw] [--daemon] <mountpoint> [ready-file]\n", argv[0]);
            return 2;
        }
    }
    if (!mountpoint) {
        fprintf(stderr, "usage: %s [--rw] [--daemon] <mountpoint> [ready-file]\n", argv[0]);
        return 2;
    }

    static struct channel channels[VFS_CHANNELS];
    size_t count = 1;
    channels[0].fd = open_fuse();
    if (channels[0].fd < 0 || mount_fuse(channels[0].fd, mountpoint, rw_mode) != 0) {
        return 1;
    }
    char cached_home[VFS_MAX_PATH + 1];
    snprintf(cached_home, sizeof(cached_home), "%s-home", mountpoint);
    /* Only the first process of a daemon can still change the mounts while the second one answers. */
    if (rw_mode && daemon_mode && getuid() == 0) {
        channels[1].fd = mount_cached_home(cached_home);
        count += channels[1].fd >= 0;
    }

    int changes_fd = -1;
    if (rw_mode) {
        changes_fd = open(CRANOS_VFS_CHANGES_PATH, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    }

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_signal;
    sigaction(SIGTERM, &sa, NULL);
    sigaction(SIGINT, &sa, NULL);
    signal(SIGXFSZ, SIG_IGN);

    int ready_pipe[2] = {-1, -1};
    if (daemon_mode) {
        if (pipe2(ready_pipe, O_CLOEXEC) != 0) {
            perror("vfs_ro: pipe2");
            return 1;
        }
        pid_t dpid = fork();
        if (dpid < 0) {
            perror("vfs_ro: fork");
            return 1;
        }
        if (dpid > 0) {
            close(ready_pipe[1]);
            for (size_t i = 0; i < count; ++i) {
                close(channels[i].fd);
            }
            unsigned char ok = 0;
            ssize_t rn = -1;
            do {
                rn = read(ready_pipe[0], &ok, 1);
            } while (rn < 0 && errno == EINTR);
            close(ready_pipe[0]);
            if (rn == 1 && ok == 1) {
                if (count > 1) {
                    show_cached_home(cached_home, mountpoint);
                }
                _exit(0);
            }
            if (ready_path) {
                (void)unlink(ready_path);
            }
            (void)kill(dpid, SIGTERM);
            (void)waitpid(dpid, NULL, 0);
            _exit(1);
        }
        close(ready_pipe[0]);
        (void)setsid();
        /* The memory for the requests belongs to both processes until this one writes to it. */
        g_rpc_faulted_len = 0;
    }

    /* Only the mounts need root. */
    if (getuid() == 0) {
        if (setgroups(0, NULL) != 0 || setgid(1000) != 0 || setuid(1000) != 0) {
            perror("vfs_ro: drop privileges");
            return 1;
        }
    }

    for (size_t i = 0; i < count; ++i) {
        VfsState *st = &channels[i].st;
        if (vfs_state_init(st, i > 0) != 0) {
            return 1;
        }
        /* The desktop tells for each file if this guest can write it. */
        st->rw_enabled = 1;
        st->layers = rw_mode && getenv(VFS_LAYERS_ENV) != NULL;
    }
    if (rw_mode) {
        clean_all_kept(&channels[0].st);
    }

    if (write_ready_file(ready_path) != 0) {
        return 1;
    }
    if (ready_pipe[1] >= 0) {
        unsigned char ok = 1;
        ssize_t wn = write(ready_pipe[1], &ok, 1);
        close(ready_pipe[1]);
        if (wn != 1) {
            if (ready_path) (void)unlink(ready_path);
            return 1;
        }
    }

    int result = serve(channels, count, changes_fd);
    for (size_t i = 0; i < count; ++i) {
        VfsState *st = &channels[i].st;
        if (channels[i].fd >= 0) {
            close(channels[i].fd);
        }
        /* No program can use a file of this mount now. */
        for (size_t slot = 1; slot < st->cap; ++slot) {
            if (st->nodes[slot].used && st->nodes[slot].kept) {
                inode_drop_kept(st, &st->nodes[slot]);
            }
        }
        vfs_state_free(st);
    }
    if (result != 0 && ready_path) {
        (void)unlink(ready_path);
    }
    return result != 0;
}
#endif
