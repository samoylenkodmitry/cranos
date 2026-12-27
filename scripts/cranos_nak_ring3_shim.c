/*
 * Freestanding CranOS Ring-3 (`x86_64-unknown-cranos`, INT 0x81) C runtime shim
 * for the pinned Mesa 26.0.1 NAK shader compiler (`cranos-nak-compile.elf`).
 *
 * Bridges Mesa NIR/VTN/NAK + musl pure-C libc/libm onto CranOS's isolated
 * `HeadlessProcess` INT 0x81 syscall boundary with zero host filesystem,
 * zero network, zero device, and zero child-process authority.
 *
 * SPDX-License-Identifier: MIT
 */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>

/* Internal musl headers for single-threaded TLS/locale initialization. */
#include "libc.h"
#include "pthread_impl.h"

/* CranOS HeadlessProcess INT 0x81 syscall numbers (`crates/cranos-runtime/src/worker.rs`). */
#define CRANOS_SYS_EXIT        1ULL
#define CRANOS_SYS_WRITE       2ULL
#define CRANOS_SYS_READ        3ULL
#define CRANOS_SYS_OPEN        4ULL
#define CRANOS_SYS_CLOSE       5ULL
#define CRANOS_SYS_SEEK        6ULL
#define CRANOS_SYS_STAT        7ULL
#define CRANOS_SYS_ARGC        10ULL
#define CRANOS_SYS_ARGV        11ULL
#define CRANOS_SYS_GETENV      12ULL
#define CRANOS_SYS_CLOCK_NANOS 13ULL
#define CRANOS_SYS_MMAP        14ULL
#define CRANOS_SYS_MUNMAP      15ULL
#define CRANOS_SYS_SET_TLS     16ULL
#define CRANOS_SYS_FSTAT       19ULL
#define CRANOS_SYS_METADATA    20ULL
#define CRANOS_SYS_RANDOM      27ULL

#define CRANOS_OPEN_FLAG_MASK  0x6C3ULL /* O_ACCMODE | O_CREAT | O_EXCL | O_TRUNC | O_APPEND */
#define CRANOS_PAGE_SIZE       4096UL
#define CRANOS_STAT_FLAG_DIR   1U

/* Linux x86_64 syscall numbers translated into INT 0x81. */
#define LNX_SYS_read              0L
#define LNX_SYS_write             1L
#define LNX_SYS_open              2L
#define LNX_SYS_close             3L
#define LNX_SYS_stat              4L
#define LNX_SYS_fstat             5L
#define LNX_SYS_lstat             6L
#define LNX_SYS_lseek             8L
#define LNX_SYS_mmap              9L
#define LNX_SYS_mprotect          10L
#define LNX_SYS_munmap            11L
#define LNX_SYS_brk               12L
#define LNX_SYS_rt_sigaction      13L
#define LNX_SYS_rt_sigprocmask    14L
#define LNX_SYS_ioctl             16L
#define LNX_SYS_readv             19L
#define LNX_SYS_writev            20L
#define LNX_SYS_sched_yield       24L
#define LNX_SYS_madvise           28L
#define LNX_SYS_getpid            39L
#define LNX_SYS_exit              60L
#define LNX_SYS_fcntl             72L
#define LNX_SYS_getuid            102L
#define LNX_SYS_getgid            104L
#define LNX_SYS_geteuid           107L
#define LNX_SYS_getegid           108L
#define LNX_SYS_getppid           110L
#define LNX_SYS_sigaltstack       131L
#define LNX_SYS_arch_prctl        158L
#define LNX_SYS_gettid            186L
#define LNX_SYS_futex             202L
#define LNX_SYS_set_tid_address   218L
#define LNX_SYS_clock_gettime     228L
#define LNX_SYS_exit_group        231L
#define LNX_SYS_openat            257L
#define LNX_SYS_newfstatat        262L
#define LNX_SYS_getrandom         318L
#define LNX_SYS_statx             332L

#define LNX_AT_FDCWD              (-100L)
#define LNX_AT_EMPTY_PATH         0x1000L
#define LNX_ARCH_SET_FS           0x1002L
#define LNX_MAP_ANONYMOUS         0x20L

struct cranos_stat_info {
    uint64_t size;
    uint32_t flags;
    uint32_t pad;
};

static inline long cranos_sys4(uint64_t nr, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    long ret;
    register uint64_t r10 __asm__("r10") = a3;
    __asm__ volatile(
        "int $0x81"
        : "=a"(ret)
        : "a"(nr), "D"(a0), "S"(a1), "d"(a2), "r"(r10)
        : "rcx", "r8", "r9", "r11", "memory"
    );
    return ret;
}

static size_t c_strlen_bounded(const char *s, size_t max_len) {
    if (!s) return 0;
    size_t n = 0;
    while (n < max_len && s[n] != '\0') n++;
    return n;
}

static void fill_linux_stat(struct stat *st, uint64_t size, uint32_t flags, bool is_chr) {
    memset(st, 0, sizeof(*st));
    st->st_dev = 1;
    st->st_ino = 1;
    st->st_nlink = 1;
    st->st_blksize = CRANOS_PAGE_SIZE;
    if (is_chr) {
        st->st_mode = 0020666u; /* S_IFCHR | 0666 */
    } else if (flags & CRANOS_STAT_FLAG_DIR) {
        st->st_mode = 0040755u; /* S_IFDIR | 0755 */
    } else {
        st->st_mode = 0100644u; /* S_IFREG | 0644 */
        st->st_size = (off_t)size;
        st->st_blocks = (blkcnt_t)((size + 511ULL) / 512ULL);
    }
}

/* Central Linux-subset -> CranOS INT 0x81 bridge used by musl `syscall_arch.h` and `syscall()`. */
long __cranos_linux_syscall(long nr, long a1, long a2, long a3, long a4, long a5, long a6) {
    (void)a5;
    (void)a6;
    switch (nr) {
    case LNX_SYS_read:
        return cranos_sys4(CRANOS_SYS_READ, (uint64_t)a1, (uint64_t)a2, (uint64_t)a3, 0);
    case LNX_SYS_write:
        return cranos_sys4(CRANOS_SYS_WRITE, (uint64_t)a1, (uint64_t)a2, (uint64_t)a3, 0);
    case LNX_SYS_writev: {
        const struct iovec *iov = (const struct iovec *)(uintptr_t)a2;
        long cnt = a3;
        if (!iov || cnt < 0 || cnt > 1024) return -EINVAL;
        long total = 0;
        for (long i = 0; i < cnt; i++) {
            if (iov[i].iov_len == 0) continue;
            long w = cranos_sys4(CRANOS_SYS_WRITE, (uint64_t)a1,
                                 (uint64_t)(uintptr_t)iov[i].iov_base,
                                 (uint64_t)iov[i].iov_len, 0);
            if (w < 0) return total > 0 ? total : w;
            total += w;
            if ((size_t)w < iov[i].iov_len) break;
        }
        return total;
    }
    case LNX_SYS_readv: {
        const struct iovec *iov = (const struct iovec *)(uintptr_t)a2;
        long cnt = a3;
        if (!iov || cnt < 0 || cnt > 1024) return -EINVAL;
        long total = 0;
        for (long i = 0; i < cnt; i++) {
            if (iov[i].iov_len == 0) continue;
            long r = cranos_sys4(CRANOS_SYS_READ, (uint64_t)a1,
                                 (uint64_t)(uintptr_t)iov[i].iov_base,
                                 (uint64_t)iov[i].iov_len, 0);
            if (r < 0) return total > 0 ? total : r;
            total += r;
            if ((size_t)r < iov[i].iov_len) break;
        }
        return total;
    }
    case LNX_SYS_open: {
        const char *path = (const char *)(uintptr_t)a1;
        if (!path) return -EFAULT;
        size_t len = c_strlen_bounded(path, 512);
        uint64_t flags = ((uint64_t)a2) & CRANOS_OPEN_FLAG_MASK;
        return cranos_sys4(CRANOS_SYS_OPEN, (uint64_t)(uintptr_t)path, (uint64_t)len, flags, 0);
    }
    case LNX_SYS_openat: {
        if (a1 != LNX_AT_FDCWD) return -ENOSYS;
        const char *path = (const char *)(uintptr_t)a2;
        if (!path) return -EFAULT;
        size_t len = c_strlen_bounded(path, 512);
        uint64_t flags = ((uint64_t)a3) & CRANOS_OPEN_FLAG_MASK;
        return cranos_sys4(CRANOS_SYS_OPEN, (uint64_t)(uintptr_t)path, (uint64_t)len, flags, 0);
    }
    case LNX_SYS_close:
        return cranos_sys4(CRANOS_SYS_CLOSE, (uint64_t)a1, 0, 0, 0);
    case LNX_SYS_stat:
    case LNX_SYS_lstat: {
        const char *path = (const char *)(uintptr_t)a1;
        struct stat *st = (struct stat *)(uintptr_t)a2;
        if (!path || !st) return -EFAULT;
        size_t len = c_strlen_bounded(path, 512);
        struct cranos_stat_info info;
        long r = cranos_sys4(CRANOS_SYS_METADATA, (uint64_t)(uintptr_t)path, (uint64_t)len,
                             (uint64_t)(uintptr_t)&info, 0);
        if (r < 0) return r;
        fill_linux_stat(st, info.size, info.flags, false);
        return 0;
    }
    case LNX_SYS_fstat: {
        struct stat *st = (struct stat *)(uintptr_t)a2;
        if (!st) return -EFAULT;
        if (a1 >= 0 && a1 <= 2) {
            fill_linux_stat(st, 0, 0, true);
            return 0;
        }
        struct cranos_stat_info info;
        long r = cranos_sys4(CRANOS_SYS_FSTAT, (uint64_t)a1, (uint64_t)(uintptr_t)&info, 0, 0);
        if (r < 0) return r;
        fill_linux_stat(st, info.size, info.flags, false);
        return 0;
    }
    case LNX_SYS_newfstatat: {
        const char *path = (const char *)(uintptr_t)a2;
        struct stat *st = (struct stat *)(uintptr_t)a3;
        if (!st) return -EFAULT;
        if ((a4 & LNX_AT_EMPTY_PATH) && (!path || path[0] == '\0')) {
            return __cranos_linux_syscall(LNX_SYS_fstat, a1, a3, 0, 0, 0, 0);
        }
        if (a1 != LNX_AT_FDCWD || !path) return -ENOSYS;
        return __cranos_linux_syscall(LNX_SYS_stat, a2, a3, 0, 0, 0, 0);
    }
    case LNX_SYS_lseek:
        return cranos_sys4(CRANOS_SYS_SEEK, (uint64_t)a1, (uint64_t)a2, (uint64_t)a3, 0);
    case LNX_SYS_mmap: {
        size_t len = (size_t)a2;
        if (len == 0 || (a4 & LNX_MAP_ANONYMOUS) == 0) return -EINVAL;
        uint64_t pages = ((uint64_t)len + (CRANOS_PAGE_SIZE - 1)) / CRANOS_PAGE_SIZE;
        return cranos_sys4(CRANOS_SYS_MMAP, pages, 0, 0, 0);
    }
    case LNX_SYS_munmap: {
        size_t len = (size_t)a2;
        if (len == 0) return -EINVAL;
        uint64_t pages = ((uint64_t)len + (CRANOS_PAGE_SIZE - 1)) / CRANOS_PAGE_SIZE;
        return cranos_sys4(CRANOS_SYS_MUNMAP, (uint64_t)a1, pages, 0, 0);
    }
    case LNX_SYS_mprotect:
    case LNX_SYS_madvise:
    case LNX_SYS_rt_sigaction:
    case LNX_SYS_rt_sigprocmask:
    case LNX_SYS_sigaltstack:
    case LNX_SYS_futex:
    case LNX_SYS_sched_yield:
        return 0;
    case LNX_SYS_brk:
        return -ENOMEM;
    case LNX_SYS_ioctl:
        return -ENOTTY;
    case LNX_SYS_fcntl:
        /* F_GETFD=1, F_SETFD=2, F_GETFL=3, F_SETFL=4 */
        if (a2 == 1 || a2 == 2 || a2 == 3 || a2 == 4) return 0;
        return -EINVAL;
    case LNX_SYS_arch_prctl:
        if (a1 == LNX_ARCH_SET_FS) {
            return cranos_sys4(CRANOS_SYS_SET_TLS, (uint64_t)a2, 0, 0, 0);
        }
        return -EINVAL;
    case LNX_SYS_getpid:
    case LNX_SYS_getppid:
    case LNX_SYS_gettid:
    case LNX_SYS_set_tid_address:
        return 1;
    case LNX_SYS_getuid:
    case LNX_SYS_getgid:
    case LNX_SYS_geteuid:
    case LNX_SYS_getegid:
        return 0;
    case LNX_SYS_clock_gettime: {
        long *ts = (long *)(uintptr_t)a2;
        if (!ts) return -EFAULT;
        long ns = cranos_sys4(CRANOS_SYS_CLOCK_NANOS, 0, 0, 0, 0);
        if (ns < 0) ns = 0;
        ts[0] = ns / 1000000000L;
        ts[1] = ns % 1000000000L;
        return 0;
    }
    case LNX_SYS_getrandom:
        return cranos_sys4(CRANOS_SYS_RANDOM, (uint64_t)a1, (uint64_t)a2, 0, 0);
    case LNX_SYS_exit:
    case LNX_SYS_exit_group:
        cranos_sys4(CRANOS_SYS_EXIT, (uint64_t)(a1 & 0xFFL), 0, 0, 0);
        __builtin_trap();
    case LNX_SYS_statx:
    default:
        return -ENOSYS;
    }
}

/* Musl thread-area / cancellation-point asm replacements (zero raw `syscall` insns). */
long __syscall_cp_asm(volatile int *cancel, long nr, long a1, long a2, long a3, long a4, long a5, long a6) {
    (void)cancel;
    return __cranos_linux_syscall(nr, a1, a2, a3, a4, a5, a6);
}

int __set_thread_area(void *p) {
    return (int)cranos_sys4(CRANOS_SYS_SET_TLS, (uint64_t)(uintptr_t)p, 0, 0, 0);
}

/* ============================================================================
 * 16-byte aligned segregated slab + SYS_MMAP heap allocator (single-threaded)
 * ============================================================================ */

#define ALLOC_MAGIC_SLAB  0x43524E41534C4142ULL
#define ALLOC_MAGIC_LARGE 0x43524E414C524745ULL
#define ALLOC_NUM_CLASSES 14 /* 32B .. 256 KiB total block size (incl. 16B hdr) */
#define ALLOC_MIN_SHIFT   5  /* 32 bytes */
#define ALLOC_MAX_SLAB    (1UL << (ALLOC_MIN_SHIFT + ALLOC_NUM_CLASSES - 1))
#define ALLOC_REFILL_MIN  65536UL

struct alloc_hdr {
    uint64_t magic;
    uint64_t meta; /* slab: class_idx; large: total mapped bytes */
};

struct free_node {
    struct free_node *next;
};

static struct free_node *g_free_lists[ALLOC_NUM_CLASSES];

static inline int alloc_class_for(size_t need_total) {
    if (need_total > ALLOC_MAX_SLAB) return -1;
    size_t sz = 1UL << ALLOC_MIN_SHIFT;
    int idx = 0;
    while (sz < need_total && idx + 1 < ALLOC_NUM_CLASSES) {
        sz <<= 1;
        idx++;
    }
    return idx;
}

static inline size_t alloc_class_size(int idx) {
    return 1UL << (ALLOC_MIN_SHIFT + idx);
}

void *malloc(size_t size) {
    if (size == 0) size = 1;
    if (size > (SIZE_MAX - sizeof(struct alloc_hdr) - CRANOS_PAGE_SIZE)) {
        errno = ENOMEM;
        return NULL;
    }
    size_t total = size + sizeof(struct alloc_hdr);
    int cls = alloc_class_for(total);
    if (cls >= 0) {
        size_t blk_sz = alloc_class_size(cls);
        struct free_node *node = g_free_lists[cls];
        if (!node) {
            size_t refill = blk_sz > ALLOC_REFILL_MIN ? blk_sz : ALLOC_REFILL_MIN;
            uint64_t pages = refill / CRANOS_PAGE_SIZE;
            long va = cranos_sys4(CRANOS_SYS_MMAP, pages, 0, 0, 0);
            if (va <= 0) {
                errno = ENOMEM;
                return NULL;
            }
            uint8_t *base = (uint8_t *)(uintptr_t)va;
            size_t count = refill / blk_sz;
            struct free_node *prev = NULL;
            for (size_t i = count; i > 1; i--) {
                struct free_node *n = (struct free_node *)(base + (i - 1) * blk_sz);
                n->next = prev;
                prev = n;
            }
            g_free_lists[cls] = prev;
            node = (struct free_node *)base;
        } else {
            g_free_lists[cls] = node->next;
        }
        struct alloc_hdr *hdr = (struct alloc_hdr *)node;
        hdr->magic = ALLOC_MAGIC_SLAB;
        hdr->meta = (uint64_t)cls;
        return (void *)(hdr + 1);
    }

    size_t mapped = (total + (CRANOS_PAGE_SIZE - 1)) & ~(CRANOS_PAGE_SIZE - 1);
    uint64_t pages = mapped / CRANOS_PAGE_SIZE;
    long va = cranos_sys4(CRANOS_SYS_MMAP, pages, 0, 0, 0);
    if (va <= 0) {
        errno = ENOMEM;
        return NULL;
    }
    struct alloc_hdr *hdr = (struct alloc_hdr *)(uintptr_t)va;
    hdr->magic = ALLOC_MAGIC_LARGE;
    hdr->meta = (uint64_t)mapped;
    return (void *)(hdr + 1);
}

void free(void *ptr) {
    if (!ptr) return;
    struct alloc_hdr *hdr = ((struct alloc_hdr *)ptr) - 1;
    if (hdr->magic == ALLOC_MAGIC_SLAB) {
        int cls = (int)hdr->meta;
        if (cls >= 0 && cls < ALLOC_NUM_CLASSES) {
            hdr->magic = 0;
            struct free_node *node = (struct free_node *)hdr;
            node->next = g_free_lists[cls];
            g_free_lists[cls] = node;
        }
        return;
    }
    if (hdr->magic == ALLOC_MAGIC_LARGE) {
        uint64_t mapped = hdr->meta;
        hdr->magic = 0;
        if (mapped >= CRANOS_PAGE_SIZE) {
            cranos_sys4(CRANOS_SYS_MUNMAP, (uint64_t)(uintptr_t)hdr, mapped / CRANOS_PAGE_SIZE, 0, 0);
        }
        return;
    }
    /* Over-aligned block allocated via posix_memalign (>16B align): magic stored at -16B with base ptr at -8B. */
    uint64_t *tag = ((uint64_t *)ptr) - 2;
    if (tag[0] == 0x43524E41414C4947ULL) {
        void *orig = (void *)(uintptr_t)tag[1];
        tag[0] = 0;
        free(orig);
    }
}

void *calloc(size_t nmemb, size_t size) {
    if (nmemb != 0 && size > SIZE_MAX / nmemb) {
        errno = ENOMEM;
        return NULL;
    }
    size_t n = nmemb * size;
    void *p = malloc(n);
    if (p) memset(p, 0, n);
    return p;
}

static size_t alloc_usable(void *ptr) {
    struct alloc_hdr *hdr = ((struct alloc_hdr *)ptr) - 1;
    if (hdr->magic == ALLOC_MAGIC_SLAB) {
        return alloc_class_size((int)hdr->meta) - sizeof(struct alloc_hdr);
    }
    if (hdr->magic == ALLOC_MAGIC_LARGE) {
        return (size_t)hdr->meta - sizeof(struct alloc_hdr);
    }
    return 0;
}

void *realloc(void *ptr, size_t size) {
    if (!ptr) return malloc(size);
    if (size == 0) {
        free(ptr);
        return NULL;
    }
    size_t old_usable = alloc_usable(ptr);
    if (old_usable >= size) return ptr;
    void *np = malloc(size);
    if (!np) return NULL;
    if (old_usable > 0) memcpy(np, ptr, old_usable);
    free(ptr);
    return np;
}

int posix_memalign(void **memptr, size_t alignment, size_t size) {
    if (!memptr || alignment < sizeof(void *) || (alignment & (alignment - 1)) != 0) {
        return EINVAL;
    }
    if (alignment <= 16) {
        void *p = malloc(size);
        if (!p) return ENOMEM;
        *memptr = p;
        return 0;
    }
    size_t extra = alignment + 16;
    if (size > SIZE_MAX - extra) return ENOMEM;
    void *raw = malloc(size + extra);
    if (!raw) return ENOMEM;
    uintptr_t addr = ((uintptr_t)raw + 16 + (alignment - 1)) & ~(alignment - 1);
    uint64_t *tag = ((uint64_t *)addr) - 2;
    tag[0] = 0x43524E41414C4947ULL;
    tag[1] = (uint64_t)(uintptr_t)raw;
    *memptr = (void *)addr;
    return 0;
}

void *aligned_alloc(size_t alignment, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, alignment < sizeof(void *) ? sizeof(void *) : alignment, size) != 0) {
        return NULL;
    }
    return p;
}

size_t malloc_usable_size(void *ptr) {
    return ptr ? alloc_usable(ptr) : 0;
}

/* ============================================================================
 * Single-threaded TLS, errno, ctype, glibc ABI aliases & fail-closed stubs
 * ============================================================================ */

static int g_errno_val = 0;

int *__errno_location(void) {
    return &g_errno_val;
}

int *___errno_location(void) {
    return &g_errno_val;
}

#undef __syscall_cp
long __syscall_cp(long nr, long a1, long a2, long a3, long a4, long a5, long a6) {
    return __cranos_linux_syscall(nr, a1, a2, a3, a4, a5, a6);
}

void __procfdname(char *buf, unsigned fd) {
    static const char pfx[] = "/proc/self/fd/";
    size_t n = sizeof(pfx) - 1;
    memcpy(buf, pfx, n);
    char rev[16];
    int r = 0;
    if (fd == 0) {
        rev[r++] = '0';
    } else {
        while (fd > 0 && r < 15) {
            rev[r++] = (char)('0' + (fd % 10u));
            fd /= 10u;
        }
    }
    while (r > 0) buf[n++] = rev[--r];
    buf[n] = '\0';
}

int close(int fd) {
    long r = __cranos_linux_syscall(LNX_SYS_close, fd, 0, 0, 0, 0, 0);
    if (r < 0) { errno = (int)(-r); return -1; }
    return 0;
}

pid_t getpid(void) { return 1; }
int atexit(void (*fn)(void)) { (void)fn; return 0; }

/* Standard memory & string primitives (compiled with `-fno-builtin`). */
void *memcpy(void *restrict dst, const void *restrict src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    while (n >= 8) {
        uint64_t v;
        __builtin_memcpy(&v, s, 8);
        __builtin_memcpy(d, &v, 8);
        d += 8;
        s += 8;
        n -= 8;
    }
    while (n--) *d++ = *s++;
    return dst;
}

void *memmove(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if (d == s || n == 0) return dst;
    if (d < s) {
        while (n--) *d++ = *s++;
    } else {
        d += n;
        s += n;
        while (n--) *--d = *--s;
    }
    return dst;
}

void *memset(void *dst, int c, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    uint8_t b = (uint8_t)c;
    while (n--) *d++ = b;
    return dst;
}

int memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    for (size_t i = 0; i < n; i++) {
        if (pa[i] != pb[i]) return (int)pa[i] - (int)pb[i];
    }
    return 0;
}

int bcmp(const void *a, const void *b, size_t n) {
    return memcmp(a, b, n);
}

void *memchr(const void *s, int c, size_t n) {
    const uint8_t *p = (const uint8_t *)s;
    uint8_t target = (uint8_t)c;
    for (size_t i = 0; i < n; i++) {
        if (p[i] == target) return (void *)(p + i);
    }
    return NULL;
}

size_t strlen(const char *s) {
    size_t n = 0;
    while (s[n]) n++;
    return n;
}

size_t strnlen(const char *s, size_t maxlen) {
    size_t n = 0;
    while (n < maxlen && s[n]) n++;
    return n;
}

int strcmp(const char *a, const char *b) {
    while (*a && (*a == *b)) { a++; b++; }
    return (int)(unsigned char)*a - (int)(unsigned char)*b;
}

int strncmp(const char *a, const char *b, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i];
        unsigned char cb = (unsigned char)b[i];
        if (ca != cb || ca == 0) return (int)ca - (int)cb;
    }
    return 0;
}

static inline unsigned char ascii_lower(unsigned char c) {
    return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + ('a' - 'A')) : c;
}

int strcasecmp(const char *a, const char *b) {
    for (;;) {
        unsigned char ca = ascii_lower((unsigned char)*a++);
        unsigned char cb = ascii_lower((unsigned char)*b++);
        if (ca != cb || ca == 0) return (int)ca - (int)cb;
    }
}

char *strcpy(char *restrict dst, const char *restrict src) {
    char *d = dst;
    while ((*d++ = *src++) != '\0') {}
    return dst;
}

char *strcat(char *restrict dst, const char *restrict src) {
    char *d = dst + strlen(dst);
    while ((*d++ = *src++) != '\0') {}
    return dst;
}

char *strchr(const char *s, int c) {
    char ch = (char)c;
    for (;; s++) {
        if (*s == ch) return (char *)s;
        if (*s == '\0') return NULL;
    }
}

char *strpbrk(const char *s, const char *accept) {
    for (; *s; s++) {
        for (const char *a = accept; *a; a++) {
            if (*s == *a) return (char *)s;
        }
    }
    return NULL;
}

char *strdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

static int qsort_plain_cmp(const void *a, const void *b, void *arg) {
    int (*fn)(const void *, const void *) = (int (*)(const void *, const void *))arg;
    return fn(a, b);
}

void qsort(void *base, size_t nmemb, size_t size, int (*compar)(const void *, const void *)) {
    qsort_r(base, nmemb, size, qsort_plain_cmp, (void *)compar);
}

static int digit_value(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'z') return c - 'a' + 10;
    if (c >= 'A' && c <= 'Z') return c - 'A' + 10;
    return -1;
}

unsigned long long strtoull(const char *restrict nptr, char **restrict endptr, int base) {
    const char *s = nptr;
    while (*s == ' ' || (*s >= '\t' && *s <= '\r')) s++;
    bool neg = false;
    if (*s == '-') { neg = true; s++; }
    else if (*s == '+') { s++; }
    if ((base == 0 || base == 16) && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        s += 2;
        base = 16;
    } else if (base == 0) {
        base = (s[0] == '0') ? 8 : 10;
    }
    if (base < 2 || base > 36) {
        if (endptr) *endptr = (char *)nptr;
        errno = EINVAL;
        return 0;
    }
    unsigned long long acc = 0;
    unsigned long long cutoff = ULLONG_MAX / (unsigned long long)base;
    unsigned long long cutlim = ULLONG_MAX % (unsigned long long)base;
    bool any = false;
    bool overflow = false;
    for (; *s; s++) {
        int d = digit_value((unsigned char)*s);
        if (d < 0 || d >= base) break;
        any = true;
        if (overflow || acc > cutoff || (acc == cutoff && (unsigned long long)d > cutlim)) {
            overflow = true;
        } else {
            acc = acc * (unsigned long long)base + (unsigned long long)d;
        }
    }
    if (endptr) *endptr = (char *)(any ? s : nptr);
    if (overflow) {
        errno = ERANGE;
        return ULLONG_MAX;
    }
    return neg ? (0ULL - acc) : acc;
}

unsigned long strtoul(const char *restrict nptr, char **restrict endptr, int base) {
    return (unsigned long)strtoull(nptr, endptr, base);
}

/* IEEE-754 elementary math primitives backed by musl `__rem_pio2`, `__sin`, `__cos`, `pow`. */
extern int __rem_pio2(double x, double *y);
extern double __sin(double x, double y, int iy);
extern double __cos(double x, double y);
extern double pow(double x, double y);

double sin(double x) {
    if (x != x || x == __builtin_huge_val() || x == -__builtin_huge_val()) return x - x;
    double ax = x < 0.0 ? -x : x;
    if (ax <= 0.7853981633974483) return __sin(x, 0.0, 0);
    double y[2];
    int n = __rem_pio2(x, y);
    switch (n & 3) {
    case 0: return __sin(y[0], y[1], 1);
    case 1: return __cos(y[0], y[1]);
    case 2: return -__sin(y[0], y[1], 1);
    default: return -__cos(y[0], y[1]);
    }
}

double cos(double x) {
    if (x != x || x == __builtin_huge_val() || x == -__builtin_huge_val()) return x - x;
    double ax = x < 0.0 ? -x : x;
    if (ax <= 0.7853981633974483) return __cos(x, 0.0);
    double y[2];
    int n = __rem_pio2(x, y);
    switch (n & 3) {
    case 0: return __cos(y[0], y[1]);
    case 1: return -__sin(y[0], y[1], 1);
    case 2: return -__cos(y[0], y[1]);
    default: return __sin(y[0], y[1], 1);
    }
}

float sinf(float x) { return (float)sin((double)x); }
float cosf(float x) { return (float)cos((double)x); }

double frexp(double x, int *e) {
    union { double d; uint64_t u; } v = { .d = x };
    int ee = (int)((v.u >> 52) & 0x7FFu);
    if (ee == 0) {
        if (x == 0.0) { *e = 0; return x; }
        v.d = x * 0x1p64;
        ee = (int)((v.u >> 52) & 0x7FFu) - 64;
    } else if (ee == 0x7FF) {
        *e = 0;
        return x;
    }
    *e = ee - 1022;
    v.u = (v.u & 0x800FFFFFFFFFFFFFULL) | 0x3FE0000000000000ULL;
    return v.d;
}

float frexpf(float x, int *e) {
    union { float f; uint32_t u; } v = { .f = x };
    int ee = (int)((v.u >> 23) & 0xFFu);
    if (ee == 0) {
        if (x == 0.0f) { *e = 0; return x; }
        v.f = x * 0x1p32f;
        ee = (int)((v.u >> 23) & 0xFFu) - 32;
    } else if (ee == 0xFF) {
        *e = 0;
        return x;
    }
    *e = ee - 126;
    v.u = (v.u & 0x807FFFFFu) | 0x3F000000u;
    return v.f;
}

long double frexpl(long double x, int *e) {
    return (long double)frexp((double)x, e);
}

static double cranos_ln(double x) {
    if (x != x || x < 0.0) return 0.0 / 0.0;
    if (x == 0.0) return -1.0 / 0.0;
    if (x == __builtin_huge_val()) return x;
    int e = 0;
    double m = frexp(x, &e);
    /* Keep m in [sqrt(0.5), sqrt(2)] so |t| <= 0.1716 and atanh converges in 8 terms to <1e-16. */
    if (m < 0.70710678118654752440) {
        m *= 2.0;
        e -= 1;
    }
    double t = (m - 1.0) / (m + 1.0);
    double t2 = t * t;
    double term = t;
    double sum = 0.0;
    for (int k = 1; k <= 19; k += 2) {
        sum += term / (double)k;
        term *= t2;
    }
    return 2.0 * sum + (double)e * 0.693147180559945309417232121458176568;
}

double log10(double x) {
    return cranos_ln(x) * 0.434294481903251827651128918916605082;
}

float log2f(float x) {
    return (float)(cranos_ln((double)x) * 1.442695040888963407359924681001892137);
}

float exp2f(float x) {
    return (float)pow(2.0, (double)x);
}

/* Exact glibc little-endian `__ctype_b_loc()` bitmask table for `[-128..255]`. */
static unsigned short g_glibc_ctype_b[384];
static const unsigned short *g_glibc_ctype_b_ptr = &g_glibc_ctype_b[128];

static void init_glibc_ctype_table(void) {
    for (int i = 0; i < 384; i++) g_glibc_ctype_b[i] = 0;
    for (int c = 0; c < 128; c++) {
        unsigned short m = 0;
        if (c >= 'A' && c <= 'Z') m |= 0x0100u | 0x0400u | 0x0008u | 0x4000u | 0x8000u;
        if (c >= 'a' && c <= 'z') m |= 0x0200u | 0x0400u | 0x0008u | 0x4000u | 0x8000u;
        if (c >= '0' && c <= '9') m |= 0x0800u | 0x1000u | 0x0008u | 0x4000u | 0x8000u;
        if ((c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f')) m |= 0x1000u;
        if (c == ' ' || (c >= '\t' && c <= '\r')) m |= 0x2000u;
        if (c == ' ' || c == '\t') m |= 0x0001u;
        if (c < 0x20 || c == 0x7F) m |= 0x0002u;
        if (c == ' ') m |= 0x4000u;
        if (c >= 0x21 && c <= 0x7E && !(m & 0x0008u)) m |= 0x0004u | 0x4000u | 0x8000u;
        g_glibc_ctype_b[128 + c] = m;
    }
}

const unsigned short **__ctype_b_loc(void) {
    return &g_glibc_ctype_b_ptr;
}

/* Glibc C23 & LFS64 symbol aliases forwarded to musl implementations. */
long __isoc23_strtol(const char *s, char **e, int b) { return strtol(s, e, b); }
long long __isoc23_strtoll(const char *s, char **e, int b) { return strtoll(s, e, b); }
unsigned long __isoc23_strtoul(const char *s, char **e, int b) { return strtoul(s, e, b); }
unsigned long long __isoc23_strtoull(const char *s, char **e, int b) { return strtoull(s, e, b); }

int __isoc23_sscanf(const char *str, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vsscanf(str, fmt, ap);
    va_end(ap);
    return r;
}

FILE *fopen64(const char *path, const char *mode) { return fopen(path, mode); }
int stat64(const char *path, struct stat *st) { return stat(path, st); }
int fstat64(int fd, struct stat *st) { return fstat(fd, st); }
int lstat64(const char *path, struct stat *st) { return lstat(path, st); }
off_t lseek64(int fd, off_t off, int whence) { return lseek(fd, off, whence); }

int open64(const char *path, int flags, ...) {
    long r = __cranos_linux_syscall(LNX_SYS_open, (long)(uintptr_t)path, flags, 0, 0, 0, 0);
    if (r < 0) { errno = (int)(-r); return -1; }
    return (int)r;
}

int openat64(int dirfd, const char *path, int flags, ...) {
    long r = __cranos_linux_syscall(LNX_SYS_openat, dirfd, (long)(uintptr_t)path, flags, 0, 0, 0);
    if (r < 0) { errno = (int)(-r); return -1; }
    return (int)r;
}

void *mmap64(void *addr, size_t len, int prot, int flags, int fd, off_t off) {
    long r = __cranos_linux_syscall(LNX_SYS_mmap, (long)(uintptr_t)addr, (long)len, prot, flags, fd, off);
    if (r < 0) { errno = (int)(-r); return (void *)-1; }
    return (void *)(uintptr_t)r;
}

int fcntl64(int fd, int cmd, ...) {
    long r = __cranos_linux_syscall(LNX_SYS_fcntl, fd, cmd, 0, 0, 0, 0);
    if (r < 0) { errno = (int)(-r); return -1; }
    return (int)r;
}

int __xpg_strerror_r(int errnum, char *buf, size_t buflen) {
    return strerror_r(errnum, buf, buflen);
}

const char *gnu_get_libc_version(void) { return "2.39"; }

#undef syscall
long syscall(long nr, ...) {
    va_list ap;
    va_start(ap, nr);
    long a1 = va_arg(ap, long);
    long a2 = va_arg(ap, long);
    long a3 = va_arg(ap, long);
    long a4 = va_arg(ap, long);
    long a5 = va_arg(ap, long);
    long a6 = va_arg(ap, long);
    va_end(ap);
    long r = __cranos_linux_syscall(nr, a1, a2, a3, a4, a5, a6);
    if (r < 0) {
        errno = (int)(-r);
        return -1;
    }
    return r;
}

/* `qsort_r` with glibc signature `(base, nmemb, size, compar(a, b, arg), arg)`. */
static void qsort_r_swap(uint8_t *a, uint8_t *b, size_t size) {
    while (size--) {
        uint8_t t = *a;
        *a++ = *b;
        *b++ = t;
    }
}

void qsort_r(void *base, size_t nmemb, size_t size,
             int (*compar)(const void *, const void *, void *), void *arg) {
    if (nmemb < 2 || size == 0) return;
    uint8_t *arr = (uint8_t *)base;
    /* In-place heapsort: O(n log n) worst-case, O(1) stack, zero heap allocation. */
    for (size_t start = nmemb / 2; start > 0; start--) {
        size_t root = start - 1;
        while (2 * root + 1 < nmemb) {
            size_t child = 2 * root + 1;
            if (child + 1 < nmemb &&
                compar(arr + child * size, arr + (child + 1) * size, arg) < 0) {
                child++;
            }
            if (compar(arr + root * size, arr + child * size, arg) < 0) {
                qsort_r_swap(arr + root * size, arr + child * size, size);
                root = child;
            } else {
                break;
            }
        }
    }
    for (size_t end = nmemb - 1; end > 0; end--) {
        qsort_r_swap(arr, arr + end * size, size);
        size_t root = 0;
        while (2 * root + 1 < end) {
            size_t child = 2 * root + 1;
            if (child + 1 < end &&
                compar(arr + child * size, arr + (child + 1) * size, arg) < 0) {
                child++;
            }
            if (compar(arr + root * size, arr + child * size, arg) < 0) {
                qsort_r_swap(arr + root * size, arr + child * size, size);
                root = child;
            } else {
                break;
            }
        }
    }
}

/* Scoped environment lookup backed by CranOS INT 0x81 `SYS_GETENV`. */
static char g_env_buf[4096];

char *getenv(const char *name) {
    if (!name || !name[0]) return NULL;
    size_t nlen = c_strlen_bounded(name, 256);
    long r = cranos_sys4(CRANOS_SYS_GETENV, (uint64_t)(uintptr_t)name, (uint64_t)nlen,
                         (uint64_t)(uintptr_t)g_env_buf, sizeof(g_env_buf) - 1);
    if (r < 0 || (size_t)r >= sizeof(g_env_buf)) return NULL;
    g_env_buf[r] = '\0';
    return g_env_buf;
}

char *secure_getenv(const char *name) { return getenv(name); }
int setenv(const char *n, const char *v, int o) { (void)n; (void)v; (void)o; errno = ENOSYS; return -1; }
int unsetenv(const char *n) { (void)n; errno = ENOSYS; return -1; }

long sysconf(int name) {
    if (name == 30) return (long)CRANOS_PAGE_SIZE; /* _SC_PAGESIZE */
    if (name == 83 || name == 84) return 1;        /* _SC_NPROCESSORS_CONF / _ONLN */
    return -1;
}

unsigned long getauxval(unsigned long type) {
    if (type == 6UL) return CRANOS_PAGE_SIZE; /* AT_PAGESZ */
    return 0;
}

/* Single-threaded pthread / C11 once / TSD runtime. */
#define CRANOS_MAX_TLS_KEYS 64
static void *g_tls_keys[CRANOS_MAX_TLS_KEYS];
static uint32_t g_tls_next_key = 0;

void call_once(int *flag, void (*func)(void)) {
    if (*flag == 0) {
        *flag = 1;
        func();
    }
}

int pthread_once(pthread_once_t *once_control, void (*init_routine)(void)) {
    call_once((int *)once_control, init_routine);
    return 0;
}

int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a) {
    (void)a;
    if (m) memset(m, 0, sizeof(*m));
    return 0;
}
int pthread_mutex_destroy(pthread_mutex_t *m) { (void)m; return 0; }
int pthread_mutex_lock(pthread_mutex_t *m) { (void)m; return 0; }
int pthread_mutex_trylock(pthread_mutex_t *m) { (void)m; return 0; }
int pthread_mutex_timedlock(pthread_mutex_t *m, const struct timespec *t) { (void)m; (void)t; return 0; }
int pthread_mutex_unlock(pthread_mutex_t *m) { (void)m; return 0; }
int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a) { (void)c; (void)a; return 0; }
int pthread_cond_destroy(pthread_cond_t *c) { (void)c; return 0; }
int pthread_cond_signal(pthread_cond_t *c) { (void)c; return 0; }
int pthread_cond_broadcast(pthread_cond_t *c) { (void)c; return 0; }
int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m) { (void)c; (void)m; return 0; }
int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m, const struct timespec *t) { (void)c; (void)m; (void)t; return ETIMEDOUT; }
int pthread_barrier_init(pthread_barrier_t *b, const pthread_barrierattr_t *a, unsigned c) { (void)b; (void)a; (void)c; return 0; }
int pthread_barrier_destroy(pthread_barrier_t *b) { (void)b; return 0; }
int pthread_barrier_wait(pthread_barrier_t *b) { (void)b; return 0; }
int pthread_attr_init(pthread_attr_t *a) { (void)a; return 0; }
int pthread_attr_destroy(pthread_attr_t *a) { (void)a; return 0; }
int pthread_attr_setstacksize(pthread_attr_t *a, size_t s) { (void)a; (void)s; return 0; }
int pthread_attr_getstack(const pthread_attr_t *a, void **addr, size_t *sz) {
    (void)a;
    if (addr) *addr = (void *)(uintptr_t)0x8020000000ULL;
    if (sz) *sz = 8UL << 20;
    return 0;
}
int pthread_attr_getguardsize(const pthread_attr_t *a, size_t *sz) { (void)a; if (sz) *sz = 4096; return 0; }
int pthread_getattr_np(pthread_t t, pthread_attr_t *a) { (void)t; (void)a; return 0; }
int pthread_create(pthread_t *t, const pthread_attr_t *a, void *(*fn)(void *), void *arg) {
    (void)t; (void)a; (void)fn; (void)arg;
    return EAGAIN;
}
int pthread_join(pthread_t t, void **r) { (void)t; (void)r; return EINVAL; }
int pthread_detach(pthread_t t) { (void)t; return 0; }
void pthread_exit(void *r) { (void)r; cranos_sys4(CRANOS_SYS_EXIT, 0, 0, 0, 0); __builtin_trap(); }
pthread_t pthread_self(void) { return __pthread_self(); }
int pthread_key_create(pthread_key_t *key, void (*destructor)(void *)) {
    (void)destructor;
    if (!key || g_tls_next_key >= CRANOS_MAX_TLS_KEYS) return EAGAIN;
    *key = g_tls_next_key++;
    g_tls_keys[*key] = NULL;
    return 0;
}
int pthread_key_delete(pthread_key_t key) {
    if (key < CRANOS_MAX_TLS_KEYS) g_tls_keys[key] = NULL;
    return 0;
}
void *pthread_getspecific(pthread_key_t key) {
    return (key < CRANOS_MAX_TLS_KEYS) ? g_tls_keys[key] : NULL;
}
int pthread_setspecific(pthread_key_t key, const void *val) {
    if (key >= CRANOS_MAX_TLS_KEYS) return EINVAL;
    g_tls_keys[key] = (void *)val;
    return 0;
}
int pthread_setname_np(pthread_t t, const char *n) { (void)t; (void)n; return 0; }
int pthread_setaffinity_np(pthread_t t, size_t s, const cpu_set_t *m) { (void)t; (void)s; (void)m; return 0; }
int pthread_getaffinity_np(pthread_t t, size_t s, cpu_set_t *m) {
    (void)t;
    if (m && s > 0) { memset(m, 0, s); ((uint8_t *)m)[0] = 1; }
    return 0;
}
int pthread_getcpuclockid(pthread_t t, clockid_t *cid) { (void)t; if (cid) *cid = 0; return 0; }
int pthread_sigmask(int h, const sigset_t *s, sigset_t *o) { (void)h; (void)s; (void)o; return 0; }
int sched_getaffinity(pid_t p, size_t s, cpu_set_t *m) {
    (void)p;
    if (m && s > 0) { memset(m, 0, s); ((uint8_t *)m)[0] = 1; }
    return 0;
}
int __sched_cpucount(size_t s, const cpu_set_t *m) { (void)s; (void)m; return 1; }
int sched_getcpu(void) { return 0; }

/* Debug-only SPIRV-Tools disassembly stubs (unused during normal compilation). */
void *spvContextCreate(int env) { (void)env; return NULL; }
int spvBinaryToText(const void *ctx, const uint32_t *w, size_t wc, uint32_t opt, void **t, void **d) {
    (void)ctx; (void)w; (void)wc; (void)opt;
    if (t) *t = NULL;
    if (d) *d = NULL;
    return -1;
}
void spvTextDestroy(void *t) { (void)t; }
void spvDiagnosticDestroy(void *d) { (void)d; }
int spvDiagnosticPrint(const void *d) { (void)d; return 0; }

/* Hard fail-closed abort & unwind stubs. */
void abort(void) {
    fflush(NULL);
    cranos_sys4(CRANOS_SYS_EXIT, 134, 0, 0, 0);
    __builtin_trap();
}

void _exit(int code) {
    cranos_sys4(CRANOS_SYS_EXIT, (uint64_t)(code & 0xFF), 0, 0, 0);
    __builtin_trap();
}

void exit(int code) {
    fflush(NULL);
    _exit(code);
}

void __stack_chk_fail(void) { abort(); }
int __cxa_atexit(void (*f)(void *), void *a, void *d) { (void)f; (void)a; (void)d; return 0; }

int _Unwind_Backtrace(void *f, void *a) { (void)f; (void)a; return 5; }
int _Unwind_RaiseException(void *e) { (void)e; abort(); }
void _Unwind_Resume(void *e) { (void)e; abort(); }
void _Unwind_DeleteException(void *e) { (void)e; }
void *_Unwind_FindEnclosingFunction(void *p) { (void)p; return NULL; }
uintptr_t _Unwind_GetCFA(void *c) { (void)c; return 0; }
uintptr_t _Unwind_GetDataRelBase(void *c) { (void)c; return 0; }
uintptr_t _Unwind_GetIP(void *c) { (void)c; return 0; }
uintptr_t _Unwind_GetIPInfo(void *c, int *b) { (void)c; if (b) *b = 0; return 0; }
void *_Unwind_GetLanguageSpecificData(void *c) { (void)c; return NULL; }
uintptr_t _Unwind_GetRegionStart(void *c) { (void)c; return 0; }
uintptr_t _Unwind_GetTextRelBase(void *c) { (void)c; return 0; }
void _Unwind_SetGR(void *c, int i, uintptr_t v) { (void)c; (void)i; (void)v; }
void _Unwind_SetIP(void *c, uintptr_t v) { (void)c; (void)v; }

/* Fail-closed stubs for unreachable network/process/dynamic-linker symbols are emitted
 * in a header-free companion unit by `scripts/build_nak_ring3.py` (all return `-1`, `ENOSYS`). */
long __cranos_enosys_stub(void) {
    errno = ENOSYS;
    return -1;
}

void *__cranos_enosys_null_stub(void) {
    errno = ENOSYS;
    return NULL;
}

void freeaddrinfo(void *a) { (void)a; }
const char *gai_strerror(int e) { (void)e; return "unsupported"; }
void openlog(const char *i, int o, int f) { (void)i; (void)o; (void)f; }
void syslog(int p, const char *f, ...) { (void)p; (void)f; }
int __res_init(void) { return 0; }
int dl_iterate_phdr(int (*cb)(void *, size_t, void *), void *d) { (void)cb; (void)d; return 0; }
void *dlsym(void *h, const char *s) { (void)h; (void)s; return NULL; }

/* ============================================================================
 * Ring-3 `_start` entrypoint (CranOS HeadlessProcess INT 0x81 ABI)
 * ============================================================================ */

extern char __tdata_start[];
extern char __tdata_end[];
extern char __tbss_end[];
typedef void (*init_fn_t)(int, char **, char **);
extern init_fn_t __init_array_start[];
extern init_fn_t __init_array_end[];

extern int main(int argc, char **argv);

static _Alignas(64) uint8_t g_tls_arena[65536];
static uintptr_t g_tls_block_start = 0;

void *__tls_get_addr(tls_mod_off_t *ti) {
    return (void *)(g_tls_block_start + (ti ? (uintptr_t)ti[1] : 0));
}

static char *g_empty_env[1] = { NULL };
char **__environ = g_empty_env;
extern char **environ __attribute__((alias("__environ")));
static char g_default_progname[] = "cranos-nak-compile";

static char g_arg_storage[16384];
static char *g_argv_ptrs[65];

__attribute__((section(".text.boot"), noreturn))
void _start(uint64_t abi_version) {
    (void)abi_version;

    /* 1. Initialize x86_64 Variant II TLS block + musl `struct pthread` TCB + `%fs:0x28` canary. */
    size_t tdata_sz = (size_t)(__tdata_end - __tdata_start);
    size_t tls_memsz = (size_t)(__tbss_end - __tdata_start);
    size_t tls_aligned = (tls_memsz + 63UL) & ~63UL;
    if (tls_aligned > 32768UL) {
        cranos_sys4(CRANOS_SYS_EXIT, 126, 0, 0, 0);
        __builtin_trap();
    }
    uintptr_t tcb_addr = (uintptr_t)&g_tls_arena[32768];
    g_tls_block_start = tcb_addr - tls_aligned;
    if (tdata_sz > 0) {
        memcpy((void *)g_tls_block_start, __tdata_start, tdata_sz);
    }
    if (tls_memsz > tdata_sz) {
        memset((void *)(g_tls_block_start + tdata_sz), 0, tls_memsz - tdata_sz);
    }

    struct pthread *td = (struct pthread *)tcb_addr;
    memset(td, 0, sizeof(*td));
    td->self = td;
    td->tid = 1;
    uint64_t canary = 0x595e9fbd94fda766ULL;
    (void)cranos_sys4(CRANOS_SYS_RANDOM, (uint64_t)(uintptr_t)&canary, sizeof(canary), 0, 0);
    td->canary = canary & ~0xFFULL;
    libc.page_size = CRANOS_PAGE_SIZE;
    libc.need_locks = 0;
    libc.threaded = 0;
    td->locale = &libc.global_locale;

    cranos_sys4(CRANOS_SYS_SET_TLS, (uint64_t)tcb_addr, 0, 0, 0);
    init_glibc_ctype_table();

    /* 2. Pull bounded `argc`/`argv` from CranOS `HeadlessProcess` via INT 0x81. */
    long raw_argc = cranos_sys4(CRANOS_SYS_ARGC, 0, 0, 0, 0);
    int argc = 0;
    if (raw_argc > 0) {
        if (raw_argc > 64) raw_argc = 64;
        size_t pos = 0;
        for (long i = 0; i < raw_argc; i++) {
            size_t rem = sizeof(g_arg_storage) - pos;
            if (rem < 2) break;
            long n = cranos_sys4(CRANOS_SYS_ARGV, (uint64_t)i,
                                 (uint64_t)(uintptr_t)(g_arg_storage + pos),
                                 (uint64_t)(rem - 1), 0);
            if (n < 0 || (size_t)n >= rem) break;
            g_arg_storage[pos + (size_t)n] = '\0';
            g_argv_ptrs[argc++] = g_arg_storage + pos;
            pos += (size_t)n + 1;
        }
    }
    if (argc == 0) {
        g_argv_ptrs[argc++] = g_default_progname;
    }
    g_argv_ptrs[argc] = NULL;
    __progname = g_argv_ptrs[0];
    __progname_full = g_argv_ptrs[0];

    /* 3. Execute static `.init_array` constructors (e.g. Rust `std` args init). */
    for (init_fn_t *fn = __init_array_start; fn < __init_array_end; fn++) {
        if (*fn) (*fn)(argc, g_argv_ptrs, g_empty_env);
    }

    /* 4. Run pinned Mesa 26.0.1 `cranos_nak_compile.c::main` and exit cleanly. */
    int rc = main(argc, g_argv_ptrs);
    fflush(NULL);
    cranos_sys4(CRANOS_SYS_EXIT, (uint64_t)(rc & 0xFF), 0, 0, 0);
    __builtin_trap();
}
