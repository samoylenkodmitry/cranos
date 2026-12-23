/*
 * Files that the desktop writes past the file system, as Linux writes a swap file.
 *
 * The store of saved programs and a home in an image file need the speed of the disk. The service
 * tells the blocks of such a file. Until the desktop releases the file, the service refuses each
 * request that reads, changes or moves it, so its blocks stay in their place. The service keeps no
 * open file, so a claim never stops an unmount.
 */
#ifndef CRANOS_FILE_CLAIMS_H
#define CRANOS_FILE_CLAIMS_H

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef SYS_cachestat
#define SYS_cachestat 451
#endif

#define MAX_CLAIMS 32
#define MAX_CLAIM_PARTS 4096
#define PARTS_PER_CALL 64

struct claim {
    dev_t dev;
    ino_t ino;
    char path[640];
};

/* The place on the partition and the length, as the desktop reads them. */
struct claim_part {
    uint64_t at, len;
};

static struct claim g_claims[MAX_CLAIMS];
static int g_claim_count;
static struct claim_part g_claim_parts[MAX_CLAIM_PARTS];

static struct claim *find_claim(const struct stat *st) {
    for (int i = 0; i < g_claim_count; i++)
        if (g_claims[i].dev == st->st_dev && g_claims[i].ino == st->st_ino) return &g_claims[i];
    return NULL;
}

/* Memory of Linux must hold no page of the file. After the release a request would read old bytes. */
static int leave_cache(int fd) {
    uint64_t whole_file[2] = {0, 0}, pages[5];
    if (fsync(fd) != 0) return -errno;
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    if (syscall(SYS_cachestat, fd, whole_file, pages, 0) != 0) return -errno;
    return pages[0] == 0 ? 0 : -EBUSY;
}

/* The journal can keep the bytes of such a file and write them again later. */
static int has_journaled_data(int fd) {
    int flags = 0;
    return ioctl(fd, FS_IOC_GETFLAGS, &flags) != 0 || (flags & FS_JOURNAL_DATA_FL);
}

/* Finds the blocks of the first `bytes`. Returns the number of parts in `g_claim_parts`. A hole and a
 * block without written data are errors, because the file system would still have to change them. */
static int find_parts(int fd, uint64_t bytes) {
    union {
        struct fiemap head;
        uint8_t room[sizeof(struct fiemap) + PARTS_PER_CALL * sizeof(struct fiemap_extent)];
    } map;
    uint64_t done = 0;
    int count = 0;
    while (done < bytes) {
        memset(&map, 0, sizeof(map));
        map.head.fm_start = done;
        map.head.fm_length = bytes - done;
        map.head.fm_flags = FIEMAP_FLAG_SYNC;
        map.head.fm_extent_count = PARTS_PER_CALL;
        if (ioctl(fd, FS_IOC_FIEMAP, &map) != 0) return -errno;
        if (map.head.fm_mapped_extents == 0) return -EINVAL;
        for (uint32_t i = 0; i < map.head.fm_mapped_extents && done < bytes; i++) {
            const struct fiemap_extent *extent = &map.head.fm_extents[i];
            uint64_t skip = done - extent->fe_logical;
            if (extent->fe_logical > done || extent->fe_length <= skip
                || (extent->fe_flags & ~(uint32_t)(FIEMAP_EXTENT_LAST | FIEMAP_EXTENT_MERGED)))
                return -EINVAL;
            uint64_t at = extent->fe_physical + skip, len = extent->fe_length - skip;
            if (len > bytes - done) len = bytes - done;
            struct claim_part *last = count ? &g_claim_parts[count - 1] : NULL;
            if (last && last->at + last->len == at) {
                last->len += len;
            } else {
                if (count == MAX_CLAIM_PARTS) return -EINVAL;
                g_claim_parts[count++] = (struct claim_part){.at = at, .len = len};
            }
            done += len;
        }
    }
    return count;
}

/* Claims the file at `path`, a path without links. Returns the number of parts or an error. */
static int take_claim(const char *path, uint64_t bytes) {
    struct stat st;
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return -errno;
    int count = fstat(fd, &st) == 0 ? 0 : -errno;
    if (count == 0 && (!S_ISREG(st.st_mode) || bytes == 0 || (uint64_t)st.st_size < bytes || has_journaled_data(fd)))
        count = -EINVAL;
    if (count == 0) count = leave_cache(fd);
    if (count == 0) count = find_parts(fd, bytes);
    close(fd);
    /* The desktop repeats a request without an answer. */
    if (count < 0 || find_claim(&st)) return count;
    if (g_claim_count == MAX_CLAIMS || strlen(path) >= sizeof(g_claims[0].path)) return -ENOSPC;
    struct claim *claim = &g_claims[g_claim_count++];
    claim->dev = st.st_dev;
    claim->ino = st.st_ino;
    strcpy(claim->path, path);
    return count;
}

static void leave_claim(const char *path) {
    for (int i = g_claim_count - 1; i >= 0; i--)
        if (strcmp(g_claims[i].path, path) == 0) g_claims[i] = g_claims[--g_claim_count];
}

#endif
