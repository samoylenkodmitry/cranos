/*
 * Reads the records of many NTFS files with few requests to the disk.
 *
 * NTFS keeps one record for each file in the table `$MFT`. Linux reads nothing ahead there. It even reads
 * the records one by one for a list of the names in a folder. So a walk over a home waits for the disk at
 * almost each file. This code takes the numbers of the records from the index of the folder and asks the
 * disk for many of them together. Other file systems of Linux read their tables ahead themselves.
 *
 * The work goes in parts, and each part waits for the disk. The disk and the desktop then have time for others.
 *
 * It only fills the cache of the disk, so a wrong number costs a read and changes no result.
 */
#ifndef CRANOS_FILE_TABLE_H
#define CRANOS_FILE_TABLE_H

#include <fcntl.h>
#include <limits.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

/* A gap up to this size costs less than one more request. */
#define TABLE_GAP 65536ULL
/* Linux reads at most this much ahead for one call. */
#define TABLE_PART 131072ULL
#define TABLE_EXTENTS 4096U
/* The index of a folder with about 30,000 names. The rest of a larger folder comes one by one. */
#define TABLE_INDEX (4U << 20)
/* The limits of one part. */
#define TABLE_BYTES (1ULL << 20)
#define TABLE_RANGES 32

struct table_extent {
    uint64_t at, place, length;
};

struct file_table {
    /* The disk with the volume, or -1 when nobody can read ahead. */
    int disk;
    uint32_t record, block;
    struct table_extent *extents;
    size_t count;
    /* The records of the next folder in the order of their places. */
    uint64_t *files;
    size_t file_count, file_at;
};

/* Finds the blocks of an open file or folder. Returns their number, and the caller frees the list. */
static inline size_t extents_of(int fd, struct table_extent **list) {
    struct {
        struct fiemap head;
        struct fiemap_extent list[64];
    } map;
    size_t count = 0;
    uint64_t at = 0;
    *list = NULL;
    for (int last = 0; !last && count < TABLE_EXTENTS;) {
        memset(&map, 0, sizeof(map));
        map.head.fm_start = at;
        map.head.fm_length = FIEMAP_MAX_OFFSET - at;
        map.head.fm_extent_count = 64;
        if (ioctl(fd, FS_IOC_FIEMAP, &map) != 0 || map.head.fm_mapped_extents == 0) break;
        struct table_extent *more = realloc(*list, (count + map.head.fm_mapped_extents) * sizeof(**list));
        if (!more) break;
        *list = more;
        for (uint32_t i = 0; i < map.head.fm_mapped_extents; i++) {
            const struct fiemap_extent *found = &map.list[i];
            last = last || (found->fe_flags & FIEMAP_EXTENT_LAST);
            at = found->fe_logical + found->fe_length;
            if (found->fe_flags & (FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_ENCODED | FIEMAP_EXTENT_DATA_INLINE)) continue;
            more[count++] = (struct table_extent){found->fe_logical, found->fe_physical, found->fe_length};
        }
    }
    return count;
}

static inline void table_close(struct file_table *table) {
    if (table->disk >= 0) close(table->disk);
    free(table->extents);
    free(table->files);
    *table = (struct file_table){.disk = -1};
}

/* The size of one record or of one block of an index from the first sector of the volume, or 0. `at` is the
 * place of its byte in the sector. */
static inline uint32_t unit_size(const uint8_t *boot, int at) {
    uint32_t sector = boot[11] | (uint32_t)boot[12] << 8;
    /* A value above 128 is a negative power of two in sectors, for large clusters. */
    uint32_t cluster = boot[13] > 128 ? sector << (256 - boot[13]) : sector * boot[13];
    int8_t size = (int8_t)boot[at];
    uint32_t bytes = size > 0 ? (uint32_t)size * cluster : -size < 32 ? 1U << -size : 0;
    return memcmp(boot + 3, "NTFS    ", 8) == 0 && bytes >= 512 && bytes <= 65536 ? bytes : 0;
}

/* `volume`: the path of the mounted volume on `device`. */
static inline void table_open(struct file_table *table, const char *device, const char *volume) {
    uint8_t boot[512];
    char path[PATH_MAX];
    *table = (struct file_table){.disk = open(device, O_RDONLY | O_CLOEXEC)};
    snprintf(path, sizeof(path), "%s/$MFT", volume);
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd >= 0) {
        table->count = extents_of(fd, &table->extents);
        close(fd);
    }
    if (table->disk < 0 || pread(table->disk, boot, sizeof(boot), 0) != (ssize_t)sizeof(boot)
        || (table->record = unit_size(boot, 0x40)) == 0 || (table->block = unit_size(boot, 0x44)) == 0
        || table->count == 0)
        table_close(table);
}

/* Asks for the bytes `from..to` of a file with these extents. Returns the place of the last byte, or 0. */
static inline uint64_t read_ahead(int disk, const struct table_extent *list, size_t count, uint64_t from, uint64_t to) {
    uint64_t end_place = 0;
    for (size_t i = 0; i < count; i++) {
        uint64_t end = list[i].at + list[i].length;
        uint64_t first = from > list[i].at ? from : list[i].at, last = to < end ? to : end;
        for (; first < last; first += TABLE_PART) {
            uint64_t part = last - first < TABLE_PART ? last - first : TABLE_PART;
            uint64_t place = list[i].place + (first - list[i].at);
            (void)posix_fadvise(disk, (off_t)place, (off_t)part, POSIX_FADV_WILLNEED);
            end_place = place + part - 1;
        }
    }
    return end_place;
}

static inline int table_order(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* Adds the numbers of the records in one block of an index. Returns the new count. */
static inline size_t numbers_in_block(const uint8_t *block, size_t size, uint64_t *list, size_t count) {
    uint32_t first, end;
    memcpy(&first, block + 0x18, 4), memcpy(&end, block + 0x1C, 4);
    if (memcmp(block, "INDX", 4) != 0 || first > size || end > size - 0x18) return count;
    for (size_t at = 0x18 + first; at + 16 <= 0x18 + end;) {
        uint64_t number;
        uint16_t length, flags;
        memcpy(&number, block + at, 8), memcpy(&length, block + at + 8, 2), memcpy(&flags, block + at + 12, 2);
        /* The last entry has no name. */
        if ((flags & 2) || length < 16) break;
        list[count++] = number & 0xFFFFFFFFFFFFULL;
        at += length;
    }
    return count;
}

/* Finds the records of the files in this folder. A small folder has no index blocks. */
static inline void find_records(struct file_table *table, int folder) {
    if (table->disk < 0) return;
    struct table_extent *list;
    size_t extents = extents_of(folder, &list), numbers = 0, bytes = 0;
    read_ahead(table->disk, list, extents, 0, TABLE_INDEX);
    for (size_t i = 0; i < extents; i++) bytes += list[i].length;
    if (bytes > TABLE_INDEX) bytes = TABLE_INDEX;
    /* The smallest entry has 16 bytes. */
    uint8_t *index = malloc(bytes + 1);
    uint64_t *files = malloc((bytes / 16 + 1) * sizeof(*files));
    size_t got = 0;
    for (size_t i = 0; index && files && i < extents && got < bytes; i++) {
        size_t part = list[i].length < bytes - got ? list[i].length : bytes - got;
        if (pread(table->disk, index + got, part, (off_t)list[i].place) != (ssize_t)part) break;
        got += part;
    }
    for (size_t at = 0; at + table->block <= got; at += table->block)
        numbers = numbers_in_block(index + at, table->block, files, numbers);
    if (numbers) qsort(files, numbers, sizeof(*files), table_order);
    free(index);
    free(list);
    free(table->files);
    table->files = files;
    table->file_count = numbers;
    table->file_at = 0;
}

/* Reads the next part of the records from `find_records` into the cache. Returns 0 without work. */
static inline int read_records(struct file_table *table) {
    uint64_t left = TABLE_BYTES, last = 0;
    if (table->file_at == table->file_count) return 0;
    for (int i = 0; i < TABLE_RANGES && left > TABLE_GAP && table->file_at < table->file_count; i++) {
        uint64_t from = table->files[table->file_at] * table->record, to = from;
        for (; table->file_at < table->file_count; table->file_at++) {
            uint64_t end = (table->files[table->file_at] + 1) * table->record;
            if (to > from && (end > to + TABLE_GAP || end - from > left)) break;
            to = end;
        }
        uint64_t place = read_ahead(table->disk, table->extents, table->count, from, to);
        if (place) last = place;
        left -= to - from < left ? to - from : left;
    }
    uint8_t byte;
    if (last && pread(table->disk, &byte, 1, (off_t)last) != 1) table->file_at = table->file_count;
    return 1;
}

#endif
