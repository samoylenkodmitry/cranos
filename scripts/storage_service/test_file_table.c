/* Checks which blocks of an NTFS disk the service asks for before it lists a folder. */
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <sys/ioctl.h>
#include <sys/stat.h>

static int blocks_of(int fd, unsigned long request, ...);
static int wants(int fd, off_t at, off_t length, int advice);
#define ioctl blocks_of
#define posix_fadvise wants
#include "file_table.h"
#undef ioctl
#undef posix_fadvise

enum { KIB = 1024, MIB = 1024 * KIB, FILES = 300 };

/* The table lies in two parts of the disk, and the index of the folder has two parts too. */
static const struct table_extent TABLE[] = {{0, 16 * KIB, 4 * MIB}, {4 * MIB, 64 * MIB, 28 * MIB}};
static const struct table_extent INDEX[] = {{0, 10 * MIB, 4 * KIB}, {4 * KIB, 12 * MIB, 8 * KIB}};
static struct { uint64_t at, length; } asked[4096];
static int asks, broken;

static int blocks_of(int fd, unsigned long request, ...) {
    va_list args;
    va_start(args, request);
    struct fiemap *map = va_arg(args, struct fiemap *);
    va_end(args);
    struct stat st;
    assert(request == FS_IOC_FIEMAP && fstat(fd, &st) == 0);
    if (broken) return -1;
    const struct table_extent *list = S_ISDIR(st.st_mode) ? INDEX : TABLE;
    /* One extent for each call, so the caller has to ask again. */
    for (int i = 0; i < 2; i++) {
        if (list[i].at < map->fm_start) continue;
        map->fm_mapped_extents = 1;
        map->fm_extents[0] = (struct fiemap_extent){.fe_logical = list[i].at, .fe_physical = list[i].place,
                                                    .fe_length = list[i].length, .fe_flags = i ? FIEMAP_EXTENT_LAST : 0};
        return 0;
    }
    return 0;
}

static int wants(int fd, off_t at, off_t length, int advice) {
    assert(fd >= 0 && advice == POSIX_FADV_WILLNEED && length > 0 && (uint64_t)length <= TABLE_PART);
    assert(asks < 4096);
    asked[asks].at = (uint64_t)at, asked[asks++].length = (uint64_t)length;
    return 0;
}

static int is_asked(uint64_t at, uint64_t length) {
    for (int i = 0; i < asks; i++)
        if (at >= asked[i].at && at + length <= asked[i].at + asked[i].length) return 1;
    return 0;
}

/* The records of a home are far from each other. The last ones lie in the second part of the table. */
static uint64_t number(int file) {
    return 64 + (uint64_t)file * 97;
}

static void put(uint8_t *block, int first, int count) {
    uint32_t at = 0x28;
    memcpy(block, "INDX", 4);
    memcpy(block + 0x18, &(uint32_t){0x28 - 0x18}, 4);
    for (int i = 0; i < count; i++, at += 0x60) {
        /* The upper bytes count how often the record had another file before. */
        uint64_t reference = number((first + i) * 7 % FILES) | 5ULL << 48;
        memcpy(block + at, &reference, 8), memcpy(block + at + 8, &(uint16_t){0x60}, 2);
    }
    memcpy(block + at + 8, &(uint16_t){0x18}, 2), memcpy(block + at + 12, &(uint16_t){2}, 2);
    memcpy(block + 0x1C, &(uint32_t){at + 0x18 - 0x18}, 4);
}

int main(void) {
    static uint8_t block[4 * KIB];
    uint8_t boot[512] = {[3] = 'N', 'T', 'F', 'S', ' ', ' ', ' ', ' ', [11] = 0, 2, 8, [0x40] = 0xF6, [0x44] = 1};
    assert(unit_size(boot, 0x40) == 1024 && unit_size(boot, 0x44) == 4096);
    boot[13] = 0xF4; /* Clusters of 2 MiB. */
    assert(unit_size(boot, 0x40) == 1024 && unit_size(boot, 0x44) == 0);
    boot[13] = 8;

    assert((mkdir("volume", 0755) == 0 || errno == EEXIST) && (mkdir("volume/home", 0755) == 0 || errno == EEXIST));
    int mft = open("volume/$MFT", O_WRONLY | O_CREAT, 0644);
    int disk = open("disk", O_RDWR | O_CREAT | O_TRUNC, 0644);
    int home = open("volume/home", O_RDONLY | O_DIRECTORY);
    assert(mft >= 0 && disk >= 0 && home >= 0 && ftruncate(disk, 96 * MIB) == 0);
    assert(pwrite(disk, boot, sizeof(boot), 0) == (ssize_t)sizeof(boot));

    struct file_table table;
    table_open(&table, "disk", "volume");
    assert(table.disk >= 0 && table.count == 2 && table.record == 1024 && table.block == 4096);
    const uint64_t places[] = {10 * MIB, 12 * MIB, 12 * MIB + 4 * KIB};
    int file = 0;
    for (int i = 0; i < 3; i++) {
        /* A block holds up to 41 names here, so three blocks have the first 123 files. */
        memset(block, 0, sizeof(block));
        put(block, file, 41);
        file += 41;
        assert(pwrite(disk, block, sizeof(block), (off_t)places[i]) == (ssize_t)sizeof(block));
    }
    find_records(&table, home);
    assert(is_asked(10 * MIB, 4 * KIB) && is_asked(12 * MIB, 8 * KIB));
    int parts = 0;
    for (int before = asks; read_records(&table); before = asks, parts++) {
        uint64_t bytes = 0;
        for (int i = before; i < asks; i++) bytes += asked[i].length;
        assert(bytes > 0 && bytes <= TABLE_BYTES + 1024 && asks - before <= TABLE_RANGES * 2);
    }
    assert(parts > 1 && !read_records(&table));
    int second = 0;
    for (int i = 0; i < file; i++) {
        uint64_t at = number(i * 7 % FILES) * 1024;
        const struct table_extent *part = &TABLE[at >= TABLE[1].at];
        second += part == &TABLE[1];
        assert(is_asked(part->place + at - part->at, 1024));
    }
    assert(second > 0 && second < file);

    /* The block can have anything after a fault. The numbers stay a hint. */
    uint64_t list[4 * KIB / 16 + 1];
    for (int i = 0; i < 200000; i++) {
        for (size_t at = 4; at < sizeof(block); at += 2) block[at] = (uint8_t)(rand() >> 7) & (at < 0x20 ? 0x1F : 0xFF);
        assert(numbers_in_block(block, sizeof(block), list, 0) <= sizeof(block) / 16);
    }
    table_close(&table);
    assert(table.disk == -1 && !table.extents);

    /* Without the table there is no read ahead, and nothing else changes. */
    broken = 1;
    table_open(&table, "disk", "volume");
    assert(table.disk == -1);
    asks = 0;
    find_records(&table, home);
    assert(asks == 0 && !read_records(&table));
    printf("PASS the disk reads the records of a folder in large parts\n");
    return 0;
}
