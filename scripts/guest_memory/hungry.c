/* Fill the memory of a guest and check each page of it.
 *
 * anon MIB [REST]   the processor writes MIB of memory
 * file PATH [REST]  the disk writes a file into the page cache. `make` below writes such a file.
 * make PATH MIB     runs on the host
 *
 * Each page holds its number at each 512 bytes, so a lost or foreign sector shows. The program ends with 0 when all
 * pages are right. REST: the program keeps the memory for this number of seconds after that. */
#define _GNU_SOURCE
#include <err.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define PAGE 4096
#define STEP (512 / sizeof(uint64_t))

static uint64_t mark(size_t page, size_t at) {
    return (page << 12 | at) * 0x9E3779B97F4A7C15ULL + 1;
}

static void fill(uint64_t *words, size_t page) {
    for (size_t at = 0; at < PAGE / sizeof(*words); at += STEP) words[at] = mark(page, at);
}

static size_t count_wrong(const uint64_t *memory, size_t pages) {
    size_t wrong = 0;
    for (size_t page = 0; page < pages; page++) {
        const uint64_t *words = memory + page * (PAGE / sizeof(*words));
        for (size_t at = 0; at < PAGE / sizeof(*words); at += STEP) wrong += words[at] != mark(page, at);
    }
    return wrong;
}

int main(int argc, char **argv) {
    if (argc < 3) errx(2, "anon MIB, file PATH or make PATH MIB");
    if (!strcmp(argv[1], "make")) {
        static uint64_t words[PAGE / sizeof(uint64_t)];
        FILE *out = fopen(argv[2], "w");
        if (!out) err(1, "%s", argv[2]);
        for (size_t page = 0; page < strtoul(argv[3], NULL, 10) << 8; page++) {
            fill(words, page);
            if (fwrite(words, PAGE, 1, out) != 1) err(1, "%s", argv[2]);
        }
        return fclose(out) != 0;
    }
    uint64_t *memory;
    size_t pages;
    if (!strcmp(argv[1], "anon")) {
        pages = strtoul(argv[2], NULL, 10) << 8;
        memory = mmap(NULL, pages * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (memory == MAP_FAILED) err(1, "mmap");
        for (size_t page = 0; page < pages; page++) fill(memory + page * (PAGE / sizeof(*memory)), page);
    } else {
        int file = open(argv[2], O_RDONLY);
        struct stat about;
        if (file < 0 || fstat(file, &about)) err(1, "%s", argv[2]);
        pages = about.st_size / PAGE;
        memory = mmap(NULL, about.st_size, PROT_READ, MAP_SHARED, file, 0);
        if (memory == MAP_FAILED) err(1, "mmap");
    }
    /* The second look reads the pages that the first one left in the memory. */
    for (int look = 0; look < 2; look++) {
        size_t wrong = count_wrong(memory, pages);
        if (wrong) errx(1, "%zu of %zu pages have wrong sectors in look %d", wrong, pages, look);
    }
    if (argc > 3) sleep(strtoul(argv[3], NULL, 10));
    return 0;
}
