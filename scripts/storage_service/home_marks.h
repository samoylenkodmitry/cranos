/*
 * Marks of saved programs.
 *
 * A closed program can continue from its memory only when nobody changed its home folder since then.
 * The desktop gives such a memory a random number. This list holds the number and the folder. The
 * first change in the folder removes the entry, and a number that is not on the list is worthless.
 *
 * A mark has two steps. It starts as a watch while the program still ends: the program itself may
 * write its last files, everybody else removes the watch. Then the program stands still and the
 * watch becomes a kept mark. From there on every change removes it.
 *
 * Another system can mount the volume between two starts of CranOS. No service watched the home then, so
 * the mark is open until the sum over the home proves it. See home_sum.h.
 *
 * This file has no system calls, so its test runs everywhere.
 */
#ifndef CRANOS_HOME_MARKS_H
#define CRANOS_HOME_MARKS_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MAX_MARKS 32
#define MARK_PATH 640
/* An ext4 file system with blocks of 4 KiB takes less than 4 KiB for the attributes of a folder. */
#define MARKS_TEXT 3072

/* A home below more folders than this gets no mark on NTFS. A change below more folders removes all
 * marks of its volume. */
#define MAX_WAY 64

/* The numbers of an entry and of the folders around it, up to the root of the volume. */
struct way {
    int count;
    uint64_t number[MAX_WAY];
};

/* Changes with each mount for writing and with each check of the file system. */
struct mount_stamp {
    uint64_t mounted;
    uint32_t checked;
    uint32_t mounts;
};

/* The states of a mark. Watched: the program still ends. Kept: nobody changed the home. Open: only the sum
 * can tell it. */
enum { MARK_WATCHED = 0, MARK_KEPT = 1, MARK_OPEN = 2 };

struct mark {
    uint64_t number;
    /* The sum over the home at the close. 0: nobody made it yet. */
    uint64_t sum;
    /* An entry of the home cannot be read, so it has no sum. */
    int no_sum;
    int part;
    int kept;
    /* The guest of the program. 0 is the desktop, which never owns a watch. */
    uint16_t owner;
    char folder[MARK_PATH];
    /* Only for a mark on NTFS, see `drop_on_way`. */
    struct way way;
};

/* The oldest mark is the first one. */
struct marks {
    int count;
    struct mark list[MAX_MARKS];
    /* The last numbers whose home changed. A number that is on no list says nothing about a change. */
    uint64_t changed[MAX_MARKS];
    unsigned changed_count;
};

/* True when `path` is `folder` or something in it. */
static inline int is_within(const char *path, const char *folder) {
    size_t len = strlen(folder);
    return strncmp(path, folder, len) == 0 && (path[len] == '\0' || path[len] == '/');
}

/* Returns the volume of a kept mark as a bit, because the disk still knows this mark. */
static inline unsigned remove_mark(struct marks *m, int i) {
    unsigned part = m->list[i].kept ? 1U << m->list[i].part : 0;
    m->count--;
    memmove(&m->list[i], &m->list[i + 1], (size_t)(m->count - i) * sizeof(m->list[0]));
    return part;
}

static inline unsigned remove_changed(struct marks *m, int i) {
    m->changed[m->changed_count++ % MAX_MARKS] = m->list[i].number;
    return remove_mark(m, i);
}

static inline int has_changed(const struct marks *m, uint64_t number) {
    for (int i = 0; i < MAX_MARKS; i++)
        if (number != 0 && m->changed[i] == number) return 1;
    return 0;
}

/* `path` changes. A folder that gets another name takes the homes in it along. The result has a bit
 * for each volume with a lost mark. */
static inline unsigned drop_changed(struct marks *m, const char *path, int renamed, uint16_t origin) {
    unsigned parts = 0;
    for (int i = m->count - 1; i >= 0; i--) {
        const struct mark *mark = &m->list[i];
        if (!is_within(path, mark->folder) && !(renamed && is_within(mark->folder, path))) continue;
        if (!mark->kept && origin != 0 && mark->owner == origin) continue;
        parts |= remove_changed(m, i);
    }
    return parts;
}

static inline int is_on_way(const struct way *way, uint64_t number) {
    for (int i = 0; i < way->count; i++)
        if (way->number[i] == number) return 1;
    return 0;
}

/* NTFS finds a folder under other spellings too, so a path can miss a mark there. The number of a folder
 * is always the same. `changed` starts with the changed entry, or with 0 for a new one. The rest is the
 * same as in `drop_changed`. */
static inline unsigned drop_on_way(struct marks *m, int part, const struct way *changed, int renamed,
                                   uint16_t origin) {
    unsigned parts = 0;
    for (int i = m->count - 1; i >= 0; i--) {
        const struct mark *mark = &m->list[i];
        if (mark->part != part) continue;
        if (!is_on_way(changed, mark->way.number[0]) && !(renamed && is_on_way(&mark->way, changed->number[0])))
            continue;
        if (!mark->kept && origin != 0 && mark->owner == origin) continue;
        parts |= remove_changed(m, i);
    }
    return parts;
}

/* `part` -1 means every volume. */
static inline unsigned drop_part(struct marks *m, int part) {
    unsigned parts = 0;
    for (int i = m->count - 1; i >= 0; i--)
        if (part < 0 || m->list[i].part == part) parts |= remove_mark(m, i);
    return parts;
}

static inline struct mark *find_mark(struct marks *m, uint64_t number) {
    for (int i = 0; i < m->count; i++)
        if (m->list[i].number == number) return &m->list[i];
    return NULL;
}

static inline unsigned forget_mark(struct marks *m, uint64_t number) {
    struct mark *mark = find_mark(m, number);
    return mark ? remove_mark(m, (int)(mark - m->list)) : 0;
}

/* A watch replaces an earlier watch of the same guest. A full list loses its oldest entry. The
 * result has the bits of `drop_changed`, or -1 for an entry that the list cannot hold. */
static inline int watch_folder(struct marks *m, int part, const char *folder, uint64_t number, uint16_t owner) {
    if (number == 0 || owner == 0 || strlen(folder) >= MARK_PATH || strchr(folder, '\n')) return -1;
    for (int i = m->count - 1; i >= 0; i--)
        if (!m->list[i].kept && m->list[i].owner == owner) remove_mark(m, i);
    unsigned parts = forget_mark(m, number);
    if (m->count == MAX_MARKS) parts |= remove_mark(m, 0);
    struct mark *mark = &m->list[m->count++];
    *mark = (struct mark){.number = number, .part = part, .owner = owner};
    strcpy(mark->folder, folder);
    return (int)parts;
}

/* The mark whose sum comes next: the wanted one, then an open one, then a kept one without a sum. The program
 * that a person used last comes first, because its mark is the newest one. */
static inline struct mark *next_for_sum(struct marks *m, uint64_t wanted) {
    struct mark *best = NULL;
    for (int i = 0; i < m->count; i++) {
        struct mark *mark = &m->list[i];
        if (mark->no_sum || !(mark->kept == MARK_OPEN || (mark->kept == MARK_KEPT && mark->sum == 0))) continue;
        if (mark->number == wanted) return mark;
        if (!best || mark->kept == MARK_OPEN || best->kept == MARK_KEPT) best = mark;
    }
    return best;
}

/* The sum over the home of this mark is ready, or `error` tells that an entry cannot be read. Returns the
 * bits of `drop_changed` when the mark goes. */
static inline unsigned take_sum(struct marks *m, struct mark *mark, uint64_t sum, int error) {
    int i = (int)(mark - m->list);
    if (mark->kept == MARK_KEPT) {
        mark->no_sum = error || sum == 0;
        mark->sum = error ? 0 : sum;
        return 0;
    }
    if (error) return remove_mark(m, i);
    if (mark->sum != sum) return remove_changed(m, i);
    mark->kept = MARK_KEPT;
    return 0;
}

/* Writes the marks of one volume as text. `root` is the path of the volume. Too many marks lose the oldest
 * one. Returns the length, or 0 without a mark.
 *
 * The first part has the marks that count without a sum while nobody else mounts the volume. A service from
 * before the sums reads only this part. After the line `sums` come the numbers with their sums. An open
 * mark has its folder there. */
static inline size_t marks_to_text(struct marks *m, int part, const char *root, const struct mount_stamp *stamp,
                                   char text[MARKS_TEXT]) {
    for (;;) {
        size_t len = (size_t)snprintf(text, MARKS_TEXT, "1 %" PRIu64 " %" PRIu32 " %" PRIu32 "\n",
                                      stamp->mounted, stamp->checked, stamp->mounts);
        int first = -1;
        for (int i = 0; i < m->count && len < MARKS_TEXT; i++) {
            const struct mark *mark = &m->list[i];
            if (mark->part != part || !mark->kept) continue;
            if (first < 0) first = i;
            if (mark->kept == MARK_KEPT)
                len += (size_t)snprintf(text + len, MARKS_TEXT - len, "%016" PRIx64 " %s\n", mark->number,
                                        mark->folder + strlen(root));
        }
        if (len < MARKS_TEXT) len += (size_t)snprintf(text + len, MARKS_TEXT - len, "sums\n");
        for (int i = 0; i < m->count && len < MARKS_TEXT; i++) {
            const struct mark *mark = &m->list[i];
            if (mark->part != part || !mark->kept || mark->sum == 0) continue;
            int open = mark->kept == MARK_OPEN;
            len += (size_t)snprintf(text + len, MARKS_TEXT - len, "%016" PRIx64 " %016" PRIx64 "%s%s\n",
                                    mark->number, mark->sum, open ? " " : "",
                                    open ? mark->folder + strlen(root) : "");
        }
        if (first < 0) return 0;
        if (len < MARKS_TEXT) return len;
        remove_mark(m, first);
    }
}

/* Reads 16 digits. */
static inline int read_number(const char *text, uint64_t *number) {
    return strspn(text, "0123456789abcdef") == 16 && sscanf(text, "%16" SCNx64, number) == 1;
}

/* Reads the marks of a volume. `before` is its stamp from before this mount, or NULL when the volume has
 * none. Another stamp in the text means that somebody else mounted the volume for writing. A mark with a sum
 * is open then, and a mark without one is gone. `clean`: the last system wrote everything before it left.
 * Another system that lost its power can leave new data with an old change time, so then no mark counts. */
static inline void marks_from_text(struct marks *m, int part, const char *root, const struct mount_stamp *before,
                                   int clean, char *text) {
    struct mount_stamp was;
    int len = 0, in_sums = 0, old = m->count;
    if (sscanf(text, "1 %" SCNu64 " %" SCNu32 " %" SCNu32 "%n", &was.mounted, &was.checked, &was.mounts, &len) != 3
        || text[len] != '\n')
        return;
    int same = before && was.mounted == before->mounted && was.checked == before->checked
        && was.mounts == before->mounts;
    if (!same && !clean) return;
    char *line = text + len + 1;
    for (char *end; (end = strchr(line, '\n')) != NULL; line = end + 1) {
        *end = '\0';
        if (!in_sums && strcmp(line, "sums") == 0) {
            in_sums = 1;
            continue;
        }
        uint64_t number = 0, sum = 0;
        if (!read_number(line, &number) || number == 0 || line[16] != ' ') break;
        const char *folder = line + 17;
        if (in_sums) {
            if (!read_number(folder, &sum) || sum == 0 || (folder[16] != ' ' && folder[16] != '\0')) break;
            if (folder[16] == '\0') {
                struct mark *mark = find_mark(m, number);
                if (mark && mark->part == part) mark->sum = sum;
                continue;
            }
            folder += 17;
        }
        if (m->count == MAX_MARKS || find_mark(m, number)) continue;
        struct mark *mark = &m->list[m->count];
        *mark = (struct mark){.number = number, .sum = sum, .part = part,
                              .kept = same && !in_sums ? MARK_KEPT : MARK_OPEN};
        int size = snprintf(mark->folder, MARK_PATH, "%s%s", root, folder);
        if (size < MARK_PATH) m->count++;
    }
    for (int i = m->count - 1; i >= old; i--)
        if (m->list[i].kept == MARK_OPEN && m->list[i].sum == 0) (void)remove_mark(m, i);
}

#endif
