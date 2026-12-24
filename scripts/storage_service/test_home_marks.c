/* Checks which changes remove the mark of a saved program. */
#include <assert.h>
#include <stdlib.h>
#include "home_marks.h"

#define ROOT "/srv/parts/vol0"
#define HOME ROOT "/homes/app"
#define OTHER ROOT "/homes/app2"

static struct marks m;

static void keep(uint64_t number, const char *folder, uint16_t owner) {
    assert(watch_folder(&m, 0, folder, number, owner) >= 0);
    find_mark(&m, number)->kept = MARK_KEPT;
}

/* A new list with one kept mark. True when the change removes it. */
static int loses(const char *path, int renamed, uint16_t origin) {
    m = (struct marks){0};
    keep(7, HOME, 3);
    unsigned parts = drop_changed(&m, path, renamed, origin);
    assert((parts != 0) == (find_mark(&m, 7) == NULL) && (parts != 0) == has_changed(&m, 7));
    return parts != 0;
}

int main(void) {
    /* A change in the home, by the desktop, by another guest and by the program itself. */
    for (uint16_t origin = 0; origin < 5; origin++) {
        assert(loses(HOME, 0, origin) && loses(HOME "/a/b", 0, origin));
        assert(!loses(OTHER "/a", 0, origin) && !loses(ROOT "/homes", 0, origin));
        assert(!loses(ROOT "/homes/ap", 1, origin) && !loses(ROOT, 0, origin));
    }
    /* A new name for a folder above moves the home. */
    assert(loses(ROOT "/homes", 1, 0) && loses(HOME "/a", 1, 0) && !loses(OTHER, 1, 0));

    /* While the program ends, only its own changes are fine. */
    m.count = 0;
    assert(watch_folder(&m, 0, HOME, 1, 3) == 0);
    assert(drop_changed(&m, HOME "/a", 0, 3) == 0 && find_mark(&m, 1));
    /* The disk never knew this mark, so there is nothing to save. */
    assert(drop_changed(&m, HOME "/a", 0, 4) == 0 && !find_mark(&m, 1));
    assert(watch_folder(&m, 0, HOME, 2, 3) == 0 && drop_changed(&m, HOME "/a", 0, 0) == 0 && m.count == 0);

    /* Two programs with one folder. Without a change both marks stay, and one change removes both. */
    keep(1, HOME, 3);
    keep(2, HOME, 4);
    assert(find_mark(&m, 1) && find_mark(&m, 2));
    assert(drop_changed(&m, HOME "/a", 0, 4) == 1 && m.count == 0);
    /* The second program writes while it ends. The mark of the first one goes. */
    keep(1, HOME, 3);
    assert(watch_folder(&m, 0, HOME, 2, 4) == 0 && drop_changed(&m, HOME "/a", 0, 4) == 1);
    assert(!find_mark(&m, 1) && find_mark(&m, 2));

    /* A second close of the same guest needs one entry. */
    assert(watch_folder(&m, 0, HOME, 3, 4) == 0 && m.count == 1 && find_mark(&m, 3));
    assert(forget_mark(&m, 3) == 0 && forget_mark(&m, 3) == 0 && m.count == 0 && !has_changed(&m, 3));
    assert(watch_folder(&m, 0, HOME, 0, 4) < 0 && watch_folder(&m, 0, HOME, 1, 0) < 0);
    assert(watch_folder(&m, 0, HOME "/a\nb", 1, 4) < 0 && m.count == 0);

    /* On NTFS the numbers of the folders tell the place: 5 is the root, 50 the homes and 51 this home. */
    for (int kept = 0; kept < 2; kept++) {
        const struct { struct way way; int renamed, loses; } changes[] = {
            {{4, {0, 51, 50, 5}}, 0, 1}, {{5, {9, 60, 51, 50, 5}}, 0, 1}, {{3, {51, 50, 5}}, 0, 1},
            {{3, {52, 50, 5}}, 1, 0}, {{2, {50, 5}}, 0, 0}, {{2, {50, 5}}, 1, 1}, {{3, {0, 50, 5}}, 1, 0},
        };
        for (size_t i = 0; i < sizeof(changes) / sizeof(changes[0]); i++) {
            for (uint16_t origin = 0; origin < 5; origin++) {
                m.count = 0;
                assert(watch_folder(&m, 0, HOME, 7, 3) == 0);
                m.list[0].way = (struct way){3, {51, 50, 5}};
                m.list[0].kept = kept;
                (void)drop_on_way(&m, 1, &changes[i].way, changes[i].renamed, origin);
                assert(m.count == 1);
                (void)drop_on_way(&m, 0, &changes[i].way, changes[i].renamed, origin);
                assert(m.count == !(changes[i].loses && (kept || origin != 3)));
            }
        }
    }
    m.count = 0;

    /* A full list loses the oldest mark, and the disk has to know it. */
    for (int i = 1; i <= MAX_MARKS; i++) keep((uint64_t)i, HOME, 3);
    assert(watch_folder(&m, 0, HOME, 100, 3) == 1);
    assert(m.count == MAX_MARKS && !find_mark(&m, 1) && find_mark(&m, 2) && find_mark(&m, 100));

    /* A file with a second name outside the home: everything on this volume goes. */
    m.list[5].part = 1;
    assert(drop_part(&m, 0) == 1 && m.count == 1 && drop_part(&m, -1) == 2 && m.count == 0);

    /* The text keeps the kept marks of one volume. */
    char text[MARKS_TEXT];
    const struct mount_stamp now = {1u << 31, 5, 9};
    assert(marks_to_text(&m, 0, ROOT, &now, text) == 0);
    keep(1, HOME, 3);
    keep(UINT64_MAX, HOME " with space", 3);
    keep(3, "/srv/parts/vol1/x", 3);
    m.list[2].part = 1;
    assert(watch_folder(&m, 0, HOME, 4, 3) == 0);
    size_t len = marks_to_text(&m, 0, ROOT, &now, text);
    assert(len == strlen(text) && !strstr(text, "/srv") && !strstr(text, "vol1"));
    char copy[MARKS_TEXT];
    m.count = 0;
    marks_from_text(&m, 2, "/new", &now, 0, strcpy(copy, text));
    assert(m.count == 2 && find_mark(&m, 1)->part == 2 && find_mark(&m, 1)->kept);
    assert(strcmp(find_mark(&m, 1)->folder, "/new/homes/app") == 0);
    assert(strcmp(find_mark(&m, UINT64_MAX)->folder, "/new/homes/app with space") == 0);
    assert(drop_changed(&m, "/new/homes/app/a", 0, 3) == 4);

    /* Another system mounted the volume or checked it. */
    const struct mount_stamp others[] = {{(1u << 31) + 1, 5, 9}, {1u << 31, 6, 9}, {1u << 31, 5, 10}};
    for (int i = 0; i < 3; i++) {
        m.count = 0;
        marks_from_text(&m, 0, ROOT, &others[i], 1, strcpy(copy, text));
        assert(m.count == 0);
    }

    /* A text that is cut or damaged gives no wrong mark. */
    for (size_t cut = 0; cut < len; cut++) {
        m.count = 0;
        memcpy(copy, text, cut);
        copy[cut] = '\0';
        marks_from_text(&m, 0, ROOT, &now, 1, copy);
        for (int i = 0; i < m.count; i++)
            assert(m.list[i].number == (i ? UINT64_MAX : 1) && is_within(m.list[i].folder, ROOT "/homes"));
        assert(m.count <= 2);
    }

    /* The sums. After another system the marks with a sum are open, and the others are gone. */
    m = (struct marks){0};
    keep(1, HOME, 3);
    keep(2, HOME, 3);
    keep(3, OTHER, 3);
    m.list[0].sum = 0x11;
    m.list[2].sum = UINT64_MAX;
    len = marks_to_text(&m, 0, ROOT, &now, text);
    assert(len == strlen(text));
    /* A service from before the sums reads the lines up to this one. */
    assert(strstr(text, "\n0000000000000003 /homes/app2\nsums\n0000000000000001 0000000000000011\n"));
    for (int i = -1; i < 3; i++) {
        const struct mount_stamp *before = i < 0 ? NULL : &others[i];
        m.count = 0;
        marks_from_text(&m, 0, ROOT, before, 0, strcpy(copy, text));
        assert(m.count == 0);
        marks_from_text(&m, 0, ROOT, before, 1, strcpy(copy, text));
        assert(m.count == 2 && !find_mark(&m, 2));
        assert(find_mark(&m, 1)->kept == MARK_OPEN && find_mark(&m, 1)->sum == 0x11);
        assert(find_mark(&m, 3)->kept == MARK_OPEN && strcmp(find_mark(&m, 3)->folder, OTHER) == 0);
    }
    /* The next start comes before the proof. The marks stay open, also with the same stamp. */
    len = marks_to_text(&m, 0, ROOT, &now, text);
    assert(strstr(text, "9\nsums\n0000000000000001 0000000000000011 /homes/app\n"));
    for (int clean = 0; clean < 2; clean++) {
        m.count = 0;
        marks_from_text(&m, 0, ROOT, &now, clean, strcpy(copy, text));
        assert(m.count == 2 && m.list[0].kept == MARK_OPEN && m.list[1].kept == MARK_OPEN);
    }
    for (size_t cut = 0; cut < len; cut++) {
        m.count = 0;
        memcpy(copy, text, cut);
        copy[cut] = '\0';
        marks_from_text(&m, 0, ROOT, &now, 1, copy);
        for (int i = 0; i < m.count; i++)
            assert(m.list[i].number == (i ? 3 : 1) && m.list[i].sum == (i ? UINT64_MAX : 0x11)
                   && strcmp(m.list[i].folder, i ? OTHER : HOME) == 0);
    }

    /* The program of a person comes first, then the open marks, the newest one first. */
    m.count = 0;
    marks_from_text(&m, 0, ROOT, &now, 1, strcpy(copy, text));
    keep(4, HOME, 3);
    keep(5, HOME, 3);
    assert(watch_folder(&m, 0, HOME, 6, 3) == 0);
    assert(next_for_sum(&m, 0)->number == 3 && next_for_sum(&m, 1)->number == 1 && next_for_sum(&m, 4)->number == 4);
    assert(take_sum(&m, find_mark(&m, 3), 0x11, 0) == 1 && !find_mark(&m, 3) && has_changed(&m, 3));
    assert(next_for_sum(&m, 0)->number == 1);
    assert(take_sum(&m, find_mark(&m, 1), 0x11, 0) == 0 && find_mark(&m, 1)->kept == MARK_KEPT);
    /* A home that nobody can read has no sum, and the work on it ends. */
    assert(next_for_sum(&m, 0)->number == 5 && take_sum(&m, find_mark(&m, 5), 9, -13) == 0);
    assert(find_mark(&m, 5)->sum == 0 && next_for_sum(&m, 5)->number == 4);
    assert(take_sum(&m, find_mark(&m, 4), 0x44, 0) == 0 && find_mark(&m, 4)->sum == 0x44 && !next_for_sum(&m, 0));
    find_mark(&m, 1)->kept = MARK_OPEN;
    assert(take_sum(&m, find_mark(&m, 1), 0x11, -13) == 1 && !find_mark(&m, 1) && !has_changed(&m, 1));
    /* A change removes an open mark too. */
    find_mark(&m, 4)->kept = MARK_OPEN;
    assert(drop_changed(&m, HOME "/a", 0, 3) == 1 && !find_mark(&m, 4) && has_changed(&m, 4));

    /* Long paths: the oldest marks go until the text fits. */
    char folder[MARK_PATH];
    memset(folder, 'x', sizeof(folder));
    memcpy(folder, ROOT "/", strlen(ROOT) + 1);
    folder[500] = '\0';
    m.count = 0;
    for (int i = 1; i <= 12; i++) keep((uint64_t)i, folder, 3);
    len = marks_to_text(&m, 0, ROOT, &now, text);
    assert(len > 0 && len < MARKS_TEXT && len == strlen(text) && m.count == 6);
    assert(!find_mark(&m, 6) && find_mark(&m, 7) && find_mark(&m, 12));

    printf("PASS the marks of saved programs\n");
    return 0;
}
