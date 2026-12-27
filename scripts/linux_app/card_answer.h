/* The display process prepares the card while the first program starts. It tells one thing about the
 * card to the programs: a file at a known path says that the card shares optimal images. The absence
 * of this file says no only after the file with the ending `.later` is gone. A start script that reads
 * `CRANOS_VENUS_OPAQUE_FD` waits for the answer. Any other program starts at once.
 *
 * `session.sh` has the same rules in `card_answer`. */
#ifndef CRANOS_CARD_ANSWER_H
#define CRANOS_CARD_ANSWER_H

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CARD_ANSWER "CRANOS_VENUS_OPAQUE_FD"

static inline int script_reads_card_answer(const char *path) {
    FILE *f = fopen(path, "re");
    if (!f) return 0;
    char *line = NULL;
    size_t room = 0;
    int found = 0;
    while (!found && getline(&line, &room, f) >= 0) found = strstr(line, CARD_ANSWER) != NULL;
    free(line);
    fclose(f);
    return found;
}

/* The script of a group starts the scripts of its members. */
static inline int program_reads_card_answer(const char *apps, const char *program) {
    char path[512];
    if (strcmp(program, "shared") != 0) {
        snprintf(path, sizeof(path), "%s/%s.sh", apps, program);
        return script_reads_card_answer(path);
    }
    DIR *dir = opendir(apps);
    if (!dir) return 0;
    int found = 0;
    for (struct dirent *entry; !found && (entry = readdir(dir));) {
        size_t len = strlen(entry->d_name);
        if (len < 4 || strcmp(entry->d_name + len - 3, ".sh") != 0) continue;
        int n = snprintf(path, sizeof(path), "%s/%s", apps, entry->d_name);
        found = n > 0 && (size_t)n < sizeof(path) && script_reads_card_answer(path);
    }
    closedir(dir);
    return found;
}

/* The process of the new program calls this before its `exec`. A card that never answers does not hold
 * the program forever. */
static inline void wait_for_card_answer(const char *apps, const char *program, const char *opaque, int limit_ms) {
    if (!program_reads_card_answer(apps, program)) return;
    char later[512];
    snprintf(later, sizeof(later), "%s.later", opaque);
    for (int ms = 0; ms < limit_ms && access(later, F_OK) == 0; ms++) {
        struct timespec one = {0, 1000000};
        nanosleep(&one, NULL);
    }
    if (access(opaque, F_OK) == 0) setenv(CARD_ANSWER, "1", 1);
}

#endif
