/* Drives the guest side of the open inbox with a host that this test plays. */
#include <assert.h>
#include <time.h>
static char notice_marker[64], notice_helper[64];
#define CRANOS_NOTICE_MARKER notice_marker
#define CRANOS_NOTICE_HELPER notice_helper
#include "start_items.h"

struct item {
    const char *name;
    const char *data;
    uint64_t total;
};

static struct item inbox[8];
static size_t first, count;
static uint64_t seen_caps;
static uint64_t chunk = 65536;

/* Answers like handle_open_inbox_poll() and handle_open_inbox_read() of the kernel. */
static uint64_t host(uint64_t op, uintptr_t ptr, uint64_t a, uint64_t b) {
    if (op == CRANOS_HC_INBOX_POLL) {
        seen_caps = b;
        if (first == count) return 0;
        const struct item *it = &inbox[first];
        size_t n = strlen(it->name);
        if (n >= a) return UINT64_MAX;
        memcpy((char *)ptr, it->name, n + 1);
        return it->total << 32 | n;
    }
    assert(op == CRANOS_HC_INBOX_READ);
    if (first == count) return UINT64_MAX;
    const struct item *it = &inbox[first];
    if (a == UINT64_MAX || it->total == CRANOS_INBOX_PATH || a >= it->total) {
        first++;
        return 0;
    }
    if (!it->data) return UINT64_MAX;
    uint64_t n = it->total - a;
    if (n > b) n = b;
    if (n > chunk) n = chunk;
    memcpy((char *)ptr, it->data + a, n);
    if (a + n >= it->total) first++;
    return n;
}

static void put(const char *name, const char *data, uint64_t total) {
    first = 0;
    count = 1;
    inbox[0] = (struct item){name, data, total};
}

static void refused(const char *name, const char *data, uint64_t total, const char *dir) {
    char out[CRANOS_INBOX_MAX_LINK + 1];
    put(name, data, total);
    if (cranos_inbox_take(host, 3, dir, out, sizeof(out))) {
        fprintf(stderr, "accepted %s\n", name);
        abort();
    }
    /* A refused item must not block the next one. */
    assert(first == count);
}

static int start(const char *dir, size_t items) {
    first = 0;
    count = items;
    return cranos_take_start_items(host, dir);
}

/* The start data of a program from a stored container. */
static void check_start_items(const char *dir) {
    static const char values[] = "CRANOS_WINE_EXE=/host/winapp/a b.exe\0CRANOS_WINE_ARGS=/k \"x=1\"\0CRANVR_OPENVR=steamvr";
    char path[128], text[8];
    assert(start(dir, 0) && seen_caps == CRANOS_INBOX_START);

    inbox[0] = (struct item){"a-b.txt", "hello", 5};
    inbox[1] = (struct item){"empty.txt", "", 0};
    inbox[2] = (struct item){"@start", values, sizeof(values)};
    chunk = 7;
    assert(start(dir, 3) && first == count);
    assert(!strcmp(getenv("CRANOS_WINE_EXE"), "/host/winapp/a b.exe"));
    assert(!strcmp(getenv("CRANOS_WINE_ARGS"), "/k \"x=1\""));
    assert(!strcmp(getenv("CRANVR_OPENVR"), "steamvr"));
    snprintf(path, sizeof(path), "%s/a-b.txt", dir);
    int fd = open(path, O_RDONLY);
    assert(fd >= 0 && read(fd, text, sizeof(text)) == 5 && !memcmp(text, "hello", 5) && close(fd) == 0);
    snprintf(path, sizeof(path), "%s/empty.txt", dir);
    assert(access(path, R_OK) == 0);

    /* The program must not start without one of its items. */
    inbox[0] = (struct item){"lost.txt", NULL, 5};
    assert(!start(dir, 1));
    inbox[0] = (struct item){"../x", "x", 1};
    assert(!start(dir, 1));
    static const struct item bad[] = {
        {"@start", "PATH=/tmp", 10},
        {"@start", "CRANOS_=x", 10},
        {"@start", "CRANOS_a=x", 11},
        {"@start", "CRANOS_A", 9},
        {"@start", "CRANOS_A=x", 10},
        {"@start", "", 0},
        {"@start", NULL, 10},
        {"@start", "x", CRANOS_START_MAX_VALUES + 1},
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        inbox[0] = bad[i];
        assert(!start(dir, 1));
    }
    unsetenv("CRANOS_A");
}

int main(void) {
    char dir[] = "/tmp/cranos-inbox-XXXXXX";
    assert(mkdtemp(dir));
    char open_dir[64], out[CRANOS_INBOX_MAX_LINK + 1], expected[128];
    snprintf(open_dir, sizeof(open_dir), "%s/open", dir);

    assert(!cranos_inbox_take(host, 3, open_dir, out, sizeof(out)));
    assert(seen_caps == 3);

    /* A grant is a path. Nothing is copied. */
    put("/grants/7/My letter (2).odt", NULL, CRANOS_INBOX_PATH);
    assert(cranos_inbox_take(host, 3, open_dir, out, sizeof(out)));
    assert(!strcmp(out, "/grants/7/My letter (2).odt") && first == count);
    refused("/grants/7/a/b", NULL, CRANOS_INBOX_PATH, open_dir);
    refused("/grants/x/b", NULL, CRANOS_INBOX_PATH, open_dir);
    refused("/grants//b", NULL, CRANOS_INBOX_PATH, open_dir);
    refused("/etc/passwd", NULL, CRANOS_INBOX_PATH, open_dir);

    /* A copy arrives in parts. */
    static char big[200000];
    for (size_t i = 0; i < sizeof(big); i++) big[i] = (char)(i * 7);
    chunk = 7000;
    put("a-b_c.bin", big, sizeof(big));
    assert(cranos_inbox_take(host, 3, open_dir, out, sizeof(out)));
    snprintf(expected, sizeof(expected), "%s/a-b_c.bin", open_dir);
    assert(!strcmp(out, expected));
    struct stat st;
    assert(stat(out, &st) == 0 && st.st_size == (off_t)sizeof(big) && (st.st_mode & 0777) == 0444);
    static char back[sizeof(big)];
    int fd = open(out, O_RDONLY);
    assert(fd >= 0 && read(fd, back, sizeof(back)) == (ssize_t)sizeof(back) && !memcmp(big, back, sizeof(big)));
    /* A second file with this name does not change the file that a program holds open. */
    put("a-b_c.bin", "new", 3);
    assert(cranos_inbox_take(host, 3, open_dir, out, sizeof(out)));
    assert(lseek(fd, 0, SEEK_SET) == 0 && read(fd, back, 4) == 4 && !memcmp(big, back, 4));
    close(fd);
    put("empty.txt", "", 0);
    assert(cranos_inbox_take(host, 3, open_dir, out, sizeof(out)) && first == count);
    refused("../x", "x", 1, open_dir);
    refused("-x", "x", 1, open_dir);
    refused("big.bin", "x", CRANOS_INBOX_MAX_COPY + 1, open_dir);
    refused("lost.bin", NULL, 10, open_dir);
    snprintf(expected, sizeof(expected), "%s/lost.bin", open_dir);
    assert(access(expected, F_OK) != 0);

    /* A link is text for the program. */
    const char *link = "https://example.org/a?b=1&c=%20#d";
    put("@link", link, strlen(link));
    assert(cranos_inbox_take(host, 3, open_dir, out, sizeof(out)) && !strcmp(out, link));
    refused("@link", "file:///etc/passwd", 18, open_dir);
    refused("@link", "https://example.org/a b", 23, open_dir);
    refused("@link", "https://a\0--flag", 16, open_dir);
    refused("@link", "", 0, open_dir);
    refused("@link", big, CRANOS_INBOX_MAX_LINK + 1, open_dir);

    put("@notice", "4294967295", 10);
    assert(cranos_inbox_take(host, 7, open_dir, out, sizeof(out)) == CRANOS_INBOX_NOTICE);
    assert(!strcmp(out, "4294967295"));
    refused("@notice", "-1", 2, open_dir);
    refused("@notice", "12345678901", 11, open_dir);
    refused("@notice", "", 0, open_dir);

    check_start_items(open_dir);

    /* The display process starts the handler with one argument. */
    char handler[64], seen[64], script[256];
    snprintf(handler, sizeof(handler), "%s/handler", dir);
    snprintf(seen, sizeof(seen), "%s/seen", dir);
    int n = snprintf(script, sizeof(script), "#!/bin/sh\nprintf '%%s|%%s' \"$#\" \"$1\" >%s.new; mv %s.new %s\n",
                     seen, seen, seen);
    fd = open(handler, O_WRONLY | O_CREAT, 0755);
    assert(fd >= 0 && write(fd, script, (size_t)n) == n && close(fd) == 0);
    setenv("CRANOS_OPEN_HANDLER", handler, 1);
    put("/grants/9/it is $(a) test.txt", NULL, CRANOS_INBOX_PATH);
    assert(cranos_inbox_poll(host) == 1 && (seen_caps & CRANOS_INBOX_LINKS));
    for (int i = 0; i < 500 && access(seen, F_OK); i++)
        nanosleep(&(struct timespec){0, 10000000}, NULL);
    fd = open(seen, O_RDONLY);
    memset(out, 0, sizeof(out));
    assert(fd >= 0 && read(fd, out, sizeof(out) - 1) > 0);
    assert(!strcmp(out, "1|/grants/9/it is $(a) test.txt"));
    assert(cranos_inbox_poll(host) == 0 && !(seen_caps & CRANOS_INBOX_NOTICES));

    /* A click on a message goes to its own helper after the desktop said that it shows messages. */
    snprintf(notice_marker, sizeof(notice_marker), "%s/notices", dir);
    snprintf(notice_helper, sizeof(notice_helper), "%s", handler);
    assert(unlink(seen) == 0 && mkdir(notice_marker, 0700) == 0);
    put("@notice", "17", 2);
    assert(cranos_inbox_poll(host) == 1 && (seen_caps & CRANOS_INBOX_NOTICES));
    for (int i = 0; i < 500 && access(seen, F_OK); i++)
        nanosleep(&(struct timespec){0, 10000000}, NULL);
    fd = open(seen, O_RDONLY);
    memset(out, 0, sizeof(out));
    assert(fd >= 0 && read(fd, out, sizeof(out) - 1) > 0);
    assert(!strcmp(out, "2|--opened"));

    signal(SIGCHLD, SIG_DFL);
    snprintf(script, sizeof(script), "rm -rf %s", dir);
    assert(system(script) == 0);
    puts("test_open_inbox: all assertions passed");
    return 0;
}
