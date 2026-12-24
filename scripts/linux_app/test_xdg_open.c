/* Checks what xdg-open sends. The test prints one frame for the Rust test of the desktop. */
#include <assert.h>
#include <stdint.h>
#include <sys/wait.h>
#define CRANOS_REQUEST_TEST 1
#define CRANOS_PACKAGE_OPEN image_open[0]
#define CRANOS_IMAGE_OPEN image_open[1]
static const char *image_open[2] = {"/no/xdg-open.package", "/proc/self/exe"};
#define main xdg_open_main
#include "xdg_open.c"
#undef main

static struct cranos_request sent;
static uint64_t answer;
static unsigned frames;

static uint64_t cranos_request_send(struct cranos_request *r) {
    memcpy(&sent, r, sizeof(sent));
    frames++;
    return answer;
}

static int run(const char *target) {
    char *argv[] = {"xdg-open", (char *)target, NULL};
    frames = 0;
    return xdg_open_main(2, argv);
}

static void expect(const char *target, const char *address) {
    answer = CRANOS_ANSWER_TAKEN;
    assert(run(target) == 0 && frames == 1);
    size_t len = strlen(address);
    assert(sent.len == 20 + len && !memcmp(sent.bytes, "GRQ1\1\0\1\0", 8));
    assert(sent.bytes[12] == ((len + 4) & 0xff) && sent.bytes[13] == (len + 4) >> 8);
    assert(sent.bytes[16] == 1 && sent.bytes[17] == 0 && sent.bytes[18] == (len & 0xff) && sent.bytes[19] == len >> 8);
    assert(!memcmp(sent.bytes + 20, address, len));
}

int main(int argc, char **argv) {
    if (argc == 2) {
        answer = CRANOS_ANSWER_TAKEN;
        assert(run(argv[1]) == 0 && frames == 1);
        return fwrite(sent.bytes, 1, sent.len, stdout) == sent.len ? 0 : 1;
    }
    expect("https://example.org/a?b=1&c='2'#d", "https://example.org/a?b=1&c='2'#d");
    expect("HTTP://example.org", "HTTP://example.org");
    expect("mailto:a@example.org?subject=two words", "mailto:a@example.org?subject=two%20words");
    /* Two bytes of UTF-8 for each letter. */
    expect("https://ru.example/\xd0\x9c\xd0\xb8", "https://ru.example/%D0%9C%D0%B8");
    expect("https://example.org/\n", "https://example.org/%0A");

    static char longest[MAX_ADDRESS + 8];
    memset(longest, 'a', sizeof(longest));
    memcpy(longest, "https://", 8);
    longest[MAX_ADDRESS] = '\0';
    assert(run(longest) == 0 && frames == 1);
    longest[MAX_ADDRESS] = 'a';
    longest[MAX_ADDRESS + 1] = '\0';
    assert(run(longest) == 4 && frames == 0);

    static const uint64_t refused[] = {CRANOS_ANSWER_UNKNOWN, CRANOS_ANSWER_NOT_ALLOWED, CRANOS_ANSWER_TOO_MANY};
    for (size_t i = 0; i < 3; i++) {
        answer = refused[i];
        assert(run("https://example.org/") == 4 && frames == 1);
    }
    char *none[] = {"xdg-open", NULL}, *flag[] = {"xdg-open", "--bad", NULL};
    frames = 0;
    assert(xdg_open_main(1, none) == 1 && xdg_open_main(2, flag) == 1 && frames == 0);

    /* A file goes to the script of the package. This program never starts itself for it. */
    assert(run("/tmp/note.txt") == 3 && frames == 0);
    static const char *const place[][2] = {{"/bin/true", "/bin/false"}, {"/no/xdg-open.package", "/bin/true"}};
    for (size_t i = 0; i < 2; i++) {
        int status;
        pid_t child = fork();
        if (child == 0) {
            memcpy(image_open, place[i], sizeof(image_open));
            _exit(run("/tmp/note.txt"));
        }
        assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    puts("test_xdg_open: all assertions passed");
    return 0;
}
