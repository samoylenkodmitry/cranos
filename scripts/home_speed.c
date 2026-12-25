/* Measures the home of a program from inside its container. measure_storage.py starts it.

   home_speed files RESULT          the work with files, in the current folder
   home_speed page RESULT PROGRAM   starts a browser and waits until it has drawn its first page
   home_speed rest RESULT          a minute without work, then a minute with one short line in a file each second

   Each line of RESULT has a name and a number, most often of seconds. The last line is "end ok" or "end" with the reason of a
   fault. RESULT lies in a mounted folder, so CranOS can read it for each kind of home. */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define FILES 2000
#define PIECE 4096
#define FOLDERS 20
#define ROWS 500
#define LARGE (256u << 20)
#define PORT 8123
#define CLIENTS 16
#define REST 60
#define SERVICES 8

static FILE *result;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

__attribute__((format(printf, 1, 2), noreturn)) static void fail(const char *text, ...)
{
    va_list list;
    va_start(list, text);
    fputs("end ", result);
    vfprintf(result, text, list);
    fputc('\n', result);
    va_end(list);
    fclose(result);
    exit(1);
}

static void must(int good, const char *what)
{
    if (!good) fail("%s: %s", what, strerror(errno));
}

static void line(const char *name, double seconds)
{
    fprintf(result, "%s %.3f\n", name, seconds);
    fflush(result);
}

static void name_of(char *path, int number)
{
    sprintf(path, "speed/%02d/%04d", number % FOLDERS, number);
}

static void small_files(void)
{
    static char data[PIECE], back[PIECE];
    char path[64];
    double start;
    int fd, i;

    must(mkdir("speed", 0700) == 0, "mkdir speed");
    for (i = 0; i < FOLDERS; i++) {
        sprintf(path, "speed/%02d", i);
        must(mkdir(path, 0700) == 0, path);
    }
    start = now();
    for (i = 0; i < FILES; i++) {
        name_of(path, i);
        memset(data, 'a' + i % 26, sizeof data);
        must((fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600)) >= 0, path);
        must(write(fd, data, sizeof data) == sizeof data, path);
        must(close(fd) == 0, path);
    }
    line("small-make", now() - start);
    must((fd = open("speed", O_RDONLY | O_DIRECTORY)) >= 0, "speed");
    must(syncfs(fd) == 0, "syncfs");
    line("small-make-saved", now() - start);
    close(fd);
    /* The read must come from the home and not from the memory of this guest. */
    for (i = 0; i < FILES; i++) {
        name_of(path, i);
        must((fd = open(path, O_RDONLY)) >= 0, path);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
    start = now();
    for (i = 0; i < FILES; i++) {
        name_of(path, i);
        must((fd = open(path, O_RDONLY)) >= 0, path);
        must(read(fd, back, sizeof back) == sizeof back, path);
        must(back[0] == 'a' + i % 26 && back[PIECE - 1] == back[0], "a file has other bytes");
        close(fd);
    }
    line("small-read", now() - start);
    start = now();
    for (i = 0; i < FILES; i++) {
        name_of(path, i);
        must(unlink(path) == 0, path);
    }
    line("small-delete", now() - start);
    for (i = 0; i < FOLDERS; i++) {
        sprintf(path, "speed/%02d", i);
        must(rmdir(path) == 0, path);
    }
    must(rmdir("speed") == 0, "rmdir speed");
}

/* The image has the library of SQLite, but no header and no program. */
static int (*db_open)(const char *, void **);
static int (*db_exec)(void *, const char *, int (*)(void *, int, char **, char **), void *, char **);
static int (*db_close)(void *);

static int keep_word(void *word, int columns, char **values, char **names)
{
    (void)names;
    if (columns > 0 && values[0]) snprintf(word, 32, "%s", values[0]);
    return 0;
}

static void ask(void *db, const char *sql, char *word)
{
    char *error = NULL;
    if (db_exec(db, sql, word ? keep_word : NULL, word, &error)) fail("SQLite, %.40s: %s", sql, error ? error : "?");
}

static void database(const char *name, const char *journal, const char *saves)
{
    char sql[256], word[32] = "";
    double start, spent;
    void *db;
    int i;

    must(db_open(name, &db) == 0, name);
    snprintf(sql, sizeof sql, "PRAGMA journal_mode=%s", journal);
    ask(db, sql, word);
    if (strcmp(word, journal)) {
        /* A home that cannot share memory between programs refuses the write-ahead log. */
        fprintf(result, "note SQLite uses %s instead of %s\n", word, journal);
    }
    snprintf(sql, sizeof sql, "PRAGMA synchronous=%s; CREATE TABLE t(a INTEGER PRIMARY KEY, b TEXT)", saves);
    ask(db, sql, NULL);
    start = now();
    for (i = 0; i < ROWS; i++) {
        snprintf(sql, sizeof sql, "INSERT INTO t(b) VALUES('row %d %0100d')", i, i);
        ask(db, sql, NULL);
    }
    spent = now() - start;
    ask(db, "SELECT count(*) FROM t", word);
    if (atoi(word) != ROWS) fail("SQLite has %s rows", word);
    db_close(db);
    snprintf(sql, sizeof sql, "sqlite-%s", journal);
    line(sql, spent);
    must(unlink(name) == 0, name);
}

static void large_file(size_t piece, const char *name)
{
    char *data = malloc(piece), label[32];
    double start;
    size_t at;
    int fd;

    must(data != NULL, "memory");
    memset(data, 'x', piece);
    start = now();
    must((fd = open("speed-large", O_WRONLY | O_CREAT | O_TRUNC, 0600)) >= 0, "speed-large");
    for (at = 0; at < LARGE; at += piece) must(write(fd, data, piece) == (ssize_t)piece, "speed-large");
    must(fsync(fd) == 0, "fsync");
    must(close(fd) == 0, "speed-large");
    snprintf(label, sizeof label, "large-%s", name);
    line(label, now() - start);
    must(unlink("speed-large") == 0, "speed-large");
    free(data);
}

static void files(void)
{
    void *library = dlopen("libsqlite3.so.0", RTLD_NOW);
    if (!library) fail("%s", dlerror());
    *(void **)&db_open = dlsym(library, "sqlite3_open");
    *(void **)&db_exec = dlsym(library, "sqlite3_exec");
    *(void **)&db_close = dlsym(library, "sqlite3_close");
    if (!db_open || !db_exec || !db_close) fail("the library of SQLite has other names");
    small_files();
    database("speed-1.db", "delete", "FULL");
    database("speed-2.db", "wal", "NORMAL");
    large_file(4 << 10, "4k");
    large_file(32 << 10, "32k");
    large_file(1 << 20, "1m");
}

/* The processor time and the number of sleeps of the file service in this guest. */
static void service_use(double *ms, double *sleeps)
{
    char path[64], text[256];
    DIR *folder = opendir("/proc");
    struct dirent *entry;
    int found = 0;

    *ms = *sleeps = 0;
    must(folder != NULL, "/proc");
    while ((entry = readdir(folder))) {
        int pid = atoi(entry->d_name), ours = 0;
        struct timespec t;
        clockid_t clock;
        FILE *file;

        if (pid <= 0) continue;
        snprintf(path, sizeof path, "/proc/%d/status", pid);
        if (!(file = fopen(path, "r"))) continue;
        while (fgets(text, sizeof text, file)) {
            if (!strncmp(text, "Name:", 5)) ours = !strcmp(text, "Name:\tvfs_ro\n");
            if (ours && !strncmp(text, "voluntary_ctxt_switches:", 24)) *sleeps += atof(text + 24);
        }
        fclose(file);
        if (!ours) continue;
        must(clock_getcpuclockid(pid, &clock) == 0 && clock_gettime(clock, &t) == 0, "the clock of the file service");
        *ms += t.tv_sec * 1e3 + t.tv_nsec / 1e6;
        found++;
    }
    closedir(folder);
    if (!found) fail("this guest has no file service");
}

static void one_minute(const char *name, int writes)
{
    double ms, sleeps, end = now() + REST, next = now(), ms_after, sleeps_after;
    char label[32];

    /* The script reads the exits of the guest when it sees this line, and again at the end of the minute. */
    snprintf(label, sizeof label, "%s-begin", name);
    line(label, 0);
    sleep(1);
    service_use(&ms, &sleeps);
    while (now() < end) {
        if (writes) {
            int fd = open("speed-log", O_WRONLY | O_CREAT | O_APPEND, 0600);
            must(fd >= 0 && write(fd, "one line of a program\n", 22) == 22 && close(fd) == 0, "speed-log");
        }
        next += 1;
        while (now() < next) usleep((useconds_t)((next - now()) * 1e6) + 1);
    }
    service_use(&ms_after, &sleeps_after);
    snprintf(label, sizeof label, "%s-service", name);
    line(label, ms_after - ms);
    snprintf(label, sizeof label, "%s-sleeps", name);
    line(label, sleeps_after - sleeps);
}

static void rest(void)
{
    sleep(10);
    one_minute("rest", 0);
    one_minute("tick", 1);
    must(unlink("speed-log") == 0, "speed-log");
}

static const char PAGE[] =
    "HTTP/1.0 200 OK\r\nContent-Type: text/html\r\nCache-Control: no-store\r\n\r\n"
    "<!doctype html><title>First page</title><body style='background:teal;color:white;font:40px sans-serif'>"
    "<p>This is the first page.</p><script>requestAnimationFrame(()=>requestAnimationFrame(()=>fetch('/shown')))"
    "</script>";

static int page(char *program)
{
    struct sockaddr_in at = {.sin_family = AF_INET, .sin_port = htons(PORT), .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    int server = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0), on = 1, asked = 0, status;
    int clients[CLIENTS];
    double start;
    pid_t child;

    must(server >= 0, "socket");
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    must(bind(server, (struct sockaddr *)&at, sizeof at) == 0, "bind");
    must(listen(server, 16) == 0, "listen");
    start = now();
    must((child = fork()) >= 0, "fork");
    if (child == 0) {
        char address[64];
        snprintf(address, sizeof address, "http://127.0.0.1:%d/", PORT);
        execl(program, program, address, (char *)NULL);
        _exit(127);
    }
    signal(SIGPIPE, SIG_IGN);
    memset(clients, -1, sizeof clients);
    // A browser opens a connection early and sends its request later. So each connection waits for its request.
    for (;;) {
        struct timeval limit = {.tv_sec = 1};
        fd_set ready;
        int last = server;

        if (waitpid(child, &status, WNOHANG) == child) {
            if (result) fail("the browser ended with the status %d", status);
            return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
        }
        FD_ZERO(&ready);
        FD_SET(server, &ready);
        for (int i = 0; i < CLIENTS; i++) {
            if (clients[i] < 0) continue;
            FD_SET(clients[i], &ready);
            if (clients[i] > last) last = clients[i];
        }
        if (select(last + 1, &ready, NULL, NULL, &limit) <= 0) continue;
        for (int i = 0; i < CLIENTS; i++) {
            char request[2048];
            ssize_t size;

            if (clients[i] < 0 || !FD_ISSET(clients[i], &ready)) continue;
            size = read(clients[i], request, sizeof request - 1);
            request[size > 0 ? size : 0] = 0;
            if (!strncmp(request, "GET / ", 6)) {
                if (result && !asked++) line("page-asked", now() - start);
                size = write(clients[i], PAGE, sizeof PAGE - 1);
            } else if (size > 0) {
                if (result && !strncmp(request, "GET /shown ", 11)) {
                    line("page-shown", now() - start);
                    fputs("end ok\n", result);
                    fclose(result);
                    result = NULL;
                }
                size = write(clients[i], "HTTP/1.0 204 No Content\r\n\r\n", 27);
            }
            close(clients[i]);
            clients[i] = -1;
        }
        if (FD_ISSET(server, &ready)) {
            int client = accept4(server, NULL, NULL, SOCK_CLOEXEC), i = 0;
            while (i < CLIENTS && clients[i] >= 0) i++;
            if (i < CLIENTS) clients[i] = client;
            else if (client >= 0) close(client);
        }
    }
}

int main(int argc, char **argv)
{
    char empty[1];

    if (argc < 3) return 2;
    /* The files of an earlier run that did not end. */
    unlink("speed-large");
    result = fopen(argv[2], "we");
    if (!result) return 3;
    fprintf(result, "begin 0\n");
    fflush(result);
    if (argc == 4 && !strcmp(argv[1], "page")) return page(argv[3]);
    if (!strcmp(argv[1], "rest")) rest();
    else files();
    fputs("end ok\n", result);
    fclose(result);
    /* The container stays until the script closes it. */
    while (read(STDIN_FILENO, empty, 1) > 0) {}
    pause();
    return 0;
}
