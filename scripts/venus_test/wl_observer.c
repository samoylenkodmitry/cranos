// Observe the native Wayland compositor canvas (/tmp/wl_frame.ppm) and inject
// packed CranOS input events (/tmp/wl_events) for Linux KVM verification.
#define _DEFAULT_SOURCE
#include <fcntl.h>
#include <glob.h>
#include <linux/input-event-codes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "queue_sample.h"
#include "../linux_app/wl_timing.h"

static int ev_fd = -1;
static int core_device;
static int venus_renderer;

static void send_ev(uint32_t kind, uint32_t a, uint32_t b) {
    uint64_t e = ((uint64_t)kind << 48) | (((uint64_t)a & 0xffffffU) << 24) | ((uint64_t)b & 0xffffffU);
    if (write(ev_fd, &e, sizeof(e)) != (ssize_t)sizeof(e))
        exit(1);
}

static void key_tap(uint32_t code, uint32_t mod) {
    if (mod)
        send_ev(3, mod, 1);
    send_ev(3, code, 1);
    send_ev(3, code, 0);
    if (mod)
        send_ev(3, mod, 0);
}

static uint32_t ascii_to_evdev(char c, uint32_t *mod) {
    *mod = 0;
    if (c >= 'A' && c <= 'Z') {
        *mod = KEY_LEFTSHIFT;
        c = (char)(c - 'A' + 'a');
    }
    switch (c) {
    case 'a': return KEY_A;
    case 'b': return KEY_B;
    case 'c': return KEY_C;
    case 'd': return KEY_D;
    case 'e': return KEY_E;
    case 'f': return KEY_F;
    case 'g': return KEY_G;
    case 'h': return KEY_H;
    case 'i': return KEY_I;
    case 'j': return KEY_J;
    case 'k': return KEY_K;
    case 'l': return KEY_L;
    case 'm': return KEY_M;
    case 'n': return KEY_N;
    case 'o': return KEY_O;
    case 'p': return KEY_P;
    case 'q': return KEY_Q;
    case 'r': return KEY_R;
    case 's': return KEY_S;
    case 't': return KEY_T;
    case 'u': return KEY_U;
    case 'v': return KEY_V;
    case 'w': return KEY_W;
    case 'x': return KEY_X;
    case 'y': return KEY_Y;
    case 'z': return KEY_Z;
    case '0': return KEY_0;
    case '1': return KEY_1;
    case '2': return KEY_2;
    case '3': return KEY_3;
    case '4': return KEY_4;
    case '5': return KEY_5;
    case '6': return KEY_6;
    case '7': return KEY_7;
    case '8': return KEY_8;
    case '9': return KEY_9;
    case ':': *mod = KEY_LEFTSHIFT; return KEY_SEMICOLON;
    case ';': return KEY_SEMICOLON;
    case '/': return KEY_SLASH;
    case '.': return KEY_DOT;
    case '-': return KEY_MINUS;
    case '_': *mod = KEY_LEFTSHIFT; return KEY_MINUS;
    default: return 0;
    }
}

static void navigate(const char *url) {
    key_tap(KEY_L, KEY_LEFTCTRL);
    usleep(200000);
    for (; *url; ++url) {
        uint32_t mod = 0;
        uint32_t code = ascii_to_evdev(*url, &mod);
        if (code) {
            key_tap(code, mod);
            usleep(25000);
        }
    }
    key_tap(KEY_ENTER, 0);
}

static void click(uint32_t x, uint32_t y) {
    send_ev(1, x, y);
    usleep(50000);
    send_ev(2, BTN_LEFT, 1);
    usleep(30000);
    send_ev(2, BTN_LEFT, 0);
}

struct ppm_frame {
    ino_t inode;
    int width;
    int height;
    unsigned char *rgb;
};

static int load_frame(const char *path, struct ppm_frame *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    struct stat st;
    int w = 0, h = 0, maxv = 0;
    if (fstat(fileno(f), &st) || fscanf(f, "P6 %d %d %d", &w, &h, &maxv) != 3 || w <= 0 || h <= 0 || maxv != 255) {
        fclose(f);
        return 0;
    }
    if (fgetc(f) == EOF) {
        fclose(f);
        return 0;
    }
    size_t bytes = (size_t)w * (size_t)h * 3;
    unsigned char *rgb = malloc(bytes);
    if (!rgb || fread(rgb, 1, bytes, f) != bytes) {
        free(rgb);
        fclose(f);
        return 0;
    }
    fclose(f);
    out->inode = st.st_ino;
    out->width = w;
    out->height = h;
    out->rgb = rgb;
    return 1;
}

static unsigned long frame_pixel(const struct ppm_frame *f, int x, int y) {
    if (!f->rgb || x < 0 || y < 0 || x >= f->width || y >= f->height)
        return 0xffffffffUL;
    const unsigned char *p = f->rgb + ((size_t)y * (size_t)f->width + (size_t)x) * 3;
    return ((unsigned long)p[0] << 16) | ((unsigned long)p[1] << 8) | (unsigned long)p[2];
}

static unsigned long pixel(const char *path, int x, int y) {
    struct ppm_frame f;
    if (!load_frame(path, &f))
        return 0xffffffffUL;
    unsigned long rgb = frame_pixel(&f, x, y);
    free(f.rgb);
    return rgb;
}

// Chrome ignores internal URLs on the command line. Check kernel-enforced
// isolation of the live renderers without driving the address bar.
static int sandboxed_renderers(void) {
    glob_t list = {0};
    if (glob("/proc/[0-9]*/cmdline", 0, NULL, &list))
        return 0;
    int checked = 0;
    for (size_t i = 0; i < list.gl_pathc; ++i) {
        char *path = list.gl_pathv[i];
        FILE *f = fopen(path, "r");
        if (!f)
            continue;
        char args[8192];
        size_t n = fread(args, 1, sizeof(args) - 1, f);
        fclose(f);
        // Chromium can rewrite argv into a single process title.
        for (size_t k = 0; k < n; ++k)
            if (!args[k])
                args[k] = ' ';
        args[n] = 0;
        if (!strstr(args, " --type=renderer "))
            continue;
        strcpy(strrchr(path, '/') + 1, "status");
        f = fopen(path, "r");
        if (!f)
            continue;
        char line[256];
        int filter = 0, locked = 0, nested = 0;
        while (fgets(line, sizeof(line), f)) {
            int outer, inner;
            if (sscanf(line, "NSpid: %d %d", &outer, &inner) == 2)
                nested = 1;
            if (sscanf(line, "Seccomp: %d", &outer) == 1)
                filter = outer == 2;
            if (sscanf(line, "NoNewPrivs: %d", &outer) == 1)
                locked = outer == 1;
        }
        fclose(f);
        if (!nested || !filter || !locked) {
            printf("Renderer sandbox failed pidns=%d filter=%d locked=%d\n", nested, filter, locked);
            checked = 0;
            break;
        }
        ++checked;
    }
    globfree(&list);
    if (!checked)
        puts("Missing sandboxed renderer");
    else
        printf("PASS_RENDERER_SANDBOX count=%d\n", checked);
    return checked > 0;
}

static int gpu_report(void) {
    for (int attempt = 0; attempt < 60; ++attempt) {
        glob_t matches = {0};
        if (!glob("Downloads/about-gpu-*.txt", 0, NULL, &matches)) {
            FILE *file = fopen(matches.gl_pathv[0], "r");
            globfree(&matches);
            if (!file)
                return 0;
            char line[2048];
            while (fgets(line, sizeof(line), file)) {
                if (!strncmp(line, "GL_RENDERER", 11) && strstr(line, "ANGLE") &&
                    strstr(line, "Venus") && !strstr(line, "SwiftShader") && !strstr(line, "llvmpipe"))
                    venus_renderer = 1;
                if (!strncmp(line, "GL_RENDERER", 11) ||
                    (!strncmp(line, "*   ", 4) && strstr(line, "Hardware accelerated")))
                    fputs(line, stdout);
            }
            fclose(file);
            return 1;
        }
        globfree(&matches);
        usleep(100000);
    }
    return 0;
}

static int copy_page_text(const char *clip_path, const char *expected) {
    unlink(clip_path);
    click(520, 300);
    usleep(150000);
    key_tap(KEY_A, KEY_LEFTCTRL);
    usleep(100000);
    key_tap(KEY_C, KEY_LEFTCTRL);
    for (int i = 0; i < 40; ++i) {
        FILE *f = fopen(clip_path, "rb");
        if (f) {
            char buf[65536];
            size_t n = fread(buf, 1, sizeof(buf) - 1, f);
            fclose(f);
            buf[n] = '\0';
            printf("REPORT\n%s\n", buf);
            if (strstr(buf, "PASS_WEBGPU_MATRIX 65536")) {
                core_device = strstr(buf, " level=core") != NULL;
                const char *renderer = strstr(buf, "WEBGL_RENDERER ");
                if (renderer && strstr(renderer, "ANGLE") && strstr(renderer, "Venus") &&
                    !strstr(renderer, "SwiftShader") && !strstr(renderer, "llvmpipe"))
                    venus_renderer = 1;
            }
            return strstr(buf, expected) != NULL;
        }
        usleep(100000);
    }
    struct sample activity;
    puts("Wayland clipboard capture timed out");
    if (sample_client("/tmp/output", &activity))
        printf("Wayland clipboard timeout for %s after %llu submissions\n", expected,
               (unsigned long long)activity.calls);
    return 0;
}

static int wait_pixel(const char *path, unsigned long expected) {
    for (int t = 0; t < 50; ++t) {
        if (pixel(path, 520, 360) == expected)
            return 1;
        usleep(100000);
    }
    printf("Expected %06lx, got %06lx\n", expected, pixel(path, 520, 360));
    return 0;
}

// The default 1024x640 viewport can hide a blank buffer in the rotation.
// Every dump replaces the previous file atomically. Count distinct frames
// after the first cyan image at the new size, before sending any keys.
static int check_busy_resize(const char *path) {
    send_ev(5, 896, 645);
    uint64_t deadline = monotonic_ns() + 25000000000ULL;
    ino_t previous = 0;
    unsigned samples = 0;
    while (monotonic_ns() < deadline) {
        usleep(10000);
        struct stat st;
        if (stat(path, &st) || st.st_ino == previous)
            continue;
        struct ppm_frame frame;
        if (!load_frame(path, &frame))
            return 0;
        unsigned long color = frame_pixel(&frame, 520, 360);
        free(frame.rgb);
        if (frame.inode == previous)
            continue;
        previous = frame.inode;
        if (frame.width != 896 || frame.height != 645)
            continue;
        if (!samples && color != 0x00ffff)
            continue;
        if (color != 0x00ffff) {
            printf("Busy resize sample %u expected cyan, got %06lx\n", samples + 1, color);
            return 0;
        }
        if (++samples == 120) {
            printf("PASS_BUSY_RESIZE 896x645 samples=%u\n", samples);
            return 1;
        }
    }
    printf("Busy resize timed out after %u samples\n", samples);
    return 0;
}

// The test image contains just Chrome and XCalc in its shared group.
// Require a display change from typing inside XCalc, not just a mapped window.
static int calc_key(const char *path, uint32_t key) {
    if (!wait_pixel(path, 0xffffff))
        return 0;
    usleep(350000);
    struct ppm_frame before;
    if (!load_frame(path, &before))
        return 0;
    key_tap(key, 0);
    int changed = 0;
    for (int t = 0; t < 30 && changed < 8; ++t) {
        usleep(100000);
        struct ppm_frame after;
        if (!load_frame(path, &after))
            continue;
        changed = 0;
        for (int y = 65; y < 200; ++y)
            for (int x = 285; x < 830; ++x)
                changed += frame_pixel(&before, x, y) != frame_pixel(&after, x, y);
        free(after.rgb);
    }
    free(before.rgb);
    printf("XCalc key %u changed %d pixels\n", key, changed);
    return changed >= 8;
}

static int shared_test(const char *path) {
    key_tap(KEY_TAB, KEY_LEFTALT);
    if (!calc_key(path, KEY_7))
        return 1;
    key_tap(KEY_TAB, KEY_LEFTALT);
    if (!wait_pixel(path, 0x3388cc))
        return 1;
    puts("PASS_SHARED_SWITCH");

    const char *first = getenv("CLOSE_FIRST");
    if (first && !strcmp(first, "calc")) {
        key_tap(KEY_TAB, KEY_LEFTALT);
        if (!wait_pixel(path, 0xffffff))
            return 1;
        key_tap(KEY_F4, KEY_LEFTALT);
        if (!wait_pixel(path, 0x3388cc))
            return 1;
        // The pointer has not moved since the previous focus change.
        usleep(250000);
        send_ev(4, 4, 12);
        if (!wait_pixel(path, 0xdd7722))
            return 1;
        puts("PASS_SHARED_CLOSE calc");
    } else {
        key_tap(KEY_W, KEY_LEFTCTRL);
        if (!calc_key(path, KEY_3))
            return 1;
        puts("PASS_SHARED_CLOSE chrome");
    }
    return 0;
}

static int quad_matches(const char *path, int reversed) {
    struct ppm_frame im;
    if (!load_frame(path, &im))
        return 0;
    unsigned colors[] = {0xff0000, 0x00ff00, 0x0000ff, 0x00ffff};
    int good = 0;
    for (int y = 0; y < 240; ++y)
        for (int x = 0; x < 320; ++x)
            good += frame_pixel(&im, x, y) == colors[(y / 120 * 2 + x / 160) ^ reversed];
    free(im.rgb);
    if (good)
        printf("Quad pixels %d/76800\n", good);
    if (good != 320 * 240)
        return 0;
    puts("PASS_QUAD_PIXELS");
    return 1;
}

static int quad_visible(const char *path) {
    return quad_matches(path, 0);
}

static int select_quad(const char *path) {
    if (quad_visible(path))
        return 1;
    key_tap(KEY_TAB, KEY_LEFTALT);
    usleep(500000);
    return quad_visible(path);
}

static int finish_wine_group(const char *path) {
    // Require the original Wine frame after the complete Chrome test.
    if (!select_quad(path))
        return 1;
    int fd = open("prefix/drive_c/finish-quad", O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0)
        return 1;
    close(fd);
    if (!wait_pixel(path, 0x3388cc))
        return 1;
    usleep(250000);
    send_ev(4, 4, 12);
    if (!wait_pixel(path, 0xdd7722))
        return 1;
    puts("PASS_NATIVE_GROUP");
    return 0;
}

static int observer_passed(void) {
    int fd = open("/tmp/observer-passed", O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0)
        return 1;
    return close(fd) != 0;
}

static int wait_quad(const char *path, int reversed) {
    for (int i = 0; i < 80; ++i) {
        if (quad_matches(path, reversed))
            return 1;
        usleep(100000);
    }
    return 0;
}

static int member_exited(const char *first, int wine) {
    const char *peer = wine ? "/tmp/wine-exited" : "/tmp/calc-exited";
    const char *chrome = "/tmp/chrome-exited";
    int browser = !strcmp(first, "chrome");
    for (int i = 0; i < 80; ++i) {
        if (!access(browser ? peer : chrome, F_OK))
            return 0;
        if (!access(browser ? chrome : peer, F_OK))
            return 1;
        usleep(100000);
    }
    printf("No exit from %s\n", first);
    return 0;
}

// Both group members must receive input. Switching back manually after
// one member exits would hide a failed automatic focus transfer.
static int installed_group(const char *path, int wine) {
    const char *first = getenv("CLOSE_FIRST");
    if (!first)
        return 1;
    key_tap(KEY_TAB, KEY_LEFTALT);
    if (wine ? !wait_quad(path, 0) : !calc_key(path, KEY_7))
        return 1;
    if (!strcmp(first, "chrome")) {
        key_tap(KEY_TAB, KEY_LEFTALT);
        if (!wait_pixel(path, 0xdd7722))
            return 1;
        send_ev(3, KEY_LEFTSHIFT, 1);
        key_tap(KEY_W, KEY_LEFTCTRL);
        send_ev(3, KEY_LEFTSHIFT, 0);
        if (!member_exited(first, wine))
            return 1;
        if (wine) {
            if (!wait_quad(path, 0))
                return 1;
            key_tap(KEY_7, 0);
            if (!wait_quad(path, 1))
                return 1;
        } else if (!calc_key(path, KEY_3)) {
            return 1;
        }
    } else {
        if (wine) {
            int fd = open("prefix/drive_c/finish-quad", O_WRONLY | O_CREAT | O_EXCL, 0600);
            if (fd < 0)
                return 1;
            close(fd);
        } else {
            key_tap(KEY_F4, KEY_LEFTALT);
        }
        if (!member_exited(first, wine) || !wait_pixel(path, 0xdd7722))
            return 1;
        key_tap(KEY_1, KEY_LEFTCTRL);
        if (!wait_pixel(path, 0x00ff00))
            return 1;
    }
    sleep(3);
    if (!member_exited(first, wine))
        return 1;
    printf("PASS_GROUP_CLOSE %s %s\n", wine ? "wine" : "calc", first);
    return observer_passed();
}

struct report {
    struct phase_stats all[PHASES], wheel[PHASES];
    uint64_t submit_us, sample_us;
    int late;
};

static int read_timings(struct report *report, uint64_t wheel_ns, uint64_t first_ns, uint64_t end_ns) {
    const char *path = getenv("CRANOS_WL_TIMING");
    if (!path ||
        !timing_summary(path, 0, end_ns, report->all) ||
        !timing_summary(path, wheel_ns, end_ns, report->wheel))
        return 0;
    int valid = first_ns > wheel_ns && first_ns <= end_ns;
    report->submit_us = valid ? (first_ns - wheel_ns) / 1000 : 0;
    report->sample_us = (end_ns - wheel_ns) / 1000;
    printf("WHEEL first_submit_us=%llu sample_us=%llu late=%d\n",
           (unsigned long long)report->submit_us, (unsigned long long)report->sample_us, report->late);
    const char *names[] = {"buffer", "readback", "canvas", "submit", "fence"};
    for (int i = 0; i < PHASES; i++) {
        const struct phase_stats *a = &report->all[i], *w = &report->wheel[i];
        printf("TIMING %s count=%u max_us=%llu timeout=%u error=%u wheel_count=%u wheel_max_us=%llu "
               "wheel_timeout=%u wheel_error=%u\n",
               names[i], a->count, (unsigned long long)(a->max_ns / 1000), a->expired, a->failed,
               w->count, (unsigned long long)(w->max_ns / 1000), w->expired, w->failed);
        if (!w->count || w->expired || w->failed)
            valid = 0;
    }
    const struct phase_stats *f = &report->wheel[FENCE_WAIT];
    const struct gpu_sample *g = &f->peak;
    printf("GPU_WHEEL calibrated=%u fence_ns=%llu work_ns=%llu post_ns=%llu error_ns=%llu late_ns=%llu\n",
           f->calibrated, (unsigned long long)f->max_ns, (unsigned long long)g->work_ns,
           (unsigned long long)g->post_ns, (unsigned long long)g->uncertainty_ns,
           (unsigned long long)g->late_ns);
    printf("FENCE_POLLS first_ns=%llu count=%llu call_ns=%llu final_ns=%llu negative_ns=%llu timer_ns=%llu\n",
           (unsigned long long)g->first_ns, (unsigned long long)g->polls,
           (unsigned long long)g->call_ns, (unsigned long long)g->final_ns,
           (unsigned long long)g->negative_ns, (unsigned long long)g->timer_ns);
    return (valid && f->calibrated == f->count && g->work_ns) || report->late;
}

// A successful installed app has no serial output on CranOS. Show only
// verified counters in the disposable guest. Do not display the client log.
static int show_counts(struct sample start, struct sample idle, struct sample end,
                       const struct report *timing) {
    FILE *page = fopen("/tmp/queues.html", "wx");
    if (!page)
        return 1;
    fprintf(page, "<!doctype html><title>Venus queue counts</title>"
            "<style>body{font:19px sans-serif;margin:22px;background:#%06x;color:white}</style>"
            "<h1>Chrome on Venus</h1><p>WebGPU %s &middot; 65,536 results verified</p>"
            "<p>Idle command buffers &nbsp; %llu</p>"
            "<p>Scroll submissions &nbsp; %llu</p><p>Scroll command buffers &nbsp; %llu</p>",
            timing->late ? 0x492132 : 0x11243a, core_device ? "core" : "compatibility",
            (unsigned long long)(idle.buffers - start.buffers),
            (unsigned long long)(end.calls - idle.calls),
            (unsigned long long)(end.buffers - idle.buffers));
    fprintf(page, "<p>First submission %llu us &middot; Sample %llu us &middot; %s</p>",
            (unsigned long long)timing->submit_us, (unsigned long long)timing->sample_us,
            timing->late ? "Late" : "On time");
    const char *names[] = {"Buffer", "Readback", "Canvas", "Submit", "Fence"};
    for (int i = 0; i < PHASES; ++i) {
        const struct phase_stats *a = &timing->all[i];
        fprintf(page, "<div>%s max %llu us &middot; Wheel %llu us &middot; %u timeouts &middot; %u errors</div>",
                names[i], (unsigned long long)(a->max_ns / 1000),
                (unsigned long long)(timing->wheel[i].max_ns / 1000), a->expired, a->failed);
    }
    const struct phase_stats *f = &timing->wheel[FENCE_WAIT];
    const struct gpu_sample *g = &f->peak;
    fprintf(page, "<p>Longest wheel fence (%u sampled) &middot; GPU %llu us &middot; "
                  "Post %llu &plusmn; %llu us &middot; Timer late &ge; %llu us</p>",
            f->calibrated, (unsigned long long)(g->work_ns / 1000),
            (unsigned long long)(g->post_ns / 1000),
            (unsigned long long)((g->uncertainty_ns + 999) / 1000),
            (unsigned long long)(g->late_ns / 1000));
    fprintf(page, "<div>First %llu us &middot; %llu checks in %llu us &middot; Final %llu us "
                  "&middot; Not ready &ge; %llu us &middot; Timers late %llu us</div>",
            (unsigned long long)(g->first_ns / 1000), (unsigned long long)g->polls,
            (unsigned long long)(g->call_ns / 1000), (unsigned long long)(g->final_ns / 1000),
            (unsigned long long)(g->negative_ns / 1000), (unsigned long long)(g->timer_ns / 1000));
    if (fclose(page))
        return 1;
    sleep(3);
    key_tap(KEY_ENTER, 0);
    if (!wait_pixel(getenv("CRANOS_WL_DUMP"), timing->late ? 0x492132 : 0x11243a))
        return 1;
    sleep(15);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && (!strcmp(argv[1], "--cancel-on-unmap") ||
                      !strcmp(argv[1], "--cancel-on-display"))) {
#if defined(__x86_64__)
        uint64_t op = !strcmp(argv[1], "--cancel-on-display") ? 0xc4a0000e : 0xc4a0000c;
        __asm__ volatile("vmmcall" : "+a"(op) : : "memory");
        return op != 0;
#else
        return 1;
#endif
    }
    if (argc == 2 && !strcmp(argv[1], "--prepare-fifo")) {
        umask(0);
        return mkfifo("/tmp/wl_events", 0666) != 0;
    }
    int display = getenv("CRANOS_TEST_DISPLAY") != NULL;
    setbuf(stdout, NULL);
    const char *app = getenv("TEST_APP");
    const char *dump_path = getenv("CRANOS_WL_DUMP");
    const char *ev_path = getenv("CRANOS_WL_EVENTS");
    const char *clip_path = getenv("CRANOS_WL_CLIPBOARD");
    if (!app || !dump_path || !ev_path || !clip_path)
        return 1;

    ev_fd = open(ev_path, O_WRONLY | O_CLOEXEC);
    if (ev_fd < 0)
        return 1;

    if (!strcmp(app, "busy")) {
        struct sample first, last;
        for (int i = 0; i < 250 && pixel(dump_path, 520, 360) != 0x00ffff; i++)
            usleep(100000);
        if (!wait_pixel(dump_path, 0x00ffff) || !sandboxed_renderers() ||
            !sample_client("/tmp/output", &first) || !first.buffers)
            return 1;
        sleep(1);
        if (!sample_client("/tmp/output", &last) || last.buffers <= first.buffers)
            return 1;
        // The input timing probes keep their original viewport and event IDs.
        if (!getenv("CRANOS_INPUT_PROBE") && !check_busy_resize(dump_path))
            return 1;
        for (int i = 0; i < 4; ++i) {
            key_tap(KEY_X, 0);
            if (!wait_pixel(dump_path, i % 2 ? 0x00ffff : 0xff00ff))
                return 1;
        }
        printf("PASS_BUSY keys=4 buffers=%llu\n", (unsigned long long)(last.buffers - first.buffers));
        return observer_passed();
    }
    int measure = getenv("CRANOS_TEST_QUEUES") != NULL;
    int shared = !strcmp(app, "shared");
    int pair = !strcmp(app, "shared-wine");
    if (shared || pair || !strcmp(app, "chrome")) {
        for (int t = 0; t < 200 && access(dump_path, R_OK) != 0; ++t)
            usleep(100000);
        sleep(shared || pair ? 6 : 3);
        if (pair && display && access("/tmp/.X11-unix/X0", F_OK) == 0)
            return 1;
        if (pair && !display) {
            if (access("/tmp/.X11-unix/X0", F_OK) == 0 || !select_quad(dump_path))
                return 1;
            key_tap(KEY_TAB, KEY_LEFTALT);
            usleep(500000);
        }
        // The installed test must keep focus on the guest. The download
        // popover can block subsequent input. Read the actual WebGL renderer
        // from the matrix page there. The KVM suite also checks chrome://gpu.
        if (!display) {
            navigate("chrome://gpu");
            sleep(3);
            click(90, 120);
            if (!gpu_report() || !venus_renderer) {
                puts("Missing Chrome Venus renderer in GPU report");
                return 1;
            }
            // The download bubble can steal focus from the next URL.
            int on_sandbox = 0;
            for (int attempt = 0; attempt < 2 && !on_sandbox; ++attempt) {
                usleep(500000);
                key_tap(KEY_ESC, 0);
                usleep(250000);
                navigate("chrome://sandbox");
                sleep(2);
                on_sandbox = copy_page_text(clip_path, "You are adequately sandboxed.");
            }
            if (!on_sandbox)
                return 1;
            navigate("file:///webgpu.html");
        } else {
            key_tap(KEY_1, KEY_LEFTCTRL);
            if ((shared || pair) && !wait_pixel(dump_path, 0x00ff00)) {
                key_tap(KEY_TAB, KEY_LEFTALT);
                usleep(350000);
                key_tap(KEY_1, KEY_LEFTCTRL);
            }
        }
        for (int t = 0; t < 120 && pixel(dump_path, 520, 360) != 0x00ff00; ++t)
            usleep(100000);
        int presented = pixel(dump_path, 520, 360) == 0x00ff00;
        if (!copy_page_text(clip_path, "PASS_WEBGPU_MATRIX 65536") || !presented)
            return 1;
        if (!venus_renderer) {
            puts("Missing ANGLE Venus renderer");
            return 1;
        }
        if (display && !sandboxed_renderers())
            return 1;
        puts("PASS_WEBGPU_CANVAS");

        if (display)
            key_tap(KEY_2, KEY_LEFTCTRL);
        else
            navigate("file:///scroll.html");
        if (!wait_pixel(dump_path, 0xdd7722))
            return 1;
        struct ppm_frame edge;
        if (!load_frame(dump_path, &edge))
            return 1;
        for (int row = 0; row < 240; ++row) {
            if (frame_pixel(&edge, 127, 240 + row) != 0x118844 ||
                frame_pixel(&edge, 128, 240 + row) != 0xdd7722) {
                printf("Wrong Chrome column at row %d\n", row);
                free(edge.rgb);
                return 1;
            }
        }
        unsigned long before = frame_pixel(&edge, 520, 360);
        free(edge.rgb);
        if (display && (shared || pair))
            return installed_group(dump_path, pair);
        send_ev(1, 520, 360);
        usleep(50000);
        struct sample start, idle, end;
        if (measure) {
            // Measure a stationary page for the same nominal duration as the
            // wheel sequence. Exclude the initial pointer move and page load.
            usleep(display ? 3000000 : 500000);
            if (!sample_client("/tmp/output", &start))
                return 1;
            usleep(1240000);
            if (!sample_client("/tmp/output", &idle))
                return 1;
        }
        uint64_t wheel_ns = monotonic_ns();
        for (int i = 0; i < 8; ++i) {
            send_ev(4, 5, 1);
            usleep(30000);
        }
        sleep(1);
        // Freeze the command sample at the original deadline. Waiting for a
        // late frame must never add extra submissions to the scroll count.
        uint64_t first_ns = 0;
        if (measure && !sample_after("/tmp/output", &end, wheel_ns, &first_ns))
            return 1;
        unsigned long after = pixel(dump_path, 520, 360);
        printf("Wheel pixels %06lx -> %06lx\n", before, after);
        struct report timing = {.late = after != 0x3388cc};
        if (display && measure) {
            if (!read_timings(&timing, wheel_ns, first_ns, monotonic_ns()))
                return 1;
            if (timing.late) {
                if (!wait_pixel(dump_path, 0x3388cc))
                    return 1;
                printf("Late blue frame after %llu us\n",
                       (unsigned long long)((monotonic_ns() - wheel_ns) / 1000));
                // Report a late frame for diagnosis, but keep the failing verdict.
                show_counts(start, idle, end, &timing);
                return 1;
            }
        }
        if (before != 0xdd7722 || timing.late)
            return 1;
        puts("PASS_SCROLL_PIXELS");
        if (measure) {
            if (!scroll_activity(start, idle, end)) {
                puts("Missing increased Vulkan activity during scroll");
                return 1;
            }
            printf("PASS_VENUS_SCROLL idle_buffers=%llu submits=%llu buffers=%llu\n",
                   (unsigned long long)(idle.buffers - start.buffers),
                   (unsigned long long)(end.calls - idle.calls),
                   (unsigned long long)(end.buffers - idle.buffers));
            if (display)
                return show_counts(start, idle, end, &timing) || observer_passed();
        }
        if (pair)
            return finish_wine_group(dump_path);
        return shared ? shared_test(dump_path) : 0;
    }

    if (!strcmp(app, "wine")) {
        for (int t = 0; t < 400; ++t) {
            usleep(100000);
            if (quad_visible(dump_path)) {
                if (measure) {
                    struct sample quad;
                    if (!sample_client("/tmp/output", &quad) || !quad.buffers)
                        return 1;
                    printf("PASS_VENUS_QUAD submits=%llu buffers=%llu\n",
                           (unsigned long long)quad.calls, (unsigned long long)quad.buffers);
                }
                break;
            }
        }
    }

    pause();
    return 1;
}
