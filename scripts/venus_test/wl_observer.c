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
#include <unistd.h>

static int ev_fd = -1;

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
    int width;
    int height;
    unsigned char *rgb;
};

static int load_frame(const char *path, struct ppm_frame *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f)
        return 0;
    int w = 0, h = 0, maxv = 0;
    if (fscanf(f, "P6 %d %d %d", &w, &h, &maxv) != 3 || w <= 0 || h <= 0 || maxv != 255) {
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

static int gpu_report(void) {
    for (int attempt = 0; attempt < 60; ++attempt) {
        glob_t matches = {0};
        if (!glob("Downloads/about-gpu-*.txt", 0, NULL, &matches)) {
            FILE *file = fopen(matches.gl_pathv[0], "r");
            globfree(&matches);
            if (!file)
                return 0;
            char line[2048];
            while (fgets(line, sizeof(line), file))
                if (!strncmp(line, "GL_RENDERER", 11) ||
                    (!strncmp(line, "*   ", 4) && strstr(line, "Hardware accelerated")))
                    fputs(line, stdout);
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
            return strstr(buf, expected) != NULL;
        }
        usleep(100000);
    }
    puts("Wayland clipboard capture timed out");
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

static int quad_visible(const char *path) {
    struct ppm_frame im;
    if (!load_frame(path, &im))
        return 0;
    unsigned colors[] = {0xff0000, 0x00ff00, 0x0000ff, 0x00ffff};
    int good = 0;
    for (int y = 0; y < 240; ++y)
        for (int x = 0; x < 320; ++x)
            good += frame_pixel(&im, x, y) == colors[y / 120 * 2 + x / 160];
    free(im.rgb);
    if (good)
        printf("Quad pixels %d/76800\n", good);
    if (good != 320 * 240)
        return 0;
    puts("PASS_QUAD_PIXELS");
    return 1;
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

int main(void) {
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

    int shared = !strcmp(app, "shared");
    int pair = !strcmp(app, "shared-wine");
    if (shared || pair || !strcmp(app, "chrome")) {
        for (int t = 0; t < 200 && access(dump_path, R_OK) != 0; ++t)
            usleep(100000);
        sleep(shared || pair ? 6 : 3);
        if (pair) {
            if (access("/tmp/.X11-unix/X0", F_OK) == 0 || !select_quad(dump_path))
                return 1;
            key_tap(KEY_TAB, KEY_LEFTALT);
            usleep(500000);
        }
        navigate("chrome://gpu");
        sleep(3);
        click(90, 120);
        if (!gpu_report()) {
            puts("Chrome did not download the GPU report");
            return 1;
        }
        // The download bubble can steal focus while the next URL is
        // being typed. Require the actual sandbox page before continuing.
        int on_sandbox = 0;
        for (int attempt = 0; attempt < 2 && !on_sandbox; ++attempt) {
            usleep(500000);
            key_tap(KEY_ESC, 0);
            usleep(250000);
            navigate("chrome://sandbox");
            sleep(2);
            on_sandbox = copy_page_text(clip_path, "Sandbox Status");
        }
        if (!on_sandbox)
            return 1;
        navigate("file:///webgpu.html");
        for (int t = 0; t < 120 && pixel(dump_path, 520, 360) != 0x00ff00; ++t)
            usleep(100000);
        int presented = pixel(dump_path, 520, 360) == 0x00ff00;
        if (!presented || !copy_page_text(clip_path, "PASS_WEBGPU_MATRIX 65536"))
            return 1;
        puts("PASS_WEBGPU_CANVAS");

        navigate("file:///scroll.html");
        sleep(2);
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
        send_ev(1, 520, 360);
        usleep(50000);
        for (int i = 0; i < 8; ++i) {
            send_ev(4, 5, 1);
            usleep(30000);
        }
        sleep(1);
        unsigned long after = pixel(dump_path, 520, 360);
        printf("Wheel pixels %06lx -> %06lx\n", before, after);
        if (before != 0xdd7722 || after != 0x3388cc)
            return 1;
        puts("PASS_SCROLL_PIXELS");
        if (pair)
            return finish_wine_group(dump_path);
        return shared ? shared_test(dump_path) : 0;
    }

    if (!strcmp(app, "wine")) {
        for (int t = 0; t < 400; ++t) {
            usleep(100000);
            if (quad_visible(dump_path))
                break;
        }
    }

    pause();
    return 1;
}
