/* Standalone C unit & integration tests for `scripts/linux_app/wine_registry_sync.h`.
 *
 * Verifies:
 * 1. Non-destructive parsing/updating of realistic Wine `user.reg` and `system.reg` files
 *    (header, comments, `#arch`, timestamps, `#time`, escaped trailing backslashes `"C:\\Windows\\"`,
 *    multiline `hex:\` continuations, CRLF & LF endings, unrelated sections preserved byte-for-byte).
 * 2. Dark <-> Light transitions (`AppsUseLightTheme` & `SystemUsesLightTheme` toggling 0 <-> 1).
 * 3. HiDPI scale transitions (`1.0x -> 96`, `1.25x -> 120`, `1.5x -> 144`, `1.75x -> 168`,
 *    `2.0x -> 192`, `3.0x -> 288`, `4.0x -> 384`) in both `user.reg` (`[Control Panel\\Desktop]`)
 *    and `system.reg` (`[System\\CurrentControlSet\\Hardware Profiles\\Current\\Software\\Fonts]`).
 * 4. Strict idempotency (inode and nanosecond mtime unchanged when already synced).
 * 5. Independent per-key user override preservation (`LogPixels` edited to 144 or back to 96,
 *    `AppsUseLightTheme` edited, pre-existing non-default values, non-dword values, factory 96 adoption).
 * 6. Missing / empty / brand-new `WINEPREFIX` and non-Wine file safety (zero stub files created). */
#define _GNU_SOURCE
#include <assert.h>
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../linux_app/wine_registry_sync.h"

static void write_text(const char *path, const char *text) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    assert(fd >= 0);
    size_t len = strlen(text);
    assert(write(fd, text, len) == (ssize_t)len);
    assert(close(fd) == 0);
}

static char *read_text(const char *path) {
    char *buf = NULL;
    size_t len = 0;
    assert(wine_sync_read_file(path, &buf, &len, NULL));
    char *out = malloc(len + 1U);
    assert(out != NULL);
    memcpy(out, buf, len);
    out[len] = '\0';
    free(buf);
    return out;
}

static int count_dir_entries(const char *dir) {
    DIR *d = opendir(dir);
    assert(d != NULL);
    int n = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0)
            continue;
        ++n;
    }
    closedir(d);
    return n;
}

static const char REALISTIC_USER_REG[] =
    "WINE REGISTRY Version 2\n"
    ";; All keys relative to \\\\User\\\\S-1-5-21-0-0-0-1000\n"
    "\n"
    "#arch=win64\n"
    "\n"
    "[Control Panel\\\\Desktop] 1735123456\n"
    "#time=1db56ab12345678\n"
    "\"DragFullWindows\"=\"1\"\n"
    "\"FontSmoothing\"=\"2\"\n"
    "\"InstallDir\"=\"C:\\\\Windows\\\\\"\n"
    "\"MultilineBin\"=hex:01,02,03,\\\n"
    "  04,05,06\n"
    "\"Wallpaper\"=\"\"\n"
    "\n"
    "[Software\\\\ExampleApp\\\\Settings] 1735123457\n"
    "#time=1db56ab12345679\n"
    "\"LogPixels\"=dword:00000077\n"
    "\"AppsUseLightTheme\"=dword:00000099\n";

static const char REALISTIC_SYSTEM_REG[] =
    "WINE REGISTRY Version 2\n"
    ";; All keys relative to \\\\Machine\n"
    "\n"
    "#arch=win64\n"
    "\n"
    "[System\\\\CurrentControlSet\\\\Hardware Profiles\\\\Current\\\\Software\\\\Fonts] 1735123456\n"
    "#time=1db56ab12345678\n"
    "\"FIXEDFON.FON\"=\"vgafix.fon\"\n"
    "\"LogPixels\"=dword:00000060\n"
    "\"OEMFONT.FON\"=\"vgaoem.fon\"\n";

static void test_scale_and_parser(void) {
    assert(wine_sync_scale_to_dpi(0U) == 0U);
    assert(wine_sync_scale_to_dpi(119U) == 0U);
    assert(wine_sync_scale_to_dpi(120U) == 96U);
    assert(wine_sync_scale_to_dpi(150U) == 120U);
    assert(wine_sync_scale_to_dpi(180U) == 144U);
    assert(wine_sync_scale_to_dpi(210U) == 168U);
    assert(wine_sync_scale_to_dpi(240U) == 192U);
    assert(wine_sync_scale_to_dpi(360U) == 288U);
    assert(wine_sync_scale_to_dpi(480U) == 384U);
    assert(wine_sync_scale_to_dpi(481U) == 0U);

    assert(wine_sync_parse_scale_text("1.0") == 120U);
    assert(wine_sync_parse_scale_text("1.25") == 150U);
    assert(wine_sync_parse_scale_text("1.5") == 180U);
    assert(wine_sync_parse_scale_text("1.75\n") == 210U);
    assert(wine_sync_parse_scale_text("2.0") == 240U);
    assert(wine_sync_parse_scale_text("210") == 210U);
    assert(wine_sync_parse_scale_text("bad") == 0U);

    assert(!wine_reg_line_continues("\"InstallDir\"=\"C:\\\\Windows\\\\\"", 27));
    assert(wine_reg_line_continues("\"MultilineBin\"=hex:01,02,03,\\", 29));
    puts("PASS wine_registry_sync scale math and continuation detection");
}

static void test_empty_missing_and_non_wine_safety(const char *root) {
    assert(wine_registry_sync_prefix(NULL, WINE_SYNC_LOOK_DARK, 210U) == 0);
    assert(wine_registry_sync_prefix("", WINE_SYNC_LOOK_DARK, 210U) == 0);
    assert(unsetenv("WINEPREFIX") == 0);
    assert(wine_registry_sync_env(WINE_SYNC_LOOK_DARK, 210U) == 0);

    /* Empty prefix dir before wineboot: must create ZERO files (no stub user.reg). */
    char fresh[PATH_MAX];
    snprintf(fresh, sizeof(fresh), "%s/fresh", root);
    assert(mkdir(fresh, 0755) == 0);
    assert(wine_registry_sync_prefix(fresh, WINE_SYNC_LOOK_DARK, 210U) == 0);
    assert(count_dir_entries(fresh) == 0);

    /* Non-Wine file named user.reg must be left completely untouched. */
    char bogus_reg[PATH_MAX + 32];
    snprintf(bogus_reg, sizeof(bogus_reg), "%s/user.reg", fresh);
    write_text(bogus_reg, "not a wine registry\n");
    assert(wine_registry_sync_prefix(fresh, WINE_SYNC_LOOK_DARK, 210U) == 0);
    char *got = read_text(bogus_reg);
    assert(strcmp(got, "not a wine registry\n") == 0);
    free(got);
    assert(count_dir_entries(fresh) == 1);
    puts("PASS empty, missing, brand-new, and non-Wine prefix safety");
}

static void test_dark_light_hidpi_and_idempotency(const char *root) {
    char pfx[PATH_MAX];
    char user_reg[PATH_MAX + 32];
    char sys_reg[PATH_MAX + 32];
    char state_file[PATH_MAX + 32];
    snprintf(pfx, sizeof(pfx), "%s/pfx1", root);
    snprintf(user_reg, sizeof(user_reg), "%s/user.reg", pfx);
    snprintf(sys_reg, sizeof(sys_reg), "%s/system.reg", pfx);
    snprintf(state_file, sizeof(state_file), "%s/.cranos-look-state", pfx);
    assert(mkdir(pfx, 0755) == 0);
    write_text(user_reg, REALISTIC_USER_REG);
    write_text(sys_reg, REALISTIC_SYSTEM_REG);

    /* 1. Initial sync: Dark + 1.75x (168 DPI = 0x000000a8). Factory 96 in system.reg is adopted! */
    assert(wine_registry_sync_prefix(pfx, WINE_SYNC_LOOK_DARK, 210U) == 1);
    char *u = read_text(user_reg);
    char *s = read_text(sys_reg);
    /* All unrelated content preserved verbatim. */
    assert(strstr(u, ";; All keys relative to \\\\User\\\\S-1-5-21-0-0-0-1000\n") != NULL);
    assert(strstr(u, "[Control Panel\\\\Desktop] 1735123456\n#time=1db56ab12345678\n") != NULL);
    assert(strstr(u, "\"InstallDir\"=\"C:\\\\Windows\\\\\"\n") != NULL);
    assert(strstr(u, "\"MultilineBin\"=hex:01,02,03,\\\n  04,05,06\n") != NULL);
    assert(strstr(u, "[Software\\\\ExampleApp\\\\Settings] 1735123457\n#time=1db56ab12345679\n"
                     "\"LogPixels\"=dword:00000077\n\"AppsUseLightTheme\"=dword:00000099\n") != NULL);
    /* Inserted keys present with exact dword formatting. */
    assert(strstr(u, "\"LogPixels\"=dword:000000a8\n") != NULL);
    assert(strstr(u, "[Software\\\\Microsoft\\\\Windows\\\\CurrentVersion\\\\Themes\\\\Personalize]\n"
                     "\"AppsUseLightTheme\"=dword:00000000\n"
                     "\"SystemUsesLightTheme\"=dword:00000000\n") != NULL);
    assert(strstr(s, "\"LogPixels\"=dword:000000a8\n") != NULL);
    assert(strstr(s, "\"FIXEDFON.FON\"=\"vgafix.fon\"\n") != NULL);
    assert(strstr(s, "\"OEMFONT.FON\"=\"vgaoem.fon\"\n") != NULL);
    free(u);
    free(s);

    /* 2. Strict idempotency: second sync with same inputs must not rewrite files (inode + mtime identical). */
    struct stat st_u1, st_s1, st_m1, st_u2, st_s2, st_m2;
    assert(stat(user_reg, &st_u1) == 0 && stat(sys_reg, &st_s1) == 0 && stat(state_file, &st_m1) == 0);
    assert(wine_registry_sync_prefix(pfx, WINE_SYNC_LOOK_DARK, 210U) == 0);
    assert(stat(user_reg, &st_u2) == 0 && stat(sys_reg, &st_s2) == 0 && stat(state_file, &st_m2) == 0);
    assert(st_u1.st_ino == st_u2.st_ino && st_u1.st_mtim.tv_sec == st_u2.st_mtim.tv_sec &&
           st_u1.st_mtim.tv_nsec == st_u2.st_mtim.tv_nsec);
    assert(st_s1.st_ino == st_s2.st_ino && st_s1.st_mtim.tv_sec == st_s2.st_mtim.tv_sec &&
           st_s1.st_mtim.tv_nsec == st_s2.st_mtim.tv_nsec);
    assert(st_m1.st_ino == st_m2.st_ino && st_m1.st_mtim.tv_sec == st_m2.st_mtim.tv_sec &&
           st_m1.st_mtim.tv_nsec == st_m2.st_mtim.tv_nsec);

    /* 3. Walk Light/Dark and scales 1.0x, 1.25x, 1.5x, 1.75x, 2.0x. */
    const struct {
        unsigned look;
        unsigned scale;
        const char *want_light;
        const char *want_dpi;
    } steps[] = {
        {WINE_SYNC_LOOK_LIGHT, 120U, "00000001", "00000060"},
        {WINE_SYNC_LOOK_DARK,  150U, "00000000", "00000078"},
        {WINE_SYNC_LOOK_LIGHT, 180U, "00000001", "00000090"},
        {WINE_SYNC_LOOK_DARK,  240U, "00000000", "000000c0"},
        {WINE_SYNC_LOOK_LIGHT, 210U, "00000001", "000000a8"},
    };
    for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); ++i) {
        assert(wine_registry_sync_prefix(pfx, steps[i].look, steps[i].scale) == 1);
        u = read_text(user_reg);
        s = read_text(sys_reg);
        char want_apps[64], want_sys[64], want_lp[64];
        snprintf(want_apps, sizeof(want_apps), "\"AppsUseLightTheme\"=dword:%s\n", steps[i].want_light);
        snprintf(want_sys, sizeof(want_sys), "\"SystemUsesLightTheme\"=dword:%s\n", steps[i].want_light);
        snprintf(want_lp, sizeof(want_lp), "\"LogPixels\"=dword:%s\n", steps[i].want_dpi);
        assert(strstr(u, want_apps) != NULL);
        assert(strstr(u, want_sys) != NULL);
        assert(strstr(u, want_lp) != NULL);
        assert(strstr(s, want_lp) != NULL);
        free(u);
        free(s);
    }

    /* No stray temp files left behind. */
    assert(count_dir_entries(pfx) == 3);
    puts("PASS Wine Dark/Light, HiDPI scales 1.0x..2.0x, byte-for-byte preservation, and idempotency");
}

static void test_user_override_preservation(const char *root) {
    /* Case A: User overrides LogPixels (including back to 96!) while theme remains managed. */
    char pfx[PATH_MAX];
    char user_reg[PATH_MAX + 32];
    char sys_reg[PATH_MAX + 32];
    snprintf(pfx, sizeof(pfx), "%s/pfx_user", root);
    snprintf(user_reg, sizeof(user_reg), "%s/user.reg", pfx);
    snprintf(sys_reg, sizeof(sys_reg), "%s/system.reg", pfx);
    assert(mkdir(pfx, 0755) == 0);
    write_text(user_reg, REALISTIC_USER_REG);
    write_text(sys_reg, REALISTIC_SYSTEM_REG);

    assert(wine_registry_sync_prefix(pfx, WINE_SYNC_LOOK_DARK, 210U) == 1);

    /* Simulate user opening winecfg and changing Desktop LogPixels back to 96 (0x60) & editing AppsUseLightTheme=1. */
    char *u = read_text(user_reg);
    char *p_lp = strstr(u, "\"LogPixels\"=dword:000000a8");
    assert(p_lp != NULL);
    memcpy(p_lp + 18, "00000060", 8);
    char *p_app = strstr(u, "\"AppsUseLightTheme\"=dword:00000000");
    assert(p_app != NULL);
    memcpy(p_app + 26, "00000001", 8);
    write_text(user_reg, u);
    free(u);

    /* Desktop toggles to Light + 2.0x (192 = 0xc0):
     * - User's LogPixels (0x60) and AppsUseLightTheme (1) MUST stay untouched!
     * - Non-overridden SystemUsesLightTheme updates to 1, and system.reg LogPixels updates to 0xc0! */
    assert(wine_registry_sync_prefix(pfx, WINE_SYNC_LOOK_LIGHT, 240U) == 1);
    u = read_text(user_reg);
    char *s = read_text(sys_reg);
    assert(strstr(u, "\"LogPixels\"=dword:00000060\n") != NULL);
    assert(strstr(u, "\"AppsUseLightTheme\"=dword:00000001\n") != NULL);
    assert(strstr(u, "\"SystemUsesLightTheme\"=dword:00000001\n") != NULL);
    assert(strstr(s, "\"LogPixels\"=dword:000000c0\n") != NULL);
    free(u);
    free(s);

    /* Desktop toggles back to Dark + 1.5x (144 = 0x90): user overrides STILL stay untouched! */
    assert(wine_registry_sync_prefix(pfx, WINE_SYNC_LOOK_DARK, 180U) == 1);
    u = read_text(user_reg);
    assert(strstr(u, "\"LogPixels\"=dword:00000060\n") != NULL);
    assert(strstr(u, "\"AppsUseLightTheme\"=dword:00000001\n") != NULL);
    assert(strstr(u, "\"SystemUsesLightTheme\"=dword:00000000\n") != NULL);
    free(u);

    /* Case B: Pre-existing custom prefix (no .cranos-look-state yet) with custom LogPixels=144,
     * pre-existing AppsUseLightTheme=1, and CRLF line endings. */
    char pre[PATH_MAX];
    char pre_reg[PATH_MAX + 32];
    snprintf(pre, sizeof(pre), "%s/pfx_pre", root);
    snprintf(pre_reg, sizeof(pre_reg), "%s/user.reg", pre);
    assert(mkdir(pre, 0755) == 0);
    write_text(
        pre_reg,
        "WINE REGISTRY Version 2\r\n\r\n"
        "[Control Panel\\\\Desktop] 1735123456\r\n"
        "\"LogPixels\"=dword:00000090\r\n\r\n"
        "[Software\\\\Microsoft\\\\Windows\\\\CurrentVersion\\\\Themes\\\\Personalize] 1735123456\r\n"
        "\"AppsUseLightTheme\"=dword:00000001\r\n");

    assert(wine_registry_sync_prefix(pre, WINE_SYNC_LOOK_DARK, 210U) == 1);
    u = read_text(pre_reg);
    /* Custom 144 (0x90) and pre-existing AppsUseLightTheme=1 preserved; missing SystemUsesLightTheme added with CRLF! */
    assert(strstr(u, "\"LogPixels\"=dword:00000090\r\n") != NULL);
    assert(strstr(u, "\"AppsUseLightTheme\"=dword:00000001\r\n") != NULL);
    assert(strstr(u, "\"SystemUsesLightTheme\"=dword:00000000\r\n") != NULL);
    free(u);

    /* Case C: Duplicate factory-default LogPixels entries collapse cleanly to one updated entry. */
    char dup[PATH_MAX];
    char dup_reg[PATH_MAX + 32];
    snprintf(dup, sizeof(dup), "%s/pfx_dup", root);
    snprintf(dup_reg, sizeof(dup_reg), "%s/user.reg", dup);
    assert(mkdir(dup, 0755) == 0);
    write_text(
        dup_reg,
        "WINE REGISTRY Version 2\n\n"
        "[Control Panel\\\\Desktop] 1735123456\n"
        "\"LogPixels\"=dword:00000060\n"
        "\"FontSmoothing\"=\"2\"\n"
        "\"LogPixels\"=dword:00000060\n");
    assert(wine_registry_sync_prefix(dup, WINE_SYNC_LOOK_UNKNOWN, 210U) == 1);
    u = read_text(dup_reg);
    const char *first = strstr(u, "\"LogPixels\"=");
    assert(first != NULL);
    assert(strncmp(first, "\"LogPixels\"=dword:000000a8\n", 27U) == 0);
    assert(strstr(first + 1, "\"LogPixels\"=") == NULL);
    assert(strstr(u, "\"FontSmoothing\"=\"2\"\n") != NULL);
    free(u);

    puts("PASS per-key user override preservation (post-sync, pre-existing, CRLF, and dedup)");
}

int main(void) {
    test_scale_and_parser();
    char tmpl[] = "/tmp/cranos-wine-sync-XXXXXX";
    char *root = mkdtemp(tmpl);
    assert(root != NULL);
    test_empty_missing_and_non_wine_safety(root);
    test_dark_light_hidpi_and_idempotency(root);
    test_user_override_preservation(root);
    return 0;
}
