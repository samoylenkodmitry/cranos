/*
 * Test harness for `xkbcomp_cache.c` (#252).
 *
 * Runs with `XKBCOMP_CACHE_TEST=1` and accepts env-configured paths (`XKB_TEST_REAL`,
 * `XKB_TEST_ROOT`, `XKB_TEST_SPEC`, `XKB_TEST_XKM`, `XKB_TEST_META`, `XKB_TEST_TMP`)
 * so `test_launch.py` can exercise hit, miss, long-pipe replay, truncated/corrupt cache,
 * failed write (`RLIMIT_FSIZE`), unknown flags, and exact exit-status passthrough.
 */
#define XKBCOMP_CACHE_TEST 1
#include "xkbcomp_cache.c"

int main(int argc, char **argv) {
    struct xkb_cache_cfg cfg;
    cfg.real_bin = getenv("XKB_TEST_REAL");
    cfg.expected_root = getenv("XKB_TEST_ROOT");
    cfg.spec_path = getenv("XKB_TEST_SPEC");
    cfg.xkm_path = getenv("XKB_TEST_XKM");
    cfg.meta_path = getenv("XKB_TEST_META");
    if (!cfg.real_bin || !cfg.expected_root || !cfg.spec_path ||
        !cfg.xkm_path || !cfg.meta_path) {
        fprintf(stderr, "test_xkbcomp_cache: missing XKB_TEST_* env vars\n");
        return 64;
    }
    return run_xkbcomp_cache(&cfg, argc, argv);
}
