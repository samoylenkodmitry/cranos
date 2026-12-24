// Exercise read-only sysfs DRM display inventory & EDID 1.4/CTA-861 timing decode.
#define _GNU_SOURCE
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include "display_sysfs.h"

static void write_file(const char *path, const void *data, size_t len) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(data, 1, len, f) == len);
    fclose(f);
}

static void encode_dtd(uint8_t *dst, uint32_t pclk_10khz, uint32_t ha, uint32_t hb,
                       uint32_t va, uint32_t vb) {
    memset(dst, 0, 18);
    dst[0] = (uint8_t)(pclk_10khz & 0xffu);
    dst[1] = (uint8_t)((pclk_10khz >> 8) & 0xffu);
    dst[2] = (uint8_t)(ha & 0xffu);
    dst[3] = (uint8_t)(hb & 0xffu);
    dst[4] = (uint8_t)(((ha >> 8) << 4) | ((hb >> 8) & 0x0fu));
    dst[5] = (uint8_t)(va & 0xffu);
    dst[6] = (uint8_t)(vb & 0xffu);
    dst[7] = (uint8_t)(((va >> 8) << 4) | ((vb >> 8) & 0x0fu));
}

struct mock_probe_state {
    const uint8_t *edp_edid;
    size_t edp_len;
    const uint8_t *hdmi_edid;
    size_t hdmi_len;
    int hotplug_dp;
    unsigned probed_edp;
    unsigned probed_hdmi;
    unsigned probed_dp;
};

static void mock_nvidia_detect_probe(const char *status_path, void *ctx) {
    struct mock_probe_state *st = (struct mock_probe_state *)ctx;
    char dir[512];
    const char *slash = strrchr(status_path, '/');
    assert(slash != NULL);
    size_t dlen = (size_t)(slash - status_path);
    assert(dlen < sizeof(dir));
    memcpy(dir, status_path, dlen);
    dir[dlen] = '\0';

    char path[640];
    if (strstr(dir, "-eDP-1")) {
        st->probed_edp++;
        snprintf(path, sizeof(path), "%s/edid", dir);
        write_file(path, st->edp_edid, st->edp_len);
        snprintf(path, sizeof(path), "%s/modes", dir);
        write_file(path, "1920x1080\n", 10);
    } else if (strstr(dir, "-HDMI-A-1")) {
        st->probed_hdmi++;
        snprintf(path, sizeof(path), "%s/edid", dir);
        write_file(path, st->hdmi_edid, st->hdmi_len);
        snprintf(path, sizeof(path), "%s/modes", dir);
        write_file(path, "3840x2160\n1920x1080\n", 20);
    } else if (strstr(dir, "-DP-1")) {
        st->probed_dp++;
        if (st->hotplug_dp) {
            write_file(status_path, "connected\n", 10);
            snprintf(path, sizeof(path), "%s/modes", dir);
            write_file(path, "2560x1440\n", 10);
        }
    }
}

static void test_unprobed_nvidia_fbdev0_and_hotplug_refresh(const uint8_t *edp_edid, size_t edp_len,
                                                            const uint8_t *hdmi_edid,
                                                            size_t hdmi_len) {
    char tmp[] = "/tmp/cranos_sysfs_probe_XXXXXX";
    assert(mkdtemp(tmp) != NULL);

    char dir[512], path[640];
    // Simulate nvidia-drm (fbdev=0) right after insmod: connected connectors report "connected"
    // from status_show(), while edid and modes stay 0 bytes until fill_modes() runs via "detect".
    snprintf(dir, sizeof(dir), "%s/card0-eDP-1", tmp);
    assert(mkdir(dir, 0755) == 0);
    snprintf(path, sizeof(path), "%s/status", dir);
    write_file(path, "connected\n", 10);
    snprintf(path, sizeof(path), "%s/edid", dir);
    write_file(path, "", 0);
    snprintf(path, sizeof(path), "%s/modes", dir);
    write_file(path, "", 0);

    snprintf(dir, sizeof(dir), "%s/card0-HDMI-A-1", tmp);
    assert(mkdir(dir, 0755) == 0);
    snprintf(path, sizeof(path), "%s/status", dir);
    write_file(path, "connected\n", 10);
    snprintf(path, sizeof(path), "%s/edid", dir);
    write_file(path, "", 0);
    snprintf(path, sizeof(path), "%s/modes", dir);
    write_file(path, "", 0);

    snprintf(dir, sizeof(dir), "%s/card0-DP-1", tmp);
    assert(mkdir(dir, 0755) == 0);
    snprintf(path, sizeof(path), "%s/status", dir);
    write_file(path, "disconnected\n", 13);

    // Control without detect probe: reproduces 0 modes on both connected displays.
    struct display_inventory before;
    assert(inventory_sysfs_at(tmp, "card0", &before) == 0);
    assert(before.outputs == 3);
    assert(before.items[1].connection == 1 && before.items[1].modes == 0);
    assert(before.items[2].connection == 1 && before.items[2].modes == 0);

    // Boot-time probe (force_detect=0): triggers detect on connected-with-0-modes connectors only.
    struct mock_probe_state st = {
        .edp_edid = edp_edid,
        .edp_len = edp_len,
        .hdmi_edid = hdmi_edid,
        .hdmi_len = hdmi_len,
        .hotplug_dp = 0,
    };
    struct display_inventory after;
    assert(inventory_sysfs_at_with_probe(tmp, "card0", &after, 0, mock_nvidia_detect_probe, &st) == 0);
    assert(st.probed_edp == 1 && st.probed_hdmi == 1 && st.probed_dp == 0);
    assert(after.items[1].type == 11 && after.items[1].modes >= 4);
    assert(after.items[1].advertised[0].width == 3840 && after.items[1].advertised[0].height == 2160);
    assert(after.items[2].type == 14 && after.items[2].modes >= 2);
    assert((after.items[2].advertised[0].millihz + 500) / 1000 == 144);

    // Explicit refresh (force_detect=1): also re-probes disconnected DP-1 for hotplug.
    st.hotplug_dp = 1;
    struct display_inventory refreshed;
    assert(inventory_sysfs_at_with_probe(tmp, "card0", &refreshed, 1, mock_nvidia_detect_probe, &st) == 0);
    assert(st.probed_dp == 1);
    assert(refreshed.items[0].type == 10 && refreshed.items[0].connection == 1);
    assert(refreshed.items[0].modes == 1);
    assert(refreshed.items[0].advertised[0].width == 2560 && refreshed.items[0].advertised[0].height == 1440);
}

int main(void) {
    char tmp[] = "/tmp/cranos_sysfs_test_XXXXXX";
    assert(mkdtemp(tmp) != NULL);

    char dir[512], path[640];
    // 1. eDP-1: 1920x1080 @ 144.01 Hz + 1920x1080 @ 72.01 Hz
    snprintf(dir, sizeof(dir), "%s/card1-eDP-1", tmp);
    assert(mkdir(dir, 0755) == 0);
    snprintf(path, sizeof(path), "%s/status", dir);
    write_file(path, "connected\n", 10);
    snprintf(path, sizeof(path), "%s/modes", dir);
    write_file(path, "1920x1080\n640x480\n", 18);
    uint8_t edp_edid[128];
    memset(edp_edid, 0, sizeof(edp_edid));
    static const uint8_t magic[8] = {0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00};
    memcpy(edp_edid, magic, 8);
    // 332.8 MHz, 1920+160=2080, 1080+31=1111 -> 144.014 Hz
    encode_dtd(edp_edid + 54, 33280, 1920, 160, 1080, 31);
    // 166.4 MHz, 1920+160=2080, 1080+31=1111 -> 72.007 Hz
    encode_dtd(edp_edid + 72, 16640, 1920, 160, 1080, 31);
    snprintf(path, sizeof(path), "%s/edid", dir);
    write_file(path, edp_edid, sizeof(edp_edid));

    // 2. HDMI-A-1: 3840x2160 @ 60 Hz preferred + 1920x1080 @ 60 Hz + CTA VIC 95 (4K30) + VIC 32 (1080p24)
    snprintf(dir, sizeof(dir), "%s/card1-HDMI-A-1", tmp);
    assert(mkdir(dir, 0755) == 0);
    snprintf(path, sizeof(path), "%s/status", dir);
    write_file(path, "connected\n", 10);
    snprintf(path, sizeof(path), "%s/modes", dir);
    write_file(path, "3840x2160\n1920x1080\n1280x720\n", 29);
    uint8_t hdmi_edid[256];
    memset(hdmi_edid, 0, sizeof(hdmi_edid));
    memcpy(hdmi_edid, magic, 8);
    hdmi_edid[126] = 1;
    // 594.0 MHz, 3840+560=4400, 2160+90=2250 -> 60.000 Hz
    encode_dtd(hdmi_edid + 54, 59400, 3840, 560, 2160, 90);
    // 148.5 MHz, 1920+280=2200, 1080+45=1125 -> 60.000 Hz
    encode_dtd(hdmi_edid + 72, 14850, 1920, 280, 1080, 45);
    // CTA-861 extension block with Video Data Block: VIC 97 (4K60), VIC 95 (4K30), VIC 32 (1080p24)
    hdmi_edid[128] = 0x02;
    hdmi_edid[129] = 0x03;
    hdmi_edid[130] = 8; // dtd offset
    hdmi_edid[132] = (2u << 5) | 3u;
    hdmi_edid[133] = 97 | 0x80;
    hdmi_edid[134] = 95;
    hdmi_edid[135] = 32;
    snprintf(path, sizeof(path), "%s/edid", dir);
    write_file(path, hdmi_edid, sizeof(hdmi_edid));

    // 3. DP-1: disconnected
    snprintf(dir, sizeof(dir), "%s/card1-DP-1", tmp);
    assert(mkdir(dir, 0755) == 0);
    snprintf(path, sizeof(path), "%s/status", dir);
    write_file(path, "disconnected\n", 13);

    struct display_inventory inv;
    assert(inventory_sysfs_at(tmp, "card1", &inv) == 0);
    assert(memcmp(inv.tag, DISPLAY_QUERY, 4) == 0);
    assert(inv.outputs == 3);

    // Sorted lexicographically: card1-DP-1, card1-HDMI-A-1, card1-eDP-1
    assert(inv.items[0].type == 10 && inv.items[0].index == 1 && inv.items[0].connection == 2);
    assert(inv.items[0].modes == 0);

    const struct display_output *hdmi = &inv.items[1];
    assert(hdmi->type == 11 && hdmi->index == 1 && hdmi->connection == 1);
    assert(hdmi->advertised[0].width == 3840 && hdmi->advertised[0].height == 2160);
    assert(hdmi->advertised[0].millihz == 60000 && (hdmi->advertised[0].flags & 1u) == 1u);
    int found_4k30 = 0, found_1080p60 = 0, found_1080p24 = 0, found_720p60 = 0;
    for (unsigned i = 0; i < hdmi->modes && i < DISPLAY_MODES; ++i) {
        const struct display_mode *m = &hdmi->advertised[i];
        if (m->width == 3840 && m->height == 2160 && m->millihz == 30000) found_4k30 = 1;
        if (m->width == 1920 && m->height == 1080 && m->millihz == 60000) found_1080p60 = 1;
        if (m->width == 1920 && m->height == 1080 && m->millihz == 24000) found_1080p24 = 1;
        if (m->width == 1280 && m->height == 720 && m->millihz == 60000) found_720p60 = 1;
    }
    assert(found_4k30 && found_1080p60 && found_1080p24 && found_720p60);

    const struct display_output *edp = &inv.items[2];
    assert(edp->type == 14 && edp->index == 1 && edp->connection == 1);
    assert(edp->advertised[0].width == 1920 && edp->advertised[0].height == 1080);
    assert((edp->advertised[0].millihz + 500) / 1000 == 144);
    assert((edp->advertised[0].flags & 1u) == 1u);
    assert(edp->advertised[1].width == 1920 && edp->advertised[1].height == 1080);
    assert((edp->advertised[1].millihz + 500) / 1000 == 72);

    test_unprobed_nvidia_fbdev0_and_hotplug_refresh(edp_edid, sizeof(edp_edid), hdmi_edid,
                                                    sizeof(hdmi_edid));

    printf("PASS test_display_sysfs (%u outputs, HDMI preferred %ux%u@%uHz, eDP preferred %ux%u@%uHz)\n",
           inv.outputs,
           hdmi->advertised[0].width, hdmi->advertised[0].height, hdmi->advertised[0].millihz / 1000,
           edp->advertised[0].width, edp->advertised[0].height, (edp->advertised[0].millihz + 500) / 1000);
    return 0;
}
