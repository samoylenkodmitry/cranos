#pragma once
// Read-only /sys/class/drm display inventory reader with EDID 1.4 + CTA-861 timing decode.
// Never opens /dev/dri/card* so nvidia-drm (fbdev=0) never runs nv_drm_lastclose().
// Writing "detect\n" to /sys/class/drm/<conn>/status triggers drm_sysfs status_store() ->
// fill_modes()/get_modes() to populate EDID and modes without taking DRM master ownership.
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "display_inventory.h"

struct sysfs_conn_map {
    const char *prefix;
    uint32_t drm_type;
};

static const struct sysfs_conn_map k_sysfs_conn_types[] = {
    {"VGA-", 1},
    {"DVI-I-", 2},
    {"DVI-D-", 3},
    {"DVI-A-", 4},
    {"Composite-", 5},
    {"SVIDEO-", 6},
    {"LVDS-", 7},
    {"Component-", 8},
    {"DIN-", 9},
    {"DP-", 10},
    {"HDMI-A-", 11},
    {"HDMI-B-", 12},
    {"TV-", 13},
    {"eDP-", 14},
    {"Virtual-", 15},
    {"DSI-", 16},
    {"DPI-", 17},
    {"Writeback-", 18},
    {"SPI-", 19},
    {"USB-", 20},
};

static int sysfs_parse_connector_name(const char *suffix, uint32_t *out_type, uint32_t *out_index) {
    for (size_t i = 0; i < sizeof(k_sysfs_conn_types) / sizeof(k_sysfs_conn_types[0]); ++i) {
        size_t plen = strlen(k_sysfs_conn_types[i].prefix);
        if (!strncmp(suffix, k_sysfs_conn_types[i].prefix, plen)) {
            const char *num = suffix + plen;
            if (!isdigit((unsigned char)*num))
                return -1;
            char *end = NULL;
            unsigned long idx = strtoul(num, &end, 10);
            if (!end || *end != '\0' || idx == 0 || idx > 64)
                return -1;
            *out_type = k_sysfs_conn_types[i].drm_type;
            *out_index = (uint32_t)idx;
            return 0;
        }
    }
    return -1;
}

static void sysfs_add_mode(struct display_output *out, uint32_t w, uint32_t h,
                           uint32_t millihz, uint32_t flags) {
    if (w == 0 || h == 0 || w > 16384 || h > 16384)
        return;
    if (millihz == 0)
        millihz = 60000;
    for (unsigned i = 0; i < out->modes && i < DISPLAY_MODES; ++i) {
        struct display_mode *m = &out->advertised[i];
        if (m->width == w && m->height == h &&
            ((m->millihz + 500) / 1000) == ((millihz + 500) / 1000)) {
            if ((flags & 1u) && !(m->flags & 1u))
                m->flags |= 1u;
            return;
        }
    }
    if (out->modes < DISPLAY_MODES) {
        out->advertised[out->modes] = (struct display_mode){w, h, millihz, flags & 3u};
    }
    out->modes++;
}

static void sysfs_parse_dtd(const uint8_t *d, int preferred, struct display_output *out) {
    uint32_t pclk_10khz = (uint32_t)d[0] | ((uint32_t)d[1] << 8);
    if (pclk_10khz == 0)
        return;
    uint32_t h_active = (uint32_t)d[2] | (((uint32_t)(d[4] >> 4)) << 8);
    uint32_t h_blank = (uint32_t)d[3] | (((uint32_t)(d[4] & 0x0f)) << 8);
    uint32_t v_active = (uint32_t)d[5] | (((uint32_t)(d[7] >> 4)) << 8);
    uint32_t v_blank = (uint32_t)d[6] | (((uint32_t)(d[7] & 0x0f)) << 8);
    uint32_t h_total = h_active + h_blank;
    uint32_t v_total = v_active + v_blank;
    if (h_active == 0 || v_active == 0 || h_total == 0 || v_total == 0)
        return;
    int interlaced = (d[17] & 0x80) != 0;
    uint64_t pixels = (uint64_t)h_total * (uint64_t)v_total;
    uint64_t clock_mhz_scaled = (uint64_t)pclk_10khz * 10000000ULL;
    if (interlaced) {
        v_active *= 2;
        clock_mhz_scaled *= 2;
    }
    uint64_t millihz = (clock_mhz_scaled + pixels / 2) / pixels;
    if (millihz < 10000 || millihz > 1000000)
        return;
    uint32_t flags = (preferred ? 1u : 0u) | (interlaced ? 2u : 0u);
    sysfs_add_mode(out, h_active, v_active, (uint32_t)millihz, flags);
}

static void sysfs_add_cta_vic(uint8_t vic, int native, struct display_output *out) {
    uint32_t w = 0, h = 0, mhz = 0;
    switch (vic) {
    case 4:  w = 1280; h = 720;  mhz = 60000; break;
    case 16: w = 1920; h = 1080; mhz = 60000; break;
    case 19: w = 1280; h = 720;  mhz = 50000; break;
    case 31: w = 1920; h = 1080; mhz = 50000; break;
    case 32: w = 1920; h = 1080; mhz = 24000; break;
    case 34: w = 1920; h = 1080; mhz = 30000; break;
    case 63: w = 1920; h = 1080; mhz = 120000; break;
    case 93: w = 3840; h = 2160; mhz = 24000; break;
    case 94: w = 3840; h = 2160; mhz = 25000; break;
    case 95: w = 3840; h = 2160; mhz = 30000; break;
    case 96: w = 3840; h = 2160; mhz = 50000; break;
    case 97: w = 3840; h = 2160; mhz = 60000; break;
    case 102: w = 4096; h = 2160; mhz = 60000; break;
    case 117: w = 3840; h = 2160; mhz = 100000; break;
    case 118: w = 3840; h = 2160; mhz = 120000; break;
    default: return;
    }
    sysfs_add_mode(out, w, h, mhz, native ? 1u : 0u);
}

static void sysfs_parse_edid(const uint8_t *edid, size_t len, struct display_output *out) {
    if (len < 128)
        return;
    static const uint8_t magic[8] = {0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00};
    if (memcmp(edid, magic, 8) != 0)
        return;
    // 1. Base block Detailed Timing Descriptors (slot 0 is preferred native mode).
    for (int i = 0; i < 4; ++i) {
        sysfs_parse_dtd(edid + 54 + i * 18, i == 0, out);
    }
    // 2. Base block Standard Timings (bytes 38..53).
    for (int i = 0; i < 8; ++i) {
        uint8_t b0 = edid[38 + i * 2];
        uint8_t b1 = edid[38 + i * 2 + 1];
        if ((b0 == 0x01 && b1 == 0x01) || (b0 == 0x00 && b1 == 0x00))
            continue;
        uint32_t w = ((uint32_t)b0 + 31u) * 8u;
        uint32_t h = 0;
        switch ((b1 >> 6) & 3u) {
        case 0: h = (w * 10u) / 16u; break;
        case 1: h = (w * 3u) / 4u; break;
        case 2: h = (w * 4u) / 5u; break;
        case 3: h = (w * 9u) / 16u; break;
        }
        uint32_t hz = (uint32_t)(b1 & 0x3fu) + 60u;
        sysfs_add_mode(out, w, h, hz * 1000u, 0);
    }
    // 3. Extension blocks (CTA-861 tag 0x02).
    size_t blocks = len / 128;
    for (size_t blk = 1; blk < blocks && blk <= 4; ++blk) {
        const uint8_t *ext = edid + blk * 128;
        if (ext[0] != 0x02)
            continue;
        uint8_t dtd_off = ext[2];
        if (dtd_off > 4 && dtd_off <= 127) {
            size_t pos = 4;
            while (pos < dtd_off) {
                uint8_t hdr = ext[pos++];
                uint8_t tag = (hdr >> 5) & 0x07;
                uint8_t blen = hdr & 0x1f;
                if (pos + blen > dtd_off)
                    break;
                if (tag == 2) { // Video Data Block
                    for (uint8_t j = 0; j < blen; ++j) {
                        uint8_t svd = ext[pos + j];
                        uint8_t vic = svd & 0x7f;
                        int native = (svd & 0x80) != 0;
                        if (vic >= 1 && vic <= 127)
                            sysfs_add_cta_vic(vic, native, out);
                    }
                }
                pos += blen;
            }
        }
        if (dtd_off >= 4) {
            for (size_t off = dtd_off; off + 18 <= 127; off += 18) {
                if (ext[off] == 0 && ext[off + 1] == 0)
                    break;
                sysfs_parse_dtd(ext + off, 0, out);
            }
        }
    }
}

static void sysfs_parse_modes_file(const char *path, struct display_output *out) {
    FILE *f = fopen(path, "r");
    if (!f)
        return;
    char line[128];
    int first = 1;
    while (fgets(line, sizeof(line), f)) {
        unsigned w = 0, h = 0;
        char suffix = 0;
        unsigned hz = 0;
        int n = sscanf(line, "%ux%u%c%u", &w, &h, &suffix, &hz);
        if (n >= 2 && w > 0 && h > 0) {
            uint32_t mhz = (n == 4 && hz >= 20 && hz <= 500) ? hz * 1000u : 60000u;
            uint32_t flags = (first && out->modes == 0) ? 1u : 0u;
            if (n >= 3 && suffix == 'i')
                flags |= 2u;
            // If EDID already gave us at least one exact refresh rate for this WxH,
            // do not inject a duplicate synthetic 60 Hz fallback for that same WxH.
            int have_same_wh = 0;
            if (n < 4) {
                for (unsigned i = 0; i < out->modes && i < DISPLAY_MODES; ++i) {
                    if (out->advertised[i].width == w && out->advertised[i].height == h) {
                        have_same_wh = 1;
                        break;
                    }
                }
            }
            if (!have_same_wh)
                sysfs_add_mode(out, w, h, mhz, flags);
            first = 0;
        }
    }
    fclose(f);
}

static int sysfs_cmp_names(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

typedef void (*sysfs_probe_fn)(const char *status_path, void *ctx);

static inline void sysfs_trigger_detect(const char *status_path, void *ctx) {
    (void)ctx;
    int fd = open(status_path, O_WRONLY | O_CLOEXEC);
    if (fd < 0)
        return;
    ssize_t wr = write(fd, "detect\n", 7);
    (void)wr;
    close(fd);
}

static uint32_t sysfs_read_status(const char *status_path) {
    FILE *sf = fopen(status_path, "r");
    if (!sf)
        return 3; // DRM_MODE_UNKNOWNCONNECTION
    uint32_t conn = 3;
    char st[32] = {0};
    if (fgets(st, sizeof(st), sf)) {
        if (!strncmp(st, "connected", 9))
            conn = 1; // DRM_MODE_CONNECTED
        else if (!strncmp(st, "disconnected", 12))
            conn = 2; // DRM_MODE_DISCONNECTED
    }
    fclose(sf);
    return conn;
}

static void sysfs_populate_modes(const char *sysfs_drm_dir, const char *conn_name,
                                 struct display_output *d) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s/edid", sysfs_drm_dir, conn_name);
    FILE *ef = fopen(path, "rb");
    if (ef) {
        uint8_t edid[512];
        size_t got = fread(edid, 1, sizeof(edid), ef);
        fclose(ef);
        if (got >= 128)
            sysfs_parse_edid(edid, got, d);
    }
    snprintf(path, sizeof(path), "%s/%s/modes", sysfs_drm_dir, conn_name);
    sysfs_parse_modes_file(path, d);
}

static int inventory_sysfs_at_with_probe(const char *sysfs_drm_dir, const char *card_name,
                                         struct display_inventory *report, int force_detect,
                                         sysfs_probe_fn probe, void *probe_ctx) {
    DIR *dir = opendir(sysfs_drm_dir);
    if (!dir)
        return -1;
    size_t prefix_len = strlen(card_name);
    char *names[64];
    size_t name_count = 0;
    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL && name_count < 64) {
        if (strncmp(ent->d_name, card_name, prefix_len) != 0)
            continue;
        if (ent->d_name[prefix_len] != '-')
            continue;
        uint32_t dtype = 0, didx = 0;
        if (sysfs_parse_connector_name(ent->d_name + prefix_len + 1, &dtype, &didx) != 0)
            continue;
        char *dup = strdup(ent->d_name);
        if (dup)
            names[name_count++] = dup;
    }
    closedir(dir);
    qsort(names, name_count, sizeof(names[0]), sysfs_cmp_names);

    memset(report, 0, sizeof(*report));
    memcpy(report->tag, DISPLAY_QUERY, 4);
    report->outputs = (uint32_t)name_count;

    for (size_t i = 0; i < name_count && i < DISPLAY_OUTPUTS; ++i) {
        struct display_output *d = &report->items[i];
        d->connector = (uint32_t)(i + 1);
        (void)sysfs_parse_connector_name(names[i] + prefix_len + 1, &d->type, &d->index);

        char path[512];
        snprintf(path, sizeof(path), "%s/%s/status", sysfs_drm_dir, names[i]);
        if (force_detect && probe) {
            probe(path, probe_ctx);
        }
        d->connection = sysfs_read_status(path);

        if (d->connection == 1) {
            sysfs_populate_modes(sysfs_drm_dir, names[i], d);
        }
        if (!force_detect && probe &&
            (d->connection == 3 || (d->connection == 1 && d->modes == 0))) {
            probe(path, probe_ctx);
            d->connection = sysfs_read_status(path);
            if (d->connection == 1) {
                d->modes = 0;
                memset(d->advertised, 0, sizeof(d->advertised));
                sysfs_populate_modes(sysfs_drm_dir, names[i], d);
            }
        }
    }

    for (size_t i = 0; i < name_count; ++i)
        free(names[i]);
    return 0;
}

static inline int inventory_sysfs_at(const char *sysfs_drm_dir, const char *card_name,
                                     struct display_inventory *report) {
    return inventory_sysfs_at_with_probe(sysfs_drm_dir, card_name, report, 0, NULL, NULL);
}

static inline int inventory_sysfs(const char *card_name, struct display_inventory *report) {
    return inventory_sysfs_at_with_probe("/sys/class/drm", card_name, report, 0,
                                         sysfs_trigger_detect, NULL);
}

static inline int inventory_sysfs_refresh(const char *card_name, struct display_inventory *report) {
    return inventory_sysfs_at_with_probe("/sys/class/drm", card_name, report, 1,
                                         sysfs_trigger_detect, NULL);
}
