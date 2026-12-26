//! Pure-safe, zero-allocation hot-path helpers for CranOS bare-metal `/config`, `/zygote/status`,
//! App Installer JSON streaming, Windows/Steam executable scoring, and UTF-8 excerpt slicing.

#![forbid(unsafe_code)]

use alloc::string::String;
use core::fmt::Write as _;

use crate::app_model::ContainerProfile;
use crate::block_volume::Id;
use crate::capture_storage::WritableVolumeInfo;
use crate::installer::{BuilderCapabilities, BuilderPresence, InstallStage};
use crate::keyboard::Layout;
use crate::linux_app::{Entry, OpenVrRuntime};
use crate::live_surface_batch::{write_hex_lower, write_json_escaped_rfc8259, write_opt_u32};
use crate::render::Backend;
use crate::system_config::{
    BootApp, LaunchPersistence, SystemConfig, codec_as_str, container_key_eq, write_container_key,
};
use crate::time_zone::Zone;
use crate::vfs_bridge::ContainerMount;
use crate::zygote::{ZygoteAppState, ZygoteGroupTable};

const IGNORED_PROGRAM_FILES_DIRS: [&str; 13] = [
    "common files",
    "windowsapps",
    "windows defender",
    "windows nt",
    "windows mail",
    "windows multimedia platform",
    "windows photo viewer",
    "windows portable devices",
    "windows security",
    "internet explorer",
    "reference assemblies",
    "msbuild",
    "steam",
];

/// Writes a quoted, RFC 8259 JSON-escaped string directly into `out`.
#[inline]
pub fn write_json_str(out: &mut String, s: &str) {
    out.push('"');
    write_json_escaped_rfc8259(out, s);
    out.push('"');
}

/// Writes `null` or a quoted, RFC 8259 JSON-escaped string directly into `out`.
#[inline]
pub fn write_json_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => write_json_str(out, v),
        None => out.push_str("null"),
    }
}

/// Writes `null` or a decimal `u64` directly into `out`.
#[inline]
pub fn write_json_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

/// Writes `null` or a decimal `usize` directly into `out`.
#[inline]
pub fn write_json_opt_usize(out: &mut String, v: Option<usize>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

/// Writes `null` or a decimal `i32` directly into `out`.
#[inline]
pub fn write_json_opt_i32(out: &mut String, v: Option<i32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

/// Writes a JSON array of RFC 8259 escaped strings directly into `out`.
pub fn write_json_str_slice(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_str(out, item);
    }
    out.push(']');
}

/// Writes `{"message":"...","ok":true}\n` matching `serde_json::json!` key order with no temporaries.
pub fn write_json_ok_message_line(out: &mut String, message: &str) {
    out.push_str(r#"{"message":"#);
    write_json_str(out, message);
    out.push_str(",\"ok\":true}\n");
}

/// Writes `{"error":"...","ok":false}\n` matching `serde_json::json!` key order with no temporaries.
pub fn write_json_err_message_line(out: &mut String, error: &str) {
    out.push_str(r#"{"error":"#);
    write_json_str(out, error);
    out.push_str(",\"ok\":false}\n");
}

#[inline(never)]
fn write_volume_id_hex_quoted(out: &mut String, id: Id) {
    let header = id.header(0);
    out.push('"');
    write_hex_lower(out, &header[8..24]);
    out.push('"');
}

fn write_layout_ids_quoted(out: &mut String, layouts: &[Layout]) {
    out.push('"');
    for (i, layout) in layouts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_json_escaped_rfc8259(out, layout.id());
    }
    out.push('"');
}

/// Borrowed view of one NVMe disk entry serialized inside `/config` `"disks"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigDiskRow<'a> {
    /// Zero-based disk index.
    pub disk_idx: usize,
    /// Human-readable NVMe model string.
    pub model: &'a str,
    /// NVMe namespace ID.
    pub nsid: u32,
    /// Logical sector size in bytes.
    pub sector_size: usize,
    /// Total capacity in MiB.
    pub size_mib: u64,
    /// PCI `(bus, device, function)` address.
    pub pci_loc: (u8, u8, u8),
}

/// Borrowed view of one `CRANVOL1` home volume serialized inside `/config` `"volumes"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigVolumeRow<'a> {
    /// 32-char lowercase hex volume ID.
    pub id_hex: &'a str,
    /// Backing kind label (`gpt`, `raw`, `file`).
    pub kind: &'a str,
    /// Disk index carrying the volume.
    pub disk_idx: usize,
    /// Optional 1-based GPT partition index.
    pub gpt_part: Option<usize>,
    /// Optional host file path for file-backed volumes.
    pub file_path: Option<&'a str>,
    /// Human-readable display location.
    pub location: &'a str,
    /// Short volume name.
    pub short_name: &'a str,
    /// Capacity in MiB.
    pub size_mib: u64,
    /// Whether another volume shares the same ID.
    pub duplicate: bool,
    /// Labels of catalog entries bound to this volume.
    pub bound_apps: &'a [String],
}

/// Borrowed view of one discovered ext4 container image serialized inside `/config` `"discovered_images"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConfigImageRow<'a> {
    /// Container image stem name.
    pub image: &'a str,
    /// Full disk path.
    pub path: &'a str,
    /// Image size in MiB.
    pub size_mib: u64,
    /// Discovered program names inside the image.
    pub programs: &'a [String],
    /// Whether the image includes a `/home` directory.
    pub has_home: bool,
    /// Whether the image has audio support.
    pub has_audio: bool,
    /// Whether the image supports read-only VFS grants.
    pub has_vfs_ro: bool,
    /// Whether the image includes the Venus Vulkan driver.
    pub has_venus_core: bool,
    /// Whether the image includes VR audio forwarding.
    pub has_vr_audio: bool,
}

/// Aggregated borrowed inputs for streaming the complete `/config` JSON document without heap churn.
pub struct ConfigStatusView<'a, I, D, V> {
    /// Configuration file store path (`STORE_PATH`).
    pub store_path: &'a str,
    /// Current persisted system configuration snapshot.
    pub cfg: &'a SystemConfig,
    /// Pre-resolved dock boot apps (`cfg.dock.programs()`).
    pub dock_apps: &'a [BootApp],
    /// Active container catalog entries.
    pub catalog: &'a [Entry],
    /// Auto-detected time zone, if any.
    pub found_zone: Option<Zone>,
    /// Active keyboard layouts (`keyboard::layouts()`).
    pub active_layouts: &'a [Layout],
    /// Root path used for screenshots and recordings, if writable storage is available.
    pub captures_root: Option<&'a str>,
    /// Free space on the EFI system partition in MiB.
    pub esp_free_mib: Option<u64>,
    /// Total capacity of the EFI system partition in MiB.
    pub esp_total_mib: Option<u64>,
    /// Writable data volumes available for captures and installs.
    pub writable_volumes: &'a [WritableVolumeInfo],
    /// Iterator over discovered container images.
    pub discovered_images: I,
    /// Iterator over NVMe disks.
    pub disks: D,
    /// Iterator over discovered `CRANVOL1` home volumes.
    pub volumes: V,
}

/// Streams the complete `/config` JSON object directly into `out`, reusing `scratch` for
/// container keys and encoded identifiers with exact `serde_json::json!` alphabetical key order.
pub fn write_system_config_json<'a, I, D, V>(
    out: &mut String,
    scratch: &mut String,
    view: ConfigStatusView<'a, I, D, V>,
) where
    I: IntoIterator<Item = ConfigImageRow<'a>>,
    D: IntoIterator<Item = ConfigDiskRow<'a>>,
    V: IntoIterator<Item = ConfigVolumeRow<'a>>,
{
    let cfg = view.cfg;

    // 1. "audio"
    out.push_str(r#"{"audio":{"headset_muted":"#);
    let _ = write!(
        out,
        r#"{},"headset_volume_pct":{},"mic_enabled":{},"mic_source":"#,
        cfg.audio.headset_muted, cfg.audio.headset_volume_pct, cfg.audio.mic_enabled,
    );
    write_json_str(out, cfg.audio.mic_source.as_str());
    let _ = write!(out, r#","muted":{},"output_sink":"#, cfg.audio.muted);
    write_json_str(out, cfg.audio.output_sink.as_str());
    let _ = write!(
        out,
        r#","speakers_muted":{},"speakers_volume_pct":{},"volume_pct":{}}}"#,
        cfg.audio.speakers_muted, cfg.audio.speakers_volume_pct, cfg.audio.volume_pct,
    );

    // 2. "boot_apps"
    out.push_str(r#","boot_apps":["#);
    write_boot_app_array(out, scratch, &cfg.boot_apps);
    out.push(']');

    // 3. "catalog"
    out.push_str(r#","catalog":["#);
    for (index, entry) in view.catalog.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        write_catalog_entry_json(out, scratch, index, entry, cfg);
    }
    out.push(']');

    // 4. "container_prefs"
    out.push_str(r#","container_prefs":["#);
    for (i, pref) in cfg.containers.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let in_catalog = view.catalog.iter().any(|e| container_key_eq(e, &pref.key));
        let _ = write!(out, r#"{{"in_catalog":{in_catalog},"key":"#);
        write_json_str(out, &pref.key);
        out.push_str(r#","persistence":"#);
        write_json_str(out, pref.persistence.as_str());
        out.push('}');
    }
    out.push(']');

    // 5. "cranos_storage"
    out.push_str(r#","cranos_storage":{"captures_root":"#);
    write_json_opt_str(out, view.captures_root);
    out.push_str(r#","esp_free_mib":"#);
    write_json_opt_u64(out, view.esp_free_mib);
    out.push_str(r#","esp_total_mib":"#);
    write_json_opt_u64(out, view.esp_total_mib);
    out.push_str(r#","recordings_dir":"#);
    match view.captures_root {
        Some(r) => {
            out.push('"');
            write_json_escaped_rfc8259(out, r);
            out.push_str("/Videos/Recordings\"");
        }
        None => out.push_str("null"),
    }
    out.push_str(r#","screenshots_dir":"#);
    match view.captures_root {
        Some(r) => {
            out.push('"');
            write_json_escaped_rfc8259(out, r);
            out.push_str("/Pictures/Screenshots\"");
        }
        None => out.push_str("null"),
    }
    out.push_str(r#","writable_volumes":["#);
    for (i, w) in view.writable_volumes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            r#"{{"disk":{},"free_mib":{},"label":"#,
            w.disk_idx,
            w.free_bytes >> 20,
        );
        write_json_str(out, &w.label);
        out.push_str(r#","mount":"#);
        write_json_str(out, &w.mount);
        let _ = write!(
            out,
            r#","part":{},"total_mib":{}}}"#,
            w.part_num,
            w.total_bytes >> 20,
        );
    }
    out.push_str("]}");

    // 6. "desktop"
    out.push_str(r#","desktop":{"accent":"#);
    write_json_str(out, cfg.look.accent.as_str());
    out.push_str(r#","appearance":"#);
    write_json_str(out, cfg.look.appearance.as_str());
    out.push('}');

    // 7. "discovered_images"
    out.push_str(r#","discovered_images":["#);
    for (i, img) in view.discovered_images.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            r#"{{"has_audio":{},"has_home":{},"has_venus_core":{},"has_vfs_ro":{},"has_vr_audio":{},"image":"#,
            img.has_audio, img.has_home, img.has_venus_core, img.has_vfs_ro, img.has_vr_audio,
        );
        write_json_str(out, img.image);
        out.push_str(r#","path":"#);
        write_json_str(out, img.path);
        out.push_str(r#","programs":"#);
        write_json_str_slice(out, img.programs);
        let _ = write!(out, r#","size_mib":{}}}"#, img.size_mib);
    }
    out.push(']');

    // 8. "disks"
    out.push_str(r#","disks":["#);
    for (i, d) in view.disks.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, r#"{{"disk":{},"model":"#, d.disk_idx);
        write_json_str(out, d.model);
        let _ = write!(
            out,
            r#","nsid":{},"pci":"{:02x}:{:02x}.{}","sector_size":{},"size_mib":{}}}"#,
            d.nsid, d.pci_loc.0, d.pci_loc.1, d.pci_loc.2, d.sector_size, d.size_mib,
        );
    }
    out.push(']');

    // 9. "dock"
    out.push_str(r#","dock":["#);
    write_boot_app_array(out, scratch, view.dock_apps);
    out.push(']');

    // 10. "gpu"
    out.push_str(r#","gpu":{"mode":"#);
    write_json_str(out, cfg.gpu_mode.as_str());
    out.push('}');

    // 11. "intents"
    out.push_str(r#","intents":["#);
    for (i, b) in cfg.intents.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(r#"{"media":"#);
        write_json_str(out, b.media.mime());
        out.push_str(r#","target":"#);
        scratch.clear();
        if b.target.write_encoded(scratch).is_err() {
            scratch.clear();
        }
        write_json_str(out, scratch);
        out.push_str(r#","verb":"#);
        write_json_str(out, b.verb.as_str());
        out.push('}');
    }
    out.push(']');

    // 12. "keyboard"
    out.push_str(r#","keyboard":{"chosen":"#);
    write_layout_ids_quoted(out, &cfg.keyboard_layouts);
    out.push_str(r#","layouts":"#);
    write_layout_ids_quoted(out, view.active_layouts);
    out.push('}');

    // 13. "store_path"
    out.push_str(r#","store_path":"#);
    write_json_str(out, view.store_path);

    // 14. "time"
    out.push_str(r#","time":{"clock":"#);
    write_json_str(out, cfg.time.clock.as_str());
    out.push_str(r#","found":"#);
    write_json_opt_str(out, view.found_zone.map(Zone::name));
    let _ = write!(out, r#","network":{},"zone":"#, cfg.time.network);
    write_json_opt_str(out, cfg.time.zone.map(Zone::name));
    out.push('}');

    // 15. "volumes"
    out.push_str(r#","volumes":["#);
    for (i, v) in view.volumes.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(r#"{"bound_apps":"#);
        write_json_str_slice(out, v.bound_apps);
        let _ = write!(
            out,
            r#","disk":{},"duplicate":{},"file_path":"#,
            v.disk_idx, v.duplicate
        );
        write_json_opt_str(out, v.file_path);
        out.push_str(r#","gpt_part":"#);
        write_json_opt_usize(out, v.gpt_part);
        out.push_str(r#","id":"#);
        write_json_str(out, v.id_hex);
        out.push_str(r#","kind":"#);
        write_json_str(out, v.kind);
        out.push_str(r#","location":"#);
        write_json_str(out, v.location);
        out.push_str(r#","short_name":"#);
        write_json_str(out, v.short_name);
        let _ = write!(out, r#","size_mib":{}}}"#, v.size_mib);
    }
    out.push(']');

    // 16. "vr"
    out.push_str(r#","vr":{"bitrate_mbps":"#);
    write_opt_u32(out, cfg.vr.stream.bitrate_mbps);
    out.push_str(r#","codec":"#);
    write_json_str(out, codec_as_str(cfg.vr.stream.preferred_codec));
    let _ = write!(
        out,
        r#","floor_offset_mm":{},"fps":{},"predict_poses":{},"runtime":"#,
        cfg.vr.floor_offset_mm, cfg.vr.stream.refresh_hz, cfg.vr.stream.predict_poses,
    );
    write_json_str(out, cfg.vr.runtime.as_str());
    out.push_str(r#","runtime_label":"#);
    write_json_str(out, cfg.vr.runtime.label());
    let _ = write!(out, r#","scale_pct":{}}}"#, cfg.vr.stream.scale_pct);

    // 17. "windows"
    let _ = write!(out, r#","windows":{{"processors":{}}}}}"#, cfg.windows_processors());
}

fn write_boot_app_array(out: &mut String, scratch: &mut String, apps: &[BootApp]) {
    let mut wrote_any = false;
    for app in apps {
        scratch.clear();
        if app.write_encoded(scratch).is_ok() {
            if wrote_any {
                out.push(',');
            }
            write_json_str(out, scratch);
            wrote_any = true;
        }
    }
}

fn write_catalog_entry_json(
    out: &mut String,
    key_scratch: &mut String,
    index: usize,
    entry: &Entry,
    cfg: &SystemConfig,
) {
    key_scratch.clear();
    let _ = write_container_key(entry, key_scratch);
    let default_mode = if cfg.default_temporary(entry) {
        "temporary"
    } else {
        "saved"
    };
    let boot_on_start = cfg.container_boot_on_start(entry);
    let override_mode = cfg
        .container_persistence(key_scratch)
        .map(LaunchPersistence::as_str);
    let render_str = match entry.render {
        Some(Backend::Venus) => Some("venus"),
        Some(Backend::DirectGpu) => Some("direct"),
        Some(Backend::Hardware) => Some("gpu"),
        Some(Backend::Reference) => Some("cpu"),
        None => None,
    };
    let openvr_str = match entry.openvr {
        Some(OpenVrRuntime::OpenComposite) => Some("opencomposite"),
        Some(OpenVrRuntime::SteamVr) => Some("steamvr"),
        None => None,
    };

    let _ = write!(
        out,
        r#"{{"allow_grants":{},"audio":{},"boot_on_start":{},"clipboard_policy":"#,
        entry.allow_grants, entry.audio, boot_on_start,
    );
    write_json_str(out, entry.clipboard_policy.as_str());
    out.push_str(r#","default_persistence":"#);
    write_json_str(out, default_mode);
    let _ = write!(
        out,
        r#","has_home":{},"home_dir":"#,
        entry.has_persistent_home()
    );
    write_json_opt_str(out, entry.home_dir.as_deref());
    out.push_str(r#","home_id":"#);
    match entry.home {
        Some(id) => write_volume_id_hex_quoted(out, id),
        None => out.push_str("null"),
    }
    out.push_str(r#","image":"#);
    write_json_str(out, entry.image());
    let _ = write!(
        out,
        r#","index":{},"keep_memory":{},"key":"#,
        index, entry.keep_memory
    );
    write_json_str(out, key_scratch);
    out.push_str(r#","label":"#);
    write_json_str(out, &entry.label);
    let _ = write!(out, r#","memory_mib":{},"mounts":["#, entry.memory_mib);
    for (mi, m) in entry.mounts.iter().enumerate() {
        if mi > 0 {
            out.push(',');
        }
        out.push_str(r#"{"alias":"#);
        write_json_str(out, &m.alias);
        out.push_str(r#","host_path":"#);
        write_json_str(out, &m.host_path);
        out.push_str(r#","mode":"#);
        write_json_str(out, m.mode.as_str());
        out.push('}');
    }
    let _ = write!(out, r#"],"nvenc":{},"openvr":"#, entry.nvenc);
    write_json_opt_str(out, openvr_str);
    out.push_str(r#","override":"#);
    write_json_opt_str(out, override_mode);
    out.push_str(r#","program":"#);
    write_json_str(out, entry.program());
    out.push_str(r#","render":"#);
    write_json_opt_str(out, render_str);
    out.push_str(r#","share_group":"#);
    write_json_opt_str(out, entry.share_group.as_deref());
    let _ = write!(
        out,
        r#","vcpus":{},"vfs_ro":{},"vrbus":{},"web":{}}}"#,
        entry.vcpus, entry.vfs_ro, entry.vrbus, entry.web,
    );
}

/// Borrowed view of one active shared Zygote host group serialized inside `/zygote/status`.
#[derive(Clone, Copy, Debug)]
pub struct ZygoteGroupStatusView<'a> {
    /// Bound surface ID of the shared Zygote host VM.
    pub surface_id: u64,
    /// Shared group state table.
    pub table: &'a ZygoteGroupTable,
}

/// Streams `/zygote/status` JSON directly into `out` with exact `serde_json::json!` alphabetical
/// key order and zero intermediate `serde_json::Value` allocations.
pub fn write_zygote_status_json<'a>(
    out: &mut String,
    groups: impl IntoIterator<Item = ZygoteGroupStatusView<'a>>,
) {
    out.push_str(r#"{"groups":["#);
    for (gi, g) in groups.into_iter().enumerate() {
        if gi > 0 {
            out.push(',');
        }
        let t = g.table;
        let _ = write!(out, r#"{{"active_apps":{},"apps":["#, t.active_app_count());
        for (ai, a) in t.apps().iter().enumerate() {
            if ai > 0 {
                out.push(',');
            }
            let (st, code) = match a.state {
                ZygoteAppState::Spawning => ("spawning", None),
                ZygoteAppState::Running => ("running", None),
                ZygoteAppState::Exited(c) => ("exited", Some(c)),
                ZygoteAppState::Failed(e) => ("failed", Some(e)),
            };
            let _ = write!(out, r#"{{"app_id":{},"code":"#, a.app_id);
            write_json_opt_i32(out, code);
            out.push_str(r#","label":"#);
            write_json_str(out, &a.label);
            let _ = write!(out, r#","pid":{},"program":"#, a.guest_pid);
            write_json_str(out, &a.program);
            let _ = write!(
                out,
                r#","spawn_us":{},"state":"{st}","surface_id":{}}}"#,
                a.spawn_us, a.surface_id,
            );
        }
        let _ = write!(
            out,
            r#"],"caps":{},"generation":{},"group":"#,
            t.capabilities, t.generation,
        );
        write_json_str(out, &t.group);
        out.push_str(r#","image":"#);
        write_json_str(out, &t.image);
        let _ = write!(
            out,
            r#","last_spawn_us":{},"ready":{},"surface_id":{},"total_spawns":{}}}"#,
            t.last_spawn_us, t.ready, g.surface_id, t.total_spawns,
        );
    }
    out.push_str("]}");
}

/// Formats container mounts as `"alias:mode,alias2:mode2"` directly into `out` (cleared first).
pub fn write_mounts_csv_into(mounts: &[ContainerMount], out: &mut String) {
    out.clear();
    if mounts.is_empty() {
        return;
    }
    let needed: usize = mounts
        .iter()
        .map(|m| m.alias.len() + 1 + m.mode.as_str().len())
        .sum::<usize>()
        + mounts.len().saturating_sub(1);
    if out.capacity() < needed {
        out.reserve(needed);
    }
    for (i, m) in mounts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&m.alias);
        out.push(':');
        out.push_str(m.mode.as_str());
    }
}

/// Formats space-separated command arguments directly into `out` (cleared first).
pub fn write_args_joined_into(args: &[String], out: &mut String) {
    out.clear();
    if args.is_empty() {
        return;
    }
    let needed: usize = args.iter().map(String::len).sum::<usize>() + args.len().saturating_sub(1);
    if out.capacity() < needed {
        out.reserve(needed);
    }
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(arg);
    }
}

/// Formats the legacy shared-image fallback notice directly into `out`, returning `false` when no
/// waiting labels were present.
pub fn write_zygote_waiting_notice_into<'a>(
    waiting: impl Iterator<Item = &'a str>,
    running_label: &str,
    out: &mut String,
) -> bool {
    out.clear();
    let mut any = false;
    for label in waiting {
        if any {
            out.push_str(", ");
        }
        out.push_str(label);
        any = true;
    }
    if !any {
        return false;
    }
    let _ = write!(
        out,
        " did not start. The container image is too old for two applications. Close {running_label} first."
    );
    true
}

/// Borrowed view of one package search hit serialized inside App Installer JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstallerHitView<'a> {
    /// Package name.
    pub name: &'a str,
    /// Package version or repo label.
    pub version: &'a str,
    /// Repository name (`extra`, `core`, `aur`, ...).
    pub repo: &'a str,
    /// Source string (`official` or `aur`).
    pub source: &'a str,
    /// Short package description.
    pub description: &'a str,
    /// AUR vote count (0 for official repo hits).
    pub votes: u32,
}

/// Borrowed view of an active package install serialized inside App Installer JSON.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveInstallView<'a> {
    /// Unique non-zero install job ID.
    pub job_id: u64,
    /// Package name being installed.
    pub package: &'a str,
    /// Current install lifecycle stage.
    pub stage: InstallStage,
    /// Number of packages downloaded/built so far.
    pub item_count: u16,
    /// Elapsed wall seconds.
    pub elapsed_secs: u64,
    /// Whether the install can still be cancelled.
    pub can_cancel: bool,
    /// Human-readable stage description.
    pub description: &'a str,
}

/// Aggregated borrowed inputs for streaming the App Installer status/search JSON response.
pub struct InstallerSnapshotView<'a, H> {
    /// Active search query string.
    pub query: &'a str,
    /// Whether an async package search is in flight.
    pub searching: bool,
    /// Status banner text.
    pub status: &'a str,
    /// Optional error message.
    pub error: Option<&'a str>,
    /// Selected package name, if any.
    pub selected_pkg: Option<&'a str>,
    /// Target container profile ID, if installing into an existing container.
    pub target_container: Option<&'a str>,
    /// Whether the UI currently prompts for target container confirmation.
    pub asks_target: bool,
    /// Requested internet access capability.
    pub web: bool,
    /// Requested Venus GPU capability.
    pub gpu: bool,
    /// Requested audio capability.
    pub audio: bool,
    /// Requested persistent home directory.
    pub persistent_home: bool,
    /// Requested automatic clipboard sharing.
    pub auto_clipboard: bool,
    /// Currently installing package name, if any.
    pub installing: Option<&'a str>,
    /// Whether `pkgbuilder.img` is ready.
    pub builder_available: bool,
    /// Optional readiness notice for `pkgbuilder.img`.
    pub builder_notice: Option<&'a str>,
    /// Probed builder capability flags.
    pub builder_caps: &'a BuilderCapabilities,
    /// Optional home-volume notice.
    pub home_notice: Option<&'a str>,
    /// Optional reason blocking install start.
    pub install_block_reason: Option<&'a str>,
    /// Optional live install progress snapshot.
    pub active_install: Option<ActiveInstallView<'a>>,
    /// Iterator over visible search/featured package hits.
    pub results: H,
}

/// Streams the App Installer JSON snapshot directly into `out` with exact `serde_json::json!`
/// alphabetical key order and zero intermediate `serde_json::Value` allocations.
pub fn write_installer_snapshot_json<'a, H>(out: &mut String, view: InstallerSnapshotView<'a, H>)
where
    H: IntoIterator<Item = InstallerHitView<'a>>,
{
    // 1. "active_install"
    out.push_str(r#"{"active_install":"#);
    match view.active_install {
        None => out.push_str("null"),
        Some(a) => {
            let _ = write!(out, r#"{{"can_cancel":{},"description":"#, a.can_cancel);
            write_json_str(out, a.description);
            let _ = write!(
                out,
                r#","elapsed_secs":{},"item_count":{},"job_id":{},"job_id_str":"{}","package":"#,
                a.elapsed_secs, a.item_count, a.job_id, a.job_id,
            );
            write_json_str(out, a.package);
            out.push_str(r#","stage":"#);
            write_json_str(out, a.stage.as_str());
            out.push_str(r#","stage_label":"#);
            write_json_str(out, a.stage.label());
            out.push('}');
        }
    }

    // 2. "builder_available"
    let _ = write!(out, r#","builder_available":{}"#, view.builder_available);

    // 3. "builder_capabilities"
    let caps = view.builder_caps;
    let presence = match caps.presence {
        BuilderPresence::Unknown => "unknown",
        BuilderPresence::Missing => "missing",
        BuilderPresence::CatalogMissingDisk => "catalog_missing_disk",
        BuilderPresence::Ready => "ready",
    };
    let _ = write!(
        out,
        r#","builder_capabilities":{{"aur":{},"auto_discovered":{},"disk_path":"#,
        caps.supports_aur, caps.auto_discovered,
    );
    write_json_opt_str(out, caps.disk_path.as_deref());
    let _ = write!(
        out,
        r#","list":{},"names":{},"presence":"{presence}","venus":{}}}"#,
        caps.supports_list, caps.supports_names, caps.supports_venus,
    );

    // 4. "builder_notice"
    out.push_str(r#","builder_notice":"#);
    write_json_opt_str(out, view.builder_notice);

    // 5. "error"
    out.push_str(r#","error":"#);
    write_json_opt_str(out, view.error);

    // 6. "home_notice"
    out.push_str(r#","home_notice":"#);
    write_json_opt_str(out, view.home_notice);

    // 7. "install_block_reason"
    out.push_str(r#","install_block_reason":"#);
    write_json_opt_str(out, view.install_block_reason);

    // 8. "installing"
    out.push_str(r#","installing":"#);
    write_json_opt_str(out, view.installing);

    // 9. "options"
    let _ = write!(
        out,
        r#","options":{{"asks_target":{},"audio":{},"auto_clipboard":{},"gpu":{},"persistent_home":{},"target_container":"#,
        view.asks_target, view.audio, view.auto_clipboard, view.gpu, view.persistent_home,
    );
    write_json_opt_str(out, view.target_container);
    let _ = write!(out, r#","web":{}}}"#, view.web);

    // 10. "query"
    out.push_str(r#","query":"#);
    write_json_str(out, view.query);

    // 11. "results"
    out.push_str(r#","results":["#);
    for (i, h) in view.results.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(r#"{"description":"#);
        write_json_str(out, h.description);
        out.push_str(r#","name":"#);
        write_json_str(out, h.name);
        out.push_str(r#","repo":"#);
        write_json_str(out, h.repo);
        out.push_str(r#","source":"#);
        write_json_str(out, h.source);
        out.push_str(r#","version":"#);
        write_json_str(out, h.version);
        let _ = write!(out, r#","votes":{}}}"#, h.votes);
    }
    out.push(']');

    // 12. "searching"
    let _ = write!(out, r#","searching":{}"#, view.searching);

    // 13. "selected_pkg"
    out.push_str(r#","selected_pkg":"#);
    write_json_opt_str(out, view.selected_pkg);

    // 14. "status"
    out.push_str(r#","status":"#);
    write_json_str(out, view.status);
    out.push('}');
}

/// Borrowed view of the builder job payload written to `open/craninst.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstallerJobView<'a> {
    /// Non-zero install job ID.
    pub job_id: u64,
    /// Package name to build/install.
    pub package: &'a str,
    /// Package source (`official` or `aur`).
    pub source: &'a str,
    /// Target container image stem.
    pub image: &'a str,
    /// Existing programs already in `image`.
    pub programs: &'a [String],
    /// Whether adding into an existing container profile.
    pub add: bool,
    /// Existing `cran-packages-v1` manifest content, if any.
    pub installed: Option<&'a str>,
    /// Enable internet access in the resulting image.
    pub web: bool,
    /// Enable Venus GPU support in the resulting image.
    pub gpu: bool,
    /// Whether existing programs in the image already use Venus GPU.
    pub gpu_in_use: bool,
    /// Enable audio support in the resulting image.
    pub audio: bool,
}

/// Streams the `open/craninst.json` builder job payload directly into `out` with exact
/// `serde_json::json!` alphabetical key order.
pub fn write_installer_job_json(out: &mut String, job: &InstallerJobView<'_>) {
    let _ = write!(
        out,
        r#"{{"add":{},"audio":{},"gpu":{},"gpu_in_use":{},"image":"#,
        job.add, job.audio, job.gpu, job.gpu_in_use,
    );
    write_json_str(out, job.image);
    out.push_str(r#","installed":"#);
    write_json_opt_str(out, job.installed);
    let _ = write!(out, r#","job_id":{},"package":"#, job.job_id);
    write_json_str(out, job.package);
    out.push_str(r#","program":"#);
    write_json_opt_str(out, job.programs.first().map(String::as_str));
    out.push_str(r#","programs":"#);
    write_json_str_slice(out, job.programs);
    out.push_str(r#","source":"#);
    write_json_str(out, job.source);
    let _ = write!(out, r#","web":{}}}"#, job.web);
}

/// Percent-encodes `input` (RFC 3986 unreserved passthrough, `%XX` uppercase hex) directly into
/// `out` (cleared first) without temporary per-byte `String` allocations.
pub fn write_percent_encoded_into(input: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    out.clear();
    if out.capacity() < input.len() {
        out.reserve(input.len());
    }
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
    }
}

/// Streams the installer's container-target impact note directly into `out` (cleared first),
/// eliminating intermediate `Vec<&str>` and `join()` allocations.
pub fn write_target_note_into<'a>(
    target: &ContainerProfile,
    others: impl Iterator<Item = &'a str>,
    is_aur: bool,
    out: &mut String,
) {
    out.clear();
    let _ = write!(
        out,
        "Adds the package to {}.img. The settings come from '{}'.",
        target.image, target.label,
    );
    let mut wrote_other = false;
    for other in others {
        if !wrote_other {
            out.push_str(" The image is also used by ");
            wrote_other = true;
        } else {
            out.push_str(", ");
        }
        out.push_str(other);
    }
    if wrote_other {
        out.push('.');
    }
    if target.persistence == LaunchPersistence::Saved && target.home_dir.is_some() {
        out.push_str(" The applications of this container share one session and one home.");
    } else if target.persistence == LaunchPersistence::Temporary && target.mounts.is_empty() {
        out.push_str(" The applications of this container share one session.");
    }
    if is_aur {
        out.push_str(" The author of an AUR package can change every program in this image.");
    }
}

/// Returns `true` when `haystack` starts with `prefix` under ASCII case folding, with zero
/// heap allocations.
#[inline]
pub fn starts_with_ascii_ignore_case(haystack: &str, prefix: &str) -> bool {
    let hb = haystack.as_bytes();
    let pb = prefix.as_bytes();
    hb.len() >= pb.len() && hb[..pb.len()].eq_ignore_ascii_case(pb)
}

/// Returns `true` when `haystack` ends with `suffix` under ASCII case folding, with zero
/// heap allocations.
#[inline]
pub fn ends_with_ascii_ignore_case(haystack: &str, suffix: &str) -> bool {
    let hb = haystack.as_bytes();
    let sb = suffix.as_bytes();
    hb.len() >= sb.len() && hb[hb.len() - sb.len()..].eq_ignore_ascii_case(sb)
}

/// Returns `true` when `haystack` contains `needle` under ASCII case folding, with zero
/// heap allocations.
#[inline]
pub fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    let nb = needle.as_bytes();
    if nb.is_empty() {
        return true;
    }
    let hb = haystack.as_bytes();
    if hb.len() < nb.len() {
        return false;
    }
    hb.windows(nb.len()).any(|w| w.eq_ignore_ascii_case(nb))
}

/// Returns `true` when a Windows executable filename should be excluded from launcher discovery,
/// without allocating a lowercased `String`.
pub fn is_ignored_windows_exe(name: &str) -> bool {
    !ends_with_ascii_ignore_case(name, ".exe")
        || contains_ascii_ignore_case(name, "unins")
        || contains_ascii_ignore_case(name, "crash")
        || contains_ascii_ignore_case(name, "redist")
        || contains_ascii_ignore_case(name, "setup")
        || contains_ascii_ignore_case(name, "helper")
        || contains_ascii_ignore_case(name, "updater")
        || contains_ascii_ignore_case(name, "elevate")
        || contains_ascii_ignore_case(name, "-agent")
        || contains_ascii_ignore_case(name, "_agent")
        || contains_ascii_ignore_case(name, "-proxy")
        || contains_ascii_ignore_case(name, "_proxy")
        || contains_ascii_ignore_case(name, "maintenanceservice")
        || contains_ascii_ignore_case(name, "appbroker")
        || contains_ascii_ignore_case(name, "sso_handler")
        || ends_with_ascii_ignore_case(name, "cmd.exe")
        || ends_with_ascii_ignore_case(name, "svc.exe")
        || starts_with_ascii_ignore_case(name, "vc_")
}

/// Returns `true` when a top-level `Program Files` directory name is an OS/runtime directory
/// skipped during Windows app discovery, with zero heap allocations.
#[inline]
pub fn is_ignored_program_files_dir(dir_name: &str) -> bool {
    IGNORED_PROGRAM_FILES_DIRS
        .iter()
        .any(|ignored| dir_name.eq_ignore_ascii_case(ignored))
}

fn compact_alnum_eq(a: &str, b: &str) -> bool {
    let ia = a
        .bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase());
    let ib = b
        .bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase());
    ia.eq(ib)
}

fn compact_alnum_starts_with(haystack: &str, prefix: &str) -> bool {
    let mut ih = haystack
        .bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase());
    let ip = prefix
        .bytes()
        .filter(u8::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase());
    for pb in ip {
        match ih.next() {
            Some(hb) if hb == pb => {}
            _ => return false,
        }
    }
    true
}

fn compact_alnum_ends_with(haystack: &str, suffix: &str) -> bool {
    let mut ih = haystack
        .bytes()
        .rev()
        .filter(u8::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase());
    let is = suffix
        .bytes()
        .rev()
        .filter(u8::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase());
    for sb in is {
        match ih.next() {
            Some(hb) if hb == sb => {}
            _ => return false,
        }
    }
    true
}

/// Scores a candidate Windows `.exe` filename against its containing directory name using the
/// exact launcher heuristic (`100` / `90` / `70` / `40` / `10` / `30`) with zero heap allocations.
pub fn score_windows_exe(exe_name: &str, dir_name: &str) -> i32 {
    let stem = if ends_with_ascii_ignore_case(exe_name, ".exe") {
        &exe_name[..exe_name.len() - 4]
    } else {
        exe_name
    };
    let last_word = dir_name.split_whitespace().last().unwrap_or(dir_name);
    if stem.eq_ignore_ascii_case(dir_name) || compact_alnum_eq(stem, dir_name) {
        100
    } else if stem.eq_ignore_ascii_case(last_word) {
        90
    } else if compact_alnum_starts_with(stem, dir_name) || compact_alnum_ends_with(dir_name, stem) {
        70
    } else if contains_ascii_ignore_case(stem, "launcher")
        || contains_ascii_ignore_case(stem, "gui")
    {
        40
    } else if contains_ascii_ignore_case(stem, "daemon")
        || contains_ascii_ignore_case(stem, "service")
        || stem
            .as_bytes()
            .last()
            .is_some_and(|b| b.eq_ignore_ascii_case(&b'd'))
    {
        10
    } else {
        30
    }
}

/// Returns the prefix slice of `value` containing at most `max_chars` Unicode scalar values,
/// with zero heap allocations.
#[inline]
pub fn excerpt_str(value: &str, max_chars: usize) -> &str {
    match value.char_indices().nth(max_chars) {
        Some((idx, _)) => &value[..idx],
        None => value,
    }
}
