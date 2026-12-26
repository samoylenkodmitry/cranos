use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::app_config_bridge_hotpath::{
    ActiveInstallView, ConfigDiskRow, ConfigImageRow, ConfigStatusView, ConfigVolumeRow,
    InstallerHitView, InstallerJobView, InstallerSnapshotView, ZygoteGroupStatusView,
    contains_ascii_ignore_case, ends_with_ascii_ignore_case, excerpt_str,
    is_ignored_program_files_dir, is_ignored_windows_exe, score_windows_exe,
    starts_with_ascii_ignore_case, write_args_joined_into, write_installer_job_json,
    write_installer_snapshot_json, write_json_err_message_line, write_json_ok_message_line,
    write_mounts_csv_into, write_percent_encoded_into, write_system_config_json,
    write_target_note_into, write_zygote_status_json, write_zygote_waiting_notice_into,
};
use cranos_runtime::app_model::ContainerProfile;
use cranos_runtime::audio::{AudioConfig, MicSource, OutputSink};
use cranos_runtime::block_volume::Id;
use cranos_runtime::capture_storage::WritableVolumeInfo;
use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::desktop_look::{Accent, Appearance, DesktopLook};
use cranos_runtime::dock::DockItems;
use cranos_runtime::gpu_startup_policy::GpuModePreference;
use cranos_runtime::installer::{BuilderCapabilities, BuilderPresence, InstallStage};
use cranos_runtime::intent::{IntentBinding, IntentTarget, IntentVerb, MediaType, NativeHandler};
use cranos_runtime::keyboard::Layout;
use cranos_runtime::linux_app::{Entry, OpenVrRuntime};
use cranos_runtime::render::Backend;
use cranos_runtime::system_config::{
    BootApp, BuiltinBootApp, ContainerPref, LaunchPersistence, STORE_PATH, SystemConfig,
    VrRuntimePref, codec_as_str, container_key,
};
use cranos_runtime::time_zone::{ClockStyle, Zone};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};
use cranos_runtime::vr_bus::Codec;
use cranos_runtime::zygote::{ZygoteAppState, ZygoteEvent, ZygoteGroupTable, ZygoteHostCaps};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOC: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        TRACK_ALLOC.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        TRACK_ALLOC.with(|on| {
            if on.get() {
                REALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOC.with(|on| on.set(true));
    let out = f();
    TRACK_ALLOC.with(|on| on.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, allocs, reallocs, bytes)
}

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Int(i128),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Str(s) => {
                out.push('"');
                for ch in s.chars() {
                    match ch {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\u{0008}' => out.push_str("\\b"),
                        '\u{000c}' => out.push_str("\\f"),
                        '\n' => out.push_str("\\n"),
                        '\r' => out.push_str("\\r"),
                        '\t' => out.push_str("\\t"),
                        c if (c as u32) < 0x20 => {
                            let _ = write!(out, "\\u{:04x}", c as u32);
                        }
                        c => out.push(c),
                    }
                }
                out.push('"');
            }
            Self::Arr(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Self::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    JsonVal::Str(k.clone()).write_to(out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }
}

fn obj(pairs: impl IntoIterator<Item = (&'static str, JsonVal)>) -> JsonVal {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(String::from(k), v);
    }
    JsonVal::Obj(map)
}

fn opt_str(v: Option<&str>) -> JsonVal {
    match v {
        Some(s) => JsonVal::Str(String::from(s)),
        None => JsonVal::Null,
    }
}

fn opt_u64(v: Option<u64>) -> JsonVal {
    match v {
        Some(n) => JsonVal::Int(i128::from(n)),
        None => JsonVal::Null,
    }
}

fn opt_usize(v: Option<usize>) -> JsonVal {
    match v {
        Some(n) => JsonVal::Int(n as i128),
        None => JsonVal::Null,
    }
}

fn opt_i32(v: Option<i32>) -> JsonVal {
    match v {
        Some(n) => JsonVal::Int(i128::from(n)),
        None => JsonVal::Null,
    }
}

struct JsonValidator<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonValidator<'a> {
    fn validate(s: &'a str) -> Result<(), String> {
        let mut p = Self {
            bytes: s.as_bytes(),
            pos: 0,
        };
        p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing bytes at {}", p.pos));
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\n' | b'\r' | b'\t')
        {
            self.pos += 1;
        }
    }

    fn parse_value(&mut self) -> Result<(), String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err(String::from("unexpected eof"));
        }
        match self.bytes[self.pos] {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string(),
            b't' => self.expect_lit(b"true"),
            b'f' => self.expect_lit(b"false"),
            b'n' => self.expect_lit(b"null"),
            b'-' | b'0'..=b'9' => self.parse_number(),
            c => Err(format!("unexpected byte {c:#x} at {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("expected literal at {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<(), String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(format!("expected quote at {}", self.pos));
        }
        self.pos += 1;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(());
            }
            if b < 0x20 {
                return Err(format!("unescaped control byte {b:#x} at {}", self.pos - 1));
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(String::from("truncated escape"));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                    b'u' => {
                        if self.pos + 4 > self.bytes.len()
                            || !self.bytes[self.pos..self.pos + 4]
                                .iter()
                                .all(u8::is_ascii_hexdigit)
                        {
                            return Err(format!("invalid unicode escape at {}", self.pos));
                        }
                        self.pos += 4;
                    }
                    other => return Err(format!("bad escape {other:#x}")),
                }
            }
        }
        Err(String::from("unterminated string"))
    }

    fn parse_number(&mut self) -> Result<(), String> {
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(format!("invalid number at {}", self.pos));
        }
        Ok(())
    }

    fn parse_array(&mut self) -> Result<(), String> {
        self.pos += 1;
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.parse_value()?;
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(format!("expected ',' or ']' at {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<(), String> {
        self.pos += 1;
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            self.parse_value()?;
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err(format!("expected ',' or '}}' at {}", self.pos)),
            }
        }
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

struct SampleConfigFixture {
    cfg: SystemConfig,
    dock_apps: Vec<BootApp>,
    catalog: Vec<Entry>,
    found_zone: Option<Zone>,
    active_layouts: Vec<Layout>,
    captures_root: Option<String>,
    esp_free_mib: Option<u64>,
    esp_total_mib: Option<u64>,
    writable_volumes: Vec<WritableVolumeInfo>,
    disk_models: Vec<String>,
    vol_ids: Vec<String>,
    vol_file_paths: Vec<Option<String>>,
    vol_locations: Vec<String>,
    vol_short_names: Vec<String>,
    vol_bound_apps: Vec<Vec<String>>,
    img_names: Vec<String>,
    img_paths: Vec<String>,
    img_programs: Vec<Vec<String>>,
}

fn build_config_fixture(with_captures: bool) -> SampleConfigFixture {
    let mut cfg = SystemConfig::default();
    cfg.vr.runtime = VrRuntimePref::SteamVr;
    cfg.vr.stream.refresh_hz = 120;
    cfg.vr.stream.scale_pct = 100;
    cfg.vr.stream.bitrate_mbps = if with_captures { Some(150) } else { None };
    cfg.vr.stream.preferred_codec = if with_captures {
        Codec::Hevc
    } else {
        Codec::H264
    };
    cfg.vr.stream.predict_poses = with_captures;
    cfg.vr.floor_offset_mm = -45;
    cfg.audio = AudioConfig {
        volume_pct: 78,
        muted: false,
        output_sink: OutputSink::Headset,
        speakers_volume_pct: 65,
        speakers_muted: true,
        headset_volume_pct: 90,
        headset_muted: false,
        mic_enabled: true,
        mic_source: MicSource::Headset,
    };
    cfg.look = DesktopLook {
        appearance: Appearance::Light,
        accent: Accent::Purple,
    };
    cfg.gpu_mode = GpuModePreference::NativeOnly;
    cfg.set_windows_processors(Some(2)).unwrap();
    cfg.dock = DockItems::parse("builtin:files,builtin:chat,container:chrome/chrome+venus");
    cfg.time.zone = Zone::find("UTC");
    cfg.time.clock = ClockStyle::Hours24;
    cfg.time.network = true;
    cfg.keyboard_layouts = Layout::parse_list("us,de").unwrap();
    cfg.boot_apps = vec![
        BootApp::Builtin(BuiltinBootApp::Chat),
        BootApp::Container(String::from("chrome/chrome+venus")),
        BootApp::Container(String::from("bad key with space")),
        BootApp::App(String::from("win_app_notepad")),
    ];
    cfg.containers = vec![
        ContainerPref {
            key: String::from("chrome/chrome+venus"),
            persistence: LaunchPersistence::Temporary,
        },
        ContainerPref {
            key: String::from("ghost/orphan"),
            persistence: LaunchPersistence::Saved,
        },
    ];
    cfg.intents = vec![
        IntentBinding {
            media: MediaType::Pdf,
            verb: IntentVerb::View,
            target: IntentTarget::Native(NativeHandler::FilesPreview),
        },
        IntentBinding {
            media: MediaType::Html,
            verb: IntentVerb::View,
            target: IntentTarget::Container {
                key: String::from("chrome/chrome+venus"),
            },
        },
        IntentBinding {
            media: MediaType::PlainText,
            verb: IntentVerb::Edit,
            target: IntentTarget::Container {
                key: String::from("bad intent key"),
            },
        },
    ];

    let vol_id = Id::parse("0123456789abcdef0123456789abcdef").unwrap();
    let e0 = Entry::new(
        String::from("chrome"),
        String::from("chrome"),
        String::from("Google \"Chrome\" Beta"),
        true,
        true,
        true,
        None,
        Some(Backend::Venus),
        true,
        true,
        Some(OpenVrRuntime::OpenComposite),
        None,
        None,
        4096,
        4,
    )
    .unwrap()
    .with_policy(
        true,
        vec![
            ContainerMount {
                alias: String::from("home"),
                host_path: String::from("/vol0/home/user"),
                mode: MountMode::ReadOnly,
            },
            ContainerMount {
                alias: String::from("dl"),
                host_path: String::from("/vol0/Downloads"),
                mode: MountMode::ReadWrite,
            },
        ],
        Some(String::from("browser")),
    )
    .unwrap()
    .with_clipboard_policy(ClipboardPolicy::Auto)
    .with_keep_memory(true)
    .with_home_dir(Some(String::from("/vol0/cranos/homes/chrome")))
    .unwrap();

    let e1 = Entry::new(
        String::from("steam"),
        String::from("steam"),
        String::from("Steam\\VR Box"),
        true,
        true,
        false,
        Some(vol_id),
        Some(Backend::DirectGpu),
        false,
        false,
        None,
        None,
        None,
        8192,
        6,
    )
    .unwrap();

    let e2 = Entry::new(
        String::from("calc"),
        String::from("calc"),
        String::from("Calc"),
        false,
        false,
        false,
        None,
        Some(Backend::Hardware),
        false,
        false,
        None,
        None,
        None,
        512,
        2,
    )
    .unwrap();

    let e3 = Entry::new(
        String::from("ref"),
        String::from("refapp"),
        String::from("CPU Ref"),
        false,
        false,
        false,
        None,
        Some(Backend::Reference),
        false,
        false,
        None,
        None,
        None,
        0,
        0,
    )
    .unwrap();

    let e4 = Entry::new(
        String::from("vr"),
        String::from("vrapp"),
        String::from("VR Steam"),
        true,
        true,
        false,
        None,
        Some(Backend::Venus),
        true,
        true,
        Some(OpenVrRuntime::SteamVr),
        None,
        None,
        4096,
        4,
    )
    .unwrap();

    let e5 = Entry::new(
        String::from("plain"),
        String::from("xapp"),
        String::from("Plain X11"),
        false,
        false,
        false,
        None,
        None,
        false,
        false,
        None,
        None,
        None,
        0,
        0,
    )
    .unwrap();

    let dock_apps = cfg.dock.programs();
    SampleConfigFixture {
        cfg,
        dock_apps,
        catalog: vec![e0, e1, e2, e3, e4, e5],
        found_zone: if with_captures {
            Zone::find("UTC")
        } else {
            None
        },
        active_layouts: Layout::parse_list("us,de").unwrap(),
        captures_root: with_captures.then(|| String::from("/vol0/cranos")),
        esp_free_mib: Some(412),
        esp_total_mib: Some(512),
        writable_volumes: vec![WritableVolumeInfo {
            mount: String::from("/vol0"),
            label: String::from("CranOS Data"),
            disk_idx: 0,
            part_num: 2,
            free_bytes: 64u64 << 30,
            total_bytes: 256u64 << 30,
            is_esp: false,
        }],
        disk_models: vec![String::from("NVMe \"Fast\" SSD\\0")],
        vol_ids: vec![String::from("0123456789abcdef0123456789abcdef")],
        vol_file_paths: vec![Some(String::from("/vol0/cranos/home.img"))],
        vol_locations: vec![String::from("nvme0n1p3")],
        vol_short_names: vec![String::from("home0")],
        vol_bound_apps: vec![vec![String::from("Steam\\VR Box")]],
        img_names: vec![String::from("chrome"), String::from("steam")],
        img_paths: vec![
            String::from("vol0:/cranos/chrome.img"),
            String::from("vol0:/cranos/steam.img"),
        ],
        img_programs: vec![
            vec![String::from("chrome"), String::from("keepassxc")],
            vec![String::from("steam")],
        ],
    }
}

fn legacy_system_config_json(f: &SampleConfigFixture) -> String {
    let cfg = &f.cfg;
    let disks_json: Vec<JsonVal> = f
        .disk_models
        .iter()
        .enumerate()
        .map(|(i, model)| {
            obj([
                ("disk", JsonVal::Int(i as i128)),
                ("model", JsonVal::Str(model.clone())),
                ("nsid", JsonVal::Int(1)),
                ("sector_size", JsonVal::Int(512)),
                ("size_mib", JsonVal::Int(512_000)),
                ("pci", JsonVal::Str(format!("{:02x}:{:02x}.{}", 1, 10, 0))),
            ])
        })
        .collect();

    let volumes_json: Vec<JsonVal> = f
        .vol_ids
        .iter()
        .enumerate()
        .map(|(i, id)| {
            obj([
                ("id", JsonVal::Str(id.clone())),
                ("disk", JsonVal::Int(0)),
                ("kind", JsonVal::Str(String::from("gpt"))),
                ("gpt_part", opt_usize(Some(3))),
                ("file_path", opt_str(f.vol_file_paths[i].as_deref())),
                ("location", JsonVal::Str(f.vol_locations[i].clone())),
                ("short_name", JsonVal::Str(f.vol_short_names[i].clone())),
                ("size_mib", JsonVal::Int(16_384)),
                ("duplicate", JsonVal::Bool(false)),
                (
                    "bound_apps",
                    JsonVal::Arr(
                        f.vol_bound_apps[i]
                            .iter()
                            .cloned()
                            .map(JsonVal::Str)
                            .collect(),
                    ),
                ),
            ])
        })
        .collect();

    let images_json: Vec<JsonVal> = f
        .img_names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            obj([
                ("image", JsonVal::Str(name.clone())),
                ("path", JsonVal::Str(f.img_paths[i].clone())),
                ("size_mib", JsonVal::Int(2048 + i as i128 * 512)),
                (
                    "programs",
                    JsonVal::Arr(
                        f.img_programs[i]
                            .iter()
                            .cloned()
                            .map(JsonVal::Str)
                            .collect(),
                    ),
                ),
                ("has_home", JsonVal::Bool(true)),
                ("has_audio", JsonVal::Bool(true)),
                ("has_vfs_ro", JsonVal::Bool(i == 0)),
                ("has_venus_core", JsonVal::Bool(true)),
                ("has_vr_audio", JsonVal::Bool(i == 1)),
            ])
        })
        .collect();

    let catalog_json: Vec<JsonVal> = f
        .catalog
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            let key = container_key(entry);
            let default_mode = if cfg.default_temporary(entry) {
                "temporary"
            } else {
                "saved"
            };
            obj([
                ("index", JsonVal::Int(index as i128)),
                ("key", JsonVal::Str(key.clone())),
                ("label", JsonVal::Str(entry.label.clone())),
                ("image", JsonVal::Str(String::from(entry.image()))),
                ("program", JsonVal::Str(String::from(entry.program()))),
                ("has_home", JsonVal::Bool(entry.has_persistent_home())),
                ("home_id", opt_str(entry.home.map(Id::to_hex).as_deref())),
                ("home_dir", opt_str(entry.home_dir.as_deref())),
                (
                    "default_persistence",
                    JsonVal::Str(String::from(default_mode)),
                ),
                (
                    "override",
                    opt_str(
                        cfg.container_persistence(&key)
                            .map(LaunchPersistence::as_str),
                    ),
                ),
                (
                    "boot_on_start",
                    JsonVal::Bool(cfg.boot_on_start(&BootApp::Container(key))),
                ),
                ("web", JsonVal::Bool(entry.web)),
                ("audio", JsonVal::Bool(entry.audio)),
                ("vfs_ro", JsonVal::Bool(entry.vfs_ro)),
                ("allow_grants", JsonVal::Bool(entry.allow_grants)),
                (
                    "clipboard_policy",
                    JsonVal::Str(String::from(entry.clipboard_policy.as_str())),
                ),
                ("keep_memory", JsonVal::Bool(entry.keep_memory)),
                ("share_group", opt_str(entry.share_group.as_deref())),
                (
                    "mounts",
                    JsonVal::Arr(
                        entry
                            .mounts
                            .iter()
                            .map(|m| {
                                obj([
                                    ("alias", JsonVal::Str(m.alias.clone())),
                                    ("host_path", JsonVal::Str(m.host_path.clone())),
                                    ("mode", JsonVal::Str(String::from(m.mode.as_str()))),
                                ])
                            })
                            .collect(),
                    ),
                ),
                (
                    "render",
                    opt_str(match entry.render {
                        Some(Backend::Venus) => Some("venus"),
                        Some(Backend::DirectGpu) => Some("direct"),
                        Some(Backend::Hardware) => Some("gpu"),
                        Some(Backend::Reference) => Some("cpu"),
                        None => None,
                    }),
                ),
                ("nvenc", JsonVal::Bool(entry.nvenc)),
                ("vrbus", JsonVal::Bool(entry.vrbus)),
                (
                    "openvr",
                    opt_str(match entry.openvr {
                        Some(OpenVrRuntime::OpenComposite) => Some("opencomposite"),
                        Some(OpenVrRuntime::SteamVr) => Some("steamvr"),
                        None => None,
                    }),
                ),
                ("memory_mib", JsonVal::Int(entry.memory_mib as i128)),
                ("vcpus", JsonVal::Int(entry.vcpus as i128)),
            ])
        })
        .collect();

    let prefs_json: Vec<JsonVal> = cfg
        .containers
        .iter()
        .map(|c| {
            let in_catalog = f.catalog.iter().any(|e| container_key(e) == c.key);
            obj([
                ("key", JsonVal::Str(c.key.clone())),
                (
                    "persistence",
                    JsonVal::Str(String::from(c.persistence.as_str())),
                ),
                ("in_catalog", JsonVal::Bool(in_catalog)),
            ])
        })
        .collect();

    let writable_json: Vec<JsonVal> = f
        .writable_volumes
        .iter()
        .map(|w| {
            obj([
                ("mount", JsonVal::Str(w.mount.clone())),
                ("label", JsonVal::Str(w.label.clone())),
                ("disk", JsonVal::Int(w.disk_idx as i128)),
                ("part", JsonVal::Int(w.part_num as i128)),
                ("free_mib", JsonVal::Int(i128::from(w.free_bytes >> 20))),
                ("total_mib", JsonVal::Int(i128::from(w.total_bytes >> 20))),
            ])
        })
        .collect();

    let intents_json: Vec<JsonVal> = cfg
        .intents
        .iter()
        .map(|b| {
            obj([
                ("media", JsonVal::Str(String::from(b.media.mime()))),
                ("verb", JsonVal::Str(String::from(b.verb.as_str()))),
                (
                    "target",
                    JsonVal::Str(b.target.encode().unwrap_or_default()),
                ),
            ])
        })
        .collect();

    let boot_apps_json: Vec<JsonVal> = cfg
        .boot_apps
        .iter()
        .filter_map(|app| app.encode().ok())
        .map(JsonVal::Str)
        .collect();
    let dock_json: Vec<JsonVal> = f
        .dock_apps
        .iter()
        .filter_map(|app| app.encode().ok())
        .map(JsonVal::Str)
        .collect();
    let chosen_kbd = cfg
        .keyboard_layouts
        .iter()
        .map(|l| l.id())
        .collect::<Vec<_>>()
        .join(",");
    let active_kbd = f
        .active_layouts
        .iter()
        .map(|l| l.id())
        .collect::<Vec<_>>()
        .join(",");

    obj([
        ("store_path", JsonVal::Str(String::from(STORE_PATH))),
        (
            "cranos_storage",
            obj([
                ("captures_root", opt_str(f.captures_root.as_deref())),
                (
                    "screenshots_dir",
                    opt_str(
                        f.captures_root
                            .as_ref()
                            .map(|r| format!("{r}/Pictures/Screenshots"))
                            .as_deref(),
                    ),
                ),
                (
                    "recordings_dir",
                    opt_str(
                        f.captures_root
                            .as_ref()
                            .map(|r| format!("{r}/Videos/Recordings"))
                            .as_deref(),
                    ),
                ),
                ("esp_free_mib", opt_u64(f.esp_free_mib)),
                ("esp_total_mib", opt_u64(f.esp_total_mib)),
                ("writable_volumes", JsonVal::Arr(writable_json)),
            ]),
        ),
        (
            "vr",
            obj([
                (
                    "runtime",
                    JsonVal::Str(String::from(cfg.vr.runtime.as_str())),
                ),
                (
                    "runtime_label",
                    JsonVal::Str(String::from(cfg.vr.runtime.label())),
                ),
                ("fps", JsonVal::Int(i128::from(cfg.vr.stream.refresh_hz))),
                (
                    "scale_pct",
                    JsonVal::Int(i128::from(cfg.vr.stream.scale_pct)),
                ),
                (
                    "bitrate_mbps",
                    opt_u64(cfg.vr.stream.bitrate_mbps.map(u64::from)),
                ),
                (
                    "codec",
                    JsonVal::Str(String::from(codec_as_str(cfg.vr.stream.preferred_codec))),
                ),
                ("predict_poses", JsonVal::Bool(cfg.vr.stream.predict_poses)),
                (
                    "floor_offset_mm",
                    JsonVal::Int(i128::from(cfg.vr.floor_offset_mm)),
                ),
            ]),
        ),
        (
            "audio",
            obj([
                ("volume_pct", JsonVal::Int(i128::from(cfg.audio.volume_pct))),
                ("muted", JsonVal::Bool(cfg.audio.muted)),
                (
                    "output_sink",
                    JsonVal::Str(String::from(cfg.audio.output_sink.as_str())),
                ),
                (
                    "speakers_volume_pct",
                    JsonVal::Int(i128::from(cfg.audio.speakers_volume_pct)),
                ),
                ("speakers_muted", JsonVal::Bool(cfg.audio.speakers_muted)),
                (
                    "headset_volume_pct",
                    JsonVal::Int(i128::from(cfg.audio.headset_volume_pct)),
                ),
                ("headset_muted", JsonVal::Bool(cfg.audio.headset_muted)),
                ("mic_enabled", JsonVal::Bool(cfg.audio.mic_enabled)),
                (
                    "mic_source",
                    JsonVal::Str(String::from(cfg.audio.mic_source.as_str())),
                ),
            ]),
        ),
        (
            "desktop",
            obj([
                (
                    "appearance",
                    JsonVal::Str(String::from(cfg.look.appearance.as_str())),
                ),
                (
                    "accent",
                    JsonVal::Str(String::from(cfg.look.accent.as_str())),
                ),
            ]),
        ),
        (
            "gpu",
            obj([("mode", JsonVal::Str(String::from(cfg.gpu_mode.as_str())))]),
        ),
        ("windows", obj([("processors", JsonVal::Int(cfg.windows_processors() as i128))])),
        ("dock", JsonVal::Arr(dock_json)),
        (
            "time",
            obj([
                ("zone", opt_str(cfg.time.zone.map(Zone::name))),
                ("found", opt_str(f.found_zone.map(Zone::name))),
                ("clock", JsonVal::Str(String::from(cfg.time.clock.as_str()))),
                ("network", JsonVal::Bool(cfg.time.network)),
            ]),
        ),
        (
            "keyboard",
            obj([
                ("chosen", JsonVal::Str(chosen_kbd)),
                ("layouts", JsonVal::Str(active_kbd)),
            ]),
        ),
        ("boot_apps", JsonVal::Arr(boot_apps_json)),
        ("container_prefs", JsonVal::Arr(prefs_json)),
        ("intents", JsonVal::Arr(intents_json)),
        ("catalog", JsonVal::Arr(catalog_json)),
        ("discovered_images", JsonVal::Arr(images_json)),
        ("disks", JsonVal::Arr(disks_json)),
        ("volumes", JsonVal::Arr(volumes_json)),
    ])
    .to_json_string()
}

fn stream_fixture_config(f: &SampleConfigFixture, out: &mut String, scratch: &mut String) {
    out.clear();
    write_system_config_json(
        out,
        scratch,
        ConfigStatusView {
            store_path: STORE_PATH,
            cfg: &f.cfg,
            dock_apps: &f.dock_apps,
            catalog: &f.catalog,
            found_zone: f.found_zone,
            active_layouts: &f.active_layouts,
            captures_root: f.captures_root.as_deref(),
            esp_free_mib: f.esp_free_mib,
            esp_total_mib: f.esp_total_mib,
            writable_volumes: &f.writable_volumes,
            discovered_images: f
                .img_names
                .iter()
                .enumerate()
                .map(|(i, name)| ConfigImageRow {
                    image: name,
                    path: &f.img_paths[i],
                    size_mib: 2048 + i as u64 * 512,
                    programs: &f.img_programs[i],
                    has_home: true,
                    has_audio: true,
                    has_vfs_ro: i == 0,
                    has_venus_core: true,
                    has_vr_audio: i == 1,
                }),
            disks: f
                .disk_models
                .iter()
                .enumerate()
                .map(|(i, model)| ConfigDiskRow {
                    disk_idx: i,
                    model,
                    nsid: 1,
                    sector_size: 512,
                    size_mib: 512_000,
                    pci_loc: (1, 10, 0),
                }),
            volumes: f.vol_ids.iter().enumerate().map(|(i, id)| ConfigVolumeRow {
                id_hex: id,
                kind: "gpt",
                disk_idx: 0,
                gpt_part: Some(3),
                file_path: f.vol_file_paths[i].as_deref(),
                location: &f.vol_locations[i],
                short_name: &f.vol_short_names[i],
                size_mib: 16_384,
                duplicate: false,
                bound_apps: &f.vol_bound_apps[i],
            }),
        },
    );
}

fn build_zygote_tables() -> Vec<(u64, ZygoteGroupTable)> {
    let mut t1 = ZygoteGroupTable::new_with_caps(
        String::from("browser"),
        String::from("chrome"),
        7,
        ZygoteHostCaps::default(),
    );
    t1.mark_ready(0x3f);
    let id1 = t1
        .enqueue_spawn_with_wine(
            101,
            Some(0),
            String::from("chrome"),
            String::from("Google \"Chrome\""),
            0x25,
            4096,
            String::new(),
            String::from("home:ro"),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
        )
        .unwrap();
    let id2 = t1
        .enqueue_spawn_with_wine(
            101,
            Some(1),
            String::from("keepassxc"),
            String::from("KeePassXC\nVault"),
            0x04,
            1024,
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
        )
        .unwrap();
    let id3 = t1
        .enqueue_spawn_with_wine(
            101,
            Some(2),
            String::from("badapp"),
            String::from("Bad\\App"),
            0x01,
            512,
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
        )
        .unwrap();
    let _id4 = t1
        .enqueue_spawn_with_wine(
            101,
            Some(3),
            String::from("pending"),
            String::from("Pending"),
            0x01,
            512,
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
            String::new(),
        )
        .unwrap();
    let _ = t1.apply_event(&ZygoteEvent::Spawned {
        app_id: id1,
        guest_pid: 412,
        spawn_us: 18_500,
    });
    let _ = t1.apply_event(&ZygoteEvent::Spawned {
        app_id: id2,
        guest_pid: 519,
        spawn_us: 21_200,
    });
    let _ = t1.apply_event(&ZygoteEvent::Exited {
        app_id: id2,
        exit_code: 0,
    });
    let _ = t1.apply_event(&ZygoteEvent::Error {
        app_id: id3,
        errno: -2,
        message: String::from("not found"),
    });

    let t2 = ZygoteGroupTable::new_with_caps(
        String::from("office"),
        String::from("libreoffice"),
        8,
        ZygoteHostCaps::default(),
    );

    vec![(101, t1), (202, t2)]
}

fn legacy_zygote_status_json(groups: &[(u64, ZygoteGroupTable)]) -> String {
    let list: Vec<JsonVal> = groups
        .iter()
        .map(|(surface, table)| {
            let apps: Vec<JsonVal> = table
                .apps()
                .iter()
                .map(|a| {
                    let (st, code) = match a.state {
                        ZygoteAppState::Spawning => ("spawning", None),
                        ZygoteAppState::Running => ("running", None),
                        ZygoteAppState::Exited(c) => ("exited", Some(c)),
                        ZygoteAppState::Failed(e) => ("failed", Some(e)),
                    };
                    obj([
                        ("app_id", JsonVal::Int(i128::from(a.app_id))),
                        ("surface_id", JsonVal::Int(i128::from(a.surface_id))),
                        ("program", JsonVal::Str(a.program.clone())),
                        ("label", JsonVal::Str(a.label.clone())),
                        ("pid", JsonVal::Int(i128::from(a.guest_pid))),
                        ("spawn_us", JsonVal::Int(i128::from(a.spawn_us))),
                        ("state", JsonVal::Str(String::from(st))),
                        ("code", opt_i32(code)),
                    ])
                })
                .collect();
            obj([
                ("group", JsonVal::Str(table.group.clone())),
                ("image", JsonVal::Str(table.image.clone())),
                ("generation", JsonVal::Int(i128::from(table.generation))),
                ("surface_id", JsonVal::Int(i128::from(*surface))),
                ("ready", JsonVal::Bool(table.ready)),
                ("caps", JsonVal::Int(i128::from(table.capabilities))),
                (
                    "active_apps",
                    JsonVal::Int(table.active_app_count() as i128),
                ),
                ("total_spawns", JsonVal::Int(i128::from(table.total_spawns))),
                (
                    "last_spawn_us",
                    JsonVal::Int(i128::from(table.last_spawn_us)),
                ),
                ("apps", JsonVal::Arr(apps)),
            ])
        })
        .collect();
    obj([("groups", JsonVal::Arr(list))]).to_json_string()
}

fn legacy_installer_snapshot_json(
    caps: &BuilderCapabilities,
    active: Option<ActiveInstallView<'_>>,
    hits: &[InstallerHitView<'_>],
) -> String {
    let results: Vec<JsonVal> = hits
        .iter()
        .map(|h| {
            obj([
                ("name", JsonVal::Str(String::from(h.name))),
                ("version", JsonVal::Str(String::from(h.version))),
                ("repo", JsonVal::Str(String::from(h.repo))),
                ("source", JsonVal::Str(String::from(h.source))),
                ("description", JsonVal::Str(String::from(h.description))),
                ("votes", JsonVal::Int(i128::from(h.votes))),
            ])
        })
        .collect();
    let active_json = match active {
        None => JsonVal::Null,
        Some(a) => obj([
            ("job_id", JsonVal::Int(i128::from(a.job_id))),
            ("job_id_str", JsonVal::Str(format!("{}", a.job_id))),
            ("package", JsonVal::Str(String::from(a.package))),
            ("stage", JsonVal::Str(String::from(a.stage.as_str()))),
            ("stage_label", JsonVal::Str(String::from(a.stage.label()))),
            ("item_count", JsonVal::Int(i128::from(a.item_count))),
            ("elapsed_secs", JsonVal::Int(i128::from(a.elapsed_secs))),
            ("can_cancel", JsonVal::Bool(a.can_cancel)),
            ("description", JsonVal::Str(String::from(a.description))),
        ]),
    };
    let presence = match caps.presence {
        BuilderPresence::Unknown => "unknown",
        BuilderPresence::Missing => "missing",
        BuilderPresence::CatalogMissingDisk => "catalog_missing_disk",
        BuilderPresence::Ready => "ready",
    };
    let builder_caps = obj([
        ("presence", JsonVal::Str(String::from(presence))),
        ("auto_discovered", JsonVal::Bool(caps.auto_discovered)),
        ("names", JsonVal::Bool(caps.supports_names)),
        ("list", JsonVal::Bool(caps.supports_list)),
        ("aur", JsonVal::Bool(caps.supports_aur)),
        ("venus", JsonVal::Bool(caps.supports_venus)),
        ("disk_path", opt_str(caps.disk_path.as_deref())),
    ]);
    obj([
        ("query", JsonVal::Str(String::from("keepass\"xc"))),
        ("searching", JsonVal::Bool(false)),
        ("status", JsonVal::Str(String::from("Found 2 packages\n"))),
        ("error", opt_str(Some("AUR timeout\t1"))),
        ("selected_pkg", opt_str(Some("keepassxc"))),
        ("installing", opt_str(active.map(|a| a.package))),
        ("active_install", active_json),
        ("builder_available", JsonVal::Bool(caps.is_ready())),
        ("builder_notice", opt_str(caps.readiness_notice_static())),
        ("builder_capabilities", builder_caps),
        ("home_notice", opt_str(Some("Ext4 ready"))),
        ("install_block_reason", JsonVal::Null),
        (
            "options",
            obj([
                ("target_container", opt_str(Some("chrome_shared"))),
                ("asks_target", JsonVal::Bool(true)),
                ("web", JsonVal::Bool(true)),
                ("gpu", JsonVal::Bool(true)),
                ("audio", JsonVal::Bool(false)),
                ("persistent_home", JsonVal::Bool(true)),
                ("auto_clipboard", JsonVal::Bool(false)),
            ]),
        ),
        ("results", JsonVal::Arr(results)),
    ])
    .to_json_string()
}

fn legacy_is_ignored_windows_exe(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    !lower.ends_with(".exe")
        || lower.contains("unins")
        || lower.contains("uninstall")
        || lower.contains("crash")
        || lower.contains("redist")
        || lower.contains("vcredist")
        || lower.contains("dxsetup")
        || lower.contains("setup")
        || lower.contains("helper")
        || lower.contains("updater")
        || lower.contains("elevate")
        || lower.contains("unitycrashhandler")
        || lower.contains("-agent")
        || lower.contains("_agent")
        || lower.contains("-proxy")
        || lower.contains("_proxy")
        || lower.contains("maintenanceservice")
        || lower.contains("appbroker")
        || lower.contains("sso_handler")
        || lower.ends_with("cmd.exe")
        || lower.ends_with("svc.exe")
        || lower.starts_with("vc_")
}

fn legacy_score_windows_exe(exe_name: &str, dir_name: &str) -> i32 {
    let exe_lower = exe_name.to_ascii_lowercase();
    let dir_lower = dir_name.to_ascii_lowercase();
    let stem = exe_lower.strip_suffix(".exe").unwrap_or(&exe_lower);
    let compact_dir: String = dir_lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    let compact_stem: String = stem.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
    let last_word = dir_lower.split_whitespace().last().unwrap_or(&dir_lower);
    if stem == dir_lower || compact_stem == compact_dir {
        100
    } else if stem == last_word {
        90
    } else if compact_stem.starts_with(&compact_dir) || compact_dir.ends_with(&compact_stem) {
        70
    } else if stem.contains("launcher") || stem.contains("gui") {
        40
    } else if stem.contains("daemon") || stem.contains("service") || stem.ends_with('d') {
        10
    } else {
        30
    }
}

fn legacy_percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

#[test]
fn system_config_json_exact_parity_with_and_without_captures() {
    for with_captures in [true, false] {
        let fixture = build_config_fixture(with_captures);
        let expected = legacy_system_config_json(&fixture);
        let mut actual = String::with_capacity(4096);
        let mut scratch = String::with_capacity(96);
        stream_fixture_config(&fixture, &mut actual, &mut scratch);
        assert_eq!(actual, expected);
        JsonValidator::validate(&actual).expect("valid RFC 8259 /config JSON");
    }
}

#[test]
fn zygote_status_and_helpers_exact_parity() {
    let groups = build_zygote_tables();
    let expected = legacy_zygote_status_json(&groups);
    let mut actual = String::new();
    write_zygote_status_json(
        &mut actual,
        groups.iter().map(|(surface, table)| ZygoteGroupStatusView {
            surface_id: *surface,
            table,
        }),
    );
    assert_eq!(actual, expected);
    JsonValidator::validate(&actual).expect("valid RFC 8259 /zygote/status JSON");

    let mut empty = String::new();
    write_zygote_status_json(&mut empty, core::iter::empty());
    assert_eq!(empty, r#"{"groups":[]}"#);

    let mounts = vec![
        ContainerMount {
            alias: String::from("home"),
            host_path: String::from("/vol0/home/u"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("pkgout"),
            host_path: String::from("/vol0/cranos/images/inst"),
            mode: MountMode::ReadWrite,
        },
    ];
    let mut csv = String::new();
    write_mounts_csv_into(&mounts, &mut csv);
    assert_eq!(csv, "home:ro,pkgout:rw");
    write_mounts_csv_into(&[], &mut csv);
    assert_eq!(csv, "");

    let args = vec![String::from("-vr"), String::from("--fps=120")];
    let mut joined = String::new();
    write_args_joined_into(&args, &mut joined);
    assert_eq!(joined, "-vr --fps=120");
    write_args_joined_into(&[], &mut joined);
    assert_eq!(joined, "");

    let mut notice = String::new();
    assert!(!write_zygote_waiting_notice_into(
        core::iter::empty(),
        "Chrome",
        &mut notice
    ));
    assert!(notice.is_empty());
    assert!(write_zygote_waiting_notice_into(
        ["KeePassXC", "Firefox"].into_iter(),
        "Chrome",
        &mut notice
    ));
    assert_eq!(
        notice,
        "KeePassXC, Firefox did not start. The container image is too old for two applications. Close Chrome first."
    );
}

#[test]
fn installer_json_percent_encode_and_target_note_exact_parity() {
    let hits = [
        InstallerHitView {
            name: "keepassxc",
            version: "2.7.9",
            repo: "extra",
            source: "official",
            description: "Cross-platform \"password\" manager",
            votes: 0,
        },
        InstallerHitView {
            name: "keepassxc-git",
            version: "2.8.0.r4",
            repo: "aur",
            source: "aur",
            description: "Built from AUR\tgit\\head",
            votes: 142,
        },
    ];
    let active = ActiveInstallView {
        job_id: 987_654_321_012_345,
        package: "keepassxc",
        stage: InstallStage::Packaging,
        item_count: 14,
        elapsed_secs: 42,
        can_cancel: true,
        description: "Building image (14 packages)",
    };

    for presence in [
        BuilderPresence::Unknown,
        BuilderPresence::Missing,
        BuilderPresence::CatalogMissingDisk,
        BuilderPresence::Ready,
    ] {
        let caps = BuilderCapabilities {
            presence,
            auto_discovered: presence == BuilderPresence::Ready,
            supports_names: true,
            supports_list: true,
            supports_aur: presence == BuilderPresence::Ready,
            supports_venus: true,
            storage_ready: true,
            guests_stay_in_folder: true,
            disk_path: (presence != BuilderPresence::Missing)
                .then(|| String::from("vol0:/cranos/pkgbuilder.img")),
        };
        for act in [None, Some(active)] {
            let expected = legacy_installer_snapshot_json(&caps, act, &hits);
            let mut actual = String::with_capacity(1024);
            write_installer_snapshot_json(
                &mut actual,
                InstallerSnapshotView {
                    query: "keepass\"xc",
                    searching: false,
                    status: "Found 2 packages\n",
                    error: Some("AUR timeout\t1"),
                    selected_pkg: Some("keepassxc"),
                    target_container: Some("chrome_shared"),
                    asks_target: true,
                    web: true,
                    gpu: true,
                    audio: false,
                    persistent_home: true,
                    auto_clipboard: false,
                    installing: act.map(|a| a.package),
                    builder_available: caps.is_ready(),
                    builder_notice: caps.readiness_notice_static(),
                    builder_caps: &caps,
                    home_notice: Some("Ext4 ready"),
                    install_block_reason: None,
                    active_install: act,
                    results: hits.iter().copied(),
                },
            );
            assert_eq!(actual, expected);
            JsonValidator::validate(&actual).expect("valid RFC 8259 installer snapshot JSON");
        }
    }

    let progs = vec![String::from("chrome"), String::from("keepassxc")];
    let mut job_out = String::new();
    write_installer_job_json(
        &mut job_out,
        &InstallerJobView {
            job_id: 77,
            package: "keepassxc",
            source: "official",
            image: "chrome",
            programs: &progs,
            add: true,
            installed: Some("chrome\nkeepassxc\n"),
            web: true,
            gpu: true,
            gpu_in_use: true,
            audio: false,
        },
    );
    let expected_job = obj([
        ("job_id", JsonVal::Int(77)),
        ("package", JsonVal::Str(String::from("keepassxc"))),
        ("source", JsonVal::Str(String::from("official"))),
        ("image", JsonVal::Str(String::from("chrome"))),
        ("program", opt_str(Some("chrome"))),
        (
            "programs",
            JsonVal::Arr(progs.iter().cloned().map(JsonVal::Str).collect()),
        ),
        ("add", JsonVal::Bool(true)),
        ("installed", opt_str(Some("chrome\nkeepassxc\n"))),
        ("web", JsonVal::Bool(true)),
        ("gpu", JsonVal::Bool(true)),
        ("gpu_in_use", JsonVal::Bool(true)),
        ("audio", JsonVal::Bool(false)),
    ])
    .to_json_string();
    assert_eq!(job_out, expected_job);
    JsonValidator::validate(&job_out).expect("valid RFC 8259 installer job JSON");

    let mut line = String::new();
    write_json_ok_message_line(&mut line, "Installed \"ok\"\nnow");
    assert_eq!(
        line,
        "{\"message\":\"Installed \\\"ok\\\"\\nnow\",\"ok\":true}\n"
    );
    JsonValidator::validate(line.trim_end()).expect("valid ok line");

    line.clear();
    write_json_err_message_line(&mut line, "bad\\input");
    assert_eq!(line, "{\"error\":\"bad\\\\input\",\"ok\":false}\n");
    JsonValidator::validate(line.trim_end()).expect("valid err line");

    let mut enc = String::new();
    for sample in [
        "",
        "firefox",
        "c++20 / aur?q=1&b=2",
        "pkg_name-1.0~rc1+git@2",
        "utf8-ü-🚀",
    ] {
        write_percent_encoded_into(sample, &mut enc);
        assert_eq!(enc, legacy_percent_encode(sample));
    }

    let mut target = ContainerProfile::new_default(
        String::from("chrome_shared"),
        String::from("Browser"),
        String::from("chrome"),
    );
    target.persistence = LaunchPersistence::Saved;
    target.home_dir = Some(String::from("/vol0/cranos/homes/chrome"));
    let mut note = String::new();
    write_target_note_into(&target, ["Work", "Media"].into_iter(), true, &mut note);
    assert_eq!(
        note,
        "Adds the package to chrome.img. The settings come from 'Browser'. The image is also used by Work, Media. The applications of this container share one session and one home. The author of an AUR package can change every program in this image."
    );

    target.persistence = LaunchPersistence::Temporary;
    target.home_dir = None;
    target.mounts.clear();
    write_target_note_into(&target, core::iter::empty(), false, &mut note);
    assert_eq!(
        note,
        "Adds the package to chrome.img. The settings come from 'Browser'. The applications of this container share one session."
    );
}

#[test]
fn windows_exe_scoring_and_adversarial_probes() {
    let exe_cases = [
        ("Beat Saber.exe", "Beat Saber"),
        ("BeatSaber.EXE", "Beat Saber"),
        ("Code.exe", "Microsoft VS Code"),
        ("firefox-bin.exe", "Mozilla Firefox"),
        ("saber.exe", "Beat Saber"),
        ("GameLauncher.exe", "Some Game"),
        ("MyGui.exe", "Random App"),
        ("helper_daemon.exe", "Tools"),
        ("bg_service.exe", "Tools"),
        ("sshd.exe", "OpenSSH"),
        ("app.exe", "Unrelated"),
        ("unins000.exe", "Any"),
        ("Uninstall.EXE", "Any"),
        ("UnityCrashHandler64.exe", "Game"),
        ("vcredist_x64.exe", "Redist"),
        ("DXSETUP.EXE", "DirectX"),
        ("setup_wizard.exe", "App"),
        ("ChromeHelper.exe", "Chrome"),
        ("AutoUpdater.exe", "App"),
        ("elevate64.exe", "App"),
        ("foo-agent.exe", "Foo"),
        ("bar_agent.exe", "Bar"),
        ("foo-proxy.exe", "Foo"),
        ("bar_proxy.exe", "Bar"),
        ("MaintenanceService.exe", "Mozilla"),
        ("AppBroker.exe", "App"),
        ("sso_handler.exe", "Auth"),
        ("mycmd.exe", "Shell"),
        ("netsvc.exe", "Net"),
        ("vc_redist.exe", "VC"),
        ("README.txt", "Docs"),
        ("", ""),
        (".exe", ""),
        ("Éclair.EXE", "Éclair"),
        ("日本語.exe", "日本語"),
        ("foo---bar.exe", "Foo Bar!"),
    ];
    for (exe, dir) in exe_cases {
        assert_eq!(
            is_ignored_windows_exe(exe),
            legacy_is_ignored_windows_exe(exe),
            "ignore mismatch for {exe:?}"
        );
        assert_eq!(
            score_windows_exe(exe, dir),
            legacy_score_windows_exe(exe, dir),
            "score mismatch for ({exe:?}, {dir:?})"
        );
    }

    // 500+ adversarial probes across control bytes, UTF-8 boundaries, case-folding, and scoring.
    let mut probe_count = 0usize;
    let mut buf = String::new();
    for b in 0u8..=127u8 {
        let ch = b as char;
        let s = format!("k{ch}\"\\v");
        buf.clear();
        write_json_ok_message_line(&mut buf, &s);
        JsonValidator::validate(buf.trim_end()).expect("valid control-byte JSON");
        write_percent_encoded_into(&s, &mut buf);
        assert_eq!(buf, legacy_percent_encode(&s));
        probe_count += 2;
    }

    let utf8_sample = "Hello 🌍 — CranOS 日本語 café \u{0000}\u{001f} end!";
    for max_chars in 0..=64 {
        let got = excerpt_str(utf8_sample, max_chars);
        let expected: String = utf8_sample.chars().take(max_chars).collect();
        assert_eq!(got, expected);
        probe_count += 1;
    }

    let dirs = [
        "Common Files",
        "WINDOWSAPPS",
        "Steam",
        "Mozilla Firefox",
        "Valve",
        "Beat Saber",
        "---",
        "",
    ];
    let exes = [
        "App.exe",
        "APP.EXE",
        "BeatSaber64.exe",
        "saber.exe",
        "launcher.exe",
        "service.exe",
        "d.exe",
        "noext",
        ".exe",
        "VC_runtime.exe",
        "a_b_c.exe",
        "firefox.exe",
        "gui_tool.exe",
        "daemon.exe",
        "unins.exe",
        "x.EXE",
    ];
    for d in dirs {
        let ignored_dir = is_ignored_program_files_dir(d);
        assert_eq!(
            ignored_dir,
            matches!(
                d.to_ascii_lowercase().as_str(),
                "common files" | "windowsapps" | "steam"
            )
        );
        for e in exes {
            assert_eq!(is_ignored_windows_exe(e), legacy_is_ignored_windows_exe(e));
            assert_eq!(score_windows_exe(e, d), legacy_score_windows_exe(e, d));
            assert_eq!(
                starts_with_ascii_ignore_case(e, d),
                e.to_ascii_lowercase().starts_with(&d.to_ascii_lowercase())
            );
            assert_eq!(
                ends_with_ascii_ignore_case(e, d),
                e.to_ascii_lowercase().ends_with(&d.to_ascii_lowercase())
            );
            assert_eq!(
                contains_ascii_ignore_case(e, d),
                e.to_ascii_lowercase().contains(&d.to_ascii_lowercase())
            );
            probe_count += 5;
        }
    }
    assert!(
        probe_count >= 500,
        "expected >= 500 probes, ran {probe_count}"
    );
}

#[test]
fn steady_state_hotpaths_perform_zero_allocations_over_10000_iterations() {
    let fixture = build_config_fixture(true);
    let groups = build_zygote_tables();
    let mounts = vec![
        ContainerMount {
            alias: String::from("home"),
            host_path: String::from("/vol0/home/u"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("pkgout"),
            host_path: String::from("/vol0/cranos/images/inst"),
            mode: MountMode::ReadWrite,
        },
    ];
    let args = vec![String::from("-vr"), String::from("--fps=120")];
    let caps = BuilderCapabilities {
        presence: BuilderPresence::Ready,
        auto_discovered: true,
        supports_names: true,
        supports_list: true,
        supports_aur: true,
        supports_venus: true,
        storage_ready: true,
        guests_stay_in_folder: true,
        disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
    };
    let hits = [InstallerHitView {
        name: "keepassxc",
        version: "2.7.9",
        repo: "extra",
        source: "official",
        description: "Password manager",
        votes: 0,
    }];
    let active = ActiveInstallView {
        job_id: 42,
        package: "keepassxc",
        stage: InstallStage::Downloading,
        item_count: 5,
        elapsed_secs: 12,
        can_cancel: true,
        description: "Downloading (5 packages)",
    };
    let progs = vec![String::from("chrome")];
    let target = ContainerProfile::new_default(
        String::from("chrome_shared"),
        String::from("Browser"),
        String::from("chrome"),
    );

    let mut out = String::with_capacity(8192);
    let mut scratch = String::with_capacity(256);

    // Warm up once before measuring.
    stream_fixture_config(&fixture, &mut out, &mut scratch);

    let (checksum, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut acc = 0u64;
        for _ in 0..10_000usize {
            stream_fixture_config(&fixture, &mut out, &mut scratch);
            acc ^= out.len() as u64;

            out.clear();
            write_zygote_status_json(
                &mut out,
                groups.iter().map(|(surface, table)| ZygoteGroupStatusView {
                    surface_id: *surface,
                    table,
                }),
            );
            acc ^= out.len() as u64;

            out.clear();
            write_installer_snapshot_json(
                &mut out,
                InstallerSnapshotView {
                    query: "keepassxc",
                    searching: false,
                    status: "ok",
                    error: None,
                    selected_pkg: Some("keepassxc"),
                    target_container: Some("chrome_shared"),
                    asks_target: false,
                    web: true,
                    gpu: true,
                    audio: true,
                    persistent_home: true,
                    auto_clipboard: false,
                    installing: Some("keepassxc"),
                    builder_available: true,
                    builder_notice: None,
                    builder_caps: &caps,
                    home_notice: None,
                    install_block_reason: None,
                    active_install: Some(active),
                    results: hits.iter().copied(),
                },
            );
            acc ^= out.len() as u64;

            out.clear();
            write_installer_job_json(
                &mut out,
                &InstallerJobView {
                    job_id: 42,
                    package: "keepassxc",
                    source: "official",
                    image: "chrome",
                    programs: &progs,
                    add: true,
                    installed: Some("chrome\n"),
                    web: true,
                    gpu: true,
                    gpu_in_use: true,
                    audio: true,
                },
            );
            acc ^= out.len() as u64;

            out.clear();
            write_json_ok_message_line(&mut out, "Ready");
            acc ^= out.len() as u64;

            write_mounts_csv_into(&mounts, &mut scratch);
            acc ^= scratch.len() as u64;
            write_args_joined_into(&args, &mut scratch);
            acc ^= scratch.len() as u64;
            write_percent_encoded_into("keepassxc+aur 2.7", &mut scratch);
            acc ^= scratch.len() as u64;
            write_target_note_into(&target, ["Work"].into_iter(), true, &mut scratch);
            acc ^= scratch.len() as u64;

            if !is_ignored_windows_exe("BeatSaber.EXE")
                && !is_ignored_program_files_dir("Beat Saber")
            {
                acc ^= score_windows_exe("BeatSaber.EXE", "Beat Saber") as u64;
            }
            acc ^= excerpt_str("CranOS article excerpt — fast slice", 16).len() as u64;
        }
        black_box(acc)
    });

    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state hotpaths must allocate zero bytes across 10,000 iterations (checksum={checksum})"
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    let fixture = build_config_fixture(true);
    let groups = build_zygote_tables();
    let caps = BuilderCapabilities {
        presence: BuilderPresence::Ready,
        auto_discovered: true,
        supports_names: true,
        supports_list: true,
        supports_aur: true,
        supports_venus: true,
        storage_ready: true,
        guests_stay_in_folder: true,
        disk_path: Some(String::from("vol0:/cranos/pkgbuilder.img")),
    };
    let hits = [
        InstallerHitView {
            name: "keepassxc",
            version: "2.7.9",
            repo: "extra",
            source: "official",
            description: "Cross-platform password manager",
            votes: 0,
        },
        InstallerHitView {
            name: "firefox",
            version: "136.0",
            repo: "extra",
            source: "official",
            description: "Fast web browser",
            votes: 0,
        },
    ];
    let active = ActiveInstallView {
        job_id: 99,
        package: "keepassxc",
        stage: InstallStage::Packaging,
        item_count: 10,
        elapsed_secs: 25,
        can_cancel: true,
        description: "Building image",
    };

    // 1. /config JSON streaming (legacy BTreeMap/Value builder vs streaming write_system_config_json)
    let config_iters = if cfg!(debug_assertions) { 40 } else { 800 };
    let run_cfg_a = || {
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut hash = 0u64;
            for _ in 0..config_iters {
                let s = legacy_system_config_json(&fixture);
                hash ^= fnv1a_64(s.as_bytes());
                black_box(&s);
            }
            (hash, t0.elapsed().as_micros())
        })
    };
    let run_cfg_b = || {
        let mut out = String::with_capacity(8192);
        let mut scratch = String::with_capacity(256);
        stream_fixture_config(&fixture, &mut out, &mut scratch);
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut hash = 0u64;
            for _ in 0..config_iters {
                stream_fixture_config(&fixture, &mut out, &mut scratch);
                hash ^= fnv1a_64(out.as_bytes());
                black_box(&out);
            }
            (hash, t0.elapsed().as_micros())
        })
    };
    let ((hc_a1, tc_a1), ac_a1, rc_a1, bc_a1) = run_cfg_a();
    let ((hc_b1, tc_b1), ac_b1, rc_b1, bc_b1) = run_cfg_b();
    let ((hc_a2, tc_a2), ac_a2, rc_a2, bc_a2) = run_cfg_a();
    let ((hc_b2, tc_b2), ac_b2, rc_b2, bc_b2) = run_cfg_b();
    assert_eq!(hc_a1, hc_b1);
    assert_eq!(hc_a2, hc_b2);
    assert_eq!((ac_b1, rc_b1, bc_b1), (0, 0, 0));
    assert_eq!((ac_b2, rc_b2, bc_b2), (0, 0, 0));

    // 2. /zygote/status + installer snapshot JSON streaming
    let status_iters = if cfg!(debug_assertions) { 60 } else { 1500 };
    let run_st_a = || {
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut hash = 0u64;
            for _ in 0..status_iters {
                let s1 = legacy_zygote_status_json(&groups);
                let s2 = legacy_installer_snapshot_json(&caps, Some(active), &hits);
                hash ^= fnv1a_64(s1.as_bytes()) ^ fnv1a_64(s2.as_bytes());
                black_box((&s1, &s2));
            }
            (hash, t0.elapsed().as_micros())
        })
    };
    let run_st_b = || {
        let mut out = String::with_capacity(4096);
        write_zygote_status_json(
            &mut out,
            groups.iter().map(|(surface, table)| ZygoteGroupStatusView {
                surface_id: *surface,
                table,
            }),
        );
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut hash = 0u64;
            for _ in 0..status_iters {
                out.clear();
                write_zygote_status_json(
                    &mut out,
                    groups.iter().map(|(surface, table)| ZygoteGroupStatusView {
                        surface_id: *surface,
                        table,
                    }),
                );
                hash ^= fnv1a_64(out.as_bytes());
                out.clear();
                write_installer_snapshot_json(
                    &mut out,
                    InstallerSnapshotView {
                        query: "keepass\"xc",
                        searching: false,
                        status: "Found 2 packages\n",
                        error: Some("AUR timeout\t1"),
                        selected_pkg: Some("keepassxc"),
                        target_container: Some("chrome_shared"),
                        asks_target: true,
                        web: true,
                        gpu: true,
                        audio: false,
                        persistent_home: true,
                        auto_clipboard: false,
                        installing: Some(active.package),
                        builder_available: caps.is_ready(),
                        builder_notice: caps.readiness_notice_static(),
                        builder_caps: &caps,
                        home_notice: Some("Ext4 ready"),
                        install_block_reason: None,
                        active_install: Some(active),
                        results: hits.iter().copied(),
                    },
                );
                hash ^= fnv1a_64(out.as_bytes());
                black_box(&out);
            }
            (hash, t0.elapsed().as_micros())
        })
    };
    let ((hs_a1, ts_a1), as_a1, rs_a1, bs_a1) = run_st_a();
    let ((hs_b1, ts_b1), as_b1, rs_b1, bs_b1) = run_st_b();
    let ((hs_a2, ts_a2), as_a2, rs_a2, bs_a2) = run_st_a();
    let ((hs_b2, ts_b2), as_b2, rs_b2, bs_b2) = run_st_b();
    assert_eq!(hs_a1, hs_b1);
    assert_eq!(hs_a2, hs_b2);
    assert_eq!((as_b1, rs_b1, bs_b1), (0, 0, 0));
    assert_eq!((as_b2, rs_b2, bs_b2), (0, 0, 0));

    // 3. Windows/Steam discovery scoring + percent-encoding + mounts CSV
    let mounts = vec![
        ContainerMount {
            alias: String::from("home"),
            host_path: String::from("/vol0/home/u"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("games"),
            host_path: String::from("/ntfs0/SteamLibrary"),
            mode: MountMode::ReadOnly,
        },
        ContainerMount {
            alias: String::from("pkgout"),
            host_path: String::from("/vol0/cranos/images/inst"),
            mode: MountMode::ReadWrite,
        },
    ];
    let disc_pairs = [
        ("BeatSaber.exe", "Beat Saber"),
        ("UnityCrashHandler64.exe", "Beat Saber"),
        ("Code.exe", "Microsoft VS Code"),
        ("GameLauncher.exe", "Half-Life Alyx"),
        ("unins000.exe", "Mozilla Firefox"),
        ("firefox.exe", "Mozilla Firefox"),
    ];
    let disc_iters = if cfg!(debug_assertions) { 200 } else { 10_000 };
    let run_d_a = || {
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..disc_iters {
                for (exe, dir) in disc_pairs {
                    if !legacy_is_ignored_windows_exe(exe) {
                        acc = acc.wrapping_add(legacy_score_windows_exe(exe, dir) as u64);
                    }
                }
                let enc = legacy_percent_encode("keepassxc-git / aur+extra 2.7");
                let csv: String = mounts
                    .iter()
                    .map(|m| format!("{}:{}", m.alias, m.mode.as_str()))
                    .collect::<Vec<_>>()
                    .join(",");
                acc ^= fnv1a_64(enc.as_bytes()) ^ fnv1a_64(csv.as_bytes());
                black_box((&enc, &csv));
            }
            (acc, t0.elapsed().as_micros())
        })
    };
    let run_d_b = || {
        let mut scratch = String::with_capacity(128);
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut acc = 0u64;
            for _ in 0..disc_iters {
                for (exe, dir) in disc_pairs {
                    if !is_ignored_windows_exe(exe) {
                        acc = acc.wrapping_add(score_windows_exe(exe, dir) as u64);
                    }
                }
                write_percent_encoded_into("keepassxc-git / aur+extra 2.7", &mut scratch);
                acc ^= fnv1a_64(scratch.as_bytes());
                write_mounts_csv_into(&mounts, &mut scratch);
                acc ^= fnv1a_64(scratch.as_bytes());
                black_box(&scratch);
            }
            (acc, t0.elapsed().as_micros())
        })
    };
    let ((hd_a1, td_a1), ad_a1, rd_a1, bd_a1) = run_d_a();
    let ((hd_b1, td_b1), ad_b1, rd_b1, bd_b1) = run_d_b();
    let ((hd_a2, td_a2), ad_a2, rd_a2, bd_a2) = run_d_a();
    let ((hd_b2, td_b2), ad_b2, rd_b2, bd_b2) = run_d_b();
    assert_eq!(hd_a1, hd_b1);
    assert_eq!(hd_a2, hd_b2);
    assert_eq!((ad_b1, rd_b1, bd_b1), (0, 0, 0));
    assert_eq!((ad_b2, rd_b2, bd_b2), (0, 0, 0));

    println!(
        "ABAB /config ({config_iters}x): A1={tc_a1}us ({ac_a1}a/{rc_a1}r/{bc_a1}B) B1={tc_b1}us ({ac_b1}a) A2={tc_a2}us ({ac_a2}a/{rc_a2}r/{bc_a2}B) B2={tc_b2}us ({ac_b2}a) speedup={:.2}x",
        (tc_a1 + tc_a2) as f64 / (tc_b1 + tc_b2).max(1) as f64
    );
    println!(
        "ABAB /zygote+installer ({status_iters}x): A1={ts_a1}us ({as_a1}a/{rs_a1}r/{bs_a1}B) B1={ts_b1}us ({as_b1}a) A2={ts_a2}us ({as_a2}a/{rs_a2}r/{bs_a2}B) B2={ts_b2}us ({as_b2}a) speedup={:.2}x",
        (ts_a1 + ts_a2) as f64 / (ts_b1 + ts_b2).max(1) as f64
    );
    println!(
        "ABAB win-score+pct+csv ({disc_iters}x): A1={td_a1}us ({ad_a1}a/{rd_a1}r/{bd_a1}B) B1={td_b1}us ({ad_b1}a) A2={td_a2}us ({ad_a2}a/{rd_a2}r/{bd_a2}B) B2={td_b2}us ({ad_b2}a) speedup={:.2}x",
        (td_a1 + td_a2) as f64 / (td_b1 + td_b2).max(1) as f64
    );
}
