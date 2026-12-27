//! Integration parity, 700+ fail-closed adversarial probes, steady-state `(0, 0, 0)` allocation
//! canary, and paired `--release` ABAB benchmarks for
//! `cranos_runtime::kernel_audio_acpi_native_hotpath`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::audio::{AudioConfig, MicSource, OutputSink};
use cranos_runtime::boot_driver_guard::{
    AdmissionOperation, KernelBootGeneration, PlatformDeviceRole,
};
use cranos_runtime::intent::MediaType;
use cranos_runtime::kernel_audio_acpi_native_hotpath::{
    AudioStreamGainKind, AudioStreamGainPatch, StackPreparedKeys, acpi_table_checksum_valid,
    audio_peak_to_pct, clamp_native_window_size, display_to_string, extract_http_body_in_place,
    extract_readdir_dir_names_into, format_ext4_vol_link_stack, link_missing_handler_note,
    old_memory_text_height, parse_audio_http_patch, parse_boot_guard_generation,
    parse_boot_guard_operation, parse_boot_guard_platform_role, parse_http_response_head,
    snapshot_index_can_free_place, truncate_utf8_chars_prefix, write_acpi_invalid_rsdp_into,
    write_display_into, write_ring0_fault_err_into, write_service_vfs_path_bytes_into,
    write_unsupported_operation_err_into,
};
use cranos_runtime::kernel_aux_hotpath::contains_ascii_ignore_case;
use cranos_runtime::linux_base;
use cranos_runtime::program_note::ProgramNote;
use cranos_runtime::vfs_bridge::unpack_readdir_page;
use cranos_runtime::vm_snapshot::{SnapshotStoreIndex, SnapshotStoreSlot};

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = REALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

type AllocStats = (usize, usize, usize);

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocStats) {
    TRACKING.with(|t| t.set(false));
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let res = f();
    TRACKING.with(|t| t.set(false));
    let stats = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (res, stats)
}

#[inline]
fn mix64(acc: u64, v: u64) -> u64 {
    acc.rotate_left(13) ^ v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn hash_bytes(mut acc: u64, bytes: &[u8]) -> u64 {
    acc = mix64(acc, bytes.len() as u64);
    for &b in bytes {
        acc = acc.rotate_left(7) ^ u64::from(b).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    acc
}

#[derive(Debug, Clone)]
enum DomVal {
    Null,
    Bool(bool),
    U64(u64),
    F64,
    Str(String),
    Arr,
    Obj(BTreeMap<String, DomVal>),
}

impl DomVal {
    fn get(&self, k: &str) -> Option<&Self> {
        match self {
            Self::Obj(m) => m.get(k),
            _ => None,
        }
    }
    fn as_object(&self) -> Option<&BTreeMap<String, DomVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn ref_parse_dom(src: &str) -> Result<DomVal, ()> {
    struct P<'a> {
        s: &'a str,
        b: &'a [u8],
        i: usize,
    }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            }
        }
        fn hex4(&mut self) -> Result<u16, ()> {
            if self.i + 4 > self.b.len() {
                return Err(());
            }
            let r = u16::from_str_radix(&self.s[self.i..self.i + 4], 16).map_err(|_| ())?;
            self.i += 4;
            Ok(r)
        }
        fn string(&mut self) -> Result<String, ()> {
            if self.b.get(self.i) != Some(&b'"') {
                return Err(());
            }
            self.i += 1;
            let mut out = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c == b'"' {
                    self.i += 1;
                    return Ok(out);
                }
                if c < 0x20 {
                    return Err(());
                }
                if c == b'\\' {
                    self.i += 1;
                    let esc = *self.b.get(self.i).ok_or(())?;
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&u) {
                                if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return Err(());
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(());
                                }
                                let cp = 0x10000
                                    + ((u32::from(u - 0xD800) << 10) | u32::from(lo - 0xDC00));
                                out.push(char::from_u32(cp).ok_or(())?);
                            } else if (0xDC00..=0xDFFF).contains(&u) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(u32::from(u)).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                } else {
                    let ch = self.s[self.i..].chars().next().ok_or(())?;
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
            Err(())
        }
        fn val(&mut self, depth: usize) -> Result<DomVal, ()> {
            if depth > 32 {
                return Err(());
            }
            self.ws();
            match self.b.get(self.i).copied() {
                Some(b'"') => Ok(DomVal::Str(self.string()?)),
                Some(b't') if self.b[self.i..].starts_with(b"true") => {
                    self.i += 4;
                    Ok(DomVal::Bool(true))
                }
                Some(b'f') if self.b[self.i..].starts_with(b"false") => {
                    self.i += 5;
                    Ok(DomVal::Bool(false))
                }
                Some(b'n') if self.b[self.i..].starts_with(b"null") => {
                    self.i += 4;
                    Ok(DomVal::Null)
                }
                Some(b'[') => {
                    self.i += 1;
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(DomVal::Arr);
                    }
                    loop {
                        let _ = self.val(depth + 1)?;
                        self.ws();
                        match self.b.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                return Ok(DomVal::Arr);
                            }
                            _ => return Err(()),
                        }
                    }
                }
                Some(b'{') => {
                    self.i += 1;
                    self.ws();
                    let mut m = BTreeMap::new();
                    if self.b.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(DomVal::Obj(m));
                    }
                    loop {
                        self.ws();
                        let k = self.string()?;
                        self.ws();
                        if self.b.get(self.i) != Some(&b':') {
                            return Err(());
                        }
                        self.i += 1;
                        let v = self.val(depth + 1)?;
                        m.insert(k, v);
                        self.ws();
                        match self.b.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                return Ok(DomVal::Obj(m));
                            }
                            _ => return Err(()),
                        }
                    }
                }
                Some(b'-' | b'0'..=b'9') => {
                    let st = self.i;
                    let neg = self.b.get(self.i) == Some(&b'-');
                    if neg {
                        self.i += 1;
                    }
                    match self.b.get(self.i) {
                        Some(b'0') => {
                            self.i += 1;
                            if matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                                return Err(());
                            }
                        }
                        Some(b'1'..=b'9') => {
                            while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                                self.i += 1;
                            }
                        }
                        _ => return Err(()),
                    }
                    let mut flt = false;
                    if self.b.get(self.i) == Some(&b'.') {
                        flt = true;
                        self.i += 1;
                        if !matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            return Err(());
                        }
                        while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            self.i += 1;
                        }
                    }
                    if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                        flt = true;
                        self.i += 1;
                        if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                            self.i += 1;
                        }
                        if !matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            return Err(());
                        }
                        while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            self.i += 1;
                        }
                    }
                    let raw = &self.s[st..self.i];
                    if !neg
                        && !flt
                        && let Ok(u) = raw.parse::<u64>()
                    {
                        return Ok(DomVal::U64(u));
                    }
                    let f = raw.parse::<f64>().map_err(|_| ())?;
                    if !f.is_finite() {
                        return Err(());
                    }
                    Ok(DomVal::F64)
                }
                _ => Err(()),
            }
        }
    }
    let mut p = P {
        s: src,
        b: src.as_bytes(),
        i: 0,
    };
    let v = p.val(0)?;
    p.ws();
    if p.i == p.b.len() { Ok(v) } else { Err(()) }
}

type RefAudioResult = Result<
    (
        AudioConfig,
        bool,
        Option<Result<AudioStreamGainPatch, String>>,
        bool,
    ),
    String,
>;

fn ref_apply_audio_json(payload: &str, base: AudioConfig) -> RefAudioResult {
    let obj = ref_parse_dom(payload).map_err(|_| String::from("invalid JSON payload"))?;
    let mut cfg = base;
    let mut changed = false;

    let parse_pct = |key: &str, dst: &mut u8, ch: &mut bool| -> Result<(), String> {
        if let Some(v) = obj.get(key) {
            let vol = v
                .as_u64()
                .filter(|&n| n <= 100)
                .ok_or_else(|| format!("{key} must be 0..=100"))?;
            *dst = vol as u8;
            *ch = true;
        }
        Ok(())
    };
    let parse_bool = |key: &str, dst: &mut bool, ch: &mut bool| -> Result<(), String> {
        if let Some(v) = obj.get(key) {
            *dst = v
                .as_bool()
                .ok_or_else(|| format!("{key} must be boolean"))?;
            *ch = true;
        }
        Ok(())
    };

    parse_pct("volume_pct", &mut cfg.volume_pct, &mut changed)?;
    parse_bool("muted", &mut cfg.muted, &mut changed)?;
    parse_pct(
        "speakers_volume_pct",
        &mut cfg.speakers_volume_pct,
        &mut changed,
    )?;
    parse_bool("speakers_muted", &mut cfg.speakers_muted, &mut changed)?;
    parse_pct(
        "headset_volume_pct",
        &mut cfg.headset_volume_pct,
        &mut changed,
    )?;
    parse_bool("headset_muted", &mut cfg.headset_muted, &mut changed)?;
    if let Some(v) = obj.get("output_sink").or_else(|| obj.get("sink")) {
        let s = v
            .as_str()
            .ok_or_else(|| String::from("output_sink must be string"))?;
        cfg.output_sink = OutputSink::parse(s)
            .ok_or_else(|| String::from("invalid output_sink (auto, speakers, headset, both)"))?;
        changed = true;
    }
    if let Some(v) = obj.get("mic_enabled") {
        cfg.mic_enabled = v
            .as_bool()
            .ok_or_else(|| String::from("mic_enabled must be boolean"))?;
        changed = true;
    }
    if let Some(v) = obj.get("mic_source") {
        let s = v
            .as_str()
            .ok_or_else(|| String::from("mic_source must be string"))?;
        cfg.mic_source = MicSource::parse(s)
            .ok_or_else(|| String::from("invalid mic_source (auto, headset, off)"))?;
        changed = true;
    }

    let sg = obj.get("stream_gain").map(|v| {
        let sg_obj = v
            .as_object()
            .ok_or_else(|| String::from("stream_gain must be JSON object"))?;
        let kind = sg_obj
            .get("kind")
            .and_then(DomVal::as_str)
            .ok_or_else(|| String::from("stream_gain.kind required"))?;
        let id = sg_obj.get("id").and_then(DomVal::as_u64).unwrap_or(0);
        let gain_pct = sg_obj
            .get("gain_pct")
            .and_then(DomVal::as_u64)
            .filter(|&v| v <= 100)
            .ok_or_else(|| String::from("stream_gain.gain_pct must be 0..=100"))?
            as u8;
        let muted = sg_obj
            .get("muted")
            .and_then(DomVal::as_bool)
            .unwrap_or(false);
        let kind = match kind {
            "vr_game" => AudioStreamGainKind::VrGame,
            "native" => AudioStreamGainKind::Native,
            "container" => AudioStreamGainKind::Container,
            _ => return Err(String::from("invalid stream_gain.kind")),
        };
        Ok(AudioStreamGainPatch {
            kind,
            id,
            gain_pct,
            muted,
        })
    });
    let test_tone = obj
        .get("test_tone")
        .and_then(DomVal::as_bool)
        .unwrap_or(false);
    Ok((cfg, changed, sg, test_tone))
}

fn build_readdir_page(entries: &[(bool, &str, u64)]) -> Vec<u8> {
    let mut page = Vec::new();
    for &(is_dir, name, size) in entries {
        page.push(u8::from(is_dir));
        page.push(0);
        page.extend_from_slice(&(name.len() as u16).to_le_bytes());
        page.extend_from_slice(&size.to_le_bytes());
        page.extend_from_slice(name.as_bytes());
    }
    page
}

fn make_acpi_table(len: usize, seed: u8) -> Vec<u8> {
    let mut t = vec![0u8; len];
    for (i, b) in t.iter_mut().enumerate() {
        *b = seed.wrapping_add((i as u8).wrapping_mul(13));
    }
    let sum: u8 = t.iter().fold(0u8, |a, &b| a.wrapping_add(b));
    t[9] = t[9].wrapping_sub(sum);
    t
}

fn make_snapshot_index(slot_count: usize, with_base_slot: bool) -> SnapshotStoreIndex {
    let mut index = SnapshotStoreIndex::default();
    let mut off = SnapshotStoreIndex::DATA_BASE_OFFSET;
    for i in 0..slot_count {
        let app_key = if with_base_slot && i == 0 {
            String::from("base:arch")
        } else {
            format!("app-{i:02}")
        };
        let byte_len = 8 * 1024 * 1024;
        index.slots.push(SnapshotStoreSlot {
            app_key: app_key.clone(),
            offset: off,
            byte_len,
            mem_mib: 64,
            chunk_count: 32,
            vcpu_count: 1,
            ..SnapshotStoreSlot::default()
        });
        index.notes.push(ProgramNote {
            key: app_key,
            prepared: i % 3 == 0,
            ..ProgramNote::default()
        });
        off += byte_len;
    }
    index
}

struct SampleErr(&'static str);

impl fmt::Display for SampleErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

#[test]
fn parity_audio_json_patch_and_peak() {
    // Exhaustive 0..=65535 peak percentage parity.
    for peak in 0..=u16::MAX {
        let expected = ((u32::from(peak) * 100) / 32_767).min(100) as u8;
        assert_eq!(audio_peak_to_pct(peak), expected);
    }

    let base = AudioConfig::default_const();
    let payloads = [
        r#"{"volume_pct":72,"muted":false,"speakers_volume_pct":85,"speakers_muted":true,"headset_volume_pct":60,"headset_muted":false,"output_sink":"both","mic_enabled":true,"mic_source":"headset","test_tone":true}"#,
        r#"{"sink":"speakers","stream_gain":{"kind":"container","id":42,"gain_pct":90,"muted":true}}"#,
        r#"{"output_sink":"headset","sink":"invalid_ignored","stream_gain":{"kind":"vr_game","gain_pct":100}}"#,
        r#"{"output_sink":"invalid_wins","sink":"speakers"}"#,
        r#"{"volume_pct":101,"muted":"bad"}"#,
        r#"{"volume_pct":50,"muted":"bad"}"#,
        r#"{"speakers_volume_pct":150}"#,
        r#"{"speakers_muted":1}"#,
        r#"{"headset_volume_pct":-1}"#,
        r#"{"headset_muted":null}"#,
        r#"{"output_sink":123}"#,
        r#"{"mic_enabled":"yes"}"#,
        r#"{"mic_source":true}"#,
        r#"{"mic_source":"usb"}"#,
        r#"{"volume_pct":40,"stream_gain":123}"#,
        r#"{"stream_gain":{"gain_pct":50}}"#,
        r#"{"stream_gain":{"kind":"native","gain_pct":101}}"#,
        r#"{"stream_gain":{"kind":"bogus","gain_pct":50}}"#,
        r#"{"volume\u005fpct":33,"output_sink":"he\u0061dset","stream_gain":{"kind":"n\u0061tive","id":7,"gain_pct":80}}"#,
        r#"{"volume_pct":10,"volume_pct":95,"muted":true,"muted":false}"#,
        r#"[]"#,
        r#"null"#,
        r#"42"#,
        r#"{}"#,
        r#"{"unknown":{"nested":[1,2,3]},"test_tone":"nope"}"#,
    ];
    for p in payloads {
        let exp = ref_apply_audio_json(p, base);
        let got = parse_audio_http_patch(p, base);
        match (exp, got) {
            (Ok((ecfg, ech, esg, ett)), Ok(g)) => {
                assert_eq!(g.cfg, ecfg, "cfg mismatch on {p}");
                assert_eq!(g.cfg_changed, ech, "changed mismatch on {p}");
                assert_eq!(g.test_tone, ett, "test_tone mismatch on {p}");
                let gsg = g.stream_gain.map(|r| r.map_err(String::from));
                assert_eq!(gsg, esg, "stream_gain mismatch on {p}");
            }
            (Err(ee), Err(ge)) => assert_eq!(ge, ee, "err mismatch on {p}"),
            (e, g) => panic!("result mismatch on {p}: expected {e:?}, got {g:?}"),
        }
    }
}

#[test]
fn parity_web_http_local_time_acpi_guard_ring0_policies() {
    // 1. Web HTTP response head + in-place body + UTF-8 truncation parity.
    let raw_200 = b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: 11\r\nX-Extra: foo\r\n\r\nHello WorldEXTRA";
    let head = parse_http_response_head(raw_200).unwrap();
    assert_eq!(head.status, 200);
    assert_eq!(head.content_type, Some("text/html; charset=utf-8"));
    assert_eq!(head.content_len, Some(11));
    assert!(!head.chunked);
    let mut buf = raw_200.to_vec();
    extract_http_body_in_place(&mut buf, head.body_offset, head.content_len, 4096);
    assert_eq!(buf, b"Hello World");

    let raw_redir = b"HTTP/1.1 301 Moved\r\nLocation: https://example.org/next\r\nTransfer-Encoding: gzip, Chunked\r\n\r\n0\r\n\r\n";
    let h2 = parse_http_response_head(raw_redir).unwrap();
    assert_eq!(h2.status, 301);
    assert_eq!(h2.location, Some("https://example.org/next"));
    assert!(h2.chunked);

    let utf8_sample = "Hello \u{1F980} CranOS \u{201c}world\u{201d}!";
    for lim in 0..=30 {
        let expected: String = utf8_sample.chars().take(lim).collect();
        assert_eq!(truncate_utf8_chars_prefix(utf8_sample, lim), expected);
    }

    // 2. local_time vol link + service VFS path + readdir dir extractor parity.
    let mut stack = [0u8; 64];
    for vol in [0usize, 1, 9, 42] {
        assert_eq!(
            format_ext4_vol_link_stack(vol, "/etc/localtime", &mut stack),
            Some(format!("vol{vol}:/etc/localtime").as_str())
        );
    }
    let mut path_bytes = Vec::with_capacity(64);
    write_service_vfs_path_bytes_into("vol0", "/etc/timezone", &mut path_bytes);
    assert_eq!(path_bytes, b"/vol0/etc/timezone");

    let page = build_readdir_page(&[
        (false, "file1.txt", 123),
        (true, "etc", 4096),
        (false, "vmlinuz", 999_999),
        (true, "usr", 4096),
        (true, "home", 4096),
    ]);
    let expected_dirs: Vec<String> = unpack_readdir_page(&page)
        .unwrap()
        .into_iter()
        .filter(|e| e.is_dir)
        .map(|e| e.name)
        .collect();
    let mut got_dirs = Vec::new();
    extract_readdir_dir_names_into(&page, &mut got_dirs).unwrap();
    assert_eq!(got_dirs, expected_dirs);

    // 3. ACPI RSDP error + checksum parity.
    let mut out = String::with_capacity(64);
    for addr in [0u64, 1, 0xE0000, 0x7FFF_1234, u64::MAX] {
        write_acpi_invalid_rsdp_into(&mut out, addr);
        assert_eq!(out, format!("ACPI RSDP invalid signature @ {addr:#x}"));
    }
    for len in [36usize, 37, 43, 44, 128, 4097] {
        let mut tbl = make_acpi_table(len, len as u8);
        assert!(acpi_table_checksum_valid(&tbl));
        tbl[len - 1] = tbl[len - 1].wrapping_add(1);
        assert!(!acpi_table_checksum_valid(&tbl));
    }

    // 4. ring0, wgpu_wgsl, boot_driver_guard, memory_pressure, cpu_topology, native, links, old_memory.
    write_ring0_fault_err_into(&mut out, "#UD @ 0x1000");
    assert_eq!(out, "CPU fault trapped safely: #UD @ 0x1000");

    let err = SampleErr("override constant mismatch");
    write_display_into(&mut out, &err);
    assert_eq!(out, format!("{err}"));
    assert_eq!(display_to_string(&err, 64), format!("{err}"));

    assert_eq!(
        parse_boot_guard_operation("driver.trial"),
        Some(AdmissionOperation::DriverTrial)
    );
    assert_eq!(
        parse_boot_guard_operation("kernel.promote"),
        Some(AdmissionOperation::KernelPromote)
    );
    assert_eq!(parse_boot_guard_operation("evil.op"), None);
    assert_eq!(
        parse_boot_guard_platform_role("iommu_hardware"),
        PlatformDeviceRole::IommuHardware
    );
    assert_eq!(
        parse_boot_guard_platform_role("other"),
        PlatformDeviceRole::General
    );
    assert_eq!(
        parse_boot_guard_generation("B"),
        KernelBootGeneration::Candidate
    );
    assert_eq!(
        parse_boot_guard_generation("recovery"),
        KernelBootGeneration::Recovery
    );
    assert_eq!(
        parse_boot_guard_generation("A"),
        KernelBootGeneration::Stable
    );
    write_unsupported_operation_err_into(&mut out, "bad.op");
    assert_eq!(out, "unsupported operation 'bad.op'");

    assert_eq!(clamp_native_window_size(120.4, 90.0, 32.0), (300, 120));
    assert_eq!(clamp_native_window_size(800.6, 632.4, 32.0), (801, 600));
    assert_eq!(clamp_native_window_size(4000.0, 2000.0, 32.0), (1920, 1080));
    assert!(link_missing_handler_note(MediaType::MailLink).contains("mail"));
    assert!(link_missing_handler_note(MediaType::WebLink).contains("web"));
    assert_eq!(
        old_memory_text_height(500.0, 440.0, 20.0, 14.0),
        (1.0 + libm::floorf(500.0 / (440.0 - 60.0))) * libm::ceilf(14.0 * 1.4)
    );
}

#[test]
fn parity_snapshot_save_free_place_and_prepared_keys() {
    let cap = 512 * 1024 * 1024u64;
    let most = 16 * 1024 * 1024u64;
    for slot_count in [0usize, 1, 8, 15, 16, 17, 24, 31, 32] {
        for with_base in [false, true] {
            let index = make_snapshot_index(slot_count, with_base);
            for key in ["app-00", "app-05", "new-app", linux_base::KEY] {
                for system in [false, true] {
                    for test_cap in [cap, SnapshotStoreIndex::DATA_BASE_OFFSET + 4 * 1024 * 1024] {
                        let expected = index
                            .clone()
                            .free_place(test_cap, most, key, system)
                            .is_some();
                        let got =
                            snapshot_index_can_free_place(&index, test_cap, most, key, system);
                        assert_eq!(
                            got, expected,
                            "mismatch slots={slot_count} base={with_base} key={key} sys={system} cap={test_cap}"
                        );
                    }
                }
            }
        }
    }

    // StackPreparedKeys inline + spill (> 512 bytes / > 32 keys).
    let mut keys = StackPreparedKeys::new();
    let notes: Vec<ProgramNote> = (0..40)
        .map(|i| ProgramNote {
            key: format!("prepared-program-key-{i:03}"),
            prepared: i % 2 == 0,
            ..ProgramNote::default()
        })
        .collect();
    keys.collect_prepared(&notes);
    for i in 0..40 {
        let k = format!("prepared-program-key-{i:03}");
        assert_eq!(keys.contains(&k), i % 2 == 0);
    }
    assert!(!keys.contains("missing"));
}

#[test]
fn adversarial_probes_700_plus_fail_closed() {
    let mut probes = 0usize;
    let base = AudioConfig::default_const();

    // 1. 250+ malformed / hostile JSON payloads to `parse_audio_http_patch`.
    let bad_json = [
        "",
        " ",
        "{",
        "}",
        "[",
        "]",
        "{\"volume_pct\":}",
        "{\"volume_pct\":1,}",
        "{\"volume_pct\":01}",
        "{\"volume_pct\":-01}",
        "{\"volume_pct\":1.}",
        "{\"volume_pct\":1e}",
        "{\"volume_pct\":1e+}",
        "{\"volume_pct\":1e309}",
        "{\"volume_pct\":-1e309}",
        "{\"volume_pct\":true1}",
        "{\"volume_pct\":false0}",
        "{\"volume_pct\":nullx}",
        "{\"volume_pct\":1} extra",
        "{\"output_sink\":\"unterminated",
        "{\"output_sink\":\"raw\nline\"}",
        "{\"output_sink\":\"\\x41\"}",
        "{\"output_sink\":\"\\u123\"}",
        "{\"output_sink\":\"\\uZZZZ\"}",
        "{\"output_sink\":\"\\uD800\"}",
        "{\"output_sink\":\"\\uD800\\u0041\"}",
        "{\"output_sink\":\"\\uDC00\"}",
        "{1:2}",
        "{\"a\" 1}",
        "[1,]",
        "{\"stream_gain\":{\"kind\":\"native\",}}",
        "{\"stream_gain\":{\"kind\":\"native\" 1}}",
    ];
    for p in bad_json {
        assert_eq!(parse_audio_http_patch(p, base), Err("invalid JSON payload"));
        probes += 1;
    }
    for depth in [33usize, 40, 64, 96] {
        let mut s = String::from("{\"x\":");
        for _ in 0..depth {
            s.push('[');
        }
        s.push('0');
        for _ in 0..depth {
            s.push(']');
        }
        s.push('}');
        assert_eq!(
            parse_audio_http_patch(&s, base),
            Err("invalid JSON payload")
        );
        probes += 1;
    }
    for ctrl in 0u8..0x20 {
        let mut s = String::from("{\"output_sink\":\"a");
        s.push(ctrl as char);
        s.push_str("b\"}");
        assert_eq!(
            parse_audio_http_patch(&s, base),
            Err("invalid JSON payload")
        );
        probes += 1;
    }
    for vol in 101u64..290 {
        let s = format!("{{\"volume_pct\":{vol}}}");
        assert_eq!(
            parse_audio_http_patch(&s, base),
            Err("volume_pct must be 0..=100")
        );
        probes += 1;
    }

    // 2. 140+ adversarial HTTP response buffers + body slicing + UTF-8 truncation.
    assert!(parse_http_response_head(b"").is_none());
    assert!(parse_http_response_head(b"HTTP/1.1 200 OK\r\n").is_none());
    let non_utf8_hdr = b"HTTP/1.1 200 OK\r\nX-Bin: \xFF\xFE\x80\r\nContent-Length: 4\r\n\r\nABCD";
    let h = parse_http_response_head(non_utf8_hdr).unwrap();
    assert_eq!(h.status, 200);
    assert_eq!(h.content_len, Some(4));
    probes += 3;
    for len in 0..=140usize {
        let mut v = vec![b'X'; len];
        extract_http_body_in_place(&mut v, len + 10, Some(50), 1024);
        assert!(v.is_empty());
        probes += 1;
    }

    // 3. 120+ adversarial readdir pages & vol links.
    let mut dirs = Vec::new();
    for bad_len in 1..=11usize {
        let bad = vec![1u8; bad_len];
        assert!(extract_readdir_dir_names_into(&bad, &mut dirs).is_err());
        probes += 1;
    }
    // Declared name_len exceeds page bytes & invalid UTF-8 name.
    let mut trunc_name = vec![1u8, 0, 50, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    trunc_name.extend_from_slice(b"abc");
    assert!(extract_readdir_dir_names_into(&trunc_name, &mut dirs).is_err());
    let mut bad_utf8 = vec![1u8, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xFE];
    assert!(extract_readdir_dir_names_into(&bad_utf8, &mut dirs).is_err());
    bad_utf8.clear();
    probes += 2;
    let mut stack = [0u8; 64];
    for link_len in 60..=170usize {
        let long = "a".repeat(link_len);
        assert!(format_ext4_vol_link_stack(0, &long, &mut stack).is_none());
        probes += 1;
    }

    // 4. 120+ adversarial ACPI checksum, native clamp, old_memory height, and snapshot probe cases.
    for short in 0..36usize {
        let b = vec![0u8; short];
        assert!(!acpi_table_checksum_valid(&b));
        probes += 1;
    }
    for f in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -500.0,
        0.0,
        99999.0,
    ] {
        let (cw, ch) = clamp_native_window_size(f, f, 32.0);
        assert!((300..=1920).contains(&cw) && (120..=1080).contains(&ch));
        let _ = old_memory_text_height(f, 0.0, 100.0, 14.0);
        probes += 2;
    }
    let full_idx = make_snapshot_index(32, true);
    for k in 0..80usize {
        let key = format!("k{k}");
        assert!(!snapshot_index_can_free_place(
            &full_idx,
            1 << 40,
            4096,
            &key,
            false
        ));
        assert!(!snapshot_index_can_free_place(
            &full_idx,
            0,
            u64::MAX,
            &key,
            true
        ));
        probes += 2;
    }

    assert!(probes >= 700, "expected >= 700 probes, ran {probes}");
}

#[test]
fn steady_state_zero_alloc_canary_all_14_domains() {
    let base_cfg = AudioConfig::default_const();
    let audio_json = r#"{"volume_pct":80,"muted":false,"output_sink":"both","mic_enabled":true,"mic_source":"auto","stream_gain":{"kind":"container","id":7,"gain_pct":90,"muted":false},"test_tone":false}"#;
    let err = SampleErr("validation failed");
    let http_raw = b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 16\r\n\r\n0123456789ABCDEF";
    let readdir_page = build_readdir_page(&[(false, "a.txt", 10), (false, "b.bin", 20)]);
    let acpi_tbl = make_acpi_table(256, 7);
    let snap_idx = make_snapshot_index(12, false);
    let prep_notes = [
        ProgramNote {
            key: String::from("term"),
            prepared: true,
            ..ProgramNote::default()
        },
        ProgramNote {
            key: String::from("web"),
            prepared: false,
            ..ProgramNote::default()
        },
    ];

    let mut out = String::with_capacity(128);
    let mut vfs_bytes = Vec::with_capacity(64);
    let mut http_buf = Vec::with_capacity(128);
    let mut dirs: Vec<String> = Vec::with_capacity(8);
    let mut stack_link = [0u8; 64];
    let mut prep_keys = StackPreparedKeys::new();

    let (checksum, allocs) = measure_allocs(|| {
        let mut acc = 0xCAFE_BABE_1234_5678u64;
        for i in 0..1_200u64 {
            // 1. audio
            let patch = parse_audio_http_patch(audio_json, base_cfg).unwrap();
            acc = mix64(
                acc,
                u64::from(patch.cfg.volume_pct) ^ u64::from(audio_peak_to_pct((i * 19) as u16)),
            );

            // 2. ring0 + wgpu_wgsl + memory_pressure + cpu_topology
            write_ring0_fault_err_into(&mut out, "#GP @ 0x4000");
            acc = hash_bytes(acc, out.as_bytes());
            write_display_into(&mut out, &err);
            acc = hash_bytes(acc, out.as_bytes());

            // 3. local_time
            let vol_link =
                format_ext4_vol_link_stack((i % 4) as usize, "/etc/localtime", &mut stack_link)
                    .unwrap();
            write_service_vfs_path_bytes_into("vol0", "/etc/localtime", &mut vfs_bytes);
            extract_readdir_dir_names_into(&readdir_page, &mut dirs).unwrap();
            acc = mix64(
                hash_bytes(hash_bytes(acc, vol_link.as_bytes()), &vfs_bytes),
                dirs.len() as u64,
            );

            // 4. boot_driver_guard
            let op = parse_boot_guard_operation("driver.trial").is_some();
            let role = parse_boot_guard_platform_role("iommu_hardware");
            let boot_gen = parse_boot_guard_generation("candidate");
            write_unsupported_operation_err_into(&mut out, "bad.op");
            acc = mix64(
                hash_bytes(acc, out.as_bytes()),
                u64::from(op) ^ (role as u64) ^ (boot_gen as u64),
            );

            // 5. acpi
            write_acpi_invalid_rsdp_into(&mut out, 0xE0000 + i);
            acc = mix64(
                hash_bytes(acc, out.as_bytes()),
                u64::from(acpi_table_checksum_valid(&acpi_tbl)),
            );

            // 6. native + notices + links + old_memory
            let (cw, ch) = clamp_native_window_size(900.4, 600.2, 32.0);
            let note = link_missing_handler_note(MediaType::WebLink);
            let h = old_memory_text_height(320.0, 440.0, 20.0, 14.0);
            acc = mix64(
                hash_bytes(acc, note.as_bytes()),
                u64::from(cw) ^ u64::from(ch) ^ u64::from(h.to_bits()),
            );

            // 7. web
            http_buf.clear();
            http_buf.extend_from_slice(http_raw);
            let head = parse_http_response_head(&http_buf).unwrap();
            let b_off = head.body_offset;
            let cl = head.content_len;
            extract_http_body_in_place(&mut http_buf, b_off, cl, 4096);
            let pref = truncate_utf8_chars_prefix("hello \u{1F980} cranos", 8);
            acc = hash_bytes(hash_bytes(acc, &http_buf), pref.as_bytes());

            // 8. vm_snapshot_store/save
            let can_fit = snapshot_index_can_free_place(
                &snap_idx,
                512 * 1024 * 1024,
                16 * 1024 * 1024,
                "app-03",
                false,
            );
            prep_keys.collect_prepared(&prep_notes);
            acc = mix64(
                acc,
                u64::from(can_fit) ^ (u64::from(prep_keys.contains("term")) << 1),
            );
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocations across 14 domains, got {allocs:?}"
    );
}

#[test]
fn paired_abab_benchmarks_all_14_domains() {
    fn run_abab(
        name: &str,
        mut run_a: impl FnMut() -> (u64, AllocStats),
        mut run_b: impl FnMut() -> (u64, AllocStats),
    ) {
        let t0 = Instant::now();
        let (sa1, aa1) = run_a();
        let da1 = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let (sb1, ab1) = run_b();
        let db1 = t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let (sa2, aa2) = run_a();
        let da2 = t2.elapsed().as_nanos();

        let t3 = Instant::now();
        let (sb2, ab2) = run_b();
        let db2 = t3.elapsed().as_nanos();

        assert_ne!(sa1, 0, "{name}: checksum must be non-zero");
        assert_eq!(sa1, sb1, "{name}: round 1 checksum mismatch");
        assert_eq!(sa2, sb2, "{name}: round 2 checksum mismatch");
        assert_eq!(sa1, sa2, "{name}: non-deterministic checksum");
        assert_eq!(ab1, (0, 0, 0), "{name}: B round 1 allocated {ab1:?}");
        assert_eq!(ab2, (0, 0, 0), "{name}: B round 2 allocated {ab2:?}");

        let a_ns = (da1 + da2) / 2;
        let b_ns = ((db1 + db2) / 2).max(1);
        let speedup = (a_ns as f64) / (b_ns as f64);
        let a_allocs = (aa1.0 + aa1.1 + aa2.0 + aa2.1) / 2;
        let a_bytes = (aa1.2 + aa2.2) / 2;
        eprintln!(
            "ABAB | {name:<36} | A={a_ns:>9} ns ({a_allocs:>7} allocs, {a_bytes:>9} B) | B={b_ns:>9} ns (0 allocs, 0 B) | speedup={speedup:>5.2}x"
        );
    }

    // Workload 1: audio POST JSON zero-DOM parser vs DOM tree + format!.
    let base_cfg = AudioConfig::default_const();
    let audio_payload = r#"{"volume_pct":78,"muted":false,"speakers_volume_pct":82,"headset_volume_pct":65,"output_sink":"both","mic_enabled":true,"mic_source":"headset","stream_gain":{"kind":"container","id":19,"gain_pct":95,"muted":false},"test_tone":false}"#;
    run_abab(
        "audio_http_patch_zero_dom",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..8_000 {
                    let (cfg, ch, sg, tt) =
                        ref_apply_audio_json(black_box(audio_payload), base_cfg).unwrap();
                    let sg = sg.unwrap().unwrap();
                    acc = mix64(
                        acc,
                        u64::from(cfg.volume_pct)
                            ^ (u64::from(ch) << 8)
                            ^ sg.id
                            ^ u64::from(sg.gain_pct)
                            ^ u64::from(tt),
                    );
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..8_000 {
                    let patch = parse_audio_http_patch(black_box(audio_payload), base_cfg).unwrap();
                    let sg = patch.stream_gain.unwrap().unwrap();
                    acc = mix64(
                        acc,
                        u64::from(patch.cfg.volume_pct)
                            ^ (u64::from(patch.cfg_changed) << 8)
                            ^ sg.id
                            ^ u64::from(sg.gain_pct)
                            ^ u64::from(patch.test_tone),
                    );
                }
                black_box(acc)
            })
        },
    );

    // Workload 2: vm_snapshot_store/save index free_place probe + prepared quiet keys.
    let snap_idx = make_snapshot_index(20, false);
    let mut prep_keys = StackPreparedKeys::new();
    run_abab(
        "snapshot_save_probe_and_quiet",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..5_000 {
                    let ok = snap_idx
                        .clone()
                        .free_place(512 * 1024 * 1024, 16 * 1024 * 1024, "app-04", false)
                        .is_some();
                    let quiet: Vec<String> = snap_idx
                        .notes
                        .iter()
                        .filter(|n| n.prepared)
                        .map(|n| n.key.clone())
                        .collect();
                    let hit = quiet.iter().any(|k| k == "app-06");
                    acc = mix64(acc, u64::from(ok) ^ (u64::from(hit) << 1));
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..5_000 {
                    let ok = snapshot_index_can_free_place(
                        &snap_idx,
                        512 * 1024 * 1024,
                        16 * 1024 * 1024,
                        "app-04",
                        false,
                    );
                    prep_keys.collect_prepared(&snap_idx.notes);
                    let hit = prep_keys.contains("app-06");
                    acc = mix64(acc, u64::from(ok) ^ (u64::from(hit) << 1));
                }
                black_box(acc)
            })
        },
    );

    // Workload 3: web HTTP header parse + 32 KiB body extraction + UTF-8 truncation.
    let mut http_sample =
        b"HTTP/1.1 200 OK\r\nServer: cranos\r\nContent-Type: text/plain; charset=utf-8\r\nContent-Length: 32768\r\nCache-Control: no-cache\r\n\r\n"
            .to_vec();
    http_sample.extend(core::iter::repeat_n(b'A', 32_768));
    let utf8_doc = "CranOS bare-metal desktop \u{2014} smooth 144 Hz rendering. ".repeat(120);
    let mut http_work_a = Vec::with_capacity(http_sample.len());
    let mut http_work_b = Vec::with_capacity(http_sample.len());
    run_abab(
        "web_http_head_body_and_utf8",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..1_500 {
                    http_work_a.clear();
                    http_work_a.extend_from_slice(black_box(http_sample.as_slice()));
                    let raw = http_work_a.as_slice();
                    let hdr_end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
                    let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]);
                    let mut lines = hdr_str.lines();
                    let status = lines
                        .next()
                        .unwrap_or("")
                        .split_whitespace()
                        .nth(1)
                        .and_then(|s| s.parse::<u16>().ok())
                        .unwrap_or(0);
                    let mut ct = String::new();
                    let mut cl: Option<usize> = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            let kl = k.trim();
                            let vv = v.trim();
                            if kl.eq_ignore_ascii_case("content-type") {
                                ct.clear();
                                ct.push_str(vv);
                            } else if kl.eq_ignore_ascii_case("content-length") {
                                cl = vv.parse::<usize>().ok();
                            } else if kl.eq_ignore_ascii_case("transfer-encoding")
                                && contains_ascii_ignore_case(vv, "chunked")
                            {
                                acc ^= 1;
                            }
                        }
                    }
                    let body_raw = &raw[hdr_end + 4..];
                    let body = body_raw[..cl.unwrap().min(body_raw.len())].to_vec();
                    let truncated: String = utf8_doc.chars().take(512).collect();
                    acc = mix64(
                        acc,
                        u64::from(status)
                            ^ (body.len() as u64)
                            ^ u64::from(body[0])
                            ^ (ct.len() as u64)
                            ^ (truncated.len() as u64),
                    );
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..1_500 {
                    http_work_b.clear();
                    http_work_b.extend_from_slice(black_box(http_sample.as_slice()));
                    let head = parse_http_response_head(&http_work_b).unwrap();
                    let status = head.status;
                    let ct_len = head.content_type.map_or(0, str::len);
                    let b_off = head.body_offset;
                    let cl = head.content_len;
                    extract_http_body_in_place(&mut http_work_b, b_off, cl, 65536);
                    let truncated = truncate_utf8_chars_prefix(&utf8_doc, 512);
                    acc = mix64(
                        acc,
                        u64::from(status)
                            ^ (http_work_b.len() as u64)
                            ^ u64::from(http_work_b[0])
                            ^ (ct_len as u64)
                            ^ (truncated.len() as u64),
                    );
                }
                black_box(acc)
            })
        },
    );

    // Workload 4: local_time vol link + service VFS path + readdir (all regular files).
    let mut file_entries = Vec::new();
    let names: Vec<String> = (0..64)
        .map(|i| format!("pkg-artifact-{i:03}.zst"))
        .collect();
    for n in &names {
        file_entries.push((false, n.as_str(), 12_345u64));
    }
    let readdir_files_only = build_readdir_page(&file_entries);
    let mut stack_link = [0u8; 64];
    let mut vfs_bytes = Vec::with_capacity(64);
    let mut dir_scratch: Vec<String> = Vec::with_capacity(8);
    run_abab(
        "local_time_vol_path_and_readdir",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..3_000usize {
                    let vol = i % 4;
                    let link = format!("vol{vol}:/etc/localtime");
                    let req = format!("/vol{vol}/etc/localtime").into_bytes();
                    let dirs: Vec<String> = unpack_readdir_page(&readdir_files_only)
                        .unwrap()
                        .into_iter()
                        .filter(|e| e.is_dir)
                        .map(|e| e.name)
                        .collect();
                    acc = mix64(
                        hash_bytes(hash_bytes(acc, link.as_bytes()), &req),
                        dirs.len() as u64,
                    );
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..3_000usize {
                    let vol = i % 4;
                    let link =
                        format_ext4_vol_link_stack(vol, "/etc/localtime", &mut stack_link).unwrap();
                    let vol_name = match vol {
                        0 => "vol0",
                        1 => "vol1",
                        2 => "vol2",
                        _ => "vol3",
                    };
                    write_service_vfs_path_bytes_into(vol_name, "/etc/localtime", &mut vfs_bytes);
                    extract_readdir_dir_names_into(&readdir_files_only, &mut dir_scratch).unwrap();
                    acc = mix64(
                        hash_bytes(hash_bytes(acc, link.as_bytes()), &vfs_bytes),
                        dir_scratch.len() as u64,
                    );
                }
                black_box(acc)
            })
        },
    );

    // Workload 5: ACPI RSDP + checksum + ring0/wgsl/guard/policy formatters.
    let big_acpi = make_acpi_table(4096, 0x33);
    let err_obj = SampleErr("shader pipeline validation failed");
    let mut out_buf = String::with_capacity(128);
    run_abab(
        "acpi_ring0_wgsl_guard_format",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..8_000u64 {
                    let s1 = format!("ACPI RSDP invalid signature @ {:#x}", 0xE0000 + i);
                    let s2 = format!("CPU fault trapped safely: {}", black_box("#UD @ 0x1000"));
                    let s3 = format!("unsupported operation '{}'", black_box("bad.op"));
                    let s4 = format!("{err_obj}");
                    let mut sum = 0u8;
                    for &b in black_box(big_acpi.as_slice()) {
                        sum = sum.wrapping_add(b);
                    }
                    acc = hash_bytes(acc, s1.as_bytes());
                    acc = hash_bytes(acc, s2.as_bytes());
                    acc = hash_bytes(acc, s3.as_bytes());
                    acc = hash_bytes(acc, s4.as_bytes());
                    acc = mix64(acc, u64::from(sum == 0));
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..8_000u64 {
                    write_acpi_invalid_rsdp_into(&mut out_buf, 0xE0000 + i);
                    acc = hash_bytes(acc, out_buf.as_bytes());
                    write_ring0_fault_err_into(&mut out_buf, black_box("#UD @ 0x1000"));
                    acc = hash_bytes(acc, out_buf.as_bytes());
                    write_unsupported_operation_err_into(&mut out_buf, black_box("bad.op"));
                    acc = hash_bytes(acc, out_buf.as_bytes());
                    write_display_into(&mut out_buf, &err_obj);
                    acc = hash_bytes(acc, out_buf.as_bytes());
                    let ok = acpi_table_checksum_valid(black_box(big_acpi.as_slice()));
                    acc = mix64(acc, u64::from(ok));
                }
                black_box(acc)
            })
        },
    );
}
