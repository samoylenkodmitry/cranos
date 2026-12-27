use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, ContainerIsolationSpec, ContainerMountBroker,
    MountAccess, MountPolicyError, PortalGrantId, PortalGrantRequest, PortalLifetime, PortalScope,
    VolumeId,
};
use cranos_runtime::fs_hotpath::decode_utf16_units_fast;
use cranos_runtime::intent::{IntentTarget, IntentVerb, MediaType};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    CowBenchCloneView, CowBenchParallelView, CowBenchSummaryView, ExfatDirListScanner,
    IntentDefaultReq, IntentDefaultTarget, MountGrantReq, MountRevokeReq,
    collect_unique_zone_regions, decode_iso9660_ascii_id, decode_rr_name_bytes,
    ends_with_ascii_case, format_bullets, format_paren_count, format_pct_space_stack,
    format_vol_prefixed, is_cranos_iso_filename, join_u64, join2, join3, parse_intent_default_json,
    parse_intent_dispatch_json, parse_mount_check_json, parse_mount_grant_json,
    parse_mount_revoke_json, write_cow_snapshot_bench_json_into, write_elf_store_install_ok_json,
    write_elf_store_remove_ok_json, write_elf_store_run_ok_json, write_mount_policy_error_json,
    write_mount_revoke_grant_ok_json, write_numbered_line_into,
};
use cranos_runtime::time_zone::Zone;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.try_with(Cell::get).unwrap_or(false) {
            let _ = REALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> ((usize, usize, usize), R) {
    // Touch every TLS cell before enabling counting so lazy TLS init never skews measurements.
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|c| c.set(true));
    let out = f();
    COUNTING.with(|c| c.set(false));
    (
        (
            ALLOC_COUNT.with(Cell::get),
            REALLOC_COUNT.with(Cell::get),
            ALLOC_BYTES.with(Cell::get),
        ),
        out,
    )
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

// ============================================================================
// Independent Reference JSON DOM Parser Baseline (simulating serde_json::Value)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum RefJson {
    Null,
    Bool(bool),
    NumU64(Option<u64>),
    Str(String),
    Arr(Vec<RefJson>),
    Obj(BTreeMap<String, RefJson>),
}

impl RefJson {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::NumU64(v) => *v,
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_obj(&self) -> Option<&BTreeMap<String, RefJson>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }

    fn get(&self, k: &str) -> Option<&RefJson> {
        self.as_obj()?.get(k)
    }
}

struct RefParser<'a> {
    raw: &'a [u8],
    pos: usize,
}

impl<'a> RefParser<'a> {
    fn skip_ws(&mut self) {
        while matches!(self.raw.get(self.pos), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn next(&mut self) -> Option<u8> {
        let b = *self.raw.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        let mut v = 0u16;
        for _ in 0..4 {
            let b = self.next().ok_or(())?;
            let nib = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(()),
            };
            v = (v << 4) | u16::from(nib);
        }
        Ok(v)
    }

    fn parse_str(&mut self) -> Result<String, ()> {
        if self.next() != Some(b'"') {
            return Err(());
        }
        let mut out = String::new();
        loop {
            match self.next() {
                Some(b'"') => return Ok(out),
                Some(b'\\') => match self.next() {
                    Some(b'"') => out.push('"'),
                    Some(b'\\') => out.push('\\'),
                    Some(b'/') => out.push('/'),
                    Some(b'b') => out.push('\x08'),
                    Some(b'f') => out.push('\x0c'),
                    Some(b'n') => out.push('\n'),
                    Some(b'r') => out.push('\r'),
                    Some(b't') => out.push('\t'),
                    Some(b'u') => {
                        let c = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&c) {
                            if self.next() != Some(b'\\') || self.next() != Some(b'u') {
                                return Err(());
                            }
                            let lo = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(());
                            }
                            let cp = 0x1_0000
                                + (((u32::from(c) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
                            char::from_u32(cp).ok_or(())?
                        } else if (0xDC00..=0xDFFF).contains(&c) {
                            return Err(());
                        } else {
                            char::from_u32(u32::from(c)).ok_or(())?
                        };
                        out.push(ch);
                    }
                    _ => return Err(()),
                },
                Some(b) if b < 0x20 => return Err(()),
                Some(_b) => {
                    let start = self.pos - 1;
                    while let Some(&nb) = self.raw.get(self.pos) {
                        if nb >= 0x20 && nb != b'"' && nb != b'\\' {
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    let slice = core::str::from_utf8(&self.raw[start..self.pos]).map_err(|_| ())?;
                    out.push_str(slice);
                }
                None => return Err(()),
            }
        }
    }

    fn parse_val(&mut self, depth: usize) -> Result<RefJson, ()> {
        if depth > 32 {
            return Err(());
        }
        self.skip_ws();
        match self.raw.get(self.pos).copied() {
            Some(b'"') => Ok(RefJson::Str(self.parse_str()?)),
            Some(b't') if self.raw[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(RefJson::Bool(true))
            }
            Some(b'f') if self.raw[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(RefJson::Bool(false))
            }
            Some(b'n') if self.raw[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(RefJson::Null)
            }
            Some(b'-' | b'0'..=b'9') => {
                let start = self.pos;
                let mut neg = false;
                if self.raw[self.pos] == b'-' {
                    neg = true;
                    self.pos += 1;
                }
                let dstart = self.pos;
                match self.next() {
                    Some(b'0') => {}
                    Some(b'1'..=b'9') => {
                        while self.raw.get(self.pos).is_some_and(u8::is_ascii_digit) {
                            self.pos += 1;
                        }
                    }
                    _ => return Err(()),
                }
                let dend = self.pos;
                let mut frac_or_exp = false;
                if self.raw.get(self.pos) == Some(&b'.') {
                    frac_or_exp = true;
                    self.pos += 1;
                    if !self.raw.get(self.pos).is_some_and(u8::is_ascii_digit) {
                        return Err(());
                    }
                    while self.raw.get(self.pos).is_some_and(u8::is_ascii_digit) {
                        self.pos += 1;
                    }
                }
                if matches!(self.raw.get(self.pos), Some(b'e' | b'E')) {
                    frac_or_exp = true;
                    self.pos += 1;
                    if matches!(self.raw.get(self.pos), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    if !self.raw.get(self.pos).is_some_and(u8::is_ascii_digit) {
                        return Err(());
                    }
                    while self.raw.get(self.pos).is_some_and(u8::is_ascii_digit) {
                        self.pos += 1;
                    }
                }
                let num = if !neg && !frac_or_exp {
                    core::str::from_utf8(&self.raw[dstart..dend])
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok())
                } else {
                    let _ = start;
                    None
                };
                Ok(RefJson::NumU64(num))
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                let mut v = Vec::new();
                if self.raw.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(RefJson::Arr(v));
                }
                loop {
                    v.push(self.parse_val(depth + 1)?);
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b']') => return Ok(RefJson::Arr(v)),
                        _ => return Err(()),
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                let mut m = BTreeMap::new();
                if self.raw.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(RefJson::Obj(m));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_str()?;
                    self.skip_ws();
                    if self.next() != Some(b':') {
                        return Err(());
                    }
                    let v = self.parse_val(depth + 1)?;
                    m.insert(k, v);
                    self.skip_ws();
                    match self.next() {
                        Some(b',') => continue,
                        Some(b'}') => return Ok(RefJson::Obj(m)),
                        _ => return Err(()),
                    }
                }
            }
            _ => Err(()),
        }
    }
}

fn ref_parse_json(s: &str) -> Result<RefJson, ()> {
    let mut p = RefParser {
        raw: s.as_bytes(),
        pos: 0,
    };
    let v = p.parse_val(0)?;
    p.skip_ws();
    if p.pos != p.raw.len() {
        return Err(());
    }
    Ok(v)
}

fn ref_parse_intent_default(body: &str) -> Result<IntentDefaultReq, String> {
    let val = ref_parse_json(body).map_err(|()| String::from("invalid JSON payload"))?;
    let obj = val
        .as_obj()
        .ok_or_else(|| String::from("expected JSON object"))?;
    let media_str = obj
        .get("media")
        .and_then(RefJson::as_str)
        .ok_or_else(|| String::from("missing 'media' MIME type"))?;
    let media = MediaType::parse_mime(media_str)
        .ok_or_else(|| format!("unknown MIME type: {media_str}"))?;
    let verb = match obj.get("verb").and_then(RefJson::as_str) {
        Some(v) => IntentVerb::parse(v).ok_or_else(|| format!("unknown verb: {v}"))?,
        None => IntentVerb::default_for(media),
    };
    let target_val = obj
        .get("target")
        .ok_or_else(|| String::from("missing 'target' field"))?;
    let target = if matches!(target_val, RefJson::Null)
        || matches!(target_val.as_str(), Some("default" | "clear" | ""))
    {
        IntentDefaultTarget::Clear
    } else {
        let ts = target_val
            .as_str()
            .ok_or_else(|| String::from("invalid 'target' string"))?;
        IntentDefaultTarget::Set(IntentTarget::parse(ts).map_err(String::from)?)
    };
    Ok(IntentDefaultReq {
        media,
        verb,
        target,
    })
}

fn ref_parse_intent_dispatch(
    body: &str,
) -> Result<(String, Option<IntentVerb>, Option<IntentTarget>), String> {
    let val = ref_parse_json(body).map_err(|()| String::from("invalid JSON payload"))?;
    let obj = val
        .as_obj()
        .ok_or_else(|| String::from("expected JSON object"))?;
    let path = obj
        .get("path")
        .and_then(RefJson::as_str)
        .ok_or_else(|| String::from("missing 'path' field"))?;
    let verb = match obj.get("verb").and_then(RefJson::as_str) {
        Some(v) => Some(IntentVerb::parse(v).ok_or_else(|| format!("unknown verb: {v}"))?),
        None => None,
    };
    let target = match obj.get("target").and_then(RefJson::as_str) {
        Some(t) => Some(IntentTarget::parse(t).map_err(String::from)?),
        None => None,
    };
    Ok((String::from(path), verb, target))
}

fn ref_mount_str<'a>(val: &'a RefJson, key: &str) -> Result<&'a str, String> {
    val.get(key)
        .and_then(RefJson::as_str)
        .ok_or_else(|| format!("missing or non-string field '{key}'"))
}

fn ref_mount_bool(val: &RefJson, key: &str) -> Result<Option<bool>, String> {
    match val.get(key) {
        None | Some(RefJson::Null) => Ok(None),
        Some(RefJson::Bool(b)) => Ok(Some(*b)),
        _ => Err(format!("field '{key}' must be boolean")),
    }
}

fn ref_mount_now_ms(val: &RefJson, default_now_ms: u64) -> Result<u64, String> {
    match val.get("now_ms") {
        None => Ok(default_now_ms),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| String::from("now_ms must be unsigned integer")),
    }
}

fn ref_parse_mount_check(
    body: &str,
    default_now_ms: u64,
) -> Result<(ContainerId, String, AccessOp, u64, Option<String>), String> {
    let val = ref_parse_json(body).map_err(|()| String::from("invalid JSON"))?;
    let cid = ContainerId::new(ref_mount_str(&val, "container")?).map_err(|e| format!("{e}"))?;
    let guest_path = String::from(ref_mount_str(&val, "guest_path")?);
    let op = match val.get("op").and_then(RefJson::as_str) {
        None => AccessOp::Read,
        Some(raw) => AccessOp::parse(raw).map_err(|e| format!("{e}"))?,
    };
    let ts = ref_mount_now_ms(&val, default_now_ms)?;
    let sym = match val.get("symlink_target") {
        None | Some(RefJson::Null) => None,
        Some(RefJson::Str(s)) => Some(s.clone()),
        _ => return Err(String::from("symlink_target must be string or null")),
    };
    Ok((cid, guest_path, op, ts, sym))
}

fn ref_parse_mount_revoke(body: &str) -> Result<MountRevokeReq<'static>, String> {
    let val = ref_parse_json(body).map_err(|()| String::from("invalid JSON"))?;
    if let Some(raw_id) = val.get("grant_id").and_then(RefJson::as_u64) {
        let gid = PortalGrantId::new(raw_id).map_err(|e| format!("{e}"))?;
        return Ok(MountRevokeReq::GrantId(gid));
    }
    if val.get("exit").and_then(RefJson::as_bool) == Some(true)
        && let Some(raw_c) = val.get("container").and_then(RefJson::as_str)
    {
        let cid = ContainerId::new(raw_c).map_err(|e| format!("{e}"))?;
        return Ok(MountRevokeReq::ContainerExit(
            cranos_runtime::kernel_sysui_fs_intents_hotpath::JsonText::Heap(String::from(
                cid.as_str(),
            )),
        ));
    }
    Err(String::from(
        "expected grant_id or container with exit=true",
    ))
}

fn ref_parse_mount_grant(body: &str, default_now_ms: u64) -> Result<MountGrantReq, String> {
    let val = ref_parse_json(body).map_err(|()| String::from("invalid JSON"))?;
    let cid = ContainerId::new(ref_mount_str(&val, "container")?).map_err(|e| format!("{e}"))?;
    let has_spec_fields = val.get("mounts").is_some()
        || val.get("shared_group").is_some()
        || val.get("allow_network").is_some()
        || val.get("allow_gpu").is_some()
        || val.get("allow_audio").is_some()
        || val.get("allow_usb").is_some()
        || val.get("persist_home").is_some()
        || val.get("register").and_then(RefJson::as_bool) == Some(true);
    let has_portal_fields = val.get("host_path").is_some() || val.get("volume").is_some();
    if !has_spec_fields && !has_portal_fields {
        return Err(String::from(
            "expected container mount specification or portal grant fields",
        ));
    }
    let ts = ref_mount_now_ms(&val, default_now_ms)?;
    let spec = if has_spec_fields {
        let mut s = ContainerIsolationSpec::minimal(cid.clone());
        if let Some(gv) = val.get("shared_group")
            && !matches!(gv, RefJson::Null)
        {
            match gv.as_str() {
                Some(st) => s.shared_group = Some(String::from(st)),
                None => return Err(String::from("shared_group must be string or null")),
            }
        }
        for (k, dst) in [
            ("allow_network", &mut s.allow_network),
            ("allow_gpu", &mut s.allow_gpu),
            ("allow_audio", &mut s.allow_audio),
            ("allow_usb", &mut s.allow_usb),
            ("persist_home", &mut s.persist_home),
        ] {
            if let Some(flag) = ref_mount_bool(&val, k)? {
                *dst = flag;
            }
        }
        if let Some(mv) = val.get("mounts") {
            let RefJson::Arr(arr) = mv else {
                return Err(String::from("mounts must be a JSON array"));
            };
            for item in arr {
                let volume =
                    VolumeId::new(ref_mount_str(item, "volume")?).map_err(|e| format!("{e}"))?;
                let host_subpath = String::from(ref_mount_str(item, "host_subpath")?);
                let guest_mount_path = String::from(ref_mount_str(item, "guest_mount_path")?);
                let access = MountAccess::parse(ref_mount_str(item, "access")?)
                    .map_err(|e| format!("{e}"))?;
                let follow_symlinks_within_root =
                    ref_mount_bool(item, "follow_symlinks")?.unwrap_or(false);
                s.mounts.push(BindMountRule {
                    volume,
                    host_subpath,
                    guest_mount_path,
                    access,
                    follow_symlinks_within_root,
                });
            }
        }
        Some(s)
    } else {
        None
    };

    let portal = if has_portal_fields {
        let volume = VolumeId::new(ref_mount_str(&val, "volume")?).map_err(|e| format!("{e}"))?;
        let host_path = String::from(ref_mount_str(&val, "host_path")?);
        let scope =
            PortalScope::parse(ref_mount_str(&val, "scope")?).map_err(|e| format!("{e}"))?;
        let access =
            MountAccess::parse(ref_mount_str(&val, "access")?).map_err(|e| format!("{e}"))?;
        let lifetime = if let Some(ttl_v) = val.get("ttl_ms") {
            let ttl = ttl_v
                .as_u64()
                .ok_or_else(|| String::from("ttl_ms must be unsigned integer"))?;
            PortalLifetime::TtlMs(ttl)
        } else {
            match val.get("lifetime").and_then(RefJson::as_str) {
                None | Some("until_exit") => PortalLifetime::UntilContainerExit,
                Some("persistent") => PortalLifetime::Persistent,
                Some(_) => {
                    return Err(String::from(
                        "expected lifetime 'until_exit' or 'persistent'",
                    ));
                }
            }
        };
        Some(PortalGrantRequest {
            container_id: cid.clone(),
            volume,
            host_path,
            scope,
            access,
            lifetime,
            now_ms: ts,
        })
    } else {
        None
    };
    Ok(MountGrantReq {
        container: cid,
        now_ms: ts,
        spec,
        auto_register_if_missing: val.get("register").and_then(RefJson::as_bool) != Some(false),
        portal,
    })
}

// ============================================================================
// Independent Reference Helpers for exFAT, ISO-9660 & System UI
// ============================================================================

fn encode_exfat_slot_label(label: &str) -> [u8; 32] {
    let mut slot = [0u8; 32];
    let units: Vec<u16> = label.encode_utf16().take(11).collect();
    slot[0] = 0x83;
    slot[1] = units.len() as u8;
    for (k, u) in units.iter().enumerate() {
        slot[2 + k * 2..4 + k * 2].copy_from_slice(&u.to_le_bytes());
    }
    slot
}

fn encode_exfat_file_set(name: &str, is_dir: bool, first_cluster: u32, size: u64) -> Vec<u8> {
    let units: Vec<u16> = name.encode_utf16().take(255).collect();
    let name_slots = units.len().div_ceil(15).max(1);
    let sec_count = 1 + name_slots;
    let mut out = vec![0u8; (1 + sec_count) * 32];
    out[0] = 0x85;
    out[1] = sec_count as u8;
    let attrs: u16 = if is_dir { 0x10 } else { 0x20 };
    out[4..6].copy_from_slice(&attrs.to_le_bytes());

    let c0 = &mut out[32..64];
    c0[0] = 0xC0;
    c0[3] = units.len() as u8;
    c0[20..24].copy_from_slice(&first_cluster.to_le_bytes());
    c0[24..32].copy_from_slice(&size.to_le_bytes());

    for (sidx, chunk) in units.chunks(15).enumerate() {
        let base = (2 + sidx) * 32;
        out[base] = 0xC1;
        for (k, &u) in chunk.iter().enumerate() {
            out[base + 2 + k * 2..base + 4 + k * 2].copy_from_slice(&u.to_le_bytes());
        }
    }
    out
}

fn ref_read_exfat_dir_raw(raw: &[u8]) -> (Vec<(String, bool, u64, u32)>, String) {
    let mut entries = Vec::new();
    let mut label = String::new();
    let mut units = [0u16; 255];
    let slots = raw.len() / 32;
    let mut i = 0usize;
    while i < slots {
        let e = &raw[i * 32..(i + 1) * 32];
        let etype = e[0];
        if etype == 0x00 {
            break;
        }
        if etype == 0x83 {
            let n = (e[1] as usize).min(11);
            for (k, u) in units.iter_mut().take(n).enumerate() {
                *u = u16::from_le_bytes([e[2 + k * 2], e[3 + k * 2]]);
            }
            label = decode_utf16_units_fast(&units[..n]);
            i += 1;
            continue;
        }
        if etype == 0x85 {
            let sec = e[1] as usize;
            if sec >= 2 && i + sec < slots {
                let attrs = u16::from_le_bytes([e[4], e[5]]);
                let st = &raw[(i + 1) * 32..(i + 2) * 32];
                if st[0] == 0xC0 {
                    let name_len = (st[3] as usize).min(255);
                    let first_cl = u32::from_le_bytes([st[20], st[21], st[22], st[23]]);
                    let size = u64::from_le_bytes([
                        st[24], st[25], st[26], st[27], st[28], st[29], st[30], st[31],
                    ]);
                    let mut ulen = 0usize;
                    for s_idx in 2..=sec {
                        let nm = &raw[(i + s_idx) * 32..(i + s_idx + 1) * 32];
                        if nm[0] != 0xC1 {
                            break;
                        }
                        for k in 0..15 {
                            if ulen >= name_len {
                                break;
                            }
                            units[ulen] = u16::from_le_bytes([nm[2 + k * 2], nm[3 + k * 2]]);
                            ulen += 1;
                        }
                    }
                    if ulen > 0 {
                        entries.push((
                            decode_utf16_units_fast(&units[..ulen]),
                            (attrs & 0x10) != 0,
                            size,
                            first_cl,
                        ));
                    }
                }
                i += sec + 1;
                continue;
            }
        }
        i += 1;
    }
    (entries, label)
}

fn ref_cow_bench_json(v: &CowBenchSummaryView<'_>) -> String {
    let fmt_opt = |opt: Option<u32>| match opt {
        Some(ch) => format!("{ch}"),
        None => String::from("null"),
    };
    let (c1, c2, c3) = (&v.clones[0], &v.clones[1], &v.clones[2]);
    format!(
        "{{\"ok\":{},\"snapshot\":\"bench-cow-32m\",\"ram_mib\":64,\"active_mib\":32,\"chunks\":{},\"manifest_bytes\":{},\"capture_us\":{},\"flush_by_asid\":{},\"sparse_before_bytes\":{},\"sparse_with_snap_bytes\":{},\"sparse_after_bytes\":{},\"snap_frames_exact\":{},\"cleanup_exact\":{},\"parallel_cow\":{{\"workers\":{},\"barrier_timeouts\":{},\"diff_ok\":{},\"same_cow_wins\":{},\"same_cow_losses\":{},\"same_cow_exact_frame\":{},\"span_detected\":{},\"span_cleared\":{},\"span_private_kept\":{},\"same_demand_wins\":{},\"same_demand_losses\":{},\"same_demand_exact_frame\":{},\"cleanup_exact\":{},\"ok\":{}}},\"clones\":[{{\"id\":{},\"write_chunk\":{},\"fork_us\":{},\"run_us\":{},\"exit_code\":\"{:#x}\",\"guest_eax\":\"{:#010x}\",\"expected_eax\":\"{:#010x}\",\"cow_faults\":{},\"demand_faults\":{},\"mutated_word\":\"{:#010x}\",\"snapshot_intact\":{},\"ok\":{}}},{{\"id\":{},\"write_chunk\":{},\"fork_us\":{},\"run_us\":{},\"exit_code\":\"{:#x}\",\"guest_eax\":\"{:#010x}\",\"expected_eax\":\"{:#010x}\",\"cow_faults\":{},\"demand_faults\":{},\"mutated_word\":\"{:#010x}\",\"snapshot_intact\":{},\"ok\":{}}},{{\"id\":{},\"write_chunk\":{},\"fork_us\":{},\"run_us\":{},\"exit_code\":\"{:#x}\",\"guest_eax\":\"{:#010x}\",\"expected_eax\":\"{:#010x}\",\"cow_faults\":{},\"demand_faults\":{},\"mutated_word\":\"{:#010x}\",\"snapshot_intact\":{},\"ok\":{}}}]}}\n",
        v.ok,
        v.chunks,
        v.manifest_bytes,
        v.capture_us,
        v.flush_by_asid,
        v.sparse_before_bytes,
        v.sparse_with_snap_bytes,
        v.sparse_after_bytes,
        v.snap_frames_exact,
        v.cleanup_exact,
        v.parallel.workers,
        v.parallel.barrier_timeouts,
        v.parallel.diff_ok,
        v.parallel.same_cow_wins,
        v.parallel.same_cow_losses,
        v.parallel.same_cow_exact_frame,
        v.parallel.span_detected,
        v.parallel.span_cleared,
        v.parallel.span_private_kept,
        v.parallel.same_demand_wins,
        v.parallel.same_demand_losses,
        v.parallel.same_demand_exact_frame,
        v.parallel.cleanup_exact,
        v.parallel.ok,
        c1.id,
        fmt_opt(c1.write_chunk),
        c1.fork_us,
        c1.run_us,
        c1.exit_code,
        c1.guest_eax,
        c1.expected_eax,
        c1.cow_faults,
        c1.demand_faults,
        c1.mutated_word,
        c1.snapshot_intact,
        c1.ok,
        c2.id,
        fmt_opt(c2.write_chunk),
        c2.fork_us,
        c2.run_us,
        c2.exit_code,
        c2.guest_eax,
        c2.expected_eax,
        c2.cow_faults,
        c2.demand_faults,
        c2.mutated_word,
        c2.snapshot_intact,
        c2.ok,
        c3.id,
        fmt_opt(c3.write_chunk),
        c3.fork_us,
        c3.run_us,
        c3.exit_code,
        c3.guest_eax,
        c3.expected_eax,
        c3.cow_faults,
        c3.demand_faults,
        c3.mutated_word,
        c3.snapshot_intact,
        c3.ok,
    )
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn alloc_counter_canary() {
    let ((mut a, r, mut b), _) = measure_allocs(|| {
        let mut v = Vec::with_capacity(16);
        v.push(1u64);
        v.push(2u64);
        black_box(v.len())
    });
    assert!(
        a >= 1 && b >= 128,
        "expected alloc counter active: a={a}, r={r}, b={b}"
    );

    let ((a2, r2, b2), sum) = measure_allocs(|| {
        let mut buf = [0u8; 8];
        let s = format_pct_space_stack(75, &mut buf);
        s.len()
    });
    assert_eq!(sum, 4);
    assert_eq!((a2, r2, b2), (0, 0, 0));
    a += a2;
    b += b2;
    assert!(a >= 1 && b >= 128);
}

#[test]
fn intent_json_parsers_match_reference_and_zero_dom_allocs() {
    let default_cases = [
        r#"{"media":"image/png","verb":"view","target":"native:files"}"#,
        r#"{"media":"application/pdf","target":"container:venus/chrome+venus"}"#,
        r#"{"media":"text/plain","verb":123,"target":null}"#,
        r#"{"media":"text/markdown","target":"clear"}"#,
        r#"{"media":"text/html","target":"default"}"#,
        r#"{"media":"text/x-source","target":""}"#,
        r#"{"media":"application\/x-zim","verb":"view","target":"native:kiwix"}"#,
        r#"{"media":"application/x-gguf","verb":"load_model","target":"native:models"}"#,
        r#"{"media":"audio/flac","extra":{"nested":[1,true,null,"x"]},"target":"container:music/audacious","target":"native:chat"}"#,
        r#"{"media":"image/png","verb":"unknown","target":"native:files"}"#,
        r#"{"media":"unknown/type","target":"native:files"}"#,
        r#"{"verb":"view","target":"native:files"}"#,
        r#"{"media":"image/png"}"#,
        r#"{"media":"image/png","target":42}"#,
        r#"{"media":"image/png","target":"native:bogus"}"#,
        r#"[]"#,
        r#"not json"#,
    ];
    for raw in default_cases {
        let expected = ref_parse_intent_default(raw);
        let actual = parse_intent_default_json(raw);
        assert_eq!(actual, expected, "intent default mismatch for {raw:?}");
    }

    let dispatch_cases = [
        r#"{"path":"/data0/notes/readme.md"}"#,
        r#"{"path":"/data0/notes\/escaped.md","verb":"edit","target":"native:editor"}"#,
        r#"{"path":"/exfat0/very_long_folder_name/with/more/segments/so_it_exceeds_64_bytes/doc\u00201\uD83D\uDE00.txt","verb":null,"target":"container:docs/libreoffice"}"#,
        r#"{"path":"/ram/test.png","verb":"bad","target":"native:files"}"#,
        r#"{"path":"/ram/test.png","target":"bad_target"}"#,
        r#"{"verb":"view"}"#,
        r#"42"#,
        r#"{"path":"/ram/unterminated"#,
    ];
    for raw in dispatch_cases {
        let expected = ref_parse_intent_dispatch(raw);
        let actual = parse_intent_dispatch_json(raw);
        match (actual, expected) {
            (Ok(a), Ok((ep, ev, et))) => {
                assert_eq!(a.path.as_str(), ep, "path mismatch on {raw:?}");
                assert_eq!(a.verb, ev, "verb mismatch on {raw:?}");
                assert_eq!(a.target, et, "target mismatch on {raw:?}");
            }
            (Err(ae), Err(ee)) => assert_eq!(ae, ee, "err mismatch on {raw:?}"),
            (a, e) => panic!("result kind mismatch on {raw:?}: actual={a:?}, expected={e:?}"),
        }
    }

    // Zero heap allocations over 10,000 borrowed + inline-escaped dispatch & default JSON parses.
    let mut chk = 0usize;
    let ((a, r, b), _) = measure_allocs(|| {
        for _ in 0..10_000 {
            let d = parse_intent_default_json(
                r#"{"media":"image/png","verb":"view","target":"native:files"}"#,
            )
            .unwrap();
            let p = parse_intent_dispatch_json(
                r#"{"path":"/data0/shot\/a\u0020b.png","verb":"view","target":"native:editor"}"#,
            )
            .unwrap();
            chk = chk.wrapping_add(p.path.as_str().len() + (d.verb as usize));
        }
    });
    assert!(chk > 0);
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "steady-state intent JSON parsers allocated: a={a}, r={r}, b={b}"
    );

    // Container target incurs only 1 allocation (the output String for `IntentTarget::Container`)
    // and zero DOM/key allocations vs the DOM baseline.
    let ((ac, rc, bc), parsed_c) = measure_allocs(|| {
        parse_intent_default_json(
            r#"{"media":"image/png","verb":"view","target":"container:venus/chrome+venus"}"#,
        )
        .unwrap()
    });
    assert_eq!((ac, rc, bc), (1, 0, "venus/chrome+venus".len()));
    assert_eq!(
        parsed_c.target,
        IntentDefaultTarget::Set(IntentTarget::Container {
            key: String::from("venus/chrome+venus"),
        })
    );
}

#[test]
fn mount_policy_json_parsers_and_formatters_match_reference_and_zero_alloc() {
    let check_cases = [
        r#"{"container":"box-a","guest_path":"/mnt/work/file.txt"}"#,
        r#"{"container":"box-a","guest_path":"/mnt/work/dir\/sub","op":"write","now_ms":42000,"symlink_target":"/mnt/work/real"}"#,
        r#"{"container":"box-a","guest_path":"/mnt/work/a","op":999,"symlink_target":null}"#,
        r#"{"container":"box-a","guest_path":"/mnt/work/a","now_ms":-1}"#,
        r#"{"container":"box-a","guest_path":"/mnt/work/a","symlink_target":123}"#,
        r#"{"container":"../bad","guest_path":"/a"}"#,
        r#"{"container":"box-a"}"#,
        r#""not object""#,
    ];
    for raw in check_cases {
        let expected = ref_parse_mount_check(raw, 77_777);
        let actual = parse_mount_check_json(raw, || 77_777);
        match (actual, expected) {
            (Ok(a), Ok((ec, eg, eo, en, es))) => {
                assert_eq!(a.container.as_str(), ec.as_str());
                assert_eq!(a.guest_path.as_str(), eg);
                assert_eq!(a.op, eo);
                assert_eq!(a.now_ms, en);
                assert_eq!(a.symlink_target.as_ref().map(|s| s.as_str()), es.as_deref());
            }
            (Err(ae), Err(ee)) => assert_eq!(ae, ee, "check error mismatch on {raw:?}"),
            (a, e) => panic!("check mismatch on {raw:?}: actual={a:?}, expected={e:?}"),
        }
    }

    let revoke_cases = [
        r#"{"grant_id":42}"#,
        r#"{"grant_id":0}"#,
        r#"{"grant_id":null,"exit":true,"container":"box-a"}"#,
        r#"{"grant_id":-5,"exit":true,"container":"box-a"}"#,
        r#"{"grant_id":99,"exit":true,"container":"box-a"}"#,
        r#"{"exit":true,"container":"../evil"}"#,
        r#"{"exit":false,"container":"box-a"}"#,
        r#"{"bogus":1"#,
    ];
    for raw in revoke_cases {
        assert_eq!(
            parse_mount_revoke_json(raw),
            ref_parse_mount_revoke(raw),
            "revoke mismatch on {raw:?}"
        );
    }

    let grant_cases = [
        r#"{"container":"box-a","mounts":[{"volume":"proj0","host_subpath":"/src","guest_mount_path":"/mnt/src","access":"ro","follow_symlinks":true}],"shared_group":"g1","allow_network":true,"allow_gpu":null,"persist_home":false,"now_ms":1000}"#,
        r#"{"container":"box-b","volume":"media0","host_path":"/clips/a.mp4","scope":"single_file","access":"rw","ttl_ms":60000,"register":false}"#,
        r#"{"container":"box-c","volume":"media0","host_path":"/clips","scope":"dir","access":"ro","lifetime":"persistent","now_ms":500}"#,
        r#"{"container":"box-c","volume":"media0","host_path":"/clips","scope":"dir","access":"ro","lifetime":"forever"}"#,
        r#"{"container":"box-c","mounts":null}"#,
        r#"{"container":"box-c","allow_usb":"yes"}"#,
        r#"{"container":"box-c","shared_group":123}"#,
        r#"{"container":"box-c","register":123}"#,
        r#"{"container":"box-c","ttl_ms":null,"volume":"v","host_path":"/a","scope":"file","access":"ro"}"#,
    ];
    for raw in grant_cases {
        assert_eq!(
            parse_mount_grant_json(raw, || 999),
            ref_parse_mount_grant(raw, 999),
            "grant mismatch on {raw:?}"
        );
    }

    // End-to-end integration through ContainerMountBroker using the parsed requests.
    let mut broker = ContainerMountBroker::new();
    let g_spec = parse_mount_grant_json(grant_cases[0], || 1000).unwrap();
    broker.register_container(g_spec.spec.unwrap()).unwrap();
    let g_portal = parse_mount_grant_json(grant_cases[1], || 2000).unwrap();
    broker
        .register_container(ContainerIsolationSpec::minimal(g_portal.container.clone()))
        .unwrap();
    let issued = broker.grant_portal(g_portal.portal.unwrap()).unwrap();
    let check_body = format!(
        "{{\"container\":\"box-b\",\"guest_path\":\"{}\",\"op\":\"write\",\"now_ms\":3000}}",
        issued.guest_portal_path
    );
    let check_req = parse_mount_check_json(&check_body, || 3000).unwrap();
    let auth = broker
        .authorize_guest_path(
            &ContainerId::new(check_req.container.as_str()).unwrap(),
            check_req.guest_path.as_str(),
            check_req.op,
            check_req.now_ms,
            None,
        )
        .unwrap();
    assert_eq!(auth.via_portal_id, Some(issued.grant_id));

    let mut out = String::with_capacity(256);
    write_mount_revoke_grant_ok_json(issued.grant_id.as_u64(), &mut out);
    assert_eq!(
        out,
        format!(
            "{{\"ok\":true,\"revoked_grant_id\":{}}}\n",
            issued.grant_id.as_u64()
        )
    );

    let errs = [
        MountPolicyError::InvalidContainerId,
        MountPolicyError::AccessDenied {
            required: AccessOp::Write,
            actual: MountAccess::ReadOnly,
        },
        MountPolicyError::MalformedPolicy("quote \"here\" & slash \\"),
    ];
    for e in errs {
        out.clear();
        write_mount_policy_error_json(&e, &mut out);
        assert!(out.starts_with("{\"ok\":false,\"error\":\"") && out.ends_with("\"}\n"));
        if matches!(e, MountPolicyError::AccessDenied { .. }) {
            assert_eq!(out, format!("{{\"ok\":false,\"error\":\"{e}\"}}\n"));
        } else if let MountPolicyError::MalformedPolicy(_) = e {
            assert!(
                out.contains(r#"quote \"here\" & slash \\"#),
                "unencoded error: {out}"
            );
        }
    }

    // Verify 0-allocation steady state over 10,000 check + revoke parses and formatter writes.
    out.clear();
    let mut chk = 0usize;
    let ((a, r, b), _) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let c = parse_mount_check_json(
                r#"{"container":"box-a","guest_path":"/mnt/work/dir\/sub","op":"read","now_ms":42,"symlink_target":"/mnt/work/real"}"#,
                || i,
            )
            .unwrap();
            let rv = parse_mount_revoke_json(r#"{"grant_id":7}"#).unwrap();
            let rv_exit = parse_mount_revoke_json(r#"{"exit":true,"container":"box-a"}"#).unwrap();
            out.clear();
            if let MountRevokeReq::GrantId(gid) = rv {
                write_mount_revoke_grant_ok_json(gid.as_u64(), &mut out);
            }
            out.clear();
            write_mount_policy_error_json(&MountPolicyError::UnknownPortal, &mut out);
            chk = chk.wrapping_add(
                c.container.as_str().len()
                    + c.guest_path.as_str().len()
                    + usize::from(matches!(rv_exit, MountRevokeReq::ContainerExit(_)))
                    + out.len(),
            );
        }
    });
    assert!(chk > 0);
    assert_eq!(
        (a, r, b),
        (0, 0, 0),
        "steady-state mount check/revoke/format allocated: a={a}, r={r}, b={b}"
    );
}

#[test]
fn exfat_dir_list_scanner_and_iso9660_decoders_match_reference() {
    // Build a multi-cluster directory where an entry straddles a 512-byte cluster boundary!
    let mut raw = Vec::new();
    raw.extend_from_slice(&encode_exfat_slot_label("MY_DRIVE"));
    // Pad to slot 14 so the next entry's 0x85 starts at slot 15 (last slot of 512-byte cluster 0!)
    while raw.len() < 15 * 32 {
        raw.push(0);
    }
    // Wait: a zero byte at raw[32] would be 0x00 EOD! Fill unused slots 1..15 with 0xE5 deleted markers.
    for slot_idx in 1..15 {
        raw[slot_idx * 32] = 0xE5;
    }
    raw.extend_from_slice(&encode_exfat_file_set(
        "long_name_straddling_cluster_boundary_0123456789.gguf",
        false,
        17,
        987_654_321,
    ));
    // Interrupted secondary extension entry (0x84 instead of 0xC1 for slot 2)
    let mut interrupted = encode_exfat_file_set("PartialName1234567890", false, 29, 4096);
    interrupted[3 * 32] = 0x84;
    raw.extend_from_slice(&interrupted);
    // Max-length 255-char UTF-16 filename + second 0x83 label override + subdir
    let max_name = "M".repeat(255);
    raw.extend_from_slice(&encode_exfat_file_set(&max_name, true, 42, 0));
    raw.extend_from_slice(&encode_exfat_slot_label("UPDATED_LBL"));
    raw.extend_from_slice(&encode_exfat_file_set(
        "cranos-2026.iso",
        false,
        55,
        1 << 28,
    ));
    // Trailing EOD slot + noise after EOD (must never be read!)
    raw.resize(raw.len() + 64, 0);
    let after_eod = raw.len() - 32;
    raw[after_eod..].copy_from_slice(&encode_exfat_slot_label("SHOULD_NOT_SEE"));
    while !raw.len().is_multiple_of(512) {
        raw.resize(raw.len() + 32, 0);
    }

    let (ref_entries, ref_label) = ref_read_exfat_dir_raw(&raw);
    let mut scanner = ExfatDirListScanner::new();
    let mut actual_entries = Vec::new();
    for cluster in raw.as_chunks::<512>().0 {
        let eod = scanner.scan_cluster(cluster, |name, is_dir, size, fc| {
            actual_entries.push((name, is_dir, size, fc));
        });
        if eod {
            break;
        }
    }
    let actual_label = scanner.take_label();
    assert_eq!(actual_entries, ref_entries);
    assert_eq!(actual_label, ref_label);
    assert_eq!(actual_entries.len(), 4);
    assert_eq!(actual_entries[1].0, "PartialName1234");
    assert_eq!(actual_entries[2].0, max_name);

    assert!(is_cranos_iso_filename("CranOS-v22.ISO"));
    assert!(is_cranos_iso_filename("cranos.iso"));
    assert!(!is_cranos_iso_filename("ubuntu.iso"));
    assert!(!is_cranos_iso_filename("crano.iso"));
    assert!(ends_with_ascii_case("Model.GGUF", b".gguf"));
    assert!(!ends_with_ascii_case(".txt", b".gguf"));
    assert_eq!(format_vol_prefixed("exfat", 12), "exfat12");

    let mut lines = String::with_capacity(64);
    for (idx, line) in [(1usize, "alpha"), (12, "beta"), (10_000, "omega")] {
        let mut ref_line = String::new();
        let _ = writeln!(ref_line, "{idx:>4}: {line}");
        let start = lines.len();
        write_numbered_line_into(&mut lines, idx, line);
        assert_eq!(&lines[start..], ref_line);
    }

    // ISO-9660 ASCII ID & Rock Ridge name decoding parity.
    assert_eq!(decode_iso9660_ascii_id(b"BOOT.;1"), "BOOT");
    assert_eq!(decode_iso9660_ascii_id(b"KERNEL.EFI;32767"), "KERNEL.EFI");
    assert_eq!(decode_iso9660_ascii_id(b".;1"), "");
    assert_eq!(decode_iso9660_ascii_id(b"\xFF.;1"), "\u{FFFD}");
    assert_eq!(
        decode_rr_name_bytes(b"CranOS Image.bin"),
        "CranOS Image.bin"
    );
    assert_eq!(decode_rr_name_bytes(b"bad\xFFseq"), "bad\u{FFFD}seq");

    // 0-allocation scan verification when scanning non-emitting EOD / deleted clusters.
    let mut empty_cluster = [0u8; 4096];
    empty_cluster[0] = 0xE5;
    empty_cluster[32] = 0x00;
    let mut idle_scanner = ExfatDirListScanner::new();
    let mut hits = 0usize;
    let ((a, r, b), _) = measure_allocs(|| {
        for _ in 0..10_000 {
            if idle_scanner.scan_cluster(&empty_cluster, |_, _, _, _| hits += 1) {
                hits += 1;
            }
            if is_cranos_iso_filename("CranOS_live.Iso") && ends_with_ascii_case("a.ZIM", b".zim") {
                hits += 1;
            }
        }
    });
    assert!(hits >= 10_000);
    assert_eq!((a, r, b), (0, 0, 0));
}

#[test]
fn elf_store_and_cow_bench_json_formatters_match_reference_exact() {
    let mut out = String::with_capacity(2048);
    write_elf_store_install_ok_json("demo_mod", 4096, 123_456, 3, 12_888, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"name\":\"demo_mod\",\"bytes\":4096,\"verified_rax\":123456,\"modules\":3,\"store_bytes\":12888}\n"
    );

    write_elf_store_run_ok_json("demo_mod", 42, 1024, 98_765, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"name\":\"demo_mod\",\"rax\":42,\"code_bytes\":1024,\"elapsed_ns\":98765}\n"
    );

    write_elf_store_remove_ok_json("demo_mod", 2, &mut out);
    assert_eq!(
        out,
        "{\"ok\":true,\"removed\":\"demo_mod\",\"modules\":2}\n"
    );

    let clones = [
        CowBenchCloneView {
            id: 1,
            write_chunk: Some(2),
            fork_us: 45,
            run_us: 120,
            exit_code: 0xF4,
            guest_eax: 0xDEAD_BEEF,
            expected_eax: 0xDEAD_BEEF,
            cow_faults: 1,
            demand_faults: 0,
            mutated_word: 0x1122_3344,
            snapshot_intact: true,
            ok: true,
        },
        CowBenchCloneView {
            id: 2,
            write_chunk: Some(3),
            fork_us: 41,
            run_us: 118,
            exit_code: 0xF4,
            guest_eax: 0x0000_0001,
            expected_eax: 0x0000_0001,
            cow_faults: 1,
            demand_faults: 2,
            mutated_word: 0x0000_0000,
            snapshot_intact: true,
            ok: true,
        },
        CowBenchCloneView {
            id: 3,
            write_chunk: None,
            fork_us: 39,
            run_us: 90,
            exit_code: 0x0,
            guest_eax: 0xCAFE_BABE,
            expected_eax: 0xCAFE_BABE,
            cow_faults: 0,
            demand_faults: 1,
            mutated_word: 0xCAFE_BABE,
            snapshot_intact: true,
            ok: true,
        },
    ];
    let summary = CowBenchSummaryView {
        ok: true,
        chunks: 16,
        manifest_bytes: 8192,
        capture_us: 312,
        flush_by_asid: true,
        sparse_before_bytes: 33_554_432,
        sparse_with_snap_bytes: 33_554_432,
        sparse_after_bytes: 0,
        snap_frames_exact: true,
        cleanup_exact: true,
        parallel: CowBenchParallelView {
            workers: 4,
            barrier_timeouts: 0,
            diff_ok: true,
            same_cow_wins: 1,
            same_cow_losses: 3,
            same_cow_exact_frame: true,
            span_detected: true,
            span_cleared: true,
            span_private_kept: true,
            same_demand_wins: 1,
            same_demand_losses: 3,
            same_demand_exact_frame: true,
            cleanup_exact: true,
            ok: true,
        },
        clones: &clones,
    };
    let expected = ref_cow_bench_json(&summary);
    write_cow_snapshot_bench_json_into(&summary, &mut out);
    assert_eq!(out, expected);

    // Zero steady-state allocations over 10,000 reuses of pre-sized `out`.
    let mut bytes = 0usize;
    let ((a, r, b), _) = measure_allocs(|| {
        for _ in 0..10_000 {
            write_elf_store_install_ok_json("demo_mod", 4096, 123_456, 3, 12_888, &mut out);
            bytes = bytes.wrapping_add(out.len());
            write_elf_store_run_ok_json("demo_mod", 42, 1024, 98_765, &mut out);
            bytes = bytes.wrapping_add(out.len());
            write_elf_store_remove_ok_json("demo_mod", 2, &mut out);
            bytes = bytes.wrapping_add(out.len());
            write_cow_snapshot_bench_json_into(&summary, &mut out);
            bytes = bytes.wrapping_add(out.len());
        }
    });
    assert!(bytes > 0);
    assert_eq!((a, r, b), (0, 0, 0));
}

#[test]
fn system_ui_helpers_match_reference_and_zero_alloc_paths() {
    let mut expected_regions: Vec<&str> = Zone::all()
        .filter(|z| *z != Zone::UTC)
        .map(Zone::region)
        .collect();
    expected_regions.sort_unstable();
    expected_regions.dedup();

    let mut stack = [""; 32];
    let mut overflow = Vec::new();
    let count = collect_unique_zone_regions(&mut stack, &mut overflow);
    assert!(overflow.is_empty(), "expected <= 32 unique regions");
    assert_eq!(&stack[..count], expected_regions.as_slice());

    let mut buf = [0u8; 8];
    for pct in 0..=255u8 {
        assert_eq!(format_pct_space_stack(pct, &mut buf), format!("{pct} %"));
    }

    for n in 0..=140 {
        assert_eq!(format_bullets(n), "•".repeat(n));
    }

    assert_eq!(join2("display:mode:", "HDMI-A-1"), "display:mode:HDMI-A-1");
    assert_eq!(join3("Linux ", "apps", " ready"), "Linux apps ready");
    assert_eq!(join_u64("mount:mode:", 42), "mount:mode:42");
    assert_eq!(
        format_paren_count("Folders", 3, " of 16"),
        "Folders (3 of 16)"
    );

    let ((a, r, b), sum) = measure_allocs(|| {
        let mut s = 0usize;
        for i in 0..10_000usize {
            let n = collect_unique_zone_regions(&mut stack, &mut overflow);
            let txt = format_pct_space_stack((i & 0xFF) as u8, &mut buf);
            s = s.wrapping_add(n + txt.len());
        }
        s
    });
    assert!(sum > 0);
    assert_eq!((a, r, b), (0, 0, 0));
}

#[test]
fn adversarial_probes_fail_closed_zero_panics() {
    let mut state = 0x5EED_CAFE_1234_5678u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let json_seeds = [
        r#"{"container":"box-a","guest_path":"/a"}"#,
        r#"{"container":"a","mounts":[{"volume":"v","host_subpath":"/","guest_mount_path":"/g","access":"ro"}]}"#,
        r#"{"media":"image/png","verb":"view","target":"native:files"}"#,
        r#"{"path":"/ram/x","verb":"edit","target":"container:a/b"}"#,
        r#"{"grant_id":1,"exit":true,"container":"box-a"}"#,
    ];

    let mut rejected = 0usize;
    let mut buf = String::with_capacity(256);
    for idx in 0..350 {
        let r = next_u64();
        let src = json_seeds[idx % json_seeds.len()].as_bytes();
        let cut = ((r as usize) % (src.len() + 1)).min(src.len());
        buf.clear();
        for &ch in &src[..cut] {
            buf.push(ch as char);
        }
        if idx % 3 == 0 {
            let inject = match r & 7 {
                0 => r#"\"broken\uZZZZ"#,
                1 => r#"[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[[["#,
                2 => "\x01\x02\x1f",
                3 => r#""target":null,"now_ms":-999}"#,
                4 => r#"null,"mounts":"bad","ttl_ms":null}"#,
                5 => r#"\uD800\u0041"#,
                6 => r#"99999999999999999999999999999"#,
                _ => "}trailing",
            };
            buf.push_str(inject);
        }
        if parse_intent_default_json(&buf).is_err() {
            rejected += 1;
        }
        if parse_intent_dispatch_json(&buf).is_err() {
            rejected += 1;
        }
        if parse_mount_check_json(&buf, || 1).is_err() {
            rejected += 1;
        }
        if parse_mount_revoke_json(&buf).is_err() {
            rejected += 1;
        }
        if parse_mount_grant_json(&buf, || 1).is_err() {
            rejected += 1;
        }
    }
    assert!(rejected > 1_000);

    // 400 corrupt / boundary exFAT clusters & ISO-9660 IDs (0 panics).
    let mut cluster = [0u8; 512];
    let mut scanner = ExfatDirListScanner::new();
    for idx in 0..400 {
        for slot in cluster.as_chunks_mut::<32>().0 {
            let r = next_u64();
            slot.copy_from_slice(&[
                (r & 0xFF) as u8,
                ((r >> 8) & 0xFF) as u8,
                ((r >> 16) & 0xFF) as u8,
                ((r >> 24) & 0xFF) as u8,
                0x10,
                0,
                0,
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                2,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ]);
            if idx % 19 == 0 {
                slot[0] = 0x85;
                slot[1] = if idx % 2 == 0 { 255 } else { 1 };
            }
        }
        let _ = scanner.scan_cluster(&cluster[..512 - (idx % 33)], |_, _, _, _| {});
        let _ = decode_iso9660_ascii_id(&cluster[..idx % 64]);
        let _ = decode_rr_name_bytes(&cluster[..idx % 64]);
    }
}

#[test]
fn bench_abab_kernel_sysui_fs_intents_hotpaths() {
    fn abab<F1, F2>(name: &str, iters: usize, base: F1, opt: F2)
    where
        F1: Fn(usize) -> (f64, usize, u64),
        F2: Fn(usize) -> (f64, usize, u64),
    {
        let iters = if cfg!(debug_assertions) {
            iters.min(32)
        } else {
            iters
        };
        let (a1, alloc_a, hash_a1) = base(iters);
        let (b1, alloc_b, hash_b1) = opt(iters);
        let (a2, _, hash_a2) = base(iters);
        let (b2, _, hash_b2) = opt(iters);
        assert_ne!(hash_a1, 0);
        assert_eq!(hash_a1, hash_b1, "{name} checksum mismatch (1)");
        assert_eq!(hash_a2, hash_b2, "{name} checksum mismatch (2)");
        let a_avg = 0.5 * (a1 + a2);
        let b_avg = 0.5 * (b1 + b2);
        let speedup = a_avg / b_avg.max(1e-9);
        println!(
            "{name}: baseline={a_avg:.3} us ({alloc_a} allocs) [A1={a1:.3}, A2={a2:.3}] -> opt={b_avg:.3} us ({alloc_b} allocs) [B1={b1:.3}, B2={b2:.3}] => {speedup:.2}x (chk={hash_b1:#x})"
        );
        assert_eq!(alloc_b, 0, "{name} opt path must perform 0 allocs");
    }

    let check_payload = r#"{"container":"box-writer","guest_path":"/mnt/work/project/src/main.rs","op":"write","now_ms":1234567,"symlink_target":"/mnt/work/project/src/main.rs"}"#;
    let revoke_payload = r#"{"grant_id":42}"#;
    abab(
        "mount_check_revoke_json",
        10_000,
        |iters| {
            let mut out = String::with_capacity(64);
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let mut run = || {
                    let c = ref_parse_mount_check(check_payload, 1).unwrap();
                    let rv = ref_parse_mount_revoke(revoke_payload).unwrap();
                    out.clear();
                    if let MountRevokeReq::GrantId(gid) = rv {
                        let _ =
                            writeln!(out, "{{\"ok\":true,\"revoked_grant_id\":{}}}", gid.as_u64());
                    }
                    fnv1a_64(c.1.as_bytes()) ^ fnv1a_64(out.as_bytes())
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
        |iters| {
            let mut out = String::with_capacity(64);
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let mut run = || {
                    let c = parse_mount_check_json(check_payload, || 1).unwrap();
                    let rv = parse_mount_revoke_json(revoke_payload).unwrap();
                    out.clear();
                    if let MountRevokeReq::GrantId(gid) = rv {
                        write_mount_revoke_grant_ok_json(gid.as_u64(), &mut out);
                    }
                    fnv1a_64(c.guest_path.as_str().as_bytes()) ^ fnv1a_64(out.as_bytes())
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
    );

    let intent_def = r#"{"media":"image/png","verb":"view","target":"native:files"}"#;
    let intent_disp = r#"{"path":"/data0/Pictures/vacation_photo_01.png","verb":"view","target":"native:editor"}"#;
    abab(
        "intent_default_dispatch_json",
        10_000,
        |iters| {
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let run = || {
                    let d = ref_parse_intent_default(intent_def).unwrap();
                    let p = ref_parse_intent_dispatch(intent_disp).unwrap();
                    (d.verb as u64).wrapping_add(fnv1a_64(p.0.as_bytes()))
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
        |iters| {
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let run = || {
                    let d = parse_intent_default_json(intent_def).unwrap();
                    let p = parse_intent_dispatch_json(intent_disp).unwrap();
                    (d.verb as u64).wrapping_add(fnv1a_64(p.path.as_str().as_bytes()))
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
    );

    // 16 x 4 KiB clusters (64 KiB dir) filled mostly with 0xE5 deleted slots + EOD at end of cluster 15.
    let mut dir_clusters = vec![[0xE5u8; 4096]; 16];
    for c in &mut dir_clusters {
        for slot in c.as_chunks_mut::<32>().0 {
            slot[0] = 0xE5;
        }
    }
    dir_clusters[15][4096 - 32] = 0x00;
    abab(
        "exfat_16cluster_dir_scan",
        4_000,
        |iters| {
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let run = || {
                    let mut raw = Vec::new();
                    for c in &dir_clusters {
                        let old = raw.len();
                        raw.resize(old + 4096, 0);
                        raw[old..old + 4096].copy_from_slice(c);
                        if c.as_chunks::<32>().0.iter().any(|s| s[0] == 0x00) {
                            break;
                        }
                    }
                    let (entries, label) = ref_read_exfat_dir_raw(&raw);
                    (entries.len() as u64).wrapping_add(label.len() as u64) + 1
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
        |iters| {
            let mut cluster_buf = [0u8; 4096];
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let mut run = || {
                    let mut scanner = ExfatDirListScanner::new();
                    let mut n = 0usize;
                    for c in &dir_clusters {
                        cluster_buf.copy_from_slice(c);
                        if scanner.scan_cluster(&cluster_buf, |_, _, _, _| n += 1) {
                            break;
                        }
                    }
                    let label_len = scanner.take_label().len();
                    (n as u64).wrapping_add(label_len as u64) + 1
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
    );

    abab(
        "sysui_zones_and_pct_60hz",
        10_000,
        |iters| {
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let run = || {
                    let mut regions: Vec<&str> = Zone::all()
                        .filter(|z| *z != Zone::UTC)
                        .map(Zone::region)
                        .collect();
                    regions.sort_unstable();
                    regions.dedup();
                    let pct_s = format!("{} %", (i & 127) as u8);
                    (regions.len() as u64)
                        .wrapping_mul(17)
                        .wrapping_add(fnv1a_64(pct_s.as_bytes()))
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
        |iters| {
            let mut stack = [""; 32];
            let mut overflow = Vec::new();
            let mut pbuf = [0u8; 8];
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let mut run = || {
                    let n = collect_unique_zone_regions(&mut stack, &mut overflow);
                    let pct_s = format_pct_space_stack((i & 127) as u8, &mut pbuf);
                    (n as u64)
                        .wrapping_mul(17)
                        .wrapping_add(fnv1a_64(pct_s.as_bytes()))
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
    );

    let clones = [
        CowBenchCloneView {
            id: 1,
            write_chunk: Some(2),
            fork_us: 45,
            run_us: 120,
            exit_code: 0xF4,
            guest_eax: 0xDEAD_BEEF,
            expected_eax: 0xDEAD_BEEF,
            cow_faults: 1,
            demand_faults: 0,
            mutated_word: 0x1122_3344,
            snapshot_intact: true,
            ok: true,
        },
        CowBenchCloneView {
            id: 2,
            write_chunk: Some(3),
            fork_us: 41,
            run_us: 118,
            exit_code: 0xF4,
            guest_eax: 1,
            expected_eax: 1,
            cow_faults: 1,
            demand_faults: 2,
            mutated_word: 0,
            snapshot_intact: true,
            ok: true,
        },
        CowBenchCloneView {
            id: 3,
            write_chunk: None,
            fork_us: 39,
            run_us: 90,
            exit_code: 0,
            guest_eax: 0xCAFE_BABE,
            expected_eax: 0xCAFE_BABE,
            cow_faults: 0,
            demand_faults: 1,
            mutated_word: 0xCAFE_BABE,
            snapshot_intact: true,
            ok: true,
        },
    ];
    let summary = CowBenchSummaryView {
        ok: true,
        chunks: 16,
        manifest_bytes: 8192,
        capture_us: 312,
        flush_by_asid: true,
        sparse_before_bytes: 33_554_432,
        sparse_with_snap_bytes: 33_554_432,
        sparse_after_bytes: 0,
        snap_frames_exact: true,
        cleanup_exact: true,
        parallel: CowBenchParallelView {
            workers: 4,
            barrier_timeouts: 0,
            diff_ok: true,
            same_cow_wins: 1,
            same_cow_losses: 3,
            same_cow_exact_frame: true,
            span_detected: true,
            span_cleared: true,
            span_private_kept: true,
            same_demand_wins: 1,
            same_demand_losses: 3,
            same_demand_exact_frame: true,
            cleanup_exact: true,
            ok: true,
        },
        clones: &clones,
    };
    abab(
        "elf_cow_bench_json_stream",
        5_000,
        |iters| {
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let run = || {
                    let cow = ref_cow_bench_json(&summary);
                    let elf = format!(
                        "{{\"ok\":true,\"name\":\"demo_mod\",\"rax\":42,\"code_bytes\":1024,\"elapsed_ns\":{}}}\n",
                        i + 1
                    );
                    fnv1a_64(cow.as_bytes()) ^ fnv1a_64(elf.as_bytes())
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
        |iters| {
            let mut cow = String::with_capacity(2048);
            let mut elf = String::with_capacity(128);
            let mut alloc_one = 0usize;
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            let t0 = Instant::now();
            for i in 0..iters {
                let mut run = || {
                    write_cow_snapshot_bench_json_into(&summary, &mut cow);
                    write_elf_store_run_ok_json("demo_mod", 42, 1024, (i + 1) as u64, &mut elf);
                    fnv1a_64(cow.as_bytes()) ^ fnv1a_64(elf.as_bytes())
                };
                let h = if i == 0 {
                    let ((a, _, _), h) = measure_allocs(run);
                    alloc_one = a;
                    h
                } else {
                    run()
                };
                hash = hash.wrapping_mul(31).wrapping_add(black_box(h));
            }
            (
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64,
                alloc_one,
                hash,
            )
        },
    );
}
