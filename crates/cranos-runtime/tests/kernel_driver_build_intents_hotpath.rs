use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::dev_loop::AutonomyPolicyPatch;
use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, SIM_REG_COUNT,
    SimFaultMode,
};
use cranos_runtime::kernel_driver_build_intents_hotpath::{
    DevCancelReq, FaultRoundFailure, MacroWorkerExecErrView, NativeLinkerOutputErrKind,
    NativeRustcUnitErrView, PciBarErrKind, append_archive_budget_provenance_into,
    append_opt_hex32_json_into, append_receipt_id_suffix_into, assign_str_reusing_capacity,
    encode_hex32_lower_stack, format_boot_probe_fail_detail, format_dev_id_mismatch_err,
    format_dma_alloc_err, format_driver_service_not_running_state,
    format_driver_service_restarted_detail, format_driver_service_terminated_reason,
    format_errno_err, format_fault_round_failure, format_fault_rounds_exceeded_err,
    format_intent_launched_grant, format_intent_launched_tmp, format_intent_legacy_cap_err,
    format_intent_opened_grant, format_intent_opened_tmp, format_macro_worker_err,
    format_max_driver_services_err, format_native_linker_fault_err,
    format_native_linker_output_err, format_native_rustc_crash_err, format_native_rustc_unit_err,
    format_native_unavailable_err, format_native_unit_step_err,
    format_no_passing_driver_trial_receipt_err, format_path_errno_err, format_path_status_err,
    format_pci_bar_err, format_prefixed_debug, format_prefixed_display,
    format_trial_rev_mismatch_err, format_u32_dec, format_u32_range_err,
    format_unknown_build_id_err, format_usb_iface_claimed_err, format_worker_exited_err,
    inject_receipt_id_in_place, is_async_kernel_op_json, parse_autonomy_policy_patch_json,
    parse_dev_cancel_json, parse_driver_service_start_request, parse_driver_trial_request,
    push_hex32_lower_bytes, write_driver_trial_queued_json_from_sha_into,
};
use cranos_runtime::ui_apps_drvhost_hotpath::write_driver_trial_queued_json_into;

// ============================================================================
// Pure Thread-Local Global Allocator Canary (--test-threads=8 safe)
// ============================================================================

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static THREAD_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get().saturating_add(1)));
                let _ = THREAD_BYTES.try_with(|b| {
                    b.set(
                        b.get()
                            .saturating_add(new_size.saturating_sub(layout.size())),
                    )
                });
            }
        });
        out
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    TRACKING.with(|t| t.set(false));
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    THREAD_BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    f();
    TRACKING.with(|t| t.set(false));
    (
        THREAD_ALLOCS.with(|c| c.get()),
        THREAD_REALLOCS.with(|c| c.get()),
        THREAD_BYTES.with(|b| b.get()),
    )
}

// ============================================================================
// Pure-std DOM Reference Parser Matching Legacy `serde_json` Behavior
// ============================================================================

#[derive(Clone, Debug)]
enum RefVal {
    Null,
    Bool(bool),
    NumU64(Option<u64>),
    Str(String),
    Array(Vec<RefVal>),
    Object(BTreeMap<String, RefVal>),
}

impl RefVal {
    fn as_object(&self) -> Option<&BTreeMap<String, RefVal>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&Vec<RefVal>> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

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

    fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
}

struct RefJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> RefJsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, ()> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or(())?;
        let mut v = 0u16;
        for &b in slice {
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err(()),
            };
            v = (v << 4) | u16::from(d);
        }
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, ()> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(());
        }
        self.pos += 1;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            if b < 0x20 {
                return Err(());
            }
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self.bytes.get(self.pos).ok_or(())?;
                self.pos += 1;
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
                        let hi = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&hi) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(());
                            }
                            self.pos += 2;
                            let lo = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&lo) {
                                return Err(());
                            }
                            let cp = 0x1_0000
                                + (((u32::from(hi) - 0xD800) << 10) | (u32::from(lo) - 0xDC00));
                            out.push(char::from_u32(cp).ok_or(())?);
                        } else if (0xDC00..=0xDFFF).contains(&hi) {
                            return Err(());
                        } else {
                            out.push(char::from_u32(u32::from(hi)).ok_or(())?);
                        }
                    }
                    _ => return Err(()),
                }
                continue;
            }
            let raw = std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| ())?;
            let ch = raw.chars().next().ok_or(())?;
            out.push(ch);
            self.pos += ch.len_utf8();
        }
        Err(())
    }

    fn parse_value(&mut self, depth: usize) -> Result<RefVal, ()> {
        if depth > 32 {
            return Err(());
        }
        self.skip_ws();
        match *self.bytes.get(self.pos).ok_or(())? {
            b'"' => self.parse_string().map(RefVal::Str),
            b'n' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"null") {
                    self.pos += 4;
                    Ok(RefVal::Null)
                } else {
                    Err(())
                }
            }
            b't' => {
                if self.bytes.get(self.pos..self.pos + 4) == Some(b"true") {
                    self.pos += 4;
                    Ok(RefVal::Bool(true))
                } else {
                    Err(())
                }
            }
            b'f' => {
                if self.bytes.get(self.pos..self.pos + 5) == Some(b"false") {
                    self.pos += 5;
                    Ok(RefVal::Bool(false))
                } else {
                    Err(())
                }
            }
            b'-' | b'0'..=b'9' => {
                let neg = self.bytes.get(self.pos) == Some(&b'-');
                if neg {
                    self.pos += 1;
                }
                let int_start = self.pos;
                match self.bytes.get(self.pos) {
                    Some(&b'0') => {
                        self.pos += 1;
                        if matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                            return Err(());
                        }
                    }
                    Some(b'1'..=b'9') => {
                        while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                            self.pos += 1;
                        }
                    }
                    _ => return Err(()),
                }
                let int_end = self.pos;
                let mut has_frac_exp = false;
                if self.bytes.get(self.pos) == Some(&b'.') {
                    has_frac_exp = true;
                    self.pos += 1;
                    if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        return Err(());
                    }
                    while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
                    has_frac_exp = true;
                    self.pos += 1;
                    if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                        self.pos += 1;
                    }
                    if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        return Err(());
                    }
                    while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                        self.pos += 1;
                    }
                }
                let n = if !neg && !has_frac_exp {
                    std::str::from_utf8(&self.bytes[int_start..int_end])
                        .ok()
                        .and_then(|s| s.parse::<u64>().ok())
                } else {
                    None
                };
                Ok(RefVal::NumU64(n))
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                let mut items = Vec::new();
                if self.bytes.get(self.pos) == Some(&b']') {
                    self.pos += 1;
                    return Ok(RefVal::Array(items));
                }
                loop {
                    items.push(self.parse_value(depth + 1)?);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b']') => {
                            self.pos += 1;
                            return Ok(RefVal::Array(items));
                        }
                        Some(&b',') => self.pos += 1,
                        _ => return Err(()),
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                let mut map = BTreeMap::new();
                if self.bytes.get(self.pos) == Some(&b'}') {
                    self.pos += 1;
                    return Ok(RefVal::Object(map));
                }
                loop {
                    self.skip_ws();
                    let k = self.parse_string()?;
                    self.skip_ws();
                    if self.bytes.get(self.pos) != Some(&b':') {
                        return Err(());
                    }
                    self.pos += 1;
                    let v = self.parse_value(depth + 1)?;
                    map.insert(k, v);
                    self.skip_ws();
                    match self.bytes.get(self.pos) {
                        Some(&b'}') => {
                            self.pos += 1;
                            return Ok(RefVal::Object(map));
                        }
                        Some(&b',') => self.pos += 1,
                        _ => return Err(()),
                    }
                }
            }
            _ => Err(()),
        }
    }
}

fn ref_parse_json(raw: &str) -> Result<RefVal, ()> {
    let mut p = RefJsonParser {
        bytes: raw.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(());
    }
    Ok(val)
}

fn ref_is_async_kernel_op(body: &str) -> bool {
    let Ok(parsed) = ref_parse_json(body) else {
        return false;
    };
    let Some(obj) = parsed.as_object() else {
        return false;
    };
    match obj.get("op").and_then(RefVal::as_str) {
        Some("kernel.trial" | "kernel.promote") => true,
        Some("rollback") => obj.get("target").and_then(RefVal::as_str) == Some("kernel"),
        _ => false,
    }
}

fn ref_parse_policy_patch(body: &str) -> Result<AutonomyPolicyPatch, (u16, String)> {
    let parsed = ref_parse_json(body).map_err(|()| (400, String::from("invalid policy JSON")))?;
    let Some(obj) = parsed.as_object() else {
        return Err((400, String::from("policy payload must be a JSON object")));
    };
    let mut patch = AutonomyPolicyPatch::default();
    for (k, v) in obj {
        let b = v
            .as_bool()
            .ok_or_else(|| (400, format!("policy field '{k}' must be a boolean")))?;
        match k.as_str() {
            "allow_llm_build_and_test" => patch.allow_llm_build_and_test = Some(b),
            "allow_llm_driver_trial" => patch.allow_llm_driver_trial = Some(b),
            "allow_llm_driver_install" => patch.allow_llm_driver_install = Some(b),
            "allow_llm_pci_driver_install" => patch.allow_llm_pci_driver_install = Some(b),
            "allow_llm_kernel_trial" => patch.allow_llm_kernel_trial = Some(b),
            "allow_llm_kernel_promote" => patch.allow_llm_kernel_promote = Some(b),
            "allow_llm_rollback" => patch.allow_llm_rollback = Some(b),
            _ => return Err((400, format!("unknown autonomy policy field '{k}'"))),
        }
    }
    Ok(patch)
}

fn ref_parse_cancel(body: &str) -> Result<(String, Option<u64>), (u16, String)> {
    let parsed = ref_parse_json(body).map_err(|()| (400, String::from("invalid cancel JSON")))?;
    let Some(obj) = parsed.as_object() else {
        return Err((400, String::from("cancel payload must be a JSON object")));
    };
    let kind = match obj.get("kind") {
        None => {
            return Err((
                400,
                String::from("cancel requires 'kind' ('build' or 'test')"),
            ));
        }
        Some(v) => match v.as_str() {
            Some(s) if !s.trim().is_empty() => String::from(s),
            _ => return Err((400, String::from("field 'kind' must be a non-empty string"))),
        },
    };
    let id = match obj.get("id") {
        None => None,
        Some(v) => match v.as_u64() {
            Some(n) if n >= 1 => Some(n),
            _ => return Err((400, String::from("field 'id' must be a positive integer"))),
        },
    };
    Ok((kind, id))
}

fn ref_parse_service_start(body: &str) -> Result<(String, Option<Vec<String>>), String> {
    let parsed = ref_parse_json(body).map_err(|()| String::from("invalid service_start JSON"))?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| String::from("service_start payload must be a JSON object"))?;
    let name = obj
        .get("name")
        .and_then(RefVal::as_str)
        .ok_or_else(|| String::from("'name' string required"))?;
    let args = match obj.get("args") {
        None => None,
        Some(v) if v.is_null() => None,
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| String::from("'args' must be an array of strings"))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| String::from("'args' entries must be strings"))?;
                out.push(String::from(s));
            }
            Some(out)
        }
    };
    Ok((String::from(name), args))
}

fn ref_req_str<'a>(obj: &'a BTreeMap<String, RefVal>, key: &str) -> Result<&'a str, String> {
    obj.get(key)
        .and_then(RefVal::as_str)
        .ok_or_else(|| format!("'{key}' string required"))
}

fn ref_opt_str<'a>(
    obj: &'a BTreeMap<String, RefVal>,
    key: &str,
) -> Result<Option<&'a str>, String> {
    match obj.get(key) {
        None => Ok(None),
        Some(v) if v.is_null() => Ok(None),
        Some(v) => v
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be a string")),
    }
}

fn ref_opt_u64_absent(obj: &BTreeMap<String, RefVal>, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be an unsigned integer")),
    }
}

fn ref_opt_u64_nullable(obj: &BTreeMap<String, RefVal>, key: &str) -> Result<Option<u64>, String> {
    match obj.get(key) {
        None => Ok(None),
        Some(v) if v.is_null() => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("'{key}' must be an unsigned integer")),
    }
}

fn ref_opt_u8(obj: &BTreeMap<String, RefVal>, key: &str, default: u8) -> Result<u8, String> {
    match ref_opt_u64_absent(obj, key)? {
        None => Ok(default),
        Some(n) => u8::try_from(n).map_err(|_| format!("'{key}' out of u8 range ({n})")),
    }
}

fn ref_req_u16(obj: &BTreeMap<String, RefVal>, key: &str) -> Result<u16, String> {
    let n = obj
        .get(key)
        .and_then(RefVal::as_u64)
        .ok_or_else(|| format!("'{key}' unsigned integer required"))?;
    u16::try_from(n).map_err(|_| format!("'{key}' out of u16 range ({n})"))
}

fn ref_opt_u16(obj: &BTreeMap<String, RefVal>, key: &str, default: u16) -> Result<u16, String> {
    match ref_opt_u64_absent(obj, key)? {
        None => Ok(default),
        Some(n) => u16::try_from(n).map_err(|_| format!("'{key}' out of u16 range ({n})")),
    }
}

fn ref_opt_u32(obj: &BTreeMap<String, RefVal>, key: &str, default: u32) -> Result<u32, String> {
    match ref_opt_u64_absent(obj, key)? {
        None => Ok(default),
        Some(n) => u32::try_from(n).map_err(|_| format!("'{key}' out of u32 range ({n})")),
    }
}

fn ref_opt_u32_none(obj: &BTreeMap<String, RefVal>, key: &str) -> Result<Option<u32>, String> {
    match ref_opt_u64_nullable(obj, key)? {
        None => Ok(None),
        Some(n) => u32::try_from(n)
            .map(Some)
            .map_err(|_| format!("'{key}' out of u32 range ({n})")),
    }
}

fn ref_opt_usize(
    obj: &BTreeMap<String, RefVal>,
    key: &str,
    default: usize,
) -> Result<usize, String> {
    match ref_opt_u64_absent(obj, key)? {
        None => Ok(default),
        Some(n) => usize::try_from(n).map_err(|_| format!("'{key}' out of usize range ({n})")),
    }
}

fn ref_opt_bool(obj: &BTreeMap<String, RefVal>, key: &str, default: bool) -> Result<bool, String> {
    match obj.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| format!("'{key}' must be a boolean")),
    }
}

fn ref_parse_driver_trial(
    body: &str,
    default_ns: u64,
) -> Result<cranos_runtime::kernel_driver_build_intents_hotpath::ParsedDriverTrial, String> {
    let parsed = ref_parse_json(body).map_err(|()| String::from("invalid driver trial JSON"))?;
    let obj = parsed
        .as_object()
        .ok_or_else(|| String::from("driver trial payload must be a JSON object"))?;
    let name = String::from(ref_req_str(obj, "name")?);
    let abi_version = ref_opt_u64_absent(obj, "abi_version")?.unwrap_or(DRIVER_ABI_VERSION);
    let revision = ref_opt_u32(obj, "revision", 1)?;
    let rollback_revision = ref_opt_u32_none(obj, "rollback_revision")?;

    let dev_obj = obj
        .get("device")
        .ok_or_else(|| String::from("device object required"))?
        .as_object()
        .ok_or_else(|| String::from("'device' must be a JSON object"))?;
    let dev_kind = ref_req_str(dev_obj, "kind")?;
    let device = match dev_kind {
        "sim" => DeviceMatch::Sim {
            device_id: ref_opt_u32(dev_obj, "device_id", 1)?,
        },
        "usb_hid" => DeviceMatch::UsbHid {
            vendor_id: ref_req_u16(dev_obj, "vendor_id")?,
            product_id: ref_req_u16(dev_obj, "product_id")?,
            interface: ref_opt_u8(dev_obj, "interface", 0)?,
        },
        "usb_interface" => DeviceMatch::UsbInterface {
            vendor_id: ref_req_u16(dev_obj, "vendor_id")?,
            product_id: ref_req_u16(dev_obj, "product_id")?,
            interface: ref_opt_u8(dev_obj, "interface", 0)?,
        },
        "pci" => DeviceMatch::Pci {
            vendor_id: ref_req_u16(dev_obj, "vendor_id")?,
            device_id: ref_req_u16(dev_obj, "device_id")?,
        },
        _ => return Err(format!("unsupported device.kind '{dev_kind}'")),
    };

    let caps_arr = obj
        .get("capabilities")
        .and_then(RefVal::as_array)
        .ok_or_else(|| String::from("capabilities array required"))?;
    let mut capabilities = Vec::with_capacity(caps_arr.len());
    for item in caps_arr {
        let cap_obj = item
            .as_object()
            .ok_or_else(|| String::from("each capability must be a JSON object"))?;
        let cap_kind = ref_req_str(cap_obj, "kind")?;
        let cap = match cap_kind {
            "sim_device" => DriverCapability::SimDevice {
                device_id: ref_opt_u32(cap_obj, "device_id", 1)?,
                max_regs: ref_opt_u16(cap_obj, "max_regs", SIM_REG_COUNT)?,
                allow_write: ref_opt_bool(cap_obj, "allow_write", true)?,
            },
            "usb_hid" => DriverCapability::UsbHid {
                vendor_id: ref_req_u16(cap_obj, "vendor_id")?,
                product_id: ref_req_u16(cap_obj, "product_id")?,
                interface: ref_opt_u8(cap_obj, "interface", 0)?,
            },
            "usb_interface" => DriverCapability::UsbInterface {
                vendor_id: ref_req_u16(cap_obj, "vendor_id")?,
                product_id: ref_req_u16(cap_obj, "product_id")?,
                interface: ref_opt_u8(cap_obj, "interface", 0)?,
                allow_control: ref_opt_bool(cap_obj, "allow_control", true)?,
                allow_bulk: ref_opt_bool(cap_obj, "allow_bulk", true)?,
            },
            "pci_dma" => DriverCapability::PciDma {
                bus: ref_opt_u8(cap_obj, "bus", 0)?,
                dev: ref_opt_u8(cap_obj, "dev", 0)?,
                func: ref_opt_u8(cap_obj, "func", 0)?,
                max_dma_bytes: ref_opt_usize(cap_obj, "max_dma_bytes", 4096)?,
                iommu_required: ref_opt_bool(cap_obj, "iommu_required", true)?,
            },
            "pci_mmio" => DriverCapability::PciMmio {
                bus: ref_opt_u8(cap_obj, "bus", 0)?,
                dev: ref_opt_u8(cap_obj, "dev", 0)?,
                func: ref_opt_u8(cap_obj, "func", 0)?,
                bar_index: ref_opt_u8(cap_obj, "bar_index", 0)?,
                max_bytes: ref_opt_usize(cap_obj, "max_bytes", 4096)?,
                allow_write: ref_opt_bool(cap_obj, "allow_write", false)?,
            },
            "pci_irq" => DriverCapability::PciIrq {
                bus: ref_opt_u8(cap_obj, "bus", 0)?,
                dev: ref_opt_u8(cap_obj, "dev", 0)?,
                func: ref_opt_u8(cap_obj, "func", 0)?,
            },
            "irq_notify" => DriverCapability::IrqNotify {
                device_id: ref_opt_u32(cap_obj, "device_id", 1)?,
            },
            _ => return Err(format!("unsupported capability.kind '{cap_kind}'")),
        };
        capabilities.push(cap);
    }

    let dma_budget_bytes = ref_opt_usize(obj, "dma_budget_bytes", 0)?;
    let launch_mode = match ref_opt_str(obj, "launch_mode")? {
        None => DriverLaunchMode::OneShot,
        Some(raw) => DriverLaunchMode::from_str(raw).ok_or_else(|| {
            format!("unsupported 'launch_mode' '{raw}' (expected 'one_shot' or 'service')")
        })?,
    };
    let elf = ref_opt_str(obj, "elf")?.map(String::from);
    let build_id = ref_opt_u64_nullable(obj, "build_id")?;
    let artifact = ref_opt_str(obj, "artifact")?.map(String::from);
    let elf_sha256 = ref_opt_str(obj, "elf_sha256")?.map(String::from);
    let source_sha256 = ref_opt_str(obj, "source_sha256")?.map(String::from);
    let args = match obj.get("args") {
        None => None,
        Some(v) if v.is_null() => None,
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| String::from("'args' must be an array of strings"))?;
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| String::from("'args' entries must be strings"))?;
                out.push(String::from(s));
            }
            Some(out)
        }
    };
    let fault_rounds = ref_opt_u32(obj, "fault_rounds", 0)?;
    let time_budget_ns = match ref_opt_u64_absent(obj, "time_budget_ms")? {
        None => default_ns,
        Some(ms) => ms.clamp(50, 60_000) * 1_000_000,
    };

    Ok(
        cranos_runtime::kernel_driver_build_intents_hotpath::ParsedDriverTrial {
            name,
            abi_version,
            revision,
            rollback_revision,
            device,
            capabilities,
            dma_budget_bytes,
            launch_mode,
            elf,
            build_id,
            artifact,
            elf_sha256,
            source_sha256,
            args,
            fault_rounds,
            time_budget_ns,
        },
    )
}

fn ref_inject_receipt_id(resp: &str, receipt_id: u64) -> String {
    let trimmed = resp.trim();
    if let Some(prefix) = trimmed.strip_suffix('}') {
        format!("{prefix},\"receipt_id\":{receipt_id},\"receipt_persisted\":true}}\n")
    } else {
        format!("{trimmed}\n")
    }
}

// ============================================================================
// 1. Append Prefix Preservation & Formatter Bit-Exact Parity Tests
// ============================================================================

#[test]
fn append_helpers_preserve_prefixes_and_match_reference() {
    // 1. Archive budget provenance MUST strictly append without clearing existing prefix.
    let mut provenance = String::from(" sysroot=self-hosted runtime=self-hosted");
    let mut expected_prov = provenance.clone();
    let _ = write!(
        expected_prov,
        " archive_peak_kib={} archive_reclaimed_kib={}",
        4097usize.div_ceil(1024),
        1024usize.div_ceil(1024)
    );
    append_archive_budget_provenance_into(&mut provenance, 4097, 1024);
    assert!(provenance.starts_with(" sysroot=self-hosted runtime=self-hosted"));
    assert_eq!(provenance, expected_prov);

    // 2. Receipt suffix MUST preserve prefix when appending.
    let mut partial = String::from("{\"ok\":true,\"name\":\"simdrv\"");
    append_receipt_id_suffix_into(&mut partial, 987654321);
    assert_eq!(
        partial,
        "{\"ok\":true,\"name\":\"simdrv\",\"receipt_id\":987654321,\"receipt_persisted\":true}\n"
    );

    // 3. In-place receipt injector parity across edge whitespace & non-object responses.
    let samples = [
        ("{\"ok\":true,\"id\":7}\n", 42),
        ("  {\"ok\":true,\"revision\":3}  \r\n", 1001),
        ("{\"a\":\"b\"}}", 77),
        ("plain text response  ", 5),
        ("", 1),
    ];
    for &(input, rid) in &samples {
        let expected = ref_inject_receipt_id(input, rid);
        let mut actual = String::with_capacity(input.len() + 64);
        actual.push_str(input);
        inject_receipt_id_in_place(&mut actual, rid);
        assert_eq!(actual, expected, "mismatch for {input:?}");
    }

    // 4. Raw hex digest append into Vec<u8> must preserve JSON prefix.
    let digest = [
        0x00, 0x0f, 0x1a, 0x2b, 0x3c, 0x4d, 0x5e, 0x6f, 0x70, 0x81, 0x92, 0xa3, 0xb4, 0xc5, 0xd6,
        0xe7, 0xf8, 0x09, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xa0, 0xb0, 0xc0,
        0xd0, 0xff,
    ];
    let mut json_bytes = b"{\"ok\":true,\"sha\":\"".to_vec();
    push_hex32_lower_bytes(&mut json_bytes, &digest);
    json_bytes.push(b'"');
    let expected_hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        std::str::from_utf8(&json_bytes).unwrap(),
        format!("{{\"ok\":true,\"sha\":\"{expected_hex}\"")
    );

    let mut stack_hex = [0u8; 64];
    assert_eq!(
        encode_hex32_lower_stack(&digest, &mut stack_hex),
        expected_hex
    );

    let mut opt_hex_json = String::from("\"x\":");
    append_opt_hex32_json_into(&mut opt_hex_json, Some(&digest));
    assert_eq!(opt_hex_json, format!("\"x\":\"{expected_hex}\""));
    let mut opt_null = String::from("\"y\":");
    append_opt_hex32_json_into(&mut opt_null, None);
    assert_eq!(opt_null, "\"y\":null");

    let mut reuse = String::with_capacity(128);
    let ptr_before = reuse.as_ptr();
    assign_str_reusing_capacity(&mut reuse, "/home/docs/readme.md");
    assert_eq!(reuse, "/home/docs/readme.md");
    assert_eq!(reuse.as_ptr(), ptr_before);
}

#[test]
fn intents_formatters_match_legacy_byte_for_byte() {
    assert_eq!(
        format_intent_opened_grant("/mnt/vfs_ro/0", "LibreOffice", "read-only grant"),
        format!(
            "opened {} (zero-copy grant) in running {}. {}",
            "/mnt/vfs_ro/0", "LibreOffice", "read-only grant"
        )
    );
    assert_eq!(
        format_intent_launched_grant("Firefox", "pid=7", "/home/a.html", "rw"),
        format!(
            "launched {} ({}) with live zero-copy grant for {}. {}",
            "Firefox", "pid=7", "/home/a.html", "rw"
        )
    );
    assert_eq!(
        format_intent_legacy_cap_err(8),
        format!(
            "file exceeds {} MiB legacy handoff cap (update container image with /mnt/vfs_ro for unlimited zero-copy opens)",
            8usize
        )
    );
    assert_eq!(
        format_intent_opened_tmp("note.txt", "Editor"),
        format!("opened /tmp/{} in running {}", "note.txt", "Editor")
    );
    assert_eq!(
        format_intent_launched_tmp("Editor", "ok", "note.txt"),
        format!("launched {} ({}) with /tmp/{}", "Editor", "ok", "note.txt")
    );
}

#[test]
fn driver_and_build_and_dev_formatters_match_legacy_byte_for_byte() {
    // driver_service & driver_host formatters
    assert_eq!(
        format_max_driver_services_err(8),
        format!("maximum persistent driver services ({}) reached", 8)
    );
    assert_eq!(
        format_usb_iface_claimed_err(3, 1, Some("usb-cam")),
        format!(
            "USB interface (instance={}, iface={}) already claimed by active driver service '{}'",
            3, 1, "usb-cam"
        )
    );
    assert_eq!(
        format_usb_iface_claimed_err(3, 1, None),
        format!(
            "USB interface (instance={}, iface={}) currently claimed by an active driver trial",
            3, 1
        )
    );
    assert_eq!(
        format_path_status_err(
            "persist driver ELF ",
            "/esp/EFI/cranos/A.DRV",
            " failed: ",
            "I/O"
        ),
        format!(
            "persist driver ELF {} failed: {}",
            "/esp/EFI/cranos/A.DRV", "I/O"
        )
    );
    assert_eq!(
        format_driver_service_restarted_detail(2, 5, 44),
        format!("restarted attempt {}/{} (instance={})", 2, 5, 44)
    );
    assert_eq!(
        format_driver_service_terminated_reason(-1, Some(14)),
        format!("service crashed (fault vector {})", 14)
    );
    assert_eq!(
        format_driver_service_terminated_reason(-15, None),
        format!("service exited (code {})", -15)
    );
    assert_eq!(
        format_driver_service_not_running_state("usbdrv", "backoff"),
        format!(
            "driver service '{}' is not running (state={})",
            "usbdrv", "backoff"
        )
    );
    assert_eq!(
        format_dma_alloc_err(true, 12345),
        format!("invalid driver DMA buffer layout ({} B)", 12345)
    );
    assert_eq!(
        format_dma_alloc_err(false, 65536),
        format!(
            "failed to allocate {} B 4 KiB-aligned driver DMA buffer",
            65536
        )
    );

    // PCI BAR errors across 0x00, non-zero hex, and all 4 kinds
    for (bus, dev, func, bar) in [(0u8, 0u8, 0u8, 0u8), (0x04, 0x1f, 0x03, 2)] {
        assert_eq!(
            format_pci_bar_err(PciBarErrKind::TooSmall(2), bus, dev, func, bar),
            format!(
                "PCI {:02x}:{:02x}.{} BAR{} effective length {} too small",
                bus, dev, func, bar, 2
            )
        );
        assert_eq!(
            format_pci_bar_err(PciBarErrKind::MsixOverlap(0x4000), bus, dev, func, bar),
            format!(
                "PCI {:02x}:{:02x}.{} PciMmio BAR{} ({:#x} B) overlaps kernel-managed MSI-X table/PBA",
                bus, dev, func, bar, 0x4000usize
            )
        );
        assert_eq!(
            format_pci_bar_err(
                PciBarErrKind::MapFailed {
                    phys_base: 0xfeb0_0000,
                    err: "no TLB"
                },
                bus,
                dev,
                func,
                bar
            ),
            format!(
                "map PCI {:02x}:{:02x}.{} BAR{} @{:#x}: {}",
                bus, dev, func, bar, 0xfeb0_0000u64, "no TLB"
            )
        );
        assert_eq!(
            format_pci_bar_err(
                PciBarErrKind::MapFailed {
                    phys_base: 0,
                    err: "null"
                },
                bus,
                dev,
                func,
                bar
            ),
            format!(
                "map PCI {:02x}:{:02x}.{} BAR{} @{:#x}: {}",
                bus, dev, func, bar, 0u64, "null"
            )
        );
        assert_eq!(
            format_pci_bar_err(PciBarErrKind::Duplicate, bus, dev, func, bar),
            format!(
                "duplicate or invalid PCI {:02x}:{:02x}.{} BAR{}",
                bus, dev, func, bar
            )
        );
    }

    assert_eq!(
        format_boot_probe_fail_detail(1, Some(6), 4096),
        format!(
            "one-shot boot probe exit={} fault={:?} leaked={}",
            1,
            Some(6u64),
            4096
        )
    );
    assert_eq!(
        format_boot_probe_fail_detail(0, None, 0),
        format!(
            "one-shot boot probe exit={} fault={:?} leaked={}",
            0,
            Option::<u64>::None,
            0
        )
    );
    assert_eq!(
        format_fault_rounds_exceeded_err(201, 200),
        format!("'fault_rounds' ({}) exceeds max ({})", 201, 200)
    );
    for mode in [
        SimFaultMode::None,
        SimFaultMode::BusyTimeout,
        SimFaultMode::CorruptStatus,
        SimFaultMode::Disconnected,
    ] {
        assert_eq!(
            format_fault_round_failure(FaultRoundFailure::FaultUndetected { round: 7, mode }),
            format!(
                "round {} ({:?}) driver did not detect injected device fault",
                7, mode
            )
        );
    }
    assert_eq!(
        format_fault_round_failure(FaultRoundFailure::RunFailed {
            round: 9,
            phase: "fault",
            err: "timeout"
        }),
        format!("round {} fault run failed: {}", 9, "timeout")
    );
    assert_eq!(
        format_fault_round_failure(FaultRoundFailure::DetachLeak {
            round: 12,
            active_grants: 2,
            leaked_bytes: 8192
        }),
        format!(
            "round {} detach leak: grants={} leaked_bytes={}",
            12, 2, 8192
        )
    );
    assert_eq!(
        format_fault_round_failure(FaultRoundFailure::ExpectedUdCrash {
            round: 19,
            got: Some(13)
        }),
        format!("round {} expected #UD (6) crash, got {:?}", 19, Some(13u64))
    );
    assert_eq!(
        format_fault_round_failure(FaultRoundFailure::RestartInvariantFailed {
            round: 5,
            rc: -1,
            fault: Some(14),
            grants: 1,
            leaked_bytes: 512
        }),
        format!(
            "round {} restart failed: rc={} fault={:?} grants={} leaked_bytes={}",
            5,
            -1,
            Some(14u64),
            1,
            512
        )
    );
    assert_eq!(
        format_trial_rev_mismatch_err("netdrv", 2, 3),
        format!(
            "trial receipt revision mismatch for '{}': passed rev {}, requested rev {}",
            "netdrv", 2, 3
        )
    );
    assert_eq!(format_u32_dec(0), "0");
    assert_eq!(format_u32_dec(199), "199");
    assert_eq!(
        format_u32_range_err("revision", 5_000_000_000),
        "'revision' out of u32 range (5000000000)"
    );

    let digest = [0xab; 32];
    let hex_str: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    let mut queued_new = String::new();
    let mut queued_ref = String::new();
    write_driver_trial_queued_json_from_sha_into(&mut queued_new, 17, &digest, 8192);
    write_driver_trial_queued_json_into(&mut queued_ref, 17, &hex_str, 8192);
    assert_eq!(queued_new, queued_ref);

    // build_service formatters
    assert_eq!(
        format_native_unavailable_err("not installed", 1048576),
        format!("not installed arena_bytes_after={}", 1048576)
    );
    assert_eq!(
        format_errno_err("macro worker input failed", -22),
        format!("macro worker input failed (errno={})", -22)
    );
    assert_eq!(
        format_path_errno_err("native workspace input '", "src/lib.rs", "' failed", -12),
        format!(
            "native workspace input '{}' failed (errno={})",
            "src/lib.rs", -12
        )
    );
    assert_eq!(
        format_macro_worker_err(&MacroWorkerExecErrView {
            exit_code: 1,
            unit_idx: 4,
            macro_worker: "derive.so",
            fault_vector: Some(6),
            include_fault: true,
            worker_allocated_after: 4096,
            arena_bytes_after: 8192,
            detail: "boom",
        }),
        format!(
            "exit_status={} backend=native unit={} macro={} fault={:?} worker_allocated_after={} arena_bytes_after={}\n{}",
            1,
            4,
            "derive.so",
            Some(6u64),
            4096,
            8192,
            "boom"
        )
    );
    assert_eq!(
        format_macro_worker_err(&MacroWorkerExecErrView {
            exit_code: 1,
            unit_idx: 2,
            macro_worker: "m.elf",
            fault_vector: None,
            include_fault: false,
            worker_allocated_after: 0,
            arena_bytes_after: 1024,
            detail: "invalid macro reply: bad",
        }),
        format!(
            "exit_status=1 backend=native unit={} macro={} worker_allocated_after={} arena_bytes_after={}\ninvalid macro reply: {}",
            2, "m.elf", 0, 1024, "bad"
        )
    );
    assert_eq!(
        format_native_unit_step_err("native build stage ", 3, " budget failed: ", "oom"),
        format!("native build stage {} budget failed: {}", 3, "oom")
    );
    assert_eq!(
        format_native_rustc_crash_err(-1, Some(14), 0x401230),
        format!(
            "native rustc failed exit={} fault={:?} rip={:#x}",
            -1,
            Some(14u64),
            0x401230u64
        )
    );
    assert_eq!(
        format_native_rustc_unit_err(&NativeRustcUnitErrView {
            exit_code: 1,
            unit_idx: 7,
            rustc_slices: 99,
            rustc_peak_bytes: 64 << 20,
            worker_allocated_after: 4096,
            arena_bytes_after: 16384,
            provenance: " sysroot=self-hosted",
            detail: "error[E0308]",
        }),
        format!(
            "exit_status={} backend=native unit={} rustc_slices={} rustc_peak_mib={} worker_allocated_after={} arena_bytes_after={}{}\n{}",
            1, 7, 99, 64, 4096, 16384, " sysroot=self-hosted", "error[E0308]"
        )
    );
    assert_eq!(
        format_native_linker_fault_err(1, "m=1", Some(13), "reloc err"),
        format!(
            "exit_status={} {}\nnative linker failed (fault={:?}): {}",
            1,
            "m=1",
            Some(13u64),
            "reloc err"
        )
    );
    assert_eq!(
        format_native_linker_output_err(
            NativeLinkerOutputErrKind::Rejected,
            "m=1",
            "app.elf",
            "too big"
        ),
        format!(
            "exit_status=1 {}\nnative linker output out/{} rejected: {}",
            "m=1", "app.elf", "too big"
        )
    );
    assert_eq!(
        format_native_linker_output_err(
            NativeLinkerOutputErrKind::InvalidKernel,
            "m=1",
            "kernel.elf",
            "bad phdr"
        ),
        format!(
            "exit_status=1 {}\nnative linker produced invalid kernel ELF out/{}: {}",
            "m=1", "kernel.elf", "bad phdr"
        )
    );
    assert_eq!(
        format_native_linker_output_err(
            NativeLinkerOutputErrKind::Missing,
            "m=1",
            "app.elf",
            "empty"
        ),
        format!(
            "exit_status=1 {}\nnative linker did not produce valid ELF out/{}: {}",
            "m=1", "app.elf", "empty"
        )
    );

    // dev_loop formatters & generic wrappers
    assert_eq!(
        format_dev_id_mismatch_err("build", 42),
        format!("{} {} does not match requested id", "build", 42)
    );
    assert_eq!(
        format_unknown_build_id_err(99),
        format!("unknown build_id {}", 99)
    );
    assert_eq!(
        format_worker_exited_err(2, None),
        format!("worker exited code={} fault={:?}", 2, Option::<u64>::None)
    );
    assert_eq!(
        format_no_passing_driver_trial_receipt_err("igb", 4),
        format!(
            "driver '{}' rev {} has no durable passing driver.trial receipt",
            "igb", 4
        )
    );
    assert_eq!(
        format_prefixed_display("lockfile: ", "bad toml"),
        "lockfile: bad toml"
    );
    assert_eq!(
        format_prefixed_debug("policy rejected: ", &vec![1u8, 2u8]),
        "policy rejected: [1, 2]"
    );
}

// ============================================================================
// 2. Zero-DOM JSON Parser Parity Tests (vs Pure Reference DOM)
// ============================================================================

#[test]
fn zero_dom_parsers_match_reference_dom_parity() {
    // A. is_async_kernel_op_json
    let async_cases = [
        r#"{"op":"kernel.trial","build_id":1}"#,
        r#"{"op":"kernel\u002epromote"}"#,
        r#"{"op":"rollback","target":"kernel"}"#,
        r#"{"target":"driver","op":"rollback","target":"kernel"}"#,
        r#"{"op":"rollback","target":"driver"}"#,
        r#"{"op":"rollback","target":"kernel","target":"driver"}"#,
        r#"{"op":"rollback"}"#,
        r#"{"op":"driver.trial","target":"kernel"}"#,
        r#"{"op":123}"#,
        r#"{"op":"kernel.trial","extra":{"nested":[1,2,true,null]}}"#,
        r#"{"op":"kernel.trial"} trailing"#,
        r#"[]"#,
        r#"null"#,
        r#"{"op":"kernel.trial""#,
        r#"{"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa":"x","op":"kernel.promote"}"#,
    ];
    for c in async_cases {
        assert_eq!(
            is_async_kernel_op_json(c),
            ref_is_async_kernel_op(c),
            "async op mismatch for {c:?}"
        );
    }

    // B. parse_autonomy_policy_patch_json
    let policy_cases = [
        r#"{"allow_llm_build_and_test":true,"allow_llm_rollback":false}"#,
        r#"{"allow_llm_driver_trial":true,"allow_llm_driver_install":true,"allow_llm_pci_driver_install":false,"allow_llm_kernel_trial":true,"allow_llm_kernel_promote":false}"#,
        r#"{}"#,
        r#"{"allow_llm_build_and_test":"yes"}"#,
        r#"{"unknown_flag":true}"#,
        r#"[]"#,
        r#"{"broken""#,
    ];
    for c in policy_cases {
        assert_eq!(
            parse_autonomy_policy_patch_json(c),
            ref_parse_policy_patch(c),
            "policy patch mismatch for {c:?}"
        );
    }

    // C. parse_dev_cancel_json
    let cancel_cases = [
        r#"{"kind":"build","id":42}"#,
        r#"{"kind":"test"}"#,
        r#"{"kind":"b\u0075ild","id":1}"#,
        r#"{"kind":"   "}"#,
        r#"{"kind":null}"#,
        r#"{"id":10}"#,
        r#"{"kind":"build","id":0}"#,
        r#"{"kind":"build","id":null}"#,
        r#"{"kind":"build","id":-5}"#,
        r#"[]"#,
        r#"{bad"#,
    ];
    for c in cancel_cases {
        let mut scratch = String::new();
        let actual = parse_dev_cancel_json(c, &mut scratch).map(|r| (String::from(r.kind), r.id));
        assert_eq!(actual, ref_parse_cancel(c), "cancel mismatch for {c:?}");
    }

    // D. parse_driver_service_start_request
    let svc_start_cases = [
        r#"{"name":"usb-cam"}"#,
        r#"{"name":"usb-cam","args":["--fast","--log\n1"]}"#,
        r#"{"name":"usb-cam","args":null}"#,
        r#"{"args":["a"],"name":"sim\u002dsvc"}"#,
        r#"{"args":["a"]}"#,
        r#"{"name":123}"#,
        r#"{"name":"usb-cam","args":"nope"}"#,
        r#"{"name":"usb-cam","args":["ok",7]}"#,
        r#"[]"#,
        r#"{unterminated"#,
    ];
    for c in svc_start_cases {
        let mut scratch = String::new();
        let actual = parse_driver_service_start_request(c, &mut scratch)
            .map(|r| (String::from(r.name), r.args));
        assert_eq!(
            actual,
            ref_parse_service_start(c),
            "service_start mismatch for {c:?}"
        );
    }

    // E. parse_driver_trial_request across ALL DeviceMatch & DriverCapability variants
    let trial_cases = [
        r#"{"name":"simdrv","abi_version":1,"revision":3,"rollback_revision":2,"device":{"kind":"sim","device_id":1},"capabilities":[{"kind":"sim_device","device_id":1,"max_regs":16,"allow_write":true},{"kind":"irq_notify","device_id":1}],"dma_budget_bytes":0,"launch_mode":"one_shot","elf":"DRVPROBE.ELF","args":["drv","probe"],"fault_rounds":20,"time_budget_ms":500}"#,
        r#"{"name":"igb-nic","revision":1,"rollback_revision":null,"build_id":null,"device":{"kind":"pci","vendor_id":32902,"device_id":5432},"capabilities":[{"kind":"pci_dma","bus":2,"dev":0,"func":0,"max_dma_bytes":8192,"iommu_required":true},{"kind":"pci_mmio","bus":2,"dev":0,"func":0,"bar_index":0,"max_bytes":16384,"allow_write":true},{"kind":"pci_irq","bus":2,"dev":0,"func":0}],"dma_budget_bytes":8192,"launch_mode":"service","build_id":14,"artifact":"app.elf","elf_sha256":"aaaa","source_sha256":"bbbb","extra":{"nested":[1,2,{"x":false}]}}"#,
        r#"{"name":"usb-k","device":{"kind":"usb_hid","vendor_id":100,"product_id":200,"interface":1},"capabilities":[{"kind":"usb_hid","vendor_id":100,"product_id":200,"interface":1}]}"#,
        r#"{"name":"usb-uvc","device":{"kind":"usb_interface","vendor_id":1133,"product_id":2093,"interface":0},"capabilities":[{"kind":"usb_interface","vendor_id":1133,"product_id":2093,"interface":0,"allow_control":true,"allow_bulk":false}]}"#,
        // Validation order & error parity cases:
        r#"{"device":{"kind":"sim"}}"#,
        r#"{"name":"x","abi_version":null,"device":{"kind":"sim"},"capabilities":[]}"#,
        r#"{"name":"x","revision":5000000000,"device":{"kind":"sim"},"capabilities":[]}"#,
        r#"{"name":"x","capabilities":[]}"#,
        r#"{"name":"x","device":[],"capabilities":[]}"#,
        r#"{"name":"x","device":{"kind":"bogus"},"capabilities":[]}"#,
        r#"{"name":"x","device":{"kind":"sim"},"capabilities":"nope"}"#,
        r#"{"name":"x","device":{"kind":"sim"},"capabilities":[42]}"#,
        r#"{"name":"x","device":{"kind":"sim"},"capabilities":[{"kind":"unknown"}]}"#,
        r#"{"name":"x","device":{"kind":"pci","vendor_id":70000,"device_id":1},"capabilities":[]}"#,
        r#"{"name":"x","device":{"kind":"sim"},"capabilities":[],"launch_mode":"daemon"}"#,
        r#"{"name":"x","device":{"kind":"sim"},"capabilities":[],"args":["a",1]}"#,
        r#"[]"#,
        r#"{"name":"x" trailing"#,
    ];
    for c in trial_cases {
        assert_eq!(
            parse_driver_trial_request(c, 15_000_000_000),
            ref_parse_driver_trial(c, 15_000_000_000),
            "trial mismatch for {c:?}"
        );
    }
}

// ============================================================================
// 3. Adversarial Fail-Closed Probes (>= 750 inputs, 0 panics)
// ============================================================================

#[test]
fn adversarial_json_probes_fail_closed_without_panics() {
    let mut seed = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let fixed_malformed = [
        "",
        " ",
        "{",
        "}",
        "[",
        "[]",
        "true",
        "false",
        "null",
        "01",
        "-",
        "1.",
        "1e+",
        "{\"op\":\"kernel.trial\"} extra",
        "{\"op\":\"kernel\\uD800.trial\"}",
        "{\"op\":\"kernel\\uDC00.trial\"}",
        "{\"op\":\"kernel\\uZZZZ.trial\"}",
        "{\"op\":\"kernel\n.trial\"}",
        "{\"name\":\"a\",\"device\":{\"kind\":\"sim\",\"device_id\":-1},\"capabilities\":[]}",
        "{\"name\":\"a\",\"device\":{\"kind\":\"pci\",\"vendor_id\":1,\"device_id\":1e3},\"capabilities\":[]}",
        "{\"name\":\"a\",\"device\":{\"kind\":\"pci\",\"vendor_id\":1,\"device_id\":1.0},\"capabilities\":[]}",
        &"{".repeat(48),
        &format!("{}1{}", "[".repeat(48), "]".repeat(48)),
    ];

    for probe in fixed_malformed {
        let _ = is_async_kernel_op_json(probe);
        let _ = parse_autonomy_policy_patch_json(probe);
        let mut s = String::new();
        let _ = parse_dev_cancel_json(probe, &mut s);
        let _ = parse_driver_service_start_request(probe, &mut s);
        let _ = parse_driver_trial_request(probe, 15_000_000_000);
    }

    let palette = b"{}[]:,\"\\ntrfaul0123456789-+.eEukernelsimpcid_ \t\n\x01";
    let mut scratch = String::with_capacity(128);
    let mut buf = String::with_capacity(256);
    for round in 0..750usize {
        buf.clear();
        let len = (next_u64() % 140) as usize;
        for _ in 0..len {
            let b = palette[(next_u64() as usize) % palette.len()];
            buf.push(b as char);
        }
        // Only valid top-level objects with matching keys may pass async check.
        let async_ok = is_async_kernel_op_json(&buf);
        assert_eq!(
            async_ok,
            ref_is_async_kernel_op(&buf),
            "probe #{round}: {buf:?}"
        );
        let _ = parse_autonomy_policy_patch_json(&buf);
        let _ = parse_dev_cancel_json(&buf, &mut scratch);
        let _ = parse_driver_service_start_request(&buf, &mut scratch);
        let _ = parse_driver_trial_request(&buf, 15_000_000_000);
    }
}

// ============================================================================
// 4. Steady-State (0, 0, 0) Allocation Canary (>= 12,000 ops)
// ============================================================================

#[test]
fn steady_state_zero_allocation_canary() {
    let payload_trial = r#"{"op":"kernel.trial","build_id":12,"artifact":"kernel.elf","tries":2}"#;
    let payload_esc = r#"{"op":"r\u006fllback","target":"kernel","noise":[1,2,3]}"#;
    let payload_bad = r#"{"op":"kernel.trial","broken":01}"#;
    let digest = [0x5au8; 32];

    let mut prov_buf = String::with_capacity(512);
    let mut receipt_buf = String::with_capacity(512);
    let mut queued_buf = String::with_capacity(256);
    let mut hex_bytes_buf = Vec::with_capacity(512);
    let mut reuse_str = String::with_capacity(256);
    let mut cancel_scratch = String::with_capacity(256);
    let cancel_payload = r#"{"kind":"build","id":99}"#;

    let allocs = measure_allocs(|| {
        for i in 0..12_000usize {
            assert!(is_async_kernel_op_json(black_box(payload_trial)));
            assert!(is_async_kernel_op_json(black_box(payload_esc)));
            assert!(!is_async_kernel_op_json(black_box(payload_bad)));

            let req = parse_dev_cancel_json(black_box(cancel_payload), &mut cancel_scratch)
                .expect("valid cancel");
            assert_eq!(
                req,
                DevCancelReq {
                    kind: "build",
                    id: Some(99)
                }
            );

            prov_buf.clear();
            prov_buf.push_str(" sysroot=self-hosted");
            append_archive_budget_provenance_into(&mut prov_buf, 16384 + i, 4096);

            receipt_buf.clear();
            receipt_buf.push_str("{\"ok\":true,\"name\":\"sim\"}\n");
            inject_receipt_id_in_place(&mut receipt_buf, i as u64 + 1);

            write_driver_trial_queued_json_from_sha_into(
                &mut queued_buf,
                i as u64 + 1,
                &digest,
                16384,
            );

            hex_bytes_buf.clear();
            hex_bytes_buf.extend_from_slice(b"{\"source_sha256\":\"");
            push_hex32_lower_bytes(&mut hex_bytes_buf, &digest);
            hex_bytes_buf.push(b'"');

            let mut stack_hex = [0u8; 64];
            let s = encode_hex32_lower_stack(&digest, &mut stack_hex);
            assign_str_reusing_capacity(&mut reuse_str, s);
            black_box(&prov_buf);
            black_box(&receipt_buf);
            black_box(&queued_buf);
            black_box(&hex_bytes_buf);
            black_box(&reuse_str);
        }
    });
    assert_eq!(
        allocs,
        (0, 0, 0),
        "steady-state hotpaths must perform zero heap allocations"
    );
}

// ============================================================================
// 5. Paired ABAB Microbenchmarks (--release full speedups + debug fast verify)
// ============================================================================

#[inline]
fn fnv_rot(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h.rotate_left(7)
}

fn bench_abab<FB, FO>(name: &str, base_iters: usize, mut baseline: FB, mut optimized: FO)
where
    FB: FnMut(usize) -> u64,
    FO: FnMut(usize) -> u64,
{
    let iters = if cfg!(debug_assertions) {
        (base_iters / 40).max(25)
    } else {
        base_iters
    };
    let rounds = if cfg!(debug_assertions) { 4 } else { 12 };

    // Warmup
    let wb = baseline(iters.min(50));
    let wo = optimized(iters.min(50));
    assert_eq!(wb, wo, "warmup checksum mismatch on {name}");
    assert_ne!(wb, 0, "checksum canceled to zero on {name}");

    let mut base_ns = Vec::with_capacity(rounds);
    let mut opt_ns = Vec::with_capacity(rounds);
    for r in 0..rounds {
        if r % 2 == 0 {
            let t0 = Instant::now();
            let cb = baseline(iters);
            let dt_b = t0.elapsed().as_nanos() as u64;

            let t1 = Instant::now();
            let co = optimized(iters);
            let dt_o = t1.elapsed().as_nanos() as u64;
            assert_eq!(cb, co, "checksum mismatch on {name} round {r}");
            base_ns.push(dt_b);
            opt_ns.push(dt_o);
        } else {
            let t1 = Instant::now();
            let co = optimized(iters);
            let dt_o = t1.elapsed().as_nanos() as u64;

            let t0 = Instant::now();
            let cb = baseline(iters);
            let dt_b = t0.elapsed().as_nanos() as u64;
            assert_eq!(cb, co, "checksum mismatch on {name} round {r}");
            base_ns.push(dt_b);
            opt_ns.push(dt_o);
        }
    }
    base_ns.sort_unstable();
    opt_ns.sort_unstable();
    let med_b = base_ns[rounds / 2].max(1) as f64 / 1000.0;
    let med_o = opt_ns[rounds / 2].max(1) as f64 / 1000.0;
    println!(
        "[bench {name}] baseline_med={med_b:.1}us optimized_med={med_o:.1}us speedup={:.2}x (iters={iters}, rounds={rounds})",
        med_b / med_o
    );
}

#[test]
fn paired_abab_benchmarks() {
    // 1. dev_loop::is_async_kernel_op (zero-alloc scan vs DOM allocation).
    let op_async = r#"{"op":"rollback","target":"kernel","revision":7,"meta":{"tags":["a","b"]}}"#;
    let op_sync = r#"{"op":"source.patch","parent_id":3,"files":{"src/main.rs":"fn main() {}"}}"#;
    bench_abab(
        "dev_loop_is_async_kernel_op",
        10_000,
        |n| {
            let mut chk = 0x1234_5678_9abc_def0u64;
            for i in 0..n {
                let s = if i & 1 == 0 { op_async } else { op_sync };
                let b = u8::from(ref_is_async_kernel_op(black_box(s)));
                chk = fnv_rot(chk, &[b]);
            }
            chk
        },
        |n| {
            let mut chk = 0x1234_5678_9abc_def0u64;
            for i in 0..n {
                let s = if i & 1 == 0 { op_async } else { op_sync };
                let b = u8::from(is_async_kernel_op_json(black_box(s)));
                chk = fnv_rot(chk, &[b]);
            }
            chk
        },
    );

    // 2. driver_host::trial_json parser (single-pass zero-DOM vs full DOM tree).
    let trial_payload = r#"{"name":"virt-pci-drv","abi_version":1,"revision":4,"rollback_revision":3,"device":{"kind":"pci","vendor_id":32902,"device_id":5432},"capabilities":[{"kind":"pci_dma","bus":2,"dev":0,"func":0,"max_dma_bytes":16384,"iommu_required":true},{"kind":"pci_mmio","bus":2,"dev":0,"func":0,"bar_index":0,"max_bytes":8192,"allow_write":true},{"kind":"pci_irq","bus":2,"dev":0,"func":0}],"dma_budget_bytes":16384,"launch_mode":"service","build_id":19,"artifact":"app.elf","args":["virt","run"],"fault_rounds":0,"time_budget_ms":2500}"#;
    bench_abab(
        "driver_host_trial_parse",
        4_000,
        |n| {
            let mut chk = 0x2468_1357_ace0_bdf9u64;
            for _ in 0..n {
                let parsed = ref_parse_driver_trial(black_box(trial_payload), 15_000_000_000)
                    .expect("valid trial");
                chk = fnv_rot(chk, parsed.name.as_bytes());
                chk = fnv_rot(chk, &parsed.revision.to_le_bytes());
                chk = fnv_rot(chk, &(parsed.capabilities.len() as u64).to_le_bytes());
            }
            chk
        },
        |n| {
            let mut chk = 0x2468_1357_ace0_bdf9u64;
            for _ in 0..n {
                let parsed = parse_driver_trial_request(black_box(trial_payload), 15_000_000_000)
                    .expect("valid trial");
                chk = fnv_rot(chk, parsed.name.as_bytes());
                chk = fnv_rot(chk, &parsed.revision.to_le_bytes());
                chk = fnv_rot(chk, &(parsed.capabilities.len() as u64).to_le_bytes());
            }
            chk
        },
    );

    // 3. driver_service::start_json + dev_loop policy/cancel zero-DOM parsers.
    let start_payload = r#"{"name":"uvc-camera","args":["uvc-camera","service","--low-latency"]}"#;
    let cancel_payload = r#"{"kind":"build","id":55}"#;
    let policy_payload = r#"{"allow_llm_build_and_test":true,"allow_llm_driver_trial":true,"allow_llm_driver_install":false,"allow_llm_rollback":true}"#;
    bench_abab(
        "dev_svc_policy_cancel_start_parse",
        5_000,
        |n| {
            let mut chk = 0x0102_0304_0506_0708u64;
            for _ in 0..n {
                let (sname, sargs) = ref_parse_service_start(black_box(start_payload)).unwrap();
                let (ckind, cid) = ref_parse_cancel(black_box(cancel_payload)).unwrap();
                let pol = ref_parse_policy_patch(black_box(policy_payload)).unwrap();
                chk = fnv_rot(chk, sname.as_bytes());
                chk = fnv_rot(
                    chk,
                    &(sargs.as_ref().map_or(0u64, |v| v.len() as u64)).to_le_bytes(),
                );
                chk = fnv_rot(chk, ckind.as_bytes());
                chk = fnv_rot(chk, &cid.unwrap_or(0).to_le_bytes());
                chk = fnv_rot(
                    chk,
                    &[u8::from(pol.allow_llm_driver_trial.unwrap_or(false))],
                );
            }
            chk
        },
        |n| {
            let mut chk = 0x0102_0304_0506_0708u64;
            let mut scratch = String::with_capacity(128);
            for _ in 0..n {
                let s = parse_driver_service_start_request(black_box(start_payload), &mut scratch)
                    .unwrap();
                chk = fnv_rot(chk, s.name.as_bytes());
                chk = fnv_rot(
                    chk,
                    &(s.args.as_ref().map_or(0u64, |v| v.len() as u64)).to_le_bytes(),
                );
                let c = parse_dev_cancel_json(black_box(cancel_payload), &mut scratch).unwrap();
                chk = fnv_rot(chk, c.kind.as_bytes());
                chk = fnv_rot(chk, &c.id.unwrap_or(0).to_le_bytes());
                let pol = parse_autonomy_policy_patch_json(black_box(policy_payload)).unwrap();
                chk = fnv_rot(
                    chk,
                    &[u8::from(pol.allow_llm_driver_trial.unwrap_or(false))],
                );
            }
            chk
        },
    );

    // 4. Receipt injection & provenance/round formatters (in-place / zero-fmt vs format!).
    let base_resp = r#"{"ok":true,"name":"uvc-camera","revision":5,"elf_file":"AABBCCDD.DRV","elf_sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}"#;
    let digest = [0x3cu8; 32];
    bench_abab(
        "receipt_inject_and_formatters",
        10_000,
        |n| {
            let mut chk = 0xf0e1_d2c3_b4a5_9687u64;
            for i in 0..n {
                let rid = i as u64 + 1;
                let inj = ref_inject_receipt_id(black_box(base_resp), rid);
                let mut prov = String::from(" sysroot=self-hosted");
                let _ = write!(
                    prov,
                    " archive_peak_kib={} archive_reclaimed_kib={}",
                    16384usize.div_ceil(1024),
                    4096usize.div_ceil(1024)
                );
                let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
                let mut queued = String::with_capacity(144);
                write_driver_trial_queued_json_into(&mut queued, rid, &hex, 4096);
                let r_err = format!(
                    "exit_status={} backend=native unit={} rustc_slices={} rustc_peak_mib={} worker_allocated_after={} arena_bytes_after={}{}\n{}",
                    1, 2, 128, 64, 8192, 16384, "", "type mismatch"
                );
                chk = fnv_rot(chk, inj.as_bytes());
                chk = fnv_rot(chk, prov.as_bytes());
                chk = fnv_rot(chk, queued.as_bytes());
                chk = fnv_rot(chk, r_err.as_bytes());
            }
            chk
        },
        |n| {
            let mut chk = 0xf0e1_d2c3_b4a5_9687u64;
            let mut inj = String::with_capacity(base_resp.len() + 64);
            let mut prov = String::with_capacity(64);
            let mut queued = String::with_capacity(144);
            for i in 0..n {
                let rid = i as u64 + 1;
                inj.clear();
                inj.push_str(black_box(base_resp));
                inject_receipt_id_in_place(&mut inj, rid);
                prov.clear();
                prov.push_str(" sysroot=self-hosted");
                append_archive_budget_provenance_into(&mut prov, 16384, 4096);
                write_driver_trial_queued_json_from_sha_into(&mut queued, rid, &digest, 4096);
                let r_err = format_native_rustc_unit_err(&NativeRustcUnitErrView {
                    exit_code: 1,
                    unit_idx: 2,
                    rustc_slices: 128,
                    rustc_peak_bytes: 64 << 20,
                    worker_allocated_after: 8192,
                    arena_bytes_after: 16384,
                    provenance: "",
                    detail: "type mismatch",
                });
                chk = fnv_rot(chk, inj.as_bytes());
                chk = fnv_rot(chk, prov.as_bytes());
                chk = fnv_rot(chk, queued.as_bytes());
                chk = fnv_rot(chk, r_err.as_bytes());
            }
            chk
        },
    );
}
