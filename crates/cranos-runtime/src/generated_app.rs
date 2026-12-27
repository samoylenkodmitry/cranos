#![forbid(unsafe_code)]
//! Sandboxed generated-app registry, capability grants, staged preview, and
//! atomic code+state commit and rollback.

use crate::lifecycle::{
    ActionId, Command, Grant, InstanceId, Lifecycle, Status, SurfaceId, allocate_id,
};
use crate::tasks::{
    ActionCaller, ActionLaunch, Program, Registry as TaskRegistry, Result as TaskResult, Sensor,
};
use alloc::{collections::BTreeSet, string::String, vec::Vec};
use core::fmt;

/// Immutable registration identifier for a generated app definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AppId(pub u64);

/// Monotonic revision identifier for a generated app source version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RevisionId(pub u64);

/// Bitmask controlling which hardware sensors an instance may read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SensorMask(u8);

impl SensorMask {
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self(0b0011_1111);

    const fn bit(sensor: Sensor) -> u8 {
        match sensor {
            Sensor::Cpu => 1 << 0,
            Sensor::Gpu => 1 << 1,
            Sensor::CpuFan => 1 << 2,
            Sensor::GpuFan => 1 << 3,
            Sensor::Power => 1 << 4,
            Sensor::Clock => 1 << 5,
        }
    }

    pub const fn with(self, sensor: Sensor) -> Self {
        Self(self.0 | Self::bit(sensor))
    }

    pub const fn contains(self, sensor: Sensor) -> bool {
        (self.0 & Self::bit(sensor)) != 0
    }
}

/// Explicit capability grants attached to a generated app or running instance.
/// Ambient hardware and storage authority is always absent.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AppRights {
    pub allow_timers: bool,
    pub allow_task_queries: bool,
    pub allowed_sensors: SensorMask,
    pub allowed_actions: BTreeSet<ActionId>,
}

impl AppRights {
    pub fn isolated() -> Self {
        Self::default()
    }

    pub fn standard_ui() -> Self {
        Self {
            allow_timers: true,
            allow_task_queries: true,
            allowed_sensors: SensorMask::NONE,
            allowed_actions: BTreeSet::new(),
        }
    }

    pub fn with_timers(mut self, allow: bool) -> Self {
        self.allow_timers = allow;
        self
    }

    pub fn with_task_queries(mut self, allow: bool) -> Self {
        self.allow_task_queries = allow;
        self
    }

    pub fn with_sensor(mut self, sensor: Sensor) -> Self {
        self.allowed_sensors = self.allowed_sensors.with(sensor);
        self
    }

    pub fn with_action(mut self, action: ActionId) -> Self {
        self.allowed_actions.insert(action);
        self
    }
}

fn clone_rights_reusing(dst: &mut AppRights, src: &AppRights) {
    dst.allow_timers = src.allow_timers;
    dst.allow_task_queries = src.allow_task_queries;
    dst.allowed_sensors = src.allowed_sensors;
    if dst.allowed_actions != src.allowed_actions {
        dst.allowed_actions.clone_from(&src.allowed_actions);
    }
}

fn push_sensor_grant_err_into(sensor: Sensor, out: &mut String) {
    let key = sensor.key();
    out.clear();
    out.reserve(50 + key.len());
    out.push_str("sensor read '");
    out.push_str(key);
    out.push_str("' requires explicit ReadSensor grant");
}

fn sensor_grant_err(sensor: Sensor) -> PreviewDiagnostic {
    let mut msg = String::with_capacity(64);
    push_sensor_grant_err_into(sensor, &mut msg);
    PreviewDiagnostic::rights(msg)
}

fn action_grant_err(id: ActionId) -> PreviewDiagnostic {
    let mut msg = String::with_capacity(64);
    msg.push_str("action ");
    crate::notices::push_u64_dec(&mut msg, id.0);
    msg.push_str(" requires explicit InvokeAction grant");
    PreviewDiagnostic::rights(msg)
}

fn push_ambient_denied_err_into(name: &str, out: &mut String) {
    out.clear();
    out.reserve(72 + name.len());
    out.push_str("permission denied: '");
    out.push_str(name);
    out.push_str("' has no ambient hardware or storage authority");
}

fn compose_app_not_found_err(name: &str) -> PreviewDiagnostic {
    let mut msg = String::with_capacity(26 + name.len());
    msg.push_str("compose app '");
    msg.push_str(name);
    msg.push_str("' not found");
    PreviewDiagnostic::commit(msg)
}

fn no_previous_revision_err(name: &str) -> PreviewDiagnostic {
    let mut msg = String::with_capacity(28 + name.len());
    msg.push_str("no previous revision for '");
    msg.push_str(name);
    msg.push('\'');
    PreviewDiagnostic::commit(msg)
}

fn incompatible_schema_err(old: u64, new: u64) -> PreviewDiagnostic {
    let mut msg = String::with_capacity(64);
    msg.push_str("incompatible state schema ");
    crate::notices::push_u64_dec(&mut msg, old);
    msg.push_str(" -> ");
    crate::notices::push_u64_dec(&mut msg, new);
    PreviewDiagnostic::commit(msg)
}

const SENSOR_COUNT: usize = 6;

const fn sensor_index(sensor: Sensor) -> usize {
    match sensor {
        Sensor::Cpu => 0,
        Sensor::Gpu => 1,
        Sensor::CpuFan => 2,
        Sensor::GpuFan => 3,
        Sensor::Power => 4,
        Sensor::Clock => 5,
    }
}

/// Per-instance capability grants bound to an active [`Lifecycle`] run.
#[derive(Clone, Debug, Default)]
pub struct InstanceGrants {
    timer: Option<Grant<()>>,
    task_read: Option<Grant<()>>,
    sensors: [Option<Grant<Sensor>>; SENSOR_COUNT],
    actions: Vec<(ActionId, Grant<ActionId>)>,
}

impl InstanceGrants {
    /// Issue explicit grants scoped to `life`'s active run.
    pub fn issue(life: &Lifecycle, rights: &AppRights) -> Option<Self> {
        let mut grants = Self::default();
        if grants.reissue(life, rights) {
            Some(grants)
        } else {
            None
        }
    }

    fn reissue(&mut self, life: &Lifecycle, rights: &AppRights) -> bool {
        self.timer = if rights.allow_timers {
            let Some(g) = life.grant(()) else {
                return false;
            };
            Some(g)
        } else {
            None
        };
        self.task_read = if rights.allow_task_queries {
            let Some(g) = life.grant(()) else {
                return false;
            };
            Some(g)
        } else {
            None
        };
        self.sensors = [None; SENSOR_COUNT];
        for sensor in [
            Sensor::Cpu,
            Sensor::Gpu,
            Sensor::CpuFan,
            Sensor::GpuFan,
            Sensor::Power,
            Sensor::Clock,
        ] {
            if rights.allowed_sensors.contains(sensor) {
                let Some(g) = life.grant(sensor) else {
                    return false;
                };
                self.sensors[sensor_index(sensor)] = Some(g);
            }
        }
        self.actions.clear();
        if !rights.allowed_actions.is_empty() {
            self.actions.reserve(rights.allowed_actions.len());
            for &action in &rights.allowed_actions {
                let Some(g) = life.grant(action) else {
                    return false;
                };
                self.actions.push((action, g));
            }
        }
        true
    }

    pub fn resolve_timer(&self, life: &Lifecycle) -> Result<(), PreviewDiagnostic> {
        let grant = self
            .timer
            .ok_or_else(|| PreviewDiagnostic::rights("timer permission not granted"))?;
        life.resolve(grant)
            .ok_or_else(|| PreviewDiagnostic::rights("timer grant revoked"))
    }

    pub fn resolve_task_read(&self, life: &Lifecycle) -> Result<(), PreviewDiagnostic> {
        let grant = self
            .task_read
            .ok_or_else(|| PreviewDiagnostic::rights("task query permission not granted"))?;
        life.resolve(grant)
            .ok_or_else(|| PreviewDiagnostic::rights("task query grant revoked"))
    }

    pub fn resolve_sensor(
        &self,
        life: &Lifecycle,
        sensor: Sensor,
    ) -> Result<Sensor, PreviewDiagnostic> {
        let grant = self.sensors[sensor_index(sensor)].ok_or_else(|| sensor_grant_err(sensor))?;
        life.resolve(grant)
            .ok_or_else(|| PreviewDiagnostic::rights("sensor grant revoked"))
    }

    pub fn resolve_action(
        &self,
        life: &Lifecycle,
        id: ActionId,
    ) -> Result<ActionId, PreviewDiagnostic> {
        let grant = self
            .actions
            .iter()
            .find(|(a, _)| *a == id)
            .map(|(_, g)| *g)
            .ok_or_else(|| action_grant_err(id))?;
        life.resolve(grant)
            .ok_or_else(|| PreviewDiagnostic::rights("action grant revoked"))
    }
}

/// Phase at which staged candidate verification or execution failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticPhase {
    Parse,
    Controls,
    Rights,
    FirstFrame,
    Interaction,
    Query,
    Commit,
}

impl DiagnosticPhase {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Parse => "parse",
            Self::Controls => "controls",
            Self::Rights => "rights",
            Self::FirstFrame => "first_frame",
            Self::Interaction => "interaction",
            Self::Query => "query",
            Self::Commit => "commit",
        }
    }
}

/// Structured error returned when candidate preview, capability checks, or commit fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewDiagnostic {
    pub phase: DiagnosticPhase,
    pub message: String,
    pub control: Option<String>,
}

impl PreviewDiagnostic {
    pub fn new(phase: DiagnosticPhase, message: impl Into<String>) -> Self {
        Self {
            phase,
            message: message.into(),
            control: None,
        }
    }

    pub fn with_control(mut self, control: impl Into<String>) -> Self {
        self.control = Some(control.into());
        self
    }

    pub fn parse(message: impl Into<String>) -> Self {
        Self::new(DiagnosticPhase::Parse, message)
    }

    pub fn controls(message: impl Into<String>) -> Self {
        Self::new(DiagnosticPhase::Controls, message)
    }

    pub fn rights(message: impl Into<String>) -> Self {
        Self::new(DiagnosticPhase::Rights, message)
    }

    pub fn first_frame(message: impl Into<String>) -> Self {
        Self::new(DiagnosticPhase::FirstFrame, message)
    }

    pub fn interaction(control: Option<String>, message: impl Into<String>) -> Self {
        Self {
            phase: DiagnosticPhase::Interaction,
            message: message.into(),
            control,
        }
    }

    pub fn query(message: impl Into<String>) -> Self {
        Self::new(DiagnosticPhase::Query, message)
    }

    pub fn commit(message: impl Into<String>) -> Self {
        Self::new(DiagnosticPhase::Commit, message)
    }

    /// Appends the formatted display string directly into `out`, preserving any existing prefix.
    pub fn append_display_into(&self, out: &mut String) {
        let phase = self.phase.as_str();
        let ctrl_extra = self.control.as_ref().map_or(0, |c| 1 + c.len());
        out.reserve(12 + phase.len() + ctrl_extra + self.message.len());
        out.push_str("[preview:");
        out.push_str(phase);
        if let Some(ctrl) = &self.control {
            out.push(':');
            out.push_str(ctrl);
        }
        out.push_str("] ");
        out.push_str(&self.message);
    }

    /// Writes the formatted display string directly into `out`, clearing `out` first and reusing
    /// its buffer capacity.
    pub fn write_display_into(&self, out: &mut String) {
        out.clear();
        self.append_display_into(out);
    }
}

impl fmt::Display for PreviewDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(ctrl) = &self.control {
            write!(
                f,
                "[preview:{}:{ctrl}] {}",
                self.phase.as_str(),
                self.message
            )
        } else {
            write!(f, "[preview:{}] {}", self.phase.as_str(), self.message)
        }
    }
}

// Must stay strictly lexicographically sorted for binary search.
const AMBIENT_DENIED_PRIMITIVES: &[&str] = &[
    "acpi_audit",
    "acpi_rsdp",
    "audio_beep",
    "audio_chord",
    "audio_drum",
    "audio_play",
    "audio_ready",
    "audio_sfx",
    "audio_stop",
    "audio_wave",
    "begin_frame",
    "block_disks",
    "block_read",
    "circle",
    "clear",
    "cpu_regs",
    "cpuid",
    "cursor",
    "dma_alloc",
    "efi_mmap",
    "elf_run",
    "elf_run_build",
    "elf_run_last",
    "esp_read",
    "esp_write",
    "exec_x86",
    "fb_begin",
    "fb_circle",
    "fb_clear",
    "fb_cursor",
    "fb_fill_circle",
    "fb_fill_tri",
    "fb_grad_v",
    "fb_height",
    "fb_line",
    "fb_pixel",
    "fb_present",
    "fb_raycast",
    "fb_rect",
    "fb_rgb",
    "fb_text",
    "fb_tri",
    "fb_width",
    "file_list",
    "file_read",
    "file_write",
    "fill_circle",
    "fill_tri",
    "gop_info",
    "gpu_bar0",
    "gpu_bar1",
    "gpu_bar3",
    "grad_v",
    "height",
    "io_in16",
    "io_in32",
    "io_in8",
    "io_out16",
    "io_out32",
    "io_out8",
    "jit_arena",
    "key_poll",
    "line",
    "mem_read16",
    "mem_read32",
    "mem_read64",
    "mem_read8",
    "mem_write64",
    "mmio_map_uc",
    "mmio_read32",
    "mmio_write32",
    "mouse_btn",
    "mouse_x",
    "mouse_y",
    "net_arp_scan",
    "net_http_get",
    "net_info",
    "net_ip",
    "net_ping",
    "net_sniff",
    "nvme_smart",
    "pci_ecam",
    "pci_read32",
    "pci_write32",
    "pixel",
    "present",
    "raw_syscall",
    "raycast",
    "rdmsr",
    "reboot",
    "rect",
    "rgb",
    "ring0_unlocked",
    "shell",
    "shutdown",
    "sleep_ms",
    "smbios_addr",
    "spawn_process",
    "ssd_list",
    "ssd_read",
    "ssd_read_range",
    "text",
    "tri",
    "usb_control_in",
    "usb_control_out",
    "usb_controllers",
    "usb_disks",
    "ventoy_info",
    "wait_key",
    "width",
    "wrmsr",
];

/// Returns `true` when `name` is an ambient OS/hardware/storage primitive permanently
/// denied to hosted generated apps and previews.
pub fn is_ambient_denied_primitive(name: &str) -> bool {
    let b = name.as_bytes();
    (3..=16).contains(&b.len())
        && (b'a'..=b'w').contains(&b[0])
        && AMBIENT_DENIED_PRIMITIVES.binary_search(&name).is_ok()
}

/// Zero-allocation intrinsic policy check returning `true` iff `name` is permitted under `rights`.
pub fn is_intrinsic_permitted(name: &str, rights: &AppRights) -> bool {
    if is_ambient_denied_primitive(name) {
        return false;
    }
    match name {
        "task_value" => rights.allow_task_queries,
        "temp_cpu" => rights.allowed_sensors.contains(Sensor::Cpu),
        "temp_gpu" => rights.allowed_sensors.contains(Sensor::Gpu),
        "fan_cpu" => rights.allowed_sensors.contains(Sensor::CpuFan),
        "fan_gpu" => rights.allowed_sensors.contains(Sensor::GpuFan),
        "cpu_mhz" => rights.allowed_sensors.contains(Sensor::Clock),
        _ => true,
    }
}

/// Zero-allocation intrinsic policy check writing any denial reason directly into `err_out`.
///
/// Returns `true` when permitted (with `err_out` cleared) or `false` after writing the denial
/// message into `err_out`.
pub fn authorize_intrinsic_into(name: &str, rights: &AppRights, err_out: &mut String) -> bool {
    err_out.clear();
    if is_ambient_denied_primitive(name) {
        push_ambient_denied_err_into(name, err_out);
        return false;
    }
    match name {
        "task_value" => {
            if !rights.allow_task_queries {
                err_out.push_str("permission denied: 'task_value' requires task read grant");
                return false;
            }
        }
        "temp_cpu" => return require_sensor_right_into(rights, Sensor::Cpu, err_out),
        "temp_gpu" => return require_sensor_right_into(rights, Sensor::Gpu, err_out),
        "fan_cpu" => return require_sensor_right_into(rights, Sensor::CpuFan, err_out),
        "fan_gpu" => return require_sensor_right_into(rights, Sensor::GpuFan, err_out),
        "cpu_mhz" => return require_sensor_right_into(rights, Sensor::Clock, err_out),
        _ => {}
    }
    true
}

/// Enforce zero ambient hardware or storage authority inside generated apps and previews.
pub fn authorize_intrinsic(name: &str, rights: &AppRights) -> Result<(), PreviewDiagnostic> {
    let mut err = String::new();
    if authorize_intrinsic_into(name, rights, &mut err) {
        Ok(())
    } else {
        Err(PreviewDiagnostic::rights(err))
    }
}

fn require_sensor_right_into(rights: &AppRights, sensor: Sensor, err_out: &mut String) -> bool {
    if rights.allowed_sensors.contains(sensor) {
        true
    } else {
        push_sensor_grant_err_into(sensor, err_out);
        false
    }
}

/// Typed state value preserved across compatible revisions and rollback.
#[derive(Clone, Debug, PartialEq)]
pub enum StateValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<StateValue>),
}

impl StateValue {
    pub fn from_optional_u32(val: Option<u32>) -> Self {
        match val {
            Some(v) => Self::Int(i64::from(v)),
            None => Self::Null,
        }
    }

    fn clone_from_reusing(&mut self, src: &Self) {
        match (self, src) {
            (Self::Str(dst), Self::Str(s)) => dst.clone_from(s),
            (Self::List(dst), Self::List(s)) => {
                let shared = dst.len().min(s.len());
                for i in 0..shared {
                    dst[i].clone_from_reusing(&s[i]);
                }
                if s.len() > dst.len() {
                    dst.extend(s[shared..].iter().cloned());
                } else {
                    dst.truncate(s.len());
                }
            }
            (dst, s) => *dst = s.clone(),
        }
    }
}

fn clone_kv_value_reusing(dst: &mut Vec<(String, StateValue)>, src: &[(String, StateValue)]) {
    let shared = dst.len().min(src.len());
    for i in 0..shared {
        dst[i].0.clone_from(&src[i].0);
        dst[i].1.clone_from_reusing(&src[i].1);
    }
    if src.len() > dst.len() {
        dst.extend(src[shared..].iter().cloned());
    } else {
        dst.truncate(src.len());
    }
}

fn clone_kv_string_reusing(dst: &mut Vec<(String, String)>, src: &[(String, String)]) {
    let shared = dst.len().min(src.len());
    for i in 0..shared {
        dst[i].0.clone_from(&src[i].0);
        dst[i].1.clone_from(&src[i].1);
    }
    if src.len() > dst.len() {
        dst.extend(src[shared..].iter().cloned());
    } else {
        dst.truncate(src.len());
    }
}

fn clone_kv_f32_reusing(dst: &mut Vec<(String, f32)>, src: &[(String, f32)]) {
    let shared = dst.len().min(src.len());
    for i in 0..shared {
        dst[i].0.clone_from(&src[i].0);
        dst[i].1 = src[i].1;
    }
    if src.len() > dst.len() {
        dst.extend(src[shared..].iter().cloned());
    } else {
        dst.truncate(src.len());
    }
}

fn clone_vec_string_reusing(dst: &mut Vec<String>, src: &[String]) {
    let shared = dst.len().min(src.len());
    for i in 0..shared {
        dst[i].clone_from(&src[i]);
    }
    if src.len() > dst.len() {
        dst.extend(src[shared..].iter().cloned());
    } else {
        dst.truncate(src.len());
    }
}

/// Cloneable, isolated snapshot of generated-app reactive state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppStateSnapshot {
    pub schema_version: u64,
    pub slots: Vec<(String, StateValue)>,
    pub text_fields: Vec<(String, String)>,
    pub scrolls: Vec<(String, f32)>,
    pub effects: Vec<(String, String)>,
    pub query_outputs: Vec<(String, StateValue)>,
}

impl AppStateSnapshot {
    pub fn new(schema_version: u64) -> Self {
        Self {
            schema_version,
            ..Self::default()
        }
    }

    /// Overwrites `self` with an exact copy of `src`, reusing existing `Vec` and `String`
    /// heap capacities cleanly for zero-allocation steady-state snapshots.
    pub fn clone_from_reusing(&mut self, src: &Self) {
        self.schema_version = src.schema_version;
        clone_kv_value_reusing(&mut self.slots, &src.slots);
        clone_kv_string_reusing(&mut self.text_fields, &src.text_fields);
        clone_kv_f32_reusing(&mut self.scrolls, &src.scrolls);
        clone_kv_string_reusing(&mut self.effects, &src.effects);
        clone_kv_value_reusing(&mut self.query_outputs, &src.query_outputs);
    }

    pub fn slot(&self, key: &str) -> Option<&StateValue> {
        self.slots.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn set_slot(&mut self, key: impl Into<String> + AsRef<str>, value: StateValue) {
        let key_str = key.as_ref();
        if let Some((_, existing)) = self.slots.iter_mut().find(|(k, _)| k == key_str) {
            *existing = value;
        } else {
            self.slots.push((key.into(), value));
        }
    }

    /// Updates a string slot in place, reusing the existing `StateValue::Str` heap buffer when
    /// present so steady-state string updates perform zero heap allocations.
    pub fn set_slot_str(&mut self, key: &str, value: &str) {
        if let Some((_, existing)) = self.slots.iter_mut().find(|(k, _)| k == key) {
            if let StateValue::Str(dst) = existing {
                dst.clear();
                dst.push_str(value);
            } else {
                *existing = StateValue::Str(String::from(value));
            }
        } else {
            self.slots
                .push((String::from(key), StateValue::Str(String::from(value))));
        }
    }

    pub fn text(&self, key: &str) -> Option<&str> {
        self.text_fields
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn set_text(
        &mut self,
        key: impl Into<String> + AsRef<str>,
        value: impl Into<String> + AsRef<str>,
    ) {
        let key_str = key.as_ref();
        if let Some((_, existing)) = self.text_fields.iter_mut().find(|(k, _)| k == key_str) {
            existing.clear();
            existing.push_str(value.as_ref());
        } else {
            self.text_fields.push((key.into(), value.into()));
        }
    }

    pub fn scroll(&self, key: &str) -> Option<f32> {
        self.scrolls.iter().find(|(k, _)| k == key).map(|(_, v)| *v)
    }

    pub fn set_scroll(&mut self, key: impl Into<String> + AsRef<str>, offset: f32) {
        let key_str = key.as_ref();
        if let Some((_, existing)) = self.scrolls.iter_mut().find(|(k, _)| k == key_str) {
            *existing = offset;
        } else {
            self.scrolls.push((key.into(), offset));
        }
    }

    pub fn effect(&self, key: &str) -> Option<&str> {
        self.effects
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    pub fn set_effect(
        &mut self,
        key: impl Into<String> + AsRef<str>,
        dep: impl Into<String> + AsRef<str>,
    ) {
        let key_str = key.as_ref();
        if let Some((_, existing)) = self.effects.iter_mut().find(|(k, _)| k == key_str) {
            existing.clear();
            existing.push_str(dep.as_ref());
        } else {
            self.effects.push((key.into(), dep.into()));
        }
    }

    pub fn query(&self, key: &str) -> Option<&StateValue> {
        self.query_outputs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn set_query(&mut self, key: impl Into<String> + AsRef<str>, value: StateValue) {
        let key_str = key.as_ref();
        if let Some((_, existing)) = self.query_outputs.iter_mut().find(|(k, _)| k == key_str) {
            *existing = value;
        } else {
            self.query_outputs.push((key.into(), value));
        }
    }
}

/// Deterministic fake clock for sandboxed candidate preview and host tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FakeClock {
    pub now_ms: u64,
}

impl FakeClock {
    pub const fn new(now_ms: u64) -> Self {
        Self { now_ms }
    }

    pub fn advance(&mut self, delta_ms: u64) {
        self.now_ms = self.now_ms.saturating_add(delta_ms);
    }
}

/// Recorded optional telemetry values for isolated preview and tests.
/// Missing values stay `None` and are never converted to `0`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecordedTelemetry {
    sensors: [Option<Option<u32>>; SENSOR_COUNT],
    tasks: Vec<(String, Option<u32>, Option<u32>)>,
}

impl RecordedTelemetry {
    pub fn set_sensor(&mut self, sensor: Sensor, value: Option<u32>) {
        self.sensors[sensor_index(sensor)] = Some(value);
    }

    pub fn sensor(&self, sensor: Sensor) -> Option<u32> {
        self.sensors[sensor_index(sensor)].flatten()
    }

    pub fn set_task(
        &mut self,
        name: impl Into<String> + AsRef<str>,
        latest: Option<u32>,
        peak: Option<u32>,
    ) {
        let key = name.as_ref();
        if let Some((_, l, p)) = self.tasks.iter_mut().find(|(n, _, _)| n == key) {
            *l = latest;
            *p = peak;
        } else {
            self.tasks.push((name.into(), latest, peak));
        }
    }

    pub fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str> {
        let (_, latest, peak) = self
            .tasks
            .iter()
            .find(|(n, _, _)| n == name)
            .ok_or("task not found")?;
        match field {
            "latest" => Ok(*latest),
            "peak" => Ok(*peak),
            _ => Err("expected peak or latest"),
        }
    }
}

#[derive(Clone, Debug)]
struct ScopedTimer {
    id: u64,
    interval_ms: u64,
    grant: Grant<u64>,
    cancelled: bool,
}

/// Fake/isolated services backing a staged candidate preview.
/// All preview timers and grants are torn down automatically on drop.
#[derive(Debug)]
pub struct PreviewServices {
    pub clock: FakeClock,
    pub telemetry: RecordedTelemetry,
    rights: AppRights,
    life: Lifecycle,
    grants: InstanceGrants,
    timers: Vec<ScopedTimer>,
    staged_writes: Vec<(String, String)>,
    invoked_actions: Vec<(ActionId, ActionCaller)>,
}

impl PreviewServices {
    pub fn new(rights: AppRights, clock: FakeClock, telemetry: RecordedTelemetry) -> Self {
        let mut life = Lifecycle::register();
        life.start();
        let grants =
            InstanceGrants::issue(&life, &rights).expect("started lifecycle issues grants");
        Self {
            clock,
            telemetry,
            rights,
            life,
            grants,
            timers: Vec::new(),
            staged_writes: Vec::new(),
            invoked_actions: Vec::new(),
        }
    }

    pub fn rights(&self) -> &AppRights {
        &self.rights
    }

    pub fn set_rights(&mut self, rights: AppRights) {
        self.set_rights_ref(&rights);
    }

    /// Resets preview services and reissues grants from a borrowed [`AppRights`] without cloning
    /// unchanged action sets or reallocating existing grant/timer buffers.
    pub fn set_rights_ref(&mut self, rights: &AppRights) {
        self.teardown();
        self.timers.clear();
        self.staged_writes.clear();
        self.invoked_actions.clear();
        self.life = Lifecycle::register();
        self.life.start();
        let ok = self.grants.reissue(&self.life, rights);
        debug_assert!(ok, "started lifecycle issues grants");
        clone_rights_reusing(&mut self.rights, rights);
    }

    /// Appends `(id, interval_ms)` of all non-cancelled active preview timers into `out`,
    /// performing zero allocations once `out` has sufficient capacity.
    pub fn active_timer_ids_into(&self, out: &mut Vec<(u64, u64)>) {
        out.clear();
        for t in &self.timers {
            if !t.cancelled && self.life.resolve(t.grant).is_some() {
                out.push((t.id, t.interval_ms));
            }
        }
    }

    pub fn active_timer_ids(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::with_capacity(self.timers.len());
        self.active_timer_ids_into(&mut out);
        out
    }

    pub fn active_timer_count(&self) -> usize {
        self.timers
            .iter()
            .filter(|t| !t.cancelled && self.life.resolve(t.grant).is_some())
            .count()
    }

    pub fn total_timers_scheduled(&self) -> usize {
        self.timers.len()
    }

    pub fn staged_writes(&self) -> &[(String, String)] {
        &self.staged_writes
    }

    pub fn invoked_actions(&self) -> &[(ActionId, ActionCaller)] {
        &self.invoked_actions
    }

    /// Cancel all preview timers and revoke preview grants immediately.
    pub fn teardown(&mut self) {
        for timer in &mut self.timers {
            timer.cancelled = true;
        }
        self.life.stop();
    }
}

impl Drop for PreviewServices {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Host abstraction shared uniformly by isolated preview and live instances.
pub trait AppHost {
    fn now_ms(&self) -> u64;
    fn rights(&self) -> &AppRights;
    fn read_sensor(&self, sensor: Sensor) -> Result<Option<u32>, PreviewDiagnostic>;
    fn read_task_value(&self, task: &str, field: &str) -> Result<Option<u32>, PreviewDiagnostic>;
    fn schedule_timer(&mut self, interval_ms: u64) -> Result<u64, PreviewDiagnostic>;
    fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
    ) -> Result<(), PreviewDiagnostic>;
    fn stage_write(&mut self, path: &str, content: &str) -> Result<(), PreviewDiagnostic>;
}

impl AppHost for PreviewServices {
    fn now_ms(&self) -> u64 {
        self.clock.now_ms
    }

    fn rights(&self) -> &AppRights {
        &self.rights
    }

    fn read_sensor(&self, sensor: Sensor) -> Result<Option<u32>, PreviewDiagnostic> {
        let verified = self.grants.resolve_sensor(&self.life, sensor)?;
        Ok(self.telemetry.sensor(verified))
    }

    fn read_task_value(&self, task: &str, field: &str) -> Result<Option<u32>, PreviewDiagnostic> {
        self.grants.resolve_task_read(&self.life)?;
        self.telemetry
            .task_value(task, field)
            .map_err(PreviewDiagnostic::first_frame)
    }

    fn schedule_timer(&mut self, interval_ms: u64) -> Result<u64, PreviewDiagnostic> {
        self.grants.resolve_timer(&self.life)?;
        if interval_ms == 0 {
            return Err(PreviewDiagnostic::rights("timer interval must be positive"));
        }
        let grant = self
            .life
            .grant(interval_ms)
            .ok_or_else(|| PreviewDiagnostic::rights("timer grant revoked"))?;
        let id = allocate_id();
        self.timers.push(ScopedTimer {
            id,
            interval_ms,
            grant,
            cancelled: false,
        });
        Ok(id)
    }

    fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
    ) -> Result<(), PreviewDiagnostic> {
        let verified = self.grants.resolve_action(&self.life, id)?;
        self.invoked_actions.push((verified, caller));
        Ok(())
    }

    fn stage_write(&mut self, path: &str, content: &str) -> Result<(), PreviewDiagnostic> {
        let _ = (path, content);
        Err(PreviewDiagnostic::rights(
            "permission denied: generated apps have zero storage write authority",
        ))
    }
}

/// Optional live telemetry reader passed into live app instances.
pub trait LiveTelemetry {
    fn sensor(&self, sensor: Sensor) -> Option<u32>;
    fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str>;
}

/// Optional live action dispatcher invoked by a running generated app.
pub trait LiveActionSink {
    fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
    ) -> Result<(), PreviewDiagnostic>;
}

/// Host services bound to a real running instance with per-instance `Grant`s.
pub struct LiveInstanceHost<'a, 'b> {
    now_ms: u64,
    life: &'a Lifecycle,
    rights: &'a AppRights,
    grants: &'a InstanceGrants,
    timers: &'a mut Vec<ScopedTimer>,
    telemetry: &'a dyn LiveTelemetry,
    action_sink: Option<&'b mut dyn LiveActionSink>,
}

impl AppHost for LiveInstanceHost<'_, '_> {
    fn now_ms(&self) -> u64 {
        self.now_ms
    }

    fn rights(&self) -> &AppRights {
        self.rights
    }

    fn read_sensor(&self, sensor: Sensor) -> Result<Option<u32>, PreviewDiagnostic> {
        let verified = self.grants.resolve_sensor(self.life, sensor)?;
        Ok(self.telemetry.sensor(verified))
    }

    fn read_task_value(&self, task: &str, field: &str) -> Result<Option<u32>, PreviewDiagnostic> {
        self.grants.resolve_task_read(self.life)?;
        self.telemetry
            .task_value(task, field)
            .map_err(PreviewDiagnostic::first_frame)
    }

    fn schedule_timer(&mut self, interval_ms: u64) -> Result<u64, PreviewDiagnostic> {
        self.grants.resolve_timer(self.life)?;
        if interval_ms == 0 {
            return Err(PreviewDiagnostic::rights("timer interval must be positive"));
        }
        let grant = self
            .life
            .grant(interval_ms)
            .ok_or_else(|| PreviewDiagnostic::rights("timer grant revoked"))?;
        let id = allocate_id();
        self.timers.push(ScopedTimer {
            id,
            interval_ms,
            grant,
            cancelled: false,
        });
        Ok(id)
    }

    fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
    ) -> Result<(), PreviewDiagnostic> {
        let verified = self.grants.resolve_action(self.life, id)?;
        if let Some(sink) = self.action_sink.as_deref_mut() {
            sink.invoke_action(verified, caller)
        } else {
            Ok(())
        }
    }

    fn stage_write(&mut self, _path: &str, _content: &str) -> Result<(), PreviewDiagnostic> {
        Err(PreviewDiagnostic::rights(
            "permission denied: generated apps have zero storage write authority",
        ))
    }
}

/// Strategy selecting which interaction a staged candidate preview exercises.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PreviewInteraction {
    AutoFirst,
    Control {
        control: String,
        input: Option<String>,
    },
    Passive,
}

/// Observable output captured from evaluating one frame or interaction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EvaluatedFrame {
    pub node_count: usize,
    pub interactive_controls: Vec<String>,
    pub texts: Vec<String>,
    pub queries: Vec<(String, StateValue)>,
}

/// Language runtime adapter plugged in by tests (mock/mini DSL) or `compose_rt` (CranScript).
pub trait AppEvaluator {
    /// Optionally binds the committed `(AppId, RevisionId)` for parse-once revision caching.
    fn bind_revision(&mut self, _app_id: AppId, _revision: RevisionId) {}

    /// Clears any active committed revision binding after evaluation completes.
    fn unbind_revision(&mut self) {}

    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic>;

    fn eval_frame(
        &mut self,
        code: &str,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic>;

    fn invoke_control(
        &mut self,
        code: &str,
        control: &str,
        input: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic>;

    /// Invokes a named generated action handler sharing `state` with the thin view.
    fn invoke_action_handler(
        &mut self,
        _code: &str,
        handler: &str,
        _arg: Option<&str>,
        _state: &mut AppStateSnapshot,
        _host: &mut dyn AppHost,
    ) -> Result<StateValue, PreviewDiagnostic> {
        let mut msg = String::with_capacity(32 + handler.len());
        msg.push_str("unsupported script action '");
        msg.push_str(handler);
        msg.push('\'');
        Err(PreviewDiagnostic::interaction(
            Some(String::from(handler)),
            msg,
        ))
    }

    fn query_output(
        &mut self,
        code: &str,
        state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
        host: &mut dyn AppHost,
    ) -> Result<Vec<(String, StateValue)>, PreviewDiagnostic>;
}

/// Diagnostic summary returned for a verified candidate revision.
#[derive(Clone, Debug, PartialEq)]
pub struct PreviewReport {
    pub node_count: usize,
    pub interactive_controls: Vec<String>,
    pub exercised_control: Option<String>,
    pub queries: Vec<(String, StateValue)>,
    pub timers_cancelled: usize,
    pub staged_writes: usize,
}

/// Verified candidate produced solely by [`AppRegistry::stage_candidate`].
#[derive(Clone, Debug, PartialEq)]
pub struct VerifiedCandidate {
    name: String,
    title: String,
    schema_version: u64,
    code: String,
    rights: AppRights,
    pre_interaction_state: AppStateSnapshot,
    report: PreviewReport,
}

impl VerifiedCandidate {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn title(&self) -> &str {
        &self.title
    }
    pub fn code(&self) -> &str {
        &self.code
    }
    pub fn pre_interaction_state(&self) -> &AppStateSnapshot {
        &self.pre_interaction_state
    }
    pub fn report(&self) -> &PreviewReport {
        &self.report
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AppRevision {
    pub id: RevisionId,
    pub code: String,
    pub schema_version: u64,
    pub controls: Vec<String>,
}

impl AppRevision {
    fn clone_from_reusing(&mut self, src: &Self) {
        self.id = src.id;
        self.code.clone_from(&src.code);
        self.schema_version = src.schema_version;
        clone_vec_string_reusing(&mut self.controls, &src.controls);
    }
}

#[derive(Clone, Debug)]
pub struct AppDefinition {
    pub id: AppId,
    pub name: String,
    pub title: String,
    pub rights: AppRights,
    pub current: AppRevision,
    pub previous: Option<AppRevision>,
    pub live_state: AppStateSnapshot,
    pub previous_state: Option<AppStateSnapshot>,
}

#[derive(Clone, Debug)]
pub struct RunningAppInstance {
    pub app_id: AppId,
    pub title: String,
    pub life: Lifecycle,
    pub rights: AppRights,
    pub grants: Option<InstanceGrants>,
    pub current_revision: AppRevision,
    pub previous_revision: Option<AppRevision>,
    pub state: AppStateSnapshot,
    pub previous_state: Option<AppStateSnapshot>,
    timers: Vec<ScopedTimer>,
}

impl RunningAppInstance {
    pub fn status(&self) -> Status {
        self.life.status()
    }
    pub fn instance_id(&self) -> Option<InstanceId> {
        self.life.status().instance_id()
    }
    pub fn surface_id(&self) -> Option<SurfaceId> {
        self.life.status().surface_id()
    }

    /// Appends `(id, interval_ms)` of all non-cancelled active instance timers into `out`.
    pub fn active_timer_ids_into(&self, out: &mut Vec<(u64, u64)>) {
        out.clear();
        for t in &self.timers {
            if !t.cancelled && self.life.resolve(t.grant).is_some() {
                out.push((t.id, t.interval_ms));
            }
        }
    }

    pub fn active_timer_ids(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::with_capacity(self.timers.len());
        self.active_timer_ids_into(&mut out);
        out
    }

    pub fn active_timer_count(&self) -> usize {
        self.timers
            .iter()
            .filter(|t| !t.cancelled && self.life.resolve(t.grant).is_some())
            .count()
    }
    fn clear_timers(&mut self) {
        for timer in &mut self.timers {
            timer.cancelled = true;
        }
        self.timers.clear();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppActionTarget {
    TaskSampler {
        task_name: String,
        source: String,
        open_surface: bool,
        share_sampler: bool,
    },
    OpenApp {
        app_name: String,
        singleton: bool,
        open_surface: bool,
    },
    InvokeAppControl {
        app_name: String,
        instance: Option<InstanceId>,
        control: String,
        input: Option<String>,
    },
    ScriptAction {
        app_name: String,
        instance: Option<InstanceId>,
        handler: String,
        arg: Option<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredAppAction {
    pub id: ActionId,
    pub key: String,
    pub title: String,
    pub target: AppActionTarget,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommitReceipt {
    pub app_id: AppId,
    pub revision_id: RevisionId,
    pub undo_available: bool,
    pub compatible_state_slots: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct UndoReceipt {
    pub app_id: AppId,
    pub restored_revision: RevisionId,
    pub restored_code: String,
    pub restored_state: AppStateSnapshot,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ActionDispatchResult {
    Task(ActionLaunch),
    AppInstance {
        action_id: ActionId,
        caller: ActionCaller,
        handle: u64,
        instance: InstanceId,
        surface: Option<SurfaceId>,
        reused_instance: bool,
    },
    AppControl {
        action_id: ActionId,
        caller: ActionCaller,
        instance: InstanceId,
        surface: SurfaceId,
        frame: EvaluatedFrame,
    },
    ScriptAction {
        action_id: ActionId,
        caller: ActionCaller,
        instance: InstanceId,
        return_val: StateValue,
        frame: EvaluatedFrame,
    },
}

/// Validates and normalizes an app name as a borrowed slice with zero heap allocation.
pub fn validate_app_name_str(raw: &str) -> Result<&str, PreviewDiagnostic> {
    let clean = raw.trim().trim_end_matches(".cp.cs");
    if clean.is_empty() || clean.len() > 40 {
        return Err(PreviewDiagnostic::parse(
            "app name must be 1..=40 characters",
        ));
    }
    if !clean
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err(PreviewDiagnostic::parse(
            "app name allows only ASCII letters, digits, '_' and '-'",
        ));
    }
    Ok(clean)
}

/// Owns generated app definitions, same-title running instances, action bindings,
/// candidate previews, and atomic code+state commits with undo.
#[derive(Clone, Debug, Default)]
pub struct AppRegistry {
    apps: Vec<AppDefinition>,
    instances: Vec<RunningAppInstance>,
    actions: Vec<DeclaredAppAction>,
    next_rev: u64,
}

/// Metadata and candidate code submitted to [`AppRegistry::stage_candidate`].
#[derive(Clone, Debug)]
pub struct CandidateSpec<'a> {
    pub name: &'a str,
    pub title: &'a str,
    pub code: &'a str,
    pub schema_version: u64,
    pub rights: AppRights,
    pub interaction: PreviewInteraction,
}

/// Live control interaction request targeting an immutable `(InstanceId, SurfaceId)`.
#[derive(Clone, Copy, Debug)]
pub struct InstanceControlInvoke<'a> {
    pub instance: InstanceId,
    pub surface: SurfaceId,
    pub control: &'a str,
    pub input: Option<&'a str>,
    pub now_ms: u64,
}

/// Live subsystems provided when invoking a published action.
pub struct ActionInvokeEnv<'a> {
    pub tasks: &'a mut TaskRegistry,
    pub evaluator: &'a mut dyn AppEvaluator,
    pub now_ms: u64,
    pub telemetry: &'a dyn LiveTelemetry,
}

struct PreviewStepOutput {
    pre_interaction_state: AppStateSnapshot,
    first_frame: EvaluatedFrame,
    exercised_control: Option<String>,
    queries: Vec<(String, StateValue)>,
}

impl AppRegistry {
    pub const fn new() -> Self {
        Self {
            apps: Vec::new(),
            instances: Vec::new(),
            actions: Vec::new(),
            next_rev: 0,
        }
    }

    pub fn apps(&self) -> &[AppDefinition] {
        &self.apps
    }

    pub fn app(&self, name: &str) -> Option<&AppDefinition> {
        self.apps.iter().find(|a| a.name == name)
    }

    pub fn app_by_id(&self, id: AppId) -> Option<&AppDefinition> {
        self.apps.iter().find(|a| a.id == id)
    }

    pub fn instances(&self) -> &[RunningAppInstance] {
        &self.instances
    }

    pub fn instance(&self, id: InstanceId) -> Option<&RunningAppInstance> {
        self.instances.iter().find(|i| i.instance_id() == Some(id))
    }

    pub fn instance_by_handle(&self, handle: u64) -> Option<&RunningAppInstance> {
        self.instances
            .iter()
            .find(|i| i.life.status().handle == handle)
    }

    pub fn instance_mut(&mut self, id: InstanceId) -> Option<&mut RunningAppInstance> {
        self.instances
            .iter_mut()
            .find(|i| i.instance_id() == Some(id))
    }

    pub fn update_instance_state(&mut self, id: InstanceId, state: AppStateSnapshot) -> bool {
        if let Some(inst) = self.instance_mut(id) {
            inst.state = state;
            true
        } else {
            false
        }
    }

    /// Updates a running instance's state from a borrowed snapshot, reusing existing heap
    /// capacities inside `inst.state` for zero steady-state allocations.
    pub fn update_instance_state_reusing(
        &mut self,
        id: InstanceId,
        state: &AppStateSnapshot,
    ) -> bool {
        if let Some(inst) = self.instance_mut(id) {
            inst.state.clone_from_reusing(state);
            true
        } else {
            false
        }
    }

    /// Route an `applications` lifecycle command (`Open`, `Start`, `Close`, `Stop`) by handle.
    pub fn dispatch_handle(
        &mut self,
        handle: u64,
        cmd: Command<'_>,
    ) -> Result<Status, PreviewDiagnostic> {
        let inst = self
            .instances
            .iter_mut()
            .find(|i| i.life.status().handle == handle)
            .ok_or_else(|| PreviewDiagnostic::commit("unknown application handle"))?;
        inst.life
            .status()
            .validate(cmd)
            .map_err(PreviewDiagnostic::commit)?;
        match cmd {
            Command::Start => {
                inst.life.start();
                if inst.grants.is_none() {
                    inst.grants = InstanceGrants::issue(&inst.life, &inst.rights);
                }
            }
            Command::Open => {
                inst.life.attach();
                if inst.grants.is_none() {
                    inst.grants = InstanceGrants::issue(&inst.life, &inst.rights);
                }
            }
            Command::Close { .. } => {
                inst.life.detach();
                inst.clear_timers();
            }
            Command::Stop { .. } => {
                inst.clear_timers();
                inst.life.stop();
                inst.grants = None;
            }
            Command::Invoke { .. } => {
                return Err(PreviewDiagnostic::commit("invoke requires evaluator"));
            }
        }
        Ok(inst.life.status())
    }

    /// Appends `InstanceId`s of all running instances with matching `title` into `out`, reusing `out`'s buffer.
    pub fn instances_with_title_into(&self, title: &str, out: &mut Vec<InstanceId>) {
        out.clear();
        for inst in &self.instances {
            if inst.title == title
                && let Some(id) = inst.instance_id()
            {
                out.push(id);
            }
        }
    }

    pub fn instances_with_title(&self, title: &str) -> Vec<InstanceId> {
        let mut out = Vec::with_capacity(self.instances.len().min(8));
        self.instances_with_title_into(title, &mut out);
        out
    }

    /// Appends compact registry summary JSON directly into `out`, preserving any existing prefix
    /// with zero temporary `String` allocations.
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"next_rev\":");
        crate::notices::push_u64_dec(out, self.next_rev);
        out.push_str(",\"apps_count\":");
        crate::notices::push_u64_dec(out, self.apps.len() as u64);
        out.push_str(",\"instances_count\":");
        crate::notices::push_u64_dec(out, self.instances.len() as u64);
        out.push_str(",\"actions_count\":");
        crate::notices::push_u64_dec(out, self.actions.len() as u64);
        out.push_str(",\"apps\":[");
        for (idx, app) in self.apps.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            crate::notices::push_u64_dec(out, app.id.0);
            out.push_str(",\"name\":\"");
            crate::wgsl_pipeline::json_escape_into(&app.name, out);
            out.push_str("\",\"title\":\"");
            crate::wgsl_pipeline::json_escape_into(&app.title, out);
            out.push_str("\",\"rev\":");
            crate::notices::push_u64_dec(out, app.current.id.0);
            out.push_str(",\"schema\":");
            crate::notices::push_u64_dec(out, app.current.schema_version);
            out.push_str(",\"undo_available\":");
            out.push_str(if app.previous.is_some() && app.previous_state.is_some() {
                "true"
            } else {
                "false"
            });
            out.push('}');
        }
        out.push_str("]}");
    }

    /// Writes compact registry summary JSON directly into `out`, clearing `out` first and reusing
    /// its buffer capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        self.append_status_json_into(out);
    }

    /// Serializes compact registry summary JSON.
    pub fn to_status_json(&self) -> String {
        let mut out = String::with_capacity(128 + self.apps.len() * 80);
        self.append_status_json_into(&mut out);
        out
    }

    pub fn actions(&self) -> &[DeclaredAppAction] {
        &self.actions
    }

    pub fn action_by_key(&self, key: &str) -> Option<ActionId> {
        self.actions.iter().find(|a| a.key == key).map(|a| a.id)
    }

    pub fn update_live_state(&mut self, name: &str, state: AppStateSnapshot) -> bool {
        if let Some(app) = self.apps.iter_mut().find(|a| a.name == name) {
            app.live_state = state;
            true
        } else {
            false
        }
    }

    /// Updates an app's live state snapshot from a borrowed snapshot, reusing existing heap
    /// capacities inside `app.live_state` for zero steady-state allocations.
    pub fn update_live_state_reusing(&mut self, name: &str, state: &AppStateSnapshot) -> bool {
        if let Some(app) = self.apps.iter_mut().find(|a| a.name == name) {
            app.live_state.clone_from_reusing(state);
            true
        } else {
            false
        }
    }

    /// Stage and verify a candidate revision against isolated services and a
    /// cloned state snapshot before promoting it. Live state, active code,
    /// storage, and active timers are untouched on any failure.
    pub fn stage_candidate(
        &self,
        spec: CandidateSpec<'_>,
        evaluator: &mut dyn AppEvaluator,
        services: &mut PreviewServices,
    ) -> Result<VerifiedCandidate, PreviewDiagnostic> {
        let clean_name_str = validate_app_name_str(spec.name)?;
        let working_state = match self.app(clean_name_str) {
            Some(existing) => {
                if existing.live_state.schema_version != spec.schema_version {
                    return Err(incompatible_schema_err(
                        existing.live_state.schema_version,
                        spec.schema_version,
                    ));
                }
                existing.live_state.clone()
            }
            None => AppStateSnapshot::new(spec.schema_version),
        };
        let clean_name = String::from(clean_name_str);
        let trimmed_title = spec.title.trim();
        let title = if trimmed_title.is_empty() {
            clean_name.clone()
        } else {
            String::from(trimmed_title)
        };

        services.set_rights_ref(&spec.rights);
        let outcome = self.run_preview_steps(
            spec.code,
            &spec.interaction,
            working_state,
            evaluator,
            services,
        );
        let cancelled = services.total_timers_scheduled();
        services.teardown();
        debug_assert_eq!(services.active_timer_count(), 0);
        let PreviewStepOutput {
            pre_interaction_state,
            first_frame,
            exercised_control,
            queries,
        } = outcome?;

        Ok(VerifiedCandidate {
            name: clean_name,
            title,
            schema_version: spec.schema_version,
            code: String::from(spec.code),
            rights: spec.rights,
            pre_interaction_state,
            report: PreviewReport {
                node_count: first_frame.node_count,
                interactive_controls: first_frame.interactive_controls,
                exercised_control,
                queries,
                timers_cancelled: cancelled,
                staged_writes: services.staged_writes().len(),
            },
        })
    }

    fn run_preview_steps(
        &self,
        code: &str,
        interaction: &PreviewInteraction,
        mut working_state: AppStateSnapshot,
        evaluator: &mut dyn AppEvaluator,
        services: &mut PreviewServices,
    ) -> Result<PreviewStepOutput, PreviewDiagnostic> {
        evaluator.parse_and_check_controls(code)?;
        let first_frame = evaluator.eval_frame(code, &mut working_state, services)?;
        if first_frame.node_count == 0 && first_frame.queries.is_empty() {
            return Err(PreviewDiagnostic::query(
                "first frame produced no UI controls or query output",
            ));
        }

        let (pre_interaction_state, queries, exercised_control) = match interaction {
            PreviewInteraction::Passive => {
                let queries =
                    evaluator.query_output(code, &working_state, &first_frame, services)?;
                (working_state, queries, None)
            }
            PreviewInteraction::Control { control, input } => {
                let pre = working_state.clone();
                let frame = evaluator.invoke_control(
                    code,
                    control,
                    input.as_deref(),
                    &mut working_state,
                    services,
                )?;
                let verified_frame = evaluator.eval_frame(code, &mut working_state, services)?;
                let post_frame = if verified_frame.node_count > 0 {
                    &verified_frame
                } else {
                    &frame
                };
                let queries = evaluator.query_output(code, &working_state, post_frame, services)?;
                (pre, queries, Some(control.clone()))
            }
            PreviewInteraction::AutoFirst => {
                if let Some(first_ctrl) = first_frame.interactive_controls.first() {
                    let pre = working_state.clone();
                    let frame = evaluator.invoke_control(
                        code,
                        first_ctrl,
                        None,
                        &mut working_state,
                        services,
                    )?;
                    let verified_frame =
                        evaluator.eval_frame(code, &mut working_state, services)?;
                    let post_frame = if verified_frame.node_count > 0 {
                        &verified_frame
                    } else {
                        &frame
                    };
                    let queries =
                        evaluator.query_output(code, &working_state, post_frame, services)?;
                    (pre, queries, Some(first_ctrl.clone()))
                } else {
                    let queries =
                        evaluator.query_output(code, &working_state, &first_frame, services)?;
                    (working_state, queries, None)
                }
            }
        };

        Ok(PreviewStepOutput {
            pre_interaction_state,
            first_frame,
            exercised_control,
            queries,
        })
    }

    /// Atomically commit a verified candidate's code and compatible state snapshot.
    /// Persistence runs before mutating live state.
    pub fn commit_candidate(
        &mut self,
        candidate: VerifiedCandidate,
        persist: impl FnOnce(&str, &str, &AppStateSnapshot) -> Result<(), String>,
    ) -> Result<CommitReceipt, PreviewDiagnostic> {
        persist(
            &candidate.name,
            &candidate.code,
            &candidate.pre_interaction_state,
        )
        .map_err(PreviewDiagnostic::commit)?;

        self.next_rev = self.next_rev.saturating_add(1);
        let rev_id = RevisionId(self.next_rev);
        let next_rev = AppRevision {
            id: rev_id,
            code: candidate.code,
            schema_version: candidate.schema_version,
            controls: candidate.report.interactive_controls,
        };
        let compatible_slots = candidate.pre_interaction_state.slots.len()
            + candidate.pre_interaction_state.text_fields.len();

        if let Some(existing) = self.apps.iter_mut().find(|a| a.name == candidate.name) {
            let prev_rev = core::mem::replace(&mut existing.current, next_rev);
            let prev_state =
                core::mem::replace(&mut existing.live_state, candidate.pre_interaction_state);
            existing.title = candidate.title;
            existing.rights = candidate.rights;
            existing.previous = Some(prev_rev);
            existing.previous_state = Some(prev_state);

            let app_id = existing.id;
            for inst in self.instances.iter_mut().filter(|i| i.app_id == app_id) {
                if let Some(prev_rev) = inst.previous_revision.as_mut() {
                    core::mem::swap(&mut inst.current_revision, prev_rev);
                    inst.current_revision.clone_from_reusing(&existing.current);
                } else {
                    let prev_inst_rev =
                        core::mem::replace(&mut inst.current_revision, existing.current.clone());
                    inst.previous_revision = Some(prev_inst_rev);
                }
                if let Some(prev_state) = inst.previous_state.as_mut() {
                    prev_state.clone_from_reusing(&inst.state);
                } else {
                    inst.previous_state = Some(inst.state.clone());
                }
                clone_rights_reusing(&mut inst.rights, &existing.rights);
                if inst.life.status().run.is_some() {
                    if let Some(grants) = inst.grants.as_mut() {
                        if !grants.reissue(&inst.life, &inst.rights) {
                            inst.grants = None;
                        }
                    } else {
                        inst.grants = InstanceGrants::issue(&inst.life, &inst.rights);
                    }
                }
            }
            return Ok(CommitReceipt {
                app_id,
                revision_id: rev_id,
                undo_available: true,
                compatible_state_slots: compatible_slots,
            });
        }

        let app_id = AppId(allocate_id());
        self.apps.push(AppDefinition {
            id: app_id,
            name: candidate.name,
            title: candidate.title,
            rights: candidate.rights,
            current: next_rev,
            previous: None,
            live_state: candidate.pre_interaction_state,
            previous_state: None,
        });
        Ok(CommitReceipt {
            app_id,
            revision_id: rev_id,
            undo_available: false,
            compatible_state_slots: compatible_slots,
        })
    }

    /// Restore both the previous code revision and its previous state snapshot atomically into
    /// caller-owned `receipt_out`, reusing its string and snapshot buffers for zero steady-state
    /// heap allocations across repeated commit/undo cycles.
    pub fn undo_into(
        &mut self,
        name: &str,
        persist: impl FnOnce(&str, &str, &AppStateSnapshot) -> Result<(), String>,
        receipt_out: &mut UndoReceipt,
    ) -> Result<(), PreviewDiagnostic> {
        let app_idx = self
            .apps
            .iter()
            .position(|a| a.name == name)
            .ok_or_else(|| compose_app_not_found_err(name))?;
        {
            let app = &self.apps[app_idx];
            let (prev_rev, prev_state) = match (app.previous.as_ref(), app.previous_state.as_ref())
            {
                (Some(rev), Some(state)) => (rev, state),
                _ => return Err(no_previous_revision_err(name)),
            };
            persist(&app.name, &prev_rev.code, prev_state).map_err(PreviewDiagnostic::commit)?;
        }

        let app = &mut self.apps[app_idx];
        core::mem::swap(&mut app.current, app.previous.as_mut().unwrap());
        core::mem::swap(&mut app.live_state, app.previous_state.as_mut().unwrap());

        let app_id = app.id;
        for inst in self.instances.iter_mut().filter(|i| i.app_id == app_id) {
            if let (Some(inst_prev_rev), Some(inst_prev_state)) = (
                inst.previous_revision.as_mut(),
                inst.previous_state.as_mut(),
            ) {
                core::mem::swap(&mut inst.current_revision, inst_prev_rev);
                core::mem::swap(&mut inst.state, inst_prev_state);
            } else {
                inst.current_revision.clone_from_reusing(&app.current);
                inst.state.clone_from_reusing(&app.live_state);
            }
        }

        receipt_out.app_id = app_id;
        receipt_out.restored_revision = app.current.id;
        receipt_out.restored_code.clear();
        receipt_out.restored_code.push_str(&app.current.code);
        receipt_out
            .restored_state
            .clone_from_reusing(&app.live_state);
        Ok(())
    }

    /// Restore both the previous code revision and its previous state snapshot atomically.
    pub fn undo(
        &mut self,
        name: &str,
        persist: impl FnOnce(&str, &str, &AppStateSnapshot) -> Result<(), String>,
    ) -> Result<UndoReceipt, PreviewDiagnostic> {
        let mut receipt = UndoReceipt {
            app_id: AppId(0),
            restored_revision: RevisionId(0),
            restored_code: String::new(),
            restored_state: AppStateSnapshot::new(0),
        };
        self.undo_into(name, persist, &mut receipt)?;
        Ok(receipt)
    }

    pub fn remove_app(&mut self, name: &str) -> bool {
        let Some(pos) = self.apps.iter().position(|a| a.name == name) else {
            return false;
        };
        let app_id = self.apps.remove(pos).id;
        for inst in self.instances.iter_mut().filter(|i| i.app_id == app_id) {
            inst.clear_timers();
            inst.life.stop();
            inst.grants = None;
        }
        self.instances.retain(|i| i.app_id != app_id);
        true
    }

    /// Spawn a running instance cleanly distinguished by immutable `InstanceId` /
    /// `SurfaceId` even when multiple instances share the exact same window title.
    pub fn spawn_instance(
        &mut self,
        name: &str,
        title_override: Option<&str>,
        open_surface: bool,
    ) -> Result<Status, PreviewDiagnostic> {
        Self::spawn_instance_from(
            &self.apps,
            &mut self.instances,
            name,
            title_override,
            open_surface,
        )
    }

    fn spawn_instance_from(
        apps: &[AppDefinition],
        instances: &mut Vec<RunningAppInstance>,
        name: &str,
        title_override: Option<&str>,
        open_surface: bool,
    ) -> Result<Status, PreviewDiagnostic> {
        let app = apps
            .iter()
            .find(|a| a.name == name)
            .ok_or_else(|| compose_app_not_found_err(name))?;
        let title = match title_override.map(str::trim).filter(|t| !t.is_empty()) {
            Some(override_str) => String::from(override_str),
            None => app.title.clone(),
        };
        let mut life = Lifecycle::register();
        life.start();
        if open_surface {
            life.attach();
        }
        let grants = InstanceGrants::issue(&life, &app.rights);
        let status = life.status();
        instances.push(RunningAppInstance {
            app_id: app.id,
            title,
            life,
            rights: app.rights.clone(),
            grants,
            current_revision: app.current.clone(),
            previous_revision: None,
            state: app.live_state.clone(),
            previous_state: None,
            timers: Vec::new(),
        });
        Ok(status)
    }

    pub fn open_surface(&mut self, instance: InstanceId) -> Result<SurfaceId, PreviewDiagnostic> {
        let inst = self
            .instances
            .iter_mut()
            .find(|i| i.instance_id() == Some(instance))
            .ok_or_else(|| PreviewDiagnostic::commit("unknown or stopped app instance"))?;
        let surface = SurfaceId(inst.life.attach());
        Ok(surface)
    }

    pub fn close_surface(
        &mut self,
        instance: InstanceId,
        surface: SurfaceId,
    ) -> Result<(), PreviewDiagnostic> {
        let inst = self
            .instances
            .iter_mut()
            .find(|i| i.instance_id() == Some(instance))
            .ok_or_else(|| PreviewDiagnostic::commit("unknown or stopped app instance"))?;
        inst.life
            .status()
            .validate(Command::Close {
                run: instance.0,
                surface: surface.0,
            })
            .map_err(PreviewDiagnostic::commit)?;
        inst.life.detach();
        inst.clear_timers();
        Ok(())
    }

    pub fn stop_instance(&mut self, instance: InstanceId) -> Result<(), PreviewDiagnostic> {
        let inst = self
            .instances
            .iter_mut()
            .find(|i| i.instance_id() == Some(instance))
            .ok_or_else(|| PreviewDiagnostic::commit("unknown or stopped app instance"))?;
        inst.clear_timers();
        inst.life.stop();
        inst.grants = None;
        Ok(())
    }

    /// Invoke a control strictly by immutable `(InstanceId, SurfaceId)`, never by title.
    pub fn invoke_instance(
        &mut self,
        req: InstanceControlInvoke<'_>,
        evaluator: &mut dyn AppEvaluator,
        telemetry: &dyn LiveTelemetry,
        action_sink: Option<&mut dyn LiveActionSink>,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        Self::invoke_instance_in(&mut self.instances, req, evaluator, telemetry, action_sink)
    }

    fn invoke_instance_in(
        instances: &mut [RunningAppInstance],
        req: InstanceControlInvoke<'_>,
        evaluator: &mut dyn AppEvaluator,
        telemetry: &dyn LiveTelemetry,
        action_sink: Option<&mut dyn LiveActionSink>,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let inst = instances
            .iter_mut()
            .find(|i| i.instance_id() == Some(req.instance))
            .ok_or_else(|| PreviewDiagnostic::commit("retired run or surface"))?;
        inst.life
            .status()
            .validate(Command::Invoke {
                run: req.instance.0,
                surface: req.surface.0,
                control: req.control,
                input: req.input,
            })
            .map_err(PreviewDiagnostic::commit)?;
        let grants = inst
            .grants
            .as_ref()
            .ok_or_else(|| PreviewDiagnostic::rights("instance grants revoked"))?;
        let mut host = LiveInstanceHost {
            now_ms: req.now_ms,
            life: &inst.life,
            rights: &inst.rights,
            grants,
            timers: &mut inst.timers,
            telemetry,
            action_sink,
        };
        evaluator.bind_revision(inst.app_id, inst.current_revision.id);
        let outcome = (|| {
            let frame = evaluator.invoke_control(
                &inst.current_revision.code,
                req.control,
                req.input,
                &mut inst.state,
                &mut host,
            )?;
            let post =
                evaluator.eval_frame(&inst.current_revision.code, &mut inst.state, &mut host)?;
            Ok(if post.node_count > 0 { post } else { frame })
        })();
        evaluator.unbind_revision();
        outcome
    }

    /// Renders a running instance's thin view using its bound `(AppId, RevisionId)` and
    /// live shared [`AppStateSnapshot`].
    pub fn render_instance(
        &mut self,
        instance: InstanceId,
        now_ms: u64,
        evaluator: &mut dyn AppEvaluator,
        telemetry: &dyn LiveTelemetry,
        action_sink: Option<&mut dyn LiveActionSink>,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let inst = self
            .instances
            .iter_mut()
            .find(|i| i.instance_id() == Some(instance))
            .ok_or_else(|| PreviewDiagnostic::commit("unknown or stopped app instance"))?;
        let grants = inst
            .grants
            .as_ref()
            .ok_or_else(|| PreviewDiagnostic::rights("instance grants revoked"))?;
        let mut host = LiveInstanceHost {
            now_ms,
            life: &inst.life,
            rights: &inst.rights,
            grants,
            timers: &mut inst.timers,
            telemetry,
            action_sink,
        };
        evaluator.bind_revision(inst.app_id, inst.current_revision.id);
        let res = evaluator.eval_frame(&inst.current_revision.code, &mut inst.state, &mut host);
        evaluator.unbind_revision();
        res
    }

    /// Runs a side-effect-free preview of a named action handler and view against an
    /// isolated clone of `instance`'s state and [`PreviewServices`]. Live instance state
    /// and timers are never mutated.
    pub fn preview_instance_action(
        &self,
        instance: InstanceId,
        handler: &str,
        arg: Option<&str>,
        evaluator: &mut dyn AppEvaluator,
        services: &mut PreviewServices,
    ) -> Result<(StateValue, EvaluatedFrame), PreviewDiagnostic> {
        let inst = self
            .instances
            .iter()
            .find(|i| i.instance_id() == Some(instance))
            .ok_or_else(|| PreviewDiagnostic::commit("unknown or stopped app instance"))?;
        let mut isolated_state = inst.state.clone();
        services.set_rights_ref(&inst.rights);
        evaluator.bind_revision(inst.app_id, inst.current_revision.id);
        let outcome = (|| {
            let ret = evaluator.invoke_action_handler(
                &inst.current_revision.code,
                handler,
                arg,
                &mut isolated_state,
                services,
            )?;
            let frame =
                evaluator.eval_frame(&inst.current_revision.code, &mut isolated_state, services)?;
            Ok((ret, frame))
        })();
        evaluator.unbind_revision();
        services.teardown();
        debug_assert_eq!(services.active_timer_count(), 0);
        outcome
    }

    /// Publish an action by stable `ActionId` for invocation by launcher, chat, or generated apps.
    pub fn publish_action(
        &mut self,
        key: &str,
        title: &str,
        target: AppActionTarget,
        tasks: &mut TaskRegistry,
    ) -> Result<ActionId, PreviewDiagnostic> {
        let key = key.trim();
        let title = title.trim();
        if key.is_empty() || key.len() > 64 || title.is_empty() || title.len() > 64 {
            return Err(PreviewDiagnostic::commit(
                "action key and title must be 1..=64 characters",
            ));
        }
        if let AppActionTarget::TaskSampler {
            ref task_name,
            ref source,
            share_sampler,
            ..
        } = target
        {
            Program::parse(source).map_err(PreviewDiagnostic::parse)?;
            let task_action_id = tasks
                .publish_action(key, title, task_name, source, share_sampler)
                .map_err(PreviewDiagnostic::commit)?;
            if let Some(existing) = self.actions.iter_mut().find(|a| a.key == key) {
                existing.title.clear();
                existing.title.push_str(title);
                existing.target = target;
                return Ok(existing.id);
            }
            self.actions.push(DeclaredAppAction {
                id: task_action_id,
                key: String::from(key),
                title: String::from(title),
                target,
            });
            return Ok(task_action_id);
        }

        if let Some(existing) = self.actions.iter_mut().find(|a| a.key == key) {
            existing.title.clear();
            existing.title.push_str(title);
            existing.target = target;
            return Ok(existing.id);
        }
        let id = ActionId(allocate_id());
        self.actions.push(DeclaredAppAction {
            id,
            key: String::from(key),
            title: String::from(title),
            target,
        });
        Ok(id)
    }

    /// Invoke any declared action by stable `ActionId`. Task actions reuse an existing
    /// running sampler instead of spawning duplicate samplers across callers.
    pub fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        env: ActionInvokeEnv<'_>,
        save_task: impl FnOnce(&str) -> TaskResult<()>,
    ) -> Result<ActionDispatchResult, PreviewDiagnostic> {
        let action = self
            .actions
            .iter()
            .find(|a| a.id == id)
            .ok_or_else(|| PreviewDiagnostic::commit("unknown action id"))?;
        match &action.target {
            AppActionTarget::TaskSampler { open_surface, .. } => {
                let launch = env
                    .tasks
                    .invoke_action(id, caller, *open_surface, env.now_ms, save_task)
                    .map_err(PreviewDiagnostic::commit)?;
                Ok(ActionDispatchResult::Task(launch))
            }
            AppActionTarget::OpenApp {
                app_name,
                singleton,
                open_surface,
            } => {
                let app_id = self
                    .apps
                    .iter()
                    .find(|a| a.name == *app_name)
                    .ok_or_else(|| compose_app_not_found_err(app_name))?
                    .id;
                if *singleton
                    && let Some(idx) = self.instances.iter().position(|i| i.app_id == app_id)
                {
                    if *open_surface {
                        self.instances[idx].life.attach();
                    }
                    let status = self.instances[idx].life.status();
                    return Ok(ActionDispatchResult::AppInstance {
                        action_id: id,
                        caller,
                        handle: status.handle,
                        instance: status.instance_id().unwrap(),
                        surface: status.surface_id(),
                        reused_instance: true,
                    });
                }
                let status = Self::spawn_instance_from(
                    &self.apps,
                    &mut self.instances,
                    app_name,
                    None,
                    *open_surface,
                )?;
                Ok(ActionDispatchResult::AppInstance {
                    action_id: id,
                    caller,
                    handle: status.handle,
                    instance: status.instance_id().unwrap(),
                    surface: status.surface_id(),
                    reused_instance: false,
                })
            }
            AppActionTarget::InvokeAppControl {
                app_name,
                instance,
                control,
                input,
            } => {
                let target_inst = if let Some(inst_id) = instance {
                    *inst_id
                } else {
                    let app_id = self
                        .apps
                        .iter()
                        .find(|a| a.name == *app_name)
                        .ok_or_else(|| compose_app_not_found_err(app_name))?
                        .id;
                    self.instances
                        .iter()
                        .find(|i| i.app_id == app_id)
                        .and_then(RunningAppInstance::instance_id)
                        .ok_or_else(|| PreviewDiagnostic::commit("no running app instance"))?
                };
                let surface = self
                    .instances
                    .iter()
                    .find(|i| i.instance_id() == Some(target_inst))
                    .and_then(RunningAppInstance::surface_id)
                    .ok_or_else(|| PreviewDiagnostic::commit("instance has no attached surface"))?;
                let frame = Self::invoke_instance_in(
                    &mut self.instances,
                    InstanceControlInvoke {
                        instance: target_inst,
                        surface,
                        control,
                        input: input.as_deref(),
                        now_ms: env.now_ms,
                    },
                    env.evaluator,
                    env.telemetry,
                    None,
                )?;
                Ok(ActionDispatchResult::AppControl {
                    action_id: id,
                    caller,
                    instance: target_inst,
                    surface,
                    frame,
                })
            }
            AppActionTarget::ScriptAction {
                app_name,
                instance,
                handler,
                arg,
            } => {
                let target_inst = if let Some(inst_id) = instance {
                    *inst_id
                } else {
                    let app_id = self
                        .apps
                        .iter()
                        .find(|a| a.name == *app_name)
                        .ok_or_else(|| compose_app_not_found_err(app_name))?
                        .id;
                    self.instances
                        .iter()
                        .find(|i| i.app_id == app_id)
                        .and_then(RunningAppInstance::instance_id)
                        .ok_or_else(|| PreviewDiagnostic::commit("no running app instance"))?
                };
                let inst = self
                    .instances
                    .iter_mut()
                    .find(|i| i.instance_id() == Some(target_inst))
                    .ok_or_else(|| PreviewDiagnostic::commit("unknown or stopped app instance"))?;
                let grants = inst
                    .grants
                    .as_ref()
                    .ok_or_else(|| PreviewDiagnostic::rights("instance grants revoked"))?;
                let mut host = LiveInstanceHost {
                    now_ms: env.now_ms,
                    life: &inst.life,
                    rights: &inst.rights,
                    grants,
                    timers: &mut inst.timers,
                    telemetry: env.telemetry,
                    action_sink: None,
                };
                env.evaluator
                    .bind_revision(inst.app_id, inst.current_revision.id);
                let outcome = (|| {
                    let return_val = env.evaluator.invoke_action_handler(
                        &inst.current_revision.code,
                        handler,
                        arg.as_deref(),
                        &mut inst.state,
                        &mut host,
                    )?;
                    let frame = env.evaluator.eval_frame(
                        &inst.current_revision.code,
                        &mut inst.state,
                        &mut host,
                    )?;
                    Ok((return_val, frame))
                })();
                env.evaluator.unbind_revision();
                let (return_val, frame) = outcome?;
                Ok(ActionDispatchResult::ScriptAction {
                    action_id: id,
                    caller,
                    instance: target_inst,
                    return_val,
                    frame,
                })
            }
        }
    }
}
