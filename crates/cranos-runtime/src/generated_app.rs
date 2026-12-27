#![forbid(unsafe_code)]
//! Sandboxed generated-app registry, capability grants, staged preview, and
//! atomic code+state commit and rollback.

use crate::builder::BuildBackend;
use crate::lifecycle::{
    ActionId, Command, Grant, InstanceId, Lifecycle, Status, SurfaceId, allocate_id,
};
use crate::tasks::{
    ActionCaller, ActionLaunch, Program, Registry as TaskRegistry, Result as TaskResult, Sensor,
};
use alloc::{collections::BTreeSet, string::String, vec::Vec};
use core::cell::Cell;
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

/// Machine-readable failure classification attached to structured repair diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticCode {
    ParseSyntax,
    UnknownControl,
    PermissionDenied,
    AmbientAuthorityDenied,
    ResourceLimitExceeded,
    RuntimeFault,
    InvalidPlacedSemantics,
    InteractionFailed,
    EmptyQueryOutput,
    IncompatibleStateSchema,
    CommitPersistFailed,
    RepairBudgetExhausted,
}

impl DiagnosticCode {
    /// Returns a stable snake_case identifier for tooling and logs.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ParseSyntax => "parse_syntax",
            Self::UnknownControl => "unknown_control",
            Self::PermissionDenied => "permission_denied",
            Self::AmbientAuthorityDenied => "ambient_authority_denied",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
            Self::RuntimeFault => "runtime_fault",
            Self::InvalidPlacedSemantics => "invalid_placed_semantics",
            Self::InteractionFailed => "interaction_failed",
            Self::EmptyQueryOutput => "empty_query_output",
            Self::IncompatibleStateSchema => "incompatible_state_schema",
            Self::CommitPersistFailed => "commit_persist_failed",
            Self::RepairBudgetExhausted => "repair_budget_exhausted",
        }
    }
}

/// Structured diagnostic returned to a caller or bounded repair loop after a failed staging attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateDiagnostic {
    pub phase: DiagnosticPhase,
    pub code: DiagnosticCode,
    pub control: Option<String>,
    pub message: String,
    pub repair_hint: &'static str,
    pub attempt: u8,
    pub max_attempts: u8,
}

impl CandidateDiagnostic {
    /// Number of remaining repair attempts after this failure.
    pub const fn remaining_attempts(&self) -> u8 {
        self.max_attempts.saturating_sub(self.attempt)
    }

    /// Returns `true` when another repair attempt is permitted within the bound.
    pub const fn can_retry(&self) -> bool {
        self.attempt < self.max_attempts
    }
}

/// Result returned when a candidate passes staging within the bounded repair budget.
#[derive(Clone, Debug, PartialEq)]
pub struct BoundedRepairSuccess {
    pub verified: VerifiedCandidate,
    pub attempts_used: u8,
    pub max_attempts: u8,
    pub prior_failures: Vec<CandidateDiagnostic>,
}

/// Result returned when all bounded repair attempts fail or repair stops early.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundedRepairFailure {
    pub code: DiagnosticCode,
    pub attempts_used: u8,
    pub max_attempts: u8,
    pub diagnostics: Vec<CandidateDiagnostic>,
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

    /// Maps this diagnostic onto a stable machine-readable [`DiagnosticCode`].
    pub fn classify_code(&self) -> DiagnosticCode {
        let msg = self.message.as_str();
        if msg.contains("[resource_limit]")
            || msg.contains("step limit")
            || msg.contains("recursion depth")
            || msg.contains("nesting depth")
        {
            return DiagnosticCode::ResourceLimitExceeded;
        }
        if msg.contains("placed semantics") || msg.contains("degenerate bounds") {
            return DiagnosticCode::InvalidPlacedSemantics;
        }
        if msg.contains("incompatible state schema") {
            return DiagnosticCode::IncompatibleStateSchema;
        }
        match self.phase {
            DiagnosticPhase::Parse => DiagnosticCode::ParseSyntax,
            DiagnosticPhase::Controls => DiagnosticCode::UnknownControl,
            DiagnosticPhase::Rights => {
                if msg.contains("ambient") || msg.contains("[hosted:effect]") {
                    DiagnosticCode::AmbientAuthorityDenied
                } else {
                    DiagnosticCode::PermissionDenied
                }
            }
            DiagnosticPhase::FirstFrame => DiagnosticCode::RuntimeFault,
            DiagnosticPhase::Interaction => DiagnosticCode::InteractionFailed,
            DiagnosticPhase::Query => DiagnosticCode::EmptyQueryOutput,
            DiagnosticPhase::Commit => DiagnosticCode::CommitPersistFailed,
        }
    }

    /// Returns a concise, deterministic repair hint for a bounded repair attempt.
    pub fn repair_hint(&self) -> &'static str {
        match self.classify_code() {
            DiagnosticCode::ParseSyntax => "fix CranScript syntax before retrying staging",
            DiagnosticCode::UnknownControl => "use only supported Compose UI constructors",
            DiagnosticCode::PermissionDenied => {
                "request explicit capability grant or remove ungranted effect"
            }
            DiagnosticCode::AmbientAuthorityDenied => {
                "remove ambient hardware/storage calls; use explicit hosted effects"
            }
            DiagnosticCode::ResourceLimitExceeded => {
                "bound loops, recursion depth, and string/list growth within limits"
            }
            DiagnosticCode::RuntimeFault => {
                "fix runtime error in App() before emitting first frame"
            }
            DiagnosticCode::InvalidPlacedSemantics => {
                "ensure every emitted control has finite positive layout bounds"
            }
            DiagnosticCode::InteractionFailed => {
                "fix the failing interactive handler or missing control binding"
            }
            DiagnosticCode::EmptyQueryOutput => {
                "emit at least one UI node or query output during preview"
            }
            DiagnosticCode::IncompatibleStateSchema => {
                "preserve existing state schema version or supply a compatible migration"
            }
            DiagnosticCode::CommitPersistFailed => {
                "check persistence failure before retrying commit"
            }
            DiagnosticCode::RepairBudgetExhausted => {
                "repair attempt budget exhausted; aborting without modifying live state"
            }
        }
    }

    /// Converts this diagnostic into a structured [`CandidateDiagnostic`] for attempt `attempt / max_attempts`.
    pub fn into_candidate_diagnostic(self, attempt: u8, max_attempts: u8) -> CandidateDiagnostic {
        let code = self.classify_code();
        let repair_hint = self.repair_hint();
        CandidateDiagnostic {
            phase: self.phase,
            code,
            control: self.control,
            message: self.message,
            repair_hint,
            attempt,
            max_attempts,
        }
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

/// Snapshot of optional hardware sensor telemetry mirroring kernel `power::PowerSnapshot`.
/// Missing readings remain `None` and are never replaced with an invented `0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OptionalTelemetrySample {
    pub cpu_c: Option<u32>,
    pub gpu_c: Option<u32>,
    pub cpu_fan_pct: Option<u32>,
    pub gpu_fan_pct: Option<u32>,
    pub cpu_w: Option<u32>,
    pub cpu_mhz: Option<u32>,
}

impl OptionalTelemetrySample {
    /// Builds an optional telemetry sample from raw kernel `PowerSnapshot` fields.
    /// Zero clock frequency (`pstate_mhz == 0`) maps to `None`, matching kernel `tasks::sensor`.
    pub const fn from_raw_power(
        temp_c: Option<u8>,
        gpu_temp_c: Option<u8>,
        fan_duty: Option<u8>,
        gpu_fan_duty: Option<u8>,
        cpu_w: Option<u32>,
        pstate_mhz: u32,
    ) -> Self {
        Self {
            cpu_c: match temp_c {
                Some(v) => Some(v as u32),
                None => None,
            },
            gpu_c: match gpu_temp_c {
                Some(v) => Some(v as u32),
                None => None,
            },
            cpu_fan_pct: match fan_duty {
                Some(d) => Some(((d as u32) * 100) / 255),
                None => None,
            },
            gpu_fan_pct: match gpu_fan_duty {
                Some(d) => Some(((d as u32) * 100) / 255),
                None => None,
            },
            cpu_w,
            cpu_mhz: if pstate_mhz == 0 {
                None
            } else {
                Some(pstate_mhz)
            },
        }
    }

    /// Reads one optional sensor value from this sample without inventing zeroes.
    pub const fn sensor(&self, sensor: Sensor) -> Option<u32> {
        match sensor {
            Sensor::Cpu => self.cpu_c,
            Sensor::Gpu => self.gpu_c,
            Sensor::CpuFan => self.cpu_fan_pct,
            Sensor::GpuFan => self.gpu_fan_pct,
            Sensor::Power => self.cpu_w,
            Sensor::Clock => self.cpu_mhz,
        }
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
    /// Constructs a [`RecordedTelemetry`] frame from an [`OptionalTelemetrySample`].
    pub fn from_sample(sample: OptionalTelemetrySample) -> Self {
        let mut out = Self::default();
        out.apply_sample(sample);
        out
    }

    /// Applies every optional reading in `sample` into this telemetry frame, preserving `None`.
    pub fn apply_sample(&mut self, sample: OptionalTelemetrySample) {
        self.set_sensor(Sensor::Cpu, sample.cpu_c);
        self.set_sensor(Sensor::Gpu, sample.gpu_c);
        self.set_sensor(Sensor::CpuFan, sample.cpu_fan_pct);
        self.set_sensor(Sensor::GpuFan, sample.gpu_fan_pct);
        self.set_sensor(Sensor::Power, sample.cpu_w);
        self.set_sensor(Sensor::Clock, sample.cpu_mhz);
    }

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

/// Deterministic timestamped stream of recorded optional telemetry driven by [`FakeClock`].
/// Missing samples and readings prior to the first frame remain `None`.
#[derive(Clone, Debug, Default)]
pub struct RecordedTelemetryTimeline {
    frames: Vec<(u64, RecordedTelemetry)>,
    current_ms: Cell<u64>,
}

impl RecordedTelemetryTimeline {
    /// Creates an empty timeline positioned at `0 ms`.
    pub const fn new() -> Self {
        Self {
            frames: Vec::new(),
            current_ms: Cell::new(0),
        }
    }

    /// Inserts or replaces the recorded telemetry frame active starting at `at_ms`.
    pub fn push_frame(&mut self, at_ms: u64, frame: RecordedTelemetry) {
        if let Some((_, existing)) = self.frames.iter_mut().find(|(t, _)| *t == at_ms) {
            *existing = frame;
        } else {
            let pos = self.frames.partition_point(|(t, _)| *t < at_ms);
            self.frames.insert(pos, (at_ms, frame));
        }
    }

    /// Inserts a timestamped [`OptionalTelemetrySample`] frame into the timeline.
    pub fn push_sample(&mut self, at_ms: u64, sample: OptionalTelemetrySample) {
        self.push_frame(at_ms, RecordedTelemetry::from_sample(sample));
    }

    /// Synchronizes the timeline reader with a [`FakeClock`] timestamp.
    pub fn set_clock(&self, clock: FakeClock) {
        self.current_ms.set(clock.now_ms);
    }

    /// Synchronizes the timeline reader with an explicit timestamp in milliseconds.
    pub fn set_time_ms(&self, now_ms: u64) {
        self.current_ms.set(now_ms);
    }

    /// Returns the active telemetry frame at `now_ms`, or `None` if no frame has occurred yet.
    pub fn frame_at(&self, now_ms: u64) -> Option<&RecordedTelemetry> {
        let idx = self.frames.partition_point(|(t, _)| *t <= now_ms);
        if idx == 0 {
            None
        } else {
            Some(&self.frames[idx - 1].1)
        }
    }
}

impl LiveTelemetry for RecordedTelemetryTimeline {
    fn sensor(&self, sensor: Sensor) -> Option<u32> {
        self.frame_at(self.current_ms.get())
            .and_then(|f| f.sensor(sensor))
    }

    fn task_value(&self, name: &str, field: &str) -> Result<Option<u32>, &'static str> {
        match self.frame_at(self.current_ms.get()) {
            Some(f) => f.task_value(name, field),
            None => Ok(None),
        }
    }
}

#[derive(Clone, Debug)]
struct ScopedTimer {
    id: u64,
    interval_ms: u64,
    next_fire_ms: u64,
    handler: Option<String>,
    arg: Option<String>,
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
    /// Returns the live caller's `InstanceId` when running inside a spawned instance.
    fn caller_instance(&self) -> Option<InstanceId> {
        None
    }
    fn read_sensor(&self, sensor: Sensor) -> Result<Option<u32>, PreviewDiagnostic>;
    fn read_task_value(&self, task: &str, field: &str) -> Result<Option<u32>, PreviewDiagnostic>;
    fn schedule_timer(&mut self, interval_ms: u64) -> Result<u64, PreviewDiagnostic>;
    /// Schedules a periodic timer-driven generated action bound strictly to this run's timer grant.
    fn schedule_periodic_action(
        &mut self,
        interval_ms: u64,
        handler: &str,
        arg: Option<&str>,
    ) -> Result<u64, PreviewDiagnostic> {
        let _ = (handler, arg);
        self.schedule_timer(interval_ms)
    }
    fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
    ) -> Result<(), PreviewDiagnostic>;
    /// Invokes a granted action by `ActionId` with an optional string argument.
    fn invoke_action_with_arg(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        arg: Option<&str>,
    ) -> Result<(), PreviewDiagnostic> {
        let _ = arg;
        self.invoke_action(id, caller)
    }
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
            next_fire_ms: self.clock.now_ms.saturating_add(interval_ms),
            handler: None,
            arg: None,
            grant,
            cancelled: false,
        });
        Ok(id)
    }

    fn schedule_periodic_action(
        &mut self,
        interval_ms: u64,
        handler: &str,
        arg: Option<&str>,
    ) -> Result<u64, PreviewDiagnostic> {
        self.grants.resolve_timer(&self.life)?;
        if interval_ms == 0 {
            return Err(PreviewDiagnostic::rights("timer interval must be positive"));
        }
        if handler.trim().is_empty() {
            return Err(PreviewDiagnostic::first_frame(
                "periodic timer handler cannot be empty",
            ));
        }
        let grant = self
            .life
            .grant(interval_ms)
            .ok_or_else(|| PreviewDiagnostic::rights("timer grant revoked"))?;
        let id = allocate_id();
        self.timers.push(ScopedTimer {
            id,
            interval_ms,
            next_fire_ms: self.clock.now_ms.saturating_add(interval_ms),
            handler: Some(String::from(handler)),
            arg: arg.map(String::from),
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

    /// Invokes a granted action by `ActionId` with an optional string argument.
    fn invoke_action_with_arg(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        arg: Option<&str>,
    ) -> Result<(), PreviewDiagnostic> {
        let _ = arg;
        self.invoke_action(id, caller)
    }
}

struct QueuedActionCall {
    id: ActionId,
    caller: ActionCaller,
    arg: Option<String>,
}

#[derive(Default)]
struct ActionCallQueue {
    calls: Vec<QueuedActionCall>,
}

impl LiveActionSink for ActionCallQueue {
    fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
    ) -> Result<(), PreviewDiagnostic> {
        self.calls.push(QueuedActionCall {
            id,
            caller,
            arg: None,
        });
        Ok(())
    }

    fn invoke_action_with_arg(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        arg: Option<&str>,
    ) -> Result<(), PreviewDiagnostic> {
        self.calls.push(QueuedActionCall {
            id,
            caller,
            arg: arg.map(String::from),
        });
        Ok(())
    }
}

const MAX_ACTION_CALL_DEPTH: usize = 4;

struct RecursiveInvokeCtx<'a, 'b> {
    tasks: &'a mut TaskRegistry,
    evaluator: &'a mut dyn AppEvaluator,
    now_ms: u64,
    telemetry: &'a dyn LiveTelemetry,
    save_task: &'b mut dyn FnMut(&str) -> TaskResult<()>,
    active_stack: [ActionId; MAX_ACTION_CALL_DEPTH],
    active_len: usize,
}

impl RecursiveInvokeCtx<'_, '_> {
    fn contains(&self, id: ActionId) -> bool {
        self.active_stack[..self.active_len].contains(&id)
    }

    fn push(&mut self, id: ActionId) -> Result<(), PreviewDiagnostic> {
        if self.contains(id) {
            return Err(PreviewDiagnostic::interaction(
                None,
                "[resource_limit] cyclic cross-app action invocation detected",
            ));
        }
        if self.active_len >= MAX_ACTION_CALL_DEPTH {
            return Err(PreviewDiagnostic::interaction(
                None,
                "[resource_limit] cross-app action recursion depth exceeded",
            ));
        }
        self.active_stack[self.active_len] = id;
        self.active_len += 1;
        Ok(())
    }

    fn pop(&mut self) {
        self.active_len = self.active_len.saturating_sub(1);
    }
}

/// Host services bound to a real running instance with per-instance `Grant`s.
pub struct LiveInstanceHost<'a, 'b, 's> {
    now_ms: u64,
    life: &'a Lifecycle,
    rights: &'a AppRights,
    grants: &'a InstanceGrants,
    timers: &'a mut Vec<ScopedTimer>,
    telemetry: &'a dyn LiveTelemetry,
    action_sink: Option<&'b mut (dyn LiveActionSink + 's)>,
}

impl AppHost for LiveInstanceHost<'_, '_, '_> {
    fn now_ms(&self) -> u64 {
        self.now_ms
    }

    fn rights(&self) -> &AppRights {
        self.rights
    }

    fn caller_instance(&self) -> Option<InstanceId> {
        self.life.status().instance_id()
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
            next_fire_ms: self.now_ms.saturating_add(interval_ms),
            handler: None,
            arg: None,
            grant,
            cancelled: false,
        });
        Ok(id)
    }

    fn schedule_periodic_action(
        &mut self,
        interval_ms: u64,
        handler: &str,
        arg: Option<&str>,
    ) -> Result<u64, PreviewDiagnostic> {
        self.grants.resolve_timer(self.life)?;
        if interval_ms == 0 {
            return Err(PreviewDiagnostic::rights("timer interval must be positive"));
        }
        if handler.trim().is_empty() {
            return Err(PreviewDiagnostic::first_frame(
                "periodic timer handler cannot be empty",
            ));
        }
        // Deduplicate an identical active periodic timer on this run so 60 Hz view frames
        // never duplicate periodic action subscriptions.
        if let Some(existing) = self.timers.iter().find(|t| {
            !t.cancelled
                && self.life.resolve(t.grant).is_some()
                && t.interval_ms == interval_ms
                && t.handler.as_deref() == Some(handler)
                && t.arg.as_deref() == arg
        }) {
            return Ok(existing.id);
        }
        let grant = self
            .life
            .grant(interval_ms)
            .ok_or_else(|| PreviewDiagnostic::rights("timer grant revoked"))?;
        let id = allocate_id();
        self.timers.push(ScopedTimer {
            id,
            interval_ms,
            next_fire_ms: self.now_ms.saturating_add(interval_ms),
            handler: Some(String::from(handler)),
            arg: arg.map(String::from),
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
        self.invoke_action_with_arg(id, caller, None)
    }

    fn invoke_action_with_arg(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        arg: Option<&str>,
    ) -> Result<(), PreviewDiagnostic> {
        let verified = self.grants.resolve_action(self.life, id)?;
        if let Some(sink) = self.action_sink.as_deref_mut() {
            sink.invoke_action_with_arg(verified, caller, arg)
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

/// Semantic role of a placed UI node inspected during staged candidate verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SemanticRole {
    Container,
    Text,
    Button,
    TextField,
    Slider,
    Switch,
    Checkbox,
    Canvas,
    List,
}

impl SemanticRole {
    /// Returns `true` for roles representing interactive controls that must have positive hit bounds.
    pub const fn is_interactive(self) -> bool {
        matches!(
            self,
            Self::Button | Self::TextField | Self::Slider | Self::Switch | Self::Checkbox
        )
    }
}

/// Finite layout rectangle recorded for placed-semantics verification.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SemanticRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl SemanticRect {
    /// Creates a placed layout rectangle.
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Returns `true` when all coordinates are finite and width and height are strictly positive.
    pub fn is_valid_placed(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
            && self.width > 0.0
            && self.height > 0.0
    }
}

/// Placed semantic node mirroring Cranpose testing semantics for host-side verification.
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedSemanticNode {
    pub id: u64,
    pub role: SemanticRole,
    pub label: String,
    pub bounds: SemanticRect,
    pub clickable: bool,
    pub value_text: Option<String>,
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

    /// Returns placed semantics captured from the most recent `eval_frame` call.
    fn placed_semantics(&self) -> &[PlacedSemanticNode] {
        &[]
    }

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

    /// Evaluates a pure numeric leaf function with scalar `i64` arguments and zero live side effects.
    fn invoke_leaf_function(
        &mut self,
        _code: &str,
        function_name: &str,
        _args: &[i64],
    ) -> Result<i64, PreviewDiagnostic> {
        let mut msg = String::with_capacity(32 + function_name.len());
        msg.push_str("unsupported leaf function '");
        msg.push_str(function_name);
        msg.push('\'');
        Err(PreviewDiagnostic::interaction(
            Some(String::from(function_name)),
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
    pub placed_semantics: Vec<PlacedSemanticNode>,
    pub timers_cancelled: usize,
    pub staged_writes: usize,
}

impl PreviewReport {
    /// Finds a placed semantic node by exact label or case-insensitive match.
    pub fn find_semantic(&self, label: &str) -> Option<&PlacedSemanticNode> {
        self.placed_semantics
            .iter()
            .find(|n| n.label == label || n.label.eq_ignore_ascii_case(label))
    }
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

    /// Returns `(timer_id, interval_ms, handler_name)` for all active periodic action timers on this run.
    pub fn active_periodic_timers(&self) -> Vec<(u64, u64, String)> {
        let mut out = Vec::new();
        for t in &self.timers {
            if !t.cancelled
                && self.life.resolve(t.grant).is_some()
                && let Some(ref handler) = t.handler
            {
                out.push((t.id, t.interval_ms, handler.clone()));
            }
        }
        out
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
    PeriodicSampler {
        app_name: String,
        handler: String,
        arg: Option<String>,
        interval_ms: u64,
        open_surface: bool,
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
    PeriodicSampler {
        action_id: ActionId,
        caller: ActionCaller,
        instance: InstanceId,
        surface: Option<SurfaceId>,
        timer_id: u64,
        reused_sampler: bool,
        active_samplers: usize,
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

/// Maximum number of recorded baseline `(args, output)` samples kept per pure leaf function.
pub const MAX_LEAF_SAMPLES: usize = 64;

/// Maximum scalar integer arguments supported by the Ring-3 System V leaf ABI (`rdi..rcx`).
pub const MAX_LEAF_ARGS: usize = 4;

/// Maximum static ELF64 byte length permitted for a Ring-3 pure leaf artifact.
pub const MAX_LEAF_ELF_BYTES: usize = 128 * 1024;

/// Active execution backend for a generated app's pure leaf computation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafBackendKind {
    CranScript,
    CompiledLeaf,
}

impl LeafBackendKind {
    /// Returns the stable machine-readable backend identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CranScript => "cranscript",
            Self::CompiledLeaf => "compiled_leaf",
        }
    }
}

/// Deterministic recorded `(args, expected)` baseline sample captured from CranScript.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafSample {
    pub args: [i64; MAX_LEAF_ARGS],
    pub arg_count: u8,
    pub expected: i64,
}

impl LeafSample {
    /// Builds a validated leaf sample for up to [`MAX_LEAF_ARGS`] scalar arguments.
    pub fn new(args: &[i64], expected: i64) -> Result<Self, PreviewDiagnostic> {
        if args.len() > MAX_LEAF_ARGS {
            return Err(PreviewDiagnostic::interaction(
                None,
                "pure leaf function accepts at most 4 scalar arguments",
            ));
        }
        let mut packed = [0i64; MAX_LEAF_ARGS];
        packed[..args.len()].copy_from_slice(args);
        Ok(Self {
            args: packed,
            arg_count: args.len() as u8,
            expected,
        })
    }

    /// Returns the active argument slice recorded for this sample.
    pub fn arg_slice(&self) -> &[i64] {
        &self.args[..usize::from(self.arg_count).min(MAX_LEAF_ARGS)]
    }

    /// Returns the raw 4-register System V Ring-3 argument vector (`rdi, rsi, rdx, rcx`).
    pub fn raw_u64_args(&self) -> [u64; MAX_LEAF_ARGS] {
        [
            self.args[0] as u64,
            self.args[1] as u64,
            self.args[2] as u64,
            self.args[3] as u64,
        ]
    }
}

/// Execution failure reported by a Ring-3 leaf sandbox runner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeafExecError {
    Fault { vector: u8, message: String },
    Timeout,
    InvalidAbi(String),
    ElfRejected(String),
}

impl fmt::Display for LeafExecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fault { vector, message } => {
                write!(f, "ring-3 fault vector {vector:#x}: {message}")
            }
            Self::Timeout => f.write_str("ring-3 leaf execution timed out"),
            Self::InvalidAbi(msg) => write!(f, "invalid leaf ABI: {msg}"),
            Self::ElfRejected(msg) => write!(f, "ELF rejected: {msg}"),
        }
    }
}

/// Execution boundary targeting CranOS's small Ring-3 `W^X` sandbox for pure leaf functions.
///
/// Only scalar arguments (`a0..a3`) and a scalar return value cross this boundary; Rust closures
/// and Cranpose composition internals remain strictly inside their owning process.
pub trait LeafSandboxRunner {
    /// Validates ELF structure and `W^X` / address-space bounds before executing any sample.
    fn validate_elf(&self, elf: &[u8]) -> Result<(), LeafExecError>;

    /// Executes a validated static ELF64 pure leaf with `args` in Ring 3 and returns `rax`.
    fn run_leaf(&mut self, elf: &[u8], args: [u64; MAX_LEAF_ARGS]) -> Result<u64, LeafExecError>;
}

/// Durable parity receipt returned when a compiled Rust leaf matches 100% of recorded samples.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafParityReceipt {
    pub app_name: String,
    pub function_name: String,
    pub build_backend: BuildBackend,
    pub artifact_sha256: [u8; 32],
    pub elf_bytes: usize,
    pub samples_verified: usize,
    pub parity_passed: bool,
    pub active_backend: LeafBackendKind,
}

/// Fail-closed diagnostic returned whenever a candidate leaf backend cannot be promoted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LeafParityMismatch {
    AppNotFound(String),
    NotPureLeaf(String),
    EmptySamples,
    ElfTooLarge {
        bytes: usize,
        max: usize,
    },
    InvalidElf(String),
    SandboxFault {
        sample_index: usize,
        args: [i64; MAX_LEAF_ARGS],
        error: LeafExecError,
    },
    OutputMismatch {
        sample_index: usize,
        args: [i64; MAX_LEAF_ARGS],
        expected: i64,
        actual: i64,
    },
}

impl LeafParityMismatch {
    /// Returns a stable machine-readable error code for structured diagnostics.
    pub const fn code(&self) -> &'static str {
        match self {
            Self::AppNotFound(_) => "app_not_found",
            Self::NotPureLeaf(_) => "not_pure_leaf",
            Self::EmptySamples => "empty_samples",
            Self::ElfTooLarge { .. } => "elf_too_large",
            Self::InvalidElf(_) => "invalid_elf",
            Self::SandboxFault { .. } => "sandbox_fault",
            Self::OutputMismatch { .. } => "output_mismatch",
        }
    }
}

impl fmt::Display for LeafParityMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AppNotFound(name) => write!(f, "compose app '{name}' not found"),
            Self::NotPureLeaf(reason) => write!(f, "not a pure leaf function: {reason}"),
            Self::EmptySamples => {
                f.write_str("cannot switch backend without at least one recorded baseline sample")
            }
            Self::ElfTooLarge { bytes, max } => {
                write!(f, "leaf ELF ({bytes} bytes) exceeds limit ({max} bytes)")
            }
            Self::InvalidElf(msg) => write!(f, "invalid leaf ELF: {msg}"),
            Self::SandboxFault {
                sample_index,
                error,
                ..
            } => write!(f, "sandbox fault on sample #{sample_index}: {error}"),
            Self::OutputMismatch {
                sample_index,
                expected,
                actual,
                ..
            } => write!(
                f,
                "parity mismatch on sample #{sample_index}: expected {expected}, got {actual}"
            ),
        }
    }
}

/// Snapshot of a generated app's pure-leaf backend state and verification metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafBackendStatus {
    pub active_backend: LeafBackendKind,
    pub recorded_samples: usize,
    pub promoted_backend: Option<BuildBackend>,
    pub artifact_sha256: Option<[u8; 32]>,
    pub elf_bytes: usize,
    pub samples_verified: usize,
    pub rollback_available: bool,
    pub last_mismatch: Option<String>,
}

#[derive(Clone, Debug)]
struct PromotedLeafArtifact {
    build_backend: BuildBackend,
    elf: Vec<u8>,
    sha256: [u8; 32],
    samples_verified: usize,
}

#[derive(Clone, Debug)]
struct LeafBackendBinding {
    app_id: AppId,
    function_name: String,
    samples: Vec<LeafSample>,
    active_backend: LeafBackendKind,
    promoted: Option<PromotedLeafArtifact>,
    previous: Option<PromotedLeafArtifact>,
    last_mismatch: Option<String>,
}

const IMPURE_LEAF_IDENTIFIERS: &[&str] = &[
    "Box",
    "Button",
    "Canvas",
    "Card",
    "Checkbox",
    "Column",
    "LazyColumn",
    "ProgressBar",
    "Row",
    "Slider",
    "Switch",
    "Text",
    "TextField",
    "animatable",
    "animate_color",
    "animate_float",
    "cpu_mhz",
    "derived_state",
    "fan_cpu",
    "fan_gpu",
    "invoke_action",
    "launched_effect",
    "mutable_state",
    "query_set",
    "remember",
    "remember_scroll_state",
    "remember_text_state",
    "sensor_value",
    "task_value",
    "temp_cpu",
    "temp_gpu",
    "timer_after",
    "timer_every",
];

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_ident(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nb = needle.as_bytes();
    if nb.is_empty() || nb.len() > bytes.len() {
        return false;
    }
    let mut pos = 0usize;
    while let Some(rel) = haystack[pos..].find(needle) {
        let idx = pos + rel;
        let left_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
        let end = idx + nb.len();
        let right_ok = end >= bytes.len() || !is_ident_byte(bytes[end]);
        if left_ok && right_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

fn extract_cranscript_fn_body<'a>(code: &'a str, function_name: &str) -> Option<&'a str> {
    let bytes = code.as_bytes();
    let fn_bytes = function_name.as_bytes();
    if fn_bytes.is_empty() {
        return None;
    }
    let mut pos = 0usize;
    while pos < bytes.len() {
        let rel = code[pos..].find("fn")?;
        let idx = pos + rel;
        let left_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
        let after_fn = idx + 2;
        if left_ok && after_fn < bytes.len() && bytes[after_fn].is_ascii_whitespace() {
            let mut cursor = after_fn;
            while cursor < bytes.len() && bytes[cursor].is_ascii_whitespace() {
                cursor += 1;
            }
            if code[cursor..].starts_with(function_name) {
                let after_name = cursor + fn_bytes.len();
                let mut paren = after_name;
                while paren < bytes.len() && bytes[paren].is_ascii_whitespace() {
                    paren += 1;
                }
                if paren < bytes.len() && bytes[paren] == b'(' {
                    let mut p_depth = 0usize;
                    let mut scan = paren;
                    while scan < bytes.len() {
                        match bytes[scan] {
                            b'(' => p_depth += 1,
                            b')' => {
                                p_depth = p_depth.saturating_sub(1);
                                if p_depth == 0 {
                                    scan += 1;
                                    break;
                                }
                            }
                            _ => {}
                        }
                        scan += 1;
                    }
                    while scan < bytes.len() && bytes[scan].is_ascii_whitespace() {
                        scan += 1;
                    }
                    if scan < bytes.len() && bytes[scan] == b'{' {
                        let body_start = scan + 1;
                        let mut depth = 1usize;
                        let mut i = body_start;
                        let mut in_str = false;
                        let mut escaped = false;
                        while i < bytes.len() {
                            let ch = bytes[i];
                            if in_str {
                                if escaped {
                                    escaped = false;
                                } else if ch == b'\\' {
                                    escaped = true;
                                } else if ch == b'"' {
                                    in_str = false;
                                }
                            } else {
                                match ch {
                                    b'"' => in_str = true,
                                    b'{' => depth += 1,
                                    b'}' => {
                                        depth -= 1;
                                        if depth == 0 {
                                            return Some(&code[body_start..i]);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            i += 1;
                        }
                    }
                }
            }
        }
        pos = idx + 2;
    }
    None
}

/// Validates that `function_name` inside CranScript `code` is a pure value leaf computation with
/// zero UI constructors, closures, reactive state, timers, actions, or ambient primitives.
pub fn validate_pure_cranscript_leaf(
    code: &str,
    function_name: &str,
) -> Result<(), LeafParityMismatch> {
    let clean = function_name.trim();
    if clean.is_empty() || clean.len() > 64 || !clean.bytes().all(is_ident_byte) || clean == "App" {
        return Err(LeafParityMismatch::NotPureLeaf(String::from(
            "leaf function name must be a non-App CranScript identifier",
        )));
    }
    let body = extract_cranscript_fn_body(code, clean).ok_or_else(|| {
        let mut msg = String::with_capacity(32 + clean.len());
        msg.push_str("function '");
        msg.push_str(clean);
        msg.push_str("' not found in app source");
        LeafParityMismatch::NotPureLeaf(msg)
    })?;
    if body.contains("||") {
        let mut idx = 0usize;
        let b = body.as_bytes();
        while let Some(rel) = body[idx..].find("||") {
            let p = idx + rel;
            let mut look = p + 2;
            while look < b.len() && b[look].is_ascii_whitespace() {
                look += 1;
            }
            if look < b.len() && b[look] == b'{' {
                return Err(LeafParityMismatch::NotPureLeaf(String::from(
                    "closures must remain inside the owning Cranpose process, not the Ring-3 leaf sandbox",
                )));
            }
            idx = p + 2;
        }
    }
    for forbidden in IMPURE_LEAF_IDENTIFIERS {
        if contains_ident(body, forbidden) {
            let mut msg = String::with_capacity(64 + forbidden.len());
            msg.push_str("UI/stateful/effect call '");
            msg.push_str(forbidden);
            msg.push_str("' is forbidden in a pure Ring-3 leaf");
            return Err(LeafParityMismatch::NotPureLeaf(msg));
        }
    }
    for ambient in AMBIENT_DENIED_PRIMITIVES {
        if contains_ident(body, ambient) {
            let mut msg = String::with_capacity(56 + ambient.len());
            msg.push_str("ambient primitive '");
            msg.push_str(ambient);
            msg.push_str("' is forbidden in a pure Ring-3 leaf");
            return Err(LeafParityMismatch::NotPureLeaf(msg));
        }
    }
    Ok(())
}

/// Wraps a safe pure Rust `pub fn compute(...) -> i64` leaf source inside a `#![no_std]` Ring-3
/// compilation unit enforcing `#![forbid(unsafe_code)]` on the user's computation module and
/// exposing the 4-register System V `_start(a0, a1, a2, a3) -> i64` entry point.
pub fn wrap_pure_rust_leaf_source(
    rust_fn_source: &str,
    arg_count: u8,
) -> Result<String, LeafParityMismatch> {
    if usize::from(arg_count) > MAX_LEAF_ARGS {
        return Err(LeafParityMismatch::NotPureLeaf(String::from(
            "pure leaf function accepts at most 4 scalar arguments",
        )));
    }
    let trimmed = rust_fn_source.trim();
    if trimmed.is_empty() || trimmed.len() > 8192 {
        return Err(LeafParityMismatch::NotPureLeaf(String::from(
            "Rust leaf source must be 1..=8192 bytes",
        )));
    }
    for forbidden in [
        "unsafe",
        "extern",
        "asm!",
        "global_asm!",
        "cranpose",
        "link_section",
        "no_mangle",
        "#[",
        "#![",
        "core::ptr",
        "core::mem::transmute",
        "std::",
    ] {
        if trimmed.contains(forbidden) {
            let mut msg = String::with_capacity(56 + forbidden.len());
            msg.push_str("forbidden token '");
            msg.push_str(forbidden);
            msg.push_str("' in pure Rust leaf source");
            return Err(LeafParityMismatch::NotPureLeaf(msg));
        }
    }
    if !contains_ident(trimmed, "compute") {
        return Err(LeafParityMismatch::NotPureLeaf(String::from(
            "Rust leaf source must define `pub fn compute(...) -> i64`",
        )));
    }
    let call_args = match arg_count {
        0 => "",
        1 => "a0",
        2 => "a0, a1",
        3 => "a0, a1, a2",
        _ => "a0, a1, a2, a3",
    };
    let mut out = String::with_capacity(512 + trimmed.len());
    out.push_str("#![no_std]\n\n");
    out.push_str("#[panic_handler]\n");
    out.push_str("fn panic(_: &core::panic::PanicInfo) -> ! {\n");
    out.push_str("    #[cfg(target_arch = \"x86_64\")]\n");
    out.push_str("    unsafe { core::arch::asm!(\"ud2\", options(noreturn)) }\n");
    out.push_str("    #[cfg(not(target_arch = \"x86_64\"))]\n");
    out.push_str("    loop { core::hint::spin_loop(); }\n");
    out.push_str("}\n\n");
    out.push_str("mod leaf_impl {\n");
    out.push_str("    #![forbid(unsafe_code)]\n");
    out.push_str(trimmed);
    out.push_str("\n}\n\n");
    out.push_str("#[unsafe(no_mangle)]\n");
    out.push_str("pub extern \"C\" fn _start(a0: i64, a1: i64, a2: i64, a3: i64) -> i64 {\n");
    out.push_str("    let _ = (a0, a1, a2, a3);\n");
    out.push_str("    leaf_impl::compute(");
    out.push_str(call_args);
    out.push_str(")\n}\n");
    Ok(out)
}

/// Parses a JSON `"args": [i64, ...]` array into `out` without heap allocation, returning the
/// parsed argument count (`0..=MAX_LEAF_ARGS`).
pub fn parse_leaf_args_json_into(
    json: &str,
    out: &mut [i64; MAX_LEAF_ARGS],
) -> Result<usize, PreviewDiagnostic> {
    *out = [0; MAX_LEAF_ARGS];
    let Some(key_pos) = json.find("\"args\"") else {
        return Ok(0);
    };
    let rest = &json[key_pos + 6..];
    let Some(colon) = rest.find(':') else {
        return Err(PreviewDiagnostic::parse("malformed 'args' field"));
    };
    let after_colon = rest[colon + 1..].trim_start();
    let Some(after_open) = after_colon.strip_prefix('[') else {
        return Err(PreviewDiagnostic::parse("'args' must be a JSON array"));
    };
    let Some(close) = after_open.find(']') else {
        return Err(PreviewDiagnostic::parse("unterminated 'args' JSON array"));
    };
    let inner = after_open[..close].trim();
    if inner.is_empty() {
        return Ok(0);
    }
    let mut count = 0usize;
    for raw in inner.split(',') {
        let tok = raw.trim();
        if tok.is_empty() {
            return Err(PreviewDiagnostic::parse("empty element in 'args' array"));
        }
        if count >= MAX_LEAF_ARGS {
            return Err(PreviewDiagnostic::parse(
                "pure leaf accepts at most 4 arguments",
            ));
        }
        out[count] = tok
            .parse::<i64>()
            .map_err(|_| PreviewDiagnostic::parse("each leaf argument must be an i64 integer"))?;
        count += 1;
    }
    Ok(count)
}

/// Formats a 32-byte SHA-256 digest as 64 lowercase hexadecimal ASCII characters into `out`.
pub fn push_sha256_hex_into(digest: &[u8; 32], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.reserve(64);
    for &byte in digest {
        out.push(HEX[usize::from(byte >> 4)] as char);
        out.push(HEX[usize::from(byte & 0x0f)] as char);
    }
}

/// Owns generated app definitions, same-title running instances, action bindings,
/// candidate previews, pure-leaf second backends, and atomic code+state commits with undo.
#[derive(Clone, Debug, Default)]
pub struct AppRegistry {
    apps: Vec<AppDefinition>,
    instances: Vec<RunningAppInstance>,
    actions: Vec<DeclaredAppAction>,
    leaf_backends: Vec<LeafBackendBinding>,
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

/// Outcome of one periodic timer-driven generated action firing during [`AppRegistry::tick_timers`].
#[derive(Clone, Debug, PartialEq)]
pub struct TimerTickOutcome {
    pub instance: InstanceId,
    pub timer_id: u64,
    pub handler: String,
    pub fired_at_ms: u64,
    pub result: Result<StateValue, PreviewDiagnostic>,
}

struct PreviewStepOutput {
    pre_interaction_state: AppStateSnapshot,
    first_frame: EvaluatedFrame,
    placed_semantics: Vec<PlacedSemanticNode>,
    exercised_control: Option<String>,
    queries: Vec<(String, StateValue)>,
}

impl AppRegistry {
    pub const fn new() -> Self {
        Self {
            apps: Vec::new(),
            instances: Vec::new(),
            actions: Vec::new(),
            leaf_backends: Vec::new(),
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
            placed_semantics,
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
                placed_semantics,
                timers_cancelled: cancelled,
                staged_writes: services.staged_writes().len(),
            },
        })
    }

    /// Runs a bounded repair staging loop (up to `max_attempts`, clamped to `1..=5`) against
    /// isolated [`PreviewServices`] and a cloned state snapshot. Active code and live state
    /// remain completely untouched across every attempt.
    pub fn stage_with_bounded_repair(
        &self,
        initial_spec: CandidateSpec<'_>,
        max_attempts: u8,
        evaluator: &mut dyn AppEvaluator,
        services: &mut PreviewServices,
        mut repair: impl FnMut(&CandidateDiagnostic, &str) -> Option<String>,
    ) -> Result<BoundedRepairSuccess, BoundedRepairFailure> {
        let bound = max_attempts.min(5);
        if bound == 0 {
            return Err(BoundedRepairFailure {
                code: DiagnosticCode::RepairBudgetExhausted,
                attempts_used: 0,
                max_attempts: 0,
                diagnostics: Vec::new(),
            });
        }
        let mut current_code = String::from(initial_spec.code);
        let mut prior_failures = Vec::new();
        for attempt in 1..=bound {
            let attempt_spec = CandidateSpec {
                name: initial_spec.name,
                title: initial_spec.title,
                code: &current_code,
                schema_version: initial_spec.schema_version,
                rights: initial_spec.rights.clone(),
                interaction: initial_spec.interaction.clone(),
            };
            match self.stage_candidate(attempt_spec, evaluator, services) {
                Ok(verified) => {
                    return Ok(BoundedRepairSuccess {
                        verified,
                        attempts_used: attempt,
                        max_attempts: bound,
                        prior_failures,
                    });
                }
                Err(err) => {
                    let diag = err.into_candidate_diagnostic(attempt, bound);
                    let next = if diag.can_retry() {
                        repair(&diag, &current_code)
                    } else {
                        None
                    };
                    prior_failures.push(diag);
                    if let Some(repaired_code) = next {
                        current_code = repaired_code;
                    } else {
                        let code = if attempt >= bound {
                            DiagnosticCode::RepairBudgetExhausted
                        } else {
                            prior_failures
                                .last()
                                .map_or(DiagnosticCode::RepairBudgetExhausted, |d| d.code)
                        };
                        return Err(BoundedRepairFailure {
                            code,
                            attempts_used: attempt,
                            max_attempts: bound,
                            diagnostics: prior_failures,
                        });
                    }
                }
            }
        }
        Err(BoundedRepairFailure {
            code: DiagnosticCode::RepairBudgetExhausted,
            attempts_used: bound,
            max_attempts: bound,
            diagnostics: prior_failures,
        })
    }

    fn validate_placed_semantics(
        frame: &EvaluatedFrame,
        semantics: &[PlacedSemanticNode],
    ) -> Result<(), PreviewDiagnostic> {
        if semantics.is_empty() {
            return Ok(());
        }
        for node in semantics {
            if (node.clickable || node.role.is_interactive()) && !node.bounds.is_valid_placed() {
                let mut msg = String::with_capacity(64 + node.label.len());
                msg.push_str("placed semantics invalid: control '");
                msg.push_str(&node.label);
                msg.push_str("' has degenerate bounds");
                return Err(PreviewDiagnostic::first_frame(msg).with_control(node.label.clone()));
            }
            if !node.bounds.x.is_finite()
                || !node.bounds.y.is_finite()
                || !node.bounds.width.is_finite()
                || !node.bounds.height.is_finite()
            {
                return Err(PreviewDiagnostic::first_frame(
                    "placed semantics invalid: non-finite layout bounds",
                ));
            }
        }
        for ctrl in &frame.interactive_controls {
            let has_placed = semantics.iter().any(|n| {
                (n.clickable || n.role.is_interactive())
                    && (n.label == *ctrl || n.label.eq_ignore_ascii_case(ctrl))
                    && n.bounds.is_valid_placed()
            });
            if !has_placed {
                let mut msg = String::with_capacity(64 + ctrl.len());
                msg.push_str("placed semantics invalid: interactive control '");
                msg.push_str(ctrl);
                msg.push_str("' was not placed with positive bounds");
                return Err(PreviewDiagnostic::first_frame(msg).with_control(ctrl.clone()));
            }
        }
        Ok(())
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
        let placed_semantics = evaluator.placed_semantics().to_vec();
        Self::validate_placed_semantics(&first_frame, &placed_semantics)?;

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
                let post_semantics = evaluator.placed_semantics();
                let post_frame = if verified_frame.node_count > 0 {
                    Self::validate_placed_semantics(&verified_frame, post_semantics)?;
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
                    let post_semantics = evaluator.placed_semantics();
                    let post_frame = if verified_frame.node_count > 0 {
                        Self::validate_placed_semantics(&verified_frame, post_semantics)?;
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
            placed_semantics,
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
            for binding in self.leaf_backends.iter_mut().filter(|b| b.app_id == app_id) {
                binding.active_backend = LeafBackendKind::CranScript;
                binding.samples.clear();
                binding.promoted = None;
                binding.previous = None;
                binding.last_mismatch = None;
            }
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
        for binding in self.leaf_backends.iter_mut().filter(|b| b.app_id == app_id) {
            binding.active_backend = LeafBackendKind::CranScript;
            binding.samples.clear();
            binding.promoted = None;
            binding.previous = None;
            binding.last_mismatch = None;
        }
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
        self.leaf_backends.retain(|b| b.app_id != app_id);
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

    /// Invokes a control strictly by immutable `(InstanceId, SurfaceId)` and dispatches any
    /// cross-app `invoke_action(...)` calls triggered by that control under
    /// `ActionCaller::GeneratedApp(req.instance)`, enforcing per-instance action grants,
    /// cycle detection, and recursion depth limits.
    pub fn invoke_instance_with_actions(
        &mut self,
        req: InstanceControlInvoke<'_>,
        env: ActionInvokeEnv<'_>,
        mut save_task: impl FnMut(&str) -> TaskResult<()>,
    ) -> Result<(EvaluatedFrame, Vec<ActionDispatchResult>), PreviewDiagnostic> {
        let mut queue = ActionCallQueue::default();
        let frame = Self::invoke_instance_in(
            &mut self.instances,
            req,
            env.evaluator,
            env.telemetry,
            Some(&mut queue),
        )?;
        let mut dispatched = Vec::with_capacity(queue.calls.len());
        let mut ctx = RecursiveInvokeCtx {
            tasks: env.tasks,
            evaluator: env.evaluator,
            now_ms: env.now_ms,
            telemetry: env.telemetry,
            save_task: &mut save_task,
            active_stack: [ActionId(0); MAX_ACTION_CALL_DEPTH],
            active_len: 0,
        };
        for call in queue.calls {
            let res =
                self.invoke_action_recursive(call.id, call.caller, call.arg.as_deref(), &mut ctx)?;
            dispatched.push(res);
        }
        Ok((frame, dispatched))
    }

    /// Returns the number of active non-cancelled periodic sampler timers for `(app_name, handler)`
    /// across all currently running instances of `app_name`.
    pub fn active_sampler_count(&self, app_name: &str, handler: &str) -> usize {
        let Some(app_id) = self.apps.iter().find(|a| a.name == app_name).map(|a| a.id) else {
            return 0;
        };
        Self::count_active_samplers(&self.instances, app_id, handler)
    }

    fn count_active_samplers(
        instances: &[RunningAppInstance],
        app_id: AppId,
        handler: &str,
    ) -> usize {
        instances
            .iter()
            .filter(|inst| inst.app_id == app_id && inst.instance_id().is_some())
            .map(|inst| {
                inst.timers
                    .iter()
                    .filter(|t| {
                        !t.cancelled
                            && inst.life.resolve(t.grant).is_some()
                            && t.handler.as_deref() == Some(handler)
                    })
                    .count()
            })
            .sum()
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

    /// Attaches a periodic timer-driven generated action strictly to `(instance, run)` using
    /// that run's explicit timer grant. Fails closed when timer rights are absent or revoked.
    pub fn schedule_instance_timer(
        &mut self,
        instance: InstanceId,
        interval_ms: u64,
        handler: &str,
        arg: Option<&str>,
        now_ms: u64,
    ) -> Result<u64, PreviewDiagnostic> {
        Self::schedule_instance_timer_in(
            &mut self.instances,
            instance,
            interval_ms,
            handler,
            arg,
            now_ms,
        )
    }

    fn schedule_instance_timer_in(
        instances: &mut [RunningAppInstance],
        instance: InstanceId,
        interval_ms: u64,
        handler: &str,
        arg: Option<&str>,
        now_ms: u64,
    ) -> Result<u64, PreviewDiagnostic> {
        let inst = instances
            .iter_mut()
            .find(|i| i.instance_id() == Some(instance))
            .ok_or_else(|| PreviewDiagnostic::commit("unknown or stopped app instance"))?;
        let grants = inst
            .grants
            .as_ref()
            .ok_or_else(|| PreviewDiagnostic::rights("instance grants revoked"))?;
        grants.resolve_timer(&inst.life)?;
        if interval_ms == 0 {
            return Err(PreviewDiagnostic::rights("timer interval must be positive"));
        }
        if handler.trim().is_empty() {
            return Err(PreviewDiagnostic::first_frame(
                "periodic timer handler cannot be empty",
            ));
        }
        if let Some(existing) = inst.timers.iter().find(|t| {
            !t.cancelled
                && inst.life.resolve(t.grant).is_some()
                && t.interval_ms == interval_ms
                && t.handler.as_deref() == Some(handler)
                && t.arg.as_deref() == arg
        }) {
            return Ok(existing.id);
        }
        let grant = inst
            .life
            .grant(interval_ms)
            .ok_or_else(|| PreviewDiagnostic::rights("timer grant revoked"))?;
        let id = allocate_id();
        inst.timers.push(ScopedTimer {
            id,
            interval_ms,
            next_fire_ms: now_ms.saturating_add(interval_ms),
            handler: Some(String::from(handler)),
            arg: arg.map(String::from),
            grant,
            cancelled: false,
        });
        Ok(id)
    }

    /// Advances all due periodic timer-driven generated actions across running instances at
    /// `now_ms`. Stopped or grant-revoked runs never fire timers.
    pub fn tick_timers(
        &mut self,
        now_ms: u64,
        evaluator: &mut dyn AppEvaluator,
        telemetry: &dyn LiveTelemetry,
        mut action_sink: Option<&mut dyn LiveActionSink>,
    ) -> Vec<TimerTickOutcome> {
        let mut outcomes = Vec::new();
        for inst in &mut self.instances {
            let Some(inst_id) = inst.instance_id() else {
                continue;
            };
            if inst.grants.is_none() {
                continue;
            }
            let mut due: Vec<(u64, String, Option<String>)> = Vec::new();
            for timer in &mut inst.timers {
                if timer.cancelled || inst.life.resolve(timer.grant).is_none() {
                    continue;
                }
                if timer.next_fire_ms <= now_ms
                    && let Some(ref handler) = timer.handler
                {
                    timer.next_fire_ms = now_ms.saturating_add(timer.interval_ms);
                    due.push((timer.id, handler.clone(), timer.arg.clone()));
                }
            }
            if due.is_empty() {
                continue;
            }
            let Some(grants) = inst.grants.as_ref() else {
                continue;
            };
            evaluator.bind_revision(inst.app_id, inst.current_revision.id);
            for (timer_id, handler, arg) in due {
                let mut host = LiveInstanceHost {
                    now_ms,
                    life: &inst.life,
                    rights: &inst.rights,
                    grants,
                    timers: &mut inst.timers,
                    telemetry,
                    action_sink: action_sink.as_deref_mut(),
                };
                let result = evaluator.invoke_action_handler(
                    &inst.current_revision.code,
                    &handler,
                    arg.as_deref(),
                    &mut inst.state,
                    &mut host,
                );
                outcomes.push(TimerTickOutcome {
                    instance: inst_id,
                    timer_id,
                    handler,
                    fired_at_ms: now_ms,
                    result,
                });
            }
            evaluator.unbind_revision();
        }
        outcomes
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

        if let AppActionTarget::PeriodicSampler {
            ref handler,
            interval_ms,
            ..
        } = target
        {
            if interval_ms == 0 {
                return Err(PreviewDiagnostic::rights("timer interval must be positive"));
            }
            if handler.trim().is_empty() {
                return Err(PreviewDiagnostic::first_frame(
                    "periodic timer handler cannot be empty",
                ));
            }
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

    /// Invoke any declared action by stable `ActionId`. Task and periodic-sampler actions
    /// reuse an existing running sampler instead of spawning duplicate samplers across callers.
    pub fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        env: ActionInvokeEnv<'_>,
        save_task: impl FnOnce(&str) -> TaskResult<()>,
    ) -> Result<ActionDispatchResult, PreviewDiagnostic> {
        let mut save_once = Some(save_task);
        self.invoke_action_with_arg(id, caller, None, env, |src| {
            if let Some(f) = save_once.take() {
                f(src)
            } else {
                Ok(())
            }
        })
    }

    /// Invoke any declared action by stable `ActionId` with an optional caller argument override.
    pub fn invoke_action_with_arg(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        arg_override: Option<&str>,
        env: ActionInvokeEnv<'_>,
        mut save_task: impl FnMut(&str) -> TaskResult<()>,
    ) -> Result<ActionDispatchResult, PreviewDiagnostic> {
        let mut ctx = RecursiveInvokeCtx {
            tasks: env.tasks,
            evaluator: env.evaluator,
            now_ms: env.now_ms,
            telemetry: env.telemetry,
            save_task: &mut save_task,
            active_stack: [ActionId(0); MAX_ACTION_CALL_DEPTH],
            active_len: 0,
        };
        self.invoke_action_recursive(id, caller, arg_override, &mut ctx)
    }

    /// Invokes a published `ActionId` on behalf of a running generated app instance, verifying
    /// that `caller_instance` is running and holds an active grant for `id` before dispatching.
    pub fn invoke_action_from_instance(
        &mut self,
        caller_instance: InstanceId,
        id: ActionId,
        arg_override: Option<&str>,
        env: ActionInvokeEnv<'_>,
        save_task: impl FnMut(&str) -> TaskResult<()>,
    ) -> Result<ActionDispatchResult, PreviewDiagnostic> {
        let verified = {
            let caller_inst = self
                .instances
                .iter()
                .find(|i| i.instance_id() == Some(caller_instance))
                .ok_or_else(|| PreviewDiagnostic::rights("caller instance is not running"))?;
            let grants = caller_inst
                .grants
                .as_ref()
                .ok_or_else(|| PreviewDiagnostic::rights("caller instance grants revoked"))?;
            grants.resolve_action(&caller_inst.life, id)?
        };
        self.invoke_action_with_arg(
            verified,
            ActionCaller::GeneratedApp(caller_instance),
            arg_override,
            env,
            save_task,
        )
    }

    fn invoke_action_recursive(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        arg_override: Option<&str>,
        ctx: &mut RecursiveInvokeCtx<'_, '_>,
    ) -> Result<ActionDispatchResult, PreviewDiagnostic> {
        ctx.push(id)?;
        let action_idx = match self.actions.iter().position(|a| a.id == id) {
            Some(idx) => idx,
            None => {
                ctx.pop();
                return Err(PreviewDiagnostic::commit("unknown action id"));
            }
        };

        let mut nested_calls = Vec::new();
        let outcome = (|| match &self.actions[action_idx].target {
            AppActionTarget::TaskSampler { open_surface, .. } => {
                let launch = ctx
                    .tasks
                    .invoke_action(id, caller, *open_surface, ctx.now_ms, |src| {
                        (ctx.save_task)(src)
                    })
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
                    && let Some(idx) = self
                        .instances
                        .iter()
                        .position(|i| i.app_id == app_id && i.instance_id().is_some())
                {
                    if *open_surface && self.instances[idx].surface_id().is_none() {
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
                        .find_map(|i| (i.app_id == app_id).then(|| i.instance_id()).flatten())
                        .ok_or_else(|| PreviewDiagnostic::commit("no running app instance"))?
                };
                let surface = self
                    .instances
                    .iter()
                    .find(|i| i.instance_id() == Some(target_inst))
                    .and_then(RunningAppInstance::surface_id)
                    .ok_or_else(|| PreviewDiagnostic::commit("instance has no attached surface"))?;
                let effective_input = arg_override.or(input.as_deref());
                let mut queue = ActionCallQueue::default();
                let frame = Self::invoke_instance_in(
                    &mut self.instances,
                    InstanceControlInvoke {
                        instance: target_inst,
                        surface,
                        control,
                        input: effective_input,
                        now_ms: ctx.now_ms,
                    },
                    ctx.evaluator,
                    ctx.telemetry,
                    Some(&mut queue),
                )?;
                nested_calls = queue.calls;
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
                        .find_map(|i| (i.app_id == app_id).then(|| i.instance_id()).flatten())
                        .ok_or_else(|| PreviewDiagnostic::commit("no running app instance"))?
                };
                let effective_arg = arg_override.or(arg.as_deref());
                let mut queue = ActionCallQueue::default();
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
                    now_ms: ctx.now_ms,
                    life: &inst.life,
                    rights: &inst.rights,
                    grants,
                    timers: &mut inst.timers,
                    telemetry: ctx.telemetry,
                    action_sink: Some(&mut queue),
                };
                ctx.evaluator
                    .bind_revision(inst.app_id, inst.current_revision.id);
                let run_res = (|| {
                    let return_val = ctx.evaluator.invoke_action_handler(
                        &inst.current_revision.code,
                        handler,
                        effective_arg,
                        &mut inst.state,
                        &mut host,
                    )?;
                    let frame = ctx.evaluator.eval_frame(
                        &inst.current_revision.code,
                        &mut inst.state,
                        &mut host,
                    )?;
                    Ok((return_val, frame))
                })();
                ctx.evaluator.unbind_revision();
                let (return_val, frame) = run_res?;
                nested_calls = queue.calls;
                Ok(ActionDispatchResult::ScriptAction {
                    action_id: id,
                    caller,
                    instance: target_inst,
                    return_val,
                    frame,
                })
            }
            AppActionTarget::PeriodicSampler {
                app_name,
                handler,
                arg,
                interval_ms,
                open_surface,
            } => {
                let interval_ms = *interval_ms;
                let open_surface = *open_surface;
                if interval_ms == 0 {
                    return Err(PreviewDiagnostic::rights("timer interval must be positive"));
                }
                if handler.trim().is_empty() {
                    return Err(PreviewDiagnostic::first_frame(
                        "periodic timer handler cannot be empty",
                    ));
                }
                let (app_id, allow_timers) = self
                    .apps
                    .iter()
                    .find(|a| a.name == *app_name)
                    .map(|a| (a.id, a.rights.allow_timers))
                    .ok_or_else(|| compose_app_not_found_err(app_name))?;
                if !allow_timers {
                    return Err(PreviewDiagnostic::rights("timer permission not granted"));
                }
                let effective_arg = arg_override.or(arg.as_deref());
                if let Some((idx, timer_id)) =
                    self.instances.iter().enumerate().find_map(|(idx, inst)| {
                        if inst.app_id != app_id
                            || inst.instance_id().is_none()
                            || inst.grants.is_none()
                        {
                            return None;
                        }
                        let tid = inst
                            .timers
                            .iter()
                            .find(|t| {
                                !t.cancelled
                                    && inst.life.resolve(t.grant).is_some()
                                    && t.interval_ms == interval_ms
                                    && t.handler.as_deref() == Some(handler.as_str())
                                    && t.arg.as_deref() == effective_arg
                            })
                            .map(|t| t.id)?;
                        Some((idx, tid))
                    })
                {
                    if open_surface && self.instances[idx].surface_id().is_none() {
                        self.instances[idx].life.attach();
                    }
                    let status = self.instances[idx].life.status();
                    let active_samplers =
                        Self::count_active_samplers(&self.instances, app_id, handler);
                    return Ok(ActionDispatchResult::PeriodicSampler {
                        action_id: id,
                        caller,
                        instance: status.instance_id().unwrap(),
                        surface: status.surface_id(),
                        timer_id,
                        reused_sampler: true,
                        active_samplers,
                    });
                }
                let target_inst = if let Some(inst_id) = self
                    .instances
                    .iter()
                    .find_map(|i| (i.app_id == app_id).then(|| i.instance_id()).flatten())
                {
                    if open_surface
                        && let Some(inst) = self
                            .instances
                            .iter_mut()
                            .find(|i| i.instance_id() == Some(inst_id))
                        && inst.surface_id().is_none()
                    {
                        inst.life.attach();
                    }
                    inst_id
                } else {
                    let status = Self::spawn_instance_from(
                        &self.apps,
                        &mut self.instances,
                        app_name,
                        None,
                        open_surface,
                    )?;
                    status.instance_id().unwrap()
                };
                let timer_id = Self::schedule_instance_timer_in(
                    &mut self.instances,
                    target_inst,
                    interval_ms,
                    handler,
                    effective_arg,
                    ctx.now_ms,
                )?;
                let surface = self
                    .instances
                    .iter()
                    .find(|i| i.instance_id() == Some(target_inst))
                    .and_then(RunningAppInstance::surface_id);
                let active_samplers = Self::count_active_samplers(&self.instances, app_id, handler);
                Ok(ActionDispatchResult::PeriodicSampler {
                    action_id: id,
                    caller,
                    instance: target_inst,
                    surface,
                    timer_id,
                    reused_sampler: false,
                    active_samplers,
                })
            }
        })();

        let final_outcome = match outcome {
            Ok(result) => {
                let mut nested_err = None;
                for nested in nested_calls {
                    if let Err(err) = self.invoke_action_recursive(
                        nested.id,
                        nested.caller,
                        nested.arg.as_deref(),
                        ctx,
                    ) {
                        nested_err = Some(err);
                        break;
                    }
                }
                match nested_err {
                    Some(err) => Err(err),
                    None => Ok(result),
                }
            }
            Err(err) => Err(err),
        };
        ctx.pop();
        final_outcome
    }

    /// Evaluates a pure CranScript leaf function on `args`, records the deterministic baseline
    /// `(args, expected)` sample (bounded to [`MAX_LEAF_SAMPLES`]), and returns the recorded sample.
    pub fn record_leaf_sample(
        &mut self,
        app_name: &str,
        function_name: &str,
        args: &[i64],
        evaluator: &mut dyn AppEvaluator,
    ) -> Result<LeafSample, PreviewDiagnostic> {
        if args.len() > MAX_LEAF_ARGS {
            return Err(PreviewDiagnostic::interaction(
                Some(String::from(function_name)),
                "pure leaf function accepts at most 4 scalar arguments",
            ));
        }
        let app_idx = self
            .apps
            .iter()
            .position(|a| a.name == app_name)
            .ok_or_else(|| compose_app_not_found_err(app_name))?;
        let app_id = self.apps[app_idx].id;
        let rev_id = self.apps[app_idx].current.id;
        validate_pure_cranscript_leaf(&self.apps[app_idx].current.code, function_name).map_err(
            |mismatch| {
                let mut msg = String::new();
                let _ = fmt::write(&mut msg, format_args!("{mismatch}"));
                PreviewDiagnostic::rights(msg).with_control(String::from(function_name))
            },
        )?;
        evaluator.bind_revision(app_id, rev_id);
        let eval_res =
            evaluator.invoke_leaf_function(&self.apps[app_idx].current.code, function_name, args);
        evaluator.unbind_revision();
        let expected = eval_res?;
        let sample = LeafSample::new(args, expected)?;
        self.push_leaf_sample(app_id, function_name, sample);
        Ok(sample)
    }

    fn push_leaf_sample(&mut self, app_id: AppId, function_name: &str, sample: LeafSample) {
        let binding = if let Some(existing) = self
            .leaf_backends
            .iter_mut()
            .find(|b| b.app_id == app_id && b.function_name == function_name)
        {
            existing
        } else {
            self.leaf_backends.push(LeafBackendBinding {
                app_id,
                function_name: String::from(function_name),
                samples: Vec::new(),
                active_backend: LeafBackendKind::CranScript,
                promoted: None,
                previous: None,
                last_mismatch: None,
            });
            self.leaf_backends.last_mut().unwrap()
        };
        if let Some(slot) = binding
            .samples
            .iter_mut()
            .find(|s| s.arg_count == sample.arg_count && s.args == sample.args)
        {
            slot.expected = sample.expected;
            return;
        }
        if binding.samples.len() >= MAX_LEAF_SAMPLES {
            binding.samples.remove(0);
        }
        binding.samples.push(sample);
    }

    /// Returns recorded CranScript baseline samples for `(app_name, function_name)`.
    pub fn leaf_samples(&self, app_name: &str, function_name: &str) -> &[LeafSample] {
        let Some(app_id) = self.apps.iter().find(|a| a.name == app_name).map(|a| a.id) else {
            return &[];
        };
        self.leaf_backends
            .iter()
            .find(|b| b.app_id == app_id && b.function_name == function_name)
            .map_or(&[], |b| b.samples.as_slice())
    }

    /// Validates a compiled Ring-3 Rust leaf ELF across every recorded CranScript baseline sample
    /// and atomically switches the active backend to [`LeafBackendKind::CompiledLeaf`] strictly
    /// on 100% bit-for-bit parity. On any mismatch, fault, ABI error, or empty sample set, the
    /// original CranScript backend remains untouched.
    pub fn verify_and_promote_leaf(
        &mut self,
        app_name: &str,
        function_name: &str,
        build_backend: BuildBackend,
        elf: Vec<u8>,
        runner: &mut dyn LeafSandboxRunner,
    ) -> Result<LeafParityReceipt, LeafParityMismatch> {
        let Some(app_idx) = self.apps.iter().position(|a| a.name == app_name) else {
            return Err(LeafParityMismatch::AppNotFound(String::from(app_name)));
        };
        let app_id = self.apps[app_idx].id;
        validate_pure_cranscript_leaf(&self.apps[app_idx].current.code, function_name)?;

        let binding_idx = self
            .leaf_backends
            .iter()
            .position(|b| b.app_id == app_id && b.function_name == function_name);
        let Some(b_idx) = binding_idx else {
            return Err(LeafParityMismatch::EmptySamples);
        };
        if self.leaf_backends[b_idx].samples.is_empty() {
            return Err(LeafParityMismatch::EmptySamples);
        }

        let failure = (|| -> Result<(), LeafParityMismatch> {
            if elf.is_empty() || elf.len() > MAX_LEAF_ELF_BYTES {
                return Err(LeafParityMismatch::ElfTooLarge {
                    bytes: elf.len(),
                    max: MAX_LEAF_ELF_BYTES,
                });
            }
            runner.validate_elf(&elf).map_err(|err| {
                let mut msg = String::new();
                let _ = fmt::write(&mut msg, format_args!("{err}"));
                LeafParityMismatch::InvalidElf(msg)
            })?;
            for (sample_index, sample) in self.leaf_backends[b_idx].samples.iter().enumerate() {
                let raw = runner
                    .run_leaf(&elf, sample.raw_u64_args())
                    .map_err(|error| LeafParityMismatch::SandboxFault {
                        sample_index,
                        args: sample.args,
                        error,
                    })?;
                let actual = raw as i64;
                if actual != sample.expected {
                    return Err(LeafParityMismatch::OutputMismatch {
                        sample_index,
                        args: sample.args,
                        expected: sample.expected,
                        actual,
                    });
                }
            }
            Ok(())
        })();

        if let Err(mismatch) = failure {
            let mut diag = String::new();
            let _ = fmt::write(&mut diag, format_args!("{mismatch}"));
            self.leaf_backends[b_idx].last_mismatch = Some(diag);
            return Err(mismatch);
        }

        let sha256 = cranos_boot_info::digest::sha256(&elf);
        let elf_bytes = elf.len();
        let samples_verified = self.leaf_backends[b_idx].samples.len();
        let binding = &mut self.leaf_backends[b_idx];
        binding.previous = binding.promoted.replace(PromotedLeafArtifact {
            build_backend,
            elf,
            sha256,
            samples_verified,
        });
        binding.active_backend = LeafBackendKind::CompiledLeaf;
        binding.last_mismatch = None;

        Ok(LeafParityReceipt {
            app_name: String::from(app_name),
            function_name: String::from(function_name),
            build_backend,
            artifact_sha256: sha256,
            elf_bytes,
            samples_verified,
            parity_passed: true,
            active_backend: LeafBackendKind::CompiledLeaf,
        })
    }

    /// Invokes a pure leaf computation using whichever backend is currently active:
    /// - On [`LeafBackendKind::CranScript`], evaluates via CranScript and records the sample.
    /// - On [`LeafBackendKind::CompiledLeaf`], executes the promoted Ring-3 ELF via `runner`.
    pub fn invoke_leaf(
        &mut self,
        app_name: &str,
        function_name: &str,
        args: &[i64],
        evaluator: &mut dyn AppEvaluator,
        runner: &mut dyn LeafSandboxRunner,
    ) -> Result<(i64, LeafBackendKind), PreviewDiagnostic> {
        if args.len() > MAX_LEAF_ARGS {
            return Err(PreviewDiagnostic::interaction(
                Some(String::from(function_name)),
                "pure leaf function accepts at most 4 scalar arguments",
            ));
        }
        let app_idx = self
            .apps
            .iter()
            .position(|a| a.name == app_name)
            .ok_or_else(|| compose_app_not_found_err(app_name))?;
        let app_id = self.apps[app_idx].id;

        if let Some(binding) = self
            .leaf_backends
            .iter()
            .find(|b| b.app_id == app_id && b.function_name == function_name)
            && binding.active_backend == LeafBackendKind::CompiledLeaf
            && let Some(ref promoted) = binding.promoted
        {
            let mut raw_args = [0u64; MAX_LEAF_ARGS];
            for (dst, &src) in raw_args.iter_mut().zip(args.iter()) {
                *dst = src as u64;
            }
            let raw = runner.run_leaf(&promoted.elf, raw_args).map_err(|err| {
                let mut msg = String::new();
                let _ = fmt::write(&mut msg, format_args!("{err}"));
                PreviewDiagnostic::interaction(Some(String::from(function_name)), msg)
            })?;
            return Ok((raw as i64, LeafBackendKind::CompiledLeaf));
        }

        let sample = self.record_leaf_sample(app_name, function_name, args, evaluator)?;
        Ok((sample.expected, LeafBackendKind::CranScript))
    }

    /// Atomically rolls back the active pure-leaf backend to [`LeafBackendKind::CranScript`],
    /// preserving recorded baseline samples so future candidates can be verified cleanly.
    pub fn rollback_leaf_backend(
        &mut self,
        app_name: &str,
        function_name: &str,
    ) -> Result<LeafBackendKind, PreviewDiagnostic> {
        let app_id = self
            .apps
            .iter()
            .find(|a| a.name == app_name)
            .ok_or_else(|| compose_app_not_found_err(app_name))?
            .id;
        let binding = self
            .leaf_backends
            .iter_mut()
            .find(|b| b.app_id == app_id && b.function_name == function_name)
            .ok_or_else(|| {
                PreviewDiagnostic::commit("no leaf backend state recorded for function")
            })?;
        binding.active_backend = LeafBackendKind::CranScript;
        binding.promoted = None;
        binding.previous = None;
        Ok(LeafBackendKind::CranScript)
    }

    /// Returns the current backend status and parity metadata for `(app_name, function_name)`.
    pub fn leaf_backend_status(
        &self,
        app_name: &str,
        function_name: &str,
    ) -> Option<LeafBackendStatus> {
        let app_id = self.apps.iter().find(|a| a.name == app_name)?.id;
        let Some(binding) = self
            .leaf_backends
            .iter()
            .find(|b| b.app_id == app_id && b.function_name == function_name)
        else {
            return Some(LeafBackendStatus {
                active_backend: LeafBackendKind::CranScript,
                recorded_samples: 0,
                promoted_backend: None,
                artifact_sha256: None,
                elf_bytes: 0,
                samples_verified: 0,
                rollback_available: false,
                last_mismatch: None,
            });
        };
        Some(LeafBackendStatus {
            active_backend: binding.active_backend,
            recorded_samples: binding.samples.len(),
            promoted_backend: binding.promoted.as_ref().map(|p| p.build_backend),
            artifact_sha256: binding.promoted.as_ref().map(|p| p.sha256),
            elf_bytes: binding.promoted.as_ref().map_or(0, |p| p.elf.len()),
            samples_verified: binding.promoted.as_ref().map_or(0, |p| p.samples_verified),
            rollback_available: binding.active_backend == LeafBackendKind::CompiledLeaf,
            last_mismatch: binding.last_mismatch.clone(),
        })
    }
}
