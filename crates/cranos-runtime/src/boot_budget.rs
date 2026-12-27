//! Fail-closed per-stage cold-boot budget gate, baseline-vs-candidate regression comparator,
//! and CRC32-authenticated 16-boot rolling history ring (`CRNBTR01`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::boot_profile::{
    BootPhaseUs, COLD_BOOT_TARGET_MS, ColdBootMilestones, ColdBootTrace, StageDurationsUs,
};

/// Binary magic header for the persistent 16-boot rolling history ring (`CRNBTR01`).
pub const HISTORY_MAGIC: [u8; 8] = *b"CRNBTR01";
/// Binary wire version for [`BootHistoryRing`].
pub const HISTORY_VERSION: u8 = 1;
/// Maximum number of boot summaries retained in [`BootHistoryRing`].
pub const HISTORY_CAPACITY: usize = 16;

const HISTORY_HEADER_BYTES: usize = 20;
const HISTORY_ENTRY_BYTES: usize = 64;
const HISTORY_TRAILER_BYTES: usize = 4;

const DEFERRED_POST_FRAME_PHASES: [&str; 12] = [
    "sata",
    "core_volumes",
    "audio",
    "ethernet",
    "usb",
    "volumes",
    "discovery",
    "network",
    "archives",
    "gpu",
    "dispatch",
    "ready",
];

/// Ordered cold-boot stages evaluated by the boot-budget gate and rolling history tracker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum BootStage {
    /// UEFI firmware initialization, ESP load, page-table construction, and `ExitBootServices`.
    UefiLoader = 0,
    /// Early kernel bring-up from kernel entry through secondary-core (`smp`) synchronization.
    KernelEarly = 1,
    /// Kernel entry through first interactive Cranpose desktop framebuffer presentation (`frame`).
    DesktopInteractive = 2,
    /// End-to-end UEFI entry through configured/resolved IPv4/DHCP/DNS network readiness.
    NetworkReady = 3,
    /// End-to-end UEFI entry through first visible guest/app pixel (`first_app_pixel`).
    FirstGuestPixel = 4,
}

impl BootStage {
    /// All tracked cold-boot stages in canonical timeline order.
    pub const ALL: [BootStage; 5] = [
        Self::UefiLoader,
        Self::KernelEarly,
        Self::DesktopInteractive,
        Self::NetworkReady,
        Self::FirstGuestPixel,
    ];

    /// Stable machine-readable snake_case identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UefiLoader => "uefi_loader",
            Self::KernelEarly => "kernel_early",
            Self::DesktopInteractive => "desktop_interactive",
            Self::NetworkReady => "network_ready",
            Self::FirstGuestPixel => "first_guest_pixel",
        }
    }

    /// Zero-based index inside `[BootStage; 5]`.
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Target hardware/emulator environment profile defining per-stage cold-boot budgets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BootBudgetProfile {
    /// Bare-metal daily-driver latency budgets targeting `< 100 ms` desktop & `< 1500 ms` app pixel.
    #[default]
    BareMetalDailyDriver = 0,
    /// Calibrated QEMU/KVM CI tolerances accounting for OVMF, VirtIO/NVMe, and SLIRP overhead.
    QemuKvmCi = 1,
}

impl BootBudgetProfile {
    /// Canonical identifier serialized into JSON payloads.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BareMetalDailyDriver => "bare_metal_daily_driver",
            Self::QemuKvmCi => "qemu_kvm_ci",
        }
    }

    /// Parses a profile name case-insensitively (`bare_metal_daily_driver`, `bare_metal`, `qemu_kvm_ci`, `qemu`).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let norm = raw.trim();
        if norm.eq_ignore_ascii_case("bare_metal_daily_driver")
            || norm.eq_ignore_ascii_case("bare_metal")
            || norm.eq_ignore_ascii_case("baremetal")
            || norm.eq_ignore_ascii_case("BareMetalDailyDriver")
        {
            Ok(Self::BareMetalDailyDriver)
        } else if norm.eq_ignore_ascii_case("qemu_kvm_ci")
            || norm.eq_ignore_ascii_case("qemu_kvm")
            || norm.eq_ignore_ascii_case("qemu")
            || norm.eq_ignore_ascii_case("ci")
            || norm.eq_ignore_ascii_case("QemuKvmCi")
        {
            Ok(Self::QemuKvmCi)
        } else {
            Err("unknown boot budget profile (expected bare_metal_daily_driver or qemu_kvm_ci)")
        }
    }

    /// Returns the microsecond ceiling per stage for this profile.
    pub const fn budgets(self) -> StageBudgetsUs {
        match self {
            Self::BareMetalDailyDriver => StageBudgetsUs {
                uefi_loader_us: 350_000,
                kernel_early_us: 25_000,
                desktop_interactive_us: 100_000,
                network_ready_us: 450_000,
                first_guest_pixel_us: COLD_BOOT_TARGET_MS * 1000,
            },
            Self::QemuKvmCi => StageBudgetsUs {
                uefi_loader_us: 1_000_000,
                kernel_early_us: 250_000,
                desktop_interactive_us: 750_000,
                network_ready_us: 2_500_000,
                first_guest_pixel_us: 6_000_000,
            },
        }
    }

    const fn to_u8(self) -> u8 {
        self as u8
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::BareMetalDailyDriver),
            1 => Ok(Self::QemuKvmCi),
            _ => Err("invalid boot budget profile tag"),
        }
    }
}

/// Per-stage latency ceilings in microseconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageBudgetsUs {
    /// Budget for [`BootStage::UefiLoader`] (`us`).
    pub uefi_loader_us: u64,
    /// Budget for [`BootStage::KernelEarly`] (`us`).
    pub kernel_early_us: u64,
    /// Budget for [`BootStage::DesktopInteractive`] (`us`).
    pub desktop_interactive_us: u64,
    /// Budget for [`BootStage::NetworkReady`] (`us`).
    pub network_ready_us: u64,
    /// Budget for [`BootStage::FirstGuestPixel`] (`us`).
    pub first_guest_pixel_us: u64,
}

impl StageBudgetsUs {
    /// Looks up the microsecond budget for `stage`.
    pub const fn for_stage(self, stage: BootStage) -> u64 {
        match stage {
            BootStage::UefiLoader => self.uefi_loader_us,
            BootStage::KernelEarly => self.kernel_early_us,
            BootStage::DesktopInteractive => self.desktop_interactive_us,
            BootStage::NetworkReady => self.network_ready_us,
            BootStage::FirstGuestPixel => self.first_guest_pixel_us,
        }
    }
}

/// Outcome of evaluating a single [`BootStage`] against its budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageStatus {
    /// Stage milestone is present and within budget (`actual_us <= budget_us`).
    Pass,
    /// Stage milestone exceeded `budget_us`.
    OverBudget,
    /// Required stage milestone is absent or invalidated by inverted timestamps.
    Missing,
}

impl StageStatus {
    /// Stable lowercase JSON/display status label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::OverBudget => "over_budget",
            Self::Missing => "missing",
        }
    }
}

/// Budget evaluation details for one [`BootStage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageBudgetResult {
    /// Stage being evaluated.
    pub stage: BootStage,
    /// Measured duration in microseconds, or `None` if missing/invalid.
    pub actual_us: Option<u64>,
    /// Budget ceiling in microseconds.
    pub budget_us: u64,
    /// Remaining margin (`budget_us - actual_us`), negative on overrun, `None` when missing.
    pub headroom_us: Option<i64>,
    /// Microseconds over budget (`0` when passing or missing).
    pub overrun_us: u64,
    /// Budget utilization percentage (`actual_us * 100 / budget_us`).
    pub utilization_pct: Option<u64>,
    /// Per-stage gate outcome.
    pub status: StageStatus,
}

/// Complete fail-closed evaluation verdict for a [`ColdBootTrace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootBudgetVerdict {
    /// Profile applied to obtain this verdict.
    pub profile: BootBudgetProfile,
    /// `true` only when monotonicity, pre-desktop ordering, and all 5 stage budgets pass.
    pub passed: bool,
    /// `true` when `tsc_hz > 0`, milestone ordering, phase order, and derived durations are non-inverted.
    pub monotonic_ok: bool,
    /// `true` when no deferred background/device work ran before `first_desktop_frame_us`.
    pub no_pre_desktop_blocking_ok: bool,
    /// Ordered evaluation results for [`BootStage::ALL`].
    pub stages: [StageBudgetResult; 5],
    /// Stages missing required telemetry or invalidated by inverted timestamps.
    pub missing_stages: Vec<BootStage>,
    /// Stages present whose duration exceeded the profile budget.
    pub failed_stages: Vec<BootStage>,
    /// Human-readable descriptions of every gate violation.
    pub violations: Vec<String>,
}

impl BootBudgetVerdict {
    /// Looks up the result for `stage`.
    pub const fn stage(&self, stage: BootStage) -> &StageBudgetResult {
        &self.stages[stage.index()]
    }

    /// Formats a per-stage waterfall summary showing budget, actual ms, margin, and bar fill.
    pub fn waterfall_lines(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(self.stages.len() + self.violations.len() + 1);
        let mut header = String::with_capacity(96);
        self.push_waterfall_header_into(&mut header);
        lines.push(header);
        for res in &self.stages {
            let mut line = String::with_capacity(96);
            push_waterfall_stage_line_into(&mut line, res);
            lines.push(line);
        }
        for v in &self.violations {
            let mut line = String::with_capacity(11 + v.len());
            line.push_str("violation: ");
            line.push_str(v);
            lines.push(line);
        }
        lines
    }

    fn push_waterfall_header_into(&self, out: &mut String) {
        out.push_str("profile=");
        out.push_str(self.profile.as_str());
        out.push_str(" verdict=");
        out.push_str(if self.passed { "PASS" } else { "FAIL" });
        out.push_str(" monotonic=");
        push_bool(out, self.monotonic_ok);
        out.push_str(" no_pre_desktop_blocking=");
        push_bool(out, self.no_pre_desktop_blocking_ok);
    }

    /// Appends [`Self::waterfall_lines`] joined by newlines directly into `out`, preserving any
    /// existing prefix in `out`.
    pub fn append_waterfall_into(&self, out: &mut String) {
        self.push_waterfall_header_into(out);
        for res in &self.stages {
            out.push('\n');
            push_waterfall_stage_line_into(out, res);
        }
        for v in &self.violations {
            out.push_str("\nviolation: ");
            out.push_str(v);
        }
    }

    /// Writes [`Self::waterfall_lines`] joined by newlines directly into `out`, clearing `out`
    /// first and reusing its buffer capacity with zero intermediate heap allocations.
    pub fn format_waterfall_into(&self, out: &mut String) {
        out.clear();
        self.append_waterfall_into(out);
    }

    /// Joins [`Self::waterfall_lines`] into a newline-delimited summary.
    pub fn format_waterfall(&self) -> String {
        let mut out = String::with_capacity(640 + self.violations.len() * 64);
        self.append_waterfall_into(&mut out);
        out
    }

    /// Appends the budget verdict JSON (with optional rolling history & persistence status)
    /// directly into `out`, preserving any existing prefix in `out`.
    pub fn append_json_into(
        &self,
        history: Option<&BootHistoryRing>,
        persisted: Option<(bool, &str)>,
        out: &mut String,
    ) {
        let uefi_to_frame_ms = self.stage(BootStage::UefiLoader).actual_us.and_then(|u| {
            self.stage(BootStage::DesktopInteractive)
                .actual_us
                .map(|d| (u + d) / 1000)
        });
        out.push_str("{\"profile\":");
        push_json_str(out, self.profile.as_str());
        out.push_str(",\"passed\":");
        push_bool(out, self.passed);
        out.push_str(",\"monotonic_ok\":");
        push_bool(out, self.monotonic_ok);
        out.push_str(",\"no_pre_desktop_blocking_ok\":");
        push_bool(out, self.no_pre_desktop_blocking_ok);
        out.push_str(",\"target_first_pixel_ms\":");
        push_u64(out, COLD_BOOT_TARGET_MS);
        out.push_str(",\"uefi_to_first_frame_ms\":");
        push_opt_u64(out, uefi_to_frame_ms);
        out.push_str(",\"stages\":[");
        for (idx, s) in self.stages.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"stage\":");
            push_json_str(out, s.stage.as_str());
            out.push_str(",\"actual_us\":");
            push_opt_u64(out, s.actual_us);
            out.push_str(",\"budget_us\":");
            push_u64(out, s.budget_us);
            out.push_str(",\"headroom_us\":");
            push_opt_i64(out, s.headroom_us);
            out.push_str(",\"overrun_us\":");
            push_u64(out, s.overrun_us);
            out.push_str(",\"utilization_pct\":");
            push_opt_u64(out, s.utilization_pct);
            out.push_str(",\"status\":");
            push_json_str(out, s.status.as_str());
            out.push('}');
        }
        out.push_str("],\"missing_stages\":[");
        write_stage_list(out, &self.missing_stages);
        out.push_str("],\"failed_stages\":[");
        write_stage_list(out, &self.failed_stages);
        out.push_str("],\"violations\":[");
        write_string_list(out, &self.violations);
        out.push_str("],\"waterfall\":[\"");
        self.push_waterfall_header_into(out);
        out.push('"');
        for res in &self.stages {
            out.push_str(",\"");
            push_waterfall_stage_line_into(out, res);
            out.push('"');
        }
        for v in &self.violations {
            out.push_str(",\"violation: ");
            push_json_str_body(out, v);
            out.push('"');
        }
        out.push(']');
        if let Some(ring) = history {
            out.push_str(",\"history\":");
            ring.append_json_into(out);
        }
        if let Some((ok, note)) = persisted {
            out.push_str(",\"persisted\":");
            push_bool(out, ok);
            out.push_str(",\"persist_note\":");
            push_json_str(out, note);
        }
        out.push_str("}\n");
    }

    /// Writes the budget verdict JSON (with optional rolling history & persistence status)
    /// directly into `out`, clearing `out` first and reusing its buffer capacity.
    pub fn write_json_into(
        &self,
        history: Option<&BootHistoryRing>,
        persisted: Option<(bool, &str)>,
        out: &mut String,
    ) {
        out.clear();
        self.append_json_into(history, persisted, out);
    }

    /// Serializes the budget verdict and waterfall summary to JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1536);
        self.append_json_into(None, None, &mut out);
        out
    }

    /// Serializes the budget verdict, waterfall summary, and rolling history ring together.
    pub fn to_json_with_history(&self, history: &BootHistoryRing) -> String {
        let mut out = String::with_capacity(3072);
        self.append_json_into(Some(history), None, &mut out);
        out
    }

    /// Serializes verdict, rolling history, and optional persistence status to JSON.
    pub fn to_json_with_history_and_persist(
        &self,
        history: &BootHistoryRing,
        persisted: Option<(bool, &str)>,
    ) -> String {
        let mut out = String::with_capacity(3072);
        self.append_json_into(Some(history), persisted, &mut out);
        out
    }
}

fn push_waterfall_stage_line_into(out: &mut String, res: &StageBudgetResult) {
    const SPACES: &str = "                   ";
    const HASHES: &str = "################";
    const BANGS: &str = "!!!!!!!!!!!!!!!!";
    const DOTS: &str = "................";

    let budget_ms_tenths = res.budget_us / 100;
    let stage_name = res.stage.as_str();
    let status_name = res.status.as_str();
    out.push_str(stage_name);
    if stage_name.len() < 19 {
        out.push_str(&SPACES[..19 - stage_name.len()]);
    }
    out.push(' ');
    out.push_str(status_name);
    if status_name.len() < 11 {
        out.push_str(&SPACES[..11 - status_name.len()]);
    }
    out.push_str(" [");
    match res.utilization_pct {
        Some(pct) => {
            let filled = ((pct.min(100) * 16 + 50) / 100) as usize;
            let fill_src = if res.overrun_us > 0 { BANGS } else { HASHES };
            out.push_str(&fill_src[..filled]);
            out.push_str(&DOTS[..16 - filled]);
        }
        None => out.push_str("????????????????"),
    }
    out.push_str("] ");
    match res.actual_us {
        Some(actual) => {
            let actual_ms_tenths = actual / 100;
            push_u64(out, actual_ms_tenths / 10);
            out.push('.');
            out.push((b'0' + (actual_ms_tenths % 10) as u8) as char);
            out.push_str("ms/");
            push_u64(out, budget_ms_tenths / 10);
            out.push('.');
            out.push((b'0' + (budget_ms_tenths % 10) as u8) as char);
            out.push_str("ms ");
            let signed_delta = res.headroom_us.unwrap_or(0);
            if signed_delta >= 0 {
                let d = signed_delta as u64;
                out.push_str("headroom=");
                push_u64(out, d / 1000);
                out.push('.');
                out.push((b'0' + ((d % 1000) / 100) as u8) as char);
                out.push_str("ms");
            } else {
                let over = signed_delta.unsigned_abs();
                out.push_str("overrun=+");
                push_u64(out, over / 1000);
                out.push('.');
                out.push((b'0' + ((over % 1000) / 100) as u8) as char);
                out.push_str("ms");
            }
            out.push_str(" (");
            push_u64(out, res.utilization_pct.unwrap_or(0));
            out.push_str("%)");
        }
        None => {
            out.push_str("missing/");
            push_u64(out, budget_ms_tenths / 10);
            out.push('.');
            out.push((b'0' + (budget_ms_tenths % 10) as u8) as char);
            out.push_str("ms");
        }
    }
}

/// Configurable relative (`pct`) and absolute (`us`) regression gate thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegressionThresholds {
    /// Allowed relative slowdown in whole percent before flagging a regression.
    pub max_regression_pct: u32,
    /// Minimum absolute slowdown in microseconds required to flag a regression (jitter floor).
    pub max_regression_us: u64,
}

impl Default for RegressionThresholds {
    fn default() -> Self {
        Self {
            max_regression_pct: 10,
            max_regression_us: 10_000,
        }
    }
}

impl RegressionThresholds {
    /// Constructs explicit regression thresholds (`max_regression_pct`, `max_regression_us`).
    pub const fn new(max_regression_pct: u32, max_regression_us: u64) -> Self {
        Self {
            max_regression_pct,
            max_regression_us,
        }
    }

    /// Computes allowed slowdown (`us`) for a baseline stage duration (`max(abs_us, pct_us)`).
    pub fn allowed_delta_us(self, baseline_us: u64) -> u64 {
        let rel_us = ((baseline_us as u128).saturating_mul(self.max_regression_pct as u128) / 100)
            .min(u64::MAX as u128) as u64;
        self.max_regression_us.max(rel_us)
    }
}

/// Outcome for a single stage in [`compare_boot_traces`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageCompareStatus {
    /// Candidate is strictly faster than baseline (`delta_us < 0`).
    Improved,
    /// Candidate matches baseline (`delta_us == 0`).
    Unchanged,
    /// Candidate is slower than baseline, but within `allowed_delta_us`.
    WithinTolerance,
    /// Candidate slowdown exceeded both relative (`pct`) and absolute (`us`) thresholds.
    Regressed,
    /// Baseline reported the stage, but candidate dropped or invalidated it.
    MissingInCandidate,
    /// Baseline lacked the stage, and candidate populated it.
    NewInCandidate,
    /// Stage is absent in both baseline and candidate.
    MissingBoth,
}

impl StageCompareStatus {
    /// Stable lowercase JSON/display label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Improved => "improved",
            Self::Unchanged => "unchanged",
            Self::WithinTolerance => "within_tolerance",
            Self::Regressed => "regressed",
            Self::MissingInCandidate => "missing_in_candidate",
            Self::NewInCandidate => "new_in_candidate",
            Self::MissingBoth => "missing_both",
        }
    }
}

/// Per-stage baseline-vs-candidate delta metrics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageComparison {
    /// Stage being compared.
    pub stage: BootStage,
    /// Baseline stage duration in microseconds.
    pub baseline_us: Option<u64>,
    /// Candidate stage duration in microseconds.
    pub candidate_us: Option<u64>,
    /// Signed change (`candidate_us - baseline_us`), negative when faster.
    pub delta_us: Option<i64>,
    /// Signed relative change in basis points (`100` == `+1.00%`), `None` if baseline is `0` or absent.
    pub delta_bps: Option<i64>,
    /// Allowed slowdown tolerance (`us`) derived from [`RegressionThresholds`].
    pub allowed_delta_us: Option<u64>,
    /// `true` when this stage violated regression rules.
    pub regressed: bool,
    /// Detailed classification.
    pub status: StageCompareStatus,
}

/// Full stage-by-stage regression comparison between a baseline and candidate [`ColdBootTrace`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BootTraceComparison {
    /// Thresholds applied to all stages.
    pub thresholds: RegressionThresholds,
    /// `true` when at least one stage is comparable and no stage/invariant failed.
    pub passed: bool,
    /// Candidate trace monotonicity validity.
    pub candidate_monotonic_ok: bool,
    /// Candidate trace pre-desktop blocking validity.
    pub candidate_no_pre_desktop_blocking_ok: bool,
    /// Number of stages present in both baseline and candidate.
    pub comparable_stages: usize,
    /// Most severe offending stage when `passed == false`, else `None`.
    pub worst_offending_stage: Option<BootStage>,
    /// Ordered stage deltas across [`BootStage::ALL`].
    pub stages: [StageComparison; 5],
    /// Stages that regressed quantitatively beyond `thresholds`.
    pub regressed_stages: Vec<BootStage>,
    /// Stages present in baseline that became missing in candidate.
    pub missing_in_candidate: Vec<BootStage>,
    /// Human-readable descriptions of any regressions or candidate invariant failures.
    pub violations: Vec<String>,
}

impl BootTraceComparison {
    /// Looks up the comparison entry for `stage`.
    pub const fn stage(&self, stage: BootStage) -> &StageComparison {
        &self.stages[stage.index()]
    }

    /// Appends JSON representation of the trace comparison directly into `out`, preserving any
    /// existing prefix in `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"passed\":");
        push_bool(out, self.passed);
        out.push_str(",\"candidate_monotonic_ok\":");
        push_bool(out, self.candidate_monotonic_ok);
        out.push_str(",\"candidate_no_pre_desktop_blocking_ok\":");
        push_bool(out, self.candidate_no_pre_desktop_blocking_ok);
        out.push_str(",\"comparable_stages\":");
        push_u64(out, self.comparable_stages as u64);
        out.push_str(",\"thresholds\":{\"max_regression_pct\":");
        push_u64(out, self.thresholds.max_regression_pct as u64);
        out.push_str(",\"max_regression_us\":");
        push_u64(out, self.thresholds.max_regression_us);
        out.push_str("},\"worst_offending_stage\":");
        match self.worst_offending_stage {
            Some(st) => push_json_str(out, st.as_str()),
            None => out.push_str("null"),
        }
        out.push_str(",\"stages\":[");
        for (idx, s) in self.stages.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"stage\":");
            push_json_str(out, s.stage.as_str());
            out.push_str(",\"baseline_us\":");
            push_opt_u64(out, s.baseline_us);
            out.push_str(",\"candidate_us\":");
            push_opt_u64(out, s.candidate_us);
            out.push_str(",\"delta_us\":");
            push_opt_i64(out, s.delta_us);
            out.push_str(",\"delta_bps\":");
            push_opt_i64(out, s.delta_bps);
            out.push_str(",\"allowed_delta_us\":");
            push_opt_u64(out, s.allowed_delta_us);
            out.push_str(",\"regressed\":");
            push_bool(out, s.regressed);
            out.push_str(",\"status\":");
            push_json_str(out, s.status.as_str());
            out.push('}');
        }
        out.push_str("],\"regressed_stages\":[");
        write_stage_list(out, &self.regressed_stages);
        out.push_str("],\"missing_in_candidate\":[");
        write_stage_list(out, &self.missing_in_candidate);
        out.push_str("],\"violations\":[");
        write_string_list(out, &self.violations);
        out.push_str("]}\n");
    }

    /// Writes JSON representation of the trace comparison directly into `out`, clearing `out`
    /// first and reusing its buffer capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Serializes the comparison result to JSON for `POST /boot/budget/compare`.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1536);
        self.append_json_into(&mut out);
        out
    }
}

/// Persisted summary for a single boot stored inside [`BootHistoryRing`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootHistoryEntry {
    /// Monotonic boot sequence number (`>= 1`).
    pub boot_seq: u64,
    /// 64-bit FNV-1a hash of the kernel version/commit tag.
    pub kernel_tag_hash: u64,
    /// Budget profile active when this boot was evaluated.
    pub profile: BootBudgetProfile,
    /// Whether UEFI handoff (`LoaderTiming`) was present.
    pub has_efi_handoff: bool,
    /// Overall budget verdict (`true` = all stages within budget and invariants clean).
    pub passed: bool,
    /// Milestone and phase monotonicity verdict.
    pub monotonic_ok: bool,
    /// Pre-desktop blocking isolation verdict.
    pub no_pre_desktop_blocking_ok: bool,
    /// Recorded microsecond durations indexed by [`BootStage::index`].
    pub stage_us: [Option<u64>; 5],
}

impl BootHistoryEntry {
    /// Builds a history entry from a [`ColdBootTrace`] and its [`BootBudgetVerdict`].
    pub fn from_verdict(
        boot_seq: u64,
        kernel_tag_hash: u64,
        trace: &ColdBootTrace,
        verdict: &BootBudgetVerdict,
    ) -> Self {
        let mut stage_us = [None; 5];
        for (slot, res) in stage_us.iter_mut().zip(verdict.stages.iter()) {
            *slot = res.actual_us;
        }
        Self {
            boot_seq,
            kernel_tag_hash,
            profile: verdict.profile,
            has_efi_handoff: trace.has_efi_handoff,
            passed: verdict.passed,
            monotonic_ok: verdict.monotonic_ok,
            no_pre_desktop_blocking_ok: verdict.no_pre_desktop_blocking_ok,
            stage_us,
        }
    }

    /// Returns the recorded duration (`us`) for `stage`.
    pub const fn stage(&self, stage: BootStage) -> Option<u64> {
        self.stage_us[stage.index()]
    }
}

/// Rolling `p50` / `p95` / `max` statistics across [`BootHistoryRing`] for one [`BootStage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageRollingStats {
    /// Tracked boot stage.
    pub stage: BootStage,
    /// Number of retained entries with non-missing duration for this stage (`0..=16`).
    pub sample_count: usize,
    /// Median (`50th` percentile, nearest-rank) duration in microseconds.
    pub p50_us: Option<u64>,
    /// `95th` percentile (nearest-rank) duration in microseconds.
    pub p95_us: Option<u64>,
    /// Maximum observed duration in microseconds across the retained window.
    pub max_us: Option<u64>,
}

/// CRC32-authenticated fixed-capacity ring storing the last [`HISTORY_CAPACITY`] boot summaries (`CRNBTR01`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BootHistoryRing {
    last_seq: u64,
    entries: Vec<BootHistoryEntry>,
}

impl BootHistoryRing {
    /// Creates an empty 16-boot rolling history ring.
    pub const fn new() -> Self {
        Self {
            last_seq: 0,
            entries: Vec::new(),
        }
    }

    /// Maximum entries retained before oldest entries wrap out (`16`).
    pub const fn capacity(&self) -> usize {
        HISTORY_CAPACITY
    }

    /// Number of currently stored boot entries (`0..=16`).
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no boot entries are stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Highest assigned boot sequence number across recorded boots.
    pub const fn last_boot_seq(&self) -> u64 {
        self.last_seq
    }

    /// Next boot sequence number that [`Self::record`] will allocate.
    pub const fn next_boot_seq(&self) -> u64 {
        let next = self.last_seq.saturating_add(1);
        if next == 0 { 1 } else { next }
    }

    /// Chronological slice (oldest -> newest) of retained boot entries.
    pub fn entries(&self) -> &[BootHistoryEntry] {
        &self.entries
    }

    /// Most recently recorded boot entry, if any.
    pub fn latest(&self) -> Option<&BootHistoryEntry> {
        self.entries.last()
    }

    /// Appends `entry`, evicting the oldest entry if the ring is already at [`HISTORY_CAPACITY`].
    pub fn push(&mut self, mut entry: BootHistoryEntry) {
        if entry.boot_seq == 0 {
            entry.boot_seq = self.next_boot_seq();
        }
        self.last_seq = self.last_seq.max(entry.boot_seq);
        if self.entries.len() == HISTORY_CAPACITY {
            self.entries.rotate_left(1);
            *self.entries.last_mut().expect("non-empty ring") = entry;
            return;
        }
        if self.entries.is_empty() {
            self.entries.reserve_exact(HISTORY_CAPACITY);
        }
        if self.entries.len() > HISTORY_CAPACITY {
            let excess = self.entries.len() + 1 - HISTORY_CAPACITY;
            self.entries.drain(..excess);
        }
        self.entries.push(entry);
    }

    /// Replaces the most recent entry if its `boot_seq` equals `entry.boot_seq`, else pushes a new one.
    pub fn upsert_latest(&mut self, entry: BootHistoryEntry) {
        if let Some(last) = self.entries.last_mut()
            && last.boot_seq == entry.boot_seq
        {
            *last = entry;
            self.last_seq = self.last_seq.max(entry.boot_seq);
            return;
        }
        self.push(entry);
    }

    /// Evaluates `trace` against `profile`, appends a new sequence entry, and returns it with
    /// zero intermediate heap allocations even on failing or incomplete boot traces.
    pub fn record(
        &mut self,
        kernel_tag_hash: u64,
        trace: &ColdBootTrace,
        profile: BootBudgetProfile,
    ) -> &BootHistoryEntry {
        let seq = self.next_boot_seq();
        let summary = evaluate_boot_budget_summary(trace, profile);
        let mut stage_us = [None; 5];
        for (slot, res) in stage_us.iter_mut().zip(summary.stages.iter()) {
            *slot = res.actual_us;
        }
        let entry = BootHistoryEntry {
            boot_seq: seq,
            kernel_tag_hash,
            profile: summary.profile,
            has_efi_handoff: trace.has_efi_handoff,
            passed: summary.passed,
            monotonic_ok: summary.monotonic_ok,
            no_pre_desktop_blocking_ok: summary.no_pre_desktop_blocking_ok,
            stage_us,
        };
        self.push(entry);
        self.entries.last().expect("entry pushed")
    }

    /// Computes rolling `p50`, `p95`, and `max` durations for `stage` across retained entries.
    pub fn stage_stats(&self, stage: BootStage) -> StageRollingStats {
        let mut samples = [0u64; HISTORY_CAPACITY];
        let mut count = 0usize;
        for entry in &self.entries {
            if let Some(us) = entry.stage(stage) {
                samples[count] = us;
                count += 1;
            }
        }
        if count == 0 {
            return StageRollingStats {
                stage,
                sample_count: 0,
                p50_us: None,
                p95_us: None,
                max_us: None,
            };
        }
        let slice = &mut samples[..count];
        slice.sort_unstable();
        let p50_idx = (count * 50).div_ceil(100).saturating_sub(1);
        let p95_idx = (count * 95).div_ceil(100).saturating_sub(1);
        StageRollingStats {
            stage,
            sample_count: count,
            p50_us: Some(slice[p50_idx]),
            p95_us: Some(slice[p95_idx]),
            max_us: Some(slice[count - 1]),
        }
    }

    /// Computes rolling `p50` / `p95` / `max` statistics for every [`BootStage`] in a single pass.
    pub fn all_stage_stats(&self) -> [StageRollingStats; 5] {
        let mut samples = [[0u64; HISTORY_CAPACITY]; 5];
        let mut counts = [0usize; 5];
        for entry in &self.entries {
            for s_idx in 0..5 {
                if let Some(us) = entry.stage_us[s_idx] {
                    samples[s_idx][counts[s_idx]] = us;
                    counts[s_idx] += 1;
                }
            }
        }
        let mut out = [StageRollingStats {
            stage: BootStage::UefiLoader,
            sample_count: 0,
            p50_us: None,
            p95_us: None,
            max_us: None,
        }; 5];
        for (idx, stage) in BootStage::ALL.iter().copied().enumerate() {
            let count = counts[idx];
            if count == 0 {
                out[idx] = StageRollingStats {
                    stage,
                    sample_count: 0,
                    p50_us: None,
                    p95_us: None,
                    max_us: None,
                };
            } else {
                let slice = &mut samples[idx][..count];
                slice.sort_unstable();
                let p50_idx = (count * 50).div_ceil(100).saturating_sub(1);
                let p95_idx = (count * 95).div_ceil(100).saturating_sub(1);
                out[idx] = StageRollingStats {
                    stage,
                    sample_count: count,
                    p50_us: Some(slice[p50_idx]),
                    p95_us: Some(slice[p95_idx]),
                    max_us: Some(slice[count - 1]),
                };
            }
        }
        out
    }

    /// Writes the `CRNBTR01` binary ring encoding directly into reusable `out` without reallocating.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        let count = self.entries.len();
        if count > HISTORY_CAPACITY {
            return Err("boot history exceeds 16-entry ring capacity");
        }
        for entry in &self.entries {
            if entry.boot_seq == 0 {
                return Err("boot history entry boot_seq must be non-zero");
            }
        }
        let total = HISTORY_HEADER_BYTES + count * HISTORY_ENTRY_BYTES + HISTORY_TRAILER_BYTES;
        out.clear();
        out.resize(total, 0);
        out[..8].copy_from_slice(&HISTORY_MAGIC);
        out[8] = HISTORY_VERSION;
        out[9] = count as u8;
        out[12..20].copy_from_slice(&self.last_seq.to_le_bytes());

        for (i, entry) in self.entries.iter().enumerate() {
            let start = HISTORY_HEADER_BYTES + i * HISTORY_ENTRY_BYTES;
            let rec = &mut out[start..start + HISTORY_ENTRY_BYTES];
            rec[0..8].copy_from_slice(&entry.boot_seq.to_le_bytes());
            rec[8..16].copy_from_slice(&entry.kernel_tag_hash.to_le_bytes());
            rec[16] = entry.profile.to_u8();
            rec[17] = u8::from(entry.has_efi_handoff)
                | (u8::from(entry.passed) << 1)
                | (u8::from(entry.monotonic_ok) << 2)
                | (u8::from(entry.no_pre_desktop_blocking_ok) << 3);
            let mut present_mask = 0u8;
            for (idx, val) in entry.stage_us.iter().enumerate() {
                if let Some(v) = val {
                    present_mask |= 1u8 << idx;
                    rec[20 + idx * 8..28 + idx * 8].copy_from_slice(&v.to_le_bytes());
                }
            }
            rec[18] = present_mask;
            let entry_crc = crc32_ieee(&rec[..60]);
            rec[60..64].copy_from_slice(&entry_crc.to_le_bytes());
        }
        let body_end = total - HISTORY_TRAILER_BYTES;
        let outer_crc = crc32_ieee(&out[..body_end]);
        out[body_end..total].copy_from_slice(&outer_crc.to_le_bytes());
        Ok(())
    }

    /// Encodes the ring as a CRC32-authenticated `CRNBTR01` binary payload.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let total = HISTORY_HEADER_BYTES
            + self.entries.len().min(HISTORY_CAPACITY) * HISTORY_ENTRY_BYTES
            + HISTORY_TRAILER_BYTES;
        let mut out = Vec::with_capacity(total);
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Atomically validates and decodes a `CRNBTR01` payload directly into `self`, reusing
    /// existing `Vec` capacity with zero steady-state allocations. Leaves `self` untouched on error.
    pub fn decode_into(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let min_len = HISTORY_HEADER_BYTES + HISTORY_TRAILER_BYTES;
        let max_len = min_len + HISTORY_CAPACITY * HISTORY_ENTRY_BYTES;
        if bytes.len() < min_len || bytes.len() > max_len {
            return Err("invalid boot history size");
        }
        if bytes[..8] != HISTORY_MAGIC {
            return Err("invalid boot history magic");
        }
        if bytes[8] != HISTORY_VERSION {
            return Err("unsupported boot history version");
        }
        let count = bytes[9] as usize;
        if count > HISTORY_CAPACITY {
            return Err("boot history count exceeds capacity");
        }
        if bytes[10] != 0 || bytes[11] != 0 {
            return Err("non-zero reserved boot history header bytes");
        }
        let expected_len =
            HISTORY_HEADER_BYTES + count * HISTORY_ENTRY_BYTES + HISTORY_TRAILER_BYTES;
        if bytes.len() != expected_len {
            return Err("boot history byte length mismatch");
        }

        let body = &bytes[..bytes.len() - 4];
        let want_outer_crc = le_u32(&bytes[bytes.len() - 4..]);
        if crc32_ieee(body) != want_outer_crc {
            return Err("boot history outer CRC32 mismatch");
        }

        let last_seq = le_u64(&body[12..20]);
        let (chunks, _) = body[HISTORY_HEADER_BYTES..].as_chunks::<HISTORY_ENTRY_BYTES>();
        let mut prev_seq = 0u64;
        for rec in chunks {
            let want_rec_crc = le_u32(&rec[60..64]);
            if crc32_ieee(&rec[..60]) != want_rec_crc {
                return Err("boot history entry CRC32 mismatch");
            }
            let boot_seq = le_u64(&rec[0..8]);
            if boot_seq == 0 || boot_seq <= prev_seq || boot_seq > last_seq {
                return Err("invalid boot history sequence ordering");
            }
            prev_seq = boot_seq;
            let _ = BootBudgetProfile::from_u8(rec[16])?;
            let flags = rec[17];
            if (flags & !0x0F) != 0 {
                return Err("corrupt boot history flags");
            }
            let present_mask = rec[18];
            if (present_mask & !0x1F) != 0 || rec[19] != 0 {
                return Err("corrupt boot history mask or reserved byte");
            }
            for idx in 0..5 {
                let raw = le_u64(&rec[20 + idx * 8..28 + idx * 8]);
                if (present_mask & (1u8 << idx)) == 0 && raw != 0 {
                    return Err("corrupt unused stage duration");
                }
            }
        }

        self.entries.clear();
        self.entries.reserve(count);
        for rec in chunks {
            let boot_seq = le_u64(&rec[0..8]);
            let kernel_tag_hash = le_u64(&rec[8..16]);
            let profile = BootBudgetProfile::from_u8(rec[16]).expect("prevalidated");
            let flags = rec[17];
            let present_mask = rec[18];
            let mut stage_us = [None; 5];
            for (idx, slot) in stage_us.iter_mut().enumerate() {
                if (present_mask & (1u8 << idx)) != 0 {
                    *slot = Some(le_u64(&rec[20 + idx * 8..28 + idx * 8]));
                }
            }
            self.entries.push(BootHistoryEntry {
                boot_seq,
                kernel_tag_hash,
                profile,
                has_efi_handoff: (flags & 0x01) != 0,
                passed: (flags & 0x02) != 0,
                monotonic_ok: (flags & 0x04) != 0,
                no_pre_desktop_blocking_ok: (flags & 0x08) != 0,
                stage_us,
            });
        }
        self.last_seq = last_seq;
        Ok(())
    }

    /// Validates magic, wire bounds, outer CRC32, and every per-record CRC32 fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut ring = Self::new();
        ring.decode_into(bytes)?;
        Ok(ring)
    }

    /// Decodes persisted bytes into `self` reusing existing capacity, or clears `self` cleanly on
    /// error and returns the failure reason.
    pub fn decode_recover_into(&mut self, bytes: &[u8]) -> Option<&'static str> {
        match self.decode_into(bytes) {
            Ok(()) => None,
            Err(err) => {
                self.last_seq = 0;
                self.entries.clear();
                Some(err)
            }
        }
    }

    /// Decodes persisted bytes or recovers fail-closed by resetting to an empty ring.
    pub fn decode_recover(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(ring) => (ring, None),
            Err(err) => (Self::new(), Some(err)),
        }
    }

    /// Appends rolling percentiles (`p50`/`p95`/`max`) and retained entries directly into `out`,
    /// preserving any existing prefix in `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"magic\":\"CRNBTR01\",\"capacity\":");
        push_u64(out, HISTORY_CAPACITY as u64);
        out.push_str(",\"count\":");
        push_u64(out, self.entries.len() as u64);
        out.push_str(",\"last_boot_seq\":");
        push_u64(out, self.last_seq);
        out.push_str(",\"stage_stats\":[");
        for (idx, st) in self.all_stage_stats().iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"stage\":");
            push_json_str(out, st.stage.as_str());
            out.push_str(",\"sample_count\":");
            push_u64(out, st.sample_count as u64);
            out.push_str(",\"p50_us\":");
            push_opt_u64(out, st.p50_us);
            out.push_str(",\"p95_us\":");
            push_opt_u64(out, st.p95_us);
            out.push_str(",\"max_us\":");
            push_opt_u64(out, st.max_us);
            out.push('}');
        }
        out.push_str("],\"entries\":[");
        for (idx, e) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"boot_seq\":");
            push_u64(out, e.boot_seq);
            out.push_str(",\"kernel_tag_hash\":\"");
            push_hex_u64(out, e.kernel_tag_hash);
            out.push_str("\",\"profile\":");
            push_json_str(out, e.profile.as_str());
            out.push_str(",\"has_efi_handoff\":");
            push_bool(out, e.has_efi_handoff);
            out.push_str(",\"passed\":");
            push_bool(out, e.passed);
            out.push_str(",\"monotonic_ok\":");
            push_bool(out, e.monotonic_ok);
            out.push_str(",\"no_pre_desktop_blocking_ok\":");
            push_bool(out, e.no_pre_desktop_blocking_ok);
            out.push_str(",\"stage_us\":{");
            for (s_idx, st) in BootStage::ALL.iter().enumerate() {
                if s_idx > 0 {
                    out.push(',');
                }
                push_json_str(out, st.as_str());
                out.push(':');
                push_opt_u64(out, e.stage_us[s_idx]);
            }
            out.push_str("}}");
        }
        out.push_str("]}");
    }

    /// Writes rolling percentiles (`p50`/`p95`/`max`) and retained entries directly into `out`,
    /// clearing `out` first and reusing its buffer capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Serializes rolling percentiles (`p50`/`p95`/`max`) and retained entries to JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        self.append_json_into(&mut out);
        out
    }
}

/// Computes a deterministic 64-bit FNV-1a hash for kernel version or commit strings.
pub const fn hash_kernel_tag(tag: &str) -> u64 {
    let bytes = tag.as_bytes();
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
        i += 1;
    }
    h
}

/// Extracts the 5 tracked stage durations (`us`) from a [`ColdBootTrace`].
pub fn extract_stage_durations(trace: &ColdBootTrace) -> [Option<u64>; 5] {
    let m = &trace.milestones;
    let d = &trace.stage_durations_us;
    let uefi_loader = if trace.has_efi_handoff {
        d.efi_total_us
            .or_else(|| diff_checked(m.efi_entry_us, m.uefi_exit_us))
    } else {
        None
    };
    let kernel_early = d.kernel_to_smp_us.or_else(|| {
        m.smp_ready_us
            .and_then(|s| s.checked_sub(m.kernel_entry_us))
    });
    let desktop_interactive = m
        .first_desktop_frame_us
        .and_then(|f| f.checked_sub(m.kernel_entry_us));
    let net_milestone = m.dns_ready_us.or(m.dhcp_ready_us).or(m.ipv4_ready_us);
    let network_ready = if trace.has_efi_handoff {
        diff_checked(m.efi_entry_us, net_milestone)
    } else {
        None
    };
    let first_guest_pixel = if trace.has_efi_handoff {
        d.efi_to_first_app_pixel_us
            .or_else(|| diff_checked(m.efi_entry_us, m.first_app_pixel_us))
    } else {
        None
    };
    [
        uefi_loader,
        kernel_early,
        desktop_interactive,
        network_ready,
        first_guest_pixel,
    ]
}

/// Stack-allocated zero-allocation cold-boot budget verdict summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootBudgetSummary {
    /// Profile applied to obtain this summary.
    pub profile: BootBudgetProfile,
    /// `true` only when monotonicity, pre-desktop ordering, and all 5 stage budgets pass.
    pub passed: bool,
    /// `true` when `tsc_hz > 0`, milestone ordering, phase order, and derived durations are valid.
    pub monotonic_ok: bool,
    /// `true` when no deferred background work ran before `first_desktop_frame_us`.
    pub no_pre_desktop_blocking_ok: bool,
    /// Ordered evaluation results for [`BootStage::ALL`].
    pub stages: [StageBudgetResult; 5],
    /// Bitmask of missing stages indexed by [`BootStage::index`].
    pub missing_mask: u8,
    /// Bitmask of over-budget stages indexed by [`BootStage::index`].
    pub failed_mask: u8,
}

/// Evaluates a [`ColdBootTrace`] against `profile` with strictly zero heap allocations (even on
/// budget failures or invariant violations).
pub fn evaluate_boot_budget_summary(
    trace: &ColdBootTrace,
    profile: BootBudgetProfile,
) -> BootBudgetSummary {
    let mut dummy = [StageBudgetResult {
        stage: BootStage::UefiLoader,
        actual_us: None,
        budget_us: 0,
        headroom_us: None,
        overrun_us: 0,
        utilization_pct: None,
        status: StageStatus::Missing,
    }; 5];
    let (monotonic_ok, no_pre_desktop_blocking_ok, missing_mask, failed_mask) =
        evaluate_boot_budget_core(trace, profile, &mut dummy, None, None, None);
    BootBudgetSummary {
        profile,
        passed: monotonic_ok && no_pre_desktop_blocking_ok && missing_mask == 0 && failed_mask == 0,
        monotonic_ok,
        no_pre_desktop_blocking_ok,
        stages: dummy,
        missing_mask,
        failed_mask,
    }
}

/// Evaluates a [`ColdBootTrace`] directly into caller-owned `out`, reusing all vector and
/// violation `String` capacities with zero steady-state heap allocations.
pub fn evaluate_boot_budget_into(
    trace: &ColdBootTrace,
    profile: BootBudgetProfile,
    out: &mut BootBudgetVerdict,
) {
    out.profile = profile;
    out.missing_stages.clear();
    out.failed_stages.clear();
    let mut viol_pool = ViolationPool::new(&mut out.violations);
    let (monotonic_ok, no_pre_desktop_blocking_ok, _, _) = evaluate_boot_budget_core(
        trace,
        profile,
        &mut out.stages,
        Some(&mut out.missing_stages),
        Some(&mut out.failed_stages),
        Some(&mut viol_pool),
    );
    viol_pool.finish();
    out.monotonic_ok = monotonic_ok;
    out.no_pre_desktop_blocking_ok = no_pre_desktop_blocking_ok;
    out.passed = monotonic_ok
        && no_pre_desktop_blocking_ok
        && out.missing_stages.is_empty()
        && out.failed_stages.is_empty();
}

/// Evaluates a [`ColdBootTrace`] fail-closed against `profile`.
pub fn evaluate_boot_budget(
    trace: &ColdBootTrace,
    profile: BootBudgetProfile,
) -> BootBudgetVerdict {
    let mut verdict = BootBudgetVerdict {
        profile,
        passed: false,
        monotonic_ok: false,
        no_pre_desktop_blocking_ok: false,
        stages: [StageBudgetResult {
            stage: BootStage::UefiLoader,
            actual_us: None,
            budget_us: 0,
            headroom_us: None,
            overrun_us: 0,
            utilization_pct: None,
            status: StageStatus::Missing,
        }; 5],
        missing_stages: Vec::new(),
        failed_stages: Vec::new(),
        violations: Vec::new(),
    };
    evaluate_boot_budget_into(trace, profile, &mut verdict);
    verdict
}

struct ViolationPool<'a> {
    vec: &'a mut Vec<String>,
    used: usize,
}

impl<'a> ViolationPool<'a> {
    fn new(vec: &'a mut Vec<String>) -> Self {
        Self { vec, used: 0 }
    }

    #[inline]
    fn slot(&mut self, cap_hint: usize) -> &mut String {
        let idx = self.used;
        self.used += 1;
        if idx < self.vec.len() {
            let s = &mut self.vec[idx];
            s.clear();
            s
        } else {
            self.vec.push(String::with_capacity(cap_hint));
            &mut self.vec[idx]
        }
    }

    #[inline]
    fn push_static(&mut self, msg: &str) {
        let s = self.slot(msg.len());
        s.push_str(msg);
    }

    fn finish(self) {
        self.vec.truncate(self.used);
    }
}

fn evaluate_boot_budget_core(
    trace: &ColdBootTrace,
    profile: BootBudgetProfile,
    results: &mut [StageBudgetResult; 5],
    mut missing_stages: Option<&mut Vec<BootStage>>,
    mut failed_stages: Option<&mut Vec<BootStage>>,
    mut violations: Option<&mut ViolationPool<'_>>,
) -> (bool, bool, u8, u8) {
    let inv = check_trace_invariants_into(trace, violations.as_deref_mut());
    let budgets = profile.budgets();
    let extracted = extract_stage_durations(trace);
    let mut missing_mask = 0u8;
    let mut failed_mask = 0u8;

    for (idx, stage) in BootStage::ALL.iter().copied().enumerate() {
        let budget_us = budgets.for_stage(stage);
        let stage_inverted = inv.inverted_stages[idx];
        let actual_us = if stage_inverted { None } else { extracted[idx] };
        results[idx] = match actual_us {
            None => {
                missing_mask |= 1u8 << idx;
                if let Some(ref mut v) = missing_stages {
                    v.push(stage);
                }
                if let Some(ref mut viols) = violations {
                    let st = stage.as_str();
                    let s = viols.slot(31 + st.len());
                    s.push_str("missing required milestone for ");
                    s.push_str(st);
                }
                StageBudgetResult {
                    stage,
                    actual_us: None,
                    budget_us,
                    headroom_us: None,
                    overrun_us: 0,
                    utilization_pct: None,
                    status: StageStatus::Missing,
                }
            }
            Some(actual) => {
                let diff = budget_us as i128 - actual as i128;
                let headroom_us = Some(diff.clamp(i64::MIN as i128, i64::MAX as i128) as i64);
                let utilization_pct = if budget_us == 0 {
                    Some(if actual == 0 { 0 } else { 100 })
                } else {
                    Some(((actual as u128 * 100) / budget_us as u128).min(u64::MAX as u128) as u64)
                };
                let overrun_us = actual.saturating_sub(budget_us);
                let status = if overrun_us == 0 {
                    StageStatus::Pass
                } else {
                    failed_mask |= 1u8 << idx;
                    if let Some(ref mut v) = failed_stages {
                        v.push(stage);
                    }
                    if let Some(ref mut viols) = violations {
                        let st = stage.as_str();
                        let s = viols.slot(96 + st.len());
                        s.push_str(st);
                        s.push_str(" exceeded budget: actual=");
                        push_u64(s, actual);
                        s.push_str("us budget=");
                        push_u64(s, budget_us);
                        s.push_str("us overrun=");
                        push_u64(s, overrun_us);
                        s.push_str("us");
                    }
                    StageStatus::OverBudget
                };
                StageBudgetResult {
                    stage,
                    actual_us: Some(actual),
                    budget_us,
                    headroom_us,
                    overrun_us,
                    utilization_pct,
                    status,
                }
            }
        };
    }

    (
        inv.monotonic_ok,
        inv.no_pre_desktop_blocking_ok,
        missing_mask,
        failed_mask,
    )
}

/// Stack-allocated zero-allocation regression comparison summary between baseline and candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootTraceComparisonSummary {
    pub thresholds: RegressionThresholds,
    pub passed: bool,
    pub candidate_monotonic_ok: bool,
    pub candidate_no_pre_desktop_blocking_ok: bool,
    pub comparable_stages: usize,
    pub worst_offending_stage: Option<BootStage>,
    pub stages: [StageComparison; 5],
    pub regressed_mask: u8,
    pub missing_mask: u8,
}

/// Compares `baseline` and `candidate` traces against `thresholds` with zero heap allocations.
pub fn compare_boot_traces_summary(
    baseline: &ColdBootTrace,
    candidate: &ColdBootTrace,
    thresholds: RegressionThresholds,
) -> BootTraceComparisonSummary {
    let mut stages = [StageComparison {
        stage: BootStage::UefiLoader,
        baseline_us: None,
        candidate_us: None,
        delta_us: None,
        delta_bps: None,
        allowed_delta_us: None,
        regressed: false,
        status: StageCompareStatus::MissingBoth,
    }; 5];
    let (
        monotonic_ok,
        no_pre_desktop_blocking_ok,
        comparable_stages,
        worst_offending_stage,
        regressed_mask,
        missing_mask,
        passed,
    ) = compare_boot_traces_core(
        baseline,
        candidate,
        thresholds,
        &mut stages,
        None,
        None,
        None,
    );
    BootTraceComparisonSummary {
        thresholds,
        passed,
        candidate_monotonic_ok: monotonic_ok,
        candidate_no_pre_desktop_blocking_ok: no_pre_desktop_blocking_ok,
        comparable_stages,
        worst_offending_stage,
        stages,
        regressed_mask,
        missing_mask,
    }
}

/// Compares `baseline` and `candidate` traces stage-by-stage directly into `out`, reusing all
/// vector and violation `String` capacities with zero steady-state heap allocations.
pub fn compare_boot_traces_into(
    baseline: &ColdBootTrace,
    candidate: &ColdBootTrace,
    thresholds: RegressionThresholds,
    out: &mut BootTraceComparison,
) {
    out.thresholds = thresholds;
    out.regressed_stages.clear();
    out.missing_in_candidate.clear();
    let mut viol_pool = ViolationPool::new(&mut out.violations);
    let (
        monotonic_ok,
        no_pre_desktop_blocking_ok,
        comparable_stages,
        worst_offending_stage,
        _,
        _,
        passed,
    ) = compare_boot_traces_core(
        baseline,
        candidate,
        thresholds,
        &mut out.stages,
        Some(&mut out.regressed_stages),
        Some(&mut out.missing_in_candidate),
        Some(&mut viol_pool),
    );
    viol_pool.finish();
    out.passed = passed;
    out.candidate_monotonic_ok = monotonic_ok;
    out.candidate_no_pre_desktop_blocking_ok = no_pre_desktop_blocking_ok;
    out.comparable_stages = comparable_stages;
    out.worst_offending_stage = worst_offending_stage;
}

/// Compares `baseline` and `candidate` traces stage-by-stage against `thresholds`.
pub fn compare_boot_traces(
    baseline: &ColdBootTrace,
    candidate: &ColdBootTrace,
    thresholds: RegressionThresholds,
) -> BootTraceComparison {
    let mut cmp = BootTraceComparison {
        thresholds,
        passed: false,
        candidate_monotonic_ok: false,
        candidate_no_pre_desktop_blocking_ok: false,
        comparable_stages: 0,
        worst_offending_stage: None,
        stages: [StageComparison {
            stage: BootStage::UefiLoader,
            baseline_us: None,
            candidate_us: None,
            delta_us: None,
            delta_bps: None,
            allowed_delta_us: None,
            regressed: false,
            status: StageCompareStatus::MissingBoth,
        }; 5],
        regressed_stages: Vec::new(),
        missing_in_candidate: Vec::new(),
        violations: Vec::new(),
    };
    compare_boot_traces_into(baseline, candidate, thresholds, &mut cmp);
    cmp
}

fn compare_boot_traces_core(
    baseline: &ColdBootTrace,
    candidate: &ColdBootTrace,
    thresholds: RegressionThresholds,
    comparisons: &mut [StageComparison; 5],
    mut regressed_stages: Option<&mut Vec<BootStage>>,
    mut missing_in_candidate: Option<&mut Vec<BootStage>>,
    mut violations: Option<&mut ViolationPool<'_>>,
) -> (bool, bool, usize, Option<BootStage>, u8, u8, bool) {
    let base_us = extract_stage_durations(baseline);
    let cand_us = extract_stage_durations(candidate);
    let inv = check_trace_invariants_into(candidate, violations.as_deref_mut());

    let mut regressed_mask = 0u8;
    let mut missing_mask = 0u8;
    let mut comparable_stages = 0usize;
    let mut worst: Option<(bool, u64, u64, i64, BootStage)> = None;

    for (idx, stage) in BootStage::ALL.iter().copied().enumerate() {
        let b = base_us[idx];
        let c = if inv.inverted_stages[idx] {
            None
        } else {
            cand_us[idx]
        };
        comparisons[idx] = match (b, c) {
            (Some(base), Some(cand)) => {
                comparable_stages += 1;
                let diff = cand as i128 - base as i128;
                let delta_us = diff.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
                let delta_bps = if base == 0 {
                    None
                } else {
                    Some(
                        ((diff * 10_000) / base as i128).clamp(i64::MIN as i128, i64::MAX as i128)
                            as i64,
                    )
                };
                let allowed = thresholds.allowed_delta_us(base);
                let excess = if cand > base && (cand - base) > allowed {
                    (cand - base) - allowed
                } else {
                    0
                };
                let regressed = excess > 0;
                let status = if regressed {
                    regressed_mask |= 1u8 << idx;
                    if let Some(ref mut r) = regressed_stages {
                        r.push(stage);
                    }
                    if let Some(ref mut viols) = violations {
                        let st = stage.as_str();
                        let s = viols.slot(112 + st.len());
                        s.push_str(st);
                        s.push_str(" regressed: baseline=");
                        push_u64(s, base);
                        s.push_str("us candidate=");
                        push_u64(s, cand);
                        s.push_str("us (+");
                        push_u64(s, cand - base);
                        s.push_str("us > allowed ");
                        push_u64(s, allowed);
                        s.push_str("us)");
                    }
                    let cand_key = (true, excess, cand - base, delta_bps.unwrap_or(0), stage);
                    if worst.is_none_or(|w| {
                        (cand_key.0, cand_key.1, cand_key.2, cand_key.3) > (w.0, w.1, w.2, w.3)
                    }) {
                        worst = Some(cand_key);
                    }
                    StageCompareStatus::Regressed
                } else if delta_us < 0 {
                    StageCompareStatus::Improved
                } else if delta_us == 0 {
                    StageCompareStatus::Unchanged
                } else {
                    StageCompareStatus::WithinTolerance
                };
                StageComparison {
                    stage,
                    baseline_us: Some(base),
                    candidate_us: Some(cand),
                    delta_us: Some(delta_us),
                    delta_bps,
                    allowed_delta_us: Some(allowed),
                    regressed,
                    status,
                }
            }
            (Some(base), None) => {
                missing_mask |= 1u8 << idx;
                if let Some(ref mut m) = missing_in_candidate {
                    m.push(stage);
                }
                if let Some(ref mut viols) = violations {
                    let st = stage.as_str();
                    let s = viols.slot(64 + st.len());
                    s.push_str(st);
                    s.push_str(" missing or invalid in candidate (baseline=");
                    push_u64(s, base);
                    s.push_str("us)");
                }
                if worst.is_none() {
                    worst = Some((false, base, base, i64::MAX, stage));
                }
                StageComparison {
                    stage,
                    baseline_us: Some(base),
                    candidate_us: None,
                    delta_us: None,
                    delta_bps: None,
                    allowed_delta_us: Some(thresholds.allowed_delta_us(base)),
                    regressed: true,
                    status: StageCompareStatus::MissingInCandidate,
                }
            }
            (None, Some(cand)) => StageComparison {
                stage,
                baseline_us: None,
                candidate_us: Some(cand),
                delta_us: None,
                delta_bps: None,
                allowed_delta_us: None,
                regressed: false,
                status: StageCompareStatus::NewInCandidate,
            },
            (None, None) => StageComparison {
                stage,
                baseline_us: None,
                candidate_us: None,
                delta_us: None,
                delta_bps: None,
                allowed_delta_us: None,
                regressed: false,
                status: StageCompareStatus::MissingBoth,
            },
        };
    }

    if comparable_stages == 0
        && let Some(ref mut viols) = violations
    {
        viols.push_static("no comparable stages present in baseline and candidate");
    }

    let passed = inv.monotonic_ok
        && inv.no_pre_desktop_blocking_ok
        && comparable_stages > 0
        && regressed_mask == 0
        && missing_mask == 0;

    let worst_offending_stage = if passed { None } else { worst.map(|w| w.4) };

    (
        inv.monotonic_ok,
        inv.no_pre_desktop_blocking_ok,
        comparable_stages,
        worst_offending_stage,
        regressed_mask,
        missing_mask,
        passed,
    )
}

/// Parses a JSON payload emitted by `GET /boot/trace` (`ColdBootTrace::to_json`) directly into
/// `out`, reusing existing string/vector capacities with zero DOM or key allocations.
pub fn parse_trace_json_into(json: &str, out: &mut ColdBootTrace) -> Result<(), &'static str> {
    let mut cur = JsonCursor::new(json);
    cur.parse_trace_into(out)?;
    cur.skip_ws();
    if !cur.is_eof() {
        return Err("trailing characters after JSON document");
    }
    Ok(())
}

/// Parses a JSON payload emitted by `GET /boot/trace` (`ColdBootTrace::to_json`) back into [`ColdBootTrace`].
pub fn parse_trace_json(json: &str) -> Result<ColdBootTrace, &'static str> {
    let mut out = ColdBootTrace {
        clock_source: String::new(),
        tsc_hz: 0,
        has_efi_handoff: false,
        target_first_pixel_ms: 0,
        uefi_to_first_frame_ms: None,
        within_1500ms_target: None,
        snapshot_label: None,
        milestones: ColdBootMilestones::default(),
        stage_durations_us: StageDurationsUs::default(),
        phases: Vec::new(),
    };
    parse_trace_json_into(json, &mut out)?;
    Ok(out)
}

struct TraceInvariants {
    monotonic_ok: bool,
    no_pre_desktop_blocking_ok: bool,
    inverted_stages: [bool; 5],
}

fn check_trace_invariants_into(
    trace: &ColdBootTrace,
    mut violations: Option<&mut ViolationPool<'_>>,
) -> TraceInvariants {
    let mut monotonic_ok = true;
    let mut no_pre_desktop_blocking_ok = true;
    let mut inverted_stages = [false; 5];
    let m = &trace.milestones;
    let d = &trace.stage_durations_us;

    if trace.tsc_hz == 0 {
        monotonic_ok = false;
        if let Some(ref mut viols) = violations {
            viols.push_static("non-monotonic trace: tsc_hz is 0");
        }
    }

    if trace.has_efi_handoff {
        match m.efi_entry_us {
            Some(0) => {}
            Some(nonzero) => {
                monotonic_ok = false;
                if let Some(ref mut viols) = violations {
                    let s = viols.slot(64);
                    s.push_str("non-monotonic efi_entry_us: expected 0, got ");
                    push_u64(s, nonzero);
                    s.push_str("us");
                }
            }
            None => {
                monotonic_ok = false;
                if let Some(ref mut viols) = violations {
                    viols.push_static("efi_entry_us is null despite has_efi_handoff=true");
                }
            }
        }
        check_chain(
            &[
                ("efi_entry_us", m.efi_entry_us),
                ("uefi_gop_us", m.uefi_gop_us),
                ("uefi_esp_us", m.uefi_esp_us),
                ("uefi_kernel_load_us", m.uefi_kernel_load_us),
                ("uefi_paging_us", m.uefi_paging_us),
                ("uefi_exit_us", m.uefi_exit_us),
                ("kernel_entry_us", Some(m.kernel_entry_us)),
                ("smp_ready_us", m.smp_ready_us),
                ("first_desktop_frame_us", m.first_desktop_frame_us),
                ("ready_us", m.ready_us),
            ],
            &mut monotonic_ok,
            violations.as_deref_mut(),
        );
    } else {
        check_chain(
            &[
                ("kernel_entry_us", Some(m.kernel_entry_us)),
                ("smp_ready_us", m.smp_ready_us),
                ("first_desktop_frame_us", m.first_desktop_frame_us),
                ("ready_us", m.ready_us),
            ],
            &mut monotonic_ok,
            violations.as_deref_mut(),
        );
    }

    check_chain(
        &[
            ("nic_link_us", m.nic_link_us),
            ("ipv4_ready_us", m.ipv4_ready_us),
        ],
        &mut monotonic_ok,
        violations.as_deref_mut(),
    );
    check_chain(
        &[
            ("nic_link_us", m.nic_link_us),
            ("dhcp_ready_us", m.dhcp_ready_us),
        ],
        &mut monotonic_ok,
        violations.as_deref_mut(),
    );
    check_chain(
        &[
            ("dns_configured_us", m.dns_configured_us),
            ("dns_resolved_us", m.dns_resolved_us),
        ],
        &mut monotonic_ok,
        violations.as_deref_mut(),
    );
    check_chain(
        &[
            ("snapshot_store_ready_us", m.snapshot_store_ready_us),
            ("snapshot_ready_us", m.snapshot_ready_us),
        ],
        &mut monotonic_ok,
        violations.as_deref_mut(),
    );

    if let Some(uefi_exit) = m.uefi_exit_us {
        if let Some(efi_entry) = m.efi_entry_us
            && (uefi_exit < efi_entry || d.efi_total_us != Some(uefi_exit - efi_entry))
        {
            monotonic_ok = false;
            inverted_stages[BootStage::UefiLoader.index()] = true;
            if let Some(ref mut viols) = violations {
                let s = viols.slot(112);
                s.push_str("inconsistent uefi_loader interval: efi_entry=");
                push_u64(s, efi_entry);
                s.push_str("us uefi_exit=");
                push_u64(s, uefi_exit);
                s.push_str("us efi_total_us=");
                push_opt_u64_debug(s, d.efi_total_us);
            }
        }
        if m.kernel_entry_us < uefi_exit
            || d.uefi_to_kernel_entry_us != Some(m.kernel_entry_us - uefi_exit)
        {
            monotonic_ok = false;
            inverted_stages[BootStage::UefiLoader.index()] = true;
            if let Some(ref mut viols) = violations {
                let s = viols.slot(112);
                s.push_str("inverted uefi_to_kernel_entry interval: uefi_exit=");
                push_u64(s, uefi_exit);
                s.push_str("us kernel_entry=");
                push_u64(s, m.kernel_entry_us);
                s.push_str("us dur=");
                push_opt_u64_debug(s, d.uefi_to_kernel_entry_us);
            }
        }
    }

    if let Some(smp) = m.smp_ready_us
        && (smp < m.kernel_entry_us || d.kernel_to_smp_us != Some(smp - m.kernel_entry_us))
    {
        monotonic_ok = false;
        inverted_stages[BootStage::KernelEarly.index()] = true;
        if let Some(ref mut viols) = violations {
            let s = viols.slot(96);
            s.push_str("inverted kernel_early interval: kernel_entry=");
            push_u64(s, m.kernel_entry_us);
            s.push_str("us smp=");
            push_u64(s, smp);
            s.push_str("us dur=");
            push_opt_u64_debug(s, d.kernel_to_smp_us);
        }
    }

    if let Some(frame) = m.first_desktop_frame_us {
        if frame < m.kernel_entry_us
            || (trace.has_efi_handoff
                && m.efi_entry_us.is_some_and(|e| {
                    frame < e || d.efi_to_first_desktop_frame_us != Some(frame - e)
                }))
        {
            monotonic_ok = false;
            inverted_stages[BootStage::DesktopInteractive.index()] = true;
            if let Some(ref mut viols) = violations {
                let s = viols.slot(96);
                s.push_str("inverted desktop_interactive interval: kernel_entry=");
                push_u64(s, m.kernel_entry_us);
                s.push_str("us frame=");
                push_u64(s, frame);
                s.push_str("us");
            }
        }
        if let Some(smp) = m.smp_ready_us
            && (frame < smp || d.smp_to_first_desktop_frame_us != Some(frame - smp))
        {
            monotonic_ok = false;
            inverted_stages[BootStage::DesktopInteractive.index()] = true;
            if let Some(ref mut viols) = violations {
                let s = viols.slot(112);
                s.push_str("inverted smp_to_first_desktop_frame interval: smp=");
                push_u64(s, smp);
                s.push_str("us frame=");
                push_u64(s, frame);
                s.push_str("us dur=");
                push_opt_u64_debug(s, d.smp_to_first_desktop_frame_us);
            }
        }

        // Reject unexpected blocking work that ran strictly before `desktop_interactive`.
        for phase in &trace.phases {
            if DEFERRED_POST_FRAME_PHASES.contains(&phase.name.as_str()) && phase.at_us < frame {
                no_pre_desktop_blocking_ok = false;
                if let Some(ref mut viols) = violations {
                    let s = viols.slot(96 + phase.name.len());
                    s.push_str("blocking work before desktop_interactive: phase '");
                    s.push_str(&phase.name);
                    s.push_str("' ran at ");
                    push_u64(s, phase.at_us);
                    s.push_str("us (< frame ");
                    push_u64(s, frame);
                    s.push_str("us)");
                }
            }
        }
        for (name, ts) in [
            ("nic_link_us", m.nic_link_us),
            ("ipv4_ready_us", m.ipv4_ready_us),
            ("dhcp_ready_us", m.dhcp_ready_us),
            ("dns_configured_us", m.dns_configured_us),
            ("dns_resolved_us", m.dns_resolved_us),
            ("snapshot_store_ready_us", m.snapshot_store_ready_us),
            ("snapshot_ready_us", m.snapshot_ready_us),
            ("zygote_ready_us", m.zygote_ready_us),
            ("first_app_pixel_us", m.first_app_pixel_us),
        ] {
            if let Some(v) = ts
                && v < frame
            {
                no_pre_desktop_blocking_ok = false;
                if let Some(ref mut viols) = violations {
                    let s = viols.slot(96 + name.len());
                    s.push_str("blocking work before desktop_interactive: ");
                    s.push_str(name);
                    s.push_str(" fired at ");
                    push_u64(s, v);
                    s.push_str("us (< frame ");
                    push_u64(s, frame);
                    s.push_str("us)");
                }
            }
        }
    }

    if let (Some(nic), Some(dhcp)) = (m.nic_link_us, m.dhcp_ready_us)
        && (dhcp < nic || d.nic_link_to_dhcp_us != Some(dhcp - nic))
    {
        monotonic_ok = false;
        inverted_stages[BootStage::NetworkReady.index()] = true;
        if let Some(ref mut viols) = violations {
            let s = viols.slot(96);
            s.push_str("inverted nic_link_to_dhcp interval: nic=");
            push_u64(s, nic);
            s.push_str("us dhcp=");
            push_u64(s, dhcp);
            s.push_str("us dur=");
            push_opt_u64_debug(s, d.nic_link_to_dhcp_us);
        }
    }
    if let (Some(nic), Some(net_end)) = (
        m.nic_link_us,
        m.dns_ready_us.or(m.dhcp_ready_us).or(m.ipv4_ready_us),
    ) && net_end < nic
    {
        monotonic_ok = false;
        inverted_stages[BootStage::NetworkReady.index()] = true;
        if let Some(ref mut viols) = violations {
            let s = viols.slot(80);
            s.push_str("inverted network_ready interval: nic=");
            push_u64(s, nic);
            s.push_str("us net_end=");
            push_u64(s, net_end);
            s.push_str("us");
        }
    }

    if let (Some(efi), Some(pixel)) = (m.efi_entry_us, m.first_app_pixel_us)
        && (pixel < efi || d.efi_to_first_app_pixel_us != Some(pixel - efi))
    {
        monotonic_ok = false;
        inverted_stages[BootStage::FirstGuestPixel.index()] = true;
        if let Some(ref mut viols) = violations {
            let s = viols.slot(96);
            s.push_str("inverted first_guest_pixel interval: efi=");
            push_u64(s, efi);
            s.push_str("us pixel=");
            push_u64(s, pixel);
            s.push_str("us dur=");
            push_opt_u64_debug(s, d.efi_to_first_app_pixel_us);
        }
    }

    for pair in trace.phases.windows(2) {
        if pair[0].at_us > pair[1].at_us {
            monotonic_ok = false;
            if let Some(ref mut viols) = violations {
                let s = viols.slot(80 + pair[0].name.len() + pair[1].name.len());
                s.push_str("non-monotonic phase timeline: '");
                s.push_str(&pair[0].name);
                s.push_str("' at ");
                push_u64(s, pair[0].at_us);
                s.push_str("us precedes '");
                s.push_str(&pair[1].name);
                s.push_str("' at ");
                push_u64(s, pair[1].at_us);
                s.push_str("us");
            }
        }
    }

    TraceInvariants {
        monotonic_ok,
        no_pre_desktop_blocking_ok,
        inverted_stages,
    }
}

fn check_chain(
    points: &[(&str, Option<u64>)],
    monotonic_ok: &mut bool,
    mut violations: Option<&mut ViolationPool<'_>>,
) {
    let mut prev: Option<(&str, u64)> = None;
    for &(name, maybe_ts) in points {
        let Some(ts) = maybe_ts else { continue };
        if let Some((prev_name, prev_ts)) = prev
            && ts < prev_ts
        {
            *monotonic_ok = false;
            if let Some(ref mut viols) = violations {
                let s = viols.slot(64 + prev_name.len() + name.len());
                s.push_str("non-monotonic milestone: ");
                s.push_str(prev_name);
                s.push_str(" (");
                push_u64(s, prev_ts);
                s.push_str("us) > ");
                s.push_str(name);
                s.push_str(" (");
                push_u64(s, ts);
                s.push_str("us)");
            }
        }
        prev = Some((name, ts));
    }
}

fn diff_checked(start: Option<u64>, end: Option<u64>) -> Option<u64> {
    match (start, end) {
        (Some(s), Some(e)) => e.checked_sub(s),
        _ => None,
    }
}

fn le_u32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn le_u64(bytes: &[u8]) -> u64 {
    u64::from_le_bytes([
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
    ])
}

fn push_json_str_body(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut chunk_start = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' || b == b'\\' || b < 0x20 {
            if chunk_start < i {
                out.push_str(&s[chunk_start..i]);
            }
            match b {
                b'"' => out.push_str("\\\""),
                b'\\' => out.push_str("\\\\"),
                b'\n' => out.push_str("\\n"),
                b'\r' => out.push_str("\\r"),
                b'\t' => out.push_str("\\t"),
                _ => out.push(' '),
            }
            chunk_start = i + 1;
        }
        i += 1;
    }
    if chunk_start < bytes.len() {
        out.push_str(&s[chunk_start..]);
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    push_json_str_body(out, s);
    out.push('"');
}

#[inline]
fn push_bool(out: &mut String, b: bool) {
    out.push_str(if b { "true" } else { "false" });
}

fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_i64(out: &mut String, n: i64) {
    if n < 0 {
        out.push('-');
    }
    push_u64(out, n.unsigned_abs());
}

#[inline]
fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => push_u64(out, n),
        None => out.push_str("null"),
    }
}

fn push_opt_u64_debug(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            out.push_str("Some(");
            push_u64(out, n);
            out.push(')');
        }
        None => out.push_str("None"),
    }
}

#[inline]
fn push_opt_i64(out: &mut String, v: Option<i64>) {
    match v {
        Some(n) => push_i64(out, n),
        None => out.push_str("null"),
    }
}

fn push_hex_u64(out: &mut String, mut v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 16];
    let mut i = 16;
    while i > 0 {
        i -= 1;
        buf[i] = HEX[(v & 0x0F) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn write_stage_list(out: &mut String, list: &[BootStage]) {
    for (idx, st) in list.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(out, st.as_str());
    }
}

fn write_string_list(out: &mut String, list: &[String]) {
    for (idx, s) in list.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        push_json_str(out, s);
    }
}

enum KeySlice {
    Borrowed { start: usize, len: usize },
    Scratch(usize),
    Overflow,
}

struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, &'static str> {
        let b = self.peek().ok_or("unexpected end of JSON")?;
        self.pos += 1;
        Ok(b)
    }

    fn expect(&mut self, lit: &[u8]) -> Result<(), &'static str> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err("unexpected JSON token")
        }
    }

    fn parse_object_loop<F>(
        &mut self,
        err_not_obj: &'static str,
        mut on_field: F,
    ) -> Result<(), &'static str>
    where
        F: FnMut(&mut Self, &[u8]) -> Result<(), &'static str>,
    {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(err_not_obj);
        }
        self.pos += 1;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        let mut key_scratch = [0u8; 64];
        loop {
            self.skip_ws();
            let key_loc = self.parse_key_slice(&mut key_scratch)?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err("expected ':' in JSON object");
            }
            match key_loc {
                KeySlice::Borrowed { start, len } => {
                    on_field(self, &self.bytes[start..start + len])?;
                }
                KeySlice::Scratch(len) => {
                    on_field(self, &key_scratch[..len])?;
                }
                // Key exceeded 64-byte stack buffer (cannot match any known schema key).
                KeySlice::Overflow => {
                    self.skip_value_depth(1)?;
                }
            }
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(()),
                _ => return Err("expected ',' or '}' in JSON object"),
            }
        }
    }

    fn parse_key_slice(&mut self, scratch: &mut [u8; 64]) -> Result<KeySlice, &'static str> {
        if self.next_byte()? != b'"' {
            return Err("expected JSON string opening quote");
        }
        let start = self.pos;
        let mut scan = start;
        while let Some(&b) = self.bytes.get(scan) {
            if b == b'"' {
                let slice = &self.bytes[start..scan];
                if !slice.is_ascii() {
                    let _ =
                        core::str::from_utf8(slice).map_err(|_| "invalid UTF-8 in JSON string")?;
                }
                let len = scan - start;
                self.pos = scan + 1;
                return Ok(KeySlice::Borrowed { start, len });
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            scan += 1;
        }
        // Fallback for escaped/control/EOF key
        self.pos = start;
        let mut w = 0usize;
        let mut overflow = false;
        loop {
            let b = self.next_byte()?;
            let put: &[u8] = match b {
                b'"' => {
                    return Ok(if overflow {
                        KeySlice::Overflow
                    } else {
                        KeySlice::Scratch(w)
                    });
                }
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' => b"\"",
                        b'\\' => b"\\",
                        b'/' => b"/",
                        b'b' => b"\x08",
                        b'f' => b"\x0c",
                        b'n' => b"\n",
                        b'r' => b"\r",
                        b't' => b"\t",
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = char::from_u32(code as u32)
                                .ok_or("invalid unicode escape in JSON string")?;
                            let mut tmp = [0u8; 4];
                            let n = ch.encode_utf8(&mut tmp).len();
                            if w + n <= 64 {
                                scratch[w..w + n].copy_from_slice(&tmp[..n]);
                                w += n;
                            } else {
                                overflow = true;
                            }
                            continue;
                        }
                        _ => return Err("invalid JSON escape sequence"),
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in JSON string"),
                0x20..=0x7F => {
                    if w < 64 {
                        scratch[w] = b;
                        w += 1;
                    } else {
                        overflow = true;
                    }
                    continue;
                }
                _ => {
                    let rest = core::str::from_utf8(&self.bytes[self.pos - 1..])
                        .map_err(|_| "invalid UTF-8 in JSON string")?;
                    let ch = rest.chars().next().ok_or("invalid UTF-8 in JSON string")?;
                    self.pos += ch.len_utf8() - 1;
                    let mut tmp = [0u8; 4];
                    let n = ch.encode_utf8(&mut tmp).len();
                    if w + n <= 64 {
                        scratch[w..w + n].copy_from_slice(&tmp[..n]);
                        w += n;
                    } else {
                        overflow = true;
                    }
                    continue;
                }
            };
            if w + put.len() <= 64 {
                scratch[w..w + put.len()].copy_from_slice(put);
                w += put.len();
            } else {
                overflow = true;
            }
        }
    }

    fn parse_string_into(&mut self, dst: &mut String) -> Result<(), &'static str> {
        self.skip_ws();
        if self.next_byte()? != b'"' {
            return Err("expected JSON string field");
        }
        let start = self.pos;
        let mut scan = start;
        while let Some(&b) = self.bytes.get(scan) {
            if b == b'"' {
                let slice = core::str::from_utf8(&self.bytes[start..scan])
                    .map_err(|_| "invalid UTF-8 in JSON string")?;
                dst.clear();
                dst.push_str(slice);
                self.pos = scan + 1;
                return Ok(());
            }
            if b == b'\\' || b < 0x20 {
                break;
            }
            scan += 1;
        }
        self.pos = start;
        dst.clear();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(()),
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' => dst.push('"'),
                        b'\\' => dst.push('\\'),
                        b'/' => dst.push('/'),
                        b'b' => dst.push('\x08'),
                        b'f' => dst.push('\x0c'),
                        b'n' => dst.push('\n'),
                        b'r' => dst.push('\r'),
                        b't' => dst.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = char::from_u32(code as u32)
                                .ok_or("invalid unicode escape in JSON string")?;
                            dst.push(ch);
                        }
                        _ => return Err("invalid JSON escape sequence"),
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in JSON string"),
                0x20..=0x7F => dst.push(b as char),
                _ => {
                    let rest = core::str::from_utf8(&self.bytes[self.pos - 1..])
                        .map_err(|_| "invalid UTF-8 in JSON string")?;
                    let ch = rest.chars().next().ok_or("invalid UTF-8 in JSON string")?;
                    self.pos += ch.len_utf8() - 1;
                    dst.push(ch);
                }
            }
        }
    }

    fn parse_opt_string_into(&mut self, slot: &mut Option<String>) -> Result<(), &'static str> {
        self.skip_ws();
        if self.peek() == Some(b'n') {
            self.expect(b"null")?;
            *slot = None;
            return Ok(());
        }
        let target = slot.get_or_insert_with(String::new);
        self.parse_string_into(target)
            .map_err(|_| "expected optional JSON string or null")
    }

    fn parse_req_bool(&mut self) -> Result<bool, &'static str> {
        self.skip_ws();
        match self.peek().ok_or("unexpected end of JSON")? {
            b't' => {
                self.expect(b"true")?;
                Ok(true)
            }
            b'f' => {
                self.expect(b"false")?;
                Ok(false)
            }
            _ => Err("expected boolean JSON field"),
        }
    }

    fn parse_opt_bool(&mut self) -> Result<Option<bool>, &'static str> {
        self.skip_ws();
        match self.peek().ok_or("unexpected end of JSON")? {
            b'n' => {
                self.expect(b"null")?;
                Ok(None)
            }
            b't' => {
                self.expect(b"true")?;
                Ok(Some(true))
            }
            b'f' => {
                self.expect(b"false")?;
                Ok(Some(false))
            }
            _ => Err("expected optional boolean or null"),
        }
    }

    fn parse_req_u64(&mut self) -> Result<u64, &'static str> {
        self.skip_ws();
        match self.peek().ok_or("unexpected end of JSON")? {
            b'0'..=b'9' => self.parse_uint(),
            _ => Err("expected unsigned integer JSON field"),
        }
    }

    fn parse_opt_u64(&mut self) -> Result<Option<u64>, &'static str> {
        self.skip_ws();
        match self.peek().ok_or("unexpected end of JSON")? {
            b'n' => {
                self.expect(b"null")?;
                Ok(None)
            }
            b'0'..=b'9' => Ok(Some(self.parse_uint()?)),
            _ => Err("expected optional unsigned integer or null"),
        }
    }

    fn skip_string(&mut self) -> Result<(), &'static str> {
        if self.next_byte()? != b'"' {
            return Err("expected JSON string opening quote");
        }
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(()),
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {}
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if char::from_u32(code as u32).is_none() {
                                return Err("invalid unicode escape in JSON string");
                            }
                        }
                        _ => return Err("invalid JSON escape sequence"),
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in JSON string"),
                0x20..=0x7F => {}
                _ => {
                    let rest = core::str::from_utf8(&self.bytes[self.pos - 1..])
                        .map_err(|_| "invalid UTF-8 in JSON string")?;
                    let ch = rest.chars().next().ok_or("invalid UTF-8 in JSON string")?;
                    self.pos += ch.len_utf8() - 1;
                }
            }
        }
    }

    fn skip_value_depth(&mut self, depth: usize) -> Result<(), &'static str> {
        if depth > 16 {
            return Err("JSON nesting depth exceeded");
        }
        self.skip_ws();
        match self.peek().ok_or("unexpected end of JSON")? {
            b'n' => self.expect(b"null"),
            b't' => self.expect(b"true"),
            b'f' => self.expect(b"false"),
            b'"' => self.skip_string(),
            b'-' => {
                self.pos += 1;
                let _ = self.parse_uint()?;
                Ok(())
            }
            b'0'..=b'9' => {
                let _ = self.parse_uint()?;
                Ok(())
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value_depth(depth + 1)?;
                    self.skip_ws();
                    match self.next_byte()? {
                        b',' => continue,
                        b']' => return Ok(()),
                        _ => return Err("expected ',' or ']' in JSON array"),
                    }
                }
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    self.skip_string()?;
                    self.skip_ws();
                    if self.next_byte()? != b':' {
                        return Err("expected ':' in JSON object");
                    }
                    self.skip_value_depth(depth + 1)?;
                    self.skip_ws();
                    match self.next_byte()? {
                        b',' => continue,
                        b'}' => return Ok(()),
                        _ => return Err("expected ',' or '}' in JSON object"),
                    }
                }
            }
            _ => Err("invalid JSON value"),
        }
    }

    fn parse_uint(&mut self) -> Result<u64, &'static str> {
        let start = self.pos;
        if self.peek() == Some(b'0') {
            self.pos += 1;
            if matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("leading zero in JSON number");
            }
            if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
                return Err("floating point not supported in trace integers");
            }
            return Ok(0);
        }
        let mut val = 0u64;
        while let Some(b @ b'0'..=b'9') = self.peek() {
            self.pos += 1;
            val = val
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as u64))
                .ok_or("integer overflow in JSON number")?;
        }
        if self.pos == start {
            return Err("expected JSON integer");
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err("floating point not supported in trace integers");
        }
        Ok(val)
    }

    fn parse_hex4(&mut self) -> Result<u16, &'static str> {
        let mut val = 0u16;
        for _ in 0..4 {
            let b = self.next_byte()?;
            let d = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => return Err("invalid hex escape in JSON string"),
            };
            val = (val << 4) | (d as u16);
        }
        Ok(val)
    }

    fn parse_trace_into(&mut self, out: &mut ColdBootTrace) -> Result<(), &'static str> {
        let mut req_mask = 0u8;
        let mut temp_snapshot = out.snapshot_label.take();
        let mut saw_snapshot = false;
        out.clock_source.clear();
        out.tsc_hz = 0;
        out.has_efi_handoff = false;
        out.target_first_pixel_ms = 0;
        out.uefi_to_first_frame_ms = None;
        out.within_1500ms_target = None;
        out.milestones = ColdBootMilestones::default();
        out.stage_durations_us = StageDurationsUs::default();

        self.parse_object_loop(
            "expected JSON object for ColdBootTrace",
            |cur, key| match key {
                b"clock_source" => {
                    req_mask |= 1 << 0;
                    cur.parse_string_into(&mut out.clock_source)
                        .map_err(|_| "expected JSON string field")
                }
                b"tsc_hz" => {
                    req_mask |= 1 << 1;
                    out.tsc_hz = cur.parse_req_u64()?;
                    Ok(())
                }
                b"has_efi_handoff" => {
                    req_mask |= 1 << 2;
                    out.has_efi_handoff = cur.parse_req_bool()?;
                    Ok(())
                }
                b"target_first_pixel_ms" => {
                    req_mask |= 1 << 3;
                    out.target_first_pixel_ms = cur.parse_req_u64()?;
                    Ok(())
                }
                b"uefi_to_first_frame_ms" => {
                    out.uefi_to_first_frame_ms = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"within_1500ms_target" => {
                    out.within_1500ms_target = cur.parse_opt_bool()?;
                    Ok(())
                }
                b"snapshot_label" => {
                    saw_snapshot = true;
                    cur.parse_opt_string_into(&mut temp_snapshot)
                }
                b"milestones" => {
                    req_mask |= 1 << 4;
                    cur.parse_milestones_into(&mut out.milestones)
                }
                b"stage_durations_us" => {
                    req_mask |= 1 << 5;
                    cur.parse_durations_into(&mut out.stage_durations_us)
                }
                b"phases" => {
                    req_mask |= 1 << 6;
                    cur.parse_phases_into(&mut out.phases)
                }
                _ => cur.skip_value_depth(1),
            },
        )?;

        if req_mask != 0x7F {
            return Err("missing required JSON field");
        }
        out.snapshot_label = if saw_snapshot { temp_snapshot } else { None };
        Ok(())
    }

    fn parse_milestones_into(&mut self, m: &mut ColdBootMilestones) -> Result<(), &'static str> {
        *m = ColdBootMilestones::default();
        let mut saw_kernel_entry = false;
        self.parse_object_loop("milestones must be a JSON object", |cur, key| match key {
            b"efi_entry_us" => {
                m.efi_entry_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"uefi_gop_us" => {
                m.uefi_gop_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"uefi_esp_us" => {
                m.uefi_esp_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"uefi_kernel_load_us" => {
                m.uefi_kernel_load_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"uefi_paging_us" => {
                m.uefi_paging_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"uefi_exit_us" => {
                m.uefi_exit_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"kernel_entry_us" => {
                saw_kernel_entry = true;
                m.kernel_entry_us = cur.parse_req_u64()?;
                Ok(())
            }
            b"smp_ready_us" => {
                m.smp_ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"first_desktop_frame_us" => {
                m.first_desktop_frame_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"nic_link_us" => {
                m.nic_link_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"ipv4_ready_us" => {
                m.ipv4_ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"dhcp_ready_us" => {
                m.dhcp_ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"dns_configured_us" => {
                m.dns_configured_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"dns_resolved_us" => {
                m.dns_resolved_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"dns_ready_us" => {
                m.dns_ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"snapshot_store_ready_us" => {
                m.snapshot_store_ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"snapshot_ready_us" => {
                m.snapshot_ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"zygote_ready_us" => {
                m.zygote_ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"first_app_pixel_us" => {
                m.first_app_pixel_us = cur.parse_opt_u64()?;
                Ok(())
            }
            b"ready_us" => {
                m.ready_us = cur.parse_opt_u64()?;
                Ok(())
            }
            _ => cur.skip_value_depth(2),
        })?;
        if !saw_kernel_entry {
            return Err("missing required JSON field");
        }
        Ok(())
    }

    fn parse_durations_into(&mut self, d: &mut StageDurationsUs) -> Result<(), &'static str> {
        *d = StageDurationsUs::default();
        self.parse_object_loop(
            "stage_durations_us must be a JSON object",
            |cur, key| match key {
                b"efi_total_us" => {
                    d.efi_total_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"uefi_to_kernel_entry_us" => {
                    d.uefi_to_kernel_entry_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"kernel_to_smp_us" => {
                    d.kernel_to_smp_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"smp_to_first_desktop_frame_us" => {
                    d.smp_to_first_desktop_frame_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"efi_to_first_desktop_frame_us" => {
                    d.efi_to_first_desktop_frame_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"nic_link_to_dhcp_us" => {
                    d.nic_link_to_dhcp_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"efi_to_snapshot_ready_us" => {
                    d.efi_to_snapshot_ready_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"efi_to_zygote_ready_us" => {
                    d.efi_to_zygote_ready_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                b"efi_to_first_app_pixel_us" => {
                    d.efi_to_first_app_pixel_us = cur.parse_opt_u64()?;
                    Ok(())
                }
                _ => cur.skip_value_depth(2),
            },
        )
    }

    fn parse_phases_into(&mut self, phases: &mut Vec<BootPhaseUs>) -> Result<(), &'static str> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err("phases must be a JSON array");
        }
        self.pos += 1;
        self.skip_ws();
        let mut count = 0usize;
        if self.peek() == Some(b']') {
            self.pos += 1;
            phases.clear();
            return Ok(());
        }
        loop {
            if count < phases.len() {
                self.parse_one_phase_into(&mut phases[count])?;
            } else {
                let mut item = BootPhaseUs {
                    name: String::new(),
                    at_us: 0,
                    delta_us: 0,
                };
                self.parse_one_phase_into(&mut item)?;
                phases.push(item);
            }
            count += 1;
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => {
                    phases.truncate(count);
                    return Ok(());
                }
                _ => return Err("expected ',' or ']' in JSON array"),
            }
        }
    }

    fn parse_one_phase_into(&mut self, p: &mut BootPhaseUs) -> Result<(), &'static str> {
        let mut mask = 0u8;
        p.name.clear();
        p.at_us = 0;
        p.delta_us = 0;
        self.parse_object_loop(
            "each phase entry must be a JSON object",
            |cur, key| match key {
                b"name" => {
                    mask |= 1 << 0;
                    cur.parse_string_into(&mut p.name)
                        .map_err(|_| "expected JSON string field")
                }
                b"at_us" => {
                    mask |= 1 << 1;
                    p.at_us = cur.parse_req_u64()?;
                    Ok(())
                }
                b"delta_us" => {
                    mask |= 1 << 2;
                    p.delta_us = cur.parse_req_u64()?;
                    Ok(())
                }
                _ => cur.skip_value_depth(3),
            },
        )?;
        if mask != 0x07 {
            return Err("missing required JSON field");
        }
        Ok(())
    }
}
