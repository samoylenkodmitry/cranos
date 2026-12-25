//! Fail-closed per-stage cold-boot budget gate, baseline-vs-candidate regression comparator,
//! and CRC32-authenticated 16-boot rolling history ring (`CRNBTR01`).

#![forbid(unsafe_code)]

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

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
        lines.push(format!(
            "profile={} verdict={} monotonic={} no_pre_desktop_blocking={}",
            self.profile.as_str(),
            if self.passed { "PASS" } else { "FAIL" },
            self.monotonic_ok,
            self.no_pre_desktop_blocking_ok,
        ));
        for res in &self.stages {
            let budget_ms_tenths = res.budget_us / 100;
            let bar = match res.utilization_pct {
                Some(pct) => {
                    let filled = ((pct.min(100) * 16 + 50) / 100) as usize;
                    let mut s = String::with_capacity(18);
                    s.push('[');
                    for i in 0..16 {
                        if i < filled {
                            s.push(if res.overrun_us > 0 { '!' } else { '#' });
                        } else {
                            s.push('.');
                        }
                    }
                    s.push(']');
                    s
                }
                None => String::from("[????????????????]"),
            };
            let timing = match res.actual_us {
                Some(actual) => {
                    let actual_ms_tenths = actual / 100;
                    let signed_delta = res.headroom_us.unwrap_or(0);
                    let margin_str = if signed_delta >= 0 {
                        format!(
                            "headroom={}.{}ms",
                            signed_delta / 1000,
                            (signed_delta % 1000) / 100
                        )
                    } else {
                        let over = signed_delta.unsigned_abs();
                        format!("overrun=+{}.{}ms", over / 1000, (over % 1000) / 100)
                    };
                    format!(
                        "{}.{}ms/{}.{}ms {} ({}%)",
                        actual_ms_tenths / 10,
                        actual_ms_tenths % 10,
                        budget_ms_tenths / 10,
                        budget_ms_tenths % 10,
                        margin_str,
                        res.utilization_pct.unwrap_or(0)
                    )
                }
                None => format!(
                    "missing/{}.{}ms",
                    budget_ms_tenths / 10,
                    budget_ms_tenths % 10
                ),
            };
            lines.push(format!(
                "{:<19} {:<11} {} {}",
                res.stage.as_str(),
                res.status.as_str(),
                bar,
                timing
            ));
        }
        for v in &self.violations {
            lines.push(format!("violation: {v}"));
        }
        lines
    }

    /// Joins [`Self::waterfall_lines`] into a newline-delimited summary.
    pub fn format_waterfall(&self) -> String {
        self.waterfall_lines().join("\n")
    }

    /// Serializes the budget verdict and waterfall summary to JSON.
    pub fn to_json(&self) -> String {
        self.serialize_json(None, None)
    }

    /// Serializes the budget verdict, waterfall summary, and rolling history ring together.
    pub fn to_json_with_history(&self, history: &BootHistoryRing) -> String {
        self.serialize_json(Some(history), None)
    }

    /// Serializes verdict, rolling history, and optional persistence status to JSON.
    pub fn to_json_with_history_and_persist(
        &self,
        history: &BootHistoryRing,
        persisted: Option<(bool, &str)>,
    ) -> String {
        self.serialize_json(Some(history), persisted)
    }

    fn serialize_json(
        &self,
        history: Option<&BootHistoryRing>,
        persisted: Option<(bool, &str)>,
    ) -> String {
        let mut out = String::with_capacity(if history.is_some() { 3072 } else { 1536 });
        let uefi_to_frame_ms = self.stage(BootStage::UefiLoader).actual_us.and_then(|u| {
            self.stage(BootStage::DesktopInteractive)
                .actual_us
                .map(|d| (u + d) / 1000)
        });
        out.push_str("{\"profile\":");
        push_json_str(&mut out, self.profile.as_str());
        let _ = write!(
            out,
            ",\"passed\":{},\"monotonic_ok\":{},\"no_pre_desktop_blocking_ok\":{},\"target_first_pixel_ms\":{},\"uefi_to_first_frame_ms\":{},\"stages\":[",
            self.passed,
            self.monotonic_ok,
            self.no_pre_desktop_blocking_ok,
            COLD_BOOT_TARGET_MS,
            opt_u64_json(uefi_to_frame_ms),
        );
        for (idx, s) in self.stages.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"stage\":");
            push_json_str(&mut out, s.stage.as_str());
            let _ = write!(
                out,
                ",\"actual_us\":{},\"budget_us\":{},\"headroom_us\":{},\"overrun_us\":{},\"utilization_pct\":{},\"status\":",
                opt_u64_json(s.actual_us),
                s.budget_us,
                opt_i64_json(s.headroom_us),
                s.overrun_us,
                opt_u64_json(s.utilization_pct),
            );
            push_json_str(&mut out, s.status.as_str());
            out.push('}');
        }
        out.push_str("],\"missing_stages\":[");
        write_stage_list(&mut out, &self.missing_stages);
        out.push_str("],\"failed_stages\":[");
        write_stage_list(&mut out, &self.failed_stages);
        out.push_str("],\"violations\":[");
        write_string_list(&mut out, &self.violations);
        out.push_str("],\"waterfall\":[");
        write_string_list(&mut out, &self.waterfall_lines());
        out.push(']');
        if let Some(ring) = history {
            out.push_str(",\"history\":");
            out.push_str(&ring.to_json());
        }
        if let Some((ok, note)) = persisted {
            let _ = write!(out, ",\"persisted\":{ok},\"persist_note\":");
            push_json_str(&mut out, note);
        }
        out.push_str("}\n");
        out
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

    /// Serializes the comparison result to JSON for `POST /boot/budget/compare`.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(1536);
        let _ = write!(
            out,
            "{{\"passed\":{},\"candidate_monotonic_ok\":{},\"candidate_no_pre_desktop_blocking_ok\":{},\"comparable_stages\":{},\"thresholds\":{{\"max_regression_pct\":{},\"max_regression_us\":{}}},\"worst_offending_stage\":",
            self.passed,
            self.candidate_monotonic_ok,
            self.candidate_no_pre_desktop_blocking_ok,
            self.comparable_stages,
            self.thresholds.max_regression_pct,
            self.thresholds.max_regression_us,
        );
        match self.worst_offending_stage {
            Some(st) => push_json_str(&mut out, st.as_str()),
            None => out.push_str("null"),
        }
        out.push_str(",\"stages\":[");
        for (idx, s) in self.stages.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"stage\":");
            push_json_str(&mut out, s.stage.as_str());
            let _ = write!(
                out,
                ",\"baseline_us\":{},\"candidate_us\":{},\"delta_us\":{},\"delta_bps\":{},\"allowed_delta_us\":{},\"regressed\":{},\"status\":",
                opt_u64_json(s.baseline_us),
                opt_u64_json(s.candidate_us),
                opt_i64_json(s.delta_us),
                opt_i64_json(s.delta_bps),
                opt_u64_json(s.allowed_delta_us),
                s.regressed,
            );
            push_json_str(&mut out, s.status.as_str());
            out.push('}');
        }
        out.push_str("],\"regressed_stages\":[");
        write_stage_list(&mut out, &self.regressed_stages);
        out.push_str("],\"missing_in_candidate\":[");
        write_stage_list(&mut out, &self.missing_in_candidate);
        out.push_str("],\"violations\":[");
        write_string_list(&mut out, &self.violations);
        out.push_str("]}\n");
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
        if self.entries.len() >= HISTORY_CAPACITY {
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

    /// Evaluates `trace` against `profile`, appends a new sequence entry, and returns it.
    pub fn record(
        &mut self,
        kernel_tag_hash: u64,
        trace: &ColdBootTrace,
        profile: BootBudgetProfile,
    ) -> &BootHistoryEntry {
        let seq = self.next_boot_seq();
        let verdict = evaluate_boot_budget(trace, profile);
        let entry = BootHistoryEntry::from_verdict(seq, kernel_tag_hash, trace, &verdict);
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

    /// Computes rolling `p50` / `p95` / `max` statistics for every [`BootStage`].
    pub fn all_stage_stats(&self) -> [StageRollingStats; 5] {
        BootStage::ALL.map(|s| self.stage_stats(s))
    }

    /// Encodes the ring as a CRC32-authenticated `CRNBTR01` binary payload.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        if self.entries.len() > HISTORY_CAPACITY {
            return Err("boot history exceeds 16-entry ring capacity");
        }
        let total =
            HISTORY_HEADER_BYTES + self.entries.len() * HISTORY_ENTRY_BYTES + HISTORY_TRAILER_BYTES;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&HISTORY_MAGIC);
        out.push(HISTORY_VERSION);
        out.push(self.entries.len() as u8);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.last_seq.to_le_bytes());

        for entry in &self.entries {
            if entry.boot_seq == 0 {
                return Err("boot history entry boot_seq must be non-zero");
            }
            let start = out.len();
            out.extend_from_slice(&entry.boot_seq.to_le_bytes());
            out.extend_from_slice(&entry.kernel_tag_hash.to_le_bytes());
            out.push(entry.profile.to_u8());
            let flags = u8::from(entry.has_efi_handoff)
                | (u8::from(entry.passed) << 1)
                | (u8::from(entry.monotonic_ok) << 2)
                | (u8::from(entry.no_pre_desktop_blocking_ok) << 3);
            out.push(flags);
            let mut present_mask = 0u8;
            for (idx, val) in entry.stage_us.iter().enumerate() {
                if val.is_some() {
                    present_mask |= 1u8 << idx;
                }
            }
            out.push(present_mask);
            out.push(0);
            for val in entry.stage_us {
                out.extend_from_slice(&val.unwrap_or(0).to_le_bytes());
            }
            let entry_crc = crc32_ieee(&out[start..]);
            out.extend_from_slice(&entry_crc.to_le_bytes());
        }
        let outer_crc = crc32_ieee(&out);
        out.extend_from_slice(&outer_crc.to_le_bytes());
        Ok(out)
    }

    /// Validates magic, wire bounds, outer CRC32, and every per-record CRC32 fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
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
        let mut entries = Vec::with_capacity(count);
        let mut prev_seq = 0u64;
        for i in 0..count {
            let off = HISTORY_HEADER_BYTES + i * HISTORY_ENTRY_BYTES;
            let rec = &body[off..off + HISTORY_ENTRY_BYTES];
            let want_rec_crc = le_u32(&rec[60..64]);
            if crc32_ieee(&rec[..60]) != want_rec_crc {
                return Err("boot history entry CRC32 mismatch");
            }
            let boot_seq = le_u64(&rec[0..8]);
            if boot_seq == 0 || boot_seq <= prev_seq || boot_seq > last_seq {
                return Err("invalid boot history sequence ordering");
            }
            prev_seq = boot_seq;
            let kernel_tag_hash = le_u64(&rec[8..16]);
            let profile = BootBudgetProfile::from_u8(rec[16])?;
            let flags = rec[17];
            if (flags & !0x0F) != 0 {
                return Err("corrupt boot history flags");
            }
            let present_mask = rec[18];
            if (present_mask & !0x1F) != 0 || rec[19] != 0 {
                return Err("corrupt boot history mask or reserved byte");
            }
            let mut stage_us = [None; 5];
            for idx in 0..5 {
                let raw = le_u64(&rec[20 + idx * 8..28 + idx * 8]);
                if (present_mask & (1u8 << idx)) != 0 {
                    stage_us[idx] = Some(raw);
                } else if raw != 0 {
                    return Err("corrupt unused stage duration");
                }
            }
            entries.push(BootHistoryEntry {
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
        Ok(Self { last_seq, entries })
    }

    /// Decodes persisted bytes or recovers fail-closed by resetting to an empty ring.
    pub fn decode_recover(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(ring) => (ring, None),
            Err(err) => (Self::new(), Some(err)),
        }
    }

    /// Serializes rolling percentiles (`p50`/`p95`/`max`) and retained entries to JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(2048);
        let _ = write!(
            out,
            "{{\"magic\":\"CRNBTR01\",\"capacity\":{},\"count\":{},\"last_boot_seq\":{},\"stage_stats\":[",
            HISTORY_CAPACITY,
            self.entries.len(),
            self.last_seq,
        );
        for (idx, st) in self.all_stage_stats().iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"stage\":");
            push_json_str(&mut out, st.stage.as_str());
            let _ = write!(
                out,
                ",\"sample_count\":{},\"p50_us\":{},\"p95_us\":{},\"max_us\":{}}}",
                st.sample_count,
                opt_u64_json(st.p50_us),
                opt_u64_json(st.p95_us),
                opt_u64_json(st.max_us),
            );
        }
        out.push_str("],\"entries\":[");
        for (idx, e) in self.entries.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"boot_seq\":{},\"kernel_tag_hash\":\"{:016x}\",\"profile\":",
                e.boot_seq, e.kernel_tag_hash,
            );
            push_json_str(&mut out, e.profile.as_str());
            let _ = write!(
                out,
                ",\"has_efi_handoff\":{},\"passed\":{},\"monotonic_ok\":{},\"no_pre_desktop_blocking_ok\":{},\"stage_us\":{{",
                e.has_efi_handoff, e.passed, e.monotonic_ok, e.no_pre_desktop_blocking_ok,
            );
            for (s_idx, st) in BootStage::ALL.iter().enumerate() {
                if s_idx > 0 {
                    out.push(',');
                }
                push_json_str(&mut out, st.as_str());
                out.push(':');
                out.push_str(&opt_u64_json(e.stage_us[s_idx]));
            }
            out.push_str("}}");
        }
        out.push_str("]}");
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

/// Evaluates a [`ColdBootTrace`] fail-closed against `profile`.
pub fn evaluate_boot_budget(
    trace: &ColdBootTrace,
    profile: BootBudgetProfile,
) -> BootBudgetVerdict {
    let inv = check_trace_invariants(trace);
    let budgets = profile.budgets();
    let extracted = extract_stage_durations(trace);

    let mut violations = inv.violations;
    let mut missing_stages = Vec::new();
    let mut failed_stages = Vec::new();
    let mut results = [StageBudgetResult {
        stage: BootStage::UefiLoader,
        actual_us: None,
        budget_us: 0,
        headroom_us: None,
        overrun_us: 0,
        utilization_pct: None,
        status: StageStatus::Missing,
    }; 5];

    for (idx, stage) in BootStage::ALL.iter().copied().enumerate() {
        let budget_us = budgets.for_stage(stage);
        let stage_inverted = inv.inverted_stages[idx];
        let actual_us = if stage_inverted { None } else { extracted[idx] };
        results[idx] = match actual_us {
            None => {
                missing_stages.push(stage);
                violations.push(format!("missing required milestone for {}", stage.as_str()));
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
                    failed_stages.push(stage);
                    violations.push(format!(
                        "{} exceeded budget: actual={}us budget={}us overrun={}us",
                        stage.as_str(),
                        actual,
                        budget_us,
                        overrun_us
                    ));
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

    let passed = inv.monotonic_ok
        && inv.no_pre_desktop_blocking_ok
        && missing_stages.is_empty()
        && failed_stages.is_empty();

    BootBudgetVerdict {
        profile,
        passed,
        monotonic_ok: inv.monotonic_ok,
        no_pre_desktop_blocking_ok: inv.no_pre_desktop_blocking_ok,
        stages: results,
        missing_stages,
        failed_stages,
        violations,
    }
}

/// Compares `baseline` and `candidate` traces stage-by-stage against `thresholds`.
pub fn compare_boot_traces(
    baseline: &ColdBootTrace,
    candidate: &ColdBootTrace,
    thresholds: RegressionThresholds,
) -> BootTraceComparison {
    let base_us = extract_stage_durations(baseline);
    let cand_us = extract_stage_durations(candidate);
    let inv = check_trace_invariants(candidate);

    let mut violations = inv.violations;
    let mut regressed_stages = Vec::new();
    let mut missing_in_candidate = Vec::new();
    let mut comparable_stages = 0usize;
    let mut worst: Option<(bool, u64, u64, i64, BootStage)> = None;

    let mut comparisons = [StageComparison {
        stage: BootStage::UefiLoader,
        baseline_us: None,
        candidate_us: None,
        delta_us: None,
        delta_bps: None,
        allowed_delta_us: None,
        regressed: false,
        status: StageCompareStatus::MissingBoth,
    }; 5];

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
                    regressed_stages.push(stage);
                    violations.push(format!(
                        "{} regressed: baseline={}us candidate={}us (+{}us > allowed {}us)",
                        stage.as_str(),
                        base,
                        cand,
                        cand - base,
                        allowed
                    ));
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
                missing_in_candidate.push(stage);
                violations.push(format!(
                    "{} missing or invalid in candidate (baseline={}us)",
                    stage.as_str(),
                    base
                ));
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

    if comparable_stages == 0 {
        violations.push(String::from(
            "no comparable stages present in baseline and candidate",
        ));
    }

    let passed = inv.monotonic_ok
        && inv.no_pre_desktop_blocking_ok
        && comparable_stages > 0
        && regressed_stages.is_empty()
        && missing_in_candidate.is_empty();

    let worst_offending_stage = if passed { None } else { worst.map(|w| w.4) };

    BootTraceComparison {
        thresholds,
        passed,
        candidate_monotonic_ok: inv.monotonic_ok,
        candidate_no_pre_desktop_blocking_ok: inv.no_pre_desktop_blocking_ok,
        comparable_stages,
        worst_offending_stage,
        stages: comparisons,
        regressed_stages,
        missing_in_candidate,
        violations,
    }
}

/// Parses a JSON payload emitted by `GET /boot/trace` (`ColdBootTrace::to_json`) back into [`ColdBootTrace`].
pub fn parse_trace_json(json: &str) -> Result<ColdBootTrace, &'static str> {
    let mut cur = JsonCursor::new(json);
    let root = cur.parse_value()?;
    cur.skip_ws();
    if !cur.is_eof() {
        return Err("trailing characters after JSON document");
    }
    parse_trace_json_value(&root)
}

// Parses a ColdBootTrace JSON value cleanly when embedded inside a request wrapper.
fn parse_trace_json_value(root: &JsonVal) -> Result<ColdBootTrace, &'static str> {
    let obj = root
        .as_object()
        .ok_or("expected JSON object for ColdBootTrace")?;
    let clock_source = obj.req_str("clock_source")?;
    let tsc_hz = obj.req_u64("tsc_hz")?;
    let has_efi_handoff = obj.req_bool("has_efi_handoff")?;
    let target_first_pixel_ms = obj.req_u64("target_first_pixel_ms")?;
    let uefi_to_first_frame_ms = obj.opt_u64("uefi_to_first_frame_ms")?;
    let within_1500ms_target = obj.opt_bool("within_1500ms_target")?;
    let snapshot_label = obj.opt_str("snapshot_label")?;

    let m_obj = obj
        .req_field("milestones")?
        .as_object()
        .ok_or("milestones must be a JSON object")?;
    let milestones = ColdBootMilestones {
        efi_entry_us: m_obj.opt_u64("efi_entry_us")?,
        uefi_gop_us: m_obj.opt_u64("uefi_gop_us")?,
        uefi_esp_us: m_obj.opt_u64("uefi_esp_us")?,
        uefi_kernel_load_us: m_obj.opt_u64("uefi_kernel_load_us")?,
        uefi_paging_us: m_obj.opt_u64("uefi_paging_us")?,
        uefi_exit_us: m_obj.opt_u64("uefi_exit_us")?,
        kernel_entry_us: m_obj.req_u64("kernel_entry_us")?,
        smp_ready_us: m_obj.opt_u64("smp_ready_us")?,
        first_desktop_frame_us: m_obj.opt_u64("first_desktop_frame_us")?,
        nic_link_us: m_obj.opt_u64("nic_link_us")?,
        ipv4_ready_us: m_obj.opt_u64("ipv4_ready_us")?,
        dhcp_ready_us: m_obj.opt_u64("dhcp_ready_us")?,
        dns_configured_us: m_obj.opt_u64("dns_configured_us")?,
        dns_resolved_us: m_obj.opt_u64("dns_resolved_us")?,
        dns_ready_us: m_obj.opt_u64("dns_ready_us")?,
        snapshot_store_ready_us: m_obj.opt_u64("snapshot_store_ready_us")?,
        snapshot_ready_us: m_obj.opt_u64("snapshot_ready_us")?,
        zygote_ready_us: m_obj.opt_u64("zygote_ready_us")?,
        first_app_pixel_us: m_obj.opt_u64("first_app_pixel_us")?,
        ready_us: m_obj.opt_u64("ready_us")?,
    };

    let d_obj = obj
        .req_field("stage_durations_us")?
        .as_object()
        .ok_or("stage_durations_us must be a JSON object")?;
    let stage_durations_us = StageDurationsUs {
        efi_total_us: d_obj.opt_u64("efi_total_us")?,
        uefi_to_kernel_entry_us: d_obj.opt_u64("uefi_to_kernel_entry_us")?,
        kernel_to_smp_us: d_obj.opt_u64("kernel_to_smp_us")?,
        smp_to_first_desktop_frame_us: d_obj.opt_u64("smp_to_first_desktop_frame_us")?,
        efi_to_first_desktop_frame_us: d_obj.opt_u64("efi_to_first_desktop_frame_us")?,
        nic_link_to_dhcp_us: d_obj.opt_u64("nic_link_to_dhcp_us")?,
        efi_to_snapshot_ready_us: d_obj.opt_u64("efi_to_snapshot_ready_us")?,
        efi_to_zygote_ready_us: d_obj.opt_u64("efi_to_zygote_ready_us")?,
        efi_to_first_app_pixel_us: d_obj.opt_u64("efi_to_first_app_pixel_us")?,
    };

    let phases_arr = obj
        .req_field("phases")?
        .as_array()
        .ok_or("phases must be a JSON array")?;
    let mut phases = Vec::with_capacity(phases_arr.len());
    for item in phases_arr {
        let p_obj = item
            .as_object()
            .ok_or("each phase entry must be a JSON object")?;
        phases.push(BootPhaseUs {
            name: p_obj.req_str("name")?,
            at_us: p_obj.req_u64("at_us")?,
            delta_us: p_obj.req_u64("delta_us")?,
        });
    }

    Ok(ColdBootTrace {
        clock_source,
        tsc_hz,
        has_efi_handoff,
        target_first_pixel_ms,
        uefi_to_first_frame_ms,
        within_1500ms_target,
        snapshot_label,
        milestones,
        stage_durations_us,
        phases,
    })
}

struct TraceInvariants {
    monotonic_ok: bool,
    no_pre_desktop_blocking_ok: bool,
    inverted_stages: [bool; 5],
    violations: Vec<String>,
}

fn check_trace_invariants(trace: &ColdBootTrace) -> TraceInvariants {
    let mut monotonic_ok = true;
    let mut no_pre_desktop_blocking_ok = true;
    let mut inverted_stages = [false; 5];
    let mut violations = Vec::new();
    let m = &trace.milestones;
    let d = &trace.stage_durations_us;

    if trace.tsc_hz == 0 {
        monotonic_ok = false;
        violations.push(String::from("non-monotonic trace: tsc_hz is 0"));
    }

    if trace.has_efi_handoff {
        match m.efi_entry_us {
            Some(0) => {}
            Some(nonzero) => {
                monotonic_ok = false;
                violations.push(format!(
                    "non-monotonic efi_entry_us: expected 0, got {nonzero}us"
                ));
            }
            None => {
                monotonic_ok = false;
                violations.push(String::from(
                    "efi_entry_us is null despite has_efi_handoff=true",
                ));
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
            &mut violations,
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
            &mut violations,
        );
    }

    check_chain(
        &[
            ("nic_link_us", m.nic_link_us),
            ("ipv4_ready_us", m.ipv4_ready_us),
        ],
        &mut monotonic_ok,
        &mut violations,
    );
    check_chain(
        &[
            ("nic_link_us", m.nic_link_us),
            ("dhcp_ready_us", m.dhcp_ready_us),
        ],
        &mut monotonic_ok,
        &mut violations,
    );
    check_chain(
        &[
            ("dns_configured_us", m.dns_configured_us),
            ("dns_resolved_us", m.dns_resolved_us),
        ],
        &mut monotonic_ok,
        &mut violations,
    );
    check_chain(
        &[
            ("snapshot_store_ready_us", m.snapshot_store_ready_us),
            ("snapshot_ready_us", m.snapshot_ready_us),
        ],
        &mut monotonic_ok,
        &mut violations,
    );

    if let Some(uefi_exit) = m.uefi_exit_us {
        if let Some(efi_entry) = m.efi_entry_us
            && (uefi_exit < efi_entry || d.efi_total_us != Some(uefi_exit - efi_entry))
        {
            monotonic_ok = false;
            inverted_stages[BootStage::UefiLoader.index()] = true;
            violations.push(format!(
                "inconsistent uefi_loader interval: efi_entry={efi_entry}us uefi_exit={uefi_exit}us efi_total_us={:?}",
                d.efi_total_us
            ));
        }
        if m.kernel_entry_us < uefi_exit
            || d.uefi_to_kernel_entry_us != Some(m.kernel_entry_us - uefi_exit)
        {
            monotonic_ok = false;
            inverted_stages[BootStage::UefiLoader.index()] = true;
            violations.push(format!(
                "inverted uefi_to_kernel_entry interval: uefi_exit={uefi_exit}us kernel_entry={}us dur={:?}",
                m.kernel_entry_us, d.uefi_to_kernel_entry_us
            ));
        }
    }

    if let Some(smp) = m.smp_ready_us
        && (smp < m.kernel_entry_us || d.kernel_to_smp_us != Some(smp - m.kernel_entry_us))
    {
        monotonic_ok = false;
        inverted_stages[BootStage::KernelEarly.index()] = true;
        violations.push(format!(
            "inverted kernel_early interval: kernel_entry={}us smp={smp}us dur={:?}",
            m.kernel_entry_us, d.kernel_to_smp_us
        ));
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
            violations.push(format!(
                "inverted desktop_interactive interval: kernel_entry={}us frame={frame}us",
                m.kernel_entry_us
            ));
        }
        if let Some(smp) = m.smp_ready_us
            && (frame < smp || d.smp_to_first_desktop_frame_us != Some(frame - smp))
        {
            monotonic_ok = false;
            inverted_stages[BootStage::DesktopInteractive.index()] = true;
            violations.push(format!(
                "inverted smp_to_first_desktop_frame interval: smp={smp}us frame={frame}us dur={:?}",
                d.smp_to_first_desktop_frame_us
            ));
        }

        // Reject unexpected blocking work that ran strictly before `desktop_interactive`.
        for phase in &trace.phases {
            if DEFERRED_POST_FRAME_PHASES.contains(&phase.name.as_str()) && phase.at_us < frame {
                no_pre_desktop_blocking_ok = false;
                violations.push(format!(
                    "blocking work before desktop_interactive: phase '{}' ran at {}us (< frame {}us)",
                    phase.name, phase.at_us, frame
                ));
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
                violations.push(format!(
                    "blocking work before desktop_interactive: {name} fired at {v}us (< frame {frame}us)"
                ));
            }
        }
    }

    if let (Some(nic), Some(dhcp)) = (m.nic_link_us, m.dhcp_ready_us)
        && (dhcp < nic || d.nic_link_to_dhcp_us != Some(dhcp - nic))
    {
        monotonic_ok = false;
        inverted_stages[BootStage::NetworkReady.index()] = true;
        violations.push(format!(
            "inverted nic_link_to_dhcp interval: nic={nic}us dhcp={dhcp}us dur={:?}",
            d.nic_link_to_dhcp_us
        ));
    }
    if let (Some(nic), Some(net_end)) = (
        m.nic_link_us,
        m.dns_ready_us.or(m.dhcp_ready_us).or(m.ipv4_ready_us),
    ) && net_end < nic
    {
        monotonic_ok = false;
        inverted_stages[BootStage::NetworkReady.index()] = true;
        violations.push(format!(
            "inverted network_ready interval: nic={nic}us net_end={net_end}us"
        ));
    }

    if let (Some(efi), Some(pixel)) = (m.efi_entry_us, m.first_app_pixel_us)
        && (pixel < efi || d.efi_to_first_app_pixel_us != Some(pixel - efi))
    {
        monotonic_ok = false;
        inverted_stages[BootStage::FirstGuestPixel.index()] = true;
        violations.push(format!(
            "inverted first_guest_pixel interval: efi={efi}us pixel={pixel}us dur={:?}",
            d.efi_to_first_app_pixel_us
        ));
    }

    for pair in trace.phases.windows(2) {
        if pair[0].at_us > pair[1].at_us {
            monotonic_ok = false;
            violations.push(format!(
                "non-monotonic phase timeline: '{}' at {}us precedes '{}' at {}us",
                pair[0].name, pair[0].at_us, pair[1].name, pair[1].at_us
            ));
        }
    }

    TraceInvariants {
        monotonic_ok,
        no_pre_desktop_blocking_ok,
        inverted_stages,
        violations,
    }
}

fn check_chain(
    points: &[(&str, Option<u64>)],
    monotonic_ok: &mut bool,
    violations: &mut Vec<String>,
) {
    let mut prev: Option<(&str, u64)> = None;
    for &(name, maybe_ts) in points {
        let Some(ts) = maybe_ts else { continue };
        if let Some((prev_name, prev_ts)) = prev
            && ts < prev_ts
        {
            *monotonic_ok = false;
            violations.push(format!(
                "non-monotonic milestone: {prev_name} ({prev_ts}us) > {name} ({ts}us)"
            ));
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

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn opt_u64_json(v: Option<u64>) -> String {
    v.map_or_else(|| String::from("null"), |n| format!("{n}"))
}

fn opt_i64_json(v: Option<i64>) -> String {
    v.map_or_else(|| String::from("null"), |n| format!("{n}"))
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

enum JsonVal {
    Null,
    Bool(bool),
    Num(u64),
    NegNum,
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(JsonObj),
}

struct JsonObj(Vec<(String, JsonVal)>);

impl JsonVal {
    fn as_object(&self) -> Option<&JsonObj> {
        match self {
            Self::Obj(o) => Some(o),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
}

impl JsonObj {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    fn req_field(&self, key: &str) -> Result<&JsonVal, &'static str> {
        self.get(key).ok_or("missing required JSON field")
    }

    fn req_str(&self, key: &str) -> Result<String, &'static str> {
        match self.req_field(key)? {
            JsonVal::Str(s) => Ok(s.clone()),
            _ => Err("expected JSON string field"),
        }
    }

    fn opt_str(&self, key: &str) -> Result<Option<String>, &'static str> {
        match self.get(key) {
            None | Some(JsonVal::Null) => Ok(None),
            Some(JsonVal::Str(s)) => Ok(Some(s.clone())),
            _ => Err("expected optional JSON string or null"),
        }
    }

    fn req_u64(&self, key: &str) -> Result<u64, &'static str> {
        match self.req_field(key)? {
            JsonVal::Num(n) => Ok(*n),
            _ => Err("expected unsigned integer JSON field"),
        }
    }

    fn opt_u64(&self, key: &str) -> Result<Option<u64>, &'static str> {
        match self.get(key) {
            None | Some(JsonVal::Null) => Ok(None),
            Some(JsonVal::Num(n)) => Ok(Some(*n)),
            _ => Err("expected optional unsigned integer or null"),
        }
    }

    fn req_bool(&self, key: &str) -> Result<bool, &'static str> {
        match self.req_field(key)? {
            JsonVal::Bool(b) => Ok(*b),
            _ => Err("expected boolean JSON field"),
        }
    }

    fn opt_bool(&self, key: &str) -> Result<Option<bool>, &'static str> {
        match self.get(key) {
            None | Some(JsonVal::Null) => Ok(None),
            Some(JsonVal::Bool(b)) => Ok(Some(*b)),
            _ => Err("expected optional boolean or null"),
        }
    }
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
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err("unexpected JSON token")
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal, &'static str> {
        self.parse_value_depth(0)
    }

    fn parse_value_depth(&mut self, depth: usize) -> Result<JsonVal, &'static str> {
        if depth > 16 {
            return Err("JSON nesting depth exceeded");
        }
        self.skip_ws();
        match self.peek().ok_or("unexpected end of JSON")? {
            b'n' => {
                self.expect(b"null")?;
                Ok(JsonVal::Null)
            }
            b't' => {
                self.expect(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            b'f' => {
                self.expect(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            b'"' => Ok(JsonVal::Str(self.parse_string()?)),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' => {
                self.pos += 1;
                let _ = self.parse_uint()?;
                Ok(JsonVal::NegNum)
            }
            b'0'..=b'9' => Ok(JsonVal::Num(self.parse_uint()?)),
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

    fn parse_string(&mut self) -> Result<String, &'static str> {
        if self.next_byte()? != b'"' {
            return Err("expected JSON string opening quote");
        }
        let mut out = String::new();
        loop {
            let b = self.next_byte()?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.next_byte()?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = char::from_u32(code as u32)
                                .ok_or("invalid unicode escape in JSON string")?;
                            out.push(ch);
                        }
                        _ => return Err("invalid JSON escape sequence"),
                    }
                }
                0x00..=0x1F => return Err("unescaped control character in JSON string"),
                0x20..=0x7F => out.push(b as char),
                _ => {
                    let rest = core::str::from_utf8(&self.bytes[self.pos - 1..])
                        .map_err(|_| "invalid UTF-8 in JSON string")?;
                    let ch = rest.chars().next().ok_or("invalid UTF-8 in JSON string")?;
                    self.pos += ch.len_utf8() - 1;
                    out.push(ch);
                }
            }
        }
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

    fn parse_array(&mut self, depth: usize) -> Result<JsonVal, &'static str> {
        if self.next_byte()? != b'[' {
            return Err("expected '['");
        }
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value_depth(depth)?);
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => return Ok(JsonVal::Arr(items)),
                _ => return Err("expected ',' or ']' in JSON array"),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonVal, &'static str> {
        if self.next_byte()? != b'{' {
            return Err("expected '{'");
        }
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(JsonObj(pairs)));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte()? != b':' {
                return Err("expected ':' in JSON object");
            }
            let val = self.parse_value_depth(depth)?;
            pairs.push((key, val));
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(JsonVal::Obj(JsonObj(pairs))),
                _ => return Err("expected ',' or '}' in JSON object"),
            }
        }
    }
}
