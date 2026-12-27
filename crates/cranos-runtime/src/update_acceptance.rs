#![forbid(unsafe_code)]
//! Track F Stage 5 (`#173` §8–§9) three-generation transactional kernel update acceptance harness.
//!
//! Pure `#![no_std]` + `alloc` with zero `unsafe`: drives CranOS's real `cranos_boot_info::slots`
//! (`Candidate`, `Stable`, `BootUpdate`, `TrialFile`, `newest_first`) and
//! `cranos_boot_info::watchdog` (`I6300EsbIo`, `WatchdogPolicy`, `arm_i6300esb`, `probe_i6300esb`,
//! `pet_i6300esb`, `disarm_i6300esb`) state machines across:
//! - 10 consecutive build → stage → trial boot → health verify → promote cycles,
//! - 100% rollback recovery (corrupt ELF, SHA-256 mismatch, try exhaustion, i6300esb hardware
//!   watchdog reset, debit I/O failures, torn/damaged Stable bank, and dual-bank destruction to
//!   immutable Recovery A),
//! - 100+ simulated mid-write power-loss interruptions across candidate and dual-bank Stable files,
//! - forged/stale promotion rejection, and
//! - zero-allocation steady-state boot-selection and promotion-gate verification.

use alloc::{string::String, vec::Vec};

use cranos_boot_info::slots::{
    BANKS, BootUpdate, CANDIDATE, Candidate, Image, MAX_IMAGE, MAX_META, MAX_TRIES, MIN_IMAGE,
    RECOVERY, STABLE, Stable, TRIAL_IMAGE, TRIAL_META, TrialFile, newest_first,
};
use cranos_boot_info::watchdog::{
    DEFAULT_TRIAL_WATCHDOG_SECS, I6300ESB_CFG_MASK, I6300ESB_CFG_REBOOT_DISABLE,
    I6300ESB_LOCK_ENABLE, I6300ESB_LOCK_FUNC_FREERUN, I6300ESB_LOCK_NOWAYOUT, I6300ESB_MMIO_RELOAD,
    I6300ESB_MMIO_TIMER1, I6300ESB_MMIO_TIMER2, I6300ESB_PCI_CONFIG_REG, I6300ESB_PCI_LOCK_REG,
    I6300ESB_RELOAD_PING, I6300ESB_RELOAD_TIMEOUT_COMPAT, I6300ESB_RELOAD_TIMEOUT_FLAG,
    I6300ESB_TICKS_PER_SEC_1KHZ, I6300ESB_UNLOCK1, I6300ESB_UNLOCK2, I6300EsbIo,
    PCI_COMMAND_MEM_SPACE, PCI_COMMAND_REG, PromotionWatchdogAction, WatchdogPolicy, arm_i6300esb,
    clamp_explicit_watchdog_secs, clamp_trial_watchdog_secs, clear_i6300esb_fired_flag,
    disarm_i6300esb, pet_i6300esb, probe_i6300esb,
};
use sha2::{Digest, Sha256};

/// Required consecutive promotion cycles in the Track F Stage 5 acceptance gate.
pub const STAGE5_PROMOTION_CYCLES: usize = 10;
/// Minimum required simulated mid-write power-loss scenarios in the Stage 5 acceptance gate.
pub const STAGE5_MIN_POWER_LOSS_CASES: usize = 100;

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELF_CLASS64: u8 = 2;
const ELF_DATA_LSB: u8 = 1;
const EM_X86_64: u16 = 0x3E;
const ET_EXEC: u16 = 2;
const PT_LOAD: u32 = 1;
const PF_R_X: u32 = 5;
const ELF64_HDR_LEN: usize = 64;
const ELF64_PHDR_LEN: usize = 56;
const HIGHER_HALF_ENTRY: u64 = 0xFFFF_FFFF_8000_0000;

/// Structural metadata extracted from a verified x86-64 higher-half kernel ELF64 image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParsedKernelElf {
    pub entry_virt: u64,
    pub virt_base: u64,
    pub mem_size: usize,
    pub load_segments: u16,
}

/// Fail-closed validation error returned by [`validate_kernel_elf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelElfError {
    SizeOutOfBounds,
    BadHeader,
    ShortProgramHeader,
    TruncatedProgramHeaders,
    SegmentExceedsMemsz,
    SegmentOutOfBounds,
    VaddrOverflow,
    EntryOutsideLoadSegments,
    ImageTooLarge,
}

/// Validates an x86-64 higher-half kernel ELF64 without heap allocation.
///
/// Mirrors `cranos-kernel/src/boot_slots.rs::describe_later` and `cranos-boot/src/elf.rs`.
pub fn validate_kernel_elf(bytes: &[u8]) -> Result<ParsedKernelElf, KernelElfError> {
    if !(MIN_IMAGE..=MAX_IMAGE).contains(&bytes.len()) {
        return Err(KernelElfError::SizeOutOfBounds);
    }
    if bytes.len() < ELF64_HDR_LEN {
        return Err(KernelElfError::BadHeader);
    }
    if bytes[0..4] != ELF_MAGIC
        || bytes[4] != ELF_CLASS64
        || bytes[5] != ELF_DATA_LSB
        || u16::from_le_bytes([bytes[18], bytes[19]]) != EM_X86_64
    {
        return Err(KernelElfError::BadHeader);
    }
    let entry = u64::from_le_bytes(read_array_8(bytes, 24));
    let phoff = u64::from_le_bytes(read_array_8(bytes, 32));
    let phentsize = u16::from_le_bytes([bytes[54], bytes[55]]) as usize;
    let phnum = u16::from_le_bytes([bytes[56], bytes[57]]);
    if phentsize < ELF64_PHDR_LEN {
        return Err(KernelElfError::ShortProgramHeader);
    }
    let phoff_usize =
        usize::try_from(phoff).map_err(|_| KernelElfError::TruncatedProgramHeaders)?;
    let total_ph = phentsize
        .checked_mul(phnum as usize)
        .ok_or(KernelElfError::TruncatedProgramHeaders)?;
    let headers = bytes
        .get(phoff_usize..)
        .and_then(|rest| rest.get(..total_ph))
        .ok_or(KernelElfError::TruncatedProgramHeaders)?;

    let mut base = u64::MAX;
    let mut end = 0u64;
    let mut has_entry = false;
    let mut load_segments = 0u16;

    for raw_ph in headers.chunks_exact(phentsize) {
        let p_type = u32::from_le_bytes(read_array_4(raw_ph, 0));
        if p_type != PT_LOAD {
            continue;
        }
        let p_offset = u64::from_le_bytes(read_array_8(raw_ph, 8));
        let p_vaddr = u64::from_le_bytes(read_array_8(raw_ph, 16));
        let p_filesz = u64::from_le_bytes(read_array_8(raw_ph, 32));
        let p_memsz = u64::from_le_bytes(read_array_8(raw_ph, 40));

        if p_filesz > p_memsz {
            return Err(KernelElfError::SegmentExceedsMemsz);
        }
        if p_memsz == 0 {
            continue;
        }
        if p_filesz > 0
            && p_offset
                .checked_add(p_filesz)
                .is_none_or(|n| n > bytes.len() as u64)
        {
            return Err(KernelElfError::SegmentOutOfBounds);
        }
        let limit = p_vaddr
            .checked_add(p_memsz)
            .ok_or(KernelElfError::VaddrOverflow)?;
        if (p_vaddr..limit).contains(&entry) {
            has_entry = true;
        }
        base = base.min(p_vaddr);
        end = end.max(limit);
        load_segments = load_segments.saturating_add(1);
    }

    if !has_entry {
        return Err(KernelElfError::EntryOutsideLoadSegments);
    }
    let aligned_base = base & !0xFFF;
    let aligned_end = end
        .checked_add(0xFFF)
        .ok_or(KernelElfError::ImageTooLarge)?
        & !0xFFF;
    let mem_size = usize::try_from(aligned_end.saturating_sub(aligned_base))
        .ok()
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or(KernelElfError::ImageTooLarge)?;

    Ok(ParsedKernelElf {
        entry_virt: entry,
        virt_base: aligned_base,
        mem_size,
        load_segments,
    })
}

/// Computes the SHA-256 digest of `bytes` without allocating on the heap.
pub fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

/// Validates an ELF64 kernel image and computes its `cranos_boot_info::slots::Image` descriptor.
pub fn describe_kernel_image(bytes: &[u8]) -> Result<(Image, ParsedKernelElf), KernelElfError> {
    let parsed = validate_kernel_elf(bytes)?;
    Ok((
        Image {
            size: bytes.len(),
            hash: sha256_bytes(bytes),
        },
        parsed,
    ))
}

/// Writes a valid higher-half x86-64 ELF64 kernel image (`MIN_IMAGE..=MAX_IMAGE`) tagged with
/// `tag` directly into reusable `out`, avoiding heap allocations when capacity is sufficient.
pub fn build_test_kernel_elf_into(tag: &[u8], total_size: usize, out: &mut Vec<u8>) {
    let size = total_size.clamp(MIN_IMAGE, MAX_IMAGE);
    out.clear();
    out.resize(size, 0);
    write_minimal_elf64_headers(out, HIGHER_HALF_ENTRY);
    // Minimal `nop; ret` body at offset 0x1000, followed by generation tag in trailing bytes.
    out[0x1000] = 0x90;
    out[0x1001] = 0xC3;
    let copy_len = tag.len().min(size.saturating_sub(0x2000));
    if copy_len > 0 {
        let start = size - copy_len;
        out[start..].copy_from_slice(&tag[..copy_len]);
    }
}

/// Builds a valid higher-half x86-64 ELF64 kernel image (`MIN_IMAGE..=MAX_IMAGE`) tagged with `tag`.
pub fn build_test_kernel_elf(tag: &[u8], total_size: usize) -> Vec<u8> {
    let size = total_size.clamp(MIN_IMAGE, MAX_IMAGE);
    let mut img = Vec::with_capacity(size);
    build_test_kernel_elf_into(tag, size, &mut img);
    img
}

/// Writes a valid higher-half x86-64 ELF64 hung kernel image directly into reusable `out`.
pub fn build_hung_kernel_elf_into(total_size: usize, out: &mut Vec<u8>) {
    let size = total_size.clamp(MIN_IMAGE, MAX_IMAGE);
    out.clear();
    out.resize(size, 0);
    write_minimal_elf64_headers(out, HIGHER_HALF_ENTRY);
    // `cli; hlt; jmp -3` (matching scripts/test_efi_slots.py::build_hung_kernel_elf)
    out[0x1000..0x1004].copy_from_slice(&[0xFA, 0xF4, 0xEB, 0xFC]);
}

/// Builds a valid higher-half x86-64 ELF64 kernel whose machine code disables IRQs and halts forever.
pub fn build_hung_kernel_elf(total_size: usize) -> Vec<u8> {
    let size = total_size.clamp(MIN_IMAGE, MAX_IMAGE);
    let mut img = Vec::with_capacity(size);
    build_hung_kernel_elf_into(size, &mut img);
    img
}

/// Appends a `SLOTB.MET` manifest directly into `out`, preserving any existing prefix in `out`.
pub fn append_candidate_manifest_into(image: Image, tries: u8, mirrored: bool, out: &mut String) {
    out.push_str("tries=");
    push_u64_dec(out, tries as u64);
    if mirrored {
        out.push('/');
        push_u64_dec(out, tries as u64);
    }
    out.push_str("\npromoted=0\nsize=");
    push_u64_dec(out, image.size as u64);
    out.push_str("\nsha256=");
    push_hex_32(out, &image.hash);
    out.push('\n');
}

/// Writes a `SLOTB.MET` manifest directly into `out`, clearing `out` first with zero temporary
/// hex `String`s.
pub fn format_candidate_manifest_into(image: Image, tries: u8, mirrored: bool, out: &mut String) {
    out.clear();
    append_candidate_manifest_into(image, tries, mirrored, out);
}

/// Formats a `SLOTB.MET` manifest matching `boot_slots::write_candidate_later`.
pub fn format_candidate_manifest(image: Image, tries: u8, mirrored: bool) -> String {
    let mut out = String::with_capacity(112);
    append_candidate_manifest_into(image, tries, mirrored, &mut out);
    out
}

/// Appends a legacy pre-migration promoted `SLOTB.MET` record directly into `out`, preserving any
/// existing prefix in `out`.
pub fn append_legacy_promoted_manifest_into(image: Image, out: &mut String) {
    out.push_str("tries=0\npromoted=1\nsize=");
    push_u64_dec(out, image.size as u64);
    out.push_str("\nsha256=");
    push_hex_32(out, &image.hash);
    out.push('\n');
}

/// Writes a legacy pre-migration promoted `SLOTB.MET` record directly into `out`, clearing `out`
/// first.
pub fn format_legacy_promoted_manifest_into(image: Image, out: &mut String) {
    out.clear();
    append_legacy_promoted_manifest_into(image, out);
}

/// Formats a legacy pre-migration promoted `SLOTB.MET` record (`tries=0`, `promoted=1`).
pub fn format_legacy_promoted_manifest(image: Image) -> String {
    let mut out = String::with_capacity(112);
    append_legacy_promoted_manifest_into(image, &mut out);
    out
}

/// Borrowed metadata and verification flags for zero-allocation boot-slot selection.
#[derive(Clone, Copy, Debug)]
pub struct BootPlanInput<'a> {
    pub stable0_meta: Option<&'a [u8]>,
    pub stable1_meta: Option<&'a [u8]>,
    pub trial_meta: Option<&'a [u8]>,
    pub bank0_image_ok: bool,
    pub bank1_image_ok: bool,
    pub trial_image_ok: bool,
    pub trial_debit_ok: bool,
}

/// Deterministic zero-allocation boot selection result mirroring `cranos-boot/src/slot_ab.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedBootSlot {
    Recovery,
    StableBank { bank: usize, stable: Stable },
    LegacyPromotedCandidate { image: Image },
    TrialCandidate { generation: u64, image: Image },
}

/// Evaluates three-generation bootloader selection without heap allocation.
pub fn plan_boot_selection(input: &BootPlanInput<'_>) -> PlannedBootSlot {
    let banks = [
        input.stable0_meta.and_then(Stable::decode),
        input.stable1_meta.and_then(Stable::decode),
    ];
    let order = newest_first(&banks);
    let current = banks[order[0]];
    let candidate = input.trial_meta.and_then(Candidate::decode);

    if let Some(meta) = candidate {
        if meta.image.size == 0 {
            return PlannedBootSlot::Recovery;
        }
        if meta.promoted && current.is_none() {
            return if input.trial_image_ok {
                PlannedBootSlot::LegacyPromotedCandidate { image: meta.image }
            } else {
                PlannedBootSlot::Recovery
            };
        }
    }

    let bank_ok = [input.bank0_image_ok, input.bank1_image_ok];
    let fallback = order.into_iter().find_map(|i| {
        let stable = banks[i]?;
        bank_ok[i].then_some((i, stable))
    });
    let current_verified = fallback.is_some_and(|(_, fb)| {
        current.is_some_and(|s| fb.generation == s.generation && fb.image == s.image)
    });

    if let Some(meta) = candidate
        && meta.tries > 0
        && !(current_verified && current.is_some_and(|s| s.image == meta.image))
        && let Some(generation) = current.map_or(0, |s| s.generation).checked_add(1)
        && input.trial_debit_ok
        && input.trial_image_ok
    {
        return PlannedBootSlot::TrialCandidate {
            generation,
            image: meta.image,
        };
    }

    match fallback {
        Some((bank, stable)) => PlannedBootSlot::StableBank { bank, stable },
        None => PlannedBootSlot::Recovery,
    }
}

/// Borrowed inputs for zero-allocation promotion verification and commit-record planning.
#[derive(Clone, Copy, Debug)]
pub struct PromotionPlanInput<'a> {
    pub boot_update: BootUpdate,
    pub health: Option<BootUpdate>,
    pub invalidated: bool,
    pub trial_meta_raw: &'a [u8],
    pub candidate_image: Image,
    pub stable0_meta: Option<&'a [u8]>,
    pub stable1_meta: Option<&'a [u8]>,
    pub bank0_intact: bool,
    pub bank1_intact: bool,
}

/// Verified stack-allocated promotion target bank and 88-byte `CRANST01` commit record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromotionCommitPlan {
    pub target_bank: usize,
    pub stable: Stable,
    pub record_bytes: [u8; Stable::LEN],
}

/// Verifies promotion eligibility, generation monotonicity, and safe target bank without allocating.
pub fn plan_promotion_commit(
    input: &PromotionPlanInput<'_>,
) -> Result<PromotionCommitPlan, UpdateError> {
    let health = input.health.ok_or(UpdateError::NoHealthyTrial)?;
    if input.invalidated {
        return Err(UpdateError::TrialInvalidated);
    }
    if !input
        .boot_update
        .can_promote(Some(&health), input.trial_meta_raw, input.candidate_image)
    {
        return Err(UpdateError::CandidateChangedSinceBoot);
    }

    let records = [
        input.stable0_meta.and_then(Stable::decode),
        input.stable1_meta.and_then(Stable::decode),
    ];
    let order = newest_first(&records);
    let last = records[order[0]].map_or(0, |s| s.generation);
    if last.checked_add(1) != Some(input.boot_update.generation) {
        return Err(UpdateError::GenerationDrifted);
    }

    let intact = [input.bank0_intact, input.bank1_intact];
    let mut target_bank = 0usize;
    for i in order {
        if records[i].is_some() && intact[i] {
            target_bank = 1 - i;
            break;
        }
    }

    let stable = Stable {
        generation: input.boot_update.generation,
        image: input.candidate_image,
    };
    Ok(PromotionCommitPlan {
        target_bank,
        stable,
        record_bytes: stable.encode(),
    })
}

/// Register-accurate Intel 6300ESB PCI/MMIO hardware watchdog model implementing [`I6300EsbIo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimulatedI6300Esb {
    pci_cmd: u16,
    esb_cfg: u16,
    esb_lock: u8,
    timer1_preload: u32,
    timer2_preload: u32,
    countdown_ticks: u64,
    reload_status: u16,
    unlock_stage: u8,
    pets: u64,
    resets_triggered: u64,
    unreadable_config: bool,
}

impl Default for SimulatedI6300Esb {
    fn default() -> Self {
        Self::new()
    }
}

impl SimulatedI6300Esb {
    /// Creates a freshly power-cycled Intel 6300ESB watchdog (unlocked, disarmed, latch clear).
    pub const fn new() -> Self {
        Self {
            pci_cmd: 0,
            esb_cfg: I6300ESB_CFG_REBOOT_DISABLE,
            esb_lock: 0,
            timer1_preload: 0x000F_FFFF,
            timer2_preload: 0x000F_FFFF,
            countdown_ticks: 0,
            reload_status: 0,
            unlock_stage: 0,
            pets: 0,
            resets_triggered: 0,
            unreadable_config: false,
        }
    }

    /// Returns `true` when the watchdog is enabled in reset mode (not free-running).
    pub const fn is_armed(&self) -> bool {
        (self.esb_lock & I6300ESB_LOCK_ENABLE) != 0
            && (self.esb_lock & I6300ESB_LOCK_FUNC_FREERUN) == 0
    }

    /// Returns `true` when Stage 2 expiry will issue a hardware reset.
    pub const fn is_reboot_enabled(&self) -> bool {
        (self.esb_cfg & I6300ESB_CFG_REBOOT_DISABLE) == 0
    }

    /// Returns `true` when the sticky previous-timeout reset latch is set.
    pub const fn fired_prev(&self) -> bool {
        (self.reload_status & (I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT)) != 0
    }

    /// Total number of unlocked reload/keepalive pings observed.
    pub const fn pets(&self) -> u64 {
        self.pets
    }

    /// Total number of hardware resets triggered by Stage 2 expiry.
    pub const fn resets_triggered(&self) -> u64 {
        self.resets_triggered
    }

    /// Stage 1 20-bit preload counter.
    pub const fn stage1_ticks(&self) -> u32 {
        self.timer1_preload
    }

    /// Stage 2 20-bit preload counter.
    pub const fn stage2_ticks(&self) -> u32 {
        self.timer2_preload
    }

    /// Remaining countdown ticks across Stage 1 + Stage 2.
    pub const fn remaining_ticks(&self) -> u64 {
        self.countdown_ticks
    }

    /// Locks the `NOWAYOUT` bit until the next simulated reset.
    pub fn lock_nowayout(&mut self) {
        self.esb_lock |= I6300ESB_LOCK_NOWAYOUT;
    }

    /// Simulates PCI bus read failures (`0xFF` / `0xFFFF`).
    pub fn set_unreadable_config(&mut self, unreadable: bool) {
        self.unreadable_config = unreadable;
    }

    /// Advances hardware clock by `elapsed_secs`. Returns `true` if Stage 2 expired and reset.
    pub fn advance_secs(&mut self, elapsed_secs: u32) -> bool {
        if !self.is_armed() {
            return false;
        }
        let ticks = (elapsed_secs as u64).saturating_mul(I6300ESB_TICKS_PER_SEC_1KHZ as u64);
        if ticks >= self.countdown_ticks {
            self.countdown_ticks = 0;
            if self.is_reboot_enabled() {
                self.resets_triggered = self.resets_triggered.saturating_add(1);
                // Hardware reset clears lock/enable/config while latching sticky timeout status.
                self.pci_cmd = 0;
                self.esb_cfg = I6300ESB_CFG_REBOOT_DISABLE;
                self.esb_lock = 0;
                self.unlock_stage = 0;
                self.reload_status = I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT;
                return true;
            }
        } else {
            self.countdown_ticks -= ticks;
        }
        false
    }

    /// Simulates a warm/cold reset preserving the sticky previous-timeout status latch.
    pub fn simulate_reboot_preserving_latch(&mut self) {
        let sticky =
            self.reload_status & (I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT);
        self.pci_cmd = 0;
        self.esb_cfg = I6300ESB_CFG_REBOOT_DISABLE;
        self.esb_lock = 0;
        self.unlock_stage = 0;
        self.countdown_ticks = 0;
        self.reload_status = sticky;
    }
}

impl I6300EsbIo for SimulatedI6300Esb {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        if self.unreadable_config {
            return u16::MAX;
        }
        match offset {
            PCI_COMMAND_REG => self.pci_cmd,
            I6300ESB_PCI_CONFIG_REG => self.esb_cfg,
            _ => 0,
        }
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        if self.unreadable_config {
            return;
        }
        match offset {
            PCI_COMMAND_REG => self.pci_cmd = val & PCI_COMMAND_MEM_SPACE,
            I6300ESB_PCI_CONFIG_REG => self.esb_cfg = val & I6300ESB_CFG_MASK,
            _ => {}
        }
    }

    fn read_cfg8(&mut self, offset: u8) -> u8 {
        if self.unreadable_config {
            return u8::MAX;
        }
        if offset == I6300ESB_PCI_LOCK_REG {
            self.esb_lock
        } else {
            0
        }
    }

    fn write_cfg8(&mut self, offset: u8, val: u8) {
        if self.unreadable_config || offset != I6300ESB_PCI_LOCK_REG {
            return;
        }
        if (self.esb_lock & I6300ESB_LOCK_NOWAYOUT) != 0 {
            return;
        }
        self.esb_lock = val & 0x07;
    }

    fn read_mmio16(&mut self, offset: usize) -> u16 {
        if (self.pci_cmd & PCI_COMMAND_MEM_SPACE) == 0 {
            return u16::MAX;
        }
        if offset == I6300ESB_MMIO_RELOAD {
            self.reload_status
        } else {
            0
        }
    }

    fn write_mmio16(&mut self, offset: usize, val: u16) {
        if (self.pci_cmd & PCI_COMMAND_MEM_SPACE) == 0 || offset != I6300ESB_MMIO_RELOAD {
            return;
        }
        if self.unlock_stage == 2 {
            self.unlock_stage = 0;
            if (val & I6300ESB_RELOAD_PING) != 0 {
                self.countdown_ticks =
                    (self.timer1_preload as u64).saturating_add(self.timer2_preload as u64);
                self.pets = self.pets.saturating_add(1);
            }
            let clear_mask = val & (I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT);
            self.reload_status &= !clear_mask;
            return;
        }
        if val == I6300ESB_UNLOCK1 {
            self.unlock_stage = 1;
        } else if val == I6300ESB_UNLOCK2 && self.unlock_stage == 1 {
            self.unlock_stage = 2;
        } else {
            self.unlock_stage = 0;
        }
    }

    fn write_mmio32(&mut self, offset: usize, val: u32) {
        if (self.pci_cmd & PCI_COMMAND_MEM_SPACE) == 0 {
            return;
        }
        if self.unlock_stage != 2 {
            self.unlock_stage = 0;
            return;
        }
        self.unlock_stage = 0;
        let masked = val & 0x000F_FFFF;
        match offset {
            I6300ESB_MMIO_TIMER1 => self.timer1_preload = masked,
            I6300ESB_MMIO_TIMER2 => self.timer2_preload = masked,
            _ => {}
        }
    }
}

/// Files stored inside `\EFI\cranos\` on the boot ESP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EspFile {
    TrialImage,
    TrialMeta,
    Stable0Image,
    Stable0Meta,
    Stable1Image,
    Stable1Meta,
}

impl EspFile {
    /// Canonical uppercase 8.3 filename on the EFI System Partition.
    pub const fn filename(self) -> &'static str {
        match self {
            Self::TrialImage => TRIAL_IMAGE,
            Self::TrialMeta => TRIAL_META,
            Self::Stable0Image => BANKS[0].1,
            Self::Stable0Meta => BANKS[0].0,
            Self::Stable1Image => BANKS[1].1,
            Self::Stable1Meta => BANKS[1].0,
        }
    }

    /// Stable payload file for bank index `0` or `1`.
    pub const fn stable_image(bank: usize) -> Self {
        if bank == 0 {
            Self::Stable0Image
        } else {
            Self::Stable1Image
        }
    }

    /// Stable metadata commit file for bank index `0` or `1`.
    pub const fn stable_meta(bank: usize) -> Self {
        if bank == 0 {
            Self::Stable0Meta
        } else {
            Self::Stable1Meta
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

/// Fault injected during `Candidate::consume` in-place trial decrement on `SLOTB.MET`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrialDebitFault {
    SeekFail,
    WriteFail,
    ShortWrite,
    FlushFail,
    CloseFail,
    StaleReadback,
    TruncatedReadback,
    FirmwareReadsDeadAfterFlushFail,
    PowerCutTornMirror,
}

/// Write-step fault injected by [`FaultInjectingBootStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteFaultKind {
    PowerCutTruncate { keep_bytes: usize },
    PowerCutCorruptPrefix { corrupt_bytes: usize, xor_mask: u8 },
    PowerCutUncommitted,
    ReadOnlyMedia,
    OutOfSpace { free_bytes: usize },
    PostWriteBitflip { byte_offset: usize, bit_mask: u8 },
}

/// Rule controlling when a [`WriteFaultKind`] triggers on [`FaultInjectingBootStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WriteFaultRule {
    pub target: Option<EspFile>,
    pub on_write_index: Option<u64>,
    pub kind: WriteFaultKind,
}

/// Storage error returned by [`FaultInjectingBootStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    PowerLoss,
    ReadOnly,
    NoSpace,
    IoFailure,
}

/// Deterministic fault-injecting ESP + immutable embedded Recovery model.
#[derive(Clone, Debug)]
pub struct FaultInjectingBootStore {
    recovery_bytes: Vec<u8>,
    recovery_image: Image,
    files: [Option<Vec<u8>>; 6],
    esp_mounted: bool,
    firmware_reads_dead: bool,
    write_fault: Option<WriteFaultRule>,
    debit_fault: Option<TrialDebitFault>,
    write_count: u64,
    power_cuts_injected: u64,
}

impl FaultInjectingBootStore {
    /// Creates a clean ESP model paired with an immutable verified Recovery A kernel image.
    pub fn new(recovery_elf: Vec<u8>) -> Result<Self, KernelElfError> {
        let (recovery_image, _) = describe_kernel_image(&recovery_elf)?;
        Ok(Self {
            recovery_bytes: recovery_elf,
            recovery_image,
            files: [None, None, None, None, None, None],
            esp_mounted: true,
            firmware_reads_dead: false,
            write_fault: None,
            debit_fault: None,
            write_count: 0,
            power_cuts_injected: 0,
        })
    }

    /// Verified descriptor of the immutable embedded Recovery A kernel.
    pub const fn recovery_image(&self) -> Image {
        self.recovery_image
    }

    /// Borrowed bytes of the immutable embedded Recovery A kernel.
    pub fn recovery_bytes(&self) -> &[u8] {
        &self.recovery_bytes
    }

    /// Reads an ESP file if present and firmware reads are active.
    pub fn file(&self, file: EspFile) -> Option<&[u8]> {
        if self.firmware_reads_dead {
            return None;
        }
        self.files[file.index()].as_deref()
    }

    /// Directly writes an ESP file bypassing write faults (for test fixture construction).
    pub fn set_raw_file(&mut self, file: EspFile, data: Vec<u8>) {
        self.files[file.index()] = Some(data);
    }

    /// Removes an ESP file directly (for corruption / missing-bank fault injection).
    pub fn delete_file(&mut self, file: EspFile) {
        self.files[file.index()] = None;
    }

    /// Flips bits at `offset` in `file`, returning `true` when the byte existed.
    pub fn corrupt_byte(&mut self, file: EspFile, offset: usize, xor_mask: u8) -> bool {
        if let Some(bytes) = self.files[file.index()].as_mut()
            && let Some(slot) = bytes.get_mut(offset)
        {
            *slot ^= xor_mask;
            return true;
        }
        false
    }

    /// Truncates `file` to `new_len` bytes, returning `true` when the file existed.
    pub fn truncate_file(&mut self, file: EspFile, new_len: usize) -> bool {
        if let Some(bytes) = self.files[file.index()].as_mut() {
            bytes.truncate(new_len);
            return true;
        }
        false
    }

    /// Arms a one-shot write fault rule.
    pub fn arm_write_fault(&mut self, rule: WriteFaultRule) {
        self.write_fault = Some(rule);
    }

    /// Clears any armed write fault rule.
    pub fn clear_write_fault(&mut self) {
        self.write_fault = None;
    }

    /// Arms a one-shot trial-debit fault for the next `Candidate::consume` call.
    pub fn arm_debit_fault(&mut self, fault: TrialDebitFault) {
        self.debit_fault = Some(fault);
    }

    /// Clears any armed trial-debit fault.
    pub fn clear_debit_fault(&mut self) {
        self.debit_fault = None;
    }

    /// Controls whether the kernel sees an unambiguous mounted boot ESP.
    pub fn set_esp_mounted(&mut self, mounted: bool) {
        self.esp_mounted = mounted;
    }

    /// Returns whether the boot ESP is currently mounted.
    pub const fn esp_mounted(&self) -> bool {
        self.esp_mounted
    }

    /// Total write operations attempted through [`write_file`].
    pub const fn write_count(&self) -> u64 {
        self.write_count
    }

    /// Total simulated power-cut interruptions injected.
    pub const fn power_cuts_injected(&self) -> u64 {
        self.power_cuts_injected
    }

    /// Resets volatile firmware-read failure state across a simulated reboot.
    pub fn reset_firmware_session(&mut self) {
        self.firmware_reads_dead = false;
    }

    /// Copies this ESP disk state into caller-owned `dst`, reusing `dst`'s existing file buffers
    /// and skipping the immutable Recovery A payload copy when already identical (`0` steady-state
    /// heap allocations). Clears volatile fault rules on `dst`.
    pub fn snapshot_disk_into(&self, dst: &mut Self) {
        if dst.recovery_image != self.recovery_image
            || dst.recovery_bytes.len() != self.recovery_bytes.len()
        {
            dst.recovery_bytes.clear();
            dst.recovery_bytes.extend_from_slice(&self.recovery_bytes);
            dst.recovery_image = self.recovery_image;
        }
        for (dst_slot, src_slot) in dst.files.iter_mut().zip(self.files.iter()) {
            match (dst_slot, src_slot) {
                (Some(dst_vec), Some(src_vec)) => {
                    dst_vec.clear();
                    dst_vec.extend_from_slice(src_vec);
                }
                (slot @ None, Some(src_vec)) => {
                    *slot = Some(src_vec.clone());
                }
                (slot, None) => {
                    *slot = None;
                }
            }
        }
        dst.esp_mounted = self.esp_mounted;
        dst.firmware_reads_dead = false;
        dst.write_fault = None;
        dst.debit_fault = None;
        dst.write_count = self.write_count;
        dst.power_cuts_injected = self.power_cuts_injected;
    }

    /// Clones the full ESP state (clearing volatile faults) for branching power-loss sweeps.
    pub fn snapshot_disk(&self) -> Self {
        let mut copy = self.clone();
        copy.firmware_reads_dead = false;
        copy.write_fault = None;
        copy.debit_fault = None;
        copy
    }

    /// Transactional ESP file write reusing existing slot capacity on clean updates.
    pub fn write_file_copy(&mut self, target: EspFile, data: &[u8]) -> Result<(), StoreError> {
        let fault_matches = self.write_fault.is_some_and(|rule| {
            rule.target.is_none_or(|t| t == target)
                && rule
                    .on_write_index
                    .is_none_or(|idx| idx == self.write_count)
        });
        if !fault_matches && let Some(slot) = self.files[target.index()].as_mut() {
            self.write_count = self.write_count.saturating_add(1);
            slot.clear();
            slot.extend_from_slice(data);
            return Ok(());
        }
        self.write_file(target, data.to_vec())
    }

    /// Copies one ESP slot into another, reusing `dst`'s existing vector buffer with zero heap
    /// allocation whenever no write fault is armed and `dst` already has capacity.
    ///
    /// Returns `None` if `src` is absent.
    pub fn copy_file_within(
        &mut self,
        src: EspFile,
        dst: EspFile,
    ) -> Option<Result<(), StoreError>> {
        let s_idx = src.index();
        let d_idx = dst.index();
        self.files[s_idx].as_ref()?;
        if self.write_fault.is_none() {
            if s_idx == d_idx {
                self.write_count = self.write_count.saturating_add(1);
                return Some(Ok(()));
            }
            let (src_slot, dst_slot) = if s_idx < d_idx {
                let (left, right) = self.files.split_at_mut(d_idx);
                (&left[s_idx], &mut right[0])
            } else {
                let (left, right) = self.files.split_at_mut(s_idx);
                (&right[0], &mut left[d_idx])
            };
            if let (Some(src_bytes), Some(dst_vec)) = (src_slot.as_deref(), dst_slot.as_mut()) {
                self.write_count = self.write_count.saturating_add(1);
                dst_vec.clear();
                dst_vec.extend_from_slice(src_bytes);
                return Some(Ok(()));
            }
        }
        let cloned = self.files[s_idx].as_deref()?.to_vec();
        Some(self.write_file(dst, cloned))
    }

    /// Transactional ESP file write with deterministic fault injection.
    pub fn write_file(&mut self, target: EspFile, data: Vec<u8>) -> Result<(), StoreError> {
        let step = self.write_count;
        self.write_count = self.write_count.saturating_add(1);

        if let Some(rule) = self.write_fault {
            let target_matches = rule.target.is_none_or(|t| t == target);
            let step_matches = rule.on_write_index.is_none_or(|idx| idx == step);
            if target_matches && step_matches {
                self.write_fault = None;
                match rule.kind {
                    WriteFaultKind::PowerCutTruncate { keep_bytes } => {
                        self.power_cuts_injected = self.power_cuts_injected.saturating_add(1);
                        let keep = keep_bytes.min(data.len());
                        let mut torn = data;
                        torn.truncate(keep);
                        self.files[target.index()] = Some(torn);
                        return Err(StoreError::PowerLoss);
                    }
                    WriteFaultKind::PowerCutCorruptPrefix {
                        corrupt_bytes,
                        xor_mask,
                    } => {
                        self.power_cuts_injected = self.power_cuts_injected.saturating_add(1);
                        let mut torn = data;
                        let count = corrupt_bytes.min(torn.len());
                        let mask = if xor_mask == 0 { 0xA5 } else { xor_mask };
                        for b in &mut torn[..count] {
                            *b ^= mask;
                        }
                        self.files[target.index()] = Some(torn);
                        return Err(StoreError::PowerLoss);
                    }
                    WriteFaultKind::PowerCutUncommitted => {
                        self.power_cuts_injected = self.power_cuts_injected.saturating_add(1);
                        return Err(StoreError::PowerLoss);
                    }
                    WriteFaultKind::ReadOnlyMedia => {
                        return Err(StoreError::ReadOnly);
                    }
                    WriteFaultKind::OutOfSpace { free_bytes } => {
                        if data.len() > free_bytes {
                            return Err(StoreError::NoSpace);
                        }
                    }
                    WriteFaultKind::PostWriteBitflip {
                        byte_offset,
                        bit_mask,
                    } => {
                        let mut mutated = data;
                        if let Some(slot) = mutated.get_mut(byte_offset) {
                            *slot ^= if bit_mask == 0 { 1 } else { bit_mask };
                        }
                        self.files[target.index()] = Some(mutated);
                        return Ok(());
                    }
                }
            }
        }

        self.files[target.index()] = Some(data);
        Ok(())
    }

    fn consume_trial_debit(&mut self, meta: Candidate, raw: &mut [u8]) -> bool {
        let fault = self.debit_fault.take();
        let Some(disk_slice) = self.files[EspFile::TrialMeta.index()].as_deref() else {
            return false;
        };
        if disk_slice.len() > MAX_META {
            return false;
        }
        let disk_len = disk_slice.len();
        let mut disk_before_buf = [0u8; MAX_META];
        disk_before_buf[..disk_len].copy_from_slice(disk_slice);
        let disk_before = &disk_before_buf[..disk_len];

        struct DebitState {
            working: [u8; MAX_META],
            len: usize,
            cursor: usize,
            flushed: bool,
            dead_after_flush: bool,
        }

        struct SimTrialHandle<'a> {
            state: &'a core::cell::RefCell<DebitState>,
            fault: Option<TrialDebitFault>,
        }

        impl TrialFile for SimTrialHandle<'_> {
            fn seek(&mut self, offset: usize) -> Option<()> {
                if self.fault == Some(TrialDebitFault::SeekFail) {
                    return None;
                }
                let mut st = self.state.borrow_mut();
                if offset > st.len {
                    return None;
                }
                st.cursor = offset;
                Some(())
            }

            fn write(&mut self, count: &[u8]) -> Option<usize> {
                let mut st = self.state.borrow_mut();
                match self.fault {
                    Some(TrialDebitFault::WriteFail) => return None,
                    Some(TrialDebitFault::ShortWrite) => {
                        let short = count.len().saturating_sub(1);
                        let cursor = st.cursor;
                        if short > 0 && cursor + short <= st.len {
                            st.working[cursor..cursor + short].copy_from_slice(&count[..short]);
                        }
                        return Some(short);
                    }
                    Some(TrialDebitFault::PowerCutTornMirror) => {
                        let cursor = st.cursor;
                        if !count.is_empty() && cursor < st.len {
                            st.working[cursor] = count[0];
                        }
                        st.flushed = true;
                        return None;
                    }
                    _ => {}
                }
                let start = st.cursor;
                let end = start.checked_add(count.len())?;
                if end > st.len {
                    return None;
                }
                st.working[start..end].copy_from_slice(count);
                st.cursor = end;
                Some(count.len())
            }

            fn flush(&mut self) -> Option<()> {
                let mut st = self.state.borrow_mut();
                match self.fault {
                    Some(TrialDebitFault::FlushFail) => return None,
                    Some(TrialDebitFault::FirmwareReadsDeadAfterFlushFail) => {
                        st.dead_after_flush = true;
                        return None;
                    }
                    _ => {}
                }
                st.flushed = true;
                Some(())
            }

            fn close(self) -> Option<()> {
                if self.fault == Some(TrialDebitFault::CloseFail) {
                    return None;
                }
                Some(())
            }
        }

        let state = core::cell::RefCell::new(DebitState {
            working: disk_before_buf,
            len: disk_len,
            cursor: 0,
            flushed: false,
            dead_after_flush: false,
        });
        let handle = SimTrialHandle {
            state: &state,
            fault,
        };

        let ok = meta
            .consume(raw, handle, |readback| {
                let st = state.borrow();
                let live: &[u8] = match fault {
                    Some(TrialDebitFault::StaleReadback) => disk_before,
                    Some(TrialDebitFault::TruncatedReadback) => {
                        let cut = st.len.saturating_sub(1);
                        if cut > readback.len() {
                            return None;
                        }
                        readback[..cut].copy_from_slice(&st.working[..cut]);
                        return Some(cut);
                    }
                    _ => &st.working[..st.len],
                };
                if live.len() > readback.len() {
                    return None;
                }
                readback[..live.len()].copy_from_slice(live);
                Some(live.len())
            })
            .is_some();

        let st = state.into_inner();
        if st.dead_after_flush {
            self.firmware_reads_dead = true;
        }
        let persist_working = fault == Some(TrialDebitFault::PowerCutTornMirror)
            || ok
            || (st.flushed && fault == Some(TrialDebitFault::CloseFail));
        if fault == Some(TrialDebitFault::PowerCutTornMirror) {
            self.power_cuts_injected = self.power_cuts_injected.saturating_add(1);
        }
        if persist_working && let Some(slot) = self.files[EspFile::TrialMeta.index()].as_mut() {
            slot.clear();
            slot.extend_from_slice(&st.working[..st.len]);
        }
        ok && fault != Some(TrialDebitFault::PowerCutTornMirror)
    }
}

/// Errors produced by [`UpdateMachine`] during staging, arming, promotion, or clearing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpdateError {
    KernelElf(KernelElfError),
    Store(StoreError),
    EspUnavailable,
    MissingBootIdentity,
    NoHealthyTrial,
    TrialInvalidated,
    MissingTrialMetadata,
    CandidateChangedSinceBoot,
    GenerationDrifted,
    LegacyDigestMismatch,
}

/// Live volatile state of the currently running kernel instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunningBoot {
    pub slot: u8,
    pub update: BootUpdate,
    pub health: Option<BootUpdate>,
    pub invalidated: bool,
    pub watchdog_policy: WatchdogPolicy,
    pub hw_watchdog_fired_prev: bool,
}

/// Telemetry emitted by each simulated reboot through [`UpdateMachine::boot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootOutcome {
    pub slot: u8,
    pub generation: u64,
    pub active_kernel_sha256: [u8; 32],
    pub trial_boot: bool,
    pub debit_unconfirmed: bool,
    pub trial_elf_failed: bool,
    pub hw_watchdog_armed: bool,
    pub hw_watchdog_timeout_secs: u32,
    pub hw_watchdog_fired_prev: bool,
    pub update: BootUpdate,
}

/// End-to-end three-generation bootloader + kernel update + i6300esb watchdog state machine.
#[derive(Clone, Debug)]
pub struct UpdateMachine {
    pub store: FaultInjectingBootStore,
    pub watchdog: SimulatedI6300Esb,
    pub explicit_watchdog_secs: u32,
    pub trial_watchdog_secs: u32,
    running: Option<RunningBoot>,
    history: Vec<BootOutcome>,
}

impl UpdateMachine {
    /// Initializes an update machine directly from an already-validated [`FaultInjectingBootStore`].
    pub const fn from_store(store: FaultInjectingBootStore) -> Self {
        Self {
            store,
            watchdog: SimulatedI6300Esb::new(),
            explicit_watchdog_secs: 0,
            trial_watchdog_secs: 0,
            running: None,
            history: Vec::new(),
        }
    }

    /// Initializes an update machine with immutable Recovery A and default watchdog settings.
    pub fn new(recovery_elf: Vec<u8>) -> Result<Self, KernelElfError> {
        Ok(Self::from_store(FaultInjectingBootStore::new(
            recovery_elf,
        )?))
    }

    /// Resets this machine from `src`, reusing all ESP file and `history` `Vec` buffers with zero
    /// steady-state heap allocations across branching power-loss and rollback simulations.
    pub fn reset_from_store(&mut self, src: &FaultInjectingBootStore) {
        src.snapshot_disk_into(&mut self.store);
        self.watchdog = SimulatedI6300Esb::new();
        self.explicit_watchdog_secs = 0;
        self.trial_watchdog_secs = 0;
        self.running = None;
        self.history.clear();
    }

    /// Clears recorded boot history while preserving existing `history` vector capacity.
    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    /// Configures `\EFI\cranos\watchdog` using the real 20..=600 s clamp.
    pub fn set_explicit_watchdog_secs(&mut self, raw: u32) {
        self.explicit_watchdog_secs = clamp_explicit_watchdog_secs(raw);
    }

    /// Configures `\EFI\cranos\trial_watchdog` using the real 4..=600 s clamp.
    pub fn set_trial_watchdog_secs(&mut self, raw: u32) {
        self.trial_watchdog_secs = clamp_trial_watchdog_secs(raw);
    }

    /// Currently running kernel state, if booted.
    pub fn running(&self) -> Option<&RunningBoot> {
        self.running.as_ref()
    }

    /// Complete boot history recorded by this machine.
    pub fn boot_history(&self) -> &[BootOutcome] {
        &self.history
    }

    /// Returns `true` when immutable Recovery A bytes still match their initial verified digest.
    pub fn recovery_intact(&self) -> bool {
        describe_kernel_image(self.store.recovery_bytes())
            .is_ok_and(|(img, _)| img == self.store.recovery_image())
    }

    /// Returns the newest verified `(bank_index, Stable)` currently stored on the ESP.
    pub fn newest_valid_stable(&self) -> Option<(usize, Stable)> {
        let banks = self.decode_stable_banks();
        for idx in newest_first(&banks) {
            let Some(stable) = banks[idx] else {
                continue;
            };
            if self.load_verified_file(EspFile::stable_image(idx), stable.image) {
                return Some((idx, stable));
            }
        }
        None
    }

    /// Runs bootloader slot selection, trial debit, ELF verification, and i6300esb arming.
    pub fn boot(&mut self) -> BootOutcome {
        self.store.reset_firmware_session();
        self.watchdog.simulate_reboot_preserving_latch();
        let probe = probe_i6300esb(&mut self.watchdog).ok();
        let fired_prev = probe.is_some_and(|p| p.fired_prev);

        let banks = self.decode_stable_banks();
        let order = newest_first(&banks);
        let current = banks[order[0]];

        let mut trial_buf = [0u8; MAX_META];
        let mut trial_len = 0usize;
        let candidate = self.store.file(EspFile::TrialMeta).and_then(|raw| {
            if raw.len() > MAX_META {
                return None;
            }
            trial_len = raw.len();
            trial_buf[..trial_len].copy_from_slice(raw);
            Candidate::decode(&trial_buf[..trial_len])
        });

        let mut debit_unconfirmed = false;
        let mut trial_elf_failed = false;

        let (slot, update) = 'select: {
            if let Some(meta) = candidate {
                if meta.image.size == 0 {
                    break 'select (
                        RECOVERY,
                        BootUpdate::verified(0, self.store.recovery_image().hash),
                    );
                }
                if meta.promoted && current.is_none() {
                    if self.load_verified_file(EspFile::TrialImage, meta.image) {
                        break 'select (CANDIDATE, BootUpdate::verified(0, meta.image.hash));
                    }
                    trial_elf_failed = true;
                    break 'select (
                        RECOVERY,
                        BootUpdate::verified(0, self.store.recovery_image().hash),
                    );
                }
            }

            // Mirror cranos-boot/src/slot_ab.rs: preload verified Stable fallback into memory
            // BEFORE attempting any trial metadata write (protects against dead firmware reads).
            let fallback = order.into_iter().find_map(|i| {
                let stable = banks[i]?;
                self.load_verified_file(EspFile::stable_image(i), stable.image)
                    .then_some((
                        STABLE,
                        BootUpdate::verified(stable.generation, stable.image.hash),
                    ))
            });
            let current_verified = fallback.is_some_and(|(_, u)| {
                current.is_some_and(|s| {
                    u.generation == s.generation && u.active_kernel_sha256 == s.image.hash
                })
            });

            if let Some(meta) = candidate
                && meta.tries > 0
                && !(current_verified && current.is_some_and(|s| s.image == meta.image))
                && let Some(generation) = current.map_or(0, |s| s.generation).checked_add(1)
            {
                if !self
                    .store
                    .consume_trial_debit(meta, &mut trial_buf[..trial_len])
                {
                    debit_unconfirmed = true;
                } else if self.load_verified_file(EspFile::TrialImage, meta.image) {
                    break 'select (
                        CANDIDATE,
                        BootUpdate::trial(generation, meta.image.hash, &trial_buf[..trial_len]),
                    );
                } else {
                    trial_elf_failed = true;
                }
            }

            fallback.unwrap_or((
                RECOVERY,
                BootUpdate::verified(0, self.store.recovery_image().hash),
            ))
        };

        let trial_wd = if update.trial_boot != 0 {
            if self.trial_watchdog_secs > 0 {
                self.trial_watchdog_secs
            } else {
                DEFAULT_TRIAL_WATCHDOG_SECS
            }
        } else {
            0
        };
        let policy = WatchdogPolicy::new(
            self.explicit_watchdog_secs,
            trial_wd,
            update.trial_boot != 0,
        );
        let effective = policy.effective_secs();
        let hw_armed = if effective > 0 {
            arm_i6300esb(&mut self.watchdog, effective).is_ok()
        } else {
            let _ = disarm_i6300esb(&mut self.watchdog);
            false
        };

        self.running = Some(RunningBoot {
            slot,
            update,
            health: None,
            invalidated: false,
            watchdog_policy: policy,
            hw_watchdog_fired_prev: fired_prev,
        });

        let outcome = BootOutcome {
            slot,
            generation: update.generation,
            active_kernel_sha256: update.active_kernel_sha256,
            trial_boot: update.trial_boot != 0,
            debit_unconfirmed,
            trial_elf_failed,
            hw_watchdog_armed: hw_armed,
            hw_watchdog_timeout_secs: if hw_armed { effective } else { 0 },
            hw_watchdog_fired_prev: fired_prev,
            update,
        };
        self.history.push(outcome);
        outcome
    }

    /// Pets the simulated Intel 6300ESB watchdog, optionally clearing its sticky timeout latch.
    pub fn pet_watchdog(&mut self, clear_fired_flag: bool) {
        pet_i6300esb(&mut self.watchdog, clear_fired_flag);
    }

    /// Completes early kernel startup, clears the previous-timeout latch, and records trial health.
    pub fn record_health(&mut self, healthy: bool) -> bool {
        let Some(mut running) = self.running else {
            return false;
        };
        if self.watchdog.fired_prev() {
            clear_i6300esb_fired_flag(&mut self.watchdog);
        }
        if running.slot == CANDIDATE && running.update.trial_boot == 1 {
            if self.watchdog.is_armed() {
                pet_i6300esb(&mut self.watchdog, false);
            }
            if healthy && self.store.esp_mounted() {
                running.health = Some(running.update);
                self.running = Some(running);
                return true;
            }
        }
        self.running = Some(running);
        false
    }

    /// Simulates a hung candidate kernel failing to pet `i6300esb` until hardware reset fires.
    pub fn simulate_trial_hang_and_reset(&mut self, elapsed_secs: u32) -> bool {
        let reset = self.watchdog.advance_secs(elapsed_secs);
        if reset {
            self.running = None;
        }
        reset
    }

    /// Stages a new kernel ELF into `CRANOS_B.ELF` and arms `SLOTB.MET` with mirrored tries.
    pub fn stage_and_arm_candidate(
        &mut self,
        elf: &[u8],
        tries: u32,
    ) -> Result<Image, UpdateError> {
        if !self.store.esp_mounted() {
            return Err(UpdateError::EspUnavailable);
        }
        let (image, _) = describe_kernel_image(elf).map_err(UpdateError::KernelElf)?;
        self.preserve_legacy_if_needed()?;
        self.invalidate_running_trial();
        self.store
            .write_file_copy(EspFile::TrialImage, elf)
            .map_err(UpdateError::Store)?;
        self.write_candidate_meta(image, tries.clamp(1, MAX_TRIES as u32) as u8)?;
        Ok(image)
    }

    /// Arms an already-staged `CRANOS_B.ELF` with `tries` (`1..=MAX_TRIES`).
    pub fn arm_existing_candidate(&mut self, tries: u32) -> Result<Image, UpdateError> {
        if !self.store.esp_mounted() {
            return Err(UpdateError::EspUnavailable);
        }
        self.preserve_legacy_if_needed()?;
        let data = self
            .store
            .file(EspFile::TrialImage)
            .ok_or(UpdateError::MissingTrialMetadata)?;
        let (image, _) = describe_kernel_image(data).map_err(UpdateError::KernelElf)?;
        self.write_candidate_meta(image, tries.clamp(1, MAX_TRIES as u32) as u8)?;
        Ok(image)
    }

    /// Promotes the currently booted healthy Slot B trial into the inactive Stable bank.
    pub fn promote_trial(&mut self) -> Result<Stable, UpdateError> {
        if !self.store.esp_mounted() {
            return Err(UpdateError::EspUnavailable);
        }
        let running = self.running.ok_or(UpdateError::MissingBootIdentity)?;
        let mut raw_buf = [0u8; MAX_META];
        let raw_slice = self
            .store
            .file(EspFile::TrialMeta)
            .ok_or(UpdateError::MissingTrialMetadata)?;
        if raw_slice.len() > MAX_META {
            return Err(UpdateError::MissingTrialMetadata);
        }
        let raw_len = raw_slice.len();
        raw_buf[..raw_len].copy_from_slice(raw_slice);
        let raw = &raw_buf[..raw_len];

        let elf_slice = self
            .store
            .file(EspFile::TrialImage)
            .ok_or(UpdateError::MissingTrialMetadata)?;
        let (image, _) = describe_kernel_image(elf_slice).map_err(UpdateError::KernelElf)?;

        let banks = self.decode_stable_banks();
        let bank0_intact =
            banks[0].is_some_and(|s| self.load_verified_file(EspFile::Stable0Image, s.image));
        let bank1_intact =
            banks[1].is_some_and(|s| self.load_verified_file(EspFile::Stable1Image, s.image));

        let plan = plan_promotion_commit(&PromotionPlanInput {
            boot_update: running.update,
            health: running.health,
            invalidated: running.invalidated,
            trial_meta_raw: raw,
            candidate_image: image,
            stable0_meta: self.store.file(EspFile::Stable0Meta),
            stable1_meta: self.store.file(EspFile::Stable1Meta),
            bank0_intact,
            bank1_intact,
        })?;

        self.store
            .copy_file_within(EspFile::TrialImage, EspFile::stable_image(plan.target_bank))
            .ok_or(UpdateError::MissingTrialMetadata)?
            .map_err(UpdateError::Store)?;
        self.store
            .write_file_copy(EspFile::stable_meta(plan.target_bank), &plan.record_bytes)
            .map_err(UpdateError::Store)?;

        if Candidate::decode(raw).is_some_and(|m| m.tries > 0) {
            let _ = self.write_candidate_meta(image, 0);
        }

        if let Some(live) = self.running.as_mut() {
            live.invalidated = true;
            match live.watchdog_policy.on_trial_promoted() {
                PromotionWatchdogAction::Disarm => {
                    let _ = disarm_i6300esb(&mut self.watchdog);
                }
                PromotionWatchdogAction::RearmExplicit(secs) => {
                    let _ = arm_i6300esb(&mut self.watchdog, secs);
                }
                PromotionWatchdogAction::KeepArmed(_) => {}
            }
        }
        Ok(plan.stable)
    }

    /// Writes the explicit Recovery A clear tombstone (`tries=0/0, size=0, sha256=0..0`).
    pub fn clear_candidate(&mut self) -> Result<(), UpdateError> {
        if !self.store.esp_mounted() {
            return Err(UpdateError::EspUnavailable);
        }
        self.write_candidate_meta(
            Image {
                size: 0,
                hash: [0; 32],
            },
            0,
        )
    }

    fn decode_stable_banks(&self) -> [Option<Stable>; 2] {
        [
            self.store
                .file(EspFile::Stable0Meta)
                .and_then(Stable::decode),
            self.store
                .file(EspFile::Stable1Meta)
                .and_then(Stable::decode),
        ]
    }

    fn load_verified_file(&self, file: EspFile, expected: Image) -> bool {
        let Some(bytes) = self.store.file(file) else {
            return false;
        };
        if bytes.len() != expected.size {
            return false;
        }
        describe_kernel_image(bytes).is_ok_and(|(img, _)| img == expected)
    }

    fn invalidate_running_trial(&mut self) {
        if let Some(live) = self.running.as_mut() {
            live.invalidated = true;
        }
    }

    fn write_candidate_meta(&mut self, image: Image, tries: u8) -> Result<(), UpdateError> {
        self.invalidate_running_trial();
        let mut buf = [0u8; MAX_META];
        let len = write_candidate_manifest_stack(image, tries, true, &mut buf);
        self.store
            .write_file_copy(EspFile::TrialMeta, &buf[..len])
            .map_err(UpdateError::Store)
    }

    fn preserve_legacy_if_needed(&mut self) -> Result<(), UpdateError> {
        let banks = self.decode_stable_banks();
        if banks.iter().any(Option::is_some) {
            return Ok(());
        }
        let Some(raw) = self.store.file(EspFile::TrialMeta) else {
            return Ok(());
        };
        let Some(meta) = Candidate::decode(raw) else {
            return Ok(());
        };
        if !meta.promoted {
            return Ok(());
        }
        let trial_bytes = self
            .store
            .file(EspFile::TrialImage)
            .ok_or(UpdateError::LegacyDigestMismatch)?;
        let (img, _) = describe_kernel_image(trial_bytes).map_err(UpdateError::KernelElf)?;
        if img != meta.image {
            return Err(UpdateError::LegacyDigestMismatch);
        }
        let record = Stable {
            generation: 1,
            image: img,
        }
        .encode();
        self.store
            .copy_file_within(EspFile::TrialImage, EspFile::Stable0Image)
            .ok_or(UpdateError::LegacyDigestMismatch)?
            .map_err(UpdateError::Store)?;
        self.store
            .write_file_copy(EspFile::Stable0Meta, &record)
            .map_err(UpdateError::Store)?;
        Ok(())
    }
}

/// Aggregate Track F Stage 5 transactional kernel update acceptance report (`#173` §8–§9).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UpdateAcceptanceReport {
    pub promotion_cycles_passed: usize,
    pub promotion_cycles_total: usize,
    pub rollback_cases_passed: usize,
    pub rollback_cases_total: usize,
    pub power_loss_cases_passed: usize,
    pub power_loss_cases_total: usize,
    pub forged_promotion_rejections_passed: usize,
    pub forged_promotion_rejections_total: usize,
    pub final_generation: u64,
    pub recovery_intact: bool,
    pub zero_last_good_losses: bool,
    pub hw_watchdog_resets_verified: u64,
    pub failure_detail: Option<String>,
}

impl UpdateAcceptanceReport {
    /// Returns `true` only when every Stage 5 threshold passes with zero Stable losses.
    pub fn all_passed(&self) -> bool {
        self.failure_detail.is_none()
            && self.promotion_cycles_passed == STAGE5_PROMOTION_CYCLES
            && self.promotion_cycles_total == STAGE5_PROMOTION_CYCLES
            && self.rollback_cases_passed == self.rollback_cases_total
            && self.rollback_cases_total >= 12
            && self.power_loss_cases_passed == self.power_loss_cases_total
            && self.power_loss_cases_total >= STAGE5_MIN_POWER_LOSS_CASES
            && self.forged_promotion_rejections_passed == self.forged_promotion_rejections_total
            && self.forged_promotion_rejections_total >= 9
            && self.final_generation == STAGE5_PROMOTION_CYCLES as u64
            && self.recovery_intact
            && self.zero_last_good_losses
            && self.hw_watchdog_resets_verified >= 1
    }

    /// Appends the Stage 5 update acceptance report as compact JSON directly into `out`,
    /// preserving any existing prefix in `out` with zero intermediate formatting allocations.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"ok\":");
        out.push_str(if self.all_passed() { "true" } else { "false" });
        out.push_str(",\"promotion_cycles\":\"");
        push_u64_dec(out, self.promotion_cycles_passed as u64);
        out.push('/');
        push_u64_dec(out, self.promotion_cycles_total as u64);
        out.push_str("\",\"rollback_cases\":\"");
        push_u64_dec(out, self.rollback_cases_passed as u64);
        out.push('/');
        push_u64_dec(out, self.rollback_cases_total as u64);
        out.push_str("\",\"power_loss_cases\":\"");
        push_u64_dec(out, self.power_loss_cases_passed as u64);
        out.push('/');
        push_u64_dec(out, self.power_loss_cases_total as u64);
        out.push_str("\",\"forged_rejections\":\"");
        push_u64_dec(out, self.forged_promotion_rejections_passed as u64);
        out.push('/');
        push_u64_dec(out, self.forged_promotion_rejections_total as u64);
        out.push_str("\",\"final_generation\":");
        push_u64_dec(out, self.final_generation);
        out.push_str(",\"recovery_intact\":");
        out.push_str(if self.recovery_intact {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"zero_last_good_losses\":");
        out.push_str(if self.zero_last_good_losses {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"hw_watchdog_resets_verified\":");
        push_u64_dec(out, self.hw_watchdog_resets_verified);
        out.push_str("}\n");
    }

    /// Writes the Stage 5 update acceptance report as compact JSON directly into `out`, clearing
    /// `out` first and reusing its buffer capacity.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }

    /// Formats the Stage 5 update acceptance report as compact JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(288);
        self.append_json_into(&mut out);
        out
    }
}

/// Runs the complete Track F Stage 5 update acceptance suite:
/// 10 consecutive promotions, full rollback matrix, 120 power-loss cases, and forged-promotion gates.
pub fn run_update_acceptance_suite() -> UpdateAcceptanceReport {
    let mut report = UpdateAcceptanceReport {
        promotion_cycles_passed: 0,
        promotion_cycles_total: STAGE5_PROMOTION_CYCLES,
        rollback_cases_passed: 0,
        rollback_cases_total: 0,
        power_loss_cases_passed: 0,
        power_loss_cases_total: 0,
        forged_promotion_rejections_passed: 0,
        forged_promotion_rejections_total: 0,
        final_generation: 0,
        recovery_intact: false,
        zero_last_good_losses: true,
        hw_watchdog_resets_verified: 0,
        failure_detail: None,
    };

    let recovery_elf = build_test_kernel_elf(b"cranos-stage5-recovery-a", MIN_IMAGE);
    let Ok(mut machine) = UpdateMachine::new(recovery_elf) else {
        report.failure_detail = Some(String::from("failed to initialize UpdateMachine"));
        return report;
    };

    // Phase 1: 10 consecutive build -> stage -> trial -> pet/health -> promote cycles (gen 1..=10).
    let mut gen_digests = Vec::with_capacity(STAGE5_PROMOTION_CYCLES + 1);
    gen_digests.push(machine.store.recovery_image().hash);

    let first_boot = machine.boot();
    if first_boot.slot != RECOVERY || first_boot.generation != 0 {
        report.failure_detail = Some(String::from("initial boot did not select Recovery A"));
        return report;
    }

    let mut gen9_elf = Vec::new();
    let mut gen10_elf = Vec::new();
    let mut elf = build_test_kernel_elf(b"cranos-stage5-gen-00", MIN_IMAGE);
    for generation in 1..=(STAGE5_PROMOTION_CYCLES as u64) {
        let len = elf.len();
        elf[len - 2] = b'0' + ((generation / 10) % 10) as u8;
        elf[len - 1] = b'0' + (generation % 10) as u8;
        if generation == 9 {
            gen9_elf = elf.clone();
        } else if generation == 10 {
            gen10_elf = elf.clone();
        }
        let Ok(staged) = machine.stage_and_arm_candidate(&elf, 2) else {
            report.failure_detail = Some(format_gen_failure(
                generation,
                "stage_and_arm_candidate failed",
            ));
            return report;
        };
        let trial_boot = machine.boot();
        if trial_boot.slot != CANDIDATE
            || !trial_boot.trial_boot
            || trial_boot.generation != generation
            || trial_boot.active_kernel_sha256 != staged.hash
            || !trial_boot.hw_watchdog_armed
            || trial_boot.hw_watchdog_timeout_secs != DEFAULT_TRIAL_WATCHDOG_SECS
        {
            report.failure_detail = Some(format_gen_failure(
                generation,
                "trial boot invariant mismatch",
            ));
            return report;
        }
        // Promote before health must fail closed.
        if machine.promote_trial() != Err(UpdateError::NoHealthyTrial) {
            report.failure_detail = Some(format_gen_failure(
                generation,
                "pre-health promote not rejected",
            ));
            return report;
        }
        if !machine.record_health(true) || machine.watchdog.pets() == 0 {
            report.failure_detail = Some(format_gen_failure(generation, "health/pet check failed"));
            return report;
        }
        let Ok(promoted) = machine.promote_trial() else {
            report.failure_detail = Some(format_gen_failure(generation, "promote_trial failed"));
            return report;
        };
        if promoted.generation != generation
            || promoted.image != staged
            || machine.watchdog.is_armed()
            || machine.promote_trial() != Err(UpdateError::TrialInvalidated)
        {
            report.failure_detail = Some(format_gen_failure(
                generation,
                "post-promotion invariant mismatch",
            ));
            return report;
        }
        // Reboot after promotion: residual 2nd try must be superseded by committed Stable bank.
        let stable_boot = machine.boot();
        if stable_boot.slot != STABLE
            || stable_boot.trial_boot
            || stable_boot.generation != generation
            || stable_boot.active_kernel_sha256 != staged.hash
            || stable_boot.hw_watchdog_armed
        {
            report.failure_detail = Some(format_gen_failure(
                generation,
                "post-promote Stable boot mismatch",
            ));
            return report;
        }
        gen_digests.push(staged.hash);
        report.promotion_cycles_passed += 1;
        report.final_generation = generation;
    }

    let gen10_hash = gen_digests[STAGE5_PROMOTION_CYCLES];
    let gen9_hash = gen_digests[STAGE5_PROMOTION_CYCLES - 1];
    let base_gen10_disk = machine.store.snapshot_disk();

    // Phase 2: Rollback recovery matrix (all failure classes must land on exact last-good Stable).
    run_rollback_matrix(
        &base_gen10_disk,
        gen9_hash,
        gen10_hash,
        &gen9_elf,
        &gen10_elf,
        &mut report,
    );

    // Phase 3: 120 simulated interrupted power-loss writes across candidate and Stable banks.
    run_power_loss_matrix(&base_gen10_disk, gen10_hash, &mut report);

    // Phase 4: Forged / stale / mutated promotion rejection matrix.
    run_forged_promotion_matrix(&base_gen10_disk, &mut report);

    report.recovery_intact = machine.recovery_intact();
    report
}

fn format_gen_failure(generation: u64, msg: &str) -> String {
    let mut out = String::with_capacity(28 + msg.len());
    out.push_str("gen ");
    push_u64_dec(&mut out, generation);
    out.push_str(": ");
    out.push_str(msg);
    out
}

fn format_case_failed(label: &str) -> String {
    let mut out = String::with_capacity(13 + label.len());
    out.push_str("case failed: ");
    out.push_str(label);
    out
}

fn format_case_failed_idx(prefix: &str, idx: usize) -> String {
    let mut out = String::with_capacity(36 + prefix.len());
    out.push_str("case failed: ");
    out.push_str(prefix);
    out.push('_');
    push_u64_dec(&mut out, idx as u64);
    out
}

fn format_case_failed_bank_idx(prefix: &str, base_label: &str, idx: usize) -> String {
    let mut out = String::with_capacity(38 + prefix.len() + base_label.len());
    out.push_str("case failed: ");
    out.push_str(prefix);
    out.push('_');
    out.push_str(base_label);
    out.push('_');
    push_u64_dec(&mut out, idx as u64);
    out
}

fn record_case(
    passed: &mut usize,
    total: &mut usize,
    ok: bool,
    label: &str,
    detail: &mut Option<String>,
) {
    *total += 1;
    if ok {
        *passed += 1;
    } else if detail.is_none() {
        *detail = Some(format_case_failed(label));
    }
}

fn record_case_idx(
    passed: &mut usize,
    total: &mut usize,
    ok: bool,
    prefix: &str,
    idx: usize,
    detail: &mut Option<String>,
) {
    *total += 1;
    if ok {
        *passed += 1;
    } else if detail.is_none() {
        *detail = Some(format_case_failed_idx(prefix, idx));
    }
}

fn clone_machine(disk: &FaultInjectingBootStore) -> UpdateMachine {
    UpdateMachine::from_store(disk.snapshot_disk())
}

fn run_rollback_matrix(
    base_disk: &FaultInjectingBootStore,
    gen9_hash: [u8; 32],
    gen10_hash: [u8; 32],
    _gen9_elf: &[u8],
    gen10_elf: &[u8],
    report: &mut UpdateAcceptanceReport,
) {
    // 1. Corrupt candidate ELF (e_phnum = 0, valid size/magic/SHA-256) -> rollback to Stable gen 10.
    {
        let mut m = clone_machine(base_disk);
        let mut bad_elf = build_test_kernel_elf(b"bad-phnum", MIN_IMAGE);
        bad_elf[56] = 0;
        bad_elf[57] = 0;
        let bad_img = Image {
            size: bad_elf.len(),
            hash: sha256_bytes(&bad_elf),
        };
        m.store.set_raw_file(EspFile::TrialImage, bad_elf);
        m.store.set_raw_file(
            EspFile::TrialMeta,
            format_candidate_manifest(bad_img, 1, true).into_bytes(),
        );
        let out = m.boot();
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            out.slot == STABLE
                && out.generation == 10
                && out.active_kernel_sha256 == gen10_hash
                && out.trial_elf_failed,
            "corrupt_candidate_elf_rollback",
            &mut report.failure_detail,
        );
    }

    // 2. Candidate SHA-256 mismatch on disk -> rollback to Stable gen 10.
    {
        let mut m = clone_machine(base_disk);
        let cand = build_test_kernel_elf(b"sha-mismatch-gen11", MIN_IMAGE);
        let _ = m.stage_and_arm_candidate(&cand, 1);
        let _ = m.store.corrupt_byte(EspFile::TrialImage, 0x2000, 0x01);
        let out = m.boot();
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            out.slot == STABLE && out.generation == 10 && out.active_kernel_sha256 == gen10_hash,
            "candidate_sha256_mismatch_rollback",
            &mut report.failure_detail,
        );
    }

    // 3. Multi-try exhaustion (tries=3/3 failing 3 boots without promotion -> 4th boot = Stable gen 10).
    {
        let mut m = clone_machine(base_disk);
        let cand = build_test_kernel_elf(b"multi-try-exhaustion", MIN_IMAGE);
        let staged = m.stage_and_arm_candidate(&cand, 3).expect("stage");
        let b1 = m.boot();
        let b2 = m.boot();
        let b3 = m.boot();
        let b4 = m.boot();
        let ok = b1.slot == CANDIDATE
            && b2.slot == CANDIDATE
            && b3.slot == CANDIDATE
            && b1.active_kernel_sha256 == staged.hash
            && b4.slot == STABLE
            && b4.generation == 10
            && b4.active_kernel_sha256 == gen10_hash;
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            ok,
            "multi_try_exhaustion_rollback",
            &mut report.failure_detail,
        );
    }

    // 4. Real Intel 6300ESB hardware watchdog expiry on hung Ring-0 candidate -> reset -> Stable gen 10 + latch clear.
    {
        let mut m = clone_machine(base_disk);
        m.set_trial_watchdog_secs(5);
        let hung = build_hung_kernel_elf(MIN_IMAGE);
        let _ = m.stage_and_arm_candidate(&hung, 1).expect("stage hung");
        let trial = m.boot();
        let reset = m.simulate_trial_hang_and_reset(5);
        let after = m.boot();
        let _ = m.record_health(true);
        let clean = m.boot();
        let ok = trial.slot == CANDIDATE
            && trial.hw_watchdog_armed
            && trial.hw_watchdog_timeout_secs == 5
            && reset
            && after.slot == STABLE
            && after.generation == 10
            && after.active_kernel_sha256 == gen10_hash
            && after.hw_watchdog_fired_prev
            && !after.hw_watchdog_armed
            && !clean.hw_watchdog_fired_prev;
        if ok {
            report.hw_watchdog_resets_verified += m.watchdog.resets_triggered();
        }
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            ok,
            "hw_watchdog_reset_rollback_and_latch_clear",
            &mut report.failure_detail,
        );
    }

    // 5. Explicit ESP watchdog (clamped 5->20s) survives trial (8s) promotion via RearmExplicit(20s).
    {
        let mut m = clone_machine(base_disk);
        m.set_explicit_watchdog_secs(5); // clamps to 20s
        m.set_trial_watchdog_secs(8);
        let cand = build_test_kernel_elf(b"explicit-wdt-survives", MIN_IMAGE);
        let _ = m.stage_and_arm_candidate(&cand, 1).expect("stage");
        let trial = m.boot();
        let _ = m.record_health(true);
        let promoted = m.promote_trial().is_ok();
        let post_armed = m.watchdog.is_armed();
        let next = m.boot();
        let ok = trial.hw_watchdog_timeout_secs == 8
            && promoted
            && post_armed
            && next.slot == STABLE
            && next.generation == 11
            && next.hw_watchdog_armed
            && next.hw_watchdog_timeout_secs == 20;
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            ok,
            "explicit_watchdog_preserved_across_promotion",
            &mut report.failure_detail,
        );
    }

    // 6. Unhealthy trial boot withholds promotion and rolls back to Stable gen 10 on reboot.
    {
        let mut m = clone_machine(base_disk);
        let cand = build_test_kernel_elf(b"unhealthy-gen11", MIN_IMAGE);
        let _ = m.stage_and_arm_candidate(&cand, 1).expect("stage");
        let trial = m.boot();
        let health_recorded = m.record_health(false);
        let promote_err = m.promote_trial();
        let reboot = m.boot();
        let ok = trial.slot == CANDIDATE
            && !health_recorded
            && promote_err == Err(UpdateError::NoHealthyTrial)
            && reboot.slot == STABLE
            && reboot.generation == 10
            && reboot.active_kernel_sha256 == gen10_hash;
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            ok,
            "unhealthy_trial_withholds_promotion_and_rolls_back",
            &mut report.failure_detail,
        );
    }

    // 7. All 8 TrialFile debit failure modes refuse trial launch and boot preloaded Stable gen 10.
    let debit_faults = [
        TrialDebitFault::SeekFail,
        TrialDebitFault::WriteFail,
        TrialDebitFault::ShortWrite,
        TrialDebitFault::FlushFail,
        TrialDebitFault::CloseFail,
        TrialDebitFault::StaleReadback,
        TrialDebitFault::TruncatedReadback,
        TrialDebitFault::FirmwareReadsDeadAfterFlushFail,
    ];
    let mut all_debit_ok = true;
    for fault in debit_faults {
        let mut m = clone_machine(base_disk);
        let cand = build_test_kernel_elf(b"debit-fault-gen11", MIN_IMAGE);
        let _ = m.stage_and_arm_candidate(&cand, 2).expect("stage");
        m.store.arm_debit_fault(fault);
        let out = m.boot();
        if !(out.slot == STABLE
            && out.generation == 10
            && out.active_kernel_sha256 == gen10_hash
            && out.debit_unconfirmed)
        {
            all_debit_ok = false;
            break;
        }
    }
    record_case(
        &mut report.rollback_cases_passed,
        &mut report.rollback_cases_total,
        all_debit_ok,
        "all_trial_debit_faults_boot_preloaded_stable",
        &mut report.failure_detail,
    );

    // 8. Torn newest Stable gen 10 metadata -> automatic fallback to intact Stable gen 9.
    {
        let mut m = clone_machine(base_disk);
        let (bank10, _) = m.newest_valid_stable().expect("gen 10");
        let _ = m.store.corrupt_byte(EspFile::stable_meta(bank10), 8, 0x01);
        let out = m.boot();
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            out.slot == STABLE && out.generation == 9 && out.active_kernel_sha256 == gen9_hash,
            "torn_newest_stable_meta_falls_back_to_prev_gen",
            &mut report.failure_detail,
        );
    }

    // 9. Corrupt newest Stable gen 10 payload -> fallback to Stable gen 9 AND repair via re-staging gen 10 ELF!
    {
        let mut m = clone_machine(base_disk);
        let (bank10, _) = m.newest_valid_stable().expect("gen 10");
        let _ = m
            .store
            .corrupt_byte(EspFile::stable_image(bank10), 0x1500, 0xFF);
        let fallback = m.boot();
        let staged_ok = m.stage_and_arm_candidate(gen10_elf, 1).is_ok();
        let repair_trial = m.boot();
        let _ = m.record_health(true);
        let repaired = m.promote_trial();
        let after = m.boot();
        let ok = fallback.slot == STABLE
            && fallback.generation == 9
            && fallback.active_kernel_sha256 == gen9_hash
            && staged_ok
            && repair_trial.slot == CANDIDATE
            && repair_trial.generation == 11
            && repaired.is_ok()
            && after.slot == STABLE
            && after.generation == 11
            && after.active_kernel_sha256 == gen10_hash;
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            ok,
            "corrupt_newest_stable_payload_fallback_and_same_image_repair",
            &mut report.failure_detail,
        );
    }

    // 10. Dual Stable bank destruction -> automatic fallback to immutable Recovery A.
    {
        let mut m = clone_machine(base_disk);
        m.store.delete_file(EspFile::Stable0Image);
        m.store.delete_file(EspFile::Stable1Image);
        let out = m.boot();
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            out.slot == RECOVERY
                && out.generation == 0
                && out.active_kernel_sha256 == m.store.recovery_image().hash,
            "dual_bank_destruction_falls_back_to_recovery",
            &mut report.failure_detail,
        );
    }

    // 11. Explicit clear_b boots Recovery A while keeping Stable banks intact on disk.
    {
        let mut m = clone_machine(base_disk);
        m.clear_candidate().expect("clear_b");
        let rec = m.boot();
        let stable_still_present = m
            .newest_valid_stable()
            .is_some_and(|(_, s)| s.generation == 10 && s.image.hash == gen10_hash);
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            rec.slot == RECOVERY && stable_still_present,
            "clear_b_requests_recovery_without_destroying_stable",
            &mut report.failure_detail,
        );
    }

    // 12. Legacy promoted B migrates into Stable gen 1 on first managed update.
    {
        let recovery = build_test_kernel_elf(b"legacy-rec", MIN_IMAGE);
        let legacy_b = build_test_kernel_elf(b"legacy-promoted-b", MIN_IMAGE);
        let next_c = build_test_kernel_elf(b"managed-next-c", MIN_IMAGE);
        let (legacy_img, _) = describe_kernel_image(&legacy_b).expect("legacy");
        let mut m = UpdateMachine::new(recovery).expect("init");
        m.store.set_raw_file(EspFile::TrialImage, legacy_b);
        m.store.set_raw_file(
            EspFile::TrialMeta,
            format_legacy_promoted_manifest(legacy_img).into_bytes(),
        );
        let legacy_boot = m.boot();
        let staged = m.stage_and_arm_candidate(&next_c, 1).is_ok();
        // Corrupt the new trial so boot falls back to preserved Stable gen 1 (= legacy_b)!
        let _ = m.store.corrupt_byte(EspFile::TrialImage, 0x2000, 0x80);
        let after = m.boot();
        let ok = legacy_boot.slot == CANDIDATE
            && legacy_boot.generation == 0
            && !legacy_boot.trial_boot
            && staged
            && after.slot == STABLE
            && after.generation == 1
            && after.active_kernel_sha256 == legacy_img.hash;
        record_case(
            &mut report.rollback_cases_passed,
            &mut report.rollback_cases_total,
            ok,
            "legacy_promoted_b_migrated_before_replacement",
            &mut report.failure_detail,
        );
    }
}

fn run_power_loss_matrix(
    base_gen10_disk: &FaultInjectingBootStore,
    gen10_hash: [u8; 32],
    report: &mut UpdateAcceptanceReport,
) {
    let cand11_elf = build_test_kernel_elf(b"power-loss-cand-11", MIN_IMAGE);
    let (cand11_img, _) = describe_kernel_image(&cand11_elf).expect("cand11");
    let cand12_elf = build_test_kernel_elf(b"power-loss-cand-12", MIN_IMAGE);
    let (cand12_img, _) = describe_kernel_image(&cand12_elf).expect("cand12");

    // Prepare a second base snapshot at Gen 11 so BOTH Stable Bank 0 and Stable Bank 1 targets
    // are tested under mid-write power cuts!
    let (gen11_disk, gen11_hash) = {
        let mut m = clone_machine(base_gen10_disk);
        let _ = m.stage_and_arm_candidate(&cand11_elf, 1).expect("stage 11");
        let _ = m.boot();
        let _ = m.record_health(true);
        let s = m.promote_trial().expect("promote 11");
        assert_eq!(s.generation, 11);
        (m.store.snapshot_disk(), cand11_img.hash)
    };

    // Group A (20 cases): Power cuts mid-write on CRANOS_B.ELF during stage_and_arm_candidate.
    let elf_cuts = [
        WriteFaultKind::PowerCutUncommitted,
        WriteFaultKind::PowerCutTruncate { keep_bytes: 0 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 1 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 32 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 64 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 120 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 4096 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 16_384 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 65_536 },
        WriteFaultKind::PowerCutTruncate {
            keep_bytes: 131_072,
        },
        WriteFaultKind::PowerCutTruncate {
            keep_bytes: MIN_IMAGE - 4096,
        },
        WriteFaultKind::PowerCutTruncate {
            keep_bytes: MIN_IMAGE - 1,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 16,
            xor_mask: 0xFF,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 64,
            xor_mask: 0x55,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 512,
            xor_mask: 0xAA,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 4096,
            xor_mask: 0x3C,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 32_768,
            xor_mask: 0x0F,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: MIN_IMAGE,
            xor_mask: 0x01,
        },
        WriteFaultKind::ReadOnlyMedia,
        WriteFaultKind::OutOfSpace {
            free_bytes: MIN_IMAGE - 512,
        },
    ];
    let mut m = clone_machine(base_gen10_disk);
    for (idx, kind) in elf_cuts.into_iter().enumerate() {
        m.reset_from_store(base_gen10_disk);
        m.store.arm_write_fault(WriteFaultRule {
            target: Some(EspFile::TrialImage),
            on_write_index: None,
            kind,
        });
        let res = m.stage_and_arm_candidate(&cand11_elf, 1);
        let out = m.boot();
        let ok = res.is_err()
            && out.slot == STABLE
            && out.generation == 10
            && out.active_kernel_sha256 == gen10_hash;
        if !ok {
            report.zero_last_good_losses = false;
        }
        record_case_idx(
            &mut report.power_loss_cases_passed,
            &mut report.power_loss_cases_total,
            ok,
            "power_loss_trial_image",
            idx,
            &mut report.failure_detail,
        );
    }

    // Group B (20 cases): Power cuts mid-write on SLOTB.MET during arming + torn mirror debit.
    let meta_keep_offsets = [
        0usize, 1, 5, 6, 7, 8, 9, 10, 15, 22, 30, 45, 60, 80, 95, 101,
    ];
    for (idx, keep_bytes) in meta_keep_offsets.into_iter().enumerate() {
        m.reset_from_store(base_gen10_disk);
        m.store.arm_write_fault(WriteFaultRule {
            target: Some(EspFile::TrialMeta),
            on_write_index: None,
            kind: WriteFaultKind::PowerCutTruncate { keep_bytes },
        });
        let res = m.stage_and_arm_candidate(&cand11_elf, 2);
        let out = m.boot();
        let ok = res.is_err()
            && out.slot == STABLE
            && out.generation == 10
            && out.active_kernel_sha256 == gen10_hash;
        if !ok {
            report.zero_last_good_losses = false;
        }
        record_case_idx(
            &mut report.power_loss_cases_passed,
            &mut report.power_loss_cases_total,
            ok,
            "power_loss_trial_meta_trunc",
            idx,
            &mut report.failure_detail,
        );
    }
    for (idx, kind) in [
        WriteFaultKind::PowerCutUncommitted,
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 12,
            xor_mask: 0x33,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 64,
            xor_mask: 0x77,
        },
    ]
    .into_iter()
    .enumerate()
    {
        m.reset_from_store(base_gen10_disk);
        m.store.arm_write_fault(WriteFaultRule {
            target: Some(EspFile::TrialMeta),
            on_write_index: None,
            kind,
        });
        let res = m.stage_and_arm_candidate(&cand11_elf, 2);
        let out = m.boot();
        let ok = res.is_err()
            && out.slot == STABLE
            && out.generation == 10
            && out.active_kernel_sha256 == gen10_hash;
        if !ok {
            report.zero_last_good_losses = false;
        }
        record_case_idx(
            &mut report.power_loss_cases_passed,
            &mut report.power_loss_cases_total,
            ok,
            "power_loss_trial_meta_misc",
            idx,
            &mut report.failure_detail,
        );
    }
    // 20th case in Group B: power cut tearing mirrored tries (`1/2`) mid-debit on disk!
    {
        m.reset_from_store(base_gen10_disk);
        let _ = m.stage_and_arm_candidate(&cand11_elf, 2).expect("stage");
        m.store.arm_debit_fault(TrialDebitFault::PowerCutTornMirror);
        let out1 = m.boot();
        let out2 = m.boot();
        let ok = out1.slot == STABLE
            && out1.generation == 10
            && out1.active_kernel_sha256 == gen10_hash
            && out2.slot == STABLE
            && out2.generation == 10
            && out2.active_kernel_sha256 == gen10_hash;
        if !ok {
            report.zero_last_good_losses = false;
        }
        record_case(
            &mut report.power_loss_cases_passed,
            &mut report.power_loss_cases_total,
            ok,
            "power_loss_torn_mirror_debit",
            &mut report.failure_detail,
        );
    }

    // Group C (40 cases = 20 on Gen 10->11 inactive bank + 20 on Gen 11->12 opposite bank):
    // Power cuts mid-write on STABLE{target}.ELF during promote_trial!
    let stable_payload_cuts = [
        WriteFaultKind::PowerCutUncommitted,
        WriteFaultKind::PowerCutTruncate { keep_bytes: 0 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 1 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 63 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 64 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 512 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 4096 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 16_384 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 65_536 },
        WriteFaultKind::PowerCutTruncate {
            keep_bytes: 131_072,
        },
        WriteFaultKind::PowerCutTruncate {
            keep_bytes: 200_000,
        },
        WriteFaultKind::PowerCutTruncate {
            keep_bytes: MIN_IMAGE - 512,
        },
        WriteFaultKind::PowerCutTruncate {
            keep_bytes: MIN_IMAGE - 1,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 8,
            xor_mask: 0xFF,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 64,
            xor_mask: 0xA5,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 4096,
            xor_mask: 0x5A,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 65_536,
            xor_mask: 0xC3,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: MIN_IMAGE,
            xor_mask: 0x01,
        },
        WriteFaultKind::ReadOnlyMedia,
        WriteFaultKind::OutOfSpace {
            free_bytes: MIN_IMAGE - 4096,
        },
    ];
    for (base_label, disk, expected_gen, expected_hash, next_elf) in [
        (
            "bank_gen10_to_11",
            base_gen10_disk,
            10u64,
            gen10_hash,
            &cand11_elf,
        ),
        (
            "bank_gen11_to_12",
            &gen11_disk,
            11u64,
            gen11_hash,
            &cand12_elf,
        ),
    ] {
        for (idx, kind) in stable_payload_cuts.into_iter().enumerate() {
            m.reset_from_store(disk);
            let (active_bank, _) = m.newest_valid_stable().expect("active stable");
            let target_bank = 1 - active_bank;
            let _ = m.stage_and_arm_candidate(next_elf, 1).expect("stage");
            let _ = m.boot();
            let _ = m.record_health(true);
            m.store.arm_write_fault(WriteFaultRule {
                target: Some(EspFile::stable_image(target_bank)),
                on_write_index: None,
                kind,
            });
            let res = m.promote_trial();
            let out = m.boot();
            let ok = res.is_err()
                && out.slot == STABLE
                && out.generation == expected_gen
                && out.active_kernel_sha256 == expected_hash;
            if !ok {
                report.zero_last_good_losses = false;
            }
            if !ok && report.failure_detail.is_none() {
                report.failure_detail = Some(format_case_failed_bank_idx(
                    "power_loss_stable_elf",
                    base_label,
                    idx,
                ));
            }
            record_case(
                &mut report.power_loss_cases_passed,
                &mut report.power_loss_cases_total,
                ok,
                "power_loss_stable_elf",
                &mut report.failure_detail,
            );
        }
    }

    // Group D (40 cases = 20 on Gen 10->11 inactive bank + 20 on Gen 11->12 opposite bank):
    // Power cuts mid-write on the 88-byte STABLE{target}.MET commit record during promote_trial!
    let stable_meta_cuts = [
        WriteFaultKind::PowerCutUncommitted,
        WriteFaultKind::PowerCutTruncate { keep_bytes: 0 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 1 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 4 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 8 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 15 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 16 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 24 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 32 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 55 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 56 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 72 },
        WriteFaultKind::PowerCutTruncate { keep_bytes: 87 },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 4,
            xor_mask: 0x01,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 16,
            xor_mask: 0x80,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 56,
            xor_mask: 0x55,
        },
        WriteFaultKind::PowerCutCorruptPrefix {
            corrupt_bytes: 88,
            xor_mask: 0x01,
        },
        WriteFaultKind::PostWriteBitflip {
            byte_offset: 8,
            bit_mask: 0x01,
        },
        WriteFaultKind::PostWriteBitflip {
            byte_offset: 60,
            bit_mask: 0x80,
        },
        WriteFaultKind::OutOfSpace { free_bytes: 40 },
    ];
    for (base_label, disk, expected_gen, expected_hash, next_elf, next_hash) in [
        (
            "bank_gen10_to_11",
            base_gen10_disk,
            10u64,
            gen10_hash,
            &cand11_elf,
            cand11_img.hash,
        ),
        (
            "bank_gen11_to_12",
            &gen11_disk,
            11u64,
            gen11_hash,
            &cand12_elf,
            cand12_img.hash,
        ),
    ] {
        for (idx, kind) in stable_meta_cuts.into_iter().enumerate() {
            m.reset_from_store(disk);
            let (active_bank, _) = m.newest_valid_stable().expect("active stable");
            let target_bank = 1 - active_bank;
            let _ = m.stage_and_arm_candidate(next_elf, 1).expect("stage");
            let _ = m.boot();
            let _ = m.record_health(true);
            m.store.arm_write_fault(WriteFaultRule {
                target: Some(EspFile::stable_meta(target_bank)),
                on_write_index: None,
                kind,
            });
            let _ = m.promote_trial();
            let out = m.boot();
            // After a torn/corrupted commit record, the bootloader MUST boot the untouched
            // previous Stable generation (never the corrupt record and never Recovery!).
            let ok = out.slot == STABLE
                && out.generation == expected_gen
                && out.active_kernel_sha256 == expected_hash
                && out.active_kernel_sha256 != next_hash;
            if !ok {
                report.zero_last_good_losses = false;
            }
            if !ok && report.failure_detail.is_none() {
                report.failure_detail = Some(format_case_failed_bank_idx(
                    "power_loss_stable_meta",
                    base_label,
                    idx,
                ));
            }
            record_case(
                &mut report.power_loss_cases_passed,
                &mut report.power_loss_cases_total,
                ok,
                "power_loss_stable_meta",
                &mut report.failure_detail,
            );
        }
    }
}

fn run_forged_promotion_matrix(
    base_disk: &FaultInjectingBootStore,
    report: &mut UpdateAcceptanceReport,
) {
    let cand_elf = build_test_kernel_elf(b"forged-gate-cand", MIN_IMAGE);
    let (cand_img, _) = describe_kernel_image(&cand_elf).expect("cand");

    // 1. Non-trial Stable boot cannot promote.
    {
        let mut m = clone_machine(base_disk);
        let _ = m.boot();
        let _ = m.record_health(true);
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            m.promote_trial() == Err(UpdateError::NoHealthyTrial),
            "forged_non_trial_stable_promote",
            &mut report.failure_detail,
        );
    }

    // 2. Zero-generation forged BootUpdate::trial(0, ...) fails can_promote & plan_promotion_commit.
    {
        let raw = format_candidate_manifest(cand_img, 0, true);
        let zero_gen = BootUpdate::trial(0, cand_img.hash, raw.as_bytes());
        let rejected = !zero_gen.can_promote(Some(&zero_gen), raw.as_bytes(), cand_img)
            && plan_promotion_commit(&PromotionPlanInput {
                boot_update: zero_gen,
                health: Some(zero_gen),
                invalidated: false,
                trial_meta_raw: raw.as_bytes(),
                candidate_image: cand_img,
                stable0_meta: None,
                stable1_meta: None,
                bank0_intact: false,
                bank1_intact: false,
            }) == Err(UpdateError::CandidateChangedSinceBoot);
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            rejected,
            "forged_zero_generation_boot_update",
            &mut report.failure_detail,
        );
    }

    // 3. Stale health receipt from a different generation fails closed.
    {
        let raw = format_candidate_manifest(cand_img, 0, true);
        let current_u = BootUpdate::trial(11, cand_img.hash, raw.as_bytes());
        let stale_health = BootUpdate::trial(10, cand_img.hash, raw.as_bytes());
        let rejected = plan_promotion_commit(&PromotionPlanInput {
            boot_update: current_u,
            health: Some(stale_health),
            invalidated: false,
            trial_meta_raw: raw.as_bytes(),
            candidate_image: cand_img,
            stable0_meta: base_disk.file(EspFile::Stable0Meta),
            stable1_meta: base_disk.file(EspFile::Stable1Meta),
            bank0_intact: true,
            bank1_intact: true,
        }) == Err(UpdateError::CandidateChangedSinceBoot);
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            rejected,
            "forged_stale_health_receipt",
            &mut report.failure_detail,
        );
    }

    // 4. Candidate ELF swapped after trial boot (different bytes, still valid ELF) -> rejected.
    {
        let mut m = clone_machine(base_disk);
        let _ = m.stage_and_arm_candidate(&cand_elf, 1).expect("stage");
        let _ = m.boot();
        let _ = m.record_health(true);
        let swapped = build_test_kernel_elf(b"swapped-after-boot", MIN_IMAGE);
        m.store.set_raw_file(EspFile::TrialImage, swapped);
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            m.promote_trial() == Err(UpdateError::CandidateChangedSinceBoot),
            "forged_swapped_candidate_elf_after_boot",
            &mut report.failure_detail,
        );
    }

    // 5. SLOTB.MET modified after trial boot (re-added tries) -> rejected.
    {
        let mut m = clone_machine(base_disk);
        let _ = m.stage_and_arm_candidate(&cand_elf, 1).expect("stage");
        let _ = m.boot();
        let _ = m.record_health(true);
        m.store.set_raw_file(
            EspFile::TrialMeta,
            format_candidate_manifest(cand_img, 1, true).into_bytes(),
        );
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            m.promote_trial() == Err(UpdateError::CandidateChangedSinceBoot),
            "forged_modified_trial_meta_after_boot",
            &mut report.failure_detail,
        );
    }

    // 6. SLOTB.MET deleted after trial boot -> rejected.
    {
        let mut m = clone_machine(base_disk);
        let _ = m.stage_and_arm_candidate(&cand_elf, 1).expect("stage");
        let _ = m.boot();
        let _ = m.record_health(true);
        m.store.delete_file(EspFile::TrialMeta);
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            m.promote_trial() == Err(UpdateError::MissingTrialMetadata),
            "forged_deleted_trial_meta_after_boot",
            &mut report.failure_detail,
        );
    }

    // 7. Trial invalidated by re-arming during active trial -> rejected.
    {
        let mut m = clone_machine(base_disk);
        let _ = m.stage_and_arm_candidate(&cand_elf, 1).expect("stage");
        let _ = m.boot();
        let _ = m.record_health(true);
        let _ = m.arm_existing_candidate(2).expect("rearm");
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            m.promote_trial() == Err(UpdateError::TrialInvalidated),
            "forged_promote_after_rearm_invalidation",
            &mut report.failure_detail,
        );
    }

    // 8. External generation drift on ESP between boot and promote -> rejected.
    {
        let mut m = clone_machine(base_disk);
        let _ = m.stage_and_arm_candidate(&cand_elf, 1).expect("stage");
        let _ = m.boot();
        let _ = m.record_health(true);
        let (active_bank, cur) = m.newest_valid_stable().expect("active");
        let bumped = Stable {
            generation: cur.generation + 1,
            image: cur.image,
        };
        m.store
            .set_raw_file(EspFile::stable_meta(active_bank), bumped.encode().to_vec());
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            m.promote_trial() == Err(UpdateError::GenerationDrifted),
            "forged_generation_drift_rejected",
            &mut report.failure_detail,
        );
    }

    // 9. Unmounted / ambiguous ESP refuses health recording and promotion.
    {
        let mut m = clone_machine(base_disk);
        let _ = m.stage_and_arm_candidate(&cand_elf, 1).expect("stage");
        let _ = m.boot();
        m.store.set_esp_mounted(false);
        let health_ok = m.record_health(true);
        let promote_res = m.promote_trial();
        record_case(
            &mut report.forged_promotion_rejections_passed,
            &mut report.forged_promotion_rejections_total,
            !health_ok && promote_res == Err(UpdateError::EspUnavailable),
            "forged_unmounted_esp_refuses_health_and_promote",
            &mut report.failure_detail,
        );
    }
}

fn write_minimal_elf64_headers(img: &mut [u8], entry: u64) {
    img[0..4].copy_from_slice(&ELF_MAGIC);
    img[4] = ELF_CLASS64;
    img[5] = ELF_DATA_LSB;
    img[6] = 1; // EV_CURRENT
    img[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
    img[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    img[20..24].copy_from_slice(&1u32.to_le_bytes());
    img[24..32].copy_from_slice(&entry.to_le_bytes());
    img[32..40].copy_from_slice(&(ELF64_HDR_LEN as u64).to_le_bytes()); // e_phoff = 64
    img[52..54].copy_from_slice(&(ELF64_HDR_LEN as u16).to_le_bytes());
    img[54..56].copy_from_slice(&(ELF64_PHDR_LEN as u16).to_le_bytes());
    img[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum = 1

    let ph = &mut img[ELF64_HDR_LEN..ELF64_HDR_LEN + ELF64_PHDR_LEN];
    ph[0..4].copy_from_slice(&PT_LOAD.to_le_bytes());
    ph[4..8].copy_from_slice(&PF_R_X.to_le_bytes());
    ph[8..16].copy_from_slice(&0x1000u64.to_le_bytes()); // p_offset
    ph[16..24].copy_from_slice(&entry.to_le_bytes()); // p_vaddr
    ph[24..32].copy_from_slice(&entry.to_le_bytes()); // p_paddr
    ph[32..40].copy_from_slice(&0x1000u64.to_le_bytes()); // p_filesz
    ph[40..48].copy_from_slice(&0x1000u64.to_le_bytes()); // p_memsz
    ph[48..56].copy_from_slice(&0x1000u64.to_le_bytes()); // p_align
}

fn read_array_4(bytes: &[u8], offset: usize) -> [u8; 4] {
    [
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]
}

fn read_array_8(bytes: &[u8], offset: usize) -> [u8; 8] {
    [
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ]
}

fn write_candidate_manifest_stack(
    image: Image,
    tries: u8,
    mirrored: bool,
    out: &mut [u8; MAX_META],
) -> usize {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut pos = 0usize;
    let push_slice = |buf: &mut [u8; MAX_META], p: &mut usize, s: &[u8]| {
        let take = s.len().min(MAX_META.saturating_sub(*p));
        buf[*p..*p + take].copy_from_slice(&s[..take]);
        *p += take;
    };
    let push_dec = |buf: &mut [u8; MAX_META], p: &mut usize, mut n: u64| {
        let mut tmp = [0u8; 20];
        let mut idx = tmp.len();
        loop {
            idx -= 1;
            tmp[idx] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let s = &tmp[idx..];
        let take = s.len().min(MAX_META.saturating_sub(*p));
        buf[*p..*p + take].copy_from_slice(&s[..take]);
        *p += take;
    };
    push_slice(out, &mut pos, b"tries=");
    push_dec(out, &mut pos, tries as u64);
    if mirrored {
        push_slice(out, &mut pos, b"/");
        push_dec(out, &mut pos, tries as u64);
    }
    push_slice(out, &mut pos, b"\npromoted=0\nsize=");
    push_dec(out, &mut pos, image.size as u64);
    push_slice(out, &mut pos, b"\nsha256=");
    for &b in &image.hash {
        if pos + 2 > MAX_META {
            break;
        }
        out[pos] = HEX[(b >> 4) as usize];
        out[pos + 1] = HEX[(b & 0x0F) as usize];
        pos += 2;
    }
    push_slice(out, &mut pos, b"\n");
    pos
}

fn push_u64_dec(out: &mut String, mut n: u64) {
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

fn push_hex_32(out: &mut String, hash: &[u8; 32]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    for (i, &b) in hash.iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}
