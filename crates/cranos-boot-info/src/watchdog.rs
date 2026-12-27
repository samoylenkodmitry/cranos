//! Hardware-backed watchdog register protocol shared by `cranos-boot` and `cranos-kernel`.
//!
//! Currently supports the Intel 6300ESB PCI Watchdog Timer (`8086:25ab`, ICH datasheet §16 /
//! QEMU `-device i6300esb`). Both the bootloader (before jumping to a trial kernel) and the
//! kernel (keepalive petting and post-promotion disarm) use these exact register sequences so
//! a hung or panicked candidate kernel cannot suppress its own hardware reset.

/// PCI vendor ID for the Intel 6300ESB Watchdog Timer.
pub const I6300ESB_VENDOR_ID: u16 = 0x8086;
/// PCI device ID for the Intel 6300ESB Watchdog Timer.
pub const I6300ESB_DEVICE_ID: u16 = 0x25AB;

/// Minimum allowed `\EFI\cranos\watchdog` explicit unattended timeout in seconds.
pub const MIN_ESP_WATCHDOG_SECS: u32 = 20;
/// Minimum allowed `\EFI\cranos\trial_watchdog` Slot B trial timeout in seconds.
pub const MIN_TRIAL_WATCHDOG_SECS: u32 = 4;
/// Maximum allowed ESP watchdog timeout in seconds (both explicit and trial).
pub const MAX_ESP_WATCHDOG_SECS: u32 = 600;
/// Default safety watchdog timeout (seconds) armed automatically on Slot B trial boots.
pub const DEFAULT_TRIAL_WATCHDOG_SECS: u32 = 120;

/// High 16-bit tag identifying a valid trial watchdog handoff in `BootInfo.trial_watchdog_tagged`.
pub const TRIAL_WATCHDOG_TAG: u16 = 0x5754;

/// Encodes a validated Slot B trial watchdog timeout into the retired `BootInfo` u32 slot.
///
/// Returns `0` when disabled so older and newer kernels alike treat zero as no trial extension.
#[inline]
pub const fn encode_trial_watchdog_word(secs: u32) -> u32 {
    let clamped = clamp_trial_watchdog_secs(secs);
    if clamped == 0 {
        0
    } else {
        ((TRIAL_WATCHDOG_TAG as u32) << 16) | (clamped & 0xFFFF)
    }
}

/// Decodes a tagged trial watchdog handoff word. Returns `0` for `0` (old loaders), any unknown
/// tag, or out-of-range seconds.
#[inline]
pub const fn decode_trial_watchdog_word(word: u32) -> u32 {
    if ((word >> 16) as u16) != TRIAL_WATCHDOG_TAG {
        return 0;
    }
    let secs = word & 0xFFFF;
    if secs < MIN_TRIAL_WATCHDOG_SECS || secs > MAX_ESP_WATCHDOG_SECS {
        0
    } else {
        secs
    }
}

/// Clamps a positive explicit `\EFI\cranos\watchdog` value while preserving the 20..=600 s contract.
pub const fn clamp_explicit_watchdog_secs(raw: u32) -> u32 {
    if raw == 0 {
        0
    } else if raw < MIN_ESP_WATCHDOG_SECS {
        MIN_ESP_WATCHDOG_SECS
    } else if raw > MAX_ESP_WATCHDOG_SECS {
        MAX_ESP_WATCHDOG_SECS
    } else {
        raw
    }
}

/// Clamps a positive Slot B `\EFI\cranos\trial_watchdog` value to 4..=600 s.
pub const fn clamp_trial_watchdog_secs(raw: u32) -> u32 {
    if raw == 0 {
        0
    } else if raw < MIN_TRIAL_WATCHDOG_SECS {
        MIN_TRIAL_WATCHDOG_SECS
    } else if raw > MAX_ESP_WATCHDOG_SECS {
        MAX_ESP_WATCHDOG_SECS
    } else {
        raw
    }
}

/// Hardware watchdog action required after promoting a healthy Slot B trial kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromotionWatchdogAction {
    /// No explicit unattended watchdog is configured; disarm hardware and software timers.
    Disarm,
    /// Explicit unattended watchdog was already the active bound; keep armed at `secs`.
    KeepArmed(u32),
    /// Trial had a shorter deadline than the explicit unattended watchdog; re-arm to `secs`.
    RearmExplicit(u32),
}

/// Evaluation of an active watchdog policy against elapsed idle seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchdogDeadline {
    Disabled,
    Remaining(u32),
    Expired,
}

/// Separates an explicit ESP unattended watchdog policy from a disposable Slot B trial deadline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WatchdogPolicy {
    pub explicit_secs: u32,
    pub trial_secs: u32,
    pub trial_active: bool,
}

impl WatchdogPolicy {
    pub const fn new(explicit_secs: u32, trial_secs: u32, trial_active: bool) -> Self {
        Self {
            explicit_secs,
            trial_secs: if trial_active { trial_secs } else { 0 },
            trial_active: trial_active && trial_secs > 0,
        }
    }

    /// Returns the shortest currently active watchdog timeout in seconds, or `0` when disabled.
    pub const fn effective_secs(&self) -> u32 {
        let trial = if self.trial_active {
            self.trial_secs
        } else {
            0
        };
        match (self.explicit_secs, trial) {
            (0, t) => t,
            (e, 0) => e,
            (e, t) => {
                if e <= t {
                    e
                } else {
                    t
                }
            }
        }
    }

    /// Ends only the Slot B trial deadline upon promotion, preserving any explicit ESP watchdog.
    pub fn on_trial_promoted(&mut self) -> PromotionWatchdogAction {
        let prev = self.effective_secs();
        self.trial_active = false;
        let next = self.effective_secs();
        if next == 0 {
            PromotionWatchdogAction::Disarm
        } else if next != prev {
            PromotionWatchdogAction::RearmExplicit(next)
        } else {
            PromotionWatchdogAction::KeepArmed(next)
        }
    }

    /// Evaluates remaining time or expiry against `elapsed_secs` of idle time.
    pub const fn check_elapsed(&self, elapsed_secs: u32) -> WatchdogDeadline {
        let limit = self.effective_secs();
        if limit == 0 {
            WatchdogDeadline::Disabled
        } else if elapsed_secs >= limit {
            WatchdogDeadline::Expired
        } else {
            WatchdogDeadline::Remaining(limit - elapsed_secs)
        }
    }
}

/// PCI Command register offset (16-bit).
pub const PCI_COMMAND_REG: u8 = 0x04;
/// PCI Command Memory Space Enable bit.
pub const PCI_COMMAND_MEM_SPACE: u16 = 1 << 1;

/// Intel 6300ESB 16-bit Configuration Register (PCI config offset `0x60`).
pub const I6300ESB_PCI_CONFIG_REG: u8 = 0x60;
/// Intel 6300ESB 8-bit Lock/Enable Register (PCI config offset `0x68`).
pub const I6300ESB_PCI_LOCK_REG: u8 = 0x68;

/// MMIO offset for Stage 1 20-bit preload counter (32-bit write after unlock).
pub const I6300ESB_MMIO_TIMER1: usize = 0x00;
/// MMIO offset for Stage 2 20-bit preload counter (32-bit write after unlock).
pub const I6300ESB_MMIO_TIMER2: usize = 0x04;
/// MMIO offset for 16-bit Reload / Unlock / Previous-Timeout Status register.
pub const I6300ESB_MMIO_RELOAD: usize = 0x0C;

/// `ESB_CONFIG_REG` bit 5: `0` = reset system on Stage 2 expiry, `1` = disable reboot.
pub const I6300ESB_CFG_REBOOT_DISABLE: u16 = 1 << 5;
/// `ESB_CONFIG_REG` bit 2: `0` = 1 kHz scale (`33 MHz / 2^15`), `1` = 1 MHz scale (`33 MHz / 2^5`).
pub const I6300ESB_CFG_FREQ_1MHZ: u16 = 1 << 2;
/// `ESB_CONFIG_REG` bits 1:0 = `0b11` (disable Stage 1 IRQ/SMI; Stage 1 transitions directly to Stage 2).
pub const I6300ESB_CFG_INT_DISABLED: u16 = 0x0003;
/// Mask of significant writable bits in `ESB_CONFIG_REG` (`REBOOT | FREQ | INTTYPE`).
pub const I6300ESB_CFG_MASK: u16 =
    I6300ESB_CFG_REBOOT_DISABLE | I6300ESB_CFG_FREQ_1MHZ | I6300ESB_CFG_INT_DISABLED;
/// Config value for watchdog reset mode: reboot enabled (`bit 5 = 0`), 1 kHz (`bit 2 = 0`), no Stage 1 IRQ (`0b11`).
pub const I6300ESB_CFG_ARM_1KHZ_REBOOT: u16 = I6300ESB_CFG_INT_DISABLED;

/// `ESB_LOCK_REG` bit 2: `0` = watchdog reset mode, `1` = free-running timer mode (no reset).
pub const I6300ESB_LOCK_FUNC_FREERUN: u8 = 1 << 2;
/// `ESB_LOCK_REG` bit 1: enable watchdog countdown.
pub const I6300ESB_LOCK_ENABLE: u8 = 1 << 1;
/// `ESB_LOCK_REG` bit 0: write-once lock until hardware reset.
pub const I6300ESB_LOCK_NOWAYOUT: u8 = 1 << 0;

/// Step 1 of the Intel 6300ESB unlock sequence written to `MMIO + 0x0C`.
pub const I6300ESB_UNLOCK1: u16 = 0x0080;
/// Step 2 of the Intel 6300ESB unlock sequence written to `MMIO + 0x0C`.
pub const I6300ESB_UNLOCK2: u16 = 0x0086;
/// Reload/keepalive ping bit in `MMIO + 0x0C` (restarts Stage 1 countdown).
pub const I6300ESB_RELOAD_PING: u16 = 1 << 8;
/// Sticky hardware previous-timeout reset flag (bit 9; write `1` after unlock to clear).
pub const I6300ESB_RELOAD_TIMEOUT_FLAG: u16 = 1 << 9;
/// Legacy compatibility timeout status bit (bit 12, mirrored by QEMU/Linux driver).
pub const I6300ESB_RELOAD_TIMEOUT_COMPAT: u16 = 1 << 12;

/// Maximum 20-bit preload counter value per stage.
pub const I6300ESB_MAX_PRELOAD: u32 = 0x000F_FFFF;
/// Approximate ticks per second in 1 kHz prescaler mode (`33 MHz / 2^15 ≈ 1007 Hz`; QEMU 30 ns PCI tick = `1017 Hz`).
pub const I6300ESB_TICKS_PER_SEC_1KHZ: u32 = 1017;

/// Register-access error returned by hardware watchdog operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchdogError {
    /// PCI config space returned all-ones or failed verification.
    UnreadableConfig,
    /// Enabling PCI Memory Space failed readback verification.
    MemSpaceEnableFailed,
    /// `ESB_CONFIG_REG` readback did not match the requested reset configuration.
    ConfigVerifyFailed,
    /// `ESB_LOCK_REG` was locked disabled or free-running and cannot arm hardware reset.
    LockedDisabled,
    /// `ESB_LOCK_REG` was locked enabled and cannot be disarmed without a reset.
    LockedEnabled,
    /// `ESB_LOCK_REG` enable/disable bit did not match readback.
    EnableVerifyFailed,
}

/// Snapshot of an Intel 6300ESB watchdog's live hardware state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct I6300EsbProbe {
    pub armed: bool,
    pub locked: bool,
    pub reboot_enabled: bool,
    pub fired_prev: bool,
}

/// Verified result of arming the Intel 6300ESB watchdog.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct I6300EsbArmInfo {
    pub stage1_ticks: u32,
    pub stage2_ticks: u32,
    pub fired_prev: bool,
}

/// Low-level register I/O for an Intel 6300ESB PCI function and its BAR0 MMIO window.
///
/// Implementations MUST perform exact-width 16-bit (`0x04`, `0x60`, `MMIO + 0x0C`), 8-bit (`0x68`),
/// and 32-bit (`MMIO + 0x00`, `MMIO + 0x04`) accesses as required by the 6300ESB datasheet.
pub trait I6300EsbIo {
    fn read_cfg16(&mut self, offset: u8) -> u16;
    fn write_cfg16(&mut self, offset: u8, val: u16);
    fn read_cfg8(&mut self, offset: u8) -> u8;
    fn write_cfg8(&mut self, offset: u8, val: u8);
    fn read_mmio16(&mut self, offset: usize) -> u16;
    fn write_mmio16(&mut self, offset: usize, val: u16);
    fn write_mmio32(&mut self, offset: usize, val: u32);
}

/// Validates PCI BAR0 for Intel 6300ESB (strictly 32-bit MMIO, non-zero, non-floating, page-aligned+).
#[inline]
pub const fn i6300esb_bar0_mmio_base(bar0: u32) -> Option<u64> {
    if bar0 == 0 || bar0 == u32::MAX {
        return None;
    }
    // Bit 0 = I/O space indicator (must be 0 = MMIO).
    if (bar0 & 0x1) != 0 {
        return None;
    }
    // Bits 2:1 = BAR type (0b10 = 64-bit, not valid for 6300ESB 32-bit BAR0).
    if (bar0 & 0x6) == 0x4 {
        return None;
    }
    let base = (bar0 & !0xF) as u64;
    if base < 0x1000 {
        return None;
    }
    Some(base)
}

/// Splits a timeout in seconds (`1..=600`) evenly across 6300ESB Stage 1 and Stage 2 preload ticks.
#[inline]
pub const fn i6300esb_stage_preloads(timeout_secs: u32) -> (u32, u32) {
    let secs = if timeout_secs < 1 {
        1
    } else if timeout_secs > MAX_ESP_WATCHDOG_SECS {
        MAX_ESP_WATCHDOG_SECS
    } else {
        timeout_secs
    };
    let total = secs.saturating_mul(I6300ESB_TICKS_PER_SEC_1KHZ);
    let half = total / 2;
    let stage1 = if half < 1 {
        1
    } else if half > I6300ESB_MAX_PRELOAD {
        I6300ESB_MAX_PRELOAD
    } else {
        half
    };
    let rem = total.saturating_sub(stage1);
    let stage2 = if rem < 1 {
        1
    } else if rem > I6300ESB_MAX_PRELOAD {
        I6300ESB_MAX_PRELOAD
    } else {
        rem
    };
    (stage1, stage2)
}

/// Returns `true` when the 6300ESB `ESB_RELOAD_REG` indicates a previous hardware watchdog reset.
#[inline]
pub const fn i6300esb_previous_reboot(reload_reg: u16) -> bool {
    reload_reg != u16::MAX
        && (reload_reg & (I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT)) != 0
}

fn ensure_mem_space<I: I6300EsbIo>(io: &mut I) -> Result<(), WatchdogError> {
    let cmd = io.read_cfg16(PCI_COMMAND_REG);
    if cmd == u16::MAX {
        return Err(WatchdogError::UnreadableConfig);
    }
    if (cmd & PCI_COMMAND_MEM_SPACE) == 0 {
        io.write_cfg16(PCI_COMMAND_REG, cmd | PCI_COMMAND_MEM_SPACE);
        let verify = io.read_cfg16(PCI_COMMAND_REG);
        if verify == u16::MAX || (verify & PCI_COMMAND_MEM_SPACE) == 0 {
            return Err(WatchdogError::MemSpaceEnableFailed);
        }
    }
    Ok(())
}

fn unlock<I: I6300EsbIo>(io: &mut I) {
    io.write_mmio16(I6300ESB_MMIO_RELOAD, I6300ESB_UNLOCK1);
    io.write_mmio16(I6300ESB_MMIO_RELOAD, I6300ESB_UNLOCK2);
}

/// Probes current hardware watchdog state without mutating the timeout or clearing `fired_prev`.
pub fn probe_i6300esb<I: I6300EsbIo>(io: &mut I) -> Result<I6300EsbProbe, WatchdogError> {
    let lock = io.read_cfg8(I6300ESB_PCI_LOCK_REG);
    let cfg = io.read_cfg16(I6300ESB_PCI_CONFIG_REG);
    if lock == u8::MAX || cfg == u16::MAX {
        return Err(WatchdogError::UnreadableConfig);
    }
    ensure_mem_space(io)?;
    let reload = io.read_mmio16(I6300ESB_MMIO_RELOAD);
    let armed = (lock & I6300ESB_LOCK_ENABLE) != 0 && (lock & I6300ESB_LOCK_FUNC_FREERUN) == 0;
    let locked = (lock & I6300ESB_LOCK_NOWAYOUT) != 0;
    let reboot_enabled = (cfg & I6300ESB_CFG_REBOOT_DISABLE) == 0;
    Ok(I6300EsbProbe {
        armed,
        locked,
        reboot_enabled,
        fired_prev: i6300esb_previous_reboot(reload),
    })
}

/// Arms the Intel 6300ESB hardware watchdog for `timeout_secs` in two-stage reset mode.
///
/// Preserves the sticky `previous_reboot` status bit (`0x0200`) so the kernel booted next can
/// report whether the previous boot ended via hardware watchdog expiry before clearing the latch.
pub fn arm_i6300esb<I: I6300EsbIo>(
    io: &mut I,
    timeout_secs: u32,
) -> Result<I6300EsbArmInfo, WatchdogError> {
    let lock = io.read_cfg8(I6300ESB_PCI_LOCK_REG);
    if lock == u8::MAX {
        return Err(WatchdogError::UnreadableConfig);
    }
    let locked = (lock & I6300ESB_LOCK_NOWAYOUT) != 0;
    if locked && ((lock & I6300ESB_LOCK_ENABLE) == 0 || (lock & I6300ESB_LOCK_FUNC_FREERUN) != 0) {
        return Err(WatchdogError::LockedDisabled);
    }
    ensure_mem_space(io)?;
    let fired_prev = i6300esb_previous_reboot(io.read_mmio16(I6300ESB_MMIO_RELOAD));

    if !locked {
        io.write_cfg8(I6300ESB_PCI_LOCK_REG, 0);
    }
    io.write_cfg16(I6300ESB_PCI_CONFIG_REG, I6300ESB_CFG_ARM_1KHZ_REBOOT);
    let cfg_verify = io.read_cfg16(I6300ESB_PCI_CONFIG_REG);
    if cfg_verify == u16::MAX || (cfg_verify & I6300ESB_CFG_MASK) != I6300ESB_CFG_ARM_1KHZ_REBOOT {
        return Err(WatchdogError::ConfigVerifyFailed);
    }

    let (stage1_ticks, stage2_ticks) = i6300esb_stage_preloads(timeout_secs);
    unlock(io);
    io.write_mmio32(I6300ESB_MMIO_TIMER1, stage1_ticks);
    unlock(io);
    io.write_mmio32(I6300ESB_MMIO_TIMER2, stage2_ticks);

    // Reload once before enabling and once after so Stage 1 starts from the full new preload
    // without clearing the sticky previous-reboot flag.
    unlock(io);
    io.write_mmio16(I6300ESB_MMIO_RELOAD, I6300ESB_RELOAD_PING);

    if !locked {
        io.write_cfg8(I6300ESB_PCI_LOCK_REG, I6300ESB_LOCK_ENABLE);
    }
    let lock_verify = io.read_cfg8(I6300ESB_PCI_LOCK_REG);
    if lock_verify == u8::MAX
        || (lock_verify & I6300ESB_LOCK_ENABLE) == 0
        || (lock_verify & I6300ESB_LOCK_FUNC_FREERUN) != 0
    {
        return Err(WatchdogError::EnableVerifyFailed);
    }
    unlock(io);
    io.write_mmio16(I6300ESB_MMIO_RELOAD, I6300ESB_RELOAD_PING);

    Ok(I6300EsbArmInfo {
        stage1_ticks,
        stage2_ticks,
        fired_prev,
    })
}

/// Resets the countdown back to Stage 1 (`pet`), optionally clearing the sticky previous-reboot latch.
#[inline]
pub fn pet_i6300esb<I: I6300EsbIo>(io: &mut I, clear_fired_flag: bool) {
    let mut val = I6300ESB_RELOAD_PING;
    if clear_fired_flag {
        val |= I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT;
    }
    unlock(io);
    io.write_mmio16(I6300ESB_MMIO_RELOAD, val);
}

/// Clears the sticky previous-reboot flag without pinging/restarting an armed countdown.
pub fn clear_i6300esb_fired_flag<I: I6300EsbIo>(io: &mut I) {
    unlock(io);
    io.write_mmio16(
        I6300ESB_MMIO_RELOAD,
        I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT,
    );
}

/// Disarms an unlocked Intel 6300ESB watchdog cleanly (e.g. after a trial kernel is promoted).
pub fn disarm_i6300esb<I: I6300EsbIo>(io: &mut I) -> Result<(), WatchdogError> {
    let lock = io.read_cfg8(I6300ESB_PCI_LOCK_REG);
    if lock == u8::MAX {
        return Err(WatchdogError::UnreadableConfig);
    }
    if (lock & I6300ESB_LOCK_ENABLE) == 0 {
        return Ok(());
    }
    if (lock & I6300ESB_LOCK_NOWAYOUT) != 0 {
        return Err(WatchdogError::LockedEnabled);
    }
    io.write_cfg8(I6300ESB_PCI_LOCK_REG, 0);
    let verify = io.read_cfg8(I6300ESB_PCI_LOCK_REG);
    if verify == u8::MAX || (verify & I6300ESB_LOCK_ENABLE) != 0 {
        return Err(WatchdogError::EnableVerifyFailed);
    }
    Ok(())
}
