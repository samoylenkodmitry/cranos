use cranos_boot_info::watchdog::*;

struct FakeI6300Esb {
    cmd: u16,
    reboot_enabled: bool,
    freq_1mhz: bool,
    int_type: u16,
    free_run: bool,
    locked: bool,
    enabled: bool,
    timer1_preload: u32,
    timer2_preload: u32,
    stage: u8,
    unlock_state: u8,
    previous_reboot_flag: bool,
    restarts: u32,
    floating_cfg: bool,
    refuse_mem_enable: bool,
}

impl Default for FakeI6300Esb {
    fn default() -> Self {
        Self {
            cmd: 0,
            reboot_enabled: true,
            freq_1mhz: false,
            int_type: 0,
            free_run: false,
            locked: false,
            enabled: false,
            timer1_preload: I6300ESB_MAX_PRELOAD,
            timer2_preload: I6300ESB_MAX_PRELOAD,
            stage: 1,
            unlock_state: 0,
            previous_reboot_flag: false,
            restarts: 0,
            floating_cfg: false,
            refuse_mem_enable: false,
        }
    }
}

impl FakeI6300Esb {
    fn expire_both_stages(&mut self) -> bool {
        if !self.enabled {
            return false;
        }
        self.stage = 2;
        if self.reboot_enabled && !self.free_run {
            self.previous_reboot_flag = true;
            // Hardware reset restores config/lock/preloads while preserving previous_reboot_flag.
            self.reboot_enabled = true;
            self.freq_1mhz = false;
            self.int_type = 0;
            self.free_run = false;
            self.locked = false;
            self.enabled = false;
            self.timer1_preload = I6300ESB_MAX_PRELOAD;
            self.timer2_preload = I6300ESB_MAX_PRELOAD;
            self.stage = 1;
            self.unlock_state = 0;
            return true;
        }
        false
    }
}

impl I6300EsbIo for FakeI6300Esb {
    fn read_cfg16(&mut self, offset: u8) -> u16 {
        if self.floating_cfg {
            return u16::MAX;
        }
        match offset {
            PCI_COMMAND_REG => self.cmd,
            I6300ESB_PCI_CONFIG_REG => {
                (if self.reboot_enabled { 0 } else { I6300ESB_CFG_REBOOT_DISABLE })
                    | (if self.freq_1mhz { I6300ESB_CFG_FREQ_1MHZ } else { 0 })
                    | (self.int_type & I6300ESB_CFG_INT_DISABLED)
            }
            _ => 0,
        }
    }

    fn write_cfg16(&mut self, offset: u8, val: u16) {
        if self.floating_cfg {
            return;
        }
        match offset {
            PCI_COMMAND_REG => {
                if !self.refuse_mem_enable {
                    self.cmd = val;
                }
            }
            I6300ESB_PCI_CONFIG_REG => {
                self.reboot_enabled = (val & I6300ESB_CFG_REBOOT_DISABLE) == 0;
                self.freq_1mhz = (val & I6300ESB_CFG_FREQ_1MHZ) != 0;
                self.int_type = val & I6300ESB_CFG_INT_DISABLED;
            }
            _ => {}
        }
    }

    fn read_cfg8(&mut self, offset: u8) -> u8 {
        if self.floating_cfg {
            return u8::MAX;
        }
        if offset == I6300ESB_PCI_LOCK_REG {
            (if self.free_run { I6300ESB_LOCK_FUNC_FREERUN } else { 0 })
                | (if self.locked { I6300ESB_LOCK_NOWAYOUT } else { 0 })
                | (if self.enabled { I6300ESB_LOCK_ENABLE } else { 0 })
        } else {
            0
        }
    }

    fn write_cfg8(&mut self, offset: u8, val: u8) {
        if self.floating_cfg || offset != I6300ESB_PCI_LOCK_REG || self.locked {
            return;
        }
        self.locked = (val & I6300ESB_LOCK_NOWAYOUT) != 0;
        self.free_run = (val & I6300ESB_LOCK_FUNC_FREERUN) != 0;
        let old = self.enabled;
        self.enabled = (val & I6300ESB_LOCK_ENABLE) != 0;
        if !old && self.enabled {
            self.stage = 1;
            self.restarts += 1;
        }
    }

    fn read_mmio16(&mut self, offset: usize) -> u16 {
        if (self.cmd & PCI_COMMAND_MEM_SPACE) == 0 {
            return u16::MAX;
        }
        if offset == I6300ESB_MMIO_RELOAD && self.previous_reboot_flag {
            I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT
        } else {
            0
        }
    }

    fn write_mmio16(&mut self, offset: usize, val: u16) {
        if (self.cmd & PCI_COMMAND_MEM_SPACE) == 0 {
            return;
        }
        if offset == I6300ESB_MMIO_RELOAD && val == I6300ESB_UNLOCK1 {
            self.unlock_state = 1;
        } else if offset == I6300ESB_MMIO_RELOAD && val == I6300ESB_UNLOCK2 && self.unlock_state == 1 {
            self.unlock_state = 2;
        } else if self.unlock_state == 2 {
            if offset == I6300ESB_MMIO_RELOAD {
                if (val & I6300ESB_RELOAD_PING) != 0 && self.enabled {
                    self.stage = 1;
                    self.restarts += 1;
                }
                if (val & (I6300ESB_RELOAD_TIMEOUT_FLAG | I6300ESB_RELOAD_TIMEOUT_COMPAT)) != 0 {
                    self.previous_reboot_flag = false;
                }
            }
            self.unlock_state = 0;
        }
    }

    fn write_mmio32(&mut self, offset: usize, val: u32) {
        if (self.cmd & PCI_COMMAND_MEM_SPACE) == 0 {
            return;
        }
        if self.unlock_state == 2 {
            match offset {
                I6300ESB_MMIO_TIMER1 => self.timer1_preload = val & I6300ESB_MAX_PRELOAD,
                I6300ESB_MMIO_TIMER2 => self.timer2_preload = val & I6300ESB_MAX_PRELOAD,
                _ => {}
            }
            self.unlock_state = 0;
        }
    }
}

#[test]
fn bar0_validation_rejects_io_64bit_floating_and_low() {
    assert_eq!(i6300esb_bar0_mmio_base(0), None);
    assert_eq!(i6300esb_bar0_mmio_base(u32::MAX), None);
    assert_eq!(i6300esb_bar0_mmio_base(0x0000_0F00), None);
    assert_eq!(i6300esb_bar0_mmio_base(0xFEBF_0001), None); // I/O BAR
    assert_eq!(i6300esb_bar0_mmio_base(0xFEBF_0004), None); // 64-bit BAR
    assert_eq!(i6300esb_bar0_mmio_base(0xFEBF_0000), Some(0xFEBF_0000));
    assert_eq!(i6300esb_bar0_mmio_base(0xFEBF_0008), Some(0xFEBF_0000)); // prefetch bit masked
}

#[test]
fn stage_preloads_split_and_clamp_bounds() {
    let (s1, s2) = i6300esb_stage_preloads(4);
    assert_eq!(s1 + s2, 4 * I6300ESB_TICKS_PER_SEC_1KHZ);
    assert_eq!(s1, s2);

    let (z1, z2) = i6300esb_stage_preloads(0);
    assert_eq!(z1 + z2, I6300ESB_TICKS_PER_SEC_1KHZ);

    let (m1, m2) = i6300esb_stage_preloads(9999);
    assert_eq!(m1 + m2, MAX_ESP_WATCHDOG_SECS * I6300ESB_TICKS_PER_SEC_1KHZ);
    assert!(m1 <= I6300ESB_MAX_PRELOAD && m2 <= I6300ESB_MAX_PRELOAD);
}

#[test]
fn arm_expire_reset_preserve_flag_and_disarm_lifecycle() {
    let mut hw = FakeI6300Esb::default();
    let info = arm_i6300esb(&mut hw, 4).expect("arm 4s");
    assert_eq!(info.stage1_ticks, 2034);
    assert_eq!(info.stage2_ticks, 2034);
    assert!(!info.fired_prev);
    assert!(hw.enabled && hw.reboot_enabled && !hw.freq_1mhz && !hw.free_run);
    assert_eq!(hw.int_type, I6300ESB_CFG_INT_DISABLED);
    assert_eq!(hw.timer1_preload, 2034);
    assert_eq!(hw.timer2_preload, 2034);

    // Pet restarts countdown cleanly without clearing anything spurious.
    let restarts_before = hw.restarts;
    pet_i6300esb(&mut hw, false);
    assert_eq!(hw.restarts, restarts_before + 1);

    // Simulate hung candidate kernel: hardware expires both stages and resets the platform.
    assert!(hw.expire_both_stages());
    assert!(!hw.enabled);
    assert!(hw.previous_reboot_flag);

    // Next boot: bootloader probes and even re-arms another trial without clearing fired_prev.
    let probed = probe_i6300esb(&mut hw).expect("probe after reset");
    assert!(!probed.armed && probed.fired_prev);
    let rearmed = arm_i6300esb(&mut hw, 120).expect("re-arm preserves previous reboot flag");
    assert!(rearmed.fired_prev);
    assert!(hw.previous_reboot_flag);

    // Kernel observes fired_prev on boot and clears the sticky latch on first pet.
    let kernel_probe = probe_i6300esb(&mut hw).expect("kernel probe");
    assert!(kernel_probe.armed && kernel_probe.fired_prev);
    pet_i6300esb(&mut hw, true);
    assert!(!hw.previous_reboot_flag);

    // After healthy trial promotion, kernel disarms the hardware watchdog cleanly.
    disarm_i6300esb(&mut hw).expect("disarm");
    assert!(!hw.enabled);
    assert!(!hw.expire_both_stages());

    // Subsequent clean reboot sees fired_prev == false.
    let after = probe_i6300esb(&mut hw).expect("probe after disarm");
    assert!(!after.armed && !after.fired_prev);
}

#[test]
fn clear_fired_flag_without_arming_and_reject_floating_or_locked() {
    let mut hw = FakeI6300Esb {
        cmd: PCI_COMMAND_MEM_SPACE,
        previous_reboot_flag: true,
        ..Default::default()
    };
    assert!(probe_i6300esb(&mut hw).unwrap().fired_prev);
    clear_i6300esb_fired_flag(&mut hw);
    assert!(!probe_i6300esb(&mut hw).unwrap().fired_prev);
    assert!(!hw.enabled);

    // Floating 0xFFFF must never look like a fired previous reboot or valid config.
    assert!(!i6300esb_previous_reboot(u16::MAX));
    let mut floating = FakeI6300Esb {
        floating_cfg: true,
        ..Default::default()
    };
    assert_eq!(arm_i6300esb(&mut floating, 10), Err(WatchdogError::UnreadableConfig));
    assert_eq!(probe_i6300esb(&mut floating), Err(WatchdogError::UnreadableConfig));
    assert_eq!(disarm_i6300esb(&mut floating), Err(WatchdogError::UnreadableConfig));

    // Locked-disabled must fail closed when trying to arm, while disarm is an idempotent no-op.
    let mut locked_off = FakeI6300Esb {
        locked: true,
        enabled: false,
        ..Default::default()
    };
    assert_eq!(arm_i6300esb(&mut locked_off, 10), Err(WatchdogError::LockedDisabled));
    assert_eq!(disarm_i6300esb(&mut locked_off), Ok(()));

    // Locked-enabled allows reprogramming/petting but refuses disarm.
    let mut locked_on = FakeI6300Esb {
        locked: true,
        enabled: true,
        ..Default::default()
    };
    assert!(arm_i6300esb(&mut locked_on, 8).is_ok());
    assert_eq!(disarm_i6300esb(&mut locked_on), Err(WatchdogError::LockedEnabled));

    // Refused PCI Memory Space Enable fails closed.
    let mut no_mem = FakeI6300Esb {
        refuse_mem_enable: true,
        ..Default::default()
    };
    assert_eq!(arm_i6300esb(&mut no_mem, 10), Err(WatchdogError::MemSpaceEnableFailed));
}

#[test]
fn policy_clamps_explicit_vs_trial_and_preserves_explicit_on_promotion() {
    // Ordinary ESP unattended watchdog keeps its 20..=600 s clamp; trial watchdog allows 4..=600 s.
    assert_eq!(clamp_explicit_watchdog_secs(0), 0);
    assert_eq!(clamp_explicit_watchdog_secs(1), 20);
    assert_eq!(clamp_explicit_watchdog_secs(5), 20);
    assert_eq!(clamp_explicit_watchdog_secs(20), 20);
    assert_eq!(clamp_explicit_watchdog_secs(25), 25);
    assert_eq!(clamp_explicit_watchdog_secs(999), 600);

    assert_eq!(clamp_trial_watchdog_secs(0), 0);
    assert_eq!(clamp_trial_watchdog_secs(1), 4);
    assert_eq!(clamp_trial_watchdog_secs(5), 5);
    assert_eq!(clamp_trial_watchdog_secs(120), 120);
    assert_eq!(clamp_trial_watchdog_secs(999), 600);

    // Policy A: implicit 120 s trial boot with no explicit ESP watchdog.
    let mut trial_only = WatchdogPolicy::new(0, DEFAULT_TRIAL_WATCHDOG_SECS, true);
    assert_eq!(trial_only.effective_secs(), 120);
    assert_eq!(trial_only.check_elapsed(119), WatchdogDeadline::Remaining(1));
    assert_eq!(trial_only.check_elapsed(120), WatchdogDeadline::Expired);
    // Promotion ends the trial timer completely so the promoted session never spuriously reboots.
    assert_eq!(trial_only.on_trial_promoted(), PromotionWatchdogAction::Disarm);
    assert_eq!(trial_only.effective_secs(), 0);
    assert_eq!(trial_only.check_elapsed(120), WatchdogDeadline::Disabled);
    assert_eq!(trial_only.check_elapsed(10_000), WatchdogDeadline::Disabled);

    // Policy B1: explicit 25 s unattended watchdog + shorter 5 s trial deadline.
    let mut explicit_plus_short_trial = WatchdogPolicy::new(25, 5, true);
    assert_eq!(explicit_plus_short_trial.effective_secs(), 5);
    assert_eq!(explicit_plus_short_trial.check_elapsed(4), WatchdogDeadline::Remaining(1));
    assert_eq!(explicit_plus_short_trial.check_elapsed(5), WatchdogDeadline::Expired);
    // Promotion ends the 5 s trial bound and re-arms the 25 s explicit unattended watchdog.
    assert_eq!(
        explicit_plus_short_trial.on_trial_promoted(),
        PromotionWatchdogAction::RearmExplicit(25)
    );
    assert_eq!(explicit_plus_short_trial.effective_secs(), 25);
    assert_eq!(explicit_plus_short_trial.check_elapsed(10), WatchdogDeadline::Remaining(15));
    assert_eq!(explicit_plus_short_trial.check_elapsed(25), WatchdogDeadline::Expired);

    // Policy B2: explicit 25 s unattended watchdog + longer 120 s default trial deadline.
    let mut explicit_plus_default_trial = WatchdogPolicy::new(25, DEFAULT_TRIAL_WATCHDOG_SECS, true);
    assert_eq!(explicit_plus_default_trial.effective_secs(), 25);
    assert_eq!(explicit_plus_default_trial.check_elapsed(25), WatchdogDeadline::Expired);
    // Promotion keeps the explicit 25 s hardware and software watchdog armed unchanged.
    assert_eq!(
        explicit_plus_default_trial.on_trial_promoted(),
        PromotionWatchdogAction::KeepArmed(25)
    );
    assert_eq!(explicit_plus_default_trial.effective_secs(), 25);
    assert_eq!(explicit_plus_default_trial.check_elapsed(24), WatchdogDeadline::Remaining(1));
    assert_eq!(explicit_plus_default_trial.check_elapsed(25), WatchdogDeadline::Expired);

    // Non-trial boot ignores trial_secs even if non-zero.
    let non_trial = WatchdogPolicy::new(0, 5, false);
    assert_eq!(non_trial.effective_secs(), 0);
    assert_eq!(non_trial.check_elapsed(100), WatchdogDeadline::Disabled);
}

#[test]
fn tagged_trial_watchdog_word_preserves_boot_info_v2_abi_with_poisoned_tail() {
    use core::mem::{align_of, offset_of};
    use cranos_boot_info::{
        BOOT_INFO_MAGIC, BootInfo, FramebufferInfo, PixelFormat,
        board_key::BoardKey,
        slots::{BootInfoV2, BootUpdate, FirmwareRandom, HibernateLocation, LoaderTiming, FirmwareExit},
    };

    // Zero (legacy loaders), unknown tags, and out-of-range payloads all decode to 0.
    assert_eq!(encode_trial_watchdog_word(0), 0);
    assert_eq!(decode_trial_watchdog_word(0), 0);
    assert_eq!(decode_trial_watchdog_word(0xDEAD_0005), 0);
    assert_eq!(decode_trial_watchdog_word(((TRIAL_WATCHDOG_TAG as u32) << 16) | 3), 0);
    assert_eq!(decode_trial_watchdog_word(((TRIAL_WATCHDOG_TAG as u32) << 16) | 601), 0);
    assert_eq!(decode_trial_watchdog_word(encode_trial_watchdog_word(1)), 4);
    assert_eq!(decode_trial_watchdog_word(encode_trial_watchdog_word(5)), 5);
    assert_eq!(decode_trial_watchdog_word(encode_trial_watchdog_word(120)), 120);
    assert_eq!(decode_trial_watchdog_word(encode_trial_watchdog_word(999)), 600);

    // The first version of BootInfoV2 ended after the 16 bytes of esp_guid. A later field stands
    // behind it and has a mark, because an older loader does not write it.
    let first_size = (offset_of!(BootInfoV2, esp_guid) + 16).next_multiple_of(align_of::<BootInfoV2>());
    assert_eq!(offset_of!(BootInfoV2, hibernate_location), first_size);

    // Simulate an older TIMING_V2 loader that leaves bytes past esp_guid uninitialized (0xDD)
    // and writes 0 to the retired model_load_ms / trial_watchdog_tagged slot.
    #[repr(C, align(4096))]
    struct AlignedPage([u8; 4096]);
    let mut page = AlignedPage([0xDDu8; 4096]);
    let old_v2 = BootInfoV2 {
        prefix: BootInfo {
            magic: BOOT_INFO_MAGIC,
            fb: FramebufferInfo {
                phys_addr: 0,
                size: 0,
                width: 0,
                height: 0,
                stride_pixels: 0,
                format: PixelFormat::Bgrx8,
            },
            memory_map_ptr: 0,
            memory_map_len: 0,
            acpi_rsdp_addr: 0,
            kernel_phys_base: 0,
            kernel_size: 0,
            pml4_phys_addr: 0,
            model_phys_addr: 0,
            model_size: 0,
            model_name: [0; 64],
            model_name_len: 0,
            trial_watchdog_tagged: 0,
            has_1gib_pages: 0,
            has_static_net: 0,
            airgap_mode: 0,
            active_slot: 1,
            boot_current: 0,
            vnc_disabled: 0,
            watchdog_secs: 120,
            smbios_addr: 0,
            uefi_runtime_services: 0,
            boot_entries_ptr: 0,
            boot_entries_len: 0,
            auth_token_len: 0,
            auth_token: [0; 64],
            static_ip: [0; 4],
            static_mask: [0; 4],
            static_gw: [0; 4],
            static_dns: [0; 4],
            ventoy_os_param_addr: 0,
            ventoy_os_param_len: 0,
            ventoy_img_loc_len: 0,
            ventoy_img_loc_addr: 0,
        },
        update: BootUpdate::trial(1, [0x42; 32], b"tries=1\n"),
        esp_guid: [0x11; 16],
        hibernate_location: HibernateLocation::NONE,
        firmware_random: FirmwareRandom::new([5; 64]),
        board_key: BoardKey::NONE,
        loader_timing: LoaderTiming::NONE,
        firmware_exit: FirmwareExit::NONE,
    };
    let ptr = page.0.as_mut_ptr() as *mut BootInfoV2;
    unsafe { ptr.write(old_v2) };
    page.0[first_size..].fill(0xDD);
    let read_back = unsafe { &mut *(page.0.as_mut_ptr() as *mut BootInfoV2) };
    assert_eq!(decode_trial_watchdog_word(read_back.prefix.trial_watchdog_tagged), 0);
    let policy = WatchdogPolicy::new(
        read_back.prefix.watchdog_secs,
        decode_trial_watchdog_word(read_back.prefix.trial_watchdog_tagged),
        read_back.update.trial_boot != 0,
    );
    assert_eq!(policy.effective_secs(), 120);
    assert_eq!(read_back.hibernate_location.text(), None);
    assert!(read_back.firmware_random.bytes().is_none());
    assert!(read_back.board_key.take().is_none());
    assert!(read_back.loader_timing.get().is_none());
    assert!(read_back.firmware_exit.get().is_none());
    assert_eq!(FirmwareRandom::new([5; 64]).bytes(), Some(&[5; 64]));
    assert!(LoaderTiming::new(10, 20, 30, 40, 50, 60).get().is_some());
    assert!(LoaderTiming::new(10, 20, 15, 40, 50, 60).get().is_none());
    assert!(FirmwareRandom::NONE.bytes().is_none());
}
