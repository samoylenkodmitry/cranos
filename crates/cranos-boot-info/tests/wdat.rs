use cranos_boot_info::watchdog::WatchdogError;
use cranos_boot_info::wdat::{
    ACTION_GET_CURRENT_COUNTDOWN, ACTION_GET_REBOOT, ACTION_GET_RUNNING_STATE, ACTION_GET_SHUTDOWN,
    ACTION_GET_STATUS, ACTION_GET_STOPPED_STATE, ACTION_RESET, ACTION_SET_COUNTDOWN,
    ACTION_SET_REBOOT, ACTION_SET_RUNNING_STATE, ACTION_SET_SHUTDOWN, ACTION_SET_STATUS,
    ACTION_SET_STOPPED_STATE, GAS_SPACE_SYSTEM_IO, GAS_SPACE_SYSTEM_MEMORY, INST_PRESERVE_REGISTER,
    INST_READ_COUNTDOWN, INST_READ_VALUE, INST_WRITE_COUNTDOWN, INST_WRITE_VALUE, WDAT_ENTRY_SIZE,
    WDAT_FLAG_ENABLED, WDAT_FLAG_STOPPED_IN_SLEEP, WDAT_HEADER_SIZE, WDAT_MAX_ENTRIES,
    WDAT_MAX_MMIO_PAGES, WDAT_SPEC_HEADER_LEN, WdatIo, WdatTable, arm_wdat, clear_wdat_status,
    disarm_wdat, pet_wdat, probe_wdat,
};

struct RawEntry {
    action: u8,
    instruction: u8,
    space_id: u8,
    bit_width: u8,
    bit_offset: u8,
    access_width: u8,
    address: u64,
    value: u32,
    mask: u32,
}

fn build_wdat_bytes(
    pci: (u16, u8, u8, u8),
    timer_period_ms: u32,
    max_count: u32,
    min_count: u32,
    flags: u8,
    entries: &[RawEntry],
) -> Vec<u8> {
    let total_len = WDAT_HEADER_SIZE + entries.len() * WDAT_ENTRY_SIZE;
    let mut buf = vec![0u8; total_len];
    buf[0..4].copy_from_slice(b"WDAT");
    buf[4..8].copy_from_slice(&(total_len as u32).to_le_bytes());
    buf[8] = 1; // revision
    buf[10..16].copy_from_slice(b"CRANOS");
    buf[16..24].copy_from_slice(b"WDATTEST");
    buf[36..40].copy_from_slice(&WDAT_SPEC_HEADER_LEN.to_le_bytes());
    buf[40..42].copy_from_slice(&pci.0.to_le_bytes());
    buf[42] = pci.1;
    buf[43] = pci.2;
    buf[44] = pci.3;
    buf[48..52].copy_from_slice(&timer_period_ms.to_le_bytes());
    buf[52..56].copy_from_slice(&max_count.to_le_bytes());
    buf[56..60].copy_from_slice(&min_count.to_le_bytes());
    buf[60] = flags;
    buf[64..68].copy_from_slice(&(entries.len() as u32).to_le_bytes());

    for (idx, e) in entries.iter().enumerate() {
        let off = WDAT_HEADER_SIZE + idx * WDAT_ENTRY_SIZE;
        buf[off] = e.action;
        buf[off + 1] = e.instruction;
        buf[off + 4] = e.space_id;
        buf[off + 5] = e.bit_width;
        buf[off + 6] = e.bit_offset;
        buf[off + 7] = e.access_width;
        buf[off + 8..off + 16].copy_from_slice(&e.address.to_le_bytes());
        buf[off + 16..off + 20].copy_from_slice(&e.value.to_le_bytes());
        buf[off + 20..off + 24].copy_from_slice(&e.mask.to_le_bytes());
    }

    fix_acpi_checksum(&mut buf);
    buf
}

fn fix_acpi_checksum(buf: &mut [u8]) {
    buf[9] = 0;
    let sum = buf.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    buf[9] = 0u8.wrapping_sub(sum);
}

fn amd_fch_wdat_entries() -> Vec<RawEntry> {
    const CTRL: u64 = 0xFEB0_0000;
    const COUNT: u64 = 0xFEB0_0004;
    let mmio32 = |action, instruction, address, value, mask| RawEntry {
        action,
        instruction,
        space_id: GAS_SPACE_SYSTEM_MEMORY,
        bit_width: 32,
        bit_offset: 0,
        access_width: 3,
        address,
        value,
        mask,
    };
    vec![
        mmio32(
            ACTION_RESET,
            INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            CTRL,
            0x80,
            0x80,
        ),
        mmio32(
            ACTION_GET_CURRENT_COUNTDOWN,
            INST_READ_COUNTDOWN,
            COUNT,
            0,
            0xFFFF,
        ),
        mmio32(
            ACTION_SET_COUNTDOWN,
            INST_WRITE_COUNTDOWN | INST_PRESERVE_REGISTER,
            COUNT,
            0,
            0xFFFF,
        ),
        mmio32(ACTION_GET_RUNNING_STATE, INST_READ_VALUE, CTRL, 0x1, 0x1),
        mmio32(
            ACTION_SET_RUNNING_STATE,
            INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            CTRL,
            0x1,
            0x1,
        ),
        mmio32(ACTION_GET_STOPPED_STATE, INST_READ_VALUE, CTRL, 0x0, 0x1),
        mmio32(
            ACTION_SET_STOPPED_STATE,
            INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            CTRL,
            0x0,
            0x1,
        ),
        mmio32(ACTION_GET_REBOOT, INST_READ_VALUE, CTRL, 0x0, 0x4),
        mmio32(
            ACTION_SET_REBOOT,
            INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            CTRL,
            0x0,
            0x4,
        ),
        mmio32(ACTION_GET_SHUTDOWN, INST_READ_VALUE, CTRL, 0x4, 0x4),
        mmio32(
            ACTION_SET_SHUTDOWN,
            INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            CTRL,
            0x4,
            0x4,
        ),
        mmio32(ACTION_GET_STATUS, INST_READ_VALUE, CTRL, 0x2, 0x2),
        mmio32(
            ACTION_SET_STATUS,
            INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            CTRL,
            0x2,
            0x2,
        ),
    ]
}

struct MockAmdFch {
    ctrl: u32,
    count: u32,
    triggers: u32,
    locked_disabled: bool,
    locked_running: bool,
}

impl MockAmdFch {
    fn new(ctrl: u32, count: u32) -> Self {
        Self {
            ctrl,
            count,
            triggers: 0,
            locked_disabled: false,
            locked_running: false,
        }
    }
}

impl WdatIo for MockAmdFch {
    fn read_mem8(&mut self, _addr: u64) -> u8 {
        panic!("unexpected 8-bit MMIO read")
    }
    fn write_mem8(&mut self, _addr: u64, _val: u8) {
        panic!("unexpected 8-bit MMIO write")
    }
    fn read_mem16(&mut self, _addr: u64) -> u16 {
        panic!("unexpected 16-bit MMIO read")
    }
    fn write_mem16(&mut self, _addr: u64, _val: u16) {
        panic!("unexpected 16-bit MMIO write")
    }
    fn read_mem32(&mut self, addr: u64) -> u32 {
        match addr {
            0xFEB0_0000 => self.ctrl,
            0xFEB0_0004 => self.count,
            other => panic!("unexpected MMIO read at {other:#x}"),
        }
    }
    fn write_mem32(&mut self, addr: u64, val: u32) {
        match addr {
            0xFEB0_0000 => {
                // Bit 7: self-clearing trigger
                if (val & 0x80) != 0 {
                    self.triggers += 1;
                }
                // Bit 1: RW1C WatchdogFired
                let mut next_fired = self.ctrl & 0x2;
                if (val & 0x2) != 0 {
                    next_fired = 0;
                }
                // Bit 0: run/stop subject to lock simulation
                let mut next_run = val & 0x1;
                if self.locked_disabled {
                    next_run = 0;
                } else if self.locked_running {
                    next_run = 1;
                }
                // Preserve unrelated upper/other bits from val, clear self-clearing bit 7.
                self.ctrl = (val & !0x83) | next_fired | next_run;
            }
            0xFEB0_0004 => {
                self.count = val;
            }
            other => panic!("unexpected MMIO write at {other:#x}"),
        }
    }
    fn read_io8(&mut self, _port: u16) -> u8 {
        panic!("unexpected IO read")
    }
    fn write_io8(&mut self, _port: u16, _val: u8) {
        panic!("unexpected IO write")
    }
    fn read_io16(&mut self, _port: u16) -> u16 {
        panic!("unexpected IO read")
    }
    fn write_io16(&mut self, _port: u16, _val: u16) {
        panic!("unexpected IO write")
    }
    fn read_io32(&mut self, _port: u16) -> u32 {
        panic!("unexpected IO read")
    }
    fn write_io32(&mut self, _port: u16, _val: u32) {
        panic!("unexpected IO write")
    }
}

#[test]
fn amd_fch_wdat_full_lifecycle_and_preserve_register() {
    let raw = build_wdat_bytes(
        (0xFFFF, 0xFF, 0xFF, 0xFF),
        1000,
        1023,
        2,
        WDAT_FLAG_ENABLED | WDAT_FLAG_STOPPED_IN_SLEEP,
        &amd_fch_wdat_entries(),
    );
    assert_eq!(raw.len(), 380);

    let table = WdatTable::parse(&raw).expect("valid AMD FCH WDAT table");
    assert_eq!(table.entries().len(), 13);
    assert_eq!(table.pci_bdf(), None);
    assert!(table.stopped_in_sleep());
    let (pages, page_count) = table.collect_mmio_pages();
    assert_eq!(page_count, 1);
    assert_eq!(pages[0], 0xFEB0_0000);

    // Seed ctrl with unrelated upper bits (0xCAFE_0000), shutdown=1 (bit 2), fired=1 (bit 1), stopped (bit 0=0).
    let mut hw = MockAmdFch::new(0xCAFE_0006, 0xBEEF_0042);

    let p0 = probe_wdat(&table, &mut hw).expect("probe succeeds");
    assert!(!p0.armed);
    assert!(!p0.reboot_enabled);
    assert!(p0.fired_prev);
    assert_eq!(p0.current_countdown, Some(0x0042));

    // Clear sticky status latch without starting the watchdog or disturbing upper/other bits.
    clear_wdat_status(&table, &mut hw);
    let p1 = probe_wdat(&table, &mut hw).expect("probe after clear");
    assert!(!p1.armed);
    assert!(!p1.fired_prev);
    assert_eq!(hw.ctrl & 0xFFFF_0000, 0xCAFE_0000);

    // Arm for 1s -> clamped up to min_count = 2 ticks (2s), forces reboot action (bit 2 = 0).
    let info = arm_wdat(&table, &mut hw, 1).expect("arm succeeds");
    assert_eq!(info.countdown_ticks, 2);
    assert_eq!(info.actual_timeout_secs, 2);
    assert!(!info.fired_prev);
    assert_eq!(hw.count, 0xBEEF_0002);
    assert_eq!(hw.ctrl & 0xFFFF_0000, 0xCAFE_0000);
    assert!(hw.triggers >= 2);

    let p2 = probe_wdat(&table, &mut hw).expect("probe armed");
    assert!(p2.armed);
    assert!(p2.reboot_enabled);
    assert_eq!(p2.current_countdown, Some(2));

    // Arm for 120s -> 120 ticks.
    let info120 = arm_wdat(&table, &mut hw, 120).expect("arm 120s succeeds");
    assert_eq!(info120.countdown_ticks, 120);
    assert_eq!(info120.actual_timeout_secs, 120);
    assert_eq!(hw.count & 0xFFFF, 120);

    // Pet increments trigger counter and optionally clears fired latch.
    let before_triggers = hw.triggers;
    hw.ctrl |= 0x2;
    pet_wdat(&table, &mut hw, true);
    assert_eq!(hw.triggers, before_triggers + 1);
    assert!(!probe_wdat(&table, &mut hw).unwrap().fired_prev);

    // Clean disarm stops countdown and preserves upper bits.
    disarm_wdat(&table, &mut hw).expect("disarm succeeds");
    let p3 = probe_wdat(&table, &mut hw).expect("probe disarmed");
    assert!(!p3.armed);
    assert_eq!(hw.ctrl & 0xFFFF_0000, 0xCAFE_0000);
}

#[test]
fn amd_fch_wdat_fail_closed_when_locked_disabled_or_nowayout() {
    let raw = build_wdat_bytes(
        (0xFFFF, 0xFF, 0xFF, 0xFF),
        1000,
        1023,
        2,
        WDAT_FLAG_ENABLED,
        &amd_fch_wdat_entries(),
    );
    let table = WdatTable::parse(&raw).unwrap();

    let mut disabled = MockAmdFch::new(0, 0);
    disabled.locked_disabled = true;
    assert_eq!(
        arm_wdat(&table, &mut disabled, 30),
        Err(WatchdogError::EnableVerifyFailed)
    );

    let mut nowayout = MockAmdFch::new(1, 30);
    nowayout.locked_running = true;
    assert_eq!(
        disarm_wdat(&table, &mut nowayout),
        Err(WatchdogError::EnableVerifyFailed)
    );
}

struct MockIoPortWdt {
    tco_rld: u16,
    tco_cnt: u16,
    tco_tmr: u16,
    tco_sts: u8,
    reloads: u32,
}

impl WdatIo for MockIoPortWdt {
    fn read_mem8(&mut self, _addr: u64) -> u8 {
        panic!("unexpected MMIO")
    }
    fn write_mem8(&mut self, _addr: u64, _val: u8) {
        panic!("unexpected MMIO")
    }
    fn read_mem16(&mut self, _addr: u64) -> u16 {
        panic!("unexpected MMIO")
    }
    fn write_mem16(&mut self, _addr: u64, _val: u16) {
        panic!("unexpected MMIO")
    }
    fn read_mem32(&mut self, _addr: u64) -> u32 {
        panic!("unexpected MMIO")
    }
    fn write_mem32(&mut self, _addr: u64, _val: u32) {
        panic!("unexpected MMIO")
    }
    fn read_io8(&mut self, port: u16) -> u8 {
        assert_eq!(port, 0x1866);
        self.tco_sts
    }
    fn write_io8(&mut self, port: u16, val: u8) {
        assert_eq!(port, 0x1866);
        // RW1C on bit 1
        if (val & 0x02) != 0 {
            self.tco_sts &= !0x02;
        }
        self.tco_sts = (self.tco_sts & 0x02) | (val & !0x02);
    }
    fn read_io16(&mut self, port: u16) -> u16 {
        match port {
            0x1860 => self.tco_rld,
            0x1868 => self.tco_cnt,
            0x1872 => self.tco_tmr,
            other => panic!("unexpected io16 read {other:#x}"),
        }
    }
    fn write_io16(&mut self, port: u16, val: u16) {
        match port {
            0x1860 => {
                self.tco_rld = val;
                self.reloads += 1;
            }
            0x1868 => self.tco_cnt = val,
            0x1872 => self.tco_tmr = val,
            other => panic!("unexpected io16 write {other:#x}"),
        }
    }
    fn read_io32(&mut self, _port: u16) -> u32 {
        panic!("unexpected io32 read")
    }
    fn write_io32(&mut self, _port: u16, _val: u32) {
        panic!("unexpected io32 write")
    }
}

#[test]
fn system_io_bit_offset_pci_bdf_and_subsecond_period() {
    // Intel TCO-like SystemIo WDAT: 600ms tick period, TCO_TMR_HLT at bit_offset=11 of 16-bit 0x1868.
    let entries = vec![
        RawEntry {
            action: ACTION_RESET,
            instruction: INST_WRITE_VALUE,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 16,
            bit_offset: 0,
            access_width: 2,
            address: 0x1860,
            value: 1,
            mask: 0x3FF,
        },
        RawEntry {
            action: ACTION_SET_COUNTDOWN,
            instruction: INST_WRITE_COUNTDOWN | INST_PRESERVE_REGISTER,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 16,
            bit_offset: 0,
            access_width: 0, // test legacy access_width=0 fallback via bit_width=16
            address: 0x1872,
            value: 0,
            mask: 0x3FF,
        },
        RawEntry {
            action: ACTION_GET_CURRENT_COUNTDOWN,
            instruction: INST_READ_COUNTDOWN,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 16,
            bit_offset: 0,
            access_width: 2,
            address: 0x1872,
            value: 0,
            mask: 0x3FF,
        },
        // Running means bit 11 == 0 (TCO_TMR_HLT cleared).
        RawEntry {
            action: ACTION_GET_RUNNING_STATE,
            instruction: INST_READ_VALUE,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 16,
            bit_offset: 11,
            access_width: 2,
            address: 0x1868,
            value: 0,
            mask: 1,
        },
        RawEntry {
            action: ACTION_SET_RUNNING_STATE,
            instruction: INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 16,
            bit_offset: 11,
            access_width: 2,
            address: 0x1868,
            value: 0,
            mask: 1,
        },
        RawEntry {
            action: ACTION_GET_STOPPED_STATE,
            instruction: INST_READ_VALUE,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 16,
            bit_offset: 11,
            access_width: 2,
            address: 0x1868,
            value: 1,
            mask: 1,
        },
        RawEntry {
            action: ACTION_SET_STOPPED_STATE,
            instruction: INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 16,
            bit_offset: 11,
            access_width: 2,
            address: 0x1868,
            value: 1,
            mask: 1,
        },
        RawEntry {
            action: ACTION_GET_STATUS,
            instruction: INST_READ_VALUE,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 8,
            bit_offset: 1,
            access_width: 1,
            address: 0x1866,
            value: 1,
            mask: 1,
        },
        RawEntry {
            action: ACTION_SET_STATUS,
            instruction: INST_WRITE_VALUE | INST_PRESERVE_REGISTER,
            space_id: GAS_SPACE_SYSTEM_IO,
            bit_width: 8,
            bit_offset: 1,
            access_width: 1,
            address: 0x1866,
            value: 1,
            mask: 1,
        },
    ];
    let raw = build_wdat_bytes((0, 0, 0x1F, 4), 600, 1023, 4, WDAT_FLAG_ENABLED, &entries);
    let table = WdatTable::parse(&raw).expect("valid SystemIo WDAT");
    assert_eq!(table.pci_bdf(), Some((0, 0x1F, 4)));
    assert!(!table.stopped_in_sleep());
    assert_eq!(table.collect_mmio_pages().1, 0);

    let mut io = MockIoPortWdt {
        tco_rld: 0,
        tco_cnt: (1 << 11) | 0x00A5, // halted + preserved bits 0x00A5
        tco_tmr: 0xFC00,             // upper bits preserved
        tco_sts: 0x82,               // fired bit 1 + preserved bit 7
        reloads: 0,
    };

    let p0 = probe_wdat(&table, &mut io).unwrap();
    assert!(!p0.armed);
    assert!(p0.reboot_enabled);
    assert!(p0.fired_prev);

    // 5s / 600ms = ceil(5000/600) = 9 ticks -> 5400ms -> ceil = 6s.
    let info = arm_wdat(&table, &mut io, 5).unwrap();
    assert_eq!(info.countdown_ticks, 9);
    assert_eq!(info.actual_timeout_secs, 6);
    assert!(info.fired_prev);
    assert_eq!(io.tco_cnt, 0x00A5);
    assert_eq!(io.tco_tmr, 0xFC00 | 9);
    assert!(io.reloads >= 2);

    pet_wdat(&table, &mut io, true);
    assert_eq!(io.tco_sts, 0x80);
    assert!(!probe_wdat(&table, &mut io).unwrap().fired_prev);

    disarm_wdat(&table, &mut io).unwrap();
    assert_eq!(io.tco_cnt, (1 << 11) | 0x00A5);
    assert!(!probe_wdat(&table, &mut io).unwrap().armed);
}

#[test]
fn rejects_malformed_and_adversarial_wdat_tables() {
    let base = build_wdat_bytes(
        (0xFFFF, 0xFF, 0xFF, 0xFF),
        1000,
        1023,
        2,
        WDAT_FLAG_ENABLED,
        &amd_fch_wdat_entries(),
    );
    assert!(WdatTable::parse(&base).is_some());

    // Truncated
    assert!(WdatTable::parse(&base[..67]).is_none());
    assert!(WdatTable::parse(&base[..base.len() - 1]).is_none());

    // Bad checksum
    let mut bad_csum = base.clone();
    bad_csum[9] ^= 1;
    assert!(WdatTable::parse(&bad_csum).is_none());

    // Bad signature
    let mut bad_sig = base.clone();
    bad_sig[0] = b'X';
    fix_acpi_checksum(&mut bad_sig);
    assert!(WdatTable::parse(&bad_sig).is_none());

    // Disabled flag
    let disabled = build_wdat_bytes(
        (0xFFFF, 0xFF, 0xFF, 0xFF),
        1000,
        1023,
        2,
        0,
        &amd_fch_wdat_entries(),
    );
    assert!(WdatTable::parse(&disabled).is_none());

    // Zero timer period or inverted min/max
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            0,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &amd_fch_wdat_entries(),
        ))
        .is_none()
    );
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            5,
            10,
            WDAT_FLAG_ENABLED,
            &amd_fch_wdat_entries(),
        ))
        .is_none()
    );

    // Missing mandatory action (drop ACTION_SET_STOPPED_STATE)
    let missing_stop: Vec<RawEntry> = amd_fch_wdat_entries()
        .into_iter()
        .filter(|e| e.action != ACTION_SET_STOPPED_STATE)
        .collect();
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &missing_stop,
        ))
        .is_none()
    );

    // Unsupported GAS space (PCI config space=2)
    let mut bad_space = amd_fch_wdat_entries();
    bad_space[0].space_id = 2;
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &bad_space,
        ))
        .is_none()
    );

    // Unsupported 64-bit access width
    let mut bad_width = amd_fch_wdat_entries();
    bad_width[0].access_width = 4;
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &bad_width,
        ))
        .is_none()
    );

    // bit_offset >= access width bits
    let mut bad_shift = amd_fch_wdat_entries();
    bad_shift[0].bit_offset = 32;
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &bad_shift,
        ))
        .is_none()
    );

    // Null-page MMIO rejected
    let mut null_mmio = amd_fch_wdat_entries();
    null_mmio[0].address = 0x200;
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &null_mmio,
        ))
        .is_none()
    );

    // Non-canonical high MMIO rejected
    let mut high_mmio = amd_fch_wdat_entries();
    high_mmio[0].address = 0xFFFF_8000_0000_0000;
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &high_mmio,
        ))
        .is_none()
    );

    // I/O port overflow rejected (0xFFFF + 2 > 0x10000)
    let mut bad_io = amd_fch_wdat_entries();
    bad_io[0].space_id = GAS_SPACE_SYSTEM_IO;
    bad_io[0].access_width = 2;
    bad_io[0].address = 0xFFFF;
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &bad_io,
        ))
        .is_none()
    );

    // Exceeding WDAT_MAX_ENTRIES rejected
    let mut too_many = amd_fch_wdat_entries();
    while too_many.len() <= WDAT_MAX_ENTRIES {
        too_many.push(RawEntry {
            action: ACTION_RESET,
            instruction: INST_WRITE_VALUE,
            space_id: GAS_SPACE_SYSTEM_MEMORY,
            bit_width: 32,
            bit_offset: 0,
            access_width: 3,
            address: 0xFEB0_0000,
            value: 0x80,
            mask: 0x80,
        });
    }
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &too_many,
        ))
        .is_none()
    );

    // Exceeding WDAT_MAX_MMIO_PAGES distinct pages rejected
    let mut too_many_pages = amd_fch_wdat_entries();
    for i in 1..=(WDAT_MAX_MMIO_PAGES as u64 + 1) {
        too_many_pages.push(RawEntry {
            action: ACTION_GET_STATUS,
            instruction: INST_READ_VALUE,
            space_id: GAS_SPACE_SYSTEM_MEMORY,
            bit_width: 32,
            bit_offset: 0,
            access_width: 3,
            address: 0xFEB0_0000 + i * 0x1000,
            value: 1,
            mask: 1,
        });
    }
    assert!(
        WdatTable::parse(&build_wdat_bytes(
            (0xFFFF, 0xFF, 0xFF, 0xFF),
            1000,
            1023,
            2,
            WDAT_FLAG_ENABLED,
            &too_many_pages,
        ))
        .is_none()
    );
}
