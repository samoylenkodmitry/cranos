use cranos_runtime::vtx_devices::{LAPIC_MMIO_BASE, VTX_IOAPIC_MMIO_BASE, VtxDeviceBus};
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_mmio::{
    GuestIrqWindowState, IrqInjectAction, MmioReg, MmioWidth, RFLAGS_IF_BIT, VtxIrqInjector,
    decode_mmio_insn,
};
use cranos_runtime::vtx_virtio::{
    REG_CONFIG_BASE, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL, REG_DEVICE_ID,
    REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK, REG_INTERRUPT_STATUS,
    REG_MAGIC_VALUE, REG_QUEUE_DESC_HIGH, REG_QUEUE_DESC_LOW, REG_QUEUE_DEVICE_HIGH,
    REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_HIGH, REG_QUEUE_DRIVER_LOW, REG_QUEUE_NOTIFY,
    REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS, REG_VENDOR_ID,
    REG_VERSION, VIRTIO_BLK_F_RO, VIRTIO_BLK_S_IOERR, VIRTIO_BLK_S_OK, VIRTIO_BLK_S_UNSUPP,
    VIRTIO_BLK_SECTOR_BYTES, VIRTIO_BLK_T_FLUSH, VIRTIO_BLK_T_GET_ID, VIRTIO_BLK_T_IN,
    VIRTIO_BLK_T_OUT, VIRTIO_DEVICE_ID_BLK, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC,
    VIRTIO_MMIO_VERSION_MODERN, VIRTIO_STATUS_ACKNOWLEDGE, VIRTIO_STATUS_DRIVER,
    VIRTIO_STATUS_DRIVER_OK, VIRTIO_STATUS_FEATURES_OK, VIRTIO_VENDOR_ID_CRANOS,
    VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT, VIRTQ_DESC_F_WRITE, VTX_VIO_AVAIL_GPA,
    VTX_VIO_CODE_GPA, VTX_VIO_DESC_GPA, VTX_VIO_GUEST_CODE, VTX_VIO_IDT_GPA, VTX_VIO_IRQ_VECTOR,
    VTX_VIO_ISR_CODE, VTX_VIO_ISR_GPA, VTX_VIO_PROBE_DISK_SECTORS, VTX_VIO_RAM_BYTES,
    VTX_VIO_READ_SEC0_BUF_GPA, VTX_VIO_READ_SEC2_BUF_GPA, VTX_VIO_USED_GPA, VTX_VIO_WRITE_BUF_GPA,
    VTX_VIO_WRITE_SIGNATURE, VTX_VIRTIO_GSI, VTX_VIRTIO_MMIO_GPA, VTX_VIRTIO_QUEUE_MAX, VtxMemDisk,
    VtxVirtioBlk, VtxVirtioBlkSnapshot, VtxVirtioSnapshotError, build_vtx_virtio_probe_disk,
    populate_vtx_virtio_probe_ram, virtio_probe_guest_state,
};

fn sample_caps() -> VmxCapabilities {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxCapabilities::from_msrs(VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(0x0401_E172, 0xFFF9_FFFE),
        procbased_ctls2: ctl(
            0,
            PROC2_ENABLE_EPT
                | PROC2_ENABLE_VPID
                | PROC2_UNRESTRICTED_GUEST
                | PROC2_ENABLE_RDTSCP
                | PROC2_ENABLE_INVPCID,
        ),
        exit_ctls: ctl(0x0003_6DFF, 0x007F_FFFF),
        entry_ctls: ctl(0x0000_11FF, 0x0000_FFFF),
        ept_vpid_cap: EPT_CAP_EXECUTE_ONLY
            | EPT_CAP_PAGE_WALK_4
            | EPT_CAP_MEMORY_TYPE_UC
            | EPT_CAP_MEMORY_TYPE_WB
            | EPT_CAP_2M_PAGES
            | EPT_CAP_1G_PAGES
            | EPT_CAP_INVEPT
            | EPT_CAP_AD_FLAGS
            | EPT_CAP_INVEPT_SINGLE_CONTEXT
            | EPT_CAP_INVEPT_ALL_CONTEXT
            | EPT_CAP_INVVPID
            | EPT_CAP_INVVPID_SINGLE_CONTEXT
            | EPT_CAP_INVVPID_ALL_CONTEXT,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: 0xFFFF_FFFF,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: 0x0037_FFFF,
    })
    .expect("valid sample Intel VMX capabilities")
}

fn setup_modern_queue0(dev: &mut VtxVirtioBlk, desc: u64, avail: u64, used: u64, qnum: u32) {
    dev.mmio_write(REG_STATUS, 4, 0);
    dev.mmio_write(REG_STATUS, 4, VIRTIO_STATUS_ACKNOWLEDGE);
    dev.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    dev.mmio_write(REG_DRIVER_FEATURES_SEL, 4, 1);
    dev.mmio_write(REG_DRIVER_FEATURES, 4, (VIRTIO_F_VERSION_1 >> 32) as u32);
    dev.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );
    assert_ne!(dev.mmio_read(REG_STATUS, 4) & VIRTIO_STATUS_FEATURES_OK, 0);
    dev.mmio_write(REG_QUEUE_SEL, 4, 0);
    dev.mmio_write(REG_QUEUE_NUM, 4, qnum);
    dev.mmio_write(REG_QUEUE_DESC_LOW, 4, desc as u32);
    dev.mmio_write(REG_QUEUE_DESC_HIGH, 4, (desc >> 32) as u32);
    dev.mmio_write(REG_QUEUE_DRIVER_LOW, 4, avail as u32);
    dev.mmio_write(REG_QUEUE_DRIVER_HIGH, 4, (avail >> 32) as u32);
    dev.mmio_write(REG_QUEUE_DEVICE_LOW, 4, used as u32);
    dev.mmio_write(REG_QUEUE_DEVICE_HIGH, 4, (used >> 32) as u32);
    dev.mmio_write(REG_QUEUE_READY, 4, 1);
    dev.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE
            | VIRTIO_STATUS_DRIVER
            | VIRTIO_STATUS_FEATURES_OK
            | VIRTIO_STATUS_DRIVER_OK,
    );
}

fn ram_read(ram: &[u8], gpa: u64, dst: &mut [u8]) -> bool {
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(dst.len()) else {
        return false;
    };
    let Some(src) = ram.get(off..end) else {
        return false;
    };
    dst.copy_from_slice(src);
    true
}

fn ram_write(ram: &mut [u8], gpa: u64, src: &[u8]) -> bool {
    let Ok(off) = usize::try_from(gpa) else {
        return false;
    };
    let Some(end) = off.checked_add(src.len()) else {
        return false;
    };
    let Some(dst) = ram.get_mut(off..end) else {
        return false;
    };
    dst.copy_from_slice(src);
    true
}

#[test]
fn virtio_mmio_v2_handshake_io_flush_id_ro_and_ioapic_irq_delivery() {
    let disk = build_vtx_virtio_probe_disk();
    let mut dev = VtxVirtioBlk::new(VTX_VIRTIO_MMIO_GPA, VTX_VIRTIO_GSI, disk);

    // 1. Register identity & block capacity.
    assert_eq!(dev.mmio_read(REG_MAGIC_VALUE, 4), VIRTIO_MMIO_MAGIC);
    assert_eq!(dev.mmio_read(REG_VERSION, 4), VIRTIO_MMIO_VERSION_MODERN);
    assert_eq!(dev.mmio_read(REG_DEVICE_ID, 4), VIRTIO_DEVICE_ID_BLK);
    assert_eq!(dev.mmio_read(REG_VENDOR_ID, 4), VIRTIO_VENDOR_ID_CRANOS);
    assert_eq!(dev.mmio_read(REG_QUEUE_NUM_MAX, 4), VTX_VIRTIO_QUEUE_MAX);
    assert_eq!(
        dev.mmio_read(REG_CONFIG_BASE, 4),
        VTX_VIO_PROBE_DISK_SECTORS as u32
    );
    dev.mmio_write(REG_DEVICE_FEATURES_SEL, 4, 1);
    assert_eq!(
        dev.mmio_read(REG_DEVICE_FEATURES, 4) & 1,
        1,
        "VIRTIO_F_VERSION_1 must be offered"
    );

    // Reject FEATURES_OK when driver omits VIRTIO_F_VERSION_1.
    dev.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER,
    );
    dev.mmio_write(
        REG_STATUS,
        4,
        VIRTIO_STATUS_ACKNOWLEDGE | VIRTIO_STATUS_DRIVER | VIRTIO_STATUS_FEATURES_OK,
    );
    assert_eq!(dev.mmio_read(REG_STATUS, 4) & VIRTIO_STATUS_FEATURES_OK, 0);

    // 2. Complete valid VirtIO 1.2 init and execute pre-populated probe RAM rings.
    setup_modern_queue0(
        &mut dev,
        VTX_VIO_DESC_GPA,
        VTX_VIO_AVAIL_GPA,
        VTX_VIO_USED_GPA,
        16,
    );
    let mut ram = vec![0u8; VTX_VIO_RAM_BYTES];
    populate_vtx_virtio_probe_ram(&mut ram).unwrap();

    // Wire VirtIO GSI 5 -> IOAPIC -> LAPIC -> VtxIrqInjector.
    let mut bus = VtxDeviceBus::new(2_500_000_000);
    let mut injector = VtxIrqInjector::new();
    bus.mmio_write(LAPIC_MMIO_BASE + 0x0F0, 4, 0x1FF);
    bus.mmio_write(VTX_IOAPIC_MMIO_BASE, 4, 0x1B);
    bus.mmio_write(VTX_IOAPIC_MMIO_BASE + 0x10, 4, 0);
    bus.mmio_write(VTX_IOAPIC_MMIO_BASE, 4, 0x1A);
    bus.mmio_write(VTX_IOAPIC_MMIO_BASE + 0x10, 4, 0x0000_8055);

    // Post all 3 probe requests (OUT sec 2, IN sec 2, IN sec 0).
    let avail_off = VTX_VIO_AVAIL_GPA as usize;
    ram[avail_off + 4..avail_off + 6].copy_from_slice(&0u16.to_le_bytes());
    ram[avail_off + 6..avail_off + 8].copy_from_slice(&3u16.to_le_bytes());
    ram[avail_off + 8..avail_off + 10].copy_from_slice(&6u16.to_le_bytes());
    ram[avail_off + 2..avail_off + 4].copy_from_slice(&3u16.to_le_bytes());

    let notify = dev.mmio_write(REG_QUEUE_NOTIFY, 4, 0);
    assert_eq!(notify.notify_queue, Some(0));

    let qres = {
        let ram_ptr = &mut ram;
        // Split callbacks via RefCell so pure-safe closures share guest RAM.
        let cell = core::cell::RefCell::new(ram_ptr.as_mut_slice());
        dev.process_queue(
            |gpa, dst| ram_read(&cell.borrow(), gpa, dst),
            |gpa, src| ram_write(&mut cell.borrow_mut(), gpa, src),
        )
    };
    assert_eq!(qres.completed, 3);
    assert_eq!(qres.errors, 0);
    assert!(qres.irq_level);
    assert_eq!(dev.mmio_read(REG_INTERRUPT_STATUS, 4), 1);
    assert_eq!(ram[0xD100], VIRTIO_BLK_S_OK);
    assert_eq!(ram[0xD101], VIRTIO_BLK_S_OK);
    assert_eq!(ram[0xD102], VIRTIO_BLK_S_OK);
    assert_eq!(
        &ram[VTX_VIO_READ_SEC2_BUF_GPA as usize
            ..VTX_VIO_READ_SEC2_BUF_GPA as usize + VIRTIO_BLK_SECTOR_BYTES],
        &ram[VTX_VIO_WRITE_BUF_GPA as usize
            ..VTX_VIO_WRITE_BUF_GPA as usize + VIRTIO_BLK_SECTOR_BYTES],
    );
    assert_eq!(
        u64::from_le_bytes(
            ram[VTX_VIO_READ_SEC0_BUF_GPA as usize..VTX_VIO_READ_SEC0_BUF_GPA as usize + 8]
                .try_into()
                .unwrap()
        ),
        0x4B53_4944_5452_4956,
    );
    assert_eq!(dev.disk().dirty_sectors(), &[2]);

    // Deliver IOAPIC GSI 5 -> vector 0x55 -> InterruptAck + LAPIC EOI.
    bus.set_ioapic_irq(dev.gsi(), qres.irq_level);
    assert_eq!(bus.poll_interrupts(0, &mut injector), 1);
    let ready = GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: 0,
        activity_state: 0,
    };
    match injector.next_action(ready) {
        IrqInjectAction::Inject { info, .. } => assert_eq!(info.vector, VTX_VIO_IRQ_VECTOR),
        other => panic!("expected vector 0x55, got {other:?}"),
    }
    let ack = dev.mmio_write(REG_INTERRUPT_ACK, 4, 1);
    assert!(!ack.irq_level);
    bus.set_ioapic_irq(dev.gsi(), ack.irq_level);
    bus.mmio_write(LAPIC_MMIO_BASE + 0x0B0, 4, 0);
    assert_eq!(bus.lapic().highest_isr(), None);

    // 3. Test FLUSH and GET_ID on the same queue, plus Read-Only rejection on a RO disk.
    let mut ro_dev = VtxVirtioBlk::new(
        VTX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        VtxMemDisk::new(4, true),
    );
    assert_ne!(ro_dev.device_features() & VIRTIO_BLK_F_RO, 0);
    setup_modern_queue0(&mut ro_dev, 0x1000, 0x2000, 0x3000, 16);
    let mut mem = vec![0u8; 0x10000];
    let put_desc = |m: &mut [u8], idx: usize, addr: u64, len: u32, flags: u16, next: u16| {
        let o = 0x1000 + idx * 16;
        m[o..o + 8].copy_from_slice(&addr.to_le_bytes());
        m[o + 8..o + 12].copy_from_slice(&len.to_le_bytes());
        m[o + 12..o + 14].copy_from_slice(&flags.to_le_bytes());
        m[o + 14..o + 16].copy_from_slice(&next.to_le_bytes());
    };
    // Req 0: WRITE on RO disk -> VIRTIO_BLK_S_UNSUPP
    mem[0x4000..0x4004].copy_from_slice(&VIRTIO_BLK_T_OUT.to_le_bytes());
    put_desc(&mut mem, 0, 0x4000, 16, VIRTQ_DESC_F_NEXT, 1);
    put_desc(&mut mem, 1, 0x5000, 512, VIRTQ_DESC_F_NEXT, 2);
    put_desc(&mut mem, 2, 0x4100, 1, VIRTQ_DESC_F_WRITE, 0);
    // Req 1: FLUSH -> VIRTIO_BLK_S_OK
    mem[0x4020..0x4024].copy_from_slice(&VIRTIO_BLK_T_FLUSH.to_le_bytes());
    put_desc(&mut mem, 3, 0x4020, 16, VIRTQ_DESC_F_NEXT, 4);
    put_desc(&mut mem, 4, 0x4101, 1, VIRTQ_DESC_F_WRITE, 0);
    // Req 2: GET_ID -> VIRTIO_BLK_S_OK + "CRANOS-VTX-BLK0"
    mem[0x4040..0x4044].copy_from_slice(&VIRTIO_BLK_T_GET_ID.to_le_bytes());
    put_desc(&mut mem, 5, 0x4040, 16, VIRTQ_DESC_F_NEXT, 6);
    put_desc(
        &mut mem,
        6,
        0x4200,
        20,
        VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
        7,
    );
    put_desc(&mut mem, 7, 0x4102, 1, VIRTQ_DESC_F_WRITE, 0);
    mem[0x2004..0x2006].copy_from_slice(&0u16.to_le_bytes());
    mem[0x2006..0x2008].copy_from_slice(&3u16.to_le_bytes());
    mem[0x2008..0x200A].copy_from_slice(&5u16.to_le_bytes());
    mem[0x2002..0x2004].copy_from_slice(&3u16.to_le_bytes());
    let ro_res = {
        let cell = core::cell::RefCell::new(mem.as_mut_slice());
        ro_dev.process_queue(
            |gpa, dst| ram_read(&cell.borrow(), gpa, dst),
            |gpa, src| ram_write(&mut cell.borrow_mut(), gpa, src),
        )
    };
    assert_eq!(ro_res.completed, 3);
    assert_eq!(mem[0x4100], VIRTIO_BLK_S_UNSUPP);
    assert_eq!(mem[0x4101], VIRTIO_BLK_S_OK);
    assert_eq!(mem[0x4102], VIRTIO_BLK_S_OK);
    assert_eq!(&mem[0x4200..0x420F], b"CRANOS-VTX-BLK0");
    assert_eq!(ro_dev.stats().requests_unsupp, 1);
    assert_eq!(ro_dev.stats().requests_ok, 2);
}

#[test]
fn adversarial_malformed_cyclic_and_oob_descriptor_chains_fail_closed_with_zero_panics() {
    let mut dev = VtxVirtioBlk::new(
        VTX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        VtxMemDisk::new(8, false),
    );
    setup_modern_queue0(&mut dev, 0x1000, 0x2000, 0x3000, 32);
    let mut mem = vec![0u8; 0x8000];
    let put_desc = |m: &mut [u8], idx: usize, addr: u64, len: u32, flags: u16, next: u16| {
        let o = 0x1000 + idx * 16;
        m[o..o + 8].copy_from_slice(&addr.to_le_bytes());
        m[o + 8..o + 12].copy_from_slice(&len.to_le_bytes());
        m[o + 12..o + 14].copy_from_slice(&flags.to_le_bytes());
        m[o + 14..o + 16].copy_from_slice(&next.to_le_bytes());
    };

    // 120 adversarial submissions covering: self-loop, 2-cycle, >16 chain, indirect flag,
    // out-of-range head index, OOB guest GPA, misaligned sector length, and OOB disk sector.
    for round in 0u16..120 {
        let case = round % 8;
        let status_off = 0x4500usize;
        mem[status_off] = 0xAA;
        let head: u16 = match case {
            0 => {
                // Self-cycle 0 -> 0
                put_desc(&mut mem, 0, 0x4000, 16, VIRTQ_DESC_F_NEXT, 0);
                0
            }
            1 => {
                // 2-cycle 1 -> 2 -> 1
                put_desc(&mut mem, 1, 0x4000, 16, VIRTQ_DESC_F_NEXT, 2);
                put_desc(
                    &mut mem,
                    2,
                    0x4500,
                    1,
                    VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
                    1,
                );
                1
            }
            2 => {
                // Chain longer than VTX_VIRTIO_MAX_CHAIN_LEN (20 descriptors)
                for i in 0..20usize {
                    let fl = if i == 19 {
                        VIRTQ_DESC_F_WRITE
                    } else {
                        VIRTQ_DESC_F_NEXT
                    };
                    put_desc(&mut mem, i, 0x4000, 16, fl, (i + 1) as u16);
                }
                0
            }
            3 => {
                // Unnegotiated VIRTQ_DESC_F_INDIRECT
                put_desc(&mut mem, 3, 0x4000, 16, VIRTQ_DESC_F_INDIRECT, 0);
                3
            }
            4 => {
                // Out-of-range head index >= queue_num (32)
                99
            }
            5 => {
                // Out-of-bounds guest RAM GPA in data descriptor
                mem[0x4000..0x4004].copy_from_slice(&VIRTIO_BLK_T_IN.to_le_bytes());
                mem[0x4008..0x4010].copy_from_slice(&0u64.to_le_bytes());
                put_desc(&mut mem, 4, 0x4000, 16, VIRTQ_DESC_F_NEXT, 5);
                put_desc(
                    &mut mem,
                    5,
                    0xFFFF_F000,
                    512,
                    VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
                    6,
                );
                put_desc(&mut mem, 6, status_off as u64, 1, VIRTQ_DESC_F_WRITE, 0);
                4
            }
            6 => {
                // Unaligned data descriptor length (300 bytes != 512 multiple)
                mem[0x4000..0x4004].copy_from_slice(&VIRTIO_BLK_T_IN.to_le_bytes());
                mem[0x4008..0x4010].copy_from_slice(&0u64.to_le_bytes());
                put_desc(&mut mem, 7, 0x4000, 16, VIRTQ_DESC_F_NEXT, 8);
                put_desc(
                    &mut mem,
                    8,
                    0x5000,
                    300,
                    VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
                    9,
                );
                put_desc(&mut mem, 9, status_off as u64, 1, VIRTQ_DESC_F_WRITE, 0);
                7
            }
            _ => {
                // Out-of-bounds disk sector (sector 999 >= capacity 8)
                mem[0x4000..0x4004].copy_from_slice(&VIRTIO_BLK_T_IN.to_le_bytes());
                mem[0x4008..0x4010].copy_from_slice(&999u64.to_le_bytes());
                put_desc(&mut mem, 10, 0x4000, 16, VIRTQ_DESC_F_NEXT, 11);
                put_desc(
                    &mut mem,
                    11,
                    0x5000,
                    512,
                    VIRTQ_DESC_F_NEXT | VIRTQ_DESC_F_WRITE,
                    12,
                );
                put_desc(&mut mem, 12, status_off as u64, 1, VIRTQ_DESC_F_WRITE, 0);
                10
            }
        };

        let slot = usize::from(round & 31);
        mem[0x2004 + slot * 2..0x2006 + slot * 2].copy_from_slice(&head.to_le_bytes());
        mem[0x2002..0x2004].copy_from_slice(&round.wrapping_add(1).to_le_bytes());

        let res = {
            let cell = core::cell::RefCell::new(mem.as_mut_slice());
            dev.process_queue(
                |gpa, dst| ram_read(&cell.borrow(), gpa, dst),
                |gpa, src| ram_write(&mut cell.borrow_mut(), gpa, src),
            )
        };
        assert_eq!(res.completed, 1);
        assert_eq!(res.errors, 1);
        if matches!(case, 1 | 5 | 6 | 7) {
            assert_eq!(mem[status_off], VIRTIO_BLK_S_IOERR);
        }
    }
    assert_eq!(dev.stats().requests_ok, 0);
    assert_eq!(dev.stats().requests_ioerr, 120);
}

#[test]
fn virtio_snapshot_crnvtxv1_roundtrips_detects_tamper_and_probe_mmio_insns_decode() {
    let mut disk = build_vtx_virtio_probe_disk();
    let mut dev = VtxVirtioBlk::new(VTX_VIRTIO_MMIO_GPA, VTX_VIRTIO_GSI, disk.clone());
    setup_modern_queue0(
        &mut dev,
        VTX_VIO_DESC_GPA,
        VTX_VIO_AVAIL_GPA,
        VTX_VIO_USED_GPA,
        16,
    );
    dev.disk_mut().sector_mut(3).unwrap()[0..8]
        .copy_from_slice(&VTX_VIO_WRITE_SIGNATURE.to_le_bytes());

    let snap = dev.capture_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], b"CRNVTXV1");
    let decoded = VtxVirtioBlkSnapshot::decode(&encoded).expect("valid CRNVTXV1 snapshot");
    assert_eq!(decoded, snap);

    let mut tampered = encoded.clone();
    tampered[20] ^= 0x80;
    assert!(matches!(
        VtxVirtioBlkSnapshot::decode(&tampered),
        Err(VtxVirtioSnapshotError::ChecksumMismatch { .. })
    ));
    assert_eq!(
        VtxVirtioBlkSnapshot::decode(&encoded[..10]),
        Err(VtxVirtioSnapshotError::TooShort)
    );

    // Capacity mismatch fails closed on restore.
    let mut wrong_cap = VtxVirtioBlk::new(
        VTX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        VtxMemDisk::new(4, false),
    );
    assert!(matches!(
        wrong_cap.restore_snapshot(&decoded),
        Err(VtxVirtioSnapshotError::CapacityMismatch {
            expected: 16,
            actual: 4
        })
    ));

    // Matching disk restores cleanly.
    disk.sector_mut(3).unwrap()[0..8].copy_from_slice(&VTX_VIO_WRITE_SIGNATURE.to_le_bytes());
    let mut restored = VtxVirtioBlk::new(0, 0, disk);
    restored
        .restore_snapshot(&decoded)
        .expect("restore snapshot");
    assert_eq!(restored.capture_snapshot(), snap);

    // Validate probe guest state, IDT gate 0x55, and embedded MMIO instructions.
    let caps = sample_caps();
    let gs = virtio_probe_guest_state(&caps).expect("valid VirtIO probe VMCS guest state");
    assert_eq!(gs.rip, VTX_VIO_CODE_GPA);
    assert_eq!(gs.idtr_base, VTX_VIO_IDT_GPA);

    let mut ram = vec![0u8; VTX_VIO_RAM_BYTES];
    populate_vtx_virtio_probe_ram(&mut ram).unwrap();
    let gate_off = (VTX_VIO_IDT_GPA as usize) + usize::from(VTX_VIO_IRQ_VECTOR) * 16;
    let lo = u64::from(u16::from_le_bytes([ram[gate_off], ram[gate_off + 1]]));
    let mid = u64::from(u16::from_le_bytes([ram[gate_off + 6], ram[gate_off + 7]]));
    let hi = u64::from(u32::from_le_bytes([
        ram[gate_off + 8],
        ram[gate_off + 9],
        ram[gate_off + 10],
        ram[gate_off + 11],
    ]));
    assert_eq!(lo | (mid << 16) | (hi << 32), VTX_VIO_ISR_GPA);

    // Verify ISR MMIO writes (`InterruptAck` + `LAPIC EOI`).
    let isr_ack = decode_mmio_insn(&VTX_VIO_ISR_CODE[6..]).expect("ISR InterruptAck");
    assert!(isr_ack.is_write && isr_ack.imm == Some(1) && isr_ack.insn_len == 6);
    let isr_eoi = decode_mmio_insn(&VTX_VIO_ISR_CODE[25..]).expect("ISR LAPIC EOI");
    assert!(isr_eoi.is_write && isr_eoi.imm == Some(0) && isr_eoi.insn_len == 6);

    // Verify key probe MMIO loads/stores inside VTX_VIO_GUEST_CODE.
    let magic_rd = decode_mmio_insn(&VTX_VIO_GUEST_CODE[5..]).expect("Magic read");
    assert!(
        !magic_rd.is_write
            && magic_rd.reg == Some(MmioReg::Rax)
            && magic_rd.width == MmioWidth::Dword4
            && magic_rd.insn_len == 2
    );
    let ver_rd = decode_mmio_insn(&VTX_VIO_GUEST_CODE[15..]).expect("Version read");
    assert!(!ver_rd.is_write && ver_rd.insn_len == 3);
    let cap_rd = decode_mmio_insn(&VTX_VIO_GUEST_CODE[37..]).expect("Capacity read");
    assert!(!cap_rd.is_write && cap_rd.insn_len == 6);
    let svr_wr = decode_mmio_insn(&VTX_VIO_GUEST_CODE[56..]).expect("LAPIC SVR write");
    assert!(svr_wr.is_write && svr_wr.imm == Some(0x1FF) && svr_wr.insn_len == 10);
    let desc_lo_wr = decode_mmio_insn(&VTX_VIO_GUEST_CODE[153..]).expect("QueueDescLow write");
    assert!(
        desc_lo_wr.is_write
            && desc_lo_wr.imm == Some(VTX_VIO_DESC_GPA)
            && desc_lo_wr.insn_len == 10
    );
}
