use cranos_runtime::vtx_devices::{VtxDeviceBus, VtxPicUartExtState};
use cranos_runtime::vtx_ept::{GuestMode, VmcsGuestSegment};
use cranos_runtime::vtx_mmio::{VtxArchRegs, VtxGuestSnapshot, VtxSnapshotGuestState};
use cranos_runtime::vtx_virtio::{
    VTX_VIRTIO_GSI, VTX_VIRTIO_MMIO_GPA, VtxVirtioBlk, build_vtx_virtio_probe_disk,
};
use cranos_runtime::vtx_zygote::{
    VTX_ZYGOTE_BUF_VA, VTX_ZYGOTE_CHECKPOINT_BANNER, VTX_ZYGOTE_CLONE_A_ID, VTX_ZYGOTE_CLONE_B_ID,
    VTX_ZYGOTE_CLONE_PREFIX, VTX_ZYGOTE_MAX_SHADOW_MSRS, VTX_ZYGOTE_SENTINEL,
    VTX_ZYGOTE_SNAPSHOT_MAGIC, VTX_ZYGOTE_SNAPSHOT_VERSION, VTX_ZYGOTE_VMCALL_DONE,
    VTX_ZYGOTE_VMCALL_READY, VtxSyscallMsrState, VtxZygoteCloneOutcome, VtxZygoteIsolationVerdict,
    VtxZygoteSnapshot, VtxZygoteSnapshotError, build_vtx_zygote_init_elf,
    build_vtx_zygote_initramfs, expected_clone_banner, expected_clone_mutated,
};

fn sample_zygote_snapshot() -> VtxZygoteSnapshot {
    let vcpu = VtxGuestSnapshot {
        guest_ram_bytes: 128 * 1024 * 1024,
        state: VtxSnapshotGuestState {
            mode: GuestMode::LongMode64,
            regs: VtxArchRegs {
                rax: VTX_ZYGOTE_VMCALL_READY,
                rbx: VTX_ZYGOTE_BUF_VA,
                rdi: VTX_ZYGOTE_BUF_VA,
                rsi: VTX_ZYGOTE_SENTINEL,
                ..VtxArchRegs::default()
            },
            rip: 0x0040_0100,
            rsp: 0x0000_7FFF_FFFF_E000,
            rflags: 0x202,
            cr0: 0x8005_0033,
            cr3: 0x0221_8000,
            cr4: 0x0000_26F0,
            dr7: 0x400,
            ia32_debugctl: 0,
            ia32_pat: 0x0007_0406_0007_0406,
            ia32_efer: 0x0D01,
            sysenter_cs: 0x10,
            sysenter_esp: 0,
            sysenter_eip: 0,
            es: VmcsGuestSegment::unusable(),
            cs: VmcsGuestSegment {
                selector: 0x33,
                base: 0,
                limit: 0xFFFF_FFFF,
                access_rights: 0xA0FB,
            },
            ss: VmcsGuestSegment {
                selector: 0x2B,
                base: 0,
                limit: 0xFFFF_FFFF,
                access_rights: 0xC0F3,
            },
            ds: VmcsGuestSegment::unusable(),
            fs: VmcsGuestSegment::unusable(),
            gs: VmcsGuestSegment::unusable(),
            ldtr: VmcsGuestSegment::unusable(),
            tr: VmcsGuestSegment::busy_tss64(0x40, 0xFFFF_FE00_0000_1000, 0x206F),
            gdtr_base: 0xFFFF_FE00_0000_0000,
            gdtr_limit: 0x7F,
            idtr_base: 0xFFFF_FE00_0000_0000,
            idtr_limit: 0xFFF,
            activity_state: 0,
            interruptibility_state: 0,
            pending_irqs: [0; 4],
            pending_nmi: false,
        },
        dirty_4k_gpas: vec![0x0100_0000, 0x0100_1000],
        dirty_2m_gpas: vec![0x0100_0000],
    };

    let mut bus = VtxDeviceBus::new(2_500_000_000);
    // Program legacy 8259A PIC ICW2=0x20 and 16550A FIFO mode like Linux 6.18.65.
    bus.pio_out(0x0020, 1, 0x11);
    bus.pio_out(0x0021, 1, 0x20);
    bus.pio_out(0x0021, 1, 0x04);
    bus.pio_out(0x0021, 1, 0x01);
    bus.pio_out(0x0021, 1, 0xCE); // unmask IRQ 0, 4, 5
    bus.pio_out(0x03FA, 1, 0xC7); // 16550A FIFO
    bus.pio_out(0x03FC, 1, 0x0B); // MCR OUT2

    let virtio = VtxVirtioBlk::new(
        VTX_VIRTIO_MMIO_GPA,
        VTX_VIRTIO_GSI,
        build_vtx_virtio_probe_disk(),
    );

    VtxZygoteSnapshot {
        vcpu_snapshot_blob: vcpu.encode(),
        device_bus_blob: bus.capture_snapshot().encode(),
        pic_uart_ext: bus.pic_uart_extended_state(),
        virtio_blk_blob: virtio.capture_snapshot().encode(),
        syscall_msrs: VtxSyscallMsrState {
            star: 0x0023_0010_0000_0000,
            lstar: 0xFFFF_FFFF_81E0_0000,
            cstar: 0xFFFF_FFFF_81E0_1000,
            fmask: 0x0004_7700,
            kernel_gs_base: 0xFFFF_8880_07A0_0000,
        },
        shadow_msrs: vec![(0x0000_001B, 0xFEE0_0900), (0x0000_01A0, 1)],
        checkpoint_buf_va: VTX_ZYGOTE_BUF_VA,
        checkpoint_buf_gpa: 0x0345_6000,
        checkpoint_sentinel: VTX_ZYGOTE_SENTINEL,
        checkpoint_cpl: 3,
    }
}

#[test]
fn zygote_init_elf_and_cpio_initramfs_are_well_formed_and_contain_both_vmcalls() {
    let elf = build_vtx_zygote_init_elf();
    assert!(elf.len() > 64 + 2 * 56 + 120);
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[4], 2); // ELFCLASS64
    assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 2); // ET_EXEC
    assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 62); // EM_X86_64
    let entry = u64::from_le_bytes(elf[24..32].try_into().unwrap());
    assert_eq!(entry, 0x0040_00B0);
    let phnum = u16::from_le_bytes([elf[56], elf[57]]);
    assert_eq!(phnum, 2);

    // PT_LOAD #0 = RX at 0x0040_0000; PT_LOAD #1 = RW BSS at VTX_ZYGOTE_BUF_VA (0x0040_1000).
    let ph0 = &elf[64..120];
    assert_eq!(u32::from_le_bytes(ph0[0..4].try_into().unwrap()), 1); // PT_LOAD
    assert_eq!(u32::from_le_bytes(ph0[4..8].try_into().unwrap()), 5); // PF_R|PF_X
    assert_eq!(
        u64::from_le_bytes(ph0[16..24].try_into().unwrap()),
        0x0040_0000
    );

    let ph1 = &elf[120..176];
    assert_eq!(u32::from_le_bytes(ph1[0..4].try_into().unwrap()), 1); // PT_LOAD
    assert_eq!(u32::from_le_bytes(ph1[4..8].try_into().unwrap()), 6); // PF_R|PF_W
    assert_eq!(
        u64::from_le_bytes(ph1[16..24].try_into().unwrap()),
        VTX_ZYGOTE_BUF_VA
    );
    assert_eq!(u64::from_le_bytes(ph1[32..40].try_into().unwrap()), 0); // p_filesz = 0
    assert_eq!(u64::from_le_bytes(ph1[40..48].try_into().unwrap()), 4096); // p_memsz = 4096

    // Verify both `VMCALL` (`0F 01 C1`) instructions and both ASCII markers exist in ELF.
    let vmcall_count = elf.windows(3).filter(|w| *w == [0x0F, 0x01, 0xC1]).count();
    assert_eq!(vmcall_count, 2);
    assert!(
        elf.windows(VTX_ZYGOTE_CHECKPOINT_BANNER.len())
            .any(|w| w == VTX_ZYGOTE_CHECKPOINT_BANNER.as_bytes())
    );
    assert!(
        elf.windows(VTX_ZYGOTE_CLONE_PREFIX.len())
            .any(|w| w == VTX_ZYGOTE_CLONE_PREFIX.as_bytes())
    );
    assert!(
        elf.windows(4)
            .any(|w| w == (VTX_ZYGOTE_VMCALL_READY as u32).to_le_bytes())
    );
    assert!(
        elf.windows(4)
            .any(|w| w == (VTX_ZYGOTE_VMCALL_DONE as u32).to_le_bytes())
    );

    // Verify SVR4 070701 newc CPIO archive structure & alignment.
    let cpio = build_vtx_zygote_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
    assert_eq!(cpio.len() % 4, 0);
    assert!(cpio.windows(11).any(|w| w == b"dev/console"));
    assert!(cpio.windows(10).any(|w| w == b"TRAILER!!!"));
    assert!(cpio.windows(elf.len()).any(|w| w == elf.as_slice()));
}

#[test]
fn crnvtxz1_snapshot_roundtrips_detects_every_byte_tamper_and_validates_nested_blobs() {
    let snap = sample_zygote_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], &VTX_ZYGOTE_SNAPSHOT_MAGIC);
    assert_eq!(
        u32::from_le_bytes(encoded[8..12].try_into().unwrap()),
        VTX_ZYGOTE_SNAPSHOT_VERSION
    );

    let decoded = VtxZygoteSnapshot::decode(&encoded).expect("valid CRNVTXZ1 decode");
    assert_eq!(decoded, snap);
    assert_eq!(decoded.pic_uart_ext.master_vec_base, 0x20);
    assert!(decoded.pic_uart_ext.uart_fifo_enabled);

    let parts = decoded
        .validate_sub_blobs()
        .expect("nested CRNVTXS1 + CRNVTXD1 + CRNVTXV1 valid");
    assert_eq!(parts.vcpu.state.cs.selector, 0x33);
    assert_eq!(parts.virtio_blk.capacity_sectors, 16);

    // Verify restoring VtxDeviceBus + extended PIC/UART state preserves Linux ICW2 & FIFO.
    let mut restored_bus = VtxDeviceBus::new(1_000_000_000);
    restored_bus
        .restore_snapshot(&parts.device_bus)
        .expect("device bus restore");
    restored_bus.restore_pic_uart_extended_state(decoded.pic_uart_ext);
    assert_eq!(restored_bus.pic_uart_extended_state(), decoded.pic_uart_ext);
    assert_eq!(restored_bus.pio_in(0x03FA, 1), 0xC1); // FIFO still active

    // Every single byte flip in the wire buffer must be rejected fail-closed.
    for idx in 0..encoded.len() {
        let mut tampered = encoded.clone();
        tampered[idx] ^= 0x01;
        assert!(
            VtxZygoteSnapshot::decode(&tampered).is_err(),
            "byte flip at offset {idx} was not rejected"
        );
    }

    // Explicit error variants: too short, bad magic, bad version, truncated, too many shadow MSRs.
    assert_eq!(
        VtxZygoteSnapshot::decode(&encoded[..16]),
        Err(VtxZygoteSnapshotError::TooShort)
    );
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        VtxZygoteSnapshot::decode(&bad_magic),
        Err(VtxZygoteSnapshotError::InvalidMagic)
    );
    let mut bad_ver = encoded.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        VtxZygoteSnapshot::decode(&bad_ver),
        Err(VtxZygoteSnapshotError::UnsupportedVersion(99))
    );
    assert_eq!(
        VtxZygoteSnapshot::decode(&encoded[..encoded.len() - 1]),
        Err(VtxZygoteSnapshotError::LengthMismatch)
    );

    let mut oversized = snap.clone();
    oversized.shadow_msrs = (0..=VTX_ZYGOTE_MAX_SHADOW_MSRS)
        .map(|i| (i as u32, i as u64))
        .collect();
    assert_eq!(
        VtxZygoteSnapshot::decode(&oversized.encode()),
        Err(VtxZygoteSnapshotError::TooManyShadowMsrs(
            VTX_ZYGOTE_MAX_SHADOW_MSRS + 1
        ))
    );

    let mut bad_cpl = snap.clone();
    bad_cpl.checkpoint_cpl = 4;
    assert_eq!(
        VtxZygoteSnapshot::decode(&bad_cpl.encode()),
        Err(VtxZygoteSnapshotError::InvalidCheckpointCpl(4))
    );

    // Corrupted inner sub-blob still passes outer CRC if re-encoded, then fails validate_sub_blobs.
    let mut bad_inner = snap;
    bad_inner.virtio_blk_blob[0] ^= 0xFF;
    let dec_inner = VtxZygoteSnapshot::decode(&bad_inner.encode()).expect("outer CRC valid");
    assert!(matches!(
        dec_inner.validate_sub_blobs(),
        Err(VtxZygoteSnapshotError::InvalidVirtioSnapshot(_))
    ));
}

#[test]
fn dual_clone_isolation_verdict_and_100_cycle_snapshot_churn() {
    let mut_a = expected_clone_mutated(VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_CLONE_A_ID);
    let mut_b = expected_clone_mutated(VTX_ZYGOTE_SENTINEL, VTX_ZYGOTE_CLONE_B_ID);
    assert_eq!(mut_a, 0x1B18_0671);
    assert_eq!(mut_b, 0x181B_0572);
    assert_eq!(
        expected_clone_banner(VTX_ZYGOTE_CLONE_A_ID, mut_a),
        "CRANOS_VTX_CLONE_OK=41414141:1b180671\n"
    );
    assert_eq!(
        expected_clone_banner(VTX_ZYGOTE_CLONE_B_ID, mut_b),
        "CRANOS_VTX_CLONE_OK=42424242:181b0572\n"
    );

    let good_a = VtxZygoteCloneOutcome {
        clone_id: VTX_ZYGOTE_CLONE_A_ID,
        vpid: 10,
        done_cpl: 3,
        reported_clone_id: u64::from(VTX_ZYGOTE_CLONE_A_ID),
        reported_mutated: mut_a,
        observed_before: VTX_ZYGOTE_SENTINEL,
        resume_us: 1200,
        exits: 42,
        cow_pages: 7,
        serial_out: expected_clone_banner(VTX_ZYGOTE_CLONE_A_ID, mut_a),
    };
    let good_b = VtxZygoteCloneOutcome {
        clone_id: VTX_ZYGOTE_CLONE_B_ID,
        vpid: 11,
        done_cpl: 3,
        reported_clone_id: u64::from(VTX_ZYGOTE_CLONE_B_ID),
        reported_mutated: mut_b,
        observed_before: VTX_ZYGOTE_SENTINEL,
        resume_us: 1150,
        exits: 42,
        cow_pages: 7,
        serial_out: expected_clone_banner(VTX_ZYGOTE_CLONE_B_ID, mut_b),
    };

    let pass = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        9,
        VTX_ZYGOTE_SENTINEL,
        VTX_ZYGOTE_SENTINEL,
        &good_a,
        &good_b,
    );
    assert!(pass.all_passed);
    assert!(pass.clone_a_ok && pass.clone_b_ok);
    assert!(pass.base_sentinel_preserved);
    assert!(pass.clone_b_observed_base_sentinel);
    assert!(pass.clone_a_isolated_from_b);
    assert!(pass.distinct_vpids);

    // Cross-clone leak (Clone B saw Clone A's mutated value) must fail closed.
    let mut leaked_b = good_b.clone();
    leaked_b.observed_before = mut_a;
    let leaked = VtxZygoteIsolationVerdict::evaluate(
        VTX_ZYGOTE_SENTINEL,
        9,
        mut_a,
        mut_a,
        &good_a,
        &leaked_b,
    );
    assert!(!leaked.all_passed);
    assert!(!leaked.base_sentinel_preserved);
    assert!(!leaked.clone_a_isolated_from_b);

    // Zero CoW pages or wrong CPL or duplicate VPID must fail closed.
    let mut zero_cow_a = good_a.clone();
    zero_cow_a.cow_pages = 0;
    assert!(
        !VtxZygoteIsolationVerdict::evaluate(
            VTX_ZYGOTE_SENTINEL,
            9,
            VTX_ZYGOTE_SENTINEL,
            VTX_ZYGOTE_SENTINEL,
            &zero_cow_a,
            &good_b,
        )
        .all_passed
    );

    let mut dup_vpid_b = good_b.clone();
    dup_vpid_b.vpid = good_a.vpid;
    assert!(
        !VtxZygoteIsolationVerdict::evaluate(
            VTX_ZYGOTE_SENTINEL,
            9,
            VTX_ZYGOTE_SENTINEL,
            VTX_ZYGOTE_SENTINEL,
            &good_a,
            &dup_vpid_b,
        )
        .distinct_vpids
    );

    // 100-cycle encode/decode/validate churn with zero drift.
    let mut snap = sample_zygote_snapshot();
    for cycle in 0u64..100 {
        snap.checkpoint_sentinel = VTX_ZYGOTE_SENTINEL.wrapping_add(cycle);
        snap.pic_uart_ext = VtxPicUartExtState {
            master_icw_total: 3,
            slave_icw_total: 3,
            master_vec_base: 0x20,
            slave_vec_base: 0x28,
            pic_irr: (cycle & 0xFFFF) as u16,
            pic_isr: 0,
            uart_fifo_enabled: (cycle % 2) == 0,
            uart_thr_irq_pending: (cycle % 3) == 0,
        };
        let bytes = snap.encode();
        let back = VtxZygoteSnapshot::decode(&bytes).expect("cycle decode");
        assert_eq!(back, snap);
        back.validate_sub_blobs().expect("cycle nested validate");
    }
}
