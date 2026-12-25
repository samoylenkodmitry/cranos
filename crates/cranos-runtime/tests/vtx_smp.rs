use cranos_runtime::vlapic::{IcrAction, IpiDest};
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
    GuestIrqWindowState, IrqInjectAction, RFLAGS_IF_BIT, decode_mmio_insn,
};
use cranos_runtime::vtx_smp::{
    IcrCommand, IcrTarget, MAX_VTX_VCPUS, VTX_LINUX_USERSPACE_BANNER, VTX_SMP_AP_LONG64_CODE,
    VTX_SMP_AP_REAL16_CODE, VTX_SMP_AP_SIPI_VECTOR, VTX_SMP_BSP_CODE, VTX_SMP_BSP_CODE_GPA,
    VTX_SMP_BSP_IDT_GPA, VTX_SMP_BSP_ISR_CODE, VTX_SMP_BSP_ISR_GPA, VTX_SMP_IPI_VECTOR,
    VTX_SMP_RAM_BYTES, VtxSmpCoordinator, VtxSmpError, VtxSmpSnapshot, VtxSmpSnapshotError,
    VtxVcpuRunState, build_vtx_linux_init_elf, build_vtx_linux_probe_initramfs,
    populate_vtx_smp_probe_ram, smp_probe_bsp_state,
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

#[test]
fn init_sipi_state_transitions_duplicate_sipi_ignore_and_ipi_fanout() {
    assert_eq!(
        VtxSmpCoordinator::new(0).unwrap_err(),
        VtxSmpError::InvalidVcpuCount(0)
    );
    assert_eq!(
        VtxSmpCoordinator::new(MAX_VTX_VCPUS + 1).unwrap_err(),
        VtxSmpError::InvalidVcpuCount(MAX_VTX_VCPUS + 1)
    );

    let mut smp = VtxSmpCoordinator::new(4).expect("4-vCPU cluster");
    assert_eq!(smp.vcpu(0).unwrap().state, VtxVcpuRunState::Running);
    for ap in 1..4u8 {
        assert_eq!(smp.vcpu(ap).unwrap().state, VtxVcpuRunState::WaitForSipi);
    }

    // Invalid APIC IDs and low exception vectors fail closed.
    assert_eq!(
        smp.dispatch_icr(0, IcrTarget::Physical(9), IcrCommand::Init),
        Err(VtxSmpError::InvalidApicId(9))
    );
    assert_eq!(
        smp.dispatch_icr(9, IcrTarget::SelfOnly, IcrCommand::Nmi),
        Err(VtxSmpError::InvalidApicId(9))
    );
    assert_eq!(
        smp.dispatch_icr(
            0,
            IcrTarget::Physical(1),
            IcrCommand::FixedIpi { vector: 0x08 }
        ),
        Err(VtxSmpError::InvalidVector(0x08))
    );

    // INIT + SIPI(0x08) wakes AP 1 at 0x8000; second SIPI is ignored cleanly.
    let init_res = smp
        .dispatch_icr(0, IcrTarget::Physical(1), IcrCommand::Init)
        .unwrap();
    assert_eq!(init_res.reset_vcpus, vec![1]);
    let sipi1 = smp
        .dispatch_icr(
            0,
            IcrTarget::Physical(1),
            IcrCommand::Startup {
                vector: VTX_SMP_AP_SIPI_VECTOR,
            },
        )
        .unwrap();
    assert_eq!(sipi1.woken_vcpus, vec![1]);
    assert_eq!(smp.vcpu(1).unwrap().state, VtxVcpuRunState::Running);
    assert_eq!(smp.vcpu(1).unwrap().startup_gpa, Some(0x8000));

    let sipi2 = smp
        .dispatch_icr(
            0,
            IcrTarget::Physical(1),
            IcrCommand::Startup { vector: 0x09 },
        )
        .unwrap();
    assert!(sipi2.woken_vcpus.is_empty());
    assert_eq!(sipi2.sipis_ignored, 1);
    assert_eq!(smp.vcpu(1).unwrap().startup_gpa, Some(0x8000));

    // Wake AP 2 & AP 3 via AllExcludingSelf SIPI; AP 1 ignores it while AP 2 & AP 3 wake.
    let wake_rest = smp
        .dispatch_icr(
            0,
            IcrTarget::AllExcludingSelf,
            IcrCommand::Startup { vector: 0x0A },
        )
        .unwrap();
    assert_eq!(wake_rest.woken_vcpus, vec![2, 3]);
    assert_eq!(wake_rest.sipis_ignored, 1);

    // Halt BSP (0), then AP 1 sends Fixed IPI 0x61 back to BSP -> wakes BSP and queues 0x61!
    smp.mark_halted(0).unwrap();
    assert_eq!(smp.vcpu(0).unwrap().state, VtxVcpuRunState::Halted);
    let ipi_back = smp
        .dispatch_vlapic_icr(
            1,
            IcrAction::Fixed {
                dest: IpiDest::Physical(0),
                vector: VTX_SMP_IPI_VECTOR,
            },
        )
        .unwrap();
    assert_eq!(ipi_back.ipis_queued, 1);
    assert_eq!(smp.vcpu(0).unwrap().state, VtxVcpuRunState::Running);

    let ready = GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: 0,
        activity_state: 0,
    };
    match smp.vcpu_mut(0).unwrap().injector.next_action(ready) {
        IrqInjectAction::Inject { info, .. } => assert_eq!(info.vector, VTX_SMP_IPI_VECTOR),
        other => panic!("expected BSP fixed IPI 0x61, got {other:?}"),
    }

    // AllIncludingSelf and SelfOnly fan-out counts.
    let all = smp
        .dispatch_icr(
            0,
            IcrTarget::AllIncludingSelf,
            IcrCommand::FixedIpi { vector: 0x70 },
        )
        .unwrap();
    assert_eq!(all.targets_hit, 4);
    assert_eq!(all.ipis_queued, 4);

    let self_only = smp
        .dispatch_icr(2, IcrTarget::SelfOnly, IcrCommand::Nmi)
        .unwrap();
    assert_eq!(self_only.targets_hit, 1);
    assert_eq!(self_only.ipis_queued, 1);
    assert!(smp.vcpu(2).unwrap().injector.pending_nmi());
}

#[test]
fn smp_snapshot_crnvtxm1_roundtrips_detects_tamper_and_survives_100_resets() {
    let mut smp = VtxSmpCoordinator::new(3).unwrap();
    smp.set_vpid(0, 10).unwrap();
    smp.set_vpid(1, 11).unwrap();
    smp.set_vpid(2, 12).unwrap();
    smp.dispatch_icr(0, IcrTarget::Physical(1), IcrCommand::Init)
        .unwrap();
    smp.dispatch_icr(
        0,
        IcrTarget::Physical(1),
        IcrCommand::Startup { vector: 0x08 },
    )
    .unwrap();
    smp.dispatch_icr(
        1,
        IcrTarget::Physical(0),
        IcrCommand::FixedIpi { vector: 0x61 },
    )
    .unwrap();

    let snap = smp.capture_snapshot();
    let encoded = snap.encode();
    assert_eq!(&encoded[0..8], b"CRNVTXM1");
    let decoded = VtxSmpSnapshot::decode(&encoded).expect("valid CRNVTXM1 snapshot");
    assert_eq!(decoded, snap);

    let mut tampered = encoded.clone();
    tampered[18] ^= 0x40;
    assert!(matches!(
        VtxSmpSnapshot::decode(&tampered),
        Err(VtxSmpSnapshotError::ChecksumMismatch { .. })
    ));
    assert_eq!(
        VtxSmpSnapshot::decode(&encoded[..12]),
        Err(VtxSmpSnapshotError::TooShort)
    );

    let mut restored = VtxSmpCoordinator::new(1).unwrap();
    restored
        .restore_snapshot(&decoded)
        .expect("restore SMP snapshot");
    assert_eq!(restored.capture_snapshot(), snap);

    // 100-cycle SMP reset churn leaves zero leaked AP state or pending IPIs.
    for _ in 0..100 {
        smp.dispatch_icr(
            0,
            IcrTarget::AllExcludingSelf,
            IcrCommand::Startup { vector: 0x08 },
        )
        .unwrap();
        smp.dispatch_icr(
            1,
            IcrTarget::AllIncludingSelf,
            IcrCommand::FixedIpi { vector: 0x61 },
        )
        .unwrap();
        smp.reset();
        assert_eq!(smp.vcpu(0).unwrap().state, VtxVcpuRunState::Running);
        assert_eq!(smp.vcpu(1).unwrap().state, VtxVcpuRunState::WaitForSipi);
        assert_eq!(smp.vcpu(2).unwrap().state, VtxVcpuRunState::WaitForSipi);
        assert!(!smp.vcpu(0).unwrap().injector.has_pending());
        assert_eq!(smp.stats().total_sipis, 0);
        assert_eq!(smp.stats().total_fixed_ipis, 0);
    }
}

#[test]
fn smp_probe_ram_trampoline_guest_states_and_linux_initramfs_are_valid() {
    let caps = sample_caps();
    let bsp = smp_probe_bsp_state(&caps).expect("valid BSP VMCS state");
    assert_eq!(bsp.rip, VTX_SMP_BSP_CODE_GPA);
    assert_eq!(bsp.idtr_base, VTX_SMP_BSP_IDT_GPA);

    let ap = VtxSmpCoordinator::ap_startup_guest_state(&caps, VTX_SMP_AP_SIPI_VECTOR)
        .expect("valid AP Unrestricted Guest SIPI state");
    assert_eq!(ap.cs.selector, 0x0800);
    assert_eq!(ap.cs.base, 0x8000);
    assert_eq!(ap.rip, 0);

    // Real-mode AP trampoline must fit cleanly before 64-bit continuation at 0x8040.
    assert!(VTX_SMP_AP_REAL16_CODE.len() <= 0x40);

    let mut ram = vec![0u8; VTX_SMP_RAM_BYTES];
    populate_vtx_smp_probe_ram(&mut ram).expect("populate SMP probe RAM");

    // Verify BSP IDT gate 0x61 points at VTX_SMP_BSP_ISR_GPA.
    let gate_off = (VTX_SMP_BSP_IDT_GPA as usize) + usize::from(VTX_SMP_IPI_VECTOR) * 16;
    let lo = u64::from(u16::from_le_bytes([ram[gate_off], ram[gate_off + 1]]));
    let mid = u64::from(u16::from_le_bytes([ram[gate_off + 6], ram[gate_off + 7]]));
    let hi = u64::from(u32::from_le_bytes([
        ram[gate_off + 8],
        ram[gate_off + 9],
        ram[gate_off + 10],
        ram[gate_off + 11],
    ]));
    assert_eq!(lo | (mid << 16) | (hi << 32), VTX_SMP_BSP_ISR_GPA);

    // Decode all embedded LAPIC MMIO writes in BSP code, BSP ISR, and AP 64-bit code.
    let bsp_svr = decode_mmio_insn(&VTX_SMP_BSP_CODE[23..]).expect("BSP SVR write");
    assert!(bsp_svr.is_write && bsp_svr.imm == Some(0x1FF) && bsp_svr.insn_len == 10);
    let bsp_icr_hi = decode_mmio_insn(&VTX_SMP_BSP_CODE[33..]).expect("BSP ICR_HI write");
    assert!(
        bsp_icr_hi.is_write && bsp_icr_hi.imm == Some(0x0100_0000) && bsp_icr_hi.insn_len == 10
    );
    let bsp_init = decode_mmio_insn(&VTX_SMP_BSP_CODE[43..]).expect("BSP INIT write");
    assert!(bsp_init.is_write && bsp_init.imm == Some(0x4500) && bsp_init.insn_len == 10);
    let bsp_sipi = decode_mmio_insn(&VTX_SMP_BSP_CODE[53..]).expect("BSP SIPI write");
    assert!(bsp_sipi.is_write && bsp_sipi.imm == Some(0x4608) && bsp_sipi.insn_len == 10);

    let bsp_eoi = decode_mmio_insn(&VTX_SMP_BSP_ISR_CODE[14..]).expect("BSP ISR EOI");
    assert!(bsp_eoi.is_write && bsp_eoi.imm == Some(0) && bsp_eoi.insn_len == 6);

    let ap_icr_hi = decode_mmio_insn(&VTX_SMP_AP_LONG64_CODE[55..]).expect("AP ICR_HI write");
    assert!(ap_icr_hi.is_write && ap_icr_hi.imm == Some(0) && ap_icr_hi.insn_len == 10);
    let ap_ipi = decode_mmio_insn(&VTX_SMP_AP_LONG64_CODE[65..]).expect("AP IPI 0x61 write");
    assert!(ap_ipi.is_write && ap_ipi.imm == Some(0x4061) && ap_ipi.insn_len == 10);

    // Validate static x86-64 Linux /init ELF and newc CPIO initramfs structure.
    let elf = build_vtx_linux_init_elf();
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert_eq!(elf[4], 2); // 64-bit
    assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 62); // EM_X86_64
    assert!(
        elf.windows(VTX_LINUX_USERSPACE_BANNER.len())
            .any(|w| w == VTX_LINUX_USERSPACE_BANNER.as_bytes())
    );

    let cpio = build_vtx_linux_probe_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
    assert_eq!(cpio.len() % 4, 0);
    assert!(cpio.windows(10).any(|w| w == b"TRAILER!!!"));
    assert!(cpio.windows(11).any(|w| w == b"dev/console"));
}
