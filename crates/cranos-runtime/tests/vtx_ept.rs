use cranos_runtime::npt_plan::{MAX_PHYS_ADDR, NptMemoryType, NptPageSize, NptSpan, PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::*;

fn realistic_intel_alder_lake_msrs() -> VmxMsrSnapshot {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        // rev=4, size=4096, WB=6 (bits 53:50), TRUE_CTLS=1 (bit 55)
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(
            0x0401_E172,
            0xFFF9_FFFE,
        ),
        procbased_ctls2: ctl(
            0x0000_0000,
            PROC2_VIRTUALIZE_APIC_ACCESSES
                | PROC2_ENABLE_EPT
                | PROC2_DESCRIPTOR_TABLE_EXITING
                | PROC2_ENABLE_RDTSCP
                | PROC2_VIRTUALIZE_X2APIC_MODE
                | PROC2_ENABLE_VPID
                | PROC2_WBINVD_EXITING
                | PROC2_UNRESTRICTED_GUEST
                | PROC2_ENABLE_INVPCID
                | PROC2_ENABLE_XSAVES,
        ),
        exit_ctls: ctl(
            0x0003_6DFF,
            0x007F_FFFF,
        ),
        entry_ctls: ctl(
            0x0000_11FF,
            0x0000_FFFF,
        ),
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
            | EPT_CAP_INVVPID_INDIVIDUAL_ADDR
            | EPT_CAP_INVVPID_SINGLE_CONTEXT
            | EPT_CAP_INVVPID_ALL_CONTEXT
            | EPT_CAP_INVVPID_SINGLE_RETAIN_GLOBALS,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: 0xFFFF_FFFF,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: 0x0037_FFFF,
    }
}

#[test]
fn parses_valid_intel_vmx_capabilities_and_plans_vmcs_controls() {
    let msrs = realistic_intel_alder_lake_msrs();
    let caps = VmxCapabilities::from_msrs(msrs).expect("valid Alder Lake VT-x/EPT caps");
    assert_eq!(caps.vmcs_revision_id, 4);
    assert_eq!(caps.vmcs_region_bytes, 4096);
    assert!(caps.true_controls);
    assert!(caps.ept_supported);
    assert!(caps.unrestricted_guest);
    assert!(caps.ept_4level_walk);
    assert!(caps.ept_wb);
    assert!(caps.ept_2m_pages);
    assert!(caps.can_use_vpid());
    assert!(format_caps_summary(&caps).contains("ept=true"));

    let eptp = build_eptp(0x0020_0000, EptMemoryType::WriteBack, true).unwrap();
    let layout64 = VmcsGuestLayout::plan(
        &caps,
        VmcsPlanParams {
            guest_mode: GuestMode::LongMode64,
            ept_pointer: eptp,
            requested_vpid: 1,
            use_io_bitmaps: true,
            use_msr_bitmaps: true,
            host_cr0: 0x8005_0033,
            host_cr4: 0x0000_0620,
            guest_cr0: 0x8000_0033,
            guest_cr4: 0x0000_0020,
        },
    )
    .expect("valid 64-bit guest VMCS layout");

    assert_ne!(layout64.pin_based & PIN_EXTERNAL_INT_EXITING, 0);
    assert_eq!(layout64.pin_based & 0x16, 0x16);
    assert_ne!(layout64.proc_based & PROC_ACTIVATE_SECONDARY_CONTROLS, 0);
    assert_ne!(layout64.proc_based & PROC_USE_IO_BITMAPS, 0);
    assert_eq!(layout64.proc_based & PROC_UNCONDITIONAL_IO_EXITING, 0);
    assert_ne!(layout64.proc_based & PROC_USE_MSR_BITMAPS, 0);
    assert_ne!(layout64.proc_based2 & PROC2_ENABLE_EPT, 0);
    assert_ne!(layout64.proc_based2 & PROC2_UNRESTRICTED_GUEST, 0);
    assert_ne!(layout64.proc_based2 & PROC2_ENABLE_VPID, 0);
    assert_eq!(layout64.vpid, 1);
    assert_ne!(layout64.vm_exit & EXIT_HOST_ADDRESS_SPACE_SIZE, 0);
    assert_ne!(layout64.vm_entry & ENTRY_IA32E_MODE_GUEST, 0);
    assert_ne!(layout64.host_cr4 & CR4_VMXE, 0);

    // Unrestricted real-mode guest clears IA-32e guest entry bit and allows CR0.PE=0, PG=0.
    let layout16 = VmcsGuestLayout::plan(
        &caps,
        VmcsPlanParams {
            guest_mode: GuestMode::UnrestrictedBoot,
            ept_pointer: eptp,
            requested_vpid: 0,
            use_io_bitmaps: false,
            use_msr_bitmaps: false,
            host_cr0: 0x8005_0033,
            host_cr4: 0x0000_0620,
            guest_cr0: 0x0000_0010, // PE=0, PG=0
            guest_cr4: 0,
        },
    )
    .expect("valid real-mode guest VMCS layout");

    assert_eq!(layout16.vm_entry & ENTRY_IA32E_MODE_GUEST, 0);
    assert_ne!(layout16.proc_based & PROC_UNCONDITIONAL_IO_EXITING, 0);
    assert_eq!(layout16.proc_based & PROC_USE_IO_BITMAPS, 0);
    assert_eq!(layout16.vpid, 0);
    assert_eq!(layout16.guest_cr0 & (CR0_PE | CR0_PG), 0);
    assert_ne!(layout16.guest_cr0 & CR0_NE, 0);

    // LongMode64 always enforces CR0.PE=1 and CR0.PG=1 even if caller supplies 0.
    let layout64_zero_cr0 = VmcsGuestLayout::plan(
        &caps,
        VmcsPlanParams {
            guest_mode: GuestMode::LongMode64,
            ept_pointer: eptp,
            requested_vpid: 0,
            use_io_bitmaps: false,
            use_msr_bitmaps: false,
            host_cr0: 0x8005_0033,
            host_cr4: 0x0000_0620,
            guest_cr0: 0,
            guest_cr4: 0,
        },
    )
    .expect("LongMode64 adjusts guest CR0 to enable PE+PG");
    assert_eq!(layout64_zero_cr0.guest_cr0 & (CR0_PE | CR0_PG), CR0_PE | CR0_PG);

    // Malformed / null EPTP fails closed in VMCS planner.
    assert_eq!(
        VmcsGuestLayout::plan(
            &caps,
            VmcsPlanParams {
                guest_mode: GuestMode::LongMode64,
                ept_pointer: 0,
                requested_vpid: 1,
                use_io_bitmaps: false,
                use_msr_bitmaps: false,
                host_cr0: 0x8005_0033,
                host_cr4: 0x0000_0620,
                guest_cr0: 0x8000_0033,
                guest_cr4: 0x0000_0020,
            },
        ),
        Err(VtxSupportError::InvalidEptPointer)
    );
}

#[test]
fn control_msr_masking_and_mandatory_bit_rejection() {
    // allowed_0 = bit 1 & bit 4 mandatory-1; allowed_1 = bits 0..8 allowed-1 (bit 9 mandatory-0)
    let raw = (0x0000_01FF_u64 << 32) | 0x0000_0012_u64;

    // Optional desired bit 12 is silently masked off because allowed_1[12] == 0; mandatory-1 bits 1 & 4 are forced on.
    let ok = adjust_vmx_controls(VmxControlKind::PinBased, raw, (1 << 0) | (1 << 12), 1 << 0, 1 << 2)
        .expect("allowed constraints succeed");
    assert_eq!(ok, 0x0000_0013);

    // Requiring bit 9 = 1 fails closed because allowed_1[9] == 0.
    assert!(matches!(
        adjust_vmx_controls(VmxControlKind::PinBased, raw, 0, 1 << 9, 0),
        Err(VtxSupportError::ControlConstraintViolation { kind: VmxControlKind::PinBased, .. })
    ));

    // Requiring bit 4 = 0 fails closed because allowed_0[4] == 1.
    assert!(matches!(
        adjust_vmx_controls(VmxControlKind::PinBased, raw, 0, 0, 1 << 4),
        Err(VtxSupportError::ControlConstraintViolation { kind: VmxControlKind::PinBased, .. })
    ));

    // Contradictory required_1 & required_0 fails closed.
    assert!(matches!(
        adjust_vmx_controls(VmxControlKind::ProcBased, raw, 0, 1 << 0, 1 << 0),
        Err(VtxSupportError::ControlConstraintViolation { .. })
    ));
}

#[test]
fn rejects_disabled_or_incomplete_vtx_ept_capabilities() {
    let base = realistic_intel_alder_lake_msrs();

    let mut locked_off = base;
    locked_off.feature_control = FEATURE_CONTROL_LOCK;
    assert_eq!(VmxCapabilities::from_msrs(locked_off), Err(VtxSupportError::DisabledByFirmware));

    let mut unlocked_off = base;
    unlocked_off.feature_control = 0;
    assert_eq!(
        VmxCapabilities::from_msrs(unlocked_off),
        Err(VtxSupportError::FeatureControlUnlockedDisabled)
    );

    let mut uc_vmcs = base;
    uc_vmcs.vmx_basic &= !(0xFu64 << 50);
    assert_eq!(
        VmxCapabilities::from_msrs(uc_vmcs),
        Err(VtxSupportError::UnsupportedVmcsMemoryType(0))
    );

    let mut no_ept = base;
    no_ept.procbased_ctls2 &= !(u64::from(PROC2_ENABLE_EPT) << 32);
    assert_eq!(VmxCapabilities::from_msrs(no_ept), Err(VtxSupportError::MissingEpt));

    let mut no_ug = base;
    no_ug.procbased_ctls2 &= !(u64::from(PROC2_UNRESTRICTED_GUEST) << 32);
    assert_eq!(
        VmxCapabilities::from_msrs(no_ug),
        Err(VtxSupportError::MissingUnrestrictedGuest)
    );

    let mut no_4level = base;
    no_4level.ept_vpid_cap &= !EPT_CAP_PAGE_WALK_4;
    assert_eq!(
        VmxCapabilities::from_msrs(no_4level),
        Err(VtxSupportError::MissingEpt4LevelWalk)
    );

    let mut no_wb = base;
    no_wb.ept_vpid_cap &= !EPT_CAP_MEMORY_TYPE_WB;
    assert_eq!(VmxCapabilities::from_msrs(no_wb), Err(VtxSupportError::MissingEptWriteBack));

    let mut no_invept = base;
    no_invept.ept_vpid_cap &= !EPT_CAP_INVEPT;
    assert_eq!(VmxCapabilities::from_msrs(no_invept), Err(VtxSupportError::MissingInvept));
}

#[test]
fn fixed_cr0_and_cr4_enforcement_for_host_and_guest() {
    let fixed0 = CR0_PE | CR0_NE | CR0_PG;
    let fixed1 = 0xFFFF_FFFF;

    // Host/VMXON CR0 forces PE, NE, PG = 1 and clears bits disallowed by fixed1.
    let host_cr0 = adjust_vmx_fixed_cr(0x1_0000_0000, fixed0, fixed1);
    assert_eq!(host_cr0, fixed0);
    assert!(validate_vmx_fixed_cr(host_cr0, fixed0, fixed1));
    assert!(!validate_vmx_fixed_cr(0x0000_0010, fixed0, fixed1));
    assert!(!validate_vmx_fixed_cr(fixed0 | (1u64 << 32), fixed0, fixed1));

    // Host CR4 forces VMXE = 1 and masks reserved bits.
    let cr4_f0 = CR4_VMXE;
    let cr4_f1 = 0x0037_FFFF;
    let host_cr4 = adjust_vmx_fixed_cr(0x0000_0620 | (1 << 25), cr4_f0, cr4_f1);
    assert_eq!(host_cr4, 0x0000_0620 | CR4_VMXE);
    assert!(validate_vmx_fixed_cr(host_cr4, cr4_f0, cr4_f1));

    // Guest CR0 under Unrestricted Guest allows PE=0, PG=0 while preserving fixed NE=1.
    let g_real = adjust_guest_cr0(0, fixed0, fixed1, true).unwrap();
    assert_eq!(g_real, CR0_NE);
    // Without Unrestricted Guest, PE and PG are forced on.
    let g_restricted = adjust_guest_cr0(0, fixed0, fixed1, false).unwrap();
    assert_eq!(g_restricted, fixed0);
    // PG=1 without PE=1 is always architecturally illegal.
    assert_eq!(
        adjust_guest_cr0(CR0_PG, fixed0, fixed1, true),
        Err(VtxSupportError::InvalidControlRegister)
    );
}

#[test]
fn encodes_ept_4k_2m_entries_eptp_and_rejects_invalid_ranges() {
    // EPTP encoding: 4-level walk (bits 5:3 = 3), WB (bits 2:0 = 6), optional A/D (bit 6).
    let eptp_wb = build_eptp(0x0010_0000, EptMemoryType::WriteBack, false).unwrap();
    assert_eq!(eptp_wb, 0x0010_0000 | (3 << 3) | 6);
    let eptp_ad = build_eptp(0x0010_0000, EptMemoryType::WriteBack, true).unwrap();
    assert_eq!(eptp_ad, 0x0010_0000 | (1 << 6) | (3 << 3) | 6);
    assert_eq!(build_eptp(0, EptMemoryType::WriteBack, false), Err(EptError::MisalignedAddress));
    assert_eq!(build_eptp(0x1001, EptMemoryType::WriteBack, false), Err(EptError::MisalignedAddress));
    assert_eq!(
        build_eptp(MAX_PHYS_ADDR, EptMemoryType::WriteBack, false),
        Err(EptError::HostAddressOutOfRange)
    );
    assert_eq!(
        build_eptp(0x1000, EptMemoryType::WriteCombining, false),
        Err(EptError::InvalidEptpMemoryType)
    );

    // Mixed range: unaligned head (4 KiB), aligned interior (2 MiB), unaligned tail (4 KiB).
    let head_gpa = PAGE_2M - PAGE_4K;
    let head_hpa = 0x1000_0000 - PAGE_4K;
    let total_size = PAGE_4K + 2 * PAGE_2M + 2 * PAGE_4K;
    let plan = EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: head_gpa,
            host_hpa: head_hpa,
            size: total_size,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: true,
        }],
        true,
        false,
    )
    .expect("valid mixed EPT plan");

    assert_eq!(plan.mapped_bytes(), total_size);
    assert_eq!(plan.spans().len(), 3);
    assert_eq!(plan.spans()[0].page_size, EptPageSize::Page4K);
    assert_eq!(plan.spans()[0].page_count, 1);
    assert_eq!(plan.spans()[1].page_size, EptPageSize::Page2M);
    assert_eq!(plan.spans()[1].page_count, 2);
    assert_eq!(plan.spans()[2].page_size, EptPageSize::Page4K);
    assert_eq!(plan.spans()[2].page_count, 2);

    let leaves = build_ept_entries(plan.spans()).unwrap();
    assert_eq!(leaves.len(), 1 + 2 + 2);
    // 4 KiB head leaf: RWX (0x7) | WB (6 << 3) | IPAT (1 << 6), PS=0.
    assert_eq!(leaves[0].entry, head_hpa | 0x7 | (6 << 3) | (1 << 6));
    // 2 MiB interior leaf: RWX (0x7) | WB (6 << 3) | IPAT (1 << 6) | PS (1 << 7).
    assert_eq!(leaves[1].entry, 0x1000_0000 | 0x7 | (6 << 3) | (1 << 6) | (1 << 7));
    assert_eq!(leaves[2].entry, (0x1000_0000 + PAGE_2M) | 0x7 | (6 << 3) | (1 << 6) | (1 << 7));

    // Converting CranOS NptSpan (WC/UC/WB + RO) maps cleanly to EPT entries.
    let npt_spans = [
        NptSpan {
            guest_gpa: 0x0000_0000,
            host_hpa: 0x2000_0000,
            page_size: NptPageSize::Page2M,
            page_count: 1,
            memory_type: NptMemoryType::WriteBack,
            writable: true,
        },
        NptSpan {
            guest_gpa: 0xE000_0000,
            host_hpa: 0xF000_0000,
            page_size: NptPageSize::Page4K,
            page_count: 2,
            memory_type: NptMemoryType::WriteCombining,
            writable: true,
        },
        NptSpan {
            guest_gpa: 0xE001_0000,
            host_hpa: 0xF001_0000,
            page_size: NptPageSize::Page4K,
            page_count: 1,
            memory_type: NptMemoryType::Uncached,
            writable: false,
        },
    ];
    let ept_from_npt = EptPlan::from_npt_spans(&npt_spans, true).unwrap();
    let ept_leaves = build_ept_entries(ept_from_npt.spans()).unwrap();
    assert_eq!(ept_leaves[0].entry, 0x2000_0000 | 0x7 | (6 << 3) | (1 << 7));
    assert_eq!(ept_leaves[1].entry, 0xF000_0000 | 0x7 | (1 << 3));
    assert_eq!(ept_leaves[3].entry, 0xF001_0000 | 0x5); // RX (no W), UC (0 << 3)
    assert_eq!(
        EptPlan::from_npt_spans(&npt_spans, false),
        Err(EptError::HugePage2MUnsupported)
    );
    assert_eq!(
        EptPlan::from_npt_spans(
            &[NptSpan { guest_gpa: PAGE_4K, ..npt_spans[0] }],
            true,
        ),
        Err(EptError::MisalignedAddress)
    );

    // Overlap, alignment, 48-bit GPA, 52-bit HPA, and invalid permissions fail closed.
    let valid_req = EptRangeRequest {
        guest_gpa: 0x1000,
        host_hpa: 0x2000,
        size: 0x2000,
        memory_type: EptMemoryType::WriteBack,
        permissions: EptPermissions::RWX,
        ignore_pat: false,
    };
    assert_eq!(
        EptPlan::from_ranges(&[valid_req, valid_req], true, false),
        Err(EptError::OverlappingGuestRange)
    );
    assert_eq!(
        EptPlan::from_ranges(&[EptRangeRequest { guest_gpa: 0x1234, ..valid_req }], true, false),
        Err(EptError::MisalignedAddress)
    );
    assert_eq!(
        EptPlan::from_ranges(&[EptRangeRequest { size: 0, ..valid_req }], true, false),
        Err(EptError::ZeroLength)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest { guest_gpa: MAX_EPT_4LEVEL_GPA, ..valid_req }],
            true,
            false,
        ),
        Err(EptError::GuestAddressOutOfRange)
    );
    assert_eq!(
        EptPlan::from_ranges(&[EptRangeRequest { host_hpa: MAX_PHYS_ADDR, ..valid_req }], true, false),
        Err(EptError::HostAddressOutOfRange)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest {
                permissions: EptPermissions { read: false, write: true, execute: false },
                ..valid_req
            }],
            true,
            true,
        ),
        Err(EptError::WriteWithoutRead)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest { permissions: EptPermissions::XO, ..valid_req }],
            true,
            false,
        ),
        Err(EptError::ExecuteOnlyUnsupported)
    );
    assert!(
        EptPlan::from_ranges(
            &[EptRangeRequest { permissions: EptPermissions::XO, ..valid_req }],
            true,
            true,
        )
        .is_ok()
    );

    // Non-leaf EPT entry sets RWX only and rejects misaligned / >= 52-bit addresses.
    assert_eq!(encode_ept_table_entry(0x0040_0000).unwrap(), 0x0040_0007);
    assert_eq!(encode_ept_table_entry(0x0040_0001), Err(EptError::MisalignedAddress));
    assert_eq!(encode_ept_table_entry(MAX_PHYS_ADDR), Err(EptError::HostAddressOutOfRange));
}

#[test]
fn decodes_vmx_exit_reasons_and_ept_violation_qualifications() {
    let ept_v = VmxExitReason::decode_raw(48);
    assert_eq!(ept_v.reason, VmxExitReason::EptViolation);
    assert_eq!(ept_v.basic_code, 48);
    assert!(!ept_v.vm_entry_failure);

    let entry_fail = VmxExitReason::decode_raw((1u32 << 31) | 33);
    assert_eq!(entry_fail.reason, VmxExitReason::VmEntryFailureGuestState);
    assert!(entry_fail.vm_entry_failure);

    assert_eq!(VmxExitReason::decode_raw(10).reason, VmxExitReason::Cpuid);
    assert_eq!(VmxExitReason::decode_raw(12).reason, VmxExitReason::Hlt);
    assert_eq!(VmxExitReason::decode_raw(18).reason, VmxExitReason::Vmcall);
    assert_eq!(VmxExitReason::decode_raw(30).reason, VmxExitReason::IoInstruction);
    assert_eq!(VmxExitReason::decode_raw(31).reason, VmxExitReason::Rdmsr);
    assert_eq!(VmxExitReason::decode_raw(32).reason, VmxExitReason::Wrmsr);
    assert_eq!(VmxExitReason::decode_raw(49).reason, VmxExitReason::EptMisconfiguration);
    assert_eq!(VmxExitReason::decode_raw(55).reason, VmxExitReason::Xsetbv);
    assert_eq!(VmxExitReason::decode_raw(999).reason, VmxExitReason::Unknown(999));

    // Demand-fault EPT violation: guest read to unmapped GPA during final translation.
    let np = EptViolationInfo::from_qualification((1 << 0) | (1 << 7) | (1 << 8));
    assert!(np.read && !np.write && !np.execute);
    assert!(np.is_not_present());
    assert!(!np.is_write_protect());
    assert!(np.guest_linear_valid && np.final_translation);

    // CoW write-protect EPT violation: guest write to present R+X (not W) page.
    let cow = EptViolationInfo::from_qualification((1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8));
    assert!(cow.write && cow.gpa_readable && !cow.gpa_writable && cow.gpa_executable);
    assert!(!cow.is_not_present());
    assert!(cow.is_write_protect());
}
