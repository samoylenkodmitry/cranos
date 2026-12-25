use cranos_runtime::npt_plan::{
    MAX_PHYS_ADDR, NptMemoryType, NptPageSize, NptSpan, PAGE_2M, PAGE_4K,
};
use cranos_runtime::vtx_ept::*;

fn realistic_intel_alder_lake_msrs() -> VmxMsrSnapshot {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        // rev=4, size=4096, WB=6 (bits 53:50), TRUE_CTLS=1 (bit 55)
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(0x0401_E172, 0xFFF9_FFFE),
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
    assert_eq!(
        layout64_zero_cr0.guest_cr0 & (CR0_PE | CR0_PG),
        CR0_PE | CR0_PG
    );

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
    let ok = adjust_vmx_controls(
        VmxControlKind::PinBased,
        raw,
        (1 << 0) | (1 << 12),
        1 << 0,
        1 << 2,
    )
    .expect("allowed constraints succeed");
    assert_eq!(ok, 0x0000_0013);

    // Requiring bit 9 = 1 fails closed because allowed_1[9] == 0.
    assert!(matches!(
        adjust_vmx_controls(VmxControlKind::PinBased, raw, 0, 1 << 9, 0),
        Err(VtxSupportError::ControlConstraintViolation {
            kind: VmxControlKind::PinBased,
            ..
        })
    ));

    // Requiring bit 4 = 0 fails closed because allowed_0[4] == 1.
    assert!(matches!(
        adjust_vmx_controls(VmxControlKind::PinBased, raw, 0, 0, 1 << 4),
        Err(VtxSupportError::ControlConstraintViolation {
            kind: VmxControlKind::PinBased,
            ..
        })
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
    assert_eq!(
        VmxCapabilities::from_msrs(locked_off),
        Err(VtxSupportError::DisabledByFirmware)
    );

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
    assert_eq!(
        VmxCapabilities::from_msrs(no_ept),
        Err(VtxSupportError::MissingEpt)
    );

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
    assert_eq!(
        VmxCapabilities::from_msrs(no_wb),
        Err(VtxSupportError::MissingEptWriteBack)
    );

    let mut no_invept = base;
    no_invept.ept_vpid_cap &= !EPT_CAP_INVEPT;
    assert_eq!(
        VmxCapabilities::from_msrs(no_invept),
        Err(VtxSupportError::MissingInvept)
    );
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
    assert!(!validate_vmx_fixed_cr(
        fixed0 | (1u64 << 32),
        fixed0,
        fixed1
    ));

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
    assert_eq!(
        build_eptp(0, EptMemoryType::WriteBack, false),
        Err(EptError::MisalignedAddress)
    );
    assert_eq!(
        build_eptp(0x1001, EptMemoryType::WriteBack, false),
        Err(EptError::MisalignedAddress)
    );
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
    assert_eq!(
        leaves[1].entry,
        0x1000_0000 | 0x7 | (6 << 3) | (1 << 6) | (1 << 7)
    );
    assert_eq!(
        leaves[2].entry,
        (0x1000_0000 + PAGE_2M) | 0x7 | (6 << 3) | (1 << 6) | (1 << 7)
    );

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
            &[NptSpan {
                guest_gpa: PAGE_4K,
                ..npt_spans[0]
            }],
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
        EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: 0x1234,
                ..valid_req
            }],
            true,
            false
        ),
        Err(EptError::MisalignedAddress)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest {
                size: 0,
                ..valid_req
            }],
            true,
            false
        ),
        Err(EptError::ZeroLength)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: MAX_EPT_4LEVEL_GPA,
                ..valid_req
            }],
            true,
            false,
        ),
        Err(EptError::GuestAddressOutOfRange)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest {
                host_hpa: MAX_PHYS_ADDR,
                ..valid_req
            }],
            true,
            false
        ),
        Err(EptError::HostAddressOutOfRange)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest {
                permissions: EptPermissions {
                    read: false,
                    write: true,
                    execute: false
                },
                ..valid_req
            }],
            true,
            true,
        ),
        Err(EptError::WriteWithoutRead)
    );
    assert_eq!(
        EptPlan::from_ranges(
            &[EptRangeRequest {
                permissions: EptPermissions::XO,
                ..valid_req
            }],
            true,
            false,
        ),
        Err(EptError::ExecuteOnlyUnsupported)
    );
    assert!(
        EptPlan::from_ranges(
            &[EptRangeRequest {
                permissions: EptPermissions::XO,
                ..valid_req
            }],
            true,
            true,
        )
        .is_ok()
    );

    // Non-leaf EPT entry sets RWX only and rejects misaligned / >= 52-bit addresses.
    assert_eq!(encode_ept_table_entry(0x0040_0000).unwrap(), 0x0040_0007);
    assert_eq!(
        encode_ept_table_entry(0x0040_0001),
        Err(EptError::MisalignedAddress)
    );
    assert_eq!(
        encode_ept_table_entry(MAX_PHYS_ADDR),
        Err(EptError::HostAddressOutOfRange)
    );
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
    assert_eq!(
        VmxExitReason::decode_raw(30).reason,
        VmxExitReason::IoInstruction
    );
    assert_eq!(VmxExitReason::decode_raw(31).reason, VmxExitReason::Rdmsr);
    assert_eq!(VmxExitReason::decode_raw(32).reason, VmxExitReason::Wrmsr);
    assert_eq!(
        VmxExitReason::decode_raw(49).reason,
        VmxExitReason::EptMisconfiguration
    );
    assert_eq!(VmxExitReason::decode_raw(55).reason, VmxExitReason::Xsetbv);
    assert_eq!(
        VmxExitReason::decode_raw(999).reason,
        VmxExitReason::Unknown(999)
    );

    // Demand-fault EPT violation: guest read to unmapped GPA during final translation.
    let np = EptViolationInfo::from_qualification((1 << 0) | (1 << 7) | (1 << 8));
    assert!(np.read && !np.write && !np.execute);
    assert!(np.is_not_present());
    assert!(!np.is_write_protect());
    assert!(np.guest_linear_valid && np.final_translation);

    // CoW write-protect EPT violation: guest write to present R+X (not W) page.
    let cow =
        EptViolationInfo::from_qualification((1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 8));
    assert!(cow.write && cow.gpa_readable && !cow.gpa_writable && cow.gpa_executable);
    assert!(!cow.is_not_present());
    assert!(cow.is_write_protect());
}

fn valid_host_state(caps: &VmxCapabilities) -> VmcsHostState {
    VmcsHostState {
        es_selector: 0x10,
        cs_selector: 0x08,
        ss_selector: 0x10,
        ds_selector: 0x10,
        fs_selector: 0x00,
        gs_selector: 0x00,
        tr_selector: 0x18,
        cr0: adjust_vmx_fixed_cr(0x8005_0033, caps.cr0_fixed0, caps.cr0_fixed1),
        cr3: 0x0040_0000,
        cr4: adjust_vmx_fixed_cr(0x0000_0620 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1),
        fs_base: 0x0000_0000_0200_1000,
        gs_base: 0,
        tr_base: 0xFFFF_FFFF_8010_0000,
        gdtr_base: 0xFFFF_FFFF_8010_1000,
        idtr_base: 0xFFFF_FFFF_8010_2000,
        sysenter_cs: 0,
        sysenter_esp: 0,
        sysenter_eip: 0,
        ia32_pat: DEFAULT_GUEST_PAT,
        ia32_efer: EFER_LME | EFER_LMA | EFER_NXE,
        rsp: 0xFFFF_FFFF_8020_0000,
        rip: 0xFFFF_FFFF_8000_1234,
    }
}

#[test]
fn validates_vmcs_host_and_guest_state_and_emits_field_writes() {
    let caps = VmxCapabilities::from_msrs(realistic_intel_alder_lake_msrs()).unwrap();
    let eptp = build_eptp(0x0020_0000, EptMemoryType::WriteBack, true).unwrap();
    let host = valid_host_state(&caps);
    let guest = VmcsGuestState::identity_long_mode_64(
        &caps,
        VTX_PROBE_PML4_GPA,
        VTX_PROBE_GDT_GPA,
        VTX_PROBE_TSS_GPA,
        VTX_PROBE_CODE_GPA,
        VTX_PROBE_STACK_TOP_GPA,
    )
    .expect("valid 64-bit guest state");

    let run_cfg = VmcsRunConfig::build(
        &caps,
        VmcsPlanParams {
            guest_mode: GuestMode::LongMode64,
            ept_pointer: eptp,
            requested_vpid: 1,
            use_io_bitmaps: false,
            use_msr_bitmaps: false,
            host_cr0: host.cr0,
            host_cr4: host.cr4,
            guest_cr0: guest.cr0,
            guest_cr4: guest.cr4,
        },
        host,
        guest,
    )
    .expect("valid VmcsRunConfig");

    assert_eq!(run_cfg.controls.vm_exit & EXIT_ACK_INTERRUPT_ON_EXIT, 0);
    let writes = run_cfg.field_writes();
    assert!(writes.contains(&(VmcsField::EptPointer, eptp)));
    assert!(writes.contains(&(VmcsField::VmcsLinkPointer, VMCS_LINK_POINTER_NONE)));
    assert!(writes.contains(&(VmcsField::HostTrSelector, 0x18)));
    assert!(writes.contains(&(VmcsField::HostFsBase, host.fs_base)));
    assert!(writes.contains(&(
        VmcsField::GuestCsAccessRights,
        GUEST_CS_ACCESS_RIGHTS_64 as u64
    )));
    assert!(writes.contains(&(
        VmcsField::GuestTrAccessRights,
        GUEST_TR_ACCESS_RIGHTS_64_BUSY as u64
    )));
    assert!(writes.contains(&(VmcsField::GuestLdtrAccessRights, GUEST_SEG_UNUSABLE as u64)));
    assert!(writes.contains(&(VmcsField::GuestRip, VTX_PROBE_CODE_GPA)));
    assert!(writes.contains(&(VmcsField::GuestRsp, VTX_PROBE_STACK_TOP_GPA)));

    // Reject non-zero low 3 bits or zero TR/CS in host selectors.
    let mut bad_host = host;
    bad_host.tr_selector = 0;
    assert_eq!(
        bad_host.validate(&caps),
        Err(VmcsValidationError::InvalidHostSelector("tr"))
    );
    let mut bad_rpl = host;
    bad_rpl.cs_selector = 0x0B;
    assert_eq!(
        bad_rpl.validate(&caps),
        Err(VmcsValidationError::InvalidHostSelector("cs"))
    );
    let mut bad_ds = host;
    bad_ds.ds_selector = 0x14; // TI=1
    assert_eq!(
        bad_ds.validate(&caps),
        Err(VmcsValidationError::InvalidHostSelector("ds"))
    );

    // Reject non-canonical host/guest addresses and invalid CR3/EFER/PAT/link-pointer.
    let mut non_canon_host = host;
    non_canon_host.fs_base = 0x0000_8000_0000_0000;
    assert_eq!(
        non_canon_host.validate(&caps),
        Err(VmcsValidationError::NonCanonicalAddress("host_fs_base"))
    );
    let mut bad_cr3 = host;
    bad_cr3.cr3 = 0x0040_0123;
    assert_eq!(
        bad_cr3.validate(&caps),
        Err(VmcsValidationError::InvalidCr3("host_cr3"))
    );
    let mut bad_pat = host;
    bad_pat.ia32_pat = 0x0002_0406_0007_0406; // 0x02 is reserved PAT type
    assert_eq!(
        bad_pat.validate(&caps),
        Err(VmcsValidationError::InvalidPat("host_pat"))
    );

    let mut bad_guest = guest;
    bad_guest.vmcs_link_pointer = 0;
    assert_eq!(
        bad_guest.validate(&caps),
        Err(VmcsValidationError::InvalidVmcsLinkPointer)
    );
    let mut bad_efer = guest;
    bad_efer.ia32_efer = EFER_LME; // missing LMA
    assert_eq!(
        bad_efer.validate(&caps),
        Err(VmcsValidationError::InvalidGuestEfer)
    );
    let mut bad_rip = guest;
    bad_rip.rip = 0xFFFF_7FFF_FFFF_FFFF;
    assert_eq!(
        bad_rip.validate(&caps),
        Err(VmcsValidationError::NonCanonicalAddress("guest_rip"))
    );
    let mut bad_tr = guest;
    bad_tr.tr.access_rights = 0x0089; // Available TSS instead of Busy TSS (0x8B)
    assert_eq!(
        bad_tr.validate(&caps),
        Err(VmcsValidationError::InvalidGuestTrAccessRights)
    );
    let mut bad_cs = guest;
    bad_cs.cs.access_rights = 0xC09B; // D=1 with L=0
    assert_eq!(
        bad_cs.validate(&caps),
        Err(VmcsValidationError::InvalidGuestCsAccessRights)
    );
}

#[test]
fn decodes_io_msr_vmcall_exits_and_builds_probe_guest_ram() {
    // 1-byte OUT to COM1 0x3F8 via DX (`out dx, al`).
    let out_3f8 = IoExitInfo::from_qualification(0x03F8u64 << 16).unwrap();
    assert_eq!(out_3f8.port, 0x03F8);
    assert_eq!(out_3f8.size, IoAccessSize::Byte1);
    assert_eq!(out_3f8.direction, IoDirection::Out);
    assert!(!out_3f8.is_string && !out_3f8.is_rep && !out_3f8.immediate_operand);

    // 4-byte REP IN string from port 0xCF8 with immediate flag.
    let rep_in = IoExitInfo::from_qualification(
        (0x0CF8u64 << 16) | 3 | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6),
    )
    .unwrap();
    assert_eq!(rep_in.port, 0x0CF8);
    assert_eq!(rep_in.size, IoAccessSize::Dword4);
    assert_eq!(rep_in.direction, IoDirection::In);
    assert!(rep_in.is_string && rep_in.is_rep && rep_in.immediate_operand);

    // Reserved access-size bits (2 or 4) fail closed.
    assert!(IoExitInfo::from_qualification(2).is_none());
    assert!(IoExitInfo::from_qualification(4).is_none());

    // MSR exit decode + split helper.
    let wr =
        MsrExitInfo::decode(VmxExitReason::Wrmsr, 0xC000_0080, 0x0000_0D01, 0x0000_0001).unwrap();
    assert_eq!(wr.kind, MsrAccessKind::Wrmsr);
    assert_eq!(wr.msr, 0xC000_0080);
    assert_eq!(wr.write_value, Some(0x0000_0001_0000_0D01));
    assert_eq!(
        MsrExitInfo::split_msr_value(0x0000_0001_0000_0D01),
        (0x0000_0D01, 0x0000_0001)
    );
    let rd = MsrExitInfo::decode(VmxExitReason::Rdmsr, 0x1B, 0, 0).unwrap();
    assert_eq!(rd.kind, MsrAccessKind::Rdmsr);
    assert_eq!(rd.write_value, None);
    assert!(MsrExitInfo::decode(VmxExitReason::Hlt, 0, 0, 0).is_none());

    // VMCALL ABI decode + RIP advance bounds.
    let call = VmcallArgs::from_regs(1, 42, 0x100, 0x200);
    assert_eq!(
        (call.nr, call.arg0, call.arg1, call.arg2),
        (1, 42, 0x100, 0x200)
    );
    assert_eq!(advance_guest_rip(0x10000, 3), Some(0x10003));
    assert_eq!(advance_guest_rip(0x10000, 0), None);
    assert_eq!(advance_guest_rip(0x10000, 16), None);
    assert_eq!(advance_guest_rip(0x0000_7FFF_FFFF_FFFE, 3), None); // crosses canonical hole

    // Guest micro-program 2 MiB RAM population.
    assert!(populate_vtx_probe_guest_ram(&mut [0u8; 4096]).is_err());
    let mut ram = vec![0u8; VTX_PROBE_RAM_BYTES];
    populate_vtx_probe_guest_ram(&mut ram).unwrap();
    let pml4e = u64::from_le_bytes(
        ram[VTX_PROBE_PML4_GPA as usize..VTX_PROBE_PML4_GPA as usize + 8]
            .try_into()
            .unwrap(),
    );
    let pdpte = u64::from_le_bytes(
        ram[VTX_PROBE_PDPT_GPA as usize..VTX_PROBE_PDPT_GPA as usize + 8]
            .try_into()
            .unwrap(),
    );
    let pde = u64::from_le_bytes(
        ram[VTX_PROBE_PD_GPA as usize..VTX_PROBE_PD_GPA as usize + 8]
            .try_into()
            .unwrap(),
    );
    assert_eq!(pml4e, VTX_PROBE_PDPT_GPA | 0x3);
    assert_eq!(pdpte, VTX_PROBE_PD_GPA | 0x3);
    assert_eq!(pde, 0x83);
    let code_off = VTX_PROBE_CODE_GPA as usize;
    assert_eq!(
        &ram[code_off..code_off + VTX_PROBE_GUEST_CODE.len()],
        VTX_PROBE_GUEST_CODE
    );
    assert_eq!(VTX_PROBE_GUEST_CODE.len(), 42);
}

#[test]
fn splits_2m_ept_leaf_preserving_ad_bits_and_tracks_dirty_summary() {
    // 2 MiB RWX Write-Back leaf with Ignore-PAT, Accessed, and Dirty bits set.
    let hpa_2m = 0x0040_0000u64;
    let leaf_2m = hpa_2m
        | EptPermissions::RWX.bits()
        | ((EptMemoryType::WriteBack as u64) << 3)
        | (1 << 6)
        | EPT_PS_2M_BIT
        | EPT_ACCESSED_BIT
        | EPT_DIRTY_BIT;

    assert!(ept_entry_is_accessed(leaf_2m));
    assert!(ept_entry_is_dirty(leaf_2m));
    assert!(!ept_entry_is_dirty(ept_entry_clear_dirty(leaf_2m)));
    assert!(ept_entry_is_accessed(ept_entry_clear_dirty(leaf_2m)));
    assert!(!ept_entry_is_accessed(ept_entry_clear_ad(leaf_2m)));

    let ro = ept_entry_make_read_only(leaf_2m).unwrap();
    assert_eq!(ro & 0x7, 0x5); // R + X, W cleared
    assert_eq!(ept_entry_make_read_only(0), None);

    let ptes = split_ept_2m_leaf_into_4k(leaf_2m).expect("valid 2 MiB leaf splits cleanly");
    assert_eq!(ptes.len(), 512);
    for (i, &pte) in ptes.iter().enumerate() {
        assert_eq!(pte & EPT_ADDR_MASK_4K, hpa_2m + (i as u64) * PAGE_4K);
        assert_eq!(pte & EPT_PS_2M_BIT, 0);
        assert_eq!(pte & EPT_PRESENT_MASK, EptPermissions::RWX.bits());
        assert_eq!((pte >> 3) & 0x7, EptMemoryType::WriteBack as u64);
        assert_ne!(pte & (1 << 6), 0);
        assert!(ept_entry_is_accessed(pte));
        assert!(ept_entry_is_dirty(pte));
    }

    // Reject non-2M, non-present, misaligned low bits, and >= 52-bit reserved bits.
    assert_eq!(
        split_ept_2m_leaf_into_4k(leaf_2m & !EPT_PS_2M_BIT),
        Err(VtxSupportError::InvalidEptLeaf)
    );
    assert_eq!(
        split_ept_2m_leaf_into_4k(leaf_2m & !EPT_PRESENT_MASK),
        Err(VtxSupportError::InvalidEptLeaf)
    );
    assert_eq!(
        split_ept_2m_leaf_into_4k(leaf_2m | PAGE_4K),
        Err(VtxSupportError::InvalidEptLeaf)
    );
    assert_eq!(
        split_ept_2m_leaf_into_4k(leaf_2m | (1u64 << 52)),
        Err(VtxSupportError::InvalidEptLeaf)
    );

    let summary = EptDirtySummary {
        dirty_4k_gpas: vec![0x1000, 0x2000],
        dirty_2m_gpas: vec![0x0020_0000],
        accessed_4k_count: 5,
        accessed_2m_count: 2,
    };
    assert_eq!(summary.total_dirty_pages(), 3);
    assert_eq!(summary.dirty_bytes(), 2 * PAGE_4K + PAGE_2M);
    assert!(!summary.is_empty());
    assert!(EptDirtySummary::default().is_empty());
}

#[test]
fn allocates_releases_and_exhausts_non_zero_vpids_deterministically() {
    let mut alloc = VpidAllocator::with_max_vpid(4);
    assert_eq!(alloc.capacity(), 4);
    assert_eq!(alloc.active_count(), 0);
    assert!(!alloc.release_after_invvpid(0));
    assert!(!alloc.release_after_invvpid(1));

    let a = alloc.allocate().unwrap();
    let b = alloc.allocate().unwrap();
    let c = alloc.allocate().unwrap();
    let d = alloc.allocate().unwrap();
    assert_eq!([a, b, c, d], [1, 2, 3, 4]);
    assert_eq!(alloc.active_count(), 4);
    assert_eq!(alloc.allocate(), Err(VtxSupportError::VpidExhausted));

    // Releasing VPID 2 makes only VPID 2 available again after INVVPID.
    assert!(alloc.release_after_invvpid(2));
    assert!(!alloc.release_after_invvpid(2)); // double release rejected
    assert!(!alloc.is_allocated(2));
    assert!(alloc.is_allocated(3));
    assert_eq!(alloc.allocate(), Ok(2));
    assert_eq!(alloc.allocate(), Err(VtxSupportError::VpidExhausted));

    // Full architectural range never returns 0.
    let mut full = VpidAllocator::new();
    assert_eq!(full.capacity(), 65535);
    let first = full.allocate().unwrap();
    assert_eq!(first, 1);
    assert!(full.is_allocated(1));
    assert!(!full.is_allocated(0));
}

#[test]
fn validates_unrestricted_real_mode_vmcs_and_linux_direct_boot_plan() {
    let caps = VmxCapabilities::from_msrs(realistic_intel_alder_lake_msrs()).unwrap();
    let eptp = build_eptp(0x0020_0000, EptMemoryType::WriteBack, true).unwrap();
    assert_ne!(eptp & EPTP_ENABLE_AD_BITS, 0);

    let real = VmcsGuestState::unrestricted_real_mode(&caps, 0xF000, 0xFFF0, 0x0000, 0x7C00)
        .expect("valid unrestricted 16-bit real-mode guest state");
    assert_eq!(real.cs.selector, 0xF000);
    assert_eq!(real.cs.base, 0x000F_0000);
    assert_eq!(real.rip, 0xFFF0);
    assert_eq!(real.cr0 & (CR0_PE | CR0_PG), 0);
    assert_eq!(real.ia32_efer, 0);

    // Reject UnrestrictedBoot when EFER.LMA is erroneously set.
    let mut bad_real = real;
    bad_real.ia32_efer = EFER_LMA;
    assert_eq!(
        bad_real.validate(&caps),
        Err(VmcsValidationError::InvalidGuestEfer)
    );

    // Reject UnrestrictedBoot on a CPU lacking Unrestricted Guest.
    let mut no_ug_caps = caps;
    no_ug_caps.unrestricted_guest = false;
    assert_eq!(
        VmcsGuestState::unrestricted_real_mode(&no_ug_caps, 0, 0x7C00, 0, 0x7000),
        Err(VmcsValidationError::UnsupportedCapability(
            VtxSupportError::MissingUnrestrictedGuest
        ))
    );

    // Synthetic Linux bzImage (setup_sects = 4 => payload at 2560 bytes) + initrd.
    let mut bz = vec![0u8; 0x2000];
    bz[0x1F1] = 4;
    bz[0x201] = 0x66;
    bz[0x202..0x206].copy_from_slice(b"HdrS");
    bz[0x206..0x208].copy_from_slice(&0x020Fu16.to_le_bytes());
    bz[0x22C..0x230].copy_from_slice(&0x37FF_FFFFu32.to_le_bytes());
    // Stamp recognizable bytes at startup_64 (+0x200 into payload).
    let payload_off = (4 + 1) * 512;
    bz[payload_off + 0x200..payload_off + 0x204].copy_from_slice(&[0x90, 0x90, 0xF4, 0xEB]);

    let initrd = vec![0xA5u8; 8192];
    let cmdline = "console=ttyS0,115200 earlyprintk=serial,ttyS0,115200 nokaslr";
    let ram_bytes = VTX_LINUX_MIN_RAM_BYTES; // 64 MiB

    // Reject malformed header, misaligned/small RAM, oversized cmdline, and overlapping initrd.
    let mut bad_bz = bz.clone();
    bad_bz[0x202] = b'X';
    assert_eq!(
        VtxLinuxBootPlan::plan(&bad_bz, 0, cmdline, ram_bytes),
        Err(VtxLinuxBootError::InvalidBzImageHeader)
    );
    assert_eq!(
        VtxLinuxBootPlan::plan(&bz, 0, cmdline, 32 * 1024 * 1024),
        Err(VtxLinuxBootError::RamTooSmall)
    );
    assert_eq!(
        VtxLinuxBootPlan::plan(&bz, 0, cmdline, ram_bytes + PAGE_4K as usize),
        Err(VtxLinuxBootError::RamMisaligned)
    );
    let long_cmd = "a".repeat(VTX_LINUX_MAX_CMDLINE_BYTES + 1);
    assert_eq!(
        VtxLinuxBootPlan::plan(&bz, 0, &long_cmd, ram_bytes),
        Err(VtxLinuxBootError::CommandLineTooLong)
    );
    assert_eq!(
        VtxLinuxBootPlan::plan(
            &bz,
            ram_bytes - (VTX_LINUX_KERNEL_LOAD_GPA as usize),
            cmdline,
            ram_bytes,
        ),
        Err(VtxLinuxBootError::InitrdOverlapsKernel)
    );

    let plan = VtxLinuxBootPlan::plan(&bz, initrd.len(), cmdline, ram_bytes)
        .expect("valid Linux direct-boot plan");
    assert_eq!(plan.entry_gpa, VTX_LINUX_ENTRY_GPA);
    assert_eq!(plan.boot_protocol, 0x020F);
    let initrd_gpa = plan.initrd_gpa.expect("initrd placed");
    assert_eq!(initrd_gpa & (PAGE_4K - 1), 0);
    assert!(initrd_gpa >= plan.kernel_load_gpa + plan.payload_len as u64);
    assert_eq!(initrd_gpa + initrd.len() as u64, ram_bytes as u64);

    let mut guest_ram = vec![0u8; ram_bytes];
    plan.write_into_guest_ram(&mut guest_ram, &bz, &initrd, cmdline)
        .expect("populates guest RAM cleanly");
    let bp = plan.boot_params_gpa as usize;
    assert_eq!(&guest_ram[bp + 0x202..bp + 0x206], b"HdrS");
    assert_eq!(guest_ram[bp + 0x210], 0xFF);
    assert_ne!(guest_ram[bp + 0x211] & 0x80, 0);
    assert_eq!(guest_ram[bp + 0x1E8], 3);
    assert_eq!(
        u32::from_le_bytes(guest_ram[bp + 0x218..bp + 0x21C].try_into().unwrap()) as u64,
        initrd_gpa
    );
    assert_eq!(
        u32::from_le_bytes(guest_ram[bp + 0x228..bp + 0x22C].try_into().unwrap()) as u64,
        plan.cmdline_gpa
    );
    let entry_off = plan.entry_gpa as usize;
    assert_eq!(
        &guest_ram[entry_off..entry_off + 4],
        &[0x90, 0x90, 0xF4, 0xEB]
    );
    let cmd_off = plan.cmdline_gpa as usize;
    assert_eq!(
        &guest_ram[cmd_off..cmd_off + cmdline.len()],
        cmdline.as_bytes()
    );
    assert_eq!(guest_ram[cmd_off + cmdline.len()], 0);
    assert_eq!(
        &guest_ram[initrd_gpa as usize..initrd_gpa as usize + initrd.len()],
        initrd.as_slice()
    );
}
