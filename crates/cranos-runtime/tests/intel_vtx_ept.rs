// Integration tests for Intel VT-x/EPT Ring-0 on-demand guest backend selection,
// hardware EPT violation fault-probe guest RAM construction, EPT CoW read-only splitting,
// repeated VPID guest-lifecycle cycling, and VMCS host/guest canonical validation.

#![forbid(unsafe_code)]

use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, EFER_NXE,
    EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS, EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_SINGLE_CONTEXT,
    EPT_CAP_MEMORY_TYPE_WB, EPT_CAP_PAGE_WALK_4, EptMemoryType, EptPermissions, EptPlan,
    EptRangeRequest, EptViolationInfo, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
    GuestMode, HardwareVirtBackend, PROC_ACTIVATE_SECONDARY_CONTROLS, PROC2_ENABLE_EPT,
    PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST, VTX_EPT_FAULT_PROBE_CODE,
    VTX_FAULT_PROBE_EXPECTED_IO, VTX_FAULT_PROBE_UNMAPPED_GPA, VTX_PROBE_CODE_GPA,
    VTX_PROBE_GDT_GPA, VTX_PROBE_PD_GPA, VTX_PROBE_PML4_GPA, VTX_PROBE_RAM_BYTES,
    VTX_PROBE_STACK_TOP_GPA, VTX_PROBE_TSS_GPA, VmcsGuestState, VmcsHostState, VmcsPlanParams,
    VmcsRunConfig, VmcsValidationError, VmxCapabilities, VmxMsrSnapshot, VpidAllocator,
    VtxSupportError, adjust_vmx_fixed_cr, build_ept_entries, build_eptp, ept_entry_make_read_only,
    populate_vtx_ept_fault_probe_ram, populate_vtx_probe_guest_ram, select_ondemand_virt_backend,
    split_ept_2m_leaf_into_4k,
};

fn intel_reference_msrs() -> VmxMsrSnapshot {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(0x0401_E172, 0xFFF9_FFFE | PROC_ACTIVATE_SECONDARY_CONTROLS),
        procbased_ctls2: ctl(
            0,
            PROC2_ENABLE_EPT | PROC2_ENABLE_VPID | PROC2_UNRESTRICTED_GUEST,
        ),
        exit_ctls: ctl(0x0003_6DFF, 0x007F_FFFF),
        entry_ctls: ctl(0x0000_11FF, 0x0000_FFFF),
        ept_vpid_cap: EPT_CAP_EXECUTE_ONLY
            | EPT_CAP_PAGE_WALK_4
            | EPT_CAP_MEMORY_TYPE_WB
            | EPT_CAP_2M_PAGES
            | EPT_CAP_INVEPT
            | EPT_CAP_AD_FLAGS
            | EPT_CAP_INVEPT_SINGLE_CONTEXT
            | EPT_CAP_INVVPID
            | EPT_CAP_INVVPID_SINGLE_CONTEXT,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: 0xFFFF_FFFF,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: 0x0037_FFFF,
    }
}

#[test]
fn ondemand_backend_selection_routes_intel_ventoy_hosts_to_vtx_ept() {
    assert_eq!(
        select_ondemand_virt_backend(true, false),
        HardwareVirtBackend::AmdSvm
    );
    assert_eq!(
        select_ondemand_virt_backend(true, true),
        HardwareVirtBackend::AmdSvm
    );
    assert_eq!(
        select_ondemand_virt_backend(false, true),
        HardwareVirtBackend::IntelVtxEpt
    );
    assert_eq!(
        select_ondemand_virt_backend(false, false),
        HardwareVirtBackend::None
    );
    assert_eq!(HardwareVirtBackend::IntelVtxEpt.as_str(), "vtx");
    assert_eq!(HardwareVirtBackend::AmdSvm.as_str(), "svm");
    assert_eq!(HardwareVirtBackend::None.as_str(), "none");
}

#[test]
fn vmx_capabilities_validate_intel_msrs_and_fail_closed_on_missing_features() {
    let msrs = intel_reference_msrs();
    let caps = VmxCapabilities::from_msrs(msrs).expect("valid Intel VMX");
    assert!(caps.ept_supported);
    assert!(caps.ept_4level_walk);
    assert!(caps.ept_wb);
    assert!(caps.ept_2m_pages);
    assert!(caps.ept_ad_flags);
    assert!(caps.invept_supported);
    assert!(caps.can_use_vpid());
    assert!(caps.unrestricted_guest);

    // Firmware-locked disabled IA32_FEATURE_CONTROL fails closed.
    let mut locked_off = msrs;
    locked_off.feature_control = FEATURE_CONTROL_LOCK;
    assert_eq!(
        VmxCapabilities::from_msrs(locked_off),
        Err(VtxSupportError::DisabledByFirmware)
    );

    // Missing EPT fails closed.
    let mut no_ept = msrs;
    no_ept.procbased_ctls2 = u64::from(PROC2_ENABLE_VPID | PROC2_UNRESTRICTED_GUEST) << 32;
    assert_eq!(
        VmxCapabilities::from_msrs(no_ept),
        Err(VtxSupportError::MissingEpt)
    );

    // Missing 4-level walk or INVEPT fails closed.
    let mut no_4level = msrs;
    no_4level.ept_vpid_cap &= !EPT_CAP_PAGE_WALK_4;
    assert_eq!(
        VmxCapabilities::from_msrs(no_4level),
        Err(VtxSupportError::MissingEpt4LevelWalk)
    );
    let mut no_invept = msrs;
    no_invept.ept_vpid_cap &= !EPT_CAP_INVEPT;
    assert_eq!(
        VmxCapabilities::from_msrs(no_invept),
        Err(VtxSupportError::MissingInvept)
    );
}

#[test]
fn ept_fault_probe_guest_ram_and_violation_decoder_match_hardware_semantics() {
    assert_eq!(VTX_FAULT_PROBE_EXPECTED_IO, "FLT");
    assert!(populate_vtx_ept_fault_probe_ram(&mut [0u8; 4096]).is_err());

    let mut probe_ram = vec![0u8; VTX_PROBE_RAM_BYTES];
    populate_vtx_probe_guest_ram(&mut probe_ram).expect("populate probe guest");

    let mut fault_ram = vec![0u8; VTX_PROBE_RAM_BYTES];
    populate_vtx_ept_fault_probe_ram(&mut fault_ram).expect("populate fault guest");

    // Verify guest PD[2] identity-maps [4 MiB, 6 MiB) so guest paging succeeds and host EPT traps.
    let pd2_off = (VTX_PROBE_PD_GPA + 16) as usize;
    let pd2_val = u64::from_le_bytes(fault_ram[pd2_off..pd2_off + 8].try_into().unwrap());
    assert_eq!(pd2_val, VTX_FAULT_PROBE_UNMAPPED_GPA | 0x83);

    // Verify fault micro-program bytes are loaded at VTX_PROBE_CODE_GPA.
    let code_off = VTX_PROBE_CODE_GPA as usize;
    assert_eq!(
        &fault_ram[code_off..code_off + VTX_EPT_FAULT_PROBE_CODE.len()],
        VTX_EPT_FAULT_PROBE_CODE
    );

    // Verify EPT plan covers ONLY [0, 2 MiB) so GPA 0x0040_0000 is unmapped in host EPT.
    let plan = EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: 0x0200_0000,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        true,
        true,
    )
    .expect("build 2 MiB EPT plan");
    assert_eq!(plan.mapped_bytes(), PAGE_2M);
    let leaves = build_ept_entries(plan.spans()).expect("build leaves");
    assert_eq!(leaves.len(), 1);
    assert!(VTX_FAULT_PROBE_UNMAPPED_GPA >= plan.mapped_bytes());

    // Verify CoW read-only protection and 2 MiB -> 4 KiB EPT split preserve HPA alignment.
    let ro_leaf = ept_entry_make_read_only(leaves[0].entry).expect("make read-only");
    let split = split_ept_2m_leaf_into_4k(ro_leaf).expect("split 2M leaf");
    assert_eq!(split.len(), 512);
    assert_eq!(split[0] & 0x000F_FFFF_FFFF_F000, 0x0200_0000);
    assert_eq!(
        split[511] & 0x000F_FFFF_FFFF_F000,
        0x0200_0000 + 511 * PAGE_4K
    );
    assert_eq!(split[0] & (1 << 1), 0, "write bit must stay cleared");

    // Verify EPT violation qualification bit decoding for unmapped write vs write-protect CoW.
    let not_present_write = EptViolationInfo::from_qualification(1 << 1);
    assert!(not_present_write.write);
    assert!(!not_present_write.read);
    assert!(not_present_write.is_not_present());
    assert!(!not_present_write.is_write_protect());

    let cow_write = EptViolationInfo::from_qualification((1 << 1) | (1 << 3));
    assert!(cow_write.write);
    assert!(!cow_write.is_not_present());
    assert!(cow_write.is_write_protect());
}

#[test]
fn consecutive_vpid_cycles_and_vmcs_validation_enforce_zero_leaks_and_canonical_state() {
    let mut vpids = VpidAllocator::with_max_vpid(64);
    for _ in 0..100 {
        let v1 = vpids.allocate().expect("alloc vpid 1");
        let v2 = vpids.allocate().expect("alloc vpid 2");
        assert_ne!(v1, v2);
        assert_eq!(vpids.active_count(), 2);
        assert!(vpids.release_after_invvpid(v1));
        assert!(!vpids.release_after_invvpid(v1), "double release must fail");
        assert!(vpids.release_after_invvpid(v2));
        assert_eq!(vpids.active_count(), 0);
    }

    let caps = VmxCapabilities::from_msrs(intel_reference_msrs()).unwrap();
    let eptp = build_eptp(0x0100_0000, EptMemoryType::WriteBack, true).expect("valid EPTP");
    let host = VmcsHostState {
        es_selector: 0x10,
        cs_selector: 0x08,
        ss_selector: 0x10,
        ds_selector: 0x10,
        fs_selector: 0x00,
        gs_selector: 0x00,
        tr_selector: 0x18,
        cr0: adjust_vmx_fixed_cr(0x8005_0033, caps.cr0_fixed0, caps.cr0_fixed1),
        cr3: 0x0010_0000,
        cr4: adjust_vmx_fixed_cr(0x0000_0620 | CR4_VMXE, caps.cr4_fixed0, caps.cr4_fixed1),
        fs_base: 0,
        gs_base: 0,
        tr_base: 0x0020_0000,
        gdtr_base: 0x0020_1000,
        idtr_base: 0x0020_2000,
        sysenter_cs: 0,
        sysenter_esp: 0,
        sysenter_eip: 0,
        ia32_pat: DEFAULT_GUEST_PAT,
        ia32_efer: EFER_LME | EFER_LMA | EFER_NXE,
        rsp: 0x0030_0000,
        rip: 0x0040_0000,
    };
    let guest = VmcsGuestState::identity_long_mode_64(
        &caps,
        VTX_PROBE_PML4_GPA,
        VTX_PROBE_GDT_GPA,
        VTX_PROBE_TSS_GPA,
        VTX_PROBE_CODE_GPA,
        VTX_PROBE_STACK_TOP_GPA,
    )
    .expect("valid 64-bit guest state");
    let cfg = VmcsRunConfig::build(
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
    .expect("valid VMCS run config");
    assert!(!cfg.field_writes().is_empty());

    // Non-canonical host RIP and zero host TR must fail closed.
    let mut bad_host = host;
    bad_host.rip = 0x0000_8000_0000_0000;
    assert_eq!(
        bad_host.validate(&caps),
        Err(VmcsValidationError::NonCanonicalAddress("host_rip"))
    );
    let mut zero_tr = host;
    zero_tr.tr_selector = 0;
    assert_eq!(
        zero_tr.validate(&caps),
        Err(VmcsValidationError::InvalidHostSelector("tr"))
    );
}
