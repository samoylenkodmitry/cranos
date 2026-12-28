use crate::sync::SpinMutex;
use crate::{idt, ring0, svm};
use alloc::string::String;
use cranos_runtime::vtx_ept::{
    EptMemoryType, MSR_IA32_FEATURE_CONTROL, MSR_IA32_VMX_BASIC, MSR_IA32_VMX_CR0_FIXED0,
    MSR_IA32_VMX_CR0_FIXED1, MSR_IA32_VMX_CR4_FIXED0, MSR_IA32_VMX_CR4_FIXED1,
    MSR_IA32_VMX_ENTRY_CTLS, MSR_IA32_VMX_EPT_VPID_CAP, MSR_IA32_VMX_EXIT_CTLS,
    MSR_IA32_VMX_PINBASED_CTLS, MSR_IA32_VMX_PROCBASED_CTLS, MSR_IA32_VMX_PROCBASED_CTLS2,
    MSR_IA32_VMX_TRUE_ENTRY_CTLS, MSR_IA32_VMX_TRUE_EXIT_CTLS, MSR_IA32_VMX_TRUE_PINBASED_CTLS,
    MSR_IA32_VMX_TRUE_PROCBASED_CTLS, PROC_ACTIVATE_SECONDARY_CONTROLS, PROC2_ENABLE_EPT,
    PROC2_ENABLE_VPID, VmxCapabilities, VmxControlMask, VmxMsrSnapshot, VpidAllocator,
    VtxSupportError, select_ondemand_virt_backend,
};
use cranos_runtime::vtx_vkinit_cmdline_id_multiprotocol_gate::{
    VTX_RCU_EXPEDITED_FLAG, compute_vtx_stored_base_identity_sha256,
};

pub(in crate::vtx) const MAX_EPT_TABLE_PAGES: usize = 4096;
pub(in crate::vtx) const VTX_PROBE_MAX_EXITS: u32 = 64;
pub(in crate::vtx) const VTX_PROBE_MAX_IO_BYTES: usize = 256;
pub(in crate::vtx) const VTX_LINUX_MAX_BZIMAGE_BYTES: usize = 64 * 1024 * 1024;
pub(in crate::vtx) const VTX_LINUX_MAX_INITRD_BYTES: usize = 64 * 1024 * 1024;
pub(in crate::vtx) const VTX_HLT_TIMER_WAIT_CAP_NS: u64 = 50_000_000;
pub(in crate::vtx) const VTX_LINUX_MAX_WALL_NS: u64 = 15_000_000_000;
pub(in crate::vtx) const VTX_LINUX_VIRTIO_MMIO_GPA: u64 = 0xD000_1000;
pub(in crate::vtx) const DEFAULT_VTX_LINUX_CMDLINE: &str = "earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check panic=-1";
pub(in crate::vtx) const PROGRAM_VTX_LINUX_CMDLINE: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";
pub(in crate::vtx) const PROGRAM_VTX_LINUX_CMDLINE_ONE_CPU: &str = "console=ttyS0,115200 quiet loglevel=1 noreplace-smp nokaslr acpi=off noapic nolapic pci=off io_delay=none reboot=t tsc=reliable no_timer_check rcupdate.rcu_expedited=1 panic=-1 printk.devkmsg=on";
pub(in crate::vtx) const EMBEDDED_LINUX_KERNEL: &[u8] =
    include_bytes!(env!("CRANOS_GUEST_KERNEL_FILE"));
pub(in crate::vtx) const VTX_GUEST_KERNEL_ID: &str = env!("CRANOS_GUEST_KERNEL_ID");

fn push_u64_decimal(out: &mut String, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut i = tmp.len();
    if n == 0 {
        i -= 1;
        tmp[i] = b'0';
    } else {
        while n > 0 {
            i -= 1;
            tmp[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    if let Ok(s) = core::str::from_utf8(&tmp[i..]) {
        out.push_str(s);
    }
}

pub(in crate::vtx) fn build_vtx_program_zygote_cmdline(
    tsc_khz: u64,
    rcu_expedited: bool,
) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("earlyprintk=serial,ttyS0,115200 console=ttyS0,115200 nokaslr acpi=off noapic pci=off io_delay=none reboot=t lpj=2000000 tsc=reliable no_timer_check ");
    if rcu_expedited {
        out.push_str(VTX_RCU_EXPEDITED_FLAG);
        out.push(' ');
    }
    out.push_str("panic=-1 tsc_early_khz=");
    push_u64_decimal(&mut out, tsc_khz);
    out.push_str(" virtio_mmio.device=4K@0xd0001000:5");
    out
}

pub(in crate::vtx) fn vtx_program_stored_base_identity(
    initrd: &[u8],
    guest_tools: &[u8],
    cmdline: &str,
) -> [u8; 32] {
    compute_vtx_stored_base_identity_sha256(
        VTX_GUEST_KERNEL_ID.as_bytes(),
        initrd,
        guest_tools,
        cmdline.as_bytes(),
    )
}

pub(in crate::vtx) static VTX_PROBE_LOCK: SpinMutex<()> = SpinMutex::new(());
static VPID_ALLOCATOR: SpinMutex<Option<VpidAllocator>> = SpinMutex::new(None);

pub(in crate::vtx) fn allocate_vpid() -> Option<u16> {
    let mut guard = VPID_ALLOCATOR.lock();
    let alloc = guard.get_or_insert_with(VpidAllocator::new);
    alloc.allocate().ok()
}

pub(in crate::vtx) fn release_vpid_after_invvpid(vpid: u16) {
    if vpid == 0 {
        return;
    }
    let mut guard = VPID_ALLOCATOR.lock();
    if let Some(alloc) = guard.as_mut() {
        let _ = alloc.release_after_invvpid(vpid);
    }
}

/// Full runtime probe result for Intel VT-x / EPT on the active CPU.
#[derive(Clone, Debug)]
pub struct VtxProbe {
    pub vendor: [u8; 12],
    pub is_intel: bool,
    pub vmx_cpuid: bool,
    pub msr_read_faulted: bool,
    pub caps: Option<VmxCapabilities>,
    pub error: Option<VtxSupportError>,
}

impl VtxProbe {
    /// Returns `true` when this CPU satisfies every CranOS Intel VT-x/EPT requirement.
    pub fn is_ready(&self) -> bool {
        self.vmx_cpuid && !self.msr_read_faulted && self.caps.is_some() && self.error.is_none()
    }

    /// Returns a human-readable explanation when VT-x/EPT is unavailable.
    pub fn unavailable_reason(&self) -> Option<&'static str> {
        if self.is_ready() {
            return None;
        }
        if !self.is_intel {
            return Some("CPU vendor is not GenuineIntel");
        }
        if !self.vmx_cpuid {
            return Some("CPUID.01H:ECX.VMX[bit 5] is 0");
        }
        if self.msr_read_faulted {
            return Some("VMX capability MSR read trapped with #GP");
        }
        self.error.map(VtxSupportError::as_str)
    }

    /// Returns the 12-byte CPU vendor string.
    pub fn vendor_str(&self) -> &str {
        core::str::from_utf8(&self.vendor).unwrap_or("unknown")
    }
}

/// Probes CPUID and Intel VMX capability MSRs without risking `#GP` faults on non-Intel,
/// hypervisor, or VMX-disabled CPUs.
pub fn probe() -> VtxProbe {
    let (max_leaf, ebx, ecx, edx) = ring0::cpuid_read(0, 0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&ecx.to_le_bytes());
    let is_intel = &vendor == b"GenuineIntel";

    let vmx_cpuid = if is_intel && max_leaf >= 1 {
        let (_, _, leaf1_ecx, _) = ring0::cpuid_read(1, 0);
        (leaf1_ecx & (1 << 5)) != 0
    } else {
        false
    };

    if !vmx_cpuid {
        return VtxProbe {
            vendor,
            is_intel,
            vmx_cpuid: false,
            msr_read_faulted: false,
            caps: None,
            error: Some(VtxSupportError::NotSupported),
        };
    }

    let Some(msrs) = read_vmx_msrs_safe() else {
        return VtxProbe {
            vendor,
            is_intel,
            vmx_cpuid: true,
            msr_read_faulted: true,
            caps: None,
            error: Some(VtxSupportError::NotSupported),
        };
    };

    let caps = VmxCapabilities::decode(msrs);
    let error = caps.validate_for_cranos().err();
    VtxProbe {
        vendor,
        is_intel,
        vmx_cpuid: true,
        msr_read_faulted: false,
        caps: Some(caps),
        error,
    }
}

/// Returns `true` when the host CPU supports CranOS's Intel VT-x/EPT requirements.
#[allow(dead_code)]
pub fn is_supported() -> bool {
    probe().is_ready()
}

fn read_vmx_msrs_safe() -> Option<VmxMsrSnapshot> {
    let feature_control = idt::safe_rdmsr_local(MSR_IA32_FEATURE_CONTROL)?;
    let vmx_basic = idt::safe_rdmsr_local(MSR_IA32_VMX_BASIC)?;
    let use_true = ((vmx_basic >> 55) & 1) != 0;

    let pinbased_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_PINBASED_CTLS
    } else {
        MSR_IA32_VMX_PINBASED_CTLS
    })?;
    let procbased_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_PROCBASED_CTLS
    } else {
        MSR_IA32_VMX_PROCBASED_CTLS
    })?;
    let exit_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_EXIT_CTLS
    } else {
        MSR_IA32_VMX_EXIT_CTLS
    })?;
    let entry_ctls = idt::safe_rdmsr_local(if use_true {
        MSR_IA32_VMX_TRUE_ENTRY_CTLS
    } else {
        MSR_IA32_VMX_ENTRY_CTLS
    })?;

    // SDM Appendix A.3.3: IA32_VMX_PROCBASED_CTLS2 exists only when bit 63 of
    // IA32_VMX_PROCBASED_CTLS allows activating secondary controls.
    let has_secondary =
        VmxControlMask::from_msr(procbased_ctls).allows_one(PROC_ACTIVATE_SECONDARY_CONTROLS);
    let procbased_ctls2 = if has_secondary {
        idt::safe_rdmsr_local(MSR_IA32_VMX_PROCBASED_CTLS2)?
    } else {
        0
    };

    // SDM Appendix A.10: IA32_VMX_EPT_VPID_CAP exists only when EPT or VPID is supported.
    let proc2_mask = VmxControlMask::from_msr(procbased_ctls2);
    let ept_vpid_cap = if has_secondary
        && (proc2_mask.allows_one(PROC2_ENABLE_EPT) || proc2_mask.allows_one(PROC2_ENABLE_VPID))
    {
        idt::safe_rdmsr_local(MSR_IA32_VMX_EPT_VPID_CAP)?
    } else {
        0
    };

    let cr0_fixed0 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR0_FIXED0)?;
    let cr0_fixed1 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR0_FIXED1)?;
    let cr4_fixed0 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR4_FIXED0)?;
    let cr4_fixed1 = idt::safe_rdmsr_local(MSR_IA32_VMX_CR4_FIXED1)?;

    Some(VmxMsrSnapshot {
        feature_control,
        vmx_basic,
        pinbased_ctls,
        procbased_ctls,
        procbased_ctls2,
        exit_ctls,
        entry_ctls,
        ept_vpid_cap,
        cr0_fixed0,
        cr0_fixed1,
        cr4_fixed0,
        cr4_fixed1,
    })
}

// ============================================================================
// Unified Hardware Virtualization Status Endpoint (`GET /vm/virt/status`)
// ============================================================================

/// Builds the JSON payload for `GET /vm/virt/status` covering both AMD-V SVM and Intel VT-x/EPT.
pub fn virt_status_json() -> String {
    let svm_caps = svm::probe();
    let svm_ready =
        svm_caps.svm_supported && !svm_caps.svmdis && svm_caps.npt && svm_caps.nasid >= 2;

    let vtx_probe = probe();
    let vtx_ready = vtx_probe.is_ready();

    let active_backend = select_ondemand_virt_backend(svm_ready, vtx_ready).as_str();

    let c = vtx_probe.caps;
    let payload = serde_json::json!({
        "cpu_vendor": vtx_probe.vendor_str(),
        "active_backend": active_backend,
        "hardware_virt_ready": svm_ready || vtx_ready,
        "svm": {
            "supported": svm_caps.svm_supported,
            "ready": svm_ready,
            "is_amd": svm_caps.is_amd,
            "svmdis": svm_caps.svmdis,
            "svm_lock": svm_caps.svm_lock,
            "rev": svm_caps.rev,
            "nasid": svm_caps.nasid,
            "npt": svm_caps.npt,
            "nrips": svm_caps.nrips,
            "vmcb_clean": svm_caps.vmcb_clean,
            "flush_by_asid": svm_caps.flush_by_asid,
            "decode_assists": svm_caps.decode_assists,
        },
        "vtx": {
            "supported": vtx_ready,
            "is_intel": vtx_probe.is_intel,
            "vmx_cpuid": vtx_probe.vmx_cpuid,
            "msr_read_faulted": vtx_probe.msr_read_faulted,
            "feature_control_locked": c.is_some_and(|x| x.feature_control_locked),
            "vmx_enabled_outside_smx": c.is_some_and(|x| x.vmx_enabled_outside_smx),
            "vmcs_revision_id": c.map_or(0, |x| x.vmcs_revision_id),
            "vmcs_region_bytes": c.map_or(0, |x| x.vmcs_region_bytes),
            "vmcs_wb": c.is_some_and(|x| x.vmcs_memory_type == EptMemoryType::WriteBack as u8),
            "true_controls": c.is_some_and(|x| x.true_controls),
            "ept": c.is_some_and(|x| x.ept_supported),
            "ept_4level": c.is_some_and(|x| x.ept_4level_walk),
            "ept_wb": c.is_some_and(|x| x.ept_wb),
            "ept_2m": c.is_some_and(|x| x.ept_2m_pages),
            "ept_1g": c.is_some_and(|x| x.ept_1g_pages),
            "ept_execute_only": c.is_some_and(|x| x.ept_execute_only),
            "ept_ad": c.is_some_and(|x| x.ept_ad_flags),
            "invept": c.is_some_and(|x| x.invept_supported),
            "unrestricted_guest": c.is_some_and(|x| x.unrestricted_guest),
            "vpid": c.is_some_and(|x| x.vpid_supported),
            "invvpid": c.is_some_and(|x| x.invvpid_supported),
            "reason": vtx_probe.unavailable_reason(),
        },
    });
    let mut out = payload.to_string();
    out.push('\n');
    out
}
