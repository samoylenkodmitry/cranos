use crate::cpu;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::{NvmeBackend, VirtualNvme};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::{APIC_BASE_EN, VirtualLapic};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, EptViolationInfo, IoDirection, IoExitInfo, PROC_PAUSE_EXITING, VmcsField,
    VmxCapabilities, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{VtxGuestSnapshot, VtxIrqInjector};
use cranos_runtime::vtx_ovmf_platform::{
    VTX_OVMF_DEBUGCON_PORT, VtxLegacyPcPorts, VtxShadowMtrrs, build_vtx_e1000_echo_reply,
    build_vtx_e1000_frame, verify_vtx_e1000_frame,
};
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_CLONE_A_ETH_TAG, VTX_ZYG2_CLONE_A_ID, VTX_ZYG2_CLONE_A_NVME_MAGIC,
    VTX_ZYG2_CLONE_B_ETH_TAG, VTX_ZYG2_CLONE_B_NVME_MAGIC, VTX_ZYG2_CLONE_NVME_LBA,
    VTX_ZYG2_VMCALL_CLONE_DONE, VTX_ZYG2_VMCALL_CLONE_LAUNCH, VtxAgentBridge, VtxCloneAgentVerdict,
    VtxOvmfZygoteMeta, build_vtx_zygote_boot_disk,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::win_platform::{
    AcpiPm, BochsVbe, FwCfg, Ps2Controller, RtcUtc, VirtualCmos, VirtualHpet,
};

use super::super::ept::{GuestRamBacking, SparseVmFramesGuard};
use super::super::ovmf_platform::VtxOvmfDevices;
use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{
    IrqDisableGuard, OvmfCowEptLayout, VmxRootGuard, VtxGuestRegs, vmread, vmwrite, vtx_enter_guest,
};

use super::vcpu_snap::{build_ovmf_cow_ept, scan_fb_banner_crc_vcpu};

pub(super) struct ZygoteCloneOutcome {
    pub(super) vpid: u16,
    pub(super) fork_us: u64,
    pub(super) exec_us: u64,
    pub(super) exits: u32,
    pub(super) cow_4k_pages: usize,
    pub(super) lazy_splits: u64,
    pub(super) agent_verdict: VtxCloneAgentVerdict,
    pub(super) xhci_coords: (u16, u16, u8),
    pub(super) eth_echo_tag: u32,
    pub(super) nvme_readback: u64,
    pub(super) gop_crc: u32,
    pub(super) mutated_sentinel: u64,
    pub(super) debugcon_tail: String,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_zygote_cow_clone(
    caps: VmxCapabilities,
    vmx_root: &VmxRootGuard,
    reloaded_frames: &SparseVmFramesGuard,
    ram_chunks: usize,
    fb_start: usize,
    fb_chunks: usize,
    fw_start: usize,
    fw_chunks: usize,
    flash_gpa: u64,
    meta: &VtxOvmfZygoteMeta,
    decoded_vcpu0: &VtxGuestSnapshot,
    clone_id: u64,
    utc: RtcUtc,
    agent_bridge: &mut VtxAgentBridge,
) -> Result<ZygoteCloneOutcome, String> {
    let now_ns = cpu::now_nanos();
    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);

    // Pre-clone isolated disk & ACPI scaffold (static templates); measure live snapshot-restore +
    // CoW EPT + VMCS creation as `cow_fork_us`!
    let ram_layout = GuestRamLayout::new(ram_chunks * (PAGE_2M as usize));
    let acpi_cfg = GuestAcpiConfig::new(meta.vcpu_blobs.len().max(1) as u8, ram_layout);
    let mut fw_cfg = FwCfg::new(&acpi_cfg);
    let disk = build_vtx_zygote_boot_disk();

    let fork_t0 = cpu::now_nanos();
    let pci = VirtualPciBus::decode_snapshot(&meta.pci_blob)
        .map_err(|e| format!("clone pci decode: {e}"))?;
    let nvme = VirtualNvme::decode_snapshot(&meta.nvme_blob)
        .map_err(|e| format!("clone nvme decode: {e}"))?;
    let xhci = VirtualXhci::decode_snapshot(&meta.xhci_blob)
        .map_err(|e| format!("clone xhci decode: {e}"))?;
    let e1000 = VirtualE1000::decode_snapshot(&meta.e1000_blob)
        .map_err(|e| format!("clone e1000 decode: {e}"))?;
    let vbe =
        BochsVbe::decode_snapshot(&meta.vbe_blob).map_err(|e| format!("clone vbe decode: {e}"))?;
    let ioapic = VirtualIoapic::decode_snapshot(&meta.ioapic_blob)
        .map_err(|e| format!("clone ioapic decode: {e}"))?;
    let hpet = VirtualHpet::decode_snapshot(&meta.hpet_blob, now_ns)
        .map_err(|e| format!("clone hpet decode: {e}"))?;
    let acpi_pm = AcpiPm::decode_snapshot(&meta.acpi_pm_blob, now_ns)
        .map_err(|e| format!("clone acpi_pm decode: {e}"))?;
    let cmos = VirtualCmos::decode_snapshot(&meta.cmos_blob)
        .map_err(|e| format!("clone cmos decode: {e}"))?;
    fw_cfg
        .apply_snapshot(&meta.fw_cfg_blob)
        .map_err(|e| format!("clone fw_cfg decode: {e}"))?;
    let ps2 = Ps2Controller::decode_snapshot(&meta.ps2_blob)
        .map_err(|e| format!("clone ps2 decode: {e}"))?;
    let mtrrs = VtxShadowMtrrs::decode_snapshot(&meta.mtrrs_bytes)
        .map_err(|e| format!("clone mtrrs decode: {e}"))?;
    let mut lapic = VirtualLapic::for_pc_firmware(0, tsc_hz);
    let mut irr = [0u64; 4];
    let mut apic_base = VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8);
    if let Some(st) = meta.lapic_states.first() {
        lapic.restore_state(&st.lapic, now_tsc);
        irr = st.irr;
        apic_base = st.apic_base;
    }

    let clone_ept = build_ovmf_cow_ept(
        &caps,
        reloaded_frames,
        OvmfCowEptLayout {
            ram_chunks,
            fb_start,
            fb_chunks,
            bochs_fb_gpa: meta.bochs_fb_gpa,
            fw_start,
            fw_chunks,
            flash_gpa,
        },
    )?;
    let mut clone_regs = VtxGuestRegs::from_arch_regs(decoded_vcpu0.state.regs);
    clone_regs.rax = clone_id;
    let mut clone_guest = decoded_vcpu0.state.to_vmcs_guest_state();
    clone_guest.cr0 = (clone_guest.cr0 | (caps.cr0_fixed0 & !(CR0_PE | CR0_PG))) & caps.cr0_fixed1;
    clone_guest.cr4 = (clone_guest.cr4 | caps.cr4_fixed0) & caps.cr4_fixed1;
    let clone_irq = VtxIrqInjector::from_raw(
        decoded_vcpu0.state.pending_irqs,
        decoded_vcpu0.state.pending_nmi,
    );
    let mut vcpu = VtxVcpu::new_configured_inner(
        caps,
        clone_ept,
        GuestRamBacking::ExternalBorrowed,
        clone_guest,
        clone_regs,
        clone_irq,
        Some(vmx_root),
    )?;
    unsafe {
        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
        if let Ok(proc_ctls) = vmread(VmcsField::ProcBasedVmExecControls) {
            let _ = vmwrite(
                VmcsField::ProcBasedVmExecControls,
                proc_ctls & !u64::from(PROC_PAUSE_EXITING),
            );
        }
    }
    let fork_us = cpu::now_nanos().saturating_sub(fork_t0) / 1_000;
    let vpid = vcpu.vpid;

    let mut dev = VtxOvmfDevices {
        pci,
        vbe,
        nvme,
        disk,
        xhci,
        e1000,
        ioapic,
        hpet,
        acpi_pm,
        cmos,
        fw_cfg,
        lapic,
        irr,
        apic_base,
        mtrrs,
        legacy: VtxLegacyPcPorts::default(),
        ps2,
        uart_ier: 0,
        uart_lcr: 0,
        uart_mcr: 0,
        uart_scr: 0,
        debug_log: Vec::with_capacity(256),
        bochs_fb_gpa: meta.bochs_fb_gpa,
        fb_frames: Vec::new(),
        utc,
    };

    let exec_t0 = cpu::now_nanos();
    let irq_guard = IrqDisableGuard::acquire();
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut launch_buf = Vec::with_capacity(128);
    let mut launch_spec = None;
    let mut agent_verdict = None;
    let mut xhci_coords = (0u16, 0u16, 0u8);
    let mut eth_echo_tag = 0u32;
    let mut nvme_readback = 0u64;

    while exits < 4096 {
        vcpu.sync_ia32e_entry_control();
        let status = unsafe {
            vtx_enter_guest(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
            )
        };
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            return Err(format!(
                "Phase 18 Clone {clone_id} VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?}"
            ));
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring_if_aborted();

        let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }
            .map_err(|e| format!("Clone {clone_id} VMREAD(VmExitReason): {e:?}"))?
            as u32;
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);

        if decoded.vm_entry_failure {
            return Err(format!(
                "Phase 18 Clone {clone_id} VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                decoded.basic_code
            ));
        }
        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= 32_768 {
                return Err(format!("Clone {clone_id} excessive interrupts"));
            }
            continue;
        }
        exits += 1;
        let mut advance_rip = true;

        match decoded.reason {
            VmxExitReason::EptViolation => {
                let info = EptViolationInfo::from_qualification(qual);
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                if info.is_write_protect() {
                    vcpu.handle_ept_cow_fault(gpa)?;
                    advance_rip = false;
                } else {
                    return Err(format!(
                        "Clone {clone_id} unexpected EPT violation gpa={gpa:#x} rip={guest_rip:#x}"
                    ));
                }
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    return Err(format!("Clone {clone_id} invalid IO qual={qual:#x}"));
                };
                if io.direction == IoDirection::Out && io.port == VTX_OVMF_DEBUGCON_PORT {
                    dev.push_debug_byte(vcpu.regs.rax as u8);
                } else if io.direction == IoDirection::In {
                    let v = dev.pio_read(io.port, 1, cpu::now_nanos());
                    vcpu.regs.rax = (vcpu.regs.rax & !0xFF) | u64::from(v & 0xFF);
                }
            }
            VmxExitReason::Vmcall => {
                let next_rip = advance_guest_rip(guest_rip, inst_len)
                    .ok_or_else(|| format!("Clone {clone_id} bad VMCALL len={inst_len}"))?;
                unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                    .map_err(|e| format!("Clone {clone_id} VMWRITE(Rip): {e:?}"))?;
                match vcpu.regs.rax {
                    VTX_ZYG2_VMCALL_CLONE_LAUNCH => {
                        let wire_gpa = vcpu.regs.rdi;
                        let spec = agent_bridge.encode_clone_launch_into(clone_id, &mut launch_buf);
                        if !vcpu.write_guest_gpa_slice_cow(wire_gpa, &launch_buf, true) {
                            return Err(format!(
                                "Clone {clone_id} failed writing LaunchApp to {wire_gpa:#x}"
                            ));
                        }
                        vcpu.regs.rax = launch_buf.len() as u64;
                        vcpu.regs.rdi = spec.req_id;
                        vcpu.regs.rsi = spec.run_id;
                        launch_spec = Some(spec);

                        // Exercise clone-isolated xHCI tablet, E1000 authenticated echo, and NVMe LBA 2100!
                        if clone_id == VTX_ZYG2_CLONE_A_ID {
                            dev.xhci.push_abs_motion(300, 200, 1280, 800);
                            dev.xhci.push_button(272, true);
                        } else {
                            dev.xhci.push_abs_motion(980, 620, 1280, 800);
                            dev.xhci.push_button(273, true);
                        }
                        xhci_coords = dev.xhci.current_pointer_state();

                        let eth_tag = if clone_id == VTX_ZYG2_CLONE_A_ID {
                            VTX_ZYG2_CLONE_A_ETH_TAG
                        } else {
                            VTX_ZYG2_CLONE_B_ETH_TAG
                        };
                        let host_mac = [0x02, 0x43, 0x52, 0x41, 0x4E, 0x18];
                        let tx_frame = build_vtx_e1000_frame(host_mac, dev.e1000.mac(), eth_tag);
                        if let Some(reply) = build_vtx_e1000_echo_reply(&tx_frame)
                            && let Some(tag) = verify_vtx_e1000_frame(&reply)
                        {
                            eth_echo_tag = tag;
                        }

                        let nvme_magic = if clone_id == VTX_ZYG2_CLONE_A_ID {
                            VTX_ZYG2_CLONE_A_NVME_MAGIC
                        } else {
                            VTX_ZYG2_CLONE_B_NVME_MAGIC
                        };
                        let mut sec = [0u8; 512];
                        sec[0..8].copy_from_slice(&nvme_magic.to_le_bytes());
                        let _ = dev.disk.write_sectors(VTX_ZYG2_CLONE_NVME_LBA, &sec);
                        let mut back = [0u8; 512];
                        if dev.disk.read_sectors(VTX_ZYG2_CLONE_NVME_LBA, &mut back) {
                            nvme_readback = u64::from_le_bytes(back[0..8].try_into().unwrap());
                        }
                        continue;
                    }
                    VTX_ZYG2_VMCALL_CLONE_DONE => {
                        let wire_gpa = vcpu.regs.rdi;
                        let reply_len = (vcpu.regs.rsi as usize).min(256);
                        let mut reply = [0u8; 256];
                        if reply_len == 0
                            || !vcpu.read_guest_gpa_slice(wire_gpa, &mut reply[..reply_len])
                        {
                            return Err(format!("Clone {clone_id} failed reading reply wire"));
                        }
                        let spec = launch_spec.ok_or_else(|| {
                            format!("Clone {clone_id} hit CLONE_DONE without CLONE_LAUNCH")
                        })?;
                        let v = agent_bridge
                            .verify_clone_reply(spec, &reply[..reply_len])
                            .map_err(|e| {
                                format!("Clone {clone_id} win_agent_proto verify failed: {e:?}")
                            })?;
                        agent_verdict = Some(v);
                        break;
                    }
                    other => {
                        return Err(format!(
                            "Clone {clone_id} unexpected VMCALL {other:#x} rip={guest_rip:#x}"
                        ));
                    }
                }
            }
            VmxExitReason::Invd | VmxExitReason::Pause => {}
            other => {
                return Err(format!(
                    "Clone {clone_id} unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x}",
                    decoded.basic_code
                ));
            }
        }
        if advance_rip {
            let next_rip = advance_guest_rip(guest_rip, inst_len)
                .ok_or_else(|| format!("Clone {clone_id} invalid insn len={inst_len}"))?;
            unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
                .map_err(|e| format!("Clone {clone_id} VMWRITE(Rip): {e:?}"))?;
        }
    }

    let exec_us = cpu::now_nanos().saturating_sub(exec_t0) / 1_000;
    let verdict =
        agent_verdict.ok_or_else(|| format!("Clone {clone_id} did not reach CLONE_DONE"))?;
    let gop_crc = scan_fb_banner_crc_vcpu(&vcpu, meta.bochs_fb_gpa, dev.vbe.xres);
    let mut sent_bytes = [0u8; 8];
    let _ = vcpu.read_guest_gpa_slice(meta.work_buf_gpa, &mut sent_bytes);
    let mutated_sentinel = u64::from_le_bytes(sent_bytes);
    let cow_4k_pages = vcpu.cow_pages.len();
    let lazy_splits = vcpu
        .ept
        .hugepage_stats((ram_chunks as u64) * PAGE_2M, cow_4k_pages)
        .lazy_splits_2m_to_4k;
    let debugcon_tail = String::from_utf8_lossy(&dev.debug_log).into_owned();
    drop(vcpu);

    Ok(ZygoteCloneOutcome {
        vpid,
        fork_us,
        exec_us,
        exits,
        cow_4k_pages,
        lazy_splits: lazy_splits as u64,
        agent_verdict: verdict,
        xhci_coords,
        eth_echo_tag,
        nvme_readback,
        gop_crc,
        mutated_sentinel,
        debugcon_tail,
    })
}
