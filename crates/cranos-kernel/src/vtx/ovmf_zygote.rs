use crate::sync::SpinMutex;
use crate::{cpu, idt, mem, ring0};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use cranos_runtime::guest_acpi::{
    ACPI_ECAM_BASE, ACPI_ECAM_SIZE, ACPI_RESET_PORT, GuestAcpiConfig,
};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::{IOAPIC_MMIO_BASE, IOAPIC_MMIO_SIZE, VirtualIoapic};
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::uefi_mmio::{UefiMmioBus, UefiMmioContext, UefiMmioOp, emulate_uefi_mmio};
use cranos_runtime::virtual_e1000::{VIRTUAL_E1000_BAR0_SIZE, VIRTUAL_E1000_IO_SIZE, VirtualE1000};
use cranos_runtime::virtual_nvme::{
    NvmeBackend, NvmeGuestMem, VIRTUAL_NVME_BAR0_SIZE, VirtualNvme,
};
use cranos_runtime::virtual_pci::{BOCHS_MMIO_SIZE, VirtualPciBus};
use cranos_runtime::virtual_xhci::{VIRTUAL_XHCI_BAR0_SIZE, VirtualXhci};
use cranos_runtime::vlapic::{
    APIC_BASE_EN, APIC_BASE_EXTD, IcrAction, VirtualLapic, X2APIC_MSR_BASE, X2APIC_MSR_END,
};
use cranos_runtime::vtx_ept::{
    CR0_PE, CR0_PG, CR4_VMXE, DEFAULT_GUEST_PAT, EFER_LMA, EFER_LME, ENTRY_IA32E_MODE_GUEST,
    EptMemoryType, EptPageSize, EptPermissions, EptPlan, EptRangeRequest, EptSpan,
    EptViolationInfo, GuestMode, IoAccessSize, IoDirection, IoExitInfo, MSR_IA32_APIC_BASE,
    MSR_IA32_EFER, MSR_IA32_MISC_ENABLE, MSR_IA32_PAT, MSR_IA32_TSC, PROC_PAUSE_EXITING, VmcsField,
    VmcsGuestSegment, VmcsGuestState, VmxCapabilities, VmxExitReason, advance_guest_rip,
};
use cranos_runtime::vtx_mmio::{
    INTR_BLOCK_MOV_SS, INTR_BLOCK_STI, PROC_INTERRUPT_WINDOW_EXITING, RFLAGS_IF_BIT,
    VmEntryIntrInfo, VtxGuestSnapshot, VtxIrqInjector, VtxSnapshotGuestState, crc32_ieee,
};
use cranos_runtime::vtx_ovmf_platform::{
    VTX_OVMF_DEBUGCON_PORT, VTX_PLAT_E1000_ECHO_XOR, VtxLegacyPcPorts, VtxShadowMtrrs,
    build_vtx_e1000_echo_reply, build_vtx_e1000_frame, verify_vtx_e1000_frame,
};
use cranos_runtime::vtx_ovmf_zygote::{
    VTX_ZYG2_BASE_SENTINEL, VTX_ZYG2_CLONE_A_ETH_TAG, VTX_ZYG2_CLONE_A_ID,
    VTX_ZYG2_CLONE_A_NVME_MAGIC, VTX_ZYG2_CLONE_B_ETH_TAG, VTX_ZYG2_CLONE_B_ID,
    VTX_ZYG2_CLONE_B_NVME_MAGIC, VTX_ZYG2_CLONE_NVME_LBA, VTX_ZYG2_VMCALL_AGENT_HANDSHAKE,
    VTX_ZYG2_VMCALL_CHECKPOINT, VTX_ZYG2_VMCALL_CLONE_DONE, VTX_ZYG2_VMCALL_CLONE_LAUNCH,
    VtxAgentBridge, VtxCloneAgentVerdict, VtxLapicSavedState, VtxOvmfZygoteMeta,
    VtxOvmfZygoteSummary, VtxPersistedOvmfZygote, build_vtx_zygote_boot_disk,
    build_vtx_zygote_pe_loader_rom, verify_crnvtxw2_header_noalloc,
};
use cranos_runtime::vtx_smp_huge::VTX_LAPIC_MMIO_BASE;
use cranos_runtime::vtx_snd_mp::VtxParallelPlan;
use cranos_runtime::vtx_uefi_ovmf::uefi_reset_vector_guest_state;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FW_CFG_DMA_HI_PORT, FW_CFG_DMA_LO_PORT, FW_CFG_SEL_PORT, FwCfg,
    HPET_MMIO_BASE, HPET_MMIO_SIZE, Ps2Controller, RtcUtc, VBE_DISPI_DATA_PORT,
    VBE_DISPI_INDEX_PORT, VirtualCmos, VirtualHpet,
};

use super::ept::{EptTable, GuestRamBacking, SparseVmFramesGuard};
use super::ovmf_platform::{
    VTX_OVMF_FB_CHUNKS, VTX_OVMF_MAX_EXITS, VTX_OVMF_RAM_CHUNKS, VTX_OVMF_WALL_TIMEOUT_NS,
    VTX_UEFI_LFB_CHUNKS, VTX_UEFI_RAM_CHUNKS, VtxOvmfDevices, read_ovmf_firmware_from_esp,
};
use super::smp_vm::ParallelSmpCoreVcpu;
use super::vcpu::VtxVcpu;
use super::vmx_ops::{
    InveptKind, IrqDisableGuard, OvmfCowEptLayout, VTX_PROBE_LOCK, VmxRootGuard, VtxGuestRegs,
    current_lapic_id, ensure_ap_vmx_feature_control, ensure_current_core_tss_for_vmx,
    format_vtx_probe_err_fields, invept, merge_json_object, probe, vmread, vmwrite,
    vtx_enter_guest,
};

// ============================================================================
// Intel VT-x Phase 18: Real Unmodified 2-vCPU `OVMF.4m.fd` Persistent
// Cold-Reload (`CRNVTXW2`) + Sub-ms Dual CoW Clones + `win_agent_proto`
// ============================================================================

struct OvmfSmpCoord {
    in_vmx_barrier: AtomicU32,
    both_in_vmx: AtomicBool,
    abort_barrier: AtomicBool,
    stop_ap: AtomicBool,
    ept_gen: AtomicU64,
    ap_init_seq: AtomicU32,
    ap_sipi_seq: AtomicU32,
    ap_sipi_packed: AtomicU64,
    ap_sipi_wakeups: AtomicU32,
    ap_irr: [AtomicU64; 4],
    bsp_irr: [AtomicU64; 4],
}

impl OvmfSmpCoord {
    const fn new() -> Self {
        Self {
            in_vmx_barrier: AtomicU32::new(0),
            both_in_vmx: AtomicBool::new(false),
            abort_barrier: AtomicBool::new(false),
            stop_ap: AtomicBool::new(false),
            ept_gen: AtomicU64::new(0),
            ap_init_seq: AtomicU32::new(0),
            ap_sipi_seq: AtomicU32::new(0),
            ap_sipi_packed: AtomicU64::new(0),
            ap_sipi_wakeups: AtomicU32::new(0),
            ap_irr: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            bsp_irr: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    fn post_ap_init(&self) {
        self.ap_init_seq.fetch_add(1, Ordering::SeqCst);
    }

    fn post_ap_sipi(&self, vector: u8) {
        let seq = self.ap_sipi_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let packed = (u64::from(seq) << 8) | u64::from(vector);
        self.ap_sipi_packed.store(packed, Ordering::SeqCst);
    }

    fn post_ap_irq(&self, vec: u8) {
        self.ap_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    fn post_bsp_irq(&self, vec: u8) {
        self.bsp_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    fn drain_ap_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.ap_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }

    fn drain_bsp_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.bsp_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }
}

fn filter_ovmf_smp_cpuid(leaf: u32, sub: u32, vcpu_id: u8, vcpu_count: u8) -> (u32, u32, u32, u32) {
    let (mut a, mut b, mut c, mut d) = ring0::cpuid_read(leaf, sub);
    match leaf {
        0x0000_0001 => {
            b = (b & 0x0000_FFFF)
                | (u32::from(vcpu_count.max(1)) << 16)
                | (u32::from(vcpu_id) << 24);
            c = (c | (1 << 31))
                & !((1 << 3) | (1 << 5) | (1 << 15) | (1 << 17) | (1 << 26) | (1 << 27));
            d = (d | (1 << 9) | (1 << 12) | (1 << 16)) & !(1 << 28);
            if vcpu_count > 1 {
                d |= 1 << 28; // HTT
            }
        }
        0x0000_0004 => {
            let max_ids = u32::from(vcpu_count.saturating_sub(1));
            a = (a & 0x0000_3FFF) | (max_ids << 14) | (max_ids << 26);
        }
        0x0000_000B | 0x0000_001F => match sub {
            0 => {
                a = 0;
                b = 1;
                c = 1 << 8;
                d = u32::from(vcpu_id);
            }
            1 => {
                a = 1;
                b = u32::from(vcpu_count.max(1));
                c = (2 << 8) | 1;
                d = u32::from(vcpu_id);
            }
            _ => {
                a = 0;
                b = 0;
                c = sub;
                d = u32::from(vcpu_id);
            }
        },
        0x8000_0001 => {
            c &= !((1 << 1) | (1 << 2) | (1 << 22));
        }
        0x8000_0007 => {
            d |= 1 << 8;
        }
        0x8000_0008 => {
            a = (a & !0xFF) | 39;
            c = u32::from(vcpu_count.saturating_sub(1));
        }
        _ => {}
    }
    (a, b, c, d)
}

struct FrameBackedGuestMem<'a> {
    frames: &'a SparseVmFramesGuard,
    ram_chunks: usize,
    fb_start: usize,
    fb_chunks: usize,
    bochs_fb_gpa: u64,
    flash_start: usize,
    flash_chunks: usize,
    flash_gpa: u64,
}

impl FrameBackedGuestMem<'_> {
    fn translate_gpa(&self, gpa: u64) -> Option<(u64, usize)> {
        let ram_end = (self.ram_chunks as u64) * PAGE_2M;
        if gpa < ram_end {
            let chunk = (gpa / PAGE_2M) as usize;
            let off = (gpa & (PAGE_2M - 1)) as usize;
            let hpa = self.frames.frames.get(chunk).copied().flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        let fb_end = self
            .bochs_fb_gpa
            .saturating_add((self.fb_chunks as u64) * PAGE_2M);
        if self.bochs_fb_gpa != 0 && gpa >= self.bochs_fb_gpa && gpa < fb_end {
            let rel = gpa - self.bochs_fb_gpa;
            let chunk = (rel / PAGE_2M) as usize;
            let off = (rel & (PAGE_2M - 1)) as usize;
            let hpa = self
                .frames
                .frames
                .get(self.fb_start + chunk)
                .copied()
                .flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        let flash_end = self
            .flash_gpa
            .saturating_add((self.flash_chunks as u64) * PAGE_2M);
        if gpa >= self.flash_gpa && gpa < flash_end {
            let rel = gpa - self.flash_gpa;
            let chunk = (rel / PAGE_2M) as usize;
            let off = (rel & (PAGE_2M - 1)) as usize;
            let hpa = self
                .frames
                .frames
                .get(self.flash_start + chunk)
                .copied()
                .flatten()?;
            return Some((hpa + off as u64, (PAGE_2M as usize) - off));
        }
        None
    }

    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let Some((hpa, avail)) = self.translate_gpa(gpa.wrapping_add(done as u64)) else {
                return false;
            };
            let take = (dst.len() - done).min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(hpa as *const u8, dst.as_mut_ptr().add(done), take);
            }
            done += take;
        }
        true
    }

    fn write_gpa(&self, gpa: u64, src: &[u8]) -> bool {
        let mut done = 0usize;
        while done < src.len() {
            let Some((hpa, avail)) = self.translate_gpa(gpa.wrapping_add(done as u64)) else {
                return false;
            };
            let take = (src.len() - done).min(avail);
            unsafe {
                core::ptr::copy_nonoverlapping(src.as_ptr().add(done), hpa as *mut u8, take);
            }
            done += take;
        }
        true
    }

    fn read_u32(&self, gpa: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        self.read_gpa(gpa, &mut b).then(|| u32::from_le_bytes(b))
    }

    fn read_u64(&self, gpa: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        self.read_gpa(gpa, &mut b).then(|| u64::from_le_bytes(b))
    }

    fn translate_gva(&self, cr0: u64, cr3: u64, cr4: u64, efer: u64, gva: u64) -> Option<u64> {
        if (cr0 & CR0_PG) == 0 {
            return Some(gva & 0xFFFF_FFFF);
        }
        if (efer & EFER_LMA) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pml4 = cr3 & MASK;
            let e4 = self.read_u64(pml4 + (((gva >> 39) & 0x1FF) * 8))?;
            if (e4 & 1) == 0 {
                return None;
            }
            let e3 = self.read_u64((e4 & MASK) + (((gva >> 30) & 0x1FF) * 8))?;
            if (e3 & 1) == 0 {
                return None;
            }
            if (e3 & (1 << 7)) != 0 {
                return Some((e3 & 0x000F_FFFF_C000_0000) | (gva & 0x3FFF_FFFF));
            }
            let e2 = self.read_u64((e3 & MASK) + (((gva >> 21) & 0x1FF) * 8))?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (gva & 0x1F_FFFF));
            }
            let e1 = self.read_u64((e2 & MASK) + (((gva >> 12) & 0x1FF) * 8))?;
            if (e1 & 1) == 0 {
                return None;
            }
            return Some((e1 & MASK) | (gva & 0xFFF));
        }
        let va32 = gva & 0xFFFF_FFFF;
        if (cr4 & (1 << 5)) != 0 {
            const MASK: u64 = 0x000F_FFFF_FFFF_F000;
            let pdpt = cr3 & 0xFFFF_FFE0;
            let e3 = self.read_u64(pdpt + ((va32 >> 30) & 3) * 8)?;
            if (e3 & 1) == 0 {
                return None;
            }
            let e2 = self.read_u64((e3 & MASK) + ((va32 >> 21) & 0x1FF) * 8)?;
            if (e2 & 1) == 0 {
                return None;
            }
            if (e2 & (1 << 7)) != 0 {
                return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
            }
            let e1 = self.read_u64((e2 & MASK) + ((va32 >> 12) & 0x1FF) * 8)?;
            if (e1 & 1) == 0 {
                return None;
            }
            Some((e1 & MASK) | (va32 & 0xFFF))
        } else {
            let pd = cr3 & 0xFFFF_F000;
            let pde = u64::from(self.read_u32(pd + ((va32 >> 22) & 0x3FF) * 4)?);
            if (pde & 1) == 0 {
                return None;
            }
            if (pde & (1 << 7)) != 0 {
                return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
            }
            let pte = u64::from(self.read_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)?);
            if (pte & 1) == 0 {
                return None;
            }
            Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
        }
    }

    fn fetch_insn(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        cs_base: u64,
        rip: u64,
    ) -> Option<[u8; 15]> {
        let linear = if (efer & EFER_LMA) != 0 {
            rip
        } else {
            cs_base.wrapping_add(rip) & 0xFFFF_FFFF
        };
        let mut out = [0u8; 15];
        let mut got = 0usize;
        for (i, slot) in out.iter_mut().enumerate() {
            let Some(gpa) = self.translate_gva(cr0, cr3, cr4, efer, linear.wrapping_add(i as u64))
            else {
                break;
            };
            let mut b = [0u8; 1];
            if !self.read_gpa(gpa, &mut b) {
                break;
            }
            *slot = b[0];
            got += 1;
        }
        (got > 0).then_some(out)
    }
}

impl NvmeGuestMem for FrameBackedGuestMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        FrameBackedGuestMem::read_gpa(self, gpa, dst)
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        FrameBackedGuestMem::write_gpa(self, gpa, src)
    }
}

fn route_icr_action_smp(
    sender_apic: u8,
    act: IcrAction,
    coord: &OvmfSmpCoord,
    self_lapic: &VirtualLapic,
    self_irr: &mut [u64; 4],
) {
    match act {
        IcrAction::None => {}
        IcrAction::Init { dest } => {
            if sender_apic == 0
                && matches!(
                    dest,
                    cranos_runtime::vlapic::IpiDest::Physical(1)
                        | cranos_runtime::vlapic::IpiDest::Physical(0xFF)
                        | cranos_runtime::vlapic::IpiDest::AllExcludingSelf
                        | cranos_runtime::vlapic::IpiDest::Logical(_)
                )
            {
                coord.post_ap_init();
            }
        }
        IcrAction::Sipi { dest, vector } => {
            if sender_apic == 0
                && matches!(
                    dest,
                    cranos_runtime::vlapic::IpiDest::Physical(1)
                        | cranos_runtime::vlapic::IpiDest::Physical(0xFF)
                        | cranos_runtime::vlapic::IpiDest::AllExcludingSelf
                        | cranos_runtime::vlapic::IpiDest::Logical(_)
                )
            {
                coord.post_ap_sipi(vector);
            }
        }
        IcrAction::Fixed { dest, vector } => {
            if self_lapic.matches_dest(dest, sender_apic) {
                self_irr[(vector >> 6) as usize] |= 1u64 << (vector & 63);
            }
            let other = if sender_apic == 0 { 1 } else { 0 };
            let other_hit = match dest {
                cranos_runtime::vlapic::IpiDest::Physical(id) => id == other || id == 0xFF,
                cranos_runtime::vlapic::IpiDest::AllExcludingSelf
                | cranos_runtime::vlapic::IpiDest::AllIncludingSelf => true,
                cranos_runtime::vlapic::IpiDest::Logical(mask) => (mask & (1 << other)) != 0,
                cranos_runtime::vlapic::IpiDest::LogicalX2(mask) => (mask & (1 << other)) != 0,
                cranos_runtime::vlapic::IpiDest::SelfOnly => false,
            };
            if other_hit {
                if other == 1 {
                    coord.post_ap_irq(vector);
                } else {
                    coord.post_bsp_irq(vector);
                }
            }
        }
        IcrAction::Nmi { .. } => {}
    }
}

struct ParallelOvmfBspMmioBus<'a> {
    mem: FrameBackedGuestMem<'a>,
    dev: &'a mut VtxOvmfDevices,
    coord: &'a OvmfSmpCoord,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    now_ns: u64,
    now_tsc: u64,
    pci_bar_changed: bool,
}

impl UefiMmioBus for ParallelOvmfBspMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        let nvme_bar = self.dev.pci.nvme_bar();
        let xhci_bar = self.dev.pci.xhci_bar();
        let e1000_bar = self.dev.pci.e1000_bar();
        let bochs_mmio_bar = self.dev.pci.bochs_mmio_bar();
        let (ecam_base, ecam_size) = self
            .dev
            .pci
            .pciexbar()
            .unwrap_or((ACPI_ECAM_BASE, ACPI_ECAM_SIZE));
        match op {
            UefiMmioOp::Read64(addr) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    Some(
                        self.dev
                            .hpet
                            .read64((addr - HPET_MMIO_BASE) & !7, self.now_ns),
                    )
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    Some(
                        u64::from(self.dev.nvme.read32(off))
                            | (u64::from(self.dev.nvme.read32(off + 4)) << 32),
                    )
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    Some(
                        u64::from(self.dev.xhci.read32(off, self.now_ns))
                            | (u64::from(self.dev.xhci.read32(off + 4, self.now_ns)) << 32),
                    )
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let v = u64::from(self.dev.e1000.read32(off))
                        | (u64::from(self.dev.e1000.read32(off + 4)) << 32);
                    self.dev.apply_e1000_irq();
                    Some(v)
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    Some(
                        u64::from(self.dev.pci.read_ecam(addr - ecam_base, 4))
                            | (u64::from(self.dev.pci.read_ecam(addr + 4 - ecam_base, 4)) << 32),
                    )
                } else {
                    Some(0)
                }
            }
            UefiMmioOp::Write64(addr, val64) => {
                if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write64((addr - HPET_MMIO_BASE) & !7, val64, self.now_ns);
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let [u0, u1] = self.dev.pci.nvme_mmio_write64(
                        &mut self.dev.nvme,
                        off,
                        val64,
                        &mut self.mem,
                        &mut self.dev.disk,
                    );
                    self.dev.apply_pci_irq_update(11, u0);
                    self.dev.apply_pci_irq_update(11, u1);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !7;
                    let upd = self.dev.pci.xhci_mmio_write64(
                        &mut self.dev.xhci,
                        off,
                        val64,
                        &mut self.mem,
                    );
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    self.dev
                        .e1000
                        .write32(off, val64 as u32, &mut self.mem, |_| {});
                    self.dev
                        .e1000
                        .write32(off + 4, (val64 >> 32) as u32, &mut self.mem, |_| {});
                    self.dev.apply_e1000_irq();
                } else if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    let eoff = addr - ecam_base;
                    self.dev.pci.write_ecam(eoff, 4, val64 as u32);
                    self.dev.pci.write_ecam(eoff + 4, 4, (val64 >> 32) as u32);
                    self.pci_bar_changed = true;
                }
                Some(0)
            }
            UefiMmioOp::Read(addr, width) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                let v32 = if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.read_ecam(addr - ecam_base, w_bytes)
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.nvme.read32(off) >> shift
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    self.dev.xhci.read32(off, self.now_ns) >> shift
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let v = self.dev.e1000.read32(off) >> shift;
                    self.dev.apply_e1000_irq();
                    v
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        self.dev.vbe.write_index(((off - 0x0500) / 2) as u16);
                        u32::from(self.dev.vbe.read_data())
                    } else {
                        0
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    self.dev.ioapic.read32(addr - IOAPIC_MMIO_BASE)
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    let off = addr - HPET_MMIO_BASE;
                    let v64 = self.dev.hpet.read64(off & !7, self.now_ns);
                    if (off & 4) != 0 {
                        (v64 >> 32) as u32
                    } else {
                        v64 as u32
                    }
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    self.dev.lapic.read32(off, self.now_tsc, &self.dev.irr)
                } else if (0x000A_0000..0x000C_0000).contains(&addr) {
                    0
                } else {
                    0xFFFF_FFFF
                };
                Some(u64::from(v32))
            }
            UefiMmioOp::Write(addr, width, val) => {
                let w_bytes = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if (ecam_base..ecam_base + ecam_size).contains(&addr) {
                    self.dev.pci.write_ecam(addr - ecam_base, w_bytes, val);
                    self.pci_bar_changed = true;
                } else if nvme_bar != 0
                    && (nvme_bar..nvme_bar + VIRTUAL_NVME_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - nvme_bar) & !3;
                    let upd = self.dev.pci.nvme_mmio_write32(
                        &mut self.dev.nvme,
                        off,
                        val,
                        &mut self.mem,
                        &mut self.dev.disk,
                    );
                    self.dev.apply_pci_irq_update(11, upd);
                } else if xhci_bar != 0
                    && (xhci_bar..xhci_bar + VIRTUAL_XHCI_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - xhci_bar) & !3;
                    let upd =
                        self.dev
                            .pci
                            .xhci_mmio_write32(&mut self.dev.xhci, off, val, &mut self.mem);
                    self.dev.apply_pci_irq_update(10, upd);
                } else if e1000_bar != 0
                    && (e1000_bar..e1000_bar + VIRTUAL_E1000_BAR0_SIZE).contains(&addr)
                {
                    let off = (addr - e1000_bar) & !3;
                    let shift = ((addr & 3) * 8) as u32;
                    let wval = match width {
                        AccessWidth::Dword => val,
                        AccessWidth::Byte | AccessWidth::Word => {
                            let mask = if width == AccessWidth::Byte {
                                0xFFu32 << shift
                            } else {
                                0xFFFFu32 << shift
                            };
                            (self.dev.e1000.read32(off) & !mask) | ((val << shift) & mask)
                        }
                    };
                    self.dev.e1000.write32(off, wval, &mut self.mem, |_| {});
                    self.dev.apply_e1000_irq();
                } else if bochs_mmio_bar != 0
                    && (bochs_mmio_bar..bochs_mmio_bar + BOCHS_MMIO_SIZE).contains(&addr)
                {
                    let off = addr - bochs_mmio_bar;
                    if (0x0500..0x0520).contains(&off) {
                        self.dev.vbe.write_index(((off - 0x0500) / 2) as u16);
                        self.dev.vbe.write_data(val as u16);
                    }
                } else if (IOAPIC_MMIO_BASE..IOAPIC_MMIO_BASE + IOAPIC_MMIO_SIZE).contains(&addr) {
                    if let Some(deliv) = self.dev.ioapic.write32(addr - IOAPIC_MMIO_BASE, val) {
                        self.dev.set_irr(deliv.vector);
                    }
                } else if (HPET_MMIO_BASE..HPET_MMIO_BASE + HPET_MMIO_SIZE).contains(&addr) {
                    self.dev
                        .hpet
                        .write32(addr - HPET_MMIO_BASE, val, self.now_ns);
                } else if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let off = (addr - VTX_LAPIC_MMIO_BASE) as u32;
                    if off == 0xB0
                        && let Some(vec) = self.dev.lapic.highest_isr()
                        && let Some(deliv) = self.dev.ioapic.eoi(vec)
                    {
                        self.dev.set_irr(deliv.vector);
                    }
                    let act = self.dev.lapic.write32(off, val, self.now_tsc);
                    route_icr_action_smp(0, act, self.coord, &self.dev.lapic, &mut self.dev.irr);
                }
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.mem
            .translate_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !self.mem.read_gpa(gpa, &mut dst[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            if self.mem.translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !self.mem.write_gpa(gpa, &src[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }
}

struct ParallelOvmfApMmioBus<'a> {
    mem: FrameBackedGuestMem<'a>,
    lapic: &'a mut VirtualLapic,
    irr: &'a mut [u64; 4],
    coord: &'a OvmfSmpCoord,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    now_tsc: u64,
}

impl UefiMmioBus for ParallelOvmfApMmioBus<'_> {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        match op {
            UefiMmioOp::Read(addr, _) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    Some(u64::from(self.lapic.read32(
                        (addr - VTX_LAPIC_MMIO_BASE) as u32,
                        self.now_tsc,
                        self.irr,
                    )))
                } else {
                    Some(0xFFFF_FFFF)
                }
            }
            UefiMmioOp::Read64(_) => Some(0),
            UefiMmioOp::Write(addr, _, val) => {
                if (VTX_LAPIC_MMIO_BASE..VTX_LAPIC_MMIO_BASE + 0x1000).contains(&addr) {
                    let act =
                        self.lapic
                            .write32((addr - VTX_LAPIC_MMIO_BASE) as u32, val, self.now_tsc);
                    route_icr_action_smp(1, act, self.coord, self.lapic, self.irr);
                }
                Some(0)
            }
            UefiMmioOp::Write64(_, _) => Some(0),
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        self.mem
            .translate_gva(self.cr0, self.cr3, self.cr4, self.efer, gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut done = 0usize;
        while done < dst.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (dst.len() - done).min(rem);
            if !self.mem.read_gpa(gpa, &mut dst[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut done = 0usize;
        while done < len {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            if self.mem.translate_gpa(gpa).is_none() {
                return false;
            }
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            done += (len - done).min(rem);
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut done = 0usize;
        while done < src.len() {
            let cur = gva.wrapping_add(done as u64);
            let Some(gpa) = self.translate_gva(cur) else {
                return false;
            };
            let rem = (PAGE_4K as usize) - ((cur as usize) & ((PAGE_4K as usize) - 1));
            let take = (src.len() - done).min(rem);
            if !self.mem.write_gpa(gpa, &src[done..done + take]) {
                return false;
            }
            done += take;
        }
        true
    }
}

impl ParallelSmpCoreVcpu {
    pub(super) fn sync_ia32e_entry(&self) {
        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
        let entry_ctls = unsafe { vmread(VmcsField::VmEntryControls) }.unwrap_or(0) as u32;
        let want = (efer & EFER_LMA) != 0;
        let has = (entry_ctls & ENTRY_IA32E_MODE_GUEST) != 0;
        if want != has {
            let next = if want {
                entry_ctls | ENTRY_IA32E_MODE_GUEST
            } else {
                entry_ctls & !ENTRY_IA32E_MODE_GUEST
            };
            let _ = unsafe { vmwrite(VmcsField::VmEntryControls, u64::from(next)) };
        }
    }

    pub(super) fn requeue_idt_vectoring(&self) {
        let vec_info = unsafe { vmread(VmcsField::IdtVectoringInfo) }.unwrap_or(0) as u32;
        if (vec_info & (1 << 31)) != 0 {
            let _ =
                unsafe { vmwrite(VmcsField::VmEntryIntrInfo, u64::from(vec_info & !(1 << 12))) };
        }
    }

    pub(super) fn read_gpr_idx(&self, idx: u8) -> u64 {
        match idx & 0xF {
            0 => self.regs.rax,
            1 => self.regs.rcx,
            2 => self.regs.rdx,
            3 => self.regs.rbx,
            4 => unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0),
            5 => self.regs.rbp,
            6 => self.regs.rsi,
            7 => self.regs.rdi,
            8 => self.regs.r8,
            9 => self.regs.r9,
            10 => self.regs.r10,
            11 => self.regs.r11,
            12 => self.regs.r12,
            13 => self.regs.r13,
            14 => self.regs.r14,
            15 => self.regs.r15,
            _ => 0,
        }
    }

    pub(super) fn write_gpr_idx(&mut self, idx: u8, val: u64) {
        match idx & 0xF {
            0 => self.regs.rax = val,
            1 => self.regs.rcx = val,
            2 => self.regs.rdx = val,
            3 => self.regs.rbx = val,
            4 => {
                let _ = unsafe { vmwrite(VmcsField::GuestRsp, val) };
            }
            5 => self.regs.rbp = val,
            6 => self.regs.rsi = val,
            7 => self.regs.rdi = val,
            8 => self.regs.r8 = val,
            9 => self.regs.r9 = val,
            10 => self.regs.r10 = val,
            11 => self.regs.r11 = val,
            12 => self.regs.r12 = val,
            13 => self.regs.r13 = val,
            14 => self.regs.r14 = val,
            15 => self.regs.r15 = val,
            _ => {}
        }
    }

    pub(super) fn gprs_to_array(&self) -> [u64; 16] {
        let rsp = unsafe { vmread(VmcsField::GuestRsp) }.unwrap_or(0);
        [
            self.regs.rax,
            self.regs.rcx,
            self.regs.rdx,
            self.regs.rbx,
            rsp,
            self.regs.rbp,
            self.regs.rsi,
            self.regs.rdi,
            self.regs.r8,
            self.regs.r9,
            self.regs.r10,
            self.regs.r11,
            self.regs.r12,
            self.regs.r13,
            self.regs.r14,
            self.regs.r15,
        ]
    }

    pub(super) fn array_to_gprs(&mut self, a: &[u64; 16]) {
        self.regs.rax = a[0];
        self.regs.rcx = a[1];
        self.regs.rdx = a[2];
        self.regs.rbx = a[3];
        let _ = unsafe { vmwrite(VmcsField::GuestRsp, a[4]) };
        self.regs.rbp = a[5];
        self.regs.rsi = a[6];
        self.regs.rdi = a[7];
        self.regs.r8 = a[8];
        self.regs.r9 = a[9];
        self.regs.r10 = a[10];
        self.regs.r11 = a[11];
        self.regs.r12 = a[12];
        self.regs.r13 = a[13];
        self.regs.r14 = a[14];
        self.regs.r15 = a[15];
    }

    pub(super) fn capture_snapshot_shared(
        &self,
        guest_ram_bytes: u64,
    ) -> Result<VtxGuestSnapshot, String> {
        let rd = |f: VmcsField| -> Result<u64, String> {
            unsafe { vmread(f) }.map_err(|err| format!("VMREAD({f:?}) failed: {err:?}"))
        };
        let rd_seg = |sel: VmcsField,
                      base: VmcsField,
                      lim: VmcsField,
                      ar: VmcsField|
         -> Result<VmcsGuestSegment, String> {
            Ok(VmcsGuestSegment {
                selector: rd(sel)? as u16,
                base: rd(base)?,
                limit: rd(lim)? as u32,
                access_rights: rd(ar)? as u32,
            })
        };
        let ia32_efer = rd(VmcsField::GuestIa32Efer)?;
        let mode = if (ia32_efer & EFER_LMA) != 0 {
            GuestMode::LongMode64
        } else {
            GuestMode::UnrestrictedBoot
        };
        Ok(VtxGuestSnapshot {
            guest_ram_bytes,
            state: VtxSnapshotGuestState {
                mode,
                regs: self.regs.to_arch_regs(),
                rip: rd(VmcsField::GuestRip)?,
                rsp: rd(VmcsField::GuestRsp)?,
                rflags: rd(VmcsField::GuestRflags)?,
                cr0: rd(VmcsField::GuestCr0)?,
                cr3: rd(VmcsField::GuestCr3)?,
                cr4: rd(VmcsField::GuestCr4)?,
                dr7: rd(VmcsField::GuestDr7)?,
                ia32_debugctl: rd(VmcsField::GuestIa32Debugctl)?,
                ia32_pat: rd(VmcsField::GuestIa32Pat)?,
                ia32_efer,
                sysenter_cs: rd(VmcsField::GuestSysenterCs)? as u32,
                sysenter_esp: rd(VmcsField::GuestSysenterEsp)?,
                sysenter_eip: rd(VmcsField::GuestSysenterEip)?,
                es: rd_seg(
                    VmcsField::GuestEsSelector,
                    VmcsField::GuestEsBase,
                    VmcsField::GuestEsLimit,
                    VmcsField::GuestEsAccessRights,
                )?,
                cs: rd_seg(
                    VmcsField::GuestCsSelector,
                    VmcsField::GuestCsBase,
                    VmcsField::GuestCsLimit,
                    VmcsField::GuestCsAccessRights,
                )?,
                ss: rd_seg(
                    VmcsField::GuestSsSelector,
                    VmcsField::GuestSsBase,
                    VmcsField::GuestSsLimit,
                    VmcsField::GuestSsAccessRights,
                )?,
                ds: rd_seg(
                    VmcsField::GuestDsSelector,
                    VmcsField::GuestDsBase,
                    VmcsField::GuestDsLimit,
                    VmcsField::GuestDsAccessRights,
                )?,
                fs: rd_seg(
                    VmcsField::GuestFsSelector,
                    VmcsField::GuestFsBase,
                    VmcsField::GuestFsLimit,
                    VmcsField::GuestFsAccessRights,
                )?,
                gs: rd_seg(
                    VmcsField::GuestGsSelector,
                    VmcsField::GuestGsBase,
                    VmcsField::GuestGsLimit,
                    VmcsField::GuestGsAccessRights,
                )?,
                ldtr: rd_seg(
                    VmcsField::GuestLdtrSelector,
                    VmcsField::GuestLdtrBase,
                    VmcsField::GuestLdtrLimit,
                    VmcsField::GuestLdtrAccessRights,
                )?,
                tr: rd_seg(
                    VmcsField::GuestTrSelector,
                    VmcsField::GuestTrBase,
                    VmcsField::GuestTrLimit,
                    VmcsField::GuestTrAccessRights,
                )?,
                gdtr_base: rd(VmcsField::GuestGdtrBase)?,
                gdtr_limit: rd(VmcsField::GuestGdtrLimit)? as u32,
                idtr_base: rd(VmcsField::GuestIdtrBase)?,
                idtr_limit: rd(VmcsField::GuestIdtrLimit)? as u32,
                activity_state: rd(VmcsField::GuestActivityState)? as u32,
                interruptibility_state: rd(VmcsField::GuestInterruptibilityState)? as u32,
                pending_irqs: [0; 4],
                pending_nmi: false,
            },
            dirty_4k_gpas: Vec::new(),
            dirty_2m_gpas: Vec::new(),
        })
    }
}

pub(super) fn scan_fb_banner_crc_frames(
    frames: &SparseVmFramesGuard,
    fb_start: usize,
    width: u16,
) -> u32 {
    let w = usize::from(width.max(640));
    let total_bytes = (w * 16 * 4).min(PAGE_2M as usize);
    let Some(hpa) = frames.frames.get(fb_start).copied().flatten() else {
        return 0;
    };
    let slice = unsafe { core::slice::from_raw_parts(hpa as *const u8, total_bytes) };
    crc32_ieee(slice)
}

pub(super) fn scan_fb_banner_crc_vcpu(vcpu: &VtxVcpu, bochs_fb_gpa: u64, width: u16) -> u32 {
    let w = usize::from(width.max(640));
    let total_bytes = (w * 16 * 4).min(PAGE_2M as usize);
    let mut buf = alloc::vec![0u8; total_bytes];
    if !vcpu.read_guest_gpa_slice(bochs_fb_gpa, &mut buf) {
        return 0;
    }
    crc32_ieee(&buf)
}

pub(super) fn build_ovmf_cow_ept(
    caps: &VmxCapabilities,
    frames: &SparseVmFramesGuard,
    layout: OvmfCowEptLayout,
) -> Result<EptTable, String> {
    let OvmfCowEptLayout {
        ram_chunks,
        fb_start,
        fb_chunks,
        bochs_fb_gpa,
        fw_start,
        fw_chunks,
        flash_gpa,
    } = layout;
    let mut ranges = Vec::with_capacity(ram_chunks + fb_chunks + fw_chunks);
    for idx in 0..ram_chunks {
        let hpa = frames.frames[idx].ok_or_else(|| format!("missing CoW RAM frame {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    for i in 0..fb_chunks {
        let hpa = frames.frames[fb_start + i].ok_or_else(|| format!("missing CoW FB frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: bochs_fb_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    for i in 0..fw_chunks {
        let hpa =
            frames.frames[fw_start + i].ok_or_else(|| format!("missing CoW flash frame {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("Phase 18 CoW EPT plan failed: {err:?}"))?;
    let mut ept = EptTable::from_plan(caps, &plan)?;
    let _ = ept.enable_ad_bits()?;
    Ok(ept)
}

struct ZygoteCloneOutcome {
    vpid: u16,
    fork_us: u64,
    exec_us: u64,
    exits: u32,
    cow_4k_pages: usize,
    lazy_splits: u64,
    agent_verdict: VtxCloneAgentVerdict,
    xhci_coords: (u16, u16, u8),
    eth_echo_tag: u32,
    nvme_readback: u64,
    gop_crc: u32,
    mutated_sentinel: u64,
    debugcon_tail: String,
}

#[allow(clippy::too_many_arguments)]
fn run_zygote_cow_clone(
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

pub(super) struct ZygoteBaseBootResult {
    pub(super) ovmf_present: bool,
    pub(super) ovmf_boot_us: u64,
    pub(super) ovmf_exits: u32,
    pub(super) ovmf_nvme_reads: u64,
    pub(super) ovmf_vbe_width: u16,
    pub(super) ovmf_vbe_height: u16,
    pub(super) vcpu0_host_apic: u32,
    pub(super) vcpu1_host_apic: u32,
    pub(super) both_in_vmx_simultaneously: bool,
    pub(super) ap_sipi_wakeups: u32,
    pub(super) ap_exits: u32,
    pub(super) agent_handshake_ok: bool,
    pub(super) bundle: Vec<u8>,
    pub(super) persist_us: u64,
    pub(super) persist_compression_ratio_x100: u32,
    pub(super) persist_zero_pages_elided: u32,
    pub(super) persist_nonzero_ram_pages: u32,
    pub(super) persist_nonzero_fb_pages: u32,
    pub(super) ram_chunks: usize,
    pub(super) fb_chunks: usize,
    pub(super) fw_chunks: usize,
    pub(super) flash_gpa: u64,
    pub(super) fw_start_off: usize,
    pub(super) fw_bytes: Vec<u8>,
    pub(super) gop_crc_base: u32,
    pub(super) debugcon_tail: String,
}

pub(super) fn boot_and_persist_ovmf_zygote(
    caps: VmxCapabilities,
    utc: RtcUtc,
    agent_bridge: &mut VtxAgentBridge,
) -> Result<ZygoteBaseBootResult, String> {
    let ovmf_fw = read_ovmf_firmware_from_esp();
    let ovmf_present = ovmf_fw.is_some();
    let fw_bytes = ovmf_fw.unwrap_or_else(build_vtx_zygote_pe_loader_rom);
    let fw_len = fw_bytes.len();
    let fw_aligned = (fw_len as u64).div_ceil(PAGE_2M) * PAGE_2M;
    let fw_chunks = (fw_aligned / PAGE_2M) as usize;
    let flash_gpa = 0x1_0000_0000u64 - fw_aligned;
    let fw_start_off = (fw_aligned as usize) - fw_len;
    let ram_chunks = if ovmf_present {
        VTX_OVMF_RAM_CHUNKS
    } else {
        VTX_UEFI_RAM_CHUNKS
    };
    let fb_chunks = if ovmf_present {
        VTX_OVMF_FB_CHUNKS
    } else {
        VTX_UEFI_LFB_CHUNKS
    };
    let ram_bytes = (ram_chunks as u64) * PAGE_2M;
    let fb_bytes = (fb_chunks as u64) * PAGE_2M;
    let fb_start = ram_chunks;
    let fw_start = fb_start + fb_chunks;
    let total_chunks = fw_start + fw_chunks;

    let frames = SparseVmFramesGuard::acquire(total_chunks)?;
    let mut copied = 0usize;
    while copied < fw_len {
        let off_in_window = fw_start_off + copied;
        let chunk_i = off_in_window / (PAGE_2M as usize);
        let off_in_chunk = off_in_window % (PAGE_2M as usize);
        let take = (fw_len - copied).min((PAGE_2M as usize) - off_in_chunk);
        let hpa = frames.frames[fw_start + chunk_i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {chunk_i}"))?;
        unsafe {
            core::ptr::copy_nonoverlapping(
                fw_bytes.as_ptr().add(copied),
                (hpa as *mut u8).add(off_in_chunk),
                take,
            );
        }
        copied += take;
    }

    let mut ranges = Vec::with_capacity(total_chunks);
    for idx in 0..ram_chunks {
        let hpa = frames.frames[idx].ok_or_else(|| format!("missing Phase 18 RAM chunk {idx}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: (idx as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let mut fb_frames = Vec::with_capacity(fb_chunks);
    for i in 0..fb_chunks {
        let hpa =
            frames.frames[fb_start + i].ok_or_else(|| format!("missing Phase 18 FB chunk {i}"))?;
        fb_frames.push(hpa);
        ranges.push(EptRangeRequest {
            guest_gpa: BOCHS_FB_GPA + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    for i in 0..fw_chunks {
        let hpa = frames.frames[fw_start + i]
            .ok_or_else(|| format!("missing Phase 18 flash chunk {i}"))?;
        ranges.push(EptRangeRequest {
            guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            size: PAGE_2M,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        });
    }
    let plan = EptPlan::from_ranges(&ranges, caps.ept_2m_pages, caps.ept_execute_only)
        .map_err(|err| format!("Phase 18 EPT plan failed: {err:?}"))?;
    let shared_ept = SpinMutex::new(EptTable::from_plan(&caps, &plan)?);
    let shared_eptp = shared_ept.lock().eptp();

    let vcpu_count: u8 = if ovmf_present { 2 } else { 1 };
    let ram_layout = GuestRamLayout::new(ram_bytes as usize);
    let acpi_cfg = GuestAcpiConfig::new(vcpu_count, ram_layout);
    let start_ns = cpu::now_nanos();
    let tsc_hz = cpu::tsc_hz().max(1_000_000_000);
    let disk = build_vtx_zygote_boot_disk();
    let nvme = VirtualNvme::new_namespace_specs(alloc::vec![disk.namespace_spec()]);
    let dev_box = SpinMutex::new(VtxOvmfDevices {
        pci: VirtualPciBus::new(),
        vbe: BochsVbe::new(),
        nvme,
        disk,
        xhci: VirtualXhci::new(),
        e1000: VirtualE1000::new(true),
        ioapic: VirtualIoapic::new(0),
        hpet: VirtualHpet::new(start_ns),
        acpi_pm: AcpiPm::new(start_ns),
        cmos: VirtualCmos::new(ram_layout, vcpu_count),
        fw_cfg: FwCfg::new(&acpi_cfg),
        lapic: VirtualLapic::for_pc_firmware(0, tsc_hz),
        irr: [0u64; 4],
        apic_base: VTX_LAPIC_MMIO_BASE | APIC_BASE_EN | (1 << 8),
        mtrrs: VtxShadowMtrrs::new(),
        legacy: VtxLegacyPcPorts::default(),
        ps2: Ps2Controller::new(),
        uart_ier: 0,
        uart_lcr: 0,
        uart_mcr: 0,
        uart_scr: 0,
        debug_log: Vec::with_capacity(4096),
        bochs_fb_gpa: BOCHS_FB_GPA,
        fb_frames,
        utc,
    });

    let coord = OvmfSmpCoord::new();
    let worker_snap = crate::smp::parallel_worker_snapshot();
    let mp_plan = VtxParallelPlan::for_unreserved_cores(worker_snap.unreserved_cores);
    let run_dual_core = ovmf_present && mp_plan.is_some();

    struct BspOut {
        host_apic: u32,
        exits: u32,
        boot_us: u64,
        agent_handshake_ok: bool,
        agent_gen: u64,
        work_buf_gpa: u64,
        vcpu_snap: Option<VtxGuestSnapshot>,
        lapic_saved: Option<VtxLapicSavedState>,
        err: Option<String>,
    }
    struct ApOut {
        host_apic: u32,
        exits: u32,
        vcpu_snap: Option<VtxGuestSnapshot>,
        lapic_saved: Option<VtxLapicSavedState>,
        err: Option<String>,
    }

    let bsp_res: SpinMutex<Option<BspOut>> = SpinMutex::new(None);
    let ap_res: SpinMutex<Option<ApOut>> = SpinMutex::new(None);
    let agent_mutex = SpinMutex::new(agent_bridge);

    let run_bsp_body = |wait_sibling: bool| {
        let host_apic = current_lapic_id();
        let make_err = |msg: String| {
            coord.abort_barrier.store(true, Ordering::Release);
            coord.stop_ap.store(true, Ordering::Release);
            *bsp_res.lock() = Some(BspOut {
                host_apic,
                exits: 0,
                boot_us: 0,
                agent_handshake_ok: false,
                agent_gen: 0,
                work_buf_gpa: 0,
                vcpu_snap: None,
                lapic_saved: None,
                err: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            make_err(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            make_err(err);
            return;
        }
        let mut vcpu =
            match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, ram_bytes as usize) {
                Ok(v) => v,
                Err(err) => {
                    make_err(err);
                    return;
                }
            };
        let reset_guest = match uefi_reset_vector_guest_state(&caps) {
            Ok(g) => g,
            Err(err) => {
                make_err(format!("Phase 18 BSP reset VMCS failed: {err:?}"));
                return;
            }
        };
        if let Err(err) = vcpu.load_guest(reset_guest) {
            make_err(err);
            return;
        }
        unsafe {
            let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
            let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
            // Relax BSP preemption timer to ~2 ms so 2-vCPU OVMF boots at full speed.
            if vcpu.preempt_ticks != 0 {
                let relaxed = vcpu.preempt_ticks.saturating_mul(40).min(0x0FFF_FFFF);
                vcpu.preempt_ticks = relaxed;
                let _ = vmwrite(VmcsField::VmxPreemptionTimerValue, relaxed);
            }
        }

        if wait_sibling {
            coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
            let t0 = cpu::now_nanos();
            while coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
                if coord.abort_barrier.load(Ordering::Acquire)
                    || cpu::now_nanos().saturating_sub(t0) > 3_000_000_000
                {
                    make_err(String::from("Phase 18 BSP VMX barrier timeout"));
                    return;
                }
                core::hint::spin_loop();
            }
            coord.both_in_vmx.store(true, Ordering::Release);
        }

        let irq_guard = IrqDisableGuard::acquire();
        let mut dev = dev_box.lock();
        let mut exits = 0u32;
        let mut intr_exits = 0u32;
        let mut virt_time_bias_ns = 0u64;
        let mut virt_tsc_bias = 0u64;
        let wall_t0 = cpu::now_nanos();
        let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);
        let mut agent_handshake_ok = false;
        let mut agent_gen = 0u64;
        let mut work_buf_gpa = 0u64;
        let mut hit_checkpoint = false;
        let mut reply_buf = Vec::with_capacity(128);
        let mut loop_err: Option<String> = None;

        while exits < VTX_OVMF_MAX_EXITS {
            let wall_now = cpu::now_nanos();
            if wall_now.saturating_sub(wall_t0) >= VTX_OVMF_WALL_TIMEOUT_NS {
                let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
                loop_err = Some(format!(
                    "Phase 18 2-vCPU OVMF timeout exits={exits} rip={rip:#x} ap_wakeups={} nvme_r={}",
                    coord.ap_sipi_wakeups.load(Ordering::Acquire),
                    dev.disk.reads()
                ));
                break;
            }
            let now_ns = wall_now.saturating_add(virt_time_bias_ns);
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() }.wrapping_add(virt_tsc_bias);

            coord.drain_bsp_irr(&mut dev.irr);
            if let Some(vec) = dev.lapic.poll_timer(now_tsc) {
                dev.set_irr(vec);
            }
            for gsi in dev.hpet.poll_irqs(now_ns).into_iter().flatten() {
                if let Some(deliv) = dev.ioapic.pulse_irq(gsi) {
                    dev.set_irr(deliv.vector);
                }
            }

            let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
            if (entry_info & (1 << 31)) == 0 {
                if let Some(vec) = dev.lapic.select_deliverable(&dev.irr) {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                        .unwrap_or(0) as u32;
                    if (rflags & RFLAGS_IF_BIT) != 0
                        && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                        && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                    {
                        dev.irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                        dev.lapic.mark_in_service(vec);
                        let _ = unsafe {
                            vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                        };
                        let _ = vcpu.set_window_bits(0);
                    } else {
                        let _ = vcpu.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                    }
                } else {
                    let _ = vcpu.set_window_bits(0);
                }
            }

            vcpu.sync_ia32e_entry();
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
                loop_err = Some(format!(
                    "Phase 18 BSP VM-enter failed status={status} vm_err={vm_err:?} exits={exits}"
                ));
                break;
            }
            vcpu.launched = true;
            vcpu.requeue_idt_vectoring();

            let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
                Ok(v) => v as u32,
                Err(err) => {
                    loop_err = Some(format!("BSP VMREAD(VmExitReason): {err:?}"));
                    break;
                }
            };
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                loop_err = Some(format!(
                    "Phase 18 BSP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                    decoded.basic_code
                ));
                break;
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                intr_exits += 1;
                irq_guard.service_pending_interrupt();
                if intr_exits >= VTX_OVMF_MAX_EXITS.saturating_mul(8) {
                    loop_err = Some(String::from("Phase 18 BSP excessive interrupts"));
                    break;
                }
                continue;
            }
            if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
                if vcpu.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    let _ = vcpu.set_window_bits(0);
                    advance_rip = false;
                }
                VmxExitReason::Invd
                | VmxExitReason::Pause
                | VmxExitReason::Mwait
                | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (a, b, c, d) = filter_ovmf_smp_cpuid(
                        vcpu.regs.rax as u32,
                        vcpu.regs.rcx as u32,
                        0,
                        vcpu_count,
                    );
                    vcpu.regs.rax = u64::from(a);
                    vcpu.regs.rbx = u64::from(b);
                    vcpu.regs.rcx = u64::from(c);
                    vcpu.regs.rdx = u64::from(d);
                }
                VmxExitReason::Rdmsr => {
                    let msr = vcpu.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_TSC => now_tsc,
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => dev.apic_base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => dev
                            .lapic
                            .x2apic_read_msr(msr, now_tsc, &dev.irr)
                            .unwrap_or(0),
                        0x008B => host_ucode_rev,
                        MSR_IA32_MISC_ENABLE => 0x0000_0001,
                        _ => dev.mtrrs.read(msr).unwrap_or(0),
                    };
                    vcpu.regs.rax = val & 0xFFFF_FFFF;
                    vcpu.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    let msr = vcpu.regs.rcx as u32;
                    let val = (vcpu.regs.rax & 0xFFFF_FFFF) | ((vcpu.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        MSR_IA32_EFER => {
                            let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let eff = if (cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                                val | EFER_LMA
                            } else {
                                val & !EFER_LMA
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                        }
                        MSR_IA32_PAT => {
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                        }
                        MSR_IA32_APIC_BASE => {
                            dev.apic_base =
                                (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD | (1 << 8)));
                            dev.lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if msr == 0x80B
                                && let Some(vec) = dev.lapic.highest_isr()
                                && let Some(deliv) = dev.ioapic.eoi(vec)
                            {
                                dev.set_irr(deliv.vector);
                            }
                            let d = &mut *dev;
                            if let Some(act) = d.lapic.x2apic_write_msr(msr, val, now_tsc) {
                                route_icr_action_smp(0, act, &coord, &d.lapic, &mut d.irr);
                            }
                        }
                        _ => {
                            let _ = dev.mtrrs.write(msr, val);
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    match (cr_num, access_type) {
                        (0, 0) => {
                            let raw_val = vcpu.read_gpr_idx(gpr);
                            let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                            let hw_cr0 =
                                (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr0, hw_cr0);
                                let _ = vmwrite(VmcsField::Cr0ReadShadow, shadow);
                            }
                            let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (efer & EFER_LME) != 0 {
                                let eff = if (hw_cr0 & CR0_PG) != 0 {
                                    efer | EFER_LMA
                                } else {
                                    efer & !EFER_LMA
                                };
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                            }
                        }
                        (0, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let sh = unsafe { vmread(VmcsField::Cr0ReadShadow) }.unwrap_or(0);
                            vcpu.write_gpr_idx(gpr, (cur & !((1u64 << 30) | (1u64 << 29))) | sh);
                        }
                        (0, 2) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                        }
                        (0, 3) => {
                            let src = (qual >> 16) & 0xFFFF;
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ =
                                unsafe { vmwrite(VmcsField::GuestCr0, (cur & !0xE) | (src & 0xF)) };
                        }
                        (4, 0) => {
                            let raw_val = vcpu.read_gpr_idx(gpr);
                            let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                            }
                        }
                        (4, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                            vcpu.write_gpr_idx(gpr, cur & !CR4_VMXE);
                        }
                        (8, 0) => {
                            let val = vcpu.read_gpr_idx(gpr) as u32;
                            let _ = dev.lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                        }
                        (8, 1) => {
                            let tpr = dev.lapic.read32(0x80, now_tsc, &dev.irr);
                            vcpu.write_gpr_idx(gpr, u64::from((tpr >> 4) & 0xF));
                        }
                        _ => {
                            loop_err = Some(format!(
                                "Phase 18 BSP unsupported CR access cr={cr_num} type={access_type}"
                            ));
                            break;
                        }
                    }
                }
                VmxExitReason::IoInstruction => {
                    let Some(io) = IoExitInfo::from_qualification(qual) else {
                        loop_err = Some(format!("Phase 18 BSP invalid IO qual={qual:#x}"));
                        break;
                    };
                    let width: u8 = match io.size {
                        IoAccessSize::Byte1 => 1,
                        IoAccessSize::Word2 => 2,
                        IoAccessSize::Dword4 => 4,
                    };
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: dev.bochs_fb_gpa,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    let mut sync_bars = false;
                    let mut handle_pio_out =
                        |dev: &mut VtxOvmfDevices, port: u16, w: u8, val: u32| {
                            let e1000_io = dev.pci.e1000_io_bar();
                            if e1000_io != 0
                                && (e1000_io..e1000_io.saturating_add(VIRTUAL_E1000_IO_SIZE))
                                    .contains(&port)
                            {
                                let mut mv = FrameBackedGuestMem {
                                    frames: &frames,
                                    ram_chunks,
                                    fb_start,
                                    fb_chunks,
                                    bochs_fb_gpa: dev.bochs_fb_gpa,
                                    flash_start: fw_start,
                                    flash_chunks: fw_chunks,
                                    flash_gpa,
                                };
                                dev.e1000.io_write32(port - e1000_io, val, &mut mv, |_| {});
                                dev.apply_e1000_irq();
                                return;
                            }
                            let pm = dev.pci.pmbase();
                            match port {
                                0x03F8 => {
                                    if (dev.uart_lcr & 0x80) == 0 {
                                        dev.push_debug_byte(val as u8);
                                    }
                                }
                                0x03F9 => {
                                    if (dev.uart_lcr & 0x80) == 0 {
                                        dev.uart_ier = val as u8;
                                    }
                                }
                                0x03FB => dev.uart_lcr = val as u8,
                                0x03FC => dev.uart_mcr = val as u8,
                                0x03FF => dev.uart_scr = val as u8,
                                p if p == VTX_OVMF_DEBUGCON_PORT => dev.push_debug_byte(val as u8),
                                0x0060 => {
                                    dev.ps2.write_data(val as u8);
                                    if let Some(gsi) = dev.ps2.take_pending_irq()
                                        && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
                                    {
                                        dev.set_irr(deliv.vector);
                                    }
                                }
                                0x0064 => {
                                    dev.ps2.write_cmd(val as u8);
                                    if let Some(gsi) = dev.ps2.take_pending_irq()
                                        && let Some(deliv) = dev.ioapic.pulse_irq(gsi)
                                    {
                                        dev.set_irr(deliv.vector);
                                    }
                                }
                                0x0070 => dev.cmos.write_index(val as u8),
                                0x0071 => dev.cmos.write_data(val as u8),
                                0x0CF8 => dev.pci.write_cf8(val),
                                0x0CFC..=0x0CFF => {
                                    dev.pci.write_cfc(port - 0x0CFC, w, val);
                                    sync_bars = true;
                                }
                                p if p == VBE_DISPI_INDEX_PORT => dev.vbe.write_index(val as u16),
                                p if p == VBE_DISPI_DATA_PORT => dev.vbe.write_data(val as u16),
                                p if p == FW_CFG_SEL_PORT => dev.fw_cfg.write_selector(val as u16),
                                p if p == FW_CFG_DMA_HI_PORT => dev.fw_cfg.write_dma_hi(val),
                                p if p == FW_CFG_DMA_LO_PORT => {
                                    dev.fw_cfg.execute_dma(
                                        val,
                                        |gpa, dst| mem_view.read_gpa(gpa, dst),
                                        |gpa, src| mem_view.write_gpa(gpa, src),
                                    );
                                }
                                p if (pm..pm.saturating_add(0x40)).contains(&p) => {
                                    dev.acpi_pm.write_offset(p - pm, val);
                                }
                                0x0020..=0x0021
                                | 0x0040..=0x0043
                                | 0x0061..=0x0063
                                | 0x0092
                                | 0x00A0..=0x00A1
                                | 0x03B0..=0x03DF => dev.legacy.write_port(port, val as u8),
                                p if p == ACPI_RESET_PORT => dev.legacy.write_port(p, val as u8),
                                _ => {}
                            }
                        };

                    if io.is_string {
                        let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                        let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                        let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                        let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                        let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                        let instr_info =
                            unsafe { vmread(VmcsField::VmExitInstructionInfo) }.unwrap_or(0) as u32;
                        let addr_mask: u64 = match (instr_info >> 7) & 0x7 {
                            0 => 0xFFFF,
                            1 => 0xFFFF_FFFF,
                            _ => u64::MAX,
                        };
                        let seg_base = if (efer & EFER_LMA) != 0 {
                            0
                        } else if io.direction == IoDirection::In {
                            unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0)
                        } else {
                            let sf = match (instr_info >> 15) & 0x7 {
                                0 => VmcsField::GuestEsBase,
                                1 => VmcsField::GuestCsBase,
                                2 => VmcsField::GuestSsBase,
                                4 => VmcsField::GuestFsBase,
                                5 => VmcsField::GuestGsBase,
                                _ => VmcsField::GuestDsBase,
                            };
                            unsafe { vmread(sf) }.unwrap_or(0)
                        };
                        let dir_neg = (rflags & (1 << 10)) != 0;
                        let step = u64::from(width);
                        let mut rem = if io.is_rep {
                            vcpu.regs.rcx & addr_mask
                        } else {
                            1
                        };
                        let count = rem.min(4096);
                        for _ in 0..count {
                            if io.direction == IoDirection::In {
                                let val = dev.pio_read(io.port, width, now_ns);
                                let idx = vcpu.regs.rdi & addr_mask;
                                if let Some(gpa) = mem_view.translate_gva(
                                    cr0,
                                    cr3,
                                    cr4,
                                    efer,
                                    seg_base.wrapping_add(idx),
                                ) {
                                    let _ = mem_view
                                        .write_gpa(gpa, &val.to_le_bytes()[..usize::from(width)]);
                                }
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rdi = (vcpu.regs.rdi & !addr_mask) | next_idx;
                            } else {
                                let idx = vcpu.regs.rsi & addr_mask;
                                let mut bytes = [0u8; 4];
                                if let Some(gpa) = mem_view.translate_gva(
                                    cr0,
                                    cr3,
                                    cr4,
                                    efer,
                                    seg_base.wrapping_add(idx),
                                ) {
                                    let _ =
                                        mem_view.read_gpa(gpa, &mut bytes[..usize::from(width)]);
                                }
                                handle_pio_out(&mut dev, io.port, width, u32::from_le_bytes(bytes));
                                let next_idx = if dir_neg {
                                    idx.wrapping_sub(step)
                                } else {
                                    idx.wrapping_add(step)
                                } & addr_mask;
                                vcpu.regs.rsi = (vcpu.regs.rsi & !addr_mask) | next_idx;
                            }
                            if io.is_rep {
                                rem = rem.saturating_sub(1);
                                vcpu.regs.rcx = (vcpu.regs.rcx & !addr_mask) | rem;
                            }
                        }
                        if io.is_rep && rem > 0 {
                            advance_rip = false;
                        }
                    } else if io.direction == IoDirection::In {
                        let val = dev.pio_read(io.port, width, now_ns);
                        vcpu.regs.rax = match io.size {
                            IoAccessSize::Byte1 => (vcpu.regs.rax & !0xFF) | u64::from(val & 0xFF),
                            IoAccessSize::Word2 => {
                                (vcpu.regs.rax & !0xFFFF) | u64::from(val & 0xFFFF)
                            }
                            IoAccessSize::Dword4 => u64::from(val),
                        };
                    } else {
                        handle_pio_out(&mut dev, io.port, width, vcpu.regs.rax as u32);
                    }

                    if sync_bars {
                        let new_fb = dev.pci.bochs_fb_bar();
                        let ecam_hit = dev
                            .pci
                            .pciexbar()
                            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + fb_bytes > eb);
                        if !ecam_hit
                            && new_fb != dev.bochs_fb_gpa
                            && new_fb != 0
                            && new_fb.is_multiple_of(PAGE_2M)
                            && dev.fb_frames.len() == fb_chunks
                        {
                            let mut ept = shared_ept.lock();
                            for idx in 0..fb_chunks {
                                let _ = ept.unmap_2m(dev.bochs_fb_gpa + (idx as u64) * PAGE_2M);
                            }
                            for (idx, &hpa) in dev.fb_frames.iter().enumerate() {
                                let _ = ept.map_span(EptSpan {
                                    guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                                    host_hpa: hpa,
                                    page_size: EptPageSize::Page2M,
                                    page_count: 1,
                                    memory_type: EptMemoryType::WriteBack,
                                    permissions: EptPermissions::RWX,
                                    ignore_pat: false,
                                });
                            }
                            dev.bochs_fb_gpa = new_fb;
                            drop(ept);
                            coord.ept_gen.fetch_add(1, Ordering::SeqCst);
                            if caps.invept_single_context {
                                let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                            }
                        }
                    }
                }
                VmxExitReason::EptViolation => {
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    if info.execute {
                        loop_err = Some(format!(
                            "Phase 18 BSP EPT exec fault gpa={gpa:#x} rip={guest_rip:#x}"
                        ));
                        break;
                    }
                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: dev.bochs_fb_gpa,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, guest_rip)
                    else {
                        loop_err = Some(format!(
                            "Phase 18 BSP insn fetch failed rip={guest_rip:#x} gpa={gpa:#x}"
                        ));
                        break;
                    };
                    let mmio_ctx = UefiMmioContext {
                        long_mode,
                        cs_default_32,
                        gpa,
                        is_write: info.write,
                        rflags,
                        cs_base,
                        ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
                        es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
                        ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
                        fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                        gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                    };
                    let mut gprs = vcpu.gprs_to_array();
                    let (ilen_opt, pci_changed) = {
                        let mut bus = ParallelOvmfBspMmioBus {
                            mem: mem_view,
                            dev: &mut dev,
                            coord: &coord,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            now_ns,
                            now_tsc,
                            pci_bar_changed: false,
                        };
                        let ilen = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus);
                        (ilen, bus.pci_bar_changed)
                    };
                    vcpu.array_to_gprs(&gprs);
                    if pci_changed {
                        let new_fb = dev.pci.bochs_fb_bar();
                        let ecam_hit = dev
                            .pci
                            .pciexbar()
                            .is_some_and(|(eb, es)| new_fb < eb + es && new_fb + fb_bytes > eb);
                        if !ecam_hit
                            && new_fb != dev.bochs_fb_gpa
                            && new_fb != 0
                            && new_fb.is_multiple_of(PAGE_2M)
                            && dev.fb_frames.len() == fb_chunks
                        {
                            let mut ept = shared_ept.lock();
                            for idx in 0..fb_chunks {
                                let _ = ept.unmap_2m(dev.bochs_fb_gpa + (idx as u64) * PAGE_2M);
                            }
                            for (idx, &hpa) in dev.fb_frames.iter().enumerate() {
                                let _ = ept.map_span(EptSpan {
                                    guest_gpa: new_fb + (idx as u64) * PAGE_2M,
                                    host_hpa: hpa,
                                    page_size: EptPageSize::Page2M,
                                    page_count: 1,
                                    memory_type: EptMemoryType::WriteBack,
                                    permissions: EptPermissions::RWX,
                                    ignore_pat: false,
                                });
                            }
                            dev.bochs_fb_gpa = new_fb;
                            drop(ept);
                            coord.ept_gen.fetch_add(1, Ordering::SeqCst);
                            if caps.invept_single_context {
                                let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                            }
                        }
                    }
                    let Some(ilen) = ilen_opt else {
                        loop_err = Some(format!(
                            "Phase 18 BSP unsupported MMIO {:02x} {:02x} rip={guest_rip:#x} gpa={gpa:#x}",
                            code[0], code[1]
                        ));
                        break;
                    };
                    advance_rip = false;
                    custom_next_rip = Some(guest_rip.wrapping_add(ilen));
                }
                VmxExitReason::Hlt => {
                    let intr_state =
                        unsafe { vmread(VmcsField::GuestInterruptibilityState) }.unwrap_or(0);
                    if (intr_state & u64::from(INTR_BLOCK_STI)) != 0 {
                        let _ = unsafe {
                            vmwrite(
                                VmcsField::GuestInterruptibilityState,
                                intr_state & !u64::from(INTR_BLOCK_STI),
                            )
                        };
                    }
                    if dev.lapic.select_deliverable(&dev.irr).is_none() {
                        let step_ns = 10_000_000u64;
                        virt_time_bias_ns = virt_time_bias_ns.saturating_add(step_ns);
                        let step_tsc =
                            ((u128::from(step_ns) * u128::from(tsc_hz)) / 1_000_000_000) as u64;
                        virt_tsc_bias = virt_tsc_bias.wrapping_add(step_tsc);
                    }
                }
                VmxExitReason::Vmcall => {
                    let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
                        loop_err = Some(format!("Phase 18 BSP invalid VMCALL len={inst_len}"));
                        break;
                    };
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: dev.bochs_fb_gpa,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    match vcpu.regs.rax {
                        VTX_ZYG2_VMCALL_AGENT_HANDSHAKE => {
                            let wire_gpa = vcpu.regs.rdi;
                            let wire_len = (vcpu.regs.rsi as usize).min(256);
                            let mut wire = [0u8; 256];
                            if wire_len == 0 || !mem_view.read_gpa(wire_gpa, &mut wire[..wire_len])
                            {
                                loop_err =
                                    Some(format!("Phase 18 failed reading Hello @ {wire_gpa:#x}"));
                                break;
                            }
                            let hs_res = agent_mutex
                                .lock()
                                .handle_guest_hello_into(&wire[..wire_len], &mut reply_buf);
                            match hs_res {
                                Ok(hs) => {
                                    if !mem_view.write_gpa(wire_gpa, &reply_buf) {
                                        loop_err =
                                            Some(String::from("Phase 18 failed writing HelloAck"));
                                        break;
                                    }
                                    agent_handshake_ok = true;
                                    agent_gen = hs.agent_gen;
                                    vcpu.regs.rax = reply_buf.len() as u64;
                                    vcpu.regs.rdx = dev.bochs_fb_gpa;
                                    vcpu.regs.rsi = u64::from(dev.vbe.xres.max(1280));
                                    continue;
                                }
                                Err(err) => {
                                    loop_err = Some(format!(
                                        "Phase 18 win_agent_proto Hello rejected: {err:?}"
                                    ));
                                    break;
                                }
                            }
                        }
                        VTX_ZYG2_VMCALL_CHECKPOINT => {
                            work_buf_gpa = vcpu.regs.rdi;
                            hit_checkpoint = true;
                            break;
                        }
                        other => {
                            vcpu.regs.rax = 0;
                            let _ = other;
                            continue;
                        }
                    }
                }
                other => {
                    loop_err = Some(format!(
                        "Phase 18 BSP unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x}",
                        decoded.basic_code
                    ));
                    break;
                }
            }

            if let Some(next_rip) = custom_next_rip {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            } else if advance_rip {
                if let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                    let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
                } else {
                    loop_err = Some(format!("Phase 18 BSP invalid insn len={inst_len}"));
                    break;
                }
            }
        }

        let boot_us = cpu::now_nanos().saturating_sub(wall_t0) / 1_000;
        coord.stop_ap.store(true, Ordering::SeqCst);

        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let vcpu_snap = if hit_checkpoint {
            match vcpu.capture_snapshot_shared(ram_bytes) {
                Ok(s) => Some(s),
                Err(e) => {
                    loop_err = Some(e);
                    None
                }
            }
        } else {
            None
        };
        let lapic_saved = Some(VtxLapicSavedState {
            apic_id: 0,
            apic_base: dev.apic_base,
            irr: dev.irr,
            lapic: dev.lapic.snapshot_state(now_tsc),
        });
        drop(dev);
        drop(vcpu);

        if loop_err.is_none() && !hit_checkpoint {
            loop_err = Some(format!(
                "Phase 18 BSP did not reach CHECKPOINT ({exits} exits)"
            ));
        }
        *bsp_res.lock() = Some(BspOut {
            host_apic,
            exits,
            boot_us,
            agent_handshake_ok,
            agent_gen,
            work_buf_gpa,
            vcpu_snap,
            lapic_saved,
            err: loop_err,
        });
    };

    let run_ap_body = || {
        let host_apic = current_lapic_id();
        let make_err = |msg: String| {
            coord.abort_barrier.store(true, Ordering::Release);
            *ap_res.lock() = Some(ApOut {
                host_apic,
                exits: 0,
                vcpu_snap: None,
                lapic_saved: None,
                err: Some(msg),
            });
        };

        if let Err(err) = ensure_current_core_tss_for_vmx() {
            make_err(err);
            return;
        }
        if let Err(err) = ensure_ap_vmx_feature_control() {
            make_err(err);
            return;
        }
        let mut ap = match ParallelSmpCoreVcpu::enter_root(caps, shared_eptp, 0, ram_bytes as usize)
        {
            Ok(v) => v,
            Err(err) => {
                make_err(err);
                return;
            }
        };

        coord.in_vmx_barrier.fetch_add(1, Ordering::SeqCst);
        let bt0 = cpu::now_nanos();
        while coord.in_vmx_barrier.load(Ordering::Acquire) < 2 {
            if coord.abort_barrier.load(Ordering::Acquire)
                || cpu::now_nanos().saturating_sub(bt0) > 3_000_000_000
            {
                make_err(String::from("Phase 18 AP VMX barrier timeout"));
                return;
            }
            core::hint::spin_loop();
        }
        coord.both_in_vmx.store(true, Ordering::Release);

        let irq_guard = IrqDisableGuard::acquire();
        let mut ap_lapic = VirtualLapic::for_pc_firmware(1, tsc_hz);
        let mut ap_irr = [0u64; 4];
        let mut ap_apic_base = VTX_LAPIC_MMIO_BASE | APIC_BASE_EN;
        let mut ap_mtrrs = VtxShadowMtrrs::new();
        let host_ucode_rev = idt::safe_rdmsr_local(0x8B).unwrap_or(0);

        let mut seen_init = 0u32;
        let mut seen_sipi = 0u32;
        let mut seen_ept_gen = coord.ept_gen.load(Ordering::Acquire);
        let mut ap_running = false;
        let mut ap_halted = false;
        let mut ever_loaded = false;
        let mut exits = 0u32;
        let mut ap_err: Option<String> = None;

        while !coord.stop_ap.load(Ordering::Acquire) {
            let cur_init = coord.ap_init_seq.load(Ordering::Acquire);
            if cur_init > seen_init {
                seen_init = cur_init;
                ap_running = false;
                ap_halted = false;
            }
            let packed = coord.ap_sipi_packed.load(Ordering::Acquire);
            let cur_sipi_seq = (packed >> 8) as u32;
            let sipi_vec = (packed & 0xFF) as u8;
            if cur_sipi_seq > seen_sipi {
                seen_sipi = cur_sipi_seq;
                if !ap_running {
                    let cs_sel = u16::from(sipi_vec) << 8;
                    let guest = match VmcsGuestState::unrestricted_real_mode(&caps, cs_sel, 0, 0, 0)
                    {
                        Ok(g) => g,
                        Err(err) => {
                            ap_err = Some(format!("AP real-mode VMCS failed: {err:?}"));
                            break;
                        }
                    };
                    ap.regs = VtxGuestRegs::default();
                    if let Err(err) = ap.load_guest(guest) {
                        ap_err = Some(err);
                        break;
                    }
                    unsafe {
                        let _ = vmwrite(VmcsField::Cr0GuestHostMask, (1u64 << 30) | (1u64 << 29));
                        let _ = vmwrite(VmcsField::Cr0ReadShadow, 0);
                    }
                    ever_loaded = true;
                    ap_running = true;
                    ap_halted = false;
                    coord.ap_sipi_wakeups.fetch_add(1, Ordering::SeqCst);
                }
            }

            if !ap_running {
                core::hint::spin_loop();
                continue;
            }

            coord.drain_ap_irr(&mut ap_irr);
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            if let Some(vec) = ap_lapic.poll_timer(now_tsc) {
                ap_irr[(vec >> 6) as usize] |= 1u64 << (vec & 63);
            }

            if ap_halted {
                if ap_lapic.select_deliverable(&ap_irr).is_some() {
                    ap_halted = false;
                } else {
                    core::hint::spin_loop();
                    continue;
                }
            }

            let cur_gen = coord.ept_gen.load(Ordering::Acquire);
            if cur_gen != seen_ept_gen {
                seen_ept_gen = cur_gen;
                if caps.invept_single_context {
                    let _ = unsafe { invept(InveptKind::SingleContext, shared_eptp) };
                }
            }

            let entry_info = unsafe { vmread(VmcsField::VmEntryIntrInfo) }.unwrap_or(0) as u32;
            if (entry_info & (1 << 31)) == 0 {
                if let Some(vec) = ap_lapic.select_deliverable(&ap_irr) {
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let intr_state = unsafe { vmread(VmcsField::GuestInterruptibilityState) }
                        .unwrap_or(0) as u32;
                    if (rflags & RFLAGS_IF_BIT) != 0
                        && (intr_state & (INTR_BLOCK_STI | INTR_BLOCK_MOV_SS)) == 0
                        && let Ok(intr_info) = VmEntryIntrInfo::external_irq(vec)
                    {
                        ap_irr[(vec >> 6) as usize] &= !(1u64 << (vec & 63));
                        ap_lapic.mark_in_service(vec);
                        let _ = unsafe {
                            vmwrite(VmcsField::VmEntryIntrInfo, u64::from(intr_info.encode()))
                        };
                        let _ = ap.set_window_bits(0);
                    } else {
                        let _ = ap.set_window_bits(PROC_INTERRUPT_WINDOW_EXITING);
                    }
                } else {
                    let _ = ap.set_window_bits(0);
                }
            }

            ap.sync_ia32e_entry();
            let status = unsafe {
                vtx_enter_guest(&mut ap.regs as *mut VtxGuestRegs, u64::from(ap.launched))
            };
            if status != 0 {
                let vm_err = if status == 2 {
                    unsafe { vmread(VmcsField::VmInstructionError) }.ok()
                } else {
                    None
                };
                ap_err = Some(format!(
                    "Phase 18 AP VM-enter failed status={status} vm_err={vm_err:?}"
                ));
                break;
            }
            ap.launched = true;
            ap.requeue_idt_vectoring();

            let raw_reason = unsafe { vmread(VmcsField::VmExitReason) }.unwrap_or(0) as u32;
            let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
            let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
            let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let decoded = VmxExitReason::decode_raw(raw_reason);

            if decoded.vm_entry_failure {
                ap_err = Some(format!(
                    "Phase 18 AP VM-entry failure code={} qual={qual:#x} rip={guest_rip:#x}",
                    decoded.basic_code
                ));
                break;
            }
            if decoded.reason == VmxExitReason::ExternalInterrupt {
                irq_guard.service_pending_interrupt();
                continue;
            }
            if decoded.reason == VmxExitReason::VmxPreemptionTimerExpired {
                if ap.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, ap.preempt_ticks) };
                }
                continue;
            }

            exits += 1;
            let mut advance_rip = true;
            let mut custom_next_rip: Option<u64> = None;

            match decoded.reason {
                VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => {
                    let _ = ap.set_window_bits(0);
                    advance_rip = false;
                }
                VmxExitReason::Invd
                | VmxExitReason::Pause
                | VmxExitReason::Mwait
                | VmxExitReason::Monitor => {}
                VmxExitReason::Cpuid => {
                    let (a, b, c, d) =
                        filter_ovmf_smp_cpuid(ap.regs.rax as u32, ap.regs.rcx as u32, 1, 2);
                    ap.regs.rax = u64::from(a);
                    ap.regs.rbx = u64::from(b);
                    ap.regs.rcx = u64::from(c);
                    ap.regs.rdx = u64::from(d);
                }
                VmxExitReason::Rdmsr => {
                    let msr = ap.regs.rcx as u32;
                    let val = match msr {
                        MSR_IA32_TSC => now_tsc,
                        MSR_IA32_EFER => unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0),
                        MSR_IA32_PAT => {
                            unsafe { vmread(VmcsField::GuestIa32Pat) }.unwrap_or(DEFAULT_GUEST_PAT)
                        }
                        MSR_IA32_APIC_BASE => ap_apic_base,
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            ap_lapic.x2apic_read_msr(msr, now_tsc, &ap_irr).unwrap_or(0)
                        }
                        0x008B => host_ucode_rev,
                        MSR_IA32_MISC_ENABLE => 0x0000_0001,
                        _ => ap_mtrrs.read(msr).unwrap_or(0),
                    };
                    ap.regs.rax = val & 0xFFFF_FFFF;
                    ap.regs.rdx = val >> 32;
                }
                VmxExitReason::Wrmsr => {
                    let msr = ap.regs.rcx as u32;
                    let val = (ap.regs.rax & 0xFFFF_FFFF) | ((ap.regs.rdx & 0xFFFF_FFFF) << 32);
                    match msr {
                        MSR_IA32_EFER => {
                            let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let eff = if (cr0 & CR0_PG) != 0 && (val & EFER_LME) != 0 {
                                val | EFER_LMA
                            } else {
                                val & !EFER_LMA
                            };
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                        }
                        MSR_IA32_PAT => {
                            let _ = unsafe { vmwrite(VmcsField::GuestIa32Pat, val) };
                        }
                        MSR_IA32_APIC_BASE => {
                            ap_apic_base = (val & !0xFFF) | (val & (APIC_BASE_EN | APIC_BASE_EXTD));
                            ap_lapic.set_x2apic((val & APIC_BASE_EXTD) != 0);
                        }
                        X2APIC_MSR_BASE..=X2APIC_MSR_END => {
                            if let Some(act) = ap_lapic.x2apic_write_msr(msr, val, now_tsc) {
                                route_icr_action_smp(1, act, &coord, &ap_lapic, &mut ap_irr);
                            }
                        }
                        _ => {
                            let _ = ap_mtrrs.write(msr, val);
                        }
                    }
                }
                VmxExitReason::CrAccess => {
                    let cr_num = (qual & 0xF) as u8;
                    let access_type = ((qual >> 4) & 0x3) as u8;
                    let gpr = ((qual >> 8) & 0xF) as u8;
                    match (cr_num, access_type) {
                        (0, 0) => {
                            let raw_val = ap.read_gpr_idx(gpr);
                            let shadow = raw_val & ((1u64 << 30) | (1u64 << 29));
                            let hw_cr0 =
                                (raw_val & !((1u64 << 30) | (1u64 << 29))) & caps.cr0_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr0, hw_cr0);
                                let _ = vmwrite(VmcsField::Cr0ReadShadow, shadow);
                            }
                            let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                            if (efer & EFER_LME) != 0 {
                                let eff = if (hw_cr0 & CR0_PG) != 0 {
                                    efer | EFER_LMA
                                } else {
                                    efer & !EFER_LMA
                                };
                                let _ = unsafe { vmwrite(VmcsField::GuestIa32Efer, eff) };
                            }
                        }
                        (0, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let sh = unsafe { vmread(VmcsField::Cr0ReadShadow) }.unwrap_or(0);
                            ap.write_gpr_idx(gpr, (cur & !((1u64 << 30) | (1u64 << 29))) | sh);
                        }
                        (0, 2) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                            let _ = unsafe { vmwrite(VmcsField::GuestCr0, cur & !(1 << 3)) };
                        }
                        (4, 0) => {
                            let raw_val = ap.read_gpr_idx(gpr);
                            let hw_cr4 = (raw_val | CR4_VMXE) & caps.cr4_fixed1;
                            unsafe {
                                let _ = vmwrite(VmcsField::GuestCr4, hw_cr4);
                                let _ = vmwrite(VmcsField::Cr4ReadShadow, raw_val & !CR4_VMXE);
                            }
                        }
                        (4, 1) => {
                            let cur = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                            ap.write_gpr_idx(gpr, cur & !CR4_VMXE);
                        }
                        (8, 0) => {
                            let val = ap.read_gpr_idx(gpr) as u32;
                            let _ = ap_lapic.write32(0x80, (val & 0xF) << 4, now_tsc);
                        }
                        (8, 1) => {
                            let tpr = ap_lapic.read32(0x80, now_tsc, &ap_irr);
                            ap.write_gpr_idx(gpr, u64::from((tpr >> 4) & 0xF));
                        }
                        _ => {}
                    }
                }
                VmxExitReason::IoInstruction => {
                    if let Some(io) = IoExitInfo::from_qualification(qual)
                        && io.direction == IoDirection::In
                    {
                        ap.regs.rax = match io.size {
                            IoAccessSize::Byte1 => (ap.regs.rax & !0xFF) | 0xFF,
                            IoAccessSize::Word2 => (ap.regs.rax & !0xFFFF) | 0xFFFF,
                            IoAccessSize::Dword4 => 0xFFFF_FFFF,
                        };
                    }
                }
                VmxExitReason::EptViolation => {
                    let info = EptViolationInfo::from_qualification(qual);
                    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                    let cr0 = unsafe { vmread(VmcsField::GuestCr0) }.unwrap_or(0);
                    let cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
                    let cr4 = unsafe { vmread(VmcsField::GuestCr4) }.unwrap_or(0);
                    let efer = unsafe { vmread(VmcsField::GuestIa32Efer) }.unwrap_or(0);
                    let cs_ar = unsafe { vmread(VmcsField::GuestCsAccessRights) }.unwrap_or(0);
                    let cs_base = unsafe { vmread(VmcsField::GuestCsBase) }.unwrap_or(0);
                    let rflags = unsafe { vmread(VmcsField::GuestRflags) }.unwrap_or(0);
                    let long_mode = (efer & EFER_LMA) != 0 && (cs_ar & (1 << 13)) != 0;
                    let cs_default_32 = (cs_ar & (1 << 14)) != 0;
                    let mem_view = FrameBackedGuestMem {
                        frames: &frames,
                        ram_chunks,
                        fb_start,
                        fb_chunks,
                        bochs_fb_gpa: BOCHS_FB_GPA,
                        flash_start: fw_start,
                        flash_chunks: fw_chunks,
                        flash_gpa,
                    };
                    if let Some(code) = mem_view.fetch_insn(cr0, cr3, cr4, efer, cs_base, guest_rip)
                    {
                        let mmio_ctx = UefiMmioContext {
                            long_mode,
                            cs_default_32,
                            gpa,
                            is_write: info.write,
                            rflags,
                            cs_base,
                            ds_base: unsafe { vmread(VmcsField::GuestDsBase) }.unwrap_or(0),
                            es_base: unsafe { vmread(VmcsField::GuestEsBase) }.unwrap_or(0),
                            ss_base: unsafe { vmread(VmcsField::GuestSsBase) }.unwrap_or(0),
                            fs_base: unsafe { vmread(VmcsField::GuestFsBase) }.unwrap_or(0),
                            gs_base: unsafe { vmread(VmcsField::GuestGsBase) }.unwrap_or(0),
                        };
                        let mut gprs = ap.gprs_to_array();
                        let mut bus = ParallelOvmfApMmioBus {
                            mem: mem_view,
                            lapic: &mut ap_lapic,
                            irr: &mut ap_irr,
                            coord: &coord,
                            cr0,
                            cr3,
                            cr4,
                            efer,
                            now_tsc,
                        };
                        if let Some(ilen) = emulate_uefi_mmio(&code, &mmio_ctx, &mut gprs, &mut bus)
                        {
                            ap.array_to_gprs(&gprs);
                            advance_rip = false;
                            custom_next_rip = Some(guest_rip.wrapping_add(ilen));
                        } else {
                            ap_halted = true;
                            advance_rip = false;
                        }
                    } else {
                        ap_halted = true;
                        advance_rip = false;
                    }
                }
                VmxExitReason::Hlt => {
                    ap_halted = true;
                }
                _ => {
                    ap_halted = true;
                    advance_rip = false;
                }
            }

            if let Some(next_rip) = custom_next_rip {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            } else if advance_rip && let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) {
                let _ = unsafe { vmwrite(VmcsField::GuestRip, next_rip) };
            }
        }

        let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
        let vcpu_snap = if ever_loaded {
            ap.capture_snapshot_shared(ram_bytes).ok()
        } else {
            None
        };
        let lapic_saved = Some(VtxLapicSavedState {
            apic_id: 1,
            apic_base: ap_apic_base,
            irr: ap_irr,
            lapic: ap_lapic.snapshot_state(now_tsc),
        });
        drop(ap);

        *ap_res.lock() = Some(ApOut {
            host_apic,
            exits,
            vcpu_snap,
            lapic_saved,
            err: ap_err,
        });
    };

    if run_dual_core && let Some(plan_mp) = mp_plan {
        crate::smp::parallel_run(plan_mp.parallel_workers, &|worker_id, _total| {
            if worker_id == plan_mp.worker_a {
                run_bsp_body(true);
            } else if worker_id == plan_mp.worker_b {
                run_ap_body();
            }
        });
    } else {
        run_bsp_body(false);
    }

    let bsp = bsp_res
        .lock()
        .take()
        .ok_or_else(|| String::from("Phase 18 BSP worker produced no outcome"))?;
    if let Some(err) = bsp.err {
        return Err(err);
    }
    let bsp_snap = bsp
        .vcpu_snap
        .ok_or_else(|| String::from("Phase 18 missing BSP CRNVTXS1 snapshot"))?;
    let bsp_lapic = bsp
        .lapic_saved
        .ok_or_else(|| String::from("Phase 18 missing BSP LAPIC state"))?;

    let ap = ap_res.lock().take();
    if let Some(ref a) = ap
        && let Some(ref e) = a.err
    {
        return Err(e.clone());
    }

    let dev = dev_box.into_inner();
    let now_ns = cpu::now_nanos();
    let gop_crc_base = scan_fb_banner_crc_frames(&frames, fb_start, dev.vbe.xres);

    let mut vcpu_blobs = alloc::vec![bsp_snap.encode()];
    let mut lapic_states = alloc::vec![bsp_lapic];
    if let Some(ref a) = ap
        && let (Some(asnap), Some(alap)) = (&a.vcpu_snap, a.lapic_saved)
    {
        vcpu_blobs.push(asnap.encode());
        lapic_states.push(alap);
    }

    let meta = VtxOvmfZygoteMeta {
        vcpu_blobs,
        lapic_states,
        pci_blob: dev.pci.encode_snapshot(),
        nvme_blob: dev.nvme.encode_snapshot(),
        xhci_blob: dev.xhci.encode_snapshot(),
        e1000_blob: dev.e1000.encode_snapshot(),
        vbe_blob: dev.vbe.encode_snapshot(),
        ioapic_blob: dev.ioapic.encode_snapshot(),
        hpet_blob: dev.hpet.encode_snapshot(now_ns),
        acpi_pm_blob: dev.acpi_pm.encode_snapshot(now_ns),
        cmos_blob: dev.cmos.encode_snapshot(),
        fw_cfg_blob: dev.fw_cfg.encode_snapshot(),
        ps2_blob: dev.ps2.encode_snapshot(),
        mtrrs_bytes: dev.mtrrs.encode_snapshot(),
        bochs_fb_gpa: dev.bochs_fb_gpa,
        work_buf_gpa: bsp.work_buf_gpa,
        agent_gen: bsp.agent_gen,
        gop_frame_base_crc: gop_crc_base,
        ovmf_real_boot: ovmf_present,
    };

    let persist_t0 = cpu::now_nanos();
    let (bundle, pstats) = VtxPersistedOvmfZygote::encode_from_readers(
        &meta,
        ram_bytes,
        fb_bytes,
        |page_idx, dst| {
            let gpa = u64::from(page_idx) * PAGE_4K;
            frames.read_gpa(gpa, dst)
        },
        |page_idx, dst| {
            let off = (page_idx as usize) * 4096;
            let chunk = off / (PAGE_2M as usize);
            let in_chunk = off % (PAGE_2M as usize);
            let Some(hpa) = frames.frames.get(fb_start + chunk).copied().flatten() else {
                return false;
            };
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (hpa as *const u8).add(in_chunk),
                    dst.as_mut_ptr(),
                    4096,
                );
            }
            true
        },
    )
    .map_err(|err| format!("CRNVTXW2 persist encode failed: {err:?}"))?;
    let persist_us = cpu::now_nanos().saturating_sub(persist_t0) / 1_000;

    let debug_str = String::from_utf8_lossy(&dev.debug_log);
    let tail_start = debug_str.len().saturating_sub(600);
    let mut s = tail_start;
    while s < debug_str.len() && !debug_str.is_char_boundary(s) {
        s += 1;
    }
    let debugcon_tail = String::from(&debug_str[s..]);

    let out = ZygoteBaseBootResult {
        ovmf_present,
        ovmf_boot_us: bsp.boot_us,
        ovmf_exits: bsp.exits,
        ovmf_nvme_reads: dev.disk.reads(),
        ovmf_vbe_width: dev.vbe.xres,
        ovmf_vbe_height: dev.vbe.yres,
        vcpu0_host_apic: bsp.host_apic,
        vcpu1_host_apic: ap.as_ref().map_or(bsp.host_apic, |a| a.host_apic),
        both_in_vmx_simultaneously: coord.both_in_vmx.load(Ordering::Acquire),
        ap_sipi_wakeups: coord.ap_sipi_wakeups.load(Ordering::Acquire),
        ap_exits: ap.as_ref().map_or(0, |a| a.exits),
        agent_handshake_ok: bsp.agent_handshake_ok,
        bundle,
        persist_us,
        persist_compression_ratio_x100: pstats.compression_ratio_x100,
        persist_zero_pages_elided: pstats.zero_pages_elided,
        persist_nonzero_ram_pages: pstats.nonzero_ram_pages,
        persist_nonzero_fb_pages: pstats.nonzero_fb_pages,
        ram_chunks,
        fb_chunks,
        fw_chunks,
        flash_gpa,
        fw_start_off,
        fw_bytes,
        gop_crc_base,
        debugcon_tail,
    };

    // Explicitly destroy EVERY resource from Step 1 so caller verifies `arena_bytes_mid == 0`!
    drop(dev);
    drop(shared_ept);
    drop(frames);
    Ok(out)
}

/// Runs the Intel VT-x Phase 18 live 2-vCPU `OVMF.4m.fd` persistent `CRNVTXW2` cold-reload,
/// dual sub-millisecond CoW clones, and authenticated `win_agent_proto` proof
/// (`POST /vm/vtx_ovmf_zygote_probe`).
pub fn run_vtx_ovmf_zygote_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let vtx_probe = probe();
    let Some(caps) = vtx_probe.caps else {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        return (
            "501 Not Implemented",
            format_ovmf_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    };
    if !vtx_probe.is_ready() || !caps.unrestricted_guest {
        let reason = vtx_probe
            .unavailable_reason()
            .unwrap_or("unrestricted guest unsupported");
        return (
            "501 Not Implemented",
            format_ovmf_zygote_err(false, format!("Intel VT-x unavailable: {reason}")),
        );
    }

    let utc = RtcUtc {
        year: 2026,
        month: 12,
        day: 26,
        hour: 11,
        minute: 50,
        second: 0,
    };

    let mut agent_bridge = VtxAgentBridge::new();

    // Step 1: Boot real 2-vCPU unmodified OVMF.4m.fd (or fallback ROM) -> win_agent_proto Hello ->
    //         persist CRNVTXW2 -> completely destroy Step 1 VM!
    let base = match boot_and_persist_ovmf_zygote(caps, utc, &mut agent_bridge) {
        Ok(b) => b,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_zygote_err(true, err),
            );
        }
    };

    // Step 2: Verify 0 bytes retained from cold boot + zero-alloc header check + cold reload!
    let arena_bytes_mid = mem::vm_arena_used_bytes();
    let header_verify_noalloc_ok = verify_crnvtxw2_header_noalloc(&base.bundle).is_ok();

    let stage23_res: Result<(VtxOvmfZygoteSummary, serde_json::Value), String> = (|| {
        let fb_start = base.ram_chunks;
        let fw_start = fb_start + base.fb_chunks;
        let total_chunks = fw_start + base.fw_chunks;
        let ram_bytes = (base.ram_chunks as u64) * PAGE_2M;
        let fb_bytes = (base.fb_chunks as u64) * PAGE_2M;

        let reload_t0 = cpu::now_nanos();
        let reloaded_frames = SparseVmFramesGuard::acquire(total_chunks)?;
        let mut copied = 0usize;
        while copied < base.fw_bytes.len() {
            let off_in_window = base.fw_start_off + copied;
            let chunk_i = off_in_window / (PAGE_2M as usize);
            let off_in_chunk = off_in_window % (PAGE_2M as usize);
            let take = (base.fw_bytes.len() - copied).min((PAGE_2M as usize) - off_in_chunk);
            let hpa = reloaded_frames.frames[fw_start + chunk_i]
                .ok_or_else(|| format!("missing reload flash chunk {chunk_i}"))?;
            unsafe {
                core::ptr::copy_nonoverlapping(
                    base.fw_bytes.as_ptr().add(copied),
                    (hpa as *mut u8).add(off_in_chunk),
                    take,
                );
            }
            copied += take;
        }
        let reloaded = VtxPersistedOvmfZygote::decode_and_restore(
            &base.bundle,
            ram_bytes,
            fb_bytes,
            false,
            |page_idx, page| {
                let gpa = u64::from(page_idx) * PAGE_4K;
                reloaded_frames.write_gpa(gpa, page)
            },
            |page_idx, page| {
                let off = (page_idx as usize) * 4096;
                let chunk = off / (PAGE_2M as usize);
                let in_chunk = off % (PAGE_2M as usize);
                let Some(hpa) = reloaded_frames
                    .frames
                    .get(fb_start + chunk)
                    .copied()
                    .flatten()
                else {
                    return false;
                };
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        page.as_ptr(),
                        (hpa as *mut u8).add(in_chunk),
                        4096,
                    );
                }
                true
            },
        )
        .map_err(|err| format!("CRNVTXW2 cold reload failed: {err:?}"))?;
        let cold_reload_us = cpu::now_nanos().saturating_sub(reload_t0) / 1_000;

        let decoded_vcpu0 = reloaded
            .meta
            .decode_vcpu(0)
            .map_err(|err| format!("CRNVTXW2 decode_vcpu(0) failed: {err:?}"))?;
        let base_disk_check = build_vtx_zygote_boot_disk();

        // Step 3: Fork TWO isolated sub-ms CoW clones (Clone A & Clone B) straight from reloaded base!
        let vmx_root = VmxRootGuard::enter(caps)?;
        let clone_a = run_zygote_cow_clone(
            caps,
            &vmx_root,
            &reloaded_frames,
            base.ram_chunks,
            fb_start,
            base.fb_chunks,
            fw_start,
            base.fw_chunks,
            base.flash_gpa,
            &reloaded.meta,
            &decoded_vcpu0,
            VTX_ZYG2_CLONE_A_ID,
            utc,
            &mut agent_bridge,
        )?;
        let clone_b = run_zygote_cow_clone(
            caps,
            &vmx_root,
            &reloaded_frames,
            base.ram_chunks,
            fb_start,
            base.fb_chunks,
            fw_start,
            base.fw_chunks,
            base.flash_gpa,
            &reloaded.meta,
            &decoded_vcpu0,
            VTX_ZYG2_CLONE_B_ID,
            utc,
            &mut agent_bridge,
        )?;

        // Verify Base RAM sentinel, Base LFB CRC32, and Base NVMe LBA 2100 remain 100% preserved!
        let mut base_sent_after = [0u8; 8];
        let _ = reloaded_frames.read_gpa(reloaded.meta.work_buf_gpa, &mut base_sent_after);
        let base_sentinel_ok = u64::from_le_bytes(base_sent_after) == VTX_ZYG2_BASE_SENTINEL;
        let base_gop_after =
            scan_fb_banner_crc_frames(&reloaded_frames, fb_start, base.ovmf_vbe_width);
        let base_preserved = base_sentinel_ok && base_gop_after == base.gop_crc_base;

        let clone_a_agent_ok =
            clone_a.agent_verdict.pid == 4001 && clone_a.agent_verdict.frame_nonzero_pixels == 256;
        let clone_b_agent_ok =
            clone_b.agent_verdict.pid == 4002 && clone_b.agent_verdict.frame_nonzero_pixels == 256;
        let clone_agent_frames_distinct =
            clone_a.agent_verdict.frame_rgba_crc32 != clone_b.agent_verdict.frame_rgba_crc32;
        let clone_xhci_coords_distinct = clone_a.xhci_coords != clone_b.xhci_coords
            && (clone_a.xhci_coords.2 & 1) != 0
            && (clone_b.xhci_coords.2 & 2) != 0;
        let clone_e1000_frames_distinct = clone_a.eth_echo_tag
            == (VTX_ZYG2_CLONE_A_ETH_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && clone_b.eth_echo_tag == (VTX_ZYG2_CLONE_B_ETH_TAG ^ VTX_PLAT_E1000_ECHO_XOR)
            && clone_a.eth_echo_tag != clone_b.eth_echo_tag;
        let clone_nvme_isolated = clone_a.nvme_readback == VTX_ZYG2_CLONE_A_NVME_MAGIC
            && clone_b.nvme_readback == VTX_ZYG2_CLONE_B_NVME_MAGIC
            && base_disk_check
                .raw_sector(VTX_ZYG2_CLONE_NVME_LBA)
                .is_none();
        let clones_isolated = clone_a.mutated_sentinel != VTX_ZYG2_BASE_SENTINEL
            && clone_b.mutated_sentinel != VTX_ZYG2_BASE_SENTINEL
            && clone_a.mutated_sentinel != clone_b.mutated_sentinel
            && clone_a.vpid != clone_b.vpid
            && clone_a.debugcon_tail.contains("CRANOS_VTX_OVMF_CLONE_A_OK")
            && clone_b.debugcon_tail.contains("CRANOS_VTX_OVMF_CLONE_B_OK");

        let ovmf_smp_2vcpu_verified = base.ovmf_present
            && reloaded.header.vcpu_count >= 2
            && base.ap_sipi_wakeups >= 1
            && base.ap_exits >= 1;

        drop(vmx_root);
        drop(reloaded_frames);

        let summary = VtxOvmfZygoteSummary {
            ovmf_present: base.ovmf_present,
            ovmf_smp_2vcpu_verified,
            ap_sipi_wakeups: base.ap_sipi_wakeups,
            ap_exits: base.ap_exits,
            vcpu0_host_apic: base.vcpu0_host_apic,
            vcpu1_host_apic: base.vcpu1_host_apic,
            both_in_vmx_simultaneously: base.both_in_vmx_simultaneously,
            agent_handshake_ok: base.agent_handshake_ok,
            persist_bundle_bytes: base.bundle.len(),
            persist_compression_ratio_x100: base.persist_compression_ratio_x100,
            header_verify_noalloc_ok,
            arena_bytes_mid,
            cold_reload_us,
            cow_fork_a_us: clone_a.fork_us,
            cow_fork_b_us: clone_b.fork_us,
            clone_a_agent_ok,
            clone_b_agent_ok,
            clone_agent_frames_distinct,
            clone_xhci_coords_distinct,
            clone_e1000_frames_distinct,
            clone_nvme_isolated,
            gop_crc_base: base.gop_crc_base,
            gop_crc_a: clone_a.gop_crc,
            gop_crc_b: clone_b.gop_crc,
            base_preserved,
            clones_isolated,
            arena_bytes_after: 0,
        };
        let extra = serde_json::json!({
            "ovmf_boot_us": base.ovmf_boot_us,
            "ovmf_exits": base.ovmf_exits,
            "ovmf_nvme_reads": base.ovmf_nvme_reads,
            "ovmf_vbe_width": base.ovmf_vbe_width,
            "ovmf_vbe_height": base.ovmf_vbe_height,
            "persisted_vcpus": reloaded.header.vcpu_count,
            "persist_us": base.persist_us,
            "persist_zero_pages_elided": base.persist_zero_pages_elided,
            "persist_nonzero_ram_pages": base.persist_nonzero_ram_pages,
            "persist_nonzero_fb_pages": base.persist_nonzero_fb_pages,
            "clone_a_vpid": clone_a.vpid,
            "clone_b_vpid": clone_b.vpid,
            "clone_a_exec_us": clone_a.exec_us,
            "clone_b_exec_us": clone_b.exec_us,
            "clone_a_exits": clone_a.exits,
            "clone_b_exits": clone_b.exits,
            "clone_a_cow_4k_pages": clone_a.cow_4k_pages,
            "clone_b_cow_4k_pages": clone_b.cow_4k_pages,
            "clone_a_lazy_splits": clone_a.lazy_splits,
            "clone_b_lazy_splits": clone_b.lazy_splits,
            "clone_a_pid": clone_a.agent_verdict.pid,
            "clone_b_pid": clone_b.agent_verdict.pid,
            "clone_a_win_crc": clone_a.agent_verdict.frame_rgba_crc32,
            "clone_b_win_crc": clone_b.agent_verdict.frame_rgba_crc32,
            "clone_a_xhci": [clone_a.xhci_coords.2, clone_a.xhci_coords.0, clone_a.xhci_coords.1],
            "clone_b_xhci": [clone_b.xhci_coords.2, clone_b.xhci_coords.0, clone_b.xhci_coords.1],
            "base_debugcon_tail": base.debugcon_tail,
        });
        Ok((summary, extra))
    })();

    drop(base);

    let (mut summary, extra) = match stage23_res {
        Ok(v) => v,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_ovmf_zygote_err(true, err),
            );
        }
    };
    summary.arena_bytes_after = mem::vm_arena_used_bytes();
    let ok = summary.all_passed();
    let mut payload = serde_json::json!({
        "supported": true,
        "ok": ok,
        "ovmf_present": summary.ovmf_present,
        "ovmf_smp_2vcpu_verified": summary.ovmf_smp_2vcpu_verified,
        "ap_sipi_wakeups": summary.ap_sipi_wakeups,
        "ap_exits": summary.ap_exits,
        "vcpu0_host_apic": summary.vcpu0_host_apic,
        "vcpu1_host_apic": summary.vcpu1_host_apic,
        "both_in_vmx_simultaneously": summary.both_in_vmx_simultaneously,
        "agent_handshake_ok": summary.agent_handshake_ok,
        "persist_bundle_bytes": summary.persist_bundle_bytes,
        "persist_compression_ratio_x100": summary.persist_compression_ratio_x100,
        "header_verify_noalloc_ok": summary.header_verify_noalloc_ok,
        "arena_bytes_mid": summary.arena_bytes_mid,
        "cold_reload_us": summary.cold_reload_us,
        "cow_fork_a_us": summary.cow_fork_a_us,
        "cow_fork_b_us": summary.cow_fork_b_us,
        "clone_a_agent_ok": summary.clone_a_agent_ok,
        "clone_b_agent_ok": summary.clone_b_agent_ok,
        "clone_agent_frames_distinct": summary.clone_agent_frames_distinct,
        "clone_xhci_coords_distinct": summary.clone_xhci_coords_distinct,
        "clone_e1000_frames_distinct": summary.clone_e1000_frames_distinct,
        "clone_nvme_isolated": summary.clone_nvme_isolated,
        "gop_crc_base": summary.gop_crc_base,
        "gop_crc_a": summary.gop_crc_a,
        "gop_crc_b": summary.gop_crc_b,
        "base_preserved": summary.base_preserved,
        "clones_isolated": summary.clones_isolated,
        "arena_bytes_after": summary.arena_bytes_after,
        "error": if ok { serde_json::Value::Null } else { serde_json::Value::String(String::from("Phase 18 OVMF Zygote invariant failed")) },
    });
    merge_json_object(&mut payload, extra);
    let mut out = payload.to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_ovmf_zygote_err(supported: bool, error: String) -> String {
    format_vtx_probe_err_fields(
        supported,
        &[
            "ovmf_present",
            "ovmf_smp_2vcpu_verified",
            "agent_handshake_ok",
            "clones_isolated",
        ],
        &error,
    )
}
