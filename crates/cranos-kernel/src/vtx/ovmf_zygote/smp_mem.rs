use crate::ring0;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::vlapic::{IcrAction, VirtualLapic};
use cranos_runtime::vtx_ept::{CR0_PG, EFER_LMA};

use super::super::ept::SparseVmFramesGuard;

// ============================================================================
// Intel VT-x Phase 18: Real Unmodified 2-vCPU `OVMF.4m.fd` Persistent
// Cold-Reload (`CRNVTXW2`) + Sub-ms Dual CoW Clones + `win_agent_proto`
// ============================================================================

pub(super) struct OvmfSmpCoord {
    pub(super) in_vmx_barrier: AtomicU32,
    pub(super) both_in_vmx: AtomicBool,
    pub(super) abort_barrier: AtomicBool,
    pub(super) stop_ap: AtomicBool,
    pub(super) ept_gen: AtomicU64,
    pub(super) ap_init_seq: AtomicU32,
    ap_sipi_seq: AtomicU32,
    pub(super) ap_sipi_packed: AtomicU64,
    pub(super) ap_sipi_wakeups: AtomicU32,
    ap_irr: [AtomicU64; 4],
    bsp_irr: [AtomicU64; 4],
}

impl OvmfSmpCoord {
    pub(super) const fn new() -> Self {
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

    pub(super) fn post_ap_init(&self) {
        self.ap_init_seq.fetch_add(1, Ordering::SeqCst);
    }

    pub(super) fn post_ap_sipi(&self, vector: u8) {
        let seq = self.ap_sipi_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let packed = (u64::from(seq) << 8) | u64::from(vector);
        self.ap_sipi_packed.store(packed, Ordering::SeqCst);
    }

    pub(super) fn post_ap_irq(&self, vec: u8) {
        self.ap_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    pub(super) fn post_bsp_irq(&self, vec: u8) {
        self.bsp_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    pub(super) fn drain_ap_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.ap_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }

    pub(super) fn drain_bsp_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.bsp_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }
}

pub(super) fn filter_ovmf_smp_cpuid(
    leaf: u32,
    sub: u32,
    vcpu_id: u8,
    vcpu_count: u8,
) -> (u32, u32, u32, u32) {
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

pub(super) struct FrameBackedGuestMem<'a> {
    pub(super) frames: &'a SparseVmFramesGuard,
    pub(super) ram_chunks: usize,
    pub(super) fb_start: usize,
    pub(super) fb_chunks: usize,
    pub(super) bochs_fb_gpa: u64,
    pub(super) flash_start: usize,
    pub(super) flash_chunks: usize,
    pub(super) flash_gpa: u64,
}

impl FrameBackedGuestMem<'_> {
    pub(super) fn translate_gpa(&self, gpa: u64) -> Option<(u64, usize)> {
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

    pub(super) fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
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

    pub(super) fn write_gpa(&self, gpa: u64, src: &[u8]) -> bool {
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

    pub(super) fn translate_gva(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        gva: u64,
    ) -> Option<u64> {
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

    pub(super) fn fetch_insn(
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

pub(super) fn route_icr_action_smp(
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
