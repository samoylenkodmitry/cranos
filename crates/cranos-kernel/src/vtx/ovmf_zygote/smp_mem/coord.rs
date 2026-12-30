use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

pub(in crate::vtx::ovmf_zygote) struct OvmfSmpCoord {
    pub(in crate::vtx::ovmf_zygote) in_vmx_barrier: AtomicU32,
    pub(in crate::vtx::ovmf_zygote) both_in_vmx: AtomicBool,
    pub(in crate::vtx::ovmf_zygote) abort_barrier: AtomicBool,
    pub(in crate::vtx::ovmf_zygote) stop_ap: AtomicBool,
    pub(in crate::vtx::ovmf_zygote) ept_gen: AtomicU64,
    pub(in crate::vtx::ovmf_zygote) ap_init_seq: AtomicU32,
    ap_sipi_seq: AtomicU32,
    pub(in crate::vtx::ovmf_zygote) ap_sipi_packed: AtomicU64,
    pub(in crate::vtx::ovmf_zygote) ap_sipi_wakeups: AtomicU32,
    ap_irr: [AtomicU64; 4],
    bsp_irr: [AtomicU64; 4],
}

impl OvmfSmpCoord {
    pub(in crate::vtx::ovmf_zygote) const fn new() -> Self {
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

    pub(in crate::vtx::ovmf_zygote) fn post_ap_init(&self) {
        self.ap_init_seq.fetch_add(1, Ordering::SeqCst);
    }

    pub(in crate::vtx::ovmf_zygote) fn post_ap_sipi(&self, vector: u8) {
        let seq = self.ap_sipi_seq.fetch_add(1, Ordering::SeqCst) + 1;
        let packed = (u64::from(seq) << 8) | u64::from(vector);
        self.ap_sipi_packed.store(packed, Ordering::SeqCst);
    }

    pub(in crate::vtx::ovmf_zygote) fn post_ap_irq(&self, vec: u8) {
        self.ap_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    pub(in crate::vtx::ovmf_zygote) fn post_bsp_irq(&self, vec: u8) {
        self.bsp_irr[(vec >> 6) as usize].fetch_or(1u64 << (vec & 63), Ordering::SeqCst);
    }

    pub(in crate::vtx::ovmf_zygote) fn drain_ap_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.ap_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }

    pub(in crate::vtx::ovmf_zygote) fn drain_bsp_irr(&self, dst: &mut [u64; 4]) {
        for (slot, atom) in dst.iter_mut().zip(&self.bsp_irr) {
            let bits = atom.swap(0, Ordering::AcqRel);
            *slot |= bits;
        }
    }
}
