use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU32, Ordering};

use cranos_runtime::page_change::{Changes, Inside};
use cranos_runtime::vlapic::VcpuHltController;

use super::super::api::BASE_MISC1_INTERCEPTS;
use super::super::platform::ShadowMtrrs;
use crate::cpu;
use crate::mem;
use crate::npt::{NptShootdown, NptTable};
use crate::svm::{
    EFER_SVME, GuestRegs, SAVE_CPL, SAVE_CR0, SAVE_CR3, SAVE_CR4, SAVE_CS, SAVE_DR6, SAVE_DR7,
    SAVE_DS, SAVE_EFER, SAVE_ES, SAVE_FS, SAVE_GDTR, SAVE_GS, SAVE_IDTR, SAVE_LDTR, SAVE_RAX,
    SAVE_RFLAGS, SAVE_RIP, SAVE_RSP, SAVE_SPEC_CTRL, SAVE_SS, SAVE_TR, VMCB_EVENTINJ,
    VMCB_GUEST_ASID, VMCB_INT_CTL, VMCB_INT_SHADOW, VMCB_INTERCEPT_MISC1, VMCB_TLB_CONTROL,
    XsaveState, wr_u8, wr_u32, wr_u64, write_seg,
};
use crate::svm_smp::Turn;
use crate::sync::SpinMutex;

static MORE_BLOCKS: SpinMutex<Vec<u64>> = SpinMutex::new(Vec::new());

#[repr(C, align(64))]
pub(in crate::svm_uefi) struct Processor {
    pub(in crate::svm_uefi) id: usize,
    place: Option<(u32, u32)>,
    pub(in crate::svm_uefi) host_xs: XsaveState,
    pub(in crate::svm_uefi) guest_xs: XsaveState,
    pub(in crate::svm_uefi) regs: GuestRegs,
    pub(in crate::svm_uefi) vmcb: u64,
    pub(in crate::svm_uefi) vmcb_clean: u32,
    pub(in crate::svm_uefi) mtrrs: ShadowMtrrs,
    pub(in crate::svm_uefi) xcr0: u64,
    pub(in crate::svm_uefi) tsc_aux: u64,
    pub(in crate::svm_uefi) spec_ctrl: u64,
    pub(in crate::svm_uefi) hlt: VcpuHltController,
    pub(in crate::svm_uefi) assist_page: u64,
    pub(in crate::svm_uefi) lazy_eoi_active: bool,
    pub(in crate::svm_uefi) flushed_moves: u64,
    known_change: u64,
    pub(in crate::svm_uefi) slice_exits: u32,
    pub(in crate::svm_uefi) fast_exits: u64,
    pub(in crate::svm_uefi) pending_fast_eois: u32,
    pub(in crate::svm_uefi) slice_start_ns: u64,
    pub(in crate::svm_uefi) slice_deadline_tsc: u64,
    pub(in crate::svm_uefi) gives_way: bool,
    pub(in crate::svm_uefi) wakes: u64,
    pub(in crate::svm_uefi) long_rest: Option<u64>,
    pub(in crate::svm_uefi) overslept: bool,
}

impl Processor {
    fn new(id: usize, vmcb: u64) -> Self {
        Self {
            id,
            place: None,
            host_xs: XsaveState::reset_default(),
            guest_xs: XsaveState::reset_default(),
            regs: GuestRegs::default(),
            vmcb,
            vmcb_clean: 0,
            mtrrs: ShadowMtrrs::new(),
            xcr0: 1,
            tsc_aux: 0,
            spec_ctrl: 0,
            hlt: VcpuHltController::new(),
            assist_page: 0,
            lazy_eoi_active: false,
            flushed_moves: 0,
            known_change: 0,
            slice_exits: 0,
            fast_exits: 0,
            pending_fast_eois: 0,
            slice_start_ns: cpu::now_nanos(),
            slice_deadline_tsc: 0,
            gives_way: false,
            wakes: 0,
            long_rest: None,
            overslept: false,
        }
    }

    pub(super) unsafe fn come_to(&mut self, core: &mut Turn, flush_tlb_ctrl: u8) {
        let place = Some((core.apic_id, core.asid));
        let full_flush = core::mem::take(&mut core.flush);
        if full_flush || self.place != place {
            unsafe {
                wr_u32(self.vmcb, VMCB_GUEST_ASID, core.asid);
                wr_u8(
                    self.vmcb,
                    VMCB_TLB_CONTROL,
                    if full_flush { 1 } else { flush_tlb_ctrl },
                );
            }
            self.vmcb_clean = 0;
            self.place = place;
        }
    }

    pub(in crate::svm_uefi) unsafe fn stand_at(&mut self, selector: u16, base: u64, rip: u64) {
        let vmcb = self.vmcb;
        self.regs = GuestRegs {
            rdx: 0x0000_0600,
            ..Default::default()
        };
        self.hlt = VcpuHltController::new();
        self.lazy_eoi_active = false;
        self.pending_fast_eois = 0;
        unsafe {
            wr_u64(vmcb, VMCB_EVENTINJ, 0);
            wr_u64(vmcb, VMCB_INT_SHADOW, 0);
            write_seg(vmcb, SAVE_CS, selector, 0x009B, 0xFFFF, base);
            for segment in [SAVE_DS, SAVE_ES, SAVE_FS, SAVE_GS, SAVE_SS] {
                write_seg(vmcb, segment, 0, 0x0093, 0xFFFF, 0);
            }
            write_seg(vmcb, SAVE_LDTR, 0, 0x0082, 0xFFFF, 0);
            write_seg(vmcb, SAVE_TR, 0, 0x008B, 0xFFFF, 0);
            write_seg(vmcb, SAVE_GDTR, 0, 0, 0xFFFF, 0);
            write_seg(vmcb, SAVE_IDTR, 0, 0, 0xFFFF, 0);
            wr_u8(vmcb, SAVE_CPL, 0);
            wr_u64(vmcb, SAVE_EFER, EFER_SVME);
            wr_u64(vmcb, SAVE_CR0, 0x0000_0010); // ET=1 (cached WB for fast SEC/PEI)
            wr_u64(vmcb, SAVE_CR3, 0);
            wr_u64(vmcb, SAVE_CR4, 0);
            wr_u64(vmcb, SAVE_DR6, 0xFFFF_0FF0);
            wr_u64(vmcb, SAVE_DR7, 0x0400);
            wr_u64(vmcb, SAVE_RFLAGS, 0x2);
            wr_u64(vmcb, SAVE_RIP, rip);
            wr_u64(vmcb, SAVE_RSP, 0);
            wr_u64(vmcb, SAVE_RAX, 0);
            wr_u64(vmcb, SAVE_SPEC_CTRL, 0);
        }
        self.spec_ctrl = 0;
        self.vmcb_clean = 0;
    }

    pub(in crate::svm_uefi) unsafe fn start_at(&mut self, page: u8, base_int_ctl: u32) {
        unsafe {
            self.stand_at(u16::from(page) << 8, u64::from(page) << 12, 0);
            wr_u32(self.vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
            wr_u32(self.vmcb, VMCB_INT_CTL, base_int_ctl);
        }
        self.vmcb_clean = 0;
    }
}

#[repr(align(64))]
struct Place {
    inside: Inside,
    apic_id: AtomicU32,
}

impl Place {
    const fn new() -> Self {
        Self {
            inside: Inside::new(),
            apic_id: AtomicU32::new(u32::MAX),
        }
    }

    #[inline]
    fn sync_apic(&self, apic_id: u32) {
        if self.apic_id.load(Ordering::Relaxed) != apic_id {
            self.apic_id.store(apic_id, Ordering::Release);
        }
    }
}

struct InGuest {
    changes: Changes,
    places: Vec<Place>,
}

impl InGuest {
    fn begin_commit(&self) {
        self.changes
            .begin_commit(self.places.iter().map(|place| &place.inside), |id| {
                crate::smp::wake_ap(self.places[id].apic_id.load(Ordering::Acquire));
            });
    }

    fn end_commit(&self) {
        self.changes.end_commit();
    }

    fn leave_for_stop(&self) {
        self.changes
            .leave_for_stop(self.places.iter().map(|place| &place.inside), |id| {
                crate::smp::wake_ap(self.places[id].apic_id.load(Ordering::Acquire));
            });
    }
}

impl NptShootdown for Arc<InGuest> {
    fn begin_commit(&self) {
        InGuest::begin_commit(self);
    }

    fn end_commit(&self) {
        InGuest::end_commit(self);
    }
}

pub(in crate::svm_uefi) struct Processors {
    all: Vec<UnsafeCell<Box<Processor>>>,
    in_guest: Arc<InGuest>,
}

// SAFETY: see the comment of `Processor`.
unsafe impl Send for Processors {}
unsafe impl Sync for Processors {}

impl Processors {
    pub(in crate::svm_uefi) fn new(count: usize, first_block: u64) -> Result<Self, String> {
        let mut more = MORE_BLOCKS.lock();
        while more.len() + 1 < count {
            let block = mem::alloc_dma_zeroed(4096, 4096)
                .ok_or("no memory for another processor of the guest")?;
            more.push(block);
        }
        let blocks = core::iter::once(first_block)
            .chain(more.iter().copied())
            .take(count);
        let mut all = Vec::with_capacity(count);
        for (id, block) in blocks.enumerate() {
            all.push(UnsafeCell::new(Box::new(Processor::new(id, block))));
        }
        let mut places = Vec::with_capacity(all.len());
        for _ in 0..all.len() {
            places.push(Place::new());
        }
        Ok(Self {
            all,
            in_guest: Arc::new(InGuest {
                changes: Changes::new(),
                places,
            }),
        })
    }

    pub(in crate::svm_uefi) fn count(&self) -> usize {
        self.all.len()
    }

    #[allow(clippy::mut_from_ref)]
    pub(in crate::svm_uefi) unsafe fn at(&self, id: usize) -> &mut Processor {
        unsafe { &mut *self.all[id].get() }
    }

    pub(in crate::svm_uefi) fn others_leave(&self) {
        if self.count() > 1 {
            self.in_guest.leave_for_stop();
        }
    }

    pub(in crate::svm_uefi) fn guard(&self, npt: NptTable) -> NptTable {
        if self.count() == 1 {
            return npt;
        }
        npt.with_shootdown(self.in_guest.clone())
    }

    pub(in crate::svm_uefi) unsafe fn power_on(&self) {
        self.in_guest.changes.clear_stopping();
        for id in 0..self.count() {
            let p = unsafe { self.at(id) };
            // The number of the last change goes on, because `changes` does.
            *p = Processor {
                known_change: p.known_change,
                ..Processor::new(id, p.vmcb)
            };
        }
    }

    pub(in crate::svm_uefi) fn enters(&self, p: &mut Processor, core: &Turn) -> bool {
        let place = &self.in_guest.places[p.id];
        place.sync_apic(core.apic_id);
        place
            .inside
            .enter(&self.in_guest.changes, &mut p.known_change)
    }

    pub(super) fn reenter_after_shootdown(&self, p: &mut Processor, core: &Turn) -> Option<bool> {
        let place = &self.in_guest.places[p.id];
        place.sync_apic(core.apic_id);
        place
            .inside
            .reenter_after_shootdown(&self.in_guest.changes, &mut p.known_change)
    }

    #[inline]
    pub(in crate::svm_uefi) fn has_no_pending_change(&self, p: &Processor) -> bool {
        self.in_guest.changes.newest() == p.known_change
    }

    #[inline]
    pub(super) fn is_stopping(&self) -> bool {
        self.in_guest.changes.is_stopping()
    }

    pub(super) fn left(&self, id: usize) {
        self.in_guest.places[id].inside.leave();
    }
}
