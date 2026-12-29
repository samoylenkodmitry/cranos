use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::mp_table::{GPU_SERVICE_MAX_VCPUS, MAX_VM_VCPUS};

use crate::mem;
use crate::smp::ApHandle;
use crate::sync::SpinMutex;

use super::consts::{SmpSlot, VcpuDmaPages};
use super::table::{SMP_APP_SLOTS, SMP_SVC_PAGES, SmpAppSlot, release_smp_slot_for};

pub(in super::super) enum ReservationMode {
    Dedicated(Vec<ApHandle>),
    Pooled { vcpu_count: usize, active: bool },
}

pub(crate) struct SmpVcpuReservation {
    slot: SmpSlot,
    mode: ReservationMode,
}

impl SmpVcpuReservation {
    pub fn new_for_slot(slot: SmpSlot, handles: Vec<ApHandle>) -> Self {
        Self {
            slot,
            mode: ReservationMode::Dedicated(handles),
        }
    }

    pub fn new_pooled(slot_idx: usize, vcpu_count: usize) -> Self {
        Self {
            slot: SmpSlot::App(slot_idx),
            mode: ReservationMode::Pooled {
                vcpu_count,
                active: true,
            },
        }
    }

    pub fn slot(&self) -> SmpSlot {
        self.slot
    }

    pub fn len(&self) -> usize {
        match &self.mode {
            ReservationMode::Dedicated(h) => h.len(),
            ReservationMode::Pooled { vcpu_count, .. } => *vcpu_count,
        }
    }

    pub fn first_apic_id(&self) -> Option<u32> {
        match &self.mode {
            ReservationMode::Dedicated(h) => h.first().map(|ap| ap.apic_id),
            ReservationMode::Pooled { .. } => None,
        }
    }

    pub(in super::super) fn take_mode(&mut self) -> ReservationMode {
        core::mem::replace(
            &mut self.mode,
            ReservationMode::Pooled {
                vcpu_count: 0,
                active: false,
            },
        )
    }
}

impl Drop for SmpVcpuReservation {
    fn drop(&mut self) {
        match &mut self.mode {
            ReservationMode::Dedicated(handles) => {
                if !handles.is_empty() {
                    for h in handles.drain(..) {
                        crate::smp::cancel_unstarted_ap(h);
                    }
                    release_smp_slot_for(self.slot);
                }
            }
            ReservationMode::Pooled { active, .. } => {
                if *active {
                    *active = false;
                    release_smp_slot_for(self.slot);
                }
            }
        }
    }
}

fn alloc_vcpu_dma_array<const N: usize>(
    lock: &SpinMutex<Option<[VcpuDmaPages; N]>>,
) -> Result<[VcpuDmaPages; N], String> {
    let mut guard = lock.lock();
    if let Some(pages) = *guard {
        return Ok(pages);
    }
    let mut pages = [VcpuDmaPages {
        vmcb_pa: 0,
        hsave_pa: 0,
        host_vmcb_pa: 0,
    }; N];
    for slot in &mut pages {
        slot.vmcb_pa = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("SMP VMCB page allocation failed"))?;
        slot.hsave_pa = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("SMP HSAVE page allocation failed"))?;
        slot.host_vmcb_pa = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("SMP host VMCB page allocation failed"))?;
    }
    *guard = Some(pages);
    Ok(pages)
}

pub(in super::super) fn ensure_vcpu_dma_pages(
    slot: SmpSlot,
) -> Result<[VcpuDmaPages; MAX_VM_VCPUS], String> {
    match slot {
        SmpSlot::App(i) => match SMP_APP_SLOTS.get_or_init(i, SmpAppSlot::new) {
            Some(entry) => alloc_vcpu_dma_array(&entry.pages),
            None => Err(String::from("invalid SMP app slot index")),
        },
        SmpSlot::GpuService => {
            let mut pages = [VcpuDmaPages {
                vmcb_pa: 0,
                hsave_pa: 0,
                host_vmcb_pa: 0,
            }; MAX_VM_VCPUS];
            pages[..GPU_SERVICE_MAX_VCPUS].copy_from_slice(&alloc_vcpu_dma_array(&SMP_SVC_PAGES)?);
            Ok(pages)
        }
    }
}
