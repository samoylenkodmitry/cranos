use core::ptr::write_volatile;
use core::sync::atomic::Ordering;

use cranos_runtime::iommu_domain::PCI_CMD_MEM_SPACE;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::{
    DesiredMsiRoute, InlineDesiredMsiRoutes, MsiRouteKey, find_msi_slot,
    reconcile_msi_slot_bindings,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    first_pending_guest_vector, pop_next_set_slot,
};
use cranos_runtime::pci_passthrough::{BarKind, PciAddress};

use crate::idt::{self, GPU_MSI_VECTOR_BASE, GPU_MSI_VECTOR_COUNT};
use crate::pci::pci_write32;

use super::runtime::GpuPassthroughRuntime;
use super::types::{ACTIVE_GPU_INSTANCE, VIRTUAL_GPU_DEV, pci_read16, pci_write16};

impl GpuPassthroughRuntime {
    /// Latches a synthetic pending interrupt on `slot` (`0..16`) for probe verification of
    /// route-reconfiguration pending-bit retirement (no-op on bare-metal instances).
    pub fn latch_synthetic_msi_slot(&mut self, slot: usize) {
        if !self.backend.as_bare_metal() && slot < GPU_MSI_VECTOR_COUNT {
            self.synthetic_pending_slots |= 1u32 << slot;
        }
    }

    /// Returns the assigned host vector slot (`0..16`) for MSI-X `(guest_func, entry_idx)`.
    pub fn msix_slot(&self, guest_func: u8, entry_idx: u16) -> Option<usize> {
        let key = MsiRouteKey {
            guest_addr: PciAddress {
                bus: 0,
                dev: VIRTUAL_GPU_DEV,
                func: guest_func,
            },
            entry_idx: Some(entry_idx),
        };
        find_msi_slot(&self.slot_bindings, key)
    }

    /// Drains any fired host (or synthetic probe) GPU MSI/MSI-X vectors into the guest pending
    /// bitmap and returns the next pending guest interrupt vector (`0x20..=0xFF`) without clearing
    /// it yet.
    pub fn peek_pending_guest_vector(&mut self) -> Option<u8> {
        if !self.silenced {
            let fired = if self.backend.as_bare_metal() {
                if ACTIVE_GPU_INSTANCE.load(Ordering::Acquire) == self.instance_id {
                    idt::take_gpu_msi_pending()
                } else {
                    0
                }
            } else {
                core::mem::take(&mut self.synthetic_pending_slots)
            };
            let mut rem = fired;
            while let Some(slot) = pop_next_set_slot(&mut rem) {
                if slot < GPU_MSI_VECTOR_COUNT
                    && let Some(binding) = self.slot_bindings[slot]
                    && binding.guest_vector >= 0x20
                {
                    let vec = binding.guest_vector;
                    let word = (vec >> 6) as usize;
                    let bit = vec & 63;
                    self.pending_guest_vectors[word] |= 1u64 << bit;
                }
            }
        }
        first_pending_guest_vector(&self.pending_guest_vectors)
    }

    /// Drains any fired host (or synthetic probe) GPU MSI/MSI-X vectors and invokes `emit`
    /// with `(guest_vector, guest_dest, guest_logical)` so SMP guests can route each interrupt
    /// to the exact target vCPU LAPIC programmed by the guest OS.
    pub fn drain_pending_guest_irqs(&mut self, mut emit: impl FnMut(u8, u8, bool)) {
        if self.silenced {
            return;
        }
        let fired = if self.backend.as_bare_metal() {
            if ACTIVE_GPU_INSTANCE.load(Ordering::Acquire) == self.instance_id {
                idt::take_gpu_msi_pending()
            } else {
                0
            }
        } else {
            core::mem::take(&mut self.synthetic_pending_slots)
        };
        let mut rem = fired;
        while let Some(slot) = pop_next_set_slot(&mut rem) {
            if slot < GPU_MSI_VECTOR_COUNT
                && let Some(binding) = self.slot_bindings[slot]
                && binding.guest_vector >= 0x20
            {
                emit(
                    binding.guest_vector,
                    binding.guest_dest,
                    binding.guest_logical,
                );
            }
        }
    }

    /// Marks guest vector `vec` as injected into `VMCB_EVENTINJ`.
    pub fn ack_delivered_guest_vector(&mut self, vec: u8) {
        let word = (vec >> 6) as usize;
        let bit = vec & 63;
        self.pending_guest_vectors[word] &= !(1u64 << bit);
    }

    /// Returns the currently active guest MSI-X route for `(guest_func, entry_idx)`.
    pub fn msix_route(
        &self,
        guest_func: u8,
        entry_idx: usize,
    ) -> Option<cranos_runtime::pci_passthrough::MsiRoute> {
        self.bus.msix_route(
            PciAddress {
                bus: 0,
                dev: VIRTUAL_GPU_DEV,
                func: guest_func,
            },
            entry_idx,
        )
    }

    pub(super) fn disable_all_physical_interrupts(&self) {
        if !self.backend.as_bare_metal() {
            return;
        }
        for f in &self.funcs {
            let a = f.host_addr;
            if let Some(msi) = f.msi {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msi.cap_offset + 2);
                pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 2, ctrl & !1);
            }
            if let Some(msix) = f.msix {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msix.cap_offset + 2);
                pci_write16(
                    a.bus,
                    a.dev,
                    a.func,
                    msix.cap_offset + 2,
                    (ctrl & !(1 << 15)) | (1 << 14),
                );
            }
        }
    }

    fn clear_slot_pending(&mut self, slot: usize) {
        if slot >= GPU_MSI_VECTOR_COUNT {
            return;
        }
        if self.backend.as_bare_metal() {
            let _ = idt::take_gpu_msi_slot(slot);
        } else {
            self.synthetic_pending_slots &= !(1u32 << slot);
        }
    }

    pub(super) fn sync_physical_interrupts(&mut self) {
        // 1. Collect all currently enabled, unmasked guest MSI / MSI-X routes on the stack.
        let mut desired = InlineDesiredMsiRoutes::<32>::new();
        for f in &self.funcs {
            if f.msi.is_some()
                && let Some(route) = self.bus.msi_route(f.guest_addr)
                && route.enabled
                && !route.masked
                && route.vector >= 0x20
            {
                desired.push(DesiredMsiRoute {
                    key: MsiRouteKey {
                        guest_addr: f.guest_addr,
                        entry_idx: None,
                    },
                    guest_vector: route.vector,
                    guest_dest: route.dest_apic_id,
                    guest_logical: (route.address & 4) != 0,
                });
            }
            if let Some(msix) = f.msix {
                for entry in 0..msix.table_size {
                    if let Some(route) = self.bus.msix_route(f.guest_addr, entry as usize)
                        && route.enabled
                        && !route.masked
                        && route.vector >= 0x20
                    {
                        desired.push(DesiredMsiRoute {
                            key: MsiRouteKey {
                                guest_addr: f.guest_addr,
                                entry_idx: Some(entry),
                            },
                            guest_vector: route.vector,
                            guest_dest: route.dest_apic_id,
                            guest_logical: (route.address & 4) != 0,
                        });
                    }
                }
            }
        }

        // 2. Mask physical MSI / MSI-X hardware BEFORE retiring or reassigning any host slot
        //    so no stale hardware interrupt can fire during slot transition.
        if self.backend.as_bare_metal() {
            self.disable_all_physical_interrupts();
        }

        // 3 & 4. Reconcile slot bindings preserving unchanged routes and draining pending latches
        //        for every retired, re-vectored, or newly bound host slot.
        let mut clear_mask =
            reconcile_msi_slot_bindings(&mut self.slot_bindings, desired.as_slice());
        while let Some(slot) = pop_next_set_slot(&mut clear_mask) {
            self.clear_slot_pending(slot);
        }

        if !self.backend.as_bare_metal() {
            return;
        }

        // 5. Program physical MSI / MSI-X hardware to each route's stable host vector slot.
        let target_apic = self.msi_target_apic_id & 0xFF;
        let host_msi_addr = 0xFEE0_0000u32 | (target_apic << 12);

        for f in &self.funcs {
            let a = f.host_addr;
            if let Some(msi) = f.msi {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msi.cap_offset + 2) & !1;
                let key = MsiRouteKey {
                    guest_addr: f.guest_addr,
                    entry_idx: None,
                };
                if let Some(slot) = find_msi_slot(&self.slot_bindings, key) {
                    let host_vec = (GPU_MSI_VECTOR_BASE as u16) + (slot as u16);
                    pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 4, host_msi_addr);
                    if msi.is_64bit {
                        pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 8, 0);
                        pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 12, host_vec);
                        if msi.per_vector_masking {
                            pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 16, 0);
                        }
                    } else {
                        pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 8, host_vec);
                        if msi.per_vector_masking {
                            pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 12, 0);
                        }
                    }
                    let next_ctrl = (ctrl & !(0x07 << 4)) | 1;
                    pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 2, next_ctrl);
                }
            }

            if let Some(msix) = f.msix {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msix.cap_offset + 2);
                let mem_decoded = (pci_read16(a.bus, a.dev, a.func, 0x04) & PCI_CMD_MEM_SPACE) != 0;
                let host_bar = f
                    .bars
                    .get(msix.table_bar as usize)
                    .and_then(|slot| *slot)
                    .filter(|b| b.kind != BarKind::Io);
                let mut any_enabled = false;
                if mem_decoded && let Some(bar) = host_bar {
                    let table_pa = bar.host_base.saturating_add(msix.table_offset as u64);
                    let table_bytes = (msix.table_size as u64) * 16;
                    if table_pa != 0
                        && (msix.table_offset as u64).saturating_add(table_bytes) <= bar.size
                        && f.msix_table_mapped
                    {
                        for entry in 0..msix.table_size {
                            let entry_pa = table_pa + (entry as u64) * 16;
                            let key = MsiRouteKey {
                                guest_addr: f.guest_addr,
                                entry_idx: Some(entry),
                            };
                            if let Some(slot) = find_msi_slot(&self.slot_bindings, key) {
                                let host_vec = (GPU_MSI_VECTOR_BASE as u32) + (slot as u32);
                                unsafe {
                                    write_volatile((entry_pa + 12) as *mut u32, 1);
                                    write_volatile(entry_pa as *mut u32, host_msi_addr);
                                    write_volatile((entry_pa + 4) as *mut u32, 0);
                                    write_volatile((entry_pa + 8) as *mut u32, host_vec);
                                    write_volatile((entry_pa + 12) as *mut u32, 0);
                                }
                                any_enabled = true;
                            } else {
                                unsafe {
                                    write_volatile((entry_pa + 12) as *mut u32, 1);
                                }
                            }
                        }
                    }
                }
                if any_enabled {
                    pci_write16(
                        a.bus,
                        a.dev,
                        a.func,
                        msix.cap_offset + 2,
                        (ctrl | (1 << 15)) & !(1 << 14),
                    );
                } else {
                    pci_write16(
                        a.bus,
                        a.dev,
                        a.func,
                        msix.cap_offset + 2,
                        (ctrl & !(1 << 15)) | (1 << 14),
                    );
                }
            }
        }
    }
}
