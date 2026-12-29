use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::arch::x86_64::_rdtsc;
use core::sync::atomic::Ordering;

use cranos_runtime::global_timer_owner::GlobalTimerOwner;
use cranos_runtime::guest_apics::{Apics, Start};
use cranos_runtime::guest_eth::{GUEST_MAC, GuestEthBridge};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::npt_plan::{NptDiff, NptMemoryType, NptPageSize, NptSpan, PAGE_2M};
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::{CowBudget, NvmeBackend, VirtualNvme};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsFbBuffer, BochsVbe, FwCfg, HyperVState, VirtualCmos, VirtualHpet,
    WinPointerRouter,
};

use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::{
    INTERCEPT_XSETBV, SAVE_G_PAT, Uart16550, VMCB_GUEST_ASID, VMCB_INT_CTL,
    VMCB_INTERCEPT_EXCEPTIONS, VMCB_INTERCEPT_MISC1, VMCB_INTERCEPT_MISC2, VMCB_IOPM_BASE_PA,
    VMCB_MSRPM_BASE_PA, VMCB_N_CR3, VMCB_NP_ENABLE, VMCB_TLB_CONTROL, VMCB_TSC_OFFSET, wr_u8,
    wr_u32, wr_u64,
};

use super::super::api::*;
use super::super::platform::*;
use super::super::processors::*;
use super::super::stored;

impl Guest<'_> {
    pub(in crate::svm_uefi) fn start(
        &mut self,
        copy: Option<Arc<stored::StoredGuest>>,
        prebuilt: Option<PrebuiltMemory>,
        all: &Processors,
    ) -> Result<Boot, String> {
        let pages = self.pages;
        let (host_vmcb, hsave) = (pages.host_vmcb_pa, pages.hsave_pa);
        let (cfg, flash_gpa, fw_start_off, started_from) = (
            self.cfg,
            self.flash_gpa,
            self.fw_start_off,
            self.started_from,
        );

        // 1. Reuse BSP-parallelized CoW NPT + Bochs FB if prebuilt, else build sparse 2 MiB
        //    demand-paged NPT (fresh sparse VM ID per boot generation; guard stays live on error).
        let (vm_id, frames_guard, mut npt, prebuilt_fb, start_prebuilt) = match prebuilt {
            Some(PrebuiltMemory {
                vm_id,
                npt,
                fb_frames,
                stats,
                frames,
            }) => (vm_id, frames, npt, Some(fb_frames), Some(stats)),
            None => {
                let vm_id = mem::next_sparse_vm_id();
                let frames_guard = SparseVmFramesGuard(vm_id);
                let npt = match &copy {
                    Some(copy) => copy.memory(vm_id)?,
                    None => NptTable::new_guest_ram_sparse(self.ram_bytes, 16 << 20, || {
                        mem::alloc_sparse_guest_frame(vm_id)
                    })?,
                };
                (vm_id, frames_guard, npt, None, None)
            }
        };
        let guest_mem: Arc<GuestMemTable> = npt.mem_table();
        let t_flash0 = cpu::now_nanos();

        // 2. Allocate 2 MiB-aligned frames for OVMF firmware flash aligned to end at 4 GiB.
        //    Preserves same-session OVMF NVRAM (`0..fw_varstore_len`) across warm resets while
        //    reloading immutable `OVMF_CODE` + reset vector `0xFFFF_FFF0` pristine.
        let mut flash_frames = Vec::with_capacity(self.fw_frame_count);
        for _ in 0..self.fw_frame_count {
            let hpa = mem::alloc_sparse_guest_frame(vm_id)
                .ok_or_else(|| String::from("out of 2 MiB frames for OVMF firmware"))?;
            flash_frames.push(hpa);
        }
        unsafe {
            // Only zero any leading flash padding before `fw_start_off`; the remaining range
            // is overwritten completely by `fw_varstore` + `fw_bytes`.
            if fw_start_off > 0 {
                let mut left = fw_start_off;
                for &hpa in &flash_frames {
                    let n = left.min(PAGE_2M as usize);
                    if n == 0 {
                        break;
                    }
                    crate::mem::zero_bytes_fast(hpa as *mut u8, n);
                    left -= n;
                }
            }
            if !self.fw_varstore.is_empty() {
                write_flash_slice(&flash_frames, fw_start_off, &self.fw_varstore);
            }
            write_flash_slice(
                &flash_frames,
                fw_start_off + self.fw_varstore.len(),
                &self.fw_bytes[self.fw_varstore.len()..],
            );
        }

        // 3. Allocate 16 MiB (8 x 2 MiB frames) for Bochs VBE linear GOP framebuffer unless
        //    already copied in parallel during `memory_parallel`.
        let fb_frames = match prebuilt_fb {
            Some(frames) => frames,
            None => {
                let mut fb_frames = [0u64; BOCHS_FB_FRAMES];
                for slot in &mut fb_frames {
                    let hpa = mem::alloc_sparse_guest_frame(vm_id).ok_or_else(|| {
                        String::from("out of 2 MiB frames for Bochs VBE framebuffer")
                    })?;
                    if copy.is_none() {
                        unsafe { crate::mem::zero_bytes_fast(hpa as *mut u8, PAGE_2M as usize) };
                    }
                    *slot = hpa;
                }
                if let Some(copy) = &copy {
                    unsafe { copy.draw_picture(&fb_frames) };
                }
                fb_frames
            }
        };
        let bochs_fb_gpa = copy
            .as_ref()
            .map_or(BOCHS_FB_GPA, |copy| copy.picture_gpa());

        // Install OVMF flash + the Bochs FB into NPT.
        {
            let mut diff = NptDiff::default();
            for (i, &hpa) in flash_frames.iter().enumerate() {
                diff.map_spans.push(NptSpan {
                    guest_gpa: flash_gpa + (i as u64) * PAGE_2M,
                    host_hpa: hpa,
                    page_size: NptPageSize::Page2M,
                    page_count: 1,
                    memory_type: NptMemoryType::WriteBack,
                    writable: true,
                });
            }
            for (i, &hpa) in fb_frames.iter().enumerate() {
                diff.map_spans.push(NptSpan {
                    guest_gpa: bochs_fb_gpa + (i as u64) * PAGE_2M,
                    host_hpa: hpa,
                    page_size: NptPageSize::Page2M,
                    page_count: 1,
                    memory_type: NptMemoryType::WriteBack,
                    writable: true,
                });
            }
            npt.apply_diff(&diff, || {})?;
        }

        // Compute the shared VM CoW budget ONCE after initial guest RAM, OVMF flash, and Bochs FB
        // setup so it accounts for post-allocation host heap free space and stays consistent across
        // in-place guest warm resets.
        if !self.cow_budget_configured {
            self.disk
                .configure_budget(CowBudget::for_host_heap(mem::heap_free_bytes()));
            self.cow_budget_configured = true;
            // The disk of a stored container has these settings already.
            if cfg.role != Role::Desktop && copy.is_none() {
                self.disk.write_settings()?;
            }
        }

        // 4. Construct fresh virtual UEFI/Windows 11 platform devices & 64-byte-aligned XSAVE
        //    buffers on the heap (never on the kernel stack inside an `async fn` polled via `pin!`).
        // The building of the devices takes a while, so it does not lie between two readings.
        let start = cpu::moment();
        let boot_start_ns = start.ns;
        let start_flash_us = boot_start_ns.saturating_sub(t_flash0) / 1000;
        let fw_cfg_init = if copy.is_some() {
            FwCfg::new_restored(all.count() as u8)
        } else {
            let mut fc = FwCfg::new(&self.acpi_cfg);
            // Tell OVMF to reserve a 64-bit PCI MMIO window without colliding with our RAM.
            fc.add_file("opt/ovmf/X-PciMmio64Mb", b"2048\0".to_vec());
            fc
        };
        // SAFETY: this processor holds the lock of the guest, and no processor is inside of it.
        unsafe { all.power_on() };
        let mut apics = Apics::new(all.count(), self.tsc_hz);
        let mut exec = Box::new(UefiExecBox {
            pci: VirtualPciBus::new(),
            vbe: BochsVbe::new(),
            nvme: if copy.is_some() {
                VirtualNvme::new(0)
            } else {
                VirtualNvme::new_namespace_specs(self.disk.namespace_specs())
            },
            xhci: VirtualXhci::new(),
            e1000: VirtualE1000::new(self.net_lease.is_some() || cfg.agent_mode),
            eth_bridge: GuestEthBridge::new(GUEST_MAC),
            pointer_route: WinPointerRouter::new(),
            ioapic: VirtualIoapic::new(0),
            hpet: VirtualHpet::new(boot_start_ns),
            acpi_pm: AcpiPm::new(boot_start_ns),
            cmos: VirtualCmos::new(self.ram_layout, all.count() as u8),
            hyperv: HyperVState::new(boot_start_ns, self.tsc_hz),
            legacy: LegacyPcState::new(),
            uart: Uart16550::default(),
            fw_cfg: fw_cfg_init,
        });
        if cfg.network == GuestNetwork::NoCard {
            exec.pci.remove_network_card();
        }
        if let Some(copy) = &copy {
            copy.load_devices(&mut exec, start)?;
        }
        let start_devices_us = cpu::now_nanos().saturating_sub(boot_start_ns) / 1000;
        UEFI_ACPI_POWER_BUTTON_READY.store(exec.acpi_pm.power_button_enabled(), Ordering::Release);
        if self.warm_resets.count() == 0 {
            {
                let mut st = UEFI_STATUS.lock();
                *st = UefiStatus {
                    running: true,
                    firmware: String::from(self.fw_path),
                    disk: String::from(cfg.disk_spec.as_deref().unwrap_or("")),
                    mem_mib: self.mem_mib,
                    bochs_fb_gpa,
                    nvme_bar_gpa: exec.pci.nvme_bar(),
                    xhci_bar_gpa: exec.pci.xhci_bar(),
                    e1000_bar_gpa: exec.pci.e1000_bar(),
                    e1000_io_bar: exec.pci.e1000_io_bar(),
                    e1000_link_up: exec.e1000.link_up(),
                    net_lease_active: self.net_lease.is_some(),
                    net_lease_recoveries: self.net_recovery.recoveries(),
                    cow_cap_pages: self.disk.cow_cap_pages(),
                    started_from,
                    processors: all.count(),
                    copy_refused: self.copy_refused.clone(),
                    ..UefiStatus::default()
                };
            }
            kprintln!(
                "[uefi] starting AMD SVM UEFI VM from the {started_from} (fw='{}' {} KiB [nvram={} KiB], disk='{}' {} sectors, ram={} MiB, cow_cap={} pages / {} MiB, net_lease={})",
                self.fw_path,
                self.fw_bytes.len() / 1024,
                self.fw_varstore_len / 1024,
                cfg.disk_spec.as_deref().unwrap_or("none"),
                self.disk.total_sectors(),
                self.mem_mib,
                self.disk.cow_cap_pages(),
                (self.disk.cow_cap_pages() * 4) / 1024,
                self.net_lease.is_some()
            );
        } else {
            let mut st = UEFI_STATUS.lock();
            st.bochs_fb_gpa = bochs_fb_gpa;
            st.nvme_bar_gpa = exec.pci.nvme_bar();
            st.xhci_bar_gpa = exec.pci.xhci_bar();
            st.e1000_bar_gpa = exec.pci.e1000_bar();
            st.e1000_io_bar = exec.pci.e1000_io_bar();
            st.e1000_link_up = exec.e1000.link_up();
            st.e1000_tx_frames = 0;
            st.e1000_rx_frames = 0;
            st.e1000_irqs = 0;
            st.e1000_dhcp_acks = 0;
            st.e1000_arp_replies = 0;
            st.net_lease_active = self.net_lease.is_some();
            st.net_lease_recoveries = self.net_recovery.recoveries();
            st.tablet_active = false;
            st.tablet_reports = 0;
            st.xhci_cmds = 0;
            st.xhci_ep0 = 0;
            st.xhci_port_resets = 0;
            st.vbe_enabled = false;
            st.halted = false;
            st.warm_resets = self.warm_resets.count();
            st.last_reset_source.clear();
            if let Some(src) = self.warm_resets.last_source() {
                st.last_reset_source.push_str(src.as_str());
            }
        }

        // 5. Initialize IOPM (intercept all ports), MSRPM (intercept everything except fast syscall/FS/GS),
        //    and VMCB at x86 16-bit hardware reset vector (`VMCB_CLEAN=0`, `VMCB_TLB_CONTROL=1`).
        unsafe {
            core::ptr::write_bytes(host_vmcb as *mut u8, 0, 4096);
            core::ptr::write_bytes(hsave as *mut u8, 0, 4096);
            core::ptr::write_bytes(pages.iopm_pa as *mut u8, 0xFF, 3 * 4096);
            // Use the shared fail-closed MSRPM builder: allows read-only IA32_TSC and VMLOAD/VMSAVE
            // isolated MSRs, while strictly intercepting IA32_TSC writes and TSC_AUX so a guest can
            // NEVER overwrite the physical host Ryzen TSC!
            let msrpm = &mut *(pages.msrpm_pa as *mut [u8; cranos_runtime::svm_msrpm::MSRPM_BYTES]);
            cranos_runtime::svm_msrpm::init_guest_msrpm(msrpm);
            if self.v_spec_ctrl {
                cranos_runtime::svm_msrpm::allow_spec_ctrl(msrpm);
            }
        }
        // All processors have the same clock.
        let tsc_offset = 0u64.wrapping_sub(unsafe { _rdtsc() });
        for id in 0..all.count() {
            // SAFETY: see above.
            let p = unsafe { all.at(id) };
            let vmcb = p.vmcb;
            unsafe {
                core::ptr::write_bytes(vmcb as *mut u8, 0, 4096);
                // Control Area (match svm.rs: intercept #DF, ASID=1, 1-byte TLB_CONTROL, VMCB_CLEAN=0).
                wr_u32(vmcb, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
                wr_u32(vmcb, VMCB_INTERCEPT_MISC1, BASE_MISC1_INTERCEPTS);
                wr_u32(
                    vmcb,
                    VMCB_INTERCEPT_MISC2,
                    (1 << 0)
                        | (1 << 1)
                        | if self.host_xsave.is_some() {
                            INTERCEPT_XSETBV
                        } else {
                            0
                        },
                );
                wr_u64(vmcb, VMCB_IOPM_BASE_PA, pages.iopm_pa);
                wr_u64(vmcb, VMCB_MSRPM_BASE_PA, pages.msrpm_pa);
                wr_u64(vmcb, VMCB_TSC_OFFSET, tsc_offset);
                wr_u32(vmcb, VMCB_GUEST_ASID, 1);
                wr_u8(vmcb, VMCB_TLB_CONTROL, 1);
                wr_u32(vmcb, VMCB_INT_CTL, self.base_int_ctl);
                wr_u64(vmcb, VMCB_NP_ENABLE, 1);
                wr_u64(vmcb, VMCB_N_CR3, npt.root_pa());
                // x86 16-bit Hardware Reset Vector -> OVMF SEC at 0xFFFF_FFF0
                p.stand_at(0xF000, 0xFFFF_0000, 0xFFF0);
                wr_u64(vmcb, SAVE_G_PAT, 0x0007_0406_0007_0406);
            }
            if let Some(copy) = &copy {
                unsafe { copy.load_processor(p, &mut apics[id], start)? };
                if apics[id].start != Start::Waits {
                    apics.wake(id);
                }
            }
        }
        Ok(Boot {
            exec,
            npt: all.guard(npt),
            apics,
            wants_still: false,
            still: (1 << all.count()) - 2,
            halted: (1 << all.count()) - 2,
            global_timer: GlobalTimerOwner::new(),
            halts: 0,
            all_rest: 0,
            guest_mem,
            flash_frames,
            fb_frames,
            bochs_fb_gpa,
            vm_id,
            boot_start_ns,
            boot_start_tsc: start.tsc,
            fb_buf: BochsFbBuffer::new(),
            last_fb_present_ns: 0,
            draws: false,
            last_periph_poll_ns: 0,
            periph_dirty: true,
            host_wakes: UEFI_HOST_WAKES.load(Ordering::Acquire),
            last_net_rx_poll_ns: 0,
            logged_vbe: false,
            logged_nvme: false,
            logged_tablet: false,
            logged_e1000: false,
            logged_mmio: false,
            looks_at_start: copy.is_some(),
            mmio_counts: MmioCounts::default(),
            start_prebuilt,
            start_flash_us,
            start_devices_us,
            shutdown_reason: String::new(),
            reset_req: None,
            _frames: frames_guard,
            copy,
            pending_learn: None,
        })
    }
}
