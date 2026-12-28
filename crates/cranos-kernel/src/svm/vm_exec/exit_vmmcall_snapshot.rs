use alloc::string::String;

use cranos_runtime::guest::Window;

use super::super::hw::*;
use super::super::hypercalls::*;
use super::state::{StepOutcome, VmExecState};

impl VmExecState<'_> {
    pub(super) fn handle_vmmcall_snapshot_poll(&mut self, next_pc: u64) {
        let v = self.pages.vmcb_pa;
        let id = match self.window {
            Some(Window::Application(id, ..)) => Some(id),
            _ => None,
        };
        let order = id.and_then(|id| save_order(id.surface));
        let val = crate::home_mark::guest_asks(id, order, self.regs.rbx, self.regs.rcx);
        unsafe {
            wr_u64(v, SAVE_RAX, val);
            wr_u64(v, SAVE_RIP, next_pc);
        }
    }

    pub(super) fn handle_vmmcall_snapshot_ready(&mut self, next_pc: u64) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        if !crate::gpu_bridge::parking::may_copy(self.regs.rcx, self.venus_grant) {
            unsafe {
                wr_u64(v, SAVE_RAX, cranos_runtime::vm_snapshot::SNAPSHOT_CARD_BUSY);
                wr_u64(v, SAVE_RIP, next_pc);
            }
            return StepOutcome::Continue;
        }
        let flags = self.regs.rcx;
        let with_card = flags & cranos_runtime::vm_snapshot::SNAP_FLAG_CARD != 0;
        let cookie_gva = self.regs.rbx;
        let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
        let live = flags & cranos_runtime::vm_snapshot::SNAP_FLAG_LIVE_SESSION != 0;
        let without_copy = live
            && matches!(self.window, Some(Window::Application(id, ..))
                if save_order(id.surface).is_some_and(|order| !order.wants_copy()));
        let capture_res: Result<u64, String> = (|| {
            if without_copy {
                return Ok(1);
            }
            let snap_name = self
                .snapshot_capture_name
                .as_deref()
                .ok_or_else(|| String::from("snapshot capture not armed"))?;
            let npt = self
                .dynamic_npt
                .as_ref()
                .ok_or_else(|| String::from("snapshot capture requires dynamic NPT"))?;
            let cookie_gpa = if cookie_gva != 0 {
                let gpa = unsafe { crate::svm_mmio::packet_page(&self.mem, cr3, cookie_gva) }
                    .ok_or_else(|| String::from("invalid snapshot cookie page"))?;
                let mut magic = [0u8; 8];
                if !unsafe { self.mem.read_bytes(gpa, &mut magic) }
                    || &magic != cranos_runtime::vm_snapshot::SNAPSHOT_COOKIE_MAGIC
                {
                    return Err(String::from("bad snapshot cookie magic"));
                }
                gpa
            } else {
                0
            };
            let t0 = unsafe { core::arch::x86_64::_rdtsc() };
            let tsc_hz = crate::cpu::tsc_hz().max(1);
            let vcpu_snap = unsafe {
                crate::vm_snapshot_host::capture_vcpu_from_vmcb(
                    v,
                    &self.regs,
                    &self.guest_fx,
                    self.guest_xcr0,
                    next_pc,
                    1,
                )
            };
            let (uart_ier, uart_lcr, uart_mcr, uart_scr) = self.uart.snapshot_state();
            let dev_snap = cranos_runtime::vm_snapshot::DeviceSnapshot {
                pic_master_imr: self.pic_imr,
                pic_slave_imr: 0xFF,
                pic_master_vec: self.pic_vec_base,
                pic_slave_vec: self.pic_vec_base.wrapping_add(8),
                uart_ier,
                uart_lcr,
            };
            let (pit_access, pit_periodic, pit_period) = self.pit.snapshot_state();
            let capture_tsc =
                unsafe { crate::guest_clock::guest_tsc(v, core::arch::x86_64::_rdtsc()) };
            let home = match self.window {
                Some(Window::Application(_, _, Some(_))) => Some(self.mmio_bus.home_fingerprint()),
                Some(Window::Application(id, _, None)) => crate::home_mark::keep(id.surface),
                _ => None,
            };
            let home_write_seq = home.unwrap_or(0);
            let app_key = self
                .snapshot_app_cfg
                .as_ref()
                .map_or_else(String::new, |c| c.app_key.clone());
            let image = self
                .snapshot_app_cfg
                .as_ref()
                .map(|c| c.image)
                .unwrap_or_default();
            let mut virtio_devs = self.mmio_bus.snapshot_virtio();
            // The guest gave the card back, and the next start brings another one.
            virtio_devs.retain(|d| with_card || d.base_gpa != crate::svm_mmio::RENDER_BASE);
            let platform_snap = cranos_runtime::vm_snapshot::PlatformSnapshot {
                pic_icw_step: self.pic_icw_step,
                pic_has_icw4: self.pic_has_icw4,
                uart_mcr,
                uart_scr,
                pit_access,
                pit_periodic,
                pit_period,
                capture_tsc,
                lapic: self.mmio_bus.snapshot_lapic(self.apic_base),
                cookie_gpa,
                cookie_gva,
                virtio_devs,
                app_key: app_key.clone(),
                image,
                home_write_seq,
                ..Default::default()
            };
            // See the capture in svm_smp.rs. This processor does not run the guest again.
            let ended = self.sparse_vm_id.filter(|_| {
                flags & cranos_runtime::vm_snapshot::SNAP_FLAG_EXIT_AFTER_CAPTURE != 0
                    && self.pci_rt.is_none()
            });
            let snap = crate::vm_snapshot_host::LiveVmSnapshot::capture_from_npt_v2(
                snap_name,
                npt,
                unsafe { crate::guest_clock::guest_hz(v) },
                alloc::vec![vcpu_snap],
                dev_snap,
                Some(platform_snap),
                ended,
            )?;
            let dt_us = ((unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0) as u128)
                * 1_000_000u128
                / (tsc_hz as u128)) as u64;
            crate::kprintln!(
                "[vm-snapshot] captured '{}' ({} chunks = {} MiB, cookie_gpa={:#x}, rip={:#x}) in {} us",
                snap.name,
                snap.chunk_frames.len(),
                snap.chunk_frames.len() * 2,
                cookie_gpa,
                next_pc,
                dt_us,
            );
            // No later start could prove that this copy fits the files.
            if home == Some(0) {
                return Ok(dt_us);
            }
            if let Some(client) = self.venus_grant
                && let Some(token) = snap.manifest.card(crate::svm_mmio::RENDER_BASE)
            {
                crate::gpu_bridge::parking::expect(client.grant, token);
            }
            if let Some(ref cfg) = self.snapshot_app_cfg {
                crate::vm_snapshot_host::keep(crate::vm_snapshot_store::save::Copy {
                    snap,
                    key: cfg.app_key.clone(),
                    image_size: cfg.image.size,
                    home_write_seq,
                    prepared: false,
                });
            } else {
                crate::vm_snapshot_host::insert_snapshot(snap);
            }
            Ok(dt_us)
        })();
        SINGLE_VCPU_SAVE_ORDER.clear();
        match capture_res {
            Ok(dt_us) => {
                self.captured_snapshot_us = dt_us;
                unsafe {
                    wr_u64(v, SAVE_RAX, 0);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                if (flags & cranos_runtime::vm_snapshot::SNAP_FLAG_EXIT_AFTER_CAPTURE) != 0 {
                    self.shutdown = Some(0);
                    return StepOutcome::Exit;
                }
            }
            Err(err) => {
                crate::kprintln!("[vm-snapshot] HC_SNAPSHOT_READY rejected: {err}");
                unsafe {
                    wr_u64(v, SAVE_RAX, u64::MAX);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
        }
        StepOutcome::Continue
    }
}
