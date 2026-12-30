use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::global_timer_owner::GlobalTimerOwner;
use cranos_runtime::win_platform::BochsFbBuffer;

use crate::cpu;

use super::super::super::api::*;
use super::super::super::processors::*;
use super::super::super::stored;

impl Guest<'_> {
    pub(in crate::svm_uefi) fn start(
        &mut self,
        copy: Option<Arc<stored::StoredGuest>>,
        prebuilt: Option<PrebuiltMemory>,
        all: &Processors,
    ) -> Result<Boot, String> {
        let boot_mem = self.prepare_boot_memory(copy.as_ref(), prebuilt)?;

        // 4. Construct fresh virtual UEFI/Windows 11 platform devices & 64-byte-aligned XSAVE
        //    buffers on the heap (never on the kernel stack inside an `async fn` polled via `pin!`).
        // The building of the devices takes a while, so it does not lie between two readings.
        let start = cpu::moment();
        let boot_start_ns = start.ns;
        let start_flash_us = boot_start_ns.saturating_sub(boot_mem.t_flash0) / 1000;
        let (mut apics, exec) = self.build_boot_devices(copy.as_ref(), all, start)?;
        let start_devices_us = cpu::now_nanos().saturating_sub(boot_start_ns) / 1000;
        self.publish_boot_status(&exec, boot_mem.bochs_fb_gpa, all);

        self.init_vmcbs(all, &boot_mem.npt, copy.as_ref(), &mut apics, start)?;

        Ok(Boot {
            exec,
            npt: all.guard(boot_mem.npt),
            apics,
            wants_still: false,
            still: (1 << all.count()) - 2,
            halted: (1 << all.count()) - 2,
            global_timer: GlobalTimerOwner::new(),
            halts: 0,
            all_rest: 0,
            guest_mem: boot_mem.guest_mem,
            flash_frames: boot_mem.flash_frames,
            fb_frames: boot_mem.fb_frames,
            bochs_fb_gpa: boot_mem.bochs_fb_gpa,
            vm_id: boot_mem.vm_id,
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
            start_prebuilt: boot_mem.start_prebuilt,
            start_flash_us,
            start_devices_us,
            shutdown_reason: String::new(),
            reset_req: None,
            _frames: boot_mem.frames_guard,
            copy,
            pending_learn: None,
        })
    }
}
