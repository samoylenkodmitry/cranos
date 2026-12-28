use alloc::string::String;
use cranos_runtime::guest_mem::GuestMemTable;

pub(in crate::svm) struct DisplayBar1OuterGuard {
    pub(in crate::svm) generation: Option<u64>,
    pub(in crate::svm) func0: cranos_runtime::iommu_domain::PciFuncInfo,
    pub(in crate::svm) expected_bar1_base: u64,
    pub(in crate::svm) saved_bar1_block: Option<u32>,
    pub(in crate::svm) finished: bool,
}

impl DisplayBar1OuterGuard {
    pub(in crate::svm) fn acquire_if_overlapping(
        func0: cranos_runtime::iommu_domain::PciFuncInfo,
        gpu_service_ctrl: bool,
    ) -> Result<Option<Self>, String> {
        let Some(console) = crate::fb::console_geometry() else {
            return Ok(None);
        };
        let Some((bar1_base, max_bar1_size)) =
            crate::pci_passthrough::read_func0_bar1_base_and_max_size(func0)
        else {
            return Ok(None);
        };
        if cranos_runtime::bar1_console::classify_bar1_console_overlap(
            console,
            bar1_base,
            max_bar1_size,
        ) == cranos_runtime::bar1_console::Bar1ConsoleOverlap::Disjoint
        {
            return Ok(None);
        }
        let Some(generation) = crate::fb::begin_service_bar1_probe() else {
            return Err(String::from(
                "display BAR1 unavailable (previous teardown still suspended)",
            ));
        };
        if gpu_service_ctrl && !crate::gpu_bridge::record_active_service_bar1_generation(generation)
        {
            crate::fb::cancel_disjoint_bar1_probe(generation);
            return Err(String::from("GPU-service cancelled before BAR1 attach"));
        }
        let saved_bar1_block = crate::pci_passthrough::snapshot_host_bar1_block(func0);
        Ok(Some(Self {
            generation: Some(generation),
            func0,
            expected_bar1_base: bar1_base,
            saved_bar1_block,
            finished: false,
        }))
    }

    pub(in crate::svm) fn release_disjoint(mut self) {
        if let Some(generation) = self.generation {
            crate::fb::cancel_disjoint_bar1_probe(generation);
        }
        self.finished = true;
    }

    pub(in crate::svm) fn finish(mut self, flr_ok: bool) {
        self.restore(flr_ok);
        self.finished = true;
    }

    pub(in crate::svm) fn restore(&self, flr_ok: bool) {
        let quarantined = crate::iommu::is_quarantined();
        let (aperture_ok, bar1_blk, restored_from) = if !flr_ok || quarantined {
            (false, None, None)
        } else {
            crate::pci_passthrough::verify_and_restore_host_bar1_aperture(
                self.func0,
                self.expected_bar1_base,
                self.saved_bar1_block,
            )
        };
        crate::fb::restore_host_bar1_and_redraw(
            flr_ok,
            quarantined,
            aperture_ok,
            bar1_blk,
            restored_from,
        );
    }
}

impl Drop for DisplayBar1OuterGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.restore(true);
        }
    }
}

pub(in crate::svm) struct DisplayBar1InnerGuard {
    pub(in crate::svm) generation: Option<u64>,
}

impl Drop for DisplayBar1InnerGuard {
    fn drop(&mut self) {
        if let Some(generation) = self.generation {
            crate::fb::suspend_bar1_for_teardown_generation(generation);
        } else {
            crate::fb::suspend_bar1_for_teardown();
        }
    }
}

pub(in crate::svm) unsafe fn configure_gpu_service_screen_info(
    mem: &GuestMemTable,
    boot_params_gpa: u64,
    generation: u64,
    bar1_spec: (u64, u64, u64),
) {
    let Some(console) = crate::fb::console_geometry() else {
        return;
    };
    let (guest_bar1_base, host_bar1_base, bar1_size) = bar1_spec;
    let Some(plan) = cranos_runtime::bar1_console::ScreenInfoPlan::from_console_and_bar1(
        console,
        guest_bar1_base,
        host_bar1_base,
        bar1_size,
    ) else {
        crate::kprintln!(
            "[gpu-service] EFI screen_info skipped (gop={:#x} bar1={:#x} size={:#x})",
            console.phys_base,
            host_bar1_base,
            bar1_size,
        );
        return;
    };
    let Some(gbase) = mem.linear_base() else {
        return;
    };
    let ram_bytes = mem.ram_bytes();
    if boot_params_gpa == 0 || (boot_params_gpa as usize).saturating_add(4096) > ram_bytes {
        return;
    }
    let bp = unsafe { core::slice::from_raw_parts_mut((gbase + boot_params_gpa) as *mut u8, 4096) };
    if let Err(err) = plan.write_into_boot_params(bp) {
        crate::kprintln!("[gpu-service] EFI screen_info write skipped: {}", err);
        return;
    }
    let cmdline_gpa = u64::from(u32::from_le_bytes([
        bp[0x228], bp[0x229], bp[0x22A], bp[0x22B],
    ]));
    if cmdline_gpa != 0 && (cmdline_gpa as usize).saturating_add(1024) <= ram_bytes {
        let cmd_buf =
            unsafe { core::slice::from_raw_parts_mut((gbase + cmdline_gpa) as *mut u8, 1024) };
        let len = cmd_buf
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(cmd_buf.len());
        let arg = cranos_runtime::bar1_console::SYSFB_BLACKLIST_ARG.as_bytes();
        let existing = core::str::from_utf8(&cmd_buf[..len]).unwrap_or("");
        if !existing.contains(cranos_runtime::bar1_console::SYSFB_BLACKLIST_ARG)
            && len.saturating_add(1 + arg.len()) < cmd_buf.len()
        {
            cmd_buf[len] = b' ';
            cmd_buf[len + 1..len + 1 + arg.len()].copy_from_slice(arg);
            cmd_buf[len + 1 + arg.len()] = 0;
        }
    }
    crate::fb::record_advertised_screen_info(generation, plan.guest_bar1_base, plan.reserved_bytes);
    crate::kprintln!(
        "[gpu-service] advertised EFI screen_info ({}x{} stride={} lfb={:#x} size={}B reserved={}B, sysfb_init blacklisted)",
        console.width,
        console.height,
        console.stride_pixels,
        plan.guest_bar1_base,
        plan.framebuffer_bytes,
        plan.reserved_bytes,
    );
}
