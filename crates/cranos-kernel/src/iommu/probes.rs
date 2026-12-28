//! Hardware-verified IOMMU roundtrip probes: QEMU `edu` 4 KiB per-driver DMA/window probe and
//! exclusive NVIDIA GPU AMD-Vi FLR handoff roundtrip.

use alloc::string::String;
use alloc::sync::Arc;
use core::ptr::read_volatile;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    IommuDriverProbeView, IommuHandoffView, IommuWindowProbeView,
    write_iommu_driver_probe_json_into, write_iommu_handoff_json_into, write_iommu_map_err_into,
    write_pci_bdf_error_into, write_pci_edu_mismatch_into,
};
use cranos_x86::iommu::{
    DRIVER_DMA_IOVA_BASE, EDU_DMA_BUF_OFFSET, EDU_DMA_CMD_FROM_DEV, EDU_DMA_CMD_START,
    EDU_REG_DMA_CMD, EDU_REG_DMA_CNT, EDU_REG_DMA_DST, EDU_REG_DMA_SRC, EDU_REG_ID,
    EDU_REG_LIVENESS, MAX_IOPT_PD_PAGES, NV_PMC_BOOT_0, PAGE_SIZE_2M, PAGE_SIZE_4K,
    READ_WINDOW_GPA, RamDisposition, ReadWindow, TeardownReset,
};
use cranos_x86::pci::{QEMU_EDU_DEVICE, QEMU_EDU_VENDOR};

use crate::cpu;
use crate::mem;
use crate::pci;
use crate::ring0;
use crate::svm::DisposableGuestRam;

use super::amd_vi::probe_ivrs;
use super::domains::{DriverIsolationSession, DriverPciIsolationGuard, GpuIsolationGuard};
use super::pci_access::{
    PciFunctionLease, read_pci_bar0_mmio, read_pci_target, validate_host_driver_pci_target,
};
use super::state::{
    active_driver_domain_bdf, is_quarantined, mmio_rd32, mmio_rd64, mmio_wr32, mmio_wr64,
    pci_isolatable,
};

// What the test device could do with a `ReadWindow`.
struct WindowProbe {
    // No transfer hangs.
    idle: bool,
    read_ok: bool,
    write_refused: bool,
    closed: bool,
    read_after_close_refused: bool,
}

impl WindowProbe {
    fn ok(&self) -> bool {
        self.idle
            && self.read_ok
            && self.write_refused
            && self.closed
            && self.read_after_close_refused
    }

    // Shows a page of 2 MiB to the device. The device tries to write there. Then it copies 64 bytes from there to
    // `target_iova` through its own buffer. After the end of the window it tries to read again.
    fn run(
        guard: &mut DriverPciIsolationGuard,
        bar0: u64,
        target_iova: u64,
        target: u64,
    ) -> Result<Self, String> {
        const BYTES: usize = 64;
        const EDU_BUF: u64 = EDU_DMA_BUF_OFFSET + 1024;
        // QEMU before 11.1 finds only the first 4 KiB of a 2 MiB entry, so the bytes lie there.
        static PAGE: AtomicU64 = AtomicU64::new(0);
        if PAGE.load(Ordering::Acquire) == 0 {
            let page = mem::alloc_dma_zeroed(PAGE_SIZE_4K, PAGE_SIZE_2M)
                .ok_or_else(|| String::from("no memory"))?;
            PAGE.store(page, Ordering::Release);
        }
        let page = PAGE.load(Ordering::Acquire);
        unsafe { core::ptr::write_bytes(page as *mut u8, 0x5A, PAGE_SIZE_4K) };
        let window =
            ReadWindow::new(page, PAGE_SIZE_2M as u64).ok_or_else(|| String::from("no window"))?;
        let seen = READ_WINDOW_GPA;
        let copy = |from: u64, to: u64, direction: u64| {
            unsafe {
                mmio_wr64(bar0, EDU_REG_DMA_SRC, from);
                mmio_wr64(bar0, EDU_REG_DMA_DST, to);
                mmio_wr64(bar0, EDU_REG_DMA_CNT, BYTES as u64);
                fence(Ordering::SeqCst);
                mmio_wr64(bar0, EDU_REG_DMA_CMD, EDU_DMA_CMD_START | direction);
            }
            wait_edu_dma_idle(bar0, 500)
        };
        let bytes = |at: u64| unsafe { read_volatile(at as *const [u8; BYTES]) };
        let before = bytes(page);
        let mut result = Self {
            idle: false,
            read_ok: false,
            write_refused: false,
            closed: false,
            read_after_close_refused: false,
        };
        let events = guard.read_event_log().count;
        guard.open_read_window(window)?;
        // The buffer at the start of the device holds other bytes, so a write would show. The write comes before the
        // read: QEMU keeps the entry of a read and then refuses the write without an event.
        if !copy(EDU_DMA_BUF_OFFSET, seen, EDU_DMA_CMD_FROM_DEV) {
            return Ok(result);
        }
        let after_write = guard.read_event_log().count;
        if !copy(seen, EDU_BUF, 0) || !copy(EDU_BUF, target_iova, EDU_DMA_CMD_FROM_DEV) {
            return Ok(result);
        }
        result.read_ok = bytes(target) == before && guard.read_event_log().count == after_write;
        if !copy(EDU_DMA_BUF_OFFSET, seen, EDU_DMA_CMD_FROM_DEV) {
            return Ok(result);
        }
        result.write_refused = bytes(page) == before && after_write > events;
        let after_write = guard.read_event_log().count;
        result.closed = guard.close_read_window();
        if !copy(seen, EDU_BUF, 0) {
            return Ok(result);
        }
        result.read_after_close_refused = guard.read_event_log().count > after_write;
        result.idle = true;
        Ok(result)
    }
}

pub(super) fn wait_edu_dma_idle(bar0: u64, timeout_ms: u64) -> bool {
    let start = cpu::now_nanos();
    let limit = timeout_ms.saturating_mul(1_000_000);
    while cpu::now_nanos().saturating_sub(start) < limit {
        let cmd = unsafe { mmio_rd64(bar0, EDU_REG_DMA_CMD) };
        if (cmd & EDU_DMA_CMD_START) == 0 {
            return true;
        }
        cpu::busy_wait_us(200);
    }
    false
}

/// Exercises live hardware 4 KiB-granular AMD-Vi/Intel VT-d per-driver isolation on an unclaimed
/// PCI DMA device (QEMU `edu` `1234:11e8`).
pub fn driver_domain_roundtrip_probe(target_bdf: Option<(u8, u8, u8)>) -> Result<String, String> {
    if is_quarantined() {
        return Err(String::from(
            "IOMMU domain quarantined after previous DMA drain/detach failure; reboot required",
        ));
    }
    if !pci_isolatable() {
        return Err(String::from(
            "IOMMU unavailable (neither AMD-Vi IVRS nor isolatable Intel VT-d DMAR detected)",
        ));
    }
    let target = match target_bdf {
        Some((bus, dev, func)) => read_pci_target(bus, dev, func).ok_or_else(|| {
            let mut msg = String::new();
            write_pci_bdf_error_into("no PCI device present at ", (bus, dev, func), "", &mut msg);
            msg
        })?,
        None => pci::devices()
            .iter()
            .find(|d| d.vendor == QEMU_EDU_VENDOR && d.device == QEMU_EDU_DEVICE)
            .and_then(|d| read_pci_target(d.bus, d.dev, d.func))
            .ok_or_else(|| {
                String::from("no QEMU edu (1234:11e8) PCI DMA probe device discovered")
            })?,
    };
    validate_host_driver_pci_target(target)?;
    if target.vendor != QEMU_EDU_VENDOR || target.device != QEMU_EDU_DEVICE {
        let mut msg = String::new();
        write_pci_edu_mismatch_into(
            (target.bus, target.dev, target.func),
            target.vendor,
            target.device,
            &mut msg,
        );
        return Err(msg);
    }

    let mut lease = PciFunctionLease::acquire(target)?;
    let bar0 = read_pci_bar0_mmio(target.bus, target.dev, target.func)?;
    ring0::map_mmio_uc(bar0, 0x10_0000).map_err(|e| {
        let mut msg = String::new();
        write_iommu_map_err_into("map edu BAR0 ", bar0, e, &mut msg);
        msg
    })?;

    // Acquire IOMMU_BUSY and attach domain BEFORE touching either global scratch page.
    let (mut guard, mapped_pa, canary_pa) =
        match DriverPciIsolationGuard::attach_probe_scratch(&lease) {
            Ok(v) => v,
            Err(e) => {
                if is_quarantined() {
                    lease.quarantine_forever();
                }
                return Err(e);
            }
        };
    let backend = guard.backend();

    let mut expected = [0u8; 256];
    for (i, b) in expected.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(0x11);
    }
    // Bus Master is still disabled here while IOMMU_BUSY protects scratch initialization.
    unsafe {
        core::ptr::write_bytes(mapped_pa as *mut u8, 0, PAGE_SIZE_4K);
        core::ptr::copy_nonoverlapping(expected.as_ptr(), mapped_pa as *mut u8, expected.len());
        core::ptr::write_bytes(canary_pa as *mut u8, 0xA5, PAGE_SIZE_4K);
    }
    fence(Ordering::SeqCst);
    guard.enable_bus_master();

    let edu_id = unsafe { mmio_rd32(bar0, EDU_REG_ID) };
    unsafe { mmio_wr32(bar0, EDU_REG_LIVENESS, 0x1234_5678) };
    let liveness_ok = unsafe { mmio_rd32(bar0, EDU_REG_LIVENESS) } == !0x1234_5678u32;

    let iova = guard.iova_base();
    let expected_devid = target.to_func_info().devid();
    let mut dma_from_dev_ok = false;
    let mut mapped_dma_ok = false;
    let mut evts_after_mapped = 0u32;
    let mut oob_dma_idle = false;
    let mut canary_intact = false;
    let mut oob_fault_for_target = false;
    let mut evts_after_oob = 0u32;

    // 1. Positive DMA through 4 KiB IOVA translation: mapped IOVA -> edu -> mapped IOVA+256.
    unsafe {
        mmio_wr64(bar0, EDU_REG_DMA_SRC, iova);
        mmio_wr64(bar0, EDU_REG_DMA_DST, EDU_DMA_BUF_OFFSET);
        mmio_wr64(bar0, EDU_REG_DMA_CNT, expected.len() as u64);
        fence(Ordering::SeqCst);
        mmio_wr64(bar0, EDU_REG_DMA_CMD, EDU_DMA_CMD_START);
    }
    let dma_to_dev_ok = wait_edu_dma_idle(bar0, 500);
    if dma_to_dev_ok {
        unsafe {
            mmio_wr64(bar0, EDU_REG_DMA_SRC, EDU_DMA_BUF_OFFSET);
            mmio_wr64(bar0, EDU_REG_DMA_DST, iova + 256);
            mmio_wr64(bar0, EDU_REG_DMA_CNT, expected.len() as u64);
            fence(Ordering::SeqCst);
            mmio_wr64(
                bar0,
                EDU_REG_DMA_CMD,
                EDU_DMA_CMD_START | EDU_DMA_CMD_FROM_DEV,
            );
        }
        dma_from_dev_ok = wait_edu_dma_idle(bar0, 500);
    }
    if dma_to_dev_ok && dma_from_dev_ok {
        fence(Ordering::SeqCst);
        let rx_slice =
            unsafe { core::slice::from_raw_parts((mapped_pa + 256) as *const u8, expected.len()) };
        mapped_dma_ok = rx_slice == expected;
        evts_after_mapped = guard.read_event_log().count;

        // 2. Negative DMA isolation test: attempt Bus-Master write to UNMAPPED host canary page.
        unsafe {
            mmio_wr64(bar0, EDU_REG_DMA_SRC, EDU_DMA_BUF_OFFSET);
            mmio_wr64(bar0, EDU_REG_DMA_DST, canary_pa);
            mmio_wr64(bar0, EDU_REG_DMA_CNT, 64);
            fence(Ordering::SeqCst);
            mmio_wr64(
                bar0,
                EDU_REG_DMA_CMD,
                EDU_DMA_CMD_START | EDU_DMA_CMD_FROM_DEV,
            );
        }
        oob_dma_idle = wait_edu_dma_idle(bar0, 500);
        if oob_dma_idle {
            fence(Ordering::SeqCst);
            let canary_slice = unsafe { core::slice::from_raw_parts(canary_pa as *const u8, 64) };
            canary_intact = canary_slice.iter().all(|&b| b == 0xA5);
            evts_after_oob = guard.read_event_log().count;
            oob_fault_for_target = guard.has_io_page_fault_for(expected_devid);
        }
    }

    let window = if oob_dma_idle && matches!(guard.session, DriverIsolationSession::AmdVi(_)) {
        Some(WindowProbe::run(
            &mut guard,
            bar0,
            iova + 1024,
            mapped_pa + 1024,
        ))
    } else {
        None
    };
    let window_idle = !matches!(&window, Some(Ok(probe)) if !probe.idle);
    let window_ok = window
        .as_ref()
        .is_none_or(|w| w.as_ref().is_ok_and(WindowProbe::ok));
    let window_view = match &window {
        Some(Ok(w)) => IommuWindowProbeView::Outcome {
            read_ok: w.read_ok,
            write_refused: w.write_refused,
            closed: w.closed,
            read_after_close_refused: w.read_after_close_refused,
        },
        Some(Err(why)) => IommuWindowProbeView::Error(why.as_str()),
        None => IommuWindowProbeView::NotRun,
    };

    let dma_timed_out = !dma_to_dev_ok || !dma_from_dev_ok || !oob_dma_idle || !window_idle;
    let outcome = if dma_timed_out {
        guard.quarantine_unverified_drain()
    } else {
        guard.release_with_reset(TeardownReset::QuiesceOnly)
    };
    let summary = outcome.summary;
    if summary.ram_disposition != RamDisposition::Reusable || is_quarantined() {
        lease.quarantine_forever();
    }
    let oob_fault_logged = oob_fault_for_target && evts_after_oob >= 1 && summary.evt_count >= 1;
    let ok = !dma_timed_out
        && liveness_ok
        && mapped_dma_ok
        && evts_after_mapped == 0
        && oob_dma_idle
        && canary_intact
        && oob_fault_logged
        && window_ok
        && summary.attach_wait_ok
        && summary.detach_wait_ok
        && summary.quiesce_ok
        && !summary.cmd_restored
        && summary.ram_disposition == RamDisposition::Reusable
        && !is_quarantined()
        && active_driver_domain_bdf().is_none();
    let mut out = String::with_capacity(768);
    write_iommu_driver_probe_json_into(
        &IommuDriverProbeView {
            ok,
            backend,
            bdf: (target.bus, target.dev, target.func),
            pci_id: (target.vendor, target.device),
            bar0,
            edu_id,
            liveness_ok,
            domid: summary.domid,
            iova_base: DRIVER_DMA_IOVA_BASE,
            mapped_pa,
            canary_pa,
            dma_to_dev_ok,
            dma_from_dev_ok,
            mapped_dma_ok,
            evts_after_mapped,
            oob_dma_idle,
            canary_intact,
            oob_fault_logged,
            window: window_view,
            evt_count: summary.evt_count,
            first_evt: summary.first_evt,
            attach_wait_ok: summary.attach_wait_ok,
            detach_wait_ok: summary.detach_wait_ok,
            quiesce_ok: summary.quiesce_ok,
            cmd_restored: summary.cmd_restored,
            ram_reusable: summary.ram_disposition == RamDisposition::Reusable,
            quarantined: is_quarantined(),
        },
        &mut out,
    );
    Ok(out)
}

/// Exercises exclusive RTX GPU handoff end-to-end with AMD-Vi isolation and optional PCIe FLR.
pub fn handoff_gpu_roundtrip(
    mem_mib: usize,
    do_flr: bool,
    reinit_gsp: bool,
) -> Result<String, String> {
    if is_quarantined() {
        return Err(String::from(
            "AMD-Vi domain quarantined after previous DMA drain/detach failure; reboot required",
        ));
    }
    if mem::vm_arena_used_bytes() != 0 {
        return Err(String::from(
            "cannot run GPU handoff roundtrip while VM arena memory is in use",
        ));
    }
    let info = probe_ivrs()?;
    let primary = info
        .gpu_funcs
        .first()
        .copied()
        .ok_or_else(|| String::from("no NVIDIA GPU function discovered"))?;
    let bar0 = ring0::gpu_devices()
        .into_iter()
        .find(|d| {
            d.bus == primary.bus
                && d.dev == primary.dev
                && d.func == primary.func
                && d.bar0_mapped_uc
        })
        .map_or(0u64, |d| d.bar0);
    let was_ready = crate::nvgpu::is_ready();

    let t_unload = cpu::now_nanos();
    crate::nvgpu_qwen4::unload_active();
    let unload_note = crate::nvgpu::unload_gsp()?;
    crate::vram_arbiter::reset_gop_scratch();
    #[cfg(feature = "wgpu-custom")]
    crate::wgpu_custom::reset_gr_fault();
    let unload_ms = cpu::now_nanos().saturating_sub(t_unload) / 1_000_000;

    let bytes = mem_mib.clamp(4, (MAX_IOPT_PD_PAGES - 1) * 1024) << 20;
    let reset = if do_flr {
        TeardownReset::FlrSupportedFuncs
    } else {
        TeardownReset::QuiesceOnly
    };
    let outcome = {
        let ram = DisposableGuestRam::allocate(bytes)?;
        let quarantined_this_call = Arc::new(AtomicBool::new(false));
        let quarantined_flag = Arc::clone(&quarantined_this_call);
        let guard = match GpuIsolationGuard::attach_with_quarantine(
            &info,
            ram.phys_base,
            ram.size_bytes,
            move |_, _, _| {
                quarantined_flag.store(true, Ordering::Release);
            },
        ) {
            Ok(g) => g,
            Err(err) => {
                if quarantined_this_call.load(Ordering::Acquire) {
                    core::mem::forget(ram);
                }
                return Err(err);
            }
        };
        let outcome = guard.release_with_reset(reset);
        if quarantined_this_call.load(Ordering::Acquire)
            || outcome.summary.ram_disposition == RamDisposition::Quarantine
        {
            core::mem::forget(ram);
        }
        outcome
    };
    let summary = outcome.summary;
    let ram_reusable = summary.ram_disposition == RamDisposition::Reusable;
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let flr = outcome
        .flr_outcomes
        .iter()
        .find(|o| o.func.devid() == primary.devid())
        .and_then(|o| o.result.as_ref().ok())
        .copied();
    let (boot0_after_flr, gfw_ok, gfw_ms) = if bar0 != 0 && summary.cmd_restored {
        let b0 = unsafe { read_volatile((bar0 + NV_PMC_BOOT_0) as *const u32) };
        let (ok_g, ms_g, _, _) = crate::nvgpu::wait_gfw_boot_ok(bar0);
        (b0, ok_g, ms_g)
    } else {
        (0, false, 0)
    };

    let (reinit_ok, reinit_ms, reinit_note) = if reinit_gsp && summary.cmd_restored {
        let t_re = cpu::now_nanos();
        match crate::nvgpu::init_gsp() {
            Ok(msg) => (true, cpu::now_nanos().saturating_sub(t_re) / 1_000_000, msg),
            Err(err) => (
                false,
                cpu::now_nanos().saturating_sub(t_re) / 1_000_000,
                err,
            ),
        }
    } else if reinit_gsp {
        (
            false,
            0,
            String::from("skipped: teardown left PCI DMA silenced"),
        )
    } else {
        (true, 0, String::from("skipped"))
    };

    let ok = summary.attach_wait_ok
        && summary.detach_wait_ok
        && summary.quiesce_ok
        && summary.flr_ok
        && summary.cmd_restored
        && ram_reusable
        && summary.evt_count == 0
        && arena_bytes_after == 0
        && (!reinit_gsp || reinit_ok);
    let flr_ms = flr.map_or(0, |f| f.elapsed_ms);
    let flr_tp = flr.is_some_and(|f| f.trans_pending_cleared);
    let mut out = String::with_capacity(512);
    write_iommu_handoff_json_into(
        &IommuHandoffView {
            ok,
            was_ready,
            mmio_base: info.mmio_base,
            domid: summary.domid,
            mapped_mib: summary.mapped_mib,
            devids: &summary.devids,
            attach_wait_ok: summary.attach_wait_ok,
            detach_wait_ok: summary.detach_wait_ok,
            quiesce_ok: summary.quiesce_ok,
            flr_attempted: summary.flr_attempted,
            flr_ok: summary.flr_ok,
            cmd_restored: summary.cmd_restored,
            ram_reusable,
            quarantined: is_quarantined(),
            evt_count: summary.evt_count,
            first_evt: summary.first_evt,
            unload_ms,
            unload_note: &unload_note,
            flr_id: flr.map(|f| (f.vendor, f.device)),
            flr_ms,
            flr_tp_cleared: flr_tp,
            boot0_after_flr,
            gfw_ok,
            gfw_ms,
            reinit_ok,
            reinit_ms,
            reinit_note: &reinit_note,
            arena_bytes_after,
        },
        &mut out,
    );
    Ok(out)
}
