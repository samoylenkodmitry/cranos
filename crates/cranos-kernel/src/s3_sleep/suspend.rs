use alloc::string::String;
use core::arch::asm;
use core::sync::atomic::Ordering;

use cranos_runtime::acpi_sleep::{
    PowerPorts, S3_WAKE_MAGIC, S3_WAKE_STATE_OFFSET, build_s3_trampoline, build_s3_writes,
};
use cranos_runtime::kernel_boot_s3_search_hotpath::{format_prefixed_str, write_prefixed_str_into};

use super::probe::{S3Preflight, preflight_check};
use super::state::{METRICS, NEEDS_RESUME_REPAINT, S3SleepIo, S3WakeState, SLEEP_IN_PROGRESS};
use super::wake_asm::enter_s3_and_wait_resume;
use crate::acpi;
use crate::pci::inw;
use crate::{
    ahci, buttons, core_tls, cpu, fat32, fb, gdt, hda, hw_watchdog, i2c_hid, idt, kprintln,
    local_time, net, nvgpu, nvme, pci, power, ps2, serial, smp, wifi, xhci,
};

/// Validates and runs a full fail-closed ACPI S3 suspend and hardware resume cycle on BSP.
pub fn enter_s3() -> Result<(), String> {
    assert!(core_tls::is_bsp(), "ACPI S3 sleep must execute on BSP");
    let preflight = match preflight_check() {
        Ok(pf) => pf,
        Err(rej) => {
            let mut m = METRICS.lock();
            write_prefixed_str_into(&mut m.last_result, "refused: ", &rej.reason);
            return Err(rej.reason);
        }
    };
    if SLEEP_IN_PROGRESS.swap(true, Ordering::AcqRel) {
        return Err(String::from("S3 sleep already in progress"));
    }

    let result = enter_s3_inner(preflight);
    SLEEP_IN_PROGRESS.store(false, Ordering::Release);
    result
}

fn enter_s3_inner(pf: S3Preflight) -> Result<(), String> {
    let t_quiesce_start = cpu::now_nanos();
    let S3Preflight {
        plan,
        trampoline_phys,
        pml4_phys,
    } = pf;

    // 1. Validate waking trampoline bytes BEFORE touching any hardware.
    let trampoline_bytes = build_s3_trampoline(trampoline_phys)
        .ok_or_else(|| String::from("invalid S3 waking trampoline physical address"))?;

    // Lock the desktop once pre-flight accepts sleep (no-op when no password is set).
    // Clear an uncovered desktop shadow buffer before quiescing devices so neither sleep VRAM
    // nor the initial resume flush can flash unlocked pixels; staying locked on a later abort
    // is safe.
    if crate::lock_screen::lock() && !crate::lock_screen::covers_desktop() {
        fb::clear_shadow_for_lock();
    }

    // 2. Flush pending FAT32 boot-disk writes while NVMe is still fully operational.
    if !fat32::finish(10_000_000_000) {
        let mut m = METRICS.lock();
        m.last_result = String::from("refused: boot disk flush timed out");
        return Err(String::from("boot disk still has unflushed writes"));
    }

    // 3. Unload native NVIDIA GSP cleanly so WPR2 unlocks before GPU power loss.
    let had_nvgpu = nvgpu::is_ready();
    if had_nvgpu && let Err(err) = nvgpu::unload_gsp() {
        let mut m = METRICS.lock();
        write_prefixed_str_into(&mut m.last_result, "refused: nvgpu unload failed: ", &err);
        return Err(format_prefixed_str(
            "refused S3: NVIDIA GSP unload failed: ",
            &err,
        ));
    }

    // 4. Verify ACPI mode is enabled BEFORE shutting down devices (fail-closed if firmware refuses).
    if !acpi::enter_acpi_mode(plan.ports) {
        let mut m = METRICS.lock();
        m.last_result = String::from("refused: firmware refused ACPI mode");
        return Err(String::from("firmware refused to enter ACPI mode"));
    }

    // 5. Park AP cores first while interrupts/LAPIC/timers are still active; if parking fails,
    //    no I/O devices have been shut down yet.
    let parked_aps = match smp::suspend_aps() {
        Ok(n) => n,
        Err(why) => {
            // Re-bring up any AP that already entered park_for_s3 before timeout.
            let _ = smp::resume_after_s3(pml4_phys);
            let mut m = METRICS.lock();
            write_prefixed_str_into(&mut m.last_result, "refused: ", why);
            return Err(String::from(why));
        }
    };

    // 6. Save active PCI/PCIe bridge windows & device BARs before shutting down DMA controllers.
    let pci_saved = pci::save_state_for_s3();
    kprintln!(
        "[s3] Entering ACPI S3 (PM1a={:#x} slp_typ=({},{}) FACS={:#x} v{} hwsig={:#x} tramp={:#x} parked_aps={} pci_saved={} had_nvgpu={})",
        plan.ports.control_a,
        plan.sleep.a,
        plan.sleep.b,
        plan.facs_phys,
        plan.facs.version,
        plan.facs.hardware_signature,
        trampoline_phys,
        parked_aps,
        pci_saved,
        had_nvgpu
    );

    // 7. Quiesce I/O DMA controllers in reverse dependency order.
    crate::input::keys_lost();
    wifi::suspend_for_s3();
    net::suspend_for_s3();
    hda::suspend_for_s3();
    xhci::shutdown();
    ahci::shutdown();
    nvme::shutdown();
    hw_watchdog::suspend_for_s3();
    power::restore_auto_fans();

    // 7. Install 16->32->64-bit waking trampoline and initialize S3WakeState in the low page.
    let state_phys = (trampoline_phys + S3_WAKE_STATE_OFFSET) as u64;
    let state_ptr = state_phys as *mut S3WakeState;
    unsafe {
        core::ptr::write_bytes(trampoline_phys as *mut u8, 0, 4096);
        core::ptr::copy_nonoverlapping(
            trampoline_bytes.as_ptr(),
            trampoline_phys as *mut u8,
            trampoline_bytes.len(),
        );
        core::ptr::write_volatile(&mut (*state_ptr).magic, S3_WAKE_MAGIC);
        core::ptr::write_volatile(&mut (*state_ptr).woke_flag, 0);
    }

    if let Err(err) = acpi::write_facs_waking_vector(plan.facs_phys, trampoline_phys) {
        // Restore devices cleanly if FACS write somehow rejected the vector.
        let _ = resume_hardware(pml4_phys, plan.ports, cpu::now_nanos(), false, false);
        let err_name = match err {
            cranos_runtime::acpi_sleep::FacsError::TooShort => "TooShort",
            cranos_runtime::acpi_sleep::FacsError::BadSignature => "BadSignature",
            cranos_runtime::acpi_sleep::FacsError::InvalidLength => "InvalidLength",
            cranos_runtime::acpi_sleep::FacsError::InvalidWakingVector => "InvalidWakingVector",
        };
        let mut msg = String::with_capacity(34 + err_name.len());
        msg.push_str("failed to write FACS waking vector: ");
        msg.push_str(err_name);
        write_prefixed_str_into(&mut METRICS.lock().last_result, "refused: ", &msg);
        return Err(msg);
    }

    // 8. Build PM1a / PM1b register writes preserving SCI_EN and other control bits.
    let cur_pm1a = unsafe { inw(plan.ports.control_a) };
    let cur_pm1b = plan.ports.control_b.map_or(0, |p| unsafe { inw(p) });
    let writes = build_s3_writes(plan.ports, plan.sleep, cur_pm1a, cur_pm1b);
    let sleep_io = S3SleepIo {
        status_a: writes.clear_status_a.unwrap_or(0),
        status_b: writes.clear_status_b.unwrap_or(0),
        pm1a_port: writes.pm1a.port,
        pm1a_prep: writes.pm1a.prepare,
        pm1a_trig: writes.pm1a.trigger,
        pm1b_port: writes.pm1b.map_or(0, |w| w.port),
        pm1b_prep: writes.pm1b.map_or(0, |w| w.prepare),
        pm1b_trig: writes.pm1b.map_or(0, |w| w.trigger),
    };

    let saved_fs_base = core_tls::current_fs_base();
    let pre_sleep_ns = cpu::now_nanos();
    let quiesce_ms = pre_sleep_ns.saturating_sub(t_quiesce_start) / 1_000_000;

    // 9. Save BSP CPU state, flush caches (wbinvd), and write SLP_TYP | SLP_EN.
    let resumed_flag =
        unsafe { enter_s3_and_wait_resume(state_ptr, &sleep_io as *const S3SleepIo) };
    let saved_rflags = unsafe { core::ptr::read_volatile(&(*state_ptr).rflags) };
    let woke_via_trampoline =
        resumed_flag != 0 && unsafe { core::ptr::read_volatile(&(*state_ptr).woke_flag) } == 1;

    // 10. Clear FACS waking vector and reload BSP TSS/GDT/TLS/IDT/SIMD/PAT immediately.
    let _ = acpi::write_facs_waking_vector(plan.facs_phys, 0);
    gdt::init();
    unsafe { core_tls::load_fs_base(saved_fs_base) };
    idt::load();
    cpu::enable_simd_on_current_core();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();

    // 11. Re-anchor monotonic TSC clock before any timer or busy_wait_us call runs.
    cpu::reanchor_clock_after_resume(pre_sleep_ns);
    let t_resume_start = cpu::now_nanos();

    let resumed = resume_hardware(
        pml4_phys,
        plan.ports,
        t_resume_start,
        woke_via_trampoline,
        had_nvgpu,
    );

    // Restore pre-sleep IF state if interrupts were enabled by caller.
    if (saved_rflags & 0x200) != 0 {
        unsafe { asm!("sti", options(nomem, nostack)) };
    }

    let resume_ms = cpu::now_nanos().saturating_sub(t_resume_start) / 1_000_000;
    NEEDS_RESUME_REPAINT.store(true, Ordering::Release);

    let sleep_count = {
        let mut m = METRICS.lock();
        if woke_via_trampoline {
            m.sleep_count = m.sleep_count.saturating_add(1);
            m.last_result = String::from("resumed");
        } else {
            m.last_result = String::from("no_sleep");
        }
        m.last_woke_via_trampoline = woke_via_trampoline;
        m.last_quiesce_ms = Some(quiesce_ms);
        m.last_resume_ms = Some(resume_ms);
        m.sleep_count
    };

    kprintln!(
        "[s3] Resume complete: woke_trampoline={} quiesce={}ms resume={}ms cores={} pci={} nvme={} nics={} wifi_resuming={} stages_us[smp={} pci={} nvme={} ahci={} net={} fb={}] cycles={}",
        woke_via_trampoline,
        quiesce_ms,
        resume_ms,
        resumed.cores_online,
        resumed.pci_restored,
        resumed.nvme_resumed,
        resumed.nics_resumed,
        resumed.wifi_resuming,
        resumed.smp_us,
        resumed.pci_us,
        resumed.nvme_us,
        resumed.ahci_us,
        resumed.net_us,
        resumed.fb_us,
        sleep_count
    );

    Ok(())
}

struct ResumeStats {
    cores_online: usize,
    pci_restored: usize,
    nvme_resumed: usize,
    nics_resumed: usize,
    wifi_resuming: bool,
    smp_us: u64,
    pci_us: u64,
    nvme_us: u64,
    ahci_us: u64,
    net_us: u64,
    fb_us: u64,
}

fn resume_hardware(
    pml4_phys: u64,
    ports: PowerPorts,
    _t_resume_start: u64,
    woke_via_trampoline: bool,
    had_nvgpu: bool,
) -> ResumeStats {
    serial::init();
    kprintln!(
        "[s3] Hardware resume starting (woke_trampoline={} had_nvgpu={})",
        woke_via_trampoline,
        had_nvgpu
    );

    let _ = acpi::enter_acpi_mode(ports);
    buttons::resume_after_s3();
    crate::battery_power_policy::reset_lid_after_wake();
    let t_smp = cpu::now_nanos();
    let cores_online = smp::resume_after_s3(pml4_phys);
    let smp_us = cpu::now_nanos().saturating_sub(t_smp) / 1_000;

    local_time::resume_after_s3();
    hw_watchdog::resume_after_s3();

    let t_pci = cpu::now_nanos();
    let pci_restored = pci::restore_state_after_s3();
    let pci_us = cpu::now_nanos().saturating_sub(t_pci) / 1_000;

    let t_nvme = cpu::now_nanos();
    let nvme_resumed = nvme::resume_after_s3();
    let nvme_us = cpu::now_nanos().saturating_sub(t_nvme) / 1_000;

    let t_ahci = cpu::now_nanos();
    let _ = ahci::resume_after_s3(pml4_phys);
    let ahci_us = cpu::now_nanos().saturating_sub(t_ahci) / 1_000;

    ps2::resume_after_s3();
    i2c_hid::resume_after_s3(pml4_phys);
    xhci::resume_after_s3(pml4_phys);
    let _ = hda::resume_after_s3();

    let t_net = cpu::now_nanos();
    let nics_resumed = net::resume_after_s3(pml4_phys);
    let wifi_resuming = wifi::resume_after_s3(pml4_phys);
    let net_us = cpu::now_nanos().saturating_sub(t_net) / 1_000;

    let t_fb = cpu::now_nanos();
    fb::flush_full_shadow_after_resume(pml4_phys);
    let fb_us = cpu::now_nanos().saturating_sub(t_fb) / 1_000;

    power::apply_current_core_policy();

    ResumeStats {
        cores_online,
        pci_restored,
        nvme_resumed,
        nics_resumed,
        wifi_resuming,
        smp_us,
        pci_us,
        nvme_us,
        ahci_us,
        net_us,
        fb_us,
    }
}
