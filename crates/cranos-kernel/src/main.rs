#![no_main]

extern crate alloc;

mod acpi;
mod ahci;
mod block;
mod boot_slots;
mod compose_rt;
mod cpu;
mod cranscript;
mod crash_log;
#[cfg(feature = "desktop-demo")]
mod demo_host;
mod desktop;
mod desktop_apps;
mod desktop_md;
mod elf_loader;
mod elf_store;
mod exfat;
mod ext4;
mod fat32;
mod fb;
mod forensics;
mod gdt;
mod gpu_hal;
mod hda;
mod hwids;
mod idt;
mod input;
mod iommu;
mod iso9660;
mod kvm;
mod llm_session;
mod mem;
mod net;
mod ntfs;
mod nvgpu;
mod nvgpu_3d;
mod nvgpu_3d_shaders;
mod nvgpu_dflash2;
mod nvgpu_exec;
mod nvgpu_kernels;
mod nvgpu_llm;
mod nvgpu_qwen4;
mod nvgpu_qwen4_b_kernels;
mod nvgpu_qwen4_cache;
mod nvgpu_qwen4_v2_kernels;
mod nvgpu_ui;
mod nvgpu_ui_kernels;
mod nvme;
mod openai;
mod pal;
mod persist;
mod power;
mod ps2;
mod ring0;
mod svm;
mod svm_mmio;
mod sandbox;
mod search_index;
mod serial;
mod smp;
mod tls;
mod tools;
mod ui;
mod remote_window;
mod virtio_gpu;
mod vram_arbiter;
mod web;
#[cfg(feature = "wgpu-custom")]
mod wgpu_custom;
mod xapian;
mod xhci;
mod zim;

use alloc::rc::Rc;
use core::arch::asm;
use std::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::{BOOT_INFO_MAGIC, BootInfo};
use cranpose::framebuffer::{Framebuffer as CranposeFramebuffer, PixelRect, PointerButton};
use cranpose::prelude::SystemTheme;

use crate::input::{InputEvent, KeyCode};
use crate::llm_session::{LlmSession, PerfMetrics, SessionPhase};
use crate::ui::{
    ChatMessage, CranosApp, ModelLoadProgress, SystemSummary, UiAction, UiHandle, UiShared,
};

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(boot_info_ptr: u64) -> ! {
    kernel_main(boot_info_ptr)
}

fn render_cranpose_frame(
    ui: &mut CranposeFramebuffer,
    hw_fb: &mut fb::Framebuffer,
    dirty: &mut Vec<PixelRect>,
    rgba_scratch: &mut Vec<u8>,
    show_cursor: bool,
) {
    ui.run_pending_tasks();
    if ui.tick(cpu::now_nanos()) {
        ui.changed_areas(dirty);
        if !dirty.is_empty() {
            hw_fb.hide_cursor();
            for area in dirty.iter() {
                let need = area.width as usize * area.height as usize * 4;
                if rgba_scratch.len() < need {
                    rgba_scratch.resize(need, 0);
                }
                ui.draw_area(*area, &mut rgba_scratch[..need]);
                hw_fb.blit_rgba_rect(
                    area.x,
                    area.y,
                    area.width,
                    area.height,
                    &rgba_scratch[..need],
                );
            }
            if show_cursor || fb::is_live_cursor_active() {
                let (cx, cy) = fb::live_cursor_pos();
                hw_fb.draw_cursor(cx, cy);
            }
        }
    }
}

fn hold_live_canvas_until_input(hw_fb: &mut fb::Framebuffer) {
    let w = hw_fb.width as i64;
    let h = hw_fb.height as i64;
    let badge_w = 680i64.min(w);
    let badge_h = 38i64;
    let bx = (w - badge_w - 16).max(0);
    let by = (h - badge_h - 16).max(0);
    fb::canvas_rect(bx, by, badge_w, badge_h, 0x0F172A);
    fb::canvas_rect(bx, by, badge_w, 3, 0x38BDF8);
    fb::canvas_text(
        bx + 14,
        by + 13,
        "LIVE CANVAS | PRESS ANY KEY OR CLICK TO RETURN",
        0xF8FAFC,
        2,
    );
    let _ = fb::take_canvas_dirty();

    // Drain any stale pre-canvas keystrokes/clicks first so the canvas stays visible.
    ps2::poll();
    xhci::poll();
    input::poll_serial();
    while input::pop().is_some() {}

    loop {
        ps2::poll();
        xhci::poll();
        input::poll_serial();
        net::poll();
        let mut exit = false;
        while let Some(ev) = input::pop() {
            match ev {
                InputEvent::KeyDown { .. }
                | InputEvent::MouseButton { pressed: true, .. } => {
                    exit = true;
                }
                _ => {}
            }
        }
        if exit {
            break;
        }
        power::tick(false);
        smp::idle_wait_tick();
    }
}

fn repaint_full_cranpose(
    ui: &mut CranposeFramebuffer,
    hw_fb: &mut fb::Framebuffer,
    rgba_scratch: &mut Vec<u8>,
    show_cursor: bool,
) {
    ui.run_pending_tasks();
    let _ = ui.tick(cpu::now_nanos());
    let mut areas = Vec::new();
    ui.changed_areas(&mut areas);
    let full = PixelRect {
        x: 0,
        y: 0,
        width: hw_fb.width,
        height: hw_fb.height,
    };
    let need = full.width as usize * full.height as usize * 4;
    if rgba_scratch.len() < need {
        rgba_scratch.resize(need, 0);
    }
    hw_fb.hide_cursor();
    ui.draw_area(full, &mut rgba_scratch[..need]);
    hw_fb.blit_rgba_rect(0, 0, full.width, full.height, &rgba_scratch[..need]);
    if show_cursor || fb::is_live_cursor_active() {
        let (cx, cy) = fb::live_cursor_pos();
        hw_fb.draw_cursor(cx, cy);
    }
}

fn apply_session_summary(sys: &mut SystemSummary, session: Option<&LlmSession>) {
    match session {
        Some(s) => {
            sys.model_detail = if s.is_moe() {
                let (used, total) = s.experts_info();
                format!(
                    "{} [{}]  |  {}P/{}L MoE {}/{}  |  {} MiB in 1GiB pages  |  {} ms  |  {}c prefill / {}c decode  |  RouteCrack 2.0",
                    s.model_name(),
                    s.model_arch(),
                    s.physical_layers(),
                    s.logical_layers(),
                    used,
                    total,
                    s.model_size_mib(),
                    s.parse_ms,
                    s.worker_count(),
                    s.decode_worker_count(),
                )
            } else {
                format!(
                    "{} [{}]  |  {} MiB resident in 1GiB pages  |  parsed in {} ms  |  {} inference P-cores",
                    s.model_name(),
                    s.model_arch(),
                    s.model_size_mib(),
                    s.parse_ms,
                    s.worker_count()
                )
            };
            sys.model_name = format!("{} ({} MiB)", s.model_name(), s.model_size_mib());
            sys.has_model = true;
            sys.is_looped = s.is_looped();
            sys.has_routecrack = s.has_routecrack();
            sys.has_tools = s.supports_tools();
        }
        None => {
            sys.model_name = String::from("No Model Loaded");
            sys.model_detail = String::from(
                "Choose a discovered GGUF model from NVMe SSD or place /model.gguf on a FAT32 USB drive",
            );
            sys.has_model = false;
            sys.is_looped = false;
            sys.has_routecrack = false;
            sys.has_tools = false;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn init_gpu_and_update_ui(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeFramebuffer,
    hw_fb: &mut fb::Framebuffer,
    dirty: &mut Vec<PixelRect>,
    rgba_scratch: &mut Vec<u8>,
    show_cursor: bool,
    record_error: bool,
) -> bool {
    if nvgpu::is_ready() {
        return true;
    }
    {
        let mut s = shared.borrow_mut();
        s.gpu_status = String::from("Init RTX GPU...");
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, dirty, rgba_scratch, show_cursor);
    let ok = match nvgpu::init_gsp() {
        Ok(msg) => {
            #[cfg(feature = "wgpu-custom")]
            crate::wgpu_custom::reset_gr_fault();
            kprintln!("[nvgpu] {}", msg);
            let mut s = shared.borrow_mut();
            s.gpu_ready = true;
            s.gpu_status = if nvgpu_ui::is_ready() {
                String::from("RTX 2070 Ready (DMA UI)")
            } else {
                String::from("RTX GPU Ready")
            };
            s.load_error = None;
            s.notify();
            true
        }
        Err(e) => {
            kprintln!("[nvgpu] init skipped/failed: {}", e);
            let mut s = shared.borrow_mut();
            s.gpu_ready = false;
            s.gpu_status = if record_error {
                String::from("GPU init failed")
            } else {
                String::from("CPU mode")
            };
            if record_error {
                s.load_error = Some(e);
            }
            s.notify();
            false
        }
    };
    render_cranpose_frame(ui, hw_fb, dirty, rgba_scratch, show_cursor);
    ok
}

#[cfg(feature = "desktop-demo")]
#[allow(clippy::too_many_arguments)]
fn open_demo_session(
    width: u32,
    height: u32,
    ui_scale: f32,
    tab: Option<&str>,
    gpu: bool,
    hw_fb: &mut fb::Framebuffer,
    rgba_scratch: &mut Vec<u8>,
    cursor_x: f32,
    cursor_y: f32,
    cursor_moved: bool,
) -> Result<demo_host::DemoSession, String> {
    let mut session = demo_host::DemoSession::open(width, height, ui_scale, tab, gpu)?;
    match session {
        demo_host::DemoSession::Cpu(ref mut fb_demo) => {
            repaint_full_cranpose(fb_demo, hw_fb, rgba_scratch, cursor_moved);
        }
        #[cfg(feature = "wgpu-custom")]
        demo_host::DemoSession::Gpu(_) => {
            if cursor_moved {
                hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, true);
            }
        }
    }
    Ok(session)
}

#[cfg(feature = "desktop-demo")]
fn close_demo_session(
    demo_ui: &mut Option<demo_host::DemoSession>,
    ui: &mut CranposeFramebuffer,
    hw_fb: &mut fb::Framebuffer,
    rgba_scratch: &mut Vec<u8>,
    cursor_moved: bool,
) {
    *demo_ui = None;
    demo_host::stop_audio();
    #[cfg(feature = "wgpu-custom")]
    hw_fb.reset_cursor_drawn();
    repaint_full_cranpose(ui, hw_fb, rgba_scratch, cursor_moved);
}

fn load_discovered_model(
    idx: usize,
    max_seq_len: usize,
    shared: &Rc<std::cell::RefCell<UiShared>>,
    session: &mut Option<LlmSession>,
    ui: &mut CranposeFramebuffer,
    hw_fb: &mut fb::Framebuffer,
    dirty: &mut Vec<PixelRect>,
    rgba_scratch: &mut Vec<u8>,
    show_cursor: bool,
) {
    let Some(model) = shared.borrow().discovered_models.get(idx).cloned() else {
        return;
    };

    // Drop previous session and reclaim the 2 MiB-aligned physical Model Arena first.
    if session.is_some() {
        *session = None;
        mem::release_model_arena();
        let mut s = shared.borrow_mut();
        apply_session_summary(&mut s.sys, None);
        s.active_model_idx = None;
        s.messages.clear();
        s.perf = PerfMetrics::default();
        s.phase = SessionPhase::Idle;
    }

    let title = if model.title.is_empty() {
        model.filename.clone()
    } else {
        model.title.clone()
    };

    let arena_phys = match mem::acquire_model_arena(model.size_bytes as usize) {
        Ok(p) => p,
        Err(err) => {
            kprintln!("[llm] Model arena error for {}: {}", model.path, err);
            let mut s = shared.borrow_mut();
            s.load_error = Some(String::from(err));
            s.loading_progress = None;
            s.notify();
            return;
        }
    };

    {
        let mut s = shared.borrow_mut();
        s.load_error = None;
        s.loading_progress = Some(ModelLoadProgress {
            title: title.clone(),
            path: model.display_path(),
            done_bytes: 0,
            total_bytes: model.size_bytes,
            mb_per_sec: 0,
            stage: String::from("Streaming model via block DMA..."),
        });
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, dirty, rgba_scratch, show_cursor);

    kprintln!(
        "[llm] Streaming {} ({} MiB) -> arena {:#x}...",
        model.display_path(),
        model.size_bytes / (1024 * 1024),
        arena_phys
    );

    power::tick(true);
    let t_start = cpu::now_nanos();
    let mut last_ui_ns = t_start;
    let load_res = ext4::load_model_to_phys(&model, arena_phys, &mut |done, total| {
        fb::pump_live_mid_inference();
        let now = cpu::now_nanos();
        if now.saturating_sub(last_ui_ns) >= 50_000_000 || done == total {
            last_ui_ns = now;
            let elapsed_ms = (now.saturating_sub(t_start) / 1_000_000).max(1);
            let mb_per_sec = (done.saturating_mul(1000)) / (elapsed_ms.saturating_mul(1024 * 1024));
            {
                let mut s = shared.borrow_mut();
                if let Some(lp) = s.loading_progress.as_mut() {
                    lp.done_bytes = done;
                    lp.total_bytes = total;
                    lp.mb_per_sec = mb_per_sec;
                }
                s.thermal_pill = power::format_header_pill();
                s.notify();
            }
            render_cranpose_frame(ui, hw_fb, dirty, rgba_scratch, show_cursor);
        }
    });

    if let Err(err) = load_res {
        mem::release_model_arena();
        kprintln!("[llm] NVMe/ext4 stream failed for {}: {}", model.path, err);
        let mut s = shared.borrow_mut();
        s.load_error = Some(format!("NVMe/ext4 read failed: {}", err));
        s.loading_progress = None;
        s.notify();
        return;
    }

    let load_ms = cpu::now_nanos().saturating_sub(t_start) / 1_000_000;
    {
        let mut s = shared.borrow_mut();
        if let Some(lp) = s.loading_progress.as_mut() {
            lp.done_bytes = model.size_bytes;
            lp.stage = String::from("Parsing GGUF weights and KV buffers...");
        }
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, dirty, rgba_scratch, show_cursor);

    match unsafe { LlmSession::load_from_phys(arena_phys, model.size_bytes, max_seq_len) } {
        Ok(sess) => {
            kprintln!(
                "[MODEL_LOADED] name='{}' size_mib={} load_ms={} parse_ms={}",
                sess.model_name(),
                sess.model_size_mib(),
                load_ms,
                sess.parse_ms
            );
            {
                let mut s = shared.borrow_mut();
                apply_session_summary(&mut s.sys, Some(&sess));
                net::set_active_model_name(sess.model_name());
                vram_arbiter::set_llm_loaded(true);
                s.active_model_idx = Some(idx);
                s.desktop.close(desktop::AppId::Models);
                s.desktop.open_or_focus(desktop::AppId::Chat);
                s.loading_progress = None;
                s.load_error = None;
                s.tools_enabled = sess.supports_tools();
                s.loopcd_label = "OFF";
                s.messages.clear();
                s.draft.clear();
                s.perf = PerfMetrics::default();
                s.phase = SessionPhase::Idle;
                s.scroll_to_top();
                s.pin_to_bottom = true;
                s.thermal_pill = power::format_header_pill();
                s.notify();
            }
            *session = Some(sess);
        }
        Err(err) => {
            mem::release_model_arena();
            kprintln!("[llm] GGUF parse failed for {}: {}", model.path, err);
            let mut s = shared.borrow_mut();
            s.load_error = Some(format!("GGUF parse failed: {}", err));
            s.loading_progress = None;
            s.notify();
        }
    }
}

fn start_prompt(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    session: &mut Option<LlmSession>,
    prompt: String,
    force_tools: bool,
    greedy: bool,
    max_tokens: usize,
) {
    let prompt_trimmed = prompt.trim().to_string();
    if prompt_trimmed.is_empty() {
        return;
    }

    let (thinking, tools_enabled) = {
        let mut s = shared.borrow_mut();
        if force_tools && s.sys.has_tools {
            s.tools_enabled = true;
        }
        s.draft.clear();
        s.messages.push(ChatMessage {
            is_user: true,
            text: prompt_trimmed.clone(),
            meta: String::new(),
        });
        if session.is_none() {
            s.messages.push(ChatMessage {
                is_user: false,
                text: String::from(
                    "No model is currently loaded. Click Models (F7) to pick a GGUF file from SSD.",
                ),
                meta: String::from("offline"),
            });
            s.request_scroll_to_bottom(true);
            s.notify();
            return;
        }
        s.messages.push(ChatMessage {
            is_user: false,
            text: String::new(),
            meta: String::from("starting..."),
        });
        s.request_scroll_to_bottom(true);
        s.notify();
        (s.thinking, s.tools_enabled)
    };

    if let Some(sess) = session.as_mut() {
        // Pre-spin Clevo CPU fan & wake P-state before starting Turn 1 prefill.
        power::pre_spin_for_workload();
        let history: Vec<(bool, String)> = {
            let s = shared.borrow();
            let end = s.messages.len().saturating_sub(1);
            let start = end.saturating_sub(16);
            s.messages[start..end]
                .iter()
                .map(|m| (m.is_user, m.text.clone()))
                .collect()
        };
        let turn_refs: Vec<(bool, &str)> = history.iter().map(|(u, t)| (*u, t.as_str())).collect();
        kprintln!("[chat] User: {}", prompt_trimmed);
        sess.start_chat(&turn_refs, thinking, tools_enabled, greedy, max_tokens);
        let mut s = shared.borrow_mut();
        s.phase = sess.phase();
        s.thermal_pill = power::format_header_pill();
        s.notify();
    }
}

fn kernel_main(boot_info_ptr: u64) -> ! {
    serial::init();
    kprintln!("\n======================================================");
    kprintln!("  CranOS v0.22 — Bare-Metal Desktop, RTX 2070 LLM+UI & Kiwix");
    kprintln!("======================================================");

    gdt::init();
    idt::init();

    let boot_info = unsafe { &*(boot_info_ptr as *const BootInfo) };
    if boot_info.magic != BOOT_INFO_MAGIC {
        kprintln!("FATAL: invalid BootInfo magic: {:#x}", boot_info.magic);
        loop {
            unsafe { asm!("cli; hlt") };
        }
    }

    boot_slots::init(boot_info.active_slot, boot_info.watchdog_secs);
    kprintln!(
        "[boot] Active slot={} watchdog={}s",
        boot_slots::active_slot_label(),
        boot_info.watchdog_secs
    );
    fb::register_diag_fb(&boot_info.fb);
    fb::diag_strip(1, 0x0038_BDF8, 6);

    cpu::enable_simd_on_current_core();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();
    let feats = cpu::detect_features();
    let tsc_hz = cpu::calibrate_tsc();
    let mem_stats = mem::init(boot_info);
    fb::diag_strip(2, 0x0038_BDF8, 6);

    std::panic::set_hook(std::boxed::Box::new(|info| {
        hda::stop();
        power::restore_auto_fans();
        let msg = format!("CRANOS RUST PANIC\n{}", info);
        kprintln!("\n=== {} ===", msg);
        crash_log::record(&msg);
        fb::diag_panic_banner(&msg);
        cpu::busy_wait_us(12_000_000);
        cpu::reboot();
    }));

    cpu::set_identity_range_cache_attr(
        boot_info.pml4_phys_addr,
        boot_info.fb.phys_addr,
        boot_info.fb.size,
        cpu::PAT_WC_BITS,
    );

    kprintln!("CPU: {}", feats.brand_str());
    kprintln!(
        "SIMD: AVX2={} FMA={} F16C={} AVX-VNNI={} 1GiB-Pages={} PAT={}",
        feats.avx2,
        feats.fma,
        feats.f16c,
        feats.avx_vnni,
        boot_info.has_1gib_pages != 0,
        feats.pat
    );
    kprintln!(
        "TSC: {} MHz | RAM: {} MiB (Arena: {} MiB) | GOP: {}x{} @ {:#x}",
        tsc_hz / 1_000_000,
        mem_stats.total_bytes / (1024 * 1024),
        mem_stats.model_arena_cap / (1024 * 1024),
        boot_info.fb.width,
        boot_info.fb.height,
        boot_info.fb.phys_addr
    );

    acpi::register_rsdp(boot_info.acpi_rsdp_addr);
    forensics::init(boot_info);
    smp::init(boot_info.acpi_rsdp_addr, boot_info.pml4_phys_addr);
    power::init();
    fb::diag_strip(4, 0x0038_BDF8, 6);

    let worker_mask = AtomicU64::new(0);
    let t0 = cpu::now_nanos();
    for _ in 0..200 {
        smp::parallel_run(smp::physical_cores(), &|wid, _total| {
            worker_mask.fetch_or(1u64 << wid, Ordering::Relaxed);
        });
    }
    let barrier_ns = cpu::now_nanos().saturating_sub(t0) / 200;
    kprintln!(
        "[smp] 200 barriers across {} physical cores ({} logical): {} ns/barrier (mask={:#x})",
        smp::physical_cores(),
        smp::online_cores(),
        barrier_ns,
        worker_mask.load(Ordering::Relaxed)
    );

    ps2::init();
    let (xhci_ctrls, xhci_hids) = xhci::init(boot_info.pml4_phys_addr);
    let nvme_disks = nvme::init(boot_info.pml4_phys_addr);
    let _sata_disks = ahci::init(boot_info.pml4_phys_addr);
    ring0::init(boot_info.pml4_phys_addr);
    sandbox::init(boot_info.pml4_phys_addr);
    let hda_ok = hda::init(boot_info.pml4_phys_addr);
    let esp_vols = fat32::init();
    if esp_vols > 0 {
        persist::auto_load_if_present();
    }
    let ntfs_vols = ntfs::init();
    let ext4_vols = ext4::init();
    let exfat_vols = exfat::init();
    let iso_vols = iso9660::init(boot_info);
    kprintln!(
        "[storage] usb_disks={} exfat={} iso={} ventoy={}",
        xhci::disk_count(),
        exfat_vols,
        iso_vols,
        iso9660::ventoy_status()
    );
    let net_ok = net::init(boot_info.pml4_phys_addr, boot_info);
    let discovered_models = ext4::discover_models();
    let discovered_zims = zim::discover(false);
    if ext4_vols > 0 {
        let list_ok = ext4::list_dir("/cranos").map(|v| v.len()).unwrap_or(0);
        let script_ok = cranscript::run_script(
            "fn sq(x) { return x * x; } let s = 0; let arr = zeros(3); for i in 1..5 { s += sq(i); } arr = push(arr, s); return arr[3];",
            None,
        )
        .map(|r| r.return_val == "30")
        .unwrap_or(false);
        if list_ok > 0 && script_ok {
            kprintln!(
                "[selftest] CranScript + list_files(/cranos)={} verified (hda={} net={} esp={} ntfs={})",
                list_ok,
                hda_ok,
                net_ok,
                esp_vols,
                ntfs_vols
            );
        }
    }
    if power::snapshot().is_hypervisor {
        let smart_s = nvme::smart_and_gpt_report();
        let err_s = nvme::error_log_report(None);
        let (mca_s, _, _) = forensics::mca_report();
        let (pcie_s, _) = forensics::pcie_audit_report();
        let smbios_s = forensics::smbios_report();
        let acpi_s = acpi::audit_tables_report();
        let grep_ok = ext4::grep_dir("/home/s", "utf8-test", 4)
            .map(|r| r.contains("utf8-test"))
            .unwrap_or(false);
        let ping_ok = if net_ok {
            net::ping("10.0.2.2", 2)
                .map(|r| r.contains("replies") && !r.contains("0/2"))
                .unwrap_or(false)
        } else {
            false
        };
        if smart_s.contains("SMART:")
            && smart_s.contains("Linux Data")
            && err_s.contains("Error Information Log")
            && mca_s.contains("MCA")
            && pcie_s.contains("PCIe Link Health")
            && smbios_s.contains("SMBIOS")
            && acpi_s.contains("checksum errors")
            && grep_ok
            && ping_ok
        {
            kprintln!("[selftest] Rescue+Forensics+Net verified (SMART+ErrLog+MCA+PCIe+SMBIOS+ACPI+grep+ICMP)");
        } else {
            kprintln!(
                "[selftest] Rescue+Net detail: smart={} gpt={} err={} mca={} pcie={} smbios={} acpi={} grep={} ping={}",
                smart_s.contains("SMART:"),
                smart_s.contains("Linux Data"),
                err_s.contains("Error Information Log"),
                mca_s.contains("MCA"),
                pcie_s.contains("PCIe Link Health"),
                smbios_s.contains("SMBIOS"),
                acpi_s.contains("checksum errors"),
                grep_ok,
                ping_ok
            );
        }
    }
    fb::diag_strip(6, 0x0038_BDF8, 6);

    let ram_mib = mem_stats.total_bytes / (1024 * 1024);
    let arena_mib = mem_stats.model_arena_cap / (1024 * 1024);
    let max_seq_len = if ram_mib >= 49152 {
        16384
    } else if ram_mib >= 32768 {
        8192
    } else if ram_mib >= 8192 {
        4096
    } else {
        2048
    };

    // Optional FAT32 USB preloaded model; NVMe SSD models load on demand from the Model Chooser.
    let mut session: Option<LlmSession> =
        if boot_info.model_phys_addr != 0 && boot_info.model_size > 0 {
            kprintln!(
                "[llm] Parsing preloaded USB GGUF '{}' ({} MiB) @ {:#x}...",
                boot_info.model_name_str(),
                boot_info.model_size / (1024 * 1024),
                boot_info.model_phys_addr
            );
            match unsafe {
                LlmSession::load_from_phys(
                    boot_info.model_phys_addr,
                    boot_info.model_size,
                    max_seq_len,
                )
            } {
                Ok(s) => Some(s),
                Err(err) => {
                    kprintln!("[llm] Failed to parse preloaded GGUF: {}", err);
                    None
                }
            }
        } else {
            None
        };

    let simd_label = if feats.avx_vnni {
        String::from("AVX-VNNI + AVX2")
    } else if feats.avx2 && feats.fma {
        String::from("AVX2 + FMA")
    } else {
        String::from("SSE2")
    };

    let boot_ms = cpu::now_nanos() / 1_000_000;
    let mut sys = SystemSummary {
        cpu_brand: String::from(feats.brand_str()),
        logical_cores: smp::online_cores(),
        physical_cores: smp::physical_cores(),
        ram_mib,
        arena_mib,
        simd_label,
        huge_pages_1g: boot_info.has_1gib_pages != 0,
        barrier_ns,
        gop_res: format!("{}x{}", boot_info.fb.width, boot_info.fb.height),
        input_summary: format!("{} xHCI ctrl / {} USB HID + PS/2", xhci_ctrls, xhci_hids),
        storage_summary: format!(
            "{} NVMe / {} ext4 / {} NTFS / {} ESP",
            nvme_disks, ext4_vols, ntfs_vols, esp_vols
        ),
        audio_summary: if hda_ok {
            format!("Intel HDA ({})", hda::summary_line())
        } else {
            String::from("No HDA audio")
        },
        net_summary: net::summary_line(),
        model_name: String::new(),
        model_detail: String::new(),
        has_model: false,
        is_looped: false,
        has_routecrack: false,
        has_tools: false,
        boot_ms,
    };
    apply_session_summary(&mut sys, session.as_ref());
    let has_model = sys.has_model;

    let ui_scale: f32 = if boot_info.fb.width >= 3000 {
        1.75
    } else {
        1.0
    };
    let logical_w = (boot_info.fb.width as f32) / ui_scale;
    let logical_h = (boot_info.fb.height as f32) / ui_scale;
    let shared = UiShared::new(
        sys,
        discovered_models,
        discovered_zims,
        xhci_hids,
        logical_w,
        logical_h,
        ext4_vols,
        ntfs_vols,
        esp_vols,
    );
    {
        let mut s = shared.borrow_mut();
        s.thermal_pill = power::format_header_pill();
        s.airgap_mode = net::is_airgap();
        s.desktop.clock_text = desktop::format_clock_utc();
        if let Ok(ents) = desktop::list_any_dir("vol0:/") {
            s.files.entries = ents;
            s.files.status = format!("{} item(s)", s.files.entries.len());
        }
    }
    let shared_for_ui = Rc::clone(&shared);
    let mut hw_fb = fb::Framebuffer::new(boot_info.fb);
    let mut ui = CranposeFramebuffer::new(
        boot_info.fb.width,
        boot_info.fb.height,
        ui_scale,
        SystemTheme::Dark,
        &[],
        move || CranosApp(UiHandle(Rc::clone(&shared_for_ui))),
    )
    .expect("create Cranpose Framebuffer");
    ui.set_active(true);
    #[cfg(feature = "desktop-demo")]
    let mut demo_ui: Option<demo_host::DemoSession> = None;
    let mut gpu_user_unloaded = false;

    let mut dirty: Vec<PixelRect> = Vec::new();
    let mut rgba_scratch: Vec<u8> = Vec::new();
    let mut cursor_x = (boot_info.fb.width as f32) * 0.5;
    let mut cursor_y = (boot_info.fb.height as f32) * 0.5;
    let mut cursor_moved = xhci_hids > 0;
    let mut last_usb_hids = xhci_hids;
    fb::register_live_fb(&mut hw_fb, cursor_x as u32, cursor_y as u32);
    // In hypervisor CI/QEMU, run a tiny inline primitive self-test verifying 2D/3D canvas
    // double-buffering, raycaster, filled triangles, short aliases, and HDA ready state.
    if power::snapshot().is_hypervisor {
        let prim_ok = cranscript::run_script(
            "fb_begin(); clear(0x0A1020); fill_tri(10,10,80,20,40,90,0x38BDF8); raycast(1.5,1.5,0.0,'11111..11..11111',4,4,0,0,320,200); fb_present(); return audio_ready();",
            None,
        )
        .map(|r| r.drew_canvas && r.interactive_canvas && r.return_val == "true")
        .unwrap_or(false);
        if prim_ok {
            kprintln!("[selftest] 3D/canvas/HDA primitives verified");
        }
    }

    render_cranpose_frame(&mut ui, &mut hw_fb, &mut dirty, &mut rgba_scratch, cursor_moved);
    if !power::snapshot().is_hypervisor && nvgpu::has_supported_gpu() && !nvgpu::is_ready() {
        init_gpu_and_update_ui(
            &shared,
            &mut ui,
            &mut hw_fb,
            &mut dirty,
            &mut rgba_scratch,
            cursor_moved,
            false,
        );
    }
    kprintln!(
        "[CRANOS_READY] boot={}ms model_loaded={}",
        cpu::now_nanos() / 1_000_000,
        has_model
    );

    let watchdog_secs = boot_info.watchdog_secs;
    if watchdog_secs > 0 {
        kprintln!("[watchdog] Unattended failsafe armed: {}s idle -> auto-reboot", watchdog_secs);
        net::set_watchdog_left_s(watchdog_secs);
    }

    let mut last_blink_ns = cpu::now_nanos();
    let mut last_stream_render_ns = cpu::now_nanos();
    let mut last_net_check_ns = cpu::now_nanos();
    let mut watchdog_activity_ns = cpu::now_nanos();
    let mut last_ram_rev = cranscript::ram_files_rev();
    struct ActiveApiStream {
        conn_idx: usize,
        req_id: String,
        req_seq: u64,
        created: u64,
        model: String,
        stream: bool,
        include_usage: bool,
        external_tools: bool,
        stop: Vec<String>,
        prompt_tokens: usize,
        cached_tokens: usize,
        raw_text: String,
        emitted_bytes: usize,
        tool_calls: Vec<openai::EmittedToolCall>,
        sent_tc_count: usize,
    }
    let mut api_req_seq = 0u64;
    let mut active_api: Option<ActiveApiStream> = None;

    loop {
        let mut input_triggered_render = false;
        ps2::poll();
        xhci::poll();
        input::poll_serial();
        net::poll();

        // Dispatch deferred bare-metal HTTP rescue/tool/script/PCAP/model actions safely outside NET_STATE borrow
        while let Some(http_act) = net::take_pending_http_action() {
            watchdog_activity_ns = cpu::now_nanos();
            match http_act {
                net::PendingHttpAction::Triage { conn_idx } => {
                    let report = forensics::triage_report();
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "text/plain; charset=utf-8",
                        report.as_bytes(),
                    );
                }
                net::PendingHttpAction::Bundle { conn_idx } => {
                    let bundle = forensics::bundle_json();
                    net::finish_http_response_extra(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        "Content-Disposition: attachment; filename=\"cranos-bundle.json\"\r\n",
                        bundle.as_bytes(),
                    );
                }
                net::PendingHttpAction::Pcap { conn_idx, duration_ms } => match net::capture_pcap(duration_ms) {
                    Ok((pcap, count)) => {
                        let extra = format!(
                            "Content-Disposition: attachment; filename=\"cranos.pcap\"\r\nX-Pcap-Packets: {}\r\n",
                            count
                        );
                        net::finish_http_response_extra(
                            conn_idx,
                            "200 OK",
                            "application/vnd.tcpdump.pcap",
                            &extra,
                            &pcap,
                        );
                    }
                    Err(e) => {
                        let body = format!("{{\"error\":\"{}\"}}\n", e);
                        net::finish_http_response(conn_idx, "500 Internal Server Error", "application/json", body.as_bytes());
                    }
                },
                net::PendingHttpAction::Tool { conn_idx, name, payload } => {
                    let loopcd_label = shared.borrow().loopcd_label;
                    let (model_name, model_size_mib, kv_pos, is_looped, prefill_cores, decode_cores) =
                        match session.as_ref() {
                            Some(s) => (
                                s.model_name(),
                                s.model_size_mib(),
                                s.metrics.kv_pos,
                                s.is_looped(),
                                s.worker_count(),
                                s.decode_worker_count(),
                            ),
                            None => (
                                "none",
                                0,
                                0,
                                false,
                                smp::physical_cores(),
                                smp::physical_cores(),
                            ),
                        };
                    let ctx = tools::ToolContext {
                        model_name,
                        model_size_mib,
                        kv_pos,
                        max_seq_len,
                        is_looped,
                        loopcd_label,
                        prefill_cores,
                        decode_cores,
                    };
                    let outcome = tools::execute_tool(&name, &payload, &ctx);
                    {
                        let mut s = shared.borrow_mut();
                        if outcome.power_changed {
                            s.power_label = String::from(power::profile().label());
                            s.thermal_pill = power::format_header_pill();
                            s.notify();
                        }
                        if let Some(lcd) = outcome.loopcd_changed {
                            s.loopcd_label = lcd.label();
                            s.notify();
                        }
                        if let Some(rgb) = outcome.accent_rgb_changed {
                            s.accent_rgb = rgb;
                            s.notify();
                        }
                        if let Some(mt) = outcome.max_tokens_changed {
                            s.max_gen_tokens = mt;
                        }
                        #[cfg(feature = "desktop-demo")]
                        if let Some((tab, gpu)) = outcome.open_demo {
                            s.actions.push(UiAction::OpenDemo { tab, gpu });
                        }
                        #[cfg(not(feature = "desktop-demo"))]
                        let _ = outcome.open_demo;
                        if outcome.open_compose_app {
                            s.actions.push(UiAction::WinOpen(desktop::AppId::ComposeApp));
                            s.notify();
                        }
                    }
                    let body = format!(
                        "{{\"ok\":true,\"tool\":\"{}\",\"display\":\"{}\",\"result\":\"{}\"}}\n",
                        tools::json_escape(&outcome.resolved_name),
                        tools::json_escape(&outcome.display_line),
                        tools::json_escape(&outcome.result_text)
                    );
                    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                }
                net::PendingHttpAction::Script { conn_idx, code, arg } => {
                    match cranscript::run_script(&code, arg.as_deref()) {
                        Ok(r) => {
                            let body = format!(
                                "{{\"ok\":true,\"return\":\"{}\",\"output\":\"{}\",\"steps\":{},\"elapsed_us\":{},\"drew_canvas\":{}}}\n",
                                tools::json_escape(&r.return_val),
                                tools::json_escape(&r.output),
                                r.steps,
                                r.elapsed_us,
                                r.drew_canvas
                            );
                            net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                        }
                        Err(e) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&e.message)
                            );
                            net::finish_http_response(conn_idx, "400 Bad Request", "application/json", body.as_bytes());
                        }
                    }
                }
                net::PendingHttpAction::Sandbox {
                    conn_idx,
                    code,
                    a0,
                    a1,
                    a2,
                    a3,
                    timeout_ms,
                } => {
                    let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
                    let status = match &res {
                        Ok(_) => "200 OK",
                        Err(sandbox::SandboxError::Fault(_)) => "200 OK",
                        Err(sandbox::SandboxError::Assemble(_)) => "400 Bad Request",
                        Err(sandbox::SandboxError::NotReady(_)) => "503 Service Unavailable",
                    };
                    let body = sandbox::format_result_json(&res);
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
                }
                net::PendingHttpAction::LoadModel { conn_idx, selector } => {
                    if let Some(sess) = session.as_mut()
                        && sess.is_busy()
                    {
                        sess.stop();
                    }
                    let chosen_idx = {
                        let s = shared.borrow();
                        if let Ok(idx) = selector.trim().parse::<usize>()
                            && idx < s.discovered_models.len()
                        {
                            Some(idx)
                        } else {
                            let needle = selector.trim().to_ascii_lowercase();
                            s.discovered_models.iter().position(|m| {
                                m.title.to_ascii_lowercase().contains(&needle)
                                    || m.filename.to_ascii_lowercase().contains(&needle)
                                    || m.path.to_ascii_lowercase().contains(&needle)
                            })
                        }
                    };
                    if let Some(idx) = chosen_idx {
                        let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                        load_discovered_model(
                            idx,
                            load_ctx,
                            &shared,
                            &mut session,
                            &mut ui,
                            &mut hw_fb,
                            &mut dirty,
                            &mut rgba_scratch,
                            cursor_moved,
                        );
                        if let Some(sess) = session.as_ref() {
                            let body = format!(
                                "{{\"ok\":true,\"index\":{},\"model\":\"{}\",\"size_mib\":{},\"parse_ms\":{}}}\n",
                                idx,
                                tools::json_escape(sess.model_name()),
                                sess.model_size_mib(),
                                sess.parse_ms
                            );
                            net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                        } else {
                            let err = shared
                                .borrow()
                                .load_error
                                .clone()
                                .unwrap_or_else(|| String::from("model load failed"));
                            let body = format!("{{\"ok\":false,\"error\":\"{}\"}}\n", tools::json_escape(&err));
                            net::finish_http_response(conn_idx, "500 Internal Server Error", "application/json", body.as_bytes());
                        }
                    } else {
                        let body = format!(
                            "{{\"ok\":false,\"error\":\"no model matched '{}'\"}}\n",
                            tools::json_escape(&selector)
                        );
                        net::finish_http_response(conn_idx, "404 Not Found", "application/json", body.as_bytes());
                    }
                }
                net::PendingHttpAction::DemoMode {
                    conn_idx,
                    open,
                    tab,
                    gpu,
                } => {
                    #[cfg(feature = "desktop-demo")]
                    {
                        if open {
                            match open_demo_session(
                                boot_info.fb.width,
                                boot_info.fb.height,
                                ui_scale,
                                tab.as_deref(),
                                gpu,
                                &mut hw_fb,
                                &mut rgba_scratch,
                                cursor_x,
                                cursor_y,
                                cursor_moved,
                            ) {
                                Ok(session) => {
                                    let is_gpu = session.is_gpu();
                                    demo_ui = Some(session);
                                    let t_label = tab.as_deref().unwrap_or("default");
                                    let body = format!(
                                        "{{\"ok\":true,\"active\":true,\"gpu\":{},\"tab\":\"{}\"}}\n",
                                        is_gpu, t_label
                                    );
                                    net::finish_http_response(
                                        conn_idx,
                                        "200 OK",
                                        "application/json",
                                        body.as_bytes(),
                                    );
                                }
                                Err(err) => {
                                    let body = format!(
                                        "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                        err.replace('"', "'")
                                    );
                                    net::finish_http_response(
                                        conn_idx,
                                        "500 Internal Server Error",
                                        "application/json",
                                        body.as_bytes(),
                                    );
                                }
                            }
                        } else {
                            close_demo_session(
                                &mut demo_ui,
                                &mut ui,
                                &mut hw_fb,
                                &mut rgba_scratch,
                                cursor_moved,
                            );
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                b"{\"ok\":true,\"active\":false}\n",
                            );
                        }
                    }
                    #[cfg(not(feature = "desktop-demo"))]
                    {
                        let _ = (open, tab, gpu);
                        net::finish_http_response(
                            conn_idx,
                            "501 Not Implemented",
                            "application/json",
                            b"{\"ok\":false,\"error\":\"rebuild cranos-kernel with --features desktop-demo\"}\n",
                        );
                    }
                }
                net::PendingHttpAction::RemoteWindow { conn_idx, cmd } => {
                    match remote_window::execute(cmd, &mut hw_fb) {
                        Ok(body) => net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        ),
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "502 Bad Gateway",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::UnloadModel { conn_idx } => {
                    if session.is_some() {
                        session = None;
                        mem::release_model_arena();
                        vram_arbiter::set_llm_loaded(false);
                        net::set_active_model_name("");
                        kprintln!("[llm] Remote HTTP unloaded active model and released Model Arena");
                    }
                    {
                        let mut s = shared.borrow_mut();
                        apply_session_summary(&mut s.sys, None);
                        s.active_model_idx = None;
                        s.messages.clear();
                        s.draft.clear();
                        s.perf = PerfMetrics::default();
                        s.phase = SessionPhase::Idle;
                        s.desktop.open_or_focus(desktop::AppId::Models);
                        s.notify();
                    }
                    net::finish_http_response(conn_idx, "200 OK", "application/json", b"{\"ok\":true,\"unloaded\":true}\n");
                }
                net::PendingHttpAction::WebSearch {
                    conn_idx,
                    query,
                    limit,
                    engine,
                } => {
                    let (status, body) = match web::web_search(&query, limit, engine.as_deref()) {
                        Ok((results, note)) => ("200 OK", web::format_results_json(&query, &note, &results)),
                        Err(e) => (
                            "502 Bad Gateway",
                            format!("{{\"ok\":false,\"error\":\"{}\"}}\n", openai::json_escape_strict(&e)),
                        ),
                    };
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
                }
                net::PendingHttpAction::WebFetch {
                    conn_idx,
                    url,
                    max_chars,
                } => {
                    let (status, body) = match web::web_fetch_markdown(&url, max_chars) {
                        Ok((code, final_url, md)) => (
                            "200 OK",
                            format!(
                                "{{\"ok\":true,\"status\":{},\"url\":\"{}\",\"content\":\"{}\"}}\n",
                                code,
                                openai::json_escape_strict(&final_url),
                                openai::json_escape_strict(&md),
                            ),
                        ),
                        Err(e) => (
                            "502 Bad Gateway",
                            format!("{{\"ok\":false,\"error\":\"{}\"}}\n", openai::json_escape_strict(&e)),
                        ),
                    };
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
                }
                net::PendingHttpAction::SearchIndex {
                    conn_idx,
                    path,
                    max_files,
                    max_mb,
                } => {
                    let (status, body) = match search_index::build_index(&path, max_files, max_mb) {
                        Ok(st) => ("200 OK", search_index::format_stats_json(&st)),
                        Err(e) => (
                            "400 Bad Request",
                            format!("{{\"ok\":false,\"error\":\"{}\"}}\n", openai::json_escape_strict(&e)),
                        ),
                    };
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
                }
                net::PendingHttpAction::ZimList { conn_idx, rescan } => {
                    let list = zim::discover(rescan);
                    let body = zim::format_catalog_json(&list);
                    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                }
                net::PendingHttpAction::ZimSearch {
                    conn_idx,
                    query,
                    archive,
                    mode,
                    limit,
                } => {
                    let mode_s = mode.as_deref().unwrap_or("auto");
                    let (status, body) =
                        match zim::search(&query, archive.as_deref(), mode.as_deref(), limit) {
                            Ok((hits, arch_used, us)) => (
                                "200 OK",
                                zim::format_hits_json(&query, &arch_used, mode_s, us, &hits),
                            ),
                            Err(e) => (
                                "400 Bad Request",
                                format!(
                                    "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                    openai::json_escape_strict(&e)
                                ),
                            ),
                        };
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
                }
                net::PendingHttpAction::ZimRead {
                    conn_idx,
                    archive,
                    path,
                    max_chars,
                    offset,
                    raw,
                } => match zim::read_article(&archive, &path, max_chars, offset, raw) {
                    Ok((art, us)) if raw => {
                        net::finish_http_response(conn_idx, "200 OK", &art.mime, &art.raw_bytes);
                        let _ = us;
                    }
                    Ok((art, us)) => {
                        let body = zim::format_article_json(&art, us);
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                    Err(e) => {
                        let body = format!(
                            "{{\"ok\":false,\"error\":\"{}\"}}\n",
                            openai::json_escape_strict(&e)
                        );
                        net::finish_http_response(
                            conn_idx,
                            "404 Not Found",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                },
                net::PendingHttpAction::Desktop { conn_idx, payload } => {
                    if !payload.trim().is_empty() {
                        let act = tools::extract_json_str(&payload, "action")
                            .unwrap_or_default()
                            .to_ascii_lowercase();
                        let app_opt = tools::extract_json_str(&payload, "app")
                            .and_then(|a| desktop::AppId::parse(&a));
                        match act.as_str() {
                            "open" | "focus" => {
                                if let Some(id) = app_opt {
                                    if id == desktop::AppId::Triage
                                        && shared.borrow().triage_report.is_empty()
                                    {
                                        shared.borrow_mut().triage_report =
                                            forensics::triage_report();
                                    }
                                    let mut s = shared.borrow_mut();
                                    s.desktop.open_or_focus(id);
                                    if let (Some(x), Some(y), Some(w), Some(h)) = (
                                        tools::extract_json_u64(&payload, "x"),
                                        tools::extract_json_u64(&payload, "y"),
                                        tools::extract_json_u64(&payload, "w"),
                                        tools::extract_json_u64(&payload, "h"),
                                    ) {
                                        s.desktop.set_rect(id, x as f32, y as f32, w as f32, h as f32);
                                    }
                                    s.notify();
                                }
                            }
                            "close" => {
                                if let Some(id) = app_opt {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.close(id);
                                    s.notify();
                                }
                            }
                            "minimize" => {
                                if let Some(id) = app_opt {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.minimize(id);
                                    s.notify();
                                }
                            }
                            "maximize" => {
                                if let Some(id) = app_opt {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.toggle_maximize(id);
                                    s.notify();
                                }
                            }
                            "minimize_all" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.minimize_all();
                                s.notify();
                            }
                            "tile" => {
                                let mut s = shared.borrow_mut();
                                let ws = s.desktop.active_ws as usize;
                                s.desktop.layout = desktop::LayoutMode::Tiled;
                                s.desktop.ws_layouts[ws] = desktop::LayoutMode::Tiled;
                                s.desktop.snap_preview = None;
                                s.desktop.close_popovers();
                                s.notify();
                            }
                            "float" => {
                                let mut s = shared.borrow_mut();
                                let ws = s.desktop.active_ws as usize;
                                s.desktop.layout = desktop::LayoutMode::Floating;
                                s.desktop.ws_layouts[ws] = desktop::LayoutMode::Floating;
                                s.desktop.snap_preview = None;
                                s.desktop.close_popovers();
                                s.notify();
                            }
                            "snap" => {
                                if let Some(id) = app_opt
                                    && let Some(zone) = tools::extract_json_str(&payload, "zone")
                                        .and_then(|z| desktop::SnapZone::parse(&z))
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.snap_window(id, zone);
                                    s.desktop.show_toast(
                                        format!("Snapped {} ({})", id.dock_label(), zone.label()),
                                        cpu::now_nanos(),
                                    );
                                    s.notify();
                                }
                            }
                            "workspace" => {
                                if let Some(id) = tools::extract_json_u64(&payload, "id") {
                                    let ws = id.saturating_sub(1).min(1) as u8;
                                    let mut s = shared.borrow_mut();
                                    s.desktop.switch_workspace(ws);
                                    s.notify();
                                }
                            }
                            "move_ws" => {
                                if let (Some(id), Some(ws_num)) = (
                                    app_opt,
                                    tools::extract_json_u64(&payload, "id"),
                                ) {
                                    let ws = ws_num.saturating_sub(1).min(1) as u8;
                                    let mut s = shared.borrow_mut();
                                    s.desktop.move_to_workspace(id, ws);
                                    s.notify();
                                }
                            }
                            "theme" => {
                                if let Some(th) = tools::extract_json_str(&payload, "name")
                                    .and_then(|n| desktop::WallpaperTheme::parse(&n))
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.theme = th;
                                    s.notify();
                                }
                            }
                            "context_menu" => {
                                let x = tools::extract_json_u64(&payload, "x").unwrap_or(180) as f32;
                                let y = tools::extract_json_u64(&payload, "y").unwrap_or(140) as f32;
                                let mut s = shared.borrow_mut();
                                s.desktop.open_context_menu(x, y);
                                s.notify();
                            }
                            "launcher" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.launcher_open = !s.desktop.launcher_open;
                                s.desktop.power_menu_open = false;
                                s.desktop.context_menu = None;
                                s.notify();
                            }
                            "power_menu" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.power_menu_open = !s.desktop.power_menu_open;
                                s.desktop.launcher_open = false;
                                s.desktop.context_menu = None;
                                s.notify();
                            }
                            "kiwix_search" => {
                                let q = tools::extract_json_str(&payload, "query").unwrap_or_default();
                                let arch = tools::extract_json_str(&payload, "archive");
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.open_or_focus(desktop::AppId::Kiwix);
                                    if let Some(a) = arch {
                                        s.kiwix.selected_archive = a;
                                    }
                                    s.kiwix.query = q;
                                    s.actions.push(UiAction::KiwixSearch);
                                    s.notify();
                                }
                            }
                            "kiwix_open" => {
                                let arch = tools::extract_json_str(&payload, "archive").unwrap_or_default();
                                let path = tools::extract_json_str(&payload, "path").unwrap_or_default();
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.open_or_focus(desktop::AppId::Kiwix);
                                    s.actions.push(UiAction::KiwixOpen {
                                        archive: arch,
                                        path,
                                        offset: 0,
                                    });
                                    s.notify();
                                }
                            }
                            "terminal" => {
                                let cmd = tools::extract_json_str(&payload, "cmd").unwrap_or_default();
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Terminal);
                                s.actions.push(UiAction::TerminalExec(cmd));
                                s.notify();
                            }
                            "files_cd" => {
                                let path = tools::extract_json_str(&payload, "path").unwrap_or_else(|| String::from("vol0:/"));
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Files);
                                s.actions.push(UiAction::FilesNavigate(path));
                                s.notify();
                            }
                            "editor_open" => {
                                let name = tools::extract_json_str(&payload, "name")
                                    .unwrap_or_else(|| String::from("scratch.cs"));
                                let code = tools::extract_json_str(&payload, "code").unwrap_or_default();
                                let is_asm = payload.contains("\"asm\":true")
                                    || payload.contains("\"asm\": true")
                                    || name.ends_with(".asm")
                                    || name.ends_with(".s");
                                let mut s = shared.borrow_mut();
                                s.actions.push(UiAction::OpenSnippetInEditor { name, code, is_asm });
                                s.notify();
                            }
                            "editor_save" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Editor);
                                s.actions.push(UiAction::EditorSave);
                                s.notify();
                            }
                            "editor_run" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Editor);
                                s.actions.push(UiAction::EditorRun);
                                s.notify();
                            }
                            "rtx_aurora" => {
                                let frame = tools::extract_json_u64(&payload, "frame").unwrap_or(24) as u32;
                                let _ = nvgpu_ui::render_aurora_frame(frame, true);
                                let body = desktop::format_desktop_state_json(&shared.borrow().desktop);
                                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                                continue;
                            }
                            "repaint" => {
                                repaint_full_cranpose(&mut ui, &mut hw_fb, &mut rgba_scratch, false);
                                let body = desktop::format_desktop_state_json(&shared.borrow().desktop);
                                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                                continue;
                            }
                            _ => {}
                        }
                        input_triggered_render = true;
                    }
                    let body = desktop::format_desktop_state_json(&shared.borrow().desktop);
                    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                }
            }
        }

        // Dispatch incoming bare-metal OpenAI HTTP API request when LLM is idle
        if active_api.is_none()
            && session.as_ref().is_some_and(|s| !s.is_busy())
            && let Some((conn_idx, req)) = net::take_pending_api_prompt()
        {
            if let Some(sess) = session.as_mut() {
                let (default_think, default_max) = {
                    let s = shared.borrow();
                    (s.thinking, s.max_gen_tokens)
                };
                let max_tok = req.max_tokens.unwrap_or(default_max).clamp(1, 4096);
                let (prompt_tokens, cached_tokens) =
                    sess.start_openai_chat(&req, default_think, max_tok);
                let preview = req
                    .messages
                    .iter()
                    .rev()
                    .find(|m| !m.content.is_empty())
                    .map(|m| m.content.clone())
                    .unwrap_or_default();
                {
                    let mut s = shared.borrow_mut();
                    if req.clear {
                        s.messages.clear();
                    }
                    s.desktop.open_or_focus(desktop::AppId::Chat);
                    s.messages.push(ChatMessage {
                        is_user: true,
                        text: preview,
                        meta: String::new(),
                    });
                    s.messages.push(ChatMessage {
                        is_user: false,
                        text: String::new(),
                        meta: String::from("prefilling..."),
                    });
                    s.phase = sess.phase();
                    s.perf = sess.metrics;
                    s.request_scroll_to_bottom(true);
                    s.notify();
                }
                api_req_seq = api_req_seq.wrapping_add(1);
                let req_id = format!("chatcmpl-cranos-{}", api_req_seq);
                let rtc = power::rtc_utc();
                let created = openai::rtc_to_unix_secs(
                    rtc.year,
                    rtc.month,
                    rtc.day,
                    rtc.hour,
                    rtc.minute,
                    rtc.second,
                );
                let model = String::from(sess.model_name());
                let external_tools = matches!(req.tool_mode, openai::ToolMode::External { .. });
                let stream_ok = if req.stream {
                    if net::begin_api_sse(conn_idx) {
                        let role_ev = openai::format_sse_role_chunk(&req_id, created, &model);
                        net::push_api_sse_chunk(conn_idx, role_ev.as_bytes());
                        true
                    } else {
                        false
                    }
                } else {
                    true
                };
                if stream_ok {
                    active_api = Some(ActiveApiStream {
                        conn_idx,
                        req_id,
                        req_seq: api_req_seq,
                        created,
                        model,
                        stream: req.stream,
                        include_usage: req.include_usage,
                        external_tools,
                        stop: req.stop,
                        prompt_tokens,
                        cached_tokens,
                        raw_text: String::new(),
                        emitted_bytes: 0,
                        tool_calls: Vec::new(),
                        sent_tc_count: 0,
                    });
                } else {
                    sess.stop();
                }
            }
        }

        // Refresh UI network summary and enforce optional unattended ESP watchdog
        let now_net = cpu::now_nanos();
        if now_net.saturating_sub(last_net_check_ns) >= 1_000_000_000 {
            last_net_check_ns = now_net;
            if watchdog_secs > 0 {
                watchdog_activity_ns = watchdog_activity_ns.max(net::last_remote_activity_ns());
                if session.as_ref().is_some_and(LlmSession::is_busy) {
                    watchdog_activity_ns = now_net;
                }
                let elapsed_s = (now_net.saturating_sub(watchdog_activity_ns) / 1_000_000_000) as u32;
                let left = watchdog_secs.saturating_sub(elapsed_s);
                net::set_watchdog_left_s(left);
                if left == 0 {
                    kprintln!(
                        "[watchdog] {}s unattended timeout expired -> rebooting to default OS",
                        watchdog_secs
                    );
                    hda::stop();
                    power::restore_auto_fans();
                    cpu::reboot();
                }
            }
            let cur_net = net::summary_line();
            let mut s = shared.borrow_mut();
            if s.sys.net_summary != cur_net {
                s.sys.net_summary = cur_net;
                s.notify();
            }
        }

        // Detect hot-plugged / unplugged USB HID devices and show cursor immediately.
        let cur_usb_hids = xhci::hid_device_count();
        if cur_usb_hids != last_usb_hids {
            if cur_usb_hids > last_usb_hids {
                cursor_moved = true;
                hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
            }
            last_usb_hids = cur_usb_hids;
            let mut s = shared.borrow_mut();
            s.usb_hid_count = cur_usb_hids;
            s.sys.input_summary = format!(
                "{} xHCI ctrl / {} USB HID + PS/2",
                xhci::controller_count(),
                cur_usb_hids
            );
            s.notify();
        }

        // 1. Process hardware input events (USB xHCI, PS/2, COM1 serial)
        let mut pointer_dirty = false;
        while let Some(ev) = input::pop() {
            watchdog_activity_ns = cpu::now_nanos();
            #[cfg(feature = "desktop-demo")]
            if let Some(ref mut d_ui) = demo_ui {
                match ev {
                    InputEvent::MouseMove { dx, dy } => {
                        cursor_x =
                            (cursor_x + dx as f32).clamp(0.0, (boot_info.fb.width - 1) as f32);
                        cursor_y =
                            (cursor_y + dy as f32).clamp(0.0, (boot_info.fb.height - 1) as f32);
                        cursor_moved = true;
                        d_ui.mouse_move(cursor_x / ui_scale, cursor_y / ui_scale);
                        input_triggered_render = true;
                    }
                    InputEvent::MouseAbs { x, y } => {
                        cursor_x = ((x as f32) / 32767.0) * (boot_info.fb.width - 1) as f32;
                        cursor_y = ((y as f32) / 32767.0) * (boot_info.fb.height - 1) as f32;
                        cursor_moved = true;
                        d_ui.mouse_move(cursor_x / ui_scale, cursor_y / ui_scale);
                        input_triggered_render = true;
                    }
                    InputEvent::MouseButton { button, pressed } => {
                        let btn = match button {
                            0 => PointerButton::Primary,
                            1 => PointerButton::Secondary,
                            _ => PointerButton::Middle,
                        };
                        cursor_moved = true;
                        d_ui.mouse_move(cursor_x / ui_scale, cursor_y / ui_scale);
                        d_ui.mouse_button(btn, pressed);
                        input_triggered_render = true;
                    }
                    InputEvent::MouseWheel { delta } => {
                        d_ui.mouse_scroll(0.0, (delta as f32) * 48.0);
                        input_triggered_render = true;
                    }
                    InputEvent::KeyDown {
                        key: KeyCode::Escape,
                        ..
                    }
                    | InputEvent::KeyDown {
                        key: KeyCode::F10,
                        shift: true,
                        ..
                    } => {
                        close_demo_session(
                            &mut demo_ui,
                            &mut ui,
                            &mut hw_fb,
                            &mut rgba_scratch,
                            cursor_moved,
                        );
                    }
                    InputEvent::KeyDown {
                        key,
                        shift,
                        ctrl,
                        alt,
                    } => {
                        if d_ui.dispatch_key(key, shift, ctrl, alt) {
                            input_triggered_render = true;
                        }
                    }
                    _ => {}
                }
                continue;
            }
            match ev {
                InputEvent::MouseMove { dx, dy } => {
                    cursor_x = (cursor_x + dx as f32).clamp(0.0, (boot_info.fb.width - 1) as f32);
                    cursor_y = (cursor_y + dy as f32).clamp(0.0, (boot_info.fb.height - 1) as f32);
                    cursor_moved = true;
                    pointer_dirty = true;
                }
                InputEvent::MouseAbs { x, y } => {
                    cursor_x = ((x as f32) / 32767.0) * (boot_info.fb.width - 1) as f32;
                    cursor_y = ((y as f32) / 32767.0) * (boot_info.fb.height - 1) as f32;
                    cursor_moved = true;
                    pointer_dirty = true;
                }
                InputEvent::MouseButton { button, pressed } => {
                    cursor_moved = true;
                    input_triggered_render = true;
                    let btn = match button {
                        0 => PointerButton::Primary,
                        1 => PointerButton::Secondary,
                        _ => continue,
                    };
                    let lx = cursor_x / ui_scale;
                    let ly = cursor_y / ui_scale;
                    if pointer_dirty {
                        if shared.borrow_mut().desktop.handle_pointer_move(lx, ly) {
                            shared.borrow_mut().notify();
                        }
                        pointer_dirty = false;
                    }
                    ui.mouse_move(lx, ly);
                    if pressed {
                        if btn == PointerButton::Primary {
                            let res = shared.borrow_mut().desktop.handle_pointer_down(
                                lx,
                                ly,
                                cpu::now_nanos(),
                            );
                            match res {
                                desktop::PointerDownResult::Captured => {
                                    shared.borrow_mut().notify();
                                }
                                desktop::PointerDownResult::RaisedPassThrough => {
                                    shared.borrow_mut().notify();
                                    render_cranpose_frame(
                                        &mut ui,
                                        &mut hw_fb,
                                        &mut dirty,
                                        &mut rgba_scratch,
                                        cursor_moved,
                                    );
                                    ui.mouse_move(lx, ly);
                                    ui.mouse_button_pressed(btn);
                                }
                                desktop::PointerDownResult::PassThrough => {
                                    ui.mouse_button_pressed(btn);
                                }
                            }
                        } else if btn == PointerButton::Secondary {
                            if shared.borrow_mut().desktop.handle_secondary_down(lx, ly) {
                                shared.borrow_mut().notify();
                            } else {
                                ui.mouse_button_pressed(btn);
                            }
                        } else {
                            ui.mouse_button_pressed(btn);
                        }
                    } else {
                        let drag_end = if btn == PointerButton::Primary {
                            shared.borrow_mut().desktop.handle_pointer_up()
                        } else {
                            None
                        };
                        if let Some(snapped) = drag_end {
                            let mut s = shared.borrow_mut();
                            if let Some(zone) = snapped {
                                s.desktop.show_toast(
                                    format!("Snapped: {}", zone.label()),
                                    cpu::now_nanos(),
                                );
                            }
                            s.notify();
                        } else {
                            ui.mouse_button_released(btn);
                        }
                    }
                }
                InputEvent::MouseWheel { delta } => {
                    input_triggered_render = true;
                    let dy = (delta as f32) * 48.0;
                    let lx = cursor_x / ui_scale;
                    let ly = cursor_y / ui_scale;
                    let consumed = ui.mouse_scroll(0.0, dy);
                    if !consumed {
                        let target = shared.borrow().desktop.window_at(lx, ly).map(|(id, _)| id);
                        let mut s = shared.borrow_mut();
                        if let Some(id) = target {
                            s.scroll_app_by(id, -dy);
                        } else {
                            s.scroll_by(-dy);
                        }
                    } else if let Some(st) = shared.borrow().win_scrolls[desktop::AppId::Chat.index()] {
                        let max = st.max_value();
                        let val = st.value_non_reactive();
                        shared.borrow_mut().pin_to_bottom = (max - val) <= 36.0;
                    }
                }
                InputEvent::KeyDown { key, ctrl, alt, .. } => {
                    input_triggered_render = true;
                    let (in_chooser, in_triage, active_input) = {
                        let s = shared.borrow();
                        (
                            s.desktop.is_focused(desktop::AppId::Models),
                            s.desktop.is_focused(desktop::AppId::Triage),
                            s.desktop.active_input,
                        )
                    };
                    match key {
                        KeyCode::Delete if ctrl && alt => {
                            shared.borrow_mut().actions.push(UiAction::Reboot);
                        }
                        KeyCode::F10 => {
                            shared.borrow_mut().actions.push(UiAction::Reboot);
                        }
                        KeyCode::F9 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleTriage);
                        }
                        KeyCode::F5 => {
                            shared
                                .borrow_mut()
                                .actions
                                .push(UiAction::CyclePowerProfile);
                        }
                        KeyCode::F7 => {
                            let mut s = shared.borrow_mut();
                            if s.desktop.is_focused(desktop::AppId::Models) && s.sys.has_model {
                                s.actions.push(UiAction::CloseModelChooser);
                            } else {
                                s.actions.push(UiAction::OpenModelChooser);
                            }
                        }
                        KeyCode::F8 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleRing0);
                        }
                        KeyCode::PageUp => {
                            shared.borrow_mut().scroll_by(-260.0);
                        }
                        KeyCode::PageDown => {
                            shared.borrow_mut().scroll_by(260.0);
                        }
                        KeyCode::Escape if shared.borrow().desktop.launcher_open || shared.borrow().desktop.power_menu_open => {
                            let mut s = shared.borrow_mut();
                            s.desktop.close_popovers();
                            s.notify();
                        }
                        KeyCode::Up if in_triage => {
                            shared.borrow_mut().scroll_by(-90.0);
                        }
                        KeyCode::Down if in_triage => {
                            shared.borrow_mut().scroll_by(90.0);
                        }
                        KeyCode::Home if in_triage => {
                            shared.borrow_mut().scroll_to_top();
                        }
                        KeyCode::End if in_triage => {
                            shared.borrow_mut().scroll_app_to_end(desktop::AppId::Triage);
                        }
                        KeyCode::Escape if in_triage => {
                            shared.borrow_mut().actions.push(UiAction::ToggleTriage);
                        }
                        KeyCode::Char('r' | 'R') if in_triage && !ctrl && !alt => {
                            shared.borrow_mut().actions.push(UiAction::RefreshTriage);
                        }
                        _ if in_triage => {}
                        KeyCode::Char(c @ '1'..='9') if in_chooser && !ctrl && !alt => {
                            let idx = (c as usize) - ('1' as usize);
                            let mut s = shared.borrow_mut();
                            if idx < s.discovered_models.len() {
                                s.actions.push(UiAction::LoadModel(idx));
                            }
                        }
                        KeyCode::Char('r' | 'R') if in_chooser && !ctrl && !alt => {
                            shared.borrow_mut().actions.push(UiAction::RescanModels);
                        }
                        KeyCode::Escape if in_chooser => {
                            let mut s = shared.borrow_mut();
                            if s.sys.has_model {
                                s.actions.push(UiAction::CloseModelChooser);
                            }
                        }
                        _ if in_chooser => {}
                        KeyCode::Char(c) if ctrl && (c == 'c' || c == 'C') => {
                            shared.borrow_mut().actions.push(UiAction::StopGeneration);
                        }
                        KeyCode::Char(c) if ctrl && (c == 'l' || c == 'L') => {
                            if active_input == desktop::InputTarget::TerminalCmd {
                                shared.borrow_mut().actions.push(UiAction::TerminalExec(String::from("clear")));
                            } else {
                                shared.borrow_mut().actions.push(UiAction::ClearChat);
                            }
                        }
                        KeyCode::Up => {
                            if active_input == desktop::InputTarget::EditorBody {
                                let mut s = shared.borrow_mut();
                                s.editor.move_up();
                                s.caret_visible = true;
                                s.notify();
                            } else {
                                shared.borrow_mut().scroll_by(-90.0);
                            }
                        }
                        KeyCode::Down => {
                            if active_input == desktop::InputTarget::EditorBody {
                                let mut s = shared.borrow_mut();
                                s.editor.move_down();
                                s.caret_visible = true;
                                s.notify();
                            } else {
                                shared.borrow_mut().scroll_by(90.0);
                            }
                        }
                        KeyCode::Tab if active_input == desktop::InputTarget::EditorBody => {
                            let mut s = shared.borrow_mut();
                            s.editor.tab();
                            s.caret_visible = true;
                            s.notify();
                        }
                        KeyCode::Home => {
                            shared.borrow_mut().scroll_to_top();
                        }
                        KeyCode::End => {
                            if let Some(fid) = shared.borrow().desktop.focused() {
                                shared.borrow_mut().scroll_app_to_end(fid);
                            }
                        }
                        KeyCode::Char(c) => {
                            let mut s = shared.borrow_mut();
                            if active_input == desktop::InputTarget::EditorBody {
                                s.editor.push_char(c);
                                s.caret_visible = true;
                                s.notify();
                            } else {
                                let buf = match active_input {
                                    desktop::InputTarget::ChatDraft => Some(&mut s.draft),
                                    desktop::InputTarget::KiwixQuery => Some(&mut s.kiwix.query),
                                    desktop::InputTarget::FilesSearch => Some(&mut s.files.search_query),
                                    desktop::InputTarget::EditorName => Some(&mut s.editor.filename),
                                    desktop::InputTarget::WebQuery => Some(&mut s.web.query),
                                    desktop::InputTarget::TerminalCmd => Some(&mut s.terminal.input),
                                    desktop::InputTarget::EditorBody | desktop::InputTarget::None => None,
                                };
                                if let Some(b) = buf
                                    && b.len() < 512
                                {
                                    b.push(c);
                                    s.caret_visible = true;
                                    s.notify();
                                }
                            }
                        }
                        KeyCode::Backspace => {
                            let mut s = shared.borrow_mut();
                            if active_input == desktop::InputTarget::EditorBody {
                                if s.editor.backspace() {
                                    s.caret_visible = true;
                                    s.notify();
                                }
                            } else {
                                let buf = match active_input {
                                    desktop::InputTarget::ChatDraft => Some(&mut s.draft),
                                    desktop::InputTarget::KiwixQuery => Some(&mut s.kiwix.query),
                                    desktop::InputTarget::FilesSearch => Some(&mut s.files.search_query),
                                    desktop::InputTarget::EditorName => Some(&mut s.editor.filename),
                                    desktop::InputTarget::WebQuery => Some(&mut s.web.query),
                                    desktop::InputTarget::TerminalCmd => Some(&mut s.terminal.input),
                                    desktop::InputTarget::EditorBody | desktop::InputTarget::None => None,
                                };
                                if let Some(b) = buf
                                    && b.pop().is_some()
                                {
                                    s.caret_visible = true;
                                    s.notify();
                                }
                            }
                        }
                        KeyCode::Enter => match active_input {
                            desktop::InputTarget::ChatDraft => {
                                let draft = shared.borrow().draft.clone();
                                if !draft.trim().is_empty() {
                                    shared.borrow_mut().actions.push(UiAction::SendPrompt(draft));
                                }
                            }
                            desktop::InputTarget::KiwixQuery => {
                                shared.borrow_mut().actions.push(UiAction::KiwixSearch);
                            }
                            desktop::InputTarget::FilesSearch => {
                                shared.borrow_mut().actions.push(UiAction::FilesQuery);
                            }
                            desktop::InputTarget::EditorBody => {
                                let mut s = shared.borrow_mut();
                                s.editor.newline();
                                s.caret_visible = true;
                                s.notify();
                            }
                            desktop::InputTarget::EditorName => {
                                shared.borrow_mut().actions.push(UiAction::EditorSave);
                            }
                            desktop::InputTarget::WebQuery => {
                                shared.borrow_mut().actions.push(UiAction::WebGo);
                            }
                            desktop::InputTarget::TerminalCmd => {
                                let cmd = shared.borrow().terminal.input.clone();
                                if !cmd.trim().is_empty() {
                                    shared.borrow_mut().actions.push(UiAction::TerminalExec(cmd));
                                }
                            }
                            desktop::InputTarget::None => {}
                        },
                        KeyCode::Escape => {
                            shared.borrow_mut().actions.push(UiAction::StopGeneration);
                        }
                        KeyCode::F1 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleThinking);
                        }
                        KeyCode::F2 => {
                            shared.borrow_mut().actions.push(UiAction::RunBenchmark);
                        }
                        KeyCode::F3 => {
                            shared.borrow_mut().actions.push(UiAction::ClearChat);
                        }
                        KeyCode::F4 => {
                            shared.borrow_mut().actions.push(UiAction::CycleLoopCd);
                        }
                        KeyCode::F6 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleTools);
                        }
                        _ => {}
                    }
                }
                InputEvent::KeyUp { .. } => {}
            }
        }
        // Coalesce cursor draw and active window drag/resize once per event batch.
        let _ = input::take_live_pointer_delta();
        if pointer_dirty {
            let lx = cursor_x / ui_scale;
            let ly = cursor_y / ui_scale;
            if shared.borrow_mut().desktop.handle_pointer_move(lx, ly) {
                shared.borrow_mut().notify();
                input_triggered_render = true;
            } else {
                ui.mouse_move(lx, ly);
            }
        }
        fb::sync_live_cursor(cursor_x as u32, cursor_y as u32);
        if cursor_moved || fb::is_live_cursor_active() {
            cursor_moved = true;
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            let demo_is_gpu = demo_ui.as_ref().is_some_and(demo_host::DemoSession::is_gpu);
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            let demo_is_gpu = false;
            if demo_is_gpu {
                #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
                hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, false);
            } else {
                hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
            }
        }

        // 2. Drain UI actions queued by Cranpose button clicks or keyboard shortcuts
        let pending_actions: Vec<UiAction> = core::mem::take(&mut shared.borrow_mut().actions);
        let mut need_full_repaint = false;
        let mut hold_static_canvas = false;
        for action in pending_actions {
            input_triggered_render = true;
            match action {
                UiAction::RunRamScript(path) => {
                    if let Some(src) = cranscript::ram_read(&path) {
                        match cranscript::run_script(&src, None) {
                            Ok(r) => {
                                kprintln!("[ram-app] {} -> {} ({}us)", path, r.return_val, r.elapsed_us);
                                if r.drew_canvas {
                                    need_full_repaint = true;
                                    hold_static_canvas = !r.interactive_canvas;
                                }
                            }
                            Err(e) => {
                                kprintln!("[ram-app] {} error: {}", path, e.message);
                                if e.drew_canvas {
                                    need_full_repaint = true;
                                    hold_static_canvas = false;
                                }
                            }
                        }
                    }
                }
                UiAction::SendPrompt(text) => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) {
                        shared.borrow_mut().desktop.open_or_focus(desktop::AppId::Chat);
                        let max_tok = shared.borrow().max_gen_tokens;
                        start_prompt(&shared, &mut session, text, false, false, max_tok);
                    }
                }
                UiAction::SetPowerProfile(name) => {
                    let prof = match name {
                        "Quiet" => power::PowerProfile::Quiet,
                        "Turbo" => power::PowerProfile::Turbo,
                        _ => power::PowerProfile::Auto,
                    };
                    power::set_profile(prof);
                    let mut s = shared.borrow_mut();
                    s.power_label = String::from(prof.label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                UiAction::StopGeneration => {
                    if let Some(sess) = session.as_mut() {
                        sess.stop();
                        let mut s = shared.borrow_mut();
                        s.phase = SessionPhase::Idle;
                        s.notify();
                    }
                }
                UiAction::ToggleThinking => {
                    let mut s = shared.borrow_mut();
                    s.thinking = !s.thinking;
                    s.notify();
                }
                UiAction::ToggleTools => {
                    let mut s = shared.borrow_mut();
                    if s.sys.has_tools {
                        s.tools_enabled = !s.tools_enabled;
                        s.notify();
                    }
                }
                UiAction::CycleLoopCd => {
                    if let Some(sess) = session.as_mut()
                        && sess.is_looped()
                    {
                        let mode = sess.cycle_loopcd_mode();
                        kprintln!("[llm] LoopCD mode -> {}", mode.label());
                        let mut s = shared.borrow_mut();
                        s.loopcd_label = mode.label();
                        s.notify();
                    }
                }
                UiAction::CyclePowerProfile => {
                    let prof = power::cycle_profile();
                    power::tick(session.as_ref().is_some_and(LlmSession::is_busy));
                    kprintln!("[power] Profile -> {}", prof.label());
                    let mut s = shared.borrow_mut();
                    s.power_label = String::from(prof.label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                UiAction::ToggleRing0 => {
                    let unlocked = ring0::toggle_write_unlock();
                    let mut s = shared.borrow_mut();
                    s.ring0_unlocked = unlocked;
                    s.notify();
                }
                UiAction::RunBenchmark => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) {
                        start_prompt(
                            &shared,
                            &mut session,
                            String::from(
                                "What is 2 + 2, and why is bare-metal OS programming in Rust fast?",
                            ),
                            false,
                            true,
                            48,
                        );
                    }
                }
                UiAction::ClearChat => {
                    if let Some(sess) = session.as_mut() {
                        sess.clear_context();
                    }
                    let mut s = shared.borrow_mut();
                    s.messages.clear();
                    s.phase = SessionPhase::Idle;
                    s.perf.kv_pos = 0;
                    s.scroll_to_top();
                    s.pin_to_bottom = true;
                    s.notify();
                }
                UiAction::OpenModelChooser => {
                    let mut s = shared.borrow_mut();
                    s.desktop.open_or_focus(desktop::AppId::Models);
                    s.load_error = None;
                    s.scroll_app_to_top(desktop::AppId::Models);
                    s.notify();
                }
                UiAction::CloseModelChooser => {
                    let mut s = shared.borrow_mut();
                    if s.sys.has_model {
                        s.desktop.close(desktop::AppId::Models);
                        s.load_error = None;
                        s.notify();
                    }
                }
                UiAction::GpuInit => {
                    gpu_user_unloaded = false;
                    init_gpu_and_update_ui(
                        &shared,
                        &mut ui,
                        &mut hw_fb,
                        &mut dirty,
                        &mut rgba_scratch,
                        cursor_moved,
                        true,
                    );
                }
                UiAction::GpuUnload => {
                    gpu_user_unloaded = true;
                    if session.is_some() {
                        session = None;
                        mem::release_model_arena();
                        vram_arbiter::set_llm_loaded(false);
                        net::set_active_model_name("");
                    }
                    let _ = nvgpu::unload_gsp();
                    let mut s = shared.borrow_mut();
                    apply_session_summary(&mut s.sys, None);
                    s.active_model_idx = None;
                    s.gpu_ready = nvgpu::is_ready();
                    s.gpu_status = String::from("CPU mode");
                    s.notify();
                }
                UiAction::RtxAuroraDemo => {
                    let msg = nvgpu_ui::run_aurora_demo();
                    need_full_repaint = true;
                    let mut s = shared.borrow_mut();
                    s.desktop.power_menu_open = false;
                    s.desktop.show_toast(msg.clone(), cpu::now_nanos());
                    s.terminal.push(2, msg);
                    s.notify();
                }
                UiAction::RescanModels => {
                    let refreshed = ext4::discover_models();
                    let mut s = shared.borrow_mut();
                    s.discovered_models = refreshed;
                    s.load_error = None;
                    s.notify();
                }
                #[cfg(feature = "desktop-demo")]
                UiAction::OpenDemo { tab, gpu } => {
                    if gpu && !gpu_user_unloaded && nvgpu::has_supported_gpu() && !nvgpu::is_ready()
                    {
                        init_gpu_and_update_ui(
                            &shared,
                            &mut ui,
                            &mut hw_fb,
                            &mut dirty,
                            &mut rgba_scratch,
                            cursor_moved,
                            false,
                        );
                    }
                    let gpu_free = nvgpu_exec::is_compute_ready()
                        && vram_arbiter::mode() == vram_arbiter::VramPoolMode::DesktopOnly;
                    let want_gpu = gpu && gpu_free;
                    let opened = open_demo_session(
                        boot_info.fb.width,
                        boot_info.fb.height,
                        ui_scale,
                        tab.as_deref(),
                        want_gpu,
                        &mut hw_fb,
                        &mut rgba_scratch,
                        cursor_x,
                        cursor_y,
                        cursor_moved,
                    )
                    .or_else(|err| {
                        kprintln!("[demo] GPU open failed ({}); falling back to CPU", err);
                        open_demo_session(
                            boot_info.fb.width,
                            boot_info.fb.height,
                            ui_scale,
                            tab.as_deref(),
                            false,
                            &mut hw_fb,
                            &mut rgba_scratch,
                            cursor_x,
                            cursor_y,
                            cursor_moved,
                        )
                    });
                    match opened {
                        Ok(sess) => {
                            let msg = if sess.is_gpu() {
                                String::from("Cranpose Demo on RTX GPU (Esc to exit)")
                            } else if gpu && nvgpu_exec::is_compute_ready() {
                                String::from("Cranpose Demo on CPU (unload LLM for RTX GPU, Esc exits)")
                            } else {
                                String::from("Cranpose Demo on CPU (Esc to exit)")
                            };
                            kprintln!("[demo] {}", msg);
                            demo_ui = Some(sess);
                            shared.borrow_mut().desktop.show_toast(msg, cpu::now_nanos());
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(format!("Demo failed: {}", err), cpu::now_nanos());
                            s.notify();
                        }
                    }
                }
                UiAction::LoadModel(idx) => {
                    if !gpu_user_unloaded && nvgpu::has_supported_gpu() && !nvgpu::is_ready() {
                        init_gpu_and_update_ui(
                            &shared,
                            &mut ui,
                            &mut hw_fb,
                            &mut dirty,
                            &mut rgba_scratch,
                            cursor_moved,
                            false,
                        );
                    }
                    if let Some(sess) = session.as_mut()
                        && sess.is_busy()
                    {
                        sess.stop();
                    }
                    let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                    load_discovered_model(
                        idx,
                        load_ctx,
                        &shared,
                        &mut session,
                        &mut ui,
                        &mut hw_fb,
                        &mut dirty,
                        &mut rgba_scratch,
                        cursor_moved,
                    );
                }
                UiAction::UnloadModel => {
                    if session.is_some() {
                        session = None;
                        mem::release_model_arena();
                        vram_arbiter::set_llm_loaded(false);
                        net::set_active_model_name("");
                        kprintln!("[llm] Unloaded active model and released Model Arena");
                    }
                    let mut s = shared.borrow_mut();
                    apply_session_summary(&mut s.sys, None);
                    s.active_model_idx = None;
                    s.messages.clear();
                    s.draft.clear();
                    s.perf = PerfMetrics::default();
                    s.phase = SessionPhase::Idle;
                    s.desktop.open_or_focus(desktop::AppId::Models);
                    s.notify();
                }
                UiAction::ToggleTriage => {
                    let opening = !shared.borrow().desktop.is_visible(desktop::AppId::Triage);
                    if opening {
                        let rep = forensics::triage_report();
                        let mut s = shared.borrow_mut();
                        s.triage_report = rep;
                        s.desktop.open_or_focus(desktop::AppId::Triage);
                        s.scroll_app_to_top(desktop::AppId::Triage);
                        s.notify();
                    } else {
                        let mut s = shared.borrow_mut();
                        s.desktop.close(desktop::AppId::Triage);
                        s.notify();
                    }
                }
                UiAction::RefreshTriage => {
                    let rep = forensics::triage_report();
                    let mut s = shared.borrow_mut();
                    s.triage_report = rep;
                    s.scroll_app_to_top(desktop::AppId::Triage);
                    s.notify();
                }
                UiAction::DiagnoseTriageWithLlm => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) && session.is_some() {
                        let report = {
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Chat);
                            s.notify();
                            if s.triage_report.is_empty() {
                                forensics::triage_report()
                            } else {
                                s.triage_report.clone()
                            }
                        };
                        let excerpt: String = report.chars().take(2400).collect();
                        let prompt = format!(
                            "Diagnose this live bare-metal hardware triage report. Highlight any critical hardware faults, explain the likely root causes, and list concrete rescue steps:\n\n{}",
                            excerpt
                        );
                        let max_tok = shared.borrow().max_gen_tokens;
                        start_prompt(&shared, &mut session, prompt, true, false, max_tok);
                    }
                }
                UiAction::WinOpen(id) => {
                    if id == desktop::AppId::Triage && shared.borrow().triage_report.is_empty() {
                        shared.borrow_mut().triage_report = forensics::triage_report();
                    }
                    let mut s = shared.borrow_mut();
                    s.desktop.open_or_focus(id);
                    s.notify();
                }
                UiAction::WinDockClick(id) => {
                    if id == desktop::AppId::Triage && shared.borrow().triage_report.is_empty() {
                        shared.borrow_mut().triage_report = forensics::triage_report();
                    }
                    let mut s = shared.borrow_mut();
                    s.desktop.dock_click(id);
                    s.notify();
                }
                UiAction::WinClose(id) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.close(id);
                    s.notify();
                }
                UiAction::WinMinimize(id) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.minimize(id);
                    s.notify();
                }
                UiAction::WinMaximize(id) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.toggle_maximize(id);
                    s.notify();
                }
                UiAction::WinMinimizeAll => {
                    let mut s = shared.borrow_mut();
                    s.desktop.minimize_all();
                    s.notify();
                }
                UiAction::WinSnap(id, zone) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.snap_window(id, zone);
                    s.desktop.show_toast(
                        format!("Snapped {} ({})", id.dock_label(), zone.label()),
                        cpu::now_nanos(),
                    );
                    s.notify();
                }
                UiAction::SwitchWorkspace(ws) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.switch_workspace(ws);
                    s.notify();
                }
                UiAction::MoveWinWorkspace(id, ws) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.move_to_workspace(id, ws);
                    s.desktop.show_toast(
                        format!("Moved {} to Workspace {}", id.dock_label(), ws + 1),
                        cpu::now_nanos(),
                    );
                    s.notify();
                }
                UiAction::SetTheme(th) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.theme = th;
                    s.desktop.show_toast(
                        format!("Theme: {}", th.label()),
                        cpu::now_nanos(),
                    );
                    s.notify();
                }
                UiAction::ToggleLayout => {
                    let mut s = shared.borrow_mut();
                    s.desktop.toggle_layout();
                    s.notify();
                }
                UiAction::KiwixHistoryBack => {
                    let prev = shared.borrow_mut().kiwix.history.pop();
                    if let Some((arch, path, _)) = prev
                        && let Ok((art, us)) = zim::read_article(&arch, &path, 6000, 0, false)
                    {
                        let mut s = shared.borrow_mut();
                        s.kiwix.selected_archive = art.archive.clone();
                        s.kiwix.article_title = art.title;
                        s.kiwix.article_archive = art.archive;
                        s.kiwix.article_path = art.path;
                        s.kiwix.article_text = art.content;
                        s.kiwix.article_offset = art.offset;
                        s.kiwix.article_total = art.total_chars;
                        s.kiwix.status = format!(
                            "Back in {}.{} ms ({} chars)",
                            us / 1000,
                            (us % 1000) / 100,
                            art.total_chars
                        );
                        s.scroll_app_to_top(desktop::AppId::Kiwix);
                        s.notify();
                    }
                }
                UiAction::KiwixRescan => {
                    let list = zim::discover(true);
                    let mut s = shared.borrow_mut();
                    s.kiwix.status = format!("{} archive(s) found", list.len());
                    s.kiwix.catalog = list;
                    s.notify();
                }
                UiAction::KiwixSearch => {
                    let (q, arch, mode) = {
                        let s = shared.borrow();
                        (
                            s.kiwix.query.clone(),
                            s.kiwix.selected_archive.clone(),
                            s.kiwix.mode.clone(),
                        )
                    };
                    if !q.trim().is_empty() {
                        match zim::search(&q, Some(&arch), Some(&mode), 15) {
                            Ok((hits, used, us)) => {
                                let mut s = shared.borrow_mut();
                                s.kiwix.status = format!(
                                    "{} hit(s) in {}.{} ms ({})",
                                    hits.len(),
                                    us / 1000,
                                    (us % 1000) / 100,
                                    used
                                );
                                s.kiwix.hits = hits;
                                s.kiwix.article_text.clear();
                                s.scroll_app_to_top(desktop::AppId::Kiwix);
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                s.kiwix.status = format!("Error: {}", e);
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::KiwixOpen {
                    archive,
                    path,
                    offset,
                } => match zim::read_article(&archive, &path, 6000, offset, false) {
                    Ok((art, us)) => {
                        let mut s = shared.borrow_mut();
                        if offset == 0
                            && !s.kiwix.article_path.is_empty()
                            && (s.kiwix.article_path != art.path
                                || s.kiwix.article_archive != art.archive)
                        {
                            let pa = s.kiwix.article_archive.clone();
                            let pp = s.kiwix.article_path.clone();
                            let pt = s.kiwix.article_title.clone();
                            if s.kiwix.history.len() >= 24 {
                                s.kiwix.history.remove(0);
                            }
                            s.kiwix.history.push((pa, pp, pt));
                        }
                        s.kiwix.selected_archive = art.archive.clone();
                        s.kiwix.article_title = art.title;
                        s.kiwix.article_archive = art.archive;
                        s.kiwix.article_path = art.path;
                        s.kiwix.article_text = art.content;
                        s.kiwix.article_offset = art.offset;
                        s.kiwix.article_total = art.total_chars;
                        s.kiwix.status = format!(
                            "Loaded in {}.{} ms ({} chars)",
                            us / 1000,
                            (us % 1000) / 100,
                            art.total_chars
                        );
                        s.scroll_app_to_top(desktop::AppId::Kiwix);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.kiwix.status = format!("Read error: {}", e);
                        s.notify();
                    }
                },
                UiAction::FilesNavigate(path) => match desktop::list_any_dir(&path) {
                    Ok(ents) => {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("{} item(s)", ents.len());
                        s.files.current_path = path;
                        s.files.entries = ents;
                        s.scroll_app_to_top(desktop::AppId::Files);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("Error: {}", e);
                        s.notify();
                    }
                },
                UiAction::FilesUp => {
                    let parent = desktop::parent_dir(&shared.borrow().files.current_path);
                    shared.borrow_mut().actions.push(UiAction::FilesNavigate(parent));
                }
                UiAction::FilesOpen(path) => match desktop::read_any_text(&path) {
                    Ok(txt) => {
                        let mut s = shared.borrow_mut();
                        s.files.preview_path = path;
                        s.files.preview_text = txt;
                        if let Some(st) = s.files_preview_scroll {
                            st.scroll_to(0.0);
                        }
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("Open error: {}", e);
                        s.notify();
                    }
                },
                UiAction::FilesBuildIndex(path) => match search_index::build_index(&path, 4000, 64) {
                    Ok(st) => {
                        let mut s = shared.borrow_mut();
                        s.files.index_summary = format!(
                            "{} docs ({} KiB, {} ms)",
                            st.docs,
                            st.bytes / 1024,
                            st.elapsed_ms
                        );
                        s.files.status = format!("Indexed {}", st.root);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("Index error: {}", e);
                        s.notify();
                    }
                },
                UiAction::FilesQuery => {
                    let (q, m) = {
                        let s = shared.borrow();
                        (s.files.search_query.clone(), s.files.search_mode.clone())
                    };
                    if !q.trim().is_empty() {
                        match search_index::query(&q, &m, 20) {
                            Ok((hits, us)) => {
                                let mut s = shared.borrow_mut();
                                s.files.status = format!("{} hit(s) in {} us", hits.len(), us);
                                s.files.search_hits = hits;
                                s.files.preview_text.clear();
                                s.files.preview_path.clear();
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                s.files.status = format!("Search error: {}", e);
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::EditorNew => {
                    let mut s = shared.borrow_mut();
                    let is_asm = s.editor.is_asm;
                    s.editor.load_source(
                        if is_asm { "untitled.asm" } else { "untitled.cs" },
                        if is_asm { "mov rax, 42\nret" } else { "return 42;" },
                        is_asm,
                    );
                    s.editor.ram_files = cranscript::ram_list();
                    s.desktop.open_or_focus(desktop::AppId::Editor);
                    s.notify();
                }
                UiAction::EditorOpen(path) => {
                    if let Some(src) = cranscript::ram_read(&path) {
                        let is_asm = path.ends_with(".asm") || path.ends_with(".s");
                        let mut s = shared.borrow_mut();
                        s.editor.load_source(&path, &src, is_asm);
                        s.editor.dirty = false;
                        s.editor.ram_files = cranscript::ram_list();
                        s.desktop.open_or_focus(desktop::AppId::Editor);
                        s.notify();
                    }
                }
                UiAction::EditorSave => {
                    let (raw_name, src) = {
                        let s = shared.borrow();
                        (s.editor.filename.clone(), s.editor.text())
                    };
                    let clean = raw_name.trim().trim_start_matches("/ram/");
                    let target = if clean.is_empty() {
                        String::from("/ram/scratch.cs")
                    } else {
                        format!("/ram/{}", clean)
                    };
                    match cranscript::ram_hot_reload(&target, &src) {
                        Ok(n) => {
                            let mut s = shared.borrow_mut();
                            s.editor.dirty = false;
                            s.editor.ram_files = cranscript::ram_list();
                            s.editor.output_ok = true;
                            s.editor.last_error.clear();
                            s.editor.status = format!("Reloaded {} ({} B)", target, n);
                            s.desktop.show_toast(
                                format!("Hot-reloaded {} ({} B)", target, n),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                        Err(e) => {
                            let mut s = shared.borrow_mut();
                            s.editor.output = format!(
                                "Atomic reload rejected (prior /ram file kept):\n{}",
                                e
                            );
                            s.editor.last_error = e;
                            s.editor.status = String::from("Reload rejected (prior kept)");
                            s.editor.output_ok = false;
                            s.notify();
                        }
                    }
                }
                UiAction::EditorRun => {
                    let (src, is_asm) = {
                        let s = shared.borrow();
                        (s.editor.text(), s.editor.is_asm)
                    };
                    if is_asm {
                        let joined = sandbox::clean_asm_source(&src);
                        match sandbox::exec_x86_ring3(&joined, 0, 0, 0, 0, 250) {
                            Ok(ok) => {
                                let sc0 = ok
                                    .scratch_nonzero_qwords
                                    .first()
                                    .map(|(i, v)| format!("scratch[{}]={}", i, v))
                                    .unwrap_or_else(|| format!("{} bytes code", ok.code_bytes));
                                let mut s = shared.borrow_mut();
                                s.editor.output = format!(
                                    "Ring-3 W^X+NX OK\nRAX = {} ({:#x})  |  {}\nElapsed: {} ns",
                                    ok.rax, ok.rax, sc0, ok.elapsed_ns
                                );
                                s.editor.output_ok = true;
                                s.editor.last_error.clear();
                                s.editor.status = format!("Ring-3 OK ({} ns)", ok.elapsed_ns);
                                s.notify();
                            }
                            Err(e) => {
                                let msg = format!("{:?}", e);
                                let mut s = shared.borrow_mut();
                                s.editor.output = msg.clone();
                                s.editor.last_error = msg;
                                s.editor.output_ok = false;
                                s.editor.status = String::from("Ring-3 fault/error");
                                s.notify();
                            }
                        }
                    } else {
                        match cranscript::run_script(&src, None) {
                            Ok(r) => {
                                let mut msg = String::new();
                                if !r.output.is_empty() {
                                    msg.push_str(&r.output);
                                    if !msg.ends_with('\n') {
                                        msg.push('\n');
                                    }
                                }
                                msg.push_str(&format!("=> {} ({} us)", r.return_val, r.elapsed_us));
                                let mut s = shared.borrow_mut();
                                s.editor.output = msg;
                                s.editor.output_ok = true;
                                s.editor.last_error.clear();
                                s.editor.status = format!("CranScript OK ({} us)", r.elapsed_us);
                                s.notify();
                                if r.drew_canvas {
                                    need_full_repaint = true;
                                    hold_static_canvas = !r.interactive_canvas;
                                }
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                s.editor.output = e.message.clone();
                                s.editor.last_error = e.message;
                                s.editor.output_ok = false;
                                s.editor.status = String::from("CranScript error");
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::EditorAskAi(fix_mode) => {
                    if session.as_ref().is_some_and(|s| !s.is_busy()) {
                        let (fname, src, is_asm, err, max_tok) = {
                            let s = shared.borrow();
                            (
                                s.editor.filename.clone(),
                                s.editor.text(),
                                s.editor.is_asm,
                                s.editor.last_error.clone(),
                                s.max_gen_tokens,
                            )
                        };
                        let lang = if is_asm { "asm" } else { "cranscript" };
                        let prompt = if fix_mode && !err.is_empty() {
                            format!(
                                "Fix this error in `{}`:\n{}\n\n```{}\n{}\n```",
                                fname, err, lang, src
                            )
                        } else {
                            format!(
                                "Briefly review and suggest one improvement for `{}`:\n\n```{}\n{}\n```",
                                fname, lang, src
                            )
                        };
                        shared.borrow_mut().desktop.open_or_focus(desktop::AppId::Chat);
                        start_prompt(&shared, &mut session, prompt, false, false, max_tok);
                    }
                }
                UiAction::OpenSnippetInEditor { name, code, is_asm } => {
                    let mut s = shared.borrow_mut();
                    s.editor.load_source(&name, &code, is_asm);
                    s.editor.ram_files = cranscript::ram_list();
                    s.desktop.open_or_focus(desktop::AppId::Editor);
                    s.desktop.show_toast(
                        format!("Opened {} in Code Studio", name),
                        cpu::now_nanos(),
                    );
                    s.notify();
                }
                UiAction::RunCodeSnippet { code, is_asm } => {
                    let mut s = shared.borrow_mut();
                    s.editor.load_source(
                        if is_asm { "snippet.asm" } else { "snippet.cs" },
                        &code,
                        is_asm,
                    );
                    s.editor.ram_files = cranscript::ram_list();
                    s.desktop.open_or_focus(desktop::AppId::Editor);
                    s.actions.push(UiAction::EditorRun);
                    s.notify();
                }
                UiAction::WebGo => {
                    let (q, eng) = {
                        let s = shared.borrow();
                        (s.web.query.clone(), s.web.engine.clone())
                    };
                    let qt = q.trim();
                    if qt.starts_with("http://") || qt.starts_with("https://") {
                        shared
                            .borrow_mut()
                            .actions
                            .push(UiAction::WebFetch(String::from(qt)));
                    } else if !qt.is_empty() {
                        let t0 = cpu::now_nanos();
                        match web::web_search(qt, 10, Some(&eng)) {
                            Ok((res, note)) => {
                                let ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
                                let mut s = shared.borrow_mut();
                                s.web.status = format!("{} hit(s) in {} ms ({})", res.len(), ms, note);
                                s.web.results = res;
                                s.web.page_text.clear();
                                s.scroll_app_to_top(desktop::AppId::Web);
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                s.web.status = format!("Error: {}", e);
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::WebFetch(url) => {
                    let t0 = cpu::now_nanos();
                    match web::web_fetch_markdown(&url, 16_000) {
                        Ok((code, final_url, md)) => {
                            let ms = cpu::now_nanos().saturating_sub(t0) / 1_000_000;
                            let mut s = shared.borrow_mut();
                            s.web.status = format!("HTTP {} in {} ms", code, ms);
                            s.web.page_url = final_url;
                            s.web.page_text = md;
                            s.scroll_app_to_top(desktop::AppId::Web);
                            s.notify();
                        }
                        Err(e) => {
                            let mut s = shared.borrow_mut();
                            s.web.status = format!("Fetch error: {}", e);
                            s.notify();
                        }
                    }
                }
                UiAction::TerminalExec(cmd) => {
                    let trimmed = cmd.trim();
                    if trimmed.eq_ignore_ascii_case("clear") {
                        let mut s = shared.borrow_mut();
                        s.terminal.lines.clear();
                        s.terminal.input.clear();
                        s.notify();
                    } else if !trimmed.is_empty() {
                        {
                            let mut s = shared.borrow_mut();
                            s.terminal.push(1, format!("> {}", trimmed));
                            s.terminal.input.clear();
                        }
                        let (kind, out, drew, inter) = desktop::exec_terminal(trimmed);
                        if drew {
                            need_full_repaint = true;
                            hold_static_canvas = !inter;
                        }
                        let mut s = shared.borrow_mut();
                        if !out.is_empty() {
                            s.terminal.push(kind, out);
                        }
                        s.scroll_app_to_end(desktop::AppId::Terminal);
                        s.notify();
                    }
                }
                UiAction::AskAiAbout { title, excerpt } => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) && session.is_some() {
                        shared.borrow_mut().desktop.open_or_focus(desktop::AppId::Chat);
                        let prompt = format!(
                            "Summarize the key points from `{}`:\n\n{}",
                            title, excerpt
                        );
                        let max_tok = shared.borrow().max_gen_tokens;
                        start_prompt(&shared, &mut session, prompt, false, false, max_tok);
                    }
                }
                UiAction::Reboot => {
                    kprintln!("[cranos] Clean teardown and reboot...");
                    if session.take().is_some() {
                        mem::release_model_arena();
                    }
                    cpu::reboot();
                }
            }
        }

        // 3. Cooperative bare-metal LLM inference step across physical P-cores
        let mut force_render = input_triggered_render;
        if let Some(sess) = session.as_mut()
            && sess.is_busy()
        {
            if active_api.is_none() && input::take_live_cancel() {
                sess.stop();
                let mut s = shared.borrow_mut();
                s.phase = SessionPhase::Idle;
                s.notify();
                force_render = true;
            } else if let Some(ref api) = active_api
                && !net::is_api_conn_alive(api.conn_idx)
            {
                sess.stop();
                active_api = None;
            }
        } else {
            input::clear_live_cancel();
        }
        if let Some(sess) = session.as_mut()
            && sess.is_busy()
        {
            vram_arbiter::set_llm_compute_busy(true);
            let mut step = sess.step();
            vram_arbiter::set_llm_compute_busy(false);
            if let Some(ref mut api) = active_api {
                for tc in sess.drain_emitted_tool_calls() {
                    if api.stream {
                        let ev = openai::format_sse_tool_call_chunk(
                            &api.req_id,
                            api.created,
                            &api.model,
                            api.sent_tc_count,
                            &tc,
                        );
                        net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                        api.sent_tc_count += 1;
                    }
                    api.tool_calls.push(tc);
                }
                if let Some(ref piece) = step.piece {
                    api.raw_text.push_str(piece);
                }
                if !api.stop.is_empty() {
                    let mut earliest: Option<usize> = None;
                    for seq in &api.stop {
                        if let Some(p) = api.raw_text.find(seq.as_str()) {
                            earliest = Some(earliest.map_or(p, |cur| cur.min(p)));
                        }
                    }
                    if let Some(cut) = earliest {
                        api.raw_text.truncate(cut);
                        sess.stop_for_sequence();
                        step.finished = true;
                    }
                }
                if api.stream && !step.finished {
                    let max_hold = api
                        .stop
                        .iter()
                        .map(|s| s.len().saturating_sub(1))
                        .max()
                        .unwrap_or(0)
                        .max(if api.external_tools { 12 } else { 0 });
                    let hold_inline = if api.external_tools {
                        api.raw_text[api.emitted_bytes..]
                            .find("<tool_call>")
                            .map(|rel| api.emitted_bytes + rel)
                    } else {
                        None
                    };
                    let mut safe_end = hold_inline
                        .unwrap_or_else(|| api.raw_text.len().saturating_sub(max_hold));
                    while safe_end > api.emitted_bytes && !api.raw_text.is_char_boundary(safe_end) {
                        safe_end -= 1;
                    }
                    if safe_end > api.emitted_bytes {
                        let delta = &api.raw_text[api.emitted_bytes..safe_end];
                        let ev = openai::format_sse_content_chunk(
                            &api.req_id,
                            api.created,
                            &api.model,
                            delta,
                        );
                        net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                        api.emitted_bytes = safe_end;
                    }
                }
            }
            let now = cpu::now_nanos();
            let mut s = shared.borrow_mut();
            s.phase = sess.phase();
            s.perf = sess.metrics;
            if step.power_changed {
                s.power_label = String::from(power::profile().label());
                s.thermal_pill = power::format_header_pill();
            }
            if let Some(lcd) = step.loopcd_changed {
                s.loopcd_label = lcd.label();
            }
            if let Some(rgb) = step.accent_rgb_changed {
                s.accent_rgb = rgb;
                s.notify();
                force_render = true;
            }
            if let Some(mt) = step.max_tokens_changed {
                s.max_gen_tokens = mt;
            }
            #[cfg(feature = "desktop-demo")]
            if let Some((tab, gpu)) = step.open_demo {
                s.actions.push(UiAction::OpenDemo { tab, gpu });
            }
            #[cfg(not(feature = "desktop-demo"))]
            let _ = step.open_demo;
            if step.open_compose_app {
                s.actions.push(UiAction::WinOpen(desktop::AppId::ComposeApp));
                s.notify();
                force_render = true;
            }
            if step.canvas_dirty {
                need_full_repaint = true;
                hold_static_canvas = !step.interactive_canvas;
                s.notify();
                force_render = true;
            }
            if let Some(text) = step.piece {
                kprint!("{}", text);
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    last.text.push_str(&text);
                    last.meta = format!(
                        "{} tok  |  {}.{} tok/s  |  {}.{} GB/s",
                        sess.metrics.tokens_generated,
                        sess.metrics.last_tok_per_sec_x10 / 10,
                        sess.metrics.last_tok_per_sec_x10 % 10,
                        sess.metrics.last_gb_per_sec_x10 / 10,
                        sess.metrics.last_gb_per_sec_x10 % 10,
                    );
                }
                s.request_scroll_to_bottom(false);
            } else if sess.is_hidden_thinking()
                && let Some(last) = s.messages.last_mut()
                && !last.is_user
                && last.text.is_empty()
            {
                last.meta = format!("checking tools... ({} tok)", sess.metrics.tokens_generated);
            }
            if step.finished {
                kprintln!("");
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    last.meta = format!(
                        "{} tok  |  {}.{} tok/s  |  {}.{} GB/s  |  TTFT {}ms",
                        sess.metrics.tokens_generated,
                        sess.metrics.last_tok_per_sec_x10 / 10,
                        sess.metrics.last_tok_per_sec_x10 % 10,
                        sess.metrics.last_gb_per_sec_x10 / 10,
                        sess.metrics.last_gb_per_sec_x10 % 10,
                        sess.metrics.last_ttft_ms
                    );
                    if let Some(mut api) = active_api.take() {
                        for tc in sess.drain_emitted_tool_calls() {
                            api.tool_calls.push(tc);
                        }
                        let usage = openai::UsageStats {
                            prompt_tokens: api.prompt_tokens,
                            cached_tokens: api.cached_tokens,
                            completion_tokens: sess.metrics.tokens_generated,
                        };
                        if api.stream {
                            let tail = &api.raw_text[api.emitted_bytes..];
                            let (vis_tail, extra_calls) = if api.external_tools {
                                openai::extract_inline_tool_calls(
                                    tail,
                                    api.req_seq,
                                    api.tool_calls.len(),
                                )
                            } else {
                                (String::from(tail), Vec::new())
                            };
                            if !vis_tail.is_empty() {
                                let ev = openai::format_sse_content_chunk(
                                    &api.req_id,
                                    api.created,
                                    &api.model,
                                    &vis_tail,
                                );
                                net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                            }
                            api.tool_calls.extend(extra_calls);
                            while api.sent_tc_count < api.tool_calls.len() {
                                let ev = openai::format_sse_tool_call_chunk(
                                    &api.req_id,
                                    api.created,
                                    &api.model,
                                    api.sent_tc_count,
                                    &api.tool_calls[api.sent_tc_count],
                                );
                                net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                                api.sent_tc_count += 1;
                            }
                            let fr = if !api.tool_calls.is_empty() {
                                "tool_calls"
                            } else if sess.ended_by_length() {
                                "length"
                            } else {
                                "stop"
                            };
                            let done_ev = openai::format_sse_done(
                                &api.req_id,
                                api.created,
                                &api.model,
                                fr,
                                api.include_usage.then_some(usage),
                            );
                            net::push_api_sse_chunk(api.conn_idx, done_ev.as_bytes());
                            net::finish_api_sse(api.conn_idx);
                        } else {
                            let (vis, extra_calls) = if api.external_tools {
                                openai::extract_inline_tool_calls(
                                    &api.raw_text,
                                    api.req_seq,
                                    api.tool_calls.len(),
                                )
                            } else {
                                (api.raw_text.clone(), Vec::new())
                            };
                            api.tool_calls.extend(extra_calls);
                            let fr = if !api.tool_calls.is_empty() {
                                "tool_calls"
                            } else if sess.ended_by_length() {
                                "length"
                            } else {
                                "stop"
                            };
                            let body = openai::format_completion_json(
                                &api.req_id,
                                api.created,
                                &api.model,
                                vis.trim_end(),
                                &api.tool_calls,
                                fr,
                                usage,
                            );
                            net::finish_api_json(api.conn_idx, &body);
                        }
                    }
                }
                s.request_scroll_to_bottom(false);
                s.thermal_pill = power::format_header_pill();
                s.notify();
                force_render = true;
            } else if now.saturating_sub(last_stream_render_ns) >= 33_000_000
                || input::has_pending()
            {
                // Cap streaming UI redraws to ~30 Hz (or immediate when live input arrives)
                // while keeping clock, toasts, and focused app carets responsive during decode.
                last_stream_render_ns = now;
                let clk = desktop::format_clock_utc();
                if s.desktop.clock_text != clk {
                    s.desktop.clock_text = clk;
                }
                let _ = s.desktop.expire_toast(now);
                s.thermal_pill = power::format_header_pill();
                s.notify();
                force_render = true;
            }
        } else {
            // Caret blink + UTC clock & GPU status sync every 550ms while idle
            let now = cpu::now_nanos();
            if now.saturating_sub(last_blink_ns) >= 550_000_000 {
                last_blink_ns = now;
                let clk = desktop::format_clock_utc();
                let gr = nvgpu::is_ready();
                let mut s = shared.borrow_mut();
                let mut changed = false;
                if s.desktop.clock_text != clk {
                    s.desktop.clock_text = clk;
                    changed = true;
                }
                if s.gpu_ready != gr {
                    s.gpu_ready = gr;
                    s.gpu_status = if gr {
                        String::from("RTX GPU Ready")
                    } else {
                        String::from("CPU mode")
                    };
                    changed = true;
                }
                if s.desktop.expire_toast(now) {
                    changed = true;
                }
                if s.desktop.active_input != desktop::InputTarget::None {
                    s.caret_visible = !s.caret_visible;
                    changed = true;
                }
                if changed {
                    s.notify();
                }
            }
        }

        // 4. Sync LLM-created `/ram/*.cs` apps + thermal/P-state/fan tick
        let cur_ram_rev = cranscript::ram_files_rev();
        if cur_ram_rev != last_ram_rev {
            last_ram_rev = cur_ram_rev;
            let scripts = cranscript::ram_scripts();
            let mut s = shared.borrow_mut();
            if s.ai_scripts != scripts {
                s.ai_scripts = scripts;
                s.notify();
                force_render = true;
            }
        }
        let busy_streaming = session.as_ref().is_some_and(LlmSession::is_busy);
        if power::tick(busy_streaming) {
            let pill = power::format_header_pill();
            let mut s = shared.borrow_mut();
            if s.thermal_pill != pill {
                s.thermal_pill = pill;
                if !busy_streaming {
                    s.notify();
                }
            }
        }

        if compose_rt::take_needs_recompose() {
            shared.borrow_mut().notify();
            force_render = true;
        } else if compose_rt::has_active_animations() {
            static LAST_COMPOSE_ANIM_NS: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let now_anim = cpu::now_nanos();
            let prev = LAST_COMPOSE_ANIM_NS.load(core::sync::atomic::Ordering::Relaxed);
            if now_anim.saturating_sub(prev) >= 16_000_000 {
                LAST_COMPOSE_ANIM_NS.store(now_anim, core::sync::atomic::Ordering::Relaxed);
                let visible = {
                    let s = shared.borrow();
                    let w = &s.desktop.windows[desktop::AppId::ComposeApp.index()];
                    w.open && !w.minimized && w.workspace == s.desktop.active_ws
                };
                if visible {
                    shared.borrow_mut().notify();
                    force_render = true;
                }
            }
        }

        // 5. Tick Cranpose and blit dirty rects to the PAT WC GOP framebuffer
        hda::poll();
        #[cfg(feature = "desktop-demo")]
        demo_host::poll_audio();
        #[cfg(feature = "desktop-demo")]
        let active_demo = demo_ui.is_some();
        #[cfg(not(feature = "desktop-demo"))]
        let active_demo = false;
        if active_demo {
            #[cfg(feature = "desktop-demo")]
            if let Some(ref mut d_ui) = demo_ui {
                match d_ui {
                    demo_host::DemoSession::Cpu(fb_demo) => {
                        render_cranpose_frame(fb_demo, &mut hw_fb, &mut dirty, &mut rgba_scratch, cursor_moved);
                    }
                    #[cfg(feature = "wgpu-custom")]
                    demo_host::DemoSession::Gpu(gpu_demo) => {
                        if gpu_demo.tick() && cursor_moved {
                            hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, true);
                        }
                    }
                }
            }
        } else if need_full_repaint {
            if hold_static_canvas {
                hold_live_canvas_until_input(&mut hw_fb);
            }
            repaint_full_cranpose(&mut ui, &mut hw_fb, &mut rgba_scratch, cursor_moved);
        } else if !busy_streaming || force_render {
            render_cranpose_frame(&mut ui, &mut hw_fb, &mut dirty, &mut rgba_scratch, cursor_moved);
            let need_scroll = {
                let mut s = shared.borrow_mut();
                if s.auto_scroll_requested {
                    s.auto_scroll_requested = false;
                    s.pin_to_bottom && s.scroll_to_end()
                } else {
                    false
                }
            };
            if need_scroll {
                render_cranpose_frame(
                    &mut ui,
                    &mut hw_fb,
                    &mut dirty,
                    &mut rgba_scratch,
                    cursor_moved,
                );
            }
        }

        // Hard thermal safety yield only above emergency limits (CPU >= 97 C or GPU >= 91 C).
        if busy_streaming {
            let cool_ms = power::thermal_cooldown_ms();
            if cool_ms > 0 {
                let until = cpu::now_nanos() + cool_ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    smp::idle_wait_tick();
                }
            }
        } else if !net::has_pending_tx() {
            smp::idle_wait_tick();
        }
    }
}
