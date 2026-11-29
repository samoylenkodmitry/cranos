#![no_main]

extern crate alloc;

mod acpi;
mod cpu;
mod fb;
mod gdt;
mod idt;
mod input;
mod llm_session;
mod mem;
mod pal;
mod power;
mod ps2;
mod serial;
mod smp;
mod tools;
mod ui;
mod xhci;

use alloc::rc::Rc;
use core::arch::asm;
use std::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::{BOOT_INFO_MAGIC, BootInfo};
use cranpose::framebuffer::{Framebuffer as CranposeFramebuffer, PixelRect, PointerButton};
use cranpose::prelude::SystemTheme;

use crate::input::{InputEvent, KeyCode};
use crate::llm_session::{LlmSession, SessionPhase};
use crate::ui::{ChatMessage, CranosApp, SystemSummary, UiAction, UiHandle, UiShared};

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
    cursor_pos: (f32, f32),
    show_cursor: bool,
) {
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
            if show_cursor {
                hw_fb.draw_cursor(cursor_pos.0 as u32, cursor_pos.1 as u32);
            }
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
                    "No model.gguf was found at boot. Place a GGUF model at /model.gguf on a FAT32 USB drive or /cranos/model.gguf on an ext4 NVMe partition.",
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
        // Wake CPU P-state & pre-spin dual fans before starting prefill for cool low TTFT!
        power::tick(true);
        let history: Vec<(bool, String)> = {
            let s = shared.borrow();
            // Exclude the empty assistant placeholder we just appended.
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
    kprintln!("\n==========================================");
    kprintln!("  CranOS v0.2 — Bare-Metal Rust LLM OS");
    kprintln!("==========================================");

    gdt::init();
    idt::init();

    let boot_info = unsafe { &*(boot_info_ptr as *const BootInfo) };
    if boot_info.magic != BOOT_INFO_MAGIC {
        kprintln!("FATAL: invalid BootInfo magic: {:#x}", boot_info.magic);
        loop {
            unsafe { asm!("cli; hlt") };
        }
    }

    fb::register_diag_fb(&boot_info.fb);
    fb::diag_strip(1, 0x0038_BDF8, 6);

    cpu::enable_simd_on_current_core();
    cpu::configure_pat_wc();
    let feats = cpu::detect_features();
    let tsc_hz = cpu::calibrate_tsc();
    let mem_stats = mem::init(boot_info);
    fb::diag_strip(2, 0x0038_BDF8, 6);

    std::panic::set_hook(std::boxed::Box::new(|info| {
        power::restore_auto_fans();
        kprintln!("\n=== CRANOS RUST PANIC ===\n{}", info);
        fb::diag_strip(8, 0x00F9_7316, 24);
        cpu::busy_wait_us(10_000_000);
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
        "TSC: {} MHz | RAM: {} MiB | GOP: {}x{} @ {:#x}",
        tsc_hz / 1_000_000,
        mem_stats.total_bytes / (1024 * 1024),
        boot_info.fb.width,
        boot_info.fb.height,
        boot_info.fb.phys_addr
    );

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
    fb::diag_strip(6, 0x0038_BDF8, 6);

    let ram_mib = mem_stats.total_bytes / (1024 * 1024);
    let max_seq_len = if ram_mib >= 8192 { 4096 } else { 2048 };

    let mut session: Option<LlmSession> =
        if boot_info.model_phys_addr != 0 && boot_info.model_size > 0 {
            kprintln!(
                "[llm] Parsing GGUF '{}' ({} MiB) @ {:#x}...",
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
                    kprintln!("[llm] Failed to parse GGUF: {}", err);
                    None
                }
            }
        } else {
            kprintln!("[llm] No model.gguf loaded by UEFI stage");
            None
        };

    let simd_label = if feats.avx_vnni {
        String::from("AVX-VNNI + AVX2")
    } else if feats.avx2 && feats.fma {
        String::from("AVX2 + FMA")
    } else {
        String::from("SSE2")
    };

    let (model_name, model_detail, has_model, is_looped, has_routecrack, has_tools) = match &session
    {
        Some(s) => {
            let detail = if s.is_moe() {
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
            (
                format!("{} ({} MiB)", s.model_name(), s.model_size_mib()),
                detail,
                true,
                s.is_looped(),
                s.has_routecrack(),
                s.supports_tools(),
            )
        }
        None => (
            String::from("No Model Loaded"),
            String::from(
                "Place model.gguf on FAT32 USB (/model.gguf) or ext4 NVMe (/cranos/model.gguf)",
            ),
            false,
            false,
            false,
            false,
        ),
    };

    let boot_ms = cpu::now_nanos() / 1_000_000;
    let sys = SystemSummary {
        cpu_brand: String::from(feats.brand_str()),
        logical_cores: smp::online_cores(),
        physical_cores: smp::physical_cores(),
        ram_mib,
        simd_label,
        huge_pages_1g: boot_info.has_1gib_pages != 0,
        barrier_ns,
        gop_res: format!("{}x{}", boot_info.fb.width, boot_info.fb.height),
        input_summary: format!("{} xHCI ctrl / {} USB HID + PS/2", xhci_ctrls, xhci_hids),
        model_name,
        model_detail,
        has_model,
        is_looped,
        has_routecrack,
        has_tools,
        boot_ms,
    };

    let shared = UiShared::new(sys, xhci_hids);
    shared.borrow_mut().thermal_pill = power::format_header_pill();
    let shared_for_ui = Rc::clone(&shared);

    let ui_scale: f32 = if boot_info.fb.width >= 3000 {
        2.0
    } else if boot_info.fb.width >= 1920 {
        1.25
    } else {
        1.0
    };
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

    let mut dirty: Vec<PixelRect> = Vec::new();
    let mut rgba_scratch: Vec<u8> = Vec::new();
    let mut cursor_x = (boot_info.fb.width as f32) * 0.5;
    let mut cursor_y = (boot_info.fb.height as f32) * 0.5;
    let mut cursor_moved = xhci_hids > 0;
    let mut last_usb_hids = xhci_hids;
    fb::register_live_fb(&mut hw_fb, cursor_x as u32, cursor_y as u32);

    render_cranpose_frame(
        &mut ui,
        &mut hw_fb,
        &mut dirty,
        &mut rgba_scratch,
        (cursor_x, cursor_y),
        cursor_moved,
    );
    kprintln!(
        "[CRANOS_READY] boot={}ms model_loaded={}",
        cpu::now_nanos() / 1_000_000,
        has_model
    );

    let mut last_blink_ns = cpu::now_nanos();
    let mut last_stream_render_ns = cpu::now_nanos();

    loop {
        ps2::poll();
        xhci::poll();
        input::poll_serial();

        // Detect hot-plugged / unplugged USB HID devices and show cursor immediately!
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
        let mut input_triggered_render = false;
        while let Some(ev) = input::pop() {
            match ev {
                InputEvent::MouseMove { dx, dy } => {
                    cursor_x = (cursor_x + dx as f32).clamp(0.0, (boot_info.fb.width - 1) as f32);
                    cursor_y = (cursor_y + dy as f32).clamp(0.0, (boot_info.fb.height - 1) as f32);
                    cursor_moved = true;
                    ui.mouse_move(cursor_x / ui_scale, cursor_y / ui_scale);
                    hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
                }
                InputEvent::MouseAbs { x, y } => {
                    cursor_x = ((x as f32) / 32767.0) * (boot_info.fb.width - 1) as f32;
                    cursor_y = ((y as f32) / 32767.0) * (boot_info.fb.height - 1) as f32;
                    cursor_moved = true;
                    ui.mouse_move(cursor_x / ui_scale, cursor_y / ui_scale);
                    hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
                }
                InputEvent::MouseButton { button, pressed } => {
                    cursor_moved = true;
                    input_triggered_render = true;
                    let btn = match button {
                        0 => PointerButton::Primary,
                        1 => PointerButton::Secondary,
                        _ => continue,
                    };
                    ui.mouse_move(cursor_x / ui_scale, cursor_y / ui_scale);
                    if pressed {
                        ui.mouse_button_pressed(btn);
                    } else {
                        ui.mouse_button_released(btn);
                    }
                }
                InputEvent::MouseWheel { delta } => {
                    input_triggered_render = true;
                    // Always scroll chat smoothly even if pointer hovers over header/composer.
                    let dy = (delta as f32) * 48.0;
                    let consumed = ui.mouse_scroll(0.0, dy);
                    if !consumed {
                        shared.borrow_mut().scroll_by(-dy);
                    } else if let Some(st) = shared.borrow().scroll_state {
                        let max = st.max_value();
                        let val = st.value_non_reactive();
                        shared.borrow_mut().pin_to_bottom = (max - val) <= 36.0;
                    }
                }
                InputEvent::KeyDown { key, ctrl, alt, .. } => {
                    input_triggered_render = true;
                    match key {
                        KeyCode::Delete if ctrl && alt => {
                            shared.borrow_mut().actions.push(UiAction::Reboot);
                        }
                        KeyCode::F10 => {
                            shared.borrow_mut().actions.push(UiAction::Reboot);
                        }
                        KeyCode::Char(c) if ctrl && (c == 'c' || c == 'C') => {
                            shared.borrow_mut().actions.push(UiAction::StopGeneration);
                        }
                        KeyCode::Char(c) if ctrl && (c == 'l' || c == 'L') => {
                            shared.borrow_mut().actions.push(UiAction::ClearChat);
                        }
                        KeyCode::PageUp => {
                            shared.borrow_mut().scroll_by(-260.0);
                        }
                        KeyCode::PageDown => {
                            shared.borrow_mut().scroll_by(260.0);
                        }
                        KeyCode::Up if shared.borrow().draft.is_empty() => {
                            shared.borrow_mut().scroll_by(-90.0);
                        }
                        KeyCode::Down if shared.borrow().draft.is_empty() => {
                            shared.borrow_mut().scroll_by(90.0);
                        }
                        KeyCode::Home if shared.borrow().draft.is_empty() => {
                            shared.borrow_mut().scroll_to_top();
                        }
                        KeyCode::End if shared.borrow().draft.is_empty() => {
                            shared.borrow_mut().scroll_to_end();
                        }
                        KeyCode::Char(c) => {
                            let mut s = shared.borrow_mut();
                            if s.draft.len() < 512 {
                                s.draft.push(c);
                                s.caret_visible = true;
                                s.notify();
                            }
                        }
                        KeyCode::Backspace => {
                            let mut s = shared.borrow_mut();
                            if s.draft.pop().is_some() {
                                s.caret_visible = true;
                                s.notify();
                            }
                        }
                        KeyCode::Enter => {
                            let draft = shared.borrow().draft.clone();
                            if !draft.trim().is_empty() {
                                shared.borrow_mut().actions.push(UiAction::SendPrompt(draft));
                            }
                        }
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
                        KeyCode::F5 => {
                            shared
                                .borrow_mut()
                                .actions
                                .push(UiAction::CyclePowerProfile);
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
        // Keep mid-inference live cursor synchronized with main-loop pointer state.
        let _ = input::take_live_pointer_delta();
        fb::sync_live_cursor(cursor_x as u32, cursor_y as u32);

        // 2. Drain UI actions queued by Cranpose button clicks or keyboard shortcuts
        let pending_actions: Vec<UiAction> = core::mem::take(&mut shared.borrow_mut().actions);
        for action in pending_actions {
            input_triggered_render = true;
            match action {
                UiAction::SendPrompt(text) => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) {
                        start_prompt(&shared, &mut session, text, false, false, 512);
                    }
                }
                UiAction::SendToolPrompt(text) => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) {
                        start_prompt(&shared, &mut session, text, true, false, 512);
                    }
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
                UiAction::Reboot => {
                    kprintln!("[cranos] Rebooting via hardware reset...");
                    cpu::reboot();
                }
            }
        }

        // 3. Cooperative bare-metal LLM inference step across physical P-cores
        let mut force_render = input_triggered_render;
        if let Some(sess) = session.as_mut()
            && sess.is_busy()
        {
            let step = sess.step();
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
                }
                s.request_scroll_to_bottom(false);
                s.notify();
                force_render = true;
            } else if now.saturating_sub(last_stream_render_ns) >= 33_000_000 {
                // Cap streaming UI redraws to ~30 Hz so Cranpose CPU drawing
                // consumes < 2% of inference time on fast 50+ tok/s models!
                last_stream_render_ns = now;
                s.thermal_pill = power::format_header_pill();
                s.notify();
                force_render = true;
            }
        } else {
            // Caret blink every 550ms while idle
            let now = cpu::now_nanos();
            if now.saturating_sub(last_blink_ns) >= 550_000_000 {
                last_blink_ns = now;
                let mut s = shared.borrow_mut();
                s.caret_visible = !s.caret_visible;
                s.notify();
            }
        }

        // 4. Thermal, P-state, and Clevo EC dual-fan curve tick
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

        // 5. Tick Cranpose and blit dirty rects to the PAT WC GOP framebuffer
        if !busy_streaming || force_render {
            render_cranpose_frame(
                &mut ui,
                &mut hw_fb,
                &mut dirty,
                &mut rgba_scratch,
                (cursor_x, cursor_y),
                cursor_moved,
            );
            // Auto-scroll right after layout updated ScrollState::max_value!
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
                    (cursor_x, cursor_y),
                    cursor_moved,
                );
            }
        }

        // Hard thermal safety yield: if Tctl >= 90 C during sustained inference, pause
        // cooperatively in HLT slices while keeping mouse and fans active so die temp
        // can never approach 95 C PROCHOT or 105 C shutoff.
        if busy_streaming {
            let cool_ms = power::thermal_cooldown_ms();
            if cool_ms > 0 {
                let until = cpu::now_nanos() + cool_ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    smp::idle_wait_tick();
                }
            }
        } else {
            smp::idle_wait_tick();
        }
    }
}
