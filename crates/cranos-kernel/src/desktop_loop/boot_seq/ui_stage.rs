use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_boot_info::BootInfo;
use cranos_runtime::kernel_lib_spine_hotpath::format_dims_x;
use cranpose_services::SystemTheme;

use crate::cranpose_host::{CranposeHost, PointerButton};
use crate::desktop_host::run_external_app;
use crate::desktop_llm::apply_session_summary;
use crate::ext4::DiscoveredModel;
use crate::ui::{CranosApp, SystemSummary, UiHandle, UiShared};
use crate::zim::ZimArchiveInfo;
use crate::{
    ExternalApp, cpu, cranpose_services_host, desktop, disk_look, fb, keyboard, local_time, mem,
    net, power, smp, startup,
};

pub(super) struct DesktopSpec<'a> {
    pub(super) boot_info: &'static BootInfo,
    pub(super) feats: &'a cpu::CpuFeatures,
    pub(super) mem_stats: &'a mem::MemoryStats,
    pub(super) barrier_ns: u64,
    pub(super) startup: &'a startup::Startup,
    pub(super) discovered_models: Vec<DiscoveredModel>,
    pub(super) discovered_zims: Vec<ZimArchiveInfo>,
    pub(super) xhci_hids: usize,
    pub(super) esp_vols: usize,
    pub(super) external_app: Option<ExternalApp>,
}

pub(super) struct DesktopReady {
    pub(super) max_seq_len: usize,
    pub(super) ui_scale: f32,
    pub(super) ui_fonts: [&'static [u8]; 4],
    pub(super) shared: Rc<RefCell<UiShared>>,
    pub(super) hw_fb: Box<fb::Framebuffer>,
    pub(super) ui: CranposeHost,
    pub(super) cursor_x: f32,
    pub(super) cursor_y: f32,
    pub(super) cursor_moved: bool,
}

pub(super) fn init_desktop(spec: DesktopSpec<'_>) -> DesktopReady {
    let DesktopSpec {
        boot_info,
        feats,
        mem_stats,
        barrier_ns,
        startup,
        discovered_models,
        discovered_zims,
        xhci_hids,
        esp_vols,
        external_app,
    } = spec;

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
        gop_res: format_dims_x(boot_info.fb.width, boot_info.fb.height),
        input_summary: startup.input_summary(),
        storage_summary: startup.storage_summary(),
        audio_summary: startup.audio_summary(),
        net_summary: if startup.pending() {
            String::from("Starting network")
        } else {
            net::summary_line()
        },
        link: net::desktop_link(),
        model_name: String::new(),
        model_detail: String::new(),
        has_model: false,
        is_looped: false,
        has_routecrack: false,
        has_tools: false,
        boot_ms,
    };
    apply_session_summary(&mut sys, None);

    let ui_scale: f32 = if boot_info.fb.width >= 3000 {
        1.75
    } else {
        1.0
    };
    fb::set_scale(ui_scale);
    let logical_w = (boot_info.fb.width as f32) / ui_scale;
    let logical_h = (boot_info.fb.height as f32) / ui_scale;
    let shared = UiShared::new(
        sys,
        discovered_models,
        discovered_zims,
        xhci_hids,
        logical_w,
        logical_h,
        startup.ext4,
        startup.ntfs,
        esp_vols,
    );
    {
        let mut s = shared.borrow_mut();
        s.models_scanned = startup.models_scanned;
        s.thermal_pill = power::format_header_pill();
        s.airgap_mode = net::is_airgap();
        if !startup.pending() {
            startup::Startup::load_root(&mut s);
            local_time::find_zone();
            keyboard::find_layouts();
            disk_look::start();
        }
        s.desktop.clock_text = local_time::clock_text();
    }
    let shared_for_ui = Rc::clone(&shared);
    let mut hw_fb = Box::new(fb::Framebuffer::new(boot_info.fb));
    if let Some(app) = external_app {
        let cx = (boot_info.fb.width as f32) * 0.5;
        let cy = (boot_info.fb.height as f32) * 0.5;
        let moved = xhci_hids > 0;
        fb::register_live_fb(&mut hw_fb, cx as u32, cy as u32);
        run_external_app(app, &mut hw_fb, ui_scale, cx, cy, moved);
    }
    cranpose_services_host::install(logical_w, logical_h, ui_scale);
    // The library's own face follows, for the characters that Inter does not have.
    let ui_fonts = [
        cranos_shell::FONTS[0],
        cranos_shell::FONTS[1],
        cranos_shell::FONTS[2],
        cranpose_render_common::text_fonts::DEFAULT_FONT_BYTES,
    ];
    let mut ui = CranposeHost::new(
        boot_info.fb.width,
        boot_info.fb.height,
        ui_scale,
        SystemTheme::Dark,
        &ui_fonts,
        move || CranosApp(UiHandle(Rc::clone(&shared_for_ui))),
    );
    ui.set_work_area(desktop::TOP_BAR_H, desktop::DOCK_AREA_H);
    {
        let s_press = Rc::clone(&shared);
        ui.set_on_press(Box::new(move |level, button, screen_y| {
            // An open panel keeps the keyboard. It closes before the press goes to another
            // window, so the next key goes to this window too.
            let outside = match level {
                Some(level) => level == cranpose::WindowLevel::Normal,
                None => {
                    button == PointerButton::Primary
                        && screen_y >= desktop::TOP_BAR_H
                        && screen_y < logical_h - desktop::DOCK_AREA_H
                }
            };
            let mut s = s_press.borrow_mut();
            if outside && s.desktop.has_popover() {
                s.desktop.close_popovers();
                s.notify();
            }
        }));
    }

    let cursor_x = (boot_info.fb.width as f32) * 0.5;
    let cursor_y = (boot_info.fb.height as f32) * 0.5;
    let cursor_moved = xhci_hids > 0;
    fb::register_live_fb(&mut hw_fb, cursor_x as u32, cursor_y as u32);

    DesktopReady {
        max_seq_len,
        ui_scale,
        ui_fonts,
        shared,
        hw_fb,
        ui,
        cursor_x,
        cursor_y,
        cursor_moved,
    }
}
