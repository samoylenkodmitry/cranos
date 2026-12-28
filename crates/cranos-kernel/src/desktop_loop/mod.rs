//! Bare-metal desktop event loop decomposed by phase (`boot_seq`, `frame_tick`,
//! `http_api`, `input_events`, `ui_actions`).

mod boot_seq;
mod frame_tick;
mod http_api;
mod input_events;
mod ui_actions;

use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_boot_info::BootInfo;
use cranos_runtime::idle::Idle;

use crate::cranpose_host::CranposeHost;
#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::desktop_llm::ActiveApiStream;
use crate::desktop_nav::BootAutostart;
use crate::llm_session::LlmSession;
use crate::ui::UiShared;
use crate::{
    KernelMainAfterStd, boot_trace, cpu, desktop, fb, gsp_autostart, kprintln, lock_screen,
    model_loader, net_tasks, startup, tools,
};

pub(super) struct DesktopLoop {
    pub(super) boot_info: &'static BootInfo,
    pub(super) trace: boot_trace::Trace,
    pub(super) tsc_hz: u64,
    pub(super) tsc_source: &'static str,
    pub(super) pci_buses: usize,
    pub(super) max_seq_len: usize,
    pub(super) load_ctx: usize,
    pub(super) ui_scale: f32,
    pub(super) logical_w: f32,
    pub(super) logical_h: f32,
    pub(super) ui_fonts: [&'static [u8]; 4],
    pub(super) shared: Rc<RefCell<UiShared>>,
    // Heap-boxed so `fb::register_live_fb` holds a stable address across moves of `DesktopLoop`.
    pub(super) hw_fb: Box<fb::Framebuffer>,
    pub(super) ui: CranposeHost,
    #[cfg(feature = "desktop-demo")]
    pub(super) demo_ui: Option<demo_host::DemoSession>,
    pub(super) session: Option<LlmSession>,
    pub(super) defer_zims: bool,
    pub(super) gpu_user_unloaded: bool,
    pub(super) cursor_x: f32,
    pub(super) cursor_y: f32,
    pub(super) cursor_moved: bool,
    pub(super) ring_field: desktop::InputTarget,
    pub(super) last_usb_ctrls: usize,
    pub(super) last_usb_hids: usize,
    pub(super) key_tracker: cranos_runtime::focus_contract::KeyRecipientTracker,
    pub(super) delete_held: bool,
    pub(super) was_guest_target: Option<cranos_runtime::focus_contract::HostWindowId>,
    pub(super) cover: Option<lock_screen::Cover>,
    pub(super) idle: Idle,
    pub(super) dark: bool,
    pub(super) start_gpu: bool,
    pub(super) certify_trial: bool,
    pub(super) deferred: Option<startup::Startup>,
    pub(super) last_blink_ns: u64,
    pub(super) last_stream_render_ns: u64,
    pub(super) clock_scratch: String,
    pub(super) http_resp_scratch: String,
    pub(super) last_net_check_ns: u64,
    pub(super) watchdog_activity_ns: u64,
    pub(super) active_model_load: model_loader::ActiveModelLoad,
    pub(super) gsp_autostart: gsp_autostart::GspAutoStart,
    pub(super) end_panels: Vec<(u64, cranos_runtime::session_end::View)>,
    pub(super) ended_panels: Vec<crate::ended_programs::Shown>,
    pub(super) last_ram_rev: u64,
    pub(super) last_wifi_rev: u64,
    pub(super) last_windows_launch_rev: u64,
    pub(super) last_temp_disk_rev: u64,
    pub(super) last_display_inventory_epoch: u64,
    pub(super) check_windows_notices: bool,
    pub(super) last_net_rev: u64,
    pub(super) brightness_key: Option<bool>,
    pub(super) last_host_diag: String,
    pub(super) api_req_seq: u64,
    pub(super) active_api: Option<ActiveApiStream>,
    pub(super) terminal_build: Option<tools::BuildReceipt>,
    pub(super) boot_autostart: BootAutostart,
    pub(super) net_tasks: net_tasks::NetTasks,
}

pub(super) struct PassState {
    pub(super) input_triggered_render: bool,
    pub(super) polled_ns: u64,
    pub(super) saving: bool,
    pub(super) guest_busy: bool,
    pub(super) response: Option<u64>,
    pub(super) need_full_repaint: bool,
    pub(super) hold_static_canvas: bool,
}

pub(super) fn mark_ready(trace: &mut boot_trace::Trace, loaded: bool) {
    kprintln!(
        "[CRANOS_READY] boot={}ms model_loaded={}",
        cpu::now_nanos() / 1_000_000,
        loaded
    );
    trace.mark("ready");
}

pub(crate) fn run(ctx: KernelMainAfterStd) -> ! {
    let mut state = boot_seq::init(ctx);
    loop {
        let mut pass = state.tick_preamble();
        state.drain_http_actions(&mut pass);
        state.drain_input_events(&mut pass);
        state.drain_ui_actions(&mut pass);
        state.tick_inference_and_render(&mut pass);
    }
}
