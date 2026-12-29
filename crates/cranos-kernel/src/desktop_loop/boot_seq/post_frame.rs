use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_boot_info::BootInfo;
use cranos_runtime::boot_profile::{BootModelPlan, PreferredBackend};
use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::cranpose_host::CranposeHost;
use crate::desktop_host::repaint_full_cranpose;
use crate::desktop_llm::{
    activate_session, effective_gpu_status_str, ensure_gpu_compute_for_llm, model_has_gpu,
    set_str_in_place, show_chat, start_boot_gpu_by_policy,
};
use crate::llm_session::LlmSession;
use crate::ui::UiShared;
use crate::{
    boot_trace, cpu, desktop, fb, gpu_bridge, kprintln, lock_screen, model_loader, net,
    nvgpu_qwen4, xhci,
};

pub(super) struct BootModelInputs<'a> {
    pub(super) boot_info: &'static BootInfo,
    pub(super) early_xhci_none: bool,
    pub(super) eager_gsp_init: bool,
    pub(super) startup_pending: bool,
    pub(super) max_seq_len: usize,
    pub(super) selection: Result<BootModelPlan, &'static str>,
    pub(super) shared: &'a Rc<RefCell<UiShared>>,
    pub(super) ui: &'a mut CranposeHost,
    pub(super) hw_fb: &'a mut fb::Framebuffer,
    pub(super) cover: &'a mut Option<lock_screen::Cover>,
    pub(super) cursor_moved: bool,
    pub(super) trace: &'a mut boot_trace::Trace,
}

pub(super) struct BootModelOutcome {
    pub(super) start_gpu: bool,
    pub(super) session: Option<LlmSession>,
    pub(super) model_ok: bool,
}

pub(super) fn load_boot_model_and_gpu(inputs: BootModelInputs<'_>) -> BootModelOutcome {
    let BootModelInputs {
        boot_info,
        early_xhci_none,
        eager_gsp_init,
        startup_pending,
        max_seq_len,
        selection,
        shared,
        ui,
        hw_fb,
        cover,
        cursor_moved,
        trace,
    } = inputs;

    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }
    // Configured boot models respect the capability-based GPU startup policy: prewarm the shared
    // GPU service asynchronously on >= 16 GiB hosts with `gpu-service` assets, or initialize
    // bare-metal native GSP when low-RAM / Linux-free / explicit native-only mode selects it.
    let mut start_gpu = eager_gsp_init;
    if !start_gpu {
        let mut s = shared.borrow_mut();
        set_str_in_place(
            &mut s.gpu_status,
            effective_gpu_status_str(model_has_gpu(), gpu_bridge::desktop_status()),
        );
    }
    if !startup_pending && start_gpu {
        let t_gsp = cpu::now_nanos();
        start_boot_gpu_by_policy(shared, ui, hw_fb, cursor_moved);
        net::record_boot_gsp_init_us(cpu::now_nanos().saturating_sub(t_gsp) / 1_000);
        trace.mark("gpu");
        start_gpu = false;
    }

    // The session can rebuild its cache when compute moves between devices.
    let mut session: Option<LlmSession> = None;
    let mut post_frame_ui_dirty = false;
    let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
    let boot_error = match selection {
        Ok(BootModelPlan::Manual) => None,
        Ok(BootModelPlan::Preloaded(profile)) => {
            if profile.backend != PreferredBackend::Cpu {
                let _ = ensure_gpu_compute_for_llm(shared, ui, hw_fb, cursor_moved);
            }
            kprintln!(
                "[llm] Parsing preloaded GGUF '{}'",
                boot_info.model_name_str()
            );
            match unsafe {
                LlmSession::load_from_phys_with_profile(
                    boot_info.model_phys_addr,
                    boot_info.model_size,
                    load_ctx,
                    profile,
                )
            } {
                Ok(sess) => {
                    let mut s = shared.borrow_mut();
                    activate_session(&mut s, &sess, None, profile);
                    if profile.open_chat {
                        show_chat(&mut s);
                    }
                    session = Some(sess);
                    post_frame_ui_dirty = true;
                    None
                }
                Err(err) => Some(join2("Preloaded GGUF failed: ", err)),
            }
        }
        Ok(BootModelPlan::Discovered { index, profile }) => {
            model_loader::ActiveModelLoad::run_boot_to_completion(
                index,
                load_ctx,
                profile,
                shared,
                &mut session,
                ui,
                hw_fb,
                cursor_moved,
            );
            shared.borrow().load_error.clone()
        }
        Err(err) => Some(String::from(err)),
    };
    let model_ok = boot_error.is_none();
    if let Some(err) = boot_error {
        net::record_boot_recovery(&err, err == "Model load cancelled");
        kprintln!("[MODEL_RECOVERY] {}", err);
        let mut s = shared.borrow_mut();
        s.load_error = Some(err);
        s.desktop.open_or_focus(desktop::AppId::Models);
        s.notify();
        post_frame_ui_dirty = true;
    }
    if post_frame_ui_dirty {
        repaint_full_cranpose(
            cover.as_mut().map_or(ui, lock_screen::Cover::host),
            hw_fb,
            cursor_moved,
        );
    }

    BootModelOutcome {
        start_gpu,
        session,
        model_ok,
    }
}
