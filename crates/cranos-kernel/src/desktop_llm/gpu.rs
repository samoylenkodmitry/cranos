use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_lib_spine_hotpath::join2;

use crate::cranpose_host::CranposeHost;
use crate::desktop_host::render_cranpose_frame;
use crate::ui::UiShared;
use crate::{
    cpu, fb, gpu_bridge, gpu_status, gsp_autostart, iommu, kprintln, nvgpu, nvgpu_card, nvgpu_exec,
    nvme, power, tools, vram_arbiter,
};

use super::session::set_str_in_place;

pub(crate) fn model_has_gpu() -> bool {
    nvgpu::is_ready() || nvgpu_exec::is_shared_compute_ready()
}

pub(crate) fn effective_gpu_status_str(
    model_has_gpu: bool,
    venus_gpu: gpu_status::GpuStatus,
) -> &'static str {
    if model_has_gpu {
        "Runs on the graphics card"
    } else if matches!(venus_gpu, gpu_status::GpuStatus::Starting) {
        "The graphics card starts"
    } else if matches!(venus_gpu, gpu_status::GpuStatus::Venus(0)) {
        "Shared graphics card ready"
    } else if !matches!(
        venus_gpu,
        gpu_status::GpuStatus::Idle | gpu_status::GpuStatus::Failed
    ) {
        "An app uses the graphics card"
    } else if nvgpu::has_supported_gpu() {
        "The graphics card is free"
    } else {
        "Runs on the processor"
    }
}

pub(crate) fn effective_gpu_status(
    model_has_gpu: bool,
    venus_gpu: gpu_status::GpuStatus,
) -> String {
    String::from(effective_gpu_status_str(model_has_gpu, venus_gpu))
}

pub(crate) fn init_gpu_and_update_ui(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
    record_error: bool,
) -> bool {
    if nvgpu::is_ready() {
        return true;
    }
    if iommu::is_gpu_assigned() {
        let mut s = shared.borrow_mut();
        s.gpu_ready = false;
        set_str_in_place(
            &mut s.gpu_status,
            effective_gpu_status_str(false, gpu_bridge::desktop_status()),
        );
        if record_error {
            let msg = cranos_runtime::user_message::gpu_busy_notice();
            s.desktop.show_toast(msg.clone(), cpu::now_nanos());
            s.load_error = Some(msg);
        }
        s.notify();
        return false;
    }
    {
        let mut s = shared.borrow_mut();
        set_str_in_place(&mut s.gpu_status, "The graphics card starts");
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, show_cursor);
    let ok = match nvgpu::init_gsp() {
        Ok(msg) => {
            #[cfg(feature = "wgpu-custom")]
            crate::wgpu_custom::reset_gr_fault();
            kprintln!("[nvgpu] {}", msg);
            let mut s = shared.borrow_mut();
            s.gpu_ready = true;
            set_str_in_place(
                &mut s.gpu_status,
                effective_gpu_status_str(true, gpu_bridge::desktop_status()),
            );
            s.load_error = None;
            s.notify();
            true
        }
        Err(e) => {
            kprintln!("[nvgpu] init skipped/failed: {}", e);
            let mut s = shared.borrow_mut();
            s.gpu_ready = false;
            let next_status = if record_error {
                "The graphics card did not start"
            } else {
                effective_gpu_status_str(false, gpu_bridge::desktop_status())
            };
            set_str_in_place(&mut s.gpu_status, next_status);
            if record_error {
                s.desktop.show_toast(
                    join2(
                        "The graphics card did not start. The processor does its work: ",
                        &e,
                    ),
                    cpu::now_nanos(),
                );
                s.load_error = Some(e);
            }
            s.notify();
            false
        }
    };
    render_cranpose_frame(ui, hw_fb, show_cursor);
    ok
}

pub(crate) fn start_boot_gpu_by_policy(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) {
    match gsp_autostart::preferred_startup_mode_sync() {
        cranos_runtime::gpu_startup_policy::GpuStartupMode::SharedGpuService => {
            if !gpu_bridge::prewarm_service_if_idle() && !iommu::is_gpu_assigned() {
                init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, false);
            }
        }
        cranos_runtime::gpu_startup_policy::GpuStartupMode::NativeGsp => {
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, false);
        }
        cranos_runtime::gpu_startup_policy::GpuStartupMode::None => {}
    }
}

pub(crate) fn ensure_gpu_compute_for_llm(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    use cranos_runtime::gpu_startup_policy::{
        ModelLoadGpuAction, ModelLoadGpuInputs, SHARED_GPU_SERVICE_READY_TIMEOUT_NS,
        evaluate_model_load_gpu, select_gpu_startup_mode,
    };

    if model_has_gpu() {
        return true;
    }
    if power::snapshot().is_hypervisor || !nvgpu::has_supported_gpu() {
        return false;
    }
    let image_avail = gsp_autostart::probe_gpu_service_assets_sync();
    let capabilities = gsp_autostart::host_capabilities(image_avail);
    vram_arbiter::set_startup_gpu_mode(select_gpu_startup_mode(&capabilities));
    let inputs = ModelLoadGpuInputs {
        capabilities,
        requested_backend: cranos_runtime::boot_profile::PreferredBackend::Auto,
        compute_already_ready: false,
        native_gsp_ready: nvgpu::is_ready(),
        iommu_gpu_assigned: iommu::is_gpu_assigned(),
        direct_gpu_active: gpu_bridge::is_direct_gpu_active(),
        shared_service: gsp_autostart::current_shared_service_state(),
        shared_card_unsupported: nvgpu_card::is_shared_card_unsupported(),
    };
    let action = evaluate_model_load_gpu(&inputs);
    match action {
        ModelLoadGpuAction::CpuOnly => false,
        ModelLoadGpuAction::UseExistingCompute => true,
        ModelLoadGpuAction::AttachSharedCard
        | ModelLoadGpuAction::StartSharedServiceAndAttach
        | ModelLoadGpuAction::WaitSharedServiceAndAttach => {
            if matches!(action, ModelLoadGpuAction::StartSharedServiceAndAttach) {
                let _ = gpu_bridge::prewarm_service_if_idle();
            }
            let deadline = cpu::now_nanos().saturating_add(SHARED_GPU_SERVICE_READY_TIMEOUT_NS);
            while !gpu_bridge::is_card_service_ready()
                && matches!(
                    gpu_bridge::desktop_status(),
                    gpu_status::GpuStatus::Starting
                )
                && cpu::now_nanos() < deadline
            {
                cpu::poll_rate();
                nvme::background::poll();
                let _ = tools::poll_guest();
                cpu::busy_wait_us(500);
            }
            if gpu_bridge::is_card_service_ready() && !nvgpu_card::is_shared_card_unsupported() {
                let ready = nvgpu_exec::try_attach_shared_compute();
                kprintln!("[llm] shared gpu-service compute attached: ready={ready}");
                let mut s = shared.borrow_mut();
                s.gpu_ready = ready;
                set_str_in_place(
                    &mut s.gpu_status,
                    effective_gpu_status_str(ready, gpu_bridge::desktop_status()),
                );
                if !ready {
                    s.desktop.show_toast(
                        cranos_runtime::user_message::gpu_busy_notice(),
                        cpu::now_nanos(),
                    );
                }
                s.notify();
                return ready;
            }
            if !iommu::is_gpu_assigned() {
                return init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true);
            }
            false
        }
        ModelLoadGpuAction::InitNativeGsp => {
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true)
        }
        ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp => {
            if iommu::is_gpu_assigned() {
                match gpu_bridge::stop_idle_service(false) {
                    Ok(true) => {
                        let deadline = cpu::now_nanos().saturating_add(2_500_000_000);
                        while iommu::is_gpu_assigned() && cpu::now_nanos() < deadline {
                            let _ = tools::poll_guest();
                            cpu::busy_wait_us(500);
                        }
                    }
                    Err(reason) => {
                        let ready = nvgpu_exec::try_attach_shared_compute();
                        kprintln!(
                            "[llm] keeping the graphics service: {reason}. The model shares the card: {ready}"
                        );
                        let mut s = shared.borrow_mut();
                        s.gpu_ready = ready;
                        set_str_in_place(
                            &mut s.gpu_status,
                            effective_gpu_status_str(ready, gpu_bridge::desktop_status()),
                        );
                        if !ready {
                            s.desktop.show_toast(
                                cranos_runtime::user_message::gpu_busy_notice(),
                                cpu::now_nanos(),
                            );
                        }
                        s.notify();
                        return ready;
                    }
                    Ok(false) => {}
                }
            }
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true)
        }
    }
}
