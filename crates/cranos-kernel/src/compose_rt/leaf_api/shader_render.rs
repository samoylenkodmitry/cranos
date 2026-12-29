use alloc::string::String;

#[cfg(feature = "wgpu-custom")]
use cranos_runtime::generated_app::{AppEvaluator, FakeClock, PreviewServices, RecordedTelemetry};
#[cfg(feature = "wgpu-custom")]
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::preview_diagnostic_string;

#[cfg(feature = "wgpu-custom")]
use super::super::evaluator::KernelComposeEvaluator;
#[cfg(feature = "wgpu-custom")]
use super::super::registry::{MANAGER, ensure_app_registered, now_ms, sanitize_name};
use super::format::leaf_err_json;

pub fn render_app_shader_json(body: &str) -> (bool, String) {
    #[cfg(not(feature = "wgpu-custom"))]
    {
        let _ = body;
        (false, leaf_err_json("built without wgpu-custom feature"))
    }
    #[cfg(feature = "wgpu-custom")]
    {
        let width = crate::tools::extract_json_u64(body, "width").unwrap_or(64) as u32;
        let height = crate::tools::extract_json_u64(body, "height").unwrap_or(64) as u32;
        let requested_instance = crate::tools::extract_json_u64(body, "instance")
            .or_else(|| crate::tools::extract_json_u64(body, "instance_id"));
        let requested_surface = crate::tools::extract_json_u64(body, "surface")
            .or_else(|| crate::tools::extract_json_u64(body, "surface_id"));
        let requested_app = crate::tools::extract_json_str(body, "app")
            .or_else(|| crate::tools::extract_json_str(body, "name"));

        let (app_name, instance_id, surface_id, shader_handles) = {
            let mut mgr_guard = MANAGER.lock().unwrap_or_else(|e| e.into_inner());
            let mgr = &mut *mgr_guard;
            let (app_name, app_id, rev_id, code, mut state, rights, instance_id, surface_id) =
                if let Some(inst_id) = requested_instance {
                    let Some(inst) = mgr
                        .registry
                        .instances()
                        .iter()
                        .find(|i| i.status().run == Some(inst_id))
                    else {
                        return (false, leaf_err_json("compose instance not found"));
                    };
                    let surf = inst.status().surface.unwrap_or(0);
                    if let Some(req_surf) = requested_surface
                        && req_surf != surf
                    {
                        return (
                            false,
                            leaf_err_json("surface_id does not match compose instance"),
                        );
                    }
                    (
                        inst.title.clone(),
                        inst.app_id,
                        inst.current_revision.id,
                        inst.current_revision.code.clone(),
                        inst.state.clone(),
                        inst.rights.clone(),
                        inst_id,
                        surf,
                    )
                } else if let Some(raw_app) = requested_app {
                    let clean = match sanitize_name(&raw_app) {
                        Ok(c) => c,
                        Err(e) => return (false, leaf_err_json(&e)),
                    };
                    if let Err(e) = ensure_app_registered(mgr, &clean) {
                        return (false, leaf_err_json(&e));
                    }
                    let app = mgr.registry.app(&clean).unwrap();
                    let surf = requested_surface.unwrap_or(0);
                    (
                        app.name.clone(),
                        app.id,
                        app.current.id,
                        app.current.code.clone(),
                        app.live_state.clone(),
                        app.rights.clone(),
                        0,
                        surf,
                    )
                } else {
                    return (
                        false,
                        leaf_err_json("missing 'instance' or 'app' parameter"),
                    );
                };

            let mut services = PreviewServices::new(
                rights,
                FakeClock::new(now_ms()),
                RecordedTelemetry::default(),
            );
            let mut evaluator = KernelComposeEvaluator::for_live(&mut mgr.program_cache);
            evaluator.bind_revision(app_id, rev_id);
            let eval_res = evaluator.eval_frame(&code, &mut state, &mut services);
            evaluator.unbind_revision();
            if let Err(diag) = eval_res {
                return (false, leaf_err_json(&preview_diagnostic_string(&diag)));
            }
            (
                app_name,
                instance_id,
                surface_id,
                evaluator.last_shader_handles,
            )
        };

        if surface_id == 0 {
            return (
                false,
                leaf_err_json("session shader render requires a non-zero surface_id"),
            );
        }
        if shader_handles.is_empty() {
            return (
                false,
                leaf_err_json("CranScript program emitted no ShaderRect nodes"),
            );
        }

        let mut last_rendered = None;
        for &hid in &shader_handles {
            match crate::wgpu_custom::render_session_shader_for_surface(
                surface_id, hid, width, height,
            ) {
                Ok(res) => last_rendered = Some(res),
                Err(err) => return (false, leaf_err_json(&err)),
            }
        }
        let Some(rendered) = last_rendered else {
            return (false, leaf_err_json("no shader rendered"));
        };
        let mut out = String::with_capacity(384);
        cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_session_shader_render_json_into(
            &mut out,
            &cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::SessionShaderRenderJsonView {
                app: &app_name,
                instance_id,
                surface_id: rendered.surface_id,
                handle_id: rendered.handle_id,
                compiler_id: rendered.compiler_id,
                sm: rendered.sm,
                crnv_bytes: rendered.crnv_bytes,
                width: rendered.width,
                height: rendered.height,
                non_blank_px: rendered.non_blank_px,
                unique_colors: rendered.unique_colors,
                corner: rendered.corner,
                center: rendered.center,
                frame_fnv1a64: rendered.frame_fnv1a64,
                hw_0xc597: rendered.hw_0xc597,
                render_passes: rendered.render_passes,
                draws: rendered.draws,
                shader_nodes: shader_handles.len(),
            },
        );
        (true, out)
    }
}
