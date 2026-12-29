use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use super::super::dispatch::BuildReceipt;
use super::super::guest_slots::guests;
#[cfg(feature = "desktop-demo")]
use super::super::schema::outcome_pair;
use super::super::schema::{
    ToolOutcome, extract_json_bool, extract_json_u64, outcome_arg_ok, outcome_arg_status_err,
    parse_build_backend,
};

pub(super) fn exec_compose_app(resolved: String, json_payload: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json_payload, "action").unwrap_or(Cow::Borrowed("list"));
    let name = extract_json_str_cow(json_payload, "name");
    let code = extract_json_str_cow(json_payload, "code");
    let title = extract_json_str_cow(json_payload, "title");
    let control = extract_json_str_cow(json_payload, "control");
    let input = extract_json_str_cow(json_payload, "input");
    let instance = extract_json_u64(json_payload, "instance");
    let surface = extract_json_u64(json_payload, "surface");
    let action_id = extract_json_u64(json_payload, "action_id");
    if action.as_ref() == "compile_leaf" {
        let backend = match parse_build_backend(json_payload) {
            Ok(b) => b,
            Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, &e),
        };
        let arg_count = input
            .as_deref()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(0);
        let prepared = match crate::compose_rt::prepare_leaf_compile(
            name.as_deref().unwrap_or(""),
            control.as_deref().unwrap_or(""),
            code.as_deref().unwrap_or(""),
            arg_count,
        ) {
            Ok(p) => p,
            Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, &e),
        };
        let mut jobs = guests();
        let receipt = match jobs.build.start(|| {
            let id = crate::build_service::begin_build();
            (id, async move {
                match crate::compose_rt::compile_and_promote_leaf(id, backend, prepared).await {
                    Ok(report) => (String::from("[compose_app:compile_leaf ok]"), report),
                    Err(err) => (String::from("[compose_app:compile_leaf rejected]"), err),
                }
            })
        }) {
            Ok(r) => r,
            Err(e) => return outcome_arg_status_err(resolved, "compose_app", &action, e),
        };
        let mut out = ToolOutcome::plain(
            String::from("compose_app"),
            String::from("[compose_app:compile_leaf compiling]"),
            String::new(),
        );
        out.wait_for_build = Some(BuildReceipt {
            tool: "compose_app",
            inner: receipt,
            invocation: None,
        });
        return out;
    }
    let (result, open_win) = crate::compose_rt::handle_tool(crate::compose_rt::ToolCall {
        action: &action,
        name: name.as_deref(),
        code: code.as_deref(),
        title: title.as_deref(),
        control: control.as_deref(),
        input: input.as_deref(),
        instance,
        surface,
        action_id,
    });
    match result {
        Ok(body) => {
            let mut out = outcome_arg_ok(resolved, "compose_app", &action, body);
            out.open_compose_app = open_win;
            out
        }
        Err(err) => outcome_arg_status_err(resolved, "compose_app", &action, &err),
    }
}

pub(super) fn exec_open_demo(resolved: String, json_payload: &str) -> ToolOutcome {
    let tab = extract_json_str_cow(json_payload, "tab").filter(|s| !s.is_empty());
    let want_gpu = extract_json_bool(json_payload, "gpu").unwrap_or(true);
    #[cfg(feature = "desktop-demo")]
    {
        let label = tab.as_deref().unwrap_or("counter");
        let gpu_free = crate::nvgpu_exec::is_compute_ready()
            && crate::vram_arbiter::mode() == crate::vram_arbiter::VramPoolMode::DesktopOnly;
        let use_gpu = want_gpu && gpu_free;
        let note = if want_gpu && !gpu_free && crate::nvgpu_exec::is_compute_ready() {
            " (CPU renderer because active LLM holds VRAM; unload model for RTX GPU shaders)"
        } else if use_gpu {
            " (RTX 2070 wgpu::custom 0xC597)"
        } else {
            " (CPU PixelsRenderer)"
        };
        let mut out = outcome_pair(
            resolved,
            48 + label.len() + note.len(),
            48 + label.len() + note.len(),
            |display, body| {
                cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::write_open_demo_outcome_into(
                    display, body, label, note,
                );
            },
        );
        out.open_demo = Some((tab.map(Cow::into_owned), use_gpu));
        out
    }
    #[cfg(not(feature = "desktop-demo"))]
    {
        let _ = (tab, want_gpu);
        ToolOutcome::plain(
            resolved,
            String::from("[tool open_demo -> unavailable]"),
            String::from("This EFI was built without desktop-demo,wgpu-custom features."),
        )
    }
}
