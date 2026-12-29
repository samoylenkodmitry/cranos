use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::write_rust_app_tag_into;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    truncate_chars_in_place, write_error_prefixed_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use super::super::dispatch::BuildReceipt;
use super::super::guest_slots::guests;
use super::super::schema::{ToolOutcome, parse_build_backend};

pub(in crate::tools) fn rust_app(json: &str) -> ToolOutcome {
    let action = extract_json_str_cow(json, "action").unwrap_or(Cow::Borrowed(""));
    let name = extract_json_str_cow(json, "name").unwrap_or(Cow::Borrowed(""));
    let finish = |result: Result<String, String>| match result {
        Ok(report) => ToolOutcome::plain("rust_app".into(), "[rust_app ok]".into(), report),
        Err(msg) => {
            let mut body = String::with_capacity(8 + msg.len());
            write_error_prefixed_into(&mut body, &msg);
            ToolOutcome::plain("rust_app".into(), "[rust_app error]".into(), body)
        }
    };
    if !matches!(action.as_ref(), "build" | "append") {
        let button = extract_json_str_cow(json, "button").unwrap_or(Cow::Borrowed(""));
        let input = extract_json_str_cow(json, "input");
        return finish(crate::interactive::action_with_input(
            &action,
            &name,
            &button,
            input.as_deref(),
        ));
    }
    let backend = match parse_build_backend(json) {
        Ok(backend) => backend,
        Err(msg) => return finish(Err(msg)),
    };
    let source = extract_json_str_cow(json, "source").unwrap_or(Cow::Borrowed(""));
    let counter = extract_json_str_cow(json, "counter");
    let candidate = match crate::interactive::prepare(
        &name,
        action.as_ref() == "append",
        &source,
        counter.as_deref(),
    ) {
        Ok(candidate) => candidate,
        Err(e) => return finish(Err(e)),
    };
    let mut jobs = guests();
    let slot = &mut jobs.build;
    let receipt = match slot.start(|| {
        let id = crate::build_service::begin_build();
        (id, async move {
            match crate::interactive::install(id, backend, candidate).await {
                Ok(report) => {
                    let mut tag = String::with_capacity(32);
                    write_rust_app_tag_into(&mut tag, id, "opened");
                    (tag, report)
                }
                Err(mut e) => {
                    truncate_chars_in_place(&mut e, 1200);
                    crate::kprintln!("[rust_app] rejected build={id} {e}");
                    let mut body = String::with_capacity(28 + e.len());
                    body.push_str("error: build_id=");
                    push_u64_dec(&mut body, id);
                    body.push(' ');
                    body.push_str(&e);
                    let mut tag = String::with_capacity(32);
                    write_rust_app_tag_into(&mut tag, id, "rejected");
                    (tag, body)
                }
            }
        })
    }) {
        Ok(receipt) => receipt,
        Err(e) => return finish(Err(e.into())),
    };
    crate::kprintln!(
        "[tool] rust_app({}) -> queued build_id={}",
        backend.as_str(),
        receipt.id
    );
    let mut display = String::with_capacity(36);
    write_rust_app_tag_into(&mut display, receipt.id, "compiling");
    let mut out = ToolOutcome::plain("rust_app".into(), display, String::new());
    out.wait_for_build = Some(BuildReceipt {
        tool: "rust_app",
        inner: receipt,
        invocation: None,
    });
    out
}
