use alloc::borrow::Cow;
use alloc::string::String;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::truncate_chars_in_place;
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use super::super::schema::{
    ToolOutcome, extract_json_bool, extract_json_usize, outcome_arg_ok, outcome_arg_status_err,
};

pub(in crate::tools) fn exec_run_linux_vm(resolved: String, json_payload: &str) -> ToolOutcome {
    let preset = extract_json_str_cow(json_payload, "preset").unwrap_or(Cow::Borrowed("wayland"));
    let gpu_pt = extract_json_bool(json_payload, "gpu_passthrough").unwrap_or(false);
    if gpu_pt && crate::nvgpu_llm::is_active() {
        return ToolOutcome::plain(
            resolved,
            String::from("[tool run_linux_vm -> blocked (LLM active on GPU)]"),
            String::from(
                "Cannot pass the RTX GPU through while a model is loaded in VRAM. Call with gpu_passthrough=false or unload the model first.",
            ),
        );
    }
    let (def_initrd, def_blk, def_mem, def_exits, def_cmd) = match preset.as_ref() {
        "builder" => (
            Some("/EFI/cranos/CRANOSBL.CPO"),
            Some("vol0:/cranos/slotb_builder.img"),
            768usize,
            4_000_000u32,
            Some("console=ttyS0 earlycon=uart,io,0x3f8 quiet panic=-1 printk.devkmsg=on"),
        ),
        "custom" => (None, None, 256usize, 200_000u32, None),
        _ => (
            Some("/EFI/cranos/CRANOSWL.CPO"),
            None,
            256usize,
            200_000u32,
            Some("console=ttyS0 quiet panic=-1"),
        ),
    };
    let kernel = extract_json_str_cow(json_payload, "kernel")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_KERNEL));
    let initrd = extract_json_str_cow(json_payload, "initrd").or(def_initrd.map(Cow::Borrowed));
    let blk = extract_json_str_cow(json_payload, "blk").or(def_blk.map(Cow::Borrowed));
    let cmdline = extract_json_str_cow(json_payload, "cmdline").or(def_cmd.map(Cow::Borrowed));
    let mem_mib = extract_json_usize(json_payload, "mem_mib")
        .unwrap_or(def_mem)
        .clamp(64, 2048);
    let max_exits = (extract_json_usize(json_payload, "max_exits").unwrap_or(def_exits as usize)
        as u32)
        .clamp(1_000, 4_000_000);
    match crate::svm::boot_linux_bzimage_from_ext4(
        &kernel,
        initrd.as_deref(),
        blk.as_deref(),
        mem_mib,
        max_exits,
        cmdline.as_deref(),
        if gpu_pt {
            crate::svm::TestCard::Given
        } else {
            crate::svm::TestCard::None
        },
        None,
    ) {
        Ok(mut json_res) => {
            truncate_chars_in_place(&mut json_res, 1800);
            outcome_arg_ok(resolved, "run_linux_vm", &preset, json_res)
        }
        Err(err) => outcome_arg_status_err(resolved, "run_linux_vm", &preset, &err),
    }
}
