use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::builder::{BackendStatus, BuildBackend, NativeBuildSpec};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use super::super::schema::{extract_json_usize, extract_optional_str_field};

pub(super) struct PreparedWorkspace<'a> {
    pub(super) kernel_output: Option<String>,
    pub(super) kernel: Cow<'a, str>,
    pub(super) initrd: Cow<'a, str>,
    pub(super) blk: Option<Cow<'a, str>>,
    pub(super) cache_blk: Option<Cow<'a, str>>,
    pub(super) toolchain_blk: Option<Cow<'a, str>>,
    pub(super) mem_mib: usize,
    pub(super) disk_mib: usize,
    pub(super) max_exits: u32,
    pub(super) native: NativeBuildSpec,
    pub(super) owned_entries: Vec<(String, Vec<u8>)>,
}

pub(super) enum InputError {
    MissingCmd,
    Arena(Cow<'static, str>),
}

pub(super) fn prepare_workspace<'a>(
    backend: BuildBackend,
    json_payload: &'a str,
    snap: &[(String, String)],
    has_surface: bool,
) -> Result<PreparedWorkspace<'a>, InputError> {
    let kernel_output =
        extract_optional_str_field(json_payload, "kernel_output").map_err(|_| {
            InputError::Arena(Cow::Borrowed(
                "invalid 'kernel_output' parameter: expected string",
            ))
        })?;
    let inputs = extract_optional_str_field(json_payload, "inputs").map_err(|_| {
        InputError::Arena(Cow::Borrowed("invalid 'inputs' parameter: expected string"))
    })?;
    let command = extract_json_str_cow(json_payload, "cmd");
    let sketch = has_surface && command.is_none();
    let command = command.or(sketch.then_some(Cow::Borrowed(
        "rustc --edition 2024 --sysroot /mnt/rust -C panic=abort -C opt-level=2 \
         -C relocation-model=static -C linker=ld -C link-arg=-static \
         linux_sketch.rs -o sketch && ./sketch",
    )));
    let Some(cmd) = command.filter(|s| !s.trim().is_empty()) else {
        return Err(InputError::MissingCmd);
    };
    let native = if backend == BuildBackend::NativeProcess {
        if crate::build_service::backend_status(backend) != BackendStatus::Available {
            return Err(InputError::Arena(Cow::Borrowed(
                backend.unavailable_error(),
            )));
        }
        NativeBuildSpec::parse_command(&cmd).map_err(|msg| InputError::Arena(Cow::Owned(msg)))?
    } else {
        NativeBuildSpec::default()
    };
    let kernel_output = if backend == BuildBackend::NativeProcess {
        native
            .resolve_kernel_output(kernel_output)
            .map_err(|msg| InputError::Arena(Cow::Owned(msg)))?
    } else {
        kernel_output
    };
    let kernel = extract_json_str_cow(json_payload, "kernel")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_KERNEL));
    let initrd = extract_json_str_cow(json_payload, "initrd")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_INITRD));
    let blk = extract_json_str_cow(json_payload, "blk")
        .or(Some(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_BLK)));
    let cache_blk = extract_json_str_cow(json_payload, "cache_blk");
    let toolchain_blk = extract_json_str_cow(json_payload, "toolchain_blk");
    let mem_mib = extract_json_usize(json_payload, "mem_mib")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_MEM_MIB);
    let disk_mib = extract_json_usize(json_payload, "disk_mib")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_DISK_MIB);
    let max_exits = extract_json_usize(json_payload, "max_exits")
        .unwrap_or(crate::build_service::DEFAULT_LINUX_MAX_EXITS as usize)
        as u32;
    let reserved: &[&str] = if backend == BuildBackend::NativeProcess {
        NativeBuildSpec::RESERVED_INPUT_PATHS
    } else if sketch {
        &["linux_sketch.rs"]
    } else {
        &[]
    };
    // A frozen build never inherits the caller's ambient /ram snapshot.
    let inputs = if native.frozen.is_some() && inputs.is_none() {
        Some(String::new())
    } else {
        inputs
    };
    let scoped = cranos_runtime::builder::select_workspace_inputs(
        snap,
        inputs.as_deref(),
        has_surface,
        reserved,
    )
    .map_err(|msg| InputError::Arena(Cow::Owned(msg)))?;
    let mut owned_entries: Vec<(String, Vec<u8>)> = Vec::with_capacity(scoped.len() + 2);
    if backend == BuildBackend::LinuxGuest {
        let mut script_bytes = Vec::with_capacity(17 + cmd.len());
        script_bytes.extend_from_slice(b"#!/usr/bin/bash\n");
        script_bytes.extend_from_slice(cmd.as_bytes());
        script_bytes.push(b'\n');
        owned_entries.push((String::from(".cmd.sh"), script_bytes));
        if sketch {
            owned_entries.push((
                "linux_sketch.rs".into(),
                include_bytes!("../../../../../scripts/linux_sketch.rs").to_vec(),
            ));
        }
    }
    owned_entries.extend(scoped);
    Ok(PreparedWorkspace {
        kernel_output,
        kernel,
        initrd,
        blk,
        cache_blk,
        toolchain_blk,
        mem_mib,
        disk_mib,
        max_exits,
        native,
        owned_entries,
    })
}
