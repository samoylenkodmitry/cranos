use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_driver_build_intents_hotpath::format_prefixed_display;
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    build_probe_bin_text_stub, build_probe_lib_text_stub,
};
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::probe_elf64_rel_capacity;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::build_probe_elf64_rel_into;
use cranos_runtime::kernel_zim_config_hotpath::{
    CargoPipelineProbeView, write_cargo_pipeline_probe_json,
};
use cranos_runtime::source_store::frozen::{
    BuildScriptKind, decode_macro_reply, harvest_build_script_outputs, parse_build_script_stdout,
};
use cranos_runtime::worker::Workspace;

use crate::mem;
use crate::process;
use crate::toolchain;
use crate::worker::{self, HeadlessProcess, WorkerConfig};

fn build_probe_elf64_rel(
    text: &[u8],
    rodata: &[u8],
    sym_defs: &[(&str, u8, u16, u64, u64)],
    relas: &[(u64, u32, u32, i64)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(probe_elf64_rel_capacity(
        text.len(),
        rodata.len(),
        sym_defs.len(),
        relas.len(),
    ));
    build_probe_elf64_rel_into(text, rodata, sym_defs, relas, &mut out);
    out
}

struct KernelNativeProbeBackend;

impl cranos_runtime::cargo_pipeline::UnitCompilerBackend for KernelNativeProbeBackend {
    fn compile_unit(
        &mut self,
        req: &cranos_runtime::cargo_pipeline::UnitCompileRequest<'_>,
    ) -> Result<cranos_runtime::cargo_pipeline::CompiledUnitOutput, String> {
        use cranos_runtime::cargo_graph::UnitKind;
        use cranos_runtime::cargo_pipeline::{ArtifactKind, CompiledUnitOutput};
        use cranos_runtime::elf_archive::{ArchiveWriteMember, write_gnu_archive};
        use cranos_runtime::proc_macro_sandbox::ResourceUsageSample;

        match req.unit.kind {
            UnitKind::BuildScript => {
                let stdout = "cargo::rustc-cfg=cranos_pipe_ring3\n\
                              cargo::rustc-env=BUILD_TAG=v1\n\
                              cargo::rerun-if-changed=build.rs\n";
                Ok(CompiledUnitOutput {
                    kind: ArtifactKind::BuildScriptOutput,
                    bytes: stdout.as_bytes().to_vec(),
                    build_script_stdout: Some(String::from(stdout)),
                    sandbox_usage: Some(ResourceUsageSample {
                        elapsed_wall_ms: 4,
                        peak_memory_mib: 16,
                        output_bytes: stdout.len() as u64,
                    }),
                })
            }
            UnitKind::Lib => {
                let msg = b"CRANOS_CARGO_PIPE_RING3_OK";
                let text = build_probe_lib_text_stub(msg.len() as u32);

                let obj = build_probe_elf64_rel(
                    &text,
                    msg,
                    &[
                        ("cranos_pipe_emit", 0x12, 3, 0, text.len() as u64),
                        ("CRANOS_PIPE_MSG", 0x11, 4, 0, msg.len() as u64),
                    ],
                    &[(13, 2, 2, -4)], // R_X86_64_PC32 -> CRANOS_PIPE_MSG
                );
                let rlib = write_gnu_archive(&[
                    ArchiveWriteMember {
                        name: "lib.rmeta",
                        data: b"cranos-rmeta:banner_lib",
                        defined_symbols: &[],
                    },
                    ArchiveWriteMember {
                        name: "banner_lib.0.rcgu.o",
                        data: &obj,
                        defined_symbols: &["cranos_pipe_emit", "CRANOS_PIPE_MSG"],
                    },
                ])
                .map_err(|e| format_prefixed_display("write_gnu_archive: ", e))?;
                Ok(CompiledUnitOutput {
                    kind: ArtifactKind::RlibArchive,
                    bytes: rlib,
                    build_script_stdout: None,
                    sandbox_usage: None,
                })
            }
            UnitKind::Bin => {
                let has_cfg = req
                    .invocation
                    .args
                    .windows(2)
                    .any(|w| w[0] == "--cfg" && w[1] == "cranos_pipe_ring3");
                if !has_cfg {
                    return Err(String::from(
                        "missing validated build.rs --cfg cranos_pipe_ring3",
                    ));
                }
                let tag = req
                    .extra_env
                    .iter()
                    .find(|(k, _)| k == "BUILD_TAG")
                    .map(|(_, v)| v.as_str())
                    .ok_or_else(|| String::from("missing validated build.rs BUILD_TAG env"))?;
                let suffix = join3(" tag=", tag, "\n");
                let text = build_probe_bin_text_stub(suffix.len() as u32);

                let obj = build_probe_elf64_rel(
                    &text,
                    suffix.as_bytes(),
                    &[
                        ("_start", 0x12, 3, 0, text.len() as u64),
                        ("CRANOS_TAG_SUFFIX", 0x11, 4, 0, suffix.len() as u64),
                        ("cranos_pipe_emit", 0x10, 0, 0, 0),
                    ],
                    &[
                        (5, 3, 4, -4),  // R_X86_64_PLT32 -> cranos_pipe_emit (from libbanner_lib.rlib)
                        (26, 2, 2, -4), // R_X86_64_PC32  -> CRANOS_TAG_SUFFIX
                    ],
                );
                Ok(CompiledUnitOutput {
                    kind: ArtifactKind::Object,
                    bytes: obj,
                    build_script_stdout: None,
                    sandbox_usage: None,
                })
            }
            UnitKind::ProcMacro => Err(String::from("unexpected proc-macro unit in probe")),
        }
    }
}

pub fn run_native_cargo_pipeline_probe_json() -> Result<String, String> {
    use cranos_runtime::cargo_graph::{
        BuildGraph, BuildPlanConfig, Lockfile, Manifest, PackageSourceInput,
        parse_workspace_defaults,
    };
    use cranos_runtime::cargo_pipeline::{
        ArtifactStore, CargoPipeline, MemoryArtifactStore, NeverCancel, PipelineConfig,
    };
    use cranos_runtime::elf_link::{LinkConfig, LinkLayout};

    let linux_guest_launches = 0u64;
    let defaults =
        parse_workspace_defaults("[workspace.package]\nedition = \"2024\"\nversion = \"0.1.0\"\n")
            .map_err(|e| format_prefixed_display("workspace defaults: ", e))?;
    let lock = Lockfile::parse(
        "version = 4\n\n\
         [[package]]\nname = \"banner-lib\"\nversion = \"0.1.0\"\n\n\
         [[package]]\nname = \"pipe-app\"\nversion = \"0.1.0\"\n\
         dependencies = [\n \"banner-lib 0.1.0\",\n]\n",
    )
    .map_err(|e| format_prefixed_display("lockfile: ", e))?;

    let banner_man = Manifest::parse(
        "[package]\nname = \"banner-lib\"\nversion.workspace = true\nedition.workspace = true\n",
        Some(&defaults),
    )
    .map_err(|e| format_prefixed_display("banner manifest: ", e))?;
    let app_man = Manifest::parse(
        "[package]\nname = \"pipe-app\"\nversion.workspace = true\nedition.workspace = true\n\
         build = \"build.rs\"\n\n\
         [[bin]]\nname = \"pipe-app\"\npath = \"src/main.rs\"\n\n\
         [dependencies]\nbanner-lib = \"0.1.0\"\n",
        Some(&defaults),
    )
    .map_err(|e| format_prefixed_display("app manifest: ", e))?;

    let packages = alloc::vec![
        PackageSourceInput {
            manifest: banner_man,
            source_tree_sha256: cranos_boot_info::digest::sha256(b"banner-lib-v1"),
            has_default_build_rs: false,
        },
        PackageSourceInput {
            manifest: app_man,
            source_tree_sha256: cranos_boot_info::digest::sha256(b"pipe-app-v1"),
            has_default_build_rs: true,
        },
    ];
    let mut plan_cfg = BuildPlanConfig::cranos_default(
        "pipe-app",
        cranos_boot_info::digest::sha256(b"cranos-native-kernel-probe"),
    );
    plan_cfg.root_bin = Some(String::from("pipe-app"));
    let graph = BuildGraph::plan(&lock, &packages, &plan_cfg)
        .map_err(|e| format_prefixed_display("graph plan: ", e))?;

    let pipe_cfg = PipelineConfig {
        link_config: LinkConfig {
            layout: LinkLayout::Standalone,
            entry: String::from("_start"),
            gc_sections: true,
        },
        ..PipelineConfig::default()
    };

    // Run 1: cold compile + native elf_link + elf_loader_policy validation.
    let mut store = MemoryArtifactStore::new();
    let mut backend = KernelNativeProbeBackend;
    let run1 = CargoPipeline::execute(
        &graph,
        &pipe_cfg,
        &mut store,
        &mut backend,
        &[],
        &NeverCancel,
    )
    .map_err(|e| format_prefixed_display("pipeline run 1: ", e))?;
    let bin1 = run1
        .linked_bins
        .first()
        .ok_or_else(|| String::from("pipeline produced no linked binary"))?;
    // Execute the freshly linked static ELF64 binary directly inside a real Ring-3 HeadlessProcess
    // without cloning the ELF vector.
    let worker_cfg = WorkerConfig {
        args: alloc::vec![String::from("pipe-app")],
        env: Vec::new(),
        stdin: Vec::new(),
        memory_limit: 16 << 20,
        stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
        time_budget_ns: 5_000_000_000,
        depth: 0,
    };
    let proc = {
        let elf_entry = store
            .get_verified(&bin1.cache_key)
            .map_err(|_| String::from("linked ELF integrity check failed"))?
            .ok_or_else(|| String::from("linked ELF missing from artifact store"))?;
        HeadlessProcess::load(&elf_entry.bytes, worker_cfg)
            .map_err(|e| join2("Ring-3 load failed: ", &e))?
    };
    #[expect(clippy::result_large_err)]
    let (outcome, _ws) = cranos_runtime::drive(
        worker::run_loaded_worker(proc, Workspace::default()),
        || {
            core::hint::spin_loop();
            Ok(())
        },
    )
    .map_err(|e| join2("Ring-3 execution failed: ", &e))?;
    let ring3_stdout = String::from_utf8_lossy(&outcome.stdout);
    let allocated_after = process::allocated();

    // Persist cache to CRNART01, prove 1-bit tamper rejection in place (0 blob clone), reload,
    // and prove 100% cache hit.
    let mut crnart01_blob = store
        .encode_crnart01()
        .map_err(|e| format_prefixed_display("CRNART01 encode failed: ", e))?;
    if let Some(last) = crnart01_blob.last_mut() {
        *last ^= 0x01;
    }
    let crnart01_tamper_rejected = MemoryArtifactStore::decode_crnart01(&crnart01_blob).is_err();
    if let Some(last) = crnart01_blob.last_mut() {
        *last ^= 0x01;
    }

    let mut reloaded = MemoryArtifactStore::decode_crnart01(&crnart01_blob)
        .map_err(|e| format_prefixed_display("CRNART01 decode failed: ", e))?;
    let run2 = CargoPipeline::execute(
        &graph,
        &pipe_cfg,
        &mut reloaded,
        &mut backend,
        &[],
        &NeverCancel,
    )
    .map_err(|e| format_prefixed_display("pipeline run 2: ", e))?;
    let bin2 = run2
        .linked_bins
        .first()
        .ok_or_else(|| String::from("cached run produced no linked binary"))?;
    let elf_sha256_deterministic =
        bin1.elf_sha256 == bin2.elf_sha256 && run1.reproducible_sha256 == run2.reproducible_sha256;

    let archive_members_loaded = bin1
        .link_stats
        .as_ref()
        .map_or(0, |s| s.archive_members_loaded);

    let mut out = String::with_capacity(640 + ring3_stdout.len());
    write_cargo_pipeline_probe_json(
        &mut out,
        &CargoPipelineProbeView {
            linux_guest_launches,
            total_units: run1.total_units,
            total_waves: run1.total_waves,
            first_run_compiled_units: run1.compiled_units,
            first_run_cached_units: run1.cached_units,
            second_run_compiled_units: run2.compiled_units,
            second_run_cached_units: run2.cached_units,
            archive_members_loaded,
            elf_bytes: bin1.elf_bytes,
            elf_sha256: &bin1.elf_sha256,
            elf_sha256_deterministic,
            loader_regions: bin1.loader_plan.region_count,
            crnart01_bytes: crnart01_blob.len(),
            crnart01_entries: reloaded.entry_count(),
            crnart01_tamper_rejected,
            ring3_exit_code: outcome.exit_code,
            ring3_fault_vector: outcome.fault_vector,
            ring3_syscalls: outcome.syscalls,
            allocated_bytes: allocated_after,
            ring3_stdout: ring3_stdout.as_ref(),
        },
    );
    Ok(out)
}

pub fn run_stage3_frozen_verify_json(body: &str) -> Result<String, String> {
    let val: serde_json::Value = serde_json::from_str(body)
        .map_err(|_| String::from("invalid stage3 verify JSON payload"))?;
    let pin_str = val
        .get("pin")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("missing frozen volume pin"))?;
    let compiler_str = val
        .get("compiler_pin")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(|| String::from("missing compiler_pin"))?;
    let pin = cranos_runtime::toolchain::digest(pin_str).map_err(String::from)?;
    let compiler_pin = cranos_runtime::toolchain::digest(compiler_str).map_err(String::from)?;
    let macro_request = val
        .get("macro_request")
        .and_then(serde_json::Value::as_str)
        .map(String::from);
    let target_macro = val
        .get("macro_worker")
        .and_then(serde_json::Value::as_str)
        .map(String::from);

    fn poll_nvme<T>() -> Result<(), T> {
        crate::nvme::background::poll();
        core::hint::spin_loop();
        Ok(())
    }
    let (loaded, mut inputs) =
        cranos_runtime::drive(toolchain::open_frozen_volume(pin, compiler_pin), poll_nvme)
            .map_err(String::from)?;
    let closure = cranos_runtime::drive(inputs.verify_closure(&loaded.plan), poll_nvme)
        .map_err(String::from)?;

    let mut build_scripts_executed = 0usize;
    let mut build_script_directives = 0usize;
    let mut build_script_generated_files = 0usize;
    let mut build_script_generated_bytes = 0usize;
    let mut last_generated_sha = String::new();

    for i in 0..loaded.plan.unit_count() {
        let Some(bs_spec) = loaded.plan.unit_build_script(i).cloned() else {
            continue;
        };
        let BuildScriptKind::Elf(script_path) = &bs_spec.kind else {
            continue;
        };
        let script_elf = cranos_runtime::drive(inputs.load_build_script(script_path), poll_nvme)
            .map_err(String::from)?;
        let script_ws = cranos_runtime::drive(
            inputs.grant_build_script_workspace(&loaded.plan, i),
            poll_nvme,
        )
        .map_err(String::from)?;
        let script_env = loaded
            .plan
            .build_script_env(i, "/out")
            .map_err(String::from)?;
        let script_cfg = WorkerConfig {
            args: alloc::vec![String::from("build-script-build")],
            env: script_env,
            stdin: Vec::new(),
            memory_limit: 64 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 30_000_000_000,
            depth: 0,
        };
        let script_proc = HeadlessProcess::load(&script_elf, script_cfg)?;
        drop(script_elf);
        let (script_out, script_ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(script_proc, script_ws), poll_nvme)?;
        if script_out.fault_vector.is_some() || script_out.exit_code != 0 {
            return Err(join2(
                "sandboxed build script failed: ",
                String::from_utf8_lossy(&script_out.stderr).trim(),
            ));
        }
        let manifest_dir = loaded.plan.unit_manifest_dir(i).unwrap_or("/");
        let delta = parse_build_script_stdout(
            &script_out.stdout,
            bs_spec.expected_stdout_sha256,
            manifest_dir,
            inputs.index(),
            true,
        )
        .map_err(String::from)?;
        let out_dir_virt = loaded
            .plan
            .unit_out_dir_path(i)
            .unwrap_or_else(|| String::from("/out"));
        let harvested = harvest_build_script_outputs(
            &script_ws_after,
            out_dir_virt.trim_start_matches('/'),
            None,
        )
        .map_err(String::from)?;
        drop(script_ws_after);
        if process::allocated() != 0 {
            return Err(String::from("build script leaked worker memory"));
        }
        build_scripts_executed += 1;
        build_script_directives += delta.directives_applied;
        for h in &harvested {
            build_script_generated_files += 1;
            build_script_generated_bytes += h.bytes;
            last_generated_sha.clear();
            for b in h.sha256 {
                const HEX: &[u8; 16] = b"0123456789abcdef";
                last_generated_sha.push(HEX[(b >> 4) as usize] as char);
                last_generated_sha.push(HEX[(b & 0x0f) as usize] as char);
            }
        }
    }

    let mut macro_workers_executed = 0usize;
    let mut macro_reply_preview = String::new();
    for worker_path in loaded.plan.referenced_macro_workers() {
        let worker_elf = cranos_runtime::drive(inputs.load_macro_worker(worker_path), poll_nvme)
            .map_err(String::from)?;
        let use_custom = macro_request.is_some()
            && target_macro
                .as_deref()
                .is_none_or(|wanted| wanted == worker_path);
        let req_str = if use_custom {
            macro_request.as_deref().unwrap_or("")
        } else {
            "CRNMAC1\n__stage3_probe__\n0\n"
        };
        let mut macro_ws = Workspace::default();
        macro_ws
            .insert_input("request", req_str.as_bytes().to_vec())
            .map_err(|_| String::from("macro probe workspace setup failed"))?;
        let macro_cfg = WorkerConfig {
            args: alloc::vec![String::from("macro")],
            env: Vec::new(),
            stdin: Vec::new(),
            memory_limit: 64 << 20,
            stack_len: cranos_runtime::worker::WORKER_STACK_LEN,
            time_budget_ns: 15_000_000_000,
            depth: 0,
        };
        let macro_proc = HeadlessProcess::load(&worker_elf, macro_cfg)?;
        drop(worker_elf);
        let (outcome, _ws_after) =
            cranos_runtime::drive(worker::run_loaded_worker(macro_proc, macro_ws), poll_nvme)?;
        if outcome.fault_vector.is_some() {
            return Err(join2("isolated proc-macro worker faulted: ", worker_path));
        }
        if use_custom {
            if outcome.exit_code != 0 {
                return Err(join2(
                    "isolated proc-macro worker rejected request: ",
                    String::from_utf8_lossy(&outcome.stderr).trim(),
                ));
            }
            let body = decode_macro_reply(&outcome.stdout).map_err(String::from)?;
            if macro_reply_preview.is_empty() {
                macro_reply_preview.push_str(body);
            }
        } else if outcome.exit_code != 2 || outcome.stderr.as_slice() != b"unknown macro" {
            return Err(join2(
                "isolated proc-macro worker protocol check failed: ",
                worker_path,
            ));
        }
        if process::allocated() != 0 {
            return Err(String::from("proc-macro worker leaked worker memory"));
        }
        macro_workers_executed += 1;
    }

    let worker_allocated_after = process::allocated();
    let arena_bytes_after = mem::vm_arena_used_bytes();
    let payload = serde_json::json!({
        "ok": true,
        "linux_guest_launches": 0u64,
        "units": closure.units,
        "total_source_files": closure.total_source_files,
        "total_source_bytes": closure.total_source_bytes,
        "max_unit_files": closure.max_unit_files,
        "max_unit_source_bytes": closure.max_unit_source_bytes,
        "generated_files": closure.generated_files,
        "generated_bytes": closure.generated_bytes,
        "build_scripts": closure.build_scripts,
        "build_script_elf_bytes": closure.build_script_elf_bytes,
        "build_scripts_executed": build_scripts_executed,
        "build_script_directives": build_script_directives,
        "build_script_generated_files": build_script_generated_files,
        "build_script_generated_bytes": build_script_generated_bytes,
        "last_generated_sha256": last_generated_sha,
        "distinct_macro_workers": closure.distinct_macro_workers,
        "total_macro_worker_bytes": closure.total_macro_worker_bytes,
        "peak_live_macro_workers": closure.peak_live_macro_workers,
        "peak_live_macro_bytes": closure.peak_live_macro_bytes,
        "live_macro_budget_bytes": closure.live_macro_budget_bytes,
        "macro_workers_executed": macro_workers_executed,
        "macro_reply": macro_reply_preview,
        "worker_allocated_after": worker_allocated_after,
        "arena_bytes_after": arena_bytes_after,
    });
    Ok(payload.to_string())
}
