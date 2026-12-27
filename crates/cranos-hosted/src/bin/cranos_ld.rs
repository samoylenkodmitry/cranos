//! Native Ring-3 static ELF64 linker (`cranos-ld`) running on `x86_64-unknown-cranos` and host
//! cross-linking workflows.
//!
//! Links relocatable `.o` objects and `.rlib`/`.a` archives (including circular
//! `--start-group` / `--end-group` archive sets) into W^X static ELF64 executables without any
//! Linux VM or external linker.
#![cfg_attr(target_os = "zkvm", no_main)]

use core::ops::Range;

use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, LinkScratch, link_into};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    ParsedLinkerConfig, parse_linker_args_into, write_cranos_ld_ok_line_into,
    write_linker_arg_error_into,
};

#[derive(Default)]
struct LinkWorkspace<'a> {
    input_paths: Vec<&'a str>,
    library_search_dirs: Vec<&'a str>,
    archive_groups: Vec<Range<usize>>,
    file_bytes: Vec<u8>,
    file_spans: Vec<Range<usize>>,
    scratch: LinkScratch,
    out_elf: Vec<u8>,
    entry_buf: String,
    summary: String,
}

fn write_sha256_hex_stack<'b>(digest: &[u8; 32], buf: &'b mut [u8; 64]) -> &'b str {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let (pairs, _) = buf.as_chunks_mut::<2>();
    for (dst, &byte) in pairs.iter_mut().zip(digest.iter()) {
        dst[0] = HEX[(byte >> 4) as usize];
        dst[1] = HEX[(byte & 0x0f) as usize];
    }
    core::str::from_utf8(buf).unwrap_or("")
}

fn emit_summary_line(line: &str) {
    #[cfg(not(target_os = "zkvm"))]
    {
        use std::io::Write as _;
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(line.as_bytes());
        let _ = out.write_all(b"\n");
    }
    #[cfg(target_os = "zkvm")]
    {
        println!("{line}");
    }
}

fn run_link_with_io<'a>(
    args: &'a [String],
    allow_exec: bool,
    mut read_file_into: impl FnMut(&str, &mut Vec<u8>) -> Result<(), String>,
    mut write_file: impl FnMut(&str, &[u8]) -> Result<(), String>,
) -> Result<ParsedLinkerConfig<'a>, String> {
    let mut ws = LinkWorkspace::default();
    let cfg_parsed = parse_linker_args_into(
        args,
        &mut ws.input_paths,
        &mut ws.library_search_dirs,
        &mut ws.archive_groups,
    )
    .map_err(|err| {
        let mut msg = String::with_capacity(64);
        write_linker_arg_error_into(&mut msg, err);
        msg
    })?;
    let _ = (&ws.library_search_dirs, &ws.archive_groups);
    if cfg_parsed.exec_after && !allow_exec {
        return Err(String::from(
            "--exec is only supported on CranOS (zkvm) targets",
        ));
    }
    if cfg_parsed.exec_after && cfg_parsed.layout != LinkLayout::Standalone {
        return Err(String::from("--exec requires --layout standalone"));
    }

    ws.file_bytes.clear();
    ws.file_spans.clear();
    ws.file_spans.reserve(ws.input_paths.len());
    for &path in &ws.input_paths {
        let start = ws.file_bytes.len();
        read_file_into(path, &mut ws.file_bytes)?;
        ws.file_spans.push(start..ws.file_bytes.len());
    }

    let mut link_inputs: Vec<LinkInput<'_>> = Vec::with_capacity(ws.input_paths.len());
    for (&name, span) in ws.input_paths.iter().zip(&ws.file_spans) {
        link_inputs.push(LinkInput {
            name,
            bytes: &ws.file_bytes[span.start..span.end],
        });
    }

    ws.entry_buf.clear();
    ws.entry_buf.push_str(cfg_parsed.entry);
    let cfg = LinkConfig {
        layout: cfg_parsed.layout,
        entry: core::mem::take(&mut ws.entry_buf),
        gc_sections: cfg_parsed.gc_sections,
    };
    let stats = link_into(
        &link_inputs,
        &cfg,
        usize::MAX,
        &mut ws.scratch,
        &mut ws.out_elf,
    )?;
    ws.entry_buf = cfg.entry;
    write_file(cfg_parsed.output_path, &ws.out_elf)?;

    let mut sha_buf = [0u8; 64];
    let sha_hex = write_sha256_hex_stack(&stats.output_sha256, &mut sha_buf);
    write_cranos_ld_ok_line_into(
        &mut ws.summary,
        cfg_parsed.output_path,
        ws.out_elf.len(),
        &stats,
        sha_hex,
    );
    emit_summary_line(&ws.summary);
    Ok(cfg_parsed)
}

#[cfg(not(target_os = "zkvm"))]
fn read_host_file_into(path: &str, out: &mut Vec<u8>) -> Result<(), String> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(path).map_err(|e| format!("cannot read '{path}': {e}"))?;
    if let Ok(meta) = file.metadata()
        && let Ok(len) = usize::try_from(meta.len())
    {
        out.reserve(len);
    }
    file.read_to_end(out)
        .map_err(|e| format!("cannot read '{path}': {e}"))?;
    Ok(())
}

#[cfg(not(target_os = "zkvm"))]
fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run_link_with_io(&args, false, read_host_file_into, |path, data| {
        std::fs::write(path, data).map_err(|e| format!("cannot write '{path}': {e}"))
    }) {
        Ok(_) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("cranos-ld: error: {msg}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(target_os = "zkvm")]
mod hosted {
    use super::run_link_with_io;
    use cranos_hosted::sys;

    fn read_workspace_file_into(path: &str, out: &mut Vec<u8>) -> Result<(), String> {
        let size = sys::stat(path);
        if size < 0 {
            return Err(format!("cannot stat '{path}' (errno={size})"));
        }
        let fd = sys::open(path, sys::O_RDONLY);
        if fd < 0 {
            return Err(format!("cannot open '{path}' (errno={fd})"));
        }
        let total = size as usize;
        let start = out.len();
        out.resize(start + total, 0);
        let mut off = 0usize;
        while off < total {
            let n = sys::read(fd as u64, &mut out[start + off..start + total]);
            if n <= 0 {
                out.truncate(start);
                let _ = sys::close(fd as u64);
                return Err(format!("short read on '{path}' at {off}/{total} (rc={n})"));
            }
            off += n as usize;
        }
        let _ = sys::close(fd as u64);
        Ok(())
    }

    fn write_workspace_file(path: &str, data: &[u8]) -> Result<(), String> {
        let fd = sys::open(path, sys::O_WRONLY | sys::O_CREAT | sys::O_TRUNC);
        if fd < 0 {
            return Err(format!("cannot create '{path}' (errno={fd})"));
        }
        let mut off = 0usize;
        while off < data.len() {
            let n = sys::write(fd as u64, &data[off..]);
            if n <= 0 {
                let _ = sys::close(fd as u64);
                return Err(format!(
                    "short write on '{path}' at {off}/{} (rc={n})",
                    data.len()
                ));
            }
            off += n as usize;
        }
        let _ = sys::close(fd as u64);
        Ok(())
    }

    fn run_cli() -> Result<(), String> {
        let args: Vec<String> = std::env::args().collect();
        let parsed = run_link_with_io(&args, true, read_workspace_file_into, write_workspace_file)?;
        if parsed.exec_after {
            let out_path = parsed.output_path;
            let req = sys::encode_spawn_request(out_path, &[out_path], &[]);
            let mut reply_buf = [0u8; 4096];
            let n = sys::spawn_wait(&req, &mut reply_buf);
            if n < 0 {
                return Err(format!("spawn_wait('{out_path}') failed (errno={n})"));
            }
            let rep = sys::decode_spawn_reply(&reply_buf[..n as usize])
                .map_err(|e| format!("bad spawn reply (errno={e})"))?;
            let out_text = String::from_utf8_lossy(&rep.stdout);
            let err_text = String::from_utf8_lossy(&rep.stderr);
            println!(
                "CRANOS_LD_EXEC rc={} fault={} stdout={} stderr={}",
                rep.exit_code,
                rep.fault_vector,
                out_text.trim(),
                err_text.trim(),
            );
            if rep.fault_vector != 0 || rep.exit_code != 0 {
                return Err(format!(
                    "linked binary '{}' exited with rc={} fault={}",
                    out_path, rep.exit_code, rep.fault_vector
                ));
            }
        }
        Ok(())
    }

    fn run_entry() -> i32 {
        match run_cli() {
            Ok(()) => 0,
            Err(msg) => {
                eprintln!("cranos-ld: error: {msg}");
                1
            }
        }
    }

    #[unsafe(no_mangle)]
    #[unsafe(link_section = ".text.boot")]
    pub extern "C" fn _start(version: u64) -> ! {
        // SAFETY: _start is the sole Ring-3 worker entry point invoked by the kernel.
        unsafe { cranos_hosted::run(version, run_entry) }
    }
}
