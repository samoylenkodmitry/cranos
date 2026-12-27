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
use cranos_runtime::openai_sse::push_u64_dec;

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

#[inline]
fn push_i64_dec(out: &mut String, val: i64) {
    if val < 0 {
        out.push('-');
    }
    push_u64_dec(out, val.unsigned_abs());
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

fn collect_cli_args() -> Vec<String> {
    let iter = std::env::args();
    let mut args = Vec::with_capacity(iter.size_hint().0);
    for arg in iter {
        args.push(arg);
    }
    args
}

#[cfg(not(target_os = "zkvm"))]
fn io_error_kind_label(kind: std::io::ErrorKind) -> &'static str {
    use std::io::ErrorKind;
    match kind {
        ErrorKind::NotFound => "entity not found",
        ErrorKind::PermissionDenied => "permission denied",
        ErrorKind::ConnectionRefused => "connection refused",
        ErrorKind::ConnectionReset => "connection reset",
        ErrorKind::ConnectionAborted => "connection aborted",
        ErrorKind::NotConnected => "not connected",
        ErrorKind::AddrInUse => "address in use",
        ErrorKind::AddrNotAvailable => "address not available",
        ErrorKind::BrokenPipe => "broken pipe",
        ErrorKind::AlreadyExists => "entity already exists",
        ErrorKind::WouldBlock => "operation would block",
        ErrorKind::InvalidInput => "invalid input parameter",
        ErrorKind::InvalidData => "invalid data",
        ErrorKind::TimedOut => "timed out",
        ErrorKind::WriteZero => "write zero",
        ErrorKind::Interrupted => "operation interrupted",
        ErrorKind::Unsupported => "unsupported",
        ErrorKind::UnexpectedEof => "unexpected end of file",
        ErrorKind::OutOfMemory => "out of memory",
        _ => "I/O error",
    }
}

#[cfg(not(target_os = "zkvm"))]
fn host_io_error(verb: &str, path: &str, err: &std::io::Error) -> String {
    let label = io_error_kind_label(err.kind());
    let mut out = String::with_capacity(verb.len() + path.len() + label.len() + 32);
    out.push_str(verb);
    out.push_str(" '");
    out.push_str(path);
    out.push_str("': ");
    out.push_str(label);
    if let Some(code) = err.raw_os_error() {
        out.push_str(" (os error ");
        push_i64_dec(&mut out, i64::from(code));
        out.push(')');
    }
    out
}

#[cfg(not(target_os = "zkvm"))]
fn read_host_file_into(path: &str, out: &mut Vec<u8>) -> Result<(), String> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(path).map_err(|e| host_io_error("cannot read", path, &e))?;
    if let Ok(meta) = file.metadata()
        && let Ok(len) = usize::try_from(meta.len())
    {
        out.reserve(len);
    }
    file.read_to_end(out)
        .map_err(|e| host_io_error("cannot read", path, &e))?;
    Ok(())
}

#[cfg(not(target_os = "zkvm"))]
fn main() -> std::process::ExitCode {
    let args = collect_cli_args();
    match run_link_with_io(&args, false, read_host_file_into, |path, data| {
        std::fs::write(path, data).map_err(|e| host_io_error("cannot write", path, &e))
    }) {
        Ok(_) => std::process::ExitCode::SUCCESS,
        Err(msg) => {
            use std::io::Write as _;
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(b"cranos-ld: error: ");
            let _ = err.write_all(msg.as_bytes());
            let _ = err.write_all(b"\n");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(target_os = "zkvm")]
mod hosted {
    use super::{collect_cli_args, push_i64_dec, run_link_with_io};
    use cranos_hosted::sys;
    use cranos_runtime::openai_sse::push_u64_dec;
    use cranos_runtime::zim_core;

    fn path_errno_err(prefix: &str, path: &str, code: i64) -> String {
        let mut out = String::with_capacity(prefix.len() + path.len() + 32);
        out.push_str(prefix);
        out.push_str(" '");
        out.push_str(path);
        out.push_str("' (errno=");
        push_i64_dec(&mut out, code);
        out.push(')');
        out
    }

    fn short_io_err(kind: &str, path: &str, off: usize, total: usize, rc: i64) -> String {
        let mut out = String::with_capacity(kind.len() + path.len() + 64);
        out.push_str(kind);
        out.push_str(" '");
        out.push_str(path);
        out.push_str("' at ");
        push_u64_dec(&mut out, off as u64);
        out.push('/');
        push_u64_dec(&mut out, total as u64);
        out.push_str(" (rc=");
        push_i64_dec(&mut out, rc);
        out.push(')');
        out
    }

    fn read_workspace_file_into(path: &str, out: &mut Vec<u8>) -> Result<(), String> {
        let size = sys::stat(path);
        if size < 0 {
            return Err(path_errno_err("cannot stat", path, size));
        }
        let fd = sys::open(path, sys::O_RDONLY);
        if fd < 0 {
            return Err(path_errno_err("cannot open", path, fd));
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
                return Err(short_io_err("short read on", path, off, total, n));
            }
            off += n as usize;
        }
        let _ = sys::close(fd as u64);
        Ok(())
    }

    fn write_workspace_file(path: &str, data: &[u8]) -> Result<(), String> {
        let fd = sys::open(path, sys::O_WRONLY | sys::O_CREAT | sys::O_TRUNC);
        if fd < 0 {
            return Err(path_errno_err("cannot create", path, fd));
        }
        let mut off = 0usize;
        while off < data.len() {
            let n = sys::write(fd as u64, &data[off..]);
            if n <= 0 {
                let _ = sys::close(fd as u64);
                return Err(short_io_err("short write on", path, off, data.len(), n));
            }
            off += n as usize;
        }
        let _ = sys::close(fd as u64);
        Ok(())
    }

    fn push_trimmed_utf8_lossy(out: &mut String, bytes: &[u8], scratch: &mut String) {
        if let Ok(valid) = core::str::from_utf8(bytes) {
            out.push_str(valid.trim());
            return;
        }
        scratch.clear();
        scratch.reserve(bytes.len());
        zim_core::push_utf8_lossy(scratch, bytes);
        out.push_str(scratch.trim());
    }

    fn run_cli() -> Result<(), String> {
        let args = collect_cli_args();
        let parsed = run_link_with_io(&args, true, read_workspace_file_into, write_workspace_file)?;
        if parsed.exec_after {
            let out_path = parsed.output_path;
            let req = sys::encode_spawn_request(out_path, &[out_path], &[]);
            let mut reply_buf = [0u8; 4096];
            let n = sys::spawn_wait(&req, &mut reply_buf);
            if n < 0 {
                let mut msg = String::with_capacity(out_path.len() + 44);
                msg.push_str("spawn_wait('");
                msg.push_str(out_path);
                msg.push_str("') failed (errno=");
                push_i64_dec(&mut msg, n);
                msg.push(')');
                return Err(msg);
            }
            let rep = sys::decode_spawn_reply(&reply_buf[..n as usize]).map_err(|e| {
                let mut msg = String::with_capacity(40);
                msg.push_str("bad spawn reply (errno=");
                push_i64_dec(&mut msg, e);
                msg.push(')');
                msg
            })?;
            let mut scratch = String::new();
            let mut line = String::with_capacity(64 + rep.stdout.len() + rep.stderr.len());
            line.push_str("CRANOS_LD_EXEC rc=");
            push_i64_dec(&mut line, i64::from(rep.exit_code));
            line.push_str(" fault=");
            push_u64_dec(&mut line, u64::from(rep.fault_vector));
            line.push_str(" stdout=");
            push_trimmed_utf8_lossy(&mut line, &rep.stdout, &mut scratch);
            line.push_str(" stderr=");
            push_trimmed_utf8_lossy(&mut line, &rep.stderr, &mut scratch);
            println!("{line}");
            if rep.fault_vector != 0 || rep.exit_code != 0 {
                let mut msg = String::with_capacity(out_path.len() + 64);
                msg.push_str("linked binary '");
                msg.push_str(out_path);
                msg.push_str("' exited with rc=");
                push_i64_dec(&mut msg, i64::from(rep.exit_code));
                msg.push_str(" fault=");
                push_u64_dec(&mut msg, u64::from(rep.fault_vector));
                return Err(msg);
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
