//! Native Ring-3 static ELF64 linker (`cranos-ld`) running on `x86_64-unknown-cranos` and host
//! cross-linking workflows.
//!
//! Links relocatable `.o` objects and `.rlib`/`.a` archives (including circular
//! `--start-group` / `--end-group` archive sets) into W^X static ELF64 executables without any
//! Linux VM or external linker.
#![cfg_attr(target_os = "zkvm", no_main)]

use core::ops::Range;
use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, link};

struct CliArgs {
    layout: LinkLayout,
    entry: String,
    gc_sections: bool,
    exec_after: bool,
    output_path: String,
    input_paths: Vec<String>,
    library_search_dirs: Vec<String>,
    archive_groups: Vec<Range<usize>>,
}

fn parse_layout(val: &str) -> Result<LinkLayout, String> {
    match val {
        "sandbox" => Ok(LinkLayout::Sandbox),
        "standalone" => Ok(LinkLayout::Standalone),
        "kernel" => Ok(LinkLayout::Kernel),
        other => Err(format!("unknown --layout '{other}'")),
    }
}

fn validate_z_option(opt: &str) -> Result<(), String> {
    match opt {
        // CranOS static ELF64 emission unconditionally enforces W^X page separation and NX stack.
        "noexecstack" | "relro" | "now" | "separate-code" => Ok(()),
        "execstack" => Err(String::from(
            "-z execstack is forbidden: CranOS enforces strict W^X",
        )),
        other => Err(format!("unsupported -z option '{other}'")),
    }
}

fn parse_cli_args(args: &[String]) -> Result<CliArgs, String> {
    let mut layout = LinkLayout::Standalone;
    let mut entry = String::from("_start");
    let mut gc_sections = true;
    let mut exec_after = false;
    let mut output_path: Option<String> = None;
    let mut input_paths: Vec<String> = Vec::new();
    let mut library_search_dirs: Vec<String> = Vec::new();
    let mut archive_groups: Vec<Range<usize>> = Vec::new();
    let mut open_group_start: Option<usize> = None;

    let mut i = 1usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "--layout" => {
                i += 1;
                let v = args.get(i).ok_or("missing value after --layout")?;
                layout = parse_layout(v)?;
            }
            "--entry" | "-e" => {
                i += 1;
                entry = args.get(i).ok_or("missing value after --entry")?.clone();
            }
            "--no-gc" | "--no-gc-sections" => gc_sections = false,
            "--gc-sections" => gc_sections = true,
            "--exec" => exec_after = true,
            "-o" | "--output" => {
                i += 1;
                output_path = Some(args.get(i).ok_or("missing value after -o")?.clone());
            }
            "--start-group" | "-(" => {
                if open_group_start.is_some() {
                    return Err(String::from("nested --start-group is not allowed"));
                }
                open_group_start = Some(input_paths.len());
            }
            "--end-group" | "-)" => {
                let Some(start) = open_group_start.take() else {
                    return Err(String::from(
                        "unmatched --end-group without preceding --start-group",
                    ));
                };
                archive_groups.push(start..input_paths.len());
            }
            "-Bstatic" | "--Bstatic" | "-static" | "--static" | "-nostdlib" | "--strip-debug"
            | "-S" | "--eh-frame-hdr" | "--as-needed" | "--no-as-needed" | "--no-undefined" => {}
            "-flavor" | "--flavor" => {
                i += 1;
                let flavor = args.get(i).ok_or("missing value after -flavor")?;
                if flavor != "gnu" {
                    return Err(format!("unsupported linker flavor '{flavor}'"));
                }
            }
            "-L" | "--library-path" => {
                i += 1;
                let dir = args.get(i).ok_or("missing value after -L")?;
                library_search_dirs.push(dir.clone());
            }
            "-z" => {
                i += 1;
                let opt = args.get(i).ok_or("missing value after -z")?;
                validate_z_option(opt)?;
            }
            "-Bdynamic" | "--Bdynamic" | "-shared" | "--shared" | "-pie" | "--pie" => {
                return Err(format!(
                    "dynamic/shared linking flag '{arg}' is not supported by static cranos-ld"
                ));
            }
            other if other.starts_with("--layout=") => {
                layout = parse_layout(&other["--layout=".len()..])?;
            }
            other if other.starts_with("--entry=") => {
                let v = &other["--entry=".len()..];
                if v.is_empty() {
                    return Err(String::from("empty value in --entry="));
                }
                entry = v.to_string();
            }
            other if other.starts_with("--output=") => {
                let v = &other["--output=".len()..];
                if v.is_empty() {
                    return Err(String::from("empty value in --output="));
                }
                output_path = Some(v.to_string());
            }
            other if other.starts_with("-o") && other.len() > 2 => {
                output_path = Some(other[2..].to_string());
            }
            other if other.starts_with("--flavor=") => {
                let flavor = &other["--flavor=".len()..];
                if flavor != "gnu" {
                    return Err(format!("unsupported linker flavor '{flavor}'"));
                }
            }
            other if other.starts_with("--library-path=") => {
                library_search_dirs.push(other["--library-path=".len()..].to_string());
            }
            other if other.starts_with("-L") && other.len() > 2 => {
                library_search_dirs.push(other[2..].to_string());
            }
            other if other.starts_with("-z") && other.len() > 2 => {
                validate_z_option(&other[2..])?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown flag '{other}'"));
            }
            path => input_paths.push(path.to_string()),
        }
        i += 1;
    }

    if open_group_start.is_some() {
        return Err(String::from("unclosed --start-group (missing --end-group)"));
    }

    let output_path = output_path.ok_or("missing required -o <output.elf>")?;
    if input_paths.is_empty() {
        return Err(String::from("no input .o or .rlib files specified"));
    }

    Ok(CliArgs {
        layout,
        entry,
        gc_sections,
        exec_after,
        output_path,
        input_paths,
        library_search_dirs,
        archive_groups,
    })
}

fn run_link_with_io(
    args: &[String],
    allow_exec: bool,
    mut read_file: impl FnMut(&str) -> Result<Vec<u8>, String>,
    mut write_file: impl FnMut(&str, &[u8]) -> Result<(), String>,
) -> Result<CliArgs, String> {
    let parsed = parse_cli_args(args)?;
    let _ = (&parsed.library_search_dirs, &parsed.archive_groups);
    if parsed.exec_after && !allow_exec {
        return Err(String::from(
            "--exec is only supported on CranOS (zkvm) targets",
        ));
    }
    if parsed.exec_after && parsed.layout != LinkLayout::Standalone {
        return Err(String::from("--exec requires --layout standalone"));
    }

    let mut loaded: Vec<(String, Vec<u8>)> = Vec::with_capacity(parsed.input_paths.len());
    for path in &parsed.input_paths {
        let bytes = read_file(path)?;
        loaded.push((path.clone(), bytes));
    }
    let link_inputs: Vec<LinkInput<'_>> = loaded
        .iter()
        .map(|(name, bytes)| LinkInput {
            name: name.as_str(),
            bytes: bytes.as_slice(),
        })
        .collect();

    let cfg = LinkConfig {
        layout: parsed.layout,
        entry: parsed.entry.clone(),
        gc_sections: parsed.gc_sections,
    };
    let result = link(&link_inputs, &cfg)?;
    write_file(&parsed.output_path, &result.elf)?;
    println!(
        "CRANOS_LD_OK out={} bytes={} entry={:#x} code={} rodata={} data={} bss={} got={} kept={} dropped={} ar={} sha256={}",
        parsed.output_path,
        result.elf.len(),
        result.stats.entry_va,
        result.stats.code_bytes,
        result.stats.rodata_bytes,
        result.stats.data_bytes,
        result.stats.bss_bytes,
        result.stats.got_entries,
        result.stats.sections_kept,
        result.stats.sections_discarded,
        result.stats.archive_members_loaded,
        result.sha256_hex(),
    );
    Ok(parsed)
}

#[cfg(not(target_os = "zkvm"))]
fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match run_link_with_io(
        &args,
        false,
        |path| std::fs::read(path).map_err(|e| format!("cannot read '{path}': {e}")),
        |path, data| std::fs::write(path, data).map_err(|e| format!("cannot write '{path}': {e}")),
    ) {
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

    fn read_workspace_file(path: &str) -> Result<Vec<u8>, String> {
        let size = sys::stat(path);
        if size < 0 {
            return Err(format!("cannot stat '{path}' (errno={size})"));
        }
        let fd = sys::open(path, sys::O_RDONLY);
        if fd < 0 {
            return Err(format!("cannot open '{path}' (errno={fd})"));
        }
        let total = size as usize;
        let mut out = vec![0u8; total];
        let mut off = 0usize;
        while off < total {
            let n = sys::read(fd as u64, &mut out[off..]);
            if n <= 0 {
                let _ = sys::close(fd as u64);
                return Err(format!("short read on '{path}' at {off}/{total} (rc={n})"));
            }
            off += n as usize;
        }
        let _ = sys::close(fd as u64);
        Ok(out)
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
        let parsed = run_link_with_io(&args, true, read_workspace_file, write_workspace_file)?;
        if parsed.exec_after {
            let out_path = parsed.output_path.as_str();
            let req = sys::encode_spawn_request(out_path, &[out_path], &[]);
            let mut reply_buf = vec![0u8; 4096];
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
