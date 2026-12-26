//! Native Ring-3 static ELF64 linker (`cranos-ld`) running on `x86_64-unknown-cranos` and host
//! cross-linking workflows.
//!
//! Links relocatable `.o` objects and `.rlib`/`.a` archives (including circular
//! `--start-group` / `--end-group` archive sets) into W^X static ELF64 executables without any
//! Linux VM or external linker.
#![cfg_attr(target_os = "zkvm", no_main)]

use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, link};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    ParsedLinkerArgs, parse_linker_args, write_cranos_ld_ok_line_into,
    write_linker_arg_error_into,
};

fn parse_cli_args<'a>(args: &'a [String]) -> Result<ParsedLinkerArgs<'a>, String> {
    parse_linker_args(args).map_err(|err| {
        let mut msg = String::with_capacity(64);
        write_linker_arg_error_into(&mut msg, err);
        msg
    })
}

fn run_link_with_io<'a>(
    args: &'a [String],
    allow_exec: bool,
    mut read_file: impl FnMut(&str) -> Result<Vec<u8>, String>,
    mut write_file: impl FnMut(&str, &[u8]) -> Result<(), String>,
) -> Result<ParsedLinkerArgs<'a>, String> {
    let parsed = parse_cli_args(args)?;
    let _ = (&parsed.library_search_dirs, &parsed.archive_groups);
    if parsed.config.exec_after && !allow_exec {
        return Err(String::from(
            "--exec is only supported on CranOS (zkvm) targets",
        ));
    }
    if parsed.config.exec_after && parsed.config.layout != LinkLayout::Standalone {
        return Err(String::from("--exec requires --layout standalone"));
    }

    let mut loaded: Vec<(&'a str, Vec<u8>)> = Vec::with_capacity(parsed.input_paths.len());
    for &path in &parsed.input_paths {
        let bytes = read_file(path)?;
        loaded.push((path, bytes));
    }
    let link_inputs: Vec<LinkInput<'_>> = loaded
        .iter()
        .map(|(name, bytes)| LinkInput {
            name,
            bytes: bytes.as_slice(),
        })
        .collect();

    let cfg = LinkConfig {
        layout: parsed.config.layout,
        entry: String::from(parsed.config.entry),
        gc_sections: parsed.config.gc_sections,
    };
    let result = link(&link_inputs, &cfg)?;
    write_file(parsed.config.output_path, &result.elf)?;
    let sha_hex = result.sha256_hex();
    let mut summary = String::with_capacity(parsed.config.output_path.len() + 224);
    write_cranos_ld_ok_line_into(
        &mut summary,
        parsed.config.output_path,
        result.elf.len(),
        &result.stats,
        &sha_hex,
    );
    println!("{summary}");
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
        if parsed.config.exec_after {
            let out_path = parsed.config.output_path;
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
