//! Native Ring-3 static ELF64 linker (`cranos-ld`) running on `x86_64-unknown-cranos`.
//!
//! Links relocatable `.o` objects and `.rlib`/`.a` archives from the scoped worker workspace
//! via `INT 0x81` into W^X static ELF64 executables without any Linux VM or external linker.
#![cfg_attr(target_os = "zkvm", no_main)]

#[cfg(not(target_os = "zkvm"))]
fn main() {}

#[cfg(target_os = "zkvm")]
mod hosted {
    use cranos_hosted::sys;
    use cranos_runtime::elf_link::{LinkConfig, LinkInput, LinkLayout, link};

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
        let mut layout = LinkLayout::Standalone;
        let mut entry = String::from("_start");
        let mut gc_sections = true;
        let mut exec_after = false;
        let mut output_path: Option<String> = None;
        let mut input_paths: Vec<String> = Vec::new();

        let mut i = 1usize;
        while i < args.len() {
            match args[i].as_str() {
                "--layout" => {
                    i += 1;
                    let v = args.get(i).ok_or("missing value after --layout")?;
                    layout = match v.as_str() {
                        "sandbox" => LinkLayout::Sandbox,
                        "standalone" => LinkLayout::Standalone,
                        "kernel" => LinkLayout::Kernel,
                        other => return Err(format!("unknown --layout '{other}'")),
                    };
                }
                "--entry" | "-e" => {
                    i += 1;
                    entry = args.get(i).ok_or("missing value after --entry")?.clone();
                }
                "--no-gc" => gc_sections = false,
                "--gc-sections" => gc_sections = true,
                "--exec" => exec_after = true,
                "-o" | "--output" => {
                    i += 1;
                    output_path = Some(args.get(i).ok_or("missing value after -o")?.clone());
                }
                other if other.starts_with('-') => {
                    return Err(format!("unknown flag '{other}'"));
                }
                path => input_paths.push(path.to_string()),
            }
            i += 1;
        }

        let out_path = output_path.ok_or("missing required -o <output.elf>")?;
        if input_paths.is_empty() {
            return Err(String::from("no input .o or .rlib files specified"));
        }

        let mut loaded: Vec<(String, Vec<u8>)> = Vec::with_capacity(input_paths.len());
        for path in input_paths {
            let bytes = read_workspace_file(&path)?;
            loaded.push((path, bytes));
        }
        let link_inputs: Vec<LinkInput<'_>> = loaded
            .iter()
            .map(|(name, bytes)| LinkInput {
                name: name.as_str(),
                bytes: bytes.as_slice(),
            })
            .collect();

        let cfg = LinkConfig {
            layout,
            entry,
            gc_sections,
        };
        let result = link(&link_inputs, &cfg)?;
        write_workspace_file(&out_path, &result.elf)?;
        println!(
            "CRANOS_LD_OK out={} bytes={} entry={:#x} code={} rodata={} data={} bss={} got={} kept={} dropped={} ar={} sha256={}",
            out_path,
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
        if exec_after {
            if layout != LinkLayout::Standalone {
                return Err(String::from("--exec requires --layout standalone"));
            }
            let req = sys::encode_spawn_request(&out_path, &[out_path.as_str()], &[]);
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
