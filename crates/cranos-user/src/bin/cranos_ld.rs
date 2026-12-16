//! Native Ring-3 static ELF64 linker (`cranos-ld`) running on `x86_64-unknown-cranos`.
//!
//! Links relocatable `.o` objects and `.rlib`/`.a` archives from the scoped worker workspace
//! via `INT 0x81` into W^X static ELF64 executables without any Linux VM or external linker.
#![no_main]

#[path = "../pal.rs"]
mod pal;
#[path = "../worker_abi.rs"]
mod sys;

mod mem {
    use core::alloc::{GlobalAlloc, Layout};
    use core::cell::UnsafeCell;
    use core::ptr::NonNull;
    use core::sync::atomic::{AtomicBool, Ordering};
    use linked_list_allocator::Heap;

    const MAX_ARENAS: usize = 16;
    const MIN_GROW_BYTES: usize = 16 << 20;

    pub struct MmapAllocator {
        lock: AtomicBool,
        arenas: UnsafeCell<[Heap; MAX_ARENAS]>,
    }

    unsafe impl Sync for MmapAllocator {}

    #[global_allocator]
    pub static ALLOCATOR: MmapAllocator = MmapAllocator {
        lock: AtomicBool::new(false),
        arenas: UnsafeCell::new([const { Heap::empty() }; MAX_ARENAS]),
    };

    impl MmapAllocator {
        fn lock(&self) {
            while self
                .lock
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
            {
                core::hint::spin_loop();
            }
        }

        fn unlock(&self) {
            self.lock.store(false, Ordering::Release);
        }
    }

    unsafe impl GlobalAlloc for MmapAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            self.lock();
            let arenas = unsafe { &mut *self.arenas.get() };
            for arena in arenas.iter_mut() {
                if arena.size() > 0
                    && let Ok(ptr) = arena.allocate_first_fit(layout)
                {
                    self.unlock();
                    return ptr.as_ptr();
                }
            }
            let need = layout
                .size()
                .saturating_add(layout.align())
                .saturating_add(4096)
                .max(MIN_GROW_BYTES);
            let pages = need.div_ceil(crate::sys::WORKER_PAGE);
            let va = crate::sys::mmap(pages);
            if va <= 0 {
                self.unlock();
                return core::ptr::null_mut();
            }
            let added = pages * crate::sys::WORKER_PAGE;
            let ptr = va as *mut u8;
            for arena in arenas.iter_mut() {
                if arena.size() == 0 {
                    unsafe { arena.init(ptr, added) };
                    let res = arena
                        .allocate_first_fit(layout)
                        .map_or(core::ptr::null_mut(), NonNull::as_ptr);
                    self.unlock();
                    return res;
                }
            }
            let _ = crate::sys::munmap(va as u64, pages);
            self.unlock();
            core::ptr::null_mut()
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            let Some(nn) = NonNull::new(ptr) else {
                return;
            };
            self.lock();
            let arenas = unsafe { &mut *self.arenas.get() };
            for arena in arenas.iter_mut() {
                if arena.size() > 0 && ptr >= arena.bottom() && ptr < arena.top() {
                    unsafe { arena.deallocate(nn, layout) };
                    break;
                }
            }
            self.unlock();
        }
    }
}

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
            return Err(format!("short write on '{path}' at {off}/{} (rc={n})", data.len()));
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
        "CRANOS_LD_OK out={} bytes={} entry={:#x} code={} rodata={} data={} bss={} got={} kept={} dropped={} ar={}",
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

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(version: u64) -> ! {
    if version != sys::WORKER_ABI_VERSION {
        sys::exit(2);
    }
    pal::enable_headless();
    match run_cli() {
        Ok(()) => sys::exit(0),
        Err(msg) => {
            eprintln!("cranos-ld: error: {msg}");
            sys::exit(1);
        }
    }
}
