//! CranScript: in-kernel bare-metal systems scripting engine, `/ram` virtual filesystem,
//! and self-registered dynamic tool registry for CranOS.
//!
//! Gives the bare-metal LLM a real, expressive C/Rust-style language with direct fault-trapped
//! Ring-0 hardware bindings (PCIe, MMIO, GPU BAR0/1, MSR, I/O ports, x86_64 JIT) and live GOP
//! framebuffer drawing so it can write, run, debug, and register its own OS programs live.
//!
//! Hosted UI views and generated actions execute directly through
//! `cranos_runtime::cranscript` with explicit `HostedEffectProvider`s and never enter
//! this bare-metal systems provider.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::cranscript::{
    ResourceLimits, SystemsEffectProvider, SystemsExecCtx, Val, exec_program_systems, parse_program,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::kernel_tools_devloop_zim_hotpath::ram_path_matches;
use cranos_runtime::tools_script_mload_hotpath::write_cranscript_audio_played_into;

use crate::acpi;
use crate::cpu;
use crate::ext4;
use crate::fb;
use crate::hda;
use crate::input::{self, InputEvent, KeyCode};
use crate::net;
use crate::nvme;
use crate::power;
use crate::ps2;
use crate::ring0;
use crate::sync::SpinMutex;
use crate::xhci;

// ============================================================================
// In-RAM Virtual Filesystem (`/ram/...`) & Self-Registered Dynamic Tools
// ============================================================================

const MAX_RAM_FILES: usize = 128;
const MAX_RAM_FILE_BYTES: usize = 256 * 1024;
const MAX_CUSTOM_TOOLS: usize = 16;

#[derive(Clone, Debug)]
pub struct CustomTool {
    pub name: String,
    pub description: String,
    pub script: String,
}

static RAM_FILES: SpinMutex<Vec<(String, String)>> = SpinMutex::new(Vec::new());
static CUSTOM_TOOLS: SpinMutex<Vec<CustomTool>> = SpinMutex::new(Vec::new());
static CUSTOM_TOOLS_REV: AtomicU64 = AtomicU64::new(0);
static RAM_FILES_REV: AtomicU64 = AtomicU64::new(0);

fn norm_ram_path(raw: &str) -> String {
    cranos_runtime::builder::normalize_ram_path(raw)
}

pub fn ram_preflight_batch(
    writes: &[(String, String)],
) -> Result<Vec<(String, String)>, &'static str> {
    let existing: Vec<String> = {
        let files = RAM_FILES.lock();
        let mut out = Vec::with_capacity(files.len());
        for (p, _) in files.iter() {
            out.push(p.clone());
        }
        out
    };
    cranos_runtime::builder::preflight_ram_writes(&existing, writes)
}

pub fn ram_commit_batch(writes: &[(String, String)]) -> Result<(), &'static str> {
    if writes.is_empty() {
        return Ok(());
    }
    let planned = ram_preflight_batch(writes)?;
    {
        let mut files = RAM_FILES.lock();
        for (norm, body) in planned {
            if let Some((_, existing)) = files.iter_mut().find(|(p, _)| p == &norm) {
                *existing = body;
            } else {
                files.push((norm, body));
            }
        }
    }
    RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

pub fn ram_write(path: &str, content: &str) -> Result<usize, &'static str> {
    if ram_path_matches("/ram/", path) {
        return Err("filename cannot be empty");
    }
    if content.len() > MAX_RAM_FILE_BYTES {
        return Err("file exceeds 256 KiB /ram limit");
    }
    {
        let mut files = RAM_FILES.lock();
        if let Some((_, body)) = files.iter_mut().find(|(p, _)| ram_path_matches(p, path)) {
            body.clear();
            body.push_str(content);
            drop(files);
            RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
            return Ok(content.len());
        }
        if files.len() >= MAX_RAM_FILES {
            return Err("/ram directory full (max 128 files)");
        }
        files.push((norm_ram_path(path), String::from(content)));
    }
    RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    Ok(content.len())
}

pub fn ram_append(path: &str, content: &str) -> Result<usize, &'static str> {
    if ram_path_matches("/ram/", path) {
        return Err("filename cannot be empty");
    }
    let final_len = {
        let mut files = RAM_FILES.lock();
        if let Some((_, body)) = files.iter_mut().find(|(p, _)| ram_path_matches(p, path)) {
            if body.len().saturating_add(content.len()) > MAX_RAM_FILE_BYTES {
                return Err("file exceeds 256 KiB /ram limit");
            }
            body.push_str(content);
            body.len()
        } else {
            if content.len() > MAX_RAM_FILE_BYTES {
                return Err("file exceeds 256 KiB /ram limit");
            }
            if files.len() >= MAX_RAM_FILES {
                return Err("/ram directory full (max 128 files)");
            }
            files.push((norm_ram_path(path), String::from(content)));
            content.len()
        }
    };
    RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    Ok(final_len)
}

pub fn ram_read(path: &str) -> Option<String> {
    let files = RAM_FILES.lock();
    files
        .iter()
        .find(|(p, _)| ram_path_matches(p, path))
        .map(|(_, c)| c.clone())
}

pub fn ram_list() -> Vec<(String, usize)> {
    let files = RAM_FILES.lock();
    let mut out = Vec::with_capacity(files.len());
    for (p, c) in files.iter() {
        out.push((p.clone(), c.len()));
    }
    out
}

pub fn ram_remove(path: &str) -> bool {
    let removed = {
        let mut files = RAM_FILES.lock();
        let before = files.len();
        files.retain(|(p, _)| !ram_path_matches(p, path));
        files.len() != before
    };
    if removed {
        RAM_FILES_REV.fetch_add(1, Ordering::AcqRel);
    }
    removed
}

/// Lists all `.cs` CranScript programs created by the LLM in `/ram` during this session.
pub fn ram_scripts() -> Vec<String> {
    let files = RAM_FILES.lock();
    let mut out = Vec::with_capacity(files.len());
    for (p, _) in files.iter() {
        if p.ends_with(".cs") {
            out.push(p.clone());
        }
    }
    out
}

pub fn ram_delete(path: &str) -> bool {
    ram_remove(path)
}

/// Atomic compile-before-swap write for `/ram/` scripts (`.cs`) and Ring-3 assembly (`.asm`).
/// On lex, parse, or assembly failure, any existing live `/ram/` file remains untouched in RAM.
pub fn ram_hot_reload(path: &str, content: &str) -> Result<usize, String> {
    if ram_path_matches("/ram/", path) {
        return Err(String::from("filename cannot be empty"));
    }
    if content.len() > MAX_RAM_FILE_BYTES {
        return Err(String::from("file exceeds 256 KiB /ram limit"));
    }
    let trimmed = path.trim();
    if trimmed.ends_with(".cs") {
        let _ = check_script(content)?;
    } else if trimmed.ends_with(".asm") {
        let _ = crate::sandbox::validate_x86_ring3(content)?;
    }
    ram_write(path, content).map_err(String::from)
}

pub fn ram_snapshot() -> Vec<(String, String)> {
    RAM_FILES.lock().clone()
}

pub fn restore_state(files: &[(String, String)], tools: &[CustomTool]) -> (usize, usize) {
    let mut restored_files = 0usize;
    let mut restored_tools = 0usize;
    for (path, body) in files {
        if ram_write(path, body).is_ok() {
            restored_files += 1;
        }
    }
    for tool in tools {
        if register_custom_tool(&tool.name, &tool.description, &tool.script).is_ok() {
            restored_tools += 1;
        }
    }
    (restored_files, restored_tools)
}

pub fn ram_files_rev() -> u64 {
    RAM_FILES_REV.load(Ordering::Acquire)
}

/// Registers or atomically hot-reloads a custom CranScript tool after verifying it parses cleanly.
/// If lexing or parsing fails, any previously registered tool of the same name stays active.
pub fn register_custom_tool(name: &str, description: &str, script: &str) -> Result<(), String> {
    let clean_name = name.trim();
    if clean_name.is_empty()
        || clean_name.len() > 32
        || !clean_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err(String::from(
            "tool name must be 1..32 ASCII alphanumeric/underscore chars",
        ));
    }
    if script.trim().is_empty() || script.len() > MAX_RAM_FILE_BYTES {
        return Err(String::from("script must be non-empty and <= 256 KiB"));
    }
    let _ = check_script(script)?;
    let clean_desc = if description.trim().is_empty() {
        "Custom CranScript tool"
    } else {
        description.trim()
    };
    {
        let mut list = CUSTOM_TOOLS.lock();
        if let Some(existing) = list.iter_mut().find(|t| t.name == clean_name) {
            existing.description.clear();
            existing.description.push_str(clean_desc);
            existing.script.clear();
            existing.script.push_str(script);
        } else {
            if list.len() >= MAX_CUSTOM_TOOLS {
                return Err(String::from("max 16 custom tools registered"));
            }
            list.push(CustomTool {
                name: String::from(clean_name),
                description: String::from(clean_desc),
                script: String::from(script),
            });
        }
    }
    CUSTOM_TOOLS_REV.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

pub fn remove_custom_tool(name: &str) -> bool {
    let clean_name = name.trim();
    let removed = {
        let mut list = CUSTOM_TOOLS.lock();
        let before = list.len();
        list.retain(|t| t.name != clean_name);
        list.len() != before
    };
    if removed {
        CUSTOM_TOOLS_REV.fetch_add(1, Ordering::AcqRel);
    }
    removed
}

/// Concise reference returned by `run_script(arg="hw_docs")` for building bus tools and drivers in CranScript.
pub const HW_PRIMITIVES_DOCS: &str = r##"CranScript Low-Level Hardware, Storage, USB & Module Primitives:
- PCI / ECAM:
  pci_ecam() -> [base, start_bus, end_bus]  (from ACPI MCFG, or [0,0,0])
  pci_read32(bus, dev, func, off) -> u32  (off 0..4095; >= 256 uses PCIe ECAM)
  pci_write32(bus, dev, func, off, val) -> bool  (off 0..4095; F8 unlock required)
- Firmware, Motherboard & Physical Memory (fault-trapped):
  acpi_rsdp() -> phys_addr  (walk XSDT/RSDT -> FACP -> DSDT and SSDT AML tables)
  smbios_addr() -> phys_addr  (SMBIOS 2.1/3.0 entry point: BIOS, board, CPU, caches, slots, TPM, DIMMs)
  efi_mmap() -> [[start, len, kind], ...]  (0=usable,1=reserved,2=acpi,3=mmio,4=kernel,5=model,6=boot)
  gop_info() -> [fb_phys, size, width, height, stride_pixels, format]
  cpu_regs() -> [cr0, cr2, cr3, cr4, efer, xcr0, apic_base]
  mem_read8(phys) / mem_read16(phys) / mem_read32(phys) / mem_read64(phys) -> int
  mem_write64(phys, val) -> bool  (F8 unlock required)
  mmio_map_uc(phys, size) -> bool
  mmio_read32(phys) -> u32
  mmio_write32(phys, val) -> bool  (F8 unlock required)
  gpu_bar0() / gpu_bar1() / gpu_bar3() / jit_arena() -> phys_addr
- DMA, Ring-0 Lock, Port I/O, CPUID & MSR:
  ring0_unlocked() -> bool
  dma_alloc(size, align=4096) -> phys_addr  (zeroed; max 1 MiB/call, 8 MiB total; F8 unlock required)
  io_in8(port) / io_in16(port) / io_in32(port) -> int
  io_out8(port, val) / io_out16(port, val) / io_out32(port, val) -> bool  (F8 unlock required)
  rdmsr(msr) -> u64; wrmsr(msr, val) -> bool  (F8 unlock required)
  cpuid(leaf, sub=0) -> [eax, ebx, ecx, edx]
  exec_x86(asm_or_hex, a0..a3) -> rax  (F8 unlock required)
- Raw xHCI USB (refuses to disturb live bound HID ports):
  usb_controllers() -> [[bus, dev, func, cap_base, max_ports, [connected_ports...]], ...]
  usb_control_in(ctrl_idx, port, bm_req, b_req, w_val, w_idx, len) -> [byte, ...]  (bm_req bit 7 set, len <= 1024)
  usb_control_out(ctrl_idx, port, bm_req, b_req, w_val, w_idx, [byte, ...]) -> bool  (F8 unlock required)
- Ring-3 ELF64 Modules & Raw/Filesystem Storage:
  elf_run(name, a0=0, a1=0) -> json_str  (installed module in /esp/CRANOS.MOD)
  elf_run_last(a0=0, a1=0, a2=0, a3=0) -> rax  (unambiguous app ELF from latest successful vm_exec)
  elf_run_build(build_id, artifact, a0=0, a1=0, a2=0, a3=0) -> rax  (named app ELF from current or pinned vm_exec build)
  block_disks() -> [[idx, name, sector_size, total_sectors], ...]  (NVMe + SATA + USB BOT)
  block_read(disk_idx, byte_offset, len) -> [byte, ...]  (raw bytes, len <= 16384)
  usb_disks() -> [[idx, bus, dev, func, port, label, sector_size, total_sectors], ...]
  ventoy_info() -> str  (active Ventoy ISO mount details, or "none")
  ssd_list(path) -> [name, ...]  (supports ext4, /exfat0/..., /iso0/...)
  ssd_read(path, start_line=1, max_lines=40) -> str  (up to 500 lines / 16 KiB)
  ssd_read_range(path, offset=0, len=4096) -> str  (UTF-8 lossy slice up to 16 KiB)
Save any CranScript tool across reboots via register_tool(name, description, script).
"##;

pub fn custom_tools() -> Vec<CustomTool> {
    CUSTOM_TOOLS.lock().clone()
}

pub fn custom_tools_rev() -> u64 {
    CUSTOM_TOOLS_REV.load(Ordering::Acquire)
}

pub fn find_custom_tool(name: &str) -> Option<CustomTool> {
    CUSTOM_TOOLS.lock().iter().find(|t| t.name == name).cloned()
}

// ============================================================================
// Bare-Metal Systems Effect Provider (`/script` CLI & Custom Tools Only)
// ============================================================================

struct KernelSystemsProvider;

impl KernelSystemsProvider {
    fn poll_key_string() -> String {
        ps2::poll();
        xhci::poll_transfers_only();
        input::poll_serial();
        while let Some(ev) = input::pop() {
            if let InputEvent::KeyDown { key, .. } = ev {
                return match key {
                    KeyCode::Escape => String::from("ESC"),
                    KeyCode::Enter => String::from("ENTER"),
                    KeyCode::Up => String::from("UP"),
                    KeyCode::Down => String::from("DOWN"),
                    KeyCode::Left => String::from("LEFT"),
                    KeyCode::Right => String::from("RIGHT"),
                    KeyCode::Char(' ') => String::from("SPACE"),
                    KeyCode::Char(c) => {
                        let mut buf = [0u8; 4];
                        String::from(c.encode_utf8(&mut buf))
                    }
                    _ => String::new(),
                };
            }
        }
        String::new()
    }
}

impl SystemsEffectProvider for KernelSystemsProvider {
    fn on_step(&mut self, step: usize) {
        if (step & 0x1FFF) == 0 {
            fb::pump_live_mid_inference();
        }
    }

    fn call_system(
        &mut self,
        name: &str,
        args: &[Val],
        ctx: &mut SystemsExecCtx,
    ) -> Option<Result<Val, String>> {
        let res = match name {
            "now_us" => Ok(Val::Int((cpu::now_nanos() / 1_000) as i64)),
            "now_ms" => Ok(Val::Int((cpu::now_nanos() / 1_000_000) as i64)),
            "sleep_ms" => {
                let ms = match args
                    .first()
                    .ok_or("sleep_ms(ms)")
                    .and_then(|v| v.as_i64().map_err(|_| "sleep_ms(ms)"))
                {
                    Ok(v) => v.clamp(0, 5000) as u64,
                    Err(e) => return Some(Err(String::from(e))),
                };
                let until = cpu::now_nanos() + ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    cpu::busy_wait_us(500);
                }
                Ok(Val::Null)
            }
            "file_write" => match (args.first(), args.get(1)) {
                (Some(p), Some(c)) => {
                    let p_s = p.as_str_cow();
                    let c_s = c.as_str_cow();
                    ram_write(&p_s, &c_s)
                        .map(|n| Val::Int(n as i64))
                        .map_err(String::from)
                }
                _ => Err(String::from("file_write(path, text)")),
            },
            "file_read" => match args.first() {
                Some(p) => {
                    let p_s = p.as_str_cow();
                    ram_read(&p_s)
                        .map(Val::Str)
                        .ok_or_else(|| String::from("file not found in /ram"))
                }
                None => Err(String::from("file_read(path)")),
            },
            "file_list" => {
                let listed = ram_list();
                let mut items = Vec::with_capacity(listed.len());
                for (p, _) in listed {
                    items.push(Val::Str(p));
                }
                Ok(Val::List(items))
            }
            "ssd_list" => {
                let p = args
                    .first()
                    .map(Val::as_str_cow)
                    .unwrap_or(Cow::Borrowed("/"));
                let mut vals = Vec::new();
                let list_res = if p.starts_with("/exfat") {
                    crate::exfat::list_dir(&p)
                        .map_err(String::from)
                        .map(|entries| {
                            vals.reserve(entries.len().min(64));
                            for e in entries.into_iter().take(64) {
                                vals.push(Val::Str(e.name));
                            }
                        })
                } else if p.starts_with("/iso") {
                    crate::iso9660::list_dir(&p)
                        .map_err(String::from)
                        .map(|entries| {
                            vals.reserve(entries.len().min(64));
                            for e in entries.into_iter().take(64) {
                                vals.push(Val::Str(e.name));
                            }
                        })
                } else {
                    ext4::list_dir(&p).map_err(String::from).map(|entries| {
                        vals.reserve(entries.len().min(64));
                        for e in entries.into_iter().take(64) {
                            vals.push(Val::Str(e.name));
                        }
                    })
                };
                list_res.map(|()| Val::List(vals))
            }
            "ssd_read" => match args.first() {
                Some(p_val) => {
                    let p = p_val.as_str_cow();
                    let start = args
                        .get(1)
                        .and_then(|v| v.as_i64().ok())
                        .unwrap_or(1)
                        .max(1) as usize;
                    let max_l = args
                        .get(2)
                        .and_then(|v| v.as_i64().ok())
                        .unwrap_or(40)
                        .clamp(1, 500) as usize;
                    let text_res = if p.starts_with("/exfat") {
                        crate::exfat::read_text_file(&p, start, max_l, 16_384).map_err(String::from)
                    } else if p.starts_with("/iso") {
                        crate::iso9660::read_text_file(&p, start, max_l, 16_384)
                            .map_err(String::from)
                    } else {
                        ext4::read_text_file(&p, start, max_l, 16_384).map_err(String::from)
                    };
                    text_res.map(Val::Str)
                }
                None => Err(String::from("ssd_read(path)")),
            },
            "ssd_read_range" => match args.first() {
                Some(p_val) => {
                    let p = p_val.as_str_cow();
                    let offset = args
                        .get(1)
                        .and_then(|v| v.as_i64().ok())
                        .unwrap_or(0)
                        .max(0) as u64;
                    let len = args
                        .get(2)
                        .and_then(|v| v.as_i64().ok())
                        .unwrap_or(4096)
                        .clamp(1, 16_384) as usize;
                    let bytes_res = if p.starts_with("/exfat") {
                        crate::exfat::read_file_range(&p, offset, len).map_err(String::from)
                    } else if p.starts_with("/iso") {
                        crate::iso9660::read_file_range(&p, offset, len).map_err(String::from)
                    } else {
                        ext4::read_file_range(&p, offset, len).map_err(String::from)
                    };
                    bytes_res
                        .map(|(bytes, _)| Val::Str(String::from_utf8_lossy(&bytes).into_owned()))
                }
                None => Err(String::from("ssd_read_range(path,offset,len)")),
            },
            "block_disks" => {
                let count = crate::block::disk_count();
                let mut rows = Vec::with_capacity(count);
                for i in 0..count {
                    if let Some(d) = crate::block::disk_info(i) {
                        rows.push(Val::List(vec![
                            Val::Int(i as i64),
                            Val::Str(d.name),
                            Val::Int(d.sector_size as i64),
                            Val::Int(d.total_sectors as i64),
                        ]));
                    }
                }
                Ok(Val::List(rows))
            }
            "block_read" => (|| {
                let idx = args
                    .first()
                    .ok_or("block_read(disk_idx,byte_offset,len)")?
                    .as_i64()?
                    .max(0) as usize;
                let off = args.get(1).ok_or("block_read")?.as_i64()?.max(0) as u64;
                let len = args.get(2).ok_or("block_read")?.as_i64()?.clamp(0, 16_384) as usize;
                let mut vals = Vec::with_capacity(len);
                if len <= 512 {
                    let mut stack = [0u8; 512];
                    crate::block::read_bytes(idx, off, &mut stack[..len]).map_err(String::from)?;
                    for &b in &stack[..len] {
                        vals.push(Val::Int(b as i64));
                    }
                } else {
                    let mut buf = vec![0u8; len];
                    crate::block::read_bytes(idx, off, &mut buf).map_err(String::from)?;
                    for &b in &buf {
                        vals.push(Val::Int(b as i64));
                    }
                }
                Ok(Val::List(vals))
            })(),
            "usb_disks" => {
                let count = xhci::disk_count();
                let mut rows = Vec::with_capacity(count);
                for i in 0..count {
                    if let Some(d) = xhci::disk_info(i) {
                        rows.push(Val::List(vec![
                            Val::Int(i as i64),
                            Val::Int(d.controller_pci.0 as i64),
                            Val::Int(d.controller_pci.1 as i64),
                            Val::Int(d.controller_pci.2 as i64),
                            Val::Int(d.port as i64),
                            Val::Str(d.vendor_product),
                            Val::Int(d.sector_size as i64),
                            Val::Int(d.total_sectors as i64),
                        ]));
                    }
                }
                Ok(Val::List(rows))
            }
            "ventoy_info" => Ok(Val::Str(crate::iso9660::ventoy_status())),
            "gpu_bar0" => Ok(Val::Int(
                ring0::primary_gpu_bars().map(|b| b.0).unwrap_or(0) as i64,
            )),
            "gpu_bar1" => Ok(Val::Int(
                ring0::primary_gpu_bars().map(|b| b.1).unwrap_or(0) as i64,
            )),
            "gpu_bar3" => Ok(Val::Int(
                ring0::primary_gpu_bars().map(|b| b.2).unwrap_or(0) as i64,
            )),
            "jit_arena" => Ok(Val::Int(ring0::jit_arena_phys() as i64)),
            "pci_read32" => (|| {
                let b = args.first().ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let d = args.get(1).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let f = args.get(2).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let o = args.get(3).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::pci_read32_ext(b, d, f, o) as i64))
            })(),
            "pci_write32" => (|| {
                let b = args.first().ok_or("pci_write32(b,d,f,off,val)")?.as_i64()? as u8;
                let d = args.get(1).ok_or("pci_write32")?.as_i64()? as u8;
                let f = args.get(2).ok_or("pci_write32")?.as_i64()? as u8;
                let o = args.get(3).ok_or("pci_write32")?.as_i64()? as u16;
                let v = args.get(4).ok_or("pci_write32")?.as_i64()? as u32;
                ring0::pci_write32_ext(b, d, f, o, v).map_err(String::from)?;
                Ok(Val::Bool(true))
            })(),
            "mmio_map_uc" => (|| {
                let p = args.first().ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
                let s = args.get(1).ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
                ring0::map_mmio_uc(p, s).map_err(String::from)?;
                Ok(Val::Bool(true))
            })(),
            "mmio_read32" => (|| {
                let p = args.first().ok_or("mmio_read32(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mmio_read32(p)? as i64))
            })(),
            "mmio_write32" => (|| {
                let p = args.first().ok_or("mmio_write32(phys,val)")?.as_i64()? as u64;
                let v = args.get(1).ok_or("mmio_write32(phys,val)")?.as_i64()? as u32;
                ring0::safe_mmio_write32(p, v)?;
                Ok(Val::Bool(true))
            })(),
            "mem_read64" => (|| {
                let p = args.first().ok_or("mem_read64(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read64(p)? as i64))
            })(),
            "mem_write64" => (|| {
                let p = args.first().ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
                let v = args.get(1).ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
                ring0::safe_mem_write64(p, v)?;
                Ok(Val::Bool(true))
            })(),
            "rdmsr" => (|| {
                let m = args.first().ok_or("rdmsr(msr)")?.as_i64()? as u32;
                Ok(Val::Int(ring0::safe_rdmsr(m)? as i64))
            })(),
            "wrmsr" => (|| {
                let m = args.first().ok_or("wrmsr(msr,val)")?.as_i64()? as u32;
                let v = args.get(1).ok_or("wrmsr(msr,val)")?.as_i64()? as u64;
                ring0::safe_wrmsr(m, v)?;
                Ok(Val::Bool(true))
            })(),
            "io_in8" => (|| {
                let p = args.first().ok_or("io_in8(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 1)? as i64))
            })(),
            "io_in32" => (|| {
                let p = args.first().ok_or("io_in32(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 4)? as i64))
            })(),
            "io_out8" => (|| {
                let p = args.first().ok_or("io_out8(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out8(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 1, v)?;
                Ok(Val::Bool(true))
            })(),
            "io_out32" => (|| {
                let p = args.first().ok_or("io_out32(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out32(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 4, v)?;
                Ok(Val::Bool(true))
            })(),
            "cpuid" => (|| {
                let leaf = args.first().ok_or("cpuid(leaf)")?.as_i64()? as u32;
                let sub = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u32;
                let (a, b, c, d) = ring0::cpuid_read(leaf, sub);
                Ok(Val::List(vec![
                    Val::Int(a as i64),
                    Val::Int(b as i64),
                    Val::Int(c as i64),
                    Val::Int(d as i64),
                ]))
            })(),
            "exec_x86" => (|| {
                let code = args.first().ok_or("exec_x86(code, ...)")?.as_str_cow();
                let a0 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a2 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a3 = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let (rax, _, _) = ring0::exec_x86(&code, a0, a1, a2, a3)?;
                Ok(Val::Int(rax as i64))
            })(),
            "acpi_rsdp" => Ok(Val::Int(acpi::rsdp_phys() as i64)),
            "smbios_addr" => Ok(Val::Int(crate::forensics::smbios_phys() as i64)),
            "efi_mmap" => {
                let snap = crate::forensics::memory_map_snapshot();
                let mut rows = Vec::with_capacity(snap.len());
                for (start, len, kind) in snap {
                    rows.push(Val::List(vec![
                        Val::Int(start as i64),
                        Val::Int(len as i64),
                        Val::Int(kind as i64),
                    ]));
                }
                Ok(Val::List(rows))
            }
            "gop_info" => {
                let (phys, size, w, h, stride, fmt) = crate::forensics::gop_framebuffer_info();
                Ok(Val::List(vec![
                    Val::Int(phys as i64),
                    Val::Int(size as i64),
                    Val::Int(w as i64),
                    Val::Int(h as i64),
                    Val::Int(stride as i64),
                    Val::Int(fmt as i64),
                ]))
            }
            "cpu_regs" => {
                let regs = ring0::cpu_control_regs();
                let mut out = Vec::with_capacity(regs.len());
                for r in regs {
                    out.push(Val::Int(r as i64));
                }
                Ok(Val::List(out))
            }
            "pci_ecam" => {
                let (base, start_bus, end_bus) = acpi::find_mcfg_ecam_base().unwrap_or((0, 0, 0));
                Ok(Val::List(vec![
                    Val::Int(base as i64),
                    Val::Int(start_bus as i64),
                    Val::Int(end_bus as i64),
                ]))
            }
            "mem_read8" => (|| {
                let p = args.first().ok_or("mem_read8(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read_le(p, 1)? as i64))
            })(),
            "mem_read16" => (|| {
                let p = args.first().ok_or("mem_read16(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read_le(p, 2)? as i64))
            })(),
            "mem_read32" => (|| {
                let p = args.first().ok_or("mem_read32(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read_le(p, 4)? as i64))
            })(),
            "io_in16" => (|| {
                let p = args.first().ok_or("io_in16(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 2)? as i64))
            })(),
            "io_out16" => (|| {
                let p = args.first().ok_or("io_out16(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out16(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 2, v)?;
                Ok(Val::Bool(true))
            })(),
            "dma_alloc" => (|| {
                let sz = args
                    .first()
                    .ok_or("dma_alloc(size,align?)")?
                    .as_i64()?
                    .max(0) as usize;
                let align = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(4096)
                    .max(1) as usize;
                Ok(Val::Int(ring0::alloc_script_dma(sz, align)? as i64))
            })(),
            "ring0_unlocked" => Ok(Val::Bool(ring0::is_write_unlocked())),
            "usb_controllers" => {
                let ctrls = xhci::controllers_info();
                let mut list = Vec::with_capacity(ctrls.len());
                for (b, d, f, cap, max_p, ports) in ctrls {
                    let mut port_vals = Vec::with_capacity(ports.len());
                    for p in ports {
                        port_vals.push(Val::Int(p as i64));
                    }
                    list.push(Val::List(vec![
                        Val::Int(b as i64),
                        Val::Int(d as i64),
                        Val::Int(f as i64),
                        Val::Int(cap as i64),
                        Val::Int(max_p as i64),
                        Val::List(port_vals),
                    ]));
                }
                Ok(Val::List(list))
            }
            "usb_control_in" => (|| {
                let ctrl = args
                    .first()
                    .ok_or("usb_control_in(ctrl,port,bm,b,val,idx,len)")?
                    .as_i64()?
                    .max(0) as usize;
                let port = args.get(1).ok_or("usb_control_in")?.as_i64()? as u8;
                let bm = args.get(2).ok_or("usb_control_in")?.as_i64()? as u8;
                let br = args.get(3).ok_or("usb_control_in")?.as_i64()? as u8;
                let wv = args.get(4).ok_or("usb_control_in")?.as_i64()? as u16;
                let wi = args.get(5).ok_or("usb_control_in")?.as_i64()? as u16;
                let len = args
                    .get(6)
                    .ok_or("usb_control_in")?
                    .as_i64()?
                    .clamp(0, 1024) as u16;
                if (bm & 0x80) == 0 {
                    return Err(String::from(
                        "usb_control_in requires bm_req bit 7 set (IN)",
                    ));
                }
                let bytes = xhci::raw_control_transfer(ctrl, port, bm, br, wv, wi, &[], len)?;
                let mut out = Vec::with_capacity(bytes.len());
                for b in bytes {
                    out.push(Val::Int(b as i64));
                }
                Ok(Val::List(out))
            })(),
            "usb_control_out" => (|| {
                let ctrl = args
                    .first()
                    .ok_or("usb_control_out(ctrl,port,bm,b,val,idx,bytes)")?
                    .as_i64()?
                    .max(0) as usize;
                let port = args.get(1).ok_or("usb_control_out")?.as_i64()? as u8;
                let bm = args.get(2).ok_or("usb_control_out")?.as_i64()? as u8;
                let br = args.get(3).ok_or("usb_control_out")?.as_i64()? as u8;
                let wv = args.get(4).ok_or("usb_control_out")?.as_i64()? as u16;
                let wi = args.get(5).ok_or("usb_control_out")?.as_i64()? as u16;
                if (bm & 0x80) != 0 {
                    return Err(String::from(
                        "usb_control_out requires bm_req bit 7 clear (OUT)",
                    ));
                }
                let mut payload = if let Some(Val::List(items)) = args.get(6) {
                    let mut buf = Vec::with_capacity(items.len());
                    for it in items {
                        buf.push(it.as_i64()? as u8);
                    }
                    buf
                } else {
                    Vec::new()
                };
                let _ = xhci::raw_control_transfer(ctrl, port, bm, br, wv, wi, &payload, 0)?;
                payload.clear();
                Ok(Val::Bool(true))
            })(),
            "elf_run" => (|| {
                let name = args.first().ok_or("elf_run(name,a0?,a1?)")?.as_str_cow();
                let a0 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                Ok(Val::Str(crate::elf_store::run_module(&name, a0, a1)?))
            })(),
            "elf_run_last" => (|| {
                let a0 = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a2 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a3 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let (_, bytes) = crate::build_service::build_output(None, None, false)?;
                let run = crate::elf_loader::exec_elf64(&bytes, a0, a1, a2, a3, 250)
                    .map_err(|e| format_debug_err("", &e))?;
                Ok(Val::Int(run.rax as i64))
            })(),
            "elf_run_build" => (|| {
                let build_id = args
                    .first()
                    .ok_or("elf_run_build(build_id, artifact, a0?, a1?, a2?, a3?)")?
                    .as_i64()?;
                if build_id <= 0 {
                    return Err(String::from("elf_run_build requires positive build_id"));
                }
                let artifact = args
                    .get(1)
                    .ok_or("elf_run_build(build_id, artifact, a0?, a1?, a2?, a3?)")?
                    .as_str_cow();
                let a0 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a2 = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a3 = args.get(5).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let (_, bytes) = crate::build_service::build_output(
                    Some(build_id as u64),
                    Some(&artifact),
                    false,
                )?;
                let run = crate::elf_loader::exec_elf64(&bytes, a0, a1, a2, a3, 250)
                    .map_err(|e| format_debug_err("", &e))?;
                Ok(Val::Int(run.rax as i64))
            })(),
            "fb_width" | "width" => Ok(Val::Int(fb::canvas_dims().0 as i64)),
            "fb_height" | "height" => Ok(Val::Int(fb::canvas_dims().1 as i64)),
            "fb_begin" | "begin_frame" => {
                fb::canvas_begin_doublebuf();
                Ok(Val::Null)
            }
            "fb_present" | "present" => {
                fb::canvas_present();
                ctx.record_interactive_frame();
                Ok(Val::Null)
            }
            "fb_cursor" | "cursor" => {
                let show = args.first().map(Val::is_truthy).unwrap_or(true);
                fb::canvas_set_cursor(show);
                Ok(Val::Null)
            }
            "fb_rgb" | "rgb" => (|| {
                let r = args.first().ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                let g = args.get(1).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                let b = args.get(2).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                Ok(Val::Int(((r << 16) | (g << 8) | b) as i64))
            })(),
            "fb_clear" | "clear" => {
                let rgb = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(0x0A0E17) as u32;
                fb::canvas_clear(rgb);
                Ok(Val::Null)
            }
            "fb_pixel" | "pixel" => (|| {
                let x = args.first().ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
                let rgb = args.get(2).ok_or("fb_pixel(x,y,rgb)")?.as_i64()? as u32;
                fb::canvas_pixel(x, y, rgb);
                Ok(Val::Null)
            })(),
            "fb_rect" | "rect" => (|| {
                let x = args.first().ok_or("fb_rect(x,y,w,h,rgb)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_rect")?.as_i64()?;
                let w = args.get(2).ok_or("fb_rect")?.as_i64()?;
                let h = args.get(3).ok_or("fb_rect")?.as_i64()?;
                let rgb = args.get(4).ok_or("fb_rect")?.as_i64()? as u32;
                fb::canvas_rect(x, y, w, h, rgb);
                Ok(Val::Null)
            })(),
            "fb_grad_v" | "grad_v" => (|| {
                let x = args.first().ok_or("fb_grad_v(x,y,w,h,c0,c1)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_grad_v")?.as_i64()?;
                let w = args.get(2).ok_or("fb_grad_v")?.as_i64()?;
                let h = args.get(3).ok_or("fb_grad_v")?.as_i64()?;
                let c0 = args.get(4).ok_or("fb_grad_v")?.as_i64()? as u32;
                let c1 = args.get(5).ok_or("fb_grad_v")?.as_i64()? as u32;
                fb::canvas_grad_v(x, y, w, h, c0, c1);
                Ok(Val::Null)
            })(),
            "fb_line" | "line" => (|| {
                let x0 = args.first().ok_or("fb_line(x0,y0,x1,y1,rgb)")?.as_i64()?;
                let y0 = args.get(1).ok_or("fb_line")?.as_i64()?;
                let x1 = args.get(2).ok_or("fb_line")?.as_i64()?;
                let y1 = args.get(3).ok_or("fb_line")?.as_i64()?;
                let rgb = args.get(4).ok_or("fb_line")?.as_i64()? as u32;
                fb::canvas_line(x0, y0, x1, y1, rgb);
                Ok(Val::Null)
            })(),
            "fb_circle" | "circle" => (|| {
                let cx = args.first().ok_or("fb_circle(cx,cy,r,rgb)")?.as_i64()?;
                let cy = args.get(1).ok_or("fb_circle")?.as_i64()?;
                let r = args.get(2).ok_or("fb_circle")?.as_i64()?;
                let rgb = args.get(3).ok_or("fb_circle")?.as_i64()? as u32;
                fb::canvas_circle(cx, cy, r, rgb);
                Ok(Val::Null)
            })(),
            "fb_fill_circle" | "fill_circle" => (|| {
                let cx = args
                    .first()
                    .ok_or("fb_fill_circle(cx,cy,r,rgb)")?
                    .as_i64()?;
                let cy = args.get(1).ok_or("fb_fill_circle")?.as_i64()?;
                let r = args.get(2).ok_or("fb_fill_circle")?.as_i64()?;
                let rgb = args.get(3).ok_or("fb_fill_circle")?.as_i64()? as u32;
                fb::canvas_fill_circle(cx, cy, r, rgb);
                Ok(Val::Null)
            })(),
            "fb_tri" | "tri" => (|| {
                let x0 = args
                    .first()
                    .ok_or("fb_tri(x0,y0,x1,y1,x2,y2,rgb)")?
                    .as_i64()?;
                let y0 = args.get(1).ok_or("fb_tri")?.as_i64()?;
                let x1 = args.get(2).ok_or("fb_tri")?.as_i64()?;
                let y1 = args.get(3).ok_or("fb_tri")?.as_i64()?;
                let x2 = args.get(4).ok_or("fb_tri")?.as_i64()?;
                let y2 = args.get(5).ok_or("fb_tri")?.as_i64()?;
                let rgb = args.get(6).ok_or("fb_tri")?.as_i64()? as u32;
                fb::canvas_tri(x0, y0, x1, y1, x2, y2, rgb);
                Ok(Val::Null)
            })(),
            "fb_fill_tri" | "fill_tri" => (|| {
                let x0 = args
                    .first()
                    .ok_or("fb_fill_tri(x0,y0,x1,y1,x2,y2,rgb)")?
                    .as_i64()?;
                let y0 = args.get(1).ok_or("fb_fill_tri")?.as_i64()?;
                let x1 = args.get(2).ok_or("fb_fill_tri")?.as_i64()?;
                let y1 = args.get(3).ok_or("fb_fill_tri")?.as_i64()?;
                let x2 = args.get(4).ok_or("fb_fill_tri")?.as_i64()?;
                let y2 = args.get(5).ok_or("fb_fill_tri")?.as_i64()?;
                let rgb = args.get(6).ok_or("fb_fill_tri")?.as_i64()? as u32;
                fb::canvas_fill_tri(x0, y0, x1, y1, x2, y2, rgb);
                Ok(Val::Null)
            })(),
            "fb_raycast" | "raycast" => (|| {
                let px = args
                    .first()
                    .ok_or("fb_raycast(px,py,ang,map,mw,mh,vx,vy,vw,vh)")?
                    .as_f64()?;
                let py = args.get(1).ok_or("fb_raycast")?.as_f64()?;
                let ang = args.get(2).ok_or("fb_raycast")?.as_f64()?;
                let map = args.get(3).ok_or("fb_raycast")?.as_str_cow();
                let mw = args.get(4).ok_or("fb_raycast")?.as_i64()?.clamp(1, 64) as usize;
                let mh = args.get(5).ok_or("fb_raycast")?.as_i64()?.clamp(1, 64) as usize;
                let vx = args.get(6).and_then(|v| v.as_i64().ok()).unwrap_or(0);
                let vy = args.get(7).and_then(|v| v.as_i64().ok()).unwrap_or(0);
                let (fw, fh) = fb::canvas_dims();
                let vw = args
                    .get(8)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(fw as i64);
                let vh = args
                    .get(9)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(fh as i64);
                fb::canvas_raycast(px, py, ang, &map, mw, mh, vx, vy, vw, vh);
                Ok(Val::Null)
            })(),
            "fb_text" | "text" => (|| {
                let x = args
                    .first()
                    .ok_or("fb_text(x,y,text,rgb,scale)")?
                    .as_i64()?;
                let y = args.get(1).ok_or("fb_text")?.as_i64()?;
                let text = args.get(2).ok_or("fb_text")?.as_str_cow();
                let rgb = args
                    .get(3)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(0xF8FAFC) as u32;
                let sc = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(2);
                fb::canvas_text(x, y, &text, rgb, sc);
                Ok(Val::Null)
            })(),
            "audio_ready" => Ok(Val::Bool(hda::is_ready())),
            "audio_beep" => (|| {
                let freq = args.first().ok_or("audio_beep(freq,ms)")?.as_f64()?;
                let ms = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(180)
                    .clamp(15, 3000) as u32;
                let dur =
                    hda::play_tone_blocking(freq, ms, hda::WaveKind::Sine).map_err(String::from)?;
                Ok(Val::Int(dur as i64))
            })(),
            "audio_wave" => (|| {
                let freq = args.first().ok_or("audio_wave(freq,ms,wave)")?.as_f64()?;
                let ms = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(180)
                    .clamp(15, 3000) as u32;
                let w = args
                    .get(2)
                    .map(Val::as_str_cow)
                    .unwrap_or(Cow::Borrowed("sine"));
                let dur = hda::play_tone_blocking(freq, ms, hda::WaveKind::parse(&w))
                    .map_err(String::from)?;
                Ok(Val::Int(dur as i64))
            })(),
            "audio_sfx" => (|| {
                let freq = args.first().ok_or("audio_sfx(freq,ms,wave)")?.as_f64()?;
                let ms = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(80)
                    .clamp(15, 2000) as u32;
                let w = args
                    .get(2)
                    .map(Val::as_str_cow)
                    .unwrap_or(Cow::Borrowed("square"));
                Ok(Val::Bool(hda::play_sfx_async(
                    freq,
                    ms,
                    hda::WaveKind::parse(&w),
                )))
            })(),
            "audio_chord" => (|| {
                let spec = args
                    .first()
                    .ok_or("audio_chord(spec,ms,wave)")?
                    .as_str_cow();
                let ms = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(180)
                    .clamp(15, 2000) as u32;
                let w = args
                    .get(2)
                    .map(Val::as_str_cow)
                    .unwrap_or(Cow::Borrowed("sine"));
                Ok(Val::Bool(hda::play_chord_async(
                    &spec,
                    ms,
                    hda::WaveKind::parse(&w),
                )))
            })(),
            "audio_drum" => (|| {
                let kind = args
                    .first()
                    .ok_or("audio_drum(kick|snare|hihat|clap|tom)")?
                    .as_str_cow();
                Ok(Val::Bool(hda::play_drum_async(&kind)))
            })(),
            "audio_play" => (|| {
                let melody = args.first().ok_or("audio_play(melody)")?.as_str_cow();
                let w = args
                    .get(1)
                    .map(Val::as_str_cow)
                    .unwrap_or(Cow::Borrowed("sine"));
                let (n, dur) =
                    hda::play_melody(&melody, hda::WaveKind::parse(&w)).map_err(String::from)?;
                let mut out = String::with_capacity(32);
                write_cranscript_audio_played_into(&mut out, n, dur);
                Ok(Val::Str(out))
            })(),
            "audio_stop" => {
                hda::stop();
                Ok(Val::Null)
            }
            "task_value" => (|| {
                let name = args.first().ok_or("task_value(name, field)")?.as_str_cow();
                let field = args.get(1).ok_or("expected peak or latest")?.as_str_cow();
                Ok(crate::tasks::value(&name, &field)?.map_or(Val::Null, |v| Val::Int(v as i64)))
            })(),
            "temp_cpu" => Ok(power::snapshot()
                .temp_c
                .map_or(Val::Null, |v| Val::Int(v as i64))),
            "temp_gpu" => Ok(power::snapshot()
                .gpu_temp_c
                .map_or(Val::Null, |v| Val::Int(v as i64))),
            "cpu_mhz" => {
                let mhz = power::snapshot().pstate_mhz;
                Ok(if mhz == 0 {
                    Val::Null
                } else {
                    Val::Int(mhz as i64)
                })
            }
            "fan_cpu" => Ok(power::snapshot()
                .fan_duty
                .map_or(Val::Null, |d| Val::Int(((d as u32 * 100) / 255) as i64))),
            "fan_gpu" => Ok(power::snapshot()
                .gpu_fan_duty
                .map_or(Val::Null, |d| Val::Int(((d as u32 * 100) / 255) as i64))),
            "rand" => {
                let max = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(1000)
                    .max(1) as u64;
                Ok(Val::Int((ctx.next_rand() % max) as i64))
            }
            "key_poll" => Ok(Val::Str(Self::poll_key_string())),
            "wait_key" => {
                let ms = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(3000)
                    .clamp(0, 15000) as u64;
                let until = cpu::now_nanos() + ms * 1_000_000;
                loop {
                    let k = Self::poll_key_string();
                    if !k.is_empty() || cpu::now_nanos() >= until {
                        return Some(Ok(Val::Str(k)));
                    }
                    fb::pump_live_mid_inference();
                    cpu::busy_wait_us(2_000);
                }
            }
            "mouse_x" => Ok(Val::Int(fb::live_cursor_pos().0 as i64)),
            "mouse_y" => Ok(Val::Int(fb::live_cursor_pos().1 as i64)),
            "mouse_btn" => Ok(Val::Int(input::live_mouse_buttons() as i64)),
            "net_ip" => Ok(Val::Str(net::ip_string())),
            "net_info" => Ok(Val::Str(net::info_report())),
            "net_ping" => (|| {
                let target = args.first().ok_or("net_ping(target[,count])")?.as_str_cow();
                let cnt = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(2) as usize;
                Ok(Val::Str(net::ping(&target, cnt).map_err(String::from)?))
            })(),
            "net_arp_scan" => net::arp_scan_lan().map(Val::Str).map_err(String::from),
            "net_sniff" => (|| {
                let ms = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(800)
                    .clamp(100, 3000) as u64;
                Ok(Val::Str(net::sniff_wire(ms).map_err(String::from)?))
            })(),
            "net_http_get" => (|| {
                let url = args.first().ok_or("net_http_get(url)")?.as_str_cow();
                Ok(Val::Str(net::http_get(&url).map_err(String::from)?))
            })(),
            "nvme_smart" => Ok(Val::Str(nvme::smart_and_gpt_report())),
            "acpi_audit" => Ok(Val::Str(acpi::audit_tables_report())),
            _ => return None,
        };
        Some(res)
    }
}

pub struct ScriptRunResult {
    pub output: String,
    pub return_val: String,
    pub steps: usize,
    pub elapsed_us: u64,
    pub drew_canvas: bool,
    pub interactive_canvas: bool,
}

pub struct ScriptRunError {
    pub message: String,
    pub drew_canvas: bool,
    pub interactive_canvas: bool,
}

/// Lexes and parses a CranScript program with zero side effects, returning statement count.
pub fn check_script(code: &str) -> Result<usize, String> {
    parse_program(code).map(|p| p.stmt_count())
}

/// Runs a bare-metal systems CranScript program with `arg`, `PI`, and `TAU` pre-bound.
/// Always reports canvas dirty flags on both Ok and Err so the UI repaints cleanly.
pub fn run_script(code: &str, arg_str: Option<&str>) -> Result<ScriptRunResult, ScriptRunError> {
    let program = parse_program(code).map_err(|message| ScriptRunError {
        message,
        drew_canvas: false,
        interactive_canvas: false,
    })?;
    let globals = [("arg", Val::Str(String::from(arg_str.unwrap_or(""))))];
    let seed = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
    let mut provider = KernelSystemsProvider;
    fb::canvas_begin_script();
    let t0 = cpu::now_nanos();
    let exec_res = exec_program_systems(
        &program,
        ResourceLimits::systems_kernel(),
        &globals,
        seed,
        &mut provider,
    );
    hda::stop();
    let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    let (drew_canvas, interactive_canvas) = fb::canvas_end_script();
    let out = exec_res.map_err(|message| ScriptRunError {
        message,
        drew_canvas,
        interactive_canvas,
    })?;
    Ok(ScriptRunResult {
        output: out.output,
        return_val: out.return_val,
        steps: out.steps,
        elapsed_us,
        drew_canvas,
        interactive_canvas,
    })
}
