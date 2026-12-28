use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::sync::SpinMutex;

use super::ram_fs::{MAX_RAM_FILE_BYTES, ram_write};
use super::runner::check_script;

const MAX_CUSTOM_TOOLS: usize = 16;

#[derive(Clone, Debug)]
pub struct CustomTool {
    pub name: String,
    pub description: String,
    pub script: String,
}

static CUSTOM_TOOLS: SpinMutex<Vec<CustomTool>> = SpinMutex::new(Vec::new());
static CUSTOM_TOOLS_REV: AtomicU64 = AtomicU64::new(0);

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
