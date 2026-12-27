//! CranScript: in-kernel bare-metal systems scripting engine, `/ram` virtual filesystem,
//! and self-registered dynamic tool registry for CranOS.
//!
//! Gives the bare-metal LLM a real, expressive C/Rust-style language with direct fault-trapped
//! Ring-0 hardware bindings (PCIe, MMIO, GPU BAR0/1, MSR, I/O ports, x86_64 JIT) and live GOP
//! framebuffer drawing so it can write, run, debug, and register its own OS programs live.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use cranos_runtime::kernel_pass3_drv_script_tools_cfg_hotpath::{
    CowFuncTable, build_closure_scopes, flatten_scopes_into,
};
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    format_parser_expected_err, write_host_field_err_into, write_host_method_err_into,
    write_quoted_suffix_err_into, write_unknown_script_fn_err_into,
};

use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    ram_path_matches, write_index_oob_err_into, write_step_limit_err_into,
    write_undefined_var_err_into, write_unexpected_char_err_into, write_unknown_control_err_into,
};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::tool_json_hotpath::{
    parse_underscored_f64, parse_underscored_i64_or_u64, parse_underscored_u64_radix,
    write_cranscript_float_into, write_i64_dec_into,
};
use cranos_runtime::tools_script_mload_hotpath::{
    append_cranscript_print_line_into, write_cranscript_audio_played_into,
    write_cranscript_hex_into,
};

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
// CranScript Lexer & AST
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok<'a> {
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    Ident(&'a str),
    KwLet,
    KwFn,
    KwIf,
    KwElse,
    KwWhile,
    KwFor,
    KwIn,
    KwReturn,
    KwBreak,
    KwContinue,
    KwTrue,
    KwFalse,
    KwNull,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    DotDot,
    Plus,
    Minus,
    Star,
    Slash,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    Percent,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    AndAnd,
    OrOr,
    Bang,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Eof,
}

fn lex<'a>(src: &'a str) -> Result<Vec<Tok<'a>>, String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::with_capacity(b.len() / 4 + 4);
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'"' || c == b'\'' {
            let q = c;
            i += 1;
            let fast_start = i;
            while i < b.len() && b[i] != q && b[i] != b'\\' {
                i += 1;
            }
            if i < b.len() && b[i] == q {
                out.push(Tok::Str(Cow::Borrowed(&src[fast_start..i])));
                i += 1;
                continue;
            }
            let mut s = String::with_capacity((i - fast_start) + 16);
            if i > fast_start {
                s.push_str(&src[fast_start..i]);
            }
            while i < b.len() && b[i] != q {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 1;
                    match b[i] {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        b'\'' => s.push('\''),
                        other => s.push(other as char),
                    }
                    i += 1;
                } else {
                    let span_start = i;
                    while i < b.len() && b[i] != q && b[i] != b'\\' {
                        i += 1;
                    }
                    s.push_str(&src[span_start..i]);
                }
            }
            if i >= b.len() {
                return Err(String::from("unterminated string literal"));
            }
            i += 1;
            out.push(Tok::Str(Cow::Owned(s)));
            continue;
        }
        if c == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X' | b'b' | b'B')) {
            let radix = if matches!(b[i + 1], b'x' | b'X') {
                16
            } else {
                2
            };
            i += 2;
            let start = i;
            while i < b.len()
                && (b[i] == b'_'
                    || (radix == 16 && b[i].is_ascii_hexdigit())
                    || (radix == 2 && (b[i] == b'0' || b'1' == b[i])))
            {
                i += 1;
            }
            let v = parse_underscored_u64_radix(&src[start..i], radix)
                .ok_or_else(|| String::from("invalid hex/bin literal"))?;
            out.push(Tok::Int(v as i64));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                i += 1;
            }
            if i < b.len() && b[i] == b'.' && b.get(i + 1).is_some_and(|n| n.is_ascii_digit()) {
                is_float = true;
                i += 1;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                    i += 1;
                }
            }
            let raw = &src[start..i];
            if is_float {
                let v = parse_underscored_f64(raw).ok_or_else(|| String::from("bad float"))?;
                out.push(Tok::Float(v));
            } else {
                let v =
                    parse_underscored_i64_or_u64(raw).ok_or_else(|| String::from("bad integer"))?;
                out.push(Tok::Int(v));
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            let tok = match ident {
                "let" | "var" => Tok::KwLet,
                "fn" | "def" | "function" => Tok::KwFn,
                "if" => Tok::KwIf,
                "else" => Tok::KwElse,
                "while" => Tok::KwWhile,
                "for" => Tok::KwFor,
                "in" => Tok::KwIn,
                "return" => Tok::KwReturn,
                "break" => Tok::KwBreak,
                "continue" => Tok::KwContinue,
                "true" => Tok::KwTrue,
                "false" => Tok::KwFalse,
                "null" | "none" => Tok::KwNull,
                _ => Tok::Ident(ident),
            };
            out.push(tok);
            continue;
        }
        let next = b.get(i + 1).copied();
        let (tok, adv) = match (c, next) {
            (b'.', Some(b'.')) => (Tok::DotDot, 2),
            (b'.', _) => (Tok::Dot, 1),
            (b'=', Some(b'=')) => (Tok::EqEq, 2),
            (b'!', Some(b'=')) => (Tok::BangEq, 2),
            (b'<', Some(b'=')) => (Tok::Le, 2),
            (b'>', Some(b'=')) => (Tok::Ge, 2),
            (b'<', Some(b'<')) => (Tok::Shl, 2),
            (b'>', Some(b'>')) => (Tok::Shr, 2),
            (b'&', Some(b'&')) => (Tok::AndAnd, 2),
            (b'|', Some(b'|')) => (Tok::OrOr, 2),
            (b'+', Some(b'=')) => (Tok::PlusEq, 2),
            (b'-', Some(b'=')) => (Tok::MinusEq, 2),
            (b'*', Some(b'=')) => (Tok::StarEq, 2),
            (b'/', Some(b'=')) => (Tok::SlashEq, 2),
            (b'(', _) => (Tok::LParen, 1),
            (b')', _) => (Tok::RParen, 1),
            (b'{', _) => (Tok::LBrace, 1),
            (b'}', _) => (Tok::RBrace, 1),
            (b'[', _) => (Tok::LBracket, 1),
            (b']', _) => (Tok::RBracket, 1),
            (b',', _) => (Tok::Comma, 1),
            (b';', _) => (Tok::Semi, 1),
            (b'+', _) => (Tok::Plus, 1),
            (b'-', _) => (Tok::Minus, 1),
            (b'*', _) => (Tok::Star, 1),
            (b'/', _) => (Tok::Slash, 1),
            (b'%', _) => (Tok::Percent, 1),
            (b'&', _) => (Tok::Amp, 1),
            (b'|', _) => (Tok::Pipe, 1),
            (b'^', _) => (Tok::Caret, 1),
            (b'!', _) => (Tok::Bang, 1),
            (b'=', _) => (Tok::Eq, 1),
            (b'<', _) => (Tok::Lt, 1),
            (b'>', _) => (Tok::Gt, 1),
            _ => {
                let mut msg = String::new();
                write_unexpected_char_err_into(&mut msg, c as char);
                return Err(msg);
            }
        };
        out.push(tok);
        i += adv;
    }
    out.push(Tok::Eof);
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Copy, Debug)]
enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
enum Expr {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Null,
    Var(String),
    List(Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    MethodCall(Box<Expr>, String, Vec<Expr>),
    Field(Box<Expr>, String),
    Closure(Rc<Vec<String>>, Rc<Vec<Stmt>>),
    If(Box<Expr>, Vec<Stmt>, Vec<Stmt>),
}

impl Expr {
    #[inline]
    fn is_side_effect_free(&self) -> bool {
        match self {
            Expr::Int(_)
            | Expr::Float(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Var(_) => true,
            Expr::Unary(_, inner) => inner.is_side_effect_free(),
            Expr::Binary(_, lhs, rhs) => lhs.is_side_effect_free() && rhs.is_side_effect_free(),
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ScriptProgram {
    stmts: Vec<Stmt>,
}

impl ScriptProgram {
    pub(crate) fn stmt_count(&self) -> usize {
        self.stmts.len()
    }

    // Resolve direct constructor calls without evaluating any script or hardware
    // primitive. A callback parameter or local closure can also be callable.
    // Ordinary CranScript primitives are lowercase and resolve at runtime.
    pub(crate) fn check_constructors(&self, known: &[&str]) -> Result<(), String> {
        #[derive(Default)]
        struct Names<'a> {
            bound: Vec<&'a str>,
            called: Vec<&'a str>,
        }
        impl<'a> Names<'a> {
            fn insert_bound(&mut self, name: &'a str) {
                if !self.bound.contains(&name) {
                    self.bound.push(name);
                }
            }
            fn insert_called(&mut self, name: &'a str) {
                if !self.called.contains(&name) {
                    self.called.push(name);
                }
            }
            fn block(&mut self, body: &'a [Stmt]) {
                for stmt in body {
                    match stmt {
                        Stmt::FnDef(name, args, body) => {
                            self.insert_bound(name);
                            for arg in args.iter() {
                                self.insert_bound(arg.as_str());
                            }
                            self.block(body);
                        }
                        Stmt::Let(name, e) | Stmt::Assign(name, e) => {
                            self.insert_bound(name);
                            self.expr(e);
                        }
                        Stmt::Expr(e) | Stmt::Return(Some(e)) => self.expr(e),
                        Stmt::IndexAssign(_, a, b) => {
                            self.expr(a);
                            self.expr(b);
                        }
                        Stmt::If(e, a, b) => {
                            self.expr(e);
                            self.block(a);
                            self.block(b);
                        }
                        Stmt::While(e, body) => {
                            self.expr(e);
                            self.block(body);
                        }
                        Stmt::ForRange(_, a, b, body) => {
                            self.expr(a);
                            self.expr(b);
                            self.block(body);
                        }
                        Stmt::Return(None) | Stmt::Break | Stmt::Continue => {}
                    }
                }
            }
            fn expr(&mut self, expr: &'a Expr) {
                match expr {
                    Expr::Call(name, args) => {
                        if name.starts_with(|c: char| c.is_ascii_uppercase()) {
                            self.insert_called(name);
                        }
                        for e in args {
                            self.expr(e);
                        }
                    }
                    Expr::MethodCall(receiver, _, args) => {
                        self.expr(receiver);
                        for e in args {
                            self.expr(e);
                        }
                    }
                    Expr::List(items) => {
                        for e in items {
                            self.expr(e);
                        }
                    }
                    Expr::Closure(params, body) => {
                        for p in params.iter() {
                            self.insert_bound(p.as_str());
                        }
                        self.block(body);
                    }
                    Expr::Unary(_, e) | Expr::Field(e, _) => self.expr(e),
                    Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                        self.expr(a);
                        self.expr(b);
                    }
                    Expr::If(e, a, b) => {
                        self.expr(e);
                        self.block(a);
                        self.block(b);
                    }
                    Expr::Var(_)
                    | Expr::Int(_)
                    | Expr::Float(_)
                    | Expr::Str(_)
                    | Expr::Bool(_)
                    | Expr::Null => {}
                }
            }
        }
        let mut names = Names::default();
        names.block(&self.stmts);
        for name in &names.called {
            if !names.bound.contains(name) && !known.contains(name) {
                let mut msg = String::with_capacity(32 + name.len());
                write_unknown_control_err_into(&mut msg, name);
                return Err(msg);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    IndexAssign(String, Expr, Expr),
    Expr(Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    ForRange(String, Expr, Expr, Vec<Stmt>),
    FnDef(String, Rc<Vec<String>>, Rc<Vec<Stmt>>),
    Return(Option<Expr>),
    Break,
    Continue,
}

struct Parser<'a> {
    toks: Vec<Tok<'a>>,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Tok<'a> {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    #[inline]
    fn bump(&mut self) {
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
    }

    fn eat(&mut self, want: &Tok<'a>) -> bool {
        if self.peek() == want {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, want: &Tok<'a>) -> Result<(), String> {
        if self.eat(want) {
            Ok(())
        } else {
            Err(format_parser_expected_err(want, self.peek()))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match *self.peek() {
            Tok::Ident(s) => {
                self.pos += 1;
                Ok(String::from(s))
            }
            ref other => Err(format_debug_err("expected identifier, got ", other)),
        }
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while *self.peek() != Tok::Eof {
            while self.eat(&Tok::Semi) {}
            if *self.peek() == Tok::Eof {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&Tok::LBrace)?;
        let mut stmts = Vec::new();
        while *self.peek() != Tok::RBrace && *self.peek() != Tok::Eof {
            while self.eat(&Tok::Semi) {}
            if *self.peek() == Tok::RBrace {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&Tok::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek() {
            Tok::KwLet => {
                self.bump();
                let name = self.expect_ident()?;
                self.expect(&Tok::Eq)?;
                let e = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Let(name, e))
            }
            Tok::KwFn => {
                self.bump();
                let name = self.expect_ident()?;
                self.expect(&Tok::LParen)?;
                let mut params = Vec::new();
                while *self.peek() != Tok::RParen && *self.peek() != Tok::Eof {
                    params.push(self.expect_ident()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RParen)?;
                let body = self.parse_block()?;
                Ok(Stmt::FnDef(name, Rc::new(params), Rc::new(body)))
            }
            Tok::KwIf => {
                self.bump();
                let cond = self.parse_expr()?;
                let then_b = self.parse_block()?;
                let else_b = if self.eat(&Tok::KwElse) {
                    if *self.peek() == Tok::KwIf {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Stmt::If(cond, then_b, else_b))
            }
            Tok::KwWhile => {
                self.bump();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While(cond, body))
            }
            Tok::KwFor => {
                self.bump();
                let var = self.expect_ident()?;
                self.expect(&Tok::KwIn)?;
                let start = self.parse_expr()?;
                self.expect(&Tok::DotDot)?;
                let end = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::ForRange(var, start, end, body))
            }
            Tok::KwReturn => {
                self.bump();
                if matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) {
                    self.eat(&Tok::Semi);
                    Ok(Stmt::Return(None))
                } else {
                    let e = self.parse_expr()?;
                    self.eat(&Tok::Semi);
                    Ok(Stmt::Return(Some(e)))
                }
            }
            Tok::KwBreak => {
                self.bump();
                self.eat(&Tok::Semi);
                Ok(Stmt::Break)
            }
            Tok::KwContinue => {
                self.bump();
                self.eat(&Tok::Semi);
                Ok(Stmt::Continue)
            }
            Tok::Ident(_) => {
                // Check assignment `x = expr`, compound `x +=/-=/*=//= expr`, or `x[i] = expr`
                let compound_op = match self.toks.get(self.pos + 1) {
                    Some(Tok::PlusEq) => Some(BinOp::Add),
                    Some(Tok::MinusEq) => Some(BinOp::Sub),
                    Some(Tok::StarEq) => Some(BinOp::Mul),
                    Some(Tok::SlashEq) => Some(BinOp::Div),
                    _ => None,
                };
                if let Some(op) = compound_op {
                    let name = self.expect_ident()?;
                    self.pos += 1;
                    let rhs = self.parse_expr()?;
                    self.eat(&Tok::Semi);
                    let lhs = Expr::Var(name.clone());
                    return Ok(Stmt::Assign(
                        name,
                        Expr::Binary(op, Box::new(lhs), Box::new(rhs)),
                    ));
                }
                if self.toks.get(self.pos + 1) == Some(&Tok::Eq) {
                    let name = self.expect_ident()?;
                    self.pos += 1;
                    let e = self.parse_expr()?;
                    self.eat(&Tok::Semi);
                    return Ok(Stmt::Assign(name, e));
                }
                if self.toks.get(self.pos + 1) == Some(&Tok::LBracket) {
                    let save = self.pos;
                    self.pos += 2;
                    let idx_e = self.parse_expr()?;
                    if self.eat(&Tok::RBracket) {
                        if self.eat(&Tok::Eq) {
                            let name = match &self.toks[save] {
                                Tok::Ident(s) => String::from(*s),
                                _ => unreachable!(),
                            };
                            let val_e = self.parse_expr()?;
                            self.eat(&Tok::Semi);
                            return Ok(Stmt::IndexAssign(name, idx_e, val_e));
                        }
                        let idx_op = match self.peek() {
                            Tok::PlusEq => Some(BinOp::Add),
                            Tok::MinusEq => Some(BinOp::Sub),
                            Tok::StarEq => Some(BinOp::Mul),
                            Tok::SlashEq => Some(BinOp::Div),
                            _ => None,
                        };
                        if let Some(op) = idx_op {
                            let name = match &self.toks[save] {
                                Tok::Ident(s) => String::from(*s),
                                _ => unreachable!(),
                            };
                            self.bump();
                            let rhs = self.parse_expr()?;
                            self.eat(&Tok::Semi);
                            let cur = Expr::Index(
                                Box::new(Expr::Var(name.clone())),
                                Box::new(idx_e.clone()),
                            );
                            return Ok(Stmt::IndexAssign(
                                name,
                                idx_e,
                                Expr::Binary(op, Box::new(cur), Box::new(rhs)),
                            ));
                        }
                    }
                    self.pos = save;
                }
                let e = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Expr(e))
            }
            _ => {
                let e = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Expr(e))
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while self.eat(&Tok::OrOr) {
            lhs = Expr::Binary(BinOp::Or, Box::new(lhs), Box::new(self.parse_and()?));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitor()?;
        while self.eat(&Tok::AndAnd) {
            lhs = Expr::Binary(BinOp::And, Box::new(lhs), Box::new(self.parse_bitor()?));
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat(&Tok::Pipe) {
            lhs = Expr::Binary(BinOp::BitOr, Box::new(lhs), Box::new(self.parse_bitxor()?));
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&Tok::Caret) {
            lhs = Expr::Binary(BinOp::BitXor, Box::new(lhs), Box::new(self.parse_bitand()?));
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_eq()?;
        while self.eat(&Tok::Amp) {
            lhs = Expr::Binary(BinOp::BitAnd, Box::new(lhs), Box::new(self.parse_eq()?));
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_cmp()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::BangEq => BinOp::Ne,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_cmp()?));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_shift()?));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Shl => BinOp::Shl,
                Tok::Shr => BinOp::Shr,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_add()?));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_mul()?));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_unary()?));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Minus) {
            return Ok(Expr::Unary(UnOp::Neg, Box::new(self.parse_unary()?)));
        }
        if self.eat(&Tok::Bang) {
            return Ok(Expr::Unary(UnOp::Not, Box::new(self.parse_unary()?)));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&Tok::LBracket) {
                let idx = self.parse_expr()?;
                self.expect(&Tok::RBracket)?;
                expr = Expr::Index(Box::new(expr), Box::new(idx));
            } else if self.eat(&Tok::Dot) {
                let member = self.expect_ident()?;
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    while *self.peek() != Tok::RParen && *self.peek() != Tok::Eof {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    expr = Expr::MethodCall(Box::new(expr), member, args);
                } else {
                    expr = Expr::Field(Box::new(expr), member);
                }
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_closure_body(&mut self) -> Result<Rc<Vec<Stmt>>, String> {
        let body = if *self.peek() == Tok::LBrace {
            self.parse_block()?
        } else {
            vec![Stmt::Expr(self.parse_expr()?)]
        };
        Ok(Rc::new(body))
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match *self.peek() {
            Tok::Int(v) => {
                self.pos += 1;
                Ok(Expr::Int(v))
            }
            Tok::Float(v) => {
                self.pos += 1;
                Ok(Expr::Float(v))
            }
            Tok::Str(ref s) => {
                let out = String::from(s.as_ref());
                self.pos += 1;
                Ok(Expr::Str(out))
            }
            Tok::KwTrue => {
                self.pos += 1;
                Ok(Expr::Bool(true))
            }
            Tok::KwFalse => {
                self.pos += 1;
                Ok(Expr::Bool(false))
            }
            Tok::KwNull => {
                self.pos += 1;
                Ok(Expr::Null)
            }
            Tok::LParen => {
                self.pos += 1;
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                self.pos += 1;
                let mut items = Vec::new();
                while *self.peek() != Tok::RBracket && *self.peek() != Tok::Eof {
                    items.push(self.parse_expr()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Expr::List(items))
            }
            Tok::OrOr => {
                self.pos += 1;
                Ok(Expr::Closure(
                    Rc::new(Vec::new()),
                    self.parse_closure_body()?,
                ))
            }
            Tok::Pipe => {
                self.pos += 1;
                let mut params = Vec::new();
                while *self.peek() != Tok::Pipe && *self.peek() != Tok::Eof {
                    params.push(self.expect_ident()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::Pipe)?;
                Ok(Expr::Closure(Rc::new(params), self.parse_closure_body()?))
            }
            Tok::KwIf => {
                self.pos += 1;
                let cond = self.parse_expr()?;
                let then_b = self.parse_block()?;
                let else_b = if self.eat(&Tok::KwElse) {
                    if *self.peek() == Tok::KwIf {
                        vec![Stmt::Expr(self.parse_primary()?)]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Expr::If(Box::new(cond), then_b, else_b))
            }
            Tok::Ident(ident) => {
                self.pos += 1;
                let name = String::from(ident);
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    while *self.peek() != Tok::RParen && *self.peek() != Tok::Eof {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            ref other => Err(format_debug_err("unexpected token ", other)),
        }
    }
}

// ============================================================================
// CranScript Runtime Values & Evaluator
// ============================================================================

type ScriptFuncEntry = (String, Rc<Vec<String>>, Rc<Vec<Stmt>>);

#[derive(Clone, Debug)]
pub(crate) struct ScriptClosure {
    params: Rc<Vec<String>>,
    body: Rc<Vec<Stmt>>,
    captured: Rc<Vec<(String, Val)>>,
    funcs: CowFuncTable<ScriptFuncEntry>,
}

pub(crate) trait ScriptHost {
    fn resolve_global(&mut self, name: &str) -> Option<Val>;
    fn call(&mut self, name: &str, args: Vec<Val>) -> Option<Result<Val, String>>;
    fn method(&mut self, recv: Val, name: &str, args: Vec<Val>) -> Result<Val, String>;
    fn field(&mut self, recv: Val, name: &str) -> Result<Val, String>;
    fn allow_intrinsic(&self, _name: &str) -> Result<(), String> {
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum Val {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<Val>),
    Opaque(u32),
    Closure(ScriptClosure),
    Null,
}

impl Val {
    pub(crate) fn as_i64(&self) -> Result<i64, String> {
        match self {
            Val::Int(v) => Ok(*v),
            Val::Float(v) => Ok(*v as i64),
            Val::Bool(b) => Ok(if *b { 1 } else { 0 }),
            _ => {
                let mut msg = String::with_capacity(28);
                msg.push_str("expected int, got ");
                self.write_display_into(&mut msg);
                Err(msg)
            }
        }
    }

    pub(crate) fn as_f64(&self) -> Result<f64, String> {
        match self {
            Val::Float(v) => Ok(*v),
            Val::Int(v) => Ok(*v as f64),
            _ => {
                let mut msg = String::with_capacity(32);
                msg.push_str("expected number, got ");
                self.write_display_into(&mut msg);
                Err(msg)
            }
        }
    }

    pub(crate) fn as_f32(&self) -> Result<f32, String> {
        self.as_f64().map(|v| v as f32)
    }

    pub(crate) fn as_opaque(&self) -> Option<u32> {
        match self {
            Val::Opaque(id) => Some(*id),
            _ => None,
        }
    }

    pub(crate) fn as_closure(&self) -> Option<ScriptClosure> {
        match self {
            Val::Closure(c) => Some(c.clone()),
            _ => None,
        }
    }

    pub(crate) fn is_truthy(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            Val::Int(v) => *v != 0,
            Val::Float(v) => *v != 0.0,
            Val::Str(s) => !s.is_empty(),
            Val::List(v) => !v.is_empty(),
            Val::Opaque(_) | Val::Closure(_) => true,
            Val::Null => false,
        }
    }

    pub(crate) fn write_display_into(&self, out: &mut String) {
        match self {
            Val::Int(v) => write_i64_dec_into(out, *v),
            Val::Float(v) => write_cranscript_float_into(out, *v),
            Val::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Val::Str(s) => out.push_str(s),
            Val::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_display_into(out);
                }
                out.push(']');
            }
            Val::Opaque(id) => {
                out.push_str("<handle:");
                push_u64_dec(out, u64::from(*id));
                out.push('>');
            }
            Val::Closure(_) => out.push_str("<closure>"),
            Val::Null => out.push_str("null"),
        }
    }

    #[inline]
    pub(crate) fn as_str_cow(&self) -> Cow<'_, str> {
        match self {
            Val::Str(s) => Cow::Borrowed(s.as_str()),
            Val::Bool(b) => Cow::Borrowed(if *b { "true" } else { "false" }),
            Val::Closure(_) => Cow::Borrowed("<closure>"),
            Val::Null => Cow::Borrowed("null"),
            other => {
                let mut out = String::with_capacity(24);
                other.write_display_into(&mut out);
                Cow::Owned(out)
            }
        }
    }

    pub(crate) fn to_display(&self) -> String {
        match self {
            Val::Str(s) => s.clone(),
            Val::Bool(b) => String::from(if *b { "true" } else { "false" }),
            Val::Closure(_) => String::from("<closure>"),
            Val::Null => String::from("null"),
            other => {
                let mut out = String::with_capacity(24);
                other.write_display_into(&mut out);
                out
            }
        }
    }
}

enum Flow {
    Normal(Val),
    Return(Val),
    Break,
    Continue,
}

struct Vm {
    scopes: Vec<Vec<(String, Val)>>,
    scope_pool: Vec<Vec<(String, Val)>>,
    closure_scopes_pool: Vec<Vec<Vec<(String, Val)>>>,
    args_pool: Vec<Vec<Val>>,
    funcs: CowFuncTable<ScriptFuncEntry>,
    output: String,
    steps: usize,
    shared_steps: Option<Rc<Cell<usize>>>,
    max_steps: usize,
    pump_live: bool,
    depth: usize,
    rng_state: u64,
    interactive_frames: u64,
}

impl Vm {
    fn new(max_steps: usize) -> Self {
        let seed = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
        Self {
            scopes: vec![Vec::new()],
            scope_pool: Vec::new(),
            closure_scopes_pool: Vec::new(),
            args_pool: Vec::new(),
            funcs: CowFuncTable::new(),
            output: String::new(),
            steps: 0,
            shared_steps: None,
            max_steps,
            pump_live: true,
            depth: 0,
            rng_state: if seed == 0 { 0xCAFE_BABE } else { seed },
            interactive_frames: 0,
        }
    }

    fn new_hosted_closure(
        max_steps: usize,
        shared_steps: Rc<Cell<usize>>,
        funcs: CowFuncTable<ScriptFuncEntry>,
        scopes: Vec<Vec<(String, Val)>>,
    ) -> Self {
        let seed = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
        Self {
            scopes,
            scope_pool: Vec::new(),
            closure_scopes_pool: Vec::new(),
            args_pool: Vec::new(),
            funcs,
            output: String::new(),
            steps: 0,
            shared_steps: Some(shared_steps),
            max_steps,
            pump_live: false,
            depth: 0,
            rng_state: if seed == 0 { 0xCAFE_BABE } else { seed },
            interactive_frames: 0,
        }
    }

    #[inline]
    fn take_args(&mut self, cap: usize) -> Vec<Val> {
        if let Some(mut v) = self.args_pool.pop() {
            v.clear();
            v
        } else {
            Vec::with_capacity(cap)
        }
    }

    #[inline]
    fn recycle_args(&mut self, mut args: Vec<Val>) {
        if args.capacity() > 0 && self.args_pool.len() < 16 {
            args.clear();
            self.args_pool.push(args);
        }
    }

    fn new_hosted(max_steps: usize, shared_steps: Rc<Cell<usize>>) -> Self {
        let mut vm = Self::new(max_steps);
        vm.shared_steps = Some(shared_steps);
        vm.pump_live = false;
        vm.set_local(String::from("PI"), Val::Float(core::f64::consts::PI));
        vm.set_local(String::from("pi"), Val::Float(core::f64::consts::PI));
        vm.set_local(String::from("TAU"), Val::Float(core::f64::consts::TAU));
        vm
    }

    fn capture_env(&self) -> Rc<Vec<(String, Val)>> {
        let mut flat = Vec::new();
        flatten_scopes_into(&self.scopes, &mut flat);
        Rc::new(flat)
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    fn tick(&mut self) -> Result<(), String> {
        let cur = if let Some(ref shared) = self.shared_steps {
            let next = shared.get().saturating_add(1);
            shared.set(next);
            next
        } else {
            self.steps += 1;
            self.steps
        };
        if self.pump_live && (cur & 0x1FFF) == 0 {
            fb::pump_live_mid_inference();
        }
        if cur > self.max_steps {
            let mut msg = String::new();
            write_step_limit_err_into(&mut msg, self.max_steps);
            return Err(msg);
        }
        Ok(())
    }

    #[inline]
    fn borrow_var(&self, name: &str) -> Option<&Val> {
        for scope in self.scopes.iter().rev() {
            if let Some((_, v)) = scope.iter().find(|(n, _)| n == name) {
                return Some(v);
            }
        }
        None
    }

    fn set_local(&mut self, name: String, val: Val) {
        if let Some(top) = self.scopes.last_mut() {
            if let Some((_, slot)) = top.iter_mut().find(|(n, _)| n == &name) {
                *slot = val;
            } else {
                top.push((name, val));
            }
        }
    }

    #[inline]
    fn set_local_str(&mut self, name: &str, val: Val) {
        if let Some(top) = self.scopes.last_mut() {
            if let Some((_, slot)) = top.iter_mut().find(|(n, _)| n == name) {
                *slot = val;
            } else {
                top.push((String::from(name), val));
            }
        }
    }

    fn assign_var(&mut self, name: &str, val: Val) {
        for scope in self.scopes.iter_mut().rev() {
            if let Some((_, slot)) = scope.iter_mut().find(|(n, _)| n == name) {
                *slot = val;
                return;
            }
        }
        self.set_local_str(name, val);
    }

    fn get_var(&self, name: &str) -> Result<Val, String> {
        if let Some(v) = self.borrow_var(name) {
            return Ok(v.clone());
        }
        let mut msg = String::new();
        write_undefined_var_err_into(&mut msg, name);
        Err(msg)
    }

    fn push_scope(&mut self) {
        let scope = self.scope_pool.pop().unwrap_or_default();
        self.scopes.push(scope);
    }

    fn pop_scope(&mut self) {
        if let Some(mut scope) = self.scopes.pop() {
            scope.clear();
            if self.scope_pool.len() < 32 {
                self.scope_pool.push(scope);
            }
        }
    }

    fn exec_block<'h>(
        &mut self,
        stmts: &[Stmt],
        new_scope: bool,
        mut host: Option<&mut (dyn ScriptHost + 'h)>,
    ) -> Result<Flow, String> {
        if new_scope {
            self.push_scope();
        }
        let mut last = Val::Null;
        for st in stmts {
            match self.exec_stmt(st, host.as_deref_mut()) {
                Ok(Flow::Normal(v)) => last = v,
                Ok(other) => {
                    if new_scope {
                        self.pop_scope();
                    }
                    return Ok(other);
                }
                Err(err) => {
                    if new_scope {
                        self.pop_scope();
                    }
                    return Err(err);
                }
            }
        }
        if new_scope {
            self.pop_scope();
        }
        Ok(Flow::Normal(last))
    }

    fn exec_stmt<'h>(
        &mut self,
        st: &Stmt,
        mut host: Option<&mut (dyn ScriptHost + 'h)>,
    ) -> Result<Flow, String> {
        self.tick()?;
        match st {
            Stmt::Let(name, expr) => {
                let v = self.eval(expr, host)?;
                self.set_local_str(name, v);
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::Assign(name, expr) => {
                let v = self.eval(expr, host)?;
                self.assign_var(name, v);
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::IndexAssign(name, idx_e, val_e) => {
                let idx = self.eval(idx_e, host.as_deref_mut())?.as_i64()?;
                let val = self.eval(val_e, host)?;
                for scope in self.scopes.iter_mut().rev() {
                    if let Some((_, Val::List(items))) = scope.iter_mut().find(|(n, _)| n == name) {
                        if idx < 0 || (idx as usize) >= items.len() {
                            let mut msg = String::new();
                            write_index_oob_err_into(&mut msg, "index ", idx, " out of bounds");
                            return Err(msg);
                        }
                        items[idx as usize] = val;
                        return Ok(Flow::Normal(Val::Null));
                    }
                }
                let mut msg = String::new();
                write_quoted_suffix_err_into(&mut msg, name, " is not a list");
                Err(msg)
            }
            Stmt::Expr(expr) => Ok(Flow::Normal(self.eval(expr, host)?)),
            Stmt::If(cond, then_b, else_b) => {
                if self.eval(cond, host.as_deref_mut())?.is_truthy() {
                    self.exec_block(then_b, true, host)
                } else if !else_b.is_empty() {
                    self.exec_block(else_b, true, host)
                } else {
                    Ok(Flow::Normal(Val::Null))
                }
            }
            Stmt::While(cond, body) => {
                while self.eval(cond, host.as_deref_mut())?.is_truthy() {
                    self.tick()?;
                    match self.exec_block(body, true, host.as_deref_mut())? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        Flow::Continue | Flow::Normal(_) => {}
                    }
                }
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::ForRange(var, start_e, end_e, body) => {
                let start = self.eval(start_e, host.as_deref_mut())?.as_i64()?;
                let end = self.eval(end_e, host.as_deref_mut())?.as_i64()?;
                if start < end {
                    let mut scope = self.scope_pool.pop().unwrap_or_default();
                    scope.push((var.clone(), Val::Int(start)));
                    self.scopes.push(scope);
                    let mut cur = start;
                    while cur < end {
                        if let Err(err) = self.tick() {
                            self.pop_scope();
                            return Err(err);
                        }
                        if let Some(top) = self.scopes.last_mut() {
                            top.truncate(1);
                            top[0].1 = Val::Int(cur);
                        }
                        let res = self.exec_block(body, false, host.as_deref_mut());
                        match res {
                            Ok(Flow::Break) => break,
                            Ok(Flow::Return(v)) => {
                                self.pop_scope();
                                return Ok(Flow::Return(v));
                            }
                            Ok(Flow::Continue | Flow::Normal(_)) => {}
                            Err(err) => {
                                self.pop_scope();
                                return Err(err);
                            }
                        }
                        cur += 1;
                    }
                    self.pop_scope();
                }
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::FnDef(name, params, body) => {
                self.funcs.upsert_cow(
                    |(n, _, _)| n == name,
                    |slot| {
                        slot.1 = Rc::clone(params);
                        slot.2 = Rc::clone(body);
                    },
                    || (name.clone(), Rc::clone(params), Rc::clone(body)),
                );
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::Return(opt) => {
                let v = match opt {
                    Some(e) => self.eval(e, host)?,
                    None => Val::Null,
                };
                Ok(Flow::Return(v))
            }
            Stmt::Break => Ok(Flow::Break),
            Stmt::Continue => Ok(Flow::Continue),
        }
    }

    fn eval<'h>(
        &mut self,
        expr: &Expr,
        mut host: Option<&mut (dyn ScriptHost + 'h)>,
    ) -> Result<Val, String> {
        self.tick()?;
        match expr {
            Expr::Int(v) => Ok(Val::Int(*v)),
            Expr::Float(v) => Ok(Val::Float(*v)),
            Expr::Str(s) => Ok(Val::Str(s.clone())),
            Expr::Bool(b) => Ok(Val::Bool(*b)),
            Expr::Null => Ok(Val::Null),
            Expr::Var(n) => self.get_var(n).or_else(|err| {
                host.as_deref_mut()
                    .and_then(|h| h.resolve_global(n))
                    .ok_or(err)
            }),
            Expr::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.eval(it, host.as_deref_mut())?);
                }
                Ok(Val::List(out))
            }
            Expr::Index(base_e, idx_e) => {
                let index_val = |base: &Val, idx: i64| -> Result<Val, String> {
                    match base {
                        Val::List(v) => {
                            if idx < 0 || (idx as usize) >= v.len() {
                                let mut msg = String::new();
                                write_index_oob_err_into(
                                    &mut msg,
                                    "list index ",
                                    idx,
                                    " out of bounds",
                                );
                                return Err(msg);
                            }
                            Ok(v[idx as usize].clone())
                        }
                        Val::Str(s) => {
                            if idx < 0 || (idx as usize) >= s.len() {
                                let mut msg = String::new();
                                write_index_oob_err_into(
                                    &mut msg,
                                    "string index ",
                                    idx,
                                    " out of bounds",
                                );
                                return Err(msg);
                            }
                            Ok(Val::Int(s.as_bytes()[idx as usize] as i64))
                        }
                        _ => Err(String::from("cannot index non-list/string")),
                    }
                };
                if let Expr::Var(vname) = base_e.as_ref()
                    && idx_e.is_side_effect_free()
                {
                    self.tick()?;
                    if self.borrow_var(vname).is_some() {
                        let idx = self.eval(idx_e, host.as_deref_mut())?.as_i64()?;
                        if let Some(base) = self.borrow_var(vname) {
                            return index_val(base, idx);
                        }
                    } else if let Some(global) =
                        host.as_deref_mut().and_then(|h| h.resolve_global(vname))
                    {
                        let idx = self.eval(idx_e, host.as_deref_mut())?.as_i64()?;
                        return index_val(&global, idx);
                    } else {
                        let mut msg = String::new();
                        write_undefined_var_err_into(&mut msg, vname);
                        return Err(msg);
                    }
                }
                let base = self.eval(base_e, host.as_deref_mut())?;
                let idx = self.eval(idx_e, host)?.as_i64()?;
                index_val(&base, idx)
            }
            Expr::Unary(op, inner) => {
                let v = self.eval(inner, host)?;
                match op {
                    UnOp::Neg => match v {
                        Val::Int(x) => Ok(Val::Int(x.wrapping_neg())),
                        Val::Float(x) => Ok(Val::Float(-x)),
                        _ => Err(String::from("cannot negate non-number")),
                    },
                    UnOp::Not => Ok(Val::Bool(!v.is_truthy())),
                }
            }
            Expr::Binary(op, l_e, r_e) => {
                if matches!(op, BinOp::And) {
                    let l = self.eval(l_e, host.as_deref_mut())?;
                    return Ok(Val::Bool(
                        l.is_truthy() && self.eval(r_e, host)?.is_truthy(),
                    ));
                }
                if matches!(op, BinOp::Or) {
                    let l = self.eval(l_e, host.as_deref_mut())?;
                    return Ok(Val::Bool(
                        l.is_truthy() || self.eval(r_e, host)?.is_truthy(),
                    ));
                }
                let l = self.eval(l_e, host.as_deref_mut())?;
                let r = self.eval(r_e, host)?;
                self.eval_binary(*op, l, r)
            }
            Expr::Call(name, arg_exprs) => {
                if name == "len"
                    && arg_exprs.len() == 1
                    && host.is_none()
                    && !self.funcs.iter().any(|(n, _, _)| n == "len")
                    && !matches!(self.borrow_var("len"), Some(Val::Closure(_)))
                    && let Expr::Var(vname) = &arg_exprs[0]
                {
                    self.tick()?;
                    return match self.borrow_var(vname) {
                        Some(Val::List(v)) => Ok(Val::Int(v.len() as i64)),
                        Some(Val::Str(s)) => Ok(Val::Int(s.len() as i64)),
                        Some(_) => Ok(Val::Int(0)),
                        None => {
                            let mut msg = String::new();
                            write_undefined_var_err_into(&mut msg, vname);
                            Err(msg)
                        }
                    };
                }
                let mut args = if arg_exprs.is_empty() {
                    Vec::new()
                } else {
                    self.take_args(arg_exprs.len())
                };
                for a in arg_exprs {
                    args.push(self.eval(a, host.as_deref_mut())?);
                }
                self.eval_call(name, args, host)
            }
            Expr::MethodCall(recv_e, name, arg_exprs) => {
                if name == "len"
                    && arg_exprs.is_empty()
                    && let Expr::Var(vname) = recv_e.as_ref()
                    && let Some(val) = self.borrow_var(vname)
                    && matches!(val, Val::List(_) | Val::Str(_))
                {
                    self.tick()?;
                    return match self.borrow_var(vname) {
                        Some(Val::List(items)) => Ok(Val::Int(items.len() as i64)),
                        Some(Val::Str(s)) => Ok(Val::Int(s.len() as i64)),
                        _ => unreachable!(),
                    };
                }
                let recv = self.eval(recv_e, host.as_deref_mut())?;
                let mut args = Vec::with_capacity(arg_exprs.len());
                for a in arg_exprs {
                    args.push(self.eval(a, host.as_deref_mut())?);
                }
                match recv {
                    Val::List(ref items) if name == "len" => Ok(Val::Int(items.len() as i64)),
                    Val::Str(ref s) if name == "len" => Ok(Val::Int(s.len() as i64)),
                    other => match host {
                        Some(h) => h.method(other, name, args),
                        None => {
                            let mut msg = String::new();
                            write_host_method_err_into(&mut msg, name);
                            Err(msg)
                        }
                    },
                }
            }
            Expr::Field(recv_e, name) => {
                let recv = self.eval(recv_e, host.as_deref_mut())?;
                match host {
                    Some(h) => h.field(recv, name),
                    None => {
                        let mut msg = String::new();
                        write_host_field_err_into(&mut msg, name);
                        Err(msg)
                    }
                }
            }
            Expr::Closure(params, body) => Ok(Val::Closure(ScriptClosure {
                params: Rc::clone(params),
                body: Rc::clone(body),
                captured: self.capture_env(),
                funcs: self.funcs.clone_handle(),
            })),
            Expr::If(cond, then_b, else_b) => {
                let flow = if self.eval(cond, host.as_deref_mut())?.is_truthy() {
                    self.exec_block(then_b, true, host)?
                } else if !else_b.is_empty() {
                    self.exec_block(else_b, true, host)?
                } else {
                    Flow::Normal(Val::Null)
                };
                match flow {
                    Flow::Normal(v) | Flow::Return(v) => Ok(v),
                    Flow::Break | Flow::Continue => Ok(Val::Null),
                }
            }
        }
    }

    fn eval_binary(&self, op: BinOp, l: Val, r: Val) -> Result<Val, String> {
        match (op, l, r) {
            (BinOp::Add, Val::List(mut a), Val::List(b)) => {
                a.extend(b);
                Ok(Val::List(a))
            }
            (BinOp::Add, Val::Str(mut a), b) => {
                b.write_display_into(&mut a);
                Ok(Val::Str(a))
            }
            (BinOp::Add, a, Val::Str(b)) => {
                let mut out = String::with_capacity(b.len() + 24);
                a.write_display_into(&mut out);
                out.push_str(&b);
                Ok(Val::Str(out))
            }
            (BinOp::Add, Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.wrapping_add(b))),
            (BinOp::Sub, Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.wrapping_sub(b))),
            (BinOp::Mul, Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.wrapping_mul(b))),
            (BinOp::Div, Val::Int(a), Val::Int(b)) => {
                if b == 0 {
                    Err(String::from("division by zero"))
                } else {
                    Ok(Val::Int(a / b))
                }
            }
            (BinOp::Mod, Val::Int(a), Val::Int(b)) => {
                if b == 0 {
                    Err(String::from("modulo by zero"))
                } else {
                    Ok(Val::Int(a % b))
                }
            }
            (BinOp::BitAnd, a, b) => Ok(Val::Int(a.as_i64()? & b.as_i64()?)),
            (BinOp::BitOr, a, b) => Ok(Val::Int(a.as_i64()? | b.as_i64()?)),
            (BinOp::BitXor, a, b) => Ok(Val::Int(a.as_i64()? ^ b.as_i64()?)),
            (BinOp::Shl, a, b) => Ok(Val::Int(a.as_i64()?.wrapping_shl(b.as_i64()? as u32))),
            (BinOp::Shr, a, b) => Ok(Val::Int(
                ((a.as_i64()? as u64).wrapping_shr(b.as_i64()? as u32)) as i64,
            )),
            (BinOp::Eq, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a == b)),
            (BinOp::Ne, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a != b)),
            (BinOp::Eq, Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a == b)),
            (BinOp::Ne, Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a != b)),
            (BinOp::Eq, Val::Bool(a), Val::Bool(b)) => Ok(Val::Bool(a == b)),
            (BinOp::Ne, Val::Bool(a), Val::Bool(b)) => Ok(Val::Bool(a != b)),
            (BinOp::Lt, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a < b)),
            (BinOp::Le, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a <= b)),
            (BinOp::Gt, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a > b)),
            (BinOp::Ge, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a >= b)),
            (op, a, b) => {
                let fa = a.as_f64()?;
                let fb = b.as_f64()?;
                match op {
                    BinOp::Add => Ok(Val::Float(fa + fb)),
                    BinOp::Sub => Ok(Val::Float(fa - fb)),
                    BinOp::Mul => Ok(Val::Float(fa * fb)),
                    BinOp::Div => {
                        if fb == 0.0 {
                            Err(String::from("division by zero"))
                        } else {
                            Ok(Val::Float(fa / fb))
                        }
                    }
                    BinOp::Mod => Ok(Val::Float(fa % fb)),
                    BinOp::Eq => Ok(Val::Bool(libm::fabs(fa - fb) < 1e-12)),
                    BinOp::Ne => Ok(Val::Bool(libm::fabs(fa - fb) >= 1e-12)),
                    BinOp::Lt => Ok(Val::Bool(fa < fb)),
                    BinOp::Le => Ok(Val::Bool(fa <= fb)),
                    BinOp::Gt => Ok(Val::Bool(fa > fb)),
                    BinOp::Ge => Ok(Val::Bool(fa >= fb)),
                    _ => Err(String::from("unsupported binary op")),
                }
            }
        }
    }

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

    fn eval_call<'h>(
        &mut self,
        name: &str,
        mut args: Vec<Val>,
        mut host: Option<&mut (dyn ScriptHost + 'h)>,
    ) -> Result<Val, String> {
        // 0. Host dispatch override (e.g. Jetpack Compose live runtime)
        if let Some(h) = host.as_deref_mut()
            && let Some(res) = h.call(name, args.clone())
        {
            self.recycle_args(args);
            return res;
        }
        // 1. User-defined functions or local closures
        if let Some((_, params, body)) = self
            .funcs
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(n, p, b)| (n, Rc::clone(p), Rc::clone(b)))
        {
            if self.depth >= 32 {
                return Err(String::from("recursion depth exceeded"));
            }
            self.depth += 1;
            let mut frame = self.scope_pool.pop().unwrap_or_default();
            frame.reserve(params.len().saturating_sub(frame.len()));
            {
                let mut arg_iter = args.drain(..);
                for p in params.iter() {
                    frame.push((p.clone(), arg_iter.next().unwrap_or(Val::Null)));
                }
            }
            self.recycle_args(args);
            self.scopes.push(frame);
            let res = self.exec_block(&body, false, host);
            self.pop_scope();
            self.depth -= 1;
            return match res? {
                Flow::Return(v) | Flow::Normal(v) => Ok(v),
                Flow::Break | Flow::Continue => Ok(Val::Null),
            };
        }
        if let Some(Val::Closure(cl_ref)) = self.borrow_var(name) {
            let cl = cl_ref.clone();
            if self.depth >= 32 {
                return Err(String::from("recursion depth exceeded"));
            }
            let mut cap_scope = self.scope_pool.pop().unwrap_or_default();
            cap_scope.extend(cl.captured.iter().cloned());
            let mut frame = self.scope_pool.pop().unwrap_or_default();
            frame.reserve(cl.params.len().saturating_sub(frame.len()));
            {
                let mut arg_iter = args.drain(..);
                for p in cl.params.iter() {
                    frame.push((p.clone(), arg_iter.next().unwrap_or(Val::Null)));
                }
            }
            self.recycle_args(args);
            let mut closure_scopes = self.closure_scopes_pool.pop().unwrap_or_default();
            closure_scopes.push(cap_scope);
            closure_scopes.push(frame);
            let saved_scopes = core::mem::replace(&mut self.scopes, closure_scopes);
            self.depth += 1;
            let res = self.exec_block(&cl.body, false, host);
            self.depth -= 1;
            self.pop_scope();
            self.pop_scope();
            let mut recycled = core::mem::replace(&mut self.scopes, saved_scopes);
            if self.closure_scopes_pool.len() < 8 {
                recycled.clear();
                self.closure_scopes_pool.push(recycled);
            }
            return match res? {
                Flow::Return(v) | Flow::Normal(v) => Ok(v),
                Flow::Break | Flow::Continue => Ok(Val::Null),
            };
        }

        // 2. Built-in bare-metal kernel intrinsics
        if let Some(h) = host.as_deref() {
            h.allow_intrinsic(name)?;
        }
        let result = match name {
            "print" | "println" => {
                append_cranscript_print_line_into(&mut self.output, 3200, &args, |val, dst| {
                    val.write_display_into(dst);
                });
                Ok(Val::Null)
            }
            "hex" => {
                let v = args.first().ok_or("hex(n)")?.as_i64()? as u64;
                let mut out = String::with_capacity(18);
                write_cranscript_hex_into(&mut out, v);
                Ok(Val::Str(out))
            }
            "str" => Ok(Val::Str(
                args.first().map(Val::to_display).unwrap_or_default(),
            )),
            "int" => Ok(Val::Int(args.first().ok_or("int(x)")?.as_i64()?)),
            "float" => Ok(Val::Float(args.first().ok_or("float(x)")?.as_f64()?)),
            "len" => match args.first() {
                Some(Val::List(v)) => Ok(Val::Int(v.len() as i64)),
                Some(Val::Str(s)) => Ok(Val::Int(s.len() as i64)),
                _ => Ok(Val::Int(0)),
            },
            "push" => {
                let mut iter = args.drain(..);
                let mut list = match iter.next() {
                    Some(Val::List(v)) => v,
                    _ => return Err(String::from("push(list, val) expects list")),
                };
                let val = iter.next().unwrap_or(Val::Null);
                list.push(val);
                Ok(Val::List(list))
            }
            "pop" => {
                let mut list = match args.drain(..).next() {
                    Some(Val::List(v)) => v,
                    _ => return Err(String::from("pop(list) expects list")),
                };
                list.pop();
                Ok(Val::List(list))
            }
            "zeros" | "list_fill" => {
                let n = args
                    .first()
                    .ok_or("zeros(n[, val])")?
                    .as_i64()?
                    .clamp(0, 4096) as usize;
                let fill = args.get(1).cloned().unwrap_or(Val::Int(0));
                Ok(Val::List(vec![fill; n]))
            }
            "sqrt" => Ok(Val::Float(libm::sqrt(
                args.first().ok_or("sqrt(x)")?.as_f64()?,
            ))),
            "abs" => match args.first() {
                Some(Val::Int(v)) => Ok(Val::Int(v.abs())),
                Some(v) => Ok(Val::Float(libm::fabs(v.as_f64()?))),
                None => Err(String::from("abs(x)")),
            },
            "sin" => Ok(Val::Float(libm::sin(
                args.first().ok_or("sin(x)")?.as_f64()?,
            ))),
            "cos" => Ok(Val::Float(libm::cos(
                args.first().ok_or("cos(x)")?.as_f64()?,
            ))),
            "tan" => Ok(Val::Float(libm::tan(
                args.first().ok_or("tan(x)")?.as_f64()?,
            ))),
            "ln" => Ok(Val::Float(libm::log(
                args.first().ok_or("ln(x)")?.as_f64()?,
            ))),
            "floor" => Ok(Val::Int(
                libm::floor(args.first().ok_or("floor(x)")?.as_f64()?) as i64,
            )),
            "ceil" => Ok(Val::Int(
                libm::ceil(args.first().ok_or("ceil(x)")?.as_f64()?) as i64,
            )),
            "min" => {
                let a = args.first().ok_or("min(a,b)")?;
                let b = args.get(1).ok_or("min(a,b)")?;
                match (a, b) {
                    (Val::Int(x), Val::Int(y)) => Ok(Val::Int((*x).min(*y))),
                    _ => Ok(Val::Float(a.as_f64()?.min(b.as_f64()?))),
                }
            }
            "max" => {
                let a = args.first().ok_or("max(a,b)")?;
                let b = args.get(1).ok_or("max(a,b)")?;
                match (a, b) {
                    (Val::Int(x), Val::Int(y)) => Ok(Val::Int((*x).max(*y))),
                    _ => Ok(Val::Float(a.as_f64()?.max(b.as_f64()?))),
                }
            }
            "now_us" => Ok(Val::Int((cpu::now_nanos() / 1_000) as i64)),
            "now_ms" => Ok(Val::Int((cpu::now_nanos() / 1_000_000) as i64)),
            "sleep_ms" => {
                let ms = args.first().ok_or("sleep_ms(ms)")?.as_i64()?.clamp(0, 5000) as u64;
                let until = cpu::now_nanos() + ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    cpu::busy_wait_us(500);
                }
                Ok(Val::Null)
            }
            // /ram virtual filesystem & read-only ext4 SSD
            "file_write" => {
                let p = args.first().ok_or("file_write(path, text)")?.as_str_cow();
                let c = args.get(1).ok_or("file_write(path, text)")?.as_str_cow();
                let n = ram_write(&p, &c).map_err(String::from)?;
                Ok(Val::Int(n as i64))
            }
            "file_read" => {
                let p = args.first().ok_or("file_read(path)")?.as_str_cow();
                Ok(Val::Str(ram_read(&p).ok_or("file not found in /ram")?))
            }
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
                if p.starts_with("/exfat") {
                    let entries = crate::exfat::list_dir(&p).map_err(String::from)?;
                    vals.reserve(entries.len().min(64));
                    for e in entries.into_iter().take(64) {
                        vals.push(Val::Str(e.name));
                    }
                } else if p.starts_with("/iso") {
                    let entries = crate::iso9660::list_dir(&p).map_err(String::from)?;
                    vals.reserve(entries.len().min(64));
                    for e in entries.into_iter().take(64) {
                        vals.push(Val::Str(e.name));
                    }
                } else {
                    let entries = ext4::list_dir(&p).map_err(String::from)?;
                    vals.reserve(entries.len().min(64));
                    for e in entries.into_iter().take(64) {
                        vals.push(Val::Str(e.name));
                    }
                }
                Ok(Val::List(vals))
            }
            "ssd_read" => {
                let p = args.first().ok_or("ssd_read(path)")?.as_str_cow();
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
                let text = if p.starts_with("/exfat") {
                    crate::exfat::read_text_file(&p, start, max_l, 16_384).map_err(String::from)?
                } else if p.starts_with("/iso") {
                    crate::iso9660::read_text_file(&p, start, max_l, 16_384)
                        .map_err(String::from)?
                } else {
                    ext4::read_text_file(&p, start, max_l, 16_384).map_err(String::from)?
                };
                Ok(Val::Str(text))
            }
            "ssd_read_range" => {
                let p = args
                    .first()
                    .ok_or("ssd_read_range(path,offset,len)")?
                    .as_str_cow();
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
                let (bytes, _) = if p.starts_with("/exfat") {
                    crate::exfat::read_file_range(&p, offset, len).map_err(String::from)?
                } else if p.starts_with("/iso") {
                    crate::iso9660::read_file_range(&p, offset, len).map_err(String::from)?
                } else {
                    ext4::read_file_range(&p, offset, len).map_err(String::from)?
                };
                Ok(Val::Str(String::from_utf8_lossy(&bytes).into_owned()))
            }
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
            "block_read" => {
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
            }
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
            // Direct Ring-0 hardware & GPU bring-up bindings (all fault-trapped!)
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
            "pci_read32" => {
                let b = args.first().ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let d = args.get(1).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let f = args.get(2).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let o = args.get(3).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::pci_read32_ext(b, d, f, o) as i64))
            }
            "pci_write32" => {
                let b = args.first().ok_or("pci_write32(b,d,f,off,val)")?.as_i64()? as u8;
                let d = args.get(1).ok_or("pci_write32")?.as_i64()? as u8;
                let f = args.get(2).ok_or("pci_write32")?.as_i64()? as u8;
                let o = args.get(3).ok_or("pci_write32")?.as_i64()? as u16;
                let v = args.get(4).ok_or("pci_write32")?.as_i64()? as u32;
                ring0::pci_write32_ext(b, d, f, o, v).map_err(String::from)?;
                Ok(Val::Bool(true))
            }
            "mmio_map_uc" => {
                let p = args.first().ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
                let s = args.get(1).ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
                ring0::map_mmio_uc(p, s).map_err(String::from)?;
                Ok(Val::Bool(true))
            }
            "mmio_read32" => {
                let p = args.first().ok_or("mmio_read32(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mmio_read32(p)? as i64))
            }
            "mmio_write32" => {
                let p = args.first().ok_or("mmio_write32(phys,val)")?.as_i64()? as u64;
                let v = args.get(1).ok_or("mmio_write32(phys,val)")?.as_i64()? as u32;
                ring0::safe_mmio_write32(p, v)?;
                Ok(Val::Bool(true))
            }
            "mem_read64" => {
                let p = args.first().ok_or("mem_read64(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read64(p)? as i64))
            }
            "mem_write64" => {
                let p = args.first().ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
                let v = args.get(1).ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
                ring0::safe_mem_write64(p, v)?;
                Ok(Val::Bool(true))
            }
            "rdmsr" => {
                let m = args.first().ok_or("rdmsr(msr)")?.as_i64()? as u32;
                Ok(Val::Int(ring0::safe_rdmsr(m)? as i64))
            }
            "wrmsr" => {
                let m = args.first().ok_or("wrmsr(msr,val)")?.as_i64()? as u32;
                let v = args.get(1).ok_or("wrmsr(msr,val)")?.as_i64()? as u64;
                ring0::safe_wrmsr(m, v)?;
                Ok(Val::Bool(true))
            }
            "io_in8" => {
                let p = args.first().ok_or("io_in8(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 1)? as i64))
            }
            "io_in32" => {
                let p = args.first().ok_or("io_in32(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 4)? as i64))
            }
            "io_out8" => {
                let p = args.first().ok_or("io_out8(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out8(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 1, v)?;
                Ok(Val::Bool(true))
            }
            "io_out32" => {
                let p = args.first().ok_or("io_out32(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out32(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 4, v)?;
                Ok(Val::Bool(true))
            }
            "cpuid" => {
                let leaf = args.first().ok_or("cpuid(leaf)")?.as_i64()? as u32;
                let sub = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u32;
                let (a, b, c, d) = ring0::cpuid_read(leaf, sub);
                Ok(Val::List(vec![
                    Val::Int(a as i64),
                    Val::Int(b as i64),
                    Val::Int(c as i64),
                    Val::Int(d as i64),
                ]))
            }
            "exec_x86" => {
                let code = args.first().ok_or("exec_x86(code, ...)")?.as_str_cow();
                let a0 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a2 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a3 = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let (rax, _, _) = ring0::exec_x86(&code, a0, a1, a2, a3)?;
                Ok(Val::Int(rax as i64))
            }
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
            "mem_read8" => {
                let p = args.first().ok_or("mem_read8(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read_le(p, 1)? as i64))
            }
            "mem_read16" => {
                let p = args.first().ok_or("mem_read16(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read_le(p, 2)? as i64))
            }
            "mem_read32" => {
                let p = args.first().ok_or("mem_read32(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read_le(p, 4)? as i64))
            }
            "io_in16" => {
                let p = args.first().ok_or("io_in16(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 2)? as i64))
            }
            "io_out16" => {
                let p = args.first().ok_or("io_out16(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out16(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 2, v)?;
                Ok(Val::Bool(true))
            }
            "dma_alloc" => {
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
            }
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
            "usb_control_in" => {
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
            }
            "usb_control_out" => {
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
            }
            "elf_run" => {
                let name = args.first().ok_or("elf_run(name,a0?,a1?)")?.as_str_cow();
                let a0 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                Ok(Val::Str(crate::elf_store::run_module(&name, a0, a1)?))
            }
            "elf_run_last" => {
                let a0 = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a2 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a3 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let (_, bytes) = crate::build_service::build_output(None, None, false)?;
                let run = crate::elf_loader::exec_elf64(&bytes, a0, a1, a2, a3, 250)
                    .map_err(|e| format_debug_err("", &e))?;
                Ok(Val::Int(run.rax as i64))
            }
            "elf_run_build" => {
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
            }
            // Live GOP Framebuffer Canvas primitives (with short aliases for LLM scripts!)
            "fb_width" | "width" => Ok(Val::Int(fb::canvas_dims().0 as i64)),
            "fb_height" | "height" => Ok(Val::Int(fb::canvas_dims().1 as i64)),
            "fb_begin" | "begin_frame" => {
                fb::canvas_begin_doublebuf();
                Ok(Val::Null)
            }
            "fb_present" | "present" => {
                fb::canvas_present();
                self.interactive_frames += 1;
                self.steps = 0;
                Ok(Val::Null)
            }
            "fb_cursor" | "cursor" => {
                let show = args.first().map(Val::is_truthy).unwrap_or(true);
                fb::canvas_set_cursor(show);
                Ok(Val::Null)
            }
            "fb_rgb" | "rgb" => {
                let r = args.first().ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                let g = args.get(1).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                let b = args.get(2).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                Ok(Val::Int(((r << 16) | (g << 8) | b) as i64))
            }
            "fb_clear" | "clear" => {
                let rgb = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(0x0A0E17) as u32;
                fb::canvas_clear(rgb);
                Ok(Val::Null)
            }
            "fb_pixel" | "pixel" => {
                let x = args.first().ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
                let rgb = args.get(2).ok_or("fb_pixel(x,y,rgb)")?.as_i64()? as u32;
                fb::canvas_pixel(x, y, rgb);
                Ok(Val::Null)
            }
            "fb_rect" | "rect" => {
                let x = args.first().ok_or("fb_rect(x,y,w,h,rgb)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_rect")?.as_i64()?;
                let w = args.get(2).ok_or("fb_rect")?.as_i64()?;
                let h = args.get(3).ok_or("fb_rect")?.as_i64()?;
                let rgb = args.get(4).ok_or("fb_rect")?.as_i64()? as u32;
                fb::canvas_rect(x, y, w, h, rgb);
                Ok(Val::Null)
            }
            "fb_grad_v" | "grad_v" => {
                let x = args.first().ok_or("fb_grad_v(x,y,w,h,c0,c1)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_grad_v")?.as_i64()?;
                let w = args.get(2).ok_or("fb_grad_v")?.as_i64()?;
                let h = args.get(3).ok_or("fb_grad_v")?.as_i64()?;
                let c0 = args.get(4).ok_or("fb_grad_v")?.as_i64()? as u32;
                let c1 = args.get(5).ok_or("fb_grad_v")?.as_i64()? as u32;
                fb::canvas_grad_v(x, y, w, h, c0, c1);
                Ok(Val::Null)
            }
            "fb_line" | "line" => {
                let x0 = args.first().ok_or("fb_line(x0,y0,x1,y1,rgb)")?.as_i64()?;
                let y0 = args.get(1).ok_or("fb_line")?.as_i64()?;
                let x1 = args.get(2).ok_or("fb_line")?.as_i64()?;
                let y1 = args.get(3).ok_or("fb_line")?.as_i64()?;
                let rgb = args.get(4).ok_or("fb_line")?.as_i64()? as u32;
                fb::canvas_line(x0, y0, x1, y1, rgb);
                Ok(Val::Null)
            }
            "fb_circle" | "circle" => {
                let cx = args.first().ok_or("fb_circle(cx,cy,r,rgb)")?.as_i64()?;
                let cy = args.get(1).ok_or("fb_circle")?.as_i64()?;
                let r = args.get(2).ok_or("fb_circle")?.as_i64()?;
                let rgb = args.get(3).ok_or("fb_circle")?.as_i64()? as u32;
                fb::canvas_circle(cx, cy, r, rgb);
                Ok(Val::Null)
            }
            "fb_fill_circle" | "fill_circle" => {
                let cx = args
                    .first()
                    .ok_or("fb_fill_circle(cx,cy,r,rgb)")?
                    .as_i64()?;
                let cy = args.get(1).ok_or("fb_fill_circle")?.as_i64()?;
                let r = args.get(2).ok_or("fb_fill_circle")?.as_i64()?;
                let rgb = args.get(3).ok_or("fb_fill_circle")?.as_i64()? as u32;
                fb::canvas_fill_circle(cx, cy, r, rgb);
                Ok(Val::Null)
            }
            "fb_tri" | "tri" => {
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
            }
            "fb_fill_tri" | "fill_tri" => {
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
            }
            "fb_raycast" | "raycast" => {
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
            }
            "fb_text" | "text" => {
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
            }
            // Bare-Metal Intel HD Audio Polyphonic & Drum Synthesizer builtins
            "audio_ready" => Ok(Val::Bool(hda::is_ready())),
            "audio_beep" => {
                let freq = args.first().ok_or("audio_beep(freq,ms)")?.as_f64()?;
                let ms = args
                    .get(1)
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(180)
                    .clamp(15, 3000) as u32;
                let dur =
                    hda::play_tone_blocking(freq, ms, hda::WaveKind::Sine).map_err(String::from)?;
                Ok(Val::Int(dur as i64))
            }
            "audio_wave" => {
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
            }
            "audio_sfx" => {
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
            }
            "audio_chord" => {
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
            }
            "audio_drum" => {
                let kind = args
                    .first()
                    .ok_or("audio_drum(kick|snare|hihat|clap|tom)")?
                    .as_str_cow();
                Ok(Val::Bool(hda::play_drum_async(&kind)))
            }
            "audio_play" => {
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
            }
            "audio_stop" => {
                hda::stop();
                Ok(Val::Null)
            }
            // Live hardware telemetry & math helpers
            "task_value" => {
                let name = args.first().ok_or("task_value(name, field)")?.as_str_cow();
                let field = args.get(1).ok_or("expected peak or latest")?.as_str_cow();
                Ok(crate::tasks::value(&name, &field)?.map_or(Val::Null, |v| Val::Int(v as i64)))
            }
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
                Ok(Val::Int((self.next_rand() % max) as i64))
            }
            "clamp" => {
                let x = args.first().ok_or("clamp(x,lo,hi)")?.as_i64()?;
                let lo = args.get(1).ok_or("clamp(x,lo,hi)")?.as_i64()?;
                let hi = args.get(2).ok_or("clamp(x,lo,hi)")?.as_i64()?;
                Ok(Val::Int(x.clamp(lo, hi)))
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
                        return Ok(Val::Str(k));
                    }
                    fb::pump_live_mid_inference();
                    cpu::busy_wait_us(2_000);
                }
            }
            "mouse_x" => Ok(Val::Int(fb::live_cursor_pos().0 as i64)),
            "mouse_y" => Ok(Val::Int(fb::live_cursor_pos().1 as i64)),
            "mouse_btn" => Ok(Val::Int(input::live_mouse_buttons() as i64)),
            // Raw bare-metal network & hardware rescue builtins
            "net_ip" => Ok(Val::Str(net::ip_string())),
            "net_info" => Ok(Val::Str(net::info_report())),
            "net_ping" => {
                let target = args.first().ok_or("net_ping(target[,count])")?.as_str_cow();
                let cnt = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(2) as usize;
                Ok(Val::Str(net::ping(&target, cnt).map_err(String::from)?))
            }
            "net_arp_scan" => Ok(Val::Str(net::arp_scan_lan().map_err(String::from)?)),
            "net_sniff" => {
                let ms = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(800)
                    .clamp(100, 3000) as u64;
                Ok(Val::Str(net::sniff_wire(ms).map_err(String::from)?))
            }
            "net_http_get" => {
                let url = args.first().ok_or("net_http_get(url)")?.as_str_cow();
                Ok(Val::Str(net::http_get(&url).map_err(String::from)?))
            }
            "nvme_smart" => Ok(Val::Str(nvme::smart_and_gpt_report())),
            "acpi_audit" => Ok(Val::Str(acpi::audit_tables_report())),
            _ => {
                let mut msg = String::new();
                write_unknown_script_fn_err_into(&mut msg, name);
                Err(msg)
            }
        };
        self.recycle_args(args);
        result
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

// Lexes and parses a CranScript program into a reusable AST.
pub(crate) fn parse_program(code: &str) -> Result<Rc<ScriptProgram>, String> {
    let toks = lex(code)?;
    let mut parser = Parser { toks, pos: 0 };
    let stmts = parser.parse_program()?;
    Ok(Rc::new(ScriptProgram { stmts }))
}

// Evaluates a parsed CranScript program against a custom host runtime, invoking `App()` if defined.
pub(crate) fn exec_program_hosted(
    program: &ScriptProgram,
    max_steps: usize,
    shared_steps: Rc<Cell<usize>>,
    host: &mut dyn ScriptHost,
) -> Result<Val, String> {
    let mut vm = Vm::new_hosted(max_steps, shared_steps);
    let flow = vm.exec_block(&program.stmts, false, Some(host))?;
    if vm.funcs.iter().any(|(n, _, _)| n == "App") {
        return vm.eval_call("App", Vec::new(), Some(host));
    }
    Ok(match flow {
        Flow::Normal(v) | Flow::Return(v) => v,
        Flow::Break | Flow::Continue => Val::Null,
    })
}

// Invokes a captured `ScriptClosure` against a custom host runtime with a shared step budget.
pub(crate) fn invoke_closure_hosted(
    closure: &ScriptClosure,
    args: Vec<Val>,
    max_steps: usize,
    shared_steps: Rc<Cell<usize>>,
    host: &mut dyn ScriptHost,
) -> Result<Val, String> {
    let scopes = build_closure_scopes(&closure.captured, &closure.params, args, || Val::Null);
    let mut vm = Vm::new_hosted_closure(
        max_steps,
        shared_steps,
        closure.funcs.clone_handle(),
        scopes,
    );
    let flow = vm.exec_block(&closure.body, false, Some(host))?;
    Ok(match flow {
        Flow::Normal(v) | Flow::Return(v) => v,
        Flow::Break | Flow::Continue => Val::Null,
    })
}

/// Lexes and parses a CranScript program with zero side effects, returning statement count.
pub fn check_script(code: &str) -> Result<usize, String> {
    parse_program(code).map(|p| p.stmt_count())
}

/// Runs a CranScript program with `arg`, `PI`, and `TAU` pre-bound in global scope.
/// Always reports canvas dirty flags on both Ok and Err so the UI repaints cleanly.
pub fn run_script(code: &str, arg_str: Option<&str>) -> Result<ScriptRunResult, ScriptRunError> {
    let toks = lex(code).map_err(|message| ScriptRunError {
        message,
        drew_canvas: false,
        interactive_canvas: false,
    })?;
    let mut parser = Parser { toks, pos: 0 };
    let stmts = parser.parse_program().map_err(|message| ScriptRunError {
        message,
        drew_canvas: false,
        interactive_canvas: false,
    })?;
    let mut vm = Vm::new(2_000_000);
    vm.set_local(
        String::from("arg"),
        Val::Str(String::from(arg_str.unwrap_or(""))),
    );
    vm.set_local(String::from("PI"), Val::Float(core::f64::consts::PI));
    vm.set_local(String::from("pi"), Val::Float(core::f64::consts::PI));
    vm.set_local(String::from("TAU"), Val::Float(core::f64::consts::TAU));
    fb::canvas_begin_script();
    let t0 = cpu::now_nanos();
    let flow_res = vm.exec_block(&stmts, false, None);
    hda::stop();
    let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    let (drew_canvas, interactive_canvas) = fb::canvas_end_script();
    let flow = flow_res.map_err(|message| ScriptRunError {
        message,
        drew_canvas,
        interactive_canvas,
    })?;
    let ret = match flow {
        Flow::Normal(v) | Flow::Return(v) => v.to_display(),
        Flow::Break | Flow::Continue => String::from("null"),
    };
    Ok(ScriptRunResult {
        output: vm.output,
        return_val: ret,
        steps: vm.steps,
        elapsed_us,
        drew_canvas,
        interactive_canvas,
    })
}
