// Assemble x86-64 text sections for hosted Cranelift.
// Local PC-relative references are resolved in place; cross-section and external
// RIP-relative / branch references emit ELF `R_X86_64_PC32` / `R_X86_64_PLT32`
// relocations. Absolute fixups remain rejected.
#![forbid(unsafe_code)]

use asm_kit::{Arch, Assembler, RelocKind, ResourceLimits};
use object::write::{Object, Relocation, SectionId, Symbol, SymbolId, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, RelocationFlags, SectionKind, SymbolFlags, SymbolKind,
    SymbolScope, elf,
};
use std::fmt::Write as _;

const MAX_SOURCE: usize = 512 * 1024;
const MAX_LABELS: usize = 4096;
const MAX_TEXT: usize = 1024 * 1024;
const MAX_STMTS_PER_LINE: usize = 16;
const MAX_SECTION_STACK: usize = 64;
const MAX_ALIGN: u32 = 4096;
const EXT_TAIL_PAD: usize = 132;
const BATCH_FLUSH_BYTES: usize = 32 * 1024;
const RESERVED: &str = "__cranos_asm_";
const END: &str = "__cranos_asm_end_";
const LOCAL: &str = "__cranos_asm_num_";
const TAIL: &str = "__cranos_asm_tail_";

const LOCAL_NUM_SMALL: usize = 16;

const SYM_DEFINED: u16 = 1 << 0;
const SYM_GLOBAL: u16 = 1 << 1;
const SYM_WEAK: u16 = 1 << 2;
const SYM_HIDDEN: u16 = 1 << 3;
const SYM_PROTECTED: u16 = 1 << 4;
const SYM_FUNCTION: u16 = 1 << 5;
const SYM_SIZED: u16 = 1 << 6;
const SYM_ATTR_MASK: u16 = SYM_GLOBAL | SYM_WEAK | SYM_HIDDEN | SYM_PROTECTED | SYM_FUNCTION;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SliceSpan {
    start: u32,
    len: u32,
}

const TEXT_SECTION_SPAN: SliceSpan = SliceSpan {
    start: u32::MAX,
    len: 5,
};

#[inline]
fn span_in_source(source: &str, sub: &str) -> SliceSpan {
    let base = source.as_ptr() as usize;
    let ptr = sub.as_ptr() as usize;
    if let Some(off) = ptr.checked_sub(base)
        && off
            .checked_add(sub.len())
            .is_some_and(|end| end <= source.len())
        && source.as_bytes().get(off..off + sub.len()) == Some(sub.as_bytes())
    {
        return SliceSpan {
            start: off as u32,
            len: sub.len() as u32,
        };
    }
    TEXT_SECTION_SPAN
}

#[inline]
fn resolve_span(source: &str, span: SliceSpan) -> &str {
    if span.start == u32::MAX {
        ".text"
    } else {
        let start = span.start as usize;
        &source[start..start + span.len as usize]
    }
}

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0x517cc1b727220a95u64;
    for &b in bytes {
        h = h.rotate_left(5) ^ u64::from(b);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h
}

#[derive(Clone, Copy)]
struct SymRecord {
    span: SliceSpan,
    hash: u64,
    flags: u16,
    def_sec: u16,
    sym_id: Option<SymbolId>,
}

struct PendingReloc {
    sid: SectionId,
    offset: u64,
    ext_sym_idx: u32,
    addend: i64,
    r_type: u32,
}

// Reusable scratch buffers for `assemble_into` to avoid repeated heap allocations
// across assembly invocations.
#[derive(Default)]
pub struct AssembleBuffer {
    comment_buf: String,
    scratch: AssembleScratch,
}

#[derive(Default)]
struct AssembleScratch {
    label_buf: String,
    ref_buf: String,
    batch_buf: String,
    batch_line: usize,
    patch_buf: Vec<u8>,
    sym_records: Vec<SymRecord>,
    sym_buckets: Vec<(u32, u32)>,
    sym_gen: u32,
    section_stack: Vec<SliceSpan>,
    pending_relocs: Vec<PendingReloc>,
    ext_scratch: Vec<u32>,
    sec_order: Vec<usize>,
    defined_labels: Vec<(u16, u32)>,
    ext_candidates: Vec<(u16, u32)>,
}

impl AssembleBuffer {
    // Creates an empty reusable buffer set with no pre-allocated capacity.
    pub fn new() -> Self {
        Self::default()
    }
}

impl AssembleScratch {
    fn reset_tables(&mut self) {
        self.sym_records.clear();
        self.sym_gen = self.sym_gen.wrapping_add(1);
        if self.sym_gen == 0 {
            self.sym_buckets.fill((0, 0));
            self.sym_gen = 1;
        }
        self.section_stack.clear();
        self.pending_relocs.clear();
        self.ext_scratch.clear();
        self.sec_order.clear();
        self.defined_labels.clear();
        self.ext_candidates.clear();
        self.batch_buf.clear();
        self.batch_line = 0;
    }

    fn rehash_syms(&mut self) {
        let new_cap = if self.sym_buckets.is_empty() {
            64
        } else {
            self.sym_buckets.len() * 2
        };
        self.sym_buckets.resize(new_cap, (0, 0));
        self.sym_buckets.fill((0, 0));
        let mask = new_cap - 1;
        let cur_gen = self.sym_gen;
        for (idx, rec) in self.sym_records.iter().enumerate() {
            let mut slot = (rec.hash as usize) & mask;
            while self.sym_buckets[slot].0 == cur_gen {
                slot = (slot + 1) & mask;
            }
            self.sym_buckets[slot] = (cur_gen, idx as u32);
        }
    }

    fn intern_sym(&mut self, source: &str, sym: &str) -> usize {
        if self.sym_buckets.is_empty() || (self.sym_records.len() + 1) * 2 >= self.sym_buckets.len()
        {
            self.rehash_syms();
        }
        let hash = hash_bytes(sym.as_bytes());
        let mask = self.sym_buckets.len() - 1;
        let cur_gen = self.sym_gen;
        let mut slot = (hash as usize) & mask;
        loop {
            let (entry_gen, entry_idx) = self.sym_buckets[slot];
            if entry_gen != cur_gen {
                let idx = self.sym_records.len();
                self.sym_records.push(SymRecord {
                    span: span_in_source(source, sym),
                    hash,
                    flags: 0,
                    def_sec: u16::MAX,
                    sym_id: None,
                });
                self.sym_buckets[slot] = (cur_gen, idx as u32);
                return idx;
            }
            let rec = &self.sym_records[entry_idx as usize];
            if rec.hash == hash && resolve_span(source, rec.span) == sym {
                return entry_idx as usize;
            }
            slot = (slot + 1) & mask;
        }
    }
}

#[inline]
fn lower_ascii_into<'a, const N: usize>(s: &str, buf: &'a mut [u8; N]) -> Option<&'a str> {
    let bytes = s.as_bytes();
    if bytes.len() > N {
        return None;
    }
    for (dst, &b) in buf[..bytes.len()].iter_mut().zip(bytes) {
        *dst = b.to_ascii_lowercase();
    }
    core::str::from_utf8(&buf[..bytes.len()]).ok()
}

#[inline]
fn strip_line_comment(raw: &str) -> &str {
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'#' || (b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/') {
            return raw[..i].trim();
        }
        i += 1;
    }
    raw.trim()
}

#[inline]
fn name(s: &str) -> Result<&str, &'static str> {
    let s = s.trim();
    let bytes = s.as_bytes();
    if bytes.is_empty()
        || s.starts_with(RESERVED)
        || bytes[0].is_ascii_digit()
        || !bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
    {
        return Err("invalid symbol");
    }
    Ok(s)
}

#[cold]
fn line_error(line: usize, reason: &str) -> String {
    let mut out = String::with_capacity(16 + reason.len());
    out.push_str("line ");
    push_usize_dec(&mut out, line);
    out.push_str(": ");
    out.push_str(reason);
    out
}

#[cold]
fn line_error_display(line: usize, err: &dyn core::fmt::Display) -> String {
    let mut out = String::with_capacity(64);
    let _ = write!(&mut out, "line {line}: {err}");
    out
}

#[inline]
fn push_usize_dec(out: &mut String, mut n: usize) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u32_dec(out: &mut String, n: u32) {
    push_usize_dec(out, n as usize);
}

#[inline]
fn is_valid_symbol_name(s: &str) -> bool {
    let s = s.trim();
    let bytes = s.as_bytes();
    !bytes.is_empty()
        && !s.starts_with(RESERVED)
        && !bytes[0].is_ascii_digit()
        && bytes
            .iter()
            .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$'))
}

#[inline]
fn numeric_label(s: &str) -> Option<u32> {
    let s = s.trim();
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    s.parse().ok()
}

#[inline]
fn numeric_ref(token: &str) -> Option<(u32, bool)> {
    let bytes = token.as_bytes();
    let (&last, prefix) = bytes.split_last()?;
    let forward = match last {
        b'f' => true,
        b'b' => false,
        _ => return None,
    };
    if prefix.is_empty() || !prefix.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let digits = &token[..prefix.len()];
    Some((digits.parse().ok()?, forward))
}

#[inline]
fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')
}

struct LargeNumLabel {
    num: u32,
    count: usize,
    pending_fwd: Option<usize>,
}

struct Text {
    name_span: SliceSpan,
    sec_idx: u16,
    encoder: Option<Assembler>,
    align: u64,
    small_num_counts: [u32; LOCAL_NUM_SMALL],
    small_pending_fwd: u16,
    large_nums: Vec<LargeNumLabel>,
}

impl Text {
    fn new(name_span: SliceSpan, sec_idx: u16) -> Self {
        let mut encoder = Assembler::new(Arch::X86_64);
        encoder.limits(ResourceLimits {
            max_output_bytes: MAX_TEXT + EXT_TAIL_PAD,
            max_statements: 65536,
            max_labels: 2 * MAX_LABELS,
            ..Default::default()
        });
        Self {
            name_span,
            sec_idx,
            encoder: Some(encoder),
            align: 1,
            small_num_counts: [0; LOCAL_NUM_SMALL],
            small_pending_fwd: 0,
            large_nums: Vec::new(),
        }
    }

    #[inline]
    fn encoder_mut(&mut self) -> &mut Assembler {
        self.encoder
            .as_mut()
            .expect("assembler encoder present during emit")
    }
}

fn parse_text_section(args: &str) -> Result<&str, &'static str> {
    let mut parts = args.split(',').map(str::trim);
    let id = name(parts.next().unwrap_or("")).map_err(|_| "unsupported section")?;
    if !(id == ".text" || id.starts_with(".text."))
        || parts.next() != Some("\"ax\"")
        || !matches!(parts.next(), Some("@progbits" | "%progbits"))
        || parts.next().is_some()
    {
        return Err("unsupported section");
    }
    Ok(id)
}

#[inline]
fn has_numeric_ref_pattern(bytes: &[u8]) -> bool {
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i].is_ascii_digit() && matches!(bytes[i + 1], b'f' | b'b') {
            return true;
        }
        i += 1;
    }
    false
}

impl Text {
    fn define_numeric(&mut self, n: u32) -> usize {
        if (n as usize) < LOCAL_NUM_SMALL {
            let slot = n as usize;
            self.small_num_counts[slot] += 1;
            self.small_pending_fwd &= !(1u16 << slot);
            return self.small_num_counts[slot] as usize;
        }
        let entry = match self.large_nums.binary_search_by_key(&n, |e| e.num) {
            Ok(idx) => &mut self.large_nums[idx],
            Err(idx) => {
                self.large_nums.insert(
                    idx,
                    LargeNumLabel {
                        num: n,
                        count: 0,
                        pending_fwd: None,
                    },
                );
                &mut self.large_nums[idx]
            }
        };
        entry.count += 1;
        let occ = entry.count;
        if entry.pending_fwd == Some(occ) {
            entry.pending_fwd = None;
        }
        occ
    }

    // Resolves `Nf`/`Nb` numeric label references into `out` when present.
    // Returns `Ok(true)` if `out` was populated, `Ok(false)` if `args` needed no rewriting.
    fn resolve_numeric_refs_into(
        &mut self,
        args: &str,
        out: &mut String,
    ) -> Result<bool, &'static str> {
        let bytes = args.as_bytes();
        if !has_numeric_ref_pattern(bytes) {
            return Ok(false);
        }
        let mut i = 0;
        let mut copied = 0;
        let mut rewritten = false;
        while i < bytes.len() {
            if !is_word_byte(bytes[i]) {
                i += 1;
                continue;
            }
            let start = i;
            while i < bytes.len() && is_word_byte(bytes[i]) {
                i += 1;
            }
            let Some((n, forward)) = numeric_ref(&args[start..i]) else {
                continue;
            };
            let occ = if (n as usize) < LOCAL_NUM_SMALL {
                let slot = n as usize;
                let count = self.small_num_counts[slot] as usize;
                if forward {
                    self.small_pending_fwd |= 1u16 << slot;
                    count + 1
                } else {
                    if count == 0 {
                        return Err("undefined backward numeric label");
                    }
                    count
                }
            } else {
                match self.large_nums.binary_search_by_key(&n, |e| e.num) {
                    Ok(idx) => {
                        let entry = &mut self.large_nums[idx];
                        if forward {
                            let next = entry.count + 1;
                            entry.pending_fwd = Some(next);
                            next
                        } else {
                            if entry.count == 0 {
                                return Err("undefined backward numeric label");
                            }
                            entry.count
                        }
                    }
                    Err(idx) => {
                        if forward {
                            self.large_nums.insert(
                                idx,
                                LargeNumLabel {
                                    num: n,
                                    count: 0,
                                    pending_fwd: Some(1),
                                },
                            );
                            1
                        } else {
                            return Err("undefined backward numeric label");
                        }
                    }
                }
            };
            if !rewritten {
                out.clear();
                let need = args.len() + 32;
                if out.capacity() < need {
                    out.reserve(need - out.len());
                }
                rewritten = true;
            }
            out.push_str(&args[copied..start]);
            out.push_str(LOCAL);
            push_u32_dec(out, n);
            out.push('_');
            push_usize_dec(out, occ);
            copied = i;
        }
        if rewritten {
            out.push_str(&args[copied..]);
        }
        Ok(rewritten)
    }
}

#[inline]
fn flush_batch(
    encoder: &mut Assembler,
    batch_buf: &mut String,
    first_line: &mut usize,
) -> Result<(), String> {
    if batch_buf.is_empty() {
        return Ok(());
    }
    let res = encoder.emit(batch_buf);
    batch_buf.clear();
    let line = *first_line;
    *first_line = 0;
    res.map(|_| ()).map_err(|e| line_error_display(line, &e))
}

fn strip_block_comments_into<'a>(source: &'a str, out: &'a mut String) -> Result<&'a str, String> {
    if !source.contains("/*") {
        return Ok(source);
    }
    let bytes = source.as_bytes();
    out.clear();
    if out.capacity() < source.len() {
        out.reserve(source.len() - out.len());
    }
    let mut i = 0;
    let mut copied = 0;
    let mut in_line = false;
    let mut in_quote = false;
    while i < bytes.len() {
        if in_line {
            if bytes[i] == b'\n' {
                in_line = false;
            }
            i += 1;
            continue;
        }
        if in_quote {
            if bytes[i] == b'"' || bytes[i] == b'\n' {
                in_quote = false;
            }
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            out.push_str(&source[copied..i]);
            i += 2;
            let mut closed = false;
            while i < bytes.len() {
                if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            if !closed {
                return Err("unterminated block comment".into());
            }
            out.push(' ');
            copied = i;
            continue;
        }
        if bytes[i] == b'#' || (i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/') {
            in_line = true;
        } else if bytes[i] == b'"' {
            in_quote = true;
        }
        i += 1;
    }
    out.push_str(&source[copied..]);
    Ok(out.as_str())
}

// Assembles an x86-64 ELF relocatable object from `source` into a newly allocated buffer.
pub fn assemble(source: &str) -> Result<Vec<u8>, String> {
    let mut buf = AssembleBuffer::new();
    let mut out = Vec::new();
    assemble_into(source, &mut buf, &mut out)?;
    Ok(out)
}

#[inline]
fn split_op_args(line: &str) -> (&str, &str) {
    let bytes = line.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b.is_ascii_whitespace() {
            return (&line[..i], line[i + 1..].trim());
        }
    }
    (line, "")
}

#[inline]
fn ensure_section(
    sections: &mut Vec<Text>,
    cached: &mut Option<usize>,
    source: &str,
    section_span: SliceSpan,
) -> usize {
    if let Some(idx) = *cached {
        return idx;
    }
    let name = resolve_span(source, section_span);
    if let Some(idx) = sections
        .iter()
        .position(|t| resolve_span(source, t.name_span) == name)
    {
        *cached = Some(idx);
        return idx;
    }
    let idx = sections.len();
    sections.push(Text::new(section_span, idx as u16));
    *cached = Some(idx);
    idx
}

// Assembles an x86-64 ELF relocatable object from `source` into `out`, reusing `buf` and `out`
// across invocations. Output bytes are bit-identical to `assemble`.
pub fn assemble_into(
    source: &str,
    buf: &mut AssembleBuffer,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if source.len() > MAX_SOURCE {
        return Err("assembly exceeds source limit".into());
    }
    let source = strip_block_comments_into(source, &mut buf.comment_buf)?;
    let scratch = &mut buf.scratch;
    scratch.reset_tables();
    let mut sections: Vec<Text> = Vec::with_capacity(1);
    let mut active_span = TEXT_SECTION_SPAN;
    let mut active_idx: Option<usize> = None;
    let mut total_defined = 0usize;
    let mut total_numeric = 0usize;
    let mut intel = false;
    for (index, raw) in source.lines().enumerate() {
        let line = strip_line_comment(raw);
        if line.is_empty() {
            continue;
        }
        let line_no = index + 1;
        if line.len() > 2048 || !line.is_ascii() {
            return Err(line_error(line_no, "expected one ASCII statement"));
        }
        let is_directive_or_label = line.starts_with('.') || line.ends_with(':');
        if is_directive_or_label && line.contains(';') {
            return Err(line_error(line_no, "expected one ASCII statement"));
        }
        let (op, args) = split_op_args(line);
        match op {
            ".intel_syntax" if args == "noprefix" => intel = true,
            ".att_syntax" if args.is_empty() || args == "prefix" => intel = false,
            ".text" if args.is_empty() => {
                if resolve_span(source, active_span) != ".text" && !scratch.batch_buf.is_empty() {
                    let sec_idx =
                        ensure_section(&mut sections, &mut active_idx, source, active_span);
                    flush_batch(
                        sections[sec_idx].encoder_mut(),
                        &mut scratch.batch_buf,
                        &mut scratch.batch_line,
                    )?;
                }
                active_span = TEXT_SECTION_SPAN;
                active_idx = None;
            }
            ".section" => {
                let next = parse_text_section(args).map_err(|r| line_error(line_no, r))?;
                if next != resolve_span(source, active_span) && !scratch.batch_buf.is_empty() {
                    let sec_idx =
                        ensure_section(&mut sections, &mut active_idx, source, active_span);
                    flush_batch(
                        sections[sec_idx].encoder_mut(),
                        &mut scratch.batch_buf,
                        &mut scratch.batch_line,
                    )?;
                }
                active_span = span_in_source(source, next);
                active_idx = None;
            }
            ".pushsection" => {
                if scratch.section_stack.len() >= MAX_SECTION_STACK {
                    return Err(line_error(line_no, "section stack overflow"));
                }
                let next = parse_text_section(args).map_err(|r| line_error(line_no, r))?;
                if next != resolve_span(source, active_span) && !scratch.batch_buf.is_empty() {
                    let sec_idx =
                        ensure_section(&mut sections, &mut active_idx, source, active_span);
                    flush_batch(
                        sections[sec_idx].encoder_mut(),
                        &mut scratch.batch_buf,
                        &mut scratch.batch_line,
                    )?;
                }
                scratch.section_stack.push(active_span);
                active_span = span_in_source(source, next);
                active_idx = None;
            }
            ".popsection" => {
                if !args.is_empty() {
                    return Err(line_error(line_no, "unexpected popsection arguments"));
                }
                let prev = scratch
                    .section_stack
                    .pop()
                    .ok_or_else(|| line_error(line_no, "popsection without pushsection"))?;
                if resolve_span(source, prev) != resolve_span(source, active_span)
                    && !scratch.batch_buf.is_empty()
                {
                    let sec_idx =
                        ensure_section(&mut sections, &mut active_idx, source, active_span);
                    flush_batch(
                        sections[sec_idx].encoder_mut(),
                        &mut scratch.batch_buf,
                        &mut scratch.batch_line,
                    )?;
                }
                active_span = prev;
                active_idx = None;
            }
            ".balign" => {
                let align: u32 = args
                    .parse()
                    .ok()
                    .filter(|&n: &u32| n.is_power_of_two() && (1..=MAX_ALIGN).contains(&n))
                    .ok_or_else(|| line_error(line_no, "invalid alignment"))?;
                let sec_idx = ensure_section(&mut sections, &mut active_idx, source, active_span);
                let text = &mut sections[sec_idx];
                flush_batch(
                    text.encoder_mut(),
                    &mut scratch.batch_buf,
                    &mut scratch.batch_line,
                )?;
                text.align = text.align.max(u64::from(align));
                text.encoder_mut().align(align);
            }
            ".p2align" => {
                let shift: u32 = args
                    .parse()
                    .ok()
                    .filter(|&k: &u32| k <= MAX_ALIGN.trailing_zeros())
                    .ok_or_else(|| line_error(line_no, "invalid alignment"))?;
                let align = 1u32 << shift;
                let sec_idx = ensure_section(&mut sections, &mut active_idx, source, active_span);
                let text = &mut sections[sec_idx];
                flush_batch(
                    text.encoder_mut(),
                    &mut scratch.batch_buf,
                    &mut scratch.batch_line,
                )?;
                text.align = text.align.max(u64::from(align));
                text.encoder_mut().align(align);
            }
            ".global" | ".globl" => {
                let sym = name(args).map_err(String::from)?;
                let idx = scratch.intern_sym(source, sym);
                scratch.sym_records[idx].flags |= SYM_GLOBAL;
            }
            ".weak" => {
                let sym = name(args).map_err(String::from)?;
                let idx = scratch.intern_sym(source, sym);
                scratch.sym_records[idx].flags |= SYM_WEAK;
            }
            ".hidden" => {
                let sym = name(args).map_err(String::from)?;
                let idx = scratch.intern_sym(source, sym);
                if (scratch.sym_records[idx].flags & SYM_PROTECTED) != 0 {
                    return Err(line_error(line_no, "conflicting symbol visibility"));
                }
                scratch.sym_records[idx].flags |= SYM_HIDDEN;
            }
            ".protected" => {
                let sym = name(args).map_err(String::from)?;
                let idx = scratch.intern_sym(source, sym);
                if (scratch.sym_records[idx].flags & SYM_HIDDEN) != 0 {
                    return Err(line_error(line_no, "conflicting symbol visibility"));
                }
                scratch.sym_records[idx].flags |= SYM_PROTECTED;
            }
            ".type" => {
                let (id, ty) = args
                    .split_once(',')
                    .ok_or_else(|| line_error(line_no, "missing type"))?;
                if !matches!(ty.trim(), "@function" | "%function") {
                    return Err(line_error(line_no, "expected function type"));
                }
                let sym = name(id).map_err(String::from)?;
                let idx = scratch.intern_sym(source, sym);
                scratch.sym_records[idx].flags |= SYM_FUNCTION;
            }
            ".size" => {
                let (id, expr) = args
                    .split_once(',')
                    .ok_or_else(|| line_error(line_no, "missing size"))?;
                let sym = name(id).map_err(String::from)?;
                let size_sym = expr
                    .trim()
                    .strip_prefix('.')
                    .and_then(|rest| rest.trim_start().strip_prefix('-'))
                    .map(str::trim);
                let sec_idx = ensure_section(&mut sections, &mut active_idx, source, active_span);
                let idx = scratch.intern_sym(source, sym);
                let rec = &mut scratch.sym_records[idx];
                if size_sym != Some(sym)
                    || (rec.flags & SYM_DEFINED) == 0
                    || rec.def_sec as usize != sec_idx
                    || (rec.flags & SYM_SIZED) != 0
                {
                    return Err(line_error(
                        line_no,
                        "expected .size symbol, .-symbol in defining section",
                    ));
                }
                rec.flags |= SYM_SIZED;
                let text = &mut sections[sec_idx];
                flush_batch(
                    text.encoder_mut(),
                    &mut scratch.batch_buf,
                    &mut scratch.batch_line,
                )?;
                scratch.label_buf.clear();
                scratch.label_buf.push_str(END);
                scratch.label_buf.push_str(sym);
                text.encoder_mut()
                    .label(&scratch.label_buf)
                    .map_err(|e| line_error_display(line_no, &e))?;
            }
            // DWARF CFI unwind annotations are no-ops on CranOS panic=abort targets
            // whose linker scripts discard `.eh_frame`.
            ".cfi_startproc" | ".cfi_endproc" | ".cfi_remember_state" | ".cfi_restore_state"
                if args.is_empty() => {}
            ".cfi_adjust_cfa_offset"
            | ".cfi_offset"
            | ".cfi_def_cfa"
            | ".cfi_def_cfa_offset"
            | ".cfi_def_cfa_register"
            | ".cfi_restore"
            | ".cfi_rel_offset"
            | ".cfi_same_value"
            | ".cfi_undefined"
                if !args.is_empty()
                    && args.bytes().all(|b| {
                        b.is_ascii_alphanumeric()
                            || matches!(b, b' ' | b'\t' | b',' | b'-' | b'+' | b'_')
                    }) => {}
            _ if line.ends_with(':') => {
                let raw_label = &line[..line.len() - 1];
                if let Some(n) = numeric_label(raw_label) {
                    total_numeric += 1;
                    if total_defined + total_numeric > MAX_LABELS {
                        return Err(line_error(line_no, "duplicate label or too many labels"));
                    }
                    let sec_idx =
                        ensure_section(&mut sections, &mut active_idx, source, active_span);
                    let occ = sections[sec_idx].define_numeric(n);
                    if scratch.batch_buf.is_empty() {
                        scratch.batch_line = line_no;
                    }
                    scratch.batch_buf.push_str(LOCAL);
                    push_u32_dec(&mut scratch.batch_buf, n);
                    scratch.batch_buf.push('_');
                    push_usize_dec(&mut scratch.batch_buf, occ);
                    scratch.batch_buf.push_str(":\n");
                    if scratch.batch_buf.len() >= BATCH_FLUSH_BYTES {
                        flush_batch(
                            sections[sec_idx].encoder_mut(),
                            &mut scratch.batch_buf,
                            &mut scratch.batch_line,
                        )?;
                    }
                } else {
                    let sym = name(raw_label).map_err(String::from)?;
                    let sec_idx =
                        ensure_section(&mut sections, &mut active_idx, source, active_span);
                    let idx = scratch.intern_sym(source, sym);
                    let rec = &mut scratch.sym_records[idx];
                    total_defined += 1;
                    if (rec.flags & SYM_DEFINED) != 0 || total_defined + total_numeric > MAX_LABELS
                    {
                        return Err(line_error(line_no, "duplicate label or too many labels"));
                    }
                    rec.flags |= SYM_DEFINED;
                    rec.def_sec = sec_idx as u16;
                    let text = &mut sections[sec_idx];
                    flush_batch(
                        text.encoder_mut(),
                        &mut scratch.batch_buf,
                        &mut scratch.batch_line,
                    )?;
                    text.encoder_mut()
                        .label(sym)
                        .map_err(|e| line_error_display(line_no, &e))?;
                    scratch.defined_labels.push((sec_idx as u16, idx as u32));
                }
            }
            _ => {
                let sec_idx = ensure_section(&mut sections, &mut active_idx, source, active_span);
                let mut stmt_count = 0usize;
                for raw_stmt in line.split(';') {
                    stmt_count += 1;
                    if stmt_count > MAX_STMTS_PER_LINE {
                        return Err(line_error(line_no, "too many statements on one line"));
                    }
                    let stmt = raw_stmt.trim();
                    if stmt.is_empty() {
                        return Err(line_error(line_no, "empty statement"));
                    }
                    emit_intel_instruction(
                        &mut sections[sec_idx],
                        stmt,
                        intel,
                        line_no,
                        source,
                        scratch,
                    )?;
                }
            }
        }
    }
    if !scratch.batch_buf.is_empty() {
        let sec_idx = ensure_section(&mut sections, &mut active_idx, source, active_span);
        flush_batch(
            sections[sec_idx].encoder_mut(),
            &mut scratch.batch_buf,
            &mut scratch.batch_line,
        )?;
    }
    if total_defined == 0
        || scratch
            .sym_records
            .iter()
            .any(|rec| (rec.flags & SYM_ATTR_MASK) != 0 && (rec.flags & SYM_DEFINED) == 0)
    {
        return Err("missing assembly symbol definition".into());
    }
    scratch.sec_order.extend(0..sections.len());
    if scratch.sec_order.len() > 1 {
        let secs = &sections;
        scratch.sec_order.sort_by(|&a, &b| {
            resolve_span(source, secs[a].name_span).cmp(resolve_span(source, secs[b].name_span))
        });
    }

    let mut elf = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let mut remaining = MAX_TEXT;
    for sec_idx_pos in 0..scratch.sec_order.len() {
        let sec_idx = scratch.sec_order[sec_idx_pos];
        let text = &mut sections[sec_idx];
        if text.small_pending_fwd != 0 || text.large_nums.iter().any(|e| e.pending_fwd.is_some()) {
            return Err("undefined forward numeric label".into());
        }
        scratch.ext_scratch.clear();
        for &(cand_sec, cand_idx) in &scratch.ext_candidates {
            if cand_sec as usize != sec_idx {
                continue;
            }
            let rec = &scratch.sym_records[cand_idx as usize];
            if (rec.flags & SYM_DEFINED) == 0 || rec.def_sec as usize != sec_idx {
                scratch.ext_scratch.push(cand_idx);
            }
        }
        if scratch.ext_scratch.len() > 1 {
            let records = &scratch.sym_records;
            scratch.ext_scratch.sort_by(|&a, &b| {
                resolve_span(source, records[a as usize].span)
                    .cmp(resolve_span(source, records[b as usize].span))
            });
        }
        if total_defined + total_numeric + scratch.ext_scratch.len() > MAX_LABELS {
            return Err("too many labels".into());
        }
        let has_exts = !scratch.ext_scratch.is_empty();
        if has_exts {
            let enc = text.encoder_mut();
            enc.label(TAIL).map_err(display_err)?;
            enc.db(&[0x90; EXT_TAIL_PAD]).map_err(display_err)?;
            for &sym_idx in &scratch.ext_scratch {
                let sym = resolve_span(source, scratch.sym_records[sym_idx as usize].span);
                enc.label(sym).map_err(display_err)?;
            }
        }
        let code = text
            .encoder
            .take()
            .ok_or_else(|| String::from("missing assembler encoder"))?
            .finish()
            .map_err(display_err)?;
        let real_len = if !has_exts {
            code.len()
        } else {
            usize::try_from(code.label_address(TAIL).ok_or("missing tail label")?)
                .map_err(|_| "oversized text")?
        };
        if real_len == 0 || real_len > remaining {
            return Err("empty or oversized text".into());
        }
        let sec_name = resolve_span(source, text.name_span);
        let sid = elf.add_section(Vec::new(), sec_name.as_bytes().to_vec(), SectionKind::Text);
        if !has_exts {
            for r in code.relocations() {
                if r.kind != RelocKind::X86Relative {
                    return Err("unsupported assembly relocation".into());
                }
            }
            remaining -= real_len;
            elf.append_section_data(sid, &code.bytes()[..real_len], text.align);
        } else {
            scratch.patch_buf.clear();
            scratch
                .patch_buf
                .extend_from_slice(&code.bytes()[..real_len]);
            let bytes = scratch.patch_buf.as_mut_slice();
            for r in code.relocations() {
                if r.kind != RelocKind::X86Relative {
                    return Err("unsupported assembly relocation".into());
                }
                let rname = r.label.as_str();
                let found = scratch.ext_scratch.binary_search_by(|&sym_idx| {
                    resolve_span(source, scratch.sym_records[sym_idx as usize].span).cmp(rname)
                });
                let Ok(pos) = found else {
                    continue;
                };
                let ext_sym_idx = scratch.ext_scratch[pos];
                if r.size != 4 || r.offset + 4 > bytes.len() {
                    return Err("unsupported external relocation width".into());
                }
                let patched = i32::from_le_bytes(
                    bytes[r.offset..r.offset + 4]
                        .try_into()
                        .map_err(|_| "relocation slice mismatch")?,
                ) as i64;
                let target = i64::try_from(
                    code.label_address(rname)
                        .ok_or("missing external tail label")?,
                )
                .map_err(|_| "external label offset overflow")?;
                // asm-kit patched `target - (offset + 4 + trailing_bytes) + r.addend`,
                // so `patched - target + offset` yields the exact ELF RELA addend
                // `-(4 + trailing_bytes) + r.addend`.
                let elf_addend = patched - target + (r.offset as i64);
                let is_branch = (r.offset >= 1 && matches!(bytes[r.offset - 1], 0xe8 | 0xe9))
                    || (r.offset >= 2
                        && bytes[r.offset - 2] == 0x0f
                        && (0x80..=0x8f).contains(&bytes[r.offset - 1]));
                let r_type = if is_branch {
                    elf::R_X86_64_PLT32
                } else {
                    elf::R_X86_64_PC32
                };
                bytes[r.offset..r.offset + 4].copy_from_slice(&[0; 4]);
                scratch.pending_relocs.push(PendingReloc {
                    sid,
                    offset: r.offset as u64,
                    ext_sym_idx,
                    addend: elf_addend,
                    r_type,
                });
            }
            remaining -= bytes.len();
            elf.append_section_data(sid, bytes, text.align);
        }
        for lbl_pos in 0..scratch.defined_labels.len() {
            let (lbl_sec, id_u32) = scratch.defined_labels[lbl_pos];
            if lbl_sec as usize != sec_idx {
                continue;
            }
            let rec = scratch.sym_records[id_u32 as usize];
            let sym_name = resolve_span(source, rec.span);
            let start = code.label_address(sym_name).ok_or("missing label")?;
            let size = if (rec.flags & SYM_SIZED) != 0 {
                scratch.label_buf.clear();
                scratch.label_buf.push_str(END);
                scratch.label_buf.push_str(sym_name);
                code.label_address(&scratch.label_buf)
                    .ok_or("missing end label")?
                    .checked_sub(start)
                    .ok_or("invalid symbol range")?
            } else {
                0
            };
            let is_weak = (rec.flags & SYM_WEAK) != 0;
            let is_global = (rec.flags & SYM_GLOBAL) != 0 || is_weak;
            let is_hidden = (rec.flags & SYM_HIDDEN) != 0;
            let is_protected = (rec.flags & SYM_PROTECTED) != 0;
            let is_func = (rec.flags & SYM_FUNCTION) != 0 || is_global;
            let st_bind = if is_weak {
                elf::STB_WEAK
            } else if is_global {
                elf::STB_GLOBAL
            } else {
                elf::STB_LOCAL
            };
            let st_type = if is_func {
                elf::STT_FUNC
            } else {
                elf::STT_NOTYPE
            };
            let flags = if is_protected {
                SymbolFlags::Elf {
                    st_info: (st_bind << 4) | st_type,
                    st_other: elf::STV_PROTECTED,
                }
            } else if is_hidden && !is_global {
                SymbolFlags::Elf {
                    st_info: (st_bind << 4) | st_type,
                    st_other: elf::STV_HIDDEN,
                }
            } else {
                SymbolFlags::None
            };
            let scope = if is_global && is_hidden {
                SymbolScope::Linkage
            } else if is_global {
                SymbolScope::Dynamic
            } else {
                SymbolScope::Compilation
            };
            let sym_id = elf.add_symbol(Symbol {
                name: sym_name.as_bytes().to_vec(),
                value: start,
                size,
                kind: if is_func {
                    SymbolKind::Text
                } else {
                    SymbolKind::Label
                },
                scope,
                weak: is_weak,
                section: SymbolSection::Section(sid),
                flags,
            });
            scratch.sym_records[id_u32 as usize].sym_id = Some(sym_id);
        }
    }
    for rel in &scratch.pending_relocs {
        let rec = &mut scratch.sym_records[rel.ext_sym_idx as usize];
        let sym_id = match rec.sym_id {
            Some(id) => id,
            None => {
                let label = resolve_span(source, rec.span);
                let id = elf.add_symbol(Symbol {
                    name: label.as_bytes().to_vec(),
                    value: 0,
                    size: 0,
                    kind: SymbolKind::Unknown,
                    scope: SymbolScope::Dynamic,
                    weak: false,
                    section: SymbolSection::Undefined,
                    flags: SymbolFlags::None,
                });
                rec.sym_id = Some(id);
                id
            }
        };
        elf.add_relocation(
            rel.sid,
            Relocation {
                offset: rel.offset,
                symbol: sym_id,
                addend: rel.addend,
                flags: RelocationFlags::Elf { r_type: rel.r_type },
            },
        )
        .map_err(display_err)?;
    }
    out.clear();
    elf.emit(out).map_err(display_err)
}

fn display_err(err: impl core::fmt::Display) -> String {
    let mut s = String::with_capacity(64);
    let _ = s.write_fmt(format_args!("{err}"));
    s
}

fn emit_intel_instruction(
    text: &mut Text,
    stmt: &str,
    intel: bool,
    line_no: usize,
    source_slice: &str,
    scratch: &mut AssembleScratch,
) -> Result<(), String> {
    let (op, args) = split_op_args(stmt);
    let op_bytes = op.as_bytes();
    // Only instruction lines go through the encoder's parser. Do not
    // pass directives, macros, data definitions or nested expressions.
    if !intel
        || op_bytes.is_empty()
        || !op_bytes[0].is_ascii_alphabetic()
        || !op_bytes.iter().all(u8::is_ascii_alphanumeric)
        || args.as_bytes().iter().any(|&b| {
            matches!(
                b,
                b':' | b'(' | b')' | b'\\' | b'"' | b'\'' | b'%' | b'=' | b'{' | b'}'
            )
        })
    {
        return Err(line_error(
            line_no,
            "expected Intel instruction or supported directive",
        ));
    }
    let mut op_buf = [0u8; 24];
    let op_lo = lower_ascii_into(op, &mut op_buf).unwrap_or("");
    if matches!(
        op_lo,
        "db" | "dw" | "dd" | "dq" | "times" | "org" | "equ" | "align"
    ) {
        return Err(line_error(
            line_no,
            "expected Intel instruction or supported directive",
        ));
    }
    // External symbols never start with digits or `RESERVED`, so they are always verbatim
    // substrings of `args` even when numeric labels are also rewritten.
    record_pc_rel_external_candidate(text.sec_idx, op_lo, args, source_slice, scratch);
    let rewritten = text
        .resolve_numeric_refs_into(args, &mut scratch.ref_buf)
        .map_err(|r| line_error(line_no, r))?;
    let resolved_args: &str = if rewritten {
        scratch.ref_buf.as_str()
    } else {
        args
    };
    if let Some(bytes) = fma4_lower(op_lo, resolved_args).map_err(|r| line_error(line_no, r))? {
        flush_batch(
            text.encoder_mut(),
            &mut scratch.batch_buf,
            &mut scratch.batch_line,
        )?;
        text.encoder_mut()
            .db(&bytes)
            .map(|_| ())
            .map_err(|e| line_error_display(line_no, &e))
    } else if let Some((bytes, len)) =
        system_op_lower(op_lo, resolved_args).map_err(|r| line_error(line_no, r))?
    {
        flush_batch(
            text.encoder_mut(),
            &mut scratch.batch_buf,
            &mut scratch.batch_line,
        )?;
        text.encoder_mut()
            .db(&bytes[..len])
            .map(|_| ())
            .map_err(|e| line_error_display(line_no, &e))
    } else {
        if scratch.batch_buf.is_empty() {
            scratch.batch_line = line_no;
        }
        if !rewritten {
            scratch.batch_buf.push_str(stmt);
        } else {
            scratch.batch_buf.push_str(op);
            scratch.batch_buf.push(' ');
            scratch.batch_buf.push_str(resolved_args);
        }
        scratch.batch_buf.push('\n');
        if scratch.batch_buf.len() >= BATCH_FLUSH_BYTES {
            flush_batch(
                text.encoder_mut(),
                &mut scratch.batch_buf,
                &mut scratch.batch_line,
            )?;
        }
        Ok(())
    }
}

#[inline]
fn is_external_symbol(tok: &str) -> bool {
    !tok.starts_with(".L") && is_valid_symbol_name(tok) && !is_x86_register(tok)
}

#[inline]
fn is_pc_rel_branch_op_lower(op_lo: &str) -> bool {
    matches!(
        op_lo,
        "call"
            | "jmp"
            | "ja"
            | "jae"
            | "jb"
            | "jbe"
            | "jc"
            | "je"
            | "jg"
            | "jge"
            | "jl"
            | "jle"
            | "jna"
            | "jnae"
            | "jnb"
            | "jnbe"
            | "jnc"
            | "jne"
            | "jng"
            | "jnge"
            | "jnl"
            | "jnle"
            | "jno"
            | "jnp"
            | "jns"
            | "jnz"
            | "jo"
            | "jp"
            | "jpe"
            | "jpo"
            | "js"
            | "jz"
    )
}

#[inline]
fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let sb = s.as_bytes();
    let pb = prefix.as_bytes();
    if sb.len() >= pb.len() && sb[..pb.len()].eq_ignore_ascii_case(pb) {
        Some(&s[pb.len()..])
    } else {
        None
    }
}

fn is_x86_register(tok: &str) -> bool {
    let mut buf = [0u8; 8];
    if let Some(lo) = lower_ascii_into(tok, &mut buf) {
        if matches!(
            lo,
            "rax"
                | "rbx"
                | "rcx"
                | "rdx"
                | "rsi"
                | "rdi"
                | "rbp"
                | "rsp"
                | "rip"
                | "eax"
                | "ebx"
                | "ecx"
                | "edx"
                | "esi"
                | "edi"
                | "ebp"
                | "esp"
                | "eip"
                | "ax"
                | "bx"
                | "cx"
                | "dx"
                | "si"
                | "di"
                | "bp"
                | "sp"
                | "al"
                | "bl"
                | "cl"
                | "dl"
                | "sil"
                | "dil"
                | "bpl"
                | "spl"
                | "ah"
                | "bh"
                | "ch"
                | "dh"
                | "cs"
                | "ds"
                | "es"
                | "fs"
                | "gs"
                | "ss"
        ) {
            return true;
        }
        if let Some(rest) = lo.strip_prefix('r') {
            let digits = rest.strip_suffix(['d', 'w', 'b']).unwrap_or(rest);
            if matches!(digits.parse::<u8>(), Ok(8..=15)) {
                return true;
            }
        }
    }
    for prefix in ["xmm", "ymm", "zmm", "cr", "dr", "mm", "st"] {
        if let Some(rest) = strip_ascii_prefix_ignore_case(tok, prefix)
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    false
}

#[inline]
fn record_ext_cand(scratch: &mut AssembleScratch, sec_idx: u16, sym_idx: u32) {
    let pair = (sec_idx, sym_idx);
    if !scratch.ext_candidates.contains(&pair) {
        scratch.ext_candidates.push(pair);
    }
}

fn record_pc_rel_external_candidate(
    sec_idx: u16,
    op_lo: &str,
    args: &str,
    source_slice: &str,
    scratch: &mut AssembleScratch,
) {
    if is_pc_rel_branch_op_lower(op_lo) && is_external_symbol(args) {
        let idx = scratch.intern_sym(source_slice, args) as u32;
        record_ext_cand(scratch, sec_idx, idx);
        return;
    }
    let Some(open) = args.find('[') else {
        return;
    };
    let Some(close_rel) = args[open + 1..].find(']') else {
        return;
    };
    let inner = args[open + 1..open + 1 + close_rel].trim();
    let Some((lhs, rhs)) = inner.split_once('+') else {
        return;
    };
    if !lhs.trim().eq_ignore_ascii_case("rip") {
        return;
    }
    let rhs = rhs.trim();
    let end = rhs
        .bytes()
        .position(|b| !is_word_byte(b))
        .unwrap_or(rhs.len());
    let sym = &rhs[..end];
    if is_external_symbol(sym) {
        let idx = scratch.intern_sym(source_slice, sym) as u32;
        record_ext_cand(scratch, sec_idx, idx);
    }
}

// asm-kit 0.2.1 supports FMA3 but lacks the four-register VEX forms.
// Keep the original operation and operand order, including for scalar
// instructions whose upper lanes come from the first source register.
fn fma4_lower(lower: &str, args: &str) -> Result<Option<[u8; 6]>, &'static str> {
    if lower.len() < 8 || !lower.starts_with("vf") {
        return Ok(None);
    }
    let (family, ty) = lower.split_at(lower.len() - 2);
    let base = match family {
        "vfmadd" => 0x68,
        "vfmsub" => 0x6c,
        "vfnmadd" => 0x78,
        "vfnmsub" => 0x7c,
        "vfmaddsub" => 0x5c,
        "vfmsubadd" => 0x5e,
        _ => return Ok(None),
    };
    let opcode = base
        + match ty {
            "ps" => 0,
            "pd" => 1,
            "ss" if base >= 0x68 => 2,
            "sd" if base >= 0x68 => 3,
            _ => return Err("invalid FMA4 type"),
        };
    let wide = strip_ascii_prefix_ignore_case(args, "ymm").is_some();
    if wide && ty.starts_with('s') {
        return Err("scalar FMA4 requires XMM registers");
    }
    let prefix = if wide { "ymm" } else { "xmm" };
    let mut operands = args.split(',');
    let mut reg = || {
        operands
            .next()
            .and_then(|s| strip_ascii_prefix_ignore_case(s.trim(), prefix))
            .and_then(|s| s.parse::<u8>().ok())
            .filter(|&n| n < 16)
            .ok_or("expected four matching FMA4 vector registers")
    };
    let (dst, x, y, z) = (reg()?, reg()?, reg()?, reg()?);
    if operands.next().is_some() {
        return Err("extra FMA4 operand");
    }
    // VEX.66.0F3A.W1: ModRM.reg = dst, vvvv = x, imm[7:4] = y, ModRM.rm = z.
    Ok(Some([
        0xc4,
        0xe3 ^ ((dst & 8) << 4) ^ ((z & 8) << 2),
        0x81 | ((x ^ 15) << 3) | ((wide as u8) << 2),
        opcode,
        0xc0 | ((dst & 7) << 3) | (z & 7),
        y << 4,
    ]))
}

// asm-kit 0.2.1 omits several x86-64 system and AMD SVM instructions used by the
// bare-metal kernel (`retfq`, SVM `vmrun`/`vmmcall`/`vmload`/`vmsave`/`stgi`/`clgi`,
// `lgdt`/`lidt`/`invlpg`, `ltr`, and `mov` to/from control registers `cr0`/`cr2`/`cr3`/`cr4`/`cr8`).
fn system_op_lower(lower: &str, args: &str) -> Result<Option<([u8; 9], usize)>, &'static str> {
    let args = args.trim();
    match lower {
        "retfq" => {
            if !args.is_empty() {
                return Err("retfq takes no operands");
            }
            Ok(Some(([0x48, 0xcb, 0, 0, 0, 0, 0, 0, 0], 2)))
        }
        "vmmcall" | "stgi" | "clgi" => {
            if !args.is_empty() {
                return Err("SVM instruction takes no operands");
            }
            let b2 = match lower {
                "vmmcall" => 0xd9,
                "stgi" => 0xdc,
                "clgi" => 0xdd,
                _ => unreachable!(),
            };
            Ok(Some(([0x0f, 0x01, b2, 0, 0, 0, 0, 0, 0], 3)))
        }
        "vmrun" | "vmload" | "vmsave" => {
            if !args.is_empty() && !args.eq_ignore_ascii_case("rax") {
                return Err("SVM instruction expects rax or no operand");
            }
            let b2 = match lower {
                "vmrun" => 0xd8,
                "vmload" => 0xda,
                "vmsave" => 0xdb,
                _ => unreachable!(),
            };
            Ok(Some(([0x0f, 0x01, b2, 0, 0, 0, 0, 0, 0], 3)))
        }
        "lgdt" | "lidt" | "invlpg" => {
            let ext = match lower {
                "lgdt" => 2u8,
                "lidt" => 3u8,
                "invlpg" => 7u8,
                _ => unreachable!(),
            };
            Ok(Some(encode_0f01_mem(ext, args)?))
        }
        "ltr" => {
            let reg = gpr16(args).ok_or("ltr requires a 16-bit general-purpose register")?;
            let mut out = [0u8; 9];
            let mut n = 0;
            if reg >= 8 {
                out[n] = 0x41;
                n += 1;
            }
            out[n] = 0x0f;
            out[n + 1] = 0x00;
            out[n + 2] = 0xd8 | (reg & 7);
            Ok(Some((out, n + 3)))
        }
        "mov" => {
            if let Some(enc) = encode_mov_cr(args)? {
                Ok(Some(enc))
            } else {
                encode_mov_sreg(args)
            }
        }
        _ => Ok(None),
    }
}

#[inline]
fn gpr64(s: &str) -> Option<u8> {
    let mut buf = [0u8; 4];
    match lower_ascii_into(s.trim(), &mut buf)? {
        "rax" => Some(0),
        "rcx" => Some(1),
        "rdx" => Some(2),
        "rbx" => Some(3),
        "rsp" => Some(4),
        "rbp" => Some(5),
        "rsi" => Some(6),
        "rdi" => Some(7),
        "r8" => Some(8),
        "r9" => Some(9),
        "r10" => Some(10),
        "r11" => Some(11),
        "r12" => Some(12),
        "r13" => Some(13),
        "r14" => Some(14),
        "r15" => Some(15),
        _ => None,
    }
}

#[inline]
fn gpr16(s: &str) -> Option<u8> {
    let mut buf = [0u8; 4];
    match lower_ascii_into(s.trim(), &mut buf)? {
        "ax" => Some(0),
        "cx" => Some(1),
        "dx" => Some(2),
        "bx" => Some(3),
        "sp" => Some(4),
        "bp" => Some(5),
        "si" => Some(6),
        "di" => Some(7),
        "r8w" => Some(8),
        "r9w" => Some(9),
        "r10w" => Some(10),
        "r11w" => Some(11),
        "r12w" => Some(12),
        "r13w" => Some(13),
        "r14w" => Some(14),
        "r15w" => Some(15),
        _ => None,
    }
}

#[inline]
fn gpr32(s: &str) -> Option<u8> {
    let mut buf = [0u8; 4];
    match lower_ascii_into(s.trim(), &mut buf)? {
        "eax" => Some(0),
        "ecx" => Some(1),
        "edx" => Some(2),
        "ebx" => Some(3),
        "esp" => Some(4),
        "ebp" => Some(5),
        "esi" => Some(6),
        "edi" => Some(7),
        "r8d" => Some(8),
        "r9d" => Some(9),
        "r10d" => Some(10),
        "r11d" => Some(11),
        "r12d" => Some(12),
        "r13d" => Some(13),
        "r14d" => Some(14),
        "r15d" => Some(15),
        _ => None,
    }
}

#[inline]
fn seg_reg(s: &str) -> Option<u8> {
    let b = s.trim().as_bytes();
    if b.len() != 2 {
        return None;
    }
    match (b[0].to_ascii_lowercase(), b[1].to_ascii_lowercase()) {
        (b'e', b's') => Some(0),
        (b'c', b's') => Some(1),
        (b's', b's') => Some(2),
        (b'd', b's') => Some(3),
        (b'f', b's') => Some(4),
        (b'g', b's') => Some(5),
        _ => None,
    }
}

// asm-kit 0.2.1 misencodes `mov sreg, r16` as a GPR-to-GPR move (`66 89`), clobbering
// general registers instead of emitting `8E /r` (`mov Sreg, r/m16`) or `8C /r`.
fn encode_mov_sreg(args: &str) -> Result<Option<([u8; 9], usize)>, &'static str> {
    let Some((dst, src)) = args.split_once(',') else {
        return Ok(None);
    };
    let dst = dst.trim();
    let src = src.trim();
    let dst_sreg = seg_reg(dst);
    let src_sreg = seg_reg(src);
    if dst_sreg.is_none() && src_sreg.is_none() {
        return Ok(None);
    }
    if src.contains(',') || (dst_sreg.is_some() && src_sreg.is_some()) {
        return Err("invalid segment register mov operand");
    }
    let mut out = [0u8; 9];
    let mut n = 0;
    if let Some(sreg) = dst_sreg {
        if sreg == 1 {
            return Err("cannot mov directly to cs");
        }
        let reg = gpr16(src)
            .or_else(|| gpr32(src))
            .or_else(|| gpr64(src))
            .ok_or("mov to segment register requires general-purpose register")?;
        if reg >= 8 {
            out[n] = 0x41;
            n += 1;
        }
        out[n] = 0x8e;
        out[n + 1] = 0xc0 | (sreg << 3) | (reg & 7);
        Ok(Some((out, n + 2)))
    } else {
        let sreg = src_sreg.unwrap();
        let (reg, is16) = if let Some(r) = gpr16(dst) {
            (r, true)
        } else if let Some(r) = gpr32(dst).or_else(|| gpr64(dst)) {
            (r, false)
        } else {
            return Err("mov from segment register requires general-purpose register");
        };
        if is16 {
            out[n] = 0x66;
            n += 1;
        }
        if reg >= 8 {
            out[n] = 0x41;
            n += 1;
        }
        out[n] = 0x8c;
        out[n + 1] = 0xc0 | (sreg << 3) | (reg & 7);
        Ok(Some((out, n + 2)))
    }
}

#[inline]
fn control_reg(s: &str) -> Option<u8> {
    let b = s.trim().as_bytes();
    if b.len() != 3 || !b[0].eq_ignore_ascii_case(&b'c') || !b[1].eq_ignore_ascii_case(&b'r') {
        return None;
    }
    match b[2] {
        b'0' => Some(0),
        b'2' => Some(2),
        b'3' => Some(3),
        b'4' => Some(4),
        b'8' => Some(8),
        _ => None,
    }
}

fn parse_disp(raw: &str, neg: bool) -> Result<i32, &'static str> {
    let raw = raw.trim();
    let mag = if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16)
    } else {
        raw.parse::<u32>()
    }
    .map_err(|_| "invalid memory displacement")?;
    let val = if neg { -(mag as i64) } else { mag as i64 };
    i32::try_from(val).map_err(|_| "memory displacement out of 32-bit signed range")
}

fn encode_0f01_mem(ext: u8, raw_args: &str) -> Result<([u8; 9], usize), &'static str> {
    let inner = raw_args
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .ok_or("expected [reg64] memory operand")?
        .trim();
    let (base_str, disp) = if let Some((l, r)) = inner.split_once('+') {
        (l, parse_disp(r, false)?)
    } else if let Some((l, r)) = inner.split_once('-') {
        (l, parse_disp(r, true)?)
    } else {
        (inner, 0)
    };
    let base = gpr64(base_str).ok_or("expected 64-bit base register in memory operand")?;
    let mut out = [0u8; 9];
    let mut n = 0;
    if base >= 8 {
        out[n] = 0x41;
        n += 1;
    }
    out[n] = 0x0f;
    out[n + 1] = 0x01;
    n += 2;
    let rm = base & 7;
    let (mod_bits, disp_len) = if disp == 0 && rm != 5 {
        (0x00u8, 0usize)
    } else if i8::try_from(disp).is_ok() {
        (0x40u8, 1usize)
    } else {
        (0x80u8, 4usize)
    };
    out[n] = mod_bits | (ext << 3) | rm;
    n += 1;
    if rm == 4 {
        out[n] = 0x24;
        n += 1;
    }
    if disp_len == 1 {
        out[n] = (disp as i8) as u8;
        n += 1;
    } else if disp_len == 4 {
        out[n..n + 4].copy_from_slice(&disp.to_le_bytes());
        n += 4;
    }
    Ok((out, n))
}

#[inline]
fn is_cr_like(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() > 2
        && b[0].eq_ignore_ascii_case(&b'c')
        && b[1].eq_ignore_ascii_case(&b'r')
        && b[2..].iter().all(u8::is_ascii_digit)
}

fn encode_mov_cr(args: &str) -> Result<Option<([u8; 9], usize)>, &'static str> {
    let Some((dst, src)) = args.split_once(',') else {
        return Ok(None);
    };
    let dst = dst.trim();
    let src = src.trim();
    if !is_cr_like(dst) && !is_cr_like(src) {
        return Ok(None);
    }
    if src.contains(',') {
        return Err("extra mov operand");
    }
    let (opcode, cr, reg) = if let Some(cr) = control_reg(src) {
        let reg = gpr64(dst).ok_or("mov from control register requires 64-bit GPR")?;
        (0x20u8, cr, reg)
    } else if let Some(cr) = control_reg(dst) {
        let reg = gpr64(src).ok_or("mov to control register requires 64-bit GPR")?;
        (0x22u8, cr, reg)
    } else {
        return Err("unsupported control register");
    };
    let mut out = [0u8; 9];
    let mut n = 0;
    let rex = 0x40 | ((cr & 8) >> 1) | ((reg & 8) >> 3);
    if rex != 0x40 {
        out[n] = rex;
        n += 1;
    }
    out[n] = 0x0f;
    out[n + 1] = opcode;
    out[n + 2] = 0xc0 | ((cr & 7) << 3) | (reg & 7);
    Ok(Some((out, n + 3)))
}
