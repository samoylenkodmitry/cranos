//! Assemble self-contained x86-64 text sections for hosted Cranelift.
//! The encoder resolves local PC-relative references. Absolute fixups and
//! cross-section references need ELF relocations and must fail here.
use asm_kit::{Arch, Assembler, RelocKind, ResourceLimits};
use object::write::{Object, Symbol, SymbolSection};
use object::{
    Architecture, BinaryFormat, Endianness, SectionKind, SymbolFlags, SymbolKind, SymbolScope,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

const MAX_SOURCE: usize = 512 * 1024;
const MAX_LABELS: usize = 4096;
const MAX_TEXT: usize = 1024 * 1024;
const RESERVED: &str = "__cranos_asm_";
const END: &str = "__cranos_asm_end_";
const LOCAL: &str = "__cranos_asm_num_";

fn name(s: &str) -> Result<&str, String> {
    let s = s.trim();
    if s.is_empty()
        || s.starts_with(RESERVED)
        || s.starts_with(|c: char| c.is_ascii_digit())
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.$".contains(&b))
    {
        return Err("invalid symbol".into());
    }
    Ok(s)
}

fn numeric_label(s: &str) -> Option<u32> {
    let s = s.trim();
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

fn numeric_ref(token: &str) -> Option<(u32, bool)> {
    let (digits, forward) = if let Some(d) = token.strip_suffix('f') {
        (d, true)
    } else {
        (token.strip_suffix('b')?, false)
    };
    Some((numeric_label(digits)?, forward))
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$')
}

struct Text<'a> {
    encoder: Assembler,
    labels: Vec<&'a str>,
    sized: BTreeSet<&'a str>,
    numeric_counts: BTreeMap<u32, usize>,
    pending_forward: BTreeMap<u32, usize>,
}

impl Default for Text<'_> {
    fn default() -> Self {
        let mut encoder = Assembler::new(Arch::X86_64);
        encoder.limits(ResourceLimits {
            max_output_bytes: MAX_TEXT,
            max_statements: 65536,
            max_labels: 2 * MAX_LABELS,
            ..Default::default()
        });
        Self {
            encoder,
            labels: Vec::new(),
            sized: BTreeSet::new(),
            numeric_counts: BTreeMap::new(),
            pending_forward: BTreeMap::new(),
        }
    }
}

impl Text<'_> {
    fn define_numeric(&mut self, n: u32) -> usize {
        let entry = self.numeric_counts.entry(n).or_insert(0);
        *entry += 1;
        let occ = *entry;
        if self.pending_forward.get(&n) == Some(&occ) {
            self.pending_forward.remove(&n);
        }
        occ
    }

    fn resolve_numeric_refs<'a>(&mut self, args: &'a str) -> Result<Cow<'a, str>, &'static str> {
        let bytes = args.as_bytes();
        let mut i = 0;
        let mut copied = 0;
        let mut out = String::new();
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
            let count = self.numeric_counts.get(&n).copied().unwrap_or(0);
            let occ = if forward {
                let next = count + 1;
                self.pending_forward.insert(n, next);
                next
            } else {
                if count == 0 {
                    return Err("undefined backward numeric label");
                }
                count
            };
            if out.is_empty() {
                out.reserve(args.len() + 32);
            }
            out.push_str(&args[copied..start]);
            let _ = write!(out, "{LOCAL}{n}_{occ}");
            copied = i;
        }
        if copied == 0 {
            Ok(Cow::Borrowed(args))
        } else {
            out.push_str(&args[copied..]);
            Ok(Cow::Owned(out))
        }
    }
}

pub fn assemble(source: &str) -> Result<Vec<u8>, String> {
    if source.len() > MAX_SOURCE {
        return Err("assembly exceeds source limit".into());
    }
    let mut sections = BTreeMap::<&str, Text>::new();
    let mut section = ".text";
    let mut globals = BTreeSet::new();
    let mut defined = BTreeSet::new();
    let mut functions = BTreeSet::new();
    let mut total_numeric = 0usize;
    let mut intel = false;
    for (index, raw) in source.lines().enumerate() {
        let line = raw
            .split("//")
            .next()
            .unwrap()
            .split('#')
            .next()
            .unwrap()
            .trim();
        if line.is_empty() {
            continue;
        }
        let fail = |reason: &str| format!("line {}: {reason}", index + 1);
        if line.len() > 2048 || line.contains(';') || !line.is_ascii() {
            return Err(fail("expected one ASCII statement"));
        }
        let (op, args) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let args = args.trim();
        match op {
            ".intel_syntax" if args == "noprefix" => intel = true,
            ".att_syntax" if args.is_empty() || args == "prefix" => intel = false,
            ".text" if args.is_empty() => section = ".text",
            ".section" => {
                let mut parts = args.split(',').map(str::trim);
                let id = name(parts.next().unwrap())?;
                if !(id == ".text" || id.starts_with(".text."))
                    || parts.next() != Some("\"ax\"")
                    || parts.next() != Some("@progbits")
                    || parts.next().is_some()
                {
                    return Err(fail("unsupported section"));
                }
                section = id;
            }
            ".global" | ".globl" => {
                globals.insert(name(args)?);
            }
            ".type" => {
                let (id, ty) = args.split_once(',').ok_or_else(|| fail("missing type"))?;
                if !matches!(ty.trim(), "@function" | "%function") {
                    return Err(fail("expected function type"));
                }
                functions.insert(name(id)?);
            }
            ".size" => {
                let (id, expr) = args.split_once(',').ok_or_else(|| fail("missing size"))?;
                let id = name(id)?;
                let text = sections.entry(section).or_default();
                if expr.trim().strip_prefix(".-").map(str::trim) != Some(id)
                    || !text.labels.contains(&id)
                    || !text.sized.insert(id)
                {
                    return Err(fail("expected .size symbol, .-symbol in defining section"));
                }
                text.encoder
                    .label(&format!("{END}{id}"))
                    .map_err(|e| fail(&e.to_string()))?;
            }
            _ if line.ends_with(':') => {
                let raw_label = &line[..line.len() - 1];
                if let Some(n) = numeric_label(raw_label) {
                    total_numeric += 1;
                    if defined.len() + total_numeric > MAX_LABELS {
                        return Err(fail("duplicate label or too many labels"));
                    }
                    let text = sections.entry(section).or_default();
                    let occ = text.define_numeric(n);
                    text.encoder
                        .label(&format!("{LOCAL}{n}_{occ}"))
                        .map_err(|e| fail(&e.to_string()))?;
                } else {
                    let id = name(raw_label)?;
                    if !defined.insert(id) || defined.len() + total_numeric > MAX_LABELS {
                        return Err(fail("duplicate label or too many labels"));
                    }
                    let text = sections.entry(section).or_default();
                    text.encoder.label(id).map_err(|e| fail(&e.to_string()))?;
                    text.labels.push(id);
                }
            }
            _ => {
                // Only instruction lines go through the encoder's parser. Do not
                // pass directives, macros, data definitions or nested expressions.
                if !intel
                    || !op.starts_with(|c: char| c.is_ascii_alphabetic())
                    || !op.bytes().all(|b| b.is_ascii_alphanumeric())
                    || matches!(
                        op.to_ascii_lowercase().as_str(),
                        "db" | "dw" | "dd" | "dq" | "times" | "org" | "equ" | "align"
                    )
                    || args.contains([':', '(', ')', '\\', '"', '\'', '%', '=', '{', '}'])
                {
                    return Err(fail("expected Intel instruction or supported directive"));
                }
                let text = sections.entry(section).or_default();
                let resolved = text.resolve_numeric_refs(args).map_err(fail)?;
                if let Some(bytes) = fma4(op, &resolved).map_err(fail)? {
                    text.encoder.db(&bytes)
                } else if matches!(resolved, Cow::Borrowed(_)) {
                    text.encoder.emit(line)
                } else {
                    text.encoder.emit(&format!("{op} {resolved}"))
                }
                .map_err(|e| fail(&e.to_string()))?;
            }
        }
    }
    if defined.is_empty() || !globals.is_subset(&defined) || !functions.is_subset(&defined) {
        return Err("missing assembly symbol definition".into());
    }
    let mut elf = Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let mut remaining = MAX_TEXT;
    for (section, text) in sections {
        if !text.pending_forward.is_empty() {
            return Err("undefined forward numeric label".into());
        }
        let code = text.encoder.finish().map_err(|e| e.to_string())?;
        if code.is_empty() || code.len() > remaining {
            return Err("empty or oversized text".into());
        }
        if code
            .relocations()
            .iter()
            .any(|r| r.kind != RelocKind::X86Relative)
        {
            return Err("unsupported assembly relocation".into());
        }
        remaining -= code.len();
        let sid = elf.add_section(Vec::new(), section.as_bytes().to_vec(), SectionKind::Text);
        elf.append_section_data(sid, code.bytes(), 1);
        for id in text.labels {
            let start = code.label_address(id).ok_or("missing label")?;
            let size = if text.sized.contains(id) {
                code.label_address(&format!("{END}{id}"))
                    .ok_or("missing end label")?
                    .checked_sub(start)
                    .ok_or("invalid symbol range")?
            } else {
                0
            };
            elf.add_symbol(Symbol {
                name: id.as_bytes().to_vec(),
                value: start,
                size,
                kind: if functions.contains(id) || globals.contains(id) {
                    SymbolKind::Text
                } else {
                    SymbolKind::Label
                },
                scope: if globals.contains(id) {
                    SymbolScope::Dynamic
                } else {
                    SymbolScope::Compilation
                },
                weak: false,
                section: SymbolSection::Section(sid),
                flags: SymbolFlags::None,
            });
        }
    }
    elf.write().map_err(|e| e.to_string())
}

// asm-kit 0.2.1 supports FMA3 but lacks the four-register VEX forms.
// Keep the original operation and operand order, including for scalar
// instructions whose upper lanes come from the first source register.
fn fma4(op: &str, args: &str) -> Result<Option<[u8; 6]>, &'static str> {
    let lower = op.to_ascii_lowercase();
    let (family, ty) = lower.split_at(lower.len().saturating_sub(2));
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
    let args = args.to_ascii_lowercase();
    let wide = args.starts_with("ymm");
    if wide && ty.starts_with('s') {
        return Err("scalar FMA4 requires XMM registers");
    }
    let prefix = if wide { "ymm" } else { "xmm" };
    let mut operands = args.split(',');
    let mut reg = || {
        operands
            .next()
            .and_then(|s| s.trim().strip_prefix(prefix))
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
