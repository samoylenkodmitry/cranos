//! Pure-safe, zero-copy GNU/SVR4/BSD `ar` and Rust `.rlib` archive reader,
//! symbol table index, demand-driven linker extractor, and deterministic writer.
//!
//! Designed for CranOS Track F native linking (`libcore.rlib`, `liballoc.rlib`,
//! `libcompiler_builtins.rlib`, and C `.a` static libraries) without GNU `ld` or `lld`:
//! - Zero-allocation [`Archive::parse`], [`Archive::iter_members`], [`Archive::iter_symbols`],
//!   and [`Archive::find_member_at`] supporting GNU `/` (32-bit BE), GNU `/SYM64/` (64-bit BE),
//!   BSD `__.SYMDEF` / `__.SYMDEF SORTED` (32-bit LE), BSD `__.SYMDEF_64` (64-bit LE),
//!   GNU `//` long filename tables, BSD `#1/<len>` extended filenames, and Rust `.rlib`
//!   member classification (`lib.rmeta` + ELF64 x86-64 `.rcgu.o`),
//! - Fail-closed rejection of thin archives (`!<thin>\n`), truncated headers, bad trailers,
//!   integer overflows, invalid name offsets, and dangling or mid-member symbol offsets,
//! - Deterministic [`ArchiveIndex`] with first-member-wins duplicate symbol resolution and
//!   Unix fixed-point demand extraction ([`resolve_demand_across_archives`]) supporting both
//!   ordered left-to-right archives and circular `--start-group` / `--end-group` groups,
//! - Deterministic reproducible GNU/SVR4 archive writers ([`write_gnu_archive`] and
//!   [`write_gnu_archive_64`]) with zeroed timestamps/UID/GID and exact 2-byte alignment.

#![forbid(unsafe_code)]

use alloc::vec::Vec;
use core::fmt;

/// Standard 8-byte `ar` archive file magic (`!<arch>\n`).
pub const ARCHIVE_MAGIC: &[u8; 8] = b"!<arch>\n";
/// Thin archive file magic (`!<thin>\n`), rejected fail-closed as unsupported.
pub const THIN_ARCHIVE_MAGIC: &[u8; 8] = b"!<thin>\n";
/// Fixed byte length of each ASCII member header.
pub const MEMBER_HEADER_SIZE: usize = 60;
/// Two-byte trailer terminating every valid 60-byte `ar` member header.
pub const HEADER_TRAILER: &[u8; 2] = b"`\n";
/// Safety cap on regular members accepted in a single archive.
pub const MAX_ARCHIVE_MEMBERS: usize = 65_536;
/// Safety cap on indexed symbols accepted in a single archive symbol table.
pub const MAX_ARCHIVE_SYMBOLS: usize = 1_048_576;

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EM_X86_64: u16 = 62;

/// Fail-closed error returned during archive parsing, indexing, or writing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArchiveError {
    /// Archive buffer was shorter than the 8-byte magic header.
    TooShort,
    /// Archive did not begin with `!<arch>\n`.
    BadMagic,
    /// Thin archives (`!<thin>\n`) reference external files and are not supported.
    UnsupportedThinArchive,
    /// Member header at `offset` was truncated below 60 bytes.
    TruncatedHeader {
        /// Byte offset where the truncated header began.
        offset: u64,
    },
    /// Member header at `offset` did not end with `` `\n ``.
    BadHeaderTrailer {
        /// Byte offset of the malformed header.
        offset: u64,
    },
    /// ASCII numeric header field could not be parsed.
    InvalidHeaderField {
        /// Byte offset of the malformed header.
        offset: u64,
        /// Name of the malformed header field.
        field: &'static str,
    },
    /// Member payload extended past the end of the archive buffer.
    MemberOutOfBounds {
        /// Byte offset of the member header.
        offset: u64,
        /// Declared member body size in bytes.
        size: u64,
    },
    /// Checked offset or size arithmetic overflowed.
    ArithmeticOverflow,
    /// GNU `/<offset>` filename reference occurred without a preceding `//` table.
    MissingLongNameTable {
        /// Byte offset of the member header.
        offset: u64,
    },
    /// GNU `/<offset>` filename reference pointed outside or past the `//` table.
    InvalidLongNameOffset {
        /// Byte offset of the member header.
        offset: u64,
        /// Byte offset requested within the `//` table.
        name_offset: usize,
    },
    /// BSD `#1/<len>` extended filename length was invalid or exceeded member body size.
    InvalidBsdExtendedName {
        /// Byte offset of the member header.
        offset: u64,
    },
    /// Member or symbol name was not valid UTF-8.
    InvalidUtf8Name {
        /// Byte offset of the member header (or symbol table).
        offset: u64,
    },
    /// Archive contained more than one symbol table member.
    DuplicateSymbolTable,
    /// Archive contained more than one GNU `//` long filename table member.
    DuplicateLongNameTable,
    /// Symbol table payload was truncated, misaligned, or malformed.
    MalformedSymbolTable(&'static str),
    /// Symbol table entry pointed to an offset that is not a valid regular member header.
    DanglingSymbolOffset {
        /// Zero-based index of the invalid symbol entry.
        symbol_index: usize,
        /// Invalid member header offset declared by the symbol table.
        target_offset: u64,
    },
    /// Declared symbol count exceeded [`MAX_ARCHIVE_SYMBOLS`].
    SymbolCountTooLarge(u64),
    /// Regular member count exceeded [`MAX_ARCHIVE_MEMBERS`].
    MemberCountTooLarge(usize),
    /// Input passed to an archive writer violated format constraints.
    InvalidWriterInput(&'static str),
}

impl fmt::Display for ArchiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort => write!(f, "archive shorter than 8-byte magic"),
            Self::BadMagic => write!(f, "invalid archive magic (expected !<arch>\\n)"),
            Self::UnsupportedThinArchive => write!(f, "thin archives (!<thin>\\n) are unsupported"),
            Self::TruncatedHeader { offset } => {
                write!(f, "truncated 60-byte member header at offset {offset}")
            }
            Self::BadHeaderTrailer { offset } => {
                write!(f, "invalid header trailer at offset {offset}")
            }
            Self::InvalidHeaderField { offset, field } => {
                write!(f, "invalid header field '{field}' at offset {offset}")
            }
            Self::MemberOutOfBounds { offset, size } => {
                write!(
                    f,
                    "member at offset {offset} with size {size} exceeds archive bounds"
                )
            }
            Self::ArithmeticOverflow => write!(f, "archive offset or size arithmetic overflow"),
            Self::MissingLongNameTable { offset } => {
                write!(
                    f,
                    "member at offset {offset} references GNU // table before it appeared"
                )
            }
            Self::InvalidLongNameOffset {
                offset,
                name_offset,
            } => write!(
                f,
                "invalid GNU long name offset {name_offset} in member at offset {offset}"
            ),
            Self::InvalidBsdExtendedName { offset } => {
                write!(f, "invalid BSD #1/<len> extended name at offset {offset}")
            }
            Self::InvalidUtf8Name { offset } => {
                write!(f, "non-UTF-8 name at offset {offset}")
            }
            Self::DuplicateSymbolTable => write!(f, "archive contains multiple symbol tables"),
            Self::DuplicateLongNameTable => {
                write!(f, "archive contains multiple GNU // long filename tables")
            }
            Self::MalformedSymbolTable(msg) => write!(f, "malformed archive symbol table: {msg}"),
            Self::DanglingSymbolOffset {
                symbol_index,
                target_offset,
            } => write!(
                f,
                "symbol #{symbol_index} points to invalid member offset {target_offset}"
            ),
            Self::SymbolCountTooLarge(n) => write!(f, "symbol count {n} exceeds safety ceiling"),
            Self::MemberCountTooLarge(n) => write!(f, "member count {n} exceeds safety ceiling"),
            Self::InvalidWriterInput(msg) => write!(f, "invalid archive writer input: {msg}"),
        }
    }
}

impl core::error::Error for ArchiveError {}

/// Detected symbol table format embedded in an archive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SymbolTableFormat {
    /// Archive carries no embedded symbol table.
    None,
    /// GNU/SVR4 `/` 32-bit big-endian symbol table.
    Gnu32,
    /// GNU/LLVM `/SYM64/` 64-bit big-endian symbol table.
    Gnu64,
    /// BSD `__.SYMDEF` / `__.SYMDEF SORTED` 32-bit little-endian ranlib table.
    Bsd32,
    /// BSD `__.SYMDEF_64` / `__.SYMDEF_64 SORTED` 64-bit little-endian ranlib table.
    Bsd64,
}

/// Content classification for a regular archive member (supporting Rust `.rlib` and `.a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemberKind {
    /// Little-endian ELF64 `EM_X86_64` relocatable object (`.o` / `.rcgu.o`).
    Elf64X86_64Object,
    /// Valid ELF object for a non-x86-64 or non-64-bit architecture.
    ElfOtherObject,
    /// Rust crate metadata payload (`lib.rmeta` or `*.rmeta`).
    RustMetadata,
    /// Non-ELF member (for example Mach-O object, COFF object, or auxiliary data).
    Other,
}

/// Zero-copy view of a single regular member inside an [`Archive`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchiveMember<'a> {
    /// Resolved UTF-8 member filename (GNU `//` and BSD `#1/<len>` already decoded).
    pub name: &'a str,
    /// Byte offset of this member's 60-byte header from the start of the archive.
    pub header_offset: u64,
    /// Parsed decimal modification timestamp (`0` for deterministic archives).
    pub mtime: u64,
    /// Parsed decimal owner user ID.
    pub uid: u32,
    /// Parsed decimal owner group ID.
    pub gid: u32,
    /// Parsed octal file mode.
    pub mode: u32,
    /// Zero-copy member payload bytes (with any BSD `#1/<len>` inline filename stripped).
    pub data: &'a [u8],
    /// Classified payload kind (ELF64 x86-64 object, Rust metadata, etc.).
    pub kind: MemberKind,
}

/// Pure-safe, zero-copy, zero-allocation view over a validated `ar` / `.rlib` archive.
#[derive(Clone, Copy, Debug)]
pub struct Archive<'a> {
    bytes: &'a [u8],
    symtab_format: SymbolTableFormat,
    symtab_data: &'a [u8],
    symtab_count: usize,
    long_names: Option<&'a [u8]>,
    member_count: usize,
}

impl<'a> Archive<'a> {
    /// Validates and parses an `ar` / `.rlib` archive buffer fail-closed with strictly zero
    /// heap allocations.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ArchiveError> {
        if bytes.len() < ARCHIVE_MAGIC.len() {
            return Err(ArchiveError::TooShort);
        }
        if bytes.starts_with(THIN_ARCHIVE_MAGIC) {
            return Err(ArchiveError::UnsupportedThinArchive);
        }
        if !bytes.starts_with(ARCHIVE_MAGIC) {
            return Err(ArchiveError::BadMagic);
        }

        let mut pos = ARCHIVE_MAGIC.len();
        let mut symtab_format = SymbolTableFormat::None;
        let mut symtab_data: &'a [u8] = &[];
        let mut symtab_offset = 0u64;
        let mut long_names: Option<&'a [u8]> = None;
        let mut member_count = 0usize;
        let mut stack_offsets = [0u64; 1024];

        while pos < bytes.len() {
            let parsed = parse_raw_entry(bytes, pos, long_names)?;
            match parsed.special {
                SpecialEntry::GnuSymtab32 => {
                    if symtab_format != SymbolTableFormat::None {
                        return Err(ArchiveError::DuplicateSymbolTable);
                    }
                    symtab_format = SymbolTableFormat::Gnu32;
                    symtab_data = parsed.payload;
                    symtab_offset = pos as u64;
                }
                SpecialEntry::GnuSymtab64 => {
                    if symtab_format != SymbolTableFormat::None {
                        return Err(ArchiveError::DuplicateSymbolTable);
                    }
                    symtab_format = SymbolTableFormat::Gnu64;
                    symtab_data = parsed.payload;
                    symtab_offset = pos as u64;
                }
                SpecialEntry::BsdSymtab32 => {
                    if symtab_format != SymbolTableFormat::None {
                        return Err(ArchiveError::DuplicateSymbolTable);
                    }
                    symtab_format = SymbolTableFormat::Bsd32;
                    symtab_data = parsed.payload;
                    symtab_offset = pos as u64;
                }
                SpecialEntry::BsdSymtab64 => {
                    if symtab_format != SymbolTableFormat::None {
                        return Err(ArchiveError::DuplicateSymbolTable);
                    }
                    symtab_format = SymbolTableFormat::Bsd64;
                    symtab_data = parsed.payload;
                    symtab_offset = pos as u64;
                }
                SpecialEntry::GnuLongNames => {
                    if long_names.is_some() {
                        return Err(ArchiveError::DuplicateLongNameTable);
                    }
                    long_names = Some(parsed.payload);
                }
                SpecialEntry::Regular => {
                    if member_count < stack_offsets.len() {
                        stack_offsets[member_count] = pos as u64;
                    }
                    member_count += 1;
                    if member_count > MAX_ARCHIVE_MEMBERS {
                        return Err(ArchiveError::MemberCountTooLarge(member_count));
                    }
                }
            }
            pos = parsed.next_pos;
        }

        let known_offsets = if member_count <= stack_offsets.len() {
            Some(&stack_offsets[..member_count])
        } else {
            None
        };
        let symtab_count = validate_symbol_table(
            bytes,
            long_names,
            symtab_format,
            symtab_data,
            symtab_offset,
            known_offsets,
        )?;

        Ok(Self {
            bytes,
            symtab_format,
            symtab_data,
            symtab_count,
            long_names,
            member_count,
        })
    }

    /// Returns the total archive length in bytes.
    pub const fn byte_len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns the number of regular (non-metadata-table) members in this archive.
    pub const fn member_count(&self) -> usize {
        self.member_count
    }

    /// Returns the number of symbol entries in the archive's symbol table (`0` if absent).
    pub const fn symbol_count(&self) -> usize {
        self.symtab_count
    }

    /// Returns the detected [`SymbolTableFormat`].
    pub const fn symbol_table_format(&self) -> SymbolTableFormat {
        self.symtab_format
    }

    /// Returns a zero-allocation lazy iterator over regular [`ArchiveMember`] entries.
    pub const fn iter_members(&self) -> MemberIter<'a> {
        MemberIter {
            bytes: self.bytes,
            long_names: self.long_names,
            pos: ARCHIVE_MAGIC.len(),
        }
    }

    /// Returns a zero-allocation lazy iterator over `(symbol_name, member_header_offset)` pairs.
    pub fn iter_symbols(&self) -> SymbolIter<'a> {
        SymbolIter::new(self.symtab_format, self.symtab_data, self.symtab_count)
    }

    /// Finds the regular member whose 60-byte header starts at exact byte offset `header_offset`
    /// with zero heap allocations. Returns `None` for invalid or mid-member offsets.
    pub fn find_member_at(&self, header_offset: u64) -> Option<ArchiveMember<'a>> {
        let Ok(target) = usize::try_from(header_offset) else {
            return None;
        };
        if target < ARCHIVE_MAGIC.len() || target >= self.bytes.len() || (target & 1) != 0 {
            return None;
        }
        let mut pos = ARCHIVE_MAGIC.len();
        while pos <= target && pos < self.bytes.len() {
            let parsed = parse_raw_entry(self.bytes, pos, self.long_names).ok()?;
            if pos == target {
                if parsed.special == SpecialEntry::Regular {
                    return Some(parsed.into_member(pos as u64));
                }
                return None;
            }
            pos = parsed.next_pos;
        }
        None
    }

    /// Finds the first regular member matching `name` with zero heap allocations.
    pub fn find_member_by_name(&self, name: &str) -> Option<ArchiveMember<'a>> {
        self.iter_members().find(|m| m.name == name)
    }

    /// Returns the Rust crate metadata (`lib.rmeta` / `*.rmeta`) payload if present.
    pub fn rust_metadata(&self) -> Option<&'a [u8]> {
        self.iter_members()
            .find(|m| m.kind == MemberKind::RustMetadata)
            .map(|m| m.data)
    }
}

/// Zero-allocation iterator over regular [`ArchiveMember`] records inside an [`Archive`].
#[derive(Clone, Debug)]
pub struct MemberIter<'a> {
    bytes: &'a [u8],
    long_names: Option<&'a [u8]>,
    pos: usize,
}

impl<'a> Iterator for MemberIter<'a> {
    type Item = ArchiveMember<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.pos < self.bytes.len() {
            let offset = self.pos as u64;
            let parsed = parse_raw_entry(self.bytes, self.pos, self.long_names).ok()?;
            self.pos = parsed.next_pos;
            if parsed.special == SpecialEntry::Regular {
                return Some(parsed.into_member(offset));
            }
        }
        None
    }
}

/// Zero-allocation iterator over `(symbol_name, member_header_offset)` records from an archive's
/// embedded symbol table (`/` / `/SYM64/` / `__.SYMDEF` / `__.SYMDEF_64`).
#[derive(Clone, Debug)]
pub struct SymbolIter<'a> {
    format: SymbolTableFormat,
    data: &'a [u8],
    count: usize,
    index: usize,
    str_cursor: usize,
    strtab_start: usize,
    strtab_len: usize,
}

impl<'a> SymbolIter<'a> {
    fn new(format: SymbolTableFormat, data: &'a [u8], count: usize) -> Self {
        let (str_cursor, strtab_start, strtab_len) = match format {
            SymbolTableFormat::None => (0, 0, 0),
            SymbolTableFormat::Gnu32 => (4 + count * 4, 4 + count * 4, 0),
            SymbolTableFormat::Gnu64 => (8 + count * 8, 8 + count * 8, 0),
            SymbolTableFormat::Bsd32 => {
                let ranlib_bytes = count * 8;
                let str_len_off = 4 + ranlib_bytes;
                let slen = read_u32_le(data, str_len_off).unwrap_or(0) as usize;
                (0, str_len_off + 4, slen)
            }
            SymbolTableFormat::Bsd64 => {
                let ranlib_bytes = count * 16;
                let str_len_off = 8 + ranlib_bytes;
                let slen = read_u64_le(data, str_len_off).unwrap_or(0) as usize;
                (0, str_len_off + 8, slen)
            }
        };
        Self {
            format,
            data,
            count,
            index: 0,
            str_cursor,
            strtab_start,
            strtab_len,
        }
    }
}

impl<'a> Iterator for SymbolIter<'a> {
    type Item = (&'a str, u64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.index >= self.count {
            return None;
        }
        let i = self.index;
        self.index += 1;

        match self.format {
            SymbolTableFormat::None => None,
            SymbolTableFormat::Gnu32 => {
                let member_offset = u64::from(read_u32_be(self.data, 4 + i * 4)?);
                let rest = self.data.get(self.str_cursor..)?;
                let nul_rel = rest.iter().position(|&b| b == 0)?;
                let name = core::str::from_utf8(&rest[..nul_rel]).ok()?;
                self.str_cursor += nul_rel + 1;
                Some((name, member_offset))
            }
            SymbolTableFormat::Gnu64 => {
                let member_offset = read_u64_be(self.data, 8 + i * 8)?;
                let rest = self.data.get(self.str_cursor..)?;
                let nul_rel = rest.iter().position(|&b| b == 0)?;
                let name = core::str::from_utf8(&rest[..nul_rel]).ok()?;
                self.str_cursor += nul_rel + 1;
                Some((name, member_offset))
            }
            SymbolTableFormat::Bsd32 => {
                let entry_off = 4 + i * 8;
                let strx = read_u32_le(self.data, entry_off)? as usize;
                let member_offset = u64::from(read_u32_le(self.data, entry_off + 4)?);
                let strtab = self
                    .data
                    .get(self.strtab_start..self.strtab_start + self.strtab_len)?;
                let rest = strtab.get(strx..)?;
                let nul_rel = rest.iter().position(|&b| b == 0)?;
                let name = core::str::from_utf8(&rest[..nul_rel]).ok()?;
                Some((name, member_offset))
            }
            SymbolTableFormat::Bsd64 => {
                let entry_off = 8 + i * 16;
                let strx = usize::try_from(read_u64_le(self.data, entry_off)?).ok()?;
                let member_offset = read_u64_le(self.data, entry_off + 8)?;
                let strtab = self
                    .data
                    .get(self.strtab_start..self.strtab_start + self.strtab_len)?;
                let rest = strtab.get(strx..)?;
                let nul_rel = rest.iter().position(|&b| b == 0)?;
                let name = core::str::from_utf8(&rest[..nul_rel]).ok()?;
                Some((name, member_offset))
            }
        }
    }
}

/// Deterministic symbol-to-member lookup index supporting O(log N) binary search and
/// Unix linker demand-driven extraction (duplicate symbols resolve deterministically to the
/// lowest member offset, matching GNU `ld` and `lld`).
#[derive(Clone, Debug, Default)]
pub struct ArchiveIndex<'a> {
    members: Vec<ArchiveMember<'a>>,
    symbols: Vec<(&'a str, usize)>,
    total_symbol_entries: usize,
}

impl<'a> ArchiveIndex<'a> {
    /// Rebuilds the symbol lookup index in-place from `archive`, reusing vector capacities.
    pub fn build_into(&mut self, archive: &Archive<'a>) -> Result<(), ArchiveError> {
        self.members.clear();
        if self.members.capacity() < archive.member_count() {
            self.members
                .reserve(archive.member_count() - self.members.capacity());
        }
        for member in archive.iter_members() {
            self.members.push(member);
        }

        self.symbols.clear();
        if self.symbols.capacity() < archive.symbol_count() {
            self.symbols
                .reserve(archive.symbol_count() - self.symbols.capacity());
        }
        for (sym_idx, (name, target_offset)) in archive.iter_symbols().enumerate() {
            let member_idx = self
                .members
                .binary_search_by_key(&target_offset, |m| m.header_offset)
                .map_err(|_| ArchiveError::DanglingSymbolOffset {
                    symbol_index: sym_idx,
                    target_offset,
                })?;
            self.symbols.push((name, member_idx));
        }

        self.total_symbol_entries = self.symbols.len();
        self.symbols
            .sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
        self.symbols.dedup_by(|a, b| a.0 == b.0);
        Ok(())
    }

    /// Builds a deterministic symbol lookup index from a validated [`Archive`].
    pub fn build(archive: &Archive<'a>) -> Result<Self, ArchiveError> {
        let mut idx = Self::default();
        idx.build_into(archive)?;
        Ok(idx)
    }

    /// Returns all regular archive members ordered by ascending header offset.
    pub fn members(&self) -> &[ArchiveMember<'a>] {
        &self.members
    }

    /// Returns the number of unique indexed symbols.
    pub fn unique_symbol_count(&self) -> usize {
        self.symbols.len()
    }

    /// Returns the total raw symbol entries seen before duplicate collapsing.
    pub const fn total_symbol_entries(&self) -> usize {
        self.total_symbol_entries
    }

    /// Looks up `symbol` in O(log N) with zero heap allocations, returning `(member_index, member)`.
    pub fn lookup_symbol(&self, symbol: &str) -> Option<(usize, ArchiveMember<'a>)> {
        let pos = self
            .symbols
            .binary_search_by_key(&symbol, |&(k, _)| k)
            .ok()?;
        let member_idx = self.symbols[pos].1;
        Some((member_idx, self.members[member_idx]))
    }

    /// Resolves demand-driven member extraction from this single archive to fixed point.
    pub fn resolve_demand<F>(
        &self,
        initial_undefined: &[&'a str],
        mut member_symbols_fn: F,
    ) -> DemandResolution<'a>
    where
        F: FnMut(ArchiveMember<'a>) -> MemberSymbolSummary<'a>,
    {
        resolve_demand_across_archives(
            &[self],
            initial_undefined,
            &[],
            GroupMode::Ordered,
            |_, member| member_symbols_fn(member),
        )
    }
}

/// Defined and newly required undefined symbols exposed by an extracted archive member.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemberSymbolSummary<'a> {
    /// Symbols defined by this extracted member.
    pub defined: Vec<&'a str>,
    /// Symbols referenced (undefined) by this extracted member.
    pub undefined: Vec<&'a str>,
}

/// Reference to an archive member extracted during demand-driven link resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractedMemberRef {
    /// Index of the owning archive inside the input `archives` slice.
    pub archive_index: usize,
    /// Index of the member inside that archive's `members()` slice.
    pub member_index: usize,
    /// Exact byte offset of the member header inside the archive.
    pub header_offset: u64,
}

/// Result of fixed-point demand-driven archive extraction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DemandResolution<'a> {
    /// Members extracted in deterministic resolution order (never duplicated, never unused).
    pub extracted: Vec<ExtractedMemberRef>,
    /// Any symbols that remained unresolved after reaching fixed point.
    pub unresolved: Vec<&'a str>,
}

/// Reusable scratch buffers for zero-allocation steady-state fixed-point demand extraction.
#[derive(Clone, Debug, Default)]
pub struct DemandScratch<'a> {
    defined: Vec<&'a str>,
    unresolved: Vec<&'a str>,
    extracted_flags: Vec<bool>,
    archive_bases: Vec<usize>,
}

impl<'a> DemandScratch<'a> {
    /// Creates empty reusable demand-resolution scratch buffers.
    pub const fn new() -> Self {
        Self {
            defined: Vec::new(),
            unresolved: Vec::new(),
            extracted_flags: Vec::new(),
            archive_bases: Vec::new(),
        }
    }
}

/// Multi-archive link traversal policy matching Unix `ld` / `lld`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupMode {
    /// Left-to-right ordered archive scan (`libA.a libB.a`); each archive still iterates to
    /// fixed point for intra-archive transitive dependencies.
    Ordered,
    /// Circular group scan (`--start-group libA.a libB.a --end-group`), iterating across all
    /// archives until fixed point.
    StartEndGroup,
}

#[inline]
fn sorted_vec_contains(sorted: &[&str], sym: &str) -> bool {
    sorted.binary_search(&sym).is_ok()
}

#[inline]
fn sorted_vec_insert<'a>(sorted: &mut Vec<&'a str>, sym: &'a str) -> bool {
    match sorted.binary_search(&sym) {
        Ok(_) => false,
        Err(pos) => {
            sorted.insert(pos, sym);
            true
        }
    }
}

#[inline]
fn sorted_vec_remove(sorted: &mut Vec<&str>, sym: &str) {
    if let Ok(pos) = sorted.binary_search(&sym) {
        sorted.remove(pos);
    }
}

/// Reuses `scratch` and `out` buffers to perform fixed-point demand extraction across `archives`
/// with zero steady-state heap allocations once capacities fit.
pub fn resolve_demand_across_archives_into<'a, F>(
    archives: &[&ArchiveIndex<'a>],
    initial_undefined: &[&'a str],
    initial_defined: &[&'a str],
    mode: GroupMode,
    mut member_symbols_fn: F,
    scratch: &mut DemandScratch<'a>,
    out: &mut DemandResolution<'a>,
) where
    F: FnMut(usize, ArchiveMember<'a>) -> MemberSymbolSummary<'a>,
{
    scratch.defined.clear();
    scratch.unresolved.clear();
    scratch.archive_bases.clear();
    out.extracted.clear();
    out.unresolved.clear();

    if scratch.defined.capacity() < initial_defined.len() {
        scratch
            .defined
            .reserve(initial_defined.len() - scratch.defined.capacity());
    }
    scratch.defined.extend_from_slice(initial_defined);
    scratch.defined.sort_unstable();
    scratch.defined.dedup();

    if scratch.unresolved.capacity() < initial_undefined.len() {
        scratch
            .unresolved
            .reserve(initial_undefined.len() - scratch.unresolved.capacity());
    }
    for &sym in initial_undefined {
        if !sorted_vec_contains(&scratch.defined, sym) {
            scratch.unresolved.push(sym);
        }
    }
    scratch.unresolved.sort_unstable();
    scratch.unresolved.dedup();

    let mut total_members = 0usize;
    if scratch.archive_bases.capacity() < archives.len() {
        scratch
            .archive_bases
            .reserve(archives.len() - scratch.archive_bases.capacity());
    }
    for idx in archives {
        scratch.archive_bases.push(total_members);
        total_members += idx.members().len();
    }
    scratch.extracted_flags.clear();
    if scratch.extracted_flags.capacity() < total_members {
        scratch
            .extracted_flags
            .reserve(total_members - scratch.extracted_flags.capacity());
    }
    scratch.extracted_flags.resize(total_members, false);

    loop {
        let mut group_progress = false;

        for (archive_index, archive) in archives.iter().enumerate() {
            let flag_base = scratch.archive_bases[archive_index];
            let mut scan_floor: Option<&'a str> = None;

            loop {
                let start_idx = match scan_floor {
                    Some(floor) => scratch.unresolved.partition_point(|&s| s < floor),
                    None => 0,
                };
                let mut picked: Option<(usize, ArchiveMember<'a>, &'a str)> = None;
                for &sym in &scratch.unresolved[start_idx..] {
                    if let Some((member_index, member)) = archive.lookup_symbol(sym)
                        && !scratch.extracted_flags[flag_base + member_index]
                    {
                        picked = Some((member_index, member, sym));
                        break;
                    }
                }
                let Some((member_index, member, picked_sym)) = picked else {
                    break;
                };

                scratch.extracted_flags[flag_base + member_index] = true;
                group_progress = true;
                out.extracted.push(ExtractedMemberRef {
                    archive_index,
                    member_index,
                    header_offset: member.header_offset,
                });

                let mut next_floor = picked_sym;
                let summary = member_symbols_fn(archive_index, member);
                for sym in summary.defined {
                    sorted_vec_insert(&mut scratch.defined, sym);
                    sorted_vec_remove(&mut scratch.unresolved, sym);
                }
                for sym in summary.undefined {
                    if !sorted_vec_contains(&scratch.defined, sym)
                        && sorted_vec_insert(&mut scratch.unresolved, sym)
                        && sym < next_floor
                    {
                        next_floor = sym;
                    }
                }
                scan_floor = Some(next_floor);
            }
        }

        if mode == GroupMode::Ordered || !group_progress || scratch.unresolved.is_empty() {
            break;
        }
    }

    if out.unresolved.capacity() < scratch.unresolved.len() {
        out.unresolved
            .reserve(scratch.unresolved.len() - out.unresolved.capacity());
    }
    out.unresolved.extend_from_slice(&scratch.unresolved);
}

/// Performs deterministic Unix linker fixed-point demand extraction across one or more
/// [`ArchiveIndex`] instances.
pub fn resolve_demand_across_archives<'a, F>(
    archives: &[&ArchiveIndex<'a>],
    initial_undefined: &[&'a str],
    initial_defined: &[&'a str],
    mode: GroupMode,
    member_symbols_fn: F,
) -> DemandResolution<'a>
where
    F: FnMut(usize, ArchiveMember<'a>) -> MemberSymbolSummary<'a>,
{
    let mut scratch = DemandScratch::new();
    let mut out = DemandResolution::default();
    resolve_demand_across_archives_into(
        archives,
        initial_undefined,
        initial_defined,
        mode,
        member_symbols_fn,
        &mut scratch,
        &mut out,
    );
    out
}

/// Reusable scratch buffers for zero-allocation steady-state GNU `ar` archive writing.
#[derive(Clone, Debug, Default)]
pub struct ArchiveWriterScratch {
    long_name_table: Vec<u8>,
    member_name_refs: Vec<Option<usize>>,
    member_offsets: Vec<u64>,
}

impl ArchiveWriterScratch {
    /// Creates empty reusable archive writer scratch buffers.
    pub const fn new() -> Self {
        Self {
            long_name_table: Vec::new(),
            member_name_refs: Vec::new(),
            member_offsets: Vec::new(),
        }
    }
}

/// Writes a deterministic GNU/SVR4 `ar` archive into `out`, reusing `scratch` and `out`
/// capacities without allocating in steady state.
pub fn write_gnu_archive_into(
    members: &[ArchiveWriteMember<'_>],
    use_sym64: bool,
    scratch: &mut ArchiveWriterScratch,
    out: &mut Vec<u8>,
) -> Result<(), ArchiveError> {
    write_gnu_archive_inner_into(members, use_sym64, scratch, out)
}

/// Input descriptor for [`write_gnu_archive`] and [`write_gnu_archive_64`].
#[derive(Clone, Copy, Debug)]
pub struct ArchiveWriteMember<'a> {
    /// Member filename (short `<= 15` ASCII bytes or arbitrary long UTF-8 via GNU `//`).
    pub name: &'a str,
    /// Raw member payload bytes.
    pub data: &'a [u8],
    /// Symbols exported by this member for the embedded `/` or `/SYM64/` symbol table.
    pub defined_symbols: &'a [&'a str],
}

/// Writes a deterministic, reproducible GNU/SVR4 `ar` archive with a 32-bit `/` symbol table,
/// GNU `//` long filename table when needed, zeroed timestamps/UID/GID, and 2-byte alignment.
pub fn write_gnu_archive(members: &[ArchiveWriteMember<'_>]) -> Result<Vec<u8>, ArchiveError> {
    let mut scratch = ArchiveWriterScratch::new();
    let mut out = Vec::new();
    write_gnu_archive_inner_into(members, false, &mut scratch, &mut out)?;
    Ok(out)
}

/// Writes a deterministic, reproducible GNU/LLVM `ar` archive using a 64-bit `/SYM64/` symbol
/// table, GNU `//` long filename table when needed, zeroed timestamps/UID/GID, and 2-byte alignment.
pub fn write_gnu_archive_64(members: &[ArchiveWriteMember<'_>]) -> Result<Vec<u8>, ArchiveError> {
    let mut scratch = ArchiveWriterScratch::new();
    let mut out = Vec::new();
    write_gnu_archive_inner_into(members, true, &mut scratch, &mut out)?;
    Ok(out)
}

fn write_gnu_archive_inner_into(
    members: &[ArchiveWriteMember<'_>],
    use_sym64: bool,
    scratch: &mut ArchiveWriterScratch,
    out: &mut Vec<u8>,
) -> Result<(), ArchiveError> {
    if members.len() > MAX_ARCHIVE_MEMBERS {
        return Err(ArchiveError::MemberCountTooLarge(members.len()));
    }

    scratch.long_name_table.clear();
    scratch.member_name_refs.clear();
    if scratch.member_name_refs.capacity() < members.len() {
        scratch
            .member_name_refs
            .reserve(members.len() - scratch.member_name_refs.capacity());
    }
    let mut total_symbols = 0usize;

    for m in members {
        if m.name.is_empty()
            || m.name.contains('\0')
            || m.name.contains('\n')
            || m.name.contains('/')
        {
            return Err(ArchiveError::InvalidWriterInput(
                "member name must be non-empty and free of '/', '\\n', and NUL",
            ));
        }
        for &sym in m.defined_symbols {
            if sym.is_empty() || sym.contains('\0') {
                return Err(ArchiveError::InvalidWriterInput(
                    "symbol name must be non-empty and free of NUL",
                ));
            }
            total_symbols += 1;
            if total_symbols > MAX_ARCHIVE_SYMBOLS {
                return Err(ArchiveError::SymbolCountTooLarge(total_symbols as u64));
            }
        }
        if m.name.len() > 15 {
            let off = scratch.long_name_table.len();
            scratch.long_name_table.extend_from_slice(m.name.as_bytes());
            scratch.long_name_table.extend_from_slice(b"/\n");
            scratch.member_name_refs.push(Some(off));
        } else {
            scratch.member_name_refs.push(None);
        }
    }

    let symtab_payload_len = if total_symbols > 0 {
        let word_bytes = if use_sym64 { 8usize } else { 4usize };
        let mut str_bytes = 0usize;
        for m in members {
            for &sym in m.defined_symbols {
                str_bytes = str_bytes
                    .checked_add(sym.len() + 1)
                    .ok_or(ArchiveError::ArithmeticOverflow)?;
            }
        }
        let header_and_offsets = word_bytes
            .checked_mul(total_symbols + 1)
            .ok_or(ArchiveError::ArithmeticOverflow)?;
        header_and_offsets
            .checked_add(str_bytes)
            .ok_or(ArchiveError::ArithmeticOverflow)?
    } else {
        0
    };

    let mut offset = ARCHIVE_MAGIC.len();
    if total_symbols > 0 {
        offset = offset
            .checked_add(MEMBER_HEADER_SIZE)
            .and_then(|v| v.checked_add(symtab_payload_len))
            .and_then(|v| v.checked_add(symtab_payload_len & 1))
            .ok_or(ArchiveError::ArithmeticOverflow)?;
    }
    if !scratch.long_name_table.is_empty() {
        offset = offset
            .checked_add(MEMBER_HEADER_SIZE)
            .and_then(|v| v.checked_add(scratch.long_name_table.len()))
            .and_then(|v| v.checked_add(scratch.long_name_table.len() & 1))
            .ok_or(ArchiveError::ArithmeticOverflow)?;
    }

    scratch.member_offsets.clear();
    if scratch.member_offsets.capacity() < members.len() {
        scratch
            .member_offsets
            .reserve(members.len() - scratch.member_offsets.capacity());
    }
    for m in members {
        scratch.member_offsets.push(offset as u64);
        offset = offset
            .checked_add(MEMBER_HEADER_SIZE)
            .and_then(|v| v.checked_add(m.data.len()))
            .and_then(|v| v.checked_add(m.data.len() & 1))
            .ok_or(ArchiveError::ArithmeticOverflow)?;
    }

    if !use_sym64
        && let Some(&last_off) = scratch.member_offsets.last()
        && u32::try_from(last_off).is_err()
    {
        return Err(ArchiveError::InvalidWriterInput(
            "archive exceeds 32-bit GNU / offset range; use write_gnu_archive_64",
        ));
    }

    out.clear();
    if out.capacity() < offset {
        out.reserve(offset - out.capacity());
    }
    out.extend_from_slice(ARCHIVE_MAGIC);

    if total_symbols > 0 {
        let symtab_name = if use_sym64 {
            b"/SYM64/" as &[u8]
        } else {
            b"/" as &[u8]
        };
        write_member_header(out, symtab_name, 0, symtab_payload_len as u64)?;
        if use_sym64 {
            out.extend_from_slice(&(total_symbols as u64).to_be_bytes());
            for (idx, m) in members.iter().enumerate() {
                for _ in m.defined_symbols {
                    out.extend_from_slice(&scratch.member_offsets[idx].to_be_bytes());
                }
            }
        } else {
            out.extend_from_slice(&(total_symbols as u32).to_be_bytes());
            for (idx, m) in members.iter().enumerate() {
                for _ in m.defined_symbols {
                    out.extend_from_slice(&(scratch.member_offsets[idx] as u32).to_be_bytes());
                }
            }
        }
        for m in members {
            for &sym in m.defined_symbols {
                out.extend_from_slice(sym.as_bytes());
                out.push(0);
            }
        }
        if (symtab_payload_len & 1) != 0 {
            out.push(b'\n');
        }
    }

    if !scratch.long_name_table.is_empty() {
        write_member_header(out, b"//", 0, scratch.long_name_table.len() as u64)?;
        out.extend_from_slice(&scratch.long_name_table);
        if (scratch.long_name_table.len() & 1) != 0 {
            out.push(b'\n');
        }
    }

    for (idx, m) in members.iter().enumerate() {
        let mut name_buf = [0u8; 16];
        let name_len = match scratch.member_name_refs[idx] {
            Some(off) => {
                name_buf[0] = b'/';
                let digits = format_decimal_stack(&mut name_buf[1..], off as u64)?;
                1 + digits
            }
            None => {
                let nb = m.name.as_bytes();
                name_buf[..nb.len()].copy_from_slice(nb);
                name_buf[nb.len()] = b'/';
                nb.len() + 1
            }
        };
        write_member_header(out, &name_buf[..name_len], 0o100644, m.data.len() as u64)?;
        out.extend_from_slice(m.data);
        if (m.data.len() & 1) != 0 {
            out.push(b'\n');
        }
    }

    Ok(())
}

fn format_decimal_stack(dst: &mut [u8], mut value: u64) -> Result<usize, ArchiveError> {
    let mut tmp = [0u8; 24];
    let mut len = 0usize;
    if value == 0 {
        tmp[0] = b'0';
        len = 1;
    } else {
        while value > 0 {
            tmp[len] = b'0' + (value % 10) as u8;
            value /= 10;
            len += 1;
        }
    }
    if len > dst.len() {
        return Err(ArchiveError::InvalidWriterInput(
            "formatted member header name exceeds 16 bytes",
        ));
    }
    for i in 0..len {
        dst[i] = tmp[len - 1 - i];
    }
    Ok(len)
}

fn write_member_header(
    out: &mut Vec<u8>,
    name_field: &[u8],
    mode_octal: u32,
    size: u64,
) -> Result<(), ArchiveError> {
    if name_field.len() > 16 {
        return Err(ArchiveError::InvalidWriterInput(
            "formatted member header name exceeds 16 bytes",
        ));
    }
    let mut hdr = [b' '; MEMBER_HEADER_SIZE];
    hdr[..name_field.len()].copy_from_slice(name_field);
    write_ascii_field(&mut hdr[16..28], 0u64, false)?;
    write_ascii_field(&mut hdr[28..34], 0u64, false)?;
    write_ascii_field(&mut hdr[34..40], 0u64, false)?;
    write_ascii_field(&mut hdr[40..48], u64::from(mode_octal), true)?;
    write_ascii_field(&mut hdr[48..58], size, false)?;
    hdr[58] = HEADER_TRAILER[0];
    hdr[59] = HEADER_TRAILER[1];
    out.extend_from_slice(&hdr);
    Ok(())
}

fn write_ascii_field(slot: &mut [u8], mut value: u64, octal: bool) -> Result<(), ArchiveError> {
    let radix = if octal { 8u64 } else { 10u64 };
    let mut tmp = [0u8; 24];
    let mut len = 0usize;
    if value == 0 {
        tmp[0] = b'0';
        len = 1;
    } else {
        while value > 0 {
            tmp[len] = b'0' + (value % radix) as u8;
            value /= radix;
            len += 1;
        }
    }
    if len > slot.len() {
        return Err(ArchiveError::InvalidWriterInput(
            "numeric field overflows ar header width",
        ));
    }
    for i in 0..len {
        slot[i] = tmp[len - 1 - i];
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecialEntry {
    Regular,
    GnuSymtab32,
    GnuSymtab64,
    BsdSymtab32,
    BsdSymtab64,
    GnuLongNames,
}

struct ParsedRawEntry<'a> {
    special: SpecialEntry,
    name: &'a str,
    mtime: u64,
    uid: u32,
    gid: u32,
    mode: u32,
    payload: &'a [u8],
    next_pos: usize,
}

impl<'a> ParsedRawEntry<'a> {
    fn into_member(self, header_offset: u64) -> ArchiveMember<'a> {
        let kind = classify_member(self.name, self.payload);
        ArchiveMember {
            name: self.name,
            header_offset,
            mtime: self.mtime,
            uid: self.uid,
            gid: self.gid,
            mode: self.mode,
            data: self.payload,
            kind,
        }
    }
}

fn parse_raw_entry<'a>(
    bytes: &'a [u8],
    pos: usize,
    long_names: Option<&'a [u8]>,
) -> Result<ParsedRawEntry<'a>, ArchiveError> {
    let offset = pos as u64;
    let hdr_end = pos
        .checked_add(MEMBER_HEADER_SIZE)
        .ok_or(ArchiveError::ArithmeticOverflow)?;
    if hdr_end > bytes.len() {
        return Err(ArchiveError::TruncatedHeader { offset });
    }
    let hdr = &bytes[pos..hdr_end];
    if &hdr[58..60] != HEADER_TRAILER {
        return Err(ArchiveError::BadHeaderTrailer { offset });
    }

    let mtime = parse_ascii_decimal_opt(&hdr[16..28], offset, "mtime")?;
    let uid =
        u32::try_from(parse_ascii_decimal_opt(&hdr[28..34], offset, "uid")?).map_err(|_| {
            ArchiveError::InvalidHeaderField {
                offset,
                field: "uid",
            }
        })?;
    let gid =
        u32::try_from(parse_ascii_decimal_opt(&hdr[34..40], offset, "gid")?).map_err(|_| {
            ArchiveError::InvalidHeaderField {
                offset,
                field: "gid",
            }
        })?;
    let mode =
        u32::try_from(parse_ascii_octal_opt(&hdr[40..48], offset, "mode")?).map_err(|_| {
            ArchiveError::InvalidHeaderField {
                offset,
                field: "mode",
            }
        })?;
    let raw_size_u64 = parse_ascii_decimal_req(&hdr[48..58], offset, "size")?;
    let raw_size = usize::try_from(raw_size_u64).map_err(|_| ArchiveError::MemberOutOfBounds {
        offset,
        size: raw_size_u64,
    })?;

    let body_end = hdr_end
        .checked_add(raw_size)
        .ok_or(ArchiveError::ArithmeticOverflow)?;
    if body_end > bytes.len() {
        return Err(ArchiveError::MemberOutOfBounds {
            offset,
            size: raw_size_u64,
        });
    }
    let raw_body = &bytes[hdr_end..body_end];

    let next_pos = if (raw_size & 1) != 0 && body_end < bytes.len() {
        body_end
            .checked_add(1)
            .ok_or(ArchiveError::ArithmeticOverflow)?
    } else {
        body_end
    };

    let raw_name = trim_ascii_spaces_end(&hdr[0..16]);

    // Check GNU special tables first.
    if raw_name == b"/" {
        return Ok(ParsedRawEntry {
            special: SpecialEntry::GnuSymtab32,
            name: "/",
            mtime,
            uid,
            gid,
            mode,
            payload: raw_body,
            next_pos,
        });
    }
    if raw_name == b"/SYM64/" {
        return Ok(ParsedRawEntry {
            special: SpecialEntry::GnuSymtab64,
            name: "/SYM64/",
            mtime,
            uid,
            gid,
            mode,
            payload: raw_body,
            next_pos,
        });
    }
    if raw_name == b"//" {
        return Ok(ParsedRawEntry {
            special: SpecialEntry::GnuLongNames,
            name: "//",
            mtime,
            uid,
            gid,
            mode,
            payload: raw_body,
            next_pos,
        });
    }

    // BSD extended filename (`#1/<len>`).
    if let Some(len_bytes) = raw_name.strip_prefix(b"#1/") {
        let name_len_u64 = parse_ascii_decimal_req(len_bytes, offset, "bsd_name_len")
            .map_err(|_| ArchiveError::InvalidBsdExtendedName { offset })?;
        let name_len = usize::try_from(name_len_u64)
            .map_err(|_| ArchiveError::InvalidBsdExtendedName { offset })?;
        if name_len == 0 || name_len > raw_body.len() {
            return Err(ArchiveError::InvalidBsdExtendedName { offset });
        }
        let raw_embedded = &raw_body[..name_len];
        let trimmed_embedded = trim_trailing_nuls(raw_embedded);
        if trimmed_embedded.is_empty() || trimmed_embedded.contains(&0) {
            return Err(ArchiveError::InvalidBsdExtendedName { offset });
        }
        let name = core::str::from_utf8(trimmed_embedded)
            .map_err(|_| ArchiveError::InvalidUtf8Name { offset })?;
        let payload = &raw_body[name_len..];
        let special = classify_bsd_symtab_name(name);
        return Ok(ParsedRawEntry {
            special,
            name,
            mtime,
            uid,
            gid,
            mode,
            payload,
            next_pos,
        });
    }

    // GNU long filename reference (`/<decimal-offset>`).
    if let Some(off_bytes) = raw_name.strip_prefix(b"/") {
        let table = long_names.ok_or(ArchiveError::MissingLongNameTable { offset })?;
        let name_offset_u64 = parse_ascii_decimal_req(off_bytes, offset, "long_name_offset")
            .map_err(|_| ArchiveError::InvalidLongNameOffset {
                offset,
                name_offset: usize::MAX,
            })?;
        let name_offset =
            usize::try_from(name_offset_u64).map_err(|_| ArchiveError::InvalidLongNameOffset {
                offset,
                name_offset: usize::MAX,
            })?;
        if name_offset >= table.len() {
            return Err(ArchiveError::InvalidLongNameOffset {
                offset,
                name_offset,
            });
        }
        let tail = &table[name_offset..];
        let end_rel = tail
            .iter()
            .position(|&b| b == b'\n' || b == 0)
            .unwrap_or(tail.len());
        let mut slice = &tail[..end_rel];
        if let Some(stripped) = slice.strip_suffix(b"/") {
            slice = stripped;
        }
        if slice.is_empty() {
            return Err(ArchiveError::InvalidLongNameOffset {
                offset,
                name_offset,
            });
        }
        let name =
            core::str::from_utf8(slice).map_err(|_| ArchiveError::InvalidUtf8Name { offset })?;
        return Ok(ParsedRawEntry {
            special: SpecialEntry::Regular,
            name,
            mtime,
            uid,
            gid,
            mode,
            payload: raw_body,
            next_pos,
        });
    }

    // Standard short filename (GNU appends trailing '/', BSD does not).
    let short_bytes = raw_name.strip_suffix(b"/").unwrap_or(raw_name);
    if short_bytes.is_empty() {
        return Err(ArchiveError::InvalidHeaderField {
            offset,
            field: "name",
        });
    }
    let name =
        core::str::from_utf8(short_bytes).map_err(|_| ArchiveError::InvalidUtf8Name { offset })?;
    let special = classify_bsd_symtab_name(name);

    Ok(ParsedRawEntry {
        special,
        name,
        mtime,
        uid,
        gid,
        mode,
        payload: raw_body,
        next_pos,
    })
}

fn classify_bsd_symtab_name(name: &str) -> SpecialEntry {
    match name {
        "__.SYMDEF" | "__.SYMDEF SORTED" => SpecialEntry::BsdSymtab32,
        "__.SYMDEF_64" | "__.SYMDEF_64 SORTED" => SpecialEntry::BsdSymtab64,
        _ => SpecialEntry::Regular,
    }
}

fn classify_member(name: &str, data: &[u8]) -> MemberKind {
    if name == "lib.rmeta" || name.ends_with(".rmeta") {
        return MemberKind::RustMetadata;
    }
    if data.len() >= 20 && data[0..4] == ELF_MAGIC {
        let ei_class = data[4];
        let ei_data = data[5];
        let e_machine = u16::from_le_bytes([data[18], data[19]]);
        if ei_class == ELFCLASS64 && ei_data == ELFDATA2LSB && e_machine == EM_X86_64 {
            return MemberKind::Elf64X86_64Object;
        }
        return MemberKind::ElfOtherObject;
    }
    MemberKind::Other
}

fn validate_symbol_table(
    archive_bytes: &[u8],
    long_names: Option<&[u8]>,
    format: SymbolTableFormat,
    data: &[u8],
    symtab_offset: u64,
    known_member_offsets: Option<&[u64]>,
) -> Result<usize, ArchiveError> {
    let mut bsd_strtab: &[u8] = &[];
    let count = match format {
        SymbolTableFormat::None => return Ok(0),
        SymbolTableFormat::Gnu32 => {
            if data.len() < 4 {
                return Err(ArchiveError::MalformedSymbolTable(
                    "GNU / table shorter than 4-byte count",
                ));
            }
            let c_u64 = u64::from(read_u32_be(data, 0).unwrap_or(0));
            if c_u64 > MAX_ARCHIVE_SYMBOLS as u64 {
                return Err(ArchiveError::SymbolCountTooLarge(c_u64));
            }
            let c = c_u64 as usize;
            let offsets_end = c
                .checked_mul(4)
                .and_then(|v| v.checked_add(4))
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            if offsets_end > data.len() {
                return Err(ArchiveError::MalformedSymbolTable(
                    "GNU / offset table truncated",
                ));
            }
            c
        }
        SymbolTableFormat::Gnu64 => {
            if data.len() < 8 {
                return Err(ArchiveError::MalformedSymbolTable(
                    "GNU /SYM64/ table shorter than 8-byte count",
                ));
            }
            let c_u64 = read_u64_be(data, 0).unwrap_or(0);
            if c_u64 > MAX_ARCHIVE_SYMBOLS as u64 {
                return Err(ArchiveError::SymbolCountTooLarge(c_u64));
            }
            let c = c_u64 as usize;
            let offsets_end = c
                .checked_mul(8)
                .and_then(|v| v.checked_add(8))
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            if offsets_end > data.len() {
                return Err(ArchiveError::MalformedSymbolTable(
                    "GNU /SYM64/ offset table truncated",
                ));
            }
            c
        }
        SymbolTableFormat::Bsd32 => {
            if data.len() < 8 {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF shorter than 8 bytes",
                ));
            }
            let ranlib_bytes = read_u32_le(data, 0).unwrap_or(0) as usize;
            if !ranlib_bytes.is_multiple_of(8) {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF ranlib length not multiple of 8",
                ));
            }
            let c = ranlib_bytes / 8;
            if c > MAX_ARCHIVE_SYMBOLS {
                return Err(ArchiveError::SymbolCountTooLarge(c as u64));
            }
            let str_len_off = 4usize
                .checked_add(ranlib_bytes)
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            let strtab_start = str_len_off
                .checked_add(4)
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            if strtab_start > data.len() {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF truncated before string table length",
                ));
            }
            let strtab_len = read_u32_le(data, str_len_off).unwrap_or(0) as usize;
            let strtab_end = strtab_start
                .checked_add(strtab_len)
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            if strtab_end > data.len() {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF string table truncated",
                ));
            }
            bsd_strtab = &data[strtab_start..strtab_end];
            c
        }
        SymbolTableFormat::Bsd64 => {
            if data.len() < 16 {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF_64 shorter than 16 bytes",
                ));
            }
            let ranlib_bytes_u64 = read_u64_le(data, 0).unwrap_or(0);
            if !ranlib_bytes_u64.is_multiple_of(16) {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF_64 ranlib length not multiple of 16",
                ));
            }
            let c_u64 = ranlib_bytes_u64 / 16;
            if c_u64 > MAX_ARCHIVE_SYMBOLS as u64 {
                return Err(ArchiveError::SymbolCountTooLarge(c_u64));
            }
            let c = c_u64 as usize;
            let ranlib_bytes = c * 16;
            let str_len_off = 8usize
                .checked_add(ranlib_bytes)
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            let strtab_start = str_len_off
                .checked_add(8)
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            if strtab_start > data.len() {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF_64 truncated before string table length",
                ));
            }
            let strtab_len_u64 = read_u64_le(data, str_len_off).unwrap_or(0);
            let strtab_len = usize::try_from(strtab_len_u64)
                .map_err(|_| ArchiveError::MalformedSymbolTable("BSD64 string table overflow"))?;
            let strtab_end = strtab_start
                .checked_add(strtab_len)
                .ok_or(ArchiveError::ArithmeticOverflow)?;
            if strtab_end > data.len() {
                return Err(ArchiveError::MalformedSymbolTable(
                    "BSD __.SYMDEF_64 string table truncated",
                ));
            }
            bsd_strtab = &data[strtab_start..strtab_end];
            c
        }
    };

    // Validate every symbol string (UTF-8 & NUL termination) and verify every target member
    // offset points to an exact real regular member header (0 heap allocations!).
    let mut verifier = MemberOffsetVerifier::new(archive_bytes, long_names);
    let mut str_cursor = match format {
        SymbolTableFormat::Gnu32 => 4 + count * 4,
        SymbolTableFormat::Gnu64 => 8 + count * 8,
        _ => 0,
    };

    for sym_idx in 0..count {
        let target_offset =
            match format {
                SymbolTableFormat::None => unreachable!(),
                SymbolTableFormat::Gnu32 => {
                    let off = u64::from(
                        read_u32_be(data, 4 + sym_idx * 4)
                            .ok_or(ArchiveError::MalformedSymbolTable("truncated GNU / offset"))?,
                    );
                    let rest = data
                        .get(str_cursor..)
                        .ok_or(ArchiveError::MalformedSymbolTable(
                            "GNU / string table shorter than count",
                        ))?;
                    let nul_rel = rest.iter().position(|&b| b == 0).ok_or(
                        ArchiveError::MalformedSymbolTable("unterminated GNU / symbol name"),
                    )?;
                    core::str::from_utf8(&rest[..nul_rel]).map_err(|_| {
                        ArchiveError::InvalidUtf8Name {
                            offset: symtab_offset,
                        }
                    })?;
                    str_cursor += nul_rel + 1;
                    off
                }
                SymbolTableFormat::Gnu64 => {
                    let off = read_u64_be(data, 8 + sym_idx * 8).ok_or(
                        ArchiveError::MalformedSymbolTable("truncated GNU /SYM64/ offset"),
                    )?;
                    let rest = data
                        .get(str_cursor..)
                        .ok_or(ArchiveError::MalformedSymbolTable(
                            "GNU /SYM64/ string table shorter than count",
                        ))?;
                    let nul_rel = rest.iter().position(|&b| b == 0).ok_or(
                        ArchiveError::MalformedSymbolTable("unterminated GNU /SYM64/ symbol name"),
                    )?;
                    core::str::from_utf8(&rest[..nul_rel]).map_err(|_| {
                        ArchiveError::InvalidUtf8Name {
                            offset: symtab_offset,
                        }
                    })?;
                    str_cursor += nul_rel + 1;
                    off
                }
                SymbolTableFormat::Bsd32 => {
                    let entry_off = 4 + sym_idx * 8;
                    let strx = read_u32_le(data, entry_off).ok_or(
                        ArchiveError::MalformedSymbolTable("truncated BSD ranlib entry"),
                    )? as usize;
                    let off = u64::from(read_u32_le(data, entry_off + 4).ok_or(
                        ArchiveError::MalformedSymbolTable("truncated BSD ranlib offset"),
                    )?);
                    let rest = bsd_strtab
                        .get(strx..)
                        .ok_or(ArchiveError::MalformedSymbolTable(
                            "BSD ranlib strx out of bounds",
                        ))?;
                    let nul_rel = rest.iter().position(|&b| b == 0).ok_or(
                        ArchiveError::MalformedSymbolTable("unterminated BSD symbol string"),
                    )?;
                    core::str::from_utf8(&rest[..nul_rel]).map_err(|_| {
                        ArchiveError::InvalidUtf8Name {
                            offset: symtab_offset,
                        }
                    })?;
                    off
                }
                SymbolTableFormat::Bsd64 => {
                    let entry_off = 8 + sym_idx * 16;
                    let strx = usize::try_from(read_u64_le(data, entry_off).ok_or(
                        ArchiveError::MalformedSymbolTable("truncated BSD64 ranlib entry"),
                    )?)
                    .map_err(|_| ArchiveError::MalformedSymbolTable("BSD64 strx overflow"))?;
                    let off = read_u64_le(data, entry_off + 8).ok_or(
                        ArchiveError::MalformedSymbolTable("truncated BSD64 ranlib offset"),
                    )?;
                    let rest = bsd_strtab
                        .get(strx..)
                        .ok_or(ArchiveError::MalformedSymbolTable(
                            "BSD64 ranlib strx out of bounds",
                        ))?;
                    let nul_rel = rest.iter().position(|&b| b == 0).ok_or(
                        ArchiveError::MalformedSymbolTable("unterminated BSD64 symbol string"),
                    )?;
                    core::str::from_utf8(&rest[..nul_rel]).map_err(|_| {
                        ArchiveError::InvalidUtf8Name {
                            offset: symtab_offset,
                        }
                    })?;
                    off
                }
            };

        let valid = match known_member_offsets {
            Some(offsets) => offsets.binary_search(&target_offset).is_ok(),
            None => verifier.is_valid_regular_member_offset(target_offset),
        };
        if !valid {
            return Err(ArchiveError::DanglingSymbolOffset {
                symbol_index: sym_idx,
                target_offset,
            });
        }
    }

    Ok(count)
}

struct MemberOffsetVerifier<'a> {
    bytes: &'a [u8],
    long_names: Option<&'a [u8]>,
    cursor_pos: usize,
    last_valid_offset: Option<usize>,
}

impl<'a> MemberOffsetVerifier<'a> {
    fn new(bytes: &'a [u8], long_names: Option<&'a [u8]>) -> Self {
        Self {
            bytes,
            long_names,
            cursor_pos: ARCHIVE_MAGIC.len(),
            last_valid_offset: None,
        }
    }

    fn is_valid_regular_member_offset(&mut self, target_offset: u64) -> bool {
        let Ok(target) = usize::try_from(target_offset) else {
            return false;
        };
        if target < ARCHIVE_MAGIC.len() || target >= self.bytes.len() || (target & 1) != 0 {
            return false;
        }
        if self.last_valid_offset == Some(target) {
            return true;
        }
        if target < self.cursor_pos {
            self.cursor_pos = ARCHIVE_MAGIC.len();
        }
        while self.cursor_pos <= target && self.cursor_pos < self.bytes.len() {
            let pos = self.cursor_pos;
            let Ok(parsed) = parse_raw_entry(self.bytes, pos, self.long_names) else {
                return false;
            };
            self.cursor_pos = parsed.next_pos;
            if pos == target {
                if parsed.special == SpecialEntry::Regular {
                    self.last_valid_offset = Some(target);
                    return true;
                }
                return false;
            }
        }
        false
    }
}

fn trim_ascii_spaces_end(mut s: &[u8]) -> &[u8] {
    while let Some(&b' ') = s.last() {
        s = &s[..s.len() - 1];
    }
    s
}

fn trim_trailing_nuls(mut s: &[u8]) -> &[u8] {
    while let Some(&0) = s.last() {
        s = &s[..s.len() - 1];
    }
    s
}

fn parse_ascii_decimal_req(
    raw: &[u8],
    offset: u64,
    field: &'static str,
) -> Result<u64, ArchiveError> {
    let s = trim_ascii_spaces_both(raw);
    if s.is_empty() {
        return Err(ArchiveError::InvalidHeaderField { offset, field });
    }
    parse_digits(s, 10, offset, field)
}

fn parse_ascii_decimal_opt(
    raw: &[u8],
    offset: u64,
    field: &'static str,
) -> Result<u64, ArchiveError> {
    let s = trim_ascii_spaces_both(raw);
    if s.is_empty() {
        return Ok(0);
    }
    parse_digits(s, 10, offset, field)
}

fn parse_ascii_octal_opt(
    raw: &[u8],
    offset: u64,
    field: &'static str,
) -> Result<u64, ArchiveError> {
    let s = trim_ascii_spaces_both(raw);
    if s.is_empty() {
        return Ok(0);
    }
    parse_digits(s, 8, offset, field)
}

fn trim_ascii_spaces_both(mut s: &[u8]) -> &[u8] {
    while let Some(&b' ') = s.first() {
        s = &s[1..];
    }
    trim_ascii_spaces_end(s)
}

fn parse_digits(
    bytes: &[u8],
    radix: u64,
    offset: u64,
    field: &'static str,
) -> Result<u64, ArchiveError> {
    let mut acc = 0u64;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return Err(ArchiveError::InvalidHeaderField { offset, field });
        }
        let d = u64::from(b - b'0');
        if d >= radix {
            return Err(ArchiveError::InvalidHeaderField { offset, field });
        }
        acc = acc
            .checked_mul(radix)
            .and_then(|v| v.checked_add(d))
            .ok_or(ArchiveError::InvalidHeaderField { offset, field })?;
    }
    Ok(acc)
}

fn read_u32_be(data: &[u8], offset: usize) -> Option<u32> {
    let slice = data.get(offset..offset + 4)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_be(data: &[u8], offset: usize) -> Option<u64> {
    let slice = data.get(offset..offset + 8)?;
    Some(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn read_u32_le(data: &[u8], offset: usize) -> Option<u32> {
    let slice = data.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u64_le(data: &[u8], offset: usize) -> Option<u64> {
    let slice = data.get(offset..offset + 8)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}
