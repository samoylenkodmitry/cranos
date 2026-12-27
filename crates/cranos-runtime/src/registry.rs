#![forbid(unsafe_code)]
//! Small changes in a registry file of Windows (`regf`) while Windows does not run.
//!
//! CranOS keeps an installed Windows unchanged. The settings of a container go into the changed blocks
//! above its disk, before Windows starts (#415 point 102). This module finds a key, creates missing keys
//! and sets one value. It uses the free cells of the file, so the file keeps its size and its place.
//!
//! An offset inside the file counts from the end of the first 4 KiB, as in the file itself.

use alloc::string::String;
use alloc::vec::Vec;

/// The bytes of a registry file.
pub trait File {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str>;
    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str>;
}

pub enum Value<'a> {
    Text(&'a str),
    /// The program of a service.
    Command(&'a str),
    Number(u32),
    Bytes(&'a [u8]),
}

impl Value<'_> {
    fn kind(&self) -> u32 {
        match self {
            Self::Text(_) => 1,
            Self::Command(_) => 2,
            Self::Bytes(_) => 3,
            Self::Number(_) => 4,
        }
    }

    fn write_bytes(&self, out: &mut Vec<u8>) {
        out.clear();
        match self {
            Self::Text(text) | Self::Command(text) => {
                if text.is_ascii() {
                    out.reserve((text.len() + 1) * 2);
                    for &b in text.as_bytes() {
                        out.push(b);
                        out.push(0);
                    }
                    out.extend_from_slice(&[0, 0]);
                } else {
                    out.reserve((text.len() + 1) * 2);
                    for unit in text.encode_utf16().chain([0]) {
                        out.extend_from_slice(&unit.to_le_bytes());
                    }
                }
            }
            Self::Number(number) => out.extend_from_slice(&number.to_le_bytes()),
            Self::Bytes(bytes) => out.extend_from_slice(bytes),
        }
    }
}

const BASE: u64 = 4096;
const NONE: u32 = u32::MAX;
const DAMAGED: &str = "a settings file of Windows is damaged";
// The name has one byte for each character.
const PLAIN_KEY: u16 = 0x20;
const PLAIN_VALUE: u16 = 1;
// The most entries of a list with 8 bytes for each one, and a size that finds a free place more easily.
const LONGEST_LIST: usize = 500;
const SHORT_LIST: usize = 120;
// A value of up to 4 bytes lies inside its own record.
const INSIDE: u32 = 1 << 31;

struct BinFree {
    start: u32,
    size: u32,
    max_free: u32,
}

struct SortKey {
    at: u32,
    hash: u32,
    start: u32,
    len: u32,
}

struct FreeBins {
    total_size: u32,
    bins: Vec<BinFree>,
    bins_end: u32,
    first_free_bin: usize,
    bin_buf: Vec<u8>,
    write_buf: Vec<u8>,
}

impl FreeBins {
    const fn new(total_size: u32) -> Self {
        Self {
            total_size,
            bins: Vec::new(),
            bins_end: 0,
            first_free_bin: 0,
            bin_buf: Vec::new(),
            write_buf: Vec::new(),
        }
    }

    fn try_alloc_in_bin<F: File>(
        file: &mut F,
        bin_start: u32,
        need: u32,
        bin_buf: &[u8],
        write_buf: &mut Vec<u8>,
        bytes: &[u8],
    ) -> Result<(Option<u32>, u32), &'static str> {
        let mut left_max = 0u32;
        let mut at = 32usize;
        while at + 8 <= bin_buf.len() {
            let found = u32_at(bin_buf, at) as i32;
            let len = found.unsigned_abs();
            if len < 8 || !len.is_multiple_of(8) || at + len as usize > bin_buf.len() {
                return Err(DAMAGED);
            }
            if found > 0 {
                if len >= need {
                    let place = bin_start + at as u32;
                    let rem = len - need;
                    let mut right_max = 0u32;
                    let mut tail = at + len as usize;
                    let mut tail_valid = true;
                    while tail + 8 <= bin_buf.len() {
                        let f2 = u32_at(bin_buf, tail) as i32;
                        let l2 = f2.unsigned_abs();
                        if l2 < 8 || !l2.is_multiple_of(8) || tail + l2 as usize > bin_buf.len() {
                            tail_valid = false;
                            break;
                        }
                        if f2 > 0 {
                            right_max = right_max.max(l2);
                        }
                        tail += l2 as usize;
                    }
                    let new_max = if tail_valid {
                        left_max.max(rem).max(right_max)
                    } else {
                        u32::MAX
                    };
                    // The rest stays free. Its size goes into the file before the cell gets its user.
                    if rem > 0 {
                        file.write(BASE + u64::from(place + need), &rem.to_le_bytes())?;
                    }
                    write_buf.clear();
                    write_buf.reserve(need as usize);
                    write_buf.extend_from_slice(&(need as i32).wrapping_neg().to_le_bytes());
                    write_buf.extend_from_slice(bytes);
                    write_buf.resize(need as usize, 0);
                    file.write(BASE + u64::from(place), write_buf)?;
                    return Ok((Some(place), new_max));
                }
                left_max = left_max.max(len);
            }
            at += len as usize;
        }
        Ok((None, left_max))
    }

    // Puts the bytes into a free cell of the file.
    fn add<F: File>(&mut self, file: &mut F, bytes: &[u8]) -> Result<u32, &'static str> {
        let need = (bytes.len() as u32 + 4).next_multiple_of(8);
        for idx in self.first_free_bin..self.bins.len() {
            if self.bins[idx].max_free < need {
                continue;
            }
            let start = self.bins[idx].start;
            let bsize = self.bins[idx].size;
            read_into_raw(
                file,
                self.total_size,
                start,
                bsize as usize,
                &mut self.bin_buf,
            )?;
            let (placed, new_max) = Self::try_alloc_in_bin(
                file,
                start,
                need,
                &self.bin_buf,
                &mut self.write_buf,
                bytes,
            )?;
            self.bins[idx].max_free = new_max;
            while self.first_free_bin < self.bins.len()
                && self.bins[self.first_free_bin].max_free < 8
            {
                self.first_free_bin += 1;
            }
            if let Some(place) = placed {
                return Ok(place);
            }
        }
        while self.bins_end < self.total_size {
            let bin_start = self.bins_end;
            let mut head = [0u8; 12];
            read_exact_raw(file, self.total_size, bin_start, &mut head)?;
            let bsize = u32_at(&head, 8);
            if &head[..4] != b"hbin" || bsize < 4096 || !bsize.is_multiple_of(4096) {
                return Err(DAMAGED);
            }
            read_into_raw(
                file,
                self.total_size,
                bin_start,
                bsize as usize,
                &mut self.bin_buf,
            )?;
            let (placed, new_max) = Self::try_alloc_in_bin(
                file,
                bin_start,
                need,
                &self.bin_buf,
                &mut self.write_buf,
                bytes,
            )?;
            self.bins.push(BinFree {
                start: bin_start,
                size: bsize,
                max_free: new_max,
            });
            self.bins_end = bin_start + bsize;
            while self.first_free_bin < self.bins.len()
                && self.bins[self.first_free_bin].max_free < 8
            {
                self.first_free_bin += 1;
            }
            if let Some(place) = placed {
                return Ok(place);
            }
        }
        Err("a settings file of Windows has no free place")
    }
}

fn read_exact_raw<F: File>(
    file: &mut F,
    total_size: u32,
    at: u32,
    to: &mut [u8],
) -> Result<(), &'static str> {
    if u64::from(at) + to.len() as u64 > u64::from(total_size) {
        return Err(DAMAGED);
    }
    file.read(BASE + u64::from(at), to)
}

fn read_into_raw<F: File>(
    file: &mut F,
    total_size: u32,
    at: u32,
    len: usize,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    if u64::from(at) + len as u64 > u64::from(total_size) {
        return Err(DAMAGED);
    }
    if out.len() < len {
        out.resize(len, 0);
    } else {
        out.truncate(len);
    }
    file.read(BASE + u64::from(at), &mut out[..len])
}

pub struct Registry<F> {
    file: F,
    root: u32,
    // The bytes of all bins.
    size: u32,
    free: FreeBins,
    key_buf: Vec<u8>,
    list_buf: Vec<u8>,
    ri_buf: Vec<u8>,
    value_buf: Vec<u8>,
    val_scratch: Vec<u8>,
    val_offsets: Vec<u32>,
    utf16_buf: Vec<u16>,
    sort_entries: Vec<SortKey>,
}

fn u16_at(bytes: &[u8], at: usize) -> u16 {
    bytes
        .get(at..at + 2)
        .map_or(0, |b| u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    bytes
        .get(at..at + 4)
        .map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn name_into(bytes: &[u8], plain: bool, out: &mut String) {
    out.clear();
    if plain {
        if let Ok(ascii) = core::str::from_utf8(bytes)
            && ascii.is_ascii()
        {
            out.push_str(ascii);
        } else {
            out.reserve(bytes.len());
            for &b in bytes {
                out.push(char::from(b));
            }
        }
        return;
    }
    out.reserve(bytes.len() / 2);
    for c in char::decode_utf16(
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b)),
    ) {
        out.push(c.unwrap_or(char::REPLACEMENT_CHARACTER));
    }
}

fn name_of(bytes: &[u8], plain: bool) -> String {
    let cap = if plain { bytes.len() } else { bytes.len() / 2 };
    let mut out = String::with_capacity(cap);
    name_into(bytes, plain, &mut out);
    out
}

fn regf_name_hash_str(name: &str) -> u32 {
    let mut hash = 0u32;
    if name.is_ascii() {
        for &b in name.as_bytes() {
            let u = u32::from(b.to_ascii_uppercase());
            hash = hash.wrapping_mul(37).wrapping_add(u);
        }
        return hash;
    }
    let mut enc = [0u16; 2];
    for ch in name.chars().flat_map(char::to_uppercase) {
        for &mut u in ch.encode_utf16(&mut enc) {
            hash = hash.wrapping_mul(37).wrapping_add(u32::from(u));
        }
    }
    hash
}

fn regf_name_eq(raw: &[u8], plain: bool, target: &str) -> bool {
    if plain {
        if raw.is_ascii() && target.is_ascii() {
            return raw.eq_ignore_ascii_case(target.as_bytes());
        }
        return raw
            .iter()
            .map(|&b| char::from(b))
            .flat_map(char::to_uppercase)
            .eq(target.chars().flat_map(char::to_uppercase));
    }
    if target.is_ascii() && raw.len() == target.len() * 2 {
        let tb = target.as_bytes();
        let mut all_ascii = true;
        for (i, chunk) in raw.as_chunks::<2>().0.iter().enumerate() {
            if chunk[1] != 0 || chunk[0] >= 0x80 {
                all_ascii = false;
                break;
            }
            if !chunk[0].eq_ignore_ascii_case(&tb[i]) {
                return false;
            }
        }
        if all_ascii {
            return true;
        }
    }
    char::decode_utf16(
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|b| u16::from_le_bytes(*b)),
    )
    .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
    .flat_map(char::to_uppercase)
    .eq(target.chars().flat_map(char::to_uppercase))
}

fn push_upper_utf16_and_hash_raw(raw: &[u8], plain: bool, out: &mut Vec<u16>) -> (u32, u32, u32) {
    let start = out.len() as u32;
    let mut hash = 0u32;
    if plain {
        if raw.is_ascii() {
            out.reserve(raw.len());
            for &b in raw {
                let u = u16::from(b.to_ascii_uppercase());
                out.push(u);
                hash = hash.wrapping_mul(37).wrapping_add(u32::from(u));
            }
        } else {
            let mut enc = [0u16; 2];
            for &b in raw {
                for ch in char::from(b).to_uppercase() {
                    for &mut u in ch.encode_utf16(&mut enc) {
                        out.push(u);
                        hash = hash.wrapping_mul(37).wrapping_add(u32::from(u));
                    }
                }
            }
        }
    } else {
        let mut enc = [0u16; 2];
        for ch in char::decode_utf16(
            raw.as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b)),
        )
        .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER))
        .flat_map(char::to_uppercase)
        {
            for &mut u in ch.encode_utf16(&mut enc) {
                out.push(u);
                hash = hash.wrapping_mul(37).wrapping_add(u32::from(u));
            }
        }
    }
    let len = out.len() as u32 - start;
    (start, len, hash)
}

fn push_upper_utf16_and_hash_str(name: &str, out: &mut Vec<u16>) -> (u32, u32, u32) {
    let start = out.len() as u32;
    let mut hash = 0u32;
    if name.is_ascii() {
        out.reserve(name.len());
        for &b in name.as_bytes() {
            let u = u16::from(b.to_ascii_uppercase());
            out.push(u);
            hash = hash.wrapping_mul(37).wrapping_add(u32::from(u));
        }
    } else {
        let mut enc = [0u16; 2];
        for ch in name.chars().flat_map(char::to_uppercase) {
            for &mut u in ch.encode_utf16(&mut enc) {
                out.push(u);
                hash = hash.wrapping_mul(37).wrapping_add(u32::from(u));
            }
        }
    }
    let len = out.len() as u32 - start;
    (start, len, hash)
}

fn write_list_head(out: &mut Vec<u8>, kind: &[u8; 2], count: usize) {
    out.clear();
    out.extend_from_slice(kind);
    out.extend_from_slice(&(count as u16).to_le_bytes());
}

fn write_key_record(out: &mut Vec<u8>, name: &str, parent: u32, security: u32, time: &[u8]) {
    out.clear();
    out.resize(76, 0);
    out[..2].copy_from_slice(b"nk");
    out[2..4].copy_from_slice(&PLAIN_KEY.to_le_bytes());
    out[4..12].copy_from_slice(time);
    out[16..20].copy_from_slice(&parent.to_le_bytes());
    for list in [28, 32, 40, 48] {
        out[list..list + 4].copy_from_slice(&NONE.to_le_bytes());
    }
    out[44..48].copy_from_slice(&security.to_le_bytes());
    out[72..74].copy_from_slice(&(name.len() as u16).to_le_bytes());
    out.extend_from_slice(name.as_bytes());
}

impl<F: File> Registry<F> {
    /// Opens a file that Windows closed completely. Otherwise its newest settings lie in another file.
    pub fn open(mut file: F) -> Result<Self, &'static str> {
        let mut head = [0; 512];
        file.read(0, &mut head)?;
        let sum = head[..508]
            .as_chunks::<4>()
            .0
            .iter()
            .fold(0, |sum, word| sum ^ u32::from_le_bytes(*word));
        let sum = match sum {
            0 => 1,
            NONE => NONE - 1,
            sum => sum,
        };
        if &head[..4] != b"regf" || sum != u32_at(&head, 508) || u32_at(&head, 20) != 1 {
            return Err(DAMAGED);
        }
        if u32_at(&head, 4) != u32_at(&head, 8) {
            return Err("Windows did not write all its settings");
        }
        let size = u32_at(&head, 40);
        Ok(Self {
            file,
            root: u32_at(&head, 36),
            size,
            free: FreeBins::new(size),
            key_buf: Vec::new(),
            list_buf: Vec::new(),
            ri_buf: Vec::new(),
            value_buf: Vec::new(),
            val_scratch: Vec::new(),
            val_offsets: Vec::new(),
            utf16_buf: Vec::new(),
            sort_entries: Vec::new(),
        })
    }

    fn write(&mut self, at: u32, bytes: &[u8]) -> Result<(), &'static str> {
        self.file.write(BASE + u64::from(at), bytes)
    }

    // The content of a used cell.
    fn cell_into(
        file: &mut F,
        total_size: u32,
        at: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), &'static str> {
        let mut hdr = [0u8; 4];
        read_exact_raw(file, total_size, at, &mut hdr)?;
        let size = u32_at(&hdr, 0) as i32;
        if !(-(1 << 20)..-4).contains(&size) {
            return Err(DAMAGED);
        }
        read_into_raw(file, total_size, at + 4, (-size) as usize - 4, out)
    }

    fn key_into(
        file: &mut F,
        total_size: u32,
        at: u32,
        out: &mut Vec<u8>,
    ) -> Result<(), &'static str> {
        Self::cell_into(file, total_size, at, out)?;
        if out.len() < 76 || &out[..2] != b"nk" || out.len() < 76 + usize::from(u16_at(out, 72)) {
            return Err(DAMAGED);
        }
        Ok(())
    }

    fn list_step(list: &[u8]) -> Result<(usize, usize), &'static str> {
        if list.len() < 4 {
            return Err(DAMAGED);
        }
        let step = match &list[..2] {
            b"lf" | b"lh" => 8,
            b"li" | b"ri" => 4,
            _ => return Err(DAMAGED),
        };
        let count = usize::from(u16_at(list, 2));
        if list.len() < 4 + count * step {
            return Err(DAMAGED);
        }
        Ok((step, count))
    }

    fn match_in_flat_list(
        file: &mut F,
        total_size: u32,
        list: &[u8],
        key_buf: &mut Vec<u8>,
        name: &str,
        target_hash: u32,
    ) -> Result<Option<u32>, &'static str> {
        let (step, count) = Self::list_step(list)?;
        let is_lh = list.get(..2) == Some(b"lh") && name.is_ascii();
        for i in 0..count {
            if is_lh && u32_at(list, 4 + i * step + 4) != target_hash {
                continue;
            }
            let at = u32_at(list, 4 + i * step);
            Self::key_into(file, total_size, at, key_buf)?;
            let nlen = usize::from(u16_at(key_buf, 72));
            let plain = u16_at(key_buf, 2) & PLAIN_KEY != 0;
            if regf_name_eq(&key_buf[76..76 + nlen], plain, name) {
                return Ok(Some(at));
            }
        }
        Ok(None)
    }

    fn child(&mut self, parent: u32, name: &str) -> Result<Option<u32>, &'static str> {
        Self::key_into(&mut self.file, self.size, parent, &mut self.key_buf)?;
        if u32_at(&self.key_buf, 20) == 0 {
            return Ok(None);
        }
        let target_hash = regf_name_hash_str(name);
        let list_at = u32_at(&self.key_buf, 28);
        Self::cell_into(&mut self.file, self.size, list_at, &mut self.list_buf)?;
        if self.list_buf.get(..2) != Some(b"ri") {
            return Self::match_in_flat_list(
                &mut self.file,
                self.size,
                &self.list_buf,
                &mut self.key_buf,
                name,
                target_hash,
            );
        }
        let (_, ri_count) = Self::list_step(&self.list_buf)?;
        core::mem::swap(&mut self.list_buf, &mut self.ri_buf);
        for i in 0..ri_count {
            let sub_at = u32_at(&self.ri_buf, 4 + i * 4);
            Self::cell_into(&mut self.file, self.size, sub_at, &mut self.list_buf)?;
            if self.list_buf.get(..2) == Some(b"ri") {
                return Err(DAMAGED);
            }
            if let Some(found) = Self::match_in_flat_list(
                &mut self.file,
                self.size,
                &self.list_buf,
                &mut self.key_buf,
                name,
                target_hash,
            )? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    /// Finds a key. The parts of the path have `\` between them.
    pub fn find(&mut self, path: &str) -> Result<Option<u32>, &'static str> {
        let mut at = self.root;
        for name in path.split('\\').filter(|name| !name.is_empty()) {
            match self.child(at, name)? {
                Some(next) => at = next,
                None => return Ok(None),
            }
        }
        Ok(Some(at))
    }

    /// Finds a key and creates the missing parts of its path.
    pub fn find_or_create(&mut self, path: &str) -> Result<u32, &'static str> {
        let mut at = self.root;
        for name in path.split('\\').filter(|name| !name.is_empty()) {
            at = match self.child(at, name)? {
                Some(next) => next,
                None => self.create(at, name)?,
            };
        }
        Ok(at)
    }

    fn collect_flat_list_sort_keys(
        file: &mut F,
        total_size: u32,
        list: &[u8],
        key_buf: &mut Vec<u8>,
        utf16_buf: &mut Vec<u16>,
        sort_entries: &mut Vec<SortKey>,
    ) -> Result<(), &'static str> {
        let (step, count) = Self::list_step(list)?;
        sort_entries.reserve(count);
        for i in 0..count {
            let at = u32_at(list, 4 + i * step);
            Self::key_into(file, total_size, at, key_buf)?;
            let nlen = usize::from(u16_at(key_buf, 72));
            let plain = u16_at(key_buf, 2) & PLAIN_KEY != 0;
            let (start, len, hash) =
                push_upper_utf16_and_hash_raw(&key_buf[76..76 + nlen], plain, utf16_buf);
            sort_entries.push(SortKey {
                at,
                hash,
                start,
                len,
            });
        }
        Ok(())
    }

    fn create(&mut self, parent: u32, name: &str) -> Result<u32, &'static str> {
        Self::key_into(&mut self.file, self.size, parent, &mut self.key_buf)?;
        let mut above_time = [0u8; 8];
        above_time.copy_from_slice(&self.key_buf[4..12]);
        let security = u32_at(&self.key_buf, 44);
        let old_longest = u32_at(&self.key_buf, 52);
        let has_children = u32_at(&self.key_buf, 20) != 0;
        let child_list_at = u32_at(&self.key_buf, 28);

        self.utf16_buf.clear();
        self.sort_entries.clear();
        if has_children {
            Self::cell_into(&mut self.file, self.size, child_list_at, &mut self.list_buf)?;
            if self.list_buf.get(..2) != Some(b"ri") {
                Self::collect_flat_list_sort_keys(
                    &mut self.file,
                    self.size,
                    &self.list_buf,
                    &mut self.key_buf,
                    &mut self.utf16_buf,
                    &mut self.sort_entries,
                )?;
            } else {
                let (_, ri_count) = Self::list_step(&self.list_buf)?;
                core::mem::swap(&mut self.list_buf, &mut self.ri_buf);
                for i in 0..ri_count {
                    let sub_at = u32_at(&self.ri_buf, 4 + i * 4);
                    Self::cell_into(&mut self.file, self.size, sub_at, &mut self.list_buf)?;
                    if self.list_buf.get(..2) == Some(b"ri") {
                        return Err(DAMAGED);
                    }
                    Self::collect_flat_list_sort_keys(
                        &mut self.file,
                        self.size,
                        &self.list_buf,
                        &mut self.key_buf,
                        &mut self.utf16_buf,
                        &mut self.sort_entries,
                    )?;
                }
            }
        }

        // The new key has the rights of the key above it.
        Self::cell_into(&mut self.file, self.size, security, &mut self.value_buf)?;
        if self.value_buf.len() < 20 || &self.value_buf[..2] != b"sk" {
            return Err(DAMAGED);
        }
        let rights_refcount = u32_at(&self.value_buf, 12);

        write_key_record(&mut self.value_buf, name, parent, security, &above_time);
        let new = self.free.add(&mut self.file, &self.value_buf)?;
        let (start, len, hash) = push_upper_utf16_and_hash_str(name, &mut self.utf16_buf);
        self.sort_entries.push(SortKey {
            at: new,
            hash,
            start,
            len,
        });
        let utf16 = &self.utf16_buf;
        self.sort_entries.sort_unstable_by(|one, two| {
            utf16[one.start as usize..(one.start + one.len) as usize]
                .cmp(&utf16[two.start as usize..(two.start + two.len) as usize])
        });

        // Windows gives one list at most 4 KiB. A key with more parts has a list of short lists.
        let total_children = self.sort_entries.len();
        let long = total_children > LONGEST_LIST;
        self.val_offsets.clear();
        let chunk_len = if long { SHORT_LIST } else { LONGEST_LIST };
        for part in self.sort_entries.chunks(chunk_len) {
            write_list_head(&mut self.value_buf, b"lh", part.len());
            self.value_buf.reserve(part.len() * 8);
            for entry in part {
                self.value_buf.extend_from_slice(&entry.at.to_le_bytes());
                self.value_buf.extend_from_slice(&entry.hash.to_le_bytes());
            }
            let part_at = self.free.add(&mut self.file, &self.value_buf)?;
            self.val_offsets.push(part_at);
        }
        let list = if long {
            write_list_head(&mut self.value_buf, b"ri", self.val_offsets.len());
            self.value_buf.reserve(self.val_offsets.len() * 4);
            for &part_at in &self.val_offsets {
                self.value_buf.extend_from_slice(&part_at.to_le_bytes());
            }
            self.free.add(&mut self.file, &self.value_buf)?
        } else {
            self.val_offsets[0]
        };
        self.write(security + 4 + 12, &(rights_refcount + 1).to_le_bytes())?;
        let longest = old_longest.max(name.len() as u32 * 2);
        for (field, value) in [(20, total_children as u32), (28, list), (52, longest)] {
            self.write(parent + 4 + field, &value.to_le_bytes())?;
        }
        Ok(new)
    }

    fn scan_value(
        &mut self,
        key: u32,
        name: &str,
        collect_offsets: bool,
    ) -> Result<(Option<u32>, u32, u32, u32), &'static str> {
        Self::key_into(&mut self.file, self.size, key, &mut self.key_buf)?;
        let count = u32_at(&self.key_buf, 36);
        let old_names = u32_at(&self.key_buf, 60);
        let old_longest = u32_at(&self.key_buf, 64);
        if collect_offsets {
            self.val_offsets.clear();
        }
        if count == 0 {
            return Ok((None, 0, old_names, old_longest));
        }
        let val_list_at = u32_at(&self.key_buf, 40);
        Self::cell_into(&mut self.file, self.size, val_list_at, &mut self.list_buf)?;
        let count_usize = count as usize;
        if self.list_buf.len() < count_usize * 4 {
            return Err(DAMAGED);
        }
        if collect_offsets {
            self.val_offsets.reserve(count_usize);
        }
        for i in 0..count_usize {
            let at = u32_at(&self.list_buf, i * 4);
            if collect_offsets {
                self.val_offsets.push(at);
            }
            Self::cell_into(&mut self.file, self.size, at, &mut self.value_buf)?;
            if self.value_buf.len() < 20 || &self.value_buf[..2] != b"vk" {
                return Err(DAMAGED);
            }
            let end = 20 + usize::from(u16_at(&self.value_buf, 2));
            if self.value_buf.len() < end {
                return Err(DAMAGED);
            }
            let plain = u16_at(&self.value_buf, 16) & PLAIN_VALUE != 0;
            if regf_name_eq(&self.value_buf[20..end], plain, name) {
                return Ok((Some(at), count, old_names, old_longest));
            }
        }
        Ok((None, count, old_names, old_longest))
    }

    /// Reads the type and bytes of a value into `out` without allocating when capacity suffices.
    pub fn get_into(
        &mut self,
        key: u32,
        name: &str,
        out: &mut Vec<u8>,
    ) -> Result<Option<u32>, &'static str> {
        out.clear();
        let (found, _, _, _) = self.scan_value(key, name, false)?;
        if found.is_none() {
            return Ok(None);
        }
        let raw_len = u32_at(&self.value_buf, 4);
        let len = (raw_len & !INSIDE) as usize;
        let kind = u32_at(&self.value_buf, 12);
        if raw_len & INSIDE != 0 {
            if len > 4 {
                return Err(DAMAGED);
            }
            out.extend_from_slice(&self.value_buf[8..8 + len]);
        } else if len != 0 {
            Self::cell_into(&mut self.file, self.size, u32_at(&self.value_buf, 8), out)?;
            if out.len() < len {
                out.clear();
                return Err(DAMAGED);
            }
            out.truncate(len);
        }
        Ok(Some(kind))
    }

    /// The type and the bytes of a value of up to 16 KiB.
    pub fn get(&mut self, key: u32, name: &str) -> Result<Option<(u32, Vec<u8>)>, &'static str> {
        let mut out = Vec::new();
        let Some(kind) = self.get_into(key, name, &mut out)? else {
            return Ok(None);
        };
        Ok(Some((kind, out)))
    }

    /// Writes all value names of `key` into `out`, reusing existing element `String` buffers
    /// and recycling trailing `String`s into `pool` for zero steady-state allocations across keys
    /// with varying value counts.
    pub fn names_with_pool_into(
        &mut self,
        key: u32,
        out: &mut Vec<String>,
        pool: &mut Vec<String>,
    ) -> Result<(), &'static str> {
        self.read_names_inner(key, out, Some(pool))
    }

    /// Writes all value names of `key` into `out`, reusing existing element `String` buffers
    /// for zero-allocation steady-state calls.
    pub fn names_into(&mut self, key: u32, out: &mut Vec<String>) -> Result<(), &'static str> {
        self.read_names_inner(key, out, None)
    }

    fn read_names_inner(
        &mut self,
        key: u32,
        out: &mut Vec<String>,
        mut pool: Option<&mut Vec<String>>,
    ) -> Result<(), &'static str> {
        Self::key_into(&mut self.file, self.size, key, &mut self.key_buf)?;
        let count = u32_at(&self.key_buf, 36) as usize;
        if count == 0 {
            while let Some(mut extra) = out.pop() {
                if let Some(p) = pool.as_deref_mut() {
                    extra.clear();
                    p.push(extra);
                }
            }
            return Ok(());
        }
        let val_list_at = u32_at(&self.key_buf, 40);
        Self::cell_into(&mut self.file, self.size, val_list_at, &mut self.list_buf)?;
        if self.list_buf.len() < count * 4 {
            return Err(DAMAGED);
        }
        if out.capacity() < count {
            out.reserve(count - out.len());
        }
        for i in 0..count {
            let at = u32_at(&self.list_buf, i * 4);
            Self::cell_into(&mut self.file, self.size, at, &mut self.value_buf)?;
            if self.value_buf.len() < 20 || &self.value_buf[..2] != b"vk" {
                return Err(DAMAGED);
            }
            let end = 20 + usize::from(u16_at(&self.value_buf, 2));
            if self.value_buf.len() < end {
                return Err(DAMAGED);
            }
            let plain = u16_at(&self.value_buf, 16) & PLAIN_VALUE != 0;
            if i < out.len() {
                name_into(&self.value_buf[20..end], plain, &mut out[i]);
            } else if let Some(mut reused) = pool.as_deref_mut().and_then(Vec::pop) {
                name_into(&self.value_buf[20..end], plain, &mut reused);
                out.push(reused);
            } else {
                out.push(name_of(&self.value_buf[20..end], plain));
            }
        }
        while out.len() > count {
            if let Some(mut extra) = out.pop()
                && let Some(p) = pool.as_deref_mut()
            {
                extra.clear();
                p.push(extra);
            }
        }
        Ok(())
    }

    /// Visits each value name of `key` as a borrowed `&str` with zero heap allocations in steady
    /// state (reusing `self.val_scratch` for UTF-16 names).
    pub fn for_each_name(&mut self, key: u32, mut f: impl FnMut(&str)) -> Result<(), &'static str> {
        Self::key_into(&mut self.file, self.size, key, &mut self.key_buf)?;
        let count = u32_at(&self.key_buf, 36) as usize;
        if count == 0 {
            return Ok(());
        }
        let val_list_at = u32_at(&self.key_buf, 40);
        Self::cell_into(&mut self.file, self.size, val_list_at, &mut self.list_buf)?;
        if self.list_buf.len() < count * 4 {
            return Err(DAMAGED);
        }
        let mut stack_utf8 = [0u8; 256];
        for i in 0..count {
            let at = u32_at(&self.list_buf, i * 4);
            Self::cell_into(&mut self.file, self.size, at, &mut self.value_buf)?;
            if self.value_buf.len() < 20 || &self.value_buf[..2] != b"vk" {
                return Err(DAMAGED);
            }
            let end = 20 + usize::from(u16_at(&self.value_buf, 2));
            if self.value_buf.len() < end {
                return Err(DAMAGED);
            }
            let plain = u16_at(&self.value_buf, 16) & PLAIN_VALUE != 0;
            let raw = &self.value_buf[20..end];
            if plain && raw.is_ascii() {
                if let Ok(s) = core::str::from_utf8(raw) {
                    f(s);
                }
            } else if plain {
                let mut len = 0usize;
                let mut fits = true;
                for &byte in raw {
                    let mut enc = [0u8; 4];
                    let ch_bytes = char::from(byte).encode_utf8(&mut enc).as_bytes();
                    if len + ch_bytes.len() > stack_utf8.len() {
                        fits = false;
                        break;
                    }
                    stack_utf8[len..len + ch_bytes.len()].copy_from_slice(ch_bytes);
                    len += ch_bytes.len();
                }
                if fits {
                    if let Ok(s) = core::str::from_utf8(&stack_utf8[..len]) {
                        f(s);
                    }
                } else {
                    self.val_scratch.clear();
                    for &byte in raw {
                        let mut enc = [0u8; 4];
                        self.val_scratch
                            .extend_from_slice(char::from(byte).encode_utf8(&mut enc).as_bytes());
                    }
                    if let Ok(s) = core::str::from_utf8(&self.val_scratch) {
                        f(s);
                    }
                }
            } else {
                let mut len = 0usize;
                let mut fits = true;
                let units = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| u16::from_le_bytes(pair));
                for decoded in char::decode_utf16(units) {
                    let ch = decoded.unwrap_or(char::REPLACEMENT_CHARACTER);
                    let mut enc = [0u8; 4];
                    let ch_bytes = ch.encode_utf8(&mut enc).as_bytes();
                    if len + ch_bytes.len() > stack_utf8.len() {
                        fits = false;
                        break;
                    }
                    stack_utf8[len..len + ch_bytes.len()].copy_from_slice(ch_bytes);
                    len += ch_bytes.len();
                }
                if fits {
                    if let Ok(s) = core::str::from_utf8(&stack_utf8[..len]) {
                        f(s);
                    }
                } else {
                    self.val_scratch.clear();
                    let units = raw
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&pair| u16::from_le_bytes(pair));
                    for decoded in char::decode_utf16(units) {
                        let ch = decoded.unwrap_or(char::REPLACEMENT_CHARACTER);
                        let mut enc = [0u8; 4];
                        self.val_scratch
                            .extend_from_slice(ch.encode_utf8(&mut enc).as_bytes());
                    }
                    if let Ok(s) = core::str::from_utf8(&self.val_scratch) {
                        f(s);
                    }
                }
            }
        }
        Ok(())
    }

    pub fn names(&mut self, key: u32) -> Result<Vec<String>, &'static str> {
        let mut out = Vec::new();
        self.names_into(key, &mut out)?;
        Ok(out)
    }

    /// Sets a value. The old bytes of a changed value stay in the file without a user.
    pub fn set(&mut self, key: u32, name: &str, value: &Value<'_>) -> Result<(), &'static str> {
        value.write_bytes(&mut self.val_scratch);
        let bytes_len = self.val_scratch.len();
        let mut record = [0u8; 20];
        record[..2].copy_from_slice(b"vk");
        record[2..4].copy_from_slice(&(name.len() as u16).to_le_bytes());
        let mut len = bytes_len as u32;
        if bytes_len <= 4 {
            len |= INSIDE;
            record[8..8 + bytes_len].copy_from_slice(&self.val_scratch);
        } else {
            let data = self.free.add(&mut self.file, &self.val_scratch)?;
            record[8..12].copy_from_slice(&data.to_le_bytes());
        }
        record[4..8].copy_from_slice(&len.to_le_bytes());
        record[12..16].copy_from_slice(&value.kind().to_le_bytes());
        record[16..18].copy_from_slice(&PLAIN_VALUE.to_le_bytes());

        let (found_at, val_count, old_names, old_longest) = self.scan_value(key, name, true)?;
        if let Some(at) = found_at {
            return self.write(at + 4 + 4, &record[4..16]);
        }

        self.value_buf.clear();
        self.value_buf.reserve(20 + name.len());
        self.value_buf.extend_from_slice(&record);
        self.value_buf.extend_from_slice(name.as_bytes());
        let new = self.free.add(&mut self.file, &self.value_buf)?;

        self.value_buf.clear();
        self.value_buf.reserve((self.val_offsets.len() + 1) * 4);
        for &at in &self.val_offsets {
            self.value_buf.extend_from_slice(&at.to_le_bytes());
        }
        self.value_buf.extend_from_slice(&new.to_le_bytes());
        let list = self.free.add(&mut self.file, &self.value_buf)?;

        let names = old_names.max(name.len() as u32 * 2);
        let longest = old_longest.max(bytes_len as u32);
        let mut count_list = [0u8; 8];
        count_list[..4].copy_from_slice(&(val_count + 1).to_le_bytes());
        count_list[4..8].copy_from_slice(&list.to_le_bytes());
        self.write(key + 4 + 36, &count_list)?;
        let mut max_sizes = [0u8; 8];
        max_sizes[..4].copy_from_slice(&names.to_le_bytes());
        max_sizes[4..8].copy_from_slice(&longest.to_le_bytes());
        self.write(key + 4 + 60, &max_sizes)?;
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use alloc::vec;

    use super::*;

    impl File for &mut Vec<u8> {
        fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
            let at = at as usize;
            to.copy_from_slice(self.get(at..at + to.len()).ok_or("outside")?);
            Ok(())
        }

        fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
            let at = at as usize;
            self.get_mut(at..at + from.len())
                .ok_or("outside")?
                .copy_from_slice(from);
            Ok(())
        }
    }

    // A file with an empty root key, its rights and two bins.
    pub(crate) fn empty() -> Vec<u8> {
        empty_with(2)
    }

    fn key_record(name: &str, parent: u32, security: u32, time: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        write_key_record(&mut out, name, parent, security, time);
        out
    }

    fn list_head(kind: &[u8; 2], count: usize) -> Vec<u8> {
        let mut out = Vec::new();
        write_list_head(&mut out, kind, count);
        out
    }

    fn add_test<F: File>(registry: &mut Registry<F>, bytes: &[u8]) -> Result<u32, &'static str> {
        registry.free.add(&mut registry.file, bytes)
    }

    fn children_test<F: File>(
        registry: &mut Registry<F>,
        key: &[u8],
    ) -> Result<Vec<u32>, &'static str> {
        if u32_at(key, 20) == 0 {
            return Ok(Vec::new());
        }
        let mut list = Vec::new();
        Registry::cell_into(
            &mut registry.file,
            registry.size,
            u32_at(key, 28),
            &mut list,
        )?;
        let (step, count) = Registry::<F>::list_step(&list)?;
        let mut entries = Vec::with_capacity(count);
        for i in 0..count {
            entries.push(u32_at(&list, 4 + i * step));
        }
        if &list[..2] != b"ri" {
            return Ok(entries);
        }
        let mut all = Vec::new();
        for part in entries {
            let mut sub = Vec::new();
            Registry::cell_into(&mut registry.file, registry.size, part, &mut sub)?;
            if sub.get(..2) == Some(b"ri") {
                return Err(DAMAGED);
            }
            let (s2, c2) = Registry::<F>::list_step(&sub)?;
            all.extend((0..c2).map(|i| u32_at(&sub, 4 + i * s2)));
        }
        Ok(all)
    }

    fn empty_with(bins: u32) -> Vec<u8> {
        let size = bins * 4096;
        let mut file = vec![0; 4096 + size as usize];
        file[..4].copy_from_slice(b"regf");
        for (at, value) in [
            (4, 7u32),
            (8, 7),
            (20, 1),
            (24, 5),
            (32, 1),
            (36, 32),
            (40, size),
            (44, 1),
        ] {
            file[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        for bin in (0..size).step_by(4096) {
            let at = 4096 + bin as usize;
            file[at..at + 4].copy_from_slice(b"hbin");
            file[at + 4..at + 8].copy_from_slice(&bin.to_le_bytes());
            file[at + 8..at + 12].copy_from_slice(&4096u32.to_le_bytes());
            file[at + 32..at + 36].copy_from_slice(&(4096u32 - 32).to_le_bytes());
        }
        let sum = file[..508]
            .chunks_exact(4)
            .fold(0, |sum, word| sum ^ u32_at(word, 0));
        file[508..512].copy_from_slice(&sum.to_le_bytes());
        let mut registry = Registry::open(&mut file).unwrap();
        let root = add_test(&mut registry, &key_record("ROOT", 0, 0, &[9; 8])).unwrap();
        assert_eq!(root, 32);
        let mut rights = vec![0; 40];
        rights[..2].copy_from_slice(b"sk");
        rights[12] = 1;
        let rights = add_test(&mut registry, &rights).unwrap();
        registry
            .write(root + 4 + 44, &rights.to_le_bytes())
            .unwrap();
        file
    }

    // Every byte of the bins belongs to exactly one cell.
    fn check(file: &[u8]) {
        for bin in file[4096..].chunks_exact(4096) {
            let mut at = 32;
            while at < bin.len() {
                let size = (u32_at(bin, at) as i32).unsigned_abs() as usize;
                assert!(size >= 8 && size % 8 == 0, "a cell of {size} bytes at {at}");
                at += size;
            }
            assert_eq!(at, bin.len());
        }
    }

    #[test]
    fn a_container_gets_its_settings() {
        let mut file = empty();
        let mut registry = Registry::open(&mut file).unwrap();
        let key = registry
            .find_or_create(r"Microsoft\Windows NT\CurrentVersion\Winlogon")
            .unwrap();
        registry
            .set(key, "Shell", &Value::Text("explorer.exe"))
            .unwrap();
        registry
            .set(
                key,
                "Userinit",
                &Value::Text(r"C:\Windows\system32\userinit.exe,"),
            )
            .unwrap();
        registry
            .set(key, "shell", &Value::Text(r"Q:\cranos-win-agent.exe"))
            .unwrap();
        let update = registry
            .find_or_create(r"Policies\Microsoft\Windows\WindowsUpdate\AU")
            .unwrap();
        registry
            .set(update, "NoAutoUpdate", &Value::Number(1))
            .unwrap();
        registry
            .set(
                update,
                r"\DosDevices\Q:",
                &Value::Bytes(b"DMIO:ID:0123456789abcdef"),
            )
            .unwrap();

        let mut registry = Registry::open(&mut file).unwrap();
        assert_eq!(
            registry.find(r"microsoft\WINDOWS nt\currentversion\winlogon"),
            Ok(Some(key))
        );
        assert_eq!(registry.find(r"Microsoft\Windows"), Ok(None));
        assert_eq!(registry.names(key).unwrap(), ["Shell", "Userinit"]);
        let (kind, shell) = registry.get(key, "Shell").unwrap().unwrap();
        assert_eq!(
            (kind, name_of(&shell, false).as_str()),
            (1, "Q:\\cranos-win-agent.exe\0")
        );
        assert_eq!(
            registry.get(update, "noautoupdate"),
            Ok(Some((4, vec![1, 0, 0, 0])))
        );
        assert_eq!(
            registry.get(update, r"\dosdevices\q:").unwrap().unwrap().1,
            b"DMIO:ID:0123456789abcdef"
        );
        assert_eq!(registry.get(update, "other"), Ok(None));
        // The root and the 9 new keys share one record of rights.
        let mut root = Vec::new();
        Registry::key_into(&mut registry.file, registry.size, 32, &mut root).unwrap();
        let mut rights = Vec::new();
        Registry::cell_into(
            &mut registry.file,
            registry.size,
            u32_at(&root, 44),
            &mut rights,
        )
        .unwrap();
        assert_eq!(u32_at(&rights, 12), 10);
        check(&file);
    }

    #[test]
    fn keys_stay_in_order_in_all_kinds_of_lists() {
        let mut file = empty();
        let mut registry = Registry::open(&mut file).unwrap();
        for name in ["Zebra", "apple", "Mango", "banana"] {
            registry.find_or_create(name).unwrap();
        }
        // Large files split the list of a key into parts.
        let mut root = Vec::new();
        Registry::key_into(&mut registry.file, registry.size, 32, &mut root).unwrap();
        let all = children_test(&mut registry, &root).unwrap();
        let part = |entries: &[u32]| {
            let mut list = list_head(b"li", entries.len());
            list.extend(entries.iter().flat_map(|at| at.to_le_bytes()));
            list
        };
        let parts = [
            add_test(&mut registry, &part(&all[..1])).unwrap(),
            add_test(&mut registry, &part(&all[1..])).unwrap(),
        ];
        let mut index = part(&parts);
        index[..2].copy_from_slice(b"ri");
        let index = add_test(&mut registry, &index).unwrap();
        registry.write(32 + 4 + 28, &index.to_le_bytes()).unwrap();
        registry.find_or_create("cherry").unwrap();
        Registry::key_into(&mut registry.file, registry.size, 32, &mut root).unwrap();
        let mut names = Vec::new();
        let mut child_key = Vec::new();
        for at in children_test(&mut registry, &root).unwrap() {
            Registry::key_into(&mut registry.file, registry.size, at, &mut child_key).unwrap();
            let plain = u16_at(&child_key, 2) & PLAIN_KEY != 0;
            names.push(name_of(
                &child_key[76..76 + usize::from(u16_at(&child_key, 72))],
                plain,
            ));
        }
        assert_eq!(names, ["apple", "banana", "cherry", "Mango", "Zebra"]);
        check(&file);
    }

    #[test]
    fn a_key_can_have_a_thousand_parts() {
        let mut file = empty_with(120);
        let mut registry = Registry::open(&mut file).unwrap();
        let services = registry.find_or_create("Services").unwrap();
        let mut keys: Vec<(String, u32)> = Vec::new();
        for i in 0..1000 {
            let n = i * 7 % 1000;
            let buf = [
                b'S',
                b'e',
                b'r',
                b'v',
                b'i',
                b'c',
                b'e',
                b'0' + (n / 100) as u8,
                b'0' + ((n / 10) % 10) as u8,
                b'0' + (n % 10) as u8,
            ];
            let name = String::from(core::str::from_utf8(&buf).unwrap());
            // Only the last keys go the slow way through the whole list.
            let at = add_test(&mut registry, &key_record(&name, services, 0, &[0; 8])).unwrap();
            keys.push((name, at));
        }
        keys.sort();
        let mut lists = Vec::new();
        for part in keys.chunks(500) {
            let mut list = list_head(b"li", part.len());
            list.extend(part.iter().flat_map(|(_, at)| at.to_le_bytes()));
            lists.push(add_test(&mut registry, &list).unwrap());
        }
        let mut index = list_head(b"ri", 2);
        index.extend(lists.iter().flat_map(|at| at.to_le_bytes()));
        let index = add_test(&mut registry, &index).unwrap();
        registry
            .write(services + 4 + 20, &1000u32.to_le_bytes())
            .unwrap();
        registry
            .write(services + 4 + 28, &index.to_le_bytes())
            .unwrap();

        let new = registry.find_or_create(r"Services\Service5005").unwrap();
        assert_eq!(registry.find(r"Services\service5005"), Ok(Some(new)));
        assert_eq!(registry.find(r"Services\Service999"), Ok(Some(keys[999].1)));
        let mut key = Vec::new();
        Registry::key_into(&mut registry.file, registry.size, services, &mut key).unwrap();
        assert_eq!(u32_at(&key, 20), 1001);
        let mut names = Vec::new();
        let mut child_key = Vec::new();
        for at in children_test(&mut registry, &key).unwrap() {
            Registry::key_into(&mut registry.file, registry.size, at, &mut child_key).unwrap();
            let plain = u16_at(&child_key, 2) & PLAIN_KEY != 0;
            names.push(name_of(
                &child_key[76..76 + usize::from(u16_at(&child_key, 72))],
                plain,
            ));
        }
        assert!(names.len() == 1001 && names.is_sorted());
        check(&file);
    }

    #[test]
    fn a_file_that_windows_did_not_close_stays_unchanged() {
        let mut file = empty();
        file[4] = 8;
        assert!(Registry::open(&mut file).is_err());
        let sum = file[..508]
            .chunks_exact(4)
            .fold(0, |sum, word| sum ^ u32_at(word, 0));
        file[508..512].copy_from_slice(&sum.to_le_bytes());
        assert_eq!(
            Registry::open(&mut file).err(),
            Some("Windows did not write all its settings")
        );
        let mut file = empty();
        let mut registry = Registry::open(&mut file).unwrap();
        let long = "x".repeat(5000);
        assert!(registry.set(32, "Shell", &Value::Text(&long)).is_err());
        assert_eq!(registry.names(32), Ok(Vec::new()));
        check(&file);
    }
}
