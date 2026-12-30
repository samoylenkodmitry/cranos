use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const EMPTY_SLOT: u32 = u32::MAX;

#[inline]
pub(crate) fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut i = 20usize;
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

#[inline]
fn write_usize_ascii(buf: &mut [u8], pos: usize, mut v: usize) -> Option<usize> {
    let mut digits = [0u8; 20];
    let mut d = 20usize;
    loop {
        d -= 1;
        digits[d] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let len = 20 - d;
    let end = pos.checked_add(len)?;
    if end > buf.len() {
        return None;
    }
    buf[pos..end].copy_from_slice(&digits[d..]);
    Some(end)
}

#[inline]
fn hash_str(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h = (bytes.len() as u64).wrapping_mul(K);
    let (chunks8, rem) = bytes.as_chunks::<8>();
    for c in chunks8 {
        h = (h.rotate_left(5) ^ u64::from_le_bytes(*c)).wrapping_mul(K);
    }
    let (chunks4, rem) = rem.as_chunks::<4>();
    if let Some(c) = chunks4.first() {
        h = (h.rotate_left(5) ^ (u32::from_le_bytes(*c) as u64)).wrapping_mul(K);
    }
    for &b in rem {
        h = (h.rotate_left(5) ^ (b as u64)).wrapping_mul(K);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[derive(Clone, Copy)]
struct GgufMapSlot {
    hash32: u32,
    entry_idx: u32,
}

/// Zero-copy flat open-addressed hash map keyed by `&'a str` slices into the GGUF buffer.
pub struct GgufMap<'a, V> {
    entries: Vec<(&'a str, V)>,
    slots: Vec<GgufMapSlot>,
    mask: usize,
}

impl<'a, V> GgufMap<'a, V> {
    fn with_capacity(n_items: usize) -> Self {
        if n_items == 0 {
            return Self {
                entries: Vec::new(),
                slots: Vec::new(),
                mask: 0,
            };
        }
        let cap = n_items
            .checked_mul(2)
            .and_then(usize::checked_next_power_of_two)
            .unwrap_or(16)
            .max(16);
        Self {
            entries: Vec::with_capacity(n_items),
            slots: vec![
                GgufMapSlot {
                    hash32: 0,
                    entry_idx: EMPTY_SLOT,
                };
                cap
            ],
            mask: cap - 1,
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.slots.len().max(8)) * 2;
        let new_mask = new_cap - 1;
        let mut new_slots = vec![
            GgufMapSlot {
                hash32: 0,
                entry_idx: EMPTY_SLOT,
            };
            new_cap
        ];
        for (idx, (k, _)) in self.entries.iter().enumerate() {
            let h = hash_str(k.as_bytes());
            let h32 = h as u32;
            let mut pos = (h as usize) & new_mask;
            while new_slots[pos].entry_idx != EMPTY_SLOT {
                pos = (pos + 1) & new_mask;
            }
            new_slots[pos] = GgufMapSlot {
                hash32: h32,
                entry_idx: idx as u32,
            };
        }
        self.slots = new_slots;
        self.mask = new_mask;
    }

    fn insert(&mut self, key: &'a str, val: V) {
        if self.slots.is_empty() || (self.entries.len() + 1) * 2 > self.slots.len() {
            self.grow();
        }
        let h = hash_str(key.as_bytes());
        let h32 = h as u32;
        let mut pos = (h as usize) & self.mask;
        loop {
            let slot = self.slots[pos];
            if slot.entry_idx == EMPTY_SLOT {
                let idx = self.entries.len() as u32;
                self.entries.push((key, val));
                self.slots[pos] = GgufMapSlot {
                    hash32: h32,
                    entry_idx: idx,
                };
                return;
            }
            if slot.hash32 == h32 && self.entries[slot.entry_idx as usize].0 == key {
                self.entries[slot.entry_idx as usize].1 = val;
                return;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    /// Looks up `key` bytes in O(1) expected time with zero heap allocations.
    #[inline]
    pub fn get_bytes(&self, key: &[u8]) -> Option<&V> {
        if self.slots.is_empty() {
            return None;
        }
        let h = hash_str(key);
        let h32 = h as u32;
        let mut pos = (h as usize) & self.mask;
        loop {
            let slot = self.slots[pos];
            if slot.entry_idx == EMPTY_SLOT {
                return None;
            }
            if slot.hash32 == h32 && self.entries[slot.entry_idx as usize].0.as_bytes() == key {
                return Some(&self.entries[slot.entry_idx as usize].1);
            }
            pos = (pos + 1) & self.mask;
        }
    }

    /// Looks up `key` in O(1) expected time with zero heap allocations.
    #[inline]
    pub fn get(&self, key: &str) -> Option<&V> {
        self.get_bytes(key.as_bytes())
    }

    /// Returns `true` when `key` is present in this map.
    #[inline]
    pub fn contains_key(&self, key: &str) -> bool {
        self.get_bytes(key.as_bytes()).is_some()
    }

    /// Returns the number of entries stored in this map.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when the map contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over all `(key, &value)` pairs in insertion order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, &V)> {
        self.entries.iter().map(|(k, v)| (*k, v))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    Iq4Nl = 20,
    Iq4Xs = 23,
    Bf16 = 30,
    Mxfp4 = 39,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            9 => Some(Self::Q8_1),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            20 => Some(Self::Iq4Nl),
            23 => Some(Self::Iq4Xs),
            30 => Some(Self::Bf16),
            39 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    #[inline]
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Iq4Nl
            | Self::Mxfp4 => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K | Self::Iq4Xs => {
                256
            }
        }
    }

    #[inline]
    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Mxfp4 => 17,
            Self::Q4_0 | Self::Iq4Nl => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Iq4Xs => 136,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
        }
    }

    #[inline]
    pub fn row_bytes(self, cols: usize) -> usize {
        (cols / self.block_size()) * self.type_size()
    }

    #[inline]
    fn checked_row_bytes(self, cols: usize) -> Option<usize> {
        let blocks = cols / self.block_size();
        blocks.checked_mul(self.type_size())
    }
}

#[derive(Clone, Debug)]
pub enum GgufValue<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(&'a str),
    U64(u64),
    I64(i64),
    F64(f64),
    StrArray(Vec<&'a str>),
    I32Array(Vec<i32>),
    U32Array(Vec<u32>),
    I64Array(Vec<i64>),
    U64Array(Vec<u64>),
    F32Array(Vec<f32>),
    BoolArray(Vec<bool>),
    SkippedArray,
}

impl<'a> GgufValue<'a> {
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            Self::U8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            Self::I32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&'a str> {
        match *self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dims: [usize; 4],
    pub n_dims: u32,
    pub ty: GgmlType,
    pub data_offset: usize,
    pub byte_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct GgufRawArray<'a> {
    pub(crate) bytes: &'a [u8],
    pub(crate) count: usize,
}

#[inline(always)]
pub(crate) fn for_each_raw_bytes<'a>(arr: GgufRawArray<'a>, mut f: impl FnMut(usize, &'a [u8])) {
    let mut rem = arr.bytes;
    for idx in 0..arr.count {
        let Some((len_bytes, rest)) = rem.split_at_checked(8) else {
            break;
        };
        let len_u64 = u64::from_le_bytes([
            len_bytes[0],
            len_bytes[1],
            len_bytes[2],
            len_bytes[3],
            len_bytes[4],
            len_bytes[5],
            len_bytes[6],
            len_bytes[7],
        ]);
        let Ok(len) = usize::try_from(len_u64) else {
            break;
        };
        let Some((str_bytes, next)) = rest.split_at_checked(len) else {
            break;
        };
        rem = next;
        f(idx, str_bytes);
    }
}

#[inline(always)]
pub(crate) fn for_each_raw_str<'a>(arr: GgufRawArray<'a>, mut f: impl FnMut(usize, &'a str)) {
    for_each_raw_bytes(arr, |idx, bytes| {
        f(idx, core::str::from_utf8(bytes).unwrap_or(""));
    });
}

pub struct GgufFile<'a> {
    pub data: &'a [u8],
    pub version: u32,
    pub kv: GgufMap<'a, GgufValue<'a>>,
    pub tensors: GgufMap<'a, TensorInfo>,
    pub data_base: usize,
    raw_tokens: Option<GgufRawArray<'a>>,
    raw_merges: Option<GgufRawArray<'a>>,
    raw_token_types: Option<GgufRawArray<'a>>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

#[derive(Clone, Copy, Debug)]
struct SkippedGgufArray<'a> {
    elem_ty: u32,
    raw: GgufRawArray<'a>,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("gguf offset overflow")?;
        if end > self.data.len() {
            return Err("unexpected EOF in GGUF");
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn u16(&mut self) -> Result<u16, &'static str> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline]
    fn u32(&mut self) -> Result<u32, &'static str> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn u64(&mut self) -> Result<u64, &'static str> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn usize_u64(&mut self) -> Result<usize, &'static str> {
        usize::try_from(self.u64()?).map_err(|_| "gguf length overflow")
    }

    #[inline]
    fn str(&mut self) -> Result<&'a str, &'static str> {
        let len = self.usize_u64()?;
        let bytes = self.take(len)?;
        // Token strings in GGUF are valid UTF-8 (GPT-2 byte-level BPE).
        Ok(core::str::from_utf8(bytes).unwrap_or(""))
    }

    fn read_value(
        &mut self,
        ty: u32,
        keep_arrays: bool,
    ) -> Result<(GgufValue<'a>, Option<SkippedGgufArray<'a>>), &'static str> {
        match ty {
            0 => Ok((GgufValue::U8(self.u8()?), None)),
            1 => Ok((GgufValue::I8(self.u8()? as i8), None)),
            2 => Ok((GgufValue::U16(self.u16()?), None)),
            3 => Ok((GgufValue::I16(self.u16()? as i16), None)),
            4 => Ok((GgufValue::U32(self.u32()?), None)),
            5 => Ok((GgufValue::I32(self.u32()? as i32), None)),
            6 => Ok((GgufValue::F32(f32::from_bits(self.u32()?)), None)),
            7 => Ok((GgufValue::Bool(self.u8()? != 0), None)),
            8 => Ok((GgufValue::Str(self.str()?), None)),
            10 => Ok((GgufValue::U64(self.u64()?), None)),
            11 => Ok((GgufValue::I64(self.u64()? as i64), None)),
            12 => Ok((GgufValue::F64(f64::from_bits(self.u64()?)), None)),
            9 => {
                let elem_ty = self.u32()?;
                let count = self.usize_u64()?;
                let keep = keep_arrays || count <= 512;
                match elem_ty {
                    8 if keep => {
                        let min_bytes = count.checked_mul(8).ok_or("gguf array overflow")?;
                        if min_bytes > self.remaining() {
                            return Err("unexpected EOF in GGUF");
                        }
                        let mut v = Vec::with_capacity(count);
                        let mut rem = &self.data[self.pos..];
                        for _ in 0..count {
                            let (len_bytes, rest) =
                                rem.split_at_checked(8).ok_or("unexpected EOF in GGUF")?;
                            let len_u64 = u64::from_le_bytes([
                                len_bytes[0],
                                len_bytes[1],
                                len_bytes[2],
                                len_bytes[3],
                                len_bytes[4],
                                len_bytes[5],
                                len_bytes[6],
                                len_bytes[7],
                            ]);
                            let len =
                                usize::try_from(len_u64).map_err(|_| "gguf length overflow")?;
                            let (str_bytes, next) =
                                rest.split_at_checked(len).ok_or("unexpected EOF in GGUF")?;
                            rem = next;
                            v.push(core::str::from_utf8(str_bytes).unwrap_or(""));
                        }
                        self.pos = self.data.len() - rem.len();
                        Ok((GgufValue::StrArray(v), None))
                    }
                    5 if keep => {
                        let byte_len = count.checked_mul(4).ok_or("gguf array overflow")?;
                        let raw = self.take(byte_len)?;
                        let mut v = Vec::with_capacity(count);
                        for c in raw.as_chunks::<4>().0 {
                            v.push(i32::from_le_bytes(*c));
                        }
                        Ok((GgufValue::I32Array(v), None))
                    }
                    4 if keep => {
                        let byte_len = count.checked_mul(4).ok_or("gguf array overflow")?;
                        let raw = self.take(byte_len)?;
                        let mut v = Vec::with_capacity(count);
                        for c in raw.as_chunks::<4>().0 {
                            v.push(u32::from_le_bytes(*c));
                        }
                        Ok((GgufValue::U32Array(v), None))
                    }
                    6 if keep => {
                        let byte_len = count.checked_mul(4).ok_or("gguf array overflow")?;
                        let raw = self.take(byte_len)?;
                        let mut v = Vec::with_capacity(count);
                        for c in raw.as_chunks::<4>().0 {
                            v.push(f32::from_le_bytes(*c));
                        }
                        Ok((GgufValue::F32Array(v), None))
                    }
                    7 if keep => {
                        let raw = self.take(count)?;
                        let mut v = Vec::with_capacity(count);
                        for &b in raw {
                            v.push(b != 0);
                        }
                        Ok((GgufValue::BoolArray(v), None))
                    }
                    10 if keep => {
                        let byte_len = count.checked_mul(8).ok_or("gguf array overflow")?;
                        let raw = self.take(byte_len)?;
                        let mut v = Vec::with_capacity(count);
                        for c in raw.as_chunks::<8>().0 {
                            v.push(u64::from_le_bytes(*c));
                        }
                        Ok((GgufValue::U64Array(v), None))
                    }
                    11 if keep => {
                        let byte_len = count.checked_mul(8).ok_or("gguf array overflow")?;
                        let raw = self.take(byte_len)?;
                        let mut v = Vec::with_capacity(count);
                        for c in raw.as_chunks::<8>().0 {
                            v.push(i64::from_le_bytes(*c));
                        }
                        Ok((GgufValue::I64Array(v), None))
                    }
                    _ => {
                        let bytes = self.skip_array_elements(elem_ty, count)?;
                        Ok((
                            GgufValue::SkippedArray,
                            Some(SkippedGgufArray {
                                elem_ty,
                                raw: GgufRawArray { bytes, count },
                            }),
                        ))
                    }
                }
            }
            _ => Err("unknown GGUF value type"),
        }
    }

    fn skip_array_elements(
        &mut self,
        elem_ty: u32,
        count: usize,
    ) -> Result<&'a [u8], &'static str> {
        let start = self.pos;
        match elem_ty {
            0 | 1 | 7 => {
                let _ = self.take(count)?;
            }
            2 | 3 => {
                let n = count.checked_mul(2).ok_or("gguf array overflow")?;
                let _ = self.take(n)?;
            }
            4..=6 => {
                let n = count.checked_mul(4).ok_or("gguf array overflow")?;
                let _ = self.take(n)?;
            }
            10..=12 => {
                let n = count.checked_mul(8).ok_or("gguf array overflow")?;
                let _ = self.take(n)?;
            }
            8 => {
                let min_bytes = count.checked_mul(8).ok_or("gguf array overflow")?;
                if min_bytes > self.remaining() {
                    return Err("unexpected EOF in GGUF");
                }
                let mut rem = &self.data[self.pos..];
                for _ in 0..count {
                    let (len_bytes, rest) =
                        rem.split_at_checked(8).ok_or("unexpected EOF in GGUF")?;
                    let len_u64 = u64::from_le_bytes([
                        len_bytes[0],
                        len_bytes[1],
                        len_bytes[2],
                        len_bytes[3],
                        len_bytes[4],
                        len_bytes[5],
                        len_bytes[6],
                        len_bytes[7],
                    ]);
                    let len = usize::try_from(len_u64).map_err(|_| "gguf length overflow")?;
                    let (_, next) = rest.split_at_checked(len).ok_or("unexpected EOF in GGUF")?;
                    rem = next;
                }
                self.pos = self.data.len() - rem.len();
            }
            _ => return Err("unsupported GGUF nested array type"),
        }
        Ok(&self.data[start..self.pos])
    }
}

impl<'a> GgufFile<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, &'static str> {
        Self::parse_inner(data, data.len(), true)
    }

    /// Parses a GGUF file while skipping large tokenizer vocab/merge arrays (`> 512` items),
    /// eliminating millions of bytes of temporary array allocations for weight-only / drafter loaders.
    pub fn parse_without_tokenizer(data: &'a [u8]) -> Result<Self, &'static str> {
        Self::parse_inner(data, data.len(), false)
    }

    /// Parses a GGUF header and tensor directory from a materialized prefix `[0..prefix.len())`
    /// while validating tensor payload bounds against `total_file_len`.
    ///
    /// Returns `Ok(None)` when `prefix` does not yet contain the complete GGUF header/directory
    /// (`prefix.len() < total_file_len`), reading strictly within `prefix`.
    pub fn parse_prefix_without_tokenizer(
        prefix: &'a [u8],
        total_file_len: usize,
    ) -> Result<Option<Self>, &'static str> {
        if prefix.len() > total_file_len {
            return Err("gguf prefix exceeds file length");
        }
        match Self::parse_inner(prefix, total_file_len, false) {
            Ok(file) => Ok(Some(file)),
            Err("unexpected EOF in GGUF") if prefix.len() < total_file_len => Ok(None),
            Err(e) => Err(e),
        }
    }

    fn parse_inner(
        data: &'a [u8],
        total_file_len: usize,
        keep_tokenizer_arrays: bool,
    ) -> Result<Self, &'static str> {
        let mut c = Cursor::new(data);
        if c.take(4)? != GGUF_MAGIC {
            return Err("invalid GGUF magic");
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            return Err("unsupported GGUF version");
        }
        let tensor_count = c.usize_u64()?;
        let kv_count = c.usize_u64()?;

        // Every KV entry requires at least 12 bytes (8B key len + 4B value type); reject forged counts.
        let min_kv_bytes = kv_count.checked_mul(12).ok_or("gguf kv_count overflow")?;
        if min_kv_bytes > c.remaining() {
            return Err("unexpected EOF in GGUF");
        }
        let mut kv = GgufMap::with_capacity(kv_count);
        let mut raw_tokens = None;
        let mut raw_merges = None;
        let mut raw_token_types = None;
        for _ in 0..kv_count {
            let key = c.str()?;
            let ty = c.u32()?;
            let keep = keep_tokenizer_arrays
                && matches!(
                    key,
                    "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" | "tokenizer.ggml.token_type"
                );
            let (val, skipped) = c.read_value(ty, keep)?;
            match key {
                "tokenizer.ggml.tokens" => {
                    raw_tokens = skipped.and_then(|s| (s.elem_ty == 8).then_some(s.raw));
                }
                "tokenizer.ggml.merges" => {
                    raw_merges = skipped.and_then(|s| (s.elem_ty == 8).then_some(s.raw));
                }
                "tokenizer.ggml.token_type" => {
                    raw_token_types = skipped.and_then(|s| (s.elem_ty == 5).then_some(s.raw));
                }
                _ => {}
            }
            kv.insert(key, val);
        }

        let alignment = match kv.get("general.alignment").and_then(|v| v.as_u64()) {
            Some(a) => usize::try_from(a).map_err(|_| "invalid GGUF alignment")?,
            None => 32,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err("invalid GGUF alignment");
        }

        // Every tensor header takes >= 32 bytes (8B name len + 4B n_dims + 8B dim0 + 4B ty + 8B offset).
        let min_tensor_bytes = tensor_count
            .checked_mul(32)
            .ok_or("gguf tensor_count overflow")?;
        if min_tensor_bytes > c.remaining() {
            return Err("unexpected EOF in GGUF");
        }
        let mut tensors = GgufMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = c.str()?;
            let n_dims = c.u32()?;
            if n_dims == 0 || n_dims > 4 {
                return Err("invalid tensor n_dims");
            }
            let mut dims = [1usize; 4];
            for dim in dims.iter_mut().take(n_dims as usize) {
                *dim = c.usize_u64()?;
            }
            let ty_raw = c.u32()?;
            let ty = GgmlType::from_u32(ty_raw).ok_or("unsupported GGML tensor type")?;
            let rel_offset = c.usize_u64()?;

            let n_rows = dims[1]
                .checked_mul(dims[2])
                .and_then(|v| v.checked_mul(dims[3]))
                .ok_or("tensor size overflow")?;
            let row_bytes = ty
                .checked_row_bytes(dims[0])
                .ok_or("tensor row_bytes overflow")?;
            let byte_len = row_bytes
                .checked_mul(n_rows)
                .ok_or("tensor byte_len overflow")?;
            tensors.insert(
                name,
                TensorInfo {
                    dims,
                    n_dims,
                    ty,
                    data_offset: rel_offset,
                    byte_len,
                },
            );
        }

        let data_base = c
            .pos
            .checked_add(alignment - 1)
            .ok_or("gguf data_base overflow")?
            & !(alignment - 1);
        if data_base > data.len() {
            return Err("unexpected EOF in GGUF");
        }
        for (_, info) in &mut tensors.entries {
            let abs_off = data_base
                .checked_add(info.data_offset)
                .ok_or("tensor offset overflow")?;
            let end = abs_off
                .checked_add(info.byte_len)
                .ok_or("tensor end overflow")?;
            if end > total_file_len {
                return Err("tensor extends past end of GGUF");
            }
            info.data_offset = abs_off;
        }

        Ok(Self {
            data,
            version,
            kv,
            tensors,
            data_base,
            raw_tokens,
            raw_merges,
            raw_token_types,
        })
    }

    #[inline]
    pub(crate) fn raw_tokens(&self) -> Option<GgufRawArray<'a>> {
        self.raw_tokens
    }

    #[inline]
    pub(crate) fn raw_merges(&self) -> Option<GgufRawArray<'a>> {
        self.raw_merges
    }

    #[inline]
    pub(crate) fn raw_token_types(&self) -> Option<GgufRawArray<'a>> {
        self.raw_token_types
    }

    #[inline]
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get_bytes(name.as_bytes())
    }

    /// Looks up tensor metadata for `"blk.{layer}.{suffix}"` using a stack buffer with zero heap allocations.
    #[inline]
    pub fn tensor_info_layer(&self, layer: usize, suffix: &str) -> Option<&TensorInfo> {
        let suf = suffix.as_bytes();
        let mut buf = [0u8; 96];
        buf[..4].copy_from_slice(b"blk.");
        let p = write_usize_ascii(&mut buf, 4, layer)?;
        if p + 1 + suf.len() > buf.len() {
            return None;
        }
        buf[p] = b'.';
        let end = p + 1 + suf.len();
        buf[p + 1..end].copy_from_slice(suf);
        self.tensors.get_bytes(&buf[..end])
    }

    #[inline]
    pub fn tensor_bytes(&self, name: &str) -> Option<(&TensorInfo, &'a [u8])> {
        self.tensor_bytes_raw(name.as_bytes())
    }

    #[inline]
    fn tensor_bytes_raw(&self, name: &[u8]) -> Option<(&TensorInfo, &'a [u8])> {
        let info = self.tensors.get_bytes(name)?;
        let end = info.data_offset.checked_add(info.byte_len)?;
        let slice = self.data.get(info.data_offset..end)?;
        Some((info, slice))
    }

    /// Looks up tensor `"blk.{layer}.{suffix}"` using a stack buffer with zero heap allocations.
    #[inline]
    pub fn tensor_bytes_layer(
        &self,
        layer: usize,
        suffix: &str,
    ) -> Option<(&TensorInfo, &'a [u8])> {
        let info = self.tensor_info_layer(layer, suffix)?;
        let end = info.data_offset.checked_add(info.byte_len)?;
        let slice = self.data.get(info.data_offset..end)?;
        Some((info, slice))
    }

    #[inline]
    fn get_arch_value(&self, arch: &str, suffix: &str) -> Option<&GgufValue<'a>> {
        let a = arch.as_bytes();
        let s = suffix.as_bytes();
        let total = a.len().checked_add(1)?.checked_add(s.len())?;
        if total > 128 {
            return None;
        }
        let mut buf = [0u8; 128];
        buf[..a.len()].copy_from_slice(a);
        buf[a.len()] = b'.';
        buf[a.len() + 1..total].copy_from_slice(s);
        self.kv.get_bytes(&buf[..total])
    }

    /// Looks up KV `"{arch}.{suffix}"` as `u64` using a stack buffer with zero heap allocations.
    #[inline]
    pub fn get_arch_u64(&self, arch: &str, suffix: &str) -> Option<u64> {
        self.get_arch_value(arch, suffix)
            .and_then(GgufValue::as_u64)
    }

    /// Looks up KV `"{arch}.{suffix}"` as `f32` using a stack buffer with zero heap allocations.
    #[inline]
    pub fn get_arch_f32(&self, arch: &str, suffix: &str) -> Option<f32> {
        self.get_arch_value(arch, suffix)
            .and_then(GgufValue::as_f32)
    }

    /// Looks up KV `"{arch}.{suffix}"` as `bool` using a stack buffer with zero heap allocations.
    #[inline]
    pub fn get_arch_bool(&self, arch: &str, suffix: &str) -> Option<bool> {
        self.get_arch_value(arch, suffix)
            .and_then(GgufValue::as_bool)
    }

    /// Looks up KV `"{arch}.{suffix}"` as a `u32` slice using a stack buffer with zero heap allocations.
    #[inline]
    pub fn get_arch_u32_slice(&self, arch: &str, suffix: &str) -> Option<&[u32]> {
        match self.get_arch_value(arch, suffix)? {
            GgufValue::U32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Reads `"{arch}.{suffix}"` as a `u32` array (or replicated scalar) into caller-owned `out`.
    #[inline]
    pub fn read_arch_u32_or_array_into(
        &self,
        arch: &str,
        suffix: &str,
        len: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        out.clear();
        let Some(val) = self.get_arch_value(arch, suffix) else {
            return false;
        };
        read_u32_or_array_val_into(val, len, out)
    }

    /// Appends a compact JSON summary of this parsed GGUF header into `out` without clearing
    /// existing contents.
    pub fn append_summary_json_into(&self, out: &mut String) {
        out.push_str("{\"version\":");
        push_u64_dec(out, self.version as u64);
        out.push_str(",\"kv_count\":");
        push_u64_dec(out, self.kv.len() as u64);
        out.push_str(",\"tensor_count\":");
        push_u64_dec(out, self.tensors.len() as u64);
        out.push_str(",\"data_base\":");
        push_u64_dec(out, self.data_base as u64);
        out.push_str(",\"file_bytes\":");
        push_u64_dec(out, self.data.len() as u64);
        out.push('}');
    }

    /// Writes a compact JSON summary of this parsed GGUF header into `out` with zero heap allocations.
    pub fn write_summary_json_into(&self, out: &mut String) {
        out.clear();
        self.append_summary_json_into(out);
    }

    #[inline]
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get_u64(key).and_then(|v| u32::try_from(v).ok())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(|v| v.as_u64())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.kv.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_str(&self, key: &str) -> Option<&'a str> {
        self.kv.get(key).and_then(|v| v.as_str())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(|v| v.as_bool())
    }

    #[inline]
    pub fn get_u32_slice(&self, key: &str) -> Option<&[u32]> {
        match self.kv.get(key)? {
            GgufValue::U32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_i32_slice(&self, key: &str) -> Option<&[i32]> {
        match self.kv.get(key)? {
            GgufValue::I32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_u64_slice(&self, key: &str) -> Option<&[u64]> {
        match self.kv.get(key)? {
            GgufValue::U64Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_i64_slice(&self, key: &str) -> Option<&[i64]> {
        match self.kv.get(key)? {
            GgufValue::I64Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_f32_slice(&self, key: &str) -> Option<&[f32]> {
        match self.kv.get(key)? {
            GgufValue::F32Array(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_bool_slice(&self, key: &str) -> Option<&[bool]> {
        match self.kv.get(key)? {
            GgufValue::BoolArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn get_str_slice(&self, key: &str) -> Option<&[&'a str]> {
        match self.kv.get(key)? {
            GgufValue::StrArray(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Writes a `u32` array (or replicated scalar of length `len`) into `out`, reusing capacity.
    pub fn read_u32_or_array_into(&self, key: &str, len: usize, out: &mut Vec<u32>) -> bool {
        out.clear();
        let Some(val) = self.kv.get(key) else {
            return false;
        };
        read_u32_or_array_val_into(val, len, out)
    }

    /// Writes a `u64` array from integer array metadata into `out`, reusing capacity.
    pub fn read_u64_array_into(&self, key: &str, out: &mut Vec<u64>) -> bool {
        out.clear();
        let Some(val) = self.kv.get(key) else {
            return false;
        };
        match val {
            GgufValue::U64Array(v) => {
                out.extend_from_slice(v);
                true
            }
            GgufValue::I64Array(v) => {
                out.extend(v.iter().map(|&x| x as u64));
                true
            }
            GgufValue::U32Array(v) => {
                out.extend(v.iter().map(|&x| x as u64));
                true
            }
            GgufValue::I32Array(v) => {
                out.extend(v.iter().map(|&x| x as u64));
                true
            }
            _ => false,
        }
    }

    /// Writes a `bool` array (or non-zero integer array) into `out`, reusing capacity.
    pub fn read_bool_array_into(&self, key: &str, out: &mut Vec<bool>) -> bool {
        out.clear();
        let Some(val) = self.kv.get(key) else {
            return false;
        };
        match val {
            GgufValue::BoolArray(v) => {
                out.extend_from_slice(v);
                true
            }
            GgufValue::U32Array(v) => {
                out.extend(v.iter().map(|&x| x != 0));
                true
            }
            GgufValue::I32Array(v) => {
                out.extend(v.iter().map(|&x| x != 0));
                true
            }
            _ => false,
        }
    }

    pub fn get_u32_or_array(&self, key: &str, len: usize) -> Option<Vec<u32>> {
        let mut out = Vec::with_capacity(len);
        self.read_u32_or_array_into(key, len, &mut out)
            .then_some(out)
    }

    pub fn get_u64_array(&self, key: &str) -> Option<Vec<u64>> {
        let mut out = Vec::new();
        self.read_u64_array_into(key, &mut out).then_some(out)
    }

    pub fn get_bool_array(&self, key: &str) -> Option<Vec<bool>> {
        let mut out = Vec::new();
        self.read_bool_array_into(key, &mut out).then_some(out)
    }
}

#[inline]
fn read_u32_or_array_val_into(val: &GgufValue<'_>, len: usize, out: &mut Vec<u32>) -> bool {
    match val {
        GgufValue::U32Array(v) => {
            out.extend_from_slice(v);
            true
        }
        GgufValue::I32Array(v) => {
            out.extend(v.iter().map(|&x| x as u32));
            true
        }
        other => match other.as_u64() {
            Some(x) => {
                out.resize(len, x as u32);
                true
            }
            None => false,
        },
    }
}
