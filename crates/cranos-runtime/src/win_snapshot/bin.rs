//! Bounds-checked, endian-safe binary encoder and decoder for `CRANWIN1` device, VMCB, and
//! manifest blobs.

use alloc::string::String;
use alloc::vec::Vec;

/// Little-endian binary writer that appends to an owned `Vec<u8>`.
pub struct BinWriter {
    buf: Vec<u8>,
}

impl Default for BinWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl BinWriter {
    /// Creates an empty writer.
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates a writer with preallocated capacity in bytes.
    pub fn with_capacity(cap: usize) -> Self {
        Self { buf: Vec::with_capacity(cap) }
    }

    /// Consumes the writer and returns the encoded byte buffer.
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    /// Appends one byte.
    pub fn put_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    /// Appends a boolean encoded as `0u8` or `1u8`.
    pub fn put_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    /// Appends a little-endian `u16`.
    pub fn put_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a little-endian `u32`.
    pub fn put_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends a little-endian `u64`.
    pub fn put_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends raw bytes without a length prefix.
    pub fn put_raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Appends a `u32` little-endian byte length followed by `bytes`.
    pub fn put_bytes(&mut self, bytes: &[u8]) {
        self.put_u32(bytes.len() as u32);
        self.buf.extend_from_slice(bytes);
    }

    /// Appends a length-prefixed UTF-8 string.
    pub fn put_str(&mut self, s: &str) {
        self.put_bytes(s.as_bytes());
    }
}

/// Bounds-checked little-endian binary reader over an immutable byte slice.
pub struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    /// Creates a reader positioned at offset `0` of `bytes`.
    pub const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    /// Returns the number of unread bytes remaining.
    pub const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    /// Verifies that all input bytes have been consumed, rejecting trailing garbage.
    pub fn finish(self) -> Result<(), &'static str> {
        if self.pos == self.bytes.len() {
            Ok(())
        } else {
            Err("trailing bytes in Windows snapshot blob")
        }
    }

    /// Reads an exact subslice of `len` bytes.
    pub fn take_slice(&mut self, len: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(len).ok_or("snapshot length overflow")?;
        if end > self.bytes.len() {
            return Err("truncated Windows snapshot blob");
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    /// Reads a fixed-size `[u8; N]` array.
    pub fn take_array<const N: usize>(&mut self) -> Result<[u8; N], &'static str> {
        let slice = self.take_slice(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    /// Reads one byte.
    pub fn take_u8(&mut self) -> Result<u8, &'static str> {
        Ok(self.take_array::<1>()?[0])
    }

    /// Reads a strict boolean (`0` or `1`).
    pub fn take_bool(&mut self) -> Result<bool, &'static str> {
        match self.take_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid boolean in Windows snapshot blob"),
        }
    }

    /// Reads a little-endian `u16`.
    pub fn take_u16(&mut self) -> Result<u16, &'static str> {
        Ok(u16::from_le_bytes(self.take_array::<2>()?))
    }

    /// Reads a little-endian `u32`.
    pub fn take_u32(&mut self) -> Result<u32, &'static str> {
        Ok(u32::from_le_bytes(self.take_array::<4>()?))
    }

    /// Reads a little-endian `u64`.
    pub fn take_u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(self.take_array::<8>()?))
    }

    /// Reads a `u32`-length-prefixed byte vector bounded by `max_len`.
    pub fn take_bytes(&mut self, max_len: usize) -> Result<Vec<u8>, &'static str> {
        let len = self.take_u32()? as usize;
        if len > max_len {
            return Err("Windows snapshot field exceeds maximum length");
        }
        Ok(self.take_slice(len)?.to_vec())
    }

    /// Reads a `u32`-length-prefixed UTF-8 string bounded by `max_len`.
    pub fn take_str(&mut self, max_len: usize) -> Result<String, &'static str> {
        let raw = self.take_bytes(max_len)?;
        String::from_utf8(raw).map_err(|_| "non-UTF8 string in Windows snapshot")
    }
}
