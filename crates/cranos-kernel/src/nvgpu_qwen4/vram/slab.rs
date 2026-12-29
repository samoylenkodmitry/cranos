use alloc::string::String;
use cranos_llm::Qwen4Mat;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    vram_slab_align_alloc, write_vram_slab_overflow_err_into,
};

pub(crate) struct VramSlab {
    pub(in super::super) base: u64,
    pub(in super::super) cur: u64,
    pub(in super::super) end: u64,
}

impl VramSlab {
    pub(crate) fn from_base(base: u64, size: u64) -> Self {
        Self {
            base,
            cur: base,
            end: base + size,
        }
    }

    pub(crate) fn alloc(&mut self, bytes: u64, align: u64) -> Result<u64, String> {
        match vram_slab_align_alloc(self.base, self.cur, self.end, bytes, align) {
            Ok((p, next)) => {
                self.cur = next;
                Ok(p)
            }
            Err((need, cap)) => {
                let mut err = String::with_capacity(64);
                write_vram_slab_overflow_err_into(&mut err, need, cap);
                Err(err)
            }
        }
    }
}

#[inline]
pub(crate) fn wr32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn wr64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub(crate) fn wrf32(buf: &mut [u8], off: usize, v: f32) {
    wr32(buf, off, v.to_bits());
}

pub(crate) fn dense_aligned(m: Qwen4Mat<'_>, want_q4: bool) -> u64 {
    let use_q4 = want_q4 && m.cols.is_multiple_of(128);
    let nb = ((m.rows as u64) * (m.cols as u64)) / 32;
    let qs = if use_q4 { nb * 16 } else { nb * 32 };
    ((qs + 255) & !255) + ((nb * 2 + 255) & !255)
}

pub(in super::super) fn bf16_aligned(m: Qwen4Mat<'_>) -> u64 {
    ((m.rows as u64) * (m.cols as u64) * 2 + 255) & !255
}

pub(in super::super) fn bf16_slice_aligned(n: usize) -> u64 {
    ((n as u64) * 2 + 255) & !255
}

pub(crate) fn f32_aligned(n: usize) -> u64 {
    ((n as u64) * 4 + 255) & !255
}
