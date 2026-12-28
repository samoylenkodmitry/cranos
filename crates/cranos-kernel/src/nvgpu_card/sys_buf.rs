use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::{Ordering, fence};

use cranos_runtime::card_queue::SharedMemory;

use crate::nvgpu::flush_dma_pub;
use crate::nvgpu_exec::QmdV203;

/// GPU-visible coherent sysmem buffer abstracting native contiguous RAM vs discontiguous
/// GPU-service [`SharedMemory`]. Every shared access enters [`SharedMemory::enter`].
#[derive(Clone)]
pub struct GpuSysBuf {
    gpu_va: u64,
    len: usize,
    backing: GpuSysBacking,
}

#[derive(Clone)]
enum GpuSysBacking {
    Native {
        cpu_pa: u64,
    },
    Shared {
        mem: Arc<SharedMemory>,
        base_off: usize,
    },
}

impl GpuSysBuf {
    pub fn from_native(gpu_va: u64, cpu_pa: u64, len: usize) -> Self {
        Self {
            gpu_va,
            len,
            backing: GpuSysBacking::Native { cpu_pa },
        }
    }

    pub fn from_shared(gpu_va: u64, mem: Arc<SharedMemory>, base_off: usize, len: usize) -> Self {
        Self {
            gpu_va,
            len,
            backing: GpuSysBacking::Shared { mem, base_off },
        }
    }

    #[inline]
    pub fn gpu_va(&self) -> u64 {
        self.gpu_va
    }

    /// Returns a zero-copy sub-view within this buffer.
    pub fn slice(&self, off: usize, len: usize) -> Self {
        assert!(
            off.checked_add(len).is_some_and(|e| e <= self.len),
            "GpuSysBuf slice out of bounds"
        );
        let backing = match &self.backing {
            GpuSysBacking::Native { cpu_pa } => GpuSysBacking::Native {
                cpu_pa: cpu_pa + off as u64,
            },
            GpuSysBacking::Shared { mem, base_off } => GpuSysBacking::Shared {
                mem: mem.clone(),
                base_off: base_off + off,
            },
        };
        Self {
            gpu_va: self.gpu_va + off as u64,
            len,
            backing,
        }
    }

    pub fn write_bytes(&self, off: usize, data: &[u8]) -> Result<(), String> {
        if off.checked_add(data.len()).is_none_or(|e| e > self.len) {
            return Err(String::from("GpuSysBuf::write_bytes out of bounds"));
        }
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        (*cpu_pa + off as u64) as *mut u8,
                        data.len(),
                    );
                }
                Ok(())
            }
            GpuSysBacking::Shared { mem, base_off } => {
                let used = mem
                    .enter()
                    .ok_or_else(|| String::from("shared card memory gone"))?;
                if !used.write_bytes(base_off + off, data) {
                    return Err(String::from("shared card memory write out of bounds"));
                }
                Ok(())
            }
        }
    }

    pub fn read_bytes(&self, off: usize, out: &mut [u8]) -> Result<(), String> {
        if off.checked_add(out.len()).is_none_or(|e| e > self.len) {
            return Err(String::from("GpuSysBuf::read_bytes out of bounds"));
        }
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                fence(Ordering::Acquire);
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        (*cpu_pa + off as u64) as *const u8,
                        out.as_mut_ptr(),
                        out.len(),
                    );
                }
                Ok(())
            }
            GpuSysBacking::Shared { mem, base_off } => {
                let used = mem
                    .enter()
                    .ok_or_else(|| String::from("shared card memory gone"))?;
                if !used.read_bytes(base_off + off, out) {
                    return Err(String::from("shared card memory read out of bounds"));
                }
                Ok(())
            }
        }
    }

    pub fn write_u32(&self, off: usize, val: u32) -> Result<(), String> {
        self.write_bytes(off, &val.to_le_bytes())
    }

    pub fn read_u32(&self, off: usize) -> Result<u32, String> {
        let mut b = [0u8; 4];
        self.read_bytes(off, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    pub fn write_u64(&self, off: usize, val: u64) -> Result<(), String> {
        self.write_bytes(off, &val.to_le_bytes())
    }

    pub fn read_u64(&self, off: usize) -> Result<u64, String> {
        let mut b = [0u8; 8];
        self.read_bytes(off, &mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    pub fn write_f32_slice(&self, off: usize, src: &[f32]) -> Result<(), String> {
        let bytes = unsafe {
            core::slice::from_raw_parts(src.as_ptr() as *const u8, core::mem::size_of_val(src))
        };
        self.write_bytes(off, bytes)
    }

    pub fn read_f32_slice(&self, off: usize, dst: &mut [f32]) -> Result<(), String> {
        let bytes = unsafe {
            core::slice::from_raw_parts_mut(
                dst.as_mut_ptr() as *mut u8,
                core::mem::size_of_val(dst),
            )
        };
        self.read_bytes(off, bytes)
    }

    pub fn zero(&self, off: usize, len: usize) -> Result<(), String> {
        if off.checked_add(len).is_none_or(|e| e > self.len) {
            return Err(String::from("GpuSysBuf::zero out of bounds"));
        }
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                unsafe {
                    core::ptr::write_bytes((*cpu_pa + off as u64) as *mut u8, 0, len);
                }
                Ok(())
            }
            GpuSysBacking::Shared { mem, base_off } => {
                let used = mem
                    .enter()
                    .ok_or_else(|| String::from("shared card memory gone"))?;
                if !used.zero_bytes(base_off + off, len) {
                    return Err(String::from("shared card memory zero out of bounds"));
                }
                Ok(())
            }
        }
    }

    pub fn flush(&self, off: usize, len: usize) {
        match &self.backing {
            GpuSysBacking::Native { cpu_pa } => {
                flush_dma_pub(*cpu_pa + off as u64, len);
            }
            GpuSysBacking::Shared { .. } => {
                // Shared pages are mapped COHERENCY_CACHED with PCIe cache snooping enabled.
                fence(Ordering::SeqCst);
            }
        }
    }

    pub fn patch_qmd(&self, off: usize, f: impl FnOnce(&mut QmdV203)) -> Result<(), String> {
        let mut q = QmdV203::zeroed();
        self.read_bytes(off, &mut q.bytes)?;
        f(&mut q);
        self.write_bytes(off, &q.bytes)?;
        self.flush(off, 256);
        Ok(())
    }
}
