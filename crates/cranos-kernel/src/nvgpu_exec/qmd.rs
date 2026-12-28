use crate::nvgpu_kernels::NvKernelBlob;

use super::mmu::{LOCAL_MEM_WINDOW, SHARED_MEM_WINDOW, align_up, wr32_le, wr64_le};

/// Official Turing `NVC5C0_QMDV02_03` 256-byte Queue Meta Data builder (`clc5c0qmd.h`).
#[derive(Clone, Copy)]
pub struct QmdV203 {
    pub bytes: [u8; 256],
}

impl QmdV203 {
    pub const fn zeroed() -> Self {
        Self { bytes: [0u8; 256] }
    }

    /// Sets multi-word bitfield `MW(hi:lo)` (inclusive bit indices in 0..2048).
    #[inline]
    pub fn set_bits(&mut self, hi: usize, lo: usize, val: u64) {
        let width = hi - lo + 1;
        let mut v = if width >= 64 {
            val
        } else {
            val & ((1u64 << width) - 1)
        };
        let mut bit = lo;
        let mut rem = width;
        while rem > 0 {
            let byte_idx = bit / 8;
            let bit_off = bit % 8;
            let take = rem.min(8 - bit_off);
            let mask = (((1u16 << take) - 1) << bit_off) as u8;
            self.bytes[byte_idx] = (self.bytes[byte_idx] & !mask) | (((v as u8) << bit_off) & mask);
            v >>= take;
            bit += take;
            rem -= take;
        }
    }

    /// Initializes a Turing `sm_75` QMD pointing at `prog_va` and `cbuf0_va`.
    pub fn build_kernel(
        kern: &NvKernelBlob,
        prog_va: u64,
        cbuf0_va: u64,
        grid_x: u32,
        block_x: u32,
    ) -> Self {
        let mut q = Self::zeroed();
        let shmem_aligned = align_up(0x400 + (kern.shmem as u64), 256);
        let smem_cfg: u64 = if shmem_aligned <= 32 * 1024 {
            0x09
        } else {
            0x11
        }; // Turing 32K / 64K
        let cbuf0_sz_shifted4 = align_up((kern.cbuf0_size as u64).max(0x180), 256) >> 4;
        let prefetch_sz = (align_up(kern.code.len() as u64, 256) >> 8).min(0x1FF);

        q.set_bits(133, 128, 0x3F); // QMD_GROUP_ID
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE
        q.set_bits(189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(287, 256, (prog_va >> 8) & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        q.set_bits(366, 366, 1); // RELEASE_MEMBAR_TYPE = FE_SYSMEMBAR
        q.set_bits(369, 368, 3); // CWD_MEMBAR_TYPE = L1_MEMBAR (L2/VRAM only; tail sets L1_SYSMEMBAR)
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX
        q.set_bits(415, 384, grid_x as u64); // CTA_RASTER_WIDTH
        q.set_bits(431, 416, 1); // CTA_RASTER_HEIGHT
        q.set_bits(463, 448, 1); // CTA_RASTER_DEPTH
        q.set_bits(561, 544, shmem_aligned); // SHARED_MEMORY_SIZE
        q.set_bits(568, 562, smem_cfg); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(575, 569, 0x11); // MAX_SM_CONFIG_SHARED_MEM_SIZE (64 KiB on Turing)
        q.set_bits(579, 576, 3); // QMD_VERSION = 3 (02_03)
        q.set_bits(583, 580, 2); // QMD_MAJOR_VERSION = 2
        q.set_bits(607, 592, block_x as u64); // CTA_THREAD_DIMENSION0
        q.set_bits(623, 608, 1); // CTA_THREAD_DIMENSION1
        q.set_bits(639, 624, 1); // CTA_THREAD_DIMENSION2
        q.set_bits(640, 640, 1); // CONSTANT_BUFFER_VALID(0)
        q.set_bits(656, 648, kern.nregs as u64); // REGISTER_COUNT_V
        q.set_bits(663, 657, smem_cfg); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(959, 955, 1); // BARRIER_COUNT = 1
        q.set_bits(983, 960, 0x240); // SHADER_LOCAL_MEMORY_HIGH_SIZE
        q.set_bits(991, 984, (kern.nregs as u64).min(255)); // REGISTER_COUNT
        q.set_bits(1000, 992, (prog_va >> 40) & 0x1FF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
        q.set_bits(1009, 1001, prefetch_sz); // PROGRAM_PREFETCH_SIZE
        q.set_bits(1023, 1016, 0x75); // SASS_VERSION = sm_75
        // Constant buffer 0 (i = 0)
        q.set_bits(1055, 1024, cbuf0_va & 0xFFFF_FFFF); // CONSTANT_BUFFER_ADDR_LOWER(0)
        q.set_bits(1072, 1056, (cbuf0_va >> 32) & 0x1_FFFF); // CONSTANT_BUFFER_ADDR_UPPER(0)
        q.set_bits(1074, 1074, 1); // CONSTANT_BUFFER_INVALIDATE(0)
        q.set_bits(1087, 1075, cbuf0_sz_shifted4); // CONSTANT_BUFFER_SIZE_SHIFTED4(0)
        // Program entry VA
        q.set_bits(1567, 1536, prog_va & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER
        q.set_bits(1584, 1568, (prog_va >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER
        q
    }

    pub fn set_dependent(&mut self, next_qmd_va: u64) {
        self.set_bits(141, 141, 1); // DEPENDENT_QMD_SCHEDULE_ENABLE
        self.set_bits(142, 142, 1); // DEPENDENT_QMD_TYPE = GRID
        self.set_bits(511, 480, (next_qmd_va >> 8) & 0xFFFF_FFFF); // DEPENDENT_QMD_POINTER
    }

    pub fn clear_dependent(&mut self) {
        self.set_bits(141, 141, 0);
        self.set_bits(511, 480, 0);
    }

    pub fn set_release0(&mut self, sem_va: u64, payload: u32) {
        self.set_bits(138, 138, 1); // SEMAPHORE_RELEASE_ENABLE0
        self.set_bits(369, 368, 1); // CWD_MEMBAR_TYPE = L1_SYSMEMBAR before host semaphore release
        self.set_bits(767, 736, sem_va & 0xFFFF_FFFF);
        self.set_bits(775, 768, (sem_va >> 32) & 0xFF);
        self.set_bits(799, 799, 1); // ONE_WORD
        self.set_bits(831, 800, payload as u64);
    }

    pub fn set_release1_timestamp(&mut self, rec_va: u64, tag: u32) {
        self.set_bits(139, 139, 1); // SEMAPHORE_RELEASE_ENABLE1
        self.set_bits(863, 832, rec_va & 0xFFFF_FFFF); // RELEASE1_ADDRESS_LOWER
        self.set_bits(871, 864, (rec_va >> 32) & 0xFF); // RELEASE1_ADDRESS_UPPER
        self.set_bits(895, 895, 0); // FOUR_WORDS: [tag: u32, 0: u32, gpu_ts_ns: u64]
        self.set_bits(927, 896, tag as u64); // RELEASE1_PAYLOAD
    }

    pub fn clear_release0(&mut self) {
        self.set_bits(138, 138, 0);
        self.set_bits(369, 368, 3); // CWD_MEMBAR_TYPE = L1_MEMBAR for interior chained QMD
    }
}

/// Initializes standard `sm_75` driver header words in `cbuf0[0..0x160]`.
pub fn init_cbuf0_header(cbuf: &mut [u8], grid_x: u32, block_x: u32) {
    cbuf.fill(0);
    wr32_le(cbuf, 0x00, block_x); // %ntid.x
    wr32_le(cbuf, 0x04, 1); // %ntid.y
    wr32_le(cbuf, 0x08, 1); // %ntid.z
    wr32_le(cbuf, 0x0C, grid_x); // %nctaid.x
    wr32_le(cbuf, 0x10, 1); // %nctaid.y
    wr32_le(cbuf, 0x14, 1); // %nctaid.z
    wr64_le(cbuf, 0x18, SHARED_MEM_WINDOW); // words 6..7
    wr64_le(cbuf, 0x20, LOCAL_MEM_WINDOW); // words 8..9
    wr64_le(cbuf, 0x28, 0x00FF_FDC0); // words 10..11
}
