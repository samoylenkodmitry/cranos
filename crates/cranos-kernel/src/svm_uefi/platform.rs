use crate::live_window;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::EFER_LMA;
use crate::svm::GuestRegs;
use crate::svm::SAVE_CR0;
use crate::svm::SAVE_CR3;
use crate::svm::SAVE_CR4;
use crate::svm::SAVE_EFER;
use crate::svm::SAVE_RAX;
use crate::svm::SAVE_RFLAGS;
use crate::svm::SAVE_RSP;
use crate::svm::rd_u64;
use crate::win_agent_host::WinAgentTelemetry;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_acpi::ACPI_RESET_PORT;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::next_page_chunk_len;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::write_hex_lower_bytes_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::NvmePciSummaryFields;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::join_lines_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::sync_string_vec_in_place;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_cow_full_error_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_nvme_pci_summary_into;
use cranos_runtime::kernel_svm_smp_uefi_hotpath::write_utf8_lossy_tail_into;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_fs_read_err;
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::npt_plan::NptMemoryType;
use cranos_runtime::npt_plan::NptPageSize;
use cranos_runtime::npt_plan::NptSpan;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::surface::Binding;
use cranos_runtime::uefi_mmio::UefiMmioBus;
use cranos_runtime::uefi_mmio::UefiMmioOp;
use cranos_runtime::virtual_nvme::CowReject;
use cranos_runtime::virtual_nvme::CowRejectReason;
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::virtual_nvme::VirtualNvme;
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::win_lifecycle::ActiveWindowsBacking;
use cranos_runtime::win_lifecycle::TempDiskContainer;
use cranos_runtime::win_lifecycle::TempDiskOverlayId;
use cranos_runtime::win_lifecycle::TempDiskUsage;
use cranos_runtime::win_platform::BOCHS_FB_SIZE;
use cranos_runtime::win_platform::BochsFbBuffer;
use cranos_runtime::win_platform::BochsVbe;
use cranos_runtime::win_platform::Ps2Controller;
use cranos_runtime::win_platform::WarmResetSource;
use cranos_runtime::win_snapshot::BinReader;
use cranos_runtime::win_snapshot::BinWriter;

use super::api::*;
use super::disks::*;

pub(super) struct LegacyPcState {
    pub(super) pic_imr_master: u8,
    pub(super) pic_imr_slave: u8,
    pub(super) port61: u8,
    pub(super) a20_port92: u8,
    pub(super) cf9: u8,
    pub(super) pending_reset: Option<WarmResetSource>,
    pub(super) pit_latch: [u16; 3],
    pub(super) pit_toggle: [bool; 3],
    pub(super) ps2: Ps2Controller,
    pub(super) vga_misc: u8,
    pub(super) vga_seq_idx: u8,
    pub(super) vga_crtc_idx: u8,
    pub(super) vga_attr_flip: bool,
}

impl LegacyPcState {
    pub(super) fn new() -> Self {
        Self {
            pic_imr_master: 0xFF,
            pic_imr_slave: 0xFF,
            port61: 0x00,
            a20_port92: 0x02, // A20 enabled
            cf9: 0x00,
            pending_reset: None,
            pit_latch: [0xFFFF; 3],
            pit_toggle: [false; 3],
            ps2: Ps2Controller::new(),
            vga_misc: 0x67,
            vga_seq_idx: 0,
            vga_crtc_idx: 0,
            vga_attr_flip: false,
        }
    }

    pub(super) fn save(&self, out: &mut BinWriter) {
        out.put_raw(&[
            self.pic_imr_master,
            self.pic_imr_slave,
            self.port61,
            self.a20_port92,
            self.cf9,
        ]);
        out.put_raw(&[self.vga_misc, self.vga_seq_idx, self.vga_crtc_idx]);
        out.put_bool(self.vga_attr_flip);
        for (latch, toggle) in self.pit_latch.into_iter().zip(self.pit_toggle) {
            out.put_u16(latch);
            out.put_bool(toggle);
        }
    }

    pub(super) fn load(&mut self, from: &mut BinReader<'_>) -> Result<(), &'static str> {
        [
            self.pic_imr_master,
            self.pic_imr_slave,
            self.port61,
            self.a20_port92,
            self.cf9,
        ] = from.take_array()?;
        [self.vga_misc, self.vga_seq_idx, self.vga_crtc_idx] = from.take_array()?;
        self.vga_attr_flip = from.take_bool()?;
        for (latch, toggle) in self.pit_latch.iter_mut().zip(&mut self.pit_toggle) {
            *latch = from.take_u16()?;
            *toggle = from.take_bool()?;
        }
        Ok(())
    }

    pub(super) fn has_reset_request(&self) -> bool {
        self.pending_reset.is_some()
    }

    pub(super) fn take_reset_request(&mut self) -> Option<WarmResetSource> {
        self.pending_reset.take()
    }

    pub(super) fn read_port(&mut self, port: u16, now_ns: u64) -> u8 {
        match port {
            0x0021 => self.pic_imr_master,
            0x00A1 => self.pic_imr_slave,
            0x0040..=0x0042 => {
                let ch = (port - 0x40) as usize;
                // 1.193182 MHz PIT down-counter
                let ticks = ((u128::from(now_ns) * 1_193_182) / 1_000_000_000) as u16;
                let val = 0xFFFFu16.wrapping_sub(ticks);
                self.pit_toggle[ch] = !self.pit_toggle[ch];
                if self.pit_toggle[ch] {
                    (val & 0xFF) as u8
                } else {
                    (val >> 8) as u8
                }
            }
            0x0060 => self.ps2.read_data(),
            0x0061 => {
                // Bit 4 toggles every ~15.085 us (DRAM refresh); Bit 5 = PIT ch2 output.
                let toggle = ((now_ns / 15_085) & 1) as u8;
                (self.port61 & 0x0F) | (toggle << 4) | (1 << 5)
            }
            0x0064 => self.ps2.read_status(),
            0x0092 => self.a20_port92,
            p if p == ACPI_RESET_PORT => self.cf9,
            0x03CC => self.vga_misc,
            0x03DA => {
                self.vga_attr_flip = false;
                // Toggle retrace bits so VGA/OVMF waits never spin forever.
                if ((now_ns / 8_000_000) & 1) == 0 {
                    0x09
                } else {
                    0x00
                }
            }
            _ => 0x00,
        }
    }

    pub(super) fn write_port(&mut self, port: u16, val: u8) {
        match port {
            0x0021 => self.pic_imr_master = val,
            0x00A1 => self.pic_imr_slave = val,
            0x0040..=0x0042 => {
                let ch = (port - 0x40) as usize;
                self.pit_latch[ch] = u16::from(val);
            }
            0x0043 => {
                let ch = ((val >> 6) & 3) as usize;
                if ch < 3 {
                    self.pit_toggle[ch] = false;
                }
            }
            0x0060 => self.ps2.write_data(val),
            0x0061 => self.port61 = val & 0x0F,
            0x0064 => {
                self.ps2.write_cmd(val);
                if self.ps2.take_reset_request() {
                    self.pending_reset = Some(WarmResetSource::Ps2Fe);
                }
            }
            0x0092 => {
                let rising_reset = (self.a20_port92 & 0x01) == 0 && (val & 0x01) != 0;
                self.a20_port92 = val | 0x02;
                if rising_reset {
                    self.pending_reset = Some(WarmResetSource::Port92);
                }
            }
            p if p == ACPI_RESET_PORT => {
                let v = val & 0x0E;
                self.cf9 = v;
                if (v & 0x04) != 0 {
                    self.pending_reset = Some(WarmResetSource::PciCf9);
                }
            }
            0x03C2 => self.vga_misc = val,
            0x03C4 => self.vga_seq_idx = val,
            0x03D4 => self.vga_crtc_idx = val,
            _ => {}
        }
    }
}

pub(super) struct ShadowMtrrs {
    pub(super) def_type: u64,
    pub(super) var_base: [u64; 8],
    pub(super) var_mask: [u64; 8],
    pub(super) fixed: [u64; 11],
}

impl ShadowMtrrs {
    pub(super) fn new() -> Self {
        Self {
            def_type: 0xC06, // MTRR enabled + fixed enabled + default WB
            var_base: [0; 8],
            var_mask: [0; 8],
            fixed: [0x0606_0606_0606_0606; 11],
        }
    }

    pub(super) fn save(&self, out: &mut BinWriter) {
        let ranges = self
            .var_base
            .iter()
            .chain(&self.var_mask)
            .chain(&self.fixed);
        for &value in core::iter::once(&self.def_type).chain(ranges) {
            out.put_u64(value);
        }
    }

    pub(super) fn load(&mut self, from: &mut BinReader<'_>) -> Result<(), &'static str> {
        let ranges = self
            .var_base
            .iter_mut()
            .chain(&mut self.var_mask)
            .chain(&mut self.fixed);
        for value in core::iter::once(&mut self.def_type).chain(ranges) {
            *value = from.take_u64()?;
        }
        Ok(())
    }

    pub(super) fn fixed_idx(msr: u32) -> Option<usize> {
        match msr {
            0x250 => Some(0),
            0x258 => Some(1),
            0x259 => Some(2),
            0x268..=0x26F => Some(3 + (msr - 0x268) as usize),
            _ => None,
        }
    }

    pub(super) fn read(&self, msr: u32) -> Option<u64> {
        match msr {
            0x00FE => Some(0x0508), // 8 variable MTRRs, fixed supported, WC supported
            0x02FF => Some(self.def_type),
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                if (msr & 1) == 0 {
                    Some(self.var_base[idx])
                } else {
                    Some(self.var_mask[idx])
                }
            }
            _ => Self::fixed_idx(msr).map(|i| self.fixed[i]),
        }
    }

    pub(super) fn write(&mut self, msr: u32, val: u64) -> bool {
        match msr {
            0x02FF => {
                self.def_type = val;
                true
            }
            0x0200..=0x020F => {
                let idx = ((msr - 0x0200) / 2) as usize;
                if (msr & 1) == 0 {
                    self.var_base[idx] = val;
                } else {
                    self.var_mask[idx] = val;
                }
                true
            }
            _ => {
                if let Some(i) = Self::fixed_idx(msr) {
                    self.fixed[i] = val;
                    true
                } else {
                    false
                }
            }
        }
    }
}

pub(super) unsafe fn read_phys_u8(
    mem: &GuestMemTable,
    flash_gpa: u64,
    flash_frames: &[u64],
    gpa: u64,
) -> Option<u8> {
    let flash_len = (flash_frames.len() as u64) * PAGE_2M;
    if gpa >= flash_gpa && gpa < flash_gpa + flash_len {
        let off = (gpa - flash_gpa) as usize;
        let hpa = flash_frames[off >> 21] + ((off as u64) & (PAGE_2M - 1));
        return Some(unsafe { core::ptr::read_volatile(hpa as *const u8) });
    }
    unsafe { mem.read_u8(gpa) }
}

pub(super) unsafe fn translate_any_mode(
    mem: &GuestMemTable,
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    gva: u64,
) -> Option<u64> {
    if (cr0 & 0x8000_0000) == 0 {
        return Some(gva & 0xFFFF_FFFF);
    }
    if (efer & EFER_LMA) != 0 {
        return unsafe { crate::svm_mmio::translate_gva(mem, cr3, gva) };
    }
    let va32 = gva & 0xFFFF_FFFF;
    if (cr4 & (1 << 5)) != 0 {
        // 32-bit PAE
        const ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;
        let pdpt = cr3 & 0xFFFF_FFE0;
        let e3 = unsafe { mem.read_u64(pdpt + ((va32 >> 30) & 3) * 8)? };
        if (e3 & 1) == 0 {
            return None;
        }
        let e2 = unsafe { mem.read_u64((e3 & ADDR_MASK) + ((va32 >> 21) & 0x1FF) * 8)? };
        if (e2 & 1) == 0 {
            return None;
        }
        if (e2 & (1 << 7)) != 0 {
            return Some((e2 & 0x000F_FFFF_FFE0_0000) | (va32 & 0x001F_FFFF));
        }
        let e1 = unsafe { mem.read_u64((e2 & ADDR_MASK) + ((va32 >> 12) & 0x1FF) * 8)? };
        if (e1 & 1) == 0 {
            return None;
        }
        Some((e1 & ADDR_MASK) | (va32 & 0xFFF))
    } else {
        // Legacy 32-bit 2-level paging
        let pd = cr3 & 0xFFFF_F000;
        let pde = unsafe { mem.read_u32(pd + ((va32 >> 22) & 0x3FF) * 4)? } as u64;
        if (pde & 1) == 0 {
            return None;
        }
        if (pde & (1 << 7)) != 0 {
            return Some((pde & 0xFFC0_0000) | (va32 & 0x003F_FFFF));
        }
        let pte = unsafe { mem.read_u32((pde & 0xFFFF_F000) + ((va32 >> 12) & 0x3FF) * 4)? } as u64;
        if (pte & 1) == 0 {
            return None;
        }
        Some((pte & 0xFFFF_F000) | (va32 & 0xFFF))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn fetch_uefi_insn(
    mem: &GuestMemTable,
    flash_gpa: u64,
    flash_frames: &[u64],
    cr0: u64,
    cr3: u64,
    cr4: u64,
    efer: u64,
    cs_base: u64,
    rip: u64,
) -> Option<[u8; 15]> {
    let linear = if (efer & EFER_LMA) != 0 {
        rip
    } else {
        cs_base.wrapping_add(rip)
    };
    let flash_len = (flash_frames.len() as u64) * PAGE_2M;
    let mut buf = [0u8; 15];
    let mut copied = 0usize;
    while copied < 15 {
        let va = linear.wrapping_add(copied as u64);
        let Some(gpa) = (unsafe { translate_any_mode(mem, cr0, cr3, cr4, efer, va) }) else {
            if copied > 0 {
                break;
            }
            return None;
        };
        let page_rem = (4096 - (va & 0xFFF) as usize).min(15 - copied);
        if gpa >= flash_gpa && gpa < flash_gpa + flash_len {
            let mut flash_pos = 0usize;
            while flash_pos < page_rem {
                let cur_gpa = gpa + flash_pos as u64;
                if cur_gpa >= flash_gpa + flash_len {
                    if copied + flash_pos > 0 {
                        return Some(buf);
                    }
                    return None;
                }
                let off = (cur_gpa - flash_gpa) as usize;
                let frame_rem =
                    (PAGE_2M as usize - (off & (PAGE_2M as usize - 1))).min(page_rem - flash_pos);
                let hpa = flash_frames[off >> 21] + ((off as u64) & (PAGE_2M - 1));
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        hpa as *const u8,
                        buf[copied + flash_pos..].as_mut_ptr(),
                        frame_rem,
                    );
                }
                flash_pos += frame_rem;
            }
        } else if !unsafe { mem.read_bytes(gpa, &mut buf[copied..copied + page_rem]) } {
            if copied > 0 {
                break;
            }
            return None;
        }
        copied += page_rem;
    }
    Some(buf)
}

pub(super) fn regs_to_array(rax: u64, rsp: u64, r: &GuestRegs) -> [u64; 16] {
    [
        rax, r.rcx, r.rdx, r.rbx, rsp, r.rbp, r.rsi, r.rdi, r.r8, r.r9, r.r10, r.r11, r.r12, r.r13,
        r.r14, r.r15,
    ]
}

pub(super) fn array_to_regs(gprs: &[u64; 16], rax: &mut u64, rsp: &mut u64, r: &mut GuestRegs) {
    *rax = gprs[0];
    r.rcx = gprs[1];
    r.rdx = gprs[2];
    r.rbx = gprs[3];
    *rsp = gprs[4];
    r.rbp = gprs[5];
    r.rsi = gprs[6];
    r.rdi = gprs[7];
    r.r8 = gprs[8];
    r.r9 = gprs[9];
    r.r10 = gprs[10];
    r.r11 = gprs[11];
    r.r12 = gprs[12];
    r.r13 = gprs[13];
    r.r14 = gprs[14];
    r.r15 = gprs[15];
}

pub(super) struct SvmUefiMmioBus<'a, F> {
    pub(super) npt: &'a mut NptTable,
    pub(super) guest_mem: &'a GuestMemTable,
    pub(super) vm_id: SparseVmId,
    pub(super) cr0: u64,
    pub(super) cr3: u64,
    pub(super) cr4: u64,
    pub(super) efer: u64,
    pub(super) ram_tlb_flush: bool,
    pub(super) mmio_fn: F,
}

impl<F> UefiMmioBus for SvmUefiMmioBus<'_, F>
where
    F: FnMut(UefiMmioOp, &mut NptTable) -> Option<u64>,
{
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        (self.mmio_fn)(op, self.npt)
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        unsafe { translate_any_mode(self.guest_mem, self.cr0, self.cr3, self.cr4, self.efer, gva) }
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut off = 0usize;
        while off < dst.len() {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(dst.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let mem = SharedNvmeMem {
                npt: self.npt,
                mem: self.guest_mem,
                vm_id: self.vm_id,
            };
            if !mem.read_gpa(pa, &mut dst[off..off + chunk]) {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut off = 0usize;
        while off < len {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(len - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            if self.guest_mem.layout().gpa_to_offset(pa, chunk).is_none() {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        // Two-phase atomic page-straddling write: translate and ensure every spanned page is
        // backed in NPT before writing any byte to guest RAM.
        let mut segs: [(u64, usize, usize); 2] = [(0, 0, 0); 2];
        let mut n_segs = 0usize;
        let mut off = 0usize;
        while off < src.len() {
            if n_segs >= segs.len() {
                return false;
            }
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096usize - ((cur_va as usize) & 0xFFF)).min(src.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            if self.guest_mem.layout().gpa_to_offset(pa, chunk).is_none() {
                return false;
            }
            if self
                .npt
                .ensure_ram_range_writable_with(
                    pa,
                    chunk,
                    || mem::alloc_sparse_guest_frame(self.vm_id),
                    || {},
                )
                .is_err()
            {
                return false;
            }
            segs[n_segs] = (pa, off, chunk);
            n_segs += 1;
            off += chunk;
        }
        for &(pa, seg_off, chunk) in &segs[..n_segs] {
            if !unsafe {
                self.guest_mem
                    .write_bytes(pa, &src[seg_off..seg_off + chunk])
            } {
                return false;
            }
        }
        self.ram_tlb_flush = true;
        true
    }
}

pub(super) fn push_capped_log(buf: &mut Vec<u8>, byte: u8) {
    if buf.len() >= MAX_DEBUG_LOG_BYTES {
        let drop_n = MAX_DEBUG_LOG_BYTES / 4;
        buf.drain(..drop_n);
    }
    buf.push(byte);
}

pub(super) fn tail_string(bytes: &[u8], max_chars: usize) -> String {
    let mut out = String::with_capacity(bytes.len().min(max_chars));
    write_utf8_lossy_tail_into(&mut out, bytes, max_chars);
    out
}

pub(super) struct LoadedFirmware {
    pub(super) bytes: alloc::sync::Arc<Vec<u8>>,
    pub(super) sha256: [u8; 32],
}

struct CachedFirmware {
    path: String,
    stamp: String,
    bytes: alloc::sync::Arc<Vec<u8>>,
    sha256: [u8; 32],
}

static FIRMWARE_CACHE: crate::sync::SpinMutex<Option<CachedFirmware>> =
    crate::sync::SpinMutex::new(None);

pub(super) fn read_firmware(path: &str) -> Result<LoadedFirmware, String> {
    let esp_path = path
        .strip_prefix("esp:")
        .or_else(|| path.strip_prefix("esp0:"));
    if esp_path.is_some() || !path.contains(':') {
        let bytes = crate::fat32::read_file(esp_path.unwrap_or(path), MAX_OVMF_BYTES)
            .map_err(|e| format_fs_read_err("fat32", path, e))?;
        let sha256 = cranos_runtime::win_snapshot::sha256_bytes(&bytes);
        return Ok(LoadedFirmware {
            bytes: alloc::sync::Arc::new(bytes),
            sha256,
        });
    }
    let stamp = crate::ext4::OpenFile::open(path)
        .and_then(|file| file.stamp())
        .ok();
    if let Some(ref current_stamp) = stamp
        && let Some(cached) = FIRMWARE_CACHE.lock().as_ref()
        && cached.path == path
        && cached.stamp == *current_stamp
    {
        return Ok(LoadedFirmware {
            bytes: alloc::sync::Arc::clone(&cached.bytes),
            sha256: cached.sha256,
        });
    }
    let raw = crate::ext4::read_file_all(path, MAX_OVMF_BYTES)
        .map_err(|e| format_fs_read_err("ext4", path, &e))?;
    let sha256 = cranos_runtime::win_snapshot::sha256_bytes(&raw);
    let bytes = alloc::sync::Arc::new(raw);
    if let Some(stamp) = stamp {
        *FIRMWARE_CACHE.lock() = Some(CachedFirmware {
            path: String::from(path),
            stamp,
            bytes: alloc::sync::Arc::clone(&bytes),
            sha256,
        });
    }
    Ok(LoadedFirmware { bytes, sha256 })
}

pub(super) fn remap_bochs_fb(
    npt: &mut NptTable,
    old_gpa: u64,
    new_gpa: u64,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
) -> Result<(), String> {
    if new_gpa == old_gpa || !new_gpa.is_multiple_of(PAGE_2M) {
        return Ok(());
    }
    let mut diff = NptDiff::default();
    if old_gpa != 0 {
        diff.unmap_guest_ranges
            .push(old_gpa..old_gpa + BOCHS_FB_SIZE);
    }
    diff.map_spans.reserve(BOCHS_FB_FRAMES);
    for (i, &hpa) in fb_frames.iter().enumerate() {
        diff.map_spans.push(NptSpan {
            guest_gpa: new_gpa + (i as u64) * PAGE_2M,
            host_hpa: hpa,
            page_size: NptPageSize::Page2M,
            page_count: 1,
            memory_type: NptMemoryType::WriteBack,
            writable: true,
        });
    }
    npt.apply_diff(&diff, || {})
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FbBlitOutcome {
    Disabled,
    Unchanged,
    Rejected,
    Presented,
}

pub(super) fn blit_bochs_fb_to_window(
    id: cranos_runtime::surface::Binding,
    vbe: &BochsVbe,
    fb_frames: &[u64; BOCHS_FB_FRAMES],
    fb_buf: &mut BochsFbBuffer,
    publish_buf: &mut Vec<u8>,
    now_ns: u64,
    force_publish: bool,
) -> FbBlitOutcome {
    let Some((w, h, changed)) = fb_buf.update(vbe, |src_off, dst_row| {
        let mut copied = 0usize;
        while copied < dst_row.len() {
            let cur = src_off + copied;
            let frame_idx = cur >> 21;
            let frame_off = cur & ((PAGE_2M as usize) - 1);
            let take = (dst_row.len() - copied).min((PAGE_2M as usize) - frame_off);
            let src_ptr = (fb_frames[frame_idx] + frame_off as u64) as *const u8;
            unsafe {
                core::ptr::copy_nonoverlapping(src_ptr, dst_row[copied..].as_mut_ptr(), take);
            }
            copied += take;
        }
    }) else {
        return FbBlitOutcome::Disabled;
    };
    if !changed && !force_publish {
        return FbBlitOutcome::Unchanged;
    }
    // `publish_cpu_xrgb` swaps `publish_buf` with live_window's recycled slot buffer, so keep
    // `fb_buf`'s exact diff baseline untouched and copy only when a frame actually publishes.
    publish_buf.clear();
    publish_buf.extend_from_slice(fb_buf.rgba());
    if live_window::publish_cpu_xrgb(id, w, h, publish_buf, now_ns) {
        FbBlitOutcome::Presented
    } else {
        fb_buf.invalidate();
        FbBlitOutcome::Rejected
    }
}

pub(super) fn write_nvme_pci_summary(out: &mut String, pci: &VirtualPciBus, nvme: &VirtualNvme) {
    let s = pci.nvme_pci_state();
    out.clear();
    write_nvme_pci_summary_into(
        out,
        &NvmePciSummaryFields {
            command: s.command,
            bar0: s.bar0,
            bar0_enabled: s.bar0_enabled,
            msi_enabled: s.msi_enabled,
            msi_masked: s.msi_masked,
            msi_pending: s.msi_pending,
            msi_addr: s.msi_addr,
            msi_data: s.msi_data,
            intx_disabled: s.intx_disabled,
            csts: nvme.read32(0x1C),
            intms: nvme.read32(0x0C),
            irq_asserted: nvme.irq_asserted(),
            posts: nvme.interrupting_cqe_posts(),
        },
    );
}

pub(super) fn format_cow_full_error(reject: CowReject, disk: &UefiDiskSet) -> String {
    let mut out = String::with_capacity(128);
    write_cow_full_error_into(
        &mut out,
        &cow_reject_view(reject),
        disk.cow_pages(),
        disk.cow_cap_pages(),
        disk.cow_allocated_bytes(),
    );
    out
}

pub(super) fn resolve_overlay_container(
    overlay_id: TempDiskOverlayId,
    backing: &ActiveWindowsBacking,
    explicit_label: Option<&str>,
) -> TempDiskContainer {
    let shared = matches!(
        backing,
        ActiveWindowsBacking::ManagedImage { shared: true, .. }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral { shared: true, .. }
    );
    let container_name = explicit_label
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| match backing {
            ActiveWindowsBacking::ManagedImage {
                profile_id,
                shared: true,
                ..
            }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral {
                profile_id,
                shared: true,
                ..
            } => crate::app_registry::container_label(profile_id)
                .unwrap_or_else(|| String::from("Shared Windows")),
            ActiveWindowsBacking::ManagedImage { shared: false, .. }
            | ActiveWindowsBacking::PhysicalPartitionEphemeral { shared: false, .. } => {
                String::from("Dedicated Windows")
            }
            ActiveWindowsBacking::LegacyWholeDisk { .. } => String::from("Windows Desktop"),
        });
    TempDiskContainer {
        overlay_id,
        container_name,
        shared,
    }
}

pub(super) fn sync_temp_disk_tracker(
    overlay_id: TempDiskOverlayId,
    agent_mode: bool,
    binding: Binding,
    disk: &UefiDiskSet,
) {
    let usage = TempDiskUsage {
        used_pages: disk.cow_pages(),
        cap_pages: disk.cow_cap_pages(),
    };
    let collect_labels = agent_mode
        && usage.is_low_space()
        && TEMP_DISK_TRACKER
            .lock()
            .needs_affected_apps(overlay_id, usage);
    if collect_labels {
        let active_ids = crate::live_window::v2_launch_ids_for_binding(binding);
        let apps = crate::win_agent_host::app_labels_for_binding(binding, &active_ids);
        TEMP_DISK_TRACKER
            .lock()
            .update_usage(overlay_id, usage, apps);
    } else {
        TEMP_DISK_TRACKER
            .lock()
            .update_usage_pages_only(overlay_id, usage);
    }
}

pub(super) fn record_fatal_cow_stop(
    overlay_id: TempDiskOverlayId,
    reject: CowReject,
    disk: &UefiDiskSet,
) -> (String, String) {
    let shutdown_reason = match reject.reason {
        CowRejectReason::BudgetExceeded => String::from("cow_overlay_full"),
        CowRejectReason::HostMemoryLow => String::from("host_memory_low"),
        CowRejectReason::AllocFailed => String::from("alloc_failed"),
        CowRejectReason::BackingReadFailed | CowRejectReason::InvalidRange => {
            String::from("cow_write_failed")
        }
    };
    let diag_err = format_cow_full_error(reject, disk);
    TEMP_DISK_TRACKER
        .lock()
        .record_fatal_stop(overlay_id, reject.reason);
    (shutdown_reason, diag_err)
}

pub(super) unsafe fn write_flash_slice(flash_frames: &[u64], start_off: usize, src: &[u8]) {
    let mut rem = src;
    let mut off = start_off;
    while !rem.is_empty() {
        let frame_idx = off >> 21;
        let in_frame = off & ((PAGE_2M as usize) - 1);
        let chunk = rem.len().min((PAGE_2M as usize) - in_frame);
        let dst = (flash_frames[frame_idx] + in_frame as u64) as *mut u8;
        unsafe {
            core::ptr::copy_nonoverlapping(rem.as_ptr(), dst, chunk);
        }
        rem = &rem[chunk..];
        off += chunk;
    }
}

pub(super) unsafe fn read_flash_slice(flash_frames: &[u64], start_off: usize, dst: &mut [u8]) {
    let mut rem = dst;
    let mut off = start_off;
    while !rem.is_empty() {
        let frame_idx = off >> 21;
        let in_frame = off & ((PAGE_2M as usize) - 1);
        let chunk = rem.len().min((PAGE_2M as usize) - in_frame);
        let src = (flash_frames[frame_idx] + in_frame as u64) as *const u8;
        unsafe {
            core::ptr::copy_nonoverlapping(src, rem.as_mut_ptr(), chunk);
        }
        rem = &mut rem[chunk..];
        off += chunk;
    }
}

pub(super) struct UefiScalarSnap {
    pub(super) exits: u64,
    pub(super) elapsed_ms: u64,
    pub(super) bochs_fb_gpa: u64,
    pub(super) frames_presented: u64,
    pub(super) fb_blits_skipped: u64,
    pub(super) halted: bool,
    pub(super) hlt_count: u64,
    pub(super) hlt_immediate_wakes: u64,
    pub(super) yield_count: u64,
    pub(super) yield_wait_us: u64,
    pub(super) max_yield_gap_us: u64,
    pub(super) warm_resets: u32,
    pub(super) last_reset_source: Option<WarmResetSource>,
    pub(super) memory_copies: u64,
    pub(super) memory_copied_bytes: u64,
    pub(super) last_exit_code: u64,
    pub(super) last_rip: u64,
    pub(super) net_lease_active: bool,
    pub(super) net_lease_recoveries: u64,
    pub(super) agent: WinAgentTelemetry,
}

pub(super) struct UefiDebugView<'a> {
    pub(super) vmcb: u64,
    pub(super) regs: &'a GuestRegs,
    pub(super) exec: &'a UefiExecBox,
    pub(super) disk: &'a UefiDiskSet,
    pub(super) guest_mem: &'a GuestMemTable,
    pub(super) flash_gpa: u64,
    pub(super) flash_frames: &'a [u64],
    pub(super) nvme_trace: &'a [String],
    pub(super) trace_log: &'a [String],
    pub(super) debug_out: &'a [u8],
    pub(super) serial_out: &'a [u8],
}

impl UefiDebugView<'_> {
    pub(super) fn apply_scalars(&self, st: &mut UefiStatus, snap: &UefiScalarSnap) {
        let (nr, nw) = self.disk.stats();
        let (nr_us, nw_us) = self.disk.io_timing_us();
        st.exits = snap.exits;
        st.elapsed_ms = snap.elapsed_ms;
        st.vbe_enabled = (self.exec.vbe.enable & 1) != 0;
        st.vbe_width = self.exec.vbe.xres;
        st.vbe_height = self.exec.vbe.yres;
        st.vbe_bpp = self.exec.vbe.bpp;
        st.bochs_fb_gpa = snap.bochs_fb_gpa;
        st.nvme_bar_gpa = self.exec.pci.nvme_bar();
        st.xhci_bar_gpa = self.exec.pci.xhci_bar();
        st.tablet_active = self.exec.xhci.tablet_active();
        st.tablet_reports = self.exec.xhci.total_reports();
        st.xhci_cmds = self.exec.xhci.total_commands();
        st.xhci_ep0 = self.exec.xhci.total_ep0_transfers();
        st.xhci_port_resets = self.exec.xhci.port_reset_count();
        let eth_stats = self.exec.eth_bridge.stats();
        st.e1000_bar_gpa = self.exec.pci.e1000_bar();
        st.e1000_io_bar = self.exec.pci.e1000_io_bar();
        st.e1000_link_up = self.exec.e1000.link_up();
        st.e1000_tx_frames = self.exec.e1000.total_tx_frames();
        st.e1000_rx_frames = self.exec.e1000.total_rx_frames();
        st.e1000_irqs = self.exec.e1000.total_irqs();
        st.e1000_dhcp_acks = eth_stats.dhcp_acks;
        st.e1000_arp_replies = eth_stats.arp_replies;
        st.net_lease_active = snap.net_lease_active;
        st.net_lease_recoveries = snap.net_lease_recoveries;
        st.agent.agent_mode = snap.agent.agent_mode;
        st.agent.agent_connected = snap.agent.agent_connected;
        st.agent.agent_phase.clear();
        st.agent.agent_phase.push_str(&snap.agent.agent_phase);
        st.agent.input_owner.clear();
        st.agent.input_owner.push_str(&snap.agent.input_owner);
        st.agent.host_file_grants_enabled = snap.agent.host_file_grants_enabled;
        st.agent.agent_gen = snap.agent.agent_gen;
        st.agent.session_gen = snap.agent.session_gen;
        st.agent.mapped_windows = snap.agent.mapped_windows;
        st.agent.frames_decoded = snap.agent.frames_decoded;
        st.agent.events_sent = snap.agent.events_sent;
        st.agent.launches_sent = snap.agent.launches_sent;
        st.agent.launches_succeeded = snap.agent.launches_succeeded;
        st.agent.launches_failed = snap.agent.launches_failed;
        st.agent.clock_off_ms = snap.agent.clock_off_ms;
        st.agent.forced_resets = snap.agent.forced_resets;
        st.agent.concurrent_syn_resets = snap.agent.concurrent_syn_resets;
        st.agent.last_launch_error.clear();
        st.agent
            .last_launch_error
            .push_str(&snap.agent.last_launch_error);
        st.nvme_reads = nr;
        st.nvme_writes = nw;
        st.nvme_read_us = nr_us;
        st.nvme_write_us = nw_us;
        (st.nvme_image_bytes, st.nvme_image_bytes_again) = self.disk.image_bytes();
        st.nvme_doorbells = self.exec.nvme.doorbells();
        st.cow_pages = self.disk.cow_pages();
        st.cow_cap_pages = self.disk.cow_cap_pages();
        st.cow_allocated_bytes = self.disk.cow_allocated_bytes();
        st.cow_overflows = self.disk.cow_overflows();
        st.cow_first_reject = self.disk.cow_first_reject();
        st.frames_presented = snap.frames_presented;
        st.fb_blits_skipped = snap.fb_blits_skipped;
        st.halted = snap.halted;
        st.hlt_count = snap.hlt_count;
        st.hlt_immediate_wakes = snap.hlt_immediate_wakes;
        st.yield_count = snap.yield_count;
        st.yield_wait_us = snap.yield_wait_us;
        st.max_yield_gap_us = snap.max_yield_gap_us;
        st.warm_resets = snap.warm_resets;
        st.last_reset_source.clear();
        if let Some(src) = snap.last_reset_source {
            st.last_reset_source.push_str(src.as_str());
        }
        st.memory_copies = snap.memory_copies;
        st.memory_copied_bytes = snap.memory_copied_bytes;
        st.last_exit_code = snap.last_exit_code;
        st.last_rip = snap.last_rip;
    }

    pub(super) fn read_linear_prefix(
        &self,
        cr0: u64,
        cr3: u64,
        cr4: u64,
        efer: u64,
        start_va: u64,
        dst: &mut [u8],
    ) -> usize {
        let mut copied = 0usize;
        while copied < dst.len() {
            let cur_va = start_va.wrapping_add(copied as u64);
            let chunk = next_page_chunk_len(cur_va, dst.len() - copied);
            let Some(gpa_base) =
                (unsafe { translate_any_mode(self.guest_mem, cr0, cr3, cr4, efer, cur_va) })
            else {
                break;
            };
            for i in 0..chunk {
                let Some(byte) = (unsafe {
                    read_phys_u8(
                        self.guest_mem,
                        self.flash_gpa,
                        self.flash_frames,
                        gpa_base + i as u64,
                    )
                }) else {
                    return copied;
                };
                dst[copied] = byte;
                copied += 1;
            }
        }
        copied
    }

    pub(super) fn apply_debug(&self, st: &mut UefiStatus, last_rip: u64) {
        let snap_rax = unsafe { rd_u64(self.vmcb, SAVE_RAX) };
        let snap_rsp = unsafe { rd_u64(self.vmcb, SAVE_RSP) };
        let snap_rflags = unsafe { rd_u64(self.vmcb, SAVE_RFLAGS) };
        let snap_cr0 = unsafe { rd_u64(self.vmcb, SAVE_CR0) };
        let snap_cr2 = unsafe { rd_u64(self.vmcb, crate::svm::SAVE_CR2) };
        let snap_cr3 = unsafe { rd_u64(self.vmcb, SAVE_CR3) };
        let snap_cr4 = unsafe { rd_u64(self.vmcb, SAVE_CR4) };
        let snap_efer = unsafe { rd_u64(self.vmcb, SAVE_EFER) };
        st.last_rax = snap_rax;
        st.last_rcx = self.regs.rcx;
        st.last_rdx = self.regs.rdx;
        st.last_rsp = snap_rsp;
        st.last_r8 = self.regs.r8;
        st.last_r9 = self.regs.r9;
        st.last_rflags = snap_rflags;
        st.last_cr0 = snap_cr0;
        st.last_cr2 = snap_cr2;
        st.last_cr3 = snap_cr3;
        st.last_cr4 = snap_cr4;
        let mut pre_bytes = [0u8; 16];
        let pre_len = self.read_linear_prefix(
            snap_cr0,
            snap_cr3,
            snap_cr4,
            snap_efer,
            last_rip.wrapping_sub(16),
            &mut pre_bytes,
        );
        write_hex_lower_bytes_into(&mut st.last_pre_code_hex, &pre_bytes[..pre_len]);
        let mut code_bytes = [0u8; 16];
        let code_len = self.read_linear_prefix(
            snap_cr0,
            snap_cr3,
            snap_cr4,
            snap_efer,
            last_rip,
            &mut code_bytes,
        );
        write_hex_lower_bytes_into(&mut st.last_code_hex, &code_bytes[..code_len]);
        st.stack_top.clear();
        let mut stack_bytes = [0u8; 64];
        let stack_len = self.read_linear_prefix(
            snap_cr0,
            snap_cr3,
            snap_cr4,
            snap_efer,
            snap_rsp,
            &mut stack_bytes,
        );
        let (stack_qwords, _) = stack_bytes[..stack_len].as_chunks::<8>();
        for chunk in stack_qwords {
            st.stack_top.push(u64::from_le_bytes(*chunk));
        }
        st.bugcheck_data.clear();
        if last_rip >= 0xFFFF_8000_0000_0000 {
            let mut ntos_base = None;
            let start_cand = last_rip & !0x1F_FFFF;
            for step in 0u64..16 {
                let cand = start_cand.wrapping_sub(step * 0x20_0000);
                // `cand` is 2 MiB-aligned, so `cand` and `cand + 1` always share one 4 KiB page.
                let Some(gpa) = (unsafe {
                    translate_any_mode(
                        self.guest_mem,
                        snap_cr0,
                        snap_cr3,
                        snap_cr4,
                        snap_efer,
                        cand,
                    )
                }) else {
                    continue;
                };
                let b0 =
                    unsafe { read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa) };
                let b1 = unsafe {
                    read_phys_u8(self.guest_mem, self.flash_gpa, self.flash_frames, gpa + 1)
                };
                if b0 == Some(b'M') && b1 == Some(b'Z') {
                    ntos_base = Some(cand);
                    break;
                }
            }
            if let Some(base) = ntos_base {
                let bc_va = base.wrapping_add(0x00F4_6BE0);
                let mut bc_bytes = [0u8; 40];
                let bc_len = self.read_linear_prefix(
                    snap_cr0,
                    snap_cr3,
                    snap_cr4,
                    snap_efer,
                    bc_va,
                    &mut bc_bytes,
                );
                let mut tmp = [0u64; 5];
                let mut tmp_len = 0usize;
                let (bc_qwords, _) = bc_bytes[..bc_len].as_chunks::<8>();
                for chunk in bc_qwords {
                    tmp[tmp_len] = u64::from_le_bytes(*chunk);
                    tmp_len += 1;
                }
                if tmp_len > 0 && tmp[0] != 0 {
                    st.bugcheck_data.extend_from_slice(&tmp[..tmp_len]);
                }
            }
        }
        write_nvme_pci_summary(&mut st.nvme_pci_summary, &self.exec.pci, &self.exec.nvme);
        sync_string_vec_in_place(&mut st.nvme_trace_tail, self.nvme_trace);
        join_lines_into(&mut st.trace_tail, self.trace_log);
        write_utf8_lossy_tail_into(&mut st.debug_tail, self.debug_out, 2048);
        write_utf8_lossy_tail_into(&mut st.serial_tail, self.serial_out, 1024);
    }
}
