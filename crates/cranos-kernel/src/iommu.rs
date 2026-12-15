//! Bare-metal AMD-Vi (`IOMMU`) discovery, v1 4-level I/O page-table isolation, and exclusive
//! NVIDIA PCIe Function-Level Reset (FLR) handoff for disposable `SVM` micro-VMs.
//!
//! Register offsets, command ring encodings, and Device Table Entry (DTE) flags follow the
//! AMD I/O Virtualization Technology (IOMMU) specification and Linux `drivers/iommu/amd/`.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

pub use cranos_runtime::iommu_domain::{
    FlrResult, MAX_IOPT_PD_PAGES, PciFuncInfo, QuarantineReason, RamDisposition, TeardownOutcome,
    TeardownReset,
};
use cranos_runtime::iommu_domain::{
    ADDR_MASK_4K, DTE_FLAG_IR, DTE_FLAG_IW, GUEST_GPU_DOMID, IommuEventLog, IommuHardware,
    IsolationSession, PCI_CMD_INTX_DISABLE, isolated_v1_dte, leaf_2m_pde, passthrough_dte,
    quiesce_pci_command,
};

use crate::acpi;
use crate::cpu;
use crate::mem;
use crate::nvme::{pci_read32, pci_write32};
use crate::ring0;
use crate::svm::DisposableGuestRam;

const AMD_VENDOR_ID: u16 = 0x1022;
const NVIDIA_VENDOR_ID: u16 = 0x10DE;
const PCI_CAP_ID_PCIE: u8 = 0x10;
const PCI_CAP_ID_SECDEV: u8 = 0x0F;

const MMIO_DEV_TABLE_OFFSET: u64 = 0x0000;
const MMIO_CMD_BUF_OFFSET: u64 = 0x0008;
const MMIO_EVT_BUF_OFFSET: u64 = 0x0010;
const MMIO_CONTROL_OFFSET: u64 = 0x0018;
const MMIO_EXT_FEATURES_OFFSET: u64 = 0x0030;
const MMIO_CMD_HEAD_OFFSET: u64 = 0x2000;
const MMIO_CMD_TAIL_OFFSET: u64 = 0x2008;
const MMIO_EVT_HEAD_OFFSET: u64 = 0x2010;
const MMIO_EVT_TAIL_OFFSET: u64 = 0x2018;
const MMIO_STATUS_OFFSET: u64 = 0x2020;

const MMIO_MAP_BYTES: u64 = 0x4000;
const DEV_TABLE_BYTES: usize = 2 << 20; // 65,536 DeviceIDs * 32 B
const RING_BYTES: usize = 8192; // 512 entries * 16 B
const RING_LEN_FIELD_512: u64 = 0x9 << 56;

const CONTROL_IOMMU_EN: u64 = 1 << 0;
const CONTROL_EVT_LOG_EN: u64 = 1 << 2;
const CONTROL_CMDBUF_EN: u64 = 1 << 12;
const CONTROL_MANAGED_MASK: u64 = CONTROL_IOMMU_EN | CONTROL_EVT_LOG_EN | CONTROL_CMDBUF_EN;

const CMD_COMPL_WAIT: u32 = 0x01;
const CMD_COMPL_WAIT_STORE: u32 = 1 << 0;
const CMD_INV_DEV_ENTRY: u32 = 0x02;
const CMD_INV_IOMMU_PAGES: u32 = 0x03;
const CMD_INV_ALL_ADDR: u64 = 0x7FFF_FFFF_FFFF_F000;
const CMD_INV_PAGES_SIZE_PDE: u32 = 0x03;

const NV_PMC_BOOT_0: u64 = 0x0000_0000;

struct IommuRings {
    dev_table_pa: u64,
    cmd_buf_pa: u64,
    evt_buf_pa: u64,
    sem_pa: u64,
    io_pml4_pa: u64,
    io_pdpt_pa: u64,
    io_pd_pas: [u64; MAX_IOPT_PD_PAGES],
}

static IOMMU_BUSY: AtomicBool = AtomicBool::new(false);
static IOMMU_QUARANTINED: AtomicBool = AtomicBool::new(false);
static COMPL_SEQ: AtomicU64 = AtomicU64::new(1);
static mut RINGS: Option<IommuRings> = None;

/// Returns whether an AMD-Vi GPU isolation domain is currently active.
pub fn is_busy() -> bool {
    IOMMU_BUSY.load(Ordering::Acquire)
}

/// Returns whether a previous GPU isolation teardown quarantined the AMD-Vi domain until reboot.
pub fn is_quarantined() -> bool {
    IOMMU_QUARANTINED.load(Ordering::Acquire)
}

type QuarantineCallback = Box<dyn FnOnce(u64, usize, QuarantineReason) + Send + 'static>;

/// Hardware summary of the first ACPI `IVRS` `IVHD` AMD-Vi unit.
#[derive(Clone, Debug)]
pub struct IommuInfo {
    pub ivrs_len: usize,
    pub ivhd_type: u8,
    pub devid: u16,
    pub cap_off: u8,
    pub mmio_base: u64,
    pub va_bits: u8,
    pub pa_bits: u8,
    pub efr_supported: bool,
    pub ctrl: u64,
    pub status: u64,
    pub efr: u64,
    pub gpu_funcs: Vec<PciFuncInfo>,
}

struct BareMetalIommu {
    mmio_base: u64,
    rings: &'static IommuRings,
    cmd_tail: u32,
    saved_devtab: u64,
    saved_cmd: u64,
    saved_evt: u64,
    saved_ctrl: u64,
    on_quarantine: Option<QuarantineCallback>,
}

/// Active AMD-Vi isolation domain confining the NVIDIA GPU slot to one disposable guest RAM span.
pub struct GpuIsolationGuard {
    session: IsolationSession<BareMetalIommu>,
}

fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
unsafe fn mmio_rd64(base: u64, off: u64) -> u64 {
    unsafe { read_volatile((base + off) as *const u64) }
}

#[inline]
unsafe fn mmio_wr64(base: u64, off: u64, val: u64) {
    unsafe { write_volatile((base + off) as *mut u64, val) }
}

fn find_pci_cap(bus: u8, dev: u8, func: u8, cap_id: u8) -> Option<u8> {
    let status = (pci_read32(bus, dev, func, 0x04) >> 16) as u16;
    if (status & (1 << 4)) == 0 {
        return None;
    }
    let mut ptr = (pci_read32(bus, dev, func, 0x34) as u8) & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 {
            break;
        }
        let hdr = pci_read32(bus, dev, func, ptr);
        if (hdr & 0xFF) as u8 == cap_id {
            return Some(ptr);
        }
        let next = ((hdr >> 8) as u8) & 0xFC;
        if next == ptr {
            break;
        }
        ptr = next;
    }
    None
}

fn pci_write16(bus: u8, dev: u8, func: u8, off: u8, val: u16) {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    let cur = pci_read32(bus, dev, func, aligned);
    let next = (cur & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
    pci_write32(bus, dev, func, aligned, next);
}

fn pci_read16(bus: u8, dev: u8, func: u8, off: u8) -> u16 {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    ((pci_read32(bus, dev, func, aligned) >> shift) & 0xFFFF) as u16
}

fn wait_trans_pending_clear(bus: u8, dev: u8, func: u8, pcie_cap: u8) -> bool {
    let tp_start = cpu::now_nanos();
    while cpu::now_nanos().saturating_sub(tp_start) < 100_000_000 {
        if (pci_read16(bus, dev, func, pcie_cap + 0x0A) & (1 << 5)) == 0 {
            return true;
        }
        cpu::busy_wait_us(500);
    }
    false
}

fn quiesce_pci_dma(bus: u8, dev: u8, func: u8) -> bool {
    let cur = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, quiesce_pci_command(cur));
    if let Some(cap) = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE) {
        wait_trans_pending_clear(bus, dev, func, cap)
    } else {
        cpu::busy_wait_us(1_000);
        true
    }
}

fn discover_nvidia_slot_funcs() -> Vec<PciFuncInfo> {
    let devs = ring0::gpu_devices();
    let Some(primary) = devs.iter().find(|d| d.vendor == NVIDIA_VENDOR_ID) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for func in 0..8u8 {
        let id = pci_read32(primary.bus, primary.dev, func, 0x00);
        let vendor = (id & 0xFFFF) as u16;
        if vendor == 0xFFFF || vendor == 0 {
            continue;
        }
        let device = (id >> 16) as u16;
        let pcie_cap = find_pci_cap(primary.bus, primary.dev, func, PCI_CAP_ID_PCIE);
        let flr_supported = pcie_cap
            .is_some_and(|c| (pci_read32(primary.bus, primary.dev, func, c + 4) & (1 << 28)) != 0);
        out.push(PciFuncInfo {
            bus: primary.bus,
            dev: primary.dev,
            func,
            vendor,
            device,
            flr_supported,
        });
    }
    out
}

/// Probes the firmware ACPI `IVRS` table and maps the primary AMD-Vi MMIO aperture uncached.
pub fn probe_ivrs() -> Result<IommuInfo, String> {
    let tbl = acpi::find_table_bytes(b"IVRS")
        .ok_or_else(|| String::from("ACPI IVRS table not advertised (AMD-Vi unavailable)"))?;
    if tbl.len() < 48 + 24 {
        return Err(format!("ACPI IVRS table truncated ({} B)", tbl.len()));
    }
    let ivinfo = rd_u32(&tbl, 36);
    let efr_supported = (ivinfo & 1) != 0;
    let pa_bits = ((ivinfo >> 8) & 0x7F) as u8;
    let va_bits = ((ivinfo >> 15) & 0x7F) as u8;

    let mut off = 48usize;
    while off + 24 <= tbl.len() {
        let ivhd_type = tbl[off];
        let entry_len = rd_u16(&tbl, off + 2) as usize;
        if entry_len < 24 || off + entry_len > tbl.len() {
            break;
        }
        if matches!(ivhd_type, 0x10 | 0x11 | 0x40) {
            let devid = rd_u16(&tbl, off + 4);
            let cap_off = rd_u16(&tbl, off + 6) as u8;
            let mmio_base = rd_u64(&tbl, off + 8);
            if mmio_base == 0 || (mmio_base & 0x3FFF) != 0 {
                return Err(format!("invalid AMD-Vi IVHD MMIO base {mmio_base:#x}"));
            }
            let bus = (devid >> 8) as u8;
            let dev = ((devid >> 3) & 0x1F) as u8;
            let func = (devid & 7) as u8;
            let vendor = (pci_read32(bus, dev, func, 0x00) & 0xFFFF) as u16;
            if vendor != AMD_VENDOR_ID {
                return Err(format!(
                    "IVHD device {bus:02x}:{dev:02x}.{func} vendor {vendor:#06x} != 0x1022"
                ));
            }
            let cap_id = (pci_read32(bus, dev, func, cap_off) & 0xFF) as u8;
            if cap_id != PCI_CAP_ID_SECDEV {
                return Err(format!("IVHD cap @{cap_off:#x} id {cap_id:#04x} != 0x0f"));
            }
            ring0::map_mmio_uc(mmio_base, MMIO_MAP_BYTES)
                .map_err(|e| format!("map AMD-Vi MMIO {mmio_base:#x}: {e}"))?;
            let (ctrl, status, efr) = unsafe {
                (
                    mmio_rd64(mmio_base, MMIO_CONTROL_OFFSET),
                    mmio_rd64(mmio_base, MMIO_STATUS_OFFSET),
                    if efr_supported {
                        mmio_rd64(mmio_base, MMIO_EXT_FEATURES_OFFSET)
                    } else {
                        0
                    },
                )
            };
            return Ok(IommuInfo {
                ivrs_len: tbl.len(),
                ivhd_type,
                devid,
                cap_off,
                mmio_base,
                va_bits,
                pa_bits,
                efr_supported,
                ctrl,
                status,
                efr,
                gpu_funcs: discover_nvidia_slot_funcs(),
            });
        }
        off += entry_len;
    }
    Err(String::from("ACPI IVRS contains no supported IVHD entry"))
}

fn get_or_alloc_rings() -> Result<&'static IommuRings, String> {
    let slot = core::ptr::addr_of_mut!(RINGS);
    if let Some(r) = unsafe { (*slot).as_ref() } {
        return Ok(r);
    }
    let dev_table_pa = mem::alloc_dma_zeroed(DEV_TABLE_BYTES, 4096)
        .ok_or_else(|| String::from("alloc 2 MiB AMD-Vi device table failed"))?;
    let cmd_buf_pa = mem::alloc_dma_zeroed(RING_BYTES, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi command buffer failed"))?;
    let evt_buf_pa = mem::alloc_dma_zeroed(RING_BYTES, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi event buffer failed"))?;
    let sem_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi completion semaphore failed"))?;
    let io_pml4_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi IO PML4 failed"))?;
    let io_pdpt_pa = mem::alloc_dma_zeroed(4096, 4096)
        .ok_or_else(|| String::from("alloc AMD-Vi IO PDPT failed"))?;
    let mut io_pd_pas = [0u64; MAX_IOPT_PD_PAGES];
    for entry in &mut io_pd_pas {
        *entry = mem::alloc_dma_zeroed(4096, 4096)
            .ok_or_else(|| String::from("alloc AMD-Vi IO PD failed"))?;
    }
    unsafe {
        *slot = Some(IommuRings {
            dev_table_pa,
            cmd_buf_pa,
            evt_buf_pa,
            sem_pa,
            io_pml4_pa,
            io_pdpt_pa,
            io_pd_pas,
        });
        Ok((*slot).as_ref().unwrap())
    }
}

unsafe fn write_dte(dev_table_pa: u64, devid: u16, words: [u64; 4]) {
    let ptr = (dev_table_pa + (devid as u64) * 32) as *mut u64;
    unsafe {
        write_volatile(ptr.add(3), words[3]);
        write_volatile(ptr.add(2), words[2]);
        write_volatile(ptr.add(1), words[1]);
        fence(Ordering::Release);
        write_volatile(ptr, words[0]);
    }
}

unsafe fn build_io_pt_2mib(rings: &IommuRings, guest_hpa: u64, size_bytes: usize) {
    let rw_present = (1u64 << 0) | DTE_FLAG_IR | DTE_FLAG_IW;
    let layout = cranos_runtime::guest_memory::GuestRamLayout::new(size_bytes);
    unsafe {
        core::ptr::write_bytes(rings.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(rings.io_pdpt_pa as *mut u8, 0, 4096);
        for &pd_pa in &rings.io_pd_pas {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
        }
        write_volatile(
            rings.io_pml4_pa as *mut u64,
            rw_present | (3u64 << 9) | (rings.io_pdpt_pa & ADDR_MASK_4K),
        );
        let mut pd_enabled = [false; MAX_IOPT_PD_PAGES];
        let mut map_2m = |gpa: u64, hpa: u64| {
            let chunk = (gpa >> 21) as usize;
            let pd_i = chunk / 512;
            let slot = chunk % 512;
            if pd_i >= MAX_IOPT_PD_PAGES {
                return;
            }
            let pd_pa = rings.io_pd_pas[pd_i];
            if !pd_enabled[pd_i] {
                write_volatile(
                    (rings.io_pdpt_pa as *mut u64).add(pd_i),
                    rw_present | (2u64 << 9) | (pd_pa & ADDR_MASK_4K),
                );
                pd_enabled[pd_i] = true;
            }
            write_volatile((pd_pa as *mut u64).add(slot), leaf_2m_pde(hpa));
        };
        let low_chunks = (layout.low_bytes() >> 21) as usize;
        for i in 0..low_chunks {
            let off = (i as u64) << 21;
            map_2m(off, guest_hpa + off);
        }
        let high_chunks = (layout.high_bytes() >> 21) as usize;
        for i in 0..high_chunks {
            let off = (i as u64) << 21;
            map_2m(
                cranos_runtime::guest_memory::HIGH_RAM_GPA_BASE + off,
                guest_hpa + layout.low_bytes() + off,
            );
        }
    }
}

unsafe fn zero_io_pt(rings: &IommuRings) {
    unsafe {
        core::ptr::write_bytes(rings.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(rings.io_pdpt_pa as *mut u8, 0, 4096);
        for &pd_pa in &rings.io_pd_pas {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
        }
    }
    fence(Ordering::SeqCst);
}

impl BareMetalIommu {
    fn push_cmd(&mut self, d: [u32; 4]) {
        let ptr = (self.rings.cmd_buf_pa + (self.cmd_tail as u64)) as *mut u32;
        unsafe {
            for (i, w) in d.iter().enumerate() {
                write_volatile(ptr.add(i), *w);
            }
        }
        self.cmd_tail = (self.cmd_tail + 16) & ((RING_BYTES as u32) - 1);
    }
}

impl IommuHardware for BareMetalIommu {
    fn is_enabled(&self) -> bool {
        (unsafe { mmio_rd64(self.mmio_base, MMIO_CONTROL_OFFSET) } & CONTROL_IOMMU_EN) != 0
    }

    fn read_pci_command(&mut self, func: PciFuncInfo) -> u16 {
        pci_read16(func.bus, func.dev, func.func, 0x04)
    }

    fn write_pci_command(&mut self, func: PciFuncInfo, cmd: u16) {
        pci_write16(func.bus, func.dev, func.func, 0x04, cmd);
    }

    fn quiesce_dma(&mut self, func: PciFuncInfo) -> bool {
        quiesce_pci_dma(func.bus, func.dev, func.func)
    }

    fn flr_func_silenced(&mut self, func: PciFuncInfo) -> Result<FlrResult, String> {
        pcie_flr_silenced(func.bus, func.dev, func.func)
    }

    fn program_and_enable(
        &mut self,
        funcs: &[PciFuncInfo],
        guest_hpa: u64,
        guest_bytes: usize,
    ) -> Result<(), String> {
        let pt_dte = passthrough_dte();
        let gpu_dte = isolated_v1_dte(self.rings.io_pml4_pa, GUEST_GPU_DOMID);
        unsafe {
            build_io_pt_2mib(self.rings, guest_hpa, guest_bytes);
            for id in 0..=u16::MAX {
                write_dte(self.rings.dev_table_pa, id, pt_dte);
            }
            for func in funcs {
                write_dte(self.rings.dev_table_pa, func.devid(), gpu_dte);
            }
            fence(Ordering::SeqCst);
            self.saved_devtab = mmio_rd64(self.mmio_base, MMIO_DEV_TABLE_OFFSET);
            self.saved_cmd = mmio_rd64(self.mmio_base, MMIO_CMD_BUF_OFFSET);
            self.saved_evt = mmio_rd64(self.mmio_base, MMIO_EVT_BUF_OFFSET);
            self.saved_ctrl = mmio_rd64(self.mmio_base, MMIO_CONTROL_OFFSET);
            let base_ctrl = self.saved_ctrl & !CONTROL_MANAGED_MASK;
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, base_ctrl);
            let dt_entry = self.rings.dev_table_pa | (((DEV_TABLE_BYTES >> 12) - 1) as u64);
            mmio_wr64(self.mmio_base, MMIO_DEV_TABLE_OFFSET, dt_entry);
            mmio_wr64(self.mmio_base, MMIO_CMD_BUF_OFFSET, self.rings.cmd_buf_pa | RING_LEN_FIELD_512);
            mmio_wr64(self.mmio_base, MMIO_CMD_HEAD_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_CMD_TAIL_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_EVT_BUF_OFFSET, self.rings.evt_buf_pa | RING_LEN_FIELD_512);
            mmio_wr64(self.mmio_base, MMIO_EVT_HEAD_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_EVT_TAIL_OFFSET, 0);
            mmio_wr64(self.mmio_base, MMIO_STATUS_OFFSET, 0);
            fence(Ordering::SeqCst);
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, base_ctrl | CONTROL_MANAGED_MASK);
        }
        self.cmd_tail = 0;
        Ok(())
    }

    fn flush_devids_sync(&mut self, devids: &[u16]) -> bool {
        for &devid in devids {
            self.push_cmd([devid as u32, CMD_INV_DEV_ENTRY << 28, 0, 0]);
        }
        self.push_cmd([
            0,
            (CMD_INV_IOMMU_PAGES << 28) | (GUEST_GPU_DOMID as u32),
            (CMD_INV_ALL_ADDR as u32) | CMD_INV_PAGES_SIZE_PDE,
            (CMD_INV_ALL_ADDR >> 32) as u32,
        ]);
        let seq = COMPL_SEQ.fetch_add(1, Ordering::AcqRel);
        let sem_ptr = self.rings.sem_pa as *mut u64;
        unsafe { write_volatile(sem_ptr, 0) };
        self.push_cmd([
            (self.rings.sem_pa as u32) | CMD_COMPL_WAIT_STORE,
            (CMD_COMPL_WAIT << 28) | ((self.rings.sem_pa >> 32) as u32),
            seq as u32,
            (seq >> 32) as u32,
        ]);
        fence(Ordering::SeqCst);
        unsafe { mmio_wr64(self.mmio_base, MMIO_CMD_TAIL_OFFSET, self.cmd_tail as u64) };
        let start = cpu::now_nanos();
        while unsafe { read_volatile(sem_ptr) } != seq {
            if cpu::now_nanos().saturating_sub(start) > 500_000_000 {
                return false;
            }
            core::hint::spin_loop();
        }
        true
    }

    fn write_passthrough_dtes(&mut self, devids: &[u16]) {
        let pt_dte = passthrough_dte();
        for &devid in devids {
            unsafe { write_dte(self.rings.dev_table_pa, devid, pt_dte) };
        }
    }

    fn read_event_log(&self) -> IommuEventLog {
        let (evt_head, evt_tail) = unsafe {
            (
                (mmio_rd64(self.mmio_base, MMIO_EVT_HEAD_OFFSET) & 0x7FF0) as u32,
                (mmio_rd64(self.mmio_base, MMIO_EVT_TAIL_OFFSET) & 0x7FF0) as u32,
            )
        };
        let count = evt_tail.wrapping_sub(evt_head).min(RING_BYTES as u32) / 16;
        let first = if count > 0 {
            let p = (self.rings.evt_buf_pa + evt_head as u64) as *const u32;
            Some(unsafe {
                [
                    read_volatile(p),
                    read_volatile(p.add(1)),
                    read_volatile(p.add(2)),
                    read_volatile(p.add(3)),
                ]
            })
        } else {
            None
        };
        IommuEventLog { count, first }
    }

    fn clear_io_page_tables(&mut self) {
        unsafe { zero_io_pt(self.rings) };
    }

    fn restore_iommu_registers(&mut self) {
        unsafe {
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, self.saved_ctrl & !CONTROL_MANAGED_MASK);
            mmio_wr64(self.mmio_base, MMIO_DEV_TABLE_OFFSET, self.saved_devtab);
            mmio_wr64(self.mmio_base, MMIO_CMD_BUF_OFFSET, self.saved_cmd);
            mmio_wr64(self.mmio_base, MMIO_EVT_BUF_OFFSET, self.saved_evt);
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, self.saved_ctrl);
        }
    }

    fn quarantine_ram(&mut self, guest_hpa: u64, guest_bytes: usize, reason: QuarantineReason) {
        IOMMU_QUARANTINED.store(true, Ordering::Release);
        if let Some(hook) = self.on_quarantine.take() {
            hook(guest_hpa, guest_bytes, reason);
        }
    }

    fn release_busy_lock(&mut self) {
        IOMMU_BUSY.store(false, Ordering::Release);
    }
}

impl GpuIsolationGuard {
    /// Isolates every active function of the host NVIDIA GPU slot into AMD-Vi domain `1`
    /// translating `[0, guest_bytes)` -> `[guest_hpa, guest_hpa + guest_bytes)` via 2 MiB leaves,
    /// registering an optional `on_quarantine` callback invoked if teardown or rollback must pin
    /// the guest RAM span permanently.
    pub fn attach_with_quarantine(
        info: &IommuInfo,
        guest_hpa: u64,
        guest_bytes: usize,
        on_quarantine: impl FnOnce(u64, usize, QuarantineReason) + Send + 'static,
    ) -> Result<Self, String> {
        if is_quarantined() {
            return Err(String::from(
                "AMD-Vi domain quarantined after previous DMA drain/detach failure; reboot required",
            ));
        }
        let layout = cranos_runtime::guest_memory::GuestRamLayout::new(guest_bytes);
        let max_gpa = layout
            .high_gpa_range()
            .map_or(layout.low_bytes(), |r| r.end);
        let max_iopt_bytes = (MAX_IOPT_PD_PAGES as u64) << 30;
        if max_gpa > max_iopt_bytes {
            return Err(format!(
                "AMD-Vi guest RAM GPA end ({max_gpa:#x}) exceeds IO page table capacity ({max_iopt_bytes:#x})"
            ));
        }
        if IOMMU_BUSY
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(String::from("AMD-Vi isolation domain already in use"));
        }
        let rings = match get_or_alloc_rings() {
            Ok(r) => r,
            Err(e) => {
                IOMMU_BUSY.store(false, Ordering::Release);
                return Err(e);
            }
        };
        let hw = BareMetalIommu {
            mmio_base: info.mmio_base,
            rings,
            cmd_tail: 0,
            saved_devtab: 0,
            saved_cmd: 0,
            saved_evt: 0,
            saved_ctrl: 0,
            on_quarantine: Some(Box::new(on_quarantine)),
        };
        let session = IsolationSession::attach(hw, info.gpu_funcs.clone(), guest_hpa, guest_bytes)?;
        Ok(Self { session })
    }

    /// Isolates the host NVIDIA GPU slot into AMD-Vi domain `1` without a custom quarantine hook.
    pub fn attach(info: &IommuInfo, guest_hpa: u64, guest_bytes: usize) -> Result<Self, String> {
        Self::attach_with_quarantine(info, guest_hpa, guest_bytes, |_, _, _| {})
    }

    /// Quiesces DMA across all slot functions, runs `reset` while AMD-Vi still isolates the slot,
    /// restores passthrough DTEs on success (or quarantines the domain and RAM on failure), and
    /// returns telemetry.
    pub fn release_with_reset(self, reset: TeardownReset) -> TeardownOutcome {
        self.session.release_with_reset(reset)
    }
}

fn pcie_flr_silenced(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let cap = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE)
        .ok_or_else(|| format!("{bus:02x}:{dev:02x}.{func} has no PCIe capability"))?;
    let dev_cap = pci_read32(bus, dev, func, cap + 0x04);
    if (dev_cap & (1 << 28)) == 0 {
        return Err(format!("{bus:02x}:{dev:02x}.{func} does not advertise FLReset+"));
    }
    let t0 = cpu::now_nanos();
    let saved_cl_lat = pci_read32(bus, dev, func, 0x0C);
    let mut saved_bars = [0u32; 6];
    for (i, slot) in saved_bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    let saved_rom = pci_read32(bus, dev, func, 0x30);
    let saved_int = pci_read32(bus, dev, func, 0x3C);
    let saved_dev_ctl = pci_read16(bus, dev, func, cap + 0x08);

    // Silence INTx, Bus Master, Memory, and I/O transactions before issuing InitiateFLR.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    let trans_pending_cleared = wait_trans_pending_clear(bus, dev, func, cap);

    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl | (1 << 15));
    cpu::busy_wait_us(105_000);

    let ready_start = cpu::now_nanos();
    let mut id = pci_read32(bus, dev, func, 0x00);
    while (id & 0xFFFF) == 0xFFFF && cpu::now_nanos().saturating_sub(ready_start) < 500_000_000 {
        cpu::busy_wait_us(1_000);
        id = pci_read32(bus, dev, func, 0x00);
    }
    let vendor = (id & 0xFFFF) as u16;
    let device = (id >> 16) as u16;
    if vendor == 0xFFFF || vendor == 0 {
        return Err(format!("{bus:02x}:{dev:02x}.{func} did not return from PCIe FLR"));
    }

    pci_write32(bus, dev, func, 0x0C, saved_cl_lat);
    for (i, &bar) in saved_bars.iter().enumerate() {
        pci_write32(bus, dev, func, 0x10 + (i as u8) * 4, bar);
    }
    pci_write32(bus, dev, func, 0x30, saved_rom);
    pci_write32(bus, dev, func, 0x3C, saved_int);
    pci_write16(bus, dev, func, cap + 0x08, saved_dev_ctl & !(1 << 15));
    // Leave PCI_COMMAND silenced (Bus Master disabled) until AMD-Vi passthrough restore finishes.
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);
    cpu::busy_wait_us(5_000);

    Ok(FlrResult {
        vendor,
        device,
        elapsed_ms: cpu::now_nanos().saturating_sub(t0) / 1_000_000,
        trans_pending_cleared,
    })
}

/// Executes a PCIe Base Spec §6.6.2 Function-Level Reset on `bus:dev.func`, saving and restoring
/// the type-0 BAR, command, interrupt, and PCIe `DevCtl` registers around the 105 ms recovery window.
pub fn pcie_flr(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let saved_cmd = pci_read16(bus, dev, func, 0x04);
    let res = pcie_flr_silenced(bus, dev, func)?;
    pci_write16(bus, dev, func, 0x04, saved_cmd);
    cpu::busy_wait_us(5_000);
    Ok(res)
}

/// Formats firmware AMD-Vi `IVRS` capability and NVIDIA GPU `FLReset+` state as JSON.
pub fn status_json() -> String {
    let quarantined = is_quarantined();
    match probe_ivrs() {
        Ok(info) => {
            let funcs: Vec<String> = info
                .gpu_funcs
                .iter()
                .map(|f| {
                    format!(
                        "{{\"bdf\":\"{:02x}:{:02x}.{}\",\"devid\":\"{:#06x}\",\"id\":\"{:04x}:{:04x}\",\"flr\":{}}}",
                        f.bus, f.dev, f.func, f.devid(), f.vendor, f.device, f.flr_supported
                    )
                })
                .collect();
            format!(
                "{{\"ok\":true,\"quarantined\":{},\"ivrs_len\":{},\"ivhd_type\":\"{:#04x}\",\"devid\":\"{:#06x}\",\"cap_off\":\"{:#04x}\",\"mmio_base\":\"{:#x}\",\"va_bits\":{},\"pa_bits\":{},\"efr_sup\":{},\"ctrl\":\"{:#x}\",\"status\":\"{:#x}\",\"efr\":\"{:#x}\",\"gpu_funcs\":[{}]}}\n",
                quarantined,
                info.ivrs_len,
                info.ivhd_type,
                info.devid,
                info.cap_off,
                info.mmio_base,
                info.va_bits,
                info.pa_bits,
                info.efr_supported,
                info.ctrl,
                info.status,
                info.efr,
                funcs.join(",")
            )
        }
        Err(err) => format!(
            "{{\"ok\":false,\"quarantined\":{},\"error\":\"{}\"}}\n",
            quarantined,
            err.replace('"', "'")
        ),
    }
}

/// Exercises exclusive RTX GPU handoff end-to-end: unloads active LLM/GSP state, quiesces and
/// isolates all GPU PCI functions inside an AMD-Vi domain mapped over disposable guest RAM,
/// verifies live `COMPLETION_WAIT` invalidations, quiesces and optionally FLRs all FLR-capable
/// slot functions while AMD-Vi still confines DMA to guest RAM, restores passthrough + disables
/// AMD-Vi + clears IO page tables (or quarantines the domain and RAM if drain/reset/detach fails),
/// frees reusable guest RAM, and optionally re-initializes GSP.
pub fn handoff_gpu_roundtrip(mem_mib: usize, do_flr: bool, reinit_gsp: bool) -> Result<String, String> {
    if is_quarantined() {
        return Err(String::from(
            "AMD-Vi domain quarantined after previous DMA drain/detach failure; reboot required",
        ));
    }
    if mem::vm_arena_used_bytes() != 0 {
        return Err(String::from(
            "cannot run GPU handoff roundtrip while VM arena memory is in use",
        ));
    }
    let info = probe_ivrs()?;
    let primary = info
        .gpu_funcs
        .first()
        .copied()
        .ok_or_else(|| String::from("no NVIDIA GPU function discovered"))?;
    let bar0 = ring0::gpu_devices()
        .into_iter()
        .find(|d| d.bus == primary.bus && d.dev == primary.dev && d.func == primary.func && d.bar0_mapped_uc)
        .map_or(0u64, |d| d.bar0);
    let was_ready = crate::nvgpu::is_ready();

    let t_unload = cpu::now_nanos();
    crate::nvgpu_qwen4::unload_active();
    let unload_note = crate::nvgpu::unload_gsp()?;
    crate::vram_arbiter::reset_gop_scratch();
    #[cfg(feature = "wgpu-custom")]
    crate::wgpu_custom::reset_gr_fault();
    let unload_ms = cpu::now_nanos().saturating_sub(t_unload) / 1_000_000;

    let bytes = mem_mib.clamp(4, (MAX_IOPT_PD_PAGES - 1) * 1024) << 20;
    let reset = if do_flr {
        TeardownReset::FlrSupportedFuncs
    } else {
        TeardownReset::QuiesceOnly
    };
    let outcome = {
        let ram = DisposableGuestRam::allocate(bytes)?;
        let quarantined_this_call = Arc::new(AtomicBool::new(false));
        let quarantined_flag = Arc::clone(&quarantined_this_call);
        let guard = match GpuIsolationGuard::attach_with_quarantine(
            &info,
            ram.phys_base,
            ram.size_bytes,
            move |_, _, _| {
                quarantined_flag.store(true, Ordering::Release);
            },
        ) {
            Ok(g) => g,
            Err(err) => {
                if quarantined_this_call.load(Ordering::Acquire) {
                    core::mem::forget(ram);
                }
                return Err(err);
            }
        };
        let outcome = guard.release_with_reset(reset);
        if quarantined_this_call.load(Ordering::Acquire)
            || outcome.summary.ram_disposition == RamDisposition::Quarantine
        {
            core::mem::forget(ram);
        }
        outcome
    };
    let summary = outcome.summary;
    let ram_reusable = summary.ram_disposition == RamDisposition::Reusable;
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let flr = outcome
        .flr_outcomes
        .iter()
        .find(|o| o.func.devid() == primary.devid())
        .and_then(|o| o.result.as_ref().ok())
        .copied();
    let (boot0_after_flr, gfw_ok, gfw_ms) = if bar0 != 0 && summary.cmd_restored {
        let b0 = unsafe { read_volatile((bar0 + NV_PMC_BOOT_0) as *const u32) };
        let (ok_g, ms_g, _, _) = crate::nvgpu::wait_gfw_boot_ok(bar0);
        (b0, ok_g, ms_g)
    } else {
        (0, false, 0)
    };

    let (reinit_ok, reinit_ms, reinit_note) = if reinit_gsp && summary.cmd_restored {
        let t_re = cpu::now_nanos();
        match crate::nvgpu::init_gsp() {
            Ok(msg) => (true, cpu::now_nanos().saturating_sub(t_re) / 1_000_000, msg),
            Err(err) => (false, cpu::now_nanos().saturating_sub(t_re) / 1_000_000, err),
        }
    } else if reinit_gsp {
        (false, 0, String::from("skipped: teardown left PCI DMA silenced"))
    } else {
        (true, 0, String::from("skipped"))
    };

    let ok = summary.attach_wait_ok
        && summary.detach_wait_ok
        && summary.quiesce_ok
        && summary.flr_ok
        && summary.cmd_restored
        && ram_reusable
        && summary.evt_count == 0
        && arena_bytes_after == 0
        && (!reinit_gsp || reinit_ok);
    let flr_ms = flr.map_or(0, |f| f.elapsed_ms);
    let flr_tp = flr.is_some_and(|f| f.trans_pending_cleared);
    let flr_id = flr.map_or_else(String::new, |f| format!("{:04x}:{:04x}", f.vendor, f.device));
    let devids_s: Vec<String> = summary.devids.iter().map(|d| format!("\"{d:#06x}\"")).collect();
    let evt_s = match summary.first_evt {
        Some(e) => format!("[\"{:#x}\",\"{:#x}\",\"{:#x}\",\"{:#x}\"]", e[0], e[1], e[2], e[3]),
        None => String::from("null"),
    };
    Ok(format!(
        "{{\"ok\":{},\"was_ready\":{},\"mmio_base\":\"{:#x}\",\"domid\":{},\"mapped_mib\":{},\"devids\":[{}],\"attach_wait_ok\":{},\"detach_wait_ok\":{},\"quiesce_ok\":{},\"flr_attempted\":{},\"flr_ok\":{},\"cmd_restored\":{},\"ram_reusable\":{},\"quarantined\":{},\"evt_count\":{},\"first_evt\":{},\"unload_ms\":{},\"unload\":\"{}\",\"flr_done\":{},\"flr_id\":\"{}\",\"flr_ms\":{},\"flr_tp_cleared\":{},\"boot0_after_flr\":\"{:#010x}\",\"gfw_ok\":{},\"gfw_ms\":{},\"reinit_ok\":{},\"reinit_ms\":{},\"reinit\":\"{}\",\"arena_bytes_after\":{}}}\n",
        ok,
        was_ready,
        info.mmio_base,
        summary.domid,
        summary.mapped_mib,
        devids_s.join(","),
        summary.attach_wait_ok,
        summary.detach_wait_ok,
        summary.quiesce_ok,
        summary.flr_attempted,
        summary.flr_ok,
        summary.cmd_restored,
        ram_reusable,
        is_quarantined(),
        summary.evt_count,
        evt_s,
        unload_ms,
        unload_note.replace('"', "'"),
        flr.is_some(),
        flr_id,
        flr_ms,
        flr_tp,
        boot0_after_flr,
        gfw_ok,
        gfw_ms,
        reinit_ok,
        reinit_ms,
        reinit_note.replace('"', "'"),
        arena_bytes_after,
    ))
}
