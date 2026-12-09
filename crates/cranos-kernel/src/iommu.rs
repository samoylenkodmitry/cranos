//! Bare-metal AMD-Vi (`IOMMU`) discovery, v1 4-level I/O page-table isolation, and exclusive
//! NVIDIA PCIe Function-Level Reset (FLR) handoff for disposable `SVM` micro-VMs.
//!
//! Register offsets, command ring encodings, and Device Table Entry (DTE) flags follow the
//! AMD I/O Virtualization Technology (IOMMU) specification and Linux `drivers/iommu/amd/`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};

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
const MAX_IOPT_PD_PAGES: usize = 4; // Up to 4 GiB via 2 MiB AMD-Vi v1 leaf PDEs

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

const DTE_FLAG_V: u64 = 1 << 0;
const DTE_FLAG_TV: u64 = 1 << 1;
const DTE_FLAG_IR: u64 = 1 << 61;
const DTE_FLAG_IW: u64 = 1 << 62;
const DTE_SYSMGT_ALL: u64 = 3 << 40; // Bits 105:104
const DTE_INT_BYPASS: u64 = (1 << 56) | (1 << 57) | (1 << 58) | (1 << 60) | (1 << 62) | (1 << 63);
const PASSTHROUGH_DOMID: u64 = 0x00FF;
const GUEST_GPU_DOMID: u16 = 1;
const ADDR_MASK_4K: u64 = 0x000F_FFFF_FFFF_F000;
const AMDV1_LEAF_2M_MASK: u64 = 0x000F_F000; // NextLevel=7 trailing ones bits 19:12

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
static COMPL_SEQ: AtomicU64 = AtomicU64::new(1);
static mut RINGS: Option<IommuRings> = None;

/// Discovered PCI function on the host NVIDIA GPU slot.
#[derive(Clone, Copy, Debug)]
pub struct PciFuncInfo {
    pub bus: u8,
    pub dev: u8,
    pub func: u8,
    pub vendor: u16,
    pub device: u16,
    pub flr_supported: bool,
}

impl PciFuncInfo {
    /// Returns the 16-bit PCI requester / AMD-Vi DeviceID (`bus << 8 | dev << 3 | func`).
    pub const fn devid(self) -> u16 {
        ((self.bus as u16) << 8) | ((self.dev as u16) << 3) | (self.func as u16)
    }
}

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

/// Outcome of a PCIe Function-Level Reset on one PCI function.
#[derive(Clone, Copy, Debug)]
pub struct FlrResult {
    pub vendor: u16,
    pub device: u16,
    pub elapsed_ms: u64,
    pub trans_pending_cleared: bool,
}

/// Telemetry emitted when releasing an active `GpuIsolationGuard`.
#[derive(Clone, Debug)]
pub struct IsolationSummary {
    pub domid: u16,
    pub mapped_mib: usize,
    pub devids: Vec<u16>,
    pub attach_wait_ok: bool,
    pub detach_wait_ok: bool,
    pub evt_count: u32,
    pub first_evt: Option<[u32; 4]>,
}

/// Active AMD-Vi isolation domain confining the NVIDIA GPU slot to one disposable guest RAM span.
pub struct GpuIsolationGuard {
    mmio_base: u64,
    dev_table_pa: u64,
    cmd_buf_pa: u64,
    evt_buf_pa: u64,
    sem_pa: u64,
    cmd_tail: u32,
    saved_devtab: u64,
    saved_cmd: u64,
    saved_evt: u64,
    saved_ctrl: u64,
    devids: Vec<u16>,
    mapped_mib: usize,
    attach_wait_ok: bool,
    released: bool,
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
        let flr_supported = pcie_cap.is_some_and(|c| (pci_read32(primary.bus, primary.dev, func, c + 4) & (1 << 28)) != 0);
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
                return Err(format!("IVHD device {bus:02x}:{dev:02x}.{func} vendor {vendor:#06x} != 0x1022"));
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

const fn passthrough_dte() -> [u64; 4] {
    [
        DTE_FLAG_V | DTE_FLAG_TV | DTE_FLAG_IR | DTE_FLAG_IW,
        PASSTHROUGH_DOMID | DTE_SYSMGT_ALL,
        DTE_INT_BYPASS,
        0,
    ]
}

const fn isolated_v1_dte(root_pml4_pa: u64, domid: u16) -> [u64; 4] {
    [
        DTE_FLAG_V | DTE_FLAG_TV | (4u64 << 9) | (root_pml4_pa & ADDR_MASK_4K) | DTE_FLAG_IR | DTE_FLAG_IW,
        (domid as u64) | DTE_SYSMGT_ALL,
        DTE_INT_BYPASS,
        0,
    ]
}

unsafe fn build_io_pt_2mib(rings: &IommuRings, guest_hpa: u64, size_bytes: usize) {
    let rw_present = (1u64 << 0) | DTE_FLAG_IR | DTE_FLAG_IW;
    unsafe {
        core::ptr::write_bytes(rings.io_pml4_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(rings.io_pdpt_pa as *mut u8, 0, 4096);
        write_volatile(
            rings.io_pml4_pa as *mut u64,
            rw_present | (3u64 << 9) | (rings.io_pdpt_pa & ADDR_MASK_4K),
        );
        let chunks = (size_bytes >> 21).min(MAX_IOPT_PD_PAGES * 512);
        let pds = chunks.div_ceil(512);
        for (pd_i, &pd_pa) in rings.io_pd_pas.iter().take(pds).enumerate() {
            core::ptr::write_bytes(pd_pa as *mut u8, 0, 4096);
            write_volatile(
                (rings.io_pdpt_pa as *mut u64).add(pd_i),
                rw_present | (2u64 << 9) | (pd_pa & ADDR_MASK_4K),
            );
        }
        for i in 0..chunks {
            let pd_pa = rings.io_pd_pas[i / 512];
            let slot = i % 512;
            let hpa = (guest_hpa + (i as u64) * (2 << 20)) & !0x1F_FFFFu64;
            let pde = rw_present | (7u64 << 9) | hpa | AMDV1_LEAF_2M_MASK;
            write_volatile((pd_pa as *mut u64).add(slot), pde);
        }
    }
}

impl GpuIsolationGuard {
    fn push_cmd(&mut self, d: [u32; 4]) {
        let ptr = (self.cmd_buf_pa + (self.cmd_tail as u64)) as *mut u32;
        unsafe {
            for (i, w) in d.iter().enumerate() {
                write_volatile(ptr.add(i), *w);
            }
        }
        self.cmd_tail = (self.cmd_tail + 16) & ((RING_BYTES as u32) - 1);
    }

    fn flush_devids_sync(&mut self) -> bool {
        let devids_copy = self.devids.clone();
        for devid in devids_copy {
            self.push_cmd([devid as u32, CMD_INV_DEV_ENTRY << 28, 0, 0]);
        }
        self.push_cmd([
            0,
            (CMD_INV_IOMMU_PAGES << 28) | (GUEST_GPU_DOMID as u32),
            (CMD_INV_ALL_ADDR as u32) | CMD_INV_PAGES_SIZE_PDE,
            (CMD_INV_ALL_ADDR >> 32) as u32,
        ]);
        let seq = COMPL_SEQ.fetch_add(1, Ordering::AcqRel);
        let sem_ptr = self.sem_pa as *mut u64;
        unsafe { write_volatile(sem_ptr, 0) };
        self.push_cmd([
            (self.sem_pa as u32) | CMD_COMPL_WAIT_STORE,
            (CMD_COMPL_WAIT << 28) | ((self.sem_pa >> 32) as u32),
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

    /// Isolates every active function of the host NVIDIA GPU slot into AMD-Vi domain `1`
    /// translating `[0, guest_bytes)` -> `[guest_hpa, guest_hpa + guest_bytes)` via 2 MiB leaves.
    pub fn attach(info: &IommuInfo, guest_hpa: u64, guest_bytes: usize) -> Result<Self, String> {
        if info.gpu_funcs.is_empty() {
            return Err(String::from("no NVIDIA PCI GPU functions found for IOMMU isolation"));
        }
        if (guest_hpa & 0x1F_FFFF) != 0 || guest_bytes < (2 << 20) || (guest_bytes & 0x1F_FFFF) != 0 {
            return Err(format!("guest RAM {guest_hpa:#x} ({guest_bytes:#x} B) must be 2 MiB aligned"));
        }
        if (info.ctrl & CONTROL_IOMMU_EN) != 0 {
            return Err(format!("AMD-Vi already active (ctrl={:#x})", info.ctrl));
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
        let devids: Vec<u16> = info.gpu_funcs.iter().map(|f| f.devid()).collect();
        let pt_dte = passthrough_dte();
        let gpu_dte = isolated_v1_dte(rings.io_pml4_pa, GUEST_GPU_DOMID);
        unsafe {
            build_io_pt_2mib(rings, guest_hpa, guest_bytes);
            for id in 0..=u16::MAX {
                write_dte(rings.dev_table_pa, id, pt_dte);
            }
            for &devid in &devids {
                write_dte(rings.dev_table_pa, devid, gpu_dte);
            }
            fence(Ordering::SeqCst);
            let saved_devtab = mmio_rd64(info.mmio_base, MMIO_DEV_TABLE_OFFSET);
            let saved_cmd = mmio_rd64(info.mmio_base, MMIO_CMD_BUF_OFFSET);
            let saved_evt = mmio_rd64(info.mmio_base, MMIO_EVT_BUF_OFFSET);
            let saved_ctrl = mmio_rd64(info.mmio_base, MMIO_CONTROL_OFFSET);
            let base_ctrl = saved_ctrl & !CONTROL_MANAGED_MASK;
            mmio_wr64(info.mmio_base, MMIO_CONTROL_OFFSET, base_ctrl);
            let dt_entry = rings.dev_table_pa | (((DEV_TABLE_BYTES >> 12) - 1) as u64);
            mmio_wr64(info.mmio_base, MMIO_DEV_TABLE_OFFSET, dt_entry);
            mmio_wr64(info.mmio_base, MMIO_CMD_BUF_OFFSET, rings.cmd_buf_pa | RING_LEN_FIELD_512);
            mmio_wr64(info.mmio_base, MMIO_CMD_HEAD_OFFSET, 0);
            mmio_wr64(info.mmio_base, MMIO_CMD_TAIL_OFFSET, 0);
            mmio_wr64(info.mmio_base, MMIO_EVT_BUF_OFFSET, rings.evt_buf_pa | RING_LEN_FIELD_512);
            mmio_wr64(info.mmio_base, MMIO_EVT_HEAD_OFFSET, 0);
            mmio_wr64(info.mmio_base, MMIO_EVT_TAIL_OFFSET, 0);
            mmio_wr64(info.mmio_base, MMIO_STATUS_OFFSET, 0);
            fence(Ordering::SeqCst);
            mmio_wr64(info.mmio_base, MMIO_CONTROL_OFFSET, base_ctrl | CONTROL_MANAGED_MASK);
            let mut guard = Self {
                mmio_base: info.mmio_base,
                dev_table_pa: rings.dev_table_pa,
                cmd_buf_pa: rings.cmd_buf_pa,
                evt_buf_pa: rings.evt_buf_pa,
                sem_pa: rings.sem_pa,
                cmd_tail: 0,
                saved_devtab,
                saved_cmd,
                saved_evt,
                saved_ctrl,
                devids,
                mapped_mib: guest_bytes >> 20,
                attach_wait_ok: false,
                released: false,
            };
            guard.attach_wait_ok = guard.flush_devids_sync();
            Ok(guard)
        }
    }

    fn teardown(&mut self) -> IsolationSummary {
        let pt_dte = passthrough_dte();
        for &devid in &self.devids {
            unsafe { write_dte(self.dev_table_pa, devid, pt_dte) };
        }
        let detach_wait_ok = self.flush_devids_sync();
        let (evt_head, evt_tail) = unsafe {
            (
                (mmio_rd64(self.mmio_base, MMIO_EVT_HEAD_OFFSET) & 0x7FF0) as u32,
                (mmio_rd64(self.mmio_base, MMIO_EVT_TAIL_OFFSET) & 0x7FF0) as u32,
            )
        };
        let evt_count = evt_tail.wrapping_sub(evt_head).min(RING_BYTES as u32) / 16;
        let first_evt = if evt_count > 0 {
            let p = (self.evt_buf_pa + evt_head as u64) as *const u32;
            Some(unsafe { [read_volatile(p), read_volatile(p.add(1)), read_volatile(p.add(2)), read_volatile(p.add(3))] })
        } else {
            None
        };
        unsafe {
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, self.saved_ctrl & !CONTROL_MANAGED_MASK);
            mmio_wr64(self.mmio_base, MMIO_DEV_TABLE_OFFSET, self.saved_devtab);
            mmio_wr64(self.mmio_base, MMIO_CMD_BUF_OFFSET, self.saved_cmd);
            mmio_wr64(self.mmio_base, MMIO_EVT_BUF_OFFSET, self.saved_evt);
            mmio_wr64(self.mmio_base, MMIO_CONTROL_OFFSET, self.saved_ctrl);
        }
        self.released = true;
        IOMMU_BUSY.store(false, Ordering::Release);
        IsolationSummary {
            domid: GUEST_GPU_DOMID,
            mapped_mib: self.mapped_mib,
            devids: self.devids.clone(),
            attach_wait_ok: self.attach_wait_ok,
            detach_wait_ok,
            evt_count,
            first_evt,
        }
    }

    /// Restores passthrough DTEs, disables AMD-Vi translation, and returns hardware wait/event telemetry.
    pub fn release(mut self) -> IsolationSummary {
        self.teardown()
    }
}

impl Drop for GpuIsolationGuard {
    fn drop(&mut self) {
        if !self.released {
            let _ = self.teardown();
        }
    }
}

/// Executes a PCIe Base Spec §6.6.2 Function-Level Reset on `bus:dev.func`, saving and restoring
/// the type-0 BAR, command, interrupt, and PCIe `DevCtl` registers around the 105 ms recovery window.
pub fn pcie_flr(bus: u8, dev: u8, func: u8) -> Result<FlrResult, String> {
    let cap = find_pci_cap(bus, dev, func, PCI_CAP_ID_PCIE)
        .ok_or_else(|| format!("{bus:02x}:{dev:02x}.{func} has no PCIe capability"))?;
    let dev_cap = pci_read32(bus, dev, func, cap + 0x04);
    if (dev_cap & (1 << 28)) == 0 {
        return Err(format!("{bus:02x}:{dev:02x}.{func} does not advertise FLReset+"));
    }
    let t0 = cpu::now_nanos();
    let saved_cmd = pci_read16(bus, dev, func, 0x04);
    let saved_cl_lat = pci_read32(bus, dev, func, 0x0C);
    let mut saved_bars = [0u32; 6];
    for (i, slot) in saved_bars.iter_mut().enumerate() {
        *slot = pci_read32(bus, dev, func, 0x10 + (i as u8) * 4);
    }
    let saved_rom = pci_read32(bus, dev, func, 0x30);
    let saved_int = pci_read32(bus, dev, func, 0x3C);
    let saved_dev_ctl = pci_read16(bus, dev, func, cap + 0x08);

    // Silence INTx, Bus Master, Memory, and I/O transactions before issuing InitiateFLR.
    pci_write16(bus, dev, func, 0x04, 0x0400);
    let tp_start = cpu::now_nanos();
    let mut trans_pending_cleared = false;
    while cpu::now_nanos().saturating_sub(tp_start) < 100_000_000 {
        if (pci_read16(bus, dev, func, cap + 0x0A) & (1 << 5)) == 0 {
            trans_pending_cleared = true;
            break;
        }
        cpu::busy_wait_us(500);
    }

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
    pci_write16(bus, dev, func, 0x04, saved_cmd);
    cpu::busy_wait_us(5_000);

    Ok(FlrResult {
        vendor,
        device,
        elapsed_ms: cpu::now_nanos().saturating_sub(t0) / 1_000_000,
        trans_pending_cleared,
    })
}

/// Formats firmware AMD-Vi `IVRS` capability and NVIDIA GPU `FLReset+` state as JSON.
pub fn status_json() -> String {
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
                "{{\"ok\":true,\"ivrs_len\":{},\"ivhd_type\":\"{:#04x}\",\"devid\":\"{:#06x}\",\"cap_off\":\"{:#04x}\",\"mmio_base\":\"{:#x}\",\"va_bits\":{},\"pa_bits\":{},\"efr_sup\":{},\"ctrl\":\"{:#x}\",\"status\":\"{:#x}\",\"efr\":\"{:#x}\",\"gpu_funcs\":[{}]}}\n",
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
        Err(err) => format!("{{\"ok\":false,\"error\":\"{}\"}}\n", err.replace('"', "'")),
    }
}

/// Exercises exclusive RTX GPU handoff end-to-end: unloads active LLM/GSP state, isolates all
/// GPU PCI functions inside an AMD-Vi domain mapped over disposable guest RAM, verifies live
/// command-ring `COMPLETION_WAIT` invalidations, restores passthrough + disables AMD-Vi, runs
/// PCIe Function-Level Reset on function `0`, frees guest RAM, and optionally re-initializes GSP.
pub fn handoff_gpu_roundtrip(mem_mib: usize, do_flr: bool, reinit_gsp: bool) -> Result<String, String> {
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

    let bytes = mem_mib.clamp(4, MAX_IOPT_PD_PAGES * 1024) << 20;
    let summary = {
        let ram = DisposableGuestRam::allocate(bytes)?;
        let guard = GpuIsolationGuard::attach(&info, ram.phys_base, ram.size_bytes)?;
        guard.release()
    };
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let flr = if do_flr {
        Some(pcie_flr(primary.bus, primary.dev, primary.func)?)
    } else {
        None
    };
    let (boot0_after_flr, gfw_ok, gfw_ms) = if bar0 != 0 {
        let b0 = unsafe { read_volatile((bar0 + NV_PMC_BOOT_0) as *const u32) };
        let (ok_g, ms_g, _, _) = crate::nvgpu::wait_gfw_boot_ok(bar0);
        (b0, ok_g, ms_g)
    } else {
        (0, false, 0)
    };

    let (reinit_ok, reinit_ms, reinit_note) = if reinit_gsp {
        let t_re = cpu::now_nanos();
        match crate::nvgpu::init_gsp() {
            Ok(msg) => (true, cpu::now_nanos().saturating_sub(t_re) / 1_000_000, msg),
            Err(err) => (false, cpu::now_nanos().saturating_sub(t_re) / 1_000_000, err),
        }
    } else {
        (true, 0, String::from("skipped"))
    };

    let ok = summary.attach_wait_ok
        && summary.detach_wait_ok
        && summary.evt_count == 0
        && arena_bytes_after == 0
        && (!reinit_gsp || reinit_ok);
    let flr_ms = flr.map_or(0, |f| f.elapsed_ms);
    let flr_tp = flr.is_some_and(|f| f.trans_pending_cleared);
    let flr_id = flr.map_or_else(String::new, |f| format!("{:04x}:{:04x}", f.vendor, f.device));
    let devids_s: Vec<String> = summary.devids.iter().map(|d| format!("\"{d:#06x}\"")).collect();
    let evt_s = match summary.first_evt {
        Some(e) => format!("[{:#x},{:#x},{:#x},{:#x}]", e[0], e[1], e[2], e[3]),
        None => String::from("null"),
    };
    Ok(format!(
        "{{\"ok\":{},\"was_ready\":{},\"mmio_base\":\"{:#x}\",\"domid\":{},\"mapped_mib\":{},\"devids\":[{}],\"attach_wait_ok\":{},\"detach_wait_ok\":{},\"evt_count\":{},\"first_evt\":{},\"unload_ms\":{},\"unload\":\"{}\",\"flr_done\":{},\"flr_id\":\"{}\",\"flr_ms\":{},\"flr_tp_cleared\":{},\"boot0_after_flr\":\"{:#010x}\",\"gfw_ok\":{},\"gfw_ms\":{},\"reinit_ok\":{},\"reinit_ms\":{},\"reinit\":\"{}\",\"arena_bytes_after\":{}}}\n",
        ok,
        was_ready,
        info.mmio_base,
        summary.domid,
        summary.mapped_mib,
        devids_s.join(","),
        summary.attach_wait_ok,
        summary.detach_wait_ok,
        summary.evt_count,
        evt_s,
        unload_ms,
        unload_note.replace('"', "'"),
        do_flr,
        flr_id,
        flr_ms,
        flr_tp,
        boot0_after_flr,
        gfw_ok,
        gfw_ms,
        reinit_ok,
        reinit_ms,
        reinit_note.replace('"', "'"),
        arena_bytes_after
    ))
}
