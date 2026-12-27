//! Bare-metal PCIe passthrough runtime bridging [`cranos_runtime::pci_passthrough`] and
//! [`cranos_runtime::npt_plan`] into CranOS's AMD `SVM` hypervisor (`svm.rs`, `npt.rs`).
//!
//! Responsibilities:
//! - Quiesced physical GPU slot discovery (`07:00.0..3` -> virtual `00:01.0..3`) with interrupts
//!   masked across the brief BAR size-probe window and immediate BAR/ROM restoration.
//! - Live NPT synchronization via [`NptTable::apply_diff`] whenever guest PCI `COMMAND` or BAR
//!   registers change, carving 4 KiB MSI-X trap holes and excluding reserved/ECAM windows.
//! - Virtual PCI Type-1 (`0xCF8`/`0xCFC..=0xCFF`) and virtual ECAM (`0xF800_0000..0xF810_0000`,
//!   advertised via AMD `MSR_FAM10H_MMIO_CONF_BASE = 0xC001_0058`) config-space access.
//! - Physical MSI / MSI-X reprogramming to host BSP LAPIC vectors (`idt::GPU_MSI_VECTOR_BASE`)
//!   and host-to-guest interrupt forwarding via `VMCB_EVENTINJ`.

use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::ops::Range;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::gpu_audio_session_hotpath::retain_non_ecam_bar_mappings;
use cranos_runtime::iommu_domain::{
    PCI_CMD_BUS_MASTER, PCI_CMD_INTX_DISABLE, PCI_CMD_MEM_SPACE, PciFuncInfo,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::{
    extract_primary_bar1_mapping, extract_primary_bar1_spec, first_pending_guest_vector,
    format_invalid_host_pci_bdf_err, format_invalid_pci_vendor_err, msix_trap_table_window,
    pop_next_set_slot,
};
use cranos_runtime::npt_plan::{NptPlan, PAGE_4K};
use cranos_runtime::pci_passthrough::{
    AccessWidth, BarKind, BarMapping, BarSpec, ConfigWriteEffect, HostConfigBackend, MsiCapSpec,
    MsixCapSpec, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PassthroughFuncSpec, PciAddress,
    PciPassthroughBus,
};

use crate::idt::{self, GPU_MSI_VECTOR_BASE, GPU_MSI_VECTOR_COUNT};
use crate::npt::NptTable;
use crate::pci::{pci_read32, pci_write32};
use crate::ring0;
use crate::smp;

/// Guest physical base of the virtual Bus-0 PCIe ECAM window (`1 MiB` for 32 devices x 8 funcs).
pub const VIRTUAL_ECAM_BASE: u64 = 0xF800_0000;
/// Size of the virtual Bus-0 PCIe ECAM window (`1 MiB`).
pub const VIRTUAL_ECAM_SIZE: u64 = 0x0010_0000;
/// Exclusive guest physical end of the virtual ECAM window.
pub const VIRTUAL_ECAM_END: u64 = VIRTUAL_ECAM_BASE + VIRTUAL_ECAM_SIZE;
/// AMD Family 10h+ `MSR_FAM10H_MMIO_CONF_BASE` exposing virtual ECAM even under `acpi=off`.
pub const MSR_FAM10H_MMIO_CONF_BASE: u32 = 0xC001_0058;
/// Encoded value for `MSR_FAM10H_MMIO_CONF_BASE`: `Enable=1`, `BusRange=0` (`1` bus = `1 MiB`).
pub const VIRTUAL_ECAM_MSR_VALUE: u64 = VIRTUAL_ECAM_BASE | 1;

const VIRTUAL_GPU_DEV: u8 = 1;

static NEXT_GPU_INSTANCE: AtomicU64 = AtomicU64::new(1);
static ACTIVE_GPU_INSTANCE: AtomicU64 = AtomicU64::new(0);

fn pci_read16(bus: u8, dev: u8, func: u8, off: u8) -> u16 {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    ((pci_read32(bus, dev, func, aligned) >> shift) & 0xFFFF) as u16
}

fn pci_write16(bus: u8, dev: u8, func: u8, off: u8, val: u16) {
    let aligned = off & 0xFC;
    let shift = ((off & 2) as u32) * 8;
    let cur = pci_read32(bus, dev, func, aligned);
    let next = (cur & !(0xFFFFu32 << shift)) | ((val as u32) << shift);
    pci_write32(bus, dev, func, aligned, next);
}

#[derive(Clone, Debug)]
struct HostFuncMeta {
    guest_addr: PciAddress,
    host_addr: PciAddress,
    bars: [Option<BarSpec>; 6],
    msi: Option<MsiCapSpec>,
    msix: Option<MsixCapSpec>,
    ecam_phys: Option<u64>,
    msix_table_mapped: bool,
}

#[derive(Clone, Copy, Debug)]
struct ActiveMsixTrap {
    guest_addr: PciAddress,
    bar_index: u8,
    guest_base: u64,
    host_base: u64,
    trap_start: u64,
    trap_end: u64,
    table_start_in_bar: u64,
    table_end_in_bar: u64,
    writable: bool,
    host_shared_mapped: bool,
}

enum BackendKind {
    BareMetal(BareMetalPciBackend),
    Synthetic,
}

struct BareMetalPciBackend {
    allowed: Vec<PciAddress>,
    may_reset: bool,
}

impl HostConfigBackend for BareMetalPciBackend {
    fn write_pci_command(&mut self, addr: PciAddress, cmd: u16) {
        if self.allowed.contains(&addr) {
            pci_write16(addr.bus, addr.dev, addr.func, 0x04, cmd);
        }
    }

    fn reset_function(&mut self, addr: PciAddress) -> bool {
        if !self.may_reset || !self.allowed.contains(&addr) {
            return false;
        }
        let result = crate::iommu::pcie_flr(addr.bus, addr.dev, addr.func);
        // A card that lives has its number, its command bits and its address again.
        let now = [0x00, 0x04, 0x10].map(|at| pci_read32(addr.bus, addr.dev, addr.func, at));
        crate::kprintln!("[pci-passthrough] the guest resets {addr:?}: {result:?}, id, command, BAR0: {now:x?}");
        result.is_ok()
    }
}

struct NoopPciBackend;

impl HostConfigBackend for NoopPciBackend {
    fn write_pci_command(&mut self, _addr: PciAddress, _cmd: u16) {}
}

impl BackendKind {
    fn as_bare_metal(&self) -> bool {
        matches!(self, Self::BareMetal(_))
    }
}

/// Discovers physical PCI BAR sizes, Expansion ROM, MSI/MSI-X capabilities, and 256-byte config
/// snapshots for all functions on the quiesced host NVIDIA GPU slot (`funcs`).
///
/// Must only be called after host GSP/LLM state is unloaded and while no host thread writes to
/// GPU MMIO/GOP registers. Masks host interrupts across the brief BAR size-probe sequence and
/// leaves `BUS_MASTER = 0` and `INTX_DISABLE = 1` until AMD-Vi isolation is active.
pub fn discover_gpu_slot_specs(funcs: &[PciFuncInfo]) -> Result<Vec<PassthroughFuncSpec>, String> {
    if funcs.is_empty() {
        return Err(String::from("no host GPU PCI functions available for passthrough"));
    }
    let mut specs = Vec::with_capacity(funcs.len());
    for f in funcs {
        let host_addr = PciAddress::new(f.bus, f.dev, f.func)
            .ok_or_else(|| format_invalid_host_pci_bdf_err(f.bus, f.dev, f.func))?;
        let mut config_snapshot = [0u8; 256];
        for dword_idx in 0..64u8 {
            let off = dword_idx * 4;
            let val = pci_read32(f.bus, f.dev, f.func, off);
            config_snapshot[off as usize..off as usize + 4].copy_from_slice(&val.to_le_bytes());
        }
        let id = u32::from_le_bytes([
            config_snapshot[0],
            config_snapshot[1],
            config_snapshot[2],
            config_snapshot[3],
        ]);
        let vendor_id = (id & 0xFFFF) as u16;
        let device_id = (id >> 16) as u16;
        if vendor_id == 0xFFFF || vendor_id == 0 {
            return Err(format_invalid_pci_vendor_err(
                f.bus, f.dev, f.func, vendor_id,
            ));
        }

        let (bars, rom) = probe_bars_and_rom_quiesced(f.bus, f.dev, f.func);
        let (msi, msix) = parse_interrupt_caps(&config_snapshot);

        let subsys_vendor_id = u16::from_le_bytes([config_snapshot[0x2C], config_snapshot[0x2D]]);
        let subsys_id = u16::from_le_bytes([config_snapshot[0x2E], config_snapshot[0x2F]]);

        specs.push(PassthroughFuncSpec {
            guest_dev: VIRTUAL_GPU_DEV,
            guest_func: f.func,
            host_addr,
            vendor_id,
            device_id,
            revision_id: config_snapshot[0x08],
            prog_if: config_snapshot[0x09],
            subclass: config_snapshot[0x0A],
            class_code: config_snapshot[0x0B],
            subsys_vendor_id,
            subsys_id,
            interrupt_pin: config_snapshot[0x3D],
            bars,
            rom,
            msi,
            msix,
            config_snapshot,
        });
    }
    Ok(specs)
}

fn probe_bars_and_rom_quiesced(
    bus: u8,
    dev: u8,
    func: u8,
) -> (Vec<BarSpec>, Option<(u64, u64)>) {
    let mut bars = Vec::with_capacity(6);
    let rom;

    let saved_rflags: u64;
    unsafe {
        asm!("pushfq; pop {}; cli", out(reg) saved_rflags, options(nomem));
    }

    let orig_cmd = pci_read16(bus, dev, func, 0x04);
    pci_write16(bus, dev, func, 0x04, PCI_CMD_INTX_DISABLE);

    let mut idx = 0u8;
    while idx < 6 {
        let reg = 0x10 + idx * 4;
        let orig_lo = pci_read32(bus, dev, func, reg);
        pci_write32(bus, dev, func, reg, 0xFFFF_FFFF);
        let mask_lo = pci_read32(bus, dev, func, reg);
        pci_write32(bus, dev, func, reg, orig_lo);

        if mask_lo == 0 || mask_lo == 0xFFFF_FFFF {
            idx += 1;
            continue;
        }

        if (orig_lo & 1) != 0 {
            let masked = (mask_lo & 0xFFFF_FFFC)
                | if (mask_lo & 0xFFFF_0000) == 0 {
                    0xFFFF_0000
                } else {
                    0
                };
            let size = (!masked).wrapping_add(1) as u64;
            let host_base = (orig_lo & 0xFFFF_FFFC) as u64;
            if size != 0 && size.is_power_of_two() && host_base != 0 {
                bars.push(BarSpec {
                    index: idx,
                    kind: BarKind::Io,
                    host_base,
                    size,
                });
            }
            idx += 1;
        } else {
            let bar_type = (orig_lo >> 1) & 0x03;
            let prefetchable = (orig_lo & (1 << 3)) != 0;
            if bar_type == 2 && idx <= 4 {
                let reg_hi = reg + 4;
                let orig_hi = pci_read32(bus, dev, func, reg_hi);
                pci_write32(bus, dev, func, reg_hi, 0xFFFF_FFFF);
                let mask_hi = pci_read32(bus, dev, func, reg_hi);
                pci_write32(bus, dev, func, reg_hi, orig_hi);

                let mask64 = ((mask_hi as u64) << 32) | ((mask_lo & !0xF) as u64);
                let size = (!mask64).wrapping_add(1);
                let host_base = ((orig_hi as u64) << 32) | ((orig_lo & !0xF) as u64);
                if size >= PAGE_4K && size.is_power_of_two() && host_base != 0 {
                    bars.push(BarSpec {
                        index: idx,
                        kind: BarKind::Mem64 { prefetchable },
                        host_base,
                        size,
                    });
                }
                idx += 2;
            } else {
                let mask32 = mask_lo & !0xF;
                let size = (!mask32).wrapping_add(1) as u64;
                let host_base = (orig_lo & !0xF) as u64;
                if size >= PAGE_4K && size.is_power_of_two() && host_base != 0 {
                    bars.push(BarSpec {
                        index: idx,
                        kind: BarKind::Mem32 { prefetchable },
                        host_base,
                        size,
                    });
                }
                idx += 1;
            }
        }
    }

    let orig_rom = pci_read32(bus, dev, func, 0x30);
    pci_write32(bus, dev, func, 0x30, 0xFFFF_F800);
    let mask_rom = pci_read32(bus, dev, func, 0x30);
    pci_write32(bus, dev, func, 0x30, orig_rom);
    let rom_mask = mask_rom & 0xFFFF_F800;
    let rom_base = (orig_rom & 0xFFFF_F800) as u64;
    if rom_mask != 0 && rom_mask != 0xFFFF_F800 && rom_base != 0 {
        let rom_size = (!rom_mask).wrapping_add(1) as u64;
        rom = (rom_size >= PAGE_4K && rom_size.is_power_of_two()).then_some((rom_base, rom_size));
    } else {
        rom = None;
    }

    // Restore Memory/IO decode while keeping Bus Master silenced until IOMMU attach activates it.
    pci_write16(
        bus,
        dev,
        func,
        0x04,
        (orig_cmd & !PCI_CMD_BUS_MASTER) | PCI_CMD_INTX_DISABLE,
    );

    if (saved_rflags & 0x200) != 0 {
        unsafe { asm!("sti", options(nomem, nostack)) };
    }

    (bars, rom)
}

fn parse_interrupt_caps(cfg: &[u8; 256]) -> (Option<MsiCapSpec>, Option<MsixCapSpec>) {
    let status = u16::from_le_bytes([cfg[0x06], cfg[0x07]]);
    if (status & (1 << 4)) == 0 {
        return (None, None);
    }
    let mut msi = None;
    let mut msix = None;
    let mut ptr = cfg[0x34] & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 || (ptr as usize) + 4 > 256 {
            break;
        }
        let id = cfg[ptr as usize];
        let next = cfg[ptr as usize + 1] & 0xFC;
        if id == PCI_CAP_ID_MSI && msi.is_none() {
            let ctrl = u16::from_le_bytes([cfg[ptr as usize + 2], cfg[ptr as usize + 3]]);
            msi = Some(MsiCapSpec {
                cap_offset: ptr,
                is_64bit: (ctrl & (1 << 7)) != 0,
                per_vector_masking: (ctrl & (1 << 8)) != 0,
                max_vectors_log2: ((ctrl >> 1) & 0x07) as u8,
            });
        } else if id == PCI_CAP_ID_MSIX && msix.is_none() && (ptr as usize) + 12 <= 256 {
            let ctrl = u16::from_le_bytes([cfg[ptr as usize + 2], cfg[ptr as usize + 3]]);
            let table_reg = u32::from_le_bytes([
                cfg[ptr as usize + 4],
                cfg[ptr as usize + 5],
                cfg[ptr as usize + 6],
                cfg[ptr as usize + 7],
            ]);
            let pba_reg = u32::from_le_bytes([
                cfg[ptr as usize + 8],
                cfg[ptr as usize + 9],
                cfg[ptr as usize + 10],
                cfg[ptr as usize + 11],
            ]);
            msix = Some(MsixCapSpec {
                cap_offset: ptr,
                table_size: (ctrl & 0x07FF) + 1,
                table_bar: (table_reg & 0x07) as u8,
                table_offset: table_reg & !0x07,
                pba_bar: (pba_reg & 0x07) as u8,
                pba_offset: pba_reg & !0x07,
            });
        }
        if next == 0 || next == ptr {
            break;
        }
        ptr = next;
    }
    (msi, msix)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RouteKey {
    guest_addr: PciAddress,
    /// `None` for legacy MSI, `Some(entry_idx)` for MSI-X table entry.
    entry_idx: Option<u16>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlotBinding {
    key: RouteKey,
    guest_vector: u8,
    guest_dest: u8,
    guest_logical: bool,
}

/// RAII claim on `ACTIVE_GPU_INSTANCE` acquired BEFORE any physical PCI BAR probing.
struct ActiveGpuClaim(u64);

impl ActiveGpuClaim {
    fn acquire() -> Result<Self, String> {
        let instance_id = NEXT_GPU_INSTANCE.fetch_add(1, Ordering::AcqRel);
        if ACTIVE_GPU_INSTANCE
            .compare_exchange(0, instance_id, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(String::from("bare-metal GPU passthrough runtime already active"));
        }
        Ok(Self(instance_id))
    }

    fn into_id(self) -> u64 {
        let id = self.0;
        core::mem::forget(self);
        id
    }
}

impl Drop for ActiveGpuClaim {
    fn drop(&mut self) {
        let _ = ACTIVE_GPU_INSTANCE.compare_exchange(
            self.0,
            0,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }
}

/// Active PCIe passthrough runtime owned by one AMD `SVM` guest session.
pub struct GpuPassthroughRuntime {
    instance_id: u64,
    bus: PciPassthroughBus,
    backend: BackendKind,
    funcs: Vec<HostFuncMeta>,
    guest_ram_bytes: u64,
    current_plan: NptPlan,
    next_plan_scratch: NptPlan,
    diff_scratch: cranos_runtime::npt_plan::NptDiff,
    active_traps: Vec<ActiveMsixTrap>,
    mappings_scratch: Vec<BarMapping>,
    claimed_scratch: Vec<Range<u64>>,
    desired_routes_scratch: Vec<(RouteKey, u8, u8, bool)>,
    slot_bindings: [Option<SlotBinding>; GPU_MSI_VECTOR_COUNT],
    cached_primary_bar1: Option<(Range<u64>, u64)>,
    synthetic_pending_slots: u32,
    pending_guest_vectors: [u64; 4],
    npt_sync_count: u32,
    msix_trap_exits: u32,
    msi_target_apic_id: u32,
    silenced: bool,
}

impl GpuPassthroughRuntime {
    /// Attaches bare-metal host GPU functions (already isolated inside an active
    /// [`crate::iommu::GpuIsolationGuard`]) to `npt`, installing initial active BAR mappings.
    ///
    /// With `may_reset` the guest can reset its card. The memory of the card is then lost.
    pub fn attach_bare_metal(
        funcs: &[PciFuncInfo],
        may_reset: bool,
        guest_ram_bytes: u64,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<Self, String> {
        // Claim exclusive GPU ownership BEFORE probing physical BARs so a rejected second attach
        // performs zero PCI config writes on the active GPU.
        let claim = ActiveGpuClaim::acquire()?;
        let specs = discover_gpu_slot_specs(funcs)?;
        let allowed: Vec<PciAddress> = specs.iter().map(|s| s.host_addr).collect();
        let instance_id = claim.into_id();
        let mut rt = match Self::from_specs(
            instance_id,
            specs,
            BackendKind::BareMetal(BareMetalPciBackend { allowed, may_reset }),
            true,
            guest_ram_bytes,
        ) {
            Ok(rt) => rt,
            Err(err) => {
                let _ = ACTIVE_GPU_INSTANCE.compare_exchange(
                    instance_id,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                return Err(err);
            }
        };
        // Ensure physical MSI/MSI-X start disabled before clearing any stale host IRQ latches
        // from a prior cancelled service instance.
        rt.disable_all_physical_interrupts();
        idt::clear_gpu_msi_pending();
        if let Err(err) = rt.sync_npt(npt, flush_tlb) {
            // Drop silences hardware and releases ACTIVE_GPU_INSTANCE.
            return Err(err);
        }
        Ok(rt)
    }

    /// Creates a synthetic passthrough runtime (no physical PCI hardware writes) for live
    /// nested-SVM / QEMU integration testing of NPT BAR mapping, ECAM, and MSI-X traps.
    pub fn new_synthetic(
        specs: Vec<PassthroughFuncSpec>,
        guest_ram_bytes: u64,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<Self, String> {
        let mut rt = Self::from_specs(0, specs, BackendKind::Synthetic, true, guest_ram_bytes)?;
        rt.sync_npt(npt, flush_tlb)?;
        Ok(rt)
    }

    fn from_specs(
        instance_id: u64,
        specs: Vec<PassthroughFuncSpec>,
        backend: BackendKind,
        iommu_isolated: bool,
        guest_ram_bytes: u64,
    ) -> Result<Self, String> {
        let bare_metal = backend.as_bare_metal();
        let funcs: Vec<HostFuncMeta> = specs
            .iter()
            .map(|s| {
                let mut bars = [None; 6];
                for b in &s.bars {
                    if let Some(slot) = bars.get_mut(b.index as usize) {
                        *slot = Some(*b);
                    }
                }
                let ecam_phys = if bare_metal {
                    ring0::map_ecam_func_uc(s.host_addr.bus, s.host_addr.dev, s.host_addr.func)
                } else {
                    None
                };
                let msix_table_mapped = if !bare_metal {
                    true
                } else if let Some(msix) = s.msix
                    && let Some(bar) = bars
                        .get(msix.table_bar as usize)
                        .and_then(|slot| *slot)
                        .filter(|b| b.kind != BarKind::Io)
                {
                    let table_pa = bar.host_base.saturating_add(msix.table_offset as u64);
                    let table_bytes = (msix.table_size as u64) * 16;
                    if table_pa != 0
                        && (msix.table_offset as u64).saturating_add(table_bytes) <= bar.size
                    {
                        ring0::map_mmio_uc(
                            table_pa & !0xFFF,
                            ((table_pa & 0xFFF) + table_bytes + 0xFFF) & !0xFFF,
                        )
                        .is_ok()
                    } else {
                        false
                    }
                } else {
                    false
                };
                HostFuncMeta {
                    guest_addr: PciAddress {
                        bus: 0,
                        dev: s.guest_dev,
                        func: s.guest_func,
                    },
                    host_addr: s.host_addr,
                    bars,
                    msi: s.msi,
                    msix: s.msix,
                    ecam_phys,
                    msix_table_mapped,
                }
            })
            .collect();
        let bus = PciPassthroughBus::new(specs, iommu_isolated)?;
        let mut rt = Self {
            instance_id,
            bus,
            backend,
            funcs,
            guest_ram_bytes,
            current_plan: NptPlan::default(),
            next_plan_scratch: NptPlan::default(),
            diff_scratch: cranos_runtime::npt_plan::NptDiff {
                unmap_guest_ranges: Vec::new(),
                map_spans: Vec::new(),
            },
            active_traps: Vec::new(),
            mappings_scratch: Vec::with_capacity(16),
            claimed_scratch: Vec::with_capacity(16),
            desired_routes_scratch: Vec::with_capacity(GPU_MSI_VECTOR_COUNT),
            slot_bindings: [None; GPU_MSI_VECTOR_COUNT],
            cached_primary_bar1: None,
            synthetic_pending_slots: 0,
            pending_guest_vectors: [0; 4],
            npt_sync_count: 0,
            msix_trap_exits: 0,
            msi_target_apic_id: smp::bsp_apic_id(),
            silenced: false,
        };
        rt.refresh_primary_bar1_cache();
        Ok(rt)
    }

    fn refresh_primary_bar1_cache(&mut self) {
        self.bus.active_mmio_mappings_into(
            self.guest_ram_bytes,
            &mut self.mappings_scratch,
            &mut self.claimed_scratch,
        );
        self.cached_primary_bar1 = extract_primary_bar1_mapping(&self.mappings_scratch);
    }

    /// Routes physical GPU MSI / MSI-X interrupts to a specific host Local APIC ID
    /// (for example, a dedicated AP core running the GPU-service micro-VM).
    pub fn set_msi_target_apic_id(&mut self, apic_id: u32) {
        self.msi_target_apic_id = apic_id;
    }

    /// Number of dynamic NPT diff transitions executed during this guest session.
    pub const fn npt_sync_count(&self) -> u32 {
        self.npt_sync_count
    }

    /// Number of trapped guest MMIO accesses inside MSI-X trap windows.
    pub const fn msix_trap_exits(&self) -> u32 {
        self.msix_trap_exits
    }

    /// Returns the currently active prefetchable BAR1 `(guest_gpa_range, host_hpa)` on GPU
    /// function 0 (VRAM host-visible aperture) when enabled by the GPU-service VM.
    pub fn primary_bar1_mapping(&self) -> Option<(Range<u64>, u64)> {
        self.cached_primary_bar1
            .as_ref()
            .map(|(range, host_base)| (range.start..range.end, *host_base))
    }

    /// Returns the configured prefetchable BAR1 `(initial_guest_base, host_base, size)` on GPU
    /// function 0 even before guest PCI enumeration enables `PCI_COMMAND.MEM_SPACE`.
    pub fn primary_bar1_spec(&self) -> Option<(u64, u64, u64)> {
        self.funcs
            .iter()
            .find(|f| f.guest_addr.func == 0)
            .and_then(|f| extract_primary_bar1_spec(&f.bars))
    }

    /// Returns whether a trapped `VMEXIT_NPF` address belongs to virtual ECAM or an MSI-X trap.
    pub fn handles_mmio(&self, gpa: u64) -> bool {
        (VIRTUAL_ECAM_BASE..VIRTUAL_ECAM_END).contains(&gpa) || self.find_trap(gpa).is_some()
    }

    /// Handles a guest PCI Type-1 I/O port read (`0xCF8` or `0xCFC..=0xCFF`).
    pub fn io_read(&self, port: u16, width: AccessWidth) -> Option<u32> {
        match port {
            0x0CF8 => Some(self.bus.read_cf8() & width.mask()),
            0x0CFC..=0x0CFF => Some(self.bus.read_cfc((port - 0x0CFC) as u8, width)),
            _ => None,
        }
    }

    /// Handles a guest PCI Type-1 I/O port write (`0xCF8` 32-bit or `0xCFC..=0xCFF`).
    ///
    /// Returns `true` when the port was claimed by PCI passthrough (`0x0CF9` 1-byte reset is left
    /// unclaimed so guest reboot handling in `svm.rs` continues to work).
    pub fn io_write(
        &mut self,
        port: u16,
        width: AccessWidth,
        val: u32,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<bool, String> {
        match port {
            0x0CF8 if width == AccessWidth::Dword => {
                self.bus.write_cf8(val);
                Ok(true)
            }
            0x0CFC..=0x0CFF => {
                let off = (port - 0x0CFC) as u8;
                let reg_aligned = (self.bus.read_cf8() & 0xFC) as u8;
                let effect = match &mut self.backend {
                    BackendKind::BareMetal(b) => self.bus.write_cfc(off, width, val, b),
                    BackendKind::Synthetic => self.bus.write_cfc(off, width, val, &mut NoopPciBackend),
                };
                self.apply_config_effect(reg_aligned, effect, npt, flush_tlb)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Handles a trapped MMIO read (`VMEXIT_NPF`) in virtual ECAM or an active MSI-X trap page.
    pub fn mmio_read(&mut self, gpa: u64, width: AccessWidth) -> u32 {
        if (VIRTUAL_ECAM_BASE..VIRTUAL_ECAM_END).contains(&gpa) {
            let off = gpa - VIRTUAL_ECAM_BASE;
            let dev = ((off >> 15) & 0x1F) as u8;
            let func = ((off >> 12) & 0x07) as u8;
            let reg = (off & 0xFFF) as u16;
            let addr = PciAddress { bus: 0, dev, func };
            if reg < 256 {
                return self.bus.config_read(addr, reg as u8, width);
            }
            if self.backend.as_bare_metal()
                && let Some(meta) = self.funcs.iter().find(|f| f.guest_addr == addr)
                && let Some(ecam_phys) = meta.ecam_phys
            {
                let aligned = reg & 0xFFC;
                let shift = ((reg & 3) as u32) * 8;
                let dword =
                    unsafe { core::ptr::read_volatile((ecam_phys + aligned as u64) as *const u32) };
                return (dword >> shift) & width.mask();
            }
            return width.mask();
        }

        if let Some(trap) = self.find_trap(gpa).copied() {
            self.msix_trap_exits = self.msix_trap_exits.saturating_add(1);
            let bar_off = gpa - trap.guest_base;
            if let Some(v) = self
                .bus
                .msix_table_read(trap.guest_addr, trap.bar_index, bar_off, width)
            {
                return v;
            }
            // Non-MSI-X register sharing the same 4 KiB page as the MSI-X table.
            let access_end = bar_off.saturating_add(width.bytes() as u64);
            if trap.host_shared_mapped
                && !ranges_overlap(
                    &(bar_off..access_end),
                    &(trap.table_start_in_bar..trap.table_end_in_bar),
                )
            {
                return unsafe { read_mmio_width(trap.host_base + bar_off, width) };
            }
        }
        width.mask()
    }

    /// Handles a trapped MMIO write (`VMEXIT_NPF`) in virtual ECAM or an active MSI-X trap page.
    pub fn mmio_write(
        &mut self,
        gpa: u64,
        width: AccessWidth,
        val: u32,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        if (VIRTUAL_ECAM_BASE..VIRTUAL_ECAM_END).contains(&gpa) {
            let off = gpa - VIRTUAL_ECAM_BASE;
            let dev = ((off >> 15) & 0x1F) as u8;
            let func = ((off >> 12) & 0x07) as u8;
            let reg = (off & 0xFFF) as u16;
            let addr = PciAddress { bus: 0, dev, func };
            if reg < 256 {
                let reg8 = reg as u8;
                let effect = match &mut self.backend {
                    BackendKind::BareMetal(b) => self.bus.config_write(addr, reg8, width, val, b),
                    BackendKind::Synthetic => {
                        self.bus.config_write(addr, reg8, width, val, &mut NoopPciBackend)
                    }
                };
                self.apply_config_effect(reg8 & 0xFC, effect, npt, flush_tlb)?;
            }
            return Ok(());
        }

        if let Some(trap) = self.find_trap(gpa).copied() {
            self.msix_trap_exits = self.msix_trap_exits.saturating_add(1);
            let bar_off = gpa - trap.guest_base;
            if let Some(changed) = self
                .bus
                .msix_table_write(trap.guest_addr, trap.bar_index, bar_off, width, val)
            {
                if changed {
                    self.sync_physical_interrupts();
                }
                return Ok(());
            }
            // Non-MSI-X register sharing the same 4 KiB page as the MSI-X table.
            let access_end = bar_off.saturating_add(width.bytes() as u64);
            if trap.writable
                && trap.host_shared_mapped
                && !ranges_overlap(
                    &(bar_off..access_end),
                    &(trap.table_start_in_bar..trap.table_end_in_bar),
                )
            {
                unsafe { write_mmio_width(trap.host_base + bar_off, width, val) };
            }
        }
        Ok(())
    }

    /// Latches a synthetic pending interrupt on `slot` (`0..16`) for probe verification of
    /// route-reconfiguration pending-bit retirement (no-op on bare-metal instances).
    pub fn latch_synthetic_msi_slot(&mut self, slot: usize) {
        if !self.backend.as_bare_metal() && slot < GPU_MSI_VECTOR_COUNT {
            self.synthetic_pending_slots |= 1u32 << slot;
        }
    }

    /// Returns the assigned host vector slot (`0..16`) for MSI-X `(guest_func, entry_idx)`.
    pub fn msix_slot(&self, guest_func: u8, entry_idx: u16) -> Option<usize> {
        let key = RouteKey {
            guest_addr: PciAddress {
                bus: 0,
                dev: VIRTUAL_GPU_DEV,
                func: guest_func,
            },
            entry_idx: Some(entry_idx),
        };
        self.slot_bindings
            .iter()
            .position(|b| b.is_some_and(|b| b.key == key))
    }

    /// Drains any fired host (or synthetic probe) GPU MSI/MSI-X vectors into the guest pending
    /// bitmap and returns the next pending guest interrupt vector (`0x20..=0xFF`) without clearing
    /// it yet.
    pub fn peek_pending_guest_vector(&mut self) -> Option<u8> {
        if !self.silenced {
            let fired = if self.backend.as_bare_metal() {
                if ACTIVE_GPU_INSTANCE.load(Ordering::Acquire) == self.instance_id {
                    idt::take_gpu_msi_pending()
                } else {
                    0
                }
            } else {
                core::mem::take(&mut self.synthetic_pending_slots)
            };
            let mut rem = fired;
            while let Some(slot) = pop_next_set_slot(&mut rem) {
                if slot < GPU_MSI_VECTOR_COUNT
                    && let Some(binding) = self.slot_bindings[slot]
                    && binding.guest_vector >= 0x20
                {
                    let vec = binding.guest_vector;
                    let word = (vec >> 6) as usize;
                    let bit = vec & 63;
                    self.pending_guest_vectors[word] |= 1u64 << bit;
                }
            }
        }
        first_pending_guest_vector(&self.pending_guest_vectors)
    }

    /// Drains any fired host (or synthetic probe) GPU MSI/MSI-X vectors and invokes `emit`
    /// with `(guest_vector, guest_dest, guest_logical)` so SMP guests can route each interrupt
    /// to the exact target vCPU LAPIC programmed by the guest OS.
    pub fn drain_pending_guest_irqs(&mut self, mut emit: impl FnMut(u8, u8, bool)) {
        if self.silenced {
            return;
        }
        let fired = if self.backend.as_bare_metal() {
            if ACTIVE_GPU_INSTANCE.load(Ordering::Acquire) == self.instance_id {
                idt::take_gpu_msi_pending()
            } else {
                0
            }
        } else {
            core::mem::take(&mut self.synthetic_pending_slots)
        };
        let mut rem = fired;
        while let Some(slot) = pop_next_set_slot(&mut rem) {
            if slot < GPU_MSI_VECTOR_COUNT
                && let Some(binding) = self.slot_bindings[slot]
                && binding.guest_vector >= 0x20
            {
                emit(
                    binding.guest_vector,
                    binding.guest_dest,
                    binding.guest_logical,
                );
            }
        }
    }

    /// Marks guest vector `vec` as injected into `VMCB_EVENTINJ`.
    pub fn ack_delivered_guest_vector(&mut self, vec: u8) {
        let word = (vec >> 6) as usize;
        let bit = vec & 63;
        self.pending_guest_vectors[word] &= !(1u64 << bit);
    }

    /// Returns the currently active guest MSI-X route for `(guest_func, entry_idx)`.
    pub fn msix_route(
        &self,
        guest_func: u8,
        entry_idx: usize,
    ) -> Option<cranos_runtime::pci_passthrough::MsiRoute> {
        self.bus.msix_route(
            PciAddress {
                bus: 0,
                dev: VIRTUAL_GPU_DEV,
                func: guest_func,
            },
            entry_idx,
        )
    }

    /// Revokes physical DMA (`BUS_MASTER = 0`), disables physical MSI/MSI-X, clears pending host
    /// IRQ latches, and unmaps all PCI BARs from `npt` with a TLB flush before AMD-Vi teardown.
    pub fn teardown(&mut self, npt: &mut NptTable, flush_tlb: impl FnMut()) {
        self.silence_hardware();
        self.active_traps.clear();
        self.next_plan_scratch.clear();
        NptPlan::diff_into(
            &self.current_plan,
            &self.next_plan_scratch,
            &mut self.diff_scratch,
        );
        let _ = npt.apply_diff(&self.diff_scratch, flush_tlb);
        self.current_plan.clear();
    }

    fn silence_hardware(&mut self) {
        if self.silenced {
            return;
        }
        self.silenced = true;
        self.disable_all_physical_interrupts();
        match &mut self.backend {
            BackendKind::BareMetal(b) => self.bus.set_iommu_isolated(false, b),
            BackendKind::Synthetic => self.bus.set_iommu_isolated(false, &mut NoopPciBackend),
        }
        if self.backend.as_bare_metal() {
            idt::clear_gpu_msi_pending();
            let _ = ACTIVE_GPU_INSTANCE.compare_exchange(
                self.instance_id,
                0,
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
        self.slot_bindings = [None; GPU_MSI_VECTOR_COUNT];
        self.synthetic_pending_slots = 0;
        self.pending_guest_vectors = [0; 4];
    }

    fn apply_config_effect(
        &mut self,
        reg_aligned: u8,
        effect: ConfigWriteEffect,
        npt: &mut NptTable,
        flush_tlb: impl FnMut(),
    ) -> Result<(), String> {
        if effect.bar_mappings_changed {
            self.sync_npt(npt, flush_tlb)?;
        } else if (0x10..=0x24).contains(&reg_aligned) {
            self.refresh_primary_bar1_cache();
        }
        if effect.msi_changed || effect.bar_mappings_changed {
            self.sync_physical_interrupts();
        }
        Ok(())
    }

    fn sync_npt(&mut self, npt: &mut NptTable, flush_tlb: impl FnMut()) -> Result<(), String> {
        self.bus.active_mmio_mappings_into(
            self.guest_ram_bytes,
            &mut self.mappings_scratch,
            &mut self.claimed_scratch,
        );
        self.cached_primary_bar1 = extract_primary_bar1_mapping(&self.mappings_scratch);
        retain_non_ecam_bar_mappings(
            &mut self.mappings_scratch,
            VIRTUAL_ECAM_BASE,
            VIRTUAL_ECAM_END,
        );
        NptPlan::from_bar_mappings_into(&self.mappings_scratch, &mut self.next_plan_scratch)?;
        NptPlan::diff_into(
            &self.current_plan,
            &self.next_plan_scratch,
            &mut self.diff_scratch,
        );
        if !self.diff_scratch.unmap_guest_ranges.is_empty()
            || !self.diff_scratch.map_spans.is_empty()
        {
            npt.apply_diff(&self.diff_scratch, flush_tlb)?;
            self.npt_sync_count = self.npt_sync_count.saturating_add(1);
        }
        rebuild_active_traps_into(
            &mut self.active_traps,
            &self.funcs,
            self.backend.as_bare_metal(),
            &self.mappings_scratch,
        );
        core::mem::swap(&mut self.current_plan, &mut self.next_plan_scratch);
        Ok(())
    }

    fn find_trap(&self, gpa: u64) -> Option<&ActiveMsixTrap> {
        self.active_traps
            .iter()
            .find(|t| gpa >= t.trap_start && gpa < t.trap_end)
    }

    fn disable_all_physical_interrupts(&self) {
        if !self.backend.as_bare_metal() {
            return;
        }
        for f in &self.funcs {
            let a = f.host_addr;
            if let Some(msi) = f.msi {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msi.cap_offset + 2);
                pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 2, ctrl & !1);
            }
            if let Some(msix) = f.msix {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msix.cap_offset + 2);
                pci_write16(
                    a.bus,
                    a.dev,
                    a.func,
                    msix.cap_offset + 2,
                    (ctrl & !(1 << 15)) | (1 << 14),
                );
            }
        }
    }

    fn clear_slot_pending(&mut self, slot: usize) {
        if slot >= GPU_MSI_VECTOR_COUNT {
            return;
        }
        if self.backend.as_bare_metal() {
            let _ = idt::take_gpu_msi_slot(slot);
        } else {
            self.synthetic_pending_slots &= !(1u32 << slot);
        }
    }

    fn sync_physical_interrupts(&mut self) {
        // 1. Collect all currently enabled, unmasked guest MSI / MSI-X routes into reusable scratch.
        let mut desired = core::mem::take(&mut self.desired_routes_scratch);
        desired.clear();
        for f in &self.funcs {
            if f.msi.is_some()
                && let Some(route) = self.bus.msi_route(f.guest_addr)
                && route.enabled
                && !route.masked
                && route.vector >= 0x20
            {
                desired.push((
                    RouteKey {
                        guest_addr: f.guest_addr,
                        entry_idx: None,
                    },
                    route.vector,
                    route.dest_apic_id,
                    (route.address & 4) != 0,
                ));
            }
            if let Some(msix) = f.msix {
                for entry in 0..msix.table_size {
                    if let Some(route) = self.bus.msix_route(f.guest_addr, entry as usize)
                        && route.enabled
                        && !route.masked
                        && route.vector >= 0x20
                    {
                        desired.push((
                            RouteKey {
                                guest_addr: f.guest_addr,
                                entry_idx: Some(entry),
                            },
                            route.vector,
                            route.dest_apic_id,
                            (route.address & 4) != 0,
                        ));
                    }
                }
            }
        }

        // 2. Mask physical MSI / MSI-X hardware BEFORE retiring or reassigning any host slot
        //    so no stale hardware interrupt can fire during slot transition.
        if self.backend.as_bare_metal() {
            self.disable_all_physical_interrupts();
        }

        // 3. Preserve stable slot indices for unchanged active routes; retire (drain and discard
        //    pending host latch bits for) any slot whose route was masked, removed, or re-vectored.
        for slot in 0..GPU_MSI_VECTOR_COUNT {
            let Some(existing) = self.slot_bindings[slot] else {
                continue;
            };
            match desired.iter().find(|(k, _, _, _)| *k == existing.key) {
                Some(&(_, new_vec, new_dest, new_log))
                    if new_vec == existing.guest_vector
                        && new_dest == existing.guest_dest
                        && new_log == existing.guest_logical =>
                {
                    // Unchanged route keeps its exact slot and any legitimate pending bit.
                }
                Some(&(_, new_vec, new_dest, new_log)) => {
                    // Guest changed vector/dest on same route: drain stale pending latch while masked.
                    self.clear_slot_pending(slot);
                    self.slot_bindings[slot] = Some(SlotBinding {
                        key: existing.key,
                        guest_vector: new_vec,
                        guest_dest: new_dest,
                        guest_logical: new_log,
                    });
                }
                None => {
                    // Route disabled/masked: drain stale pending latch while masked and free slot.
                    self.clear_slot_pending(slot);
                    self.slot_bindings[slot] = None;
                }
            }
        }

        // 4. Assign free slots to newly enabled routes without disturbing already-bound slots.
        for &(key, guest_vector, guest_dest, guest_logical) in &desired {
            if self
                .slot_bindings
                .iter()
                .any(|b| b.is_some_and(|b| b.key == key))
            {
                continue;
            }
            if let Some(free_slot) = self.slot_bindings.iter().position(|b| b.is_none()) {
                self.clear_slot_pending(free_slot);
                self.slot_bindings[free_slot] = Some(SlotBinding {
                    key,
                    guest_vector,
                    guest_dest,
                    guest_logical,
                });
            }
        }
        self.desired_routes_scratch = desired;

        if !self.backend.as_bare_metal() {
            return;
        }

        // 5. Program physical MSI / MSI-X hardware to each route's stable host vector slot.
        let target_apic = (self.msi_target_apic_id & 0xFF) as u32;
        let host_msi_addr = 0xFEE0_0000u32 | (target_apic << 12);

        for f in &self.funcs {
            let a = f.host_addr;
            if let Some(msi) = f.msi {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msi.cap_offset + 2) & !1;
                let key = RouteKey {
                    guest_addr: f.guest_addr,
                    entry_idx: None,
                };
                if let Some(slot) = self
                    .slot_bindings
                    .iter()
                    .position(|b| b.is_some_and(|b| b.key == key))
                {
                    let host_vec = (GPU_MSI_VECTOR_BASE as u16) + (slot as u16);
                    pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 4, host_msi_addr);
                    if msi.is_64bit {
                        pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 8, 0);
                        pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 12, host_vec);
                        if msi.per_vector_masking {
                            pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 16, 0);
                        }
                    } else {
                        pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 8, host_vec);
                        if msi.per_vector_masking {
                            pci_write32(a.bus, a.dev, a.func, msi.cap_offset + 12, 0);
                        }
                    }
                    let next_ctrl = (ctrl & !(0x07 << 4)) | 1;
                    pci_write16(a.bus, a.dev, a.func, msi.cap_offset + 2, next_ctrl);
                }
            }

            if let Some(msix) = f.msix {
                let ctrl = pci_read16(a.bus, a.dev, a.func, msix.cap_offset + 2);
                let mem_decoded = (pci_read16(a.bus, a.dev, a.func, 0x04) & PCI_CMD_MEM_SPACE) != 0;
                let host_bar = f
                    .bars
                    .get(msix.table_bar as usize)
                    .and_then(|slot| *slot)
                    .filter(|b| b.kind != BarKind::Io);
                let mut any_enabled = false;
                if mem_decoded && let Some(bar) = host_bar {
                    let table_pa = bar.host_base.saturating_add(msix.table_offset as u64);
                    let table_bytes = (msix.table_size as u64) * 16;
                    if table_pa != 0
                        && (msix.table_offset as u64).saturating_add(table_bytes) <= bar.size
                        && f.msix_table_mapped
                    {
                        for entry in 0..msix.table_size {
                            let entry_pa = table_pa + (entry as u64) * 16;
                            let key = RouteKey {
                                guest_addr: f.guest_addr,
                                entry_idx: Some(entry),
                            };
                            if let Some(slot) = self
                                .slot_bindings
                                .iter()
                                .position(|b| b.is_some_and(|b| b.key == key))
                            {
                                let host_vec = (GPU_MSI_VECTOR_BASE as u32) + (slot as u32);
                                unsafe {
                                    write_volatile((entry_pa + 12) as *mut u32, 1);
                                    write_volatile(entry_pa as *mut u32, host_msi_addr);
                                    write_volatile((entry_pa + 4) as *mut u32, 0);
                                    write_volatile((entry_pa + 8) as *mut u32, host_vec);
                                    write_volatile((entry_pa + 12) as *mut u32, 0);
                                }
                                any_enabled = true;
                            } else {
                                unsafe {
                                    write_volatile((entry_pa + 12) as *mut u32, 1);
                                }
                            }
                        }
                    }
                }
                if any_enabled {
                    pci_write16(
                        a.bus,
                        a.dev,
                        a.func,
                        msix.cap_offset + 2,
                        (ctrl | (1 << 15)) & !(1 << 14),
                    );
                } else {
                    pci_write16(
                        a.bus,
                        a.dev,
                        a.func,
                        msix.cap_offset + 2,
                        (ctrl & !(1 << 15)) | (1 << 14),
                    );
                }
            }
        }
    }
}

impl Drop for GpuPassthroughRuntime {
    fn drop(&mut self) {
        // Cancellation-safe: even if a cooperative service-VM future is dropped mid-yield with an
        // in-flight interrupt, silence physical MSI/MSI-X and revoke BUS_MASTER before the parent
        // GpuIsolationGuard drops and runs in-domain DMA drain + FLR.
        self.silence_hardware();
    }
}

unsafe fn read_mmio_width(phys: u64, width: AccessWidth) -> u32 {
    unsafe {
        match width {
            AccessWidth::Byte => read_volatile(phys as *const u8) as u32,
            AccessWidth::Word => read_volatile(phys as *const u16) as u32,
            AccessWidth::Dword => read_volatile(phys as *const u32),
        }
    }
}

unsafe fn write_mmio_width(phys: u64, width: AccessWidth, val: u32) {
    unsafe {
        match width {
            AccessWidth::Byte => write_volatile(phys as *mut u8, val as u8),
            AccessWidth::Word => write_volatile(phys as *mut u16, val as u16),
            AccessWidth::Dword => write_volatile(phys as *mut u32, val),
        }
    }
}

fn rebuild_active_traps_into(
    active_traps: &mut Vec<ActiveMsixTrap>,
    funcs: &[HostFuncMeta],
    bare_metal: bool,
    mappings: &[BarMapping],
) {
    active_traps.clear();
    for m in mappings {
        let (Some(bar_index), Some(trap_range)) = (m.bar_index, m.msix_trap_range.as_ref()) else {
            continue;
        };
        let meta = funcs.iter().find(|f| f.guest_addr == m.guest_addr);
        let (table_start_in_bar, table_end_in_bar) = meta
            .and_then(|f| f.msix)
            .filter(|msix| msix.table_bar == bar_index)
            .map(|msix| msix_trap_table_window(msix.table_offset, msix.table_size))
            .unwrap_or((0, 0));
        let host_shared_mapped = if bare_metal {
            meta.is_some_and(|f| f.msix_table_mapped)
        } else {
            true
        };
        active_traps.push(ActiveMsixTrap {
            guest_addr: m.guest_addr,
            bar_index,
            guest_base: m.guest_base,
            host_base: m.host_base,
            trap_start: trap_range.start,
            trap_end: trap_range.end,
            table_start_in_bar,
            table_end_in_bar,
            writable: !m.is_rom,
            host_shared_mapped,
        });
    }
}

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

const NV_VENDOR_ID: u16 = 0x10DE;
const NV_PBUS_BAR1_BLOCK: u64 = 0x0000_1704;
const NV_PBUS_BAR1_BLOCK_MODE_VIRTUAL: u32 = 1 << 31;

fn read_func0_bar0(func0: PciFuncInfo) -> Option<u64> {
    if pci_read16(func0.bus, func0.dev, func0.func, 0x00) != NV_VENDOR_ID {
        return None;
    }
    let lo0 = pci_read32(func0.bus, func0.dev, func0.func, 0x10);
    if (lo0 & 1) != 0 {
        return None;
    }
    let bar0_hi = if (lo0 & 0x6) == 0x4 {
        u64::from(pci_read32(func0.bus, func0.dev, func0.func, 0x14)) << 32
    } else {
        0
    };
    let bar0 = u64::from(lo0 & !0xFu32) | bar0_hi;
    (bar0 != 0).then_some(bar0)
}

/// Reads primary GPU function 0's configured BAR1 base address without modifying PCI config or
/// `PCI_COMMAND.MEM_SPACE`, returning `(bar1_base, max_possible_size)` based on natural alignment.
pub fn read_func0_bar1_base_and_max_size(func0: PciFuncInfo) -> Option<(u64, u64)> {
    let lo0 = pci_read32(func0.bus, func0.dev, func0.func, 0x10);
    let bar1_off: u8 = if (lo0 & 1) == 0 && (lo0 & 0x6) == 0x4 {
        0x18
    } else {
        0x14
    };
    let lo1 = pci_read32(func0.bus, func0.dev, func0.func, bar1_off);
    if (lo1 & 1) != 0 {
        return None;
    }
    let bar1_hi = if (lo1 & 0x6) == 0x4 {
        u64::from(pci_read32(func0.bus, func0.dev, func0.func, bar1_off + 4)) << 32
    } else {
        0
    };
    let bar1 = u64::from(lo1 & !0xFu32) | bar1_hi;
    if bar1 == 0 {
        return None;
    }
    let max_size = bar1 & bar1.wrapping_neg();
    Some((bar1, max_size))
}

/// Captures the pre-passthrough physical `NV_PBUS_BAR1_BLOCK` value (e.g. `0x001fff00` from UEFI
/// GOP) scoped to one GPU handoff, returning `Some(val)` only when non-zero and non-virtual.
pub fn snapshot_host_bar1_block(func0: PciFuncInfo) -> Option<u32> {
    let cmd = pci_read16(func0.bus, func0.dev, func0.func, 0x04);
    if (cmd & PCI_CMD_MEM_SPACE) == 0 {
        return None;
    }
    let bar0 = read_func0_bar0(func0)?;
    let bar1_blk = unsafe { read_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *const u32) };
    (bar1_blk != 0 && (bar1_blk & NV_PBUS_BAR1_BLOCK_MODE_VIRTUAL) == 0).then_some(bar1_blk)
}

/// Verifies after FLR that primary GPU function 0 has `MEM_SPACE` enabled, its physical BAR1
/// matches `expected_bar1_base`, and (on NVIDIA GPUs) restores `expected_bar1_block` if FLR
/// cleared it, requiring exact readback equality to the handoff's captured valid block.
pub fn verify_and_restore_host_bar1_aperture(
    func0: PciFuncInfo,
    expected_bar1_base: u64,
    expected_bar1_block: Option<u32>,
) -> (bool, Option<u32>, Option<u32>) {
    let cmd = pci_read16(func0.bus, func0.dev, func0.func, 0x04);
    if (cmd & PCI_CMD_MEM_SPACE) == 0 {
        return (false, None, None);
    }
    let lo0 = pci_read32(func0.bus, func0.dev, func0.func, 0x10);
    let bar1_off: u8 = if (lo0 & 1) == 0 && (lo0 & 0x6) == 0x4 {
        0x18
    } else {
        0x14
    };
    let lo1 = pci_read32(func0.bus, func0.dev, func0.func, bar1_off);
    if (lo1 & 1) != 0 {
        return (false, None, None);
    }
    let bar1_hi = if (lo1 & 0x6) == 0x4 {
        u64::from(pci_read32(func0.bus, func0.dev, func0.func, bar1_off + 4)) << 32
    } else {
        0
    };
    let bar1 = u64::from(lo1 & !0xFu32) | bar1_hi;
    if bar1 != expected_bar1_base {
        return (false, None, None);
    }
    if pci_read16(func0.bus, func0.dev, func0.func, 0x00) == NV_VENDOR_ID {
        let Some(saved) = expected_bar1_block else {
            return (false, None, None);
        };
        if saved == 0 || (saved & NV_PBUS_BAR1_BLOCK_MODE_VIRTUAL) != 0 {
            return (false, None, None);
        }
        let Some(bar0) = read_func0_bar0(func0) else {
            return (false, None, None);
        };
        let (gfw_ok, gfw_ms, _, gfw_prog) = crate::nvgpu::wait_gfw_boot_ok(bar0);
        if !gfw_ok {
            crate::kprintln!(
                "[fb] post-FLR Turing GFW devinit timed out after {}ms (prog={:#010x})",
                gfw_ms,
                gfw_prog,
            );
            return (false, None, None);
        }
        let mut bar1_blk = unsafe { read_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *const u32) };
        let mut restored_from = None;
        if bar1_blk != saved {
            restored_from = Some(bar1_blk);
            unsafe { write_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *mut u32, saved) };
            bar1_blk = unsafe { read_volatile((bar0 + NV_PBUS_BAR1_BLOCK) as *const u32) };
        }
        let pdisp = crate::nvgpu_ui::probe_turing_head_on_bar0(bar0);
        crate::kprintln!(
            "[fb] post-FLR GFW devinit ok ({}ms) bar1_blk={:#010x} (from={:#010x}) pdisp_head={:?} vtotal={} pclk={}",
            gfw_ms,
            bar1_blk,
            restored_from.unwrap_or(bar1_blk),
            pdisp.map(|p| p.head),
            pdisp.map_or(0, |p| p.vtotal),
            pdisp.map_or(0, |p| p.pixel_clock_hz),
        );
        let ok = bar1_blk == saved;
        (ok, Some(bar1_blk), restored_from)
    } else {
        (true, None, None)
    }
}
