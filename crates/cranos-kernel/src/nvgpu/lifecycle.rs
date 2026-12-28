use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::fmt::Write as _;
use core::ptr::{read_volatile, write_volatile};
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::nvgpu_host_hotpath::{
    write_nvgpu_summary_idle_into, write_nvgpu_summary_ready_into,
};

use crate::cpu;
use crate::ext4;
use crate::kprintln;
use crate::mem;
use crate::ring0::{self, GpuDeviceInfo};

use super::falcon::*;
use super::mmio::*;
use super::types::*;
use super::vbios::*;

pub fn is_ready() -> bool {
    GPU_READY.load(Ordering::Acquire)
}

pub fn summary_line() -> String {
    if is_ready()
        && let Some(st) = unsafe { (*core::ptr::addr_of!(GPU_STATE)).as_ref() }
    {
        let mut out = String::with_capacity(st.gpu_name.len() + 48);
        write_nvgpu_summary_ready_into(
            &mut out,
            &st.gpu_name,
            st.layout.fb_size >> 20,
            gpu_temp_c(),
        );
        return out;
    }
    match find_tu106m() {
        Ok(d) => {
            let mut out = String::with_capacity(64);
            write_nvgpu_summary_idle_into(&mut out, d.bus, d.dev, d.func);
            out
        }
        Err(_) => String::from("none (CPU mode)"),
    }
}

/// Safe read-only hardware, firmware staging, and VBIOS FWSEC probe (`GET /gpu/probe`).
pub fn probe_report() -> String {
    let d = match find_tu106m() {
        Ok(d) => d,
        Err(e) => {
            let mut out = String::with_capacity(20 + e.len());
            out.push_str("ok=false\nerror=");
            out.push_str(&e);
            out.push('\n');
            return out;
        }
    };
    let mut out = String::with_capacity(2048);
    let bar0 = d.bar0;
    let boot0 = rd32(bar0, NV_PMC_BOOT_0);
    let pmc_en = rd32(bar0, NV_PMC_ENABLE);
    let pci_cmd = ring0::pci_read32(d.bus, d.dev, d.func, 0x04) & 0xFFFF;
    let pci_sub = ring0::pci_read32(d.bus, d.dev, d.func, 0x2C);
    let fb_size = vram_size_bytes(bar0);
    let vga_reg = rd32(bar0, NV_PDISP_VGA_WORKSPACE_BASE);
    let vga_addr = vga_workspace_addr(bar0, fb_size);
    let wpr2_lo = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    let wpr2_hi = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    let bar1_blk = rd32(bar0, NV_PBUS_BAR1_BLOCK);
    let gsp_hwcfg = rd32(bar0, NV_PGSP_BASE + FLCN_HWCFG);
    let sec_hwcfg = rd32(bar0, NV_PSEC_BASE + FLCN_HWCFG);
    let gsp_cpuctl = rd32(bar0, NV_PGSP_BASE + FLCN_CPUCTL);
    let sec_cpuctl = rd32(bar0, NV_PSEC_BASE + FLCN_CPUCTL);
    let scratch_e = rd32(bar0, NV_PBUS_SW_SCRATCH_BASE + 0x0E * 4);
    let scratch_14 = rd32(bar0, NV_PGC6_BSI_SECURE_SCRATCH_14);
    let temp_c = gpu_temp_c();

    out.push_str("ok=true\n");
    let _ = writeln!(out, "ready={}", is_ready());
    if let Some(pstate) = crate::nvgpu_exec::native_pstate() {
        let _ = writeln!(
            out,
            "pstate={:#x} boost={}",
            pstate,
            crate::nvgpu_exec::is_compute_boost_active()
        );
    }
    let _ = writeln!(
        out,
        "pci={:02x}:{:02x}.{} id={:04x}:{:04x} sub={:#010x} cmd={:#06x}",
        d.bus, d.dev, d.func, d.vendor, d.device, pci_sub, pci_cmd
    );
    let _ = writeln!(
        out,
        "bars=BAR0:{:#x} BAR1:{:#x} BAR3:{:#x}",
        d.bar0, d.bar1, d.bar3
    );
    let _ = writeln!(
        out,
        "boot0={:#010x} chip_id={:#x} pmc_enable={:#010x} temp_c={}",
        boot0,
        chip_id_from_boot0(boot0),
        pmc_en,
        temp_c
    );
    let _ = writeln!(
        out,
        "vram_mib={} (reg={:#010x}) vga_reg={:#010x} vga_addr={:#x} bar1_block={:#010x}",
        fb_size >> 20,
        rd32(bar0, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE),
        vga_reg,
        vga_addr,
        bar1_blk
    );
    let _ = writeln!(
        out,
        "wpr2_lo={:#010x} wpr2_hi={:#010x} frts_scratch={:#010x} bsi_scratch14={:#010x}",
        wpr2_lo, wpr2_hi, scratch_e, scratch_14
    );
    let _ = writeln!(
        out,
        "gsp_imem={:#x} gsp_dmem={:#x} gsp_cpuctl={:#010x} gsp_riscv={}",
        (gsp_hwcfg & 0x1FF) << 8,
        (gsp_hwcfg & 0x3_FE00) >> 1,
        gsp_cpuctl,
        gsp_riscv_active(bar0)
    );
    let _ = writeln!(
        out,
        "sec2_imem={:#x} sec2_dmem={:#x} sec2_cpuctl={:#010x} sec2_dbg={:#010x}",
        (sec_hwcfg & 0x1FF) << 8,
        (sec_hwcfg & 0x3_FE00) >> 1,
        sec_cpuctl,
        rd32(bar0, NV_PSEC_BASE + 0x408)
    );

    match parse_vbios_from_prom(bar0) {
        Ok(vb) => {
            let f = &vb.fwsec;
            let _ = writeln!(
                out,
                "vbios=ok rom_off={:#x} rom_len={:#x} base_len={:#x} ext_off={:#x} bit={:#x} pmu_tbl={:#x} pmu_cnt={}",
                vb.pci_rom_offset,
                vb.raw.len(),
                vb.base_len,
                vb.ext_off,
                vb.bit_offset,
                vb.pmu_table_off,
                vb.pmu_entries
            );
            let _ = writeln!(
                out,
                "fwsec_v{}=off:{:#x} hdr_sz:{:#x} stored:{:#x} if_off:{:#x} imem:{:#x}+{:#x} sec:{:#x}+{:#x} dmem_off:{:#x} dmem:{:#x}+{:#x}",
                f.version,
                vb.desc_offset,
                f.hdr_size,
                f.stored_size,
                f.interface_offset,
                f.imem_phys_base,
                f.imem_load_size,
                f.imem_sec_base,
                f.imem_sec_size,
                f.dmem_offset,
                f.dmem_phys_base,
                f.dmem_load_size
            );
        }
        Err(e) => {
            let _ = writeln!(out, "vbios=err ({e})");
        }
    }

    match ext4::list_dir(FW_DIR) {
        Ok(entries) => {
            out.push_str("nvfw=");
            for (i, e) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{}", e.name, e.size);
            }
            out.push('\n');
        }
        Err(e) => {
            let _ = writeln!(out, "nvfw=err ({e})");
        }
    }

    if let Some(st) = unsafe { (*core::ptr::addr_of!(GPU_STATE)).as_ref() } {
        let _ = writeln!(
            out,
            "state=name:'{}' bus_w={} l2={}KiB wpr2={:#x}..{:#x} rsvd_start={:#x} init_ms={} seq={}",
            st.gpu_name,
            st.fb_bus_width,
            st.l2_cache_size >> 10,
            st.layout.wpr2_addr,
            st.layout.wpr2_end,
            st.layout.non_wpr_addr,
            st.init_ms,
            st.seq_count
        );
        let _ = writeln!(
            out,
            "handles=client:{:#x} dev:{:#x} subdev:{:#x} bar1_pdb:{:#x} bar2_pdb:{:#x}",
            st.h_internal_client,
            st.h_internal_device,
            st.h_internal_subdevice,
            st.bar1_pde_base,
            st.bar2_pde_base
        );
        let _ = writeln!(out, "diag={}", st.diag_string());
    }
    let svc_lines = crate::gpu_bridge::recent_service_serial_lines();
    let skip = svc_lines.len().saturating_sub(12);
    for line in &svc_lines[skip..] {
        out.push_str("svc_dmesg=");
        out.push_str(line);
        out.push('\n');
    }
    out
}

pub(crate) fn wait_gfw_boot_ok(bar0: u64) -> (bool, u64, u32, u32) {
    let t0 = cpu::now_nanos();
    let mut plm = 0u32;
    let mut prog = 0u32;
    for _ in 0..2050u32 {
        plm = rd32(bar0, NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_PRIV_LEVEL_MASK);
        if (plm & 1) != 0 {
            prog = rd32(bar0, NV_PGC6_AON_SECURE_SCRATCH_GROUP_05_0_GFW_BOOT);
            if (prog & 0xFF) == 0xFF {
                return (
                    true,
                    cpu::now_nanos().saturating_sub(t0) / 1_000_000,
                    plm,
                    prog,
                );
            }
        }
        cpu::busy_wait_us(1_000);
    }
    (
        false,
        cpu::now_nanos().saturating_sub(t0) / 1_000_000,
        plm,
        prog,
    )
}

/// Returns `true` when a supported Turing PCIe GPU is present on the bus.
pub fn has_supported_gpu() -> bool {
    find_tu106m().is_ok()
}

/// Pre-read NVIDIA TU106 GSP firmware blobs loaded asynchronously before hardware init.
pub struct GspFirmwareBlobs {
    acr_blob: Vec<u8>,
    bl_blob: Vec<u8>,
    booter_load_blob: Vec<u8>,
    booter_unload_blob: Vec<u8>,
    gsp_elf: Vec<u8>,
}

static GSP_INITIALIZING: AtomicBool = AtomicBool::new(false);

/// Returns `true` while an asynchronous native GSP bring-up is active on an AP core.
pub fn is_initializing() -> bool {
    GSP_INITIALIZING.load(Ordering::Acquire)
}

async fn read_gsp_firmware_later() -> Result<GspFirmwareBlobs, String> {
    const FW_LIMIT: usize = 128 * 1024 * 1024;
    let load = |path: &'static str| async move {
        crate::read_later::ext4_file(path, FW_LIMIT)
            .await
            .map_err(|e| format!("ext4 read '{path}' failed: {e}"))
    };
    let acr_blob = load(FW_ACR_BL).await?;
    let bl_blob = load(FW_BOOTLOADER).await?;
    let booter_load_blob = load(FW_BOOTER_LOAD).await?;
    let booter_unload_blob = load(FW_BOOTER_UNLOAD).await?;
    let gsp_elf = load(FW_GSP).await?;
    Ok(GspFirmwareBlobs {
        acr_blob,
        bl_blob,
        booter_load_blob,
        booter_unload_blob,
        gsp_elf,
    })
}

fn read_gsp_firmware_sync() -> Result<GspFirmwareBlobs, String> {
    Ok(GspFirmwareBlobs {
        acr_blob: read_ext4_file_all(FW_ACR_BL)?,
        bl_blob: read_ext4_file_all(FW_BOOTLOADER)?,
        booter_load_blob: read_ext4_file_all(FW_BOOTER_LOAD)?,
        booter_unload_blob: read_ext4_file_all(FW_BOOTER_UNLOAD)?,
        gsp_elf: read_ext4_file_all(FW_GSP)?,
    })
}

struct GspHwInitPayload {
    pci: GpuDeviceInfo,
    blobs: Option<GspFirmwareBlobs>,
    result: Option<Result<String, String>>,
    finished: AtomicBool,
}

unsafe impl Send for GspHwInitPayload {}
unsafe impl Sync for GspHwInitPayload {}

extern "C" fn gsp_hw_init_ap_entry(ctx: *mut ()) {
    // Reload CR3 so this AP observes any UC MMIO mappings installed after SMP bring-up.
    unsafe {
        let cr3: u64;
        asm!("mov {}, cr3", out(reg) cr3, options(nomem, nostack));
        asm!("mov cr3, {}", in(reg) cr3, options(nomem, nostack));
    }
    let payload = unsafe { &mut *(ctx as *mut GspHwInitPayload) };
    let res = match payload.blobs.take() {
        Some(blobs) => init_gsp_hw_from_blobs(payload.pci.clone(), blobs),
        None => Err(String::from("missing GSP firmware blobs")),
    };
    payload.result = Some(res);
    payload.finished.store(true, Ordering::Release);
    crate::smp::wake_bsp();
}

/// Non-blocking native GSP initialization job: reads the 5 firmware blobs via `read_later` and
/// executes GSP + Turing compute channel bring-up on a dedicated AP core when one is free.
pub struct GspInitJob {
    phase: GspInitPhase,
}

enum GspInitPhase {
    Done(Option<Result<String, String>>),
    LoadingFirmware {
        pci: GpuDeviceInfo,
        look: crate::read_later::Look<Result<GspFirmwareBlobs, String>>,
    },
    ReclaimingAp {
        pci: GpuDeviceInfo,
        blobs: Option<GspFirmwareBlobs>,
        ap_look: crate::read_later::Look<Option<crate::smp::ApHandle>>,
    },
    RunningOnAp {
        handle: crate::smp::ApHandle,
        payload: Box<GspHwInitPayload>,
    },
}

fn start_reclaim_one_ap() -> crate::read_later::Look<Option<crate::smp::ApHandle>> {
    let mut look = crate::read_later::Look::new();
    look.start(async {
        let _claim = crate::svm_smp::reclaim_pool_aps_for_dedicated(1).await;
        crate::smp::alloc_dedicated_ap()
    });
    look
}

impl GspInitJob {
    /// Starts non-blocking native GSP initialization on BSP.
    pub fn start() -> Self {
        if is_ready() {
            return Self {
                phase: GspInitPhase::Done(Some(Ok(format!(
                    "already initialized: {}",
                    summary_line()
                )))),
            };
        }
        if is_initializing() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "GPU initialization already in progress",
                )))),
            };
        }
        if crate::iommu::is_quarantined() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "AMD-Vi GPU domain is quarantined after prior DMA failure; reboot required",
                )))),
            };
        }
        if crate::iommu::is_gpu_assigned() {
            return Self {
                phase: GspInitPhase::Done(Some(Err(String::from(
                    "RTX GPU is currently assigned to the active GPU-service micro-VM",
                )))),
            };
        }
        let pci = match find_tu106m_pci() {
            Ok(p) => p,
            Err(e) => {
                return Self {
                    phase: GspInitPhase::Done(Some(Err(e))),
                };
            }
        };
        // Enable PCI Memory Space + Bus Master on BSP before reading BAR0 or launching an AP.
        ring0::pci_enable_bus_master(pci.bus, pci.dev, pci.func);
        GSP_INITIALIZING.store(true, Ordering::Release);
        let mut look = crate::read_later::Look::new();
        look.start(read_gsp_firmware_later());
        Self {
            phase: GspInitPhase::LoadingFirmware { pci, look },
        }
    }

    fn launch_with_ap(
        &mut self,
        pci: GpuDeviceInfo,
        blobs: GspFirmwareBlobs,
        handle: Option<crate::smp::ApHandle>,
    ) -> Option<Result<String, String>> {
        if let Some(handle) = handle {
            let mut payload = Box::new(GspHwInitPayload {
                pci,
                blobs: Some(blobs),
                result: None,
                finished: AtomicBool::new(false),
            });
            let ptr = (&mut *payload) as *mut GspHwInitPayload as *mut ();
            unsafe { crate::smp::start_dedicated_aps(&[(handle, gsp_hw_init_ap_entry, ptr)]) };
            self.phase = GspInitPhase::RunningOnAp { handle, payload };
            None
        } else {
            kprintln!(
                "[nvgpu] warn: GspInitJob running synchronously on BSP (physical_cores={}, avail_dedicated_aps={})",
                crate::smp::physical_cores(),
                crate::smp::available_dedicated_aps(),
            );
            let res = init_gsp_hw_from_blobs(pci, blobs);
            GSP_INITIALIZING.store(false, Ordering::Release);
            let final_res = finish_gsp_ui_attach(res);
            self.phase = GspInitPhase::Done(None);
            Some(final_res)
        }
    }

    /// Cancels initialization if firmware is still being read or an AP core is still being
    /// reclaimed and GPU hardware has not been touched yet. Returns `true` if cancelled cleanly,
    /// `false` if hardware bring-up is already running on an AP core.
    pub fn cancel_if_not_touching_hw(&mut self) -> bool {
        if matches!(
            self.phase,
            GspInitPhase::LoadingFirmware { .. } | GspInitPhase::ReclaimingAp { .. }
        ) {
            GSP_INITIALIZING.store(false, Ordering::Release);
            self.phase = GspInitPhase::Done(None);
            true
        } else {
            false
        }
    }
    /// Advances initialization by one bounded pass; returns `Some(res)` when complete.
    pub fn poll(&mut self) -> Option<Result<String, String>> {
        match &mut self.phase {
            GspInitPhase::Done(res) => res.take(),
            GspInitPhase::LoadingFirmware { pci, look } => {
                let blobs = match look.poll()? {
                    Ok(b) => b,
                    Err(e) => {
                        GSP_INITIALIZING.store(false, Ordering::Release);
                        self.phase = GspInitPhase::Done(None);
                        return Some(Err(e));
                    }
                };
                let pci = pci.clone();
                if crate::smp::physical_cores() >= 2 && crate::smp::lapic_timer_ready() {
                    let mut ap_look = start_reclaim_one_ap();
                    if let Some(handle) = ap_look.poll() {
                        self.launch_with_ap(pci, blobs, handle)
                    } else {
                        self.phase = GspInitPhase::ReclaimingAp {
                            pci,
                            blobs: Some(blobs),
                            ap_look,
                        };
                        None
                    }
                } else {
                    self.launch_with_ap(pci, blobs, None)
                }
            }
            GspInitPhase::ReclaimingAp {
                pci,
                blobs,
                ap_look,
            } => {
                let handle = ap_look.poll()?;
                let pci = pci.clone();
                let Some(blobs) = blobs.take() else {
                    GSP_INITIALIZING.store(false, Ordering::Release);
                    self.phase = GspInitPhase::Done(None);
                    return Some(Err(String::from("missing GSP firmware blobs")));
                };
                self.launch_with_ap(pci, blobs, handle)
            }
            GspInitPhase::RunningOnAp { handle, payload } => {
                if !payload.finished.load(Ordering::Acquire) || !crate::smp::is_ap_done(*handle) {
                    return None;
                }
                let h = *handle;
                let res = payload
                    .result
                    .take()
                    .unwrap_or_else(|| Err(String::from("GSP init AP aborted")));
                crate::smp::release_dedicated_ap_handle(h);
                GSP_INITIALIZING.store(false, Ordering::Release);
                let final_res = finish_gsp_ui_attach(res);
                self.phase = GspInitPhase::Done(None);
                Some(final_res)
            }
        }
    }
}

impl Drop for GspInitJob {
    fn drop(&mut self) {
        match &mut self.phase {
            GspInitPhase::LoadingFirmware { .. } | GspInitPhase::ReclaimingAp { .. } => {
                GSP_INITIALIZING.store(false, Ordering::Release);
            }
            GspInitPhase::RunningOnAp { handle, payload } => {
                while !payload.finished.load(Ordering::Acquire) || !crate::smp::is_ap_done(*handle)
                {
                    core::hint::spin_loop();
                }
                crate::smp::release_dedicated_ap_handle(*handle);
                GSP_INITIALIZING.store(false, Ordering::Release);
            }
            GspInitPhase::Done(_) => {}
        }
    }
}

fn finish_gsp_ui_attach(res: Result<String, String>) -> Result<String, String> {
    match res {
        Ok(base) => {
            let ui_note = crate::nvgpu_ui::attach();
            Ok(format!("{} | ui={}", base, ui_note))
        }
        Err(e) => Err(e),
    }
}

pub fn init_gsp() -> Result<String, String> {
    if is_ready() {
        return Ok(format!("already initialized: {}", summary_line()));
    }
    if is_initializing() {
        return Err(String::from("GPU initialization already in progress"));
    }
    if crate::iommu::is_quarantined() {
        return Err(String::from(
            "AMD-Vi GPU domain is quarantined after prior DMA failure; reboot required",
        ));
    }
    if crate::iommu::is_gpu_assigned() {
        return Err(String::from(
            "RTX GPU is currently assigned to the active GPU-service micro-VM",
        ));
    }
    let pci = find_tu106m_pci()?;
    // Enable PCI Memory Space + Bus Master BEFORE reading BAR0 MMIO (BOOT_0).
    ring0::pci_enable_bus_master(pci.bus, pci.dev, pci.func);
    let blobs = read_gsp_firmware_sync()?;
    finish_gsp_ui_attach(init_gsp_hw_from_blobs(pci, blobs))
}

fn init_gsp_hw_from_blobs(pci: GpuDeviceInfo, blobs: GspFirmwareBlobs) -> Result<String, String> {
    let t0 = cpu::now_nanos();
    let bar0 = pci.bar0;
    let chip_boot0 = rd32(bar0, NV_PMC_BOOT_0);
    let chip_id = chip_id_from_boot0(chip_boot0);
    if chip_id != TU106_CHIP_ID {
        let pci_cmd = ring0::pci_read32(pci.bus, pci.dev, pci.func, 0x04) & 0xFFFF;
        return Err(format!(
            "expected chip_id {:#x}, got {:#x} (BOOT_0={:#010x} pci_cmd={:#06x})",
            TU106_CHIP_ID, chip_id, chip_boot0, pci_cmd
        ));
    }

    let (gfw_ok, gfw_ms, gfw_plm, gfw_prog) = wait_gfw_boot_ok(bar0);
    if !gfw_ok {
        return Err(format!(
            "GFW devinit timed out after {gfw_ms}ms (plm={gfw_plm:#010x} prog={gfw_prog:#010x})"
        ));
    }

    let wpr2_existing = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    if (wpr2_existing >> 4) != 0 {
        return Err(format!(
            "WPR2 already locked ({:#010x}..{:#010x} pmc={:#010x} vram_reg={:#010x} gfw={}ms/{:#04x}); reboot before re-init",
            rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
            wpr2_existing,
            rd32(bar0, NV_PMC_ENABLE),
            rd32(bar0, NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE),
            gfw_ms,
            gfw_prog & 0xFF,
        ));
    }

    let saved_bar1_block = rd32(bar0, NV_PBUS_BAR1_BLOCK);
    let fb_size = vram_size_bytes(bar0);
    if fb_size < (1u64 << 30) {
        return Err(format!("unexpected VRAM size {:#x}", fb_size));
    }

    kprintln!(
        "[nvgpu] init TU106M ({:02x}:{:02x}.{} boot0={:#x} vram={}MiB bar1_blk={:#x})",
        pci.bus,
        pci.dev,
        pci.func,
        chip_boot0,
        fb_size >> 20,
        saved_bar1_block
    );

    // 1. Read VBIOS from PROM and parse FWSEC_PROD (0x85) v2 descriptor.
    let vbios = parse_vbios_from_prom(bar0)?;
    kprintln!(
        "[nvgpu] VBIOS ok (rom={:#x} fwsec v{} imem={:#x} dmem={:#x})",
        vbios.raw.len(),
        vbios.fwsec.version,
        vbios.fwsec.imem_load_size,
        vbios.fwsec.dmem_load_size
    );

    // 2. Parse the 5 signed tu106 570.144 firmware blobs.
    let GspFirmwareBlobs {
        acr_blob,
        bl_blob,
        booter_load_blob,
        booter_unload_blob,
        gsp_elf,
    } = blobs;
    let (acr_bl_code, acr_bl_boot_addr) = parse_acr_bl(&acr_blob)?;
    let booter_load = parse_hs_booter("booter_load", &booter_load_blob)?;
    let booter_unload = parse_hs_booter("booter_unload", &booter_unload_blob)?;
    let fw_ms = (cpu::now_nanos() - t0) / 1_000_000;
    kprintln!(
        "[nvgpu] parsed 5 fw blobs in {} ms (gsp.bin={} B)",
        fw_ms,
        gsp_elf.len()
    );

    // 3. Parse bootloader.bin RM_RISCV_UCODE_DESC and copy bootloader image to DMA.
    if rd_u32_le(&bl_blob, 0)? != 0x10DE {
        return Err(String::from("bad bootloader.bin magic"));
    }
    let bl_hdr_off = rd_u32_le(&bl_blob, 12)? as usize;
    let bl_data_off = rd_u32_le(&bl_blob, 16)? as usize;
    let bl_data_sz = rd_u32_le(&bl_blob, 20)? as usize;
    let app_version = rd_u32_le(&bl_blob, bl_hdr_off + 28)?;
    let manifest_off = rd_u32_le(&bl_blob, bl_hdr_off + 32)? as u64;
    let monitor_data_off = rd_u32_le(&bl_blob, bl_hdr_off + 40)? as u64;
    let monitor_code_off = rd_u32_le(&bl_blob, bl_hdr_off + 48)? as u64;

    let bl_dma_phys = mem::alloc_dma_zeroed(bl_data_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc bootloader DMA failed"))?;
    unsafe {
        core::ptr::copy_nonoverlapping(
            bl_blob.as_ptr().add(bl_data_off),
            bl_dma_phys as *mut u8,
            bl_data_sz,
        );
    }
    flush_dma_range(bl_dma_phys, bl_data_sz);

    // 4. Extract .fwimage and the architecture-matched signature section from gsp.bin ELF64.
    let gsp_sig_section = probed_nv_arch()
        .gsp_firmware_profile()
        .map_or(".fwsignature_tu10x", |p| p.gsp_sig_section);
    let fwimage = find_elf64_section(&gsp_elf, ".fwimage")?;
    let fwsig = find_elf64_section(&gsp_elf, gsp_sig_section)?;
    let fwimage_len = fwimage.len();
    let fwsig_len = fwsig.len();
    let radix3_phys = build_radix3_for_image(fwimage)?;

    let sig_alloc = align_up_usize(fwsig_len, GSP_PAGE_SIZE);
    let sig_dma_phys = mem::alloc_dma_zeroed(sig_alloc, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc signature DMA failed"))?;
    unsafe {
        core::ptr::copy_nonoverlapping(fwsig.as_ptr(), sig_dma_phys as *mut u8, fwsig_len);
    }
    flush_dma_range(sig_dma_phys, sig_alloc);
    drop(gsp_elf);
    drop(bl_blob);
    drop(acr_blob);
    drop(booter_load_blob);
    drop(booter_unload_blob);

    // 5. Compute exact TU106 LIBOS2 WPR2 layout at top of 8 GiB VRAM.
    let layout = compute_wpr_layout(bar0, fb_size, bl_data_sz as u64, fwimage_len as u64);
    kprintln!(
        "[nvgpu] WPR2 layout: rsvd={:#x} wpr2={:#x}..{:#x} heap={:#x}({}MiB) elf={:#x} boot={:#x} frts={:#x} vga={:#x}",
        layout.non_wpr_addr,
        layout.wpr2_addr,
        layout.wpr2_end,
        layout.heap_addr,
        layout.heap_size >> 20,
        layout.elf_addr,
        layout.boot_addr,
        layout.frts_addr,
        layout.vga_addr,
    );

    // 6. Allocate shared RPC queues (PTE table + 256 KiB cmdq + 256 KiB msgq).
    let q_pages = (QUEUE_SIZE * 2) / GSP_PAGE_SIZE;
    let pte_cnt = q_pages + (q_pages * 8).div_ceil(GSP_PAGE_SIZE);
    let pt_size = align_up_usize(pte_cnt * 8, GSP_PAGE_SIZE);
    let shm_size = pt_size + QUEUE_SIZE * 2;
    let shm_phys = mem::alloc_dma_zeroed(shm_size, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc GSP shm DMA failed"))?;
    unsafe {
        let ptes = core::slice::from_raw_parts_mut(shm_phys as *mut u64, pte_cnt);
        for (i, slot) in ptes.iter_mut().enumerate() {
            *slot = shm_phys + (i as u64) * GSP_PAGE_SIZE as u64;
        }
    }
    let cmdq_phys = shm_phys + pt_size as u64;
    let msgq_phys = cmdq_phys + QUEUE_SIZE as u64;
    let msgq_count = ((QUEUE_SIZE - GSP_PAGE_SIZE) / GSP_PAGE_SIZE) as u32;
    let cmdq_tx = MsgqTxHeader {
        version: 0,
        size: QUEUE_SIZE as u32,
        msg_size: GSP_PAGE_SIZE as u32,
        msg_count: msgq_count,
        write_ptr: 0,
        flags: 1,
        rx_hdr_off: core::mem::size_of::<MsgqTxHeader>() as u32,
        entry_off: GSP_PAGE_SIZE as u32,
    };
    unsafe {
        write_volatile(cmdq_phys as *mut MsgqTxHeader, cmdq_tx);
    }
    flush_dma_range(shm_phys, shm_size);

    // 7. Allocate RMARGS (r570 GSP_ARGUMENTS_CACHED).
    let rm_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc rm_args DMA failed"))?;
    let rm_args = GspArgumentsCached {
        shared_mem_phys_addr: shm_phys,
        page_table_entry_count: pte_cnt as u32,
        _pad0: 0,
        cmd_queue_offset: pt_size as u64,
        stat_queue_offset: (pt_size + QUEUE_SIZE) as u64,
        sr_old_level: 0,
        sr_flags: 0,
        sr_in_pm_transition: 0,
        _pad1: [0; 3],
        gpu_instance: 0,
        b_dmem_stack: 1,
        _pad2: [0; 7],
        profiler_pa: 0,
        profiler_size: 0,
    };
    unsafe {
        write_volatile(rm_args_phys as *mut GspArgumentsCached, rm_args);
    }
    flush_dma_range(rm_args_phys, GSP_PAGE_SIZE);

    // 8. Allocate LIBOS2 log buffers (with PTE arrays) and libos_args page.
    let log_sz = 0x1_0000usize;
    let loginit_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc loginit DMA failed"))?;
    let logintr_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logintr DMA failed"))?;
    let logrm_phys = mem::alloc_dma_zeroed(log_sz, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc logrm DMA failed"))?;
    fill_libos_log_ptes(loginit_phys, log_sz);
    fill_libos_log_ptes(logintr_phys, log_sz);
    fill_libos_log_ptes(logrm_phys, log_sz);

    let libos_args_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc libos_args DMA failed"))?;
    let entries = [
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINIT"),
            pa: loginit_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGINTR"),
            pa: logintr_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("LOGRM"),
            pa: logrm_phys,
            size: log_sz as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
        LibosMemoryRegionInitArg {
            id8: libos_id8("RMARGS"),
            pa: rm_args_phys,
            size: GSP_PAGE_SIZE as u64,
            kind: LIBOS_MEMORY_REGION_CONTIGUOUS,
            loc: LIBOS_MEMORY_REGION_LOC_SYSMEM,
            pad: [0; 6],
        },
    ];
    unsafe {
        core::ptr::copy_nonoverlapping(
            entries.as_ptr(),
            libos_args_phys as *mut LibosMemoryRegionInitArg,
            entries.len(),
        );
    }
    flush_dma_range(libos_args_phys, GSP_PAGE_SIZE);

    // 9. Populate GspFwWprMeta (256 bytes).
    let wpr_meta_phys = mem::alloc_dma_zeroed(GSP_PAGE_SIZE, GSP_PAGE_SIZE)
        .ok_or_else(|| String::from("alloc wpr_meta DMA failed"))?;
    let wpr_meta = GspFwWprMeta {
        magic: GSP_FW_WPR_META_MAGIC,
        revision: GSP_FW_WPR_META_REVISION,
        sysmem_addr_of_radix3_elf: radix3_phys,
        size_of_radix3_elf: layout.elf_size,
        sysmem_addr_of_bootloader: bl_dma_phys,
        size_of_bootloader: layout.boot_size,
        bootloader_code_offset: monitor_code_off,
        bootloader_data_offset: monitor_data_off,
        bootloader_manifest_offset: manifest_off,
        sysmem_addr_of_signature: sig_dma_phys,
        size_of_signature: fwsig_len as u64,
        gsp_fw_rsvd_start: layout.non_wpr_addr,
        non_wpr_heap_offset: layout.non_wpr_addr,
        non_wpr_heap_size: layout.non_wpr_size,
        gsp_fw_wpr_start: layout.wpr2_addr,
        gsp_fw_heap_offset: layout.heap_addr,
        gsp_fw_heap_size: layout.heap_size,
        gsp_fw_offset: layout.elf_addr,
        boot_bin_offset: layout.boot_addr,
        frts_offset: layout.frts_addr,
        frts_size: layout.frts_size,
        gsp_fw_wpr_end: layout.wpr2_end,
        fb_size: layout.fb_size,
        vga_workspace_offset: layout.vga_addr,
        vga_workspace_size: layout.vga_size,
        boot_count: 0,
        partition_rpc_addr: 0,
        partition_rpc_req_off: 0,
        partition_rpc_rep_off: 0,
        elf_code_offset: 0,
        elf_data_offset: 0,
        elf_code_size: 0,
        elf_data_size: 0,
        ls_ucode_version: 0,
        gsp_fw_heap_vf_partition_count: 0,
        flags: 0,
        padding: [0; 2],
        pmu_reserved_size: 0,
        verified: 0,
    };
    unsafe {
        write_volatile(wpr_meta_phys as *mut GspFwWprMeta, wpr_meta);
    }
    flush_dma_range(wpr_meta_phys, GSP_PAGE_SIZE);

    // 10. Build patched FWSEC-FRTS (boot) and FWSEC-SB (teardown) DMA images.
    let fwsec_frts_phys =
        build_patched_fwsec_dma(&vbios, FWSEC_CMD_FRTS, layout.frts_addr, layout.frts_size)?;
    let fwsec_sb_phys = build_patched_fwsec_dma(&vbios, FWSEC_CMD_SB, 0, 0)?;
    let fwsec_desc = vbios.fwsec.clone();
    drop(vbios);

    let mut st = NvGpuState {
        pci,
        bar0,
        chip_boot0,
        chip_id,
        saved_bar1_block,
        layout,
        app_version,
        wpr_meta_phys,
        libos_args_phys,
        loginit_phys,
        logintr_phys,
        logrm_phys,
        cmdq_phys,
        msgq_phys,
        msgq_count,
        cmdq_seq: 0,
        fwsec_sb_dma_phys: fwsec_sb_phys,
        fwsec_sb_desc: fwsec_desc.clone(),
        acr_bl_code,
        acr_bl_boot_addr,
        booter_unload,
        gpu_name: String::from("TU106M"),
        fb_bus_width: 0,
        l2_cache_size: 0,
        bar1_pde_base: 0,
        bar2_pde_base: 0,
        h_internal_client: 0,
        h_internal_device: 0,
        h_internal_subdevice: 0,
        seq_count: 0,
        init_ms: 0,
        gsp_running: false,
        last_errors: Vec::new(),
        rpc_tx_buf: Vec::new(),
    };

    // 11. Pre-enqueue GSP_SET_SYSTEM_INFO and SET_REGISTRY before starting GSP.
    kprintln!(
        "[nvgpu] DMA addrs: fwsec={:#x} radix3={:#x} wpr_meta={:#x} libos={:#x} shm={:#x}",
        fwsec_frts_phys,
        radix3_phys,
        wpr_meta_phys,
        libos_args_phys,
        shm_phys
    );
    st.enqueue_system_info()?;
    st.enqueue_registry_table()?;

    // 12. Execute FWSEC-FRTS on GSP to populate power/clock tables and set WPR2.
    kprintln!("[nvgpu] executing FWSEC-FRTS on GSP...");
    run_fwsec_on_gsp(
        bar0,
        chip_boot0,
        fwsec_frts_phys,
        &fwsec_desc,
        &st.acr_bl_code,
        st.acr_bl_boot_addr,
        "fwsec-frts",
    )?;
    let frts_err = rd32(bar0, NV_PBUS_SW_SCRATCH_BASE + 0x0E * 4) >> 16;
    let wpr2_lo = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO);
    let wpr2_hi = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    kprintln!(
        "[nvgpu] FWSEC-FRTS done: err={:#06x} WPR2={:#010x}..{:#010x}",
        frts_err,
        wpr2_lo,
        wpr2_hi
    );
    if frts_err != 0 || wpr2_hi == 0 {
        return Err(format!(
            "FWSEC-FRTS failed: err={:#06x} WPR2={:#010x}..{:#010x}",
            frts_err, wpr2_lo, wpr2_hi
        ));
    }

    // 13. Reset GSP engine and hand libos_args physical address via MAILBOX0/1.
    falcon_reset_eng(bar0, NV_PGSP_BASE)?;
    wr32(bar0, NV_PGSP_BASE + FLCN_MAILBOX0, libos_args_phys as u32);
    wr32(
        bar0,
        NV_PGSP_BASE + FLCN_MAILBOX1,
        (libos_args_phys >> 32) as u32,
    );

    // 14. Execute booter_load on SEC2 (AES-128 HS ucode verifies & loads GSP-RM into WPR2).
    kprintln!(
        "[nvgpu] executing booter_load on SEC2 (wpr_meta={:#x})...",
        wpr_meta_phys
    );
    run_hs_booter_on_sec2(
        bar0,
        chip_boot0,
        &booter_load,
        wpr_meta_phys as u32,
        (wpr_meta_phys >> 32) as u32,
        "booter-load",
    )?;
    wr32(bar0, NV_PGSP_BASE + FLCN_OS, st.app_version);
    if !gsp_riscv_active(bar0) {
        return Err(format!(
            "booter_load finished but GSP RISC-V is inactive | {}",
            st.diag_string()
        ));
    }
    kprintln!("[nvgpu] booter_load ok, GSP RISC-V active, waiting for msgq init...");

    // Wait for GSP to initialize msgqTxHeader (entryOff == 0x1000).
    let mq_start = cpu::now_nanos();
    while unsafe { read_volatile((st.msgq_phys + 28) as *const u32) } != GSP_PAGE_SIZE as u32 {
        if cpu::now_nanos().saturating_sub(mq_start) > 6_000_000_000 {
            let e = format!("timeout waiting for GSP msgq init | {}", st.diag_string());
            kprintln!("[nvgpu] {}", e);
            unsafe {
                GPU_STATE = Some(st);
            }
            return Err(e);
        }
        cpu::busy_wait_us(50);
    }
    kprintln!("[nvgpu] GSP msgq initialized, waiting for GSP_INIT_DONE...");

    // 15. Wait for GSP_INIT_DONE while executing RUN_CPU_SEQUENCER events.
    if let Err(e) = st.wait_rpc(RPC_EV_GSP_INIT_DONE, 0, 12_000) {
        kprintln!("[nvgpu] GSP_INIT_DONE failed: {}", e);
        unsafe {
            GPU_STATE = Some(st);
        }
        return Err(e);
    }
    st.gsp_running = true;

    // Keep UEFI GOP linear framebuffer mapping at BAR1 intact.
    let post_bar1_blk = rd32(bar0, NV_PBUS_BAR1_BLOCK);
    if post_bar1_blk != saved_bar1_block {
        kprintln!(
            "[nvgpu] BAR1_BLOCK changed {:#010x} -> {:#010x}; restoring {:#010x} for GOP",
            saved_bar1_block,
            post_bar1_blk,
            saved_bar1_block
        );
        wr32(bar0, NV_PBUS_BAR1_BLOCK, saved_bar1_block);
    }

    // 16. Query static config info (confirms bidirectional RPC works).
    if let Err(e) = st.fetch_static_info() {
        kprintln!("[nvgpu] GET_GSP_STATIC_INFO warn: {}", e);
    }

    st.init_ms = (cpu::now_nanos() - t0) / 1_000_000;
    let msg = format!(
        "GSP_INIT_DONE name='{}' chip={:#x} vram={}MiB bus_w={}b l2={}KiB rsvd_start={:#x} wpr2={:#x}..{:#x} seq={} temp={}C bar1_blk={:#x}->{:#x} init_ms={}",
        st.gpu_name,
        st.chip_id,
        st.layout.fb_size >> 20,
        st.fb_bus_width,
        st.l2_cache_size >> 10,
        st.layout.non_wpr_addr,
        rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_LO),
        rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI),
        st.seq_count,
        gpu_temp_c(),
        saved_bar1_block,
        post_bar1_blk,
        st.init_ms,
    );
    kprintln!("[nvgpu] {}", msg);
    unsafe {
        GPU_STATE = Some(st);
    }
    // 17. Bring up Turing MMU VER2 + golden GR context + user COMPUTE (0xC5C0) & COPY (0xC5B5) channels + P0 boost.
    let compute_note = match crate::nvgpu_exec::init_compute() {
        Ok(s) => s,
        Err(e) => {
            kprintln!(
                "[nvgpu] compute channel init failed ({}); unloading GSP to unlock WPR2",
                e
            );
            let _ = unload_gsp_inner();
            return Err(format!("GSP up ({}) but compute init failed: {}", msg, e));
        }
    };
    GPU_READY.store(true, Ordering::Release);
    Ok(format!("{} | {}", msg, compute_note))
}

/// Cleanly stops GSP-RM and tears down WPR2 (`POST /gpu/unload` and `cpu::reboot()`).
pub fn unload_gsp() -> Result<String, String> {
    if is_initializing() {
        return Err(String::from("GPU initialization in progress"));
    }
    crate::nvgpu_ui::detach();
    unload_gsp_inner()
}

fn unload_gsp_inner() -> Result<String, String> {
    crate::nvgpu_llm::unload_active();
    crate::nvgpu_qwen4::unload_active();
    crate::nvgpu_exec::teardown();
    let st = match unsafe { (*core::ptr::addr_of_mut!(GPU_STATE)).as_mut() } {
        Some(s) => s,
        None => return Ok(String::from("not initialized")),
    };
    let bar0 = st.bar0;
    let mut notes = String::with_capacity(128);

    if st.gsp_running {
        // rpc_unloading_guest_driver_v1F_07: bInPMTransition=0, bGc6Entering=0, newLevel=0
        let req = [0u8; 8];
        if let Err(e) = st.send_rpc(RPC_FN_UNLOADING_GUEST_DRIVER, &req) {
            let _ = write!(notes, "unload_send_err={e} ");
        } else if let Err(e) = st.wait_rpc(RPC_FN_UNLOADING_GUEST_DRIVER, 0, 3000) {
            let _ = write!(notes, "unload_wait_err={e} ");
        } else {
            notes.push_str("rpc_unload=ok ");
        }
        st.gsp_running = false;
    }

    let _ = falcon_full_reset(bar0, NV_PGSP_BASE, st.chip_boot0);

    match run_fwsec_on_gsp(
        bar0,
        st.chip_boot0,
        st.fwsec_sb_dma_phys,
        &st.fwsec_sb_desc,
        &st.acr_bl_code,
        st.acr_bl_boot_addr,
        "fwsec-sb",
    ) {
        Ok(()) => {
            let sb_err = rd32(bar0, NV_PBUS_SW_SCRATCH_BASE + 0x15 * 4) & 0xFFFF;
            let _ = write!(notes, "fwsec_sb={sb_err:#06x} ");
        }
        Err(e) => {
            let _ = write!(notes, "fwsec_sb_err={e} ");
        }
    }

    if rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI) != 0 {
        match run_hs_booter_on_sec2(
            bar0,
            st.chip_boot0,
            &st.booter_unload,
            0xFF,
            0xFF,
            "booter-unload",
        ) {
            Ok(()) => notes.push_str("booter_unload=ok "),
            Err(e) => {
                let _ = write!(notes, "booter_unload_err={e} ");
            }
        }
    }

    let wpr2_hi = rd32(bar0, NV_PFB_PRI_MMU_WPR2_ADDR_HI);
    wr32(bar0, NV_PBUS_BAR1_BLOCK, st.saved_bar1_block);
    GPU_READY.store(false, Ordering::Release);
    unsafe {
        GPU_STATE = None;
    }
    let _ = write!(notes, "wpr2_hi={wpr2_hi:#010x}");
    kprintln!("[nvgpu] unload done: {}", notes);
    Ok(notes)
}

pub fn shutdown_if_active() {
    if unsafe { (*core::ptr::addr_of!(GPU_STATE)).is_some() } {
        let _ = unload_gsp();
    }
}
