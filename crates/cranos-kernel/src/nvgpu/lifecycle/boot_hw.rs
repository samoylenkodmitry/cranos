use alloc::format;
use alloc::string::String;
use core::ptr::read_volatile;
use core::sync::atomic::Ordering;

use crate::cpu;
use crate::kprintln;
use crate::ring0::{self, GpuDeviceInfo};

use super::super::falcon::*;
use super::super::mmio::*;
use super::super::types::*;
use super::dma_stage::{StagedGspBoot, stage_gsp_boot};
use super::init_job::{GspFirmwareBlobs, is_initializing, read_gsp_firmware_sync};
use super::probe::{is_ready, summary_line, wait_gfw_boot_ok};
use super::teardown::unload_gsp_inner;

pub(super) fn finish_gsp_ui_attach(res: Result<String, String>) -> Result<String, String> {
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

pub(super) fn init_gsp_hw_from_blobs(
    pci: GpuDeviceInfo,
    blobs: GspFirmwareBlobs,
) -> Result<String, String> {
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

    let StagedGspBoot {
        state: mut st,
        fwsec_frts_phys,
        fwsec_desc,
        booter_load,
        radix3_phys,
        shm_phys,
    } = stage_gsp_boot(pci, chip_boot0, saved_bar1_block, fb_size, blobs, t0)?;

    let wpr_meta_phys = st.wpr_meta_phys;
    let libos_args_phys = st.libos_args_phys;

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
