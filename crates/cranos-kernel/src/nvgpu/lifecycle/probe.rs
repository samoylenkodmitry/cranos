use alloc::string::String;
use core::fmt::Write as _;
use core::sync::atomic::Ordering;

use cranos_runtime::nvgpu_host_hotpath::{
    write_nvgpu_summary_idle_into, write_nvgpu_summary_ready_into,
};

use crate::cpu;
use crate::ext4;
use crate::ring0;

use super::super::falcon::gsp_riscv_active;
use super::super::mmio::*;
use super::super::types::*;
use super::super::vbios::parse_vbios_from_prom;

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
