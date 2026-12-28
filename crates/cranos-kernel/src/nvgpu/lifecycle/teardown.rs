use alloc::string::String;
use core::fmt::Write as _;
use core::sync::atomic::Ordering;

use crate::kprintln;

use super::super::falcon::{falcon_full_reset, run_fwsec_on_gsp, run_hs_booter_on_sec2};
use super::super::mmio::{rd32, wr32};
use super::super::types::*;
use super::init_job::is_initializing;

/// Cleanly stops GSP-RM and tears down WPR2 (`POST /gpu/unload` and `cpu::reboot()`).
pub fn unload_gsp() -> Result<String, String> {
    if is_initializing() {
        return Err(String::from("GPU initialization in progress"));
    }
    crate::nvgpu_ui::detach();
    unload_gsp_inner()
}

pub(super) fn unload_gsp_inner() -> Result<String, String> {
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
