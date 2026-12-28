use alloc::string::String;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::push_json_bool as push_bool;
use cranos_runtime::ring3_vmm::{
    LINUX_BOOT_FLAG, LINUX_HDR_MAGIC, Ring3BootParamsReply, Ring3BootParamsReq,
    Ring3WindowSurfaceReply, WINDOW_FMT_ARGB8888, WINDOW_FMT_XRGB8888,
    push_ring3_vmm_status_json_into,
};

use crate::process;

use super::slot::{VMM_SVC, is_persistent_ready_on_bsp, ring3_ready};

// Live delegation hook called by `svm.rs::write_linux_e820` on the BSP.
pub(crate) fn build_linux_e820_ring3(
    low_ram_bytes: u64,
    high_ram_start: u64,
    high_ram_end: u64,
    include_ecam: bool,
) -> Option<(u8, [u8; 80])> {
    if !ring3_ready() {
        return None;
    }
    let mut slot = VMM_SVC.lock();
    let mut req = core::mem::take(&mut slot.req_scratch);
    let spec = Ring3BootParamsReq {
        low_ram_bytes,
        high_ram_start,
        high_ram_end,
        include_ecam,
        ramdisk_addr: 0,
        ramdisk_size: 0,
        cmdline: b"",
    };
    let encode_ok = spec.encode_into(&mut req).is_ok();
    let res = if encode_ok {
        slot.call_ring3(&req, None).ok()
    } else {
        None
    };
    req.clear();
    if req.capacity() <= 4096 {
        slot.req_scratch = req;
    }
    let ok = res?;
    if ok.status != 0 || ok.cpl != 3 {
        return None;
    }
    let rep = Ring3BootParamsReply::decode(&ok.payload)?;
    if rep.cpl != 3 || rep.boot_flag != LINUX_BOOT_FLAG || rep.hdr_magic != LINUX_HDR_MAGIC {
        return None;
    }
    Some((rep.e820_count, rep.e820_raw))
}

// Live BSP delegation hook called by `svm.rs` on `HC_WINDOW_PRESENT_GVA | HC_WINDOW_XRGB_GVA`
// when the persistent Ring-3 VMM service is active (zero per-frame page allocations).
pub(crate) fn validate_window_present_ring3(
    is_xrgb: bool,
    width: u32,
    height: u32,
    stride: u32,
    base_gva: u64,
) -> Option<bool> {
    if !is_persistent_ready_on_bsp() {
        return None;
    }
    let mut slot = VMM_SVC.lock();
    if !slot.persistent {
        return None;
    }
    let mut req = core::mem::take(&mut slot.req_scratch);
    let fmt = if is_xrgb {
        WINDOW_FMT_XRGB8888
    } else {
        WINDOW_FMT_ARGB8888
    };
    Ring3WindowSurfaceReply::encode_present_request(fmt, width, height, stride, base_gva, &mut req);
    let res = slot.call_ring3(&req, None).ok();
    req.clear();
    if req.capacity() <= 4096 {
        slot.req_scratch = req;
    }
    let ok = res?;
    let rep = Ring3WindowSurfaceReply::decode(&ok.payload)?;
    if rep.cpl != 3 {
        return None;
    }
    Some(ok.status == 0 && rep.accepted)
}

pub(crate) fn status_json() -> String {
    let view = VMM_SVC.lock().status_view();
    let mut out = String::with_capacity(640);
    push_ring3_vmm_status_json_into(&mut out, &view);
    out
}

pub(crate) fn stop_json() -> String {
    let (leaked_bytes, active_grants_after, view) = {
        let mut slot = VMM_SVC.lock();
        let (leaked, grants) = slot.stop_persistent();
        (leaked, grants, slot.status_view())
    };
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\":true,\"persistent\":");
    push_bool(&mut out, view.persistent);
    out.push_str(",\"leaked_bytes\":");
    write_u64_dec_into(&mut out, leaked_bytes as u64);
    out.push_str(",\"active_grants_after\":");
    write_u64_dec_into(&mut out, active_grants_after as u64);
    out.push_str(",\"vmm_bytes\":");
    write_u64_dec_into(&mut out, view.bytes as u64);
    out.push_str(",\"ring3_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::allocated() as u64);
    out.push_str(",\"core_service_allocated_bytes\":");
    write_u64_dec_into(&mut out, process::core_service_allocated() as u64);
    out.push('}');
    out
}
