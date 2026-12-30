use alloc::string::String;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{UiFingerprint, UiFingerprintHasher};

use super::super::types::SystemSummary;

pub(super) fn hash_sys_summary(h: &mut UiFingerprintHasher, sys: &SystemSummary) {
    h.write_str(&sys.cpu_brand);
    h.write_usize(sys.logical_cores);
    h.write_usize(sys.physical_cores);
    h.write_usize(sys.ram_mib);
    h.write_usize(sys.arena_mib);
    h.write_str(&sys.simd_label);
    h.write_bool(sys.huge_pages_1g);
    h.write_u64(sys.barrier_ns);
    h.write_str(&sys.gop_res);
    h.write_str(&sys.input_summary);
    h.write_str(&sys.storage_summary);
    h.write_str(&sys.audio_summary);
    h.write_str(&sys.net_summary);
    match &sys.link {
        Some(link) => {
            h.write_u64(1);
            h.write_bool(link.wireless);
            h.write_bool(link.up);
            match link.address {
                Some(ip) => {
                    h.write_u64(1);
                    h.write_bytes(&ip);
                }
                None => h.write_u64(0),
            }
        }
        None => h.write_u64(0),
    }
    h.write_str(&sys.model_name);
    h.write_str(&sys.model_detail);
    h.write_bool(sys.has_model);
    h.write_bool(sys.is_looped);
    h.write_bool(sys.has_routecrack);
    h.write_bool(sys.has_tools);
    h.write_u64(sys.boot_ms);
}

pub(in crate::ui) fn fp_sys(sys: &SystemSummary) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    hash_sys_summary(&mut h, sys);
    h.finish()
}

pub(in crate::ui) fn fp_str(s: &str) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_str(s);
    h.finish()
}

pub(in crate::ui) fn fp_str_slice(items: &[String]) -> UiFingerprint {
    let mut h = UiFingerprintHasher::new();
    h.write_usize(items.len());
    for item in items {
        h.write_str(item);
    }
    h.finish()
}
