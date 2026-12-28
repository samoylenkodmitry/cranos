mod ap_worker;
mod base_boot;
mod bsp_worker;
mod cow_clone;
mod mmio_bus;
mod probe;
mod smp_mem;
mod vcpu_snap;

pub(super) use base_boot::{ZygoteBaseBootResult, boot_and_persist_ovmf_zygote};
pub use probe::run_vtx_ovmf_zygote_probe;
pub(super) use vcpu_snap::{
    build_ovmf_cow_ept, scan_fb_banner_crc_frames, scan_fb_banner_crc_vcpu,
};
