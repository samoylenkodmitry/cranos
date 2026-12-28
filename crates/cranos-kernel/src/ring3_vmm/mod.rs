// Isolated Ring-3 VMM service host on dedicated `PagePool::CoreService` (#2).
//
// Executes Linux x86-64 `boot_params` / e820 construction, `virtio-mmio` v2 register mediation &
// split-virtqueue descriptor validation, 4-level/5-level (`LA57`) guest GVA page-table walking,
// and guest window surface/event transport inside a hardware-isolated `CPL=3` strict-`W^X` ELF
// process with zero hardware/DMA grants and read-only workspace isolation.

#![forbid(unsafe_code)]

mod hooks;
mod slot;
mod verify;
mod verify_boot_virtio;
mod verify_gva_window;

pub(crate) use hooks::{
    build_linux_e820_ring3, status_json, stop_json, validate_window_present_ring3,
};
pub(crate) use verify::verify_json;
