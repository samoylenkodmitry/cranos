mod config;
mod enter;
mod regs;
mod report;

pub(in crate::vtx) use config::{
    ContainerStageConfig, OvmfCowEptLayout, ShadowMsrMap, ZygoteStageConfig,
};
pub(in crate::vtx) use enter::vtx_enter_guest;
pub use regs::VtxGuestRegs;
pub use report::VtxProbeReport;
pub(in crate::vtx) use report::{format_vtx_probe_err_fields, merge_json_object};
