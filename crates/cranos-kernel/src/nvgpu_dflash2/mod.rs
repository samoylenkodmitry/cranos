//! Native bare-metal TU106M (RTX 2070) GPU engine for DFlash2 block-diffusion speculative decoding.
//!
//! Runs `RadixArk/Qwen4-35B-A3B-Dflash2` (`Q8_0`, 5 causal GQA layers, 2-tap grouped dynamic
//! depthwise conv, 2048-slot F16 SWA ring KV, shared target `token_embd` and `lm_head`, and
//! RAM-resident low-rank 256 predecessor/successor candidate selector).

mod disk_loader;
mod draft;
mod inject;
mod qmd;
mod types;
mod upload;
mod upload_finish;

pub(crate) use disk_loader::DFlash2DiskLoader;
pub(crate) use types::{
    DFlash2DraftJob, DFlash2InjectJob, DrainingFence, DrainingFences, NvGpuDFlash2,
};
pub(crate) use upload::DFlash2UploadJob;
