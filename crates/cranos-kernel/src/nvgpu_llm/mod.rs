//! Bare-metal TU106M (RTX 2070) GPU inference engine for dense pure-`Q8_0` LLMs (`ZeroApp-2B`).
//!
//! Repacks GGML 34-byte `Q8_0` blocks on GPU during load into 32-byte-aligned `qs` (`[i8]`) +
//! `ds` (`[f16]`) so `matvec_q8_0_dp4a` runs 128-bit coalesced `v4.u32` loads and Turing
//! `dp4a.s32.s32` at ~97% of GDDR6 hardware bandwidth (~342 GB/s).
//!
//! Pre-builds the entire 42-layer transformer as a single hardware-chained `QMDV02_03` pipeline
//! (~550 QMDs in coherent sysmem). Each token launch patches only `tok`, `pos`, and `seq_len`,
//! writes one GPFIFO entry, rings the `NV_USERMODE` doorbell, and awaits one sysmem semaphore.

mod forward;
mod graph;
mod infer;
mod repack;
mod stream_upload;
mod upload;
mod upload_steps;

pub use forward::Output;
pub use infer::{begin_token, cancel_token, poll_token, token_pending};
pub use upload::{
    DenseUploadJob, GpuUploadJob, UploadStep, begin_streaming_upload, begin_upload, try_load_model,
};

use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::nvgpu_host_hotpath::write_dense_llm_status_line_into;

use crate::kprintln;
use crate::nvgpu_card::GpuSysBuf;
use crate::nvgpu_exec;

const SLOT_STRIDE: usize = 768; // 256B QMDV02_03 + 512B cbuf0 (both 256-byte aligned!)

#[derive(Clone, Copy)]
struct Q8MatGpu {
    qs_va: u64,
    ds_va: u64,
}

#[derive(Clone, Copy)]
struct LayerGpu {
    attn_norm: u64,
    q: Q8MatGpu,
    k: Q8MatGpu,
    v: Q8MatGpu,
    o: Q8MatGpu,
    ffn_norm: u64,
    gate: Q8MatGpu,
    up: Q8MatGpu,
    down: Q8MatGpu,
    kc: u64,
    vc: u64,
}

struct NvGpuLlm {
    n_layers: usize,
    vocab_size: usize,
    max_seq_len: usize,
    upload_ms: u64,
    vram_used_mib: u64,
    // Pre-built hardware-chained QMD pipeline: CPU shadow in coherent sysmem, executed from VRAM
    // (fits inside TU106M's 4 MiB L2 cache so SM cbuf0 reads never cross PCIe).
    graph_sys: GpuSysBuf,
    graph_vram_va: u64,
    last_layer_down_slot: usize,
    output_norm_slot: usize,
    argmax_slot: usize,
    // Byte offsets within `graph_sys` for fast per-token patching.
    tok_patch_off: usize,
    rope_pos_offs: Vec<usize>,
    attn_seq_offs: Vec<usize>,
    // Track cached tail wiring so consecutive decode/prefill tokens only update 4-byte semaphore payload.
    tail_with_logits: bool,
    down_release_armed: bool,
    patch_copies: Vec<(u64, u64, usize)>,
    forward: forward::Forward,
    // Output buffers.
    logits_va: u64,
    argmax_sys: GpuSysBuf,
}

static GPU_LLM_ACTIVE: AtomicBool = AtomicBool::new(false);
static mut ACTIVE_LLM: Option<Box<NvGpuLlm>> = None;

pub fn is_active() -> bool {
    GPU_LLM_ACTIVE.load(Ordering::Acquire) || crate::nvgpu_qwen4::is_active()
}

pub fn status_line() -> String {
    if crate::nvgpu_qwen4::is_active() {
        return crate::nvgpu_qwen4::status_line();
    }
    if let Some(m) = unsafe { (*core::ptr::addr_of!(ACTIVE_LLM)).as_deref() } {
        let mut out = String::with_capacity(64);
        write_dense_llm_status_line_into(&mut out, m.n_layers, m.vram_used_mib, m.upload_ms);
        out
    } else {
        String::from("inactive")
    }
}

/// Arms an asynchronous, frame-budgeted GPU state reset without blocking Core 0.
pub fn request_reset_state() {
    if crate::nvgpu_qwen4::is_active() {
        crate::nvgpu_qwen4::request_reset_state();
    }
}

pub fn unload_active() {
    crate::nvgpu_qwen4::unload_active();
    GPU_LLM_ACTIVE.store(false, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let had = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).take().is_some() };
    if had {
        let _ = nvgpu_exec::with_compute(|st| {
            st.reset_model_arena();
            Ok(())
        });
        kprintln!("[nvgpu-llm] unloaded GPU model weights and reclaimed VRAM");
    }
}

/// Detaches any active GPU model handle without issuing blocking shared-card RPCs.
/// Native GSP defers reuse until its last fence completes. Shared-card teardown uses
/// asynchronous `mem::begin_release_model_arena` (`CardClose`).
pub fn detach_active_for_async_unload() {
    crate::nvgpu_qwen4::detach_active_for_async_unload();
    GPU_LLM_ACTIVE.store(false, Ordering::Release);
    crate::vram_arbiter::set_active_kv_plan(None);
    let had = unsafe { (*core::ptr::addr_of_mut!(ACTIVE_LLM)).take().is_some() };
    if had {
        if nvgpu_exec::is_compute_ready() {
            let _ = nvgpu_exec::with_compute(|st| {
                if st.is_native() {
                    st.reset_model_arena();
                }
                Ok(())
            });
            kprintln!("[nvgpu-llm] detached native GPU model weights");
        } else {
            kprintln!("[nvgpu-llm] detached shared GPU model weights for async teardown");
        }
    }
}

fn clear_active_for_reupload() {
    crate::nvgpu_qwen4::clear_active_for_reupload();
    GPU_LLM_ACTIVE.store(false, Ordering::Release);
    unsafe {
        let _ = (*core::ptr::addr_of_mut!(ACTIVE_LLM)).take();
    }
}
