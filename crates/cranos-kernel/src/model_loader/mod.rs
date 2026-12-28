//! Non-blocking bare-metal model loader and model-list rescan orchestrator (`#415`).
//!
//! Replaces the old synchronous `load_discovered_model` stall with a main-loop state machine:
//! 1. Optional async model discovery (`read_later`) for HTTP requests before the first scan.
//! 2. Capability-based GPU ownership selection (`cranos_runtime::gpu_startup_policy`): keeps an
//!    active/idle `gpu-service` running for shared-card LLM compute (never tearing it down unless
//!    explicitly forced to native-only mode or unsupported) and overlaps `gpu-service` startup with
//!    NVMe streaming on >= 16 GiB hosts, while keeping bare-metal native GSP first-class otherwise.
//! 3. Non-blocking native GSP bring-up (`nvgpu::GspInitJob`: `read_later` firmware + AP HW init)
//!    or non-blocking shared-card attach (`SharedCardOpenJob`).
//! 4. Pipelined NVMe Queue #2 + AP-memcpy streaming (`model_stream::DiskModelStreamer`).
//! 5. Off-BSP GGUF parsing on a dedicated AP core (`ParseApJob`).
//! 6. Incremental dense KV cache zeroing (`mem::reserve_dense_kv_unzeroed`).
//! 7. Stepped GPU weight upload (`nvgpu_llm::GpuUploadJob`, `<= 6 ms` per desktop pass).

mod parse_ap;
mod poll;
mod stages;
mod state;

pub use state::{
    ActiveModelLoad, is_models_scanned, is_models_scanning, models_off_ui_scan_count,
    note_models_scanned_at_boot,
};
