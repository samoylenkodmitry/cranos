#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod dflash2;
pub mod gguf;
pub mod inkling2;
pub mod math;
pub mod model;
#[forbid(unsafe_code)]
pub mod moe_dispatch;
pub mod quant;
pub mod qwen4exp;
pub mod routecrack;
pub mod stream_plan;
pub mod tokenizer;

pub use dflash2::{DFlash2Config, DFlash2Layer, DFlash2Mat, DFlash2Model};
pub use gguf::{GgmlType, GgufFile, GgufMap};
pub use inkling2::{
    INKLING2_MAX_BATCH, INKLING2_MAX_SPEC_BATCH, Inkling2Config, Inkling2Model, Inkling2State,
    LogitsMode, LoopCdMode,
};
pub use model::{
    CANCELLED_ERR, DenseQ8LayerView, DenseQ8View, InferenceState, KvCache, Model, ModelConfig,
    ParallelRunner, Sampler, SerialRunner,
};
pub use moe_dispatch::{
    EXP_DESC_BYTES, MOE_MAX_BATCH, MOE_MAX_EXPERTS, MOE_MAX_UNIQ, MOE_TOP_K, MoeDispatchPlan,
    MoeDispatchScratch,
};
pub use quant::SimdCaps;
pub use qwen4exp::{
    Qwen4DeltaNetWeights, Qwen4Exp3d, Qwen4ExpConfig, Qwen4ExpModel, Qwen4ExpState,
    Qwen4GroupedMoeScratch, Qwen4HcWeights, Qwen4Layer, Qwen4Mat, Qwen4Mixer, Qwen4MoeScratch,
    Qwen4PleWeights, Qwen4QsaWeights,
};
pub use routecrack::{RC2_MAX_DRAFT, RouteCrackEngine, RouteCrackStats, select_top_k_indices};
pub use tokenizer::{ChatMessage, ChatRole, ChatToolCall, Tokenizer, Utf8StreamDecoder};
