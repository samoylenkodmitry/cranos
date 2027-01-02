//! In-kernel `WGSL -> Naga IR -> SPIR-V 1.3` parser, validator, capability policy filter,
//! and canonical `CRNP_NAGA_V1` key generator.

mod compile;
#[path = "../wgpu_naga_eval/mod.rs"]
mod naga_eval;
mod policy;

pub(super) use compile::{compile_wgsl_to_spirv, validate_backdrop_wgsl_pass};
pub(super) use naga_eval::CompiledFragmentShadow;
