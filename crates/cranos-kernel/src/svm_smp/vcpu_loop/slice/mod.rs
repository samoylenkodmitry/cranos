mod context;
mod halt;
mod prepare;
mod run;
mod wait;

pub(super) use context::{LoopAction, SliceCtx};
pub(in crate::svm_smp) use run::run_vcpu_slice;
