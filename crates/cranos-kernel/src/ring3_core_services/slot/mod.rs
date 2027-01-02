mod call;
mod globals;
mod instance;
mod types;

pub(crate) use globals::ring3_ready;
pub(super) use globals::{
    FAULT_TIMEOUT_PROBE_NS, GPU_SUBMITTER, HTTP_SVC, NEXT_GPU_JOB_ID, QWEN_SVC, XAPIAN_SVC,
};
pub(super) use types::{ServiceCallError, ServiceCallSuccess};
