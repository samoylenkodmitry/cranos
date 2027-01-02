mod call;
mod lifecycle;
mod types;

pub(super) use lifecycle::{VMM_SVC, is_persistent_ready_on_bsp, ring3_ready};
pub(super) use types::{VmmCallError, VmmServiceSlot};
