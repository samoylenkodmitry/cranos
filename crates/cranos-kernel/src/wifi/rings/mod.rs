//! Pure, host-testable ring ownership state machines (RX used/free rings, Q0 command ring
//! occupancy & timeout quarantine, Q1 TX SSN ring advance) and CCMP-128 key/replay tracking
//! for the Intel AX200 Gen2 wireless driver.

#![allow(dead_code)]

mod ccmp;
mod cmd;
mod index;
mod rate;
mod rx;
mod tx;

pub use ccmp::{CcmpReplayError, CcmpReplayState, NON_QOS_TID};
pub use cmd::{CmdComplete, CmdRingState};
#[cfg(test)]
pub use rate::{FC_FROM_DS, FC_TO_DS, qos_control_offset};
pub use rate::{decode_iwl_rate_mbps, vht_ctrl_pos_for_center, vht_mcs_mask_for_nss};
#[cfg(test)]
pub use rx::RxBufOwner;
pub use rx::RxRingState;
#[cfg(test)]
pub use tx::TxAdvance;
pub use tx::TxRingState;

#[cfg(test)]
#[path = "../tests/rings_tests.rs"]
mod tests;
