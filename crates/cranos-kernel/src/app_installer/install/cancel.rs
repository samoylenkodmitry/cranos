use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::installer::{CancelDecision, StorageWait};
use cranos_runtime::ui_apps_drvhost_hotpath::write_wrapped_str_into;

use crate::read_later::Look;

use super::super::http::answer;
use super::super::state::{BUILDER_JOB, BUILDER_SESSION, STATE, WORK, sync_install_flags};

/// Requests job-scoped cancellation of the active package install for exact `job_id`.
///
/// The image lock stays reserved until the cancelled builder guest exits and cleanup finishes.
/// Rejected when `job_id` is zero/mismatched or once publication has started (`InstallStage::Publishing`).
pub fn cancel_install(job_id: u64) -> Result<String, String> {
    let decision = {
        let mut st = STATE.lock();
        if let Some(package) = StorageWait::cancel(&mut st.storage_wait, job_id) {
            let mut msg = String::with_capacity(24 + package.len());
            write_wrapped_str_into(&mut msg, "Cancelled install of '", &package, "'");
            st.target.install_ended();
            st.search.status = msg.clone();
            sync_install_flags(&st);
            return Ok(msg);
        }
        if let Some(reads) = st.reads.take_if(|reads| reads.job_id == job_id) {
            let mut msg = String::with_capacity(24 + reads.package.len());
            write_wrapped_str_into(&mut msg, "Cancelled install of '", &reads.package, "'");
            st.search.status = msg.clone();
            sync_install_flags(&st);
            drop(st);
            *WORK.lock() = Look::new();
            if let Some(client) = reads.client {
                answer(client, Err(msg.clone()));
            }
            return Ok(msg);
        }
        let res = st.lifecycle.request_cancel(job_id)?;
        let stop_msg = if let CancelDecision::StopBuilder { ref package, .. } = res {
            let mut status = String::with_capacity(28 + package.len());
            write_wrapped_str_into(&mut status, "Cancelling install of '", package, "'...");
            st.search.status = status.clone();
            st.search.error = None;
            Some(status)
        } else {
            None
        };
        (res, stop_msg)
    };
    match decision {
        (
            CancelDecision::StopBuilder {
                job_id,
                package: _,
                payload,
            },
            stop_msg,
        ) => {
            let session_id = if payload.session_id != 0 {
                payload.session_id
            } else if BUILDER_JOB.load(Ordering::Acquire) == job_id {
                BUILDER_SESSION.load(Ordering::Acquire)
            } else {
                0
            };
            if session_id != 0 {
                crate::tools::close_guest(session_id, true);
            }
            Ok(stop_msg.expect("stop_msg populated for StopBuilder"))
        }
        (CancelDecision::AlreadyCancelling { package, .. }, _) => {
            let mut msg = String::with_capacity(36 + package.len());
            write_wrapped_str_into(
                &mut msg,
                "Already cancelling install of '",
                &package,
                "'...",
            );
            Ok(msg)
        }
    }
}
