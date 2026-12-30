//! One controller: its registers, its DMA memory and the hardware steps of its recovery.

mod hardware;
mod recovery;
mod setup;
mod state;

pub(super) use setup::{
    BULK_COMPLETIONS, BULK_SUBMISSIONS, COMPLETION_QUEUE, IDENTIFY, QUEUE_COUNT, SUBMISSION_QUEUE,
    identity, namespace,
};
pub(super) use state::NvmeController;
