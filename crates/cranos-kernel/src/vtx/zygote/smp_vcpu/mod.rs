mod irq_hlt;
mod mmio_exit;
mod msr_exit;
mod run_loop;
mod state;
mod vmcall_exit;

pub(super) use state::{Phase20SharedDevices, Phase20WorkerOut};
pub(in crate::vtx) use state::{
    save_smp_lapic_state, syscall_msrs_from_array, syscall_msrs_to_array,
};
