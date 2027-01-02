use cranos_runtime::kernel_naga_net_input_pal_hotpath::write_launch_error_into;
use cranos_runtime::start_record::Step;
use cranos_runtime::win_agent_proto::LaunchOutcome;
use cranos_runtime::win_lifecycle::{RequestId, RunId};

use crate::kprintln;

use super::super::host::WinAgentHost;
use super::super::queue::QUEUE;

impl WinAgentHost {
    pub(super) fn handle_launch_result(
        &mut self,
        req_id: u64,
        run_id: u64,
        outcome: &LaunchOutcome,
    ) {
        let failed = matches!(outcome, LaunchOutcome::Failed { .. });
        if !QUEUE
            .lock()
            .launches
            .record_result(RequestId(req_id), RunId(run_id), failed)
        {
            return;
        }
        match outcome {
            LaunchOutcome::Started { pid } => {
                self.start.mark(Step::Opened, crate::cpu::now_nanos);
                self.launches_succeeded = self.launches_succeeded.saturating_add(1);
                kprintln!("[win-agent] launch req={req_id} run={run_id} started pid={pid}");
            }
            LaunchOutcome::Adopted { existing_run_id } => {
                self.launches_succeeded = self.launches_succeeded.saturating_add(1);
                kprintln!(
                    "[win-agent] launch req={req_id} run={run_id} adopted into run={existing_run_id}"
                );
            }
            LaunchOutcome::Failed { code, message } => {
                self.launches_failed = self.launches_failed.saturating_add(1);
                write_launch_error_into(&mut self.last_launch_error, *code, message);
                kprintln!(
                    "[win-agent] launch req={req_id} run={run_id} failed code={code}: {message}"
                );
            }
        }
    }
}
