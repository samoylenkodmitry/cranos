use alloc::boxed::Box;
use alloc::rc::Rc;
use core::cell::RefCell;

use cranos_llm::Model;

use crate::cpu;
use crate::ext4::DiscoveredModel;
use crate::llm_session::LlmSession;
use crate::ui::UiShared;

use super::super::super::state::{
    ActiveModelLoad, KV_ZERO_CHUNK_ELEMS, KV_ZERO_STEP_BUDGET_NS, LoadStage, LoadTask,
};

pub(in crate::model_loader::poll) struct ZeroKvArgs {
    pub(in crate::model_loader::poll) idx: usize,
    pub(in crate::model_loader::poll) model_meta: DiscoveredModel,
    pub(in crate::model_loader::poll) model: Box<Model<'static>>,
    pub(in crate::model_loader::poll) slice: &'static mut [u16],
    pub(in crate::model_loader::poll) offset: usize,
    pub(in crate::model_loader::poll) parse_ms: u64,
    pub(in crate::model_loader::poll) load_ms: u64,
}

impl ActiveModelLoad {
    pub(in crate::model_loader::poll) fn poll_zeroing_kv(
        &mut self,
        args: ZeroKvArgs,
        mut task: LoadTask,
        shared: &Rc<RefCell<UiShared>>,
        session: &mut Option<LlmSession>,
    ) -> bool {
        let ZeroKvArgs {
            idx,
            model_meta,
            model,
            slice,
            mut offset,
            parse_ms,
            load_ms,
        } = args;
        let deadline = cpu::now_nanos().saturating_add(KV_ZERO_STEP_BUDGET_NS);
        while offset < slice.len() && cpu::now_nanos() < deadline {
            let end = offset.saturating_add(KV_ZERO_CHUNK_ELEMS).min(slice.len());
            slice[offset..end].fill(0);
            offset = end;
        }
        if offset < slice.len() {
            task.stage = LoadStage::ZeroingKv {
                idx,
                model_meta,
                model,
                slice,
                offset,
                parse_ms,
                load_ms,
            };
            self.task = Some(task);
            return false;
        }
        match model.new_state_with_dense_kv(|_| Ok(slice)) {
            Ok(state) => {
                self.enter_gpu_upload(
                    idx,
                    model_meta,
                    model,
                    Box::new(state),
                    parse_ms,
                    load_ms,
                    task,
                    shared,
                    session,
                );
            }
            Err(err) => {
                drop(model);
                self.fail_task(task, shared, &model_meta.path, err, true);
            }
        }
        true
    }
}
