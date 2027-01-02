use crate::nvgpu;

use super::super::super::mmu::{PRIV_ROOT, USER_ROOT};
use super::super::gsp_ctx::unset_page_dir;

pub(in crate::nvgpu_exec::init) struct InitCleanup {
    pub(in crate::nvgpu_exec::init) priv_up: bool,
    pub(super) user_up: bool,
    pub(super) user_dev: u32,
    pub(super) user_vas: u32,
    pub(super) vas_bound: bool,
}

impl InitCleanup {
    pub(super) fn new() -> Self {
        Self {
            priv_up: false,
            user_up: false,
            user_dev: 0,
            user_vas: 0,
            vas_bound: false,
        }
    }

    pub(super) fn rollback(&mut self) {
        if self.vas_bound {
            unset_page_dir(USER_ROOT, self.user_dev, self.user_vas);
            self.vas_bound = false;
        }
        if self.user_up {
            let _ = nvgpu::rpc_free_client(USER_ROOT);
            self.user_up = false;
        }
        if self.priv_up {
            let _ = nvgpu::rpc_free_client(PRIV_ROOT);
            self.priv_up = false;
        }
    }
}
