use alloc::vec::Vec;

use cranos_runtime::svm_msrpm::{GUEST_MTRR_DEF_TYPE, MSR_MTRR_DEF_TYPE};

#[derive(Clone, Default)]
pub(in crate::vtx) struct ShadowMsrMap {
    pub(in crate::vtx) entries: Vec<(u32, u64)>,
}

impl ShadowMsrMap {
    // The values of a guest before its start.
    pub(in crate::vtx) fn new() -> Self {
        Self::from_slice(&[(MSR_MTRR_DEF_TYPE, GUEST_MTRR_DEF_TYPE)])
    }

    pub(in crate::vtx) fn from_slice(src: &[(u32, u64)]) -> Self {
        let mut entries = Vec::with_capacity(src.len());
        entries.extend_from_slice(src);
        entries.sort_unstable_by_key(|&(k, _)| k);
        entries.dedup_by_key(|&mut (k, _)| k);
        Self { entries }
    }

    pub(in crate::vtx) fn get(&self, msr: &u32) -> Option<&u64> {
        self.entries
            .binary_search_by_key(msr, |&(k, _)| k)
            .ok()
            .map(|idx| &self.entries[idx].1)
    }

    pub(in crate::vtx) fn insert(&mut self, msr: u32, val: u64) {
        match self.entries.binary_search_by_key(&msr, |&(k, _)| k) {
            Ok(idx) => self.entries[idx].1 = val,
            Err(idx) => self.entries.insert(idx, (msr, val)),
        }
    }

    pub(in crate::vtx) fn into_vec(self) -> Vec<(u32, u64)> {
        self.entries
    }
}

#[derive(Clone, Copy)]
pub(in crate::vtx) struct ZygoteStageConfig {
    pub(in crate::vtx) stop_vmcall: u64,
    pub(in crate::vtx) allow_cow: bool,
    pub(in crate::vtx) max_exits: u32,
}

#[derive(Clone, Copy)]
pub(in crate::vtx) struct ContainerStageConfig {
    pub(in crate::vtx) stop_vmcall: u64,
    pub(in crate::vtx) allow_cow: bool,
    pub(in crate::vtx) inject_pre_fork_events_on_net_recv: bool,
    pub(in crate::vtx) max_exits: u32,
}

#[derive(Clone, Copy)]
pub(in crate::vtx) struct OvmfCowEptLayout {
    pub(in crate::vtx) ram_chunks: usize,
    pub(in crate::vtx) fb_start: usize,
    pub(in crate::vtx) fb_chunks: usize,
    pub(in crate::vtx) bochs_fb_gpa: u64,
    pub(in crate::vtx) fw_start: usize,
    pub(in crate::vtx) fw_chunks: usize,
    pub(in crate::vtx) flash_gpa: u64,
}
