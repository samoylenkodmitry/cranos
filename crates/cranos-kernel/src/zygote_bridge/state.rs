use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::app_config_bridge_hotpath::write_zygote_waiting_notice_into;
use cranos_runtime::ld_userdrv_zygote_hotpath::{ZygoteGroupErrKind, write_zygote_group_err_into};
use cranos_runtime::surface::Binding;
use cranos_runtime::zygote::ZygoteGroupTable;

use crate::sync::SpinMutex;

pub(crate) const HC_ZYGOTE_HELLO: u64 = 0xC4A0_0018;
pub(crate) const HC_ZYGOTE_RECV: u64 = 0xC4A0_0019;
pub(crate) const HC_ZYGOTE_EVENT: u64 = 0xC4A0_001A;

pub(super) struct GroupSlot {
    pub(super) binding: Binding,
    pub(super) pooled_slot: Option<usize>,
    pub(super) table: ZygoteGroupTable,
    pub(super) hidden: bool,
}

pub(super) static NEXT_GEN: AtomicU64 = AtomicU64::new(1);
pub(super) static GROUPS: SpinMutex<Vec<GroupSlot>> = SpinMutex::new(Vec::new());
pub(super) static HAS_GROUPS: AtomicBool = AtomicBool::new(false);
pub(super) static NOTICE: SpinMutex<Option<String>> = SpinMutex::new(None);
pub(super) static CHANGED: AtomicBool = AtomicBool::new(false);

/// Returns `true` once after a program started or ended in a group. The dock shows each of them.
pub fn take_change() -> bool {
    CHANGED.swap(false, Ordering::Relaxed)
}

/// Returns and clears the message about an application that did not start in its group.
pub fn take_notice() -> Option<String> {
    NOTICE.lock().take()
}

pub(crate) fn set_notice(text: String) {
    *NOTICE.lock() = Some(text);
}

pub(crate) struct ZygoteHostGuard {
    pub(super) binding: Binding,
    pub(super) generation: u64,
}

impl ZygoteHostGuard {
    pub(crate) fn give_to(self, first: u32, label: &str) {
        let mut guard = GROUPS.lock();
        let Some(slot) = guard.iter_mut().find(|g| g.binding == self.binding) else {
            return;
        };
        // No application can join between this message and the end of the group.
        slot.table.begin_shutdown();
        let mut notice = String::new();
        let waiting = slot
            .table
            .apps()
            .iter()
            .filter(|a| a.app_id != first)
            .map(|a| a.label.as_str());
        if write_zygote_waiting_notice_into(waiting, label, &mut notice) {
            *NOTICE.lock() = Some(notice);
        }
    }
}

impl Drop for ZygoteHostGuard {
    fn drop(&mut self) {
        let mut guard = GROUPS.lock();
        guard.retain(|g| !(g.binding == self.binding && g.table.generation == self.generation));
        if guard.is_empty() {
            HAS_GROUPS.store(false, Ordering::Release);
        }
    }
}

impl GroupSlot {
    pub(super) fn is_host(&self, group: &str, image: &str, home_dir: Option<&str>) -> bool {
        self.table.group == group
            && self.table.image == image
            && self.table.host_caps.home_dir.as_deref() == home_dir
    }
}

pub(super) fn group_err(kind: ZygoteGroupErrKind, group: &str) -> String {
    let mut out = String::with_capacity(group.len() + 64);
    write_zygote_group_err_into(&mut out, kind, group);
    out
}

pub(super) fn by_name<'a>(
    slots: &'a mut [GroupSlot],
    group: &str,
) -> Result<&'a mut GroupSlot, String> {
    let mut found = slots.iter_mut().filter(|g| g.table.group == group);
    let slot = found
        .next()
        .ok_or_else(|| group_err(ZygoteGroupErrKind::Unknown, group))?;
    if found.next().is_some() {
        return Err(group_err(ZygoteGroupErrKind::Ambiguous, group));
    }
    Ok(slot)
}
