use core::sync::atomic::Ordering;

use cranos_runtime::surface::Binding;
use cranos_runtime::user_message::memory_refusal;

use super::state::{
    ENDED_BY_MEMORY, HAS_ENDED_BY_MEMORY, HAS_REFUSED, HAS_WAITING, REFUSED, REFUSED_ID, Shown,
    WAITING, Waiting, WaitingKind,
};

/// Shows a panel in place of this message when it is a refusal because of the memory.
pub fn refused(message: &str) -> bool {
    let Some((title, text)) = memory_refusal(message) else {
        return false;
    };
    let mut refused = REFUSED.lock();
    *refused = Some(Shown {
        id: REFUSED_ID,
        title,
        text,
        button: Some("Show Open Programs"),
    });
    HAS_REFUSED.store(true, Ordering::Release);
    true
}

/// A program started, so the old refusal says nothing any more.
pub fn forget_refusal() {
    if !HAS_REFUSED.load(Ordering::Acquire) {
        return;
    }
    let mut refused = REFUSED.lock();
    refused.take();
    HAS_REFUSED.store(false, Ordering::Release);
}

/// The button of this panel shows the open programs.
pub const fn shows_programs(id: u64) -> bool {
    id == REFUSED_ID
}

/// The question of a guest for memory. It leaves the desktop when the guest goes on or ends.
pub struct MemoryQuestion(Binding);

impl MemoryQuestion {
    pub fn new(guest: Binding, name: &str) -> Self {
        Self::register(guest, name, WaitingKind::Uefi)
    }

    pub fn new_linux(guest: Binding, name: &str, is_app: bool) -> Self {
        Self::register(guest, name, WaitingKind::Linux { is_app })
    }

    fn register(guest: Binding, name: &str, kind: WaitingKind) -> Self {
        let mut waiting = WAITING.lock();
        waiting.push(Waiting {
            guest,
            name: name.into(),
            seen: false,
            kind,
        });
        HAS_WAITING.store(true, Ordering::Release);
        Self(guest)
    }
}

impl Drop for MemoryQuestion {
    fn drop(&mut self) {
        let mut waiting = WAITING.lock();
        waiting.retain(|one| one.guest != self.0);
        HAS_WAITING.store(!waiting.is_empty(), Ordering::Release);
    }
}

pub(super) fn was_ended_by_memory_panel(guest: Binding) -> bool {
    if !HAS_ENDED_BY_MEMORY.load(Ordering::Acquire) {
        return false;
    }
    let mut ended = ENDED_BY_MEMORY.lock();
    let found = ended.iter().position(|&b| b == guest);
    if let Some(idx) = found {
        ended.swap_remove(idx);
        HAS_ENDED_BY_MEMORY.store(!ended.is_empty(), Ordering::Release);
        true
    } else {
        false
    }
}
