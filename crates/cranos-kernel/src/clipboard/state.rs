use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::clipboard::{ClipboardHistory, ContainerClipboardGate};
use cranos_runtime::surface::Binding;

use crate::sync::SpinMutex;

pub(super) struct ContainerSlot {
    pub(super) binding: Binding,
    pub(super) label: String,
    pub(super) gate: ContainerClipboardGate,
    pub(super) cached_gen: u64,
    pub(super) cached_wire: Vec<u8>,
}

pub(super) struct KernelClipboard {
    pub(super) history: ClipboardHistory,
    pub(super) containers: Vec<ContainerSlot>,
}

impl KernelClipboard {
    const fn new() -> Self {
        Self {
            history: ClipboardHistory::new(),
            containers: Vec::new(),
        }
    }

    pub(super) fn slot_index(&self, binding: Binding) -> Option<usize> {
        self.containers.iter().position(|c| c.binding == binding)
    }

    pub(super) fn slot_mut(&mut self, binding: Binding) -> Option<&mut ContainerSlot> {
        self.containers.iter_mut().find(|c| c.binding == binding)
    }

    pub(super) fn slot(&self, binding: Binding) -> Option<&ContainerSlot> {
        self.containers.iter().find(|c| c.binding == binding)
    }
}

pub(super) static CLIPBOARD: SpinMutex<KernelClipboard> = SpinMutex::new(KernelClipboard::new());
static REVISION: AtomicU64 = AtomicU64::new(0);

pub(super) fn bump_revision() {
    REVISION.fetch_add(1, Ordering::Release);
    crate::smp::wake_bsp();
}

/// Monotonic revision bumped on every clipboard or container policy change.
pub fn revision() -> u64 {
    REVISION.load(Ordering::Acquire)
}
