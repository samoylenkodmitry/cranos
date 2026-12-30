use alloc::{string::String, vec::Vec};

use cranos_runtime::focus_contract::RunId;
use cranos_runtime::system_tray::{
    DecorationPolicy, DecorationRegistry, DesktopOwner, GlobalHotkeyBroker, SystemTrayRegistry,
    TrayId,
};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;

use crate::sync::SpinMutex;
use crate::system_config;

pub(super) struct KernelSystemTrayState {
    pub(super) trays: SystemTrayRegistry,
    pub(super) hotkeys: GlobalHotkeyBroker,
    pub(super) decorations: DecorationRegistry,
    pub(super) native_tray_owners: Vec<(TrayId, u64)>,
    pub(super) native_shortcut_owners: Vec<u64>,
    pub(super) last_menu_rev: Option<u64>,
}

impl KernelSystemTrayState {
    pub(super) fn new() -> Self {
        Self {
            trays: SystemTrayRegistry::new(),
            hotkeys: GlobalHotkeyBroker::new(system_config::effective_hotkeys()),
            decorations: DecorationRegistry::new(DecorationPolicy::default()),
            native_tray_owners: Vec::new(),
            native_shortcut_owners: Vec::new(),
            last_menu_rev: None,
        }
    }

    pub(super) fn set_native_tray_owner(&mut self, id: TrayId, owner: u64) {
        if let Some((_, existing)) = self
            .native_tray_owners
            .iter_mut()
            .find(|(tid, _)| *tid == id)
        {
            *existing = owner;
        } else {
            self.native_tray_owners.push((id, owner));
        }
    }

    pub(super) fn native_tray_owner_for(&self, id: TrayId) -> Option<u64> {
        self.native_tray_owners
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|&(_, owner)| owner)
    }
}

pub(super) static SYSTEM_TRAY_STATE: SpinMutex<Option<KernelSystemTrayState>> =
    SpinMutex::new(None);

pub(super) fn native_tray_owner(owner_id: u64) -> DesktopOwner {
    let mut app_id = String::with_capacity(28);
    write_prefixed_u64_into(&mut app_id, "native-tray-", owner_id);
    DesktopOwner::NativeRun {
        run_id: RunId(owner_id.max(1)),
        app_id,
    }
}

pub(super) fn native_shortcut_owner(owner_id: u64) -> DesktopOwner {
    let mut app_id = String::with_capacity(32);
    write_prefixed_u64_into(&mut app_id, "native-shortcut-", owner_id);
    DesktopOwner::NativeRun {
        run_id: RunId(owner_id.max(1)),
        app_id,
    }
}
