use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::gpu_protocol::displays::DisplayInventory;
use cranos_runtime::system_config::SystemConfig;
use cranos_runtime::text_edit::TextEdit;

use super::tabs::SystemTab;
use crate::desktop::InputTarget;
use crate::net::InterfaceUiSummary;
use crate::system_config::StorageSnapshot;
use crate::ui::{ContainerEditorDraft, SystemSummary, WifiUiSnapshot};
use crate::vr_host::VirtualDisplaySummary;
use crate::wifi::{WifiInterfaceInfo, WifiSavedProfileSummary, WifiScanEntry};

#[derive(Clone)]
pub struct SystemViewProps {
    pub tab: SystemTab,
    pub cfg: Rc<SystemConfig>,
    pub storage: Rc<StorageSnapshot>,
    pub container_editor: Option<Rc<ContainerEditorDraft>>,
    pub installer_query: Rc<str>,
    /// The program whose files of earlier sessions the page lists.
    pub files_of: Option<Rc<str>>,
    pub installer: Rc<crate::app_installer::InstallerSnapshot>,
    pub report: Rc<str>,
    pub memory: cranos_runtime::memory_check::Report,
    pub has_model: bool,
    pub sys: Rc<SystemSummary>,
    pub power_label: Rc<str>,
    pub ring0_unlocked: bool,
    pub vr_connected: bool,
    pub display_outputs: Option<Rc<DisplayInventory>>,
    pub virtual_displays: Rc<Vec<VirtualDisplaySummary>>,
    pub interfaces: Vec<InterfaceUiSummary>,
    pub wifi_info: WifiInterfaceInfo,
    pub wifi_scans: Vec<WifiScanEntry>,
    pub wifi_saved: Vec<WifiSavedProfileSummary>,
    pub wifi_ui: WifiUiSnapshot,
    pub audio: crate::audio::AudioUiSnapshot,
    /// Field that gets the keys, and its text cursor.
    pub input: (InputTarget, TextEdit),
    pub hotkey_recording_id: Option<Rc<str>>,
}

impl SystemViewProps {
    pub(in crate::system_ui) fn cursor_in(&self, field: InputTarget) -> Option<TextEdit> {
        (self.input.0 == field).then_some(self.input.1)
    }
}
