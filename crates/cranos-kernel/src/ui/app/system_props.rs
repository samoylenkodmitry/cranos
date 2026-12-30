use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::UiFingerprintHasher;
use cranos_runtime::text_edit::TextEdit;

use crate::desktop::InputTarget;

use super::super::fingerprint::{
    UiFrameSnapshotCache, empty_audio_snapshot, empty_wifi_info, fp_container_editor, fp_storage,
    fp_str, fp_sys,
};
use super::super::shared::UiShared;
use super::super::types::WifiUiSnapshot;

pub(super) fn build_system_view_props(
    sh_b: &UiShared,
    active_input: InputTarget,
    cursor: TextEdit,
    cache: &mut UiFrameSnapshotCache,
) -> crate::system_ui::SystemViewProps {
    use crate::system_ui::SystemTab;
    let tab = sh_b.system_tab;
    let needs_cfg = matches!(
        tab,
        SystemTab::General
            | SystemTab::Appearance
            | SystemTab::Apps
            | SystemTab::Storage
            | SystemTab::Keyboard
            | SystemTab::Shortcuts
            | SystemTab::Displays
    );
    let needs_storage = tab == SystemTab::Storage;
    let needs_installer = tab == SystemTab::Installer;
    let needs_triage = tab == SystemTab::Triage;
    let needs_network = tab == SystemTab::Network;
    let needs_audio = tab == SystemTab::Audio;
    let needs_displays = tab == SystemTab::Displays;
    let needs_sys = matches!(tab, SystemTab::General | SystemTab::Triage);
    let needs_hotkeys = matches!(tab, SystemTab::Keyboard | SystemTab::Shortcuts);
    crate::system_ui::SystemViewProps {
        tab,
        cfg: if needs_cfg {
            let mut h = UiFingerprintHasher::new();
            h.write_u64(crate::system_config::revision());
            cache
                .cfg
                .get_or_build(h.finish(), crate::system_config::snapshot)
        } else {
            Rc::clone(&cache.empty_cfg)
        },
        storage: if needs_storage {
            cache
                .storage
                .get_or_build(fp_storage(&sh_b.storage_snapshot), || {
                    sh_b.storage_snapshot.clone()
                })
        } else {
            Rc::clone(&cache.empty_storage)
        },
        container_editor: if needs_storage {
            sh_b.container_editor.as_ref().map(|d| {
                cache
                    .container_editor
                    .get_or_build(fp_container_editor(d), || d.clone())
            })
        } else {
            None
        },
        installer_query: if needs_installer {
            cache.installer_query.get_or_update(&sh_b.installer_query)
        } else {
            Rc::clone(&cache.empty_str)
        },
        files_of: match &sh_b.files_of {
            Some(program) if tab == SystemTab::Apps => Some(Rc::from(program.as_str())),
            _ => None,
        },
        installer: if needs_installer {
            Rc::new(crate::app_installer::snapshot())
        } else {
            Rc::clone(&cache.empty_installer)
        },
        report: if needs_triage {
            cache
                .triage_report
                .get_or_build_rc(fp_str(&sh_b.triage_report), || {
                    Rc::from(sh_b.triage_report.as_str())
                })
        } else {
            Rc::clone(&cache.empty_str)
        },
        memory: if needs_triage {
            crate::memory_check::report()
        } else {
            cranos_runtime::memory_check::Report::default()
        },
        has_model: sh_b.sys.has_model,
        sys: if needs_sys {
            cache
                .sys
                .get_or_build(fp_sys(&sh_b.sys), || sh_b.sys.clone())
        } else {
            Rc::clone(&cache.empty_sys)
        },
        power_label: if tab == SystemTab::General {
            cache.power_label.get_or_update(&sh_b.power_label)
        } else {
            Rc::clone(&cache.empty_str)
        },
        ring0_unlocked: sh_b.ring0_unlocked,
        vr_connected: needs_displays && crate::vr_runtime::is_connected(),
        display_outputs: if needs_displays {
            sh_b.display_outputs.as_ref().map(Rc::clone)
        } else {
            None
        },
        virtual_displays: Rc::clone(&sh_b.virtual_displays),
        interfaces: if needs_network {
            crate::net::interface_summaries()
        } else {
            Vec::new()
        },
        wifi_info: if needs_network {
            crate::wifi::status_info()
        } else {
            empty_wifi_info()
        },
        wifi_scans: if needs_network {
            crate::wifi::scan_results()
        } else {
            Vec::new()
        },
        wifi_saved: if needs_network {
            crate::wifi::saved_profiles()
        } else {
            Vec::new()
        },
        wifi_ui: if needs_network {
            sh_b.wifi.redacted_snapshot()
        } else {
            WifiUiSnapshot::default()
        },
        audio: if needs_audio {
            crate::audio::snapshot()
        } else {
            empty_audio_snapshot()
        },
        input: (active_input, cursor),
        hotkey_recording_id: if needs_hotkeys {
            cache
                .hotkey_recording_id
                .get_or_update_opt(sh_b.hotkey_recording_id.as_deref())
        } else {
            None
        },
    }
}
