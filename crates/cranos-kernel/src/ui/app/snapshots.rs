use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::ui_cranvr_subtitle;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::UiFingerprintHasher;
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::ui_apps_drvhost_hotpath::{write_kiwix_subtitle_into, write_suffixed_str_into};

use crate::app_views::{ChatState, ModelsState};
use crate::desktop::{AppId, EditorUiState, KiwixUiState, TerminalUiState, WebUiState};

use super::super::fingerprint::{
    UiFrameSnapshotCache, fp_chat, fp_chat_messages, fp_discovered_models, fp_editor, fp_kiwix,
    fp_models, fp_str_slice, fp_sys, fp_terminal, fp_web,
};
use super::super::shared::UiShared;

pub(super) fn window_subtitle(
    id: AppId,
    shared: &Rc<RefCell<UiShared>>,
    cache: &Rc<RefCell<UiFrameSnapshotCache>>,
) -> String {
    match id {
        // The toolbar of the chat names the model; Files computes its title alongside disks.
        AppId::Chat
        | AppId::Web
        | AppId::Models
        | AppId::Triage
        | AppId::Terminal
        | AppId::Files => String::new(),
        AppId::Kiwix => {
            let s = shared.borrow();
            let count = s.kiwix.catalog.len();
            let total_bytes: u64 = s.kiwix.catalog.iter().map(|z| z.size_bytes).sum();
            let mut h = UiFingerprintHasher::new();
            h.write_usize(count);
            h.write_u64(total_bytes);
            let mut cache = cache.borrow_mut();
            let text = cache.kiwix_subtitle.get_or_write(h.finish(), |out| {
                write_kiwix_subtitle_into(out, count, total_bytes)
            });
            String::from(text)
        }
        AppId::Editor => {
            let s = shared.borrow();
            let mut h = UiFingerprintHasher::new();
            h.write_str(&s.editor.filename);
            h.write_bool(s.editor.dirty);
            let mut cache = cache.borrow_mut();
            let title = cache.editor_subtitle.get_or_write(h.finish(), |out| {
                if s.editor.dirty {
                    write_suffixed_str_into(out, &s.editor.filename, " (changed)");
                } else {
                    out.push_str(&s.editor.filename);
                }
            });
            String::from(title)
        }
        AppId::Guest => crate::live_window::subtitle(),
        AppId::ComposeApp => crate::compose_rt::active_app_name(),
        AppId::CranVr => String::from(ui_cranvr_subtitle(crate::vr_runtime::is_connected())),
    }
}

pub(super) fn chat_state_snapshot(
    sh: &Rc<RefCell<UiShared>>,
    sc_cache: &Rc<RefCell<UiFrameSnapshotCache>>,
    cur: Option<TextEdit>,
) -> Rc<ChatState> {
    let s = sh.borrow();
    let msg_fp = fp_chat_messages(&s.messages);
    let fp = fp_chat(&s, msg_fp);
    let mut cache = sc_cache.borrow_mut();
    if let Some((c_fp, c_cur, ref rc)) = cache.chat
        && c_fp == fp
        && c_cur == cur
    {
        Rc::clone(rc)
    } else {
        let messages = cache.chat_messages.get_or_clone(msg_fp, &s.messages);
        let draft = cache.chat_draft.get_or_update(&s.draft);
        let scripts = cache
            .ai_scripts
            .get_or_clone(fp_str_slice(&s.ai_scripts), &s.ai_scripts);
        let sys = cache.sys.get_or_build(fp_sys(&s.sys), || s.sys.clone());
        let built = Rc::new(ChatState {
            messages,
            scripts,
            draft,
            phase: s.phase,
            thinking: s.thinking,
            tools_enabled: s.tools_enabled,
            loop_label: s.loopcd_label,
            sys,
            cursor: cur,
        });
        cache.chat = Some((fp, cur, Rc::clone(&built)));
        built
    }
}

pub(super) fn kiwix_state_snapshot(
    sh: &Rc<RefCell<UiShared>>,
    sc_cache: &Rc<RefCell<UiFrameSnapshotCache>>,
) -> (Rc<KiwixUiState>, bool) {
    let s = sh.borrow();
    let kw = sc_cache
        .borrow_mut()
        .kiwix
        .get_or_build(fp_kiwix(&s.kiwix), || s.kiwix.clone());
    (kw, s.sys.has_model)
}

pub(super) fn editor_state_snapshot(
    sh: &Rc<RefCell<UiShared>>,
    sc_cache: &Rc<RefCell<UiFrameSnapshotCache>>,
) -> (Rc<EditorUiState>, bool, bool) {
    let s = sh.borrow();
    let ed = sc_cache
        .borrow_mut()
        .editor
        .get_or_build(fp_editor(&s.editor), || s.editor.clone());
    (ed, s.caret_visible, s.sys.has_model)
}

pub(super) fn web_state_snapshot(
    sh: &Rc<RefCell<UiShared>>,
    sc_cache: &Rc<RefCell<UiFrameSnapshotCache>>,
) -> (Rc<WebUiState>, bool) {
    let s = sh.borrow();
    let wb = sc_cache
        .borrow_mut()
        .web
        .get_or_build(fp_web(&s.web), || s.web.clone());
    (wb, s.sys.has_model)
}

pub(super) fn terminal_state_snapshot(
    sh: &Rc<RefCell<UiShared>>,
    sc_cache: &Rc<RefCell<UiFrameSnapshotCache>>,
) -> Rc<TerminalUiState> {
    let s = sh.borrow();
    sc_cache
        .borrow_mut()
        .terminal
        .get_or_build(fp_terminal(&s.terminal), || s.terminal.clone())
}

pub(super) fn models_state_snapshot(
    sh: &Rc<RefCell<UiShared>>,
    sc_cache: &Rc<RefCell<UiFrameSnapshotCache>>,
) -> Rc<ModelsState> {
    let s = sh.borrow();
    let cache = &mut *sc_cache.borrow_mut();
    let fp = fp_models(&s);
    cache.models.get_or_build(fp, || {
        let models = cache.discovered_models.get_or_clone(
            fp_discovered_models(&s.discovered_models),
            &s.discovered_models,
        );
        let gpu_status = cache.gpu_status.get_or_update(&s.gpu_status);
        ModelsState {
            models,
            active: s.active_model_idx,
            gpu_ready: s.gpu_ready,
            gpu_status,
            loading: s.loading_progress.clone(),
            error: s.load_error.clone(),
            scanned: s.models_scanned,
            volume_counts: [
                s.ext4_count,
                crate::exfat::volume_count(),
                crate::iso9660::volume_count(),
            ],
        }
    })
}
