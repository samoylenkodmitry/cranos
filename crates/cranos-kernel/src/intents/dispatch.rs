use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::desktop_services_hotpath::write_intent_dispatch_json_into;
use cranos_runtime::intent::{IntentTarget, IntentVerb, MediaType, NativeHandler};
use cranos_runtime::kernel_driver_build_intents_hotpath::assign_str_reusing_capacity;
use cranos_runtime::kernel_pass3_build_drv_vr_dock_audio_hotpath::{
    assign_join2_reusing_capacity, assign_join3_reusing_capacity,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join2, join3, parse_intent_dispatch_json};

use crate::desktop::{self, AppId};
use crate::ui::{UiAction, UiShared};

use super::container::dispatch_container;
use super::preview::{preview_text, show_preview};
use super::resolve::{check_path, resolve_for_path};

#[derive(Clone, Debug)]
pub struct DispatchOutcome {
    pub media: MediaType,
    pub verb: IntentVerb,
    pub target: IntentTarget,
    pub detail: String,
}

/// Dispatches an open intent for `path` to either the resolved default target or an
/// explicit user-selected target (`Open With...`), updating Files inspector state.
pub fn dispatch_open(
    path: &str,
    explicit_verb: Option<IntentVerb>,
    explicit_target: Option<IntentTarget>,
    shared: &Rc<RefCell<UiShared>>,
) -> Result<DispatchOutcome, String> {
    dispatch(path, explicit_verb, explicit_target, shared, false)
}

/// Opens a file that waited for the storage service.
pub fn open_after_wait(
    path: &str,
    verb: Option<IntentVerb>,
    target: IntentTarget,
    shared: &Rc<RefCell<UiShared>>,
) -> Result<(), String> {
    dispatch(path, verb, Some(target), shared, true).map(|_| ())
}

fn dispatch(
    path: &str,
    explicit_verb: Option<IntentVerb>,
    explicit_target: Option<IntentTarget>,
    shared: &Rc<RefCell<UiShared>>,
    waited: bool,
) -> Result<DispatchOutcome, String> {
    let p = path.trim();
    check_path(p)?;

    let res = resolve_for_path(p, explicit_verb);
    let media = res.media;
    let verb = res.verb;
    let target = explicit_target.unwrap_or_else(|| res.default.clone());
    {
        let mut s = shared.borrow_mut();
        assign_str_reusing_capacity(&mut s.files.selected_path, p);
        s.files.intent_resolution = Some(res);
    }

    let detail = match &target {
        IntentTarget::Native(NativeHandler::FilesPreview) => {
            if media == MediaType::Directory {
                let entries = desktop::list_any_dir(p)?;
                let mut s = shared.borrow_mut();
                s.files.enter(String::from(p), entries);
                s.desktop.open_or_focus(AppId::Files);
                s.notify();
                join3("opened directory ", p, " in Files")
            } else {
                let text = preview_text(p, media)?;
                show_preview(p, media, text, &mut shared.borrow_mut());
                join3("previewed ", media.mime(), " in Files")
            }
        }
        IntentTarget::Native(NativeHandler::CodeEditor) => {
            let text = desktop::read_any_text(p)?;
            let base = p.rsplit(['/', ':']).next().unwrap_or("file.txt");
            let is_asm = base.ends_with(".asm") || base.ends_with(".s");
            let mut s = shared.borrow_mut();
            assign_join3_reusing_capacity(&mut s.files.status, "Opened ", base, " in Code Studio");
            s.actions.push(UiAction::OpenSnippetInEditor {
                name: String::from(base),
                code: text,
                is_asm,
            });
            s.notify();
            join3("opened ", base, " in Code Studio")
        }
        IntentTarget::Native(NativeHandler::KiwixReader) => {
            let base = p.rsplit(['/', ':']).next().unwrap_or(p);
            let mut s = shared.borrow_mut();
            assign_str_reusing_capacity(&mut s.kiwix.selected_archive, base);
            assign_join3_reusing_capacity(&mut s.files.status, "Opened ", base, " in Kiwix");
            s.desktop.open_or_focus(AppId::Kiwix);
            s.notify();
            join3("opened ", base, " in Kiwix")
        }
        IntentTarget::Native(NativeHandler::ModelsLoader) => {
            let base = p.rsplit(['/', ':']).next().unwrap_or(p);
            let mut s = shared.borrow_mut();
            assign_join2_reusing_capacity(&mut s.files.status, "Opened Models for ", base);
            s.desktop.open_or_focus(AppId::Models);
            s.notify();
            join2("opened Models for ", base)
        }
        IntentTarget::Native(NativeHandler::WebReader) => {
            let mut s = shared.borrow_mut();
            assign_str_reusing_capacity(&mut s.files.status, "Opened Web Search");
            s.desktop.open_or_focus(AppId::Web);
            s.notify();
            String::from("opened Web Search")
        }
        IntentTarget::Native(NativeHandler::AiChat) => {
            let mut excerpt = desktop::read_any_text(p)?;
            if let Some((end, _)) = excerpt.char_indices().nth(2400) {
                excerpt.truncate(end);
            }
            let mut s = shared.borrow_mut();
            assign_join3_reusing_capacity(&mut s.files.status, "Sent ", p, " excerpt to AI Chat");
            s.actions.push(UiAction::AskAiAbout {
                title: String::from(p),
                excerpt,
            });
            s.notify();
            join3("sent ", p, " to AI Chat")
        }
        IntentTarget::Container { key } => {
            dispatch_container(key, p, media, explicit_verb, &target, shared, waited)?
        }
    };

    Ok(DispatchOutcome {
        media,
        verb,
        target,
        detail,
    })
}

/// Parses and dispatches `POST /files/open` (`{"path":"...","verb":...,"target":...}`).
pub fn dispatch_open_json(body: &str, shared: &Rc<RefCell<UiShared>>) -> Result<String, String> {
    let parsed = parse_intent_dispatch_json(body)?;
    let path = parsed.path.as_str();
    let out = dispatch_open(path, parsed.verb, parsed.target, shared)?;
    let mut json = String::with_capacity(160 + path.len() + out.detail.len());
    let mut target_scratch = String::with_capacity(48);
    write_intent_dispatch_json_into(
        &mut json,
        &mut target_scratch,
        path,
        out.media,
        out.verb,
        &out.target,
        &out.detail,
    );
    Ok(json)
}
