use alloc::rc::Rc;
use alloc::string::String;
use core::cell::RefCell;

use cranos_runtime::desktop_services_hotpath::write_intent_resolution_json_into;
use cranos_runtime::intent::{
    IntentBinding, IntentResolution, IntentVerb, resolve_intent_for_kind,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    IntentDefaultTarget, parse_intent_default_json,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::program_types::{cannot_open_while_running, opens_of};

use crate::desktop;
use crate::live_window;
use crate::system_config::{self, ConfigChange};
use crate::ui::UiShared;

fn resolve_for_path_with_bindings(
    path: &str,
    verb: Option<IntentVerb>,
    intents: &[IntentBinding],
) -> IntentResolution {
    let is_dir = desktop::is_any_dir(path);
    let head = if is_dir {
        None
    } else {
        desktop::read_any_bytes(path, 512).ok().map(|(b, _)| b)
    };
    let catalog = live_window::catalog();
    let programs = crate::app_registry::program_types();
    resolve_intent_for_kind(
        path,
        is_dir,
        head.as_deref(),
        verb,
        intents,
        &catalog,
        &programs,
    )
}

/// Resolves the default handler and candidate list for `path`, reading a small
/// leading byte sample when available for magic-number detection.
pub fn resolve_for_path(path: &str, verb: Option<IntentVerb>) -> IntentResolution {
    let cfg = system_config::snapshot();
    resolve_for_path_with_bindings(path, verb, &cfg.intents)
}

/// Finds the program for a folder. This reads no disk.
pub fn resolve_folder(path: &str) -> IntentResolution {
    resolve(path, true, None, None)
}

fn resolve(
    path: &str,
    is_dir: bool,
    head: Option<&[u8]>,
    verb: Option<IntentVerb>,
) -> IntentResolution {
    let cfg = system_config::snapshot();
    let catalog = live_window::catalog();
    let programs = crate::app_registry::program_types();
    resolve_intent_for_kind(path, is_dir, head, verb, &cfg.intents, &catalog, &programs)
}

/// Formats a full JSON intent resolution payload for `GET /intents?path=...`.
pub fn resolution_json(path: Option<&str>, verb: Option<IntentVerb>) -> String {
    let cfg = system_config::snapshot();
    let trimmed = path.map(str::trim).filter(|p| !p.is_empty());
    let res = trimmed.map(|p| resolve_for_path_with_bindings(p, verb, &cfg.intents));
    let cand_count = res.as_ref().map_or(0, |r| r.candidates.len());
    let est = 192 + cand_count * 128 + cfg.intents.len() * 96;
    let mut out = String::with_capacity(est);
    let mut target_scratch = String::with_capacity(48);
    write_intent_resolution_json_into(
        &mut out,
        &mut target_scratch,
        trimmed,
        res.as_ref(),
        &cfg.intents,
    );
    out
}

/// Applies `POST /intents/default` (`{"media":"...","verb":"...","target":"..."|null}`)
/// and persists atomically to `/esp/CRANCFG.DAT`.
pub fn apply_default_json(body: &str) -> Result<String, String> {
    let parsed = parse_intent_default_json(body)?;
    match parsed.target {
        IntentDefaultTarget::Clear => {
            let _ = system_config::apply_change(ConfigChange::ClearIntent {
                media: parsed.media,
                verb: parsed.verb,
            })?;
        }
        IntentDefaultTarget::Set(target) => {
            let _ = system_config::apply_change(ConfigChange::SetIntent {
                media: parsed.media,
                verb: parsed.verb,
                target,
            })?;
        }
    }
    Ok(resolution_json(None, None))
}

/// Tells the person about a program from kept memory that did not take its file or address. Returns
/// `true` when the desktop changed.
pub fn poll_kept_opens(shared: &Rc<RefCell<UiShared>>) -> bool {
    let now = crate::cpu::now_nanos();
    let Some(text) = live_window::take_lost_open(now) else {
        return false;
    };
    let mut s = shared.borrow_mut();
    s.files.status.clone_from(&text);
    s.desktop.show_toast(text, now);
    s.notify();
    true
}

/// Fails when the program runs with its saved home. The home belongs to the running session, so a
/// second guest cannot start with it.
pub fn check_not_running(index: usize, entry: &Entry) -> Result<(), String> {
    if !live_window::is_app_running(index) || system_config::default_temporary(entry) {
        return Ok(());
    }
    let programs = crate::app_registry::program_types();
    Err(cannot_open_while_running(
        &entry.label,
        opens_of(&programs, entry),
    ))
}

pub(super) fn check_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.split('/').any(|seg| seg == "..") {
        return Err(String::from("invalid file path"));
    }
    if crate::wifi::is_restricted_secret_path(path) {
        return Err(String::from("access denied: reserved credential file"));
    }
    Ok(())
}
