//! Kernel intent router bridging CranOS Files, native CranOS apps, persistent
//! MIME/verb bindings in `/esp/CRANCFG.DAT`, and single-file capability handoffs
//! to isolated Linux containers.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::intent::{
    IntentResolution, IntentTarget, IntentVerb, MAX_INTENT_FILE_BYTES, MediaType, NativeHandler,
    describe_binary_preview, resolve_intent_for_kind, sanitize_open_filename,
};
use cranos_runtime::linux_app::Entry;
use cranos_runtime::program_types::{cannot_open_while_running, opens_of};
use cranos_runtime::system_config::container_key;
use cranos_runtime::user_message::file_open_status;
use cranos_runtime::vfs_bridge::parse_host_path;

use crate::desktop::{self, AppId};
use crate::documents::{self, Access};
use crate::system_config::{self, ConfigChange};
use crate::ui::{UiAction, UiShared};
use crate::open_wait::{self, Image, Open};
use crate::vfs_ro::PendingGrant;
use crate::{live_window, tools};

#[derive(Clone, Debug)]
pub struct DispatchOutcome {
    pub media: MediaType,
    pub verb: IntentVerb,
    pub target: IntentTarget,
    pub detail: String,
}

/// Resolves the default handler and candidate list for `path`, reading a small
/// leading byte sample when available for magic-number detection.
pub fn resolve_for_path(path: &str, verb: Option<IntentVerb>) -> IntentResolution {
    let is_dir = desktop::is_any_dir(path);
    let head = if is_dir {
        None
    } else {
        desktop::read_any_bytes(path, 512).ok().map(|(b, _)| b)
    };
    resolve(path, is_dir, head.as_deref(), verb)
}

/// Finds the program for a folder. This reads no disk.
pub fn resolve_folder(path: &str) -> IntentResolution {
    resolve(path, true, None, None)
}

fn resolve(path: &str, is_dir: bool, head: Option<&[u8]>, verb: Option<IntentVerb>) -> IntentResolution {
    let cfg = system_config::snapshot();
    let catalog = live_window::catalog();
    let programs = crate::app_registry::program_types();
    resolve_intent_for_kind(path, is_dir, head, verb, &cfg.intents, &catalog, &programs)
}

/// Formats a full JSON intent resolution payload for `GET /intents?path=...`.
pub fn resolution_json(path: Option<&str>, verb: Option<IntentVerb>) -> String {
    let cfg = system_config::snapshot();
    let bindings_json: Vec<serde_json::Value> = cfg
        .intents
        .iter()
        .map(|b| {
            serde_json::json!({
                "media": b.media.mime(),
                "verb": b.verb.as_str(),
                "target": b.target.encode().unwrap_or_default(),
            })
        })
        .collect();

    if let Some(p) = path.map(str::trim).filter(|p| !p.is_empty()) {
        let res = resolve_for_path(p, verb);
        let candidates_json: Vec<serde_json::Value> = res
            .candidates
            .iter()
            .map(|c| {
                serde_json::json!({
                    "target": c.target.encode().unwrap_or_default(),
                    "label": c.label,
                    "detail": c.detail,
                    "is_default": c.is_default,
                    "is_user_override": c.is_user_override,
                })
            })
            .collect();
        serde_json::json!({
            "ok": true,
            "path": p,
            "media": res.media.mime(),
            "category": res.media.category(),
            "verb": res.verb.as_str(),
            "default": res.default.encode().unwrap_or_default(),
            "is_user_override": res.is_user_override,
            "candidates": candidates_json,
            "bindings": bindings_json,
        })
        .to_string()
    } else {
        serde_json::json!({
            "ok": true,
            "bindings": bindings_json,
        })
        .to_string()
    }
}

/// Applies `POST /intents/default` (`{"media":"...","verb":"...","target":"..."|null}`)
/// and persists atomically to `/esp/CRANCFG.DAT`.
pub fn apply_default_json(body: &str) -> Result<String, String> {
    let val: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid JSON payload"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("expected JSON object"))?;
    let media_str = obj
        .get("media")
        .and_then(|v| v.as_str())
        .ok_or_else(|| String::from("missing 'media' MIME type"))?;
    let media =
        MediaType::parse_mime(media_str).ok_or_else(|| format!("unknown MIME type: {media_str}"))?;
    let verb = match obj.get("verb").and_then(|v| v.as_str()) {
        Some(v) => IntentVerb::parse(v).ok_or_else(|| format!("unknown verb: {v}"))?,
        None => IntentVerb::default_for(media),
    };
    let target_val = obj
        .get("target")
        .ok_or_else(|| String::from("missing 'target' field"))?;
    if target_val.is_null() || matches!(target_val.as_str(), Some("default" | "clear" | "")) {
        system_config::apply_change(ConfigChange::ClearIntent { media, verb })?;
    } else {
        let target_str = target_val
            .as_str()
            .ok_or_else(|| String::from("invalid 'target' string"))?;
        let target = IntentTarget::parse(target_str).map_err(String::from)?;
        system_config::apply_change(ConfigChange::SetIntent {
            media,
            verb,
            target,
        })?;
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
    s.files.status = text.clone();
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
    Err(cannot_open_while_running(&entry.label, opens_of(&programs, entry)))
}

fn check_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.split('/').any(|seg| seg == "..") {
        return Err(String::from("invalid file path"));
    }
    if crate::wifi::is_restricted_secret_path(path) {
        return Err(String::from("access denied: reserved credential file"));
    }
    Ok(())
}

/// What the Files window shows of a file.
pub struct Preview {
    pub resolution: IntentResolution,
    pub text: Result<String, String>,
}

/// Reads the preview of a file. It only reads, so it can run beside the desktop.
pub fn read_preview(path: &str) -> Result<Preview, String> {
    check_path(path)?;
    let resolution = resolve_for_path(path, None);
    let text = preview_text(path, resolution.media);
    Ok(Preview { resolution, text })
}

fn preview_text(path: &str, media: MediaType) -> Result<String, String> {
    if media.is_text_like()
        && let Ok(text) = desktop::read_any_text(path)
    {
        return Ok(text);
    }
    let (head, total) = desktop::read_any_bytes(path, 4096)?;
    Ok(describe_binary_preview(path, media, total, &head))
}

pub fn show_preview(path: &str, media: MediaType, text: String, s: &mut UiShared) {
    s.files.preview_path = String::from(path);
    s.files.preview_text = text;
    s.files.reading = true;
    s.files.status = String::from(media.mime());
    if let Some(st) = s.files_preview_scroll {
        st.scroll_to(0.0);
    }
    s.desktop.open_or_focus(AppId::Files);
    s.notify();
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
    let target = explicit_target.unwrap_or_else(|| res.default.clone());
    {
        let mut s = shared.borrow_mut();
        s.files.selected_path = String::from(p);
        s.files.intent_resolution = Some(res.clone());
    }

    let detail = match &target {
        IntentTarget::Native(NativeHandler::FilesPreview) => {
            if res.media == MediaType::Directory {
                let entries = desktop::list_any_dir(p)?;
                let mut s = shared.borrow_mut();
                s.files.enter(String::from(p), entries);
                s.desktop.open_or_focus(AppId::Files);
                s.notify();
                format!("opened directory {p} in Files")
            } else {
                let text = preview_text(p, res.media)?;
                show_preview(p, res.media, text, &mut shared.borrow_mut());
                format!("previewed {} in Files", res.media.mime())
            }
        }
        IntentTarget::Native(NativeHandler::CodeEditor) => {
            let text = desktop::read_any_text(p)?;
            let base = p.rsplit(['/', ':']).next().unwrap_or("file.txt");
            let is_asm = base.ends_with(".asm") || base.ends_with(".s");
            let mut s = shared.borrow_mut();
            s.files.status = format!("Opened {base} in Code Studio");
            s.actions.push(UiAction::OpenSnippetInEditor {
                name: String::from(base),
                code: text,
                is_asm,
            });
            s.notify();
            format!("opened {base} in Code Studio")
        }
        IntentTarget::Native(NativeHandler::KiwixReader) => {
            let base = p.rsplit(['/', ':']).next().unwrap_or(p);
            let mut s = shared.borrow_mut();
            s.kiwix.selected_archive = String::from(base);
            s.files.status = format!("Opened {base} in Kiwix Reader");
            s.desktop.open_or_focus(AppId::Kiwix);
            s.notify();
            format!("opened {base} in Kiwix Reader")
        }
        IntentTarget::Native(NativeHandler::ModelsLoader) => {
            let base = p.rsplit(['/', ':']).next().unwrap_or(p);
            let mut s = shared.borrow_mut();
            s.files.status = format!("Opened Models & GPU for {base}");
            s.desktop.open_or_focus(AppId::Models);
            s.notify();
            format!("opened Models & GPU for {base}")
        }
        IntentTarget::Native(NativeHandler::WebReader) => {
            let mut s = shared.borrow_mut();
            s.files.status = String::from("Opened Web Reader");
            s.desktop.open_or_focus(AppId::Web);
            s.notify();
            String::from("opened Web Reader")
        }
        IntentTarget::Native(NativeHandler::AiChat) => {
            let text = desktop::read_any_text(p)?;
            let excerpt: String = text.chars().take(2400).collect();
            let mut s = shared.borrow_mut();
            s.files.status = format!("Sent {p} excerpt to AI Chat");
            s.actions.push(UiAction::AskAiAbout {
                title: String::from(p),
                excerpt,
            });
            s.notify();
            format!("sent {p} to AI Chat")
        }
        IntentTarget::Container { key } => {
            let catalog = live_window::catalog();
            let (idx, entry) = catalog
                .iter()
                .enumerate()
                .find(|(_, e)| container_key(e) == *key)
                .ok_or_else(|| format!("container '{key}' is not installed in LINUX.CFG"))?;
            if !entry.allow_grants {
                return Err(format!(
                    "container '{}' has Files open grants disabled in policy",
                    entry.label
                ));
            }
            let is_dir = res.media == MediaType::Directory;
            let host_target = parse_host_path(p).ok();
            let host_grantable = host_target.is_some();
            let base = p.rsplit(['/', ':']).next().unwrap_or(p);
            let image = open_wait::image(idx, entry, waited);
            let access = match host_target {
                Some(host) if res.media.is_editable() && image == Image::Readable => {
                    // Programs with one home run in one guest, so they change the file together.
                    let joins = || {
                        if system_config::default_temporary(entry) {
                            return None;
                        }
                        crate::zygote_bridge::find_home_host(entry).map(|(guest, _)| guest)
                    };
                    documents::access(entry, &host, live_window::grant_binding(idx).or_else(joins), waited)
                }
                _ => Access::Read(String::new()),
            };
            if image == Image::Later || matches!(access, Access::Wait) {
                let open = Open::File { path: String::from(p), verb: explicit_verb, target: target.clone() };
                let detail = open_wait::hold(entry, open, base)?;
                let mut s = shared.borrow_mut();
                s.files.status = detail.clone();
                s.notify();
                return Ok(DispatchOutcome { media: res.media, verb: res.verb, target, detail });
            }
            let grant = PendingGrant {
                host_path: String::from(p),
                is_dir,
                number: documents::number_of(p),
                change: matches!(access, Access::Change),
                program: String::from(key),
            };
            let number = grant.number;
            let status = documents::status(p, &entry.label, &access);
            // 1. Prefer live zero-copy VFS grant delivery to an already-running container
            //    (unlimited file size + full directory trees, zero bytes copied).
            if host_grantable
                && let Ok((binding, grant_path)) =
                    live_window::deliver_open_grant_to_running(idx, &grant)
            {
                if !is_dir && crate::vfs_ro::keeps_home(binding) {
                    crate::opened_files::opened(key, p, number);
                }
                live_window::raise_program(&entry.label);
                let mut s = shared.borrow_mut();
                s.files.status = status.clone();
                s.desktop.open_or_focus(AppId::Guest);
                s.actions.push(UiAction::WinOpen(AppId::Guest));
                s.notify();
                format!("opened {grant_path} (zero-copy grant) in running {}. {status}", entry.label)
            } else if host_grantable
                && !live_window::is_app_running(idx)
                && (image == Image::Unreadable || crate::ext4::container_image_has_vfs_ro(&entry.disk()))
            {
                // 2. Cold-launch a VFS-capable container with an initial zero-copy live grant.
                let temporary = system_config::default_temporary(entry);
                let launch = tools::start_guest_with_grant(Some(idx), temporary, grant);
                if let Some(err) = launch.strip_prefix("error: ") {
                    return Err(String::from(err));
                }
                if !is_dir && !temporary && entry.home_dir.is_some() {
                    crate::opened_files::opened(key, p, number);
                }
                let mut s = shared.borrow_mut();
                s.files.status = status.clone();
                s.desktop.open_or_focus(AppId::Guest);
                s.actions.push(UiAction::WinOpen(AppId::Guest));
                s.notify();
                format!("launched {} ({launch}) with live zero-copy grant for {p}. {status}", entry.label)
            } else if is_dir {
                check_not_running(idx, entry)?;
                return Err(format!(
                    "opening directories in '{}' requires /mnt/vfs_ro in the container image",
                    entry.label
                ));
            } else {
                // 3. Legacy fallback for older container images lacking /mnt/vfs_ro.
                let rel = sanitize_open_filename(p).map_err(String::from)?;
                let (bytes, total) = desktop::read_any_bytes(p, MAX_INTENT_FILE_BYTES + 1)?;
                if total as usize > MAX_INTENT_FILE_BYTES || bytes.len() > MAX_INTENT_FILE_BYTES {
                    check_not_running(idx, entry)?;
                    return Err(format!(
                        "file exceeds {} MiB legacy handoff cap (update container image with /mnt/vfs_ro for unlimited zero-copy opens)",
                        MAX_INTENT_FILE_BYTES >> 20
                    ));
                }
                match live_window::deliver_open_file_to_running(idx, &rel, bytes) {
                    Ok(_binding) => {
                        live_window::raise_program(&entry.label);
                        let mut s = shared.borrow_mut();
                        s.files.status = file_open_status(&entry.label, base, false, true);
                        s.desktop.open_or_focus(AppId::Guest);
                        s.actions.push(UiAction::WinOpen(AppId::Guest));
                        s.notify();
                        format!("opened /tmp/{rel} in running {}", entry.label)
                    }
                    Err(bytes) => {
                        check_not_running(idx, entry)?;
                        let temporary = system_config::default_temporary(entry);
                        let launch = tools::start_guest_with_file(
                            Some(idx),
                            temporary,
                            Some((rel.clone(), bytes)),
                        );
                        if let Some(err) = launch.strip_prefix("error: ") {
                            return Err(String::from(err));
                        }
                        let mut s = shared.borrow_mut();
                        s.files.status = file_open_status(&entry.label, base, false, false);
                        s.desktop.open_or_focus(AppId::Guest);
                        s.actions.push(UiAction::WinOpen(AppId::Guest));
                        s.notify();
                        format!("launched {} ({launch}) with /tmp/{rel}", entry.label)
                    }
                }
            }
        }
    };

    Ok(DispatchOutcome {
        media: res.media,
        verb: res.verb,
        target,
        detail,
    })
}

/// Parses and dispatches `POST /files/open` (`{"path":"...","verb":...,"target":...}`).
pub fn dispatch_open_json(body: &str, shared: &Rc<RefCell<UiShared>>) -> Result<String, String> {
    let val: serde_json::Value =
        serde_json::from_str(body).map_err(|_| String::from("invalid JSON payload"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| String::from("expected JSON object"))?;
    let path = obj
        .get("path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| String::from("missing 'path' field"))?;
    let verb = match obj.get("verb").and_then(|v| v.as_str()) {
        Some(v) => Some(IntentVerb::parse(v).ok_or_else(|| format!("unknown verb: {v}"))?),
        None => None,
    };
    let target = match obj.get("target").and_then(|v| v.as_str()) {
        Some(t) => Some(IntentTarget::parse(t).map_err(String::from)?),
        None => None,
    };
    let out = dispatch_open(path, verb, target, shared)?;
    Ok(serde_json::json!({
        "ok": true,
        "path": path,
        "media": out.media.mime(),
        "category": out.media.category(),
        "verb": out.verb.as_str(),
        "target": out.target.encode().unwrap_or_default(),
        "detail": out.detail,
    })
    .to_string())
}
