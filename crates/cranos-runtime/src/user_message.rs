//! Plain-language user-facing notices for desktop toasts and status lines.
//!
//! Kernel logs (`kprintln!`) and machine IPC replies (`session=...`, `error: ...`) retain full
//! technical diagnostics; this module translates raw subsystem errors into concise, single-line
//! messages that name the affected application, explain how to recover, and fit within
//! `live_window::Lease::failed`'s [`MAX_TOAST_CHARS`] budget without truncating mid-word.
//!
//! Unknown raw errors fail closed to a neutral notice so internal volume names, device paths,
//! HTTP routes, and VM details never leak into user-facing desktop banners.

#![forbid(unsafe_code)]

use alloc::string::String;

use crate::guest_room::TAKES_ALL;

/// Maximum character count kept by `live_window::Lease::failed` for desktop closed notices.
pub const MAX_TOAST_CHARS: usize = 115;

const MAX_LABEL_CHARS: usize = 28;
const MAX_FILE_CHARS: usize = 36;
const MAX_DISK_CHARS: usize = 26;

/// A start needs the saved memory of its program, and the key of this memory needs the password of a person.
pub const MEMORY_LOCKED: &str = "the saved memory needs the password of this computer";
/// A start needs the saved memory of its program, and this computer has no key for it. The desktop asks the person,
/// see [`crate::old_memory`].
pub const MEMORY_NO_KEY: &str = "this computer has no key for the saved memory";
/// The boot disk gave no answer for the file with the key.
pub const KEY_UNREADABLE: &str = "the key of the saved memory is not readable now";

#[derive(Clone, Copy)]
enum LowerHay<'a> {
    Lower(&'a str),
    RawIcase(&'a str),
}

impl<'a> LowerHay<'a> {
    #[inline]
    fn contains(self, needle_lower: &str) -> bool {
        debug_assert!(
            needle_lower
                .bytes()
                .all(|b| b.is_ascii() && !b.is_ascii_uppercase())
        );
        match self {
            Self::Lower(s) => s.contains(needle_lower),
            Self::RawIcase(s) => find_ascii_icase_from(s, needle_lower.as_bytes()).is_some(),
        }
    }

    #[inline]
    fn exit_status(self) -> Option<u32> {
        const NEEDLE: &str = "exited with status ";
        match self {
            Self::Lower(s) => {
                let mut rest = s;
                while let Some(idx) = rest.find(NEEDLE) {
                    let after = &rest[idx + NEEDLE.len()..];
                    let digits_len = after.bytes().take_while(u8::is_ascii_digit).count();
                    if digits_len > 0
                        && let Ok(code) = after[..digits_len].parse::<u32>()
                    {
                        return Some(code);
                    }
                    rest = after;
                }
                None
            }
            Self::RawIcase(s) => parse_exit_status_icase(s),
        }
    }
}

#[inline]
fn with_lower_hay<R>(raw: &str, f: impl FnOnce(LowerHay<'_>) -> R) -> R {
    if !raw.bytes().any(|b| b.is_ascii_uppercase()) {
        return f(LowerHay::Lower(raw));
    }
    if raw.len() <= 256 {
        let mut buf = [0u8; 256];
        let src = raw.as_bytes();
        for (dst, &b) in buf[..src.len()].iter_mut().zip(src) {
            *dst = b.to_ascii_lowercase();
        }
        if let Ok(lower) = core::str::from_utf8(&buf[..src.len()]) {
            return f(LowerHay::Lower(lower));
        }
    }
    f(LowerHay::RawIcase(raw))
}

/// Appends a plain-language launch or runtime failure notice for `app_label` from `raw_reason`
/// directly into `out`, normalizing to one line within [`MAX_TOAST_CHARS`] with zero heap
/// allocations in steady state.
pub fn app_launch_failure_into(app_label: &str, raw_reason: &str, out: &mut String) {
    let start = out.len();
    push_sanitize_short_into(app_label, MAX_LABEL_CHARS, "The program", out);
    let stripped = strip_error_prefix(raw_reason);

    if stripped.starts_with(MEMORY_NEED) {
        out.push_str(" cannot start: ");
        let mut prev_space = true;
        push_collapsed_slice_into(stripped, out, &mut prev_space);
        trim_trailing_space_from(out, start);
        out.push_str(". Quit another program.");
    } else if let Some(disk) = between(stripped, "The disk ", " gives no answer") {
        out.push_str(" cannot start: the disk ");
        push_sanitize_short_into(disk, MAX_DISK_CHARS, "with its files", out);
        out.push_str(" gives no answer. Try again later.");
    } else if stripped.contains(" answered too late, so") {
        let disk = between(stripped, "The disk ", " answered too late").unwrap_or_default();
        out.push_str(" cannot start: ");
        push_sanitize_short_into(disk, MAX_DISK_CHARS, "a disk", out);
        out.push_str(" answered too late. Restart the computer.");
    } else if stripped.contains(MEMORY_LOCKED) {
        out.push_str(
            " cannot start: its saved memory needs the password. Type it at the lock screen first.",
        );
    } else if stripped.contains(MEMORY_NO_KEY) {
        out.push_str(" waits for your answer. CranOS cannot open its saved memory.");
    } else if stripped.contains(KEY_UNREADABLE) {
        out.push_str(
            " cannot start: CranOS cannot read the key of its saved memory now. Try it again.",
        );
    } else if stripped.contains(" did not start, and a Linux") {
        out.push_str(
            " cannot start: a disk did not start. Restart the computer or remove the disk.",
        );
    } else if stripped.contains(" gave no answer yet") {
        let disk = between(stripped, "The disk ", " gave no answer yet").unwrap_or_default();
        out.push_str(" cannot start: ");
        push_sanitize_short_into(disk, MAX_DISK_CHARS, "a disk", out);
        out.push_str(" gives no answer. CranOS only reads now.");
    } else if stripped.starts_with(crate::sleeping_linux::ASLEEP) {
        out.push_str(" cannot start: Linux is asleep on the disk. Start Linux and shut it down.");
    } else {
        let suffix = with_lower_hay(stripped, classify_lower_launch_suffix);
        out.push_str(suffix);
    }

    trim_trailing_space_from(out, start);
    cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
}

fn classify_lower_launch_suffix(hay: LowerHay<'_>) -> &'static str {
    if hay.contains("restarts or shuts down") {
        " cannot start: the computer restarts or shuts down. Cancel this first."
    } else if hay.contains("windows was not shut down") {
        " cannot start: Windows was not shut down. Start it without CranOS and shut it down."
    } else if hay.contains("sign-in of windows did not end") {
        " cannot start: Windows waits for its sign-in. CranOS can use only a Windows that signs in by itself."
    } else if hay.contains("windows ended before it was ready") {
        " cannot start: Windows ended during its start. CranOS tries it again after the next click."
    } else if has_no_memory(hay) {
        " cannot start: other programs use the memory. Close another program."
    } else if is_windows_already_running(hay) {
        " cannot start: Windows 11 is already running. Close it first."
    } else if hay.contains("windows 11 managed image") && hay.contains("not provisioned") {
        " cannot start: Windows 11 is not set up yet. Import Windows in Settings."
    } else if hay.contains("desktop-only") || hay.contains("agent mode is disabled") {
        " cannot open in desktop-only Windows mode. Restart Windows."
    } else if hay.contains("no windows 11 vm is currently running") {
        " could not open: Windows 11 is not running. Start it again."
    } else if hay.contains("exe_path must not be empty") {
        " has no program path. Check its container in Settings."
    } else if is_missing_windows_disk(hay) {
        " cannot start: no Windows drive or image was found. Check Storage in Settings."
    } else if is_invalid_windows_firmware(hay) {
        " cannot start: Windows firmware (OVMF.fd) is invalid. Replace it."
    } else if hay.contains("ovmf") || hay.contains("uefi firmware") {
        " cannot start: Windows firmware is missing. Add OVMF.fd to the cranos folder."
    } else if is_image_open_error(hay) {
        " could not open its program image. Check the drive or Storage in Settings."
    } else if is_confirmed_missing_app_image(hay) {
        " cannot start: its program image is missing. Reinstall it in App Installer."
    } else if is_missing_boot_assets(hay) {
        " cannot start: Linux boot files are missing. Reinstall CranOS boot files."
    } else if is_storage_busy(hay) {
        " could not open its saved files: the drive is busy. Close other apps or retry."
    } else if is_storage_unavailable(hay) {
        " could not open its saved files. Check storage in Settings or start temporarily."
    } else if is_slots_busy(hay) {
        " cannot start: too many programs are open. Close another program and retry."
    } else if hay.contains(TAKES_ALL) {
        " cannot start: the window of a build or of another computer is open. Close it first."
    } else if hay.contains("client limit") {
        " cannot start: too many programs use the graphics card. Close one and try again."
    } else if hay.contains("startup budget") || hay.contains("without a frame") {
        " took too long to open and was stopped. Try opening it again."
    } else {
        let exit_code = hay.exit_status();
        if exit_code == Some(14) || hay.contains("before a frame") {
            " closed before its window opened. Reinstall it in App Installer or check Settings."
        } else if exit_code == Some(13)
            || hay.contains("wl_headless ended")
            || hay.contains("x11 ended")
        {
            " stopped because its display closed unexpectedly. Try opening it again."
        } else if exit_code.is_some() {
            " closed unexpectedly. Try opening it again."
        } else if is_gpu_failure(hay) {
            " could not use graphics acceleration. Switch to software graphics or restart."
        } else if is_network_failure(hay) {
            " cannot start: network access is unavailable. Check Network in Settings."
        } else if is_audio_failure(hay) {
            " cannot start: sound output is unavailable. Check Sound in Settings."
        } else if is_virtualization_failure(hay) {
            " cannot run: hardware virtualization is unavailable. Enable it in BIOS."
        } else if is_memory_failure(hay) {
            " cannot start: memory is low. Close another program and try again."
        } else if hay.contains("handoff limit")
            || hay.contains("handoff cap")
            || hay.contains("too large")
        {
            " cannot open that file: it is too large for this image. Update the app image."
        } else if hay.contains("grants disabled")
            || hay.contains("permission denied")
            || hay.contains("not allowed")
        {
            " is not allowed to open that file. Check its Files access in Settings."
        } else if hay.contains("unknown linux application")
            || hay.contains("unknown application")
            || hay.contains("unknown native app")
            || hay.contains("not installed")
        {
            " is not installed. Install it in App Installer."
        } else {
            " could not start. Check its files and settings, or try opening it again."
        }
    }
}

/// Formats a plain-language launch or runtime failure notice for `app_label` from a raw internal
/// `reason` string (which may begin with `"error: "` and contain multiple lines or internal paths).
///
/// Guarantees:
/// - Single line (no `\n` or `\r`), at most [`MAX_TOAST_CHARS`] characters.
/// - Names `app_label` (falling back to `"The program"` if empty).
/// - Explains how to recover without echoing arbitrary raw internal strings, paths, or VM jargon.
pub fn app_launch_failure(app_label: &str, raw_reason: &str) -> String {
    let mut out = String::with_capacity(MAX_TOAST_CHARS + 32);
    app_launch_failure_into(app_label, raw_reason, &mut out);
    out
}

/// Says why the file service of a USB stick did not start, from the reason in the log.
pub fn stick_not_opened(raw_reason: &str) -> &'static str {
    with_lower_hay(raw_reason, |hay| {
        if is_slots_busy(hay) {
            "Too many programs are open. Close one of them and open the stick again."
        } else if is_memory_failure(hay) {
            "The memory is low. Close a program and open the stick again."
        } else if is_missing_boot_assets(hay) || hay.contains("storage.cpo") {
            "The files of the storage service are missing. Reinstall the CranOS boot files."
        } else if is_virtualization_failure(hay) {
            "This computer cannot run the storage service, because hardware virtualization is off."
        } else {
            "The file service of the stick did not start. Open the stick again."
        }
    })
}

/// No block of memory is free, and the storage service waits for one.
pub const FILES_WAIT_FOR_MEMORY: &str =
    "The memory is full. CranOS opens and saves files again when you close a program.";

/// Appends the missing memory refusal reason directly into `out`.
pub fn memory_is_missing_into(bytes: u64, out: &mut String) {
    out.push_str(MEMORY_NEED);
    match bytes.div_ceil(1 << 20) {
        mib @ 0..1024 => {
            push_u64(out, mib);
            out.push_str(" MB more memory");
        }
        mib => {
            let tenths = (mib + 102) * 10 / 1024;
            push_u64(out, tenths / 10);
            out.push('.');
            push_u64(out, tenths % 10);
            out.push_str(" GB more memory");
        }
    }
}

/// The reason when CranOS starts nothing, because a program would have too little memory later. It has
/// the size that is missing. [`app_launch_failure`] keeps this text for the person.
pub fn memory_is_missing(bytes: u64) -> String {
    // The person never closes too little because of the rounding.
    let mut out = String::with_capacity(40);
    memory_is_missing_into(bytes, &mut out);
    out
}

const MEMORY_NEED: &str = "it needs ";

/// The title and the text of the panel for a refusal because of the memory. `message` comes from
/// [`app_launch_failure`] or [`did_not_start`]. Each other message has no panel.
pub fn memory_refusal(message: &str) -> Option<(String, String)> {
    let (title, reason) = message.split_once(": ")?;
    let size = reason
        .strip_prefix(MEMORY_NEED)?
        .split_once(" more memory")?
        .0;
    let mut text = String::with_capacity(72 + size.len());
    text.push_str("It needs ");
    text.push_str(size);
    text.push_str(" more memory. Quit a program that you do not use and start it again.");
    Some((String::from(title), text))
}

/// Appends a single-line click-refusal notice directly into `out`.
pub fn did_not_start_into(app_label: &str, reason: &str, out: &mut String) {
    let start = out.len();
    push_sanitize_short_into(app_label, MAX_LABEL_CHARS, "The program", out);
    out.push_str(" did not start: ");
    let mut prev_space = true;
    push_collapsed_slice_into(strip_error_prefix(reason), out, &mut prev_space);
    trim_trailing_space_from(out, start);
    cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
}

/// The message for a click that starts nothing. `reason` is a plain sentence of the desktop.
pub fn did_not_start(app_label: &str, reason: &str) -> String {
    let mut out = String::with_capacity(MAX_TOAST_CHARS + 16);
    did_not_start_into(app_label, reason, &mut out);
    out
}

/// Appends the unexpected-exit panel title directly into `out`.
pub fn app_ended_into(app_label: &str, out: &mut String) {
    push_sanitize_short_into(app_label, MAX_LABEL_CHARS, "The program", out);
    out.push_str(" ended without a warning");
}

/// The title of the panel for a program that had a window and then ended without a wish of the person.
pub fn app_ended(app_label: &str) -> String {
    let mut out = String::with_capacity(MAX_LABEL_CHARS + 24);
    app_ended_into(app_label, &mut out);
    out
}

/// Appends the read-only-home refusal title directly into `out`.
pub fn home_closed_into(app_label: &str, out: &mut String) {
    push_sanitize_short_into(app_label, MAX_LABEL_CHARS, "The program", out);
    out.push_str(" cannot open its saved files");
}

/// The title of the panel for a program that did not start, because nobody can write to its home.
pub fn home_closed(app_label: &str) -> String {
    let mut out = String::with_capacity(MAX_LABEL_CHARS + 32);
    home_closed_into(app_label, &mut out);
    out
}

/// A container of Windows ended in the middle of the work of its programs.
pub const WINDOWS_ENDED: &str =
    "Windows ended because of an error. Its programs are closed without their last changes.";

/// Formats a plain-language failure notice for background Windows 11 environment startup/runtime.
pub fn windows_vm_failure(raw_reason: &str) -> String {
    app_launch_failure("Windows 11", raw_reason)
}

/// Appends a plain-language network-refresh failure toast directly into `out`.
pub fn network_refresh_failure_into(raw_reason: &str, out: &mut String) {
    let msg = with_lower_hay(raw_reason, |hay| {
        if hay.contains("air-gap") || hay.contains("airgap") {
            "Network refresh is disabled while Air-Gap mode is on."
        } else if hay.contains("no link") || hay.contains("disconnected") || hay.contains("down") {
            "Could not renew the network address: no cable or Wi-Fi connection."
        } else {
            "Could not renew the network address. Check Network in Settings."
        }
    });
    out.push_str(msg);
}

/// Formats a plain-language toast when renewing the network address fails.
pub fn network_refresh_failure(raw_reason: &str) -> String {
    let mut out = String::with_capacity(80);
    network_refresh_failure_into(raw_reason, &mut out);
    out
}

/// A page, a search or a download that failed, in words of a person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NetFailure {
    pub text: &'static str,
    /// The computer has no way into the internet. The page Network of the settings can help.
    pub offline: bool,
    /// The words of the network code, for the place behind "Details".
    pub cause: String,
}

impl NetFailure {
    pub fn new(raw_reason: &str) -> Self {
        let (text, offline) = with_lower_hay(raw_reason, |hay| {
            let has = |words: &[&str]| words.iter().any(|word| hay.contains(word));
            let offline = has(&[
                "no ip/dns",
                "nic ready",
                "nic missing",
                "no network interface",
                "link down",
                "airgap",
                "air-gap",
                "no route to host",
                "arp resolve",
                "dns query timed out",
            ]);
            let text = if offline {
                "No internet connection."
            } else if has(&[
                "no a record",
                "invalid hostname",
                "invalid port",
                "empty host",
            ]) {
                "This address does not exist. Look at its spelling."
            } else if has(&[
                "connect timeout",
                "connect failed",
                "refused",
                "timed out",
                "timeout",
            ]) {
                "The site does not answer. Try again later."
            } else if has(&["tls"]) {
                "CranOS cannot make a safe connection to this site."
            } else if has(&["too many"]) {
                "Too many pages load at the same time. Try again in a moment."
            } else if has(&["http 404"]) {
                "The site has no such page."
            } else {
                "The site did not give an answer that CranOS can read."
            };
            (text, offline)
        });
        Self {
            text,
            offline,
            cause: String::from(raw_reason.trim()),
        }
    }
}

/// An install that failed, in words of a person. The raw reason belongs behind "Details".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InstallFailure {
    pub text: &'static str,
    pub help: &'static str,
}

impl InstallFailure {
    pub fn new(raw_reason: &str) -> Self {
        with_lower_hay(raw_reason, |hay| {
            let has = |words: &[&str]| words.iter().any(|word| hay.contains(word));
            let say = |text, help| Self { text, help };
            // The own words of the installer come first. The words of a package manager follow.
            if has(&["no venus driver"]) {
                say(
                    "App Installer has no graphics driver for this container.",
                    "It needs a newer file on the disk.",
                )
            } else if has(&["pkgbuilder.img", "storage.cpo", "lists pkgbuilder"]) {
                say(
                    "A file of App Installer is too old or is not there.",
                    "It needs a newer one on the disk.",
                )
            } else if has(&["add the package on a host"]) {
                say(
                    "App Installer did not make this container, so it cannot change it.",
                    "Choose \"New container\".",
                )
            } else if has(&["already installing", "still stopping"]) {
                say(
                    "Another install still runs.",
                    "Try again when it has ended.",
                )
            } else if has(&["no space left", "disk full", "not enough free disk space"]) {
                say(
                    "The disk or the memory is full.",
                    "Delete files or close programs. Then try again.",
                )
            } else if has(&[
                "resolve host",
                "name resolution",
                "failed retrieving file",
                "failed to synchronize",
                "operation too slow",
                "timed out",
                "timeout",
            ]) {
                say(
                    "The packages did not arrive from the internet.",
                    "Look at the internet connection. Then try again.",
                )
            } else if has(&["target not found"]) {
                say(
                    "The package is not in the list any more.",
                    "Search for it again.",
                )
            } else if has(&["signature", "keyring", "corrupted"]) {
                say(
                    "The package has no valid signature, so CranOS did not install it.",
                    "Try again later.",
                )
            } else if has(&["storage service", "storage-service"]) {
                say(
                    "The service that writes to the disk did not start.",
                    "Try again.",
                )
            } else {
                say(
                    "The install did not work.",
                    "Try again. Details has the reason.",
                )
            }
        })
    }
}

/// Appends an App Installer toast message directly into `out`.
pub fn install_notice_into(raw: &str, out: &mut String) {
    let start = out.len();
    if let Some(rest) = raw.strip_prefix("Installed '") {
        let ends = ["' from the AUR package ", "' without the GPU", "' — ready"];
        let label = ends
            .iter()
            .find_map(|end| rest.split_once(end))
            .map_or("The program", |(label, _)| label);
        push_sanitize_short_into(label, MAX_LABEL_CHARS, "The program", out);
        if raw.contains("without the GPU") {
            out.push_str(
                " is installed. It cannot use the graphics card, so videos and games can be slow.",
            );
        } else {
            out.push_str(" is installed. The launcher has it.");
        }
        cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
        return;
    }
    // These name the file of the image or the storage service.
    for (prefix, end, text) in [
        ("Installing '", "' (", "Installing "),
        (
            "Starting the storage service for the install of '",
            "'.",
            "Installing ",
        ),
        (
            "Added '",
            "' to ",
            "This package has no window of its own, but it is installed: ",
        ),
    ] {
        if let Some((name, _)) = raw
            .strip_prefix(prefix)
            .and_then(|rest| rest.split_once(end))
        {
            out.push_str(text);
            push_sanitize_short_into(name, MAX_LABEL_CHARS, "the package", out);
            cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
            return;
        }
    }
    let failed = raw.strip_prefix("Install failed: ");
    let technical = [
        "pkgbuilder",
        "STORAGE.CPO",
        "LINUX.CFG",
        ".img",
        "storage service did not start",
        "storage service is not ready",
    ];
    if failed.is_some() || technical.iter().any(|word| raw.contains(word)) {
        let failure = InstallFailure::new(failed.unwrap_or(raw));
        out.push_str(failure.text);
        out.push(' ');
        out.push_str(failure.help);
        cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
        return;
    }
    let mut prev_space = true;
    push_collapsed_slice_into(raw, out, &mut prev_space);
    trim_trailing_space_from(out, start);
    cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
}

/// A message of App Installer as a toast. A message without a technical word stays as it is.
pub fn install_notice(raw: &str) -> String {
    let mut out = String::with_capacity(MAX_TOAST_CHARS + 16);
    install_notice_into(raw, &mut out);
    out
}

/// Appends the unsaved-settings notice directly into `out`.
pub fn file_not_saved_into(path: &str, raw_reason: &str, out: &mut String) {
    let start = out.len();
    let file = path.rsplit('/').next().unwrap_or(path);
    if file.eq_ignore_ascii_case("CRANCFG.DAT") {
        out.push_str("The settings");
    } else if file.eq_ignore_ascii_case("LINUX.CFG") {
        out.push_str("The list of programs");
    } else if file.eq_ignore_ascii_case("CRANVR.JSN") {
        out.push_str("The settings of CranVR");
    } else if file.eq_ignore_ascii_case("WIFI.KEY") || file.eq_ignore_ascii_case("WIFI.BAK") {
        out.push_str("The Wi-Fi networks");
    } else if file.eq_ignore_ascii_case(crate::document::SECRET_FILE_NAME) {
        out.push_str("The addresses of opened files");
    } else if file.eq_ignore_ascii_case(crate::opened_files::STORE_FILE_NAME) {
        out.push_str("The list of opened files");
    } else {
        out.push_str("The file ");
        push_sanitize_short_into(file, MAX_FILE_CHARS, "of a program", out);
    }
    out.push_str(" will be lost at a restart. ");
    if raw_reason.contains("free cluster") || raw_reason.contains("full") {
        out.push_str("The boot partition is full.");
    } else {
        out.push_str("The boot disk does not work.");
    }
    cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
}

/// The boot disk did not take a file with settings. They work until the next start.
pub fn file_not_saved(path: &str, raw_reason: &str) -> String {
    let mut out = String::with_capacity(MAX_TOAST_CHARS + 16);
    file_not_saved_into(path, raw_reason, &mut out);
    out
}

/// A service can keep driving the display after its last app closes.
pub fn gpu_busy_notice() -> String {
    String::from("The graphics card is in use. The model can use the processor.")
}

/// Appends the plain-language Files status line directly into `out`.
pub fn file_open_status_into(
    app_label: &str,
    file_name: &str,
    live: bool,
    already_running: bool,
    out: &mut String,
) {
    let start = out.len();
    let verb = if live {
        if already_running {
            "Opened "
        } else {
            "Opening "
        }
    } else if already_running {
        "Opened a copy of "
    } else {
        "Opening a copy of "
    };
    out.push_str(verb);
    push_sanitize_short_into(file_name, MAX_FILE_CHARS, "file", out);
    out.push_str(" in ");
    push_sanitize_short_into(app_label, MAX_LABEL_CHARS, "the program", out);
    if !live {
        out.push_str("; edits only change the copy");
    }
    cap_existing_single_line_in_place(out, start, MAX_TOAST_CHARS);
}

/// Formats a plain-language Files status line after opening a document in an application.
///
/// Hides internal transport details (`session=...`, `live grant`, `/tmp/...`) while explicitly
/// informing the user when an older program image received a copy so edits will not change the
/// original file.
pub fn file_open_status(
    app_label: &str,
    file_name: &str,
    live: bool,
    already_running: bool,
) -> String {
    let mut out = String::with_capacity(MAX_TOAST_CHARS + 16);
    file_open_status_into(app_label, file_name, live, already_running, &mut out);
    out
}

fn strip_error_prefix(raw: &str) -> &str {
    let mut s = raw.trim();
    loop {
        if let Some(rest) = s
            .strip_prefix("error:")
            .or_else(|| s.strip_prefix("Error:"))
            .or_else(|| s.strip_prefix("ERROR:"))
        {
            s = rest.trim_start();
        } else {
            return s;
        }
    }
}

fn parse_exit_status_icase(raw: &str) -> Option<u32> {
    const NEEDLE: &[u8] = b"exited with status ";
    let bytes = raw.as_bytes();
    let mut start = 0usize;
    while start + NEEDLE.len() <= bytes.len() {
        let pos = find_ascii_icase_from(&raw[start..], NEEDLE)?;
        let abs = start + pos;
        let after = &raw[abs + NEEDLE.len()..];
        let digits_len = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits_len > 0
            && let Ok(code) = after[..digits_len].parse::<u32>()
        {
            return Some(code);
        }
        start = abs + NEEDLE.len();
    }
    None
}

/// Appends the silent-disk notice directly into `out`.
pub fn silent_disk_into(disk: &str, out: &mut String) {
    out.push_str("The disk ");
    out.push_str(disk);
    out.push_str(" gives no answer. Its volumes open as soon as it answers.");
}

/// Why a program of a disk cannot start. `disk` is the name of the disk.
pub fn silent_disk(disk: &str) -> String {
    let mut out = String::with_capacity(64 + disk.len());
    silent_disk_into(disk, &mut out);
    out
}

fn between<'a>(text: &'a str, before: &str, after: &str) -> Option<&'a str> {
    Some(text.split_once(before)?.1.split_once(after)?.0)
}

#[inline]
fn find_ascii_icase_from(haystack: &str, needle_lower: &[u8]) -> Option<usize> {
    let hay = haystack.as_bytes();
    let n = needle_lower.len();
    if n == 0 {
        return Some(0);
    }
    if hay.len() < n {
        return None;
    }
    let first_lo = needle_lower[0];
    let first_hi = first_lo.to_ascii_uppercase();
    let last_idx = hay.len() - n;
    let mut i = 0usize;
    if first_lo == first_hi {
        while i <= last_idx {
            if hay[i] == first_lo && hay[i..i + n].eq_ignore_ascii_case(needle_lower) {
                return Some(i);
            }
            i += 1;
        }
    } else {
        while i <= last_idx {
            let b = hay[i];
            if (b == first_lo || b == first_hi) && hay[i..i + n].eq_ignore_ascii_case(needle_lower)
            {
                return Some(i);
            }
            i += 1;
        }
    }
    None
}

fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_collapsed_slice_into(src: &str, out: &mut String, prev_space: &mut bool) {
    let bytes = src.as_bytes();
    if src.is_ascii() {
        let mut run_start = 0usize;
        for (i, &b) in bytes.iter().enumerate() {
            if b <= 0x20 || b == 0x7F {
                if run_start < i {
                    out.push_str(&src[run_start..i]);
                    *prev_space = false;
                }
                if !*prev_space {
                    out.push(' ');
                    *prev_space = true;
                }
                run_start = i + 1;
            }
        }
        if run_start < bytes.len() {
            out.push_str(&src[run_start..]);
            *prev_space = false;
        }
        return;
    }

    for ch in src.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !*prev_space {
                out.push(' ');
                *prev_space = true;
            }
        } else {
            out.push(ch);
            *prev_space = false;
        }
    }
}

#[inline]
fn trim_trailing_space_from(out: &mut String, start: usize) {
    while out.len() > start && out.as_bytes()[out.len() - 1] == b' ' {
        out.pop();
    }
}

fn push_sanitize_short_into(raw: &str, max_chars: usize, fallback: &str, out: &mut String) {
    let start = out.len();
    let mut prev_space = true;
    push_collapsed_slice_into(raw, out, &mut prev_space);
    trim_trailing_space_from(out, start);
    if out.len() == start {
        out.push_str(fallback);
        return;
    }
    cap_existing_single_line_in_place(out, start, max_chars);
}

fn cap_existing_single_line_in_place(out: &mut String, start: usize, max_chars: usize) {
    let tail = &out[start..];
    if tail.chars().nth(max_chars).is_none() {
        return;
    }
    let budget = max_chars.saturating_sub(3);
    let prefix_bytes = tail
        .char_indices()
        .nth(budget)
        .map_or(tail.len(), |(idx, _)| idx);
    let prefix = &tail[..prefix_bytes];
    let cut = prefix
        .rfind(' ')
        .filter(|&idx| idx >= budget / 2)
        .unwrap_or(prefix.len());
    let keep_bytes = prefix[..cut].trim_end().len();
    out.truncate(start + keep_bytes);
    out.push_str("...");
}

fn is_windows_already_running(hay: LowerHay<'_>) -> bool {
    (hay.contains("uefi") || hay.contains("windows"))
        && (hay.contains("already running") || hay.contains("already open"))
}

fn is_missing_windows_disk(hay: LowerHay<'_>) -> bool {
    hay.contains("no nvme disks")
        || hay.contains("windows image found")
        || hay.contains("has no windows")
        || hay.contains("disk:auto")
}

fn is_invalid_windows_firmware(hay: LowerHay<'_>) -> bool {
    (hay.contains("ovmf") || hay.contains("uefi firmware"))
        && (hay.contains("invalid")
            || hay.contains("corrupt")
            || hay.contains("aligned")
            || hay.contains("truncated")
            || hay.contains("firmware size"))
}

fn is_io_or_fs_error(hay: LowerHay<'_>) -> bool {
    hay.contains("i/o")
        || hay.contains("io error")
        || hay.contains("timeout")
        || hay.contains("timed out")
        || hay.contains("extent")
        || hay.contains("inode")
        || hay.contains("corrupt")
        || hay.contains("not a regular file")
        || hay.contains("not a directory")
        || hay.contains("symlink")
        || hay.contains("read failed")
        || hay.contains("read status")
        || hay.contains("stat failed")
        || hay.contains("stat status")
        || hay.contains("op_stat")
        || hay.contains("storage-service")
        || hay.contains("unmount")
        || hay.contains("busy")
        || hay.contains("eio")
}

fn is_image_open_error(hay: LowerHay<'_>) -> bool {
    hay.contains("container image unavailable")
        || hay.contains("container image lookup unavailable")
        || hay.contains("cannot open container image")
        || hay.contains("no ext4 nvme volumes mounted")
        || (hay.contains(".img") && !hay.contains("legacy .img") && is_io_or_fs_error(hay))
}

fn is_confirmed_missing_app_image(hay: LowerHay<'_>) -> bool {
    hay.contains("container image not found")
        || hay.contains("image not found")
        || (hay.contains(".img")
            && (hay.contains("not found")
                || hay.contains("notfound")
                || hay.contains("no such file")
                || hay.contains("missing"))
            && !is_io_or_fs_error(hay))
}

fn is_missing_boot_assets(hay: LowerHay<'_>) -> bool {
    hay.contains("vmlinuz")
        || hay.contains("cranosbl.cpo")
        || hay.contains("bzimage")
        || hay.contains("without its linux kernel")
        || (hay.contains("fat32 read") && !hay.contains("storage.cpo"))
}

fn is_storage_busy(hay: LowerHay<'_>) -> bool {
    (hay.contains("not mounted read-write")
        || hay.contains("storage-service")
        || hay.contains("home"))
        && (hay.contains("busy")
            || hay.contains("already open")
            || hay.contains("in use")
            || hay.contains("legacy .img"))
}

fn is_storage_unavailable(hay: LowerHay<'_>) -> bool {
    hay.contains("not mounted read-write")
        || hay.contains("storage-service")
        || hay.contains("storage.cpo")
        || hay.contains("native home directory")
        || hay.contains("home volume")
        || hay.contains("home write failed")
}

fn has_no_memory(hay: LowerHay<'_>) -> bool {
    [
        "other programs use the memory",
        "control pages failed",
        "arena ram",
    ]
    .iter()
    .any(|reason| hay.contains(reason))
}

fn is_slots_busy(hay: LowerHay<'_>) -> bool {
    hay.contains("too many programs")
        || hay.contains("no free guest slot")
        || hay.contains("smp pool slots")
        || hay.contains("control page slots")
        || (hay.contains("already running") && hay.contains("slot"))
}

fn is_gpu_failure(hay: LowerHay<'_>) -> bool {
    hay.contains("gpu")
        || hay.contains("venus")
        || hay.contains("amd-vi")
        || hay.contains("iommu")
        || hay.contains("nvenc")
        || hay.contains("directgpu")
}

fn is_network_failure(hay: LowerHay<'_>) -> bool {
    hay.contains("air-gap")
        || hay.contains("airgap")
        || hay.contains("network")
        || hay.contains("dhcp")
}

fn is_audio_failure(hay: LowerHay<'_>) -> bool {
    hay.contains("audio") || hay.contains("sound") || hay.contains("hda")
}

fn is_virtualization_failure(hay: LowerHay<'_>) -> bool {
    hay.contains("amd svm")
        || hay.contains("svmdis")
        || hay.contains("virtualization")
        || hay.contains("preemption timer")
        || hay.contains("lapic")
}

fn is_memory_failure(hay: LowerHay<'_>) -> bool {
    hay.contains("out of memory")
        || hay.contains("out of disposable ram")
        || hay.contains("insufficient contiguous arena")
        || hay.contains("no physical arena")
        || hay.contains("out of 2 mib frames")
        || hay.contains("ram bounds")
}
