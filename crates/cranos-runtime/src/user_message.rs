//! Plain-language user-facing notices for desktop toasts and status lines.
//!
//! Kernel logs (`kprintln!`) and machine IPC replies (`session=...`, `error: ...`) retain full
//! technical diagnostics; this module translates raw subsystem errors into concise, single-line
//! messages that name the affected application, explain how to recover, and fit within
//! `live_window::Lease::failed`'s [`MAX_TOAST_CHARS`] budget without truncating mid-word.
//!
//! Unknown raw errors fail closed to a neutral notice so internal volume names, device paths,
//! HTTP routes, and VM details never leak into user-facing desktop banners.

use alloc::format;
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

/// Formats a plain-language launch or runtime failure notice for `app_label` from a raw internal
/// `reason` string (which may begin with `"error: "` and contain multiple lines or internal paths).
///
/// Guarantees:
/// - Single line (no `\n` or `\r`), at most [`MAX_TOAST_CHARS`] characters.
/// - Names `app_label` (falling back to `"The program"` if empty).
/// - Explains how to recover without echoing arbitrary raw internal strings, paths, or VM jargon.
pub fn app_launch_failure(app_label: &str, raw_reason: &str) -> String {
    let name = sanitize_short(app_label, MAX_LABEL_CHARS, "The program");
    let stripped = strip_error_prefix(raw_reason);
    let lower = stripped.to_ascii_lowercase();
    let exit_code = parse_exit_status(&lower);

    let msg = if stripped.starts_with(MEMORY_NEED) {
        format!("{name} cannot start: {stripped}. Quit another program.")
    } else if let Some(disk) = between(stripped, "The disk ", " gives no answer") {
        let disk = sanitize_short(disk, MAX_DISK_CHARS, "with its files");
        format!("{name} cannot start: the disk {disk} gives no answer. Try again later.")
    } else if stripped.contains(" answered too late, so") {
        let disk = between(stripped, "The disk ", " answered too late").unwrap_or_default();
        let disk = sanitize_short(disk, MAX_DISK_CHARS, "a disk");
        format!("{name} cannot start: {disk} answered too late. Restart the computer.")
    } else if stripped.contains(MEMORY_LOCKED) {
        format!("{name} cannot start: its saved memory needs the password. Type it at the lock screen first.")
    } else if stripped.contains(MEMORY_NO_KEY) {
        format!("{name} waits for your answer. CranOS cannot open its saved memory.")
    } else if stripped.contains(KEY_UNREADABLE) {
        format!("{name} cannot start: CranOS cannot read the key of its saved memory now. Try it again.")
    } else if stripped.contains(" did not start, and a Linux") {
        format!("{name} cannot start: a disk did not start. Restart the computer or remove the disk.")
    } else if stripped.contains(" gave no answer yet") {
        let disk = between(stripped, "The disk ", " gave no answer yet").unwrap_or_default();
        let disk = sanitize_short(disk, MAX_DISK_CHARS, "a disk");
        format!("{name} cannot start: {disk} gives no answer. CranOS only reads now.")
    } else if stripped.starts_with(crate::sleeping_linux::ASLEEP) {
        format!("{name} cannot start: Linux is asleep on the disk. Start Linux and shut it down.")
    } else if lower.contains("restarts or shuts down") {
        format!("{name} cannot start: the computer restarts or shuts down. Cancel this first.")
    } else if lower.contains("windows was not shut down") {
        format!("{name} cannot start: Windows was not shut down. Start it without CranOS and shut it down.")
    } else if lower.contains("sign-in of windows did not end") {
        format!("{name} cannot start: Windows waits for its sign-in. CranOS can use only a Windows that signs in by itself.")
    } else if lower.contains("windows ended before it was ready") {
        format!("{name} cannot start: Windows ended during its start. CranOS tries it again after the next click.")
    } else if has_no_memory(&lower) {
        format!("{name} cannot start: other programs use the memory. Close another program.")
    } else if is_windows_already_running(&lower) {
        format!("{name} cannot start: Windows 11 is already running. Close it first.")
    } else if lower.contains("windows 11 managed image") && lower.contains("not provisioned") {
        format!("{name} cannot start: Windows 11 is not set up yet. Import Windows in Settings.")
    } else if lower.contains("desktop-only") || lower.contains("agent mode is disabled") {
        format!("{name} cannot open in desktop-only Windows mode. Restart Windows.")
    } else if lower.contains("no windows 11 vm is currently running") {
        format!("{name} could not open: Windows 11 is not running. Start it again.")
    } else if lower.contains("exe_path must not be empty") {
        format!("{name} has no program path. Check its container in Settings.")
    } else if is_missing_windows_disk(&lower) {
        format!("{name} cannot start: no Windows drive or image was found. Check Storage in Settings.")
    } else if is_invalid_windows_firmware(&lower) {
        format!("{name} cannot start: Windows firmware (OVMF.fd) is invalid. Replace it.")
    } else if lower.contains("ovmf") || lower.contains("uefi firmware") {
        format!("{name} cannot start: Windows firmware is missing. Add OVMF.fd to the cranos folder.")
    } else if is_image_open_error(&lower) {
        format!("{name} could not open its program image. Check the drive or Storage in Settings.")
    } else if is_confirmed_missing_app_image(&lower) {
        format!("{name} cannot start: its program image is missing. Reinstall it in App Installer.")
    } else if is_missing_boot_assets(&lower) {
        format!("{name} cannot start: Linux boot files are missing. Reinstall CranOS boot files.")
    } else if is_storage_busy(&lower) {
        format!("{name} could not open its saved files: the drive is busy. Close other apps or retry.")
    } else if is_storage_unavailable(&lower) {
        format!("{name} could not open its saved files. Check storage in Settings or start temporarily.")
    } else if is_slots_busy(&lower) {
        format!("{name} cannot start: too many programs are open. Close another program and retry.")
    } else if lower.contains(TAKES_ALL) {
        format!("{name} cannot start: the window of a build or of another computer is open. Close it first.")
    } else if lower.contains("client limit") {
        format!("{name} cannot start: too many programs use the graphics card. Close one and try again.")
    } else if lower.contains("startup budget") || lower.contains("without a frame") {
        format!("{name} took too long to open and was stopped. Try opening it again.")
    } else if exit_code == Some(14) || lower.contains("before a frame") {
        format!("{name} closed before its window opened. Reinstall it in App Installer or check Settings.")
    } else if exit_code == Some(13)
        || lower.contains("wl_headless ended")
        || lower.contains("x11 ended")
    {
        format!("{name} stopped because its display closed unexpectedly. Try opening it again.")
    } else if exit_code.is_some() {
        format!("{name} closed unexpectedly. Try opening it again.")
    } else if is_gpu_failure(&lower) {
        format!("{name} could not use graphics acceleration. Switch to software graphics or restart.")
    } else if is_network_failure(&lower) {
        format!("{name} cannot start: network access is unavailable. Check Network in Settings.")
    } else if is_audio_failure(&lower) {
        format!("{name} cannot start: sound output is unavailable. Check Sound in Settings.")
    } else if is_virtualization_failure(&lower) {
        format!("{name} cannot run: hardware virtualization is unavailable. Enable it in BIOS.")
    } else if is_memory_failure(&lower) {
        format!("{name} cannot start: memory is low. Close another program and try again.")
    } else if lower.contains("handoff limit")
        || lower.contains("handoff cap")
        || lower.contains("too large")
    {
        format!("{name} cannot open that file: it is too large for this image. Update the app image.")
    } else if lower.contains("grants disabled")
        || lower.contains("permission denied")
        || lower.contains("not allowed")
    {
        format!("{name} is not allowed to open that file. Check its Files access in Settings.")
    } else if lower.contains("unknown linux application")
        || lower.contains("unknown application")
        || lower.contains("unknown native app")
        || lower.contains("not installed")
    {
        format!("{name} is not installed. Install it in App Installer.")
    } else {
        format!("{name} could not start. Check its files and settings, or try opening it again.")
    };

    cap_single_line(&msg, MAX_TOAST_CHARS)
}

/// Says why the file service of a USB stick did not start, from the reason in the log.
pub fn stick_not_opened(raw_reason: &str) -> &'static str {
    let lower = raw_reason.to_ascii_lowercase();
    if is_slots_busy(&lower) {
        "Too many programs are open. Close one of them and open the stick again."
    } else if is_memory_failure(&lower) {
        "The memory is low. Close a program and open the stick again."
    } else if is_missing_boot_assets(&lower) || lower.contains("storage.cpo") {
        "The files of the storage service are missing. Reinstall the CranOS boot files."
    } else if is_virtualization_failure(&lower) {
        "This computer cannot run the storage service, because hardware virtualization is off."
    } else {
        "The file service of the stick did not start. Open the stick again."
    }
}

/// The reason when CranOS starts nothing, because a program would have too little memory later. It has
/// the size that is missing. [`app_launch_failure`] keeps this text for the person.
pub fn memory_is_missing(bytes: u64) -> String {
    // The person never closes too little because of the rounding.
    match bytes.div_ceil(1 << 20) {
        mib @ 0..1024 => format!("{MEMORY_NEED}{mib} MB more memory"),
        mib => format!("{MEMORY_NEED}{}.{} GB more memory", (mib + 102) * 10 / 1024 / 10, (mib + 102) * 10 / 1024 % 10),
    }
}

const MEMORY_NEED: &str = "it needs ";

/// The title and the text of the panel for a refusal because of the memory. `message` comes from
/// [`app_launch_failure`] or [`did_not_start`]. Each other message has no panel.
pub fn memory_refusal(message: &str) -> Option<(String, String)> {
    let (title, reason) = message.split_once(": ")?;
    let size = reason.strip_prefix(MEMORY_NEED)?.split_once(" more memory")?.0;
    let text = format!("It needs {size} more memory. Quit a program that you do not use and start it again.");
    Some((title.into(), text))
}

/// The message for a click that starts nothing. `reason` is a plain sentence of the desktop.
pub fn did_not_start(app_label: &str, reason: &str) -> String {
    let name = sanitize_short(app_label, MAX_LABEL_CHARS, "The program");
    cap_single_line(&format!("{name} did not start: {}", strip_error_prefix(reason)), MAX_TOAST_CHARS)
}

/// The title of the panel for a program that had a window and then ended without a wish of the person.
pub fn app_ended(app_label: &str) -> String {
    let name = sanitize_short(app_label, MAX_LABEL_CHARS, "The program");
    format!("{name} ended without a warning")
}

/// The title of the panel for a program that did not start, because nobody can write to its home.
pub fn home_closed(app_label: &str) -> String {
    format!("{} cannot open its saved files", sanitize_short(app_label, MAX_LABEL_CHARS, "The program"))
}

/// A container of Windows ended in the middle of the work of its programs.
pub const WINDOWS_ENDED: &str = "Windows ended because of an error. Its programs are closed without their last changes.";

/// Formats a plain-language failure notice for background Windows 11 environment startup/runtime.
pub fn windows_vm_failure(raw_reason: &str) -> String {
    app_launch_failure("Windows 11", raw_reason)
}

/// Formats a plain-language toast when renewing the network address fails.
pub fn network_refresh_failure(raw_reason: &str) -> String {
    let lower = raw_reason.to_ascii_lowercase();
    let msg = if lower.contains("air-gap") || lower.contains("airgap") {
        String::from("Network refresh is disabled while Air-Gap mode is on.")
    } else if lower.contains("no link") || lower.contains("disconnected") || lower.contains("down") {
        String::from("Could not renew the network address: no cable or Wi-Fi connection.")
    } else {
        String::from("Could not renew the network address. Check Network in Settings.")
    };
    cap_single_line(&msg, MAX_TOAST_CHARS)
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
        let lower = raw_reason.to_ascii_lowercase();
        let has = |words: &[&str]| words.iter().any(|word| lower.contains(word));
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
        } else if has(&["no a record", "invalid hostname", "invalid port", "empty host"]) {
            "This address does not exist. Look at its spelling."
        } else if has(&["connect timeout", "connect failed", "refused", "timed out", "timeout"]) {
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
        Self { text, offline, cause: String::from(raw_reason.trim()) }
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
        let lower = raw_reason.to_ascii_lowercase();
        let has = |words: &[&str]| words.iter().any(|word| lower.contains(word));
        let say = |text, help| Self { text, help };
        // The own words of the installer come first. The words of a package manager follow.
        if has(&["no venus driver"]) {
            say("App Installer has no graphics driver for this container.", "It needs a newer file on the disk.")
        } else if has(&["pkgbuilder.img", "storage.cpo", "lists pkgbuilder"]) {
            say("A file of App Installer is too old or is not there.", "It needs a newer one on the disk.")
        } else if has(&["add the package on a host"]) {
            say("App Installer did not make this container, so it cannot change it.", "Choose \"New container\".")
        } else if has(&["already installing", "still stopping"]) {
            say("Another install still runs.", "Try again when it has ended.")
        } else if has(&["no space left", "disk full", "not enough free disk space"]) {
            say("The disk or the memory is full.", "Delete files or close programs. Then try again.")
        } else if has(&["resolve host", "name resolution", "failed retrieving file", "failed to synchronize", "operation too slow", "timed out", "timeout"]) {
            say("The packages did not arrive from the internet.", "Look at the internet connection. Then try again.")
        } else if has(&["target not found"]) {
            say("The package is not in the list any more.", "Search for it again.")
        } else if has(&["signature", "keyring", "corrupted"]) {
            say("The package has no valid signature, so CranOS did not install it.", "Try again later.")
        } else if has(&["storage service", "storage-service"]) {
            say("The service that writes to the disk did not start.", "Try again.")
        } else {
            say("The install did not work.", "Try again. Details has the reason.")
        }
    }
}

/// A message of App Installer as a toast. A message without a technical word stays as it is.
pub fn install_notice(raw: &str) -> String {
    let own = |text: &str| cap_single_line(text, MAX_TOAST_CHARS);
    if let Some(rest) = raw.strip_prefix("Installed '") {
        let ends = ["' from the AUR package ", "' without the GPU", "' — ready"];
        let label = ends.iter().find_map(|end| rest.split_once(end)).map_or("The program", |(label, _)| label);
        let label = sanitize_short(label, MAX_LABEL_CHARS, "The program");
        return if raw.contains("without the GPU") {
            own(&format!("{label} is installed. It cannot use the graphics card, so videos and games can be slow."))
        } else {
            own(&format!("{label} is installed. The launcher has it."))
        };
    }
    // These name the file of the image or the storage service.
    for (start, end, text) in [
        ("Installing '", "' (", "Installing"),
        ("Starting the storage service for the install of '", "'.", "Installing"),
        ("Added '", "' to ", "This package has no window of its own, but it is installed:"),
    ] {
        if let Some((name, _)) = raw.strip_prefix(start).and_then(|rest| rest.split_once(end)) {
            return own(&format!("{text} {}", sanitize_short(name, MAX_LABEL_CHARS, "the package")));
        }
    }
    let failed = raw.strip_prefix("Install failed: ");
    let technical = ["pkgbuilder", "STORAGE.CPO", "LINUX.CFG", ".img", "storage service did not start", "storage service is not ready"];
    if failed.is_some() || technical.iter().any(|word| raw.contains(word)) {
        let failure = InstallFailure::new(failed.unwrap_or(raw));
        return own(&format!("{} {}", failure.text, failure.help));
    }
    own(raw)
}

/// The boot disk did not take a file with settings. They work until the next start.
pub fn file_not_saved(path: &str, raw_reason: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    let what = match file.to_ascii_uppercase().as_str() {
        "CRANCFG.DAT" => String::from("The settings"),
        "LINUX.CFG" => String::from("The list of programs"),
        "CRANVR.JSN" => String::from("The settings of CranVR"),
        "WIFI.KEY" | "WIFI.BAK" => String::from("The Wi-Fi networks"),
        crate::document::SECRET_FILE_NAME => String::from("The addresses of opened files"),
        _ => format!("The file {}", sanitize_short(file, MAX_FILE_CHARS, "of a program")),
    };
    let why = if raw_reason.contains("free cluster") || raw_reason.contains("full") {
        "The boot partition is full."
    } else {
        "The boot disk does not work."
    };
    cap_single_line(&format!("{what} will be lost at a restart. {why}"), MAX_TOAST_CHARS)
}

/// A service can keep driving the display after its last app closes.
pub fn gpu_busy_notice() -> String {
    String::from("The graphics card is in use. The model can use the processor.")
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
    let app = sanitize_short(app_label, MAX_LABEL_CHARS, "the program");
    let file = sanitize_short(file_name, MAX_FILE_CHARS, "file");
    let msg = match (live, already_running) {
        (true, true) => format!("Opened {file} in {app}"),
        (true, false) => format!("Opening {file} in {app}"),
        (false, true) => format!("Opened a copy of {file} in {app}; edits only change the copy"),
        (false, false) => format!("Opening a copy of {file} in {app}; edits only change the copy"),
    };
    cap_single_line(&msg, MAX_TOAST_CHARS)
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

fn parse_exit_status(lower: &str) -> Option<u32> {
    const NEEDLE: &str = "exited with status ";
    let mut rest = lower;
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

/// Why a program of a disk cannot start. `disk` is the name of the disk.
pub fn silent_disk(disk: &str) -> String {
    format!("The disk {disk} gives no answer. Its volumes open as soon as it answers.")
}

fn between<'a>(text: &'a str, before: &str, after: &str) -> Option<&'a str> {
    Some(text.split_once(before)?.1.split_once(after)?.0)
}

fn sanitize_short(raw: &str, max_chars: usize, fallback: &str) -> String {
    let cleaned = cap_single_line(raw, max_chars);
    if cleaned.is_empty() {
        String::from(fallback)
    } else {
        cleaned
    }
}

fn cap_single_line(s: &str, max_chars: usize) -> String {
    let mut flat = String::with_capacity(s.len().min(max_chars));
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_control() || ch.is_whitespace() {
            if !prev_space {
                flat.push(' ');
                prev_space = true;
            }
        } else {
            flat.push(ch);
            prev_space = false;
        }
    }
    let trimmed = flat.trim();
    if trimmed.chars().count() <= max_chars {
        return String::from(trimmed);
    }
    let budget = max_chars.saturating_sub(3);
    let prefix: String = trimmed.chars().take(budget).collect();
    let cut = prefix
        .rfind(' ')
        .filter(|&idx| idx >= budget / 2)
        .unwrap_or(prefix.len());
    let mut out = String::from(prefix[..cut].trim_end());
    out.push_str("...");
    out
}

fn is_windows_already_running(lower: &str) -> bool {
    (lower.contains("uefi") || lower.contains("windows"))
        && (lower.contains("already running") || lower.contains("already open"))
}

fn is_missing_windows_disk(lower: &str) -> bool {
    lower.contains("no nvme disks")
        || lower.contains("windows image found")
        || lower.contains("has no windows")
        || lower.contains("disk:auto")
}

fn is_invalid_windows_firmware(lower: &str) -> bool {
    (lower.contains("ovmf") || lower.contains("uefi firmware"))
        && (lower.contains("invalid")
            || lower.contains("corrupt")
            || lower.contains("aligned")
            || lower.contains("truncated")
            || lower.contains("firmware size"))
}

fn is_io_or_fs_error(lower: &str) -> bool {
    lower.contains("i/o")
        || lower.contains("io error")
        || lower.contains("timeout")
        || lower.contains("timed out")
        || lower.contains("extent")
        || lower.contains("inode")
        || lower.contains("corrupt")
        || lower.contains("not a regular file")
        || lower.contains("not a directory")
        || lower.contains("symlink")
        || lower.contains("read failed")
        || lower.contains("read status")
        || lower.contains("stat failed")
        || lower.contains("stat status")
        || lower.contains("op_stat")
        || lower.contains("storage-service")
        || lower.contains("unmount")
        || lower.contains("busy")
        || lower.contains("eio")
}

fn is_image_open_error(lower: &str) -> bool {
    lower.contains("container image unavailable")
        || lower.contains("container image lookup unavailable")
        || lower.contains("cannot open container image")
        || lower.contains("no ext4 nvme volumes mounted")
        || (lower.contains(".img")
            && !lower.contains("legacy .img")
            && is_io_or_fs_error(lower))
}

fn is_confirmed_missing_app_image(lower: &str) -> bool {
    lower.contains("container image not found")
        || lower.contains("image not found")
        || (lower.contains(".img")
            && (lower.contains("not found")
                || lower.contains("notfound")
                || lower.contains("no such file")
                || lower.contains("missing"))
            && !is_io_or_fs_error(lower))
}

fn is_missing_boot_assets(lower: &str) -> bool {
    lower.contains("vmlinuz")
        || lower.contains("cranosbl.cpo")
        || lower.contains("bzimage")
        || lower.contains("without its linux kernel")
        || (lower.contains("fat32 read") && !lower.contains("storage.cpo"))
}

fn is_storage_busy(lower: &str) -> bool {
    (lower.contains("not mounted read-write")
        || lower.contains("storage-service")
        || lower.contains("home"))
        && (lower.contains("busy")
            || lower.contains("already open")
            || lower.contains("in use")
            || lower.contains("legacy .img"))
}

fn is_storage_unavailable(lower: &str) -> bool {
    lower.contains("not mounted read-write")
        || lower.contains("storage-service")
        || lower.contains("storage.cpo")
        || lower.contains("native home directory")
        || lower.contains("home volume")
        || lower.contains("home write failed")
}

fn has_no_memory(lower: &str) -> bool {
    ["other programs use the memory", "control pages failed", "arena ram"].iter().any(|reason| lower.contains(reason))
}

fn is_slots_busy(lower: &str) -> bool {
    lower.contains("too many programs")
        || lower.contains("no free guest slot")
        || lower.contains("smp pool slots")
        || lower.contains("control page slots")
        || (lower.contains("already running") && lower.contains("slot"))
}

fn is_gpu_failure(lower: &str) -> bool {
    lower.contains("gpu")
        || lower.contains("venus")
        || lower.contains("amd-vi")
        || lower.contains("iommu")
        || lower.contains("nvenc")
        || lower.contains("directgpu")
}

fn is_network_failure(lower: &str) -> bool {
    lower.contains("air-gap")
        || lower.contains("airgap")
        || lower.contains("network")
        || lower.contains("dhcp")
}

fn is_audio_failure(lower: &str) -> bool {
    lower.contains("audio") || lower.contains("sound") || lower.contains("hda")
}

fn is_virtualization_failure(lower: &str) -> bool {
    lower.contains("amd svm")
        || lower.contains("svmdis")
        || lower.contains("virtualization")
        || lower.contains("preemption timer")
        || lower.contains("lapic")
}

fn is_memory_failure(lower: &str) -> bool {
    lower.contains("out of memory")
        || lower.contains("out of disposable ram")
        || lower.contains("insufficient contiguous arena")
        || lower.contains("no physical arena")
        || lower.contains("out of 2 mib frames")
        || lower.contains("ram bounds")
}
