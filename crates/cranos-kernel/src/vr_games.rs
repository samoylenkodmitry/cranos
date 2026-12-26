//! Direct Steam VR game library discovery and OpenXR launch bridge for CranOS CranVR.
//!
//! Scans mounted NTFS/ext4 Windows Steam libraries (`appmanifest_*.acf`, matching macOS
//! `cranvr/app/src/steam.rs`) so installed VR games such as Beat Saber and Half-Life: Alyx
//! appear directly in CranVR's `Play` tab (both Quest 3 hand menu and local CranVR window)
//! and launch straight into OpenXR Direct / OpenComposite without clicking through Steam UI.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    format_prefixed_display_err, format_vr_game_missing_err, format_vr_launch_err,
    format_vr_launch_ok, format_vr_stop_err, write_ntfs_steam_cand_into, write_vr_game_dir_into,
};
use cranos_runtime::vr_host_hotpath::{
    contains_ascii_ignore_case, ends_with_ascii_ignore_case, parse_vdf_value_borrowed,
    starts_with_ascii_ignore_case, write_vr_launch_env,
};

use crate::sync::SpinMutex;
use crate::{ext4, fat32, live_window, ntfs};

pub const VR_LAUNCH_ESP_PATH: &str = "/esp/CRANVR.ENV";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredVrGame {
    pub app_id: String,
    pub name: String,
    pub install_dir: String,
    pub library_root: String,
    pub exe_rel: String,
    pub eye_per_pass_recommended: bool,
}

#[derive(Clone, Debug, Default)]
struct VrGamesState {
    games: Vec<DiscoveredVrGame>,
}

static STATE: SpinMutex<VrGamesState> = SpinMutex::new(VrGamesState {
    games: Vec::new(),
});

/// Looks up known Steam VR AppID metadata from shared `cranvr-host-core` (single source with macOS).
fn known_vr_app(app_id: &str) -> Option<(&'static str, bool)> {
    cranvr_host_core::known_vr_app(app_id).map(|k| (k.exe_rel, k.eye_per_pass_recommended))
}

/// Parses `"key" "value"` pairs from a Valve ACF/VDF manifest file.
pub fn parse_vdf_value(text: &str, key: &str) -> Option<String> {
    parse_vdf_value_borrowed(text, key).map(String::from)
}

const STEAM_NTFS_SUFFIXES: [&str; 5] = [
    "steamwin",
    "SteamLibrary",
    "Steam",
    "Program Files (x86)/Steam",
    "Games/SteamLibrary",
];

fn any_dir_entry(path: &str, mut pred: impl FnMut(&str) -> bool) -> bool {
    if path.starts_with("/ntfs") {
        ntfs::list_dir(path).is_ok_and(|v| v.iter().any(|e| pred(&e.name)))
    } else if path.starts_with("/vol") {
        ext4::list_dir(path).is_ok_and(|v| v.iter().any(|e| pred(&e.name)))
    } else {
        false
    }
}

fn for_each_dir_entry(path: &str, mut f: impl FnMut(&str, bool)) -> bool {
    if path.starts_with("/ntfs") {
        let Ok(entries) = ntfs::list_dir(path) else {
            return false;
        };
        for entry in &entries {
            f(&entry.name, entry.is_dir);
        }
        !entries.is_empty()
    } else if path.starts_with("/vol") {
        let Ok(entries) = ext4::list_dir(path) else {
            return false;
        };
        for entry in &entries {
            f(&entry.name, entry.is_dir);
        }
        !entries.is_empty()
    } else {
        false
    }
}

fn read_text_any(path: &str) -> Option<String> {
    let bytes = if path.starts_with("/ntfs") {
        ntfs::read_file_all(path, 64 * 1024).ok()?.0
    } else if path.starts_with("/vol") {
        ext4::read_file_all(path, 64 * 1024).ok()?
    } else {
        return None;
    };
    Some(match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    })
}

fn configured_steam_libraries() -> Vec<String> {
    let mut roots: Vec<String> = Vec::new();
    // 1. Explicitly configured host mounts from LINUX.CFG (e.g. +mount=steamwin=/ntfs2/steamwin:cow)
    for entry in live_window::catalog().iter() {
        for m in &entry.mounts {
            let p = m.host_path.trim_end_matches('/');
            if !roots.iter().any(|r| r == p) {
                roots.push(String::from(p));
            }
        }
    }
    roots
}

fn find_game_exe(
    library_root: &str,
    install_dir: &str,
    app_id: &str,
    game_dir_buf: &mut String,
    sub_path_buf: &mut String,
) -> Option<(String, bool)> {
    write_vr_game_dir_into(game_dir_buf, library_root, install_dir);
    let known = known_vr_app(app_id);
    let known_top = known.map(|(exe, _)| exe.split('/').next().unwrap_or(exe));
    let mut matched_known = false;
    let mut is_vr = false;
    let mut best_exe: Option<String> = None;
    let has_entries = for_each_dir_entry(game_dir_buf, |name, is_dir| {
        if matched_known {
            return;
        }
        if let Some(top_name) = known_top
            && name.eq_ignore_ascii_case(top_name)
        {
            matched_known = true;
            return;
        }
        if !is_dir
            && ends_with_ascii_ignore_case(name, ".exe")
            && !contains_ascii_ignore_case(name, "crashhandler")
            && !contains_ascii_ignore_case(name, "unins")
            && (best_exe.is_none() || starts_with_ascii_ignore_case(name, install_dir))
        {
            best_exe = Some(String::from(name));
        }
        if is_dir && ends_with_ascii_ignore_case(name, "_data") {
            sub_path_buf.clear();
            sub_path_buf.push_str(game_dir_buf);
            sub_path_buf.push('/');
            sub_path_buf.push_str(name);
            let base_len = sub_path_buf.len();
            sub_path_buf.push_str("/UnitySubsystems");
            if any_dir_entry(sub_path_buf, |sn| contains_ascii_ignore_case(sn, "openxr")) {
                is_vr = true;
            }
            sub_path_buf.truncate(base_len);
            sub_path_buf.push_str("/Plugins/x86_64");
            if any_dir_entry(sub_path_buf, |pn| pn.eq_ignore_ascii_case("openvr_api.dll")) {
                is_vr = true;
            }
        }
    });
    if !has_entries {
        return None;
    }
    if matched_known && let Some((known_exe, eye_per_pass)) = known {
        return Some((String::from(known_exe), eye_per_pass));
    }
    if is_vr {
        best_exe.map(|exe| (exe, false))
    } else {
        None
    }
}

fn scan_steam_root(
    root: &str,
    found: &mut Vec<DiscoveredVrGame>,
    path_buf: &mut String,
    game_dir_buf: &mut String,
    sub_path_buf: &mut String,
) {
    path_buf.clear();
    path_buf.push_str(root);
    path_buf.push_str("/steamapps");
    let steamapps_len = path_buf.len();
    let files_visit = if path_buf.starts_with("/ntfs") {
        ntfs::list_dir(path_buf).ok().map(|entries| {
            entries
                .into_iter()
                .filter_map(|e| (!e.is_dir).then_some(e.name))
                .collect::<Vec<_>>()
        })
    } else if path_buf.starts_with("/vol") {
        ext4::list_dir(path_buf).ok().map(|entries| {
            entries
                .into_iter()
                .filter_map(|e| (!e.is_dir).then_some(e.name))
                .collect::<Vec<_>>()
        })
    } else {
        None
    };
    let Some(files) = files_visit else {
        return;
    };
    for fname in files {
        let Some(app_id) = fname
            .strip_prefix("appmanifest_")
            .and_then(|s| s.strip_suffix(".acf"))
        else {
            continue;
        };
        // Skip SteamVR runtime itself (250820) and Steamworks Common Redist (228980).
        if app_id == "250820" || app_id == "228980" {
            continue;
        }
        if found.iter().any(|g| g.app_id == app_id) {
            continue;
        }
        path_buf.truncate(steamapps_len);
        path_buf.push('/');
        path_buf.push_str(&fname);
        let Some(acf) = read_text_any(path_buf) else {
            continue;
        };
        let Some(name) = parse_vdf_value_borrowed(&acf, "name") else {
            continue;
        };
        let Some(install_dir) = parse_vdf_value_borrowed(&acf, "installdir") else {
            continue;
        };
        let Some((exe_rel, eye_per_pass)) =
            find_game_exe(root, install_dir, app_id, game_dir_buf, sub_path_buf)
        else {
            continue;
        };
        found.push(DiscoveredVrGame {
            app_id: String::from(app_id),
            name: String::from(name),
            install_dir: String::from(install_dir),
            library_root: String::from(root),
            exe_rel,
            eye_per_pass_recommended: eye_per_pass,
        });
    }
}

/// Looks for VR games in the Steam libraries of all disks. The caller gives the result to [`show`].
pub fn find() -> Vec<DiscoveredVrGame> {
    let mut found: Vec<DiscoveredVrGame> = Vec::new();
    let catalog_roots = configured_steam_libraries();
    let mut path_buf = String::with_capacity(128);
    let mut game_dir_buf = String::with_capacity(128);
    let mut sub_path_buf = String::with_capacity(192);
    for root in &catalog_roots {
        scan_steam_root(
            root,
            &mut found,
            &mut path_buf,
            &mut game_dir_buf,
            &mut sub_path_buf,
        );
    }
    let mut cand_root = String::with_capacity(48);
    for vol in 0..ntfs::volume_count().min(4) {
        for suffix in STEAM_NTFS_SUFFIXES {
            write_ntfs_steam_cand_into(&mut cand_root, vol, suffix);
            if catalog_roots.iter().any(|r| r == &cand_root) {
                continue;
            }
            scan_steam_root(
                &cand_root,
                &mut found,
                &mut path_buf,
                &mut game_dir_buf,
                &mut sub_path_buf,
            );
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

pub fn show(found: Vec<DiscoveredVrGame>) {
    STATE.lock().games = found;
}

/// The VR games of the last look at the disks.
pub fn list() -> Vec<DiscoveredVrGame> {
    STATE.lock().games.clone()
}

/// Stages a direct VR game launch env file (`cranvr_launch.env` via `OpenHandoff::CopiedFile`)
/// and starts the preferred VR container.
///
/// `steam.sh` reads `$CRANOS_OPEN_FILE` (or `/host/esp/CRANVR.ENV` if present) to start
/// Steam silently in background and launch `<game>.exe` directly with `SteamAppId`,
/// `CRANVR_VK_LAYER=1`, `CRANVR_DXVK_SLOTS=1`, `BASALT_CONTROL`, and `XR_RUNTIME_JSON`.
pub fn launch_vr_game(app_id: &str, eye_per_pass: bool) -> Result<String, String> {
    let mut opts = cranvr_host_core::launch::GameOptions::default();
    opts.eye_per_pass = eye_per_pass;
    launch_vr_game_with_options(
        app_id,
        &opts,
        &cranvr_host_core::launch::WineOptions::default(),
    )
}

/// Launches a discovered VR game honoring per-game [`GameOptions`] and global [`WineOptions`]
/// from the unified `cranvr-host-core` menu.
pub fn launch_vr_game_with_options(
    app_id: &str,
    opts: &cranvr_host_core::launch::GameOptions,
    wine: &cranvr_host_core::launch::WineOptions,
) -> Result<String, String> {
    let game = {
        let st = STATE.lock();
        st.games
            .iter()
            .find(|g| g.app_id == app_id || g.exe_rel.eq_ignore_ascii_case(app_id))
            .cloned()
            .ok_or_else(|| format_vr_game_missing_err(app_id))?
    };

    let catalog = live_window::catalog();
    let sys_cfg = crate::system_config::snapshot();
    let vr_idx = sys_cfg
        .preferred_vr_entry(&catalog)
        .ok_or_else(|| String::from("No VR Steam container configured in LINUX.CFG"))?;

    let effective_eye_per_pass = opts.eye_per_pass || game.eye_per_pass_recommended;
    let effective_appid = if opts.steam_app_id.trim().is_empty() {
        game.app_id.as_str()
    } else {
        opts.steam_app_id.trim()
    };
    let mut env_body = String::with_capacity(256);
    write_vr_launch_env(
        &mut env_body,
        effective_appid,
        &game.name,
        &game.install_dir,
        &game.exe_rel,
        effective_eye_per_pass,
        Some(opts.args.as_str()),
        Some(opts.dll_overrides.as_str()),
        opts.render_scale,
        opts.openvr.or(Some(wine.openvr)).map(|o| o.key()),
    );

    let temporary = sys_cfg.default_temporary(&catalog[vr_idx]);
    let mut extra_mounts = Vec::new();
    let lib_root = game.library_root.trim_end_matches('/');
    let already_mounted = catalog[vr_idx]
        .mounts
        .iter()
        .any(|m| m.host_path.trim_end_matches('/') == lib_root);
    if !already_mounted {
        let alias = if catalog[vr_idx].mounts.iter().any(|m| m.alias == "steamwin") {
            String::from("steamlib")
        } else {
            String::from("steamwin")
        };
        extra_mounts.push(cranos_runtime::vfs_bridge::ContainerMount {
            alias,
            host_path: String::from(lib_root),
            mode: cranos_runtime::vfs_bridge::MountMode::CopyOnWrite,
        });
    }
    let started = crate::tools::start_guest_with_file_and_mounts(
        Some(vr_idx),
        temporary,
        Some((String::from("open/cranvr_launch.env"), env_body.into_bytes())),
        extra_mounts,
    );
    if started.starts_with("error:") {
        return Err(format_vr_launch_err(&game.name, &started));
    }
    Ok(format_vr_launch_ok(&game.name, &game.app_id))
}

/// Opens the configured Steam VR container directly without staging a single game (for `Steam` tab).
pub fn open_steam_container() -> Result<String, String> {
    clear_staged_launch();
    let catalog = live_window::catalog();
    let sys_cfg = crate::system_config::snapshot();
    let vr_idx = sys_cfg
        .preferred_vr_entry(&catalog)
        .ok_or_else(|| String::from("No VR Steam container configured in LINUX.CFG"))?;
    let temporary = sys_cfg.default_temporary(&catalog[vr_idx]);
    let started = crate::tools::start_guest_with_file(Some(vr_idx), temporary, None);
    if started.starts_with("error:") {
        return Err(format_prefixed_display_err(
            "Failed to open Steam container: ",
            started,
        ));
    }
    Ok(String::from("Opening Steam container..."))
}

/// Stops any active VR / Steam container cleanly (for `Play` / `Steam` Stop button).
pub fn stop_vr_container() -> Result<String, String> {
    let rt = crate::vr_runtime::summary();
    let catalog = crate::desktop_bridge::local_catalog();
    if let Some((_, binding)) =
        cranos_runtime::host_desktop::CatalogItem::active_vr_stop_target(&catalog, rt.game_owner)
    {
        let subject = cranos_runtime::host_desktop::CatalogItem::format_binding_subject(binding);
        return crate::desktop_bridge::run_local_catalog_action("cranos.close", Some(&subject))
            .map_err(|e| format_vr_stop_err("Failed to stop VR container (", &e));
    }
    for item in &catalog {
        if let cranos_runtime::host_desktop::CatalogKind::Container {
            running: Some(live),
            ..
        } = item.kind
        {
            if contains_ascii_ignore_case(&item.title, "steam")
                || contains_ascii_ignore_case(&item.title, "vr")
            {
                let subject =
                    cranos_runtime::host_desktop::CatalogItem::format_binding_subject(live.binding);
                return crate::desktop_bridge::run_local_catalog_action(
                    "cranos.close",
                    Some(&subject),
                )
                .map_err(|e| format_vr_stop_err("Failed to stop Steam container (", &e));
            }
        }
    }
    Ok(String::from("No Steam or VR container is running."))
}

/// Returns `(steam_configured, steam_running)` for `cranvr_host_core::app_model::AppModel`.
pub fn steam_container_status() -> (bool, bool) {
    let catalog = live_window::catalog();
    let sys_cfg = crate::system_config::snapshot();
    let configured = sys_cfg.preferred_vr_entry(&catalog).is_some();
    let running = crate::desktop_bridge::local_catalog().iter().any(|item| {
        matches!(
            item.kind,
            cranos_runtime::host_desktop::CatalogKind::Container {
                running: Some(_),
                ..
            }
        ) && (contains_ascii_ignore_case(&item.title, "steam")
            || contains_ascii_ignore_case(&item.title, "vr"))
    });
    (configured, running)
}

/// Clears any staged direct-launch env file so plain Steam UI opens normally when desired.
pub fn clear_staged_launch() {
    let _ = fat32::save(VR_LAUNCH_ESP_PATH, b"");
}
