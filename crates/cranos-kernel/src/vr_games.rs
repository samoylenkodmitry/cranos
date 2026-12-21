//! Direct Steam VR game library discovery and OpenXR launch bridge for CranOS CranVR.
//!
//! Scans mounted NTFS/ext4 Windows Steam libraries (`appmanifest_*.acf`, matching macOS
//! `cranvr/app/src/steam.rs`) so installed VR games such as Beat Saber and Half-Life: Alyx
//! appear directly in CranVR's `Play` tab (both Quest 3 hand menu and local CranVR window)
//! and launch straight into OpenXR Direct / OpenComposite without clicking through Steam UI.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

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
    scanned: bool,
}

static STATE: SpinMutex<VrGamesState> = SpinMutex::new(VrGamesState {
    games: Vec::new(),
    scanned: false,
});

/// Known Steam VR AppIDs with their canonical primary Windows executable relative to `installdir`
/// and whether Unity 6000 / multi-pass fallback (`BASALT_MAX_ARRAY_SIZE=1`) is recommended.
fn known_vr_app(app_id: &str) -> Option<(&'static str, bool)> {
    match app_id {
        "620980" => Some(("Beat Saber.exe", false)),
        "546560" => Some(("game/bin/win64/hlvr.exe", false)),
        "555160" => Some(("Pavlov.exe", false)),
        "438100" => Some(("VRChat.exe", false)),
        "650000" => Some(("DOOMVFRx64.exe", false)),
        "611660" => Some(("Fallout4VR.exe", false)),
        "611670" => Some(("SkyrimVR.exe", false)),
        "823500" => Some(("BONEWORKS.exe", false)),
        "1079800" => Some(("Pistol Whip.exe", false)),
        "450390" => Some(("TheLab.exe", false)),
        "617830" => Some(("SHVR.exe", false)),
        "1592190" => Some(("BONELAB_Steam_Windows64.exe", false)),
        _ => None,
    }
}

/// Parses `"key" "value"` pairs from a Valve ACF/VDF manifest file.
pub fn parse_vdf_value(text: &str, key: &str) -> Option<String> {
    for raw_line in text.lines() {
        let mut parts = raw_line.split('"');
        let Some(_lead) = parts.next() else { continue };
        let Some(k) = parts.next() else { continue };
        let Some(_sep) = parts.next() else { continue };
        let Some(v) = parts.next() else { continue };
        if k.eq_ignore_ascii_case(key) {
            return Some(String::from(v));
        }
    }
    None
}

fn list_dir_any(path: &str) -> Vec<(String, bool)> {
    if path.starts_with("/ntfs") {
        ntfs::list_dir(path)
            .map(|v| v.into_iter().map(|e| (e.name, e.is_dir)).collect())
            .unwrap_or_default()
    } else if path.starts_with("/vol") {
        ext4::list_dir(path)
            .map(|v| v.into_iter().map(|e| (e.name, e.is_dir)).collect())
            .unwrap_or_default()
    } else {
        Vec::new()
    }
}

fn read_text_any(path: &str) -> Option<String> {
    if path.starts_with("/ntfs") {
        let (bytes, _) = ntfs::read_file_all(path, 64 * 1024).ok()?;
        Some(String::from_utf8_lossy(&bytes).into_owned())
    } else if path.starts_with("/vol") {
        let bytes = ext4::read_file_all(path, 64 * 1024).ok()?;
        Some(String::from_utf8_lossy(&bytes).into_owned())
    } else {
        None
    }
}

fn candidate_steam_libraries() -> Vec<String> {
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
    // 2. Standard Windows Steam library paths on discovered NTFS volumes
    for vol in 0..ntfs::volume_count().min(4) {
        for suffix in [
            "steamwin",
            "SteamLibrary",
            "Steam",
            "Program Files (x86)/Steam",
            "Games/SteamLibrary",
        ] {
            let cand = format!("/ntfs{vol}/{suffix}");
            if !roots.iter().any(|r| r == &cand) {
                roots.push(cand);
            }
        }
    }
    roots
}

fn find_game_exe(library_root: &str, install_dir: &str, app_id: &str) -> Option<(String, bool)> {
    let game_dir = format!("{library_root}/steamapps/common/{install_dir}");
    let entries = list_dir_any(&game_dir);
    if entries.is_empty() {
        return None;
    }
    if let Some((known_exe, eye_per_pass)) = known_vr_app(app_id) {
        let top_name = known_exe.split('/').next().unwrap_or(known_exe);
        if entries
            .iter()
            .any(|(n, _)| n.eq_ignore_ascii_case(top_name))
        {
            return Some((String::from(known_exe), eye_per_pass));
        }
    }
    // Generic VR check: detect Unity OpenXR or OpenVR plugins in the game directory.
    let mut is_vr = false;
    let mut best_exe: Option<String> = None;
    for (name, is_dir) in &entries {
        let lower = name.to_ascii_lowercase();
        if !is_dir && lower.ends_with(".exe") && !lower.contains("crashhandler") && !lower.contains("unins") {
            if best_exe.is_none() || lower.starts_with(&install_dir.to_ascii_lowercase()) {
                best_exe = Some(name.clone());
            }
        }
        if *is_dir && lower.ends_with("_data") {
            let sub = list_dir_any(&format!("{game_dir}/{name}/UnitySubsystems"));
            if sub.iter().any(|(sn, _)| sn.to_ascii_lowercase().contains("openxr")) {
                is_vr = true;
            }
            let plugins = list_dir_any(&format!("{game_dir}/{name}/Plugins/x86_64"));
            if plugins
                .iter()
                .any(|(pn, _)| pn.eq_ignore_ascii_case("openvr_api.dll"))
            {
                is_vr = true;
            }
        }
    }
    if is_vr {
        best_exe.map(|exe| (exe, false))
    } else {
        None
    }
}

/// Rescans mounted Steam libraries for installed VR games and refreshes the cache.
pub fn scan() -> Vec<DiscoveredVrGame> {
    let mut found: Vec<DiscoveredVrGame> = Vec::new();
    for root in candidate_steam_libraries() {
        let steamapps = format!("{root}/steamapps");
        let files = list_dir_any(&steamapps);
        if files.is_empty() {
            continue;
        }
        for (fname, is_dir) in files {
            if is_dir {
                continue;
            }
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
            let Some(acf) = read_text_any(&format!("{steamapps}/{fname}")) else {
                continue;
            };
            let Some(name) = parse_vdf_value(&acf, "name") else {
                continue;
            };
            let Some(install_dir) = parse_vdf_value(&acf, "installdir") else {
                continue;
            };
            let Some((exe_rel, eye_per_pass)) = find_game_exe(&root, &install_dir, app_id) else {
                continue;
            };
            found.push(DiscoveredVrGame {
                app_id: String::from(app_id),
                name,
                install_dir,
                library_root: root.clone(),
                exe_rel,
                eye_per_pass_recommended: eye_per_pass,
            });
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    let mut st = STATE.lock();
    st.games = found.clone();
    st.scanned = true;
    found
}

/// Returns cached discovered VR games (performing a single lazy scan on first access).
pub fn list() -> Vec<DiscoveredVrGame> {
    {
        let st = STATE.lock();
        if st.scanned {
            return st.games.clone();
        }
    }
    scan()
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
    let games = list();
    let game = games
        .iter()
        .find(|g| g.app_id == app_id || g.exe_rel.eq_ignore_ascii_case(app_id))
        .ok_or_else(|| format!("VR game '{app_id}' not found in Steam libraries"))?;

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
    let mut env_body = format!(
        "CRANVR_LAUNCH_APPID={}\nCRANVR_LAUNCH_NAME={}\nCRANVR_LAUNCH_INSTALLDIR={}\nCRANVR_LAUNCH_EXE={}\nCRANVR_EYE_PER_PASS={}\n",
        effective_appid.replace('\n', " "),
        game.name.replace('\n', " "),
        game.install_dir.replace('\n', " "),
        game.exe_rel.replace('\n', " "),
        if effective_eye_per_pass { "1" } else { "0" },
    );
    if !opts.args.trim().is_empty() {
        env_body.push_str(&format!(
            "CRANVR_LAUNCH_ARGS={}\n",
            opts.args.trim().replace('\n', " ")
        ));
    }
    if !opts.dll_overrides.trim().is_empty() {
        env_body.push_str(&format!(
            "CRANVR_DLL_OVERRIDES={}\n",
            opts.dll_overrides.trim().replace('\n', " ")
        ));
    }
    if let Some(scale) = opts.render_scale {
        env_body.push_str(&format!("CRANVR_RENDER_SCALE={scale}\n"));
    }
    if let Some(openvr) = opts.openvr.or(Some(wine.openvr)) {
        env_body.push_str(&format!("CRANVR_OPENVR={}\n", openvr.key()));
    }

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
        return Err(format!(
            "Failed to launch VR container for {}: {started}",
            game.name
        ));
    }
    Ok(format!(
        "Launching {} (AppID {}) in CranVR",
        game.name, game.app_id
    ))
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
        return Err(format!("Failed to open Steam container: {started}"));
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
            .map_err(|e| format!("Failed to stop VR container ({e:?})"));
    }
    for item in &catalog {
        if let cranos_runtime::host_desktop::CatalogKind::Container {
            running: Some(live),
            ..
        } = item.kind
        {
            if item.title.to_ascii_lowercase().contains("steam")
                || item.title.to_ascii_lowercase().contains("vr")
            {
                let subject =
                    cranos_runtime::host_desktop::CatalogItem::format_binding_subject(live.binding);
                return crate::desktop_bridge::run_local_catalog_action(
                    "cranos.close",
                    Some(&subject),
                )
                .map_err(|e| format!("Failed to stop Steam container ({e:?})"));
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
        ) && (item.title.to_ascii_lowercase().contains("steam")
            || item.title.to_ascii_lowercase().contains("vr"))
    });
    (configured, running)
}

/// Clears any staged direct-launch env file so plain Steam UI opens normally when desired.
pub fn clear_staged_launch() {
    let _ = fat32::write_file_safe(VR_LAUNCH_ESP_PATH, b"");
}
