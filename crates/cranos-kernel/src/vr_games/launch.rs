use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::{
    format_prefixed_display_err, format_vr_game_missing_err, format_vr_launch_err,
    format_vr_launch_ok, format_vr_stop_err,
};
use cranos_runtime::vr_host_hotpath::write_vr_launch_env;

use crate::{fat32, live_window};

use super::state::find_game;

const VR_LAUNCH_ESP_PATH: &str = "/esp/CRANVR.ENV";

/// Stages a direct VR game launch env file (`cranvr_launch.env` via `OpenHandoff::CopiedFile`)
/// and starts the preferred VR container.
///
/// `steam.sh` reads `$CRANOS_OPEN_FILE` (or `/host/esp/CRANVR.ENV` if present) to start
/// Steam silently in background and launch `<game>.exe` directly with `SteamAppId`,
/// `CRANVR_VK_LAYER=1`, `CRANVR_DXVK_SLOTS=1`, `BASALT_CONTROL`, and `XR_RUNTIME_JSON`.
pub fn launch_vr_game(app_id: &str, eye_per_pass: bool) -> Result<String, String> {
    let opts = cranvr_host_core::launch::GameOptions {
        eye_per_pass,
        ..Default::default()
    };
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
    let game = find_game(app_id).ok_or_else(|| format_vr_game_missing_err(app_id))?;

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
        Some((
            String::from("open/cranvr_launch.env"),
            env_body.into_bytes(),
        )),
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

/// Stops any active VR container cleanly (for `Play` / `Steam` Stop button).
pub fn stop_vr_container() -> Result<String, String> {
    let rt = crate::vr_runtime::summary();
    let local = crate::desktop_bridge::local_catalog();
    if let Some((_, binding)) =
        cranos_runtime::host_desktop::CatalogItem::active_vr_stop_target(&local, rt.game_owner)
    {
        let subject = cranos_runtime::host_desktop::CatalogItem::format_binding_subject(binding);
        return crate::desktop_bridge::run_local_catalog_action("cranos.close", Some(&subject))
            .map_err(|e| format_vr_stop_err("Failed to stop VR container (", &e));
    }
    let entries = live_window::catalog();
    let sys_cfg = crate::system_config::snapshot();
    let preferred = sys_cfg.preferred_vr_entry(&entries);
    if let Some((_, binding)) =
        cranos_runtime::host_desktop::CatalogItem::running_vr_container(&local, &entries, preferred)
    {
        let subject = cranos_runtime::host_desktop::CatalogItem::format_binding_subject(binding);
        return crate::desktop_bridge::run_local_catalog_action("cranos.close", Some(&subject))
            .map_err(|e| format_vr_stop_err("Failed to stop VR container (", &e));
    }
    Ok(String::from("No VR container is running."))
}

/// Returns `(steam_configured, steam_running)` for `cranvr_host_core::app_model::AppModel`.
pub fn steam_container_status() -> (bool, bool) {
    let entries = live_window::catalog();
    let sys_cfg = crate::system_config::snapshot();
    let preferred = sys_cfg.preferred_vr_entry(&entries);
    let configured = preferred.is_some();
    let local = crate::desktop_bridge::local_catalog();
    let running = cranos_runtime::host_desktop::CatalogItem::running_vr_container(
        &local, &entries, preferred,
    )
    .is_some();
    (configured, running)
}

/// Clears any staged direct-launch env file so plain Steam UI opens normally when desired.
pub fn clear_staged_launch() {
    let _ = fat32::save(VR_LAUNCH_ESP_PATH, b"");
}
