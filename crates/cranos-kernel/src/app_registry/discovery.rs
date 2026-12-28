use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_config_bridge_hotpath::is_ignored_program_files_dir;
use cranos_runtime::app_model::{AppBackend, AppRecord, AppSource, ContainerTarget, sanitize_id};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    extract_steam_acf_fields_into, native_builtin_app_id,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{
    parse_steam_manifest_app_id, pick_best_program_files_exe, pick_best_steam_exe,
    probe_windows_vm_images, push_unique_str,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::{CopyInlineList, str_equals_joined2};
use cranos_runtime::system_config::BuiltinBootApp;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_friendly_program_label_into, write_joined2_into, write_ntfs_subpath_into,
    write_prefixed_str_into, write_steam_game_dir_into, write_suffixed_str_into,
};

use crate::{ext4, live_window, ntfs, system_config};

use super::windows::{has_ovmf_firmware, is_readable};

/// What the disks have for the list of programs.
#[derive(Clone, Debug)]
pub struct Found {
    pub(super) images: Vec<ext4::DiscoveredContainerImage>,
    pub(super) installed: Vec<ext4::DiscoveredContainerImage>,
    pub(super) windows_apps: Vec<AppRecord>,
    pub(super) windows_images: Vec<String>,
    pub(super) has_firmware: bool,
}

impl Found {
    pub fn all_images(&self) -> Vec<ext4::DiscoveredContainerImage> {
        let mut out = Vec::with_capacity(self.images.len() + self.installed.len());
        out.extend_from_slice(&self.images);
        out.extend_from_slice(&self.installed);
        out
    }
}

pub(super) fn native_apps() -> Vec<AppRecord> {
    const BUILTINS: [BuiltinBootApp; 10] = [
        BuiltinBootApp::Chat,
        BuiltinBootApp::Files,
        BuiltinBootApp::Web,
        BuiltinBootApp::Models,
        BuiltinBootApp::CranVr,
        BuiltinBootApp::Kiwix,
        BuiltinBootApp::Triage,
        BuiltinBootApp::Terminal,
        BuiltinBootApp::Editor,
        BuiltinBootApp::ComposeApp,
    ];
    let embedded = crate::embedded_apps::registered();
    let mut out = Vec::with_capacity(BUILTINS.len() + embedded.len());
    for app in BUILTINS {
        out.push(AppRecord {
            id: String::from(native_builtin_app_id(app)),
            label: String::from(app.name()),
            source: AppSource::Native,
            command: String::from(app.id()),
            backend: AppBackend::Native,
            container_target: ContainerTarget::Dedicated,
            steam_app_id: None,
            library_root: None,
        });
    }
    for app in embedded {
        let mut id = String::with_capacity(7 + app.id.len());
        write_prefixed_str_into(&mut id, "native_", app.id);
        if !out.iter().any(|existing| existing.id == id) {
            out.push(AppRecord {
                id,
                label: String::from(app.label),
                source: AppSource::Native,
                command: String::from(app.id),
                backend: AppBackend::Native,
                container_target: ContainerTarget::Dedicated,
                steam_app_id: None,
                library_root: None,
            });
        }
    }
    out
}

// The name in the desktop entry of the program. A program without an entry shows its own name.
pub(super) fn program_label(names: &[(String, String)], program: &str) -> String {
    if let Some((_, name)) = names.iter().find(|(of, _)| of == program) {
        return name.clone();
    }
    let mut out = String::with_capacity(program.len().max(3));
    write_friendly_program_label_into(&mut out, program);
    out
}

pub(super) fn is_legacy_unconfigured_image(image: &str) -> bool {
    matches!(image, "desktop" | "vrprobe" | "vrquest" | "vrsteam")
        || image.starts_with("vrbs")
        || image.starts_with("vrgame")
        || image.starts_with("backup")
}

pub(super) fn is_internal_container_program(prog: &str) -> bool {
    cranos_runtime::app_model::is_own_tool(prog)
        || crate::embedded_apps::registered()
            .iter()
            .any(|app| app.id.eq_ignore_ascii_case(prog))
}

fn discover_windows_apps() -> Vec<AppRecord> {
    let mut apps: Vec<AppRecord> = Vec::with_capacity(16);
    let mut path_buf = String::with_capacity(128);

    // 1. Scan all Windows Steam libraries across mounted NTFS volumes (VR + flat games).
    let vol_count = ntfs::volume_count().min(4);
    let mut lib_roots: Vec<String> = Vec::with_capacity(vol_count * 5 + 4);
    for entry in live_window::catalog().iter() {
        for m in &entry.mounts {
            let p = m.host_path.trim_end_matches('/');
            if p.starts_with("/ntfs") {
                push_unique_str(&mut lib_roots, p);
            }
        }
    }
    for vol in 0..vol_count {
        for suffix in [
            "steamwin",
            "SteamLibrary",
            "Steam",
            "Program Files (x86)/Steam",
            "Games/SteamLibrary",
        ] {
            write_ntfs_subpath_into(&mut path_buf, vol, suffix);
            push_unique_str(&mut lib_roots, &path_buf);
        }
    }

    let mut steamapps = String::with_capacity(96);
    let mut game_dir = String::with_capacity(128);
    let mut manifest_name = String::with_capacity(64);
    let mut install_dir = String::with_capacity(64);
    for root in &lib_roots {
        write_suffixed_str_into(&mut steamapps, root, "/steamapps");
        let Ok(files) = ntfs::list_dir(&steamapps) else {
            continue;
        };
        for ent in files {
            if ent.is_dir {
                continue;
            }
            let Some(app_id) = parse_steam_manifest_app_id(&ent.name) else {
                continue;
            };
            if apps
                .iter()
                .any(|a| a.steam_app_id.as_deref() == Some(app_id))
            {
                continue;
            }
            write_joined2_into(&mut path_buf, &steamapps, "/", &ent.name);
            let Ok((bytes, _)) = ntfs::read_file_all(&path_buf, 64 * 1024) else {
                continue;
            };
            if !extract_steam_acf_fields_into(&bytes, &mut manifest_name, &mut install_dir) {
                continue;
            }
            write_steam_game_dir_into(&mut game_dir, root, &install_dir);
            let Ok(gfiles) = ntfs::list_dir(&game_dir) else {
                continue;
            };
            let best_exe = pick_best_steam_exe(
                gfiles.iter().map(|gf| (gf.name.as_str(), gf.is_dir)),
                &install_dir,
            );
            let exe_path = match best_exe {
                Some(exe) => {
                    let mut out = String::with_capacity(game_dir.len() + 1 + exe.len());
                    write_joined2_into(&mut out, &game_dir, "/", exe);
                    out
                }
                None => game_dir.clone(),
            };
            write_prefixed_str_into(&mut path_buf, "win_steam_", app_id);
            apps.push(AppRecord {
                id: sanitize_id(&path_buf),
                label: manifest_name.clone(),
                source: AppSource::Windows,
                command: exe_path,
                backend: AppBackend::LinuxWine,
                container_target: ContainerTarget::AnyShared,
                steam_app_id: Some(String::from(app_id)),
                library_root: Some(root.clone()),
            });
            if apps.len() >= 48 {
                break;
            }
        }
    }

    // 2. Scan top-level Windows desktop applications in Program Files (1 level deep).
    let mut base = String::with_capacity(48);
    let mut app_dir = String::with_capacity(128);
    for vol in 0..vol_count {
        for pf in ["Program Files", "Program Files (x86)"] {
            write_ntfs_subpath_into(&mut base, vol, pf);
            let Ok(dirs) = ntfs::list_dir(&base) else {
                continue;
            };
            for dir in dirs.into_iter().filter(|d| d.is_dir).take(32) {
                if is_ignored_program_files_dir(&dir.name) {
                    continue;
                }
                write_joined2_into(&mut app_dir, &base, "/", &dir.name);
                let Ok(items) = ntfs::list_dir(&app_dir) else {
                    continue;
                };
                if let Some(exe) = pick_best_program_files_exe(
                    items.iter().map(|it| (it.name.as_str(), it.is_dir)),
                    &dir.name,
                ) {
                    if apps
                        .iter()
                        .any(|a| str_equals_joined2(&a.command, &app_dir, "/", exe))
                    {
                        continue;
                    }
                    let mut full = String::with_capacity(app_dir.len() + 1 + exe.len());
                    write_joined2_into(&mut full, &app_dir, "/", exe);
                    write_prefixed_str_into(&mut path_buf, "win_app_", &dir.name);
                    apps.push(AppRecord {
                        id: sanitize_id(&path_buf),
                        label: dir.name,
                        source: AppSource::Windows,
                        command: full,
                        backend: AppBackend::LinuxWine,
                        container_target: ContainerTarget::AnyShared,
                        steam_app_id: None,
                        library_root: Some(app_dir.clone()),
                    });
                    if apps.len() >= 64 {
                        return apps;
                    }
                }
            }
        }
    }

    apps
}

/// Reads the disks for the list of programs. It changes nothing, so it can run as a background look.
pub fn find() -> Found {
    let images = ext4::discover_container_images();
    let catalog = live_window::catalog();
    let mut installed_names = CopyInlineList::<&str, 16>::new("");
    for entry in catalog.iter() {
        let img = entry.image();
        if images.iter().all(|found| found.image != img) && !installed_names.contains(&img) {
            installed_names.push(img);
        }
    }
    installed_names.sort_unstable();
    let mut installed = Vec::with_capacity(installed_names.len());
    for &name in installed_names.as_slice() {
        if let Ok(Some(info)) = ext4::inspect_installed_image(name) {
            installed.push(info);
        }
    }
    let cfg = system_config::snapshot();
    let mut windows_images = Vec::new();
    probe_windows_vm_images(&cfg.profiles, is_readable, &mut windows_images);
    Found {
        images,
        installed,
        windows_apps: discover_windows_apps(),
        windows_images,
        has_firmware: has_ovmf_firmware(),
    }
}
