use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::app_config_bridge_hotpath::write_target_note_into;
use cranos_runtime::app_model::ContainerProfile;
use cranos_runtime::home_volume::HomeVolumePlan;
use cranos_runtime::installer::{
    BuilderCapabilities, BuilderPresence, InstallStage, aur_question, package_list_has_aur,
};
use cranos_runtime::linux_app::{package_image, plan_install};
use cranos_runtime::ui_apps_drvhost_hotpath::write_wrapped_str_into;

use crate::read_later::read_later;
use crate::svm_mmio::GuestDiskFile;
use crate::ui::UiShared;
use crate::{ext4, live_window};

use super::http::answer_status_clients;
use super::state::{
    ActiveInstallSnapshot, BUILDER_AUR_MARKER, BUILDER_LIST_MARKER, BUILDER_NAMES_MARKER,
    BuilderProbeKey, Catalog, FEATURED_SPECS, InstallerSnapshot, LOOK, PACKAGE_LIST,
    PackageSearchHit, PackageSource, Probed, STATE, TargetProbeKey, TargetProbeResult, WORK,
    Wanted, featured_packages, home_volume_plan, preferred_native_home_vol,
};

pub fn rescan_builder() {
    let mut st = STATE.lock();
    st.probe_epoch = st.probe_epoch.wrapping_add(1).max(1);
    st.builder_cache = None;
    st.target_cache = None;
}

pub(super) fn default_autodiscovered_builder_entry() -> Option<cranos_runtime::linux_app::Entry> {
    cranos_runtime::linux_app::parse(
        b"pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n",
    )
    .ok()?
    .pop()
}

pub(super) fn probe_builder_capabilities_uncached(
    catalog: &[cranos_runtime::linux_app::Entry],
    storage_ready: bool,
    guests_stay_in_folder: bool,
) -> BuilderCapabilities {
    let catalog_entry = catalog
        .iter()
        .find(|e| e.image() == "pkgbuilder" || e.program() == "pkgbuilder");
    let (disk, auto_discovered, from_catalog) = match catalog_entry {
        Some(entry) => (entry.disk(), false, true),
        None => (String::from("vol0:/cranos/pkgbuilder.img"), true, false),
    };
    if GuestDiskFile::open(&disk).is_err() {
        return BuilderCapabilities {
            presence: if from_catalog {
                BuilderPresence::CatalogMissingDisk
            } else {
                BuilderPresence::Missing
            },
            auto_discovered: false,
            storage_ready,
            guests_stay_in_folder,
            disk_path: from_catalog.then_some(disk),
            ..BuilderCapabilities::default()
        };
    }
    BuilderCapabilities {
        presence: BuilderPresence::Ready,
        auto_discovered,
        supports_names: ext4::container_image_has_root_file(&disk, BUILDER_NAMES_MARKER),
        supports_list: ext4::container_image_has_root_file(&disk, BUILDER_LIST_MARKER),
        supports_aur: ext4::container_image_has_root_file(&disk, BUILDER_AUR_MARKER),
        supports_venus: ext4::container_image_has_root_file(&disk, "venus"),
        storage_ready,
        guests_stay_in_folder,
        disk_path: Some(disk),
    }
}

fn cached_builder_capabilities(catalog: &Catalog) -> (BuilderCapabilities, u64) {
    let storage_ready = crate::storage_bridge::is_service_ready();
    let guests_stay_in_folder = crate::storage_bridge::guests_stay_in_folder();
    let mut st = STATE.lock();
    let probe_epoch = st.probe_epoch;
    if let Some((_, caps)) = st.builder_cache.as_ref().filter(|(known, _)| {
        known.storage_ready == storage_ready
            && known.guests_stay_in_folder == guests_stay_in_folder
            && known.probe_epoch == probe_epoch
            && known.catalog == *catalog
    }) {
        return (caps.clone(), probe_epoch);
    }
    st.wanted.builder = Some(BuilderProbeKey {
        catalog: Arc::clone(catalog),
        storage_ready,
        guests_stay_in_folder,
        probe_epoch,
    });
    (
        BuilderCapabilities {
            presence: BuilderPresence::Unknown,
            ..Default::default()
        },
        probe_epoch,
    )
}

impl Wanted {
    pub(super) fn is_empty(&self) -> bool {
        self.builder.is_none() && self.target.is_none()
    }
}

fn probe_builder(key: &BuilderProbeKey) -> BuilderCapabilities {
    probe_builder_capabilities_uncached(&key.catalog, key.storage_ready, key.guests_stay_in_folder)
}

fn show(probed: Probed) {
    let mut st = STATE.lock();
    st.builder_cache = probed.builder.or(st.builder_cache.take());
    st.target_cache = probed.target.or(st.target_cache.take());
}

/// Looks at the images that the page asked for. Returns `true` while it looks.
pub fn poll(shared: &Rc<RefCell<UiShared>>) -> bool {
    let mut look = LOOK.lock();
    if let Some(probed) = look.poll() {
        show(probed);
        shared.borrow_mut().notify();
    }
    if !look.is_running() {
        answer_status_clients();
        let Wanted { builder, target } = core::mem::take(&mut STATE.lock().wanted);
        if builder.is_none() && target.is_none() {
            return WORK.lock().is_running();
        }
        look.start(async move {
            let mut probed = Probed {
                builder: None,
                target: None,
            };
            if let Some(key) = builder {
                let caps = read_later(|| probe_builder(&key)).await;
                probed.builder = Some((key, caps));
            }
            if let Some(key) = target {
                let result = read_later(|| probe_target(&key)).await;
                probed.target = Some((key, result));
            }
            probed
        });
    }
    true
}

fn cached_target_probe(
    image: &str,
    in_use: bool,
    has_explicit_target: bool,
    catalog: &Catalog,
    probe_epoch: u64,
) -> Option<TargetProbeResult> {
    if !in_use {
        return Some(TargetProbeResult::default());
    }
    let storage_ready = crate::storage_bridge::is_service_ready();
    let mut st = STATE.lock();
    if let Some((_, result)) = st.target_cache.as_ref().filter(|(known, _)| {
        known.image == image
            && known.has_explicit_target == has_explicit_target
            && known.storage_ready == storage_ready
            && known.probe_epoch == probe_epoch
            && known.catalog == *catalog
    }) {
        return Some(*result);
    }
    st.wanted.target = Some(TargetProbeKey {
        image: String::from(image),
        has_explicit_target,
        storage_ready,
        catalog: Arc::clone(catalog),
        probe_epoch,
    });
    None
}

fn probe_target(key: &TargetProbeKey) -> TargetProbeResult {
    let out_vol = preferred_native_home_vol();
    let disk = cranos_runtime::linux_app::image_disk(&key.image);
    match GuestDiskFile::open(&disk) {
        Ok(file) if file.service_volume() == Some(&*out_vol) => {
            let has_aur = ext4::read_container_root_file(&disk, PACKAGE_LIST)
                .ok()
                .flatten()
                .is_some_and(|list| package_list_has_aur(&list));
            TargetProbeResult {
                has_aur,
                ..TargetProbeResult::default()
            }
        }
        Ok(_) => TargetProbeResult {
            not_installer_built: true,
            ..TargetProbeResult::default()
        },
        // Installer-built images live under storage-service (`/cranos/images/`); before the
        // storage service starts we cannot distinguish absent from unmounted yet.
        Err(_) => TargetProbeResult {
            missing_target_disk: key.has_explicit_target && key.storage_ready,
            ..TargetProbeResult::default()
        },
    }
}

fn compute_install_block_reason(
    builder_caps: &BuilderCapabilities,
    home_plan: &HomeVolumePlan,
    persistent_home: bool,
    selected: Option<&(String, PackageSource)>,
    target_container: Option<&str>,
    catalog: &Catalog,
    probe_epoch: u64,
) -> Option<String> {
    let (pkg, source) = selected?;
    let target = match target_container {
        Some(wanted) => match crate::app_registry::install_target_profile(wanted) {
            Ok(profile) => {
                if let Err(reason) = profile.check_can_add_app() {
                    return Some(reason);
                }
                Some(profile)
            }
            Err(reason) => return Some(reason),
        },
        None => None,
    };
    let image = target
        .as_ref()
        .map_or_else(|| package_image(pkg), |t| t.image.clone());
    let in_use = target.is_some()
        || plan_install(catalog, &image, None).is_ok_and(|used| !used.programs.is_empty());
    let Some(probe) = cached_target_probe(&image, in_use, target.is_some(), catalog, probe_epoch)
    else {
        let mut msg = String::with_capacity(18 + image.len());
        write_wrapped_str_into(&mut msg, "CranOS reads ", &image, ".img.");
        return Some(msg);
    };
    if probe.not_installer_built {
        let mut msg = String::with_capacity(64 + image.len());
        write_wrapped_str_into(
            &mut msg,
            "The installer did not build ",
            &image,
            ".img. Add the package on a host.",
        );
        return Some(msg);
    }
    if probe.missing_target_disk {
        let mut msg = String::with_capacity(44 + image.len());
        write_wrapped_str_into(
            &mut msg,
            "Container image ",
            &image,
            ".img was not found on disk.",
        );
        return Some(msg);
    }
    if let Some(reason) = builder_caps.block_reason(
        *source == PackageSource::Aur,
        in_use,
        probe.has_aur,
        !image.starts_with("pkg_"),
    ) {
        return Some(reason);
    }
    if (persistent_home || target.is_none()) && home_plan.preferred.is_none() {
        return Some(home_plan.unavailable_reason());
    }
    None
}

/// Returns an allocation-free empty [`InstallerSnapshot`] for non-Installer Settings tabs.
pub fn empty_snapshot() -> InstallerSnapshot {
    InstallerSnapshot {
        query: String::new(),
        searching: false,
        status: String::new(),
        error: None,
        results: Vec::new(),
        selected_pkg: None,
        target_container: None,
        asks_target: false,
        web: true,
        gpu: true,
        audio: true,
        persistent_home: true,
        auto_clipboard: false,
        installing: None,
        builder_available: false,
        builder_notice: None,
        builder_caps: BuilderCapabilities::default(),
        home_notice: None,
        install_block_reason: None,
        active_install: None,
    }
}

pub fn snapshot() -> InstallerSnapshot {
    let catalog = live_window::catalog();
    let (builder_caps, probe_epoch) = cached_builder_capabilities(&catalog);
    let home_plan = home_volume_plan();
    let now_ns = crate::cpu::now_nanos();
    let (selected, target_container, persistent_home) = {
        let st = STATE.lock();
        (
            st.search.selected.clone(),
            st.target.container().map(String::from),
            st.persistent_home,
        )
    };
    let install_block_reason = compute_install_block_reason(
        &builder_caps,
        &home_plan,
        persistent_home,
        selected.as_ref(),
        target_container.as_deref(),
        &catalog,
        probe_epoch,
    );
    let target_home_dir = target_container
        .as_deref()
        .and_then(|wanted| crate::app_registry::install_target_profile(wanted).ok())
        .and_then(|profile| profile.home_dir);
    let home_notice = if let Some(ref dir) = target_home_dir {
        home_plan.explain_home_dir(dir).or_else(|| {
            home_plan
                .preferred
                .is_none()
                .then(|| home_plan.unavailable_reason())
        })
    } else if persistent_home || home_plan.preferred.is_none() {
        home_plan.installer_notice()
    } else {
        None
    };
    let st = STATE.lock();
    let results = st.search.visible_results(featured_packages);
    let shown = |job_id, package: &String, stage: InstallStage, item_count, started_ns| {
        let elapsed_secs = now_ns.saturating_sub(started_ns) / 1_000_000_000;
        ActiveInstallSnapshot {
            job_id,
            package: package.clone(),
            stage,
            item_count,
            elapsed_secs,
            can_cancel: stage.can_cancel(),
            description: stage.describe(package, item_count, elapsed_secs),
        }
    };
    let waits = st.storage_wait.as_ref();
    let active_install = st
        .lifecycle
        .active()
        .map(|job| {
            shown(
                job.job_id,
                &job.package,
                job.stage,
                job.item_count,
                job.started_ns,
            )
        })
        .or_else(|| {
            waits.map(|w| {
                shown(
                    w.job_id,
                    &w.package,
                    InstallStage::StartingStorage,
                    0,
                    w.started_ns,
                )
            })
        })
        .or_else(|| {
            st.reads.as_ref().map(|r| {
                shown(
                    r.job_id,
                    &r.package,
                    InstallStage::Starting,
                    0,
                    r.started_ns,
                )
            })
        });
    InstallerSnapshot {
        query: st.search.query.clone(),
        searching: st.search.searching,
        status: st.search.status.clone(),
        error: st.search.error.clone(),
        results,
        selected_pkg: selected.map(|(name, _)| name),
        target_container,
        asks_target: st.target.asks(),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
        installing: active_install.as_ref().map(|a| a.package.clone()),
        builder_available: builder_caps.is_ready(),
        builder_notice: builder_caps.readiness_notice(),
        builder_caps,
        home_notice,
        install_block_reason,
        active_install,
    }
}

pub fn select_package(name: &str, source: PackageSource) {
    let mut st = STATE.lock();
    if st.search.results.is_empty() && st.search.query.is_empty() {
        let Some(spec) = FEATURED_SPECS
            .iter()
            .find(|s| s.name == name && s.source == source)
        else {
            return;
        };
        let single = [PackageSearchHit {
            name: String::from(spec.name),
            version: String::new(),
            repo: String::new(),
            source: spec.source,
            description: String::new(),
            votes: 0,
        }];
        if st.search.select_ref(name, source, &single, |h, n, s| {
            h.name == n && h.source == s
        }) {
            st.package_selected();
        }
        return;
    }
    if st
        .search
        .select_ref(name, source, &[], |h, n, s| h.name == n && h.source == s)
    {
        st.package_selected();
    }
}

/// Tells the user what an install into `target` changes.
pub fn target_note(target: &ContainerProfile, profiles: &[ContainerProfile]) -> String {
    let is_aur = STATE
        .lock()
        .search
        .selected
        .as_ref()
        .is_some_and(|(_, src)| *src == PackageSource::Aur);
    let others = profiles
        .iter()
        .filter(|p| p.image == target.image && p.id != target.id)
        .map(|p| p.label.as_str());
    let mut note = String::with_capacity(192);
    write_target_note_into(target, others, is_aur, &mut note);
    note
}

pub fn set_target_container(profile_id: Option<String>) {
    let mut st = STATE.lock();
    st.target.choose(profile_id);
}

pub fn toggle_option(opt: &str) {
    let mut st = STATE.lock();
    match opt {
        "web" => st.web = !st.web,
        "gpu" => st.gpu = !st.gpu,
        "audio" => st.audio = !st.audio,
        "home" => st.persistent_home = !st.persistent_home,
        "clipboard" => st.auto_clipboard = !st.auto_clipboard,
        _ => {}
    }
}

/// The question about a package from the AUR that joins the container `target`.
pub fn target_question(package: &str, target: &ContainerProfile) -> String {
    let catalog = live_window::catalog();
    let mut inline = [""; 16];
    let mut n = 0usize;
    let mut spill: Option<Vec<&str>> = None;
    for entry in catalog.iter().filter(|e| e.image() == target.image) {
        let label = entry.label.as_str();
        if let Some(ref mut v) = spill {
            v.push(label);
        } else if n < inline.len() {
            inline[n] = label;
            n += 1;
        } else {
            let mut v = Vec::with_capacity(inline.len() * 2);
            v.extend_from_slice(&inline);
            v.push(label);
            spill = Some(v);
        }
    }
    let programs: &[&str] = match &spill {
        Some(v) => v.as_slice(),
        None => &inline[..n],
    };
    aur_question(package, programs, &target.label)
}
