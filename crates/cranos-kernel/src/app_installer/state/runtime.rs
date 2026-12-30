use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::app_model::ContainerProfile;
use cranos_runtime::installer::{BuilderCapabilities, InstallLifecycle, StorageWait, TargetChoice};
use cranos_runtime::net_tasks::DesktopSearchState;

use crate::app_installer::http::Found;
use crate::net::HttpClient;
use crate::read_later::Look;
use crate::svm_mmio::ImageReplacement;
use crate::sync::SpinMutex;

use super::model::{InstallOptions, PackageSearchHit, PackageSource};
use super::plan::Plan;

pub(in crate::app_installer) const BUILDER_NAMES_MARKER: &str = "cran-install-names-v1";
pub(in crate::app_installer) const BUILDER_LIST_MARKER: &str = "cran-install-list-v1";
pub(in crate::app_installer) const BUILDER_AUR_MARKER: &str = "cran-install-aur-v1";
pub(in crate::app_installer) const PACKAGE_LIST: &str = "cran-packages-v1";
pub(in crate::app_installer) const MAX_LEFT_FILES: usize = 4096;

pub(in crate::app_installer) type Catalog = Arc<[cranos_runtime::linux_app::Entry]>;

#[derive(Clone, PartialEq, Eq)]
pub(in crate::app_installer) struct BuilderProbeKey {
    pub(in crate::app_installer) catalog: Catalog,
    pub(in crate::app_installer) storage_ready: bool,
    pub(in crate::app_installer) guests_stay_in_folder: bool,
    pub(in crate::app_installer) probe_epoch: u64,
}

#[derive(Clone, PartialEq, Eq)]
pub(in crate::app_installer) struct TargetProbeKey {
    pub(in crate::app_installer) image: String,
    pub(in crate::app_installer) has_explicit_target: bool,
    pub(in crate::app_installer) storage_ready: bool,
    pub(in crate::app_installer) catalog: Catalog,
    pub(in crate::app_installer) probe_epoch: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::app_installer) struct TargetProbeResult {
    pub(in crate::app_installer) has_aur: bool,
    pub(in crate::app_installer) not_installer_built: bool,
    pub(in crate::app_installer) missing_target_disk: bool,
}

#[derive(Default)]
pub(in crate::app_installer) struct Wanted {
    pub(in crate::app_installer) builder: Option<BuilderProbeKey>,
    pub(in crate::app_installer) target: Option<TargetProbeKey>,
}

pub(in crate::app_installer) struct Probed {
    pub(in crate::app_installer) builder: Option<(BuilderProbeKey, BuilderCapabilities)>,
    pub(in crate::app_installer) target: Option<(TargetProbeKey, TargetProbeResult)>,
}

pub(in crate::app_installer) static LOOK: SpinMutex<Look<Probed>> = SpinMutex::new(Look::new());

pub(in crate::app_installer) struct InstallerState {
    pub(in crate::app_installer) search: DesktopSearchState<PackageSearchHit, PackageSource>,
    pub(in crate::app_installer) target: TargetChoice,
    pub(in crate::app_installer) web: bool,
    pub(in crate::app_installer) gpu: bool,
    pub(in crate::app_installer) audio: bool,
    pub(in crate::app_installer) persistent_home: bool,
    pub(in crate::app_installer) auto_clipboard: bool,
    pub(in crate::app_installer) lifecycle: InstallLifecycle<Arc<ActiveInstall>>,
    pub(in crate::app_installer) storage_wait: Option<StorageWait<InstallOptions>>,
    pub(in crate::app_installer) reads: Option<Reads>,
    pub(in crate::app_installer) status_clients: Vec<(HttpClient, Option<Found>)>,
    pub(in crate::app_installer) probe_epoch: u64,
    pub(in crate::app_installer) builder_cache: Option<(BuilderProbeKey, BuilderCapabilities)>,
    pub(in crate::app_installer) target_cache: Option<(TargetProbeKey, TargetProbeResult)>,
    pub(in crate::app_installer) wanted: Wanted,
    pub(in crate::app_installer) last_ui_tick: (u64, u8, u16, u64),
}

impl InstallerState {
    pub(in crate::app_installer) fn package_selected(&mut self) {
        let aur = matches!(self.search.selected, Some((_, PackageSource::Aur)));
        self.target.package_selected(aur);
    }
}

pub(in crate::app_installer) struct Reads {
    pub(in crate::app_installer) job_id: u64,
    pub(in crate::app_installer) package: String,
    pub(in crate::app_installer) started_ns: u64,
    pub(in crate::app_installer) client: Option<HttpClient>,
}

pub(in crate::app_installer) struct Images {
    pub(in crate::app_installer) builder: cranos_runtime::linux_app::Entry,
    pub(in crate::app_installer) packages: Option<String>,
    pub(in crate::app_installer) aur: bool,
    pub(in crate::app_installer) without_gpu: bool,
}

pub(in crate::app_installer) struct ReadOutcome {
    pub(in crate::app_installer) opts: InstallOptions,
    pub(in crate::app_installer) plan: Plan,
    pub(in crate::app_installer) images: Result<Images, String>,
}

pub(in crate::app_installer) enum Done {
    Read(Box<ReadOutcome>),
    Ended {
        job_id: u64,
        message: String,
        error: Option<String>,
    },
}

pub(in crate::app_installer) static WORK: SpinMutex<Look<Done>> = SpinMutex::new(Look::new());
pub(in crate::app_installer) static INSTALL_ACTIVE: AtomicBool = AtomicBool::new(false);
pub(in crate::app_installer) static INSTALL_POLL_PENDING: AtomicBool = AtomicBool::new(false);

pub(in crate::app_installer) struct ActiveInstall {
    pub(in crate::app_installer) opts: InstallOptions,
    pub(in crate::app_installer) out_vol: String,
    pub(in crate::app_installer) image: String,
    pub(in crate::app_installer) target: Option<ContainerProfile>,
    pub(in crate::app_installer) replaces: ImageReplacement,
    pub(in crate::app_installer) without_gpu: bool,
    pub(in crate::app_installer) session_id: u64,
}

pub(in crate::app_installer) static STATE: SpinMutex<InstallerState> =
    SpinMutex::new(InstallerState {
        search: DesktopSearchState::new(),
        target: TargetChoice::new(),
        web: true,
        gpu: true,
        audio: true,
        persistent_home: true,
        auto_clipboard: false,
        lifecycle: InstallLifecycle::new(),
        storage_wait: None,
        reads: None,
        status_clients: Vec::new(),
        probe_epoch: 1,
        builder_cache: None,
        target_cache: None,
        wanted: Wanted {
            builder: None,
            target: None,
        },
        last_ui_tick: (0, 0, 0, 0),
    });

pub(in crate::app_installer) fn sync_install_flags(st: &InstallerState) {
    let active = st.lifecycle.active().is_some() || st.storage_wait.is_some() || st.reads.is_some();
    INSTALL_ACTIVE.store(active, Ordering::Release);
    if active || st.last_ui_tick != (0, 0, 0, 0) {
        INSTALL_POLL_PENDING.store(true, Ordering::Release);
    }
}

/// Cheap enough for each pass of the desktop. [`crate::app_installer::snapshot`] looks for the image of the package builder.
pub fn is_installing() -> bool {
    INSTALL_ACTIVE.load(Ordering::Acquire)
}
