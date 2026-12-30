use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::installer::{BuilderCapabilities, InstallStage};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackageSource {
    Official,
    Aur,
}

impl PackageSource {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Official => "official",
            Self::Aur => "aur",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Official => "Arch",
            Self::Aur => "AUR",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "official" | "arch" | "core" | "extra" | "multilib" => Some(Self::Official),
            "aur" => Some(Self::Aur),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageSearchHit {
    pub name: String,
    pub version: String,
    pub repo: String,
    pub source: PackageSource,
    pub description: String,
    pub votes: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallOptions {
    pub package: String,
    pub source: PackageSource,
    /// `None` creates a new isolated container image; `Some(profile_id)` installs into an
    /// existing user-selected container profile without hardcoding any specific app.
    pub target_container: Option<String>,
    pub web: bool,
    pub gpu: bool,
    pub audio: bool,
    pub persistent_home: bool,
    pub auto_clipboard: bool,
}

impl Default for InstallOptions {
    fn default() -> Self {
        Self {
            package: String::new(),
            source: PackageSource::Official,
            target_container: None,
            web: true,
            gpu: true,
            audio: true,
            persistent_home: true,
            auto_clipboard: false,
        }
    }
}

/// Live progress snapshot of an in-flight (or cancelling / publishing) install.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActiveInstallSnapshot {
    pub job_id: u64,
    pub package: String,
    pub stage: InstallStage,
    pub item_count: u16,
    pub elapsed_secs: u64,
    pub can_cancel: bool,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InstallerSnapshot {
    pub query: String,
    pub searching: bool,
    pub status: String,
    pub error: Option<String>,
    pub results: Vec<PackageSearchHit>,
    pub selected_pkg: Option<String>,
    pub target_container: Option<String>,
    /// The page shows [`crate::app_installer::target_question`].
    pub asks_target: bool,
    pub web: bool,
    pub gpu: bool,
    pub audio: bool,
    pub persistent_home: bool,
    pub auto_clipboard: bool,
    pub installing: Option<String>,
    pub builder_available: bool,
    pub builder_notice: Option<String>,
    pub builder_caps: BuilderCapabilities,
    pub home_notice: Option<String>,
    pub install_block_reason: Option<String>,
    pub active_install: Option<ActiveInstallSnapshot>,
}
