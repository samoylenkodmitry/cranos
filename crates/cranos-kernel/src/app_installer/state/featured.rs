use alloc::string::String;
use alloc::vec::Vec;

use super::model::{PackageSearchHit, PackageSource};

pub(in crate::app_installer) struct FeaturedSpec {
    pub(in crate::app_installer) name: &'static str,
    pub(in crate::app_installer) version: &'static str,
    pub(in crate::app_installer) repo: &'static str,
    pub(in crate::app_installer) source: PackageSource,
    pub(in crate::app_installer) description: &'static str,
    pub(in crate::app_installer) votes: u32,
}

pub(in crate::app_installer) const FEATURED_SPECS: [FeaturedSpec; 8] = [
    FeaturedSpec {
        name: "keepassxc",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Cross-platform password manager (supports Chrome KeePassXC-Browser plugin in shared container)",
        votes: 0,
    },
    FeaturedSpec {
        name: "keepassxc-git",
        version: "aur",
        repo: "aur",
        source: PackageSource::Aur,
        description: "KeePassXC password manager built from AUR git",
        votes: 120,
    },
    FeaturedSpec {
        name: "firefox",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Fast, private web browser with GPU acceleration",
        votes: 0,
    },
    FeaturedSpec {
        name: "vlc",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Multi-format video and audio player",
        votes: 0,
    },
    FeaturedSpec {
        name: "gimp",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "GNU Image Manipulation Program",
        votes: 0,
    },
    FeaturedSpec {
        name: "obsidian",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Markdown knowledge base and notes",
        votes: 0,
    },
    FeaturedSpec {
        name: "libreoffice-fresh",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Full office productivity suite",
        votes: 0,
    },
    FeaturedSpec {
        name: "telegram-desktop",
        version: "extra",
        repo: "extra",
        source: PackageSource::Official,
        description: "Official Telegram messaging app",
        votes: 0,
    },
];

pub(in crate::app_installer) fn featured_packages() -> Vec<PackageSearchHit> {
    let mut out = Vec::with_capacity(FEATURED_SPECS.len());
    for spec in &FEATURED_SPECS {
        out.push(PackageSearchHit {
            name: String::from(spec.name),
            version: String::from(spec.version),
            repo: String::from(spec.repo),
            source: spec.source,
            description: String::from(spec.description),
            votes: spec.votes,
        });
    }
    out
}
