//! The switch "Keep memory after a close" of a program.
//!
//! CranOS keeps the memory of a closed program in the RAM and on the disk, so the next start continues
//! it. The memory of a password manager holds open passwords. Its switch is off from the start.
use alloc::{string::String, vec::Vec};
use sha2::{Digest, Sha256};

/// The base names of packages and programs with passwords of a person. [`by_default`] ignores the
/// variant at the end of a name.
const PASSWORD_MANAGERS: [&str; 30] = [
    "1password",
    "authpass",
    "bitwarden",
    "buttercup",
    "enpass",
    "gopass",
    "gopass-ui",
    "keepass",
    "keepassc",
    "keepassx",
    "keepassx2",
    "keepassxc",
    "keeper-password-manager",
    "keepsecret",
    "keeweb",
    "kwalletmanager",
    "kwalletmanager5",
    "nordpass",
    "onekeepass",
    "pass",
    "password-gorilla",
    "passwordsafe",
    "proton-pass",
    "qtpass",
    "rbw",
    "revelation",
    "ripasso",
    "rofi-rbw",
    "seahorse",
    "secrets",
];

const VARIANTS: [&str; 10] =
    ["-bin", "-git", "-beta", "-nightly", "-stable", "-appimage", "-electron", "-x11", "-desktop", "-cli"];

fn is_password_manager(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    let mut base = name.as_str();
    loop {
        if PASSWORD_MANAGERS.contains(&base) {
            return true;
        }
        match VARIANTS.iter().find_map(|end| base.strip_suffix(end)) {
            Some(shorter) => base = shorter,
            None => return false,
        }
    }
}

/// The switch of a program when the catalog does not name it.
pub fn by_default(image: &str, program: &str) -> bool {
    let package = image.strip_prefix("pkg_").or_else(|| image.strip_prefix("pkg2_")).unwrap_or(image);
    !is_password_manager(package) && !is_password_manager(program)
}

/// The image and the program of a copy. The rest of its name has the graphics and the home.
fn program_of(copy: &str) -> &str {
    copy.split(['+', '~']).next().unwrap_or(copy)
}

/// What the catalog says about the copies of closed programs. A copy has the name from
/// [`crate::vm_snapshot::app_slot`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rules {
    rows: Vec<(String, bool)>,
    /// False when CranOS cannot read the catalog. The person could have switched a copy on, so CranOS
    /// then uses no copy of a password manager and destroys none.
    is_known: bool,
}

impl Rules {
    pub const fn unknown() -> Self {
        Self { rows: Vec::new(), is_known: false }
    }

    /// Takes the name of the copy and the switch of each program in the catalog.
    pub fn new(rows: Vec<(String, bool)>) -> Self {
        Self { rows, is_known: true }
    }

    /// Returns false for a copy that CranOS must neither make nor use.
    pub fn allows(&self, copy: &str) -> bool {
        // A template has no home and no data of a program.
        if copy.starts_with("base:") {
            return true;
        }
        if let Some((_, keeps)) = self.rows.iter().find(|(name, _)| name == copy) {
            return *keeps;
        }
        // The program had this copy with other graphics or another home.
        let program = program_of(copy);
        let mut same = self.rows.iter().filter(|(name, _)| program_of(name) == program).peekable();
        if same.peek().is_some() {
            return same.all(|(_, keeps)| *keeps);
        }
        program.split_once('/').is_none_or(|(image, program)| by_default(image, program))
    }

    /// Returns true for a copy on the disk that CranOS overwrites.
    pub fn destroys(&self, copy: &str) -> bool {
        self.is_known && !self.allows(copy)
    }

    /// The marks of the programs with the switch off.
    pub fn off(&self) -> Vec<u64> {
        self.rows.iter().filter(|(_, keeps)| !keeps).map(|(name, _)| mark(name)).collect()
    }
}

/// The index of the store has a short mark for each program without copies.
pub fn mark(copy: &str) -> u64 {
    let hash = Sha256::digest(copy.as_bytes());
    hash.first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_password_manager_keeps_no_memory() {
        for (image, program) in [
            ("pkg_keepassxc", "org-keepassxc-KeePassXC"),
            ("pkg_keepassxc-git", "keepassxc"),
            ("pkg_bitwarden", "bitwarden"),
            ("pkg_bitwarden-cli", "bw"),
            ("pkg_1password-beta", "onepass"),
            ("pkg_enpass-x11-bin", "launcher"),
            ("pkg_proton-pass-bin", "app"),
            ("pkg_keeweb-desktop-bin", "app"),
            ("apps", "KeePassXC"),
            ("pkg_firefox", "keepassxc"),
        ] {
            assert!(!by_default(image, program), "{image} {program}");
        }
        for (image, program) in [
            ("pkg_firefox", "firefox"),
            ("pkg_compass", "compass"),
            ("pkg_mongodb-compass", "mongodb-compass"),
            ("pkg_passthrough", "passthrough"),
            ("pkg_secretsanta", "santa"),
            ("pkg_bin", "bin"),
            ("pkg_-bin", "-git"),
            ("desktop", "gimp"),
        ] {
            assert!(by_default(image, program), "{image} {program}");
        }
    }

    #[test]
    fn the_rules_cover_each_copy_of_a_program() {
        let rows = [
            ("pkg_keepassxc/keepassxc+venus~00", false),
            ("pkg_notes/notes+venus~01", true),
            ("pkg_bitwarden/bitwarden~02", true),
            // The same program with two homes. One of them keeps its memory.
            ("pkg_mail/mail+venus~03", true),
            ("pkg_mail/mail~04", false),
        ];
        let rules = Rules::new(rows.map(|(name, keeps)| (name.into(), keeps)).into());
        for (copy, allowed) in [
            ("pkg_keepassxc/keepassxc+venus~00", false),
            // Copies from other settings of the same program.
            ("pkg_keepassxc/keepassxc", false),
            ("pkg_keepassxc/keepassxc~77", false),
            ("pkg_notes/notes+venus~01", true),
            ("pkg_notes/notes", true),
            // The person switched the copy of this password manager on.
            ("pkg_bitwarden/bitwarden~02", true),
            ("pkg_bitwarden/bitwarden+venus", true),
            ("pkg_mail/mail+venus~03", true),
            ("pkg_mail/mail~04", false),
            ("pkg_mail/mail~99", false),
            // The catalog has no such program.
            ("pkg_enpass/enpass~05", false),
            ("pkg_gimp/gimp~06", true),
            ("base:pkg_keepassxc", true),
            ("nonsense", true),
        ] {
            assert_eq!(rules.allows(copy), allowed, "{copy}");
            assert_eq!(rules.destroys(copy), !allowed, "{copy}");
        }
        assert_eq!(rules.off(), [mark("pkg_keepassxc/keepassxc+venus~00"), mark("pkg_mail/mail~04")]);
        assert_ne!(rules.off()[0], rules.off()[1]);
    }

    #[test]
    fn an_unreadable_catalog_destroys_nothing() {
        let rules = Rules::unknown();
        assert!(!rules.allows("pkg_bitwarden/bitwarden~02"));
        assert!(!rules.destroys("pkg_bitwarden/bitwarden~02"));
        assert!(rules.allows("pkg_gimp/gimp"));
        assert_eq!(rules.off(), []);
    }
}
