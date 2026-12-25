//! The switch "Keep programs after a close" of a container.
//!
//! CranOS keeps the memory of a closed program in the RAM and on the disk, so the next start continues
//! it. The person can switch this off for a container. The switch is on for each new one.
use alloc::{string::String, vec::Vec};
use sha2::{Digest, Sha256};

/// The name of the stored Windows in the store.
pub const WINDOWS: &str = "base:@windows";

/// The image and the program of a copy. The rest of its name has the graphics and the home.
fn program_of(copy: &str) -> &str {
    copy.split(['+', '~']).next().unwrap_or(copy)
}

/// What the catalog says about the copies of closed programs. A copy has the name from
/// [`crate::vm_snapshot::app_slot`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rules {
    rows: Vec<(String, bool)>,
    /// The systems that CranOS must not keep on the disk.
    refused: Vec<String>,
    /// See [`Self::with_mark`].
    more: Option<u64>,
}

impl Rules {
    /// Without a catalog each copy stays.
    pub const fn unknown() -> Self {
        Self { rows: Vec::new(), refused: Vec::new(), more: None }
    }

    /// Takes the names of the copies and the switch of each program in the catalog. Programs with one guest
    /// have one name for it.
    pub fn new(rows: Vec<(String, bool)>) -> Self {
        Self { rows, refused: Vec::new(), more: None }
    }

    /// Refuses the copy of a started system, for example of a Windows with the sign-in of a person.
    pub fn without_system(mut self, copy: &str) -> Self {
        self.refused.push(copy.into());
        self
    }

    /// The free blocks can have old memory until the index has this mark too.
    pub fn with_mark(mut self, mark: Option<u64>) -> Self {
        self.more = mark;
        self
    }

    /// The names from [`Self::without_system`].
    pub fn refused_systems(&self) -> &[String] {
        &self.refused
    }

    /// Returns false for a copy that CranOS must neither make nor use. CranOS overwrites it on the disk.
    pub fn allows(&self, copy: &str) -> bool {
        // A template has no home and no data of a program.
        if copy.starts_with("base:") {
            return !self.refused.iter().any(|refused| refused == copy);
        }
        if self.rows.iter().any(|(name, _)| name == copy) {
            return self.rows.iter().filter(|(name, _)| name == copy).all(|(_, keeps)| *keeps);
        }
        // The program had this copy with other graphics or another home.
        let program = program_of(copy);
        self.rows.iter().filter(|(name, _)| program_of(name) == program).all(|(_, keeps)| *keeps)
    }

    /// The marks of the programs with the switch off, behind the mark from [`Self::with_mark`].
    pub fn off(&self) -> Vec<u64> {
        let mut marks: Vec<u64> = self.rows.iter().filter(|(_, keeps)| !keeps).map(|(name, _)| mark(name)).collect();
        marks.sort_unstable();
        marks.dedup();
        self.more.into_iter().chain(marks).collect()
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
    fn the_rules_cover_each_copy_of_a_program() {
        let rows = [
            ("pkg_notes/notes+venus~00", false),
            ("pkg_paint/paint+venus~01", true),
            // The same program with two homes. One of them keeps its memory.
            ("pkg_mail/mail+venus~03", true),
            ("pkg_mail/mail~04", false),
        ];
        let rules = Rules::new(rows.map(|(name, keeps)| (name.into(), keeps)).into());
        for (copy, allowed) in [
            ("pkg_notes/notes+venus~00", false),
            // Copies from other settings of the same program.
            ("pkg_notes/notes", false),
            ("pkg_notes/notes~77", false),
            ("pkg_paint/paint+venus~01", true),
            ("pkg_paint/paint", true),
            ("pkg_mail/mail+venus~03", true),
            ("pkg_mail/mail~04", false),
            ("pkg_mail/mail~99", false),
            // The catalog has no such program.
            ("pkg_gimp/gimp~06", true),
            ("base:pkg_notes", true),
            ("nonsense", true),
        ] {
            assert_eq!(rules.allows(copy), allowed, "{copy}");
        }
        let mut off = [mark("pkg_notes/notes+venus~00"), mark("pkg_mail/mail~04")];
        off.sort_unstable();
        assert_eq!(rules.off(), off);
        assert_ne!(rules.off()[0], rules.off()[1]);
        assert!(Rules::unknown().allows("pkg_notes/notes~77"));
        assert_eq!(Rules::unknown().off(), []);
        let rules = rules.without_system("base:@other");
        assert!(!rules.allows("base:@other") && rules.allows("base:@linux") && rules.off() == off);
    }

    #[test]
    fn a_shared_container_has_one_rule_for_all_its_copies() {
        let rows = [
            ("pkg_office/write~01", false),
            ("pkg_office/zygote+office~01", false),
            ("pkg_office/paint~01", false),
            ("pkg_office/zygote+office~01", false),
            ("pkg_office/other+venus~02", true),
        ];
        let rules = Rules::new(rows.map(|(name, keeps)| (name.into(), keeps)).into());
        // The copy of the container, and the copy of a program from the time before it had company.
        for copy in ["pkg_office/zygote+office~01", "pkg_office/write~01", "pkg_office/paint"] {
            assert!(!rules.allows(copy), "{copy}");
        }
        assert!(rules.allows("pkg_office/other+venus~02"));
        assert_eq!(rules.off().len(), 3);
    }
}
