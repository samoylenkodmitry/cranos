//! Folders in which the programs save their downloads.
//!
//! A program has its own home. The settings name the home, so a person does not have to know its
//! path.

use alloc::{string::String, vec::Vec};

use crate::openai_sse::push_u64_dec;

use super::Place;

/// The folder in a home that browsers and other programs use.
pub const DOWNLOADS: &str = "Downloads";

/// The home of a program, as the settings name it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Home {
    /// Path of a folder.
    Folder(String),
    /// Number of a disk of its own, in a partition or an image file. Only the program can read it.
    Volume(String),
}

/// A program with a home that stays after its end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Program {
    pub label: String,
    pub home: Home,
}

/// One row of the sidebar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// Names of the programs that share the home.
    pub label: String,
    pub target: Target,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    /// Home of the program. The downloads are below it.
    Folder(Place),
    /// Text for the person, because Files cannot show the folder.
    Hidden(String),
}

struct HomeGroup<'a> {
    home: &'a Home,
    first_label: &'a str,
    extra_labels: Vec<&'a str>,
}

/// Populates `out` with one row per distinct home, reusing `out`'s allocation.
pub fn rows_into(programs: &[Program], out: &mut Vec<Row>) {
    out.clear();
    if programs.is_empty() {
        return;
    }
    let mut homes: Vec<HomeGroup<'_>> = Vec::with_capacity(programs.len());
    for program in programs {
        let same = |home: &Home| match (home, &program.home) {
            (Home::Folder(a), Home::Folder(b)) => match (Place::parse(a), Place::parse(b)) {
                (Ok(a), Ok(b)) => a.holds(&b) && b.holds(&a),
                _ => a == b,
            },
            (a, b) => a == b,
        };
        let label = program.label.as_str();
        match homes.iter_mut().find(|group| same(group.home)) {
            Some(group) if group.first_label == label || group.extra_labels.contains(&label) => {}
            Some(group) => group.extra_labels.push(label),
            None => homes.push(HomeGroup {
                home: &program.home,
                first_label: label,
                extra_labels: Vec::new(),
            }),
        }
    }
    out.reserve(homes.len());
    for group in homes {
        let label = if group.extra_labels.is_empty() {
            String::from(group.first_label)
        } else {
            let mut s = String::with_capacity(group.first_label.len() + 22);
            s.push_str(group.first_label);
            s.push_str(" +");
            push_u64_dec(&mut s, group.extra_labels.len() as u64);
            s
        };
        let target = match group.home {
            Home::Folder(path) => Place::parse(path).map_or_else(
                |why| {
                    let mut msg = String::with_capacity(32 + group.first_label.len() + why.len());
                    msg.push_str("Files cannot open the home of ");
                    msg.push_str(group.first_label);
                    msg.push_str(": ");
                    msg.push_str(&why);
                    Target::Hidden(msg)
                },
                Target::Folder,
            ),
            Home::Volume(_) => {
                const PREFIX: &str = "The home of ";
                const SUFFIX: &str = " is a disk image, not a folder. Files cannot read it. Open the program to see its downloads.";
                let extra_bytes: usize = group.extra_labels.iter().map(|lbl| 2 + lbl.len()).sum();
                let mut msg = String::with_capacity(
                    PREFIX.len() + group.first_label.len() + extra_bytes + SUFFIX.len(),
                );
                msg.push_str(PREFIX);
                msg.push_str(group.first_label);
                for lbl in &group.extra_labels {
                    msg.push_str(", ");
                    msg.push_str(lbl);
                }
                msg.push_str(SUFFIX);
                Target::Hidden(msg)
            }
        };
        out.push(Row { label, target });
    }
}

/// Makes one row for each home. Programs with a common home share the row.
pub fn rows(programs: &[Program]) -> Vec<Row> {
    let mut out = Vec::new();
    rows_into(programs, &mut out);
    out
}
