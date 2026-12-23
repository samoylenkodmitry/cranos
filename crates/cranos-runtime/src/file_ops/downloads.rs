//! Folders in which the programs save their downloads.
//!
//! A program has its own home. The settings name the home, so a person does not have to know its
//! path.

use alloc::{format, string::String, vec::Vec};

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

/// Makes one row for each home. Programs with a common home share the row.
pub fn rows(programs: &[Program]) -> Vec<Row> {
    let mut homes: Vec<(&Home, Vec<&str>)> = Vec::new();
    for program in programs {
        let same = |home: &Home| match (home, &program.home) {
            (Home::Folder(a), Home::Folder(b)) => match (Place::parse(a), Place::parse(b)) {
                (Ok(a), Ok(b)) => a.holds(&b) && b.holds(&a),
                _ => a == b,
            },
            (a, b) => a == b,
        };
        match homes.iter_mut().find(|(home, _)| same(home)) {
            Some((_, labels)) if labels.contains(&program.label.as_str()) => {}
            Some((_, labels)) => labels.push(&program.label),
            None => homes.push((&program.home, [program.label.as_str()].into())),
        }
    }
    homes
        .into_iter()
        .map(|(home, labels)| {
            let label = match labels.as_slice() {
                [first] => String::from(*first),
                [first, others @ ..] => format!("{first} +{}", others.len()),
                [] => String::new(),
            };
            let target = match home {
                Home::Folder(path) => Place::parse(path).map_or_else(|why| Target::Hidden(format!("Files cannot open the home of {}: {why}", labels[0])), Target::Folder),
                Home::Volume(_) => Target::Hidden(format!(
                    "The home of {} is a disk image, not a folder. Files cannot read it. Open the program to see its downloads.",
                    labels.join(", ")
                )),
            };
            Row { label, target }
        })
        .collect()
}
