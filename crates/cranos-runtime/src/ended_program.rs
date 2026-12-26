//! Programs that ended without a wish of the person, and programs whose home is closed. The desktop
//! shows a panel for each of them.

use alloc::string::String;
use alloc::vec::Vec;

// The oldest panel leaves when a computer loses more programs than this.
const MAX_PANELS: usize = 4;

/// What the desktop knows about the end of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct End {
    /// The program had a window.
    pub shown: bool,
    /// The person closed or quit the program, or the computer restarts.
    pub wanted: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Notice {
    None,
    /// The program never had a window.
    CouldNotStart,
    /// The program had a window. The person can have lost work.
    Ended,
}

impl End {
    pub const fn notice(self) -> Notice {
        match self {
            Self { wanted: true, .. } => Notice::None,
            Self { shown: true, .. } => Notice::Ended,
            Self { shown: false, .. } => Notice::CouldNotStart,
        }
    }
}

/// A program that ended with 0, or by the request to end, did not fail.
pub const fn is_clean(exit_code: i32) -> bool {
    matches!(exit_code, 0 | 130 | 143)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Panel<P> {
    pub id: u64,
    /// The name of the program for the person.
    pub name: String,
    /// The way to start the program again. `None` for a program without an entry in the catalog.
    pub program: Option<P>,
    /// The program did not start, because nobody can write to its home. This text says why.
    pub closed_home: Option<String>,
}

/// The panels in the order of the ends. A panel stays until the person closes it.
#[derive(Debug)]
pub struct Panels<P> {
    panels: Vec<Panel<P>>,
    last_id: u64,
}

impl<P: PartialEq> Panels<P> {
    pub const fn new() -> Self {
        Self {
            panels: Vec::new(),
            last_id: 0,
        }
    }

    /// Replaces any existing panel for `(name, program)` or evicts the oldest once at capacity,
    /// reusing existing `String` buffers in place when available.
    pub fn add_borrowed(&mut self, name: &str, program: Option<P>, closed_home: Option<&str>) {
        self.last_id += 1;
        let id = self.last_id;
        let reuse_idx = self
            .panels
            .iter()
            .position(|panel| panel.name == name && panel.program == program)
            .or_else(|| (self.panels.len() == MAX_PANELS).then_some(0));
        if let Some(idx) = reuse_idx {
            let mut panel = self.panels.remove(idx);
            panel.id = id;
            panel.name.clear();
            panel.name.push_str(name);
            panel.program = program;
            match (&mut panel.closed_home, closed_home) {
                (Some(dst), Some(src)) => {
                    dst.clear();
                    dst.push_str(src);
                }
                (dst, src) => {
                    *dst = src.map(String::from);
                }
            }
            self.panels.push(panel);
        } else {
            self.panels.push(Panel {
                id,
                name: String::from(name),
                program,
                closed_home: closed_home.map(String::from),
            });
        }
    }

    /// A second end of the same program takes the place of the first one.
    pub fn add(&mut self, name: String, program: Option<P>, closed_home: Option<String>) {
        self.panels
            .retain(|panel| panel.name != name || panel.program != program);
        if self.panels.len() == MAX_PANELS {
            self.panels.remove(0);
        }
        self.last_id += 1;
        self.panels.push(Panel {
            id: self.last_id,
            name,
            program,
            closed_home,
        });
    }

    pub fn take(&mut self, id: u64) -> Option<Panel<P>> {
        let at = self.panels.iter().position(|panel| panel.id == id)?;
        Some(self.panels.remove(at))
    }

    pub fn iter(&self) -> impl Iterator<Item = &Panel<P>> {
        self.panels.iter()
    }
}

impl<P: PartialEq> Default for Panels<P> {
    fn default() -> Self {
        Self::new()
    }
}
