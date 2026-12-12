//! A button program runs only on input. The host owns time and the live data.
//! Compilation and preview touch neither the clock nor the current revision.
use alloc::{format, string::String, vec::Vec};

const MAX_MS: u64 = (1 << 40) - 1;
const MAX_COUNT: u64 = (1 << 20) - 1;
const TAG: u64 = 5 << 61;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub ms: u64,
    pub count: u64,
    pub running: bool,
}

use crate::saved_apps::{LEGACY_SCHEMA, Snapshot};

impl State {
    pub fn snapshot(self) -> Snapshot {
        let mut bytes = self.ms.to_le_bytes().to_vec();
        bytes.extend(self.count.to_le_bytes());
        Snapshot {
            schema: LEGACY_SCHEMA,
            bytes,
        }
    }

    pub fn restore(data: &Snapshot) -> Result<Self, &'static str> {
        if data.schema != LEGACY_SCHEMA || data.bytes.len() != 16 {
            return Err("invalid clock schema or length");
        }
        let (time, count) = data.bytes.split_at(8);
        let ms = u64::from_le_bytes(time.try_into().unwrap());
        let count = u64::from_le_bytes(count.try_into().unwrap());
        if ms > MAX_MS || count > MAX_COUNT {
            return Err("invalid clock data");
        }
        Ok(Self {
            ms,
            count,
            running: false,
        })
    }

    pub fn decode(word: u64) -> Result<Self, &'static str> {
        if word >> 61 != TAG >> 61 {
            return Err("bad app result or state outside bounds");
        }
        Ok(Self {
            ms: word & MAX_MS,
            count: (word >> 40) & MAX_COUNT,
            running: word & (1 << 60) != 0,
        })
    }

    pub fn time(&self) -> String {
        format!(
            "{:02}:{:02}:{:02}.{:02}",
            self.ms / 3600000,
            self.ms / 60000 % 60,
            self.ms / 1000 % 60,
            self.ms / 10 % 100
        )
    }
}

#[derive(Clone, Copy, Default)]
pub struct Clock {
    state: State,
    since: u64,
}

impl Clock {
    pub fn paused(state: State) -> Self {
        Self {
            state: State {
                running: false,
                ..state
            },
            since: 0,
        }
    }

    pub fn read(&self, now: u64) -> State {
        let mut state = self.state;
        if state.running {
            state.ms = state
                .ms
                .saturating_add(now.saturating_sub(self.since))
                .min(MAX_MS);
        }
        state
    }

    pub fn press<E>(
        &mut self,
        now: u64,
        action: impl FnOnce(State) -> Result<State, E>,
    ) -> Result<(), E> {
        let next = action(self.read(now))?;
        self.state = next;
        self.since = now;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Program {
    pub source: String,
    pub labels: Vec<String>,
    pub counter: String,
}

fn label(text: &str, limit: usize) -> bool {
    !text.is_empty()
        && text.len() <= limit
        && text
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b" _+-".contains(&c))
}

impl Program {
    pub fn parse(name: &str, source: &str, counter: &str) -> Result<Self, &'static str> {
        if !label(name, 24) || name.trim() != name {
            return Err("use a short ASCII app name");
        }
        if source.len() > 1536 || !source.is_ascii() {
            return Err("expected at most 1536 bytes of ASCII Rust");
        }
        if !counter.is_empty() && !label(counter, 12) {
            return Err("use a short counter label");
        }
        let mut labels: Vec<String> = Vec::new();
        let mut clean = String::new();
        for line in source.lines().map(str::trim).filter(|s| !s.is_empty()) {
            let (title, body) = line
                .split_once(':')
                .ok_or("one Label: Rust statement per line")?;
            let title = title.trim();
            let body = body.trim();
            if !label(title, 10) || body.is_empty() || labels.len() >= 4 {
                return Err("use 1 to 4 buttons with short labels and nonempty Rust statements");
            }
            if labels.iter().any(|old| old.eq_ignore_ascii_case(title)) {
                return Err("duplicate button label");
            }
            labels.push(title.into());
            if !clean.is_empty() {
                clean.push('\n');
            }
            clean.push_str(&format!("{title}: {body}"));
        }
        if clean.len() > 1536 {
            return Err("normalized source exceeds 1536 bytes");
        }
        if labels.is_empty() {
            return Err("missing button source");
        }
        Ok(Self {
            labels,
            source: clean,
            counter: counter.into(),
        })
    }

    /// The body is a compiler input file. It never becomes shell source.
    pub fn rust(&self) -> String {
        let mut arms = String::new();
        for (i, line) in self.source.lines().enumerate() {
            let body = line.split_once(':').unwrap().1;
            arms.push_str(&format!("{} => {{ {body}\n}},\n", i + 1));
        }
        format!(
            r#"#![no_std]
#[unsafe(no_mangle)]
pub extern "C" fn _start(button: u64, mut ms: u64, mut count: u64, active: u64) -> u64 {{
    let mut running = active != 0;
    #[forbid(unsafe_code)]
    match button {{
        {arms}
        _ => {{}}
    }}
    if ms > {MAX_MS} || count > {MAX_COUNT} {{ return 0; }}
    {TAG}u64 | ((running as u64) << 60) | (count << 40) | ms
}}
"#
        )
    }

    /// Button zero is the read-only view. Exercise every handler on fresh,
    /// paused and running snapshots, plus the actual data at commit time.
    pub fn preview(
        &self,
        live: State,
        mut step: impl FnMut(usize, State) -> Result<State, String>,
    ) -> Result<(), String> {
        let paused = State {
            ms: 4271,
            count: 3,
            running: false,
        };
        let samples = [
            State::default(),
            paused,
            State {
                running: true,
                ..paused
            },
            live,
        ];
        for s in samples {
            if step(0, s)? != s {
                return Err("preview changed the displayed state".into());
            }
        }
        for (i, title) in self.labels.iter().enumerate() {
            let mut changed = false;
            for s in samples {
                let next = step(i + 1, s).map_err(|e| format!("{title}: {e}"))?;
                // Reset is reserved for a full reset. Check nonzero data
                // even before an edit adds the first counter button.
                if title.eq_ignore_ascii_case("Reset") && next != State::default() {
                    return Err("Reset left state behind. Retry build with all buttons and Reset: running=false; ms=0; count=0;".into());
                }
                changed |= next != s;
                if step(0, next)? != next {
                    return Err(format!("invalid view after {title}"));
                }
            }
            if !changed {
                return Err(format!("{title} had no effect in preview"));
            }
        }
        Ok(())
    }
}
