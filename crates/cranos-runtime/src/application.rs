//! Adapters for compiled controls. The host runs an executable and displays
//! a view. Only an adapter interprets an application's private payload.

#![forbid(unsafe_code)]

use crate::interactive::{Clock, Program, State};
use crate::saved_apps::{LEGACY_SCHEMA, PAYLOAD_MAX, Snapshot};
use alloc::{string::String, vec, vec::Vec};
use core::fmt::Write;

/// A nonempty exchange replaces argument 1 with its user-space address.
/// No address supplied by a program is dereferenced by the host.
pub type Invoke<'a> = dyn FnMut([u64; 4], &mut [u8]) -> Result<u64, String> + 'a;

#[derive(Clone)]
pub enum Session {
    Clock(Clock),
    Field { schema: u64, text: String },
}

pub enum Content {
    Display(String),
    Input(String),
}

pub struct View {
    pub content: Content,
    pub status: &'static str,
    pub detail: String,
    pub active: bool,
}

/// Reusable `3 * PAYLOAD_MAX` exchange buffer avoiding repeated `48 KiB` heap allocations across
/// interactive button presses, upgrades, and multi-call `Package::preview` runs.
#[derive(Clone, Debug)]
pub struct AppExchangeScratch {
    frame: Vec<u8>,
    text_scratch: String,
}

impl Default for AppExchangeScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl AppExchangeScratch {
    /// Pre-allocates a single `3 * PAYLOAD_MAX` host-guest exchange frame.
    pub fn new() -> Self {
        Self {
            frame: vec![0u8; 3 * PAYLOAD_MAX],
            text_scratch: String::with_capacity(256),
        }
    }

    fn parts_mut(&mut self) -> (&mut [u8], &mut String) {
        let need = 3 * PAYLOAD_MAX;
        if self.frame.len() != need {
            self.frame.resize(need, 0);
        }
        (&mut self.frame, &mut self.text_scratch)
    }

    fn frame_mut(&mut self) -> &mut [u8] {
        self.parts_mut().0
    }
}

fn valid_text(text: &str) -> bool {
    text.len() <= PAYLOAD_MAX
        && !text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\n' | '\t' | '\r'))
}

impl Session {
    pub fn restore(data: &Snapshot) -> Result<Self, &'static str> {
        match data.schema {
            LEGACY_SCHEMA => Ok(Self::Clock(Clock::paused(State::restore(data)?))),
            2..=MAX_SCHEMA => {
                let text = core::str::from_utf8(&data.bytes).map_err(|_| "invalid UTF-8 data")?;
                if !valid_text(text) {
                    return Err("invalid field data");
                }
                Ok(Self::Field {
                    schema: data.schema,
                    text: text.into(),
                })
            }
            _ => Err("unsupported application schema"),
        }
    }
    pub fn schema(&self) -> u64 {
        match self {
            Self::Clock(_) => LEGACY_SCHEMA,
            Self::Field { schema, .. } => *schema,
        }
    }
    pub fn snapshot(&self, now: u64) -> Snapshot {
        match self {
            Self::Clock(clock) => clock.read(now).snapshot(),
            Self::Field { schema, text } => Snapshot {
                schema: *schema,
                bytes: text.as_bytes().to_vec(),
            },
        }
    }
    pub fn input(&self) -> Option<&str> {
        if let Self::Field { text, .. } = self {
            Some(text)
        } else {
            None
        }
    }
    pub fn ticking(&self, now: u64) -> bool {
        matches!(self, Self::Clock(clock) if clock.read(now).running)
    }
    pub fn view(&self, now: u64, metadata: &str) -> View {
        match self {
            Self::Clock(clock) => {
                let state = clock.read(now);
                let detail = if !metadata.is_empty() {
                    let mut s = String::with_capacity(metadata.len() + 24);
                    s.push_str(metadata);
                    s.push_str("   ");
                    push_u64(&mut s, state.count);
                    s
                } else if state.count > 0 {
                    let mut s = String::with_capacity(28);
                    s.push_str("Count   ");
                    push_u64(&mut s, state.count);
                    s
                } else {
                    String::new()
                };
                let status = if state.running {
                    "Running"
                } else if state.ms == 0 {
                    "Ready"
                } else {
                    "Paused"
                };
                View {
                    content: Content::Display(state.time()),
                    detail,
                    status,
                    active: state.running,
                }
            }
            Self::Field { text, .. } => {
                let mut detail = String::with_capacity(24);
                push_u64(&mut detail, text.len() as u64);
                detail.push_str(" bytes");
                View {
                    content: Content::Input(text.clone()),
                    detail,
                    status: "Ready",
                    active: false,
                }
            }
        }
    }

    /// Appends serialized JSON session fields directly into `out`, using `escape_into` for zero
    /// intermediate string allocations.
    pub fn write_fields_into(
        &self,
        now: u64,
        metadata: &str,
        escape_into: impl FnOnce(&str, &mut String),
        out: &mut String,
    ) {
        match self {
            Self::Clock(clock) => {
                let s = clock.read(now);
                out.push_str(r#""running":"#);
                out.push_str(if s.running { "true" } else { "false" });
                out.push_str(r#","ms":"#);
                push_u64(out, s.ms);
                out.push_str(r#","count":"#);
                push_u64(out, s.count);
                out.push_str(r#","counter":""#);
                escape_into(metadata, out);
                out.push('"');
            }
            Self::Field { schema, text } => {
                out.push_str(r#""schema":"#);
                push_u64(out, *schema);
                out.push_str(r#","text":""#);
                escape_into(text, out);
                out.push('"');
            }
        }
    }

    pub fn fields(&self, now: u64, metadata: &str, escape: fn(&str) -> String) -> String {
        let mut out = String::with_capacity(64 + metadata.len());
        self.write_fields_into(now, metadata, |s, dst| dst.push_str(&escape(s)), &mut out);
        out
    }
}

pub struct Package {
    pub source: String,
    controls: Program,
    migration: Option<(u64, String)>,
    schema: u64,
}

fn scalar(step: &mut Invoke<'_>, index: usize, s: State) -> Result<State, String> {
    State::decode(step(
        [index as u64, s.ms, s.count, s.running as u64],
        &mut [],
    )?)
    .map_err(String::from)
}

// The exchange holds three equally sized, disjoint regions. The executable
// reads the old value and the input, then writes the candidate value.
const RESPONSE: u64 = 0x4352_4601_0000_0000;
const MAX_SCHEMA: u64 = u32::MAX as u64;

fn submit_in_frame<'a>(
    step: &mut Invoke<'_>,
    index: usize,
    old: &str,
    input: &str,
    frame: &'a mut [u8],
) -> Result<&'a str, String> {
    if !valid_text(old) || !valid_text(input) {
        return Err(String::from("invalid or oversized input"));
    }
    frame.fill(0);
    frame[..old.len()].copy_from_slice(old.as_bytes());
    frame[PAYLOAD_MAX..PAYLOAD_MAX + input.len()].copy_from_slice(input.as_bytes());
    let result = step(
        [index as u64, 0, old.len() as u64, input.len() as u64],
        frame,
    )?;
    let len = (result ^ RESPONSE) as usize;
    let bytes = frame[2 * PAYLOAD_MAX..]
        .get(..len)
        .ok_or("invalid application reply")?;
    let text = core::str::from_utf8(bytes).map_err(|_| "invalid application UTF-8")?;
    if !valid_text(text) {
        return Err(String::from("unsupported control in application reply"));
    }
    Ok(text)
}

impl Package {
    pub fn metadata(&self) -> &str {
        &self.controls.counter
    }
    pub fn labels(&self) -> &[String] {
        &self.controls.labels
    }

    pub fn parse(name: &str, source: &str, metadata: &str) -> Result<Self, &'static str> {
        let (schema, body) = if let Some(rest) = source.trim_start().strip_prefix("@field ") {
            let (id, body) = rest.split_once('\n').ok_or("missing field controls")?;
            let id = id
                .trim()
                .parse::<u64>()
                .map_err(|_| "invalid field schema")?;
            if !(2..=MAX_SCHEMA).contains(&id) || !metadata.is_empty() {
                return Err("invalid field schema or metadata");
            }
            (id, body)
        } else {
            (LEGACY_SCHEMA, source)
        };
        let (migration, body) = match body.strip_prefix("@migrate ") {
            Some(line) if schema != LEGACY_SCHEMA => {
                let (m, body) = line
                    .split_once('\n')
                    .ok_or("missing controls after migration")?;
                let (from, expr) = m.split_once(':').ok_or("missing migration expression")?;
                let from = from
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| "invalid prior schema")?;
                let expr = expr.trim();
                if !(2..=MAX_SCHEMA).contains(&from)
                    || from == schema
                    || expr.is_empty()
                    || !expr.is_ascii()
                    || expr.len() > 1536
                {
                    return Err("invalid application migration");
                }
                (Some((from, String::from(expr))), body)
            }
            _ => (None, body),
        };
        let controls = Program::parse(name, body, metadata)?;
        let source = if schema == LEGACY_SCHEMA {
            controls.source.clone()
        } else {
            let extra = migration.as_ref().map_or(0, |(_, e)| e.len() + 32);
            let mut out = String::with_capacity(controls.source.len() + extra + 32);
            out.push_str("@field ");
            push_u64(&mut out, schema);
            out.push('\n');
            if let Some((from, expr)) = &migration {
                out.push_str("@migrate ");
                push_u64(&mut out, *from);
                out.push_str(": ");
                out.push_str(expr);
                out.push('\n');
            }
            out.push_str(&controls.source);
            out
        };
        Ok(Self {
            source,
            controls,
            schema,
            migration,
        })
    }
    pub fn initial(&self) -> Session {
        if self.schema == LEGACY_SCHEMA {
            Session::Clock(Clock::default())
        } else {
            Session::Field {
                schema: self.schema,
                text: String::new(),
            }
        }
    }
    pub fn check(&self, session: &Session) -> Result<(), &'static str> {
        if self.schema != session.schema() {
            return Err("incompatible application schema");
        }
        Ok(())
    }
    /// Only a declared predecessor may enter the migration handler.
    /// A compatible update always reuses the current state without running it.
    pub fn check_upgrade(&self, session: &Session, draft: bool) -> Result<(), &'static str> {
        if self.schema == session.schema() {
            return Ok(());
        }
        if self.migration.as_ref().map(|m| m.0) != Some(session.schema()) {
            return Err("incompatible application schema");
        }
        if draft {
            return Err("finish the pending edit before migration");
        }
        Ok(())
    }

    /// Runs schema upgrade using reusable `scratch` exchange memory without `48 KiB` heap churn.
    pub fn upgrade_with_scratch(
        &self,
        session: &Session,
        draft: bool,
        step: &mut Invoke<'_>,
        scratch: &mut AppExchangeScratch,
    ) -> Result<Session, String> {
        self.check_upgrade(session, draft)?;
        if session.schema() == self.schema {
            return Ok(session.clone());
        }
        let old = session.input().ok_or("missing source payload")?;
        let text = submit_in_frame(step, usize::MAX, old, "", scratch.frame_mut())?;
        Ok(Session::Field {
            schema: self.schema,
            text: String::from(text),
        })
    }

    pub fn upgrade(
        &self,
        session: &Session,
        draft: bool,
        step: &mut Invoke<'_>,
    ) -> Result<Session, String> {
        let mut scratch = AppExchangeScratch::new();
        self.upgrade_with_scratch(session, draft, step, &mut scratch)
    }

    /// Runs read-only determinism preview reusing `scratch` exchange memory across every probe.
    pub fn preview_with_scratch(
        &self,
        session: &Session,
        now: u64,
        step: &mut Invoke<'_>,
        scratch: &mut AppExchangeScratch,
    ) -> Result<(), String> {
        self.check(session)?;
        match session {
            Session::Clock(clock) => self
                .controls
                .preview(clock.read(now), |i, s| scalar(step, i, s)),
            Session::Field { text, .. } => {
                let (frame, next_buf) = scratch.parts_mut();
                for sample in ["", "Aβ\n☀", text.as_str()] {
                    if submit_in_frame(step, 0, sample, "", frame)? != sample {
                        return Err(String::from("read changed state"));
                    }
                    for index in 1..=self.controls.labels.len() {
                        let next = submit_in_frame(step, index, sample, "draft λ", frame)?;
                        next_buf.clear();
                        next_buf.push_str(next);
                        if submit_in_frame(step, 0, next_buf, "", frame)? != next_buf {
                            return Err(String::from("read changed result"));
                        }
                    }
                }
                Ok(())
            }
        }
    }

    pub fn preview(
        &self,
        session: &Session,
        now: u64,
        step: &mut Invoke<'_>,
    ) -> Result<(), String> {
        self.check(session)?;
        if matches!(session, Session::Clock(_)) {
            return match session {
                Session::Clock(clock) => self
                    .controls
                    .preview(clock.read(now), |i, s| scalar(step, i, s)),
                _ => Ok(()),
            };
        }
        let mut scratch = AppExchangeScratch::new();
        self.preview_with_scratch(session, now, step, &mut scratch)
    }

    /// Invokes a control action reusing `scratch` exchange memory and existing `Field` string capacity.
    pub fn press_into_with_scratch(
        &self,
        session: &mut Session,
        now: u64,
        index: usize,
        input: Option<&str>,
        step: &mut Invoke<'_>,
        scratch: &mut AppExchangeScratch,
    ) -> Result<(), String> {
        self.check(session)?;
        if index >= self.controls.labels.len() {
            return Err(String::from("unknown button"));
        }
        match session {
            Session::Clock(clock) => {
                if input.is_some() {
                    return Err(String::from("unexpected text input"));
                }
                clock.press(now, |s| scalar(step, index + 1, s))
            }
            Session::Field { text, .. } => {
                let next = submit_in_frame(
                    step,
                    index + 1,
                    text.as_str(),
                    input.unwrap_or(text.as_str()),
                    scratch.frame_mut(),
                )?;
                text.clear();
                text.push_str(next);
                Ok(())
            }
        }
    }

    pub fn press(
        &self,
        session: &Session,
        now: u64,
        index: usize,
        input: Option<&str>,
        step: &mut Invoke<'_>,
    ) -> Result<Session, String> {
        self.check(session)?;
        if index >= self.controls.labels.len() {
            return Err(String::from("unknown button"));
        }
        match session {
            Session::Clock(clock) => {
                if input.is_some() {
                    return Err(String::from("unexpected text input"));
                }
                let mut next = *clock;
                next.press(now, |s| scalar(step, index + 1, s))?;
                Ok(Session::Clock(next))
            }
            Session::Field { schema, text } => {
                let mut scratch = AppExchangeScratch::new();
                let next = submit_in_frame(
                    step,
                    index + 1,
                    text.as_str(),
                    input.unwrap_or(text.as_str()),
                    scratch.frame_mut(),
                )?;
                Ok(Session::Field {
                    schema: *schema,
                    text: String::from(next),
                })
            }
        }
    }

    /// Writes generated application Rust handler source directly into `out` without intermediate
    /// allocations per arm.
    pub fn write_rust_into(&self, out: &mut String) {
        if self.schema == LEGACY_SCHEMA {
            out.push_str(&self.controls.rust());
            return;
        }
        out.push_str(
            "#![no_std]\n#[forbid(unsafe_code)]\nfn handle<'a>(button:u64,state:&'a str,input:&'a str)->&'a str {\n    match button {\n        ",
        );
        if let Some((_, expr)) = &self.migration {
            out.push_str("u64::MAX => { ");
            out.push_str(expr);
            out.push_str("\n},\n");
        }
        for (i, line) in self.controls.source.lines().enumerate() {
            let body = line.split_once(':').unwrap().1;
            let _ = writeln!(out, "{} => {{ {body}\n}},", i + 1);
        }
        let _ = writeln!(
            out,
            "\n        _ => state,\n    }}\n}}\n#[unsafe(no_mangle)]\npub unsafe extern \"C\" fn _start(button:u64, base:*mut u8, old:usize, len:usize)->u64 {{\n    const CAP:usize={PAYLOAD_MAX};\n    if old>CAP || len>CAP {{ return 0; }}\n    // The host supplies validated UTF-8 in two non-overlapping input regions.\n    unsafe {{\n        let state=core::str::from_utf8_unchecked(core::slice::from_raw_parts(base,old));\n        let input=core::str::from_utf8_unchecked(core::slice::from_raw_parts(base.add(CAP),len));\n        let out=handle(button,state,input).as_bytes();\n        if out.len()>CAP {{return 0;}}\n        for (i,b) in out.iter().enumerate() {{\n            base.add(2*CAP+i).write_volatile(*b);\n        }}\n        {RESPONSE}u64 | out.len() as u64\n    }}\n}}"
        );
    }

    pub fn rust(&self) -> String {
        if self.schema == LEGACY_SCHEMA {
            return self.controls.rust();
        }
        let mut out = String::with_capacity(self.controls.source.len() + 768);
        self.write_rust_into(&mut out);
        out
    }
}

fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}
