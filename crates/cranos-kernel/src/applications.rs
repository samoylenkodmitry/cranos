//! The menu and the application tool share boot-local addresses. Display names
//! can coincide. Each provider resolves the address under its own lock.
use cranos_runtime::lifecycle::{Command, Status};

pub struct Entry {
    pub name: String,
    pub status: Status,
    pub kind: &'static str,
    pub pinned: bool,
    pub controls: Vec<String>,
}

impl Entry {
    fn json(&self) -> String {
        let status = self.status;
        let controls = self
            .controls
            .iter()
            .map(|name| format!(r#""{}""#, crate::tools::json_escape(name)))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            r#"{{"handle":{},"run":{},"surface":{},"name":"{}","kind":"{}","pinned":{},"controls":[{controls}]}}"#,
            status.handle,
            status.run.unwrap_or(0),
            status.surface.unwrap_or(0),
            crate::tools::json_escape(&self.name),
            self.kind,
            self.pinned
        )
    }
}

pub fn entries() -> Vec<Entry> {
    let mut entries = crate::interactive::entries();
    entries.extend(crate::tasks::entries());
    entries.extend(crate::compose_rt::entries());
    entries.extend(crate::native::entries());
    entries
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Result<Entry, String> {
    if let Some(result) = crate::interactive::dispatch(handle, cmd) {
        return result;
    }
    if let Some(result) = crate::native::dispatch(handle, cmd) {
        return result;
    }
    if let Some(result) = crate::compose_rt::dispatch(handle, cmd) {
        return result;
    }
    crate::tasks::dispatch(handle, cmd).ok_or_else(|| String::from("unknown application handle"))?
}

pub fn open(handle: u64) -> Result<(), String> {
    dispatch(handle, Command::Open).map(|_| ())
}

pub fn window_state(handle: u64) -> Option<cranpose::WindowState> {
    crate::interactive::window_state(handle)
        .or_else(|| crate::native::window_state(handle))
        .or_else(|| crate::compose_rt::window_state(handle))
        .or_else(|| crate::tasks::window_state(handle))
}

pub fn owns_window_state(state: cranpose::WindowState) -> bool {
    surface_of(state).is_some()
}

/// Surface ID of the native app, Rust app or monitor window with this state.
pub fn surface_of(state: cranpose::WindowState) -> Option<u64> {
    crate::interactive::surface_of(state)
        .or_else(|| crate::native::surface_of(state))
        .or_else(|| crate::compose_rt::surface_of(state))
        .or_else(|| crate::tasks::surface_of(state))
}

pub fn tool(json: &str) -> Result<String, String> {
    use crate::tools::{extract_json_str, extract_json_u64};
    let number = |key| {
        extract_json_u64(json, key)
            .filter(|&n| n != 0)
            .ok_or_else(|| format!("missing {key}"))
    };
    let control;
    let input;
    let command = match extract_json_str(json, "action").as_deref() {
        Some("list") => {
            return Ok(format!(
                "[{}]",
                entries()
                    .iter()
                    .map(Entry::json)
                    .collect::<Vec<_>>()
                    .join(",")
            ));
        }
        Some("metrics") => return crate::native::metrics(number("handle")?, number("run")?),
        Some("open") => Command::Open,
        Some("start") => Command::Start,
        Some("invoke") => {
            control = extract_json_str(json, "control").ok_or("missing control")?;
            input = extract_json_str(json, "input");
            Command::Invoke {
                run: number("run")?,
                surface: number("surface")?,
                control: &control,
                input: input.as_deref(),
            }
        }
        Some("close") => Command::Close {
            run: number("run")?,
            surface: number("surface")?,
        },
        Some("stop") => Command::Stop {
            run: number("run")?,
        },
        _ => return Err("unknown application action".into()),
    };
    Ok(dispatch(number("handle")?, command)?.json())
}
