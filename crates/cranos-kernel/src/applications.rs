//! The menu and the application tool share boot-local addresses. Display names
//! can coincide. Each provider resolves the address under its own lock.
use cranos_runtime::lifecycle::{Command, Status};

pub struct Entry {
    pub name: String,
    pub status: Status,
    pub kind: &'static str,
    pub pinned: bool,
}

impl Entry {
    fn json(&self) -> String {
        let status = self.status;
        format!(
            r#"{{"handle":{},"run":{},"surface":{},"name":"{}","kind":"{}","pinned":{}}}"#,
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
    entries
}

pub fn dispatch(handle: u64, cmd: Command) -> Result<Entry, String> {
    if let Some(result) = crate::interactive::dispatch(handle, cmd) {
        return result;
    }
    crate::tasks::dispatch(handle, cmd).ok_or_else(|| String::from("unknown application handle"))?
}

pub fn open(handle: u64) -> Result<(), String> {
    dispatch(handle, Command::Open).map(|_| ())
}

pub fn tool(json: &str) -> Result<String, String> {
    use crate::tools::{extract_json_str, extract_json_u64};
    let number = |key| {
        extract_json_u64(json, key)
            .filter(|&n| n != 0)
            .ok_or_else(|| format!("missing {key}"))
    };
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
        Some("open") => Command::Open,
        Some("start") => Command::Start,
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
