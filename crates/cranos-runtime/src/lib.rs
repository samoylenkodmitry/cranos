#![no_std]
extern crate alloc;
pub mod builder;
pub mod tasks;

/// The caller must deliver the completed effects even when continuation is impossible.
pub fn continuation_fits(capacity: usize, used: usize, result: usize) -> bool {
    const REPLY_RESERVE: usize = 48;
    capacity
        .checked_sub(used)
        .and_then(|n| n.checked_sub(result))
        .is_some_and(|n| n >= REPLY_RESERVE)
}

/// Firmware preload takes precedence. Refuse stale paths, ambiguous names and
/// truncated config files rather than silently loading another model.
#[derive(Debug, PartialEq, Eq)]
pub enum BootModel {
    Manual,
    Preloaded,
    Discovered(usize),
}

pub fn boot_model(
    preloaded: bool,
    config: Option<&[u8]>,
    paths: impl Iterator<Item = impl AsRef<str>>,
) -> Result<BootModel, &'static str> {
    if preloaded {
        return Ok(BootModel::Preloaded);
    }
    let Some(bytes) = config else {
        return Ok(BootModel::Manual);
    };
    let path = core::str::from_utf8(bytes)
        .map_err(|_| "Invalid UTF-8 in MODEL.CFG")?
        .trim();
    if bytes.len() > 1024 || path.is_empty() || path.chars().any(char::is_control) {
        return Err("Expected one model path in MODEL.CFG");
    }
    let mut matches = paths.enumerate().filter(|(_, p)| p.as_ref() == path);
    let (idx, _) = matches.next().ok_or("Configured model unavailable")?;
    if matches.next().is_some() {
        return Err("Ambiguous configured model");
    }
    Ok(BootModel::Discovered(idx))
}
