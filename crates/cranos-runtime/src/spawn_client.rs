//! Worker-side wire format shared by the runtime and the hosted Rust standard library.
use super::{EINVAL, Vec};

pub const MAX_STDIO_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_SPAWN_ARGS: usize = 64;
pub const MAX_SPAWN_ENVS: usize = 64;

/// Fixed 16-byte header written at the start of `SYS_SPAWN_WAIT`'s output buffer.
pub const SPAWN_REPLY_HEADER: usize = 16;

/// Encodes a spawn request into the flat binary wire format accepted by `SYS_SPAWN_WAIT`.
pub fn encode_spawn_request(elf_path: &str, args: &[&str], envs: &[(&str, &str)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(elf_path.len() as u32).to_le_bytes());
    out.extend_from_slice(&(args.len() as u32).to_le_bytes());
    out.extend_from_slice(&(envs.len() as u32).to_le_bytes());
    out.extend_from_slice(elf_path.as_bytes());
    for arg in args {
        out.extend_from_slice(&(arg.len() as u32).to_le_bytes());
        out.extend_from_slice(arg.as_bytes());
    }
    for (k, v) in envs {
        let pair_len = k.len() + 1 + v.len();
        out.extend_from_slice(&(pair_len as u32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.push(b'=');
        out.extend_from_slice(v.as_bytes());
    }
    out
}

/// Structured child completion summary returned in `SYS_SPAWN_WAIT`'s output buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpawnReply {
    pub exit_code: i32,
    pub fault_vector: u32,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Decodes a `SYS_SPAWN_WAIT` reply buffer written by the kernel.
pub fn decode_spawn_reply(raw: &[u8]) -> Result<SpawnReply, i64> {
    if raw.len() < SPAWN_REPLY_HEADER {
        return Err(EINVAL);
    }
    let exit_code = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let fault_vector = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    let out_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let err_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]) as usize;
    let total = SPAWN_REPLY_HEADER
        .checked_add(out_len)
        .and_then(|n| n.checked_add(err_len))
        .ok_or(EINVAL)?;
    if total > raw.len() {
        return Err(EINVAL);
    }
    Ok(SpawnReply {
        exit_code,
        fault_vector,
        stdout: raw[16..16 + out_len].to_vec(),
        stderr: raw[16 + out_len..total].to_vec(),
    })
}
