// The hosted PAL inserts this fragment in std::sys::process::cranos.
// Worker children run synchronously at the root of the granted workspace.
use crate::sys::pal::abi::{self, EINVAL};
use crate::vec::Vec;

#[path = "spawn_client.rs"]
mod spawn_client;

fn checked_text(text: &OsStr) -> io::Result<&str> {
    text.to_str()
        .filter(|s| !s.contains('\0'))
        .ok_or_else(|| io::Error::from(io::ErrorKind::InvalidInput))
}

pub fn output(cmd: &mut Command) -> io::Result<(ExitStatus, Vec<u8>, Vec<u8>)> {
    use spawn_client::*;
    // SYS_SPAWN_WAIT cannot change directory, pass file descriptors or inherit a pipe.
    if !matches!(cmd.stdin, None | Some(Stdio::Null))
        || !matches!(cmd.stdout, None | Some(Stdio::MakePipe | Stdio::Null))
        || !matches!(cmd.stderr, None | Some(Stdio::MakePipe | Stdio::Null))
        || cmd
            .get_current_dir()
            .map_or(crate::env::current_dir()? != Path::new("/"), |p| {
                p != Path::new("/")
            })
    {
        return unsupported();
    }

    let program = checked_text(&cmd.program)?;
    let path = program.strip_prefix('/').unwrap_or(program);
    let env = cmd.env.capture();
    if cmd.args.len() > MAX_SPAWN_ARGS || env.len() > MAX_SPAWN_ENVS {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let args = cmd
        .args
        .iter()
        .map(|v| checked_text(v))
        .collect::<io::Result<Vec<_>>>()?;
    let mut envs = Vec::with_capacity(env.len());
    for (key, value) in &env {
        let key = checked_text(key)?;
        if key.is_empty() || key.contains('=') {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        envs.push((key, checked_text(value)?));
    }
    let request = encode_spawn_request(path, &args, &envs);
    let mut reply = vec![0; SPAWN_REPLY_HEADER + 2 * MAX_STDIO_BYTES];
    let size = abi::cvt(unsafe {
        abi::syscall4(
            abi::SYS_SPAWN_WAIT,
            request.as_ptr() as u64,
            request.len() as u64,
            reply.as_mut_ptr() as u64,
            reply.len() as u64,
        )
    })?;
    let mut child = decode_spawn_reply(reply.get(..size).ok_or(io::ErrorKind::InvalidData)?)
        .map_err(|_| io::ErrorKind::InvalidData)?;
    // The worker ABI uses zero for both no exception and x86 divide error.
    // Normal exits are eight-bit values. Faults always carry exit code -1.
    if child.fault_vector != 0 || child.exit_code < 0 {
        return Err(io::Error::other(format!(
            "worker fault {}",
            child.fault_vector
        )));
    }
    if matches!(cmd.stdout, Some(Stdio::Null)) {
        child.stdout.clear();
    }
    if matches!(cmd.stderr, Some(Stdio::Null)) {
        child.stderr.clear();
    }
    Ok((ExitStatus(child.exit_code), child.stdout, child.stderr))
}

#[derive(PartialEq, Eq, Clone, Copy, Debug, Default)]
pub struct ExitStatus(i32);

impl ExitStatus {
    pub fn exit_ok(&self) -> Result<(), ExitStatusError> {
        match NonZero::new(self.0) {
            None => Ok(()),
            Some(code) => Err(ExitStatusError(code)),
        }
    }

    pub fn code(&self) -> Option<i32> {
        Some(self.0)
    }
}

impl fmt::Display for ExitStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "exit status: {}", self.0)
    }
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
pub struct ExitStatusError(NonZero<i32>);

impl From<ExitStatusError> for ExitStatus {
    fn from(err: ExitStatusError) -> Self {
        Self(err.0.get())
    }
}

impl ExitStatusError {
    pub fn code(self) -> Option<NonZero<i32>> {
        Some(self.0)
    }
}
