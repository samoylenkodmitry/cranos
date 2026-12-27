//! Wire protocol and host coordinator state for CranOS opt-in Shared Container Hosts
//! (`+share=<group>`) backed by an Android-Zygote-style warm Linux runtime (`cranos_zygote`).
//!
//! Apps with `share_group = None` always receive their own dedicated AMD SVM VM. Only apps
//! where the user explicitly configures `+share=<group>` share a warm host VM for sub-50 ms
//! `fork()` + private mount-namespace + cgroup v2 app spawns over hypercalls:
//! - `HC_ZYGOTE_HELLO = 0xC4A0_0018`: guest announces capabilities (`venus`, `wayland`, `x11`, `vfs`, `net`, `cgroup2`)
//! - `HC_ZYGOTE_RECV  = 0xC4A0_0019`: guest polls next host command (`Spawn`, `Kill`, `Focus`, `OpenFile`, `Shutdown`)
//! - `HC_ZYGOTE_EVENT = 0xC4A0_001A`: guest reports lifecycle events (`Spawned`, `Exited`, `Error`)

#![forbid(unsafe_code)]

use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;

use crate::clipboard::ClipboardPolicy;
use crate::guest_net::{Ports, VrPeerGrant};
use crate::linux_app::{Entry, OpenVrRuntime};
use crate::render::Backend;
use crate::vfs_bridge::ContainerMount;

pub const ZYGOTE_MAGIC: u32 = 0x5A59_4731; // "ZYG1"
pub const ZYGOTE_HEADER_BYTES: usize = 24;
pub const MAX_ZYGOTE_MSG_BYTES: usize = 4096;
pub const MAX_ZYGOTE_APPS_PER_GROUP: usize = 16;
pub const MAX_ZYGOTE_GROUPS: usize = 4;

/// Guest capability bits reported in `HC_ZYGOTE_HELLO`.
pub const CAP_WAYLAND: u32 = 1 << 0;
pub const CAP_X11: u32 = 1 << 1;
pub const CAP_VENUS: u32 = 1 << 2;
pub const CAP_VFS: u32 = 1 << 3;
pub const CAP_NET: u32 = 1 << 4;
pub const CAP_CGROUP2: u32 = 1 << 5;

/// Host -> guest command opcodes (`HC_ZYGOTE_RECV`).
pub const CMD_SPAWN: u16 = 1;
pub const CMD_KILL: u16 = 2;
pub const CMD_FOCUS: u16 = 3;
pub const CMD_OPEN_FILE: u16 = 4;
pub const CMD_SHUTDOWN: u16 = 250;

/// Guest -> host event opcodes (`HC_ZYGOTE_EVENT`).
pub const EVT_SPAWNED: u16 = 1;
pub const EVT_EXITED: u16 = 2;
pub const EVT_ERROR: u16 = 3;

/// Per-spawn flags passed inside `CMD_SPAWN`.
pub const SPAWN_FLAG_WAYLAND: u32 = 1 << 0;
pub const SPAWN_FLAG_X11: u32 = 1 << 1;
pub const SPAWN_FLAG_WEB: u32 = 1 << 2;
pub const SPAWN_FLAG_AUDIO: u32 = 1 << 3;
pub const SPAWN_FLAG_DIR_HOME: u32 = 1 << 4;
pub const SPAWN_FLAG_VENUS: u32 = 1 << 5;

/// One structured host -> guest Zygote command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZygoteCommand {
    Spawn {
        app_id: u32,
        surface_id: u64,
        flags: u32,
        mem_limit_mib: u32,
        program: String,
        home_subpath: String,
        mounts_csv: String,
        open_file: String,
        wine_exe: String,
        wine_workdir: String,
        wine_args: String,
    },
    Kill {
        app_id: u32,
    },
    Focus {
        app_id: u32,
    },
    OpenFile {
        app_id: u32,
        grant_path: String,
    },
    Shutdown,
}

/// One structured guest -> host Zygote lifecycle event.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ZygoteEvent {
    Spawned {
        app_id: u32,
        guest_pid: u32,
        spawn_us: u32,
    },
    Exited {
        app_id: u32,
        exit_code: i32,
    },
    Error {
        app_id: u32,
        errno: i32,
        message: String,
    },
}

fn validate_zygote_str(s: &str) -> Result<(), &'static str> {
    if s.len() > 512 || s.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r') {
        return Err("invalid zygote string field");
    }
    Ok(())
}

fn push_len_str_unchecked(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u16).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn validate_spawn_fields(
    program: &str,
    home_subpath: &str,
    mounts_csv: &str,
    open_file: &str,
    wine_exe: &str,
    wine_workdir: &str,
    wine_args: &str,
) -> Result<usize, &'static str> {
    if program.is_empty()
        || program.len() > 48
        || !program
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
    {
        return Err("invalid zygote program identifier");
    }
    for s in [program, home_subpath, mounts_csv, open_file] {
        validate_zygote_str(s)?;
    }
    let mut len = 8 + program.len() + home_subpath.len() + mounts_csv.len() + open_file.len() + 4;
    if !wine_exe.is_empty() || !wine_workdir.is_empty() || !wine_args.is_empty() {
        for s in [wine_exe, wine_workdir, wine_args] {
            validate_zygote_str(s)?;
        }
        len += 6 + wine_exe.len() + wine_workdir.len() + wine_args.len();
    }
    if ZYGOTE_HEADER_BYTES + len > MAX_ZYGOTE_MSG_BYTES {
        return Err("zygote command exceeds max message size");
    }
    Ok(len)
}

fn encoded_command_payload_len(cmd: &ZygoteCommand) -> Result<usize, &'static str> {
    let payload_len = match cmd {
        ZygoteCommand::Spawn {
            program,
            home_subpath,
            mounts_csv,
            open_file,
            wine_exe,
            wine_workdir,
            wine_args,
            ..
        } => {
            return validate_spawn_fields(
                program,
                home_subpath,
                mounts_csv,
                open_file,
                wine_exe,
                wine_workdir,
                wine_args,
            );
        }
        ZygoteCommand::Kill { .. } | ZygoteCommand::Focus { .. } | ZygoteCommand::Shutdown => 0,
        ZygoteCommand::OpenFile { grant_path, .. } => {
            validate_zygote_str(grant_path)?;
            2 + grant_path.len()
        }
    };
    if ZYGOTE_HEADER_BYTES + payload_len > MAX_ZYGOTE_MSG_BYTES {
        return Err("zygote command exceeds max message size");
    }
    Ok(payload_len)
}

fn read_len_str<'a>(buf: &'a [u8], pos: &mut usize) -> Result<&'a str, &'static str> {
    if *pos + 2 > buf.len() {
        return Err("truncated zygote string length");
    }
    let len = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]) as usize;
    *pos += 2;
    if *pos + len > buf.len() {
        return Err("truncated zygote string body");
    }
    let s = core::str::from_utf8(&buf[*pos..*pos + len]).map_err(|_| "non-utf8 zygote string")?;
    *pos += len;
    Ok(s)
}

/// Encodes a [`ZygoteCommand`] directly into `out` (`<= MAX_ZYGOTE_MSG_BYTES`) without
/// intermediate allocations.
pub fn encode_command_into(cmd: &ZygoteCommand, out: &mut Vec<u8>) -> Result<(), &'static str> {
    let payload_len = encoded_command_payload_len(cmd)?;
    out.clear();
    out.reserve(ZYGOTE_HEADER_BYTES + payload_len);
    let (op, app_id, arg0, arg1) = match cmd {
        ZygoteCommand::Spawn {
            app_id,
            surface_id,
            flags,
            ..
        } => (CMD_SPAWN, *app_id, *surface_id, *flags),
        ZygoteCommand::Kill { app_id } => (CMD_KILL, *app_id, 0, 0),
        ZygoteCommand::Focus { app_id } => (CMD_FOCUS, *app_id, 0, 0),
        ZygoteCommand::OpenFile { app_id, .. } => (CMD_OPEN_FILE, *app_id, 0, 0),
        ZygoteCommand::Shutdown => (CMD_SHUTDOWN, 0, 0, 0),
    };
    out.extend_from_slice(&ZYGOTE_MAGIC.to_le_bytes());
    out.extend_from_slice(&op.to_le_bytes());
    out.extend_from_slice(&(payload_len as u16).to_le_bytes());
    out.extend_from_slice(&app_id.to_le_bytes());
    out.extend_from_slice(&arg1.to_le_bytes());
    out.extend_from_slice(&arg0.to_le_bytes());
    match cmd {
        ZygoteCommand::Spawn {
            mem_limit_mib,
            program,
            home_subpath,
            mounts_csv,
            open_file,
            wine_exe,
            wine_workdir,
            wine_args,
            ..
        } => {
            push_len_str_unchecked(out, program);
            push_len_str_unchecked(out, home_subpath);
            push_len_str_unchecked(out, mounts_csv);
            push_len_str_unchecked(out, open_file);
            out.extend_from_slice(&mem_limit_mib.to_le_bytes());
            if !wine_exe.is_empty() || !wine_workdir.is_empty() || !wine_args.is_empty() {
                push_len_str_unchecked(out, wine_exe);
                push_len_str_unchecked(out, wine_workdir);
                push_len_str_unchecked(out, wine_args);
            }
        }
        ZygoteCommand::OpenFile { grant_path, .. } => {
            push_len_str_unchecked(out, grant_path);
        }
        ZygoteCommand::Kill { .. } | ZygoteCommand::Focus { .. } | ZygoteCommand::Shutdown => {}
    }
    Ok(())
}

/// Encodes a [`ZygoteCommand`] into a compact wire frame (`<= MAX_ZYGOTE_MSG_BYTES`).
pub fn encode_command(cmd: &ZygoteCommand) -> Result<Vec<u8>, &'static str> {
    let payload_len = encoded_command_payload_len(cmd)?;
    let mut frame = Vec::with_capacity(ZYGOTE_HEADER_BYTES + payload_len);
    encode_command_into(cmd, &mut frame)?;
    Ok(frame)
}

enum DecodedCommandRefs<'a> {
    Spawn {
        app_id: u32,
        surface_id: u64,
        flags: u32,
        mem_limit_mib: u32,
        program: &'a str,
        home_subpath: &'a str,
        mounts_csv: &'a str,
        open_file: &'a str,
        wine_exe: &'a str,
        wine_workdir: &'a str,
        wine_args: &'a str,
    },
    Kill {
        app_id: u32,
    },
    Focus {
        app_id: u32,
    },
    OpenFile {
        app_id: u32,
        grant_path: &'a str,
    },
    Shutdown,
}

fn parse_command_refs<'a>(frame: &'a [u8]) -> Result<DecodedCommandRefs<'a>, &'static str> {
    if frame.len() < ZYGOTE_HEADER_BYTES {
        return Err("zygote command frame too short");
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if magic != ZYGOTE_MAGIC {
        return Err("bad zygote command magic");
    }
    let op = u16::from_le_bytes([frame[4], frame[5]]);
    let pay_len = u16::from_le_bytes([frame[6], frame[7]]) as usize;
    let app_id = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]);
    let arg1 = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]);
    let arg0 = u64::from_le_bytes([
        frame[16], frame[17], frame[18], frame[19], frame[20], frame[21], frame[22], frame[23],
    ]);
    if ZYGOTE_HEADER_BYTES + pay_len > frame.len() {
        return Err("truncated zygote command payload");
    }
    let pay = &frame[ZYGOTE_HEADER_BYTES..ZYGOTE_HEADER_BYTES + pay_len];
    let mut pos = 0usize;
    match op {
        CMD_SPAWN => {
            let program = read_len_str(pay, &mut pos)?;
            let home_subpath = read_len_str(pay, &mut pos)?;
            let mounts_csv = read_len_str(pay, &mut pos)?;
            let open_file = read_len_str(pay, &mut pos)?;
            if pos + 4 > pay.len() {
                return Err("missing mem_limit_mib in CMD_SPAWN");
            }
            let mem_limit_mib =
                u32::from_le_bytes([pay[pos], pay[pos + 1], pay[pos + 2], pay[pos + 3]]);
            pos += 4;
            let (wine_exe, wine_workdir, wine_args) = if pos < pay.len() {
                let exe = read_len_str(pay, &mut pos)?;
                let wd = read_len_str(pay, &mut pos)?;
                let args = read_len_str(pay, &mut pos)?;
                (exe, wd, args)
            } else {
                ("", "", "")
            };
            Ok(DecodedCommandRefs::Spawn {
                app_id,
                surface_id: arg0,
                flags: arg1,
                mem_limit_mib,
                program,
                home_subpath,
                mounts_csv,
                open_file,
                wine_exe,
                wine_workdir,
                wine_args,
            })
        }
        CMD_KILL => Ok(DecodedCommandRefs::Kill { app_id }),
        CMD_FOCUS => Ok(DecodedCommandRefs::Focus { app_id }),
        CMD_OPEN_FILE => {
            let grant_path = read_len_str(pay, &mut pos)?;
            Ok(DecodedCommandRefs::OpenFile { app_id, grant_path })
        }
        CMD_SHUTDOWN => Ok(DecodedCommandRefs::Shutdown),
        _ => Err("unknown zygote command opcode"),
    }
}

/// Decodes a [`ZygoteCommand`] into `out`, reusing existing `String` capacity when variants match.
pub fn decode_command_into(frame: &[u8], out: &mut ZygoteCommand) -> Result<(), &'static str> {
    let assign_str = |dst: &mut String, src: &str| {
        dst.clear();
        dst.push_str(src);
    };
    match (parse_command_refs(frame)?, out) {
        (
            DecodedCommandRefs::Spawn {
                app_id,
                surface_id,
                flags,
                mem_limit_mib,
                program,
                home_subpath,
                mounts_csv,
                open_file,
                wine_exe,
                wine_workdir,
                wine_args,
            },
            ZygoteCommand::Spawn {
                app_id: d_app_id,
                surface_id: d_surface_id,
                flags: d_flags,
                mem_limit_mib: d_mem,
                program: d_prog,
                home_subpath: d_home,
                mounts_csv: d_mounts,
                open_file: d_open,
                wine_exe: d_exe,
                wine_workdir: d_wd,
                wine_args: d_args,
            },
        ) => {
            *d_app_id = app_id;
            *d_surface_id = surface_id;
            *d_flags = flags;
            *d_mem = mem_limit_mib;
            assign_str(d_prog, program);
            assign_str(d_home, home_subpath);
            assign_str(d_mounts, mounts_csv);
            assign_str(d_open, open_file);
            assign_str(d_exe, wine_exe);
            assign_str(d_wd, wine_workdir);
            assign_str(d_args, wine_args);
        }
        (
            DecodedCommandRefs::OpenFile { app_id, grant_path },
            ZygoteCommand::OpenFile {
                app_id: d_app_id,
                grant_path: d_grant,
            },
        ) => {
            *d_app_id = app_id;
            assign_str(d_grant, grant_path);
        }
        (refs, dst) => {
            *dst = match refs {
                DecodedCommandRefs::Spawn {
                    app_id,
                    surface_id,
                    flags,
                    mem_limit_mib,
                    program,
                    home_subpath,
                    mounts_csv,
                    open_file,
                    wine_exe,
                    wine_workdir,
                    wine_args,
                } => ZygoteCommand::Spawn {
                    app_id,
                    surface_id,
                    flags,
                    mem_limit_mib,
                    program: String::from(program),
                    home_subpath: String::from(home_subpath),
                    mounts_csv: String::from(mounts_csv),
                    open_file: String::from(open_file),
                    wine_exe: String::from(wine_exe),
                    wine_workdir: String::from(wine_workdir),
                    wine_args: String::from(wine_args),
                },
                DecodedCommandRefs::Kill { app_id } => ZygoteCommand::Kill { app_id },
                DecodedCommandRefs::Focus { app_id } => ZygoteCommand::Focus { app_id },
                DecodedCommandRefs::OpenFile { app_id, grant_path } => ZygoteCommand::OpenFile {
                    app_id,
                    grant_path: String::from(grant_path),
                },
                DecodedCommandRefs::Shutdown => ZygoteCommand::Shutdown,
            };
        }
    }
    Ok(())
}

/// Decodes a [`ZygoteCommand`] from wire bytes (used in tests and host verification).
pub fn decode_command(frame: &[u8]) -> Result<ZygoteCommand, &'static str> {
    let mut cmd = ZygoteCommand::Shutdown;
    decode_command_into(frame, &mut cmd)?;
    Ok(cmd)
}

/// Decodes a guest -> host [`ZygoteEvent`] directly into `out`, reusing `Error.message`
/// capacity for zero steady-state heap allocations.
pub fn decode_event_into(frame: &[u8], out: &mut ZygoteEvent) -> Result<(), &'static str> {
    if frame.len() < ZYGOTE_HEADER_BYTES {
        return Err("zygote event frame too short");
    }
    let magic = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]);
    if magic != ZYGOTE_MAGIC {
        return Err("bad zygote event magic");
    }
    let op = u16::from_le_bytes([frame[4], frame[5]]);
    let pay_len = u16::from_le_bytes([frame[6], frame[7]]) as usize;
    let app_id = u32::from_le_bytes([frame[8], frame[9], frame[10], frame[11]]);
    let arg1 = u32::from_le_bytes([frame[12], frame[13], frame[14], frame[15]]);
    let arg0 = u64::from_le_bytes([
        frame[16], frame[17], frame[18], frame[19], frame[20], frame[21], frame[22], frame[23],
    ]);
    if ZYGOTE_HEADER_BYTES + pay_len > frame.len() {
        return Err("truncated zygote event payload");
    }
    let pay = &frame[ZYGOTE_HEADER_BYTES..ZYGOTE_HEADER_BYTES + pay_len];
    match op {
        EVT_SPAWNED => {
            *out = ZygoteEvent::Spawned {
                app_id,
                guest_pid: arg0 as u32,
                spawn_us: arg1,
            };
            Ok(())
        }
        EVT_EXITED => {
            *out = ZygoteEvent::Exited {
                app_id,
                exit_code: arg0 as i32,
            };
            Ok(())
        }
        EVT_ERROR => {
            let msg = core::str::from_utf8(pay).unwrap_or("zygote error");
            match out {
                ZygoteEvent::Error {
                    app_id: d_id,
                    errno,
                    message,
                } => {
                    *d_id = app_id;
                    *errno = arg0 as i32;
                    message.clear();
                    message.push_str(msg);
                }
                _ => {
                    *out = ZygoteEvent::Error {
                        app_id,
                        errno: arg0 as i32,
                        message: String::from(msg),
                    };
                }
            }
            Ok(())
        }
        _ => Err("unknown zygote event opcode"),
    }
}

/// Decodes a guest -> host [`ZygoteEvent`] sent via `HC_ZYGOTE_EVENT`.
pub fn decode_event(frame: &[u8]) -> Result<ZygoteEvent, &'static str> {
    let mut evt = ZygoteEvent::Exited {
        app_id: 0,
        exit_code: 0,
    };
    decode_event_into(frame, &mut evt)?;
    Ok(evt)
}

/// Lifecycle state of one spawned application inside a shared Zygote host VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZygoteAppState {
    Spawning,
    Running,
    Exited(i32),
    Failed(i32),
}

/// Metadata tracked by the host for one application running inside a shared Zygote VM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZygoteAppRecord {
    pub app_id: u32,
    pub surface_id: u64,
    pub catalog_index: Option<usize>,
    pub program: String,
    pub label: String,
    pub guest_pid: u32,
    pub spawn_us: u32,
    pub state: ZygoteAppState,
}

impl ZygoteAppRecord {
    fn is_active(&self) -> bool {
        matches!(
            self.state,
            ZygoteAppState::Spawning | ZygoteAppState::Running
        )
    }
}

/// Exact VM-level capabilities and policy active on a running warm shared Zygote host VM.
///
/// A launch entry may reuse a warm host ONLY when every VM-level capability matches the
/// running host exactly, because per-process env flags inside the guest cannot revoke
/// VM-level devices, network access, clipboard policy, or VFS grant permissions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZygoteHostCaps {
    pub web: bool,
    pub audio: bool,
    pub vfs_ro: bool,
    pub allow_grants: bool,
    pub clipboard_policy: ClipboardPolicy,
    pub render: Option<Backend>,
    pub nvenc: bool,
    pub vrbus: bool,
    pub openvr: Option<OpenVrRuntime>,
    pub extra: Option<Ports>,
    pub vr_grant: Option<VrPeerGrant>,
    pub home_dir: Option<String>,
    pub mounts: Vec<ContainerMount>,
}

impl Default for ZygoteHostCaps {
    fn default() -> Self {
        Self {
            web: false,
            audio: false,
            vfs_ro: false,
            allow_grants: true,
            clipboard_policy: ClipboardPolicy::Manual,
            render: None,
            nvenc: false,
            vrbus: false,
            openvr: None,
            extra: None,
            vr_grant: None,
            home_dir: None,
            mounts: Vec::new(),
        }
    }
}

impl ZygoteHostCaps {
    pub fn from_entry(entry: &Entry) -> Self {
        let mut caps = Self::default();
        caps.copy_from_entry(entry);
        caps
    }

    /// Copies all VM-level caps, home dir, and mounts from `entry` directly into `self`, reusing
    /// existing `home_dir` and `mounts` capacities for zero steady-state heap allocations.
    pub fn copy_from_entry(&mut self, entry: &Entry) {
        self.web = entry.web;
        self.audio = entry.audio;
        self.vfs_ro = entry.vfs_ro;
        self.allow_grants = entry.allow_grants;
        self.clipboard_policy = entry.clipboard_policy;
        self.render = entry.render;
        self.nvenc = entry.nvenc;
        self.vrbus = entry.vrbus;
        self.openvr = entry.openvr;
        self.extra = entry.extra;
        self.vr_grant = entry.vr_grant;
        match (&mut self.home_dir, &entry.home_dir) {
            (Some(dst), Some(src)) => {
                dst.clear();
                dst.push_str(src);
            }
            (slot, Some(src)) => *slot = Some(String::from(src.as_str())),
            (slot, None) => *slot = None,
        }
        let target_len = entry.mounts.len();
        self.mounts
            .reserve(target_len.saturating_sub(self.mounts.len()));
        for (i, src) in entry.mounts.iter().enumerate() {
            if let Some(dst) = self.mounts.get_mut(i) {
                dst.alias.clear();
                dst.alias.push_str(&src.alias);
                dst.host_path.clear();
                dst.host_path.push_str(&src.host_path);
                dst.mode = src.mode;
            } else {
                self.mounts.push(src.clone());
            }
        }
        self.mounts.truncate(target_len);
    }

    /// Returns `true` strictly when `entry` matches all VM-level caps, home dir, and mounts
    /// without allocating or cloning.
    pub fn matches_entry(&self, entry: &Entry) -> bool {
        self.web == entry.web
            && self.audio == entry.audio
            && self.vfs_ro == entry.vfs_ro
            && self.allow_grants == entry.allow_grants
            && self.clipboard_policy == entry.clipboard_policy
            && self.render == entry.render
            && self.nvenc == entry.nvenc
            && self.vrbus == entry.vrbus
            && self.openvr == entry.openvr
            && self.extra == entry.extra
            && self.vr_grant == entry.vr_grant
            && self.home_dir == entry.home_dir
            && self.mounts == entry.mounts
    }
}

/// A program that runs in the saved memory of a shared guest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedApp {
    pub app_id: u32,
    pub guest_pid: u32,
    pub program: String,
    pub label: String,
}

/// The state of a group at the moment of a save. The guest does not report it again after its wake.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SavedGroup {
    pub capabilities: u32,
    pub next_app_id: u32,
    pub apps: Vec<SavedApp>,
}

impl SavedGroup {
    pub fn has(&self, program: &str) -> bool {
        self.apps.iter().any(|app| app.program == program)
    }
}

/// Per-share-group host state machine managing command queueing and active app slots.
#[derive(Clone, Debug)]
pub struct ZygoteGroupTable {
    pub group: String,
    pub image: String,
    pub generation: u64,
    pub host_caps: ZygoteHostCaps,
    pub ready: bool,
    pub capabilities: u32,
    pub total_spawns: u64,
    pub last_spawn_us: u32,
    /// The host starts for an application and ends with the last one. Its queue is open before the
    /// guest is ready.
    pub on_demand: bool,
    /// CranOS wakes the guest with this launch, and nobody asked for its program. It ends when the kept
    /// guest runs other programs.
    pub wakes_with: Option<u32>,
    closing: bool,
    next_app_id: u32,
    queue: VecDeque<ZygoteCommand>,
    apps: Vec<ZygoteAppRecord>,
}

/// A person opened `program` in a guest that CranOS prepared for another program of the same group.
/// `ordered` is the answer to the start of `program`, `table` the group after it. The other programs end.
/// A guest can end between the order and this call. Then no window comes, and the caller starts another guest.
pub fn keep_only(
    table: Option<&mut ZygoteGroupTable>,
    program: &str,
    ordered: Result<(), String>,
) -> Result<(), String> {
    ordered?;
    let table = table.ok_or_else(|| String::from("its guest has ended"))?;
    for app in &table.apps {
        if app.is_active() && app.program != program {
            table
                .queue
                .push_back(ZygoteCommand::Kill { app_id: app.app_id });
        }
    }
    Ok(())
}

impl ZygoteGroupTable {
    pub fn new(group: String, image: String, generation: u64) -> Self {
        Self::new_with_caps(group, image, generation, ZygoteHostCaps::default())
    }

    pub fn new_with_caps(
        group: String,
        image: String,
        generation: u64,
        host_caps: ZygoteHostCaps,
    ) -> Self {
        Self {
            group,
            image,
            generation,
            host_caps,
            ready: false,
            capabilities: 0,
            total_spawns: 0,
            last_spawn_us: 0,
            on_demand: false,
            wakes_with: None,
            closing: false,
            next_app_id: 1,
            queue: VecDeque::new(),
            apps: Vec::new(),
        }
    }

    /// Captures the saveable group snapshot directly into `out`, reusing `out.apps` and inner
    /// `SavedApp.{program, label}` `String` capacities for zero steady-state allocations.
    /// Returns `false` without mutating `out` when the group is not cleanly saveable.
    pub fn saved_into(&self, out: &mut SavedGroup) -> bool {
        if !self.ready || self.closing || !self.queue.is_empty() {
            return false;
        }
        let mut active_count = 0usize;
        for app in &self.apps {
            if app.is_active() {
                if app.state != ZygoteAppState::Running {
                    return false;
                }
                active_count += 1;
            }
        }
        if active_count == 0 {
            return false;
        }
        out.capabilities = self.capabilities;
        out.next_app_id = self.next_app_id;
        out.apps
            .reserve(active_count.saturating_sub(out.apps.len()));
        let mut write = 0usize;
        for app in self.active_apps() {
            if let Some(dst) = out.apps.get_mut(write) {
                dst.app_id = app.app_id;
                dst.guest_pid = app.guest_pid;
                dst.program.clear();
                dst.program.push_str(&app.program);
                dst.label.clear();
                dst.label.push_str(&app.label);
            } else {
                out.apps.push(SavedApp {
                    app_id: app.app_id,
                    guest_pid: app.guest_pid,
                    program: app.program.clone(),
                    label: app.label.clone(),
                });
            }
            write += 1;
        }
        out.apps.truncate(write);
        true
    }

    /// The state for the saved memory. `None` while the guest starts or ends a program: the copy would
    /// miss it.
    pub fn saved(&self) -> Option<SavedGroup> {
        let mut out = SavedGroup::default();
        self.saved_into(&mut out).then_some(out)
    }

    /// Zero-allocation steady-state variant of [`Self::continue_from`] that reuses caller-provided
    /// `scratch` and `self.apps` `ZygoteAppRecord` string capacities and stack-inline launch
    /// tracking for up to [`MAX_ZYGOTE_APPS_PER_GROUP`] queued launches.
    pub fn continue_from_into(
        &mut self,
        saved: &SavedGroup,
        surface_id: u64,
        prepared: bool,
        scratch: &mut Vec<ZygoteAppRecord>,
    ) -> Option<u32> {
        let mut next = saved.next_app_id;
        let old = saved.apps.len();
        scratch.reserve(old.saturating_sub(scratch.len()));
        for (i, app) in saved.apps.iter().enumerate() {
            if let Some(dst) = scratch.get_mut(i) {
                dst.app_id = app.app_id;
                dst.surface_id = surface_id;
                dst.catalog_index = None;
                dst.program.clear();
                dst.program.push_str(&app.program);
                dst.label.clear();
                dst.label.push_str(&app.label);
                dst.guest_pid = app.guest_pid;
                dst.spawn_us = 0;
                dst.state = ZygoteAppState::Running;
            } else {
                scratch.push(ZygoteAppRecord {
                    app_id: app.app_id,
                    surface_id,
                    catalog_index: None,
                    program: app.program.clone(),
                    label: app.label.clone(),
                    guest_pid: app.guest_pid,
                    spawn_us: 0,
                    state: ZygoteAppState::Running,
                });
            }
        }
        scratch.truncate(old);

        let mut asked_inline = [0u32; MAX_ZYGOTE_APPS_PER_GROUP];
        let mut asked_inline_len = 0usize;
        let mut asked_spill: Vec<u32> = Vec::new();
        let mut numbers_inline = [(0u32, 0u32); MAX_ZYGOTE_APPS_PER_GROUP];
        let mut numbers_inline_len = 0usize;
        let mut numbers_spill: Vec<(u32, u32)> = Vec::new();
        let mut shown = None;

        let queued_len = self.queue.len();
        for _ in 0..queued_len {
            let Some(mut command) = self.queue.pop_front() else {
                break;
            };
            match &mut command {
                ZygoteCommand::Spawn {
                    app_id,
                    program,
                    open_file,
                    ..
                } => {
                    let Some(at) = self.apps.iter().position(|app| app.app_id == *app_id) else {
                        continue;
                    };
                    let mut record = self.apps.swap_remove(at);
                    let running = scratch[..old]
                        .iter_mut()
                        .find(|app| app.program == *program);
                    shown = running.as_ref().map(|running| running.app_id);
                    if let Some(running) = running.filter(|_| open_file.is_empty()) {
                        if asked_inline_len < MAX_ZYGOTE_APPS_PER_GROUP {
                            asked_inline[asked_inline_len] = running.app_id;
                            asked_inline_len += 1;
                        } else {
                            asked_spill.push(running.app_id);
                        }
                        if numbers_inline_len < MAX_ZYGOTE_APPS_PER_GROUP {
                            numbers_inline[numbers_inline_len] = (*app_id, running.app_id);
                            numbers_inline_len += 1;
                        } else {
                            numbers_spill.push((*app_id, running.app_id));
                        }
                        running.catalog_index = record.catalog_index;
                        running.label = record.label;
                        continue;
                    }
                    if self.wakes_with == Some(*app_id) && old > 0 {
                        continue;
                    }
                    if numbers_inline_len < MAX_ZYGOTE_APPS_PER_GROUP {
                        numbers_inline[numbers_inline_len] = (*app_id, next);
                        numbers_inline_len += 1;
                    } else {
                        numbers_spill.push((*app_id, next));
                    }
                    (record.app_id, *app_id) = (next, next);
                    next = next.saturating_add(1);
                    scratch.push(record);
                }
                ZygoteCommand::Kill { app_id }
                | ZygoteCommand::Focus { app_id }
                | ZygoteCommand::OpenFile { app_id, .. } => {
                    let mapped = numbers_inline[..numbers_inline_len]
                        .iter()
                        .chain(numbers_spill.iter())
                        .find(|(before, _)| before == app_id)
                        .map(|(_, new)| *new);
                    let Some(new) = mapped else {
                        continue;
                    };
                    *app_id = new;
                }
                ZygoteCommand::Shutdown => {}
            }
            self.queue.push_back(command);
        }
        if prepared {
            // The new programs start first, because the guest ends with its last program.
            for app in &scratch[..old] {
                let id = app.app_id;
                let was_asked =
                    asked_inline[..asked_inline_len].contains(&id) || asked_spill.contains(&id);
                if !was_asked {
                    self.queue.push_back(ZygoteCommand::Kill { app_id: id });
                }
            }
        }
        core::mem::swap(&mut self.apps, scratch);
        self.next_app_id = next;
        self.mark_ready(saved.capabilities);
        shown
    }

    /// The guest continues with these programs. A launch that waits for the guest gets a number after them.
    /// A launch without a file ends here when its program runs already. `prepared`: nothing of a person is in
    /// the programs, so the ones that nobody asked for end. Returns the program that the person started last,
    /// when it runs already. It can be behind another one.
    pub fn continue_from(
        &mut self,
        saved: &SavedGroup,
        surface_id: u64,
        prepared: bool,
    ) -> Option<u32> {
        let mut scratch = Vec::with_capacity(saved.apps.len());
        self.continue_from_into(saved, surface_id, prepared, &mut scratch)
    }

    pub fn mark_ready(&mut self, capabilities: u32) {
        self.ready = true;
        self.capabilities = capabilities;
    }

    /// A late hello must never deliver a launch after the user cancelled the whole group.
    /// A ready supervisor can already have running programs that need a normal close.
    pub fn cancel_before_ready(&mut self) -> bool {
        if self.ready {
            return false;
        }
        self.begin_shutdown();
        self.apps.clear();
        true
    }

    /// Stops the guest. It takes no more applications.
    pub fn begin_shutdown(&mut self) {
        if !self.closing {
            self.closing = true;
            self.queue.clear();
            self.enqueue_shutdown();
        }
    }

    pub fn is_closing(&self) -> bool {
        self.closing
    }

    pub fn is_running(&self, program: &str) -> bool {
        self.apps
            .iter()
            .any(|a| a.program == program && a.is_active())
    }

    pub fn active_apps(&self) -> impl Iterator<Item = &ZygoteAppRecord> {
        self.apps.iter().filter(|a| a.is_active())
    }

    pub fn active_app_count(&self) -> usize {
        self.active_apps().count()
    }

    pub fn apps(&self) -> &[ZygoteAppRecord] {
        &self.apps
    }

    /// Resolves the installed application label for a spawned `app_id` (`launch_id`).
    pub fn app_label(&self, app_id: u32) -> Option<&str> {
        self.apps
            .iter()
            .find(|a| a.app_id == app_id)
            .map(|a| a.label.as_str())
    }

    pub fn has_pending_commands(&self) -> bool {
        !self.queue.is_empty()
    }

    pub fn pop_command(&mut self) -> Option<ZygoteCommand> {
        self.queue.pop_front()
    }

    /// Allocates an `app_id`, records the spawning application, and enqueues `CMD_SPAWN`.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_spawn(
        &mut self,
        surface_id: u64,
        catalog_index: Option<usize>,
        program: String,
        label: String,
        flags: u32,
        mem_limit_mib: u32,
        home_subpath: String,
        mounts_csv: String,
        open_file: String,
    ) -> Result<u32, &'static str> {
        self.enqueue_spawn_with_wine(
            surface_id,
            catalog_index,
            program,
            label,
            flags,
            mem_limit_mib,
            home_subpath,
            mounts_csv,
            open_file,
            String::new(),
            String::new(),
            String::new(),
        )
    }

    /// Allocates an `app_id` and enqueues `CMD_SPAWN` with explicit Wine executable/workdir/args
    /// kept completely separate from `open_file`.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_spawn_with_wine(
        &mut self,
        surface_id: u64,
        catalog_index: Option<usize>,
        program: String,
        label: String,
        flags: u32,
        mem_limit_mib: u32,
        home_subpath: String,
        mounts_csv: String,
        open_file: String,
        wine_exe: String,
        wine_workdir: String,
        wine_args: String,
    ) -> Result<u32, &'static str> {
        if self.closing {
            return Err("The container closes now. Try again in a few seconds.");
        }
        if !self.ready && !self.on_demand {
            return Err("zygote group host is not ready");
        }
        if self.active_app_count() >= MAX_ZYGOTE_APPS_PER_GROUP {
            return Err("zygote group app limit reached");
        }
        // Validate wire bounds before cloning `program` or bumping `next_app_id`.
        let _ = validate_spawn_fields(
            &program,
            &home_subpath,
            &mounts_csv,
            &open_file,
            &wine_exe,
            &wine_workdir,
            &wine_args,
        )?;
        let app_id = self.next_app_id;
        self.next_app_id = self.next_app_id.saturating_add(1);
        let cmd = ZygoteCommand::Spawn {
            app_id,
            surface_id,
            flags,
            mem_limit_mib,
            program: program.clone(),
            home_subpath,
            mounts_csv,
            open_file,
            wine_exe,
            wine_workdir,
            wine_args,
        };
        self.queue.push_back(cmd);
        self.apps.push(ZygoteAppRecord {
            app_id,
            surface_id,
            catalog_index,
            program,
            label,
            guest_pid: 0,
            spawn_us: 0,
            state: ZygoteAppState::Spawning,
        });
        Ok(app_id)
    }

    pub fn enqueue_kill(&mut self, app_id: u32) -> Result<(), &'static str> {
        if !self.apps.iter().any(|a| {
            a.app_id == app_id
                && matches!(a.state, ZygoteAppState::Spawning | ZygoteAppState::Running)
        }) {
            return Err("zygote app not active");
        }
        self.queue.push_back(ZygoteCommand::Kill { app_id });
        Ok(())
    }

    pub fn enqueue_focus(&mut self, app_id: u32) -> Result<(), &'static str> {
        if !self.apps.iter().any(|a| {
            a.app_id == app_id
                && matches!(a.state, ZygoteAppState::Spawning | ZygoteAppState::Running)
        }) {
            return Err("zygote app not active");
        }
        self.queue.push_back(ZygoteCommand::Focus { app_id });
        Ok(())
    }

    pub fn enqueue_open_file(
        &mut self,
        app_id: u32,
        grant_path: String,
    ) -> Result<(), &'static str> {
        let cmd = ZygoteCommand::OpenFile { app_id, grant_path };
        let _ = encoded_command_payload_len(&cmd)?;
        self.queue.push_back(cmd);
        Ok(())
    }

    pub fn enqueue_shutdown(&mut self) {
        self.queue.push_back(ZygoteCommand::Shutdown);
    }

    /// Applies a lifecycle event reported by `cranos_zygote` via `HC_ZYGOTE_EVENT`.
    pub fn apply_event(&mut self, event: &ZygoteEvent) -> bool {
        let known = self.record_event(event);
        if self.on_demand && self.active_app_count() == 0 {
            self.begin_shutdown();
        }
        known
    }

    fn record_event(&mut self, event: &ZygoteEvent) -> bool {
        match event {
            ZygoteEvent::Spawned {
                app_id,
                guest_pid,
                spawn_us,
            } => {
                if let Some(rec) = self.apps.iter_mut().find(|a| a.app_id == *app_id) {
                    rec.guest_pid = *guest_pid;
                    rec.spawn_us = *spawn_us;
                    rec.state = ZygoteAppState::Running;
                    self.total_spawns = self.total_spawns.saturating_add(1);
                    self.last_spawn_us = *spawn_us;
                    return true;
                }
                false
            }
            ZygoteEvent::Exited { app_id, exit_code } => {
                if let Some(rec) = self.apps.iter_mut().find(|a| a.app_id == *app_id) {
                    rec.state = ZygoteAppState::Exited(*exit_code);
                    return true;
                }
                false
            }
            ZygoteEvent::Error { app_id, errno, .. } => {
                if let Some(rec) = self.apps.iter_mut().find(|a| a.app_id == *app_id) {
                    rec.state = ZygoteAppState::Failed(*errno);
                    return true;
                }
                false
            }
        }
    }
}
