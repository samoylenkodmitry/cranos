//! Requests to a USB stick: the Bulk-Only Transport and the SCSI commands inside it.
//!
//! The host controller moves the bytes. This module knows their meaning and what to do after an
//! error. Each function waits only through its [`Wire`], so the desktop core works on between two
//! steps and a slow or broken stick stops nothing.
#![forbid(unsafe_code)]
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;

mod link;
pub use link::{Endpoint, Host, Link, Order, Trouble};

/// The largest transfer of one command. Old sticks take no longer one.
pub const PIECE: usize = 64 * 1024;
// The bytes of a command block, a status and a sense reply.
const COMMAND: usize = 31;
const STATUS: usize = 13;
const SENSE: usize = 18;
const MS: u64 = 1_000_000;

/// The end of one transfer that did not work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broken {
    /// The transfer failed, or the stick gave no answer in time.
    Failed,
    /// The stick is no longer there.
    Gone,
}

pub type Moved<T> = core::result::Result<T, Broken>;

/// The two bulk endpoints of a stick. A stick can end a transfer early with a stall. The wire then
/// clears the stall and tells how much it moved.
pub trait Wire {
    fn output(&mut self, data: &[u8], limit_ns: u64) -> impl Future<Output = Moved<usize>>;
    fn input(&mut self, len: usize, limit_ns: u64) -> impl Future<Output = Moved<Vec<u8>>>;
    /// Reads `len` incoming bytes directly into caller-owned `dst` (cleared and resized),
    /// avoiding per-command heap allocations when implemented by a buffered transport.
    fn input_into(
        &mut self,
        len: usize,
        limit_ns: u64,
        dst: &mut Vec<u8>,
    ) -> impl Future<Output = Moved<()>> {
        async move {
            let got = self.input(len, limit_ns).await?;
            dst.clear();
            dst.extend_from_slice(&got);
            Ok(())
        }
    }
    /// Brings both sides back to the point before a command.
    fn reset(&mut self) -> impl Future<Output = Moved<()>>;
    fn pause(&mut self, ns: u64) -> impl Future<Output = ()>;
    /// A number that the last commands did not have.
    fn tag(&mut self) -> u32;
}

/// Reusable scratch buffers for zero-allocation [`read_into`] USB mass-storage transfers.
#[derive(Clone, Debug, Default)]
pub struct ReadBuffers {
    data: Vec<u8>,
    status: Vec<u8>,
    sense: Vec<u8>,
}

impl ReadBuffers {
    pub const fn new() -> Self {
        Self {
            data: Vec::new(),
            status: Vec::new(),
            sense: Vec::new(),
        }
    }

    /// Pre-allocates sector, status, and sense scratch buffers for [`read_into`].
    pub fn with_capacity(sector_bytes: usize) -> Self {
        Self {
            data: Vec::with_capacity(sector_bytes),
            status: Vec::with_capacity(STATUS),
            sense: Vec::with_capacity(SENSE),
        }
    }
}

/// Why a request failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    Gone,
    /// The card in the reader is another one, or it is gone.
    Changed,
    /// The stick reported an error or did not answer.
    Broken,
    /// The request does not lie on the stick.
    Bounds,
}

impl Fault {
    pub const fn text(self) -> &'static str {
        match self {
            Self::Gone => "the USB disk is gone",
            Self::Changed => "the USB disk has another card",
            Self::Broken => "the USB disk reported an error",
            Self::Bounds => "USB request past the end of the disk",
        }
    }
}

type Result<T> = core::result::Result<T, Fault>;

/// What a stick said about itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    pub name: String,
    pub sector: usize,
    pub sectors: u64,
}

struct Command<'a> {
    block: &'a [u8],
    // The bytes that the stick sends.
    len: usize,
    // The stick can use this time for the data and once more for the status.
    limit_ns: u64,
}

// The parts of an error report that matter here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sense {
    key: u8,
    code: u8,
}

const NOT_READY: u8 = 2;
const ILLEGAL_REQUEST: u8 = 5;
const UNIT_ATTENTION: u8 = 6;
const NO_MEDIUM: u8 = 0x3A;
const MEDIUM_CHANGED: u8 = 0x28;

// Sends one command and reads its status. After `Err(Broken::Failed)` the stick is reset.
async fn exchange_into(
    wire: &mut impl Wire,
    command: &Command<'_>,
    data: &mut Vec<u8>,
    status: &mut Vec<u8>,
) -> Moved<bool> {
    match steps_into(wire, command, data, status).await {
        Err(Broken::Failed) => {
            wire.reset().await?;
            Err(Broken::Failed)
        }
        other => other,
    }
}

async fn steps_into(
    wire: &mut impl Wire,
    command: &Command<'_>,
    data: &mut Vec<u8>,
    status: &mut Vec<u8>,
) -> Moved<bool> {
    let tag = wire.tag();
    let len = command.len;
    let mut wrapper = [0; COMMAND];
    wrapper[..4].copy_from_slice(b"USBC");
    wrapper[4..8].copy_from_slice(&tag.to_le_bytes());
    wrapper[8..12].copy_from_slice(&(len as u32).to_le_bytes());
    wrapper[12] = u8::from(len != 0) << 7;
    wrapper[14] = command.block.len() as u8;
    wrapper[15..15 + command.block.len()].copy_from_slice(command.block);
    if wire.output(&wrapper, 5_000 * MS).await? != COMMAND {
        return Err(Broken::Failed);
    }
    data.clear();
    if len != 0 {
        wire.input_into(len, command.limit_ns, data).await?;
    }
    wire.input_into(STATUS, command.limit_ns, status).await?;
    if status.is_empty() {
        // Some sticks put a stall or an empty packet before the status.
        wire.input_into(STATUS, command.limit_ns, status).await?;
    }
    let answers =
        status.len() == STATUS && status[..4] == *b"USBS" && status[4..8] == tag.to_le_bytes();
    let missing = if answers {
        u32::from_le_bytes([status[8], status[9], status[10], status[11]]) as usize
    } else {
        0
    };
    match status.get(12) {
        // The caller decides whether less bytes are enough.
        Some(0) if answers && missing <= len => {
            data.truncate(len - missing);
            Ok(true)
        }
        Some(1) if answers => Ok(false),
        _ => Err(Broken::Failed),
    }
}

async fn sense_into(
    wire: &mut impl Wire,
    sense_buf: &mut Vec<u8>,
    status: &mut Vec<u8>,
) -> Moved<Sense> {
    let block = [0x03, 0, 0, 0, SENSE as u8, 0];
    let command = Command {
        block: &block,
        len: SENSE,
        limit_ns: 5_000 * MS,
    };
    Ok(
        match exchange_into(wire, &command, sense_buf, status).await? {
            true if sense_buf.len() >= 13 && sense_buf[0] & 0x7E == 0x70 => Sense {
                key: sense_buf[2] & 0xF,
                code: sense_buf[12],
            },
            _ => Sense {
                key: u8::MAX,
                code: 0,
            },
        },
    )
}

// Sends a command until it works or a later try cannot help. Returns `Ok(false)` when unknown.
async fn run_into(
    wire: &mut impl Wire,
    command: Command<'_>,
    opening: bool,
    bufs: &mut ReadBuffers,
) -> Result<bool> {
    let mut errors = 0;
    let mut waits = 0;
    loop {
        let sense = match exchange_into(wire, &command, &mut bufs.data, &mut bufs.status).await {
            Ok(true) => return Ok(true),
            Ok(false) => sense_into(wire, &mut bufs.sense, &mut bufs.status).await,
            Err(broken) => Err(broken),
        };
        match sense {
            Err(Broken::Gone) => return Err(Fault::Gone),
            // The stick finished the command.
            Ok(Sense { key: 0 | 1, .. }) if command.len == 0 => {
                bufs.data.clear();
                return Ok(true);
            }
            Ok(Sense {
                key: NOT_READY | UNIT_ATTENTION,
                code: NO_MEDIUM,
            }) => return Err(Fault::Changed),
            Ok(Sense {
                key: UNIT_ATTENTION,
                code: MEDIUM_CHANGED,
            }) if !opening => return Err(Fault::Changed),
            Ok(Sense {
                key: ILLEGAL_REQUEST,
                ..
            }) => return Ok(false),
            // The stick starts.
            Ok(Sense {
                key: NOT_READY | UNIT_ATTENTION,
                ..
            }) if waits < 50 => waits += 1,
            _ if errors < 2 => errors += 1,
            _ => return Err(Fault::Broken),
        }
        wire.pause(100 * MS).await;
    }
}

fn be32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn format_inquiry_name(raw: &[u8]) -> String {
    let mut name = String::with_capacity(raw.len());
    let mut need_space = false;
    for &b in raw {
        if b.is_ascii_graphic() {
            if need_space && !name.is_empty() {
                name.push(' ');
            }
            need_space = false;
            name.push(b as char);
        } else {
            need_space = true;
        }
    }
    name
}

/// Asks a new stick for its name and its size.
pub async fn open(wire: &mut impl Wire) -> Result<Shape> {
    let ask = |block, len| Command {
        block,
        len,
        limit_ns: 5_000 * MS,
    };
    let mut bufs = ReadBuffers::with_capacity(36);
    let has_about = run_into(wire, ask(&[0x12, 0, 0, 0, 36, 0], 36), true, &mut bufs).await?;
    let name = if has_about {
        format_inquiry_name(bufs.data.get(8..32).unwrap_or_default())
    } else {
        String::new()
    };

    let _ = run_into(wire, ask(&[0; 6], 0), true, &mut bufs).await?;
    if !run_into(
        wire,
        ask(&[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0], 8),
        true,
        &mut bufs,
    )
    .await?
        || bufs.data.len() != 8
    {
        return Err(Fault::Broken);
    }
    let (mut last, mut sector) = (u64::from(be32(&bufs.data)), be32(&bufs.data[4..]) as usize);
    if last == u64::from(u32::MAX) {
        let long = [0x9E, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0];
        if !run_into(wire, ask(&long, 32), true, &mut bufs).await? || bufs.data.len() < 12 {
            return Err(Fault::Broken);
        }
        last = u64::from(be32(&bufs.data)) << 32 | u64::from(be32(&bufs.data[4..]));
        sector = be32(&bufs.data[8..]) as usize;
    }
    if !sector.is_power_of_two() || !(512..=4096).contains(&sector) || last == u64::MAX {
        return Err(Fault::Broken);
    }
    Ok(Shape {
        name,
        sector,
        sectors: last + 1,
    })
}

// The command that reads whole sectors, and its length.
fn read_command(first: u64, count: usize) -> ([u8; 16], usize) {
    let mut block = [0; 16];
    if let (Ok(short), true) = (
        u32::try_from(first),
        first + count as u64 <= u64::from(u32::MAX),
    ) {
        block[0] = 0x28;
        block[2..6].copy_from_slice(&short.to_be_bytes());
        block[7..9].copy_from_slice(&(count as u16).to_be_bytes());
        (block, 10)
    } else {
        block[0] = 0x88;
        block[2..10].copy_from_slice(&first.to_be_bytes());
        block[10..14].copy_from_slice(&(count as u32).to_be_bytes());
        (block, 16)
    }
}

async fn read_sectors_into(
    wire: &mut impl Wire,
    shape: &Shape,
    first: u64,
    count: usize,
    bufs: &mut ReadBuffers,
) -> Result<()> {
    let (block, size) = read_command(first, count);
    let len = count * shape.sector;
    let command = Command {
        block: &block[..size],
        len,
        limit_ns: 10_000 * MS,
    };
    if !run_into(wire, command, false, bufs).await? || bufs.data.len() != len {
        return Err(Fault::Broken);
    }
    Ok(())
}

// The sectors of the next command: the first one, their number, and the bytes before the request.
fn piece(shape: &Shape, offset: u64, len: usize) -> Result<(u64, usize, usize)> {
    let sector = shape.sector as u64;
    let end = offset.checked_add(len as u64).ok_or(Fault::Bounds)?;
    if end > shape.sectors.saturating_mul(sector) {
        return Err(Fault::Bounds);
    }
    let before = (offset % sector) as usize;
    Ok((
        offset / sector,
        (before + len).min(PIECE).div_ceil(shape.sector),
        before,
    ))
}

/// Reads `len` bytes from the stick at byte `offset` directly into `out` using reusable `bufs`,
/// avoiding per-command heap allocations once `out` and `bufs` have capacity.
pub async fn read_into(
    wire: &mut impl Wire,
    shape: &Shape,
    mut offset: u64,
    len: usize,
    out: &mut Vec<u8>,
    bufs: &mut ReadBuffers,
) -> Result<()> {
    out.clear();
    out.reserve(len);
    while out.len() < len {
        let rest = len - out.len();
        let (first, count, before) = piece(shape, offset, rest)?;
        read_sectors_into(wire, shape, first, count, bufs).await?;
        let part = &bufs.data[before..bufs.data.len().min(before + rest)];
        out.extend_from_slice(part);
        offset += part.len() as u64;
    }
    Ok(())
}

/// Reads any bytes of the stick.
pub async fn read(wire: &mut impl Wire, shape: &Shape, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(len);
    let mut bufs = ReadBuffers::with_capacity(PIECE.min(len.saturating_add(shape.sector)));
    read_into(wire, shape, offset, len, &mut data, &mut bufs).await?;
    Ok(data)
}
