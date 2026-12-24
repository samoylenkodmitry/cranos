//! Requests to a USB stick: the Bulk-Only Transport and the SCSI commands inside it.
//!
//! The host controller moves the bytes. This module knows their meaning and what to do after an
//! error. Each function waits only through its [`Wire`], so the desktop core works on between two
//! steps and a slow or broken stick stops nothing.
use alloc::string::String;
use alloc::vec::Vec;
use core::future::Future;

mod link;
pub use link::{Endpoint, Host, Link, Order, Trouble};

/// The largest transfer of one command. Old sticks take no longer one.
pub const PIECE: usize = 64 * 1024;
/// The bytes of a command block, a status and a sense reply.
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
    /// Brings both sides back to the point before a command.
    fn reset(&mut self) -> impl Future<Output = Moved<()>>;
    fn pause(&mut self, ns: u64) -> impl Future<Output = ()>;
    /// A number that the last commands did not have.
    fn tag(&mut self) -> u32;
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
    /// The stick refuses changes. Some sticks and cards have a switch for this.
    Locked,
}

impl Fault {
    pub const fn text(self) -> &'static str {
        match self {
            Self::Gone => "the USB disk is gone",
            Self::Changed => "the USB disk has another card",
            Self::Broken => "the USB disk reported an error",
            Self::Bounds => "USB request past the end of the disk",
            Self::Locked => "the USB disk is locked against changes",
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

/// The bytes of a command.
#[derive(Clone, Copy)]
enum Data<'a> {
    /// The stick sends so many bytes.
    From(usize),
    To(&'a [u8]),
}

struct Command<'a> {
    block: &'a [u8],
    data: Data<'a>,
    /// The stick can use this time for the data and once more for the status.
    limit_ns: u64,
}

impl Command<'_> {
    const fn len(&self) -> usize {
        match self.data {
            Data::From(len) => len,
            Data::To(data) => data.len(),
        }
    }
}

enum Answer {
    /// The bytes from the stick.
    Good(Vec<u8>),
    /// The stick has an error report.
    Check,
}

/// The parts of an error report that matter here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Sense {
    key: u8,
    code: u8,
}

const NOT_READY: u8 = 2;
const ILLEGAL_REQUEST: u8 = 5;
const UNIT_ATTENTION: u8 = 6;
const DATA_PROTECT: u8 = 7;
const NO_MEDIUM: u8 = 0x3A;
const MEDIUM_CHANGED: u8 = 0x28;

/// Sends one command and reads its status. After `Err(Broken::Failed)` the stick is reset.
async fn exchange(wire: &mut impl Wire, command: &Command<'_>) -> Moved<Answer> {
    match steps(wire, command).await {
        Err(Broken::Failed) => {
            wire.reset().await?;
            Err(Broken::Failed)
        }
        other => other,
    }
}

async fn steps(wire: &mut impl Wire, command: &Command<'_>) -> Moved<Answer> {
    let tag = wire.tag();
    let len = command.len();
    let mut wrapper = [0; COMMAND];
    wrapper[..4].copy_from_slice(b"USBC");
    wrapper[4..8].copy_from_slice(&tag.to_le_bytes());
    wrapper[8..12].copy_from_slice(&(len as u32).to_le_bytes());
    wrapper[12] = u8::from(matches!(command.data, Data::From(1..))) << 7;
    wrapper[14] = command.block.len() as u8;
    wrapper[15..15 + command.block.len()].copy_from_slice(command.block);
    if wire.output(&wrapper, 5_000 * MS).await? != COMMAND {
        return Err(Broken::Failed);
    }
    let mut data = Vec::new();
    // A stick that takes less bytes says why in its status.
    let moved = match command.data {
        Data::From(0) | Data::To(&[]) => 0,
        Data::From(len) => {
            data = wire.input(len, command.limit_ns).await?;
            data.len()
        }
        Data::To(data) => wire.output(data, command.limit_ns).await?,
    };
    let mut status = wire.input(STATUS, command.limit_ns).await?;
    if status.is_empty() {
        // Some sticks put a stall or an empty packet before the status.
        status = wire.input(STATUS, command.limit_ns).await?;
    }
    let answers = status.len() == STATUS && status[..4] == *b"USBS" && status[4..8] == tag.to_le_bytes();
    let missing = if answers { u32::from_le_bytes([status[8], status[9], status[10], status[11]]) as usize } else { 0 };
    match status.get(12) {
        Some(0) if matches!(command.data, Data::To(_)) => {
            if answers && moved == len && missing == 0 { Ok(Answer::Good(data)) } else { Err(Broken::Failed) }
        }
        // The caller decides whether less bytes are enough.
        Some(0) if answers && missing <= len => {
            data.truncate(len - missing);
            Ok(Answer::Good(data))
        }
        Some(1) if answers => Ok(Answer::Check),
        _ => Err(Broken::Failed),
    }
}

async fn sense(wire: &mut impl Wire) -> Moved<Sense> {
    let block = [0x03, 0, 0, 0, SENSE as u8, 0];
    let command = Command { block: &block, data: Data::From(SENSE), limit_ns: 5_000 * MS };
    Ok(match exchange(wire, &command).await? {
        Answer::Good(report) if report.len() >= 13 && report[0] & 0x7E == 0x70 => {
            Sense { key: report[2] & 0xF, code: report[12] }
        }
        _ => Sense { key: u8::MAX, code: 0 },
    })
}

/// Sends a command until it works or a later try cannot help. `None`: the stick does not know it.
async fn run(wire: &mut impl Wire, command: Command<'_>, opening: bool) -> Result<Option<Vec<u8>>> {
    let mut errors = 0;
    let mut waits = 0;
    loop {
        let sense = match exchange(wire, &command).await {
            Ok(Answer::Good(data)) => return Ok(Some(data)),
            Ok(Answer::Check) => sense(wire).await,
            Err(broken) => Err(broken),
        };
        match sense {
            Err(Broken::Gone) => return Err(Fault::Gone),
            // The stick finished the command.
            Ok(Sense { key: 0 | 1, .. }) if command.len() == 0 => return Ok(Some(Vec::new())),
            Ok(Sense { key: NOT_READY | UNIT_ATTENTION, code: NO_MEDIUM }) => return Err(Fault::Changed),
            Ok(Sense { key: UNIT_ATTENTION, code: MEDIUM_CHANGED }) if !opening => return Err(Fault::Changed),
            Ok(Sense { key: DATA_PROTECT, .. }) => return Err(Fault::Locked),
            Ok(Sense { key: ILLEGAL_REQUEST, .. }) => return Ok(None),
            // The stick starts.
            Ok(Sense { key: NOT_READY | UNIT_ATTENTION, .. }) if waits < 50 => waits += 1,
            _ if errors < 2 => errors += 1,
            _ => return Err(Fault::Broken),
        }
        wire.pause(100 * MS).await;
    }
}

fn be32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// Asks a new stick for its name and its size.
pub async fn open(wire: &mut impl Wire) -> Result<Shape> {
    let ask = |block, len| Command { block, data: Data::From(len), limit_ns: 5_000 * MS };
    let about = run(wire, ask(&[0x12, 0, 0, 0, 36, 0], 36), true).await?.unwrap_or_default();
    let text: String = about.get(8..32).unwrap_or_default().iter().map(|&b| if b.is_ascii_graphic() { b as char } else { ' ' }).collect();
    let name = text.split_whitespace().collect::<Vec<_>>().join(" ");

    run(wire, ask(&[0; 6], 0), true).await?;
    let size = run(wire, ask(&[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0], 8), true).await?.filter(|reply| reply.len() == 8).ok_or(Fault::Broken)?;
    let (mut last, mut sector) = (u64::from(be32(&size)), be32(&size[4..]) as usize);
    if last == u64::from(u32::MAX) {
        let long = [0x9E, 0x10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 32, 0, 0];
        let size = run(wire, ask(&long, 32), true).await?.filter(|reply| reply.len() >= 12).ok_or(Fault::Broken)?;
        last = u64::from(be32(&size)) << 32 | u64::from(be32(&size[4..]));
        sector = be32(&size[8..]) as usize;
    }
    if !sector.is_power_of_two() || !(512..=4096).contains(&sector) || last == u64::MAX {
        return Err(Fault::Broken);
    }
    Ok(Shape { name, sector, sectors: last + 1 })
}

const READ: [u8; 2] = [0x28, 0x88];
const WRITE: [u8; 2] = [0x2A, 0x8A];

/// The command for whole sectors, and its length. `codes` has the short form and the long one.
fn sector_command(codes: [u8; 2], first: u64, count: usize) -> ([u8; 16], usize) {
    let mut block = [0; 16];
    if let (Ok(short), true) = (u32::try_from(first), first + count as u64 <= u64::from(u32::MAX)) {
        block[0] = codes[0];
        block[2..6].copy_from_slice(&short.to_be_bytes());
        block[7..9].copy_from_slice(&(count as u16).to_be_bytes());
        (block, 10)
    } else {
        block[0] = codes[1];
        block[2..10].copy_from_slice(&first.to_be_bytes());
        block[10..14].copy_from_slice(&(count as u32).to_be_bytes());
        (block, 16)
    }
}

async fn read_sectors(wire: &mut impl Wire, shape: &Shape, first: u64, count: usize) -> Result<Vec<u8>> {
    let (block, size) = sector_command(READ, first, count);
    let len = count * shape.sector;
    let command = Command { block: &block[..size], data: Data::From(len), limit_ns: 10_000 * MS };
    run(wire, command, false).await?.filter(|data| data.len() == len).ok_or(Fault::Broken)
}

/// The sectors of the next command: the first one, their number, and the bytes before the request.
fn piece(shape: &Shape, offset: u64, len: usize) -> Result<(u64, usize, usize)> {
    let sector = shape.sector as u64;
    let end = offset.checked_add(len as u64).ok_or(Fault::Bounds)?;
    if end > shape.sectors.saturating_mul(sector) {
        return Err(Fault::Bounds);
    }
    let before = (offset % sector) as usize;
    Ok((offset / sector, (before + len).min(PIECE).div_ceil(shape.sector), before))
}

/// Reads any bytes of the stick.
pub async fn read(wire: &mut impl Wire, shape: &Shape, mut offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut data = Vec::with_capacity(len);
    while data.len() < len {
        let rest = len - data.len();
        let (first, count, before) = piece(shape, offset, rest)?;
        let sectors = read_sectors(wire, shape, first, count).await?;
        let part = &sectors[before..sectors.len().min(before + rest)];
        data.extend_from_slice(part);
        offset += part.len() as u64;
    }
    Ok(data)
}

/// Writes whole sectors. The stick can keep them in its memory until [`flush`].
///
/// A command that failed is sent again. It has the same bytes and the same place, so the stick has the
/// new bytes or the old ones in each sector.
pub async fn write(wire: &mut impl Wire, shape: &Shape, mut offset: u64, mut data: &[u8]) -> Result<()> {
    if !data.len().is_multiple_of(shape.sector) || !offset.is_multiple_of(shape.sector as u64) {
        return Err(Fault::Bounds);
    }
    while !data.is_empty() {
        let (first, count, _) = piece(shape, offset, data.len())?;
        let (now, later) = data.split_at(count * shape.sector);
        let (block, size) = sector_command(WRITE, first, count);
        let command = Command { block: &block[..size], data: Data::To(now), limit_ns: 30_000 * MS };
        run(wire, command, false).await?.ok_or(Fault::Broken)?;
        offset += now.len() as u64;
        data = later;
    }
    Ok(())
}

const fn plain(block: &[u8], limit_ns: u64) -> Command<'_> {
    Command { block, data: Data::From(0), limit_ns }
}

/// Lets the stick write its memory to the flash. All bytes before this call are safe after `Ok`.
pub async fn flush(wire: &mut impl Wire) -> Result<()> {
    // A stick that does not know the command keeps nothing in its memory.
    run(wire, plain(&[0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0], 60_000 * MS), false).await.map(|_| ())
}

/// Stops a disk that turns before a person pulls it out.
pub async fn stop(wire: &mut impl Wire) -> Result<()> {
    run(wire, plain(&[0x1B, 0, 0, 0, 0, 0], 20_000 * MS), false).await.map(|_| ())
}

/// Returns true for a stick that refuses changes. A stick that does not know the question can take
/// them.
pub async fn is_locked(wire: &mut impl Wire) -> Result<bool> {
    // Many sticks answer this question only for the length that Windows uses.
    let command = Command { block: &[0x1A, 0, 0x3F, 0, 192, 0], data: Data::From(192), limit_ns: 5_000 * MS };
    match run(wire, command, false).await {
        Ok(reply) => Ok(reply.is_some_and(|reply| reply.get(2).is_some_and(|flags| flags & 0x80 != 0))),
        Err(Fault::Broken) => Ok(false),
        Err(fault) => Err(fault),
    }
}
