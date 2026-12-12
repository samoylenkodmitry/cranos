//! Each app has two code files and two small commit records. Publish the record
//! last. Its digest selects the exact code, including the revision for undo.
use crate::interactive::{Program, State};
use alloc::{format, string::String, vec::Vec};
use sha2::{Digest, Sha256};

pub const SLOTS: usize = 4;
pub const ELF_MAX: usize = 128 * 1024;
const CODE_MAX: usize = 2 * ELF_MAX + 4096;
const CODE: &[u8; 8] = b"CRAPP001";
const DATA: &[u8; 8] = b"CRDAT001";
const RECORD_SIZE: usize = 8 + 8 + 1 + 32 + 8 + 8 + 8 + 32;
type Error = &'static str;

pub trait Disk {
    fn read(&self, path: &str, limit: usize) -> Result<Option<Vec<u8>>, Error>;
    fn write(&mut self, path: &str, data: &[u8]) -> Result<(), Error>;
}

pub struct Image<'a> {
    pub build: u64,
    pub program: &'a Program,
    pub elf: &'a [u8],
}

pub struct Loaded<T> {
    pub name: String,
    pub instance: u64,
    pub current: T,
    pub previous: Option<T>,
    pub state: State,
}

fn code(
    name: &str,
    instance: u64,
    active: Image<'_>,
    undo: Option<Image<'_>>,
) -> Result<Vec<u8>, Error> {
    let mut bytes = CODE.to_vec();
    bytes.extend(instance.to_le_bytes());
    fn field(out: &mut Vec<u8>, data: &[u8]) {
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(data);
    }
    field(&mut bytes, name.as_bytes());
    for entry in [Some(active), undo].into_iter().flatten() {
        if entry.elf.is_empty() || entry.elf.len() > ELF_MAX {
            return Err("invalid app image size");
        }
        bytes.extend(entry.build.to_le_bytes());
        field(&mut bytes, entry.program.source.as_bytes());
        field(&mut bytes, entry.program.counter.as_bytes());
        field(&mut bytes, entry.elf);
    }
    if bytes.len() > CODE_MAX {
        return Err("saved app too large");
    }
    Ok(bytes)
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        let (data, rest) = self.0.split_at_checked(n).ok_or("short app file")?;
        self.0 = rest;
        Ok(data)
    }
    fn number(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn field(&mut self) -> Result<&'a [u8], Error> {
        let n = u32::from_le_bytes(self.take(4)?.try_into().unwrap());
        self.take(n as usize)
    }
    fn text(&mut self) -> Result<&'a str, Error> {
        core::str::from_utf8(self.field()?).map_err(|_| "invalid app text")
    }
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Record {
    sequence: u64,
    bank: u8,
    digest: [u8; 32],
    build: u64,
    ms: u64,
    count: u64,
}

impl Record {
    fn encode(&self) -> Vec<u8> {
        let mut data = DATA.to_vec();
        data.extend(self.sequence.to_le_bytes());
        data.push(self.bank);
        data.extend(self.digest);
        data.extend(self.build.to_le_bytes());
        data.extend(self.ms.to_le_bytes());
        data.extend(self.count.to_le_bytes());
        data.extend(Sha256::digest(&data));
        data
    }

    fn decode(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() != RECORD_SIZE || !bytes.starts_with(DATA) {
            return Err("unknown app record");
        }
        let (data, hash) = bytes.split_at(RECORD_SIZE - 32);
        if &Sha256::digest(data)[..] != hash {
            return Err("bad app checksum");
        }
        let mut r = Reader(&data[8..]);
        let rec = Self {
            sequence: r.number()?,
            bank: r.take(1)?[0],
            digest: r.take(32)?.try_into().unwrap(),
            build: r.number()?,
            ms: r.number()?,
            count: r.number()?,
        };
        if rec.sequence == 0 || rec.bank > 1 || rec.ms >= 1 << 40 || rec.count >= 1 << 20 {
            return Err("invalid app values");
        }
        Ok(rec)
    }

    fn unpack<T>(
        &self,
        data: &[u8],
        mut validate: impl FnMut(u64, Program, Vec<u8>) -> Result<T, Error>,
    ) -> Result<Loaded<T>, Error> {
        if !data.starts_with(CODE)
            || data.len() > CODE_MAX
            || Sha256::digest(data)[..] != self.digest
        {
            return Err("unmatched app code");
        }
        let mut r = Reader(&data[8..]);
        let instance = r.number()?;
        let name = r.text()?;
        let mut revision = |r: &mut Reader<'_>| {
            let id = r.number()?;
            let program = Program::parse(name, r.text()?, r.text()?)?;
            let elf = r.field()?;
            if instance == 0
                || id < instance
                || id >= u64::MAX / 2
                || elf.is_empty()
                || elf.len() > ELF_MAX
            {
                return Err("invalid app revision");
            }
            Ok((id, validate(id, program, elf.to_vec())?))
        };
        let (id, first) = revision(&mut r)?;
        let second = if r.0.is_empty() {
            None
        } else {
            Some(revision(&mut r)?)
        };
        if !r.0.is_empty() || second.as_ref().is_some_and(|(b, _)| *b == id) {
            return Err("unexpected app revision");
        }
        let (current, previous) = if self.build == id {
            (first, second.map(|(_, v)| v))
        } else if let Some((b, next)) = second
            && self.build == b
        {
            (next, Some(first))
        } else {
            return Err("unknown active build");
        };
        Ok(Loaded {
            name: name.into(),
            instance,
            current,
            previous,
            state: State {
                ms: self.ms,
                count: self.count,
                running: false,
            },
        })
    }
}

#[derive(Clone, Copy, Default)]
pub struct Journal {
    slot: usize,
    record: Record,
}

fn path(slot: usize, code: bool, bank: u8) -> String {
    let prefix = if code { "CRAPP" } else { "CRDAT" };
    let suffix = if bank == 0 { 'A' } else { 'B' };
    format!("/esp/{prefix}{slot}{suffix}.DAT")
}

impl Journal {
    /// Do not reuse a damaged slot for an unrelated app. A missing second
    /// record is normal after the first save. A tombstone retires both images.
    pub fn recover<T>(
        disk: &impl Disk,
        slot: usize,
        mut validate: impl FnMut(u64, Program, Vec<u8>) -> Result<T, Error>,
    ) -> Result<(Self, Option<Loaded<T>>), Error> {
        if slot >= SLOTS {
            return Err("invalid app slot");
        }
        let mut candidates = Vec::new();
        let mut present = false;
        for bank in 0..=1 {
            let data = match disk.read(&path(slot, false, bank), RECORD_SIZE + 1) {
                Ok(None) => continue,
                Err(_) => {
                    present = true;
                    continue;
                }
                Ok(Some(data)) => data,
            };
            present = true;
            if let Ok(record) = Record::decode(&data)
                && record.sequence % 2 == bank as u64
            {
                candidates.push(record);
            }
        }
        candidates.sort_by_key(|r| core::cmp::Reverse(r.sequence));
        for record in candidates {
            let journal = Self { slot, record };
            if record.build == 0 {
                return Ok((journal, None));
            }
            if let Ok(Some(bytes)) = disk.read(&path(slot, true, record.bank), CODE_MAX + 1)
                && let Ok(app) = record.unpack(&bytes, &mut validate)
            {
                return Ok((journal, Some(app)));
            }
        }
        if present {
            Err("no consistent saved revision")
        } else {
            Ok((
                Self {
                    slot,
                    ..Self::default()
                },
                None,
            ))
        }
    }

    fn commit(&mut self, disk: &mut impl Disk, mut next: Record) -> Result<(), Error> {
        next.sequence = self
            .record
            .sequence
            .checked_add(1)
            .ok_or("app sequence exhausted")?;
        disk.write(
            &path(self.slot, false, (next.sequence % 2) as u8),
            &next.encode(),
        )?;
        self.record = next;
        Ok(())
    }

    pub fn save(
        &mut self,
        disk: &mut impl Disk,
        name: &str,
        instance: u64,
        active: Image<'_>,
        undo: Option<Image<'_>>,
        state: State,
    ) -> Result<(), Error> {
        let build = active.build;
        let bytes = code(name, instance, active, undo)?;
        let bank = 1 - self.record.bank;
        let next = Record {
            bank,
            digest: Sha256::digest(&bytes).into(),
            build,
            ms: state.ms,
            count: state.count,
            ..self.record
        };
        disk.write(&path(self.slot, true, bank), &bytes)?;
        self.commit(disk, next)
    }

    pub fn checkpoint(
        &mut self,
        disk: &mut impl Disk,
        build: u64,
        state: State,
    ) -> Result<(), Error> {
        let next = Record {
            build,
            ms: state.ms,
            count: state.count,
            ..self.record
        };
        if next == self.record {
            return Ok(());
        }
        self.commit(disk, next)
    }

    pub fn forget(&mut self, disk: &mut impl Disk) -> Result<(), Error> {
        self.commit(disk, Record::default())
    }
}
