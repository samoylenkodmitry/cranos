//! Each app has two code files and two small commit records. Publish the record
//! last. Its digest selects the exact code, including the revision for undo.

#![forbid(unsafe_code)]

use alloc::{string::String, vec::Vec};
use core::fmt::Write as _;
use sha2::{Digest, Sha256};

pub const SLOTS: usize = 4;
pub const ELF_MAX: usize = 128 * 1024;
const CODE_MAX: usize = 2 * (ELF_MAX + 64 * 1024 + 4096) + 1024;
const OLD_CODE: &[u8; 8] = b"CRAPP001";
const CODE: &[u8; 8] = b"CRAPP002";
const OLD_DATA: &[u8; 8] = b"CRDAT001";
const DATA: &[u8; 8] = b"CRDAT002";
const PAIR: &[u8; 8] = b"CRDAT003";
// Schema 1 is reserved for the original 16-byte payload.
pub const LEGACY_SCHEMA: u64 = 1;
pub const PAYLOAD_MAX: usize = 16 * 1024;
const HEADER: usize = 8 + 8 + 1 + 32 + 8 + 8;
const RECORD_MAX: usize = HEADER + 4 + 2 * PAYLOAD_MAX + 8 + 32;

type Error = &'static str;

pub trait Disk {
    fn read(&self, path: &str, limit: usize) -> Result<Option<Vec<u8>>, Error>;
    fn write(&mut self, path: &str, data: &[u8]) -> Result<(), Error>;
}

pub struct Image<'a> {
    pub build: u64,
    pub source: &'a str,
    pub metadata: &'a str,
    pub elf: &'a [u8],
}

pub struct Rollback<'a> {
    pub image: Image<'a>,
    pub separate: Option<Snapshot>,
}

/// The caller owns the meaning of the schema and bytes. Zero is a tombstone.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Snapshot {
    pub schema: u64,
    pub bytes: Vec<u8>,
}

impl Snapshot {
    fn check(&self) -> Result<(), Error> {
        if self.schema == 0 || self.bytes.len() > PAYLOAD_MAX {
            return Err("invalid application payload");
        }
        Ok(())
    }
}

pub struct Loaded<T, S> {
    pub name: String,
    pub instance: u64,
    pub current: T,
    pub previous: Option<T>,
    pub state: S,
    /// Different schemas keep independent data across Undo. Compatible
    /// revisions continue to share a single live value.
    pub previous_state: Option<S>,
}

fn encode_code_into(
    bytes: &mut Vec<u8>,
    name: &str,
    instance: u64,
    schema: u64,
    active: Image<'_>,
    undo: Option<Image<'_>>,
) -> Result<(), Error> {
    if name.is_empty()
        || name.len() > 256
        || instance == 0
        || undo.as_ref().is_some_and(|rev| rev.build == active.build)
    {
        return Err("invalid application identity");
    }
    let mut est_len = 8 + 8 + 8 + 4 + name.len();
    for entry in [Some(&active), undo.as_ref()].into_iter().flatten() {
        if entry.build < instance
            || entry.build >= u64::MAX / 2
            || entry.source.len() > 64 * 1024
            || entry.metadata.len() > 4096
            || entry.elf.is_empty()
            || entry.elf.len() > ELF_MAX
        {
            return Err("invalid app image size");
        }
        est_len += 8 + 12 + entry.source.len() + entry.metadata.len() + entry.elf.len();
    }
    if est_len > CODE_MAX {
        return Err("saved app too large");
    }

    bytes.clear();
    if bytes.capacity() < est_len {
        bytes.reserve(est_len);
    }
    bytes.extend_from_slice(CODE);
    bytes.extend_from_slice(&schema.to_le_bytes());
    bytes.extend_from_slice(&instance.to_le_bytes());
    fn field(out: &mut Vec<u8>, data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    field(bytes, name.as_bytes());
    for entry in [Some(&active), undo.as_ref()].into_iter().flatten() {
        bytes.extend_from_slice(&entry.build.to_le_bytes());
        field(bytes, entry.source.as_bytes());
        field(bytes, entry.metadata.as_bytes());
        field(bytes, entry.elf);
    }
    Ok(())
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

#[derive(Clone, Default, PartialEq)]
struct Record {
    sequence: u64,
    bank: u8,
    digest: [u8; 32],
    build: u64,
    payload: Snapshot,
    standby: Option<Snapshot>,
}

struct RecordHeaderArgs<'a> {
    sequence: u64,
    bank: u8,
    digest: [u8; 32],
    build: u64,
    schema: u64,
    bytes: &'a [u8],
    standby: Option<&'a Snapshot>,
}

fn encode_record_parts_into(out: &mut Vec<u8>, args: RecordHeaderArgs<'_>) {
    let needed =
        HEADER + args.bytes.len() + args.standby.map_or(0, |other| 4 + 8 + other.bytes.len()) + 32;
    out.clear();
    if out.capacity() < needed {
        out.reserve(needed);
    }
    out.extend_from_slice(if args.standby.is_some() { PAIR } else { DATA });
    out.extend_from_slice(&args.sequence.to_le_bytes());
    out.push(args.bank);
    out.extend_from_slice(&args.digest);
    out.extend_from_slice(&args.build.to_le_bytes());
    out.extend_from_slice(&args.schema.to_le_bytes());
    if let Some(other) = args.standby {
        out.extend_from_slice(&(args.bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(args.bytes);
        out.extend_from_slice(&other.schema.to_le_bytes());
        out.extend_from_slice(&other.bytes);
    } else {
        out.extend_from_slice(args.bytes);
    }
    let hash: [u8; 32] = Sha256::digest(out.as_slice()).into();
    out.extend_from_slice(&hash);
}

impl Record {
    fn decode(bytes: &[u8]) -> Result<Self, Error> {
        let legacy = bytes.starts_with(OLD_DATA);
        if !(if legacy {
            bytes.len() == 105
        } else {
            (bytes.starts_with(DATA) || bytes.starts_with(PAIR))
                && (HEADER + 32..=RECORD_MAX).contains(&bytes.len())
        }) {
            return Err("unknown app record");
        }
        let (data, hash) = bytes.split_at(bytes.len() - 32);
        if &Sha256::digest(data)[..] != hash {
            return Err("bad app checksum");
        }
        let mut r = Reader(&data[8..]);
        let is_pair = bytes.starts_with(PAIR);
        let rec = Self {
            sequence: r.number()?,
            bank: r.take(1)?[0],
            digest: r.take(32)?.try_into().unwrap(),
            build: r.number()?,
            payload: Snapshot {
                schema: if legacy { LEGACY_SCHEMA } else { r.number()? },
                bytes: if is_pair {
                    r.field()?.to_vec()
                } else {
                    r.0.to_vec()
                },
            },
            standby: if is_pair {
                Some(Snapshot {
                    schema: r.number()?,
                    bytes: r.0.to_vec(),
                })
            } else {
                None
            },
        };
        if let Some(old) = &rec.standby {
            old.check()?;
            if rec.build == 0 || old.schema == rec.payload.schema {
                return Err("invalid rollback record");
            }
        }
        if rec.sequence == 0 || rec.bank > 1 {
            return Err("invalid app values");
        }
        Ok(rec)
    }

    fn unpack<T, S>(
        &self,
        data: &[u8],
        mut decode: impl FnMut(&Snapshot) -> Result<S, Error>,
        mut validate: impl FnMut(&str, Image<'_>, &S) -> Result<T, Error>,
    ) -> Result<(Loaded<T, S>, u64), Error> {
        if !(data.starts_with(CODE) || data.starts_with(OLD_CODE))
            || data.len() > CODE_MAX
            || Sha256::digest(data)[..] != self.digest
        {
            return Err("unmatched app code");
        }
        let mut r = Reader(&data[8..]);
        let schema = if data.starts_with(OLD_CODE) {
            LEGACY_SCHEMA
        } else {
            r.number()?
        };
        self.payload.check()?;
        let state = decode(&self.payload)?;
        let previous_state = self.standby.as_ref().map(&mut decode).transpose()?;
        let instance = r.number()?;
        let name = r.text()?;
        if name.is_empty() || name.len() > 256 {
            return Err("invalid application name");
        }
        let mut revision = |r: &mut Reader<'_>| {
            let id = r.number()?;
            let source = r.text()?;
            let metadata = r.text()?;
            let elf = r.field()?;
            if instance == 0
                || id < instance
                || id >= u64::MAX / 2
                || source.len() > 64 * 1024
                || metadata.len() > 4096
                || elf.is_empty()
                || elf.len() > ELF_MAX
            {
                return Err("invalid app revision");
            }
            Ok((
                id,
                validate(
                    name,
                    Image {
                        build: id,
                        source,
                        metadata,
                        elf,
                    },
                    if id == self.build {
                        &state
                    } else {
                        previous_state.as_ref().unwrap_or(&state)
                    },
                )?,
            ))
        };
        let (id, first) = revision(&mut r)?;
        let second = if r.0.is_empty() {
            None
        } else {
            Some(revision(&mut r)?)
        };
        // The code header names the first revision's schema, even after undo.
        let first_payload = if id == self.build {
            &self.payload
        } else {
            self.standby.as_ref().unwrap_or(&self.payload)
        };
        if schema != first_payload.schema || (self.standby.is_some() && second.is_none()) {
            return Err("application schema mismatch");
        }
        if !r.0.is_empty() || second.as_ref().is_some_and(|(b, _)| *b == id) {
            return Err("unexpected app revision");
        }
        let other = if self.build == id {
            second.as_ref().map_or(0, |p| p.0)
        } else {
            id
        };
        let (current, previous) = if self.build == id {
            (first, second.map(|(_, v)| v))
        } else if let Some((b, next)) = second
            && self.build == b
        {
            (next, Some(first))
        } else {
            return Err("unknown active build");
        };
        Ok((
            Loaded {
                name: name.into(),
                instance,
                current,
                previous,
                state,
                previous_state,
            },
            other,
        ))
    }
}

pub struct Journal {
    slot: usize,
    record: Record,
    alternate: u64,
    scratch_code: Vec<u8>,
    scratch_record: Vec<u8>,
}

const fn slot_path(slot: usize, code: bool, bank: u8) -> &'static str {
    match (slot, code, bank) {
        (0, true, 0) => "/esp/CRAPP0A.DAT",
        (0, true, _) => "/esp/CRAPP0B.DAT",
        (0, false, 0) => "/esp/CRDAT0A.DAT",
        (0, false, _) => "/esp/CRDAT0B.DAT",
        (1, true, 0) => "/esp/CRAPP1A.DAT",
        (1, true, _) => "/esp/CRAPP1B.DAT",
        (1, false, 0) => "/esp/CRDAT1A.DAT",
        (1, false, _) => "/esp/CRDAT1B.DAT",
        (2, true, 0) => "/esp/CRAPP2A.DAT",
        (2, true, _) => "/esp/CRAPP2B.DAT",
        (2, false, 0) => "/esp/CRDAT2A.DAT",
        (2, false, _) => "/esp/CRDAT2B.DAT",
        (3, true, 0) => "/esp/CRAPP3A.DAT",
        (_, true, _) => "/esp/CRAPP3B.DAT",
        (3, false, 0) => "/esp/CRDAT3A.DAT",
        (_, false, _) => "/esp/CRDAT3B.DAT",
    }
}

impl Journal {
    /// Do not reuse a damaged slot for an unrelated app. A missing second
    /// record is normal after the first save. A tombstone retires both images.
    pub fn recover<T, S>(
        disk: &impl Disk,
        slot: usize,
        mut decode: impl FnMut(&Snapshot) -> Result<S, Error>,
        mut validate: impl FnMut(&str, Image<'_>, &S) -> Result<T, Error>,
    ) -> Result<(Self, Option<Loaded<T, S>>), Error> {
        if slot >= SLOTS {
            return Err("invalid app slot");
        }
        let mut candidates: [Option<Record>; 2] = [None, None];
        let mut count = 0usize;
        let mut present = false;
        for bank in 0..=1u8 {
            let data = match disk.read(slot_path(slot, false, bank), RECORD_MAX + 1) {
                Ok(None) => continue,
                Err(_) => {
                    present = true;
                    continue;
                }
                Ok(Some(data)) => data,
            };
            present = true;
            if data.starts_with(b"CRDAT")
                && data.len() >= 8
                && !data.starts_with(OLD_DATA)
                && !data.starts_with(DATA)
                && !data.starts_with(PAIR)
            {
                return Err("unsupported application record version");
            }
            if let Ok(record) = Record::decode(&data)
                && record.sequence % 2 == bank as u64
            {
                candidates[count] = Some(record);
                count += 1;
            }
        }
        if let [Some(r0), Some(r1)] = &candidates
            && r1.sequence > r0.sequence
        {
            candidates.swap(0, 1);
        }
        for record in candidates.into_iter().flatten() {
            if record.build == 0 {
                return Ok((
                    Self {
                        slot,
                        record,
                        alternate: 0,
                        scratch_code: Vec::new(),
                        scratch_record: Vec::new(),
                    },
                    None,
                ));
            }
            if let Ok(Some(bytes)) = disk.read(slot_path(slot, true, record.bank), CODE_MAX + 1)
                && let Ok((app, alternate)) = record.unpack(&bytes, &mut decode, &mut validate)
            {
                return Ok((
                    Self {
                        slot,
                        record,
                        alternate,
                        scratch_code: Vec::new(),
                        scratch_record: Vec::new(),
                    },
                    Some(app),
                ));
            }
        }
        if present {
            Err("no consistent saved revision")
        } else {
            Ok((
                Self {
                    slot,
                    record: Record::default(),
                    alternate: 0,
                    scratch_code: Vec::new(),
                    scratch_record: Vec::new(),
                },
                None,
            ))
        }
    }

    fn next_sequence(&self) -> Result<u64, Error> {
        self.record
            .sequence
            .checked_add(1)
            .ok_or("app sequence exhausted")
    }

    /// Writes the active build, sequence, and schema summary as compact JSON directly into `out`
    /// with zero heap allocations when `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "{{\"slot\":{},\"sequence\":{},\"bank\":{},\"build\":{},\"alternate\":{},\"schema\":{},\"has_standby\":{}}}",
            self.slot,
            self.record.sequence,
            self.record.bank,
            self.record.build,
            self.alternate,
            self.record.payload.schema,
            self.record.standby.is_some(),
        );
    }

    pub fn save(
        &mut self,
        disk: &mut impl Disk,
        name: &str,
        instance: u64,
        active: Image<'_>,
        undo: Option<Image<'_>>,
        payload: Snapshot,
    ) -> Result<(), Error> {
        self.publish(
            disk,
            name,
            instance,
            active,
            undo.map(|image| Rollback {
                image,
                separate: None,
            }),
            payload,
        )
    }

    /// Commit the converted data together with a complete rollback point.
    /// Never replace a live schema without retaining the exact old pair.
    pub fn publish(
        &mut self,
        disk: &mut impl Disk,
        name: &str,
        instance: u64,
        active: Image<'_>,
        undo: Option<Rollback<'_>>,
        payload: Snapshot,
    ) -> Result<(), Error> {
        payload.check()?;
        let (undo, standby) = match undo {
            Some(r) => (Some(r.image), r.separate),
            None => (None, None),
        };
        if let Some(other) = &standby {
            other.check()?;
            if other.schema == payload.schema {
                return Err("compatible revisions share data");
            }
        }
        if self.record.build != 0
            && self.record.payload.schema != payload.schema
            && (standby.as_ref() != Some(&self.record.payload)
                || undo.as_ref().map(|i| i.build) != Some(self.record.build))
        {
            return Err("incompatible application schema");
        }
        let next_seq = self.next_sequence()?;
        let build = active.build;
        let alternate = undo.as_ref().map_or(0, |image| image.build);
        encode_code_into(
            &mut self.scratch_code,
            name,
            instance,
            payload.schema,
            active,
            undo,
        )?;
        let bank = 1 - self.record.bank;
        let digest: [u8; 32] = Sha256::digest(&self.scratch_code).into();
        disk.write(slot_path(self.slot, true, bank), &self.scratch_code)?;
        encode_record_parts_into(
            &mut self.scratch_record,
            RecordHeaderArgs {
                sequence: next_seq,
                bank,
                digest,
                build,
                schema: payload.schema,
                bytes: &payload.bytes,
                standby: standby.as_ref(),
            },
        );
        disk.write(
            slot_path(self.slot, false, (next_seq % 2) as u8),
            &self.scratch_record,
        )?;
        self.record = Record {
            sequence: next_seq,
            bank,
            digest,
            build,
            payload,
            standby,
        };
        self.alternate = alternate;
        Ok(())
    }

    fn prepare_checkpoint(
        &self,
        build: u64,
        schema: u64,
        bytes: &[u8],
    ) -> Result<Option<(u64, bool)>, Error> {
        if schema == 0 || bytes.len() > PAYLOAD_MAX {
            return Err("invalid application payload");
        }
        if build == 0
            || self.record.build == 0
            || (build != self.record.build && build != self.alternate)
        {
            return Err("unknown revision or incompatible application schema");
        }
        let old = self.record.build;
        if build == old
            && self.record.payload.schema == schema
            && self.record.payload.bytes.as_slice() == bytes
        {
            return Ok(None);
        }
        let switch_standby = if build != old {
            match &self.record.standby {
                Some(other) => {
                    if other.schema != schema || other.bytes.as_slice() != bytes {
                        return Err("invalid rollback payload");
                    }
                    true
                }
                None if self.record.payload.schema != schema => {
                    return Err("incompatible application schema");
                }
                None => false,
            }
        } else {
            if self.record.payload.schema != schema {
                return Err("incompatible application schema");
            }
            false
        };
        let next_seq = self.next_sequence()?;
        Ok(Some((next_seq, switch_standby)))
    }

    /// Commits a checkpoint from borrowed `(schema, bytes)` without allocating intermediate record
    /// or snapshot buffers when internal capacities are warmed up.
    pub fn checkpoint_slice(
        &mut self,
        disk: &mut impl Disk,
        build: u64,
        schema: u64,
        bytes: &[u8],
    ) -> Result<(), Error> {
        let Some((next_seq, switch_standby)) = self.prepare_checkpoint(build, schema, bytes)?
        else {
            return Ok(());
        };
        let old = self.record.build;
        let standby_ref = if switch_standby {
            Some(&self.record.payload)
        } else {
            self.record.standby.as_ref()
        };
        encode_record_parts_into(
            &mut self.scratch_record,
            RecordHeaderArgs {
                sequence: next_seq,
                bank: self.record.bank,
                digest: self.record.digest,
                build,
                schema,
                bytes,
                standby: standby_ref,
            },
        );
        disk.write(
            slot_path(self.slot, false, (next_seq % 2) as u8),
            &self.scratch_record,
        )?;
        if switch_standby {
            if let Some(other) = self.record.standby.as_mut() {
                core::mem::swap(&mut self.record.payload, other);
            }
        } else {
            self.record.payload.schema = schema;
            self.record.payload.bytes.clear();
            self.record.payload.bytes.extend_from_slice(bytes);
        }
        self.record.sequence = next_seq;
        self.record.build = build;
        if build != old {
            self.alternate = old;
        }
        Ok(())
    }

    pub fn checkpoint(
        &mut self,
        disk: &mut impl Disk,
        build: u64,
        payload: Snapshot,
    ) -> Result<(), Error> {
        let Some((next_seq, switch_standby)) =
            self.prepare_checkpoint(build, payload.schema, &payload.bytes)?
        else {
            return Ok(());
        };
        let old = self.record.build;
        let standby_ref = if switch_standby {
            Some(&self.record.payload)
        } else {
            self.record.standby.as_ref()
        };
        encode_record_parts_into(
            &mut self.scratch_record,
            RecordHeaderArgs {
                sequence: next_seq,
                bank: self.record.bank,
                digest: self.record.digest,
                build,
                schema: payload.schema,
                bytes: &payload.bytes,
                standby: standby_ref,
            },
        );
        disk.write(
            slot_path(self.slot, false, (next_seq % 2) as u8),
            &self.scratch_record,
        )?;
        if switch_standby {
            let old_payload = core::mem::replace(&mut self.record.payload, payload);
            self.record.standby = Some(old_payload);
        } else {
            self.record.payload = payload;
        }
        self.record.sequence = next_seq;
        self.record.build = build;
        if build != old {
            self.alternate = old;
        }
        Ok(())
    }

    pub fn forget(&mut self, disk: &mut impl Disk) -> Result<(), Error> {
        let next_seq = self.next_sequence()?;
        encode_record_parts_into(
            &mut self.scratch_record,
            RecordHeaderArgs {
                sequence: next_seq,
                bank: 0,
                digest: [0u8; 32],
                build: 0,
                schema: 0,
                bytes: &[],
                standby: None,
            },
        );
        disk.write(
            slot_path(self.slot, false, (next_seq % 2) as u8),
            &self.scratch_record,
        )?;
        self.record = Record {
            sequence: next_seq,
            ..Record::default()
        };
        self.alternate = 0;
        Ok(())
    }
}
