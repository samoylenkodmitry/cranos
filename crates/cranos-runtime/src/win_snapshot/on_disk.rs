#![forbid(unsafe_code)]

//! What the disk knows about the stored Windows beside its memory. The list of an encrypted copy holds it, see
//! [`crate::sealed`].

use alloc::vec::Vec;

use super::manifest::{put_lapic, put_vcpu, take_lapic, take_vcpu};
use super::{
    BinReader, BinWriter, MAX_WIN_MANIFEST_BYTES, MAX_WIN_XSAVE_BYTES, WIN_VMCB_SAVE_BYTES,
    WinSnapshotManifest, WinVcpuState, decode_manifest, encode_manifest,
};
use crate::guest_apics::Start;
use crate::guest_tcp::LocalTcpServer;
use crate::virtual_nvme::CowRun;
use crate::vlapic::VlapicState;

const VERSION: u32 = 1;
const MORE_PROCESSORS: u32 = 2;
const MAX_OTHERS: usize = 63;
const MAX_MTRR_BYTES: usize = 4096;
const MAX_DISKS: usize = 4;
const MAX_RUNS: usize = 1 << 20;
const COW_RUN_WIRE_BYTES: usize = 13;
const MAX_PAGES: usize = 1 << 22;

/// One processor after the first one. A processor that waits for its start message has no registers of worth.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredProcessor {
    pub registers: WinVcpuState,
    pub lapic: VlapicState,
    pub mtrrs: Vec<u8>,
    pub start: Start,
    pub nmi: bool,
    /// The page of Hyper-V for this processor.
    pub assist_page: u64,
}

impl StoredProcessor {
    fn put(&self, w: &mut BinWriter) -> Result<(), &'static str> {
        let registers = &self.registers;
        if registers.vmcb_save.len() != WIN_VMCB_SAVE_BYTES
            || registers.xsave.len() > MAX_WIN_XSAVE_BYTES
            || self.mtrrs.len() > MAX_MTRR_BYTES
        {
            return Err("the state of a processor is damaged");
        }
        put_vcpu(w, registers);
        put_lapic(w, &self.lapic);
        w.put_bytes(&self.mtrrs);
        let (kind, page) = match self.start {
            Start::Waits => (0, 0),
            Start::At(page) => (1, page),
            Start::Runs => (2, 0),
        };
        w.put_raw(&[kind, page]);
        w.put_bool(self.nmi);
        w.put_u64(self.assist_page);
        Ok(())
    }

    fn take(r: &mut BinReader<'_>) -> Result<Self, &'static str> {
        Ok(Self {
            registers: take_vcpu(r)?,
            lapic: take_lapic(r)?,
            mtrrs: r.take_bytes(MAX_MTRR_BYTES)?,
            start: match r.take_array()? {
                [0, 0] => Start::Waits,
                [1, page] => Start::At(page),
                [2, 0] => Start::Runs,
                _ => return Err("the state of a processor is damaged"),
            },
            nmi: r.take_bool()?,
            assist_page: r.take_u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct StoredWindows {
    /// The hash of what the processor can do. Windows chose its code for it.
    pub processor: [u8; 32],
    pub manifest: WinSnapshotManifest,
    /// The processors after the first one, which lies in `manifest`.
    pub others: Vec<StoredProcessor>,
    pub network_card: bool,
    /// The connection of the agent.
    pub agent: Option<LocalTcpServer>,
    /// The changed pages of each disk.
    pub disks: Vec<Vec<CowRun>>,
}

impl StoredWindows {
    /// Encodes `self` into `out`, reusing `out`'s existing heap capacity with a single upfront
    /// reserve and validating all limits and CoW run invariants without re-decoding the manifest.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        let manifest_bytes =
            encode_manifest(&self.manifest).map_err(|_| "the state of Windows is too large")?;
        if manifest_bytes.len() > MAX_WIN_MANIFEST_BYTES {
            return Err("the state of Windows is damaged");
        }
        let agent_bytes = if let Some(ref tcp) = self.agent {
            let end = tcp.encode_end();
            if end.len() > 64 {
                return Err("Windows snapshot field exceeds maximum length");
            }
            let _ = LocalTcpServer::decode_end(&end)?;
            end
        } else {
            Vec::new()
        };
        let disks_bytes = validate_disks(&self.disks)?;
        let mut others = BinWriter::new();
        if !self.others.is_empty() {
            if self.others.len() > MAX_OTHERS {
                return Err("too many processors");
            }
            others.put_u32(self.others.len() as u32);
            self.others
                .iter()
                .try_for_each(|one| one.put(&mut others))?;
        }
        let others = others.into_vec();
        let exact_len = 4
            + 32
            + 4
            + manifest_bytes.len()
            + 1
            + 4
            + agent_bytes.len()
            + disks_bytes
            + others.len();

        out.clear();
        out.reserve(exact_len);
        let version = if others.is_empty() {
            VERSION
        } else {
            MORE_PROCESSORS
        };
        out.extend_from_slice(&version.to_le_bytes());
        encode_body(
            out,
            &self.processor,
            &manifest_bytes,
            self.network_card,
            &agent_bytes,
            &self.disks,
        );
        out.extend_from_slice(&others);
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut reader = BinReader::new(bytes);
        let version = reader.take_u32()?;
        if !matches!(version, VERSION | MORE_PROCESSORS) {
            return Err("the copy has another format");
        }
        let processor = reader.take_array()?;
        let manifest = decode_manifest(&reader.take_bytes(MAX_WIN_MANIFEST_BYTES)?);
        let manifest = manifest.map_err(|_| "the state of Windows is damaged")?;
        let network_card = reader.take_bool()?;
        let agent = reader.take_bytes(64)?;
        let agent = if agent.is_empty() {
            None
        } else {
            Some(LocalTcpServer::decode_end(&agent)?)
        };
        let count = reader.take_u32()? as usize;
        if count > MAX_DISKS {
            return Err("too many disks");
        }
        let mut disks = Vec::with_capacity(count);
        for _ in 0..count {
            disks.push(read_runs(&mut reader)?);
        }
        let mut others = Vec::new();
        if version == MORE_PROCESSORS {
            let count = reader.take_u32()? as usize;
            if !(1..=MAX_OTHERS).contains(&count) {
                return Err("a wrong number of processors");
            }
            others.reserve_exact(count);
            for _ in 0..count {
                others.push(StoredProcessor::take(&mut reader)?);
            }
        }
        reader.finish()?;
        Ok(Self {
            processor,
            manifest,
            others,
            network_card,
            agent,
            disks,
        })
    }
}

fn encode_body(
    out: &mut Vec<u8>,
    processor: &[u8; 32],
    manifest_bytes: &[u8],
    network_card: bool,
    agent_bytes: &[u8],
    disks: &[Vec<CowRun>],
) {
    out.extend_from_slice(processor);
    out.extend_from_slice(&(manifest_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(manifest_bytes);
    out.push(u8::from(network_card));
    out.extend_from_slice(&(agent_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(agent_bytes);
    out.extend_from_slice(&(disks.len() as u32).to_le_bytes());
    for runs in disks {
        out.extend_from_slice(&(runs.len() as u32).to_le_bytes());
        for run in runs {
            out.extend_from_slice(&run.first.to_le_bytes());
            out.extend_from_slice(&run.pages.to_le_bytes());
            out.push(u8::from(run.dropped));
        }
    }
}

fn validate_disks(disks: &[Vec<CowRun>]) -> Result<usize, &'static str> {
    if disks.len() > MAX_DISKS {
        return Err("too many disks");
    }
    let mut total_bytes = 4usize;
    for runs in disks {
        if runs.len() > MAX_RUNS {
            return Err("too many ranges of changed pages");
        }
        let (mut end, mut pages) = (0u64, 0usize);
        for run in runs {
            pages = pages.saturating_add(run.pages as usize);
            if run.first < end || run.pages == 0 || pages > MAX_PAGES {
                return Err("the changed pages have a wrong order");
            }
            end = run
                .first
                .checked_add(run.pages.into())
                .ok_or("the changed pages have a wrong order")?;
        }
        total_bytes = total_bytes
            .checked_add(4 + runs.len().saturating_mul(COW_RUN_WIRE_BYTES))
            .ok_or("too many ranges of changed pages")?;
    }
    Ok(total_bytes)
}

fn step_run(
    first: u64,
    run_pages: u32,
    dropped_byte: u8,
    end: &mut u64,
    pages: &mut usize,
) -> Result<CowRun, &'static str> {
    let dropped = match dropped_byte {
        0 => false,
        1 => true,
        _ => return Err("invalid boolean in Windows snapshot blob"),
    };
    let run = CowRun {
        first,
        pages: run_pages,
        dropped,
    };
    *pages = pages.saturating_add(run.pages as usize);
    if run.first < *end || run.pages == 0 || *pages > MAX_PAGES {
        return Err("the changed pages have a wrong order");
    }
    *end = run
        .first
        .checked_add(run.pages.into())
        .ok_or("the changed pages have a wrong order")?;
    Ok(run)
}

fn read_runs(reader: &mut BinReader<'_>) -> Result<Vec<CowRun>, &'static str> {
    let count = reader.take_u32()? as usize;
    if count > MAX_RUNS {
        return Err("too many ranges of changed pages");
    }
    // Guard against forged counts causing multi-MiB preallocations on truncated payloads.
    if count.saturating_mul(COW_RUN_WIRE_BYTES) > reader.remaining() {
        let (mut end, mut pages) = (0u64, 0usize);
        for _ in 0..count {
            let first = reader.take_u64()?;
            let run_pages = reader.take_u32()?;
            let dropped = reader.take_bool()?;
            let _ = step_run(first, run_pages, u8::from(dropped), &mut end, &mut pages)?;
        }
        return Err("truncated Windows snapshot blob");
    }
    let raw = reader.take_slice(count * COW_RUN_WIRE_BYTES)?;
    let (mut runs, mut end, mut pages) = (Vec::with_capacity(count), 0u64, 0usize);
    for chunk in raw.as_chunks::<COW_RUN_WIRE_BYTES>().0 {
        let first = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let run_pages = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        runs.push(step_run(first, run_pages, chunk[12], &mut end, &mut pages)?);
    }
    Ok(runs)
}
