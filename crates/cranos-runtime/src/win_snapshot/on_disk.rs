//! What the disk knows about the stored Windows beside its memory. The list of an encrypted copy holds it, see
//! [`crate::sealed`].

use alloc::vec::Vec;

use super::{BinReader, BinWriter, MAX_WIN_MANIFEST_BYTES, WinSnapshotManifest, decode_manifest, encode_manifest};
use crate::guest_tcp::LocalTcpServer;
use crate::virtual_nvme::CowRun;

const VERSION: u32 = 1;
const MAX_DISKS: usize = 4;
const MAX_RUNS: usize = 1 << 20;
/// 16 GiB.
const MAX_PAGES: usize = 1 << 22;

#[derive(Clone, Debug)]
pub struct StoredWindows {
    /// The hash of what the processor can do. Windows chose its code for it.
    pub processor: [u8; 32],
    pub manifest: WinSnapshotManifest,
    pub network_card: bool,
    /// The connection of the agent.
    pub agent: Option<LocalTcpServer>,
    /// The changed pages of each disk.
    pub disks: Vec<Vec<CowRun>>,
}

impl StoredWindows {
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = BinWriter::new();
        out.put_u32(VERSION);
        out.put_raw(&self.processor);
        out.put_bytes(&encode_manifest(&self.manifest).map_err(|_| "the state of Windows is too large")?);
        out.put_bool(self.network_card);
        out.put_bytes(&self.agent.as_ref().map(LocalTcpServer::encode_end).unwrap_or_default());
        out.put_u32(self.disks.len() as u32);
        for runs in &self.disks {
            out.put_u32(runs.len() as u32);
            for run in runs {
                out.put_u64(run.first);
                out.put_u32(run.pages);
                out.put_bool(run.dropped);
            }
        }
        let out = out.into_vec();
        // A copy that the next start refuses must not take the place of another one.
        Self::decode(&out).map(|_| out)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut reader = BinReader::new(bytes);
        if reader.take_u32()? != VERSION {
            return Err("the copy has another format");
        }
        let processor = reader.take_array()?;
        let manifest = decode_manifest(&reader.take_bytes(MAX_WIN_MANIFEST_BYTES)?);
        let manifest = manifest.map_err(|_| "the state of Windows is damaged")?;
        let network_card = reader.take_bool()?;
        let agent = reader.take_bytes(64)?;
        let agent = if agent.is_empty() { None } else { Some(LocalTcpServer::decode_end(&agent)?) };
        let count = reader.take_u32()? as usize;
        if count > MAX_DISKS {
            return Err("too many disks");
        }
        let mut disks = Vec::with_capacity(count);
        for _ in 0..count {
            disks.push(read_runs(&mut reader)?);
        }
        reader.finish()?;
        Ok(Self { processor, manifest, network_card, agent, disks })
    }
}

fn read_runs(reader: &mut BinReader<'_>) -> Result<Vec<CowRun>, &'static str> {
    let count = reader.take_u32()? as usize;
    if count > MAX_RUNS {
        return Err("too many ranges of changed pages");
    }
    let (mut runs, mut end, mut pages) = (Vec::with_capacity(count), 0u64, 0usize);
    for _ in 0..count {
        let run = CowRun { first: reader.take_u64()?, pages: reader.take_u32()?, dropped: reader.take_bool()? };
        pages = pages.saturating_add(run.pages as usize);
        if run.first < end || run.pages == 0 || pages > MAX_PAGES {
            return Err("the changed pages have a wrong order");
        }
        end = run.first.checked_add(run.pages.into()).ok_or("the changed pages have a wrong order")?;
        runs.push(run);
    }
    Ok(runs)
}
