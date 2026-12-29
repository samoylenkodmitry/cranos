use crate::file_claim::FileClaim;
use crate::nvme;
use crate::read_later::read_later;
use crate::sync::SpinMutex;
use cranos_runtime::block_volume::{ExtentMap, HEADER, Id, Reservations, VolumeBacking};

static WRITERS: SpinMutex<Reservations> = SpinMutex::new(Reservations::new());

pub(super) struct Grant {
    pub(super) id: Id,
    pub(super) backing: VolumeBacking,
    _claim: Claim,
}

pub(super) enum Claim {
    Partition(usize, u64, u64),
    File(#[allow(dead_code)] FileClaim),
}

impl Claim {
    pub(super) fn partition(backing: &VolumeBacking) -> Result<Self, &'static str> {
        let VolumeBacking::Range(range) = backing else {
            return Err("a home in a file has another claim");
        };
        crate::storage_bridge::claim_legacy_range(range.disk, range.base_byte, range.len)?;
        Ok(Self::Partition(range.disk, range.base_byte, range.len))
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        if let Self::Partition(disk, start, len) = *self {
            crate::storage_bridge::release_legacy_range(disk, start, len);
        }
    }
}

impl Grant {
    pub(super) fn new(id: Id, backing: VolumeBacking, claim: Claim) -> Result<Self, &'static str> {
        WRITERS.lock().acquire_backing(backing.clone())?;
        Ok(Self {
            id,
            backing,
            _claim: claim,
        })
    }
}

impl Drop for Grant {
    fn drop(&mut self) {
        WRITERS.lock().release_backing(&self.backing);
    }
}

pub(super) async fn claim_file(
    id: Id,
    path: &str,
    len: u64,
) -> Result<(VolumeBacking, Claim), &'static str> {
    const GONE: &str = "Linux home volume unavailable";
    let size = len.checked_add(HEADER as u64).ok_or(GONE)?;
    let claim = FileClaim::take(path, size).await?;
    let first = claim.extents.first().ok_or(GONE)?;
    let sector_size = nvme::disk_info(claim.disk).ok_or(GONE)?.sector_size;
    let header = read_later(|| {
        let mut header = [0u8; HEADER];
        nvme::read_bytes(claim.disk, first.phys_start, &mut header).map(|()| header)
    })
    .await?;
    match ExtentMap::new(claim.disk, &header, size, sector_size, &claim.extents) {
        Some((found, map)) if found == id => Ok((VolumeBacking::Extents(map), Claim::File(claim))),
        _ => Err(GONE),
    }
}
