use cranos_fs::block::BlockReader;
use cranos_fs::iso9660::VentoyRegionsReader;

use crate::block::{self, KernelBlock};
use crate::exfat::ExfatFile;

#[derive(Clone)]
pub(super) enum IsoBacking {
    VentoyRegions(VentoyRegionsReader<KernelBlock>),
    RawBlock { disk_idx: usize, img_size: u64 },
    Exfat(ExfatFile),
}

impl BlockReader for IsoBacking {
    fn read_bytes(&self, offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        if dst.is_empty() {
            return Ok(());
        }
        match self {
            Self::RawBlock { disk_idx, img_size } => {
                if offset.saturating_add(dst.len() as u64) > *img_size {
                    return Err("ISO raw read past end of image");
                }
                block::read_bytes(*disk_idx, offset, dst)
            }
            Self::Exfat(f) => {
                let got = f.read_at(offset, dst)?;
                if got < dst.len() {
                    return Err("ISO exFAT backing read truncated");
                }
                Ok(())
            }
            Self::VentoyRegions(v) => v.read_bytes(offset, dst),
        }
    }
}

pub(super) type IsoVolume = cranos_fs::iso9660::IsoVolume<IsoBacking>;
