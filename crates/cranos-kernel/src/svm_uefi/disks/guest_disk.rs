use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_joined_3, format_joined_5, format_uefi_nvme_not_found_err,
    with_uefi_namespace_backing_id, write_uefi_raw_hw_identity_into,
};
use cranos_runtime::virtual_nvme::{
    CowBudget, CowRejectReason, FrozenCowLayer, LayeredCowOverlay, NVME_SECTOR_BYTES,
    NvmeNamespaceSpec,
};

use super::image_reads::{Blocks, ImageReads};
use super::source::DiskSource;
use crate::cpu;
use crate::mem;

pub(in crate::svm_uefi) struct GuestDisk {
    pub(in crate::svm_uefi) source: DiskSource,
    pub(super) image: ImageReads,
    pub(in crate::svm_uefi) total_sectors: u64,
    pub(super) cow: LayeredCowOverlay,
    pub(super) reads: u64,
    pub(super) writes: u64,
    pub(super) read_ns: u64,
    pub(super) write_ns: u64,
}

impl GuestDisk {
    pub(in crate::svm_uefi) fn new(source: DiskSource, total_sectors: u64) -> Self {
        Self {
            source,
            image: ImageReads::default(),
            total_sectors,
            cow: no_changes(),
            reads: 0,
            writes: 0,
            read_ns: 0,
            write_ns: 0,
        }
    }

    pub(super) fn open(raw: &str) -> Result<Self, String> {
        let disk_idx_str = raw.strip_prefix("disk:").or_else(|| {
            raw.strip_prefix("nvme")
                .map(|s| s.strip_suffix(":cow").unwrap_or(s))
        });
        if let Some(idx_str) = disk_idx_str
            && idx_str.bytes().all(|b| b.is_ascii_digit())
            && !idx_str.is_empty()
        {
            let disk_idx = idx_str
                .parse::<usize>()
                .map_err(|_| format_joined_3("invalid disk index in '", raw, "'"))?;
            let info = crate::nvme::disk_info(disk_idx)
                .ok_or_else(|| format_uefi_nvme_not_found_err(disk_idx))?;
            let total_sectors =
                (info.total_sectors * (info.sector_size as u64)) / NVME_SECTOR_BYTES;
            let serial = info.serial.trim();
            let model = info.model.trim();
            let mut hw_identity = String::with_capacity(48 + serial.len() + model.len());
            write_uefi_raw_hw_identity_into(
                &mut hw_identity,
                serial,
                model,
                info.nsid,
                total_sectors,
            );
            return Ok(Self::new(
                DiskSource::Raw {
                    disk_idx,
                    hw_identity,
                },
                total_sectors,
            ));
        }
        let file = crate::ext4::OpenFile::open(raw)
            .map_err(|e| format_joined_5("failed to open disk image '", raw, "': ", e, ""))?;
        let total_sectors = file.size() / NVME_SECTOR_BYTES;
        Ok(Self::new(
            DiskSource::File {
                path: String::from(raw),
                file,
            },
            total_sectors,
        ))
    }

    pub(super) fn namespace_spec(&mut self) -> NvmeNamespaceSpec {
        let mut page0 = [0u8; 4096];
        let gpt_lba1 = (self.total_sectors >= 2 && self.source.read(0, &mut page0))
            .then_some(&page0[512..1024]);
        let (prefix, tail) = match &self.source {
            DiskSource::File { path, .. } => ("file:", path.as_str()),
            DiskSource::Raw { hw_identity, .. } => ("", hw_identity.as_str()),
            DiskSource::Memory { name, .. } => ("", *name),
        };
        with_uefi_namespace_backing_id(prefix, tail, |backing_id| {
            NvmeNamespaceSpec::from_backing_and_gpt(self.total_sectors, backing_id, gpt_lba1)
        })
    }

    pub(in crate::svm_uefi) fn write_sectors_budgeted(
        &mut self,
        lba: u64,
        src: &[u8],
        budget: &mut CowBudget,
        blocks: Blocks,
    ) -> Result<(), CowRejectReason> {
        let sectors = (src.len() as u64) / NVME_SECTOR_BYTES;
        if lba.saturating_add(sectors) > self.total_sectors {
            return Err(CowRejectReason::InvalidRange);
        }
        let t0 = cpu::now_nanos();
        let (source, image) = (&mut self.source, &mut self.image);
        let res = self.cow.write_range_budgeted(
            lba * NVME_SECTOR_BYTES,
            src,
            budget,
            mem::heap_free_bytes,
            |off, buf| image.read(source, off, buf, blocks),
        );
        self.image.command_ended();
        self.write_ns = self
            .write_ns
            .saturating_add(cpu::now_nanos().saturating_sub(t0));
        self.writes = self.writes.saturating_add(u64::from(res.is_ok()));
        res
    }

    pub(in crate::svm_uefi) fn read_sectors(
        &mut self,
        lba: u64,
        dst: &mut [u8],
        blocks: Blocks,
    ) -> bool {
        let sectors = (dst.len() as u64) / NVME_SECTOR_BYTES;
        if lba.saturating_add(sectors) > self.total_sectors {
            return false;
        }
        let t0 = cpu::now_nanos();
        let (source, image) = (&mut self.source, &mut self.image);
        let ok = self
            .cow
            .read_range(lba * NVME_SECTOR_BYTES, dst, |off, buf| {
                image.read(source, off, buf, blocks)
            });
        self.image.command_ended();
        self.read_ns = self
            .read_ns
            .saturating_add(cpu::now_nanos().saturating_sub(t0));
        self.reads = self.reads.saturating_add(u64::from(ok));
        ok
    }
}

pub(super) fn no_changes() -> LayeredCowOverlay {
    LayeredCowOverlay::new_shared(Arc::new(FrozenCowLayer::empty()))
}
