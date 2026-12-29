use crate::nvme;
use cranos_runtime::native_llvm_shader_provenance::ToolchainBackendCapabilities;
use cranos_runtime::toolchain::{Catalog, Id, Source};

pub(super) type Result<T> = core::result::Result<T, &'static str>;

pub(super) struct Disk {
    disk: nvme::OpenDisk,
    bytes: usize,
}

impl Source for Disk {
    fn size(&self) -> usize {
        self.bytes
    }

    async fn read(&mut self, at: usize, data: &mut [u8]) -> Result<()> {
        nvme::background::transfer(&self.disk, at, data, false).await
    }
}

pub(super) fn disks() -> impl Iterator<Item = Result<Disk>> {
    (0..nvme::disk_count()).filter_map(|index| {
        let (Some(info), Ok(disk)) = (nvme::disk_info(index), nvme::OpenDisk::new(index)) else {
            return Some(Err("namespace unavailable"));
        };
        if !matches!(info.sector_size, 512 | 4096) {
            return None;
        }
        Some(
            (info.total_sectors as usize)
                .checked_mul(info.sector_size)
                .map(|bytes| Disk { disk, bytes })
                .ok_or("namespace too large"),
        )
    })
}

pub(super) async fn open(pin: Id) -> Result<(Disk, Catalog)> {
    let mut found = None;
    for disk in disks() {
        let mut disk = disk?;
        if let Some(catalog) = Catalog::open(&mut disk, pin).await? {
            if found.is_some() {
                return Err("ambiguous build volume");
            }
            found = Some((disk, catalog));
        }
    }
    found.ok_or("pinned build volume not found")
}

pub struct OpenCatalog {
    disk: Disk,
    catalog: Catalog,
}

impl OpenCatalog {
    pub fn capabilities(&self) -> ToolchainBackendCapabilities {
        self.catalog.backend_capabilities()
    }

    pub fn commit(&self) -> &str {
        &self.catalog.commit
    }

    pub fn release(&self) -> &str {
        &self.catalog.release
    }

    pub async fn load_verified_file(
        &mut self,
        path: &str,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, Id)> {
        let entry = self.catalog.find(path).ok_or("missing toolchain tool")?;
        let hash = entry.hash;
        let data = entry.load(&mut self.disk, max_bytes).await?;
        Ok((data, hash))
    }
}

pub async fn open_catalog(pin: Id) -> Result<OpenCatalog> {
    let (disk, catalog) = open(pin).await?;
    Ok(OpenCatalog { disk, catalog })
}
