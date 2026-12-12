//! Bind a trusted installation to one dedicated namespace at process start.
//! The caller never supplies a path, device index or offset to the driver.
use crate::{fat32, nvme};
use cranos_runtime::files::{
    self, Config, DENIED, IO, Namespace, PAGE, Result, SIZE, UNAVAILABLE, Volume,
};

struct Disk(usize);
impl Volume for Disk {
    fn read(&mut self, offset: usize, data: &mut [u8]) -> Result<()> {
        nvme::read_bytes(self.0, offset as u64, data).map_err(|_| IO)
    }
    fn write(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        nvme::write_bytes(self.0, offset as u64, data).map_err(|_| IO)
    }
}

pub struct PrivateFiles {
    disk: Disk,
    namespace: Namespace,
}

impl PrivateFiles {
    pub fn open(file: &str, bytes: &[u8]) -> Result<Self> {
        let raw = fat32::read_file("/esp/EFI/cranos/DATA.CFG", 4097).map_err(|_| DENIED)?;
        let config =
            Config::parse(core::str::from_utf8(&raw).map_err(|_| DENIED)?).ok_or(DENIED)?;
        let namespace = config.open(file, bytes).ok_or(DENIED)?;
        let expected = files::header(&config.volume);
        let mut mounted = None;
        let mut page = vec![0; PAGE];
        for i in 0..nvme::disk_count() {
            let info = nvme::disk_info(i).ok_or(UNAVAILABLE)?;
            if !matches!(info.sector_size, 512 | 4096)
                || info.total_sectors.checked_mul(info.sector_size as u64) != Some(SIZE as u64)
            {
                continue;
            }
            let mut disk = Disk(i);
            disk.read(0, &mut page)?;
            if page == expected && mounted.replace(disk).is_some() {
                return Err(UNAVAILABLE);
            }
        }
        Ok(Self {
            disk: mounted.ok_or(UNAVAILABLE)?,
            namespace,
        })
    }

    pub fn request(&mut self, op: u64, len: usize, buf: &mut [u8]) -> Result<u64> {
        let n = self.namespace.access(&mut self.disk, op, len, buf)?;
        Ok(if op == files::READ {
            files::OK | n as u64
        } else {
            files::OK
        })
    }
}
