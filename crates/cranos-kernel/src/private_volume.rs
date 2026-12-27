//! Bind a trusted installation to one dedicated namespace. Only owned
//! request data can outlive an entry. A stop drops the private reply.
pub mod personal;

use crate::nvme;
use alloc::sync::Arc;
use core::pin::Pin;
use cranos_runtime::files::{
    self, AsyncVolume, Config, DENIED, IO, Namespace, PAGE, Result, SIZE, UNAVAILABLE,
};

struct Disk(nvme::OpenDisk);
impl AsyncVolume for Disk {
    async fn read_pages(&mut self, offset: usize, data: &mut [u8]) -> Result<()> {
        nvme::background::transfer(&self.0, offset, data, false)
            .await
            .map_err(|_| IO)
    }
    async fn write_pages(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        nvme::background::transfer(&self.0, offset, &mut data.to_vec(), true)
            .await
            .map_err(|_| IO)
    }
}

async fn mount(volume: &[u8; 16]) -> Result<Disk> {
    let disk_count = nvme::disk_count();
    if disk_count == 0 {
        return Err(UNAVAILABLE);
    }
    let expected = files::header(volume);
    let mut mounted = None;
    let mut page: Option<Vec<u8>> = None;
    for i in 0..disk_count {
        let info = nvme::disk_info(i).ok_or(UNAVAILABLE)?;
        if !matches!(info.sector_size, 512 | 4096)
            || info.total_sectors.checked_mul(info.sector_size as u64) != Some(SIZE as u64)
        {
            continue;
        }
        let mut disk = Disk(nvme::OpenDisk::new(i).map_err(|_| UNAVAILABLE)?);
        let buf = page.get_or_insert_with(|| vec![0; PAGE]);
        disk.read_pages(0, buf).await?;
        if buf.as_slice() == expected.as_slice() && mounted.replace(disk).is_some() {
            return Err(UNAVAILABLE);
        }
    }
    mounted.ok_or(UNAVAILABLE)
}

#[derive(Clone)]
pub struct PrivateFiles {
    pub current: Arc<Namespace>,
    backup: Option<Namespace>,
}

pub type Request = Pin<Box<dyn Future<Output = Result<(u64, Vec<u8>)>> + Send>>;

impl PrivateFiles {
    pub fn open(file: &str, bytes: &[u8], raw: &[u8], backup: &[u8]) -> Result<Self> {
        let config = Config::parse(core::str::from_utf8(raw).map_err(|_| DENIED)?).ok_or(DENIED)?;
        let namespace = config.open(file, bytes).ok_or(DENIED)?;
        Ok(Self {
            backup: namespace.backup(backup),
            current: Arc::new(namespace),
        })
    }

    pub fn request(&self, op: u64, len: usize, buf: &[u8]) -> Request {
        let files = self.clone();
        let mut message = buf[..files::FRAME].to_vec();
        Box::pin(async move {
            let mut disk = mount(&files.current.volume_id()).await?;
            let n = files
                .current
                .access_async(&mut disk, op, len, &mut message)
                .await?;
            let result = if op == files::READ {
                files::OK | n as u64
            } else {
                files::OK
            };
            Ok((result, message))
        })
    }
}

pub fn read_selected(read: files::SelectedRead) -> Request {
    Box::pin(async move {
        let mut disk = mount(&read.volume_id()).await?;
        read.read(&mut disk).await
    })
}

impl PrivateFiles {
    pub fn has_backup(&self) -> bool {
        self.backup.is_some()
    }

    fn source(&self, backup: bool) -> Result<&Namespace> {
        if backup {
            self.backup.as_ref().ok_or(UNAVAILABLE)
        } else {
            Ok(&self.current)
        }
    }

    pub async fn list(&self, backup: bool) -> Result<Vec<String>> {
        let ns = self.source(backup)?;
        ns.names(&mut mount(&ns.volume_id()).await?).await
    }

    pub async fn copy(&self, restore: bool, key: &str) -> Result<usize> {
        let from = self.source(restore)?;
        let to = self.source(!restore)?;
        let mut src = mount(&from.volume_id()).await?;
        let mut dst = mount(&to.volume_id()).await?;
        from.copy_new(&mut src, key, to, &mut dst).await
    }
}
