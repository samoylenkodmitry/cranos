//! Bind a trusted installation to one dedicated namespace. Only owned
//! request data can outlive an entry. A stop drops the private reply.
use crate::{fat32, nvme};
use core::pin::Pin;
use cranos_runtime::files::{
    self, AsyncVolume, Config, DENIED, IO, Namespace, PAGE, Result, SIZE, UNAVAILABLE,
};

struct Disk(usize);
impl AsyncVolume for Disk {
    async fn read_pages(&mut self, offset: usize, data: &mut [u8]) -> Result<()> {
        nvme::background::transfer(self.0, offset, data, false)
            .await
            .map_err(|_| IO)
    }
    async fn write_pages(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        nvme::background::transfer(self.0, offset, &mut data.to_vec(), true)
            .await
            .map_err(|_| IO)
    }
}

async fn mount(volume: &[u8; 16]) -> Result<Disk> {
    let expected = files::header(volume);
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
        disk.read_pages(0, &mut page).await?;
        if page == expected && mounted.replace(disk).is_some() {
            return Err(UNAVAILABLE);
        }
    }
    mounted.ok_or(UNAVAILABLE)
}

#[derive(Clone)]
pub struct PrivateFiles {
    volume: [u8; 16],
    namespace: Namespace,
}

pub type Request = Pin<Box<dyn Future<Output = Result<(u64, Vec<u8>)>> + Send>>;

impl PrivateFiles {
    pub fn open(file: &str, bytes: &[u8]) -> Result<Self> {
        let raw = fat32::read_file("/esp/EFI/cranos/DATA.CFG", 4097).map_err(|_| DENIED)?;
        let config =
            Config::parse(core::str::from_utf8(&raw).map_err(|_| DENIED)?).ok_or(DENIED)?;
        let namespace = config.open(file, bytes).ok_or(DENIED)?;
        Ok(Self {
            volume: config.volume,
            namespace,
        })
    }

    pub fn request(&self, op: u64, len: usize, buf: &[u8]) -> Request {
        let files = self.clone();
        let mut message = buf[..files::FRAME].to_vec();
        Box::pin(async move {
            let mut disk = mount(&files.volume).await?;
            let n = files
                .namespace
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
