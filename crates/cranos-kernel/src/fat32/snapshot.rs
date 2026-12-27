//! Read a group of files from one FAT revision. All buffers are private
//! to this operation. A concurrent writer invalidates the whole result.
use super::{
    FAT32_EOC, FAT32_MASK, Fat32Volume, FatDirEntry, NOT_FOUND, Ordering, REVISION, resolve_esp,
};
use crate::nvme;
use cranos_runtime::kernel_queues_rpc_svc_hotpath::{
    ClusterSeenSet, locate_fat32_entry, plan_snapshot_page_window, should_stop_cluster_run,
    split_snapshot_path,
};

const PAGE: usize = 4096;
type Result<T> = core::result::Result<T, &'static str>;

pub(crate) struct Snapshot {
    volume: &'static Fat32Volume,
    revision: u64,
    fat: Option<(u64, Vec<u8>)>,
    entries: Vec<FatDirEntry>,
}

pub(crate) async fn read_complete_later(path: &str, limit: usize) -> Result<Vec<u8>> {
    let (folder, name) = split_snapshot_path(path);
    for _ in 0..3 {
        let revision = super::settled().await;
        let result = async { Snapshot::open(folder).await?.file(name, limit).await }.await;
        if revision == super::revision() {
            return result;
        }
    }
    Err("the boot partition changed during the read")
}

impl Snapshot {
    pub(crate) async fn open(path: &str) -> Result<Self> {
        let (volume, rel) = resolve_esp(path)?;
        let mut dir = Self {
            volume,
            revision: REVISION.load(Ordering::Acquire),
            fat: None,
            entries: Vec::new(),
        };
        dir.load_directory(volume.root_cluster).await?;
        for part in rel.split('/').filter(|s| !s.is_empty()) {
            let entry = dir.find(part)?;
            if !entry.is_dir {
                return Err("expected a directory");
            }
            let cluster = entry.first_cluster;
            dir.load_directory(cluster).await?;
        }
        Ok(dir)
    }

    pub(crate) fn current(&self) -> bool {
        self.revision == REVISION.load(Ordering::Acquire)
    }

    pub(crate) fn has_file(&self, name: &str) -> bool {
        self.entries
            .iter()
            .any(|e| !e.is_dir && e.name.eq_ignore_ascii_case(name))
    }

    fn find(&self, name: &str) -> Result<&FatDirEntry> {
        self.entries
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case(name))
            .ok_or(NOT_FOUND)
    }

    async fn read_into(&self, offset: u64, count: usize, buf: &mut Vec<u8>) -> Result<()> {
        let win = plan_snapshot_page_window(offset, count, PAGE)?;
        buf.clear();
        buf.resize(win.read_size, 0);
        let disk = nvme::OpenDisk::new(self.volume.disk_idx)?;
        nvme::background::transfer(&disk, win.aligned_offset, buf, false).await?;
        if !self.current() {
            return Err("FAT revision changed");
        }
        if win.skip != 0 {
            buf.copy_within(win.skip..win.skip + count, 0);
        }
        buf.truncate(count);
        Ok(())
    }

    async fn next(&mut self, cluster: u32) -> Result<u32> {
        let loc = locate_fat32_entry(
            self.volume.fat_byte_start,
            self.volume.fat_bytes,
            cluster,
            PAGE as u64,
        )?;
        if self.fat.as_ref().is_none_or(|(p, _)| *p != loc.page) {
            let mut page_buf = self
                .fat
                .take()
                .map_or_else(|| Vec::with_capacity(PAGE), |(_, buf)| buf);
            self.read_into(loc.page, PAGE, &mut page_buf).await?;
            self.fat = Some((loc.page, page_buf));
        }
        let (_, bytes) = self.fat.as_ref().unwrap();
        Ok(super::le32(bytes, loc.offset_in_page) & FAT32_MASK)
    }

    async fn load_directory(&mut self, mut cluster: u32) -> Result<()> {
        self.entries.clear();
        let mut parts = Vec::new();
        let mut seen = ClusterSeenSet::new();
        let mut data = Vec::with_capacity(self.volume.cluster_bytes);
        for _ in 0..64 {
            if !seen.insert(cluster) {
                return Err("cyclic FAT directory");
            }
            let base = self.volume.cluster_disk_byte(cluster)?;
            self.read_into(base, self.volume.cluster_bytes, &mut data)
                .await?;
            if Fat32Volume::decode_directory(base, &data, &mut self.entries, &mut parts) {
                return Ok(());
            }
            cluster = self.next(cluster).await?;
            if cluster >= FAT32_EOC {
                return Ok(());
            }
        }
        Err("FAT directory too large")
    }

    pub(crate) async fn file(&mut self, name: &str, limit: usize) -> Result<Vec<u8>> {
        let entry = self.find(name)?;
        let size = entry.size as usize;
        if entry.is_dir || size > limit {
            return Err("invalid file type or length");
        }
        let mut cluster = entry.first_cluster;
        let mut seen = ClusterSeenSet::new();
        let mut out = Vec::with_capacity(size);
        let mut chunk = Vec::new();
        let step = self.volume.cluster_bytes;
        // Adjacent clusters share a single bounded read. Do not cross a
        // discontinuity or accept a short chain as a smaller executable.
        while out.len() < size {
            let mut count = 0;
            let base = self.volume.cluster_disk_byte(cluster)?;
            loop {
                if !seen.insert(cluster) {
                    return Err("cyclic FAT file");
                }
                self.volume.cluster_disk_byte(cluster)?;
                count += step;
                if count >= size - out.len() {
                    break;
                }
                let next = self.next(cluster).await?;
                if next >= FAT32_EOC {
                    return Err("truncated FAT file");
                }
                let stop = should_stop_cluster_run(next, cluster, count, 128 * 1024);
                cluster = next;
                if stop {
                    break;
                }
            }
            let take = count.min(size - out.len());
            self.read_into(base, take, &mut chunk).await?;
            out.extend_from_slice(&chunk);
        }
        Ok(out)
    }
}
