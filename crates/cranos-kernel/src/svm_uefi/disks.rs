use crate::cpu;
use crate::kprintln;
use crate::mem;
use crate::npt::NptTable;
use crate::own_core;
use crate::sync::SpinMutex;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_disk_idx_stack;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_joined_3;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_joined_5;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_uefi_nvme_not_found_err;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::recycle_piece_buf;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::take_zeroed_piece_buf;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::with_uefi_namespace_backing_id;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::write_uefi_raw_hw_identity_into;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::read_blocks::ReadBlocks;
use cranos_runtime::virtual_nvme::CowBudget;
use cranos_runtime::virtual_nvme::CowReject;
use cranos_runtime::virtual_nvme::CowRejectReason;
use cranos_runtime::virtual_nvme::FrozenCowLayer;
use cranos_runtime::virtual_nvme::LayeredCowOverlay;
use cranos_runtime::virtual_nvme::NVME_SECTOR_BYTES;
use cranos_runtime::virtual_nvme::NvmeBackend;
use cranos_runtime::virtual_nvme::NvmeGuestMem;
use cranos_runtime::virtual_nvme::NvmeNamespaceSpec;
use cranos_runtime::win_lifecycle::ActiveWindowsBacking;

use super::api::*;

#[derive(Clone)]
pub(super) enum DiskSource {
    File {
        path: String,
        file: crate::ext4::OpenFile,
    },
    Raw {
        disk_idx: usize,
        hw_identity: String,
    },
    Memory {
        name: &'static str,
        bytes: Arc<Vec<u8>>,
        sha256: [u8; 32],
    },
}

fn copy_start_bytes(data: &crate::start_reads::Bytes, to: &mut [u8]) {
    let mut pos = 0usize;
    for slice in data.slices() {
        let n = slice.len().min(to.len().saturating_sub(pos));
        to[pos..pos + n].copy_from_slice(&slice[..n]);
        pos += n;
    }
    to[pos..].fill(0);
}

impl DiskSource {
    pub(super) fn read(&mut self, at: u64, to: &mut [u8]) -> bool {
        self.read_with_start(at, to, None)
    }

    pub(super) fn read_with_start(
        &mut self,
        at: u64,
        to: &mut [u8],
        start: Option<&crate::start_reads::StartReads>,
    ) -> bool {
        match self {
            // Only the desktop core uses the drives.
            Self::File { file, .. } => own_core::read_on_desktop(|| {
                if let Some(sr) = start
                    && let crate::start_reads::Answer::Data(data) = sr.read(at, to.len())
                {
                    copy_start_bytes(&data, to);
                    return true;
                }
                read_ext4_range(file, at, to)
            }),
            Self::Raw { disk_idx, .. } => {
                own_core::read_on_desktop(|| crate::nvme::read_bytes(*disk_idx, at, to).is_ok())
            }
            Self::Memory { bytes, .. } => {
                let bytes = bytes.get(at as usize..).unwrap_or_default();
                let len = bytes.len().min(to.len());
                to[..len].copy_from_slice(&bytes[..len]);
                to[len..].fill(0);
                true
            }
        }
    }
}

#[derive(Default)]
pub(super) struct ImageReads {
    pub(super) blocks: Arc<SpinMutex<ReadBlocks>>,
    pub(super) bytes: u64,
    pub(super) again: u64,
    pub(super) reader: Option<DiskSource>,
    pub(super) away: bool,
    pub(super) wanted: Option<(u64, usize)>,
    pub(super) here: Vec<Piece>,
    pub(super) free_bufs: Vec<Vec<u8>>,
    pub(super) missing: bool,
    pub(super) start: Option<Arc<crate::start_reads::StartReads>>,
    pub(super) prefetched: Vec<(u64, u64)>,
}

pub(super) struct Piece {
    pub(super) at: u64,
    pub(super) bytes: Vec<u8>,
    pub(super) good: bool,
    pub(super) used: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Blocks {
    Now,
    Later,
}

pub(super) struct Fetch {
    pub(super) disk: usize,
    pub(super) source: DiskSource,
    pub(super) start: Option<Arc<crate::start_reads::StartReads>>,
    pub(super) piece: Piece,
    pub(super) took_ns: u64,
}

impl Fetch {
    pub(super) fn read(&mut self) {
        let since = cpu::now_nanos();
        self.piece.good = self.source.read_with_start(
            self.piece.at,
            &mut self.piece.bytes,
            self.start.as_deref(),
        );
        self.took_ns = cpu::now_nanos().saturating_sub(since);
    }
}

impl ImageReads {
    pub(super) fn read(
        &mut self,
        source: &mut DiskSource,
        at: u64,
        to: &mut [u8],
        blocks: Blocks,
    ) -> bool {
        if matches!(source, DiskSource::Memory { .. }) {
            return source.read(at, to);
        }
        let end = at + to.len() as u64;
        if let Some(piece) = self
            .here
            .iter_mut()
            .find(|piece| piece.at <= at && end <= piece.at + piece.bytes.len() as u64)
        {
            piece.used = true;
            to.copy_from_slice(&piece.bytes[(at - piece.at) as usize..][..to.len()]);
            return piece.good;
        }
        if let Some(start) = &self.start {
            let t0 = cpu::now_nanos();
            if let Some(data) = start.look(at, to.len()) {
                copy_start_bytes(&data, to);
                let took = cpu::now_nanos().saturating_sub(t0);
                self.bytes += to.len() as u64;
                self.again += self.blocks.lock().note(at, to.len());
                self.prefetched.push((to.len() as u64, took));
                return true;
            }
        }
        if blocks == Blocks::Later {
            self.missing = true;
            if !self.away {
                self.wanted.get_or_insert((at, to.len()));
            }
            return false;
        }
        self.count(at, to.len());
        source.read(at, to)
    }

    pub(super) fn count(&mut self, at: u64, bytes: usize) {
        self.bytes += bytes as u64;
        self.again += self.blocks.lock().note(at, bytes);
        if let Some(start) = &self.start {
            start.note(at, bytes);
        }
    }

    pub(super) fn command_ended(&mut self) {
        let waits = self.missing;
        let mut idx = 0;
        while idx < self.here.len() {
            if core::mem::take(&mut self.here[idx].used) && !waits {
                let piece = self.here.swap_remove(idx);
                recycle_piece_buf(&mut self.free_bufs, piece.bytes, 8, 512 * 1024);
            } else {
                idx += 1;
            }
        }
    }
}

pub(super) struct GuestDisk {
    pub(super) source: DiskSource,
    pub(super) image: ImageReads,
    pub(super) total_sectors: u64,
    pub(super) cow: LayeredCowOverlay,
    pub(super) reads: u64,
    pub(super) writes: u64,
    pub(super) read_ns: u64,
    pub(super) write_ns: u64,
}

pub(super) struct UefiDiskSet {
    pub(super) namespaces: Vec<GuestDisk>,
    pub(super) budget: CowBudget,
    pub(super) arrived: bool,
}

impl UefiDiskSet {
    pub(super) fn open(spec: Option<&str>) -> Result<Self, String> {
        let budget = CowBudget::for_host_heap(mem::heap_free_bytes());
        let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(Self {
                namespaces: Vec::new(),
                budget,
                arrived: false,
            });
        };
        if raw.eq_ignore_ascii_case("disk:auto") || raw.eq_ignore_ascii_case("auto") {
            let count = crate::nvme::disk_count();
            let mut namespaces = Vec::with_capacity(count.saturating_add(1));
            // Prefer a dedicated Windows Boot Manager virtual ESP image on NSID 1 when staged
            // so OVMF always chainloads bootmgfw.efi rather than host GRUB/CranOS, followed by
            // all physical NVMe disks (CoW) so BCD locates the real Windows OS partition (`winsys`).
            for esp_cand in [
                "vol0:/cranos/win_boot_esp.img",
                "vol0:/cranos/win_esp_test.img",
            ] {
                if let Ok(esp) = GuestDisk::open(esp_cand) {
                    namespaces.push(esp);
                    break;
                }
            }
            for idx in 0..count {
                let disk_spec = format_disk_idx_stack(idx);
                if let Ok(disk) = GuestDisk::open(disk_spec.as_str()) {
                    namespaces.push(disk);
                }
            }
            if namespaces.is_empty() {
                return Err(String::from(
                    "no NVMe disks or Windows image found for disk:auto",
                ));
            }
            return Ok(Self {
                namespaces,
                budget,
                arrived: false,
            });
        }
        // Accept comma-separated multi-disk specs (e.g. "vol0:/cranos/win_boot_esp.img,disk:0,disk:1").
        if raw.contains(',') {
            let parts_est = raw.bytes().filter(|&b| b == b',').count() + 1;
            let mut namespaces = Vec::with_capacity(parts_est);
            for part in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                namespaces.push(GuestDisk::open(part)?);
            }
            return Ok(Self {
                namespaces,
                budget,
                arrived: false,
            });
        }
        Ok(Self {
            namespaces: alloc::vec![GuestDisk::open(raw)?],
            budget,
            arrived: false,
        })
    }

    pub(super) fn wants_blocks(&self) -> bool {
        self.namespaces
            .iter()
            .any(|disk| disk.image.wanted.is_some())
    }

    pub(super) fn take_fetch(&mut self) -> Option<Fetch> {
        let (at, disk) = self
            .namespaces
            .iter_mut()
            .enumerate()
            .find(|(_, disk)| disk.image.wanted.is_some())?;
        let (from, bytes) = disk.image.wanted.take()?;
        disk.image.count(from, bytes);
        disk.image.away = true;
        let source = disk
            .image
            .reader
            .take()
            .unwrap_or_else(|| disk.source.clone());
        let piece_bytes = take_zeroed_piece_buf(&mut disk.image.free_bufs, bytes);
        let start = disk.image.start.clone();
        Some(Fetch {
            disk: at,
            source,
            start,
            piece: Piece {
                at: from,
                bytes: piece_bytes,
                good: false,
                used: false,
            },
            took_ns: 0,
        })
    }

    pub(super) async fn begin_start_reads(
        &mut self,
        program: u64,
    ) -> Option<Arc<crate::start_reads::StartReads>> {
        let disk = self.namespaces.first_mut()?;
        let DiskSource::File { path, file } = &disk.source else {
            return None;
        };
        if !file.has_queue() {
            return None;
        }
        let image_path = file.path_with_volume(path);
        let len = file.size();
        let source = crate::svm_mmio::ImageSource::Ext4(Arc::new(SpinMutex::new(file.clone())));
        let sr = crate::start_reads::StartReads::begin(source, &image_path, len, program)
            .await
            .map(Arc::new)?;
        disk.image.start = Some(Arc::clone(&sr));
        Some(sr)
    }

    pub(super) fn drain_prefetched_reads(&mut self, mut on_hit: impl FnMut(u64, u64)) {
        for disk in &mut self.namespaces {
            for (bytes, ns) in disk.image.prefetched.drain(..) {
                on_hit(bytes, ns);
            }
        }
    }

    pub(super) fn bring(&mut self, fetch: Fetch) {
        let disk = &mut self.namespaces[fetch.disk];
        disk.image.reader = Some(fetch.source);
        disk.image.away = false;
        disk.image.here.push(fetch.piece);
        disk.read_ns = disk.read_ns.saturating_add(fetch.took_ns);
        self.arrived = true;
    }

    pub(super) fn begin_with(
        &mut self,
        changes: &[Arc<FrozenCowLayer>],
        read: Arc<SpinMutex<ReadBlocks>>,
    ) {
        // Only the first disk has an image.
        if let Some(disk) = self.namespaces.first_mut() {
            disk.image.blocks = read;
        }
        for (disk, changes) in self.namespaces.iter_mut().zip(changes) {
            disk.cow = LayeredCowOverlay::new_shared(changes.clone());
        }
    }

    pub(super) fn take_changes(&mut self) -> Vec<Arc<FrozenCowLayer>> {
        let mut out = Vec::with_capacity(self.namespaces.len());
        for disk in &mut self.namespaces {
            let frozen = core::mem::replace(&mut disk.cow, no_changes())
                .into_private()
                .into_frozen();
            out.push(Arc::new(frozen));
        }
        out
    }

    pub(super) fn configure_budget(&mut self, budget: CowBudget) {
        self.budget = budget;
    }

    pub(super) fn namespace_specs(&mut self) -> Vec<NvmeNamespaceSpec> {
        if self.namespaces.is_empty() {
            return alloc::vec![NvmeNamespaceSpec::from_backing_and_gpt(
                0,
                b"cranos:uefi:empty",
                None
            )];
        }
        let mut out = Vec::with_capacity(self.namespaces.len());
        for disk in &mut self.namespaces {
            out.push(disk.namespace_spec());
        }
        out
    }

    pub(super) fn stats(&self) -> (u64, u64) {
        self.namespaces.iter().fold((0u64, 0u64), |(r, w), ns| {
            (r.saturating_add(ns.reads), w.saturating_add(ns.writes))
        })
    }

    pub(super) fn io_timing_us(&self) -> (u64, u64) {
        let (r_ns, w_ns) = self.namespaces.iter().fold((0u64, 0u64), |(r, w), ns| {
            (r.saturating_add(ns.read_ns), w.saturating_add(ns.write_ns))
        });
        (r_ns / 1000, w_ns / 1000)
    }

    pub(super) fn image_bytes(&self) -> (u64, u64) {
        self.namespaces.iter().fold((0, 0), |(bytes, again), disk| {
            (bytes + disk.image.bytes, again + disk.image.again)
        })
    }

    pub(super) fn cow_pages(&self) -> usize {
        self.budget.used_pages()
    }

    pub(super) fn cow_cap_pages(&self) -> usize {
        self.budget.max_pages()
    }

    pub(super) fn cow_allocated_bytes(&self) -> usize {
        self.budget.accounted_bytes()
    }

    pub(super) fn cow_overflows(&self) -> u64 {
        self.budget.overflows()
    }

    pub(super) fn cow_first_reject(&self) -> Option<CowReject> {
        self.budget.first_reject()
    }

    pub(super) fn fatal_cow_reject(&self) -> Option<CowReject> {
        self.budget.fatal_reject()
    }

    pub(super) fn active_backing(
        &mut self,
        raw_spec: Option<&str>,
        agent_enabled: bool,
    ) -> ActiveWindowsBacking {
        if let Some(GuestDisk {
            source: DiskSource::File { path, file },
            ..
        }) = self.namespaces.first_mut()
            && !raw_spec.is_some_and(|spec| spec.contains(','))
        {
            let rev_tag = managed_image_rev_tag(file);
            ActiveWindowsBacking::ManagedImage {
                profile_id: String::from("win11_shared"),
                image_path: path.clone(),
                overlay_id: String::from("win11_shared.overlay"),
                base_rev_tag: rev_tag,
                shared: true,
                agent_enabled,
            }
        } else {
            ActiveWindowsBacking::LegacyWholeDisk {
                disk_spec: String::from(raw_spec.unwrap_or("").trim()),
            }
        }
    }
}

impl NvmeBackend for UefiDiskSet {
    fn total_sectors(&self) -> u64 {
        self.namespaces.first().map_or(0, |disk| disk.total_sectors)
    }

    fn read_sectors(&mut self, lba: u64, dst: &mut [u8]) -> bool {
        self.read_ns_sectors(1, lba, dst)
    }

    fn write_sectors(&mut self, lba: u64, src: &[u8]) -> bool {
        self.write_ns_sectors(1, lba, src)
    }

    fn namespace_count(&self) -> u32 {
        self.namespaces.len().max(1) as u32
    }

    fn namespace_sectors(&self, nsid: u32) -> u64 {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            self.namespaces[(nsid - 1) as usize].total_sectors
        } else {
            0
        }
    }

    fn read_ns_sectors(&mut self, nsid: u32, lba: u64, dst: &mut [u8]) -> bool {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            self.namespaces[(nsid - 1) as usize].read_sectors(lba, dst, Blocks::Later)
        } else {
            false
        }
    }

    fn write_ns_sectors(&mut self, nsid: u32, lba: u64, src: &[u8]) -> bool {
        if nsid >= 1 && (nsid as usize) <= self.namespaces.len() {
            let sectors = (src.len() as u64) / NVME_SECTOR_BYTES;
            match self.namespaces[(nsid - 1) as usize].write_sectors_budgeted(
                lba,
                src,
                &mut self.budget,
                Blocks::Later,
            ) {
                Ok(()) => true,
                Err(_) if self.namespaces[(nsid - 1) as usize].image.missing => false,
                Err(reason) => {
                    if self.budget.record_reject(nsid, lba, sectors, reason) {
                        kprintln!(
                            "[uefi] CoW write rejected (nsid={} lba={} sectors={} reason={} used={}/{} pages, slab={} MiB, heap_free={} MiB)",
                            nsid,
                            lba,
                            sectors,
                            reason.as_str(),
                            self.budget.used_pages(),
                            self.budget.max_pages(),
                            self.budget.slab_bytes() / (1024 * 1024),
                            mem::heap_free_bytes() / (1024 * 1024),
                        );
                    }
                    false
                }
            }
        } else {
            false
        }
    }

    fn take_missing(&mut self) -> bool {
        self.namespaces
            .iter_mut()
            .any(|disk| core::mem::take(&mut disk.image.missing))
    }

    fn deallocate_ns_sectors(&mut self, nsid: u32, lba: u64, sector_count: u32) -> bool {
        let Some(disk) = (nsid as usize)
            .checked_sub(1)
            .and_then(|at| self.namespaces.get_mut(at))
        else {
            return false;
        };
        let bytes = u64::from(sector_count) * NVME_SECTOR_BYTES;
        disk.cow
            .drop_range(lba * NVME_SECTOR_BYTES, bytes, &mut self.budget);
        true
    }
}

impl GuestDisk {
    pub(super) fn new(source: DiskSource, total_sectors: u64) -> Self {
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

    pub(super) fn write_sectors_budgeted(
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

    pub(super) fn read_sectors(&mut self, lba: u64, dst: &mut [u8], blocks: Blocks) -> bool {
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

pub(super) fn read_ext4_range(
    file: &mut crate::ext4::OpenFile,
    byte_off: u64,
    dst: &mut [u8],
) -> bool {
    dst.fill(0);
    let mut got = 0usize;
    while got < dst.len() {
        match file.read_at(byte_off + got as u64, &mut dst[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(_) => return false,
        }
    }
    true
}

pub(super) fn write_guest(
    npt: &mut NptTable,
    mem: &GuestMemTable,
    vm_id: SparseVmId,
    gpa: u64,
    bytes: &[u8],
) -> bool {
    const DISK_NT_MIN: usize = 32 * 1024;
    let frame = || mem::alloc_sparse_guest_frame(vm_id);
    npt.ensure_ram_range_writable_with(gpa, bytes.len(), frame, || {})
        .is_ok()
        && unsafe { mem::write_guest_bytes_nt(mem, gpa, bytes, DISK_NT_MIN) }
}

pub(super) struct SharedNvmeMem<'a> {
    pub(super) npt: &'a mut NptTable,
    pub(super) mem: &'a GuestMemTable,
    pub(super) vm_id: SparseVmId,
}

impl NvmeGuestMem for SharedNvmeMem<'_> {
    fn read_gpa(&self, gpa: u64, dst: &mut [u8]) -> bool {
        if self.mem.layout().gpa_to_offset(gpa, dst.len()).is_none() {
            return false;
        }
        let mut pos = 0usize;
        while pos < dst.len() {
            let cur = gpa + pos as u64;
            let rem = dst.len() - pos;
            if let Some((hpa, avail)) = self.mem.translate_chunk(cur, rem) {
                let take = avail.min(rem);
                unsafe {
                    core::ptr::copy_nonoverlapping(hpa as *const u8, dst[pos..].as_mut_ptr(), take);
                }
                pos += take;
            } else {
                let page_rem = (PAGE_2M - (cur & (PAGE_2M - 1))) as usize;
                let take = rem.min(page_rem);
                dst[pos..pos + take].fill(0);
                pos += take;
            }
        }
        true
    }

    fn write_gpa(&mut self, gpa: u64, src: &[u8]) -> bool {
        if self.mem.layout().gpa_to_offset(gpa, src.len()).is_none() {
            return false;
        }
        write_guest(self.npt, self.mem, self.vm_id, gpa, src)
    }
}
