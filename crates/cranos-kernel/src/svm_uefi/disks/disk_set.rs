use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_disk_idx_stack, take_zeroed_piece_buf,
};
use cranos_runtime::read_blocks::ReadBlocks;
use cranos_runtime::virtual_nvme::{
    CowBudget, CowReject, FrozenCowLayer, LayeredCowOverlay, NvmeNamespaceSpec,
};
use cranos_runtime::win_lifecycle::ActiveWindowsBacking;

use super::super::api::managed_image_rev_tag;
use super::guest_disk::{GuestDisk, no_changes};
use super::image_reads::{Fetch, Piece};
use super::source::DiskSource;
use crate::mem;
use crate::sync::SpinMutex;

pub(in crate::svm_uefi) struct UefiDiskSet {
    pub(in crate::svm_uefi) namespaces: Vec<GuestDisk>,
    pub(in crate::svm_uefi) budget: CowBudget,
    pub(in crate::svm_uefi) arrived: bool,
}

impl UefiDiskSet {
    pub(in crate::svm_uefi) fn open(spec: Option<&str>) -> Result<Self, String> {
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

    pub(in crate::svm_uefi) fn wants_blocks(&self) -> bool {
        self.namespaces
            .iter()
            .any(|disk| disk.image.wanted.is_some())
    }

    pub(in crate::svm_uefi) fn take_fetch(&mut self) -> Option<Fetch> {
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

    pub(in crate::svm_uefi) async fn begin_start_reads(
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

    pub(in crate::svm_uefi) fn drain_prefetched_reads(&mut self, mut on_hit: impl FnMut(u64, u64)) {
        for disk in &mut self.namespaces {
            for (bytes, ns) in disk.image.prefetched.drain(..) {
                on_hit(bytes, ns);
            }
        }
    }

    pub(in crate::svm_uefi) fn bring(&mut self, fetch: Fetch) {
        let disk = &mut self.namespaces[fetch.disk];
        disk.image.reader = Some(fetch.source);
        disk.image.away = false;
        disk.image.here.push(fetch.piece);
        disk.read_ns = disk.read_ns.saturating_add(fetch.took_ns);
        self.arrived = true;
    }

    pub(in crate::svm_uefi) fn begin_with(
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

    pub(in crate::svm_uefi) fn take_changes(&mut self) -> Vec<Arc<FrozenCowLayer>> {
        let mut out = Vec::with_capacity(self.namespaces.len());
        for disk in &mut self.namespaces {
            let frozen = core::mem::replace(&mut disk.cow, no_changes())
                .into_private()
                .into_frozen();
            out.push(Arc::new(frozen));
        }
        out
    }

    pub(in crate::svm_uefi) fn configure_budget(&mut self, budget: CowBudget) {
        self.budget = budget;
    }

    pub(in crate::svm_uefi) fn namespace_specs(&mut self) -> Vec<NvmeNamespaceSpec> {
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

    pub(in crate::svm_uefi) fn stats(&self) -> (u64, u64) {
        self.namespaces.iter().fold((0u64, 0u64), |(r, w), ns| {
            (r.saturating_add(ns.reads), w.saturating_add(ns.writes))
        })
    }

    pub(in crate::svm_uefi) fn io_timing_us(&self) -> (u64, u64) {
        let (r_ns, w_ns) = self.namespaces.iter().fold((0u64, 0u64), |(r, w), ns| {
            (r.saturating_add(ns.read_ns), w.saturating_add(ns.write_ns))
        });
        (r_ns / 1000, w_ns / 1000)
    }

    pub(in crate::svm_uefi) fn image_bytes(&self) -> (u64, u64) {
        self.namespaces.iter().fold((0, 0), |(bytes, again), disk| {
            (bytes + disk.image.bytes, again + disk.image.again)
        })
    }

    pub(in crate::svm_uefi) fn cow_pages(&self) -> usize {
        self.budget.used_pages()
    }

    pub(in crate::svm_uefi) fn cow_cap_pages(&self) -> usize {
        self.budget.max_pages()
    }

    pub(in crate::svm_uefi) fn cow_allocated_bytes(&self) -> usize {
        self.budget.accounted_bytes()
    }

    pub(in crate::svm_uefi) fn cow_overflows(&self) -> u64 {
        self.budget.overflows()
    }

    pub(in crate::svm_uefi) fn cow_first_reject(&self) -> Option<CowReject> {
        self.budget.first_reject()
    }

    pub(in crate::svm_uefi) fn fatal_cow_reject(&self) -> Option<CowReject> {
        self.budget.fatal_reject()
    }

    pub(in crate::svm_uefi) fn active_backing(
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
