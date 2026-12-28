//! Writes the settings of a container into the changed blocks of its disk, before Windows starts.
//!
//! The installed Windows and its image stay as they are, see `cranos_runtime::windows_container`.

use core::cell::RefCell;

use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::{
    uefi_file_range_fits, uefi_sector_span, write_win_not_closed_err_into,
};
use cranos_runtime::registry::{File, Registry};
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::windows_container::{
    SOFTWARE, SYSTEM, agent_disk, give_letter, partitions, set_clock, set_programs,
};

use super::disks::*;
use crate::kprintln;
use crate::ntfs::{Disk, Places, places, windows_disk};
use crate::sync::SpinMutex;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use cranos_runtime::virtual_nvme::CowBudget;
use cranos_runtime::virtual_nvme::NVME_SECTOR_BYTES;
use cranos_runtime::win_snapshot::sha256_bytes;

static AGENT: &[u8] = include_bytes!(env!("CRANOS_WINDOWS_AGENT_FILE"));
static AGENT_DISK_CACHE: SpinMutex<Option<(Arc<Vec<u8>>, [u8; 32])>> = SpinMutex::new(None);

fn cached_agent_disk() -> (Arc<Vec<u8>>, [u8; 32]) {
    let mut guard = AGENT_DISK_CACHE.lock();
    if let Some((bytes, sha256)) = guard.as_ref() {
        return (Arc::clone(bytes), *sha256);
    }
    let raw = agent_disk(AGENT);
    let sha256 = sha256_bytes(&raw);
    let bytes = Arc::new(raw);
    *guard = Some((Arc::clone(&bytes), sha256));
    (bytes, sha256)
}

impl UefiDiskSet {
    pub(super) fn add_agent_disk(&mut self) -> Result<(), String> {
        if AGENT.is_empty() {
            return Err(String::from(
                "this build of CranOS has no agent for Windows",
            ));
        }
        let (bytes, sha256) = cached_agent_disk();
        let sectors = bytes.len() as u64 / NVME_SECTOR_BYTES;
        self.namespaces.push(GuestDisk::new(
            DiskSource::Memory {
                name: "agent",
                bytes,
                sha256,
            },
            sectors,
        ));
        Ok(())
    }

    pub(super) fn write_settings(&mut self) -> Result<(), String> {
        let disk = self.namespaces.first_mut().ok_or("the guest has no disk")?;
        let layer = Layer(RefCell::new(LayerState {
            disk,
            budget: &mut self.budget,
            scratch: Vec::new(),
        }));
        for start in partitions(|sector, to| (&layer).read(sector * NVME_SECTOR_BYTES, to).is_ok())?
        {
            let Some(software) = places(&layer, start, SOFTWARE)? else {
                continue;
            };
            // Windows writes the last settings when it closes its disk.
            let not_closed = |why: &str| {
                let mut msg = String::with_capacity(40 + why.len());
                write_win_not_closed_err_into(&mut msg, why);
                msg
            };
            if let Some(why) = windows_disk(&layer, 0, start).closes(FsKind::Ntfs, true) {
                return Err(not_closed(why));
            }
            let system = places(&layer, start, SYSTEM)?
                .ok_or("this Windows has no settings for its disks")?;
            let mut system = Registry::open(LayerFile {
                layer: &layer,
                places: system,
            })
            .map_err(not_closed)?;
            let mut software = Registry::open(LayerFile {
                layer: &layer,
                places: software,
            })
            .map_err(not_closed)?;
            let letter = give_letter(&mut system)?;
            set_clock(&mut system, letter)?;
            set_programs(&mut software, letter)?;
            kprintln!("[uefi] Windows opens the agent on {letter}: after the sign-in");
            return Ok(());
        }
        Err(String::from("the disk has no Windows that CranOS can read"))
    }
}

struct LayerState<'a> {
    disk: &'a mut GuestDisk,
    budget: &'a mut CowBudget,
    scratch: Vec<u8>,
}

struct Layer<'a>(RefCell<LayerState<'a>>);

const STACK_SECTOR_BYTES: usize = 4096;

impl Layer<'_> {
    fn write(&self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        let (first, skip, bytes) = uefi_sector_span(at, from.len(), NVME_SECTOR_BYTES)
            .ok_or("CranOS cannot read the disk of the guest")?;
        let mut state = self.0.borrow_mut();
        let LayerState {
            disk,
            budget,
            scratch,
        } = &mut *state;
        if bytes <= STACK_SECTOR_BYTES {
            let mut stack = [0u8; STACK_SECTOR_BYTES];
            let sectors = &mut stack[..bytes];
            if !disk.read_sectors(first, sectors, Blocks::Now) {
                return Err("CranOS cannot read the disk of the guest");
            }
            sectors[skip..skip + from.len()].copy_from_slice(from);
            return disk
                .write_sectors_budgeted(first, sectors, budget, Blocks::Now)
                .map_err(|_| "CranOS has no memory for the settings of Windows");
        }
        if scratch.len() < bytes {
            scratch.resize(bytes, 0);
        }
        let sectors = &mut scratch[..bytes];
        if !disk.read_sectors(first, sectors, Blocks::Now) {
            return Err("CranOS cannot read the disk of the guest");
        }
        sectors[skip..skip + from.len()].copy_from_slice(from);
        disk.write_sectors_budgeted(first, sectors, budget, Blocks::Now)
            .map_err(|_| "CranOS has no memory for the settings of Windows")
    }
}

impl Disk for &Layer<'_> {
    fn read(&self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        let (first, skip, bytes) = uefi_sector_span(at, to.len(), NVME_SECTOR_BYTES)
            .ok_or("CranOS cannot read the disk of the guest")?;
        let mut state = self.0.borrow_mut();
        if bytes <= STACK_SECTOR_BYTES {
            let mut stack = [0u8; STACK_SECTOR_BYTES];
            let sectors = &mut stack[..bytes];
            if !state.disk.read_sectors(first, sectors, Blocks::Now) {
                return Err("CranOS cannot read the disk of the guest");
            }
            to.copy_from_slice(&sectors[skip..skip + to.len()]);
            return Ok(());
        }
        let LayerState { disk, scratch, .. } = &mut *state;
        if scratch.len() < bytes {
            scratch.resize(bytes, 0);
        }
        let sectors = &mut scratch[..bytes];
        if !disk.read_sectors(first, sectors, Blocks::Now) {
            return Err("CranOS cannot read the disk of the guest");
        }
        to.copy_from_slice(&sectors[skip..skip + to.len()]);
        Ok(())
    }
}

struct LayerFile<'a, 'b> {
    layer: &'a Layer<'b>,
    places: Places,
}

impl LayerFile<'_, '_> {
    fn each(
        &self,
        mut at: u64,
        len: usize,
        mut part: impl FnMut(u64, core::ops::Range<usize>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        const SHORT: &str = "a settings file of Windows is too short";
        if !uefi_file_range_fits(at, len, self.places.size) {
            return Err(SHORT);
        }
        let mut done = 0;
        for &(start, size) in &self.places.parts {
            if done == len {
                break;
            }
            if at >= size {
                at -= size;
                continue;
            }
            let now = ((size - at) as usize).min(len - done);
            part(start + at, done..done + now)?;
            done += now;
            at = 0;
        }
        if done == len { Ok(()) } else { Err(SHORT) }
    }
}

impl File for LayerFile<'_, '_> {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        self.each(at, to.len(), |place, range| {
            self.layer.read(place, &mut to[range])
        })
    }

    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        self.each(at, from.len(), |place, range| {
            self.layer.write(place, &from[range])
        })
    }
}
