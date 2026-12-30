use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_uefi_ovmf_size_err;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::win_platform::BOCHS_FB_SIZE;

use crate::svm_uefi::api::{
    DEFAULT_FIRMWARE_PATH, ROOM_FOR_DEVICES, Role, UefiVmLaunchConfig,
    resolve_default_firmware_path,
};
use crate::svm_uefi::disks::UefiDiskSet;
use crate::svm_uefi::platform::{LoadedFirmware, read_firmware};

pub(in crate::svm_uefi) struct Machine<'a> {
    pub(in crate::svm_uefi) fw_path: &'a str,
    pub(in crate::svm_uefi) fw_bytes: Arc<Vec<u8>>,
    pub(in crate::svm_uefi) fw_sha256: [u8; 32],
    pub(in crate::svm_uefi) disk: UefiDiskSet,
    pub(in crate::svm_uefi) mem_mib: usize,
    pub(in crate::svm_uefi) ram_bytes: usize,
}

impl<'a> Machine<'a> {
    pub(in crate::svm_uefi) fn open(cfg: &'a UefiVmLaunchConfig) -> Result<Self, String> {
        let fw_path = cfg
            .firmware_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| resolve_default_firmware_path().unwrap_or(DEFAULT_FIRMWARE_PATH));
        let LoadedFirmware {
            bytes: fw_bytes,
            sha256: fw_sha256,
        } = read_firmware(fw_path)?;
        if fw_bytes.len() < 0x20000 || !fw_bytes.len().is_multiple_of(4096) {
            return Err(format_uefi_ovmf_size_err(fw_bytes.len()));
        }
        let mut disk = UefiDiskSet::open(cfg.disk_spec.as_deref())?;
        if cfg.role != Role::Desktop {
            disk.add_agent_disk()?;
        }
        let mem_mib = cfg.mem_mib.clamp(512, MAX_GUEST_RAM_MIB);
        let ram_bytes = (mem_mib << 20).div_ceil(PAGE_2M as usize) * (PAGE_2M as usize);
        Ok(Self {
            fw_path,
            fw_bytes,
            fw_sha256,
            disk,
            mem_mib,
            ram_bytes,
        })
    }

    pub(in crate::svm_uefi) fn own_bytes(&self) -> usize {
        let firmware = self.fw_bytes.len().div_ceil(PAGE_2M as usize) * PAGE_2M as usize;
        firmware + BOCHS_FB_SIZE as usize + ROOM_FOR_DEVICES
    }

    pub(in crate::svm_uefi) fn one_container(&self) -> usize {
        self.ram_bytes / 4 + self.own_bytes()
    }
}
