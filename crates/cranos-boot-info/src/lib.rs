#![no_std]

pub mod bad_memory;
pub mod board_key;
pub mod digest;
pub mod pci;
pub mod slots;
pub mod timing;
pub mod watchdog;
pub mod wdat;

pub const BOOT_INFO_MAGIC: u64 = 0x4352_414E_4F53_3031; // "CRANOS01"
pub const KERNEL_VIRT_BASE: u64 = 0xFFFF_FFFF_8000_0000;
pub const KERNEL_STACK_TOP: u64 = 0xFFFF_FFFF_9000_0000;
pub const KERNEL_STACK_PAGES: u64 = 256; // 1 MiB kernel stack for Cranpose + LLM
/// Synthetic `BootInfo::active_slot` value indicating execution inside a disposable
/// CranOS AMD SVM candidate-kernel test guest before physical Slot B staging.
pub const CANDIDATE_GUEST_SLOT: u8 = 3;
/// `vmmcall` `RAX` status emitted by a candidate kernel after passing its in-guest self-check.
pub const CANDIDATE_GUEST_OK_VMMCALL: u64 = 0xC4A0_00F0;
/// `vmmcall` `RAX` status emitted by a candidate kernel panic hook inside a test guest.
pub const CANDIDATE_GUEST_PANIC_VMMCALL: u64 = 0xC4A0_00F1;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    Bgrx8 = 0,
    Rgbx8 = 1,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FramebufferInfo {
    pub phys_addr: u64,
    pub size: u64,
    pub width: u32,
    pub height: u32,
    pub stride_pixels: u32,
    pub format: PixelFormat,
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryKind {
    Usable = 0,
    Reserved = 1,
    AcpiReclaimable = 2,
    Mmio = 3,
    Kernel = 4,
    ModelWeights = 5,
    BootReclaimable = 6,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MemoryRegion {
    pub start: u64,
    pub len: u64,
    pub kind: MemoryKind,
    /// Former padding. 0, or [`bad_memory::NOTE`].
    pub note: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct UefiBootEntry {
    pub id: u16,
    pub active: u8,
    pub name_len: u8,
    pub name: [u8; 44],
}

impl UefiBootEntry {
    pub const ZERO: Self = Self {
        id: 0,
        active: 0,
        name_len: 0,
        name: [0; 44],
    };

    pub fn name_str(&self) -> &str {
        let len = (self.name_len as usize).min(self.name.len());
        core::str::from_utf8(&self.name[..len]).unwrap_or("")
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BootInfo {
    pub magic: u64,
    pub fb: FramebufferInfo,
    pub memory_map_ptr: u64,
    pub memory_map_len: u64,
    pub acpi_rsdp_addr: u64,
    pub kernel_phys_base: u64,
    pub kernel_size: u64,
    pub pml4_phys_addr: u64,
    pub model_phys_addr: u64,
    pub model_size: u64,
    pub model_name: [u8; 64],
    pub model_name_len: u32,
    /// Retired `model_load_ms` (always `0` in older bootloaders). Carries the tagged Slot B trial
    /// watchdog handoff word (`watchdog::encode_trial_watchdog_word`), preserving the exact
    /// `BootInfo` / `BootInfoV2` ABI layout and `TIMING_V2` entry tag.
    pub trial_watchdog_tagged: u32,
    pub has_1gib_pages: u8,
    pub has_static_net: u8,
    pub airgap_mode: u8,
    /// Recovery A (0), candidate or legacy B (1), or committed stable image (2).
    pub active_slot: u8,
    pub boot_current: u16,
    /// Former padding. Zero preserves the default on older bootloaders.
    pub vnc_disabled: u16,
    pub watchdog_secs: u32,
    pub smbios_addr: u64,
    pub uefi_runtime_services: u64,
    pub boot_entries_ptr: u64,
    pub boot_entries_len: u32,
    pub auth_token_len: u32,
    pub auth_token: [u8; 64],
    pub static_ip: [u8; 4],
    pub static_mask: [u8; 4],
    pub static_gw: [u8; 4],
    pub static_dns: [u8; 4],
    /// Identity-mapped copy of Ventoy's 512-byte `VentoyOsParam` UEFI variable, or `0`.
    pub ventoy_os_param_addr: u64,
    pub ventoy_os_param_len: u32,
    pub ventoy_img_loc_len: u32,
    /// Identity-mapped copy of Ventoy's `ventoy_image_location` disk region table, or `0`.
    pub ventoy_img_loc_addr: u64,
}

impl BootInfo {
    pub fn model_name_str(&self) -> &str {
        let len = (self.model_name_len as usize).min(self.model_name.len());
        core::str::from_utf8(&self.model_name[..len]).unwrap_or("")
    }

    pub fn auth_token_str(&self) -> &str {
        let len = (self.auth_token_len as usize).min(self.auth_token.len());
        core::str::from_utf8(&self.auth_token[..len]).unwrap_or("")
    }

    /// # Safety
    /// Caller must ensure `memory_map_ptr` is identity-mapped and valid.
    pub unsafe fn memory_regions(&self) -> &[MemoryRegion] {
        if self.memory_map_ptr == 0 || self.memory_map_len == 0 {
            return &[];
        }
        unsafe {
            core::slice::from_raw_parts(
                self.memory_map_ptr as *const MemoryRegion,
                self.memory_map_len as usize,
            )
        }
    }

    /// # Safety
    /// Caller must ensure `boot_entries_ptr` is identity-mapped and valid.
    pub unsafe fn uefi_boot_entries(&self) -> &[UefiBootEntry] {
        if self.boot_entries_ptr == 0 || self.boot_entries_len == 0 {
            return &[];
        }
        unsafe {
            core::slice::from_raw_parts(
                self.boot_entries_ptr as *const UefiBootEntry,
                self.boot_entries_len as usize,
            )
        }
    }
}
