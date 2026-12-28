//! Pure-safe, dependency-free NVIDIA GPU microarchitecture matrix, GSP-RM `570.144`
//! class bindings, and bare-metal GPU HAL value types.

use crate::kernels::NvKernelBlob;

/// GSP-RM firmware release matched by CranOS's bare-metal NVIDIA HAL.
pub const GSP_RM_VERSION: &str = "570.144";

/// NVIDIA PCI vendor identifier.
pub const NVIDIA_VENDOR_ID: u16 = 0x10DE;

/// VirtIO PCI vendor identifier.
pub const VIRTIO_VENDOR_ID: u16 = 0x1AF4;

/// VirtIO GPU PCI device identifier.
pub const VIRTIO_GPU_DEVICE_ID: u16 = 0x1050;

/// Default compute subchannel index used across CranOS bare-metal command rings.
pub const SUBCH_COMPUTE: u8 = 1;

/// Default DMA copy-engine subchannel index used across CranOS bare-metal command rings.
pub const SUBCH_DMA_COPY: u8 = 4;

/// GSP-RM `570.144` hardware class IDs and QMD/SASS format versions for one NVIDIA family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvClassIds {
    /// GPFIFO channel class ID (`0xC46F` Turing, `0xC56F` Ampere/Ada).
    pub gpfifo: u32,
    /// DMA copy-engine class ID (`0xC5B5` Turing, `0xC7B5` Ampere/Ada).
    pub dma_copy: u32,
    /// Compute engine class ID (`0xC5C0` Turing, `0xC7C0` Ampere, `0xC9C0` Ada).
    pub compute: u32,
    /// 3D graphics engine class ID (`0xC597` Turing, `0xC797` Ampere, `0xC997` Ada).
    pub graphics_3d: u32,
    /// Queue Meta Data major version (`2` Turing, `3` Ampere/Ada).
    pub qmd_major: u8,
    /// Queue Meta Data minor version (`3` Turing, `0` Ampere/Ada).
    pub qmd_minor: u8,
    /// SASS binary ISA code (`0x75` Turing, `0x86` Ampere, `0x89` Ada).
    pub sass_version: u8,
}

impl NvClassIds {
    /// Encodes the `SET_SPA_VERSION` (`0x0310`) register word (`(major << 8) | minor`):
    /// `0x0705` (Turing `sm_75`), `0x0806` (Ampere `sm_86`), `0x0809` (Ada `sm_89`).
    pub const fn spa_version(self) -> u32 {
        (((self.sass_version >> 4) as u32) << 8) | ((self.sass_version & 0x0F) as u32)
    }

    /// Compute subchannel PCAS signaling method offset:
    /// `0x02BC` (`SEND_SIGNALING_PCAS_B`) for `QMD v02_03`, `0x02C0` (`SEND_SIGNALING_PCAS2_B`)
    /// for `QMD v03_00` (Ampere/Ada).
    pub const fn pcas_signaling_method(self) -> u32 {
        if self.qmd_major >= 3 { 0x02C0 } else { 0x02BC }
    }
}

/// GSP-RM `570.144` firmware & SM capability profile for one NVIDIA GPU architecture family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvGspFirmwareProfile {
    /// Firmware family directory prefix (`tu10x`, `ga10x`, `ad10x`).
    pub family: &'static str,
    /// Signed ELF signature section name inside `gsp.bin`.
    pub gsp_sig_section: &'static str,
    /// Maximum configurable per-SM shared memory capacity in KiB (`64` Turing, `100` Ampere/Ada).
    pub max_sm_shared_mem_kib: u16,
    /// Whether this family uses LIBOS3 (`GA10x`/`AD10x`) rather than LIBOS2 (`TU10x`).
    pub uses_libos3: bool,
}

/// Supported bare-metal NVIDIA GPU microarchitectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvArch {
    /// Turing (`sm_75`, e.g. TU102/TU104/TU106/TU116).
    TuringSm75,
    /// Ampere (`sm_86`, e.g. GA102/GA104/GA106/GA107).
    AmpereSm86,
    /// Ada Lovelace (`sm_89`, e.g. AD102/AD103/AD104/AD106/AD107).
    AdaSm89,
    /// Unrecognized or non-NVIDIA compute architecture.
    Other,
}

/// Every recognized NVIDIA GPU microarchitecture in support order.
pub const ALL_SUPPORTED_ARCHES: [NvArch; 3] =
    [NvArch::TuringSm75, NvArch::AmpereSm86, NvArch::AdaSm89];

impl NvArch {
    /// Canonical SM architecture name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::TuringSm75 => "sm_75",
            Self::AmpereSm86 => "sm_86",
            Self::AdaSm89 => "sm_89",
            Self::Other => "unknown",
        }
    }

    /// Numeric SM revision (`75`, `86`, `89`) when recognized.
    pub const fn sm_number(self) -> Option<u32> {
        match self {
            Self::TuringSm75 => Some(75),
            Self::AmpereSm86 => Some(86),
            Self::AdaSm89 => Some(89),
            Self::Other => None,
        }
    }

    /// Classifies an NVIDIA PCI device ID by microarchitecture range.
    pub const fn from_pci_device(device_id: u16) -> Self {
        match device_id {
            0x1E00..=0x21FF => Self::TuringSm75,
            0x2200..=0x25FF => Self::AmpereSm86,
            0x2600..=0x28FF => Self::AdaSm89,
            _ => Self::Other,
        }
    }

    /// Classifies an NVIDIA GPU from its `NV_PMC_BOOT_0` (`0x000000`) register value
    /// (`chip_id = (boot0 >> 20) & 0x1FF`: `TU10x` `0x160..=0x16F`, `GA10x` `0x170..=0x17F`,
    /// `AD10x` `0x190..=0x19F`).
    pub const fn from_pmc_boot0(boot0: u32) -> Self {
        let chip_id = (boot0 >> 20) & 0x1FF;
        match chip_id {
            0x160..=0x16F => Self::TuringSm75,
            0x170..=0x17F => Self::AmpereSm86,
            0x190..=0x19F => Self::AdaSm89,
            _ => Self::Other,
        }
    }

    /// Returns GSP-RM `570.144` firmware metadata for supported NVIDIA families.
    pub const fn gsp_firmware_profile(self) -> Option<NvGspFirmwareProfile> {
        match self {
            Self::TuringSm75 => Some(NvGspFirmwareProfile {
                family: "tu10x",
                gsp_sig_section: ".fwsignature_tu10x",
                max_sm_shared_mem_kib: 64,
                uses_libos3: false,
            }),
            Self::AmpereSm86 => Some(NvGspFirmwareProfile {
                family: "ga10x",
                gsp_sig_section: ".fwsignature_ga10x",
                max_sm_shared_mem_kib: 100,
                uses_libos3: true,
            }),
            Self::AdaSm89 => Some(NvGspFirmwareProfile {
                family: "ad10x",
                gsp_sig_section: ".fwsignature_ad10x",
                max_sm_shared_mem_kib: 100,
                uses_libos3: true,
            }),
            Self::Other => None,
        }
    }

    /// Returns GSP-RM `570.144` class IDs for `self`, falling back to Turing `sm_75` defaults
    /// when `self` is [`NvArch::Other`].
    pub const fn active_classes_or_turing(self) -> NvClassIds {
        match self.classes() {
            Some(c) => c,
            None => match Self::TuringSm75.classes() {
                Some(t) => t,
                None => unreachable!(),
            },
        }
    }

    /// Returns GSP-RM `570.144` hardware class bindings and QMD/SASS versions.
    pub const fn classes(self) -> Option<NvClassIds> {
        match self {
            Self::TuringSm75 => Some(NvClassIds {
                gpfifo: 0xC46F,
                dma_copy: 0xC5B5,
                compute: 0xC5C0,
                graphics_3d: 0xC597,
                qmd_major: 2,
                qmd_minor: 3,
                sass_version: 0x75,
            }),
            Self::AmpereSm86 => Some(NvClassIds {
                gpfifo: 0xC56F,
                dma_copy: 0xC7B5,
                compute: 0xC7C0,
                graphics_3d: 0xC797,
                qmd_major: 3,
                qmd_minor: 0,
                sass_version: 0x86,
            }),
            Self::AdaSm89 => Some(NvClassIds {
                gpfifo: 0xC56F,
                dma_copy: 0xC7B5,
                compute: 0xC9C0,
                graphics_3d: 0xC997,
                qmd_major: 3,
                qmd_minor: 0,
                sass_version: 0x89,
            }),
            Self::Other => None,
        }
    }
}

/// GPU virtual memory allocation returned by a bare-metal GPU HAL implementation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuAllocation {
    /// Virtual address in the GPU page table.
    pub gpu_va: u64,
    /// Backing VRAM offset or physical address.
    pub phys_or_offset: u64,
    /// Allocated byte size.
    pub size: u64,
}

/// Compute kernel launch parameters submitted through the bare-metal GPU HAL.
#[derive(Clone, Copy)]
pub struct GpuLaunchDesc<'a> {
    /// Precompiled SASS kernel metadata and machine code.
    pub kernel: &'a NvKernelBlob,
    /// GPU virtual address where `kernel.code` is uploaded.
    pub prog_va: u64,
    /// GPU virtual address of constant buffer 0 (`cbuf0`), or `0` when unused.
    pub cbuf0_va: u64,
    /// CTA grid dimensions `[x, y, z]`.
    pub grid: [u32; 3],
    /// Threads-per-CTA block dimensions `[x, y, z]`.
    pub block: [u32; 3],
}

/// Snapshot of bare-metal GPU readiness, VRAM usage, thermal reading, and copy queue state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuTelemetry {
    /// Whether the GPU compute/GSP pipeline is initialized and ready.
    pub ready: bool,
    /// Currently allocated VRAM in MiB.
    pub vram_used_mib: u64,
    /// Remaining free VRAM in MiB.
    pub vram_free_mib: u64,
    /// Core temperature in degrees Celsius.
    pub temp_c: i32,
    /// Whether the DMA copy engine is currently idle.
    pub copy_idle: bool,
}
