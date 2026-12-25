//! Pure-safe multi-architecture NVIDIA bare-metal GPU HAL encoder and verifier.
//!
//! Covers GSP-RM `570.144` class metadata, hardware limits, `QMD v03_00` (256-byte /
//! 64-DWORD) descriptor encoding/validation for Ampere (`sm_86`, `0xC7C0`) and Ada
//! Lovelace (`sm_89`, `0xC9C0`), `0xC7C0`/`0xC9C0` compute pushbuffer emission, `0xC5B5`/
//! `0xC7B5` DMA copy-engine streams, and `0xC46F`/`0xC56F` GPFIFO packet codecs.

#![forbid(unsafe_code)]

use core::fmt;

/// GSP-RM firmware release matched by this bare-metal HAL.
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

/// Maximum GPU virtual address supported by 49-bit QMD/DMA/window fields (`[48:0]`).
pub const MAX_GPU_VA_49: u64 = (1u64 << 49) - 1;

/// Maximum GPU virtual address supported by 40-bit semaphore, PCAS, dep-QMD, and GPFIFO fields (`[39:0]`).
pub const MAX_GPU_VA_40: u64 = (1u64 << 40) - 1;

/// Supported bare-metal NVIDIA GPU microarchitectures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuArch {
    /// Turing (`sm_75`, e.g. TU102/TU104/TU106/TU116).
    TuringSm75,
    /// Ampere (`sm_86`, e.g. GA102/GA104/GA106/GA107).
    AmpereSm86,
    /// Ada Lovelace (`sm_89`, e.g. AD102/AD103/AD104/AD106/AD107).
    AdaSm89,
    /// Unrecognized or non-NVIDIA compute architecture.
    Other,
}

impl GpuArch {
    /// Canonical SM architecture string.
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

    /// Returns GSP-RM `570.144` hardware class bindings and QMD/SASS versions.
    pub const fn classes(self) -> Option<GpuClassIds> {
        match self {
            Self::TuringSm75 => Some(GpuClassIds {
                gpfifo: 0xC46F,
                dma_copy: 0xC5B5,
                compute: 0xC5C0,
                graphics_3d: 0xC597,
                qmd_major: 2,
                qmd_minor: 3,
                sass_version: 0x75,
            }),
            Self::AmpereSm86 => Some(GpuClassIds {
                gpfifo: 0xC56F,
                dma_copy: 0xC7B5,
                compute: 0xC7C0,
                graphics_3d: 0xC797,
                qmd_major: 3,
                qmd_minor: 0,
                sass_version: 0x86,
            }),
            Self::AdaSm89 => Some(GpuClassIds {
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

    /// Returns silicon execution ceilings enforced before GPU launch.
    pub const fn limits(self) -> Option<GpuArchLimits> {
        match self {
            Self::TuringSm75 => Some(GpuArchLimits {
                max_grid_dim: [0x7FFF_FFFF, 65_535, 65_535],
                max_block_dim: [1024, 1024, 64],
                max_threads_per_cta: 1024,
                max_shared_mem_bytes: 64 * 1024,
                max_registers_per_thread: 255,
                max_sm_config_shared_mem_code: 0x11,
                program_va_bits: 49,
                semaphore_va_bits: 40,
            }),
            Self::AmpereSm86 | Self::AdaSm89 => Some(GpuArchLimits {
                max_grid_dim: [0x7FFF_FFFF, 65_535, 65_535],
                max_block_dim: [1024, 1024, 64],
                max_threads_per_cta: 1024,
                max_shared_mem_bytes: 100 * 1024,
                max_registers_per_thread: 255,
                max_sm_config_shared_mem_code: 0x1A,
                program_va_bits: 49,
                semaphore_va_bits: 40,
            }),
            Self::Other => None,
        }
    }
}

/// Hardware engine classes and QMD/SASS metadata registered with GSP-RM `570.144`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuClassIds {
    /// Channel GPFIFO class ID (`0xC46F` / `0xC56F`).
    pub gpfifo: u32,
    /// DMA Copy Engine class ID (`0xC5B5` / `0xC7B5`).
    pub dma_copy: u32,
    /// Compute engine class ID (`0xC5C0` / `0xC7C0` / `0xC9C0`).
    pub compute: u32,
    /// 3D graphics engine class ID (`0xC597` / `0xC797` / `0xC997`).
    pub graphics_3d: u32,
    /// QMD major version (`2` for Turing, `3` for Ampere/Ada).
    pub qmd_major: u8,
    /// QMD minor version (`3` for `v02_03`, `0` for `v03_00`).
    pub qmd_minor: u8,
    /// Hardware `SASS_VERSION` (`0x75`, `0x86`, `0x89`).
    pub sass_version: u8,
}

/// Per-architecture compute launch and addressing limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuArchLimits {
    /// Maximum `(X, Y, Z)` CTA grid dimensions.
    pub max_grid_dim: [u32; 3],
    /// Maximum `(X, Y, Z)` threads along each CTA axis.
    pub max_block_dim: [u32; 3],
    /// Maximum total threads (`block.x * block.y * block.z`) per CTA.
    pub max_threads_per_cta: u32,
    /// Maximum per-CTA dynamic/static shared memory bytes.
    pub max_shared_mem_bytes: u32,
    /// Maximum registers allocated per thread (`0..=255`).
    pub max_registers_per_thread: u32,
    /// `MAX_SM_CONFIG_SHARED_MEM_SIZE` code (`0x11` = 64 KiB, `0x1A` = 100 KiB).
    pub max_sm_config_shared_mem_code: u8,
    /// Maximum GPU virtual address width for shader/constant-buffer pointers.
    pub program_va_bits: u8,
    /// Maximum GPU virtual address width for semaphore/PCAS/GPFIFO pointers.
    pub semaphore_va_bits: u8,
}

/// Cross-architecture dispatch configuration for GSP-RM `570.144`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArchDispatchPlan {
    /// Target GPU architecture.
    pub arch: GpuArch,
    /// Hardware class IDs.
    pub classes: GpuClassIds,
    /// Hardware compute limits.
    pub limits: GpuArchLimits,
    /// Hardware QMD descriptor size in bytes (`256`).
    pub qmd_bytes: usize,
    /// Compute PCAS signaling method offset (`SEND_SIGNALING_PCAS_B` vs `PCAS2_B`).
    pub pcas_signaling_method: u16,
    /// Whether this microarchitecture is actively exercised by live silicon bring-up today.
    pub live_silicon_enabled: bool,
}

impl ArchDispatchPlan {
    /// Validates that a compiled SASS binary SM matches this plan's target GPU SM.
    pub const fn verify_binary_sm(self, binary_sm: u32) -> Result<(), HalError> {
        let Some(device_sm) = self.arch.sm_number() else {
            return Err(HalError::UnsupportedArch(self.arch));
        };
        if device_sm != binary_sm {
            return Err(HalError::BinarySmMismatch {
                device_sm,
                binary_sm,
            });
        }
        Ok(())
    }
}

/// Builds a validated [`ArchDispatchPlan`] for `arch`, enforcing cross-SM binary compatibility.
pub const fn arch_dispatch_plan(
    arch: GpuArch,
    binary_sm: u32,
) -> Result<ArchDispatchPlan, HalError> {
    let Some(classes) = arch.classes() else {
        return Err(HalError::UnsupportedArch(arch));
    };
    let Some(limits) = arch.limits() else {
        return Err(HalError::UnsupportedArch(arch));
    };
    let pcas_signaling_method = match arch {
        GpuArch::TuringSm75 => method::compute::SEND_SIGNALING_PCAS_B,
        GpuArch::AmpereSm86 | GpuArch::AdaSm89 => method::compute::SEND_SIGNALING_PCAS2_B,
        GpuArch::Other => return Err(HalError::UnsupportedArch(arch)),
    };
    let plan = ArchDispatchPlan {
        arch,
        classes,
        limits,
        qmd_bytes: 256,
        pcas_signaling_method,
        live_silicon_enabled: matches!(arch, GpuArch::TuringSm75),
    };
    if let Err(err) = plan.verify_binary_sm(binary_sm) {
        return Err(err);
    }
    Ok(plan)
}

/// Returns the complete GSP-RM `570.144` multi-architecture dispatch capability matrix.
pub const fn all_arch_dispatch_plans() -> [ArchDispatchPlan; 3] {
    let Ok(sm75) = arch_dispatch_plan(GpuArch::TuringSm75, 75) else {
        unreachable!();
    };
    let Ok(sm86) = arch_dispatch_plan(GpuArch::AmpereSm86, 86) else {
        unreachable!();
    };
    let Ok(sm89) = arch_dispatch_plan(GpuArch::AdaSm89, 89) else {
        unreachable!();
    };
    [sm75, sm86, sm89]
}

/// Fail-closed validation or encoding failure in the bare-metal GPU HAL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HalError {
    /// Architecture is unknown or unsupported.
    UnsupportedArch(GpuArch),
    /// Architecture uses a different QMD format than requested.
    IncompatibleQmdArch {
        /// Architecture supplied by caller.
        arch: GpuArch,
        /// Required QMD major version (`3`).
        expected_qmd_major: u8,
    },
    /// Compiled SASS binary targets a different SM than the destination queue/device.
    BinarySmMismatch {
        /// Target device SM number.
        device_sm: u32,
        /// Compiled binary SM number.
        binary_sm: u32,
    },
    /// GPU virtual address is zero or violates hardware alignment.
    UnalignedAddress {
        /// Field name.
        field: &'static str,
        /// Invalid VA value.
        addr: u64,
        /// Required byte alignment.
        align: u64,
    },
    /// GPU virtual address exceeds hardware field bit width.
    AddressOverflow {
        /// Field name.
        field: &'static str,
        /// Invalid VA value.
        addr: u64,
        /// Maximum supported bit width (`40` or `49`).
        max_bits: u8,
    },
    /// Zero dimension where strictly positive dimension is required.
    ZeroDimension {
        /// Field name.
        field: &'static str,
    },
    /// Grid dimension exceeds hardware raster limits.
    GridExceedsLimit {
        /// Grid axis name.
        axis: &'static str,
        /// Requested count.
        value: u32,
        /// Maximum allowed count.
        max: u32,
    },
    /// Block thread counts or product exceed CTA hardware limit.
    BlockExceedsLimit {
        /// Requested `(x, y, z)` block dimensions.
        dims: [u32; 3],
        /// Total threads per CTA (`x * y * z`).
        threads_per_cta: u32,
        /// Maximum threads per CTA (`1024`).
        max_threads: u32,
    },
    /// Shared memory request exceeds per-CTA ceiling.
    SharedMemoryExceedsLimit {
        /// Requested shared memory bytes.
        bytes: u32,
        /// Maximum allowed shared memory bytes.
        max_bytes: u32,
    },
    /// Register count per thread exceeds hardware register file ceiling.
    RegisterCountExceedsLimit {
        /// Requested registers per thread.
        regs: u32,
        /// Maximum allowed registers (`255`).
        max_regs: u32,
    },
    /// Constant buffer size exceeds 13-bit shifted-4 limit or misses 16-byte alignment.
    InvalidConstantBufferSize {
        /// Constant buffer bank index (`0..=7`).
        bank: u8,
        /// Requested byte size.
        bytes: u32,
        /// Maximum byte size (`131_056`).
        max_bytes: u32,
    },
    /// Subchannel index is out of valid hardware range `0..=7`.
    InvalidSubchannel {
        /// Supplied subchannel index.
        subchannel: u8,
    },
    /// DMA copy parameters violate non-zero length, alignment, pitch, or non-overlap rules.
    InvalidDmaRange {
        /// Specific constraint failure description.
        reason: &'static str,
    },
    /// Fixed pushbuffer storage cannot fit emitted dwords.
    PushbufOverflow {
        /// Dwords needed for this emission.
        needed_dwords: usize,
        /// Remaining capacity in dwords.
        remaining_dwords: usize,
    },
    /// GPFIFO entry or method stream header fails structural decoding/bounds checks.
    MalformedCommand {
        /// Specific failure description.
        reason: &'static str,
    },
}

impl fmt::Display for HalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedArch(arch) => {
                write!(f, "unsupported GPU architecture {}", arch.name())
            }
            Self::IncompatibleQmdArch {
                arch,
                expected_qmd_major,
            } => write!(
                f,
                "architecture {} does not use QMD major version {}",
                arch.name(),
                expected_qmd_major
            ),
            Self::BinarySmMismatch {
                device_sm,
                binary_sm,
            } => write!(
                f,
                "cross-SM binary mismatch: device is sm_{device_sm} but binary targets sm_{binary_sm}"
            ),
            Self::UnalignedAddress { field, addr, align } => {
                write!(
                    f,
                    "{field} address {addr:#x} must be non-zero and {align}-byte aligned"
                )
            }
            Self::AddressOverflow {
                field,
                addr,
                max_bits,
            } => {
                write!(
                    f,
                    "{field} address {addr:#x} exceeds {max_bits}-bit GPU VA limit"
                )
            }
            Self::ZeroDimension { field } => write!(f, "{field} must be non-zero"),
            Self::GridExceedsLimit { axis, value, max } => {
                write!(f, "grid.{axis}={value} exceeds limit {max}")
            }
            Self::BlockExceedsLimit {
                dims,
                threads_per_cta,
                max_threads,
            } => write!(
                f,
                "block {:?} ({threads_per_cta} threads/CTA) exceeds limit {max_threads}",
                dims
            ),
            Self::SharedMemoryExceedsLimit { bytes, max_bytes } => {
                write!(f, "shared memory {bytes} B exceeds ceiling {max_bytes} B")
            }
            Self::RegisterCountExceedsLimit { regs, max_regs } => {
                write!(f, "register count {regs} exceeds ceiling {max_regs}")
            }
            Self::InvalidConstantBufferSize {
                bank,
                bytes,
                max_bytes,
            } => write!(
                f,
                "constant buffer bank {bank} size {bytes} B must be non-zero, 16-byte aligned, <= {max_bytes} B"
            ),
            Self::InvalidSubchannel { subchannel } => {
                write!(f, "subchannel {subchannel} out of hardware range 0..=7")
            }
            Self::InvalidDmaRange { reason } => write!(f, "invalid DMA range: {reason}"),
            Self::PushbufOverflow {
                needed_dwords,
                remaining_dwords,
            } => write!(
                f,
                "pushbuffer overflow: need {needed_dwords} dwords, only {remaining_dwords} left"
            ),
            Self::MalformedCommand { reason } => write!(f, "malformed command: {reason}"),
        }
    }
}

impl core::error::Error for HalError {}

/// Verified hardware method offsets for GPFIFO (`0xC46F`/`0xC56F`), Compute
/// (`0xC5C0`/`0xC7C0`/`0xC9C0`), and DMA Copy (`0xC5B5`/`0xC7B5`) engines.
pub mod method {
    /// Common method shared across host/engine classes to bind an object instance on a subchannel.
    pub const SET_OBJECT: u16 = 0x0000;

    /// GPFIFO (`0xC46F` / `0xC56F`) host channel methods.
    pub mod gpfifo {
        /// Non-stall interrupt trigger (`NVC56F_NON_STALL_INTERRUPT`).
        pub const NON_STALL_INTERRUPT: u16 = 0x0020;
        /// Lower 32 bits of channel semaphore GPU VA (`NVC56F_SEM_ADDR_LO`).
        pub const SEM_ADDR_LO: u16 = 0x005C;
        /// Upper 8 bits of channel semaphore GPU VA (`NVC56F_SEM_ADDR_HI`).
        pub const SEM_ADDR_HI: u16 = 0x0060;
        /// Lower 32 bits of channel semaphore payload (`NVC56F_SEM_PAYLOAD_LO`).
        pub const SEM_PAYLOAD_LO: u16 = 0x0064;
        /// Upper 32 bits of channel semaphore payload (`NVC56F_SEM_PAYLOAD_HI`).
        pub const SEM_PAYLOAD_HI: u16 = 0x0068;
        /// Channel semaphore execute control (`NVC56F_SEM_EXECUTE`).
        pub const SEM_EXECUTE: u16 = 0x006C;
    }

    /// Compute engine (`0xC5C0` Turing / `0xC7C0` Ampere / `0xC9C0` Ada) methods.
    pub mod compute {
        /// 32-bit report semaphore payload lower (`NVC7C0_SET_REPORT_SEMAPHORE_PAYLOAD_LOWER`).
        pub const SET_REPORT_SEMAPHORE_PAYLOAD_LOWER: u16 = 0x0158;
        /// 32-bit report semaphore payload upper (`NVC7C0_SET_REPORT_SEMAPHORE_PAYLOAD_UPPER`).
        pub const SET_REPORT_SEMAPHORE_PAYLOAD_UPPER: u16 = 0x015C;
        /// 32-bit report semaphore address lower (`NVC7C0_SET_REPORT_SEMAPHORE_ADDRESS_LOWER`).
        pub const SET_REPORT_SEMAPHORE_ADDRESS_LOWER: u16 = 0x0160;
        /// 8-bit report semaphore address upper (`NVC7C0_SET_REPORT_SEMAPHORE_ADDRESS_UPPER`).
        pub const SET_REPORT_SEMAPHORE_ADDRESS_UPPER: u16 = 0x0164;
        /// Report semaphore execution trigger (`NVC7C0_REPORT_SEMAPHORE_EXECUTE`).
        pub const REPORT_SEMAPHORE_EXECUTE: u16 = 0x0168;
        /// WFI shader cache invalidation (`NVC7C0_INVALIDATE_SHADER_CACHES`).
        pub const INVALIDATE_SHADER_CACHES: u16 = 0x021C;
        /// Shader shared memory 64-bit window base upper (`NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_A`).
        pub const SET_SHADER_SHARED_MEMORY_WINDOW_A: u16 = 0x02A0;
        /// Shader shared memory 64-bit window base lower (`NVC7C0_SET_SHADER_SHARED_MEMORY_WINDOW_B`).
        pub const SET_SHADER_SHARED_MEMORY_WINDOW_B: u16 = 0x02A4;
        /// QMD VA shifted right 8 bits (`NVC7C0_SEND_PCAS_A`).
        pub const SEND_PCAS_A: u16 = 0x02B4;
        /// Inline QMD signaling range/delta (`NVC7C0_SEND_PCAS_B`).
        pub const SEND_PCAS_B: u16 = 0x02B8;
        /// Turing signaling PCAS action (`NVC5C0_SEND_SIGNALING_PCAS_B`).
        pub const SEND_SIGNALING_PCAS_B: u16 = 0x02BC;
        /// Ampere/Ada signaling PCAS2 action (`NVC7C0_SEND_SIGNALING_PCAS2_B` / `NVC9C0_SEND_SIGNALING_PCAS2_B`).
        pub const SEND_SIGNALING_PCAS2_B: u16 = 0x02C0;
        /// Non-throttled shader local memory size upper (`NVC7C0_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A`).
        pub const SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A: u16 = 0x02E4;
        /// Compute SPA version register (`NVC7C0_SET_SPA_VERSION`).
        pub const SET_SPA_VERSION: u16 = 0x0310;
        /// Shader local memory base upper (`NVC7C0_SET_SHADER_LOCAL_MEMORY_A`).
        pub const SET_SHADER_LOCAL_MEMORY_A: u16 = 0x0790;
        /// Shader local memory base lower (`NVC7C0_SET_SHADER_LOCAL_MEMORY_B`).
        pub const SET_SHADER_LOCAL_MEMORY_B: u16 = 0x0794;
        /// Shader local memory window upper (`NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_A`).
        pub const SET_SHADER_LOCAL_MEMORY_WINDOW_A: u16 = 0x07B0;
        /// Shader local memory window lower (`NVC7C0_SET_SHADER_LOCAL_MEMORY_WINDOW_B`).
        pub const SET_SHADER_LOCAL_MEMORY_WINDOW_B: u16 = 0x07B4;
        /// No-WFI shader cache invalidation (`NVC7C0_INVALIDATE_SHADER_CACHES_NO_WFI`).
        pub const INVALIDATE_SHADER_CACHES_NO_WFI: u16 = 0x1698;
        /// Semaphore release/trap A: 40-bit VA upper (`NVC7C0_SET_REPORT_SEMAPHORE_A`).
        pub const SEMAPHORE_A: u16 = 0x1B00;
        /// Semaphore release/trap B: 32-bit VA lower (`NVC7C0_SET_REPORT_SEMAPHORE_B`).
        pub const SEMAPHORE_B: u16 = 0x1B04;
        /// Semaphore release/trap C: 32-bit payload (`NVC7C0_SET_REPORT_SEMAPHORE_C`).
        pub const SEMAPHORE_C: u16 = 0x1B08;
        /// Semaphore release/trap D: execute flags (`NVC7C0_SET_REPORT_SEMAPHORE_D`).
        pub const SEMAPHORE_D: u16 = 0x1B0C;

        /// Cache invalidation flag: instruction cache.
        pub const INVAL_INSTRUCTION: u32 = 1 << 0;
        /// Cache invalidation flag: shader global/data L1 cache.
        pub const INVAL_DATA: u32 = 1 << 4;
        /// Cache invalidation flag: shader constant cache.
        pub const INVAL_CONSTANT: u32 = 1 << 12;

        /// `SEMAPHORE_D` structure size bit forcing a 1-word (32-bit) write.
        pub const SEMAPHORE_D_ONE_WORD: u32 = 1 << 28;
    }

    /// DMA Copy Engine (`0xC5B5` Turing / `0xC7B5` Ampere+Ada) methods.
    pub mod dma {
        /// No-operation (`NVC7B5_NOP`).
        pub const NOP: u16 = 0x0100;
        /// Copy-engine semaphore address upper (`NVC7B5_SET_SEMAPHORE_A`).
        pub const SET_SEMAPHORE_A: u16 = 0x0240;
        /// Copy-engine semaphore address lower (`NVC7B5_SET_SEMAPHORE_B`).
        pub const SET_SEMAPHORE_B: u16 = 0x0244;
        /// Copy-engine 32-bit semaphore payload (`NVC7B5_SET_SEMAPHORE_PAYLOAD`).
        pub const SET_SEMAPHORE_PAYLOAD: u16 = 0x0248;
        /// Copy-engine 64-bit semaphore payload upper (`NVC7B5_SET_SEMAPHORE_PAYLOAD_UPPER`).
        pub const SET_SEMAPHORE_PAYLOAD_UPPER: u16 = 0x024C;
        /// Trigger DMA transfer or standalone semaphore release (`NVC7B5_LAUNCH_DMA`).
        pub const LAUNCH_DMA: u16 = 0x0300;
        /// Source VA upper bits (`NVC7B5_OFFSET_IN_UPPER`).
        pub const OFFSET_IN_UPPER: u16 = 0x0400;
        /// Source VA lower 32 bits (`NVC7B5_OFFSET_IN_LOWER`).
        pub const OFFSET_IN_LOWER: u16 = 0x0404;
        /// Destination VA upper bits (`NVC7B5_OFFSET_OUT_UPPER`).
        pub const OFFSET_OUT_UPPER: u16 = 0x0408;
        /// Destination VA lower 32 bits (`NVC7B5_OFFSET_OUT_LOWER`).
        pub const OFFSET_OUT_LOWER: u16 = 0x040C;
        /// Source row stride in bytes (`NVC7B5_PITCH_IN`).
        pub const PITCH_IN: u16 = 0x0410;
        /// Destination row stride in bytes (`NVC7B5_PITCH_OUT`).
        pub const PITCH_OUT: u16 = 0x0414;
        /// Bytes copied per line (`NVC7B5_LINE_LENGTH_IN`).
        pub const LINE_LENGTH_IN: u16 = 0x0418;
        /// Number of lines for 2D copy (`NVC7B5_LINE_COUNT`).
        pub const LINE_COUNT: u16 = 0x041C;

        /// `LAUNCH_DMA_DATA_TRANSFER_TYPE_NONE`.
        pub const LAUNCH_DMA_TRANSFER_NONE: u32 = 0;
        /// `LAUNCH_DMA_DATA_TRANSFER_TYPE_PIPELINED`.
        pub const LAUNCH_DMA_TRANSFER_PIPELINED: u32 = 1;
        /// `LAUNCH_DMA_DATA_TRANSFER_TYPE_NON_PIPELINED`.
        pub const LAUNCH_DMA_TRANSFER_NON_PIPELINED: u32 = 2;
        /// `LAUNCH_DMA_FLUSH_ENABLE_TRUE`.
        pub const LAUNCH_DMA_FLUSH_ENABLE: u32 = 1 << 2;
        /// `LAUNCH_DMA_SEMAPHORE_TYPE_RELEASE_ONE_WORD_SEMAPHORE`.
        pub const LAUNCH_DMA_SEMAPHORE_RELEASE_ONE_WORD: u32 = 1 << 3;
        /// `LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH`.
        pub const LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH: u32 = 1 << 7;
        /// `LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH`.
        pub const LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH: u32 = 1 << 8;
        /// `LAUNCH_DMA_MULTI_LINE_ENABLE_TRUE`.
        pub const LAUNCH_DMA_MULTI_LINE_ENABLE: u32 = 1 << 9;
    }
}

/// Memory barrier emitted by a QMD release semaphore (`CWD_MEMBAR` / `RELEASE0_MEMBAR_TYPE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ReleaseMembar {
    /// No front-end sysmem barrier.
    FeNone = 0,
    /// Issue front-end sysmembar before releasing completion semaphore.
    FeSysmembar = 1,
}

/// QMD release semaphore payload footprint (`RELEASE0_STRUCTURE_SIZE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum SemaphoreSize {
    /// Four 32-bit words including GPU timestamp (`0`).
    FourWords = 0,
    /// Single 32-bit word (`1`).
    OneWord = 1,
    /// Two 32-bit words (`2`).
    TwoWords = 2,
}

/// Dependent QMD hardware trigger action (`DEPENDENT_QMD0_ACTION`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DependentQmdAction {
    /// Increment circular queue PUT pointer (`0`).
    IncrementPut = 0,
    /// Schedule dependent QMD directly (`1`).
    Schedule = 1,
    /// Invalidate QMD, copy state, and schedule (`3`).
    InvalidateCopySchedule = 3,
    /// Decrement dependent QMD dependency counter (`4`).
    DecrementDependence = 4,
}

/// Ampere/Ada signaling `SEND_SIGNALING_PCAS2_B` hardware action (`NVC7C0_SEND_SIGNALING_PCAS2_B_PCAS_ACTION_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Pcas2Action {
    /// No action (`0x0`).
    Nop = 0x0,
    /// Invalidate cached QMD (`0x1`).
    Invalidate = 0x1,
    /// Schedule already-copied QMD (`0x2`).
    Schedule = 0x2,
    /// Invalidate, copy QMD from RAM/VRAM, and schedule execution (`0x3`).
    InvalidateCopySchedule = 0x3,
    /// Prefetch QMD and schedule execution (`0x9`).
    PrefetchSchedule = 0x9,
    /// Invalidate, prefetch shader, copy QMD, and schedule execution (`0xA`).
    InvalidatePrefetchCopySchedule = 0xA,
}

/// Validated QMD constant-buffer binding descriptor (`bank 0..=7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstantBufferDesc {
    /// 256-byte aligned GPU virtual address (`<= 49` bits).
    pub gpu_va: u64,
    /// Byte size (`> 0`, 16-byte aligned, `<= 131_056` bytes).
    pub size_bytes: u32,
    /// Set `CONSTANT_BUFFER_INVALIDATE(i)` on launch.
    pub invalidate: bool,
}

/// QMD `RELEASE0` completion semaphore configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdRelease0 {
    /// Semaphore GPU virtual address (`<= 40` bits, aligned to 4/8/16 bytes per structure size).
    pub address: u64,
    /// 64-bit payload written to `RELEASE0_PAYLOAD_LOWER`/`UPPER`.
    pub payload: u64,
    /// Structure size (`OneWord`, `TwoWords`, or `FourWords`).
    pub structure_size: SemaphoreSize,
    /// Front-end barrier emitted before semaphore release.
    pub membar: ReleaseMembar,
}

/// QMD dependent QMD chaining specification (`DEPENDENT_QMD0_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdDependent {
    /// 256-byte aligned GPU virtual address (`<= 40` bits) of next QMD.
    pub next_qmd_va: u64,
    /// Hardware trigger action (`InvalidateCopySchedule`, `Schedule`, etc.).
    pub action: DependentQmdAction,
    /// Enable hardware prefetch for the dependent QMD.
    pub prefetch: bool,
}

/// Complete launch specification for encoding a validated `QMD v03_00` descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdV03_00Spec {
    /// Target Ampere (`sm_86`) or Ada Lovelace (`sm_89`) architecture.
    pub arch: GpuArch,
    /// Optional compiled SASS SM version checked against `arch` to prevent cross-SM mismatch.
    pub binary_sm: Option<u32>,
    /// 256-byte aligned GPU virtual address (`<= 49` bits) of SASS program entry.
    pub prog_va: u64,
    /// Byte size of compiled SASS kernel (for program prefetch sizing).
    pub code_size_bytes: u32,
    /// CTA grid dimensions `(x, y, z)`.
    pub grid: [u32; 3],
    /// CTA thread block dimensions `(x, y, z)`.
    pub block: [u32; 3],
    /// Per-CTA shared memory size in bytes.
    pub shared_mem_bytes: u32,
    /// Per-thread register count (`0..=255`).
    pub register_count: u32,
    /// Local memory high size in bytes (usually `0` unless kernel spills).
    pub local_mem_high_bytes: u32,
    /// Barrier count (`0..=31`).
    pub barrier_count: u8,
    /// Up to 8 constant buffer slots `[0..8]`.
    pub constant_buffers: [Option<ConstantBufferDesc>; 8],
    /// Optional `RELEASE0` completion semaphore.
    pub release0: Option<QmdRelease0>,
    /// Optional dependent QMD chaining target.
    pub dependent_qmd: Option<QmdDependent>,
}

impl QmdV03_00Spec {
    /// Constructs a minimal validated `QMD v03_00` launch spec without release or chaining.
    pub const fn minimal(arch: GpuArch, prog_va: u64, grid: [u32; 3], block: [u32; 3]) -> Self {
        Self {
            arch,
            binary_sm: None,
            prog_va,
            code_size_bytes: 256,
            grid,
            block,
            shared_mem_bytes: 0,
            register_count: 32,
            local_mem_high_bytes: 0,
            barrier_count: 1,
            constant_buffers: [None; 8],
            release0: None,
            dependent_qmd: None,
        }
    }
}

/// Decoded observable fields extracted from a `QMD v03_00` descriptor for verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdV03_00Decoded {
    /// `QMD_MAJOR_VERSION` (`3`).
    pub qmd_major: u8,
    /// `QMD_VERSION` (`0`).
    pub qmd_minor: u8,
    /// `SASS_VERSION` (`0x86` for Ampere `sm_86`, `0x89` for Ada `sm_89`).
    pub sass_version: u8,
    /// Decoded `(grid.x, grid.y, grid.z)`.
    pub grid: [u32; 3],
    /// Decoded `(block.x, block.y, block.z)`.
    pub block: [u32; 3],
    /// Decoded 49-bit program GPU virtual address.
    pub prog_va: u64,
    /// Decoded shared memory bytes.
    pub shared_mem_bytes: u32,
    /// Decoded `REGISTER_COUNT_V`.
    pub register_count: u32,
    /// Bitmask of `CONSTANT_BUFFER_VALID(0..8)`.
    pub cbuf_valid_mask: u8,
    /// Decoded `RELEASE0_ENABLE`.
    pub release0_enabled: bool,
    /// Decoded 40-bit `RELEASE0_ADDRESS`.
    pub release0_addr: u64,
    /// Decoded 64-bit `RELEASE0_PAYLOAD`.
    pub release0_payload: u64,
    /// Decoded `DEPENDENT_QMD0_ENABLE`.
    pub dependent_enabled: bool,
    /// Decoded dependent QMD VA (`DEPENDENT_QMD0_POINTER << 8`).
    pub dependent_va: u64,
}

/// Bit-accurate 256-byte (64-DWORD) Ampere/Ada `QMD v03_00` Queue Meta Data block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdV03_00 {
    /// Raw little-endian 256-byte QMD hardware image.
    pub bytes: [u8; 256],
}

impl QmdV03_00 {
    /// Returns a zero-initialized `QMD v03_00` descriptor.
    pub const fn zeroed() -> Self {
        Self { bytes: [0u8; 256] }
    }

    /// Reads little-endian DWORD `index` (`0..64`).
    pub fn dword(&self, index: usize) -> u32 {
        let off = index * 4;
        u32::from_le_bytes([
            self.bytes[off],
            self.bytes[off + 1],
            self.bytes[off + 2],
            self.bytes[off + 3],
        ])
    }

    /// Sets inclusive multi-word bitfield `MW(hi:lo)` in `0..2048`.
    pub fn set_bits(&mut self, hi: usize, lo: usize, val: u64) {
        debug_assert!(lo <= hi && hi < 2048);
        let width = hi - lo + 1;
        let mut v = if width >= 64 {
            val
        } else {
            val & ((1u64 << width) - 1)
        };
        let mut bit = lo;
        let mut rem = width;
        while rem > 0 {
            let byte_idx = bit / 8;
            let bit_off = bit % 8;
            let take = rem.min(8 - bit_off);
            let mask = (((1u16 << take) - 1) << bit_off) as u8;
            self.bytes[byte_idx] = (self.bytes[byte_idx] & !mask) | (((v as u8) << bit_off) & mask);
            v >>= take;
            bit += take;
            rem -= take;
        }
    }

    /// Reads inclusive multi-word bitfield `MW(hi:lo)` in `0..2048`.
    pub fn get_bits(&self, hi: usize, lo: usize) -> u64 {
        debug_assert!(lo <= hi && hi < 2048);
        let width = hi - lo + 1;
        let mut out = 0u64;
        let mut shift = 0usize;
        let mut bit = lo;
        let mut rem = width;
        while rem > 0 {
            let byte_idx = bit / 8;
            let bit_off = bit % 8;
            let take = rem.min(8 - bit_off);
            let mask = ((1u16 << take) - 1) as u8;
            let chunk = ((self.bytes[byte_idx] >> bit_off) & mask) as u64;
            out |= chunk << shift;
            shift += take;
            bit += take;
            rem -= take;
        }
        out
    }

    /// Validates `spec` fail-closed and encodes a hardware-ready 256-byte `QMD v03_00` descriptor.
    pub fn encode(spec: &QmdV03_00Spec) -> Result<Self, HalError> {
        let classes = validate_qmd_v3_spec(spec)?;
        let limits = spec
            .arch
            .limits()
            .ok_or(HalError::UnsupportedArch(spec.arch))?;

        let mut q = Self::zeroed();
        let shmem_aligned = align_up_u32(spec.shared_mem_bytes, 128);
        let smem_cfg = smem_config_code(shmem_aligned);
        let prefetch_blocks =
            ((align_up_u64(spec.code_size_bytes.max(1) as u64, 256)) >> 8).min(0x1FF);

        // Scheduling, cache invalidation, and call/sampler flags.
        q.set_bits(133, 128, 0x3F); // QMD_GROUP_ID
        q.set_bits(134, 134, 1); // SM_GLOBAL_CACHING_ENABLE
        q.set_bits(189, 189, 1); // INVALIDATE_SHADER_DATA_CACHE
        q.set_bits(190, 190, 1); // INVALIDATE_INSTRUCTION_CACHE
        q.set_bits(191, 191, 1); // INVALIDATE_SHADER_CONSTANT_CACHE
        q.set_bits(287, 256, (spec.prog_va >> 8) & 0xFFFF_FFFF); // PROGRAM_PREFETCH_ADDR_LOWER_SHIFTED
        q.set_bits(369, 368, if spec.release0.is_some() { 1 } else { 3 }); // CWD_MEMBAR_TYPE
        q.set_bits(378, 378, 1); // API_VISIBLE_CALL_LIMIT = NO_CHECK
        q.set_bits(382, 382, 1); // SAMPLER_INDEX = VIA_HEADER_INDEX

        // CTA grid and thread block dimensions.
        q.set_bits(415, 384, spec.grid[0] as u64); // CTA_RASTER_WIDTH
        q.set_bits(431, 416, spec.grid[1] as u64); // CTA_RASTER_HEIGHT
        q.set_bits(463, 448, spec.grid[2] as u64); // CTA_RASTER_DEPTH
        q.set_bits(607, 592, spec.block[0] as u64); // CTA_THREAD_DIMENSION0
        q.set_bits(623, 608, spec.block[1] as u64); // CTA_THREAD_DIMENSION1
        q.set_bits(639, 624, spec.block[2] as u64); // CTA_THREAD_DIMENSION2

        // Shared memory configuration, register count, barriers, and QMD v03_00 version.
        q.set_bits(561, 544, shmem_aligned as u64); // SHARED_MEMORY_SIZE
        q.set_bits(567, 562, smem_cfg as u64); // MIN_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(574, 569, limits.max_sm_config_shared_mem_code as u64); // MAX_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(579, 576, classes.qmd_minor as u64); // QMD_VERSION = 0
        q.set_bits(583, 580, classes.qmd_major as u64); // QMD_MAJOR_VERSION = 3
        q.set_bits(656, 648, spec.register_count as u64); // REGISTER_COUNT_V
        q.set_bits(662, 657, smem_cfg as u64); // TARGET_SM_CONFIG_SHARED_MEM_SIZE
        q.set_bits(767, 763, (spec.barrier_count as u64).min(31)); // BARRIER_COUNT

        // Constant buffers 0..8.
        for (bank, slot) in spec.constant_buffers.iter().enumerate() {
            let Some(cb) = slot else { continue };
            q.set_bits(640 + bank, 640 + bank, 1); // CONSTANT_BUFFER_VALID(i)
            let base = 1024 + bank * 64;
            q.set_bits(base + 31, base, cb.gpu_va & 0xFFFF_FFFF); // ADDR_LOWER
            q.set_bits(base + 48, base + 32, (cb.gpu_va >> 32) & 0x1_FFFF); // ADDR_UPPER (49b)
            q.set_bits(base + 50, base + 50, if cb.invalidate { 1 } else { 0 }); // INVALIDATE
            q.set_bits(base + 63, base + 51, ((cb.size_bytes >> 4) & 0x1FFF) as u64); // SIZE_SHIFTED4
        }

        // Release0 completion semaphore.
        if let Some(rel) = spec.release0 {
            q.set_bits(799, 768, rel.address & 0xFFFF_FFFF); // RELEASE0_ADDRESS_LOWER
            q.set_bits(807, 800, (rel.address >> 32) & 0xFF); // RELEASE0_ADDRESS_UPPER (40b)
            q.set_bits(819, 819, rel.membar as u64); // RELEASE0_MEMBAR_TYPE
            q.set_bits(823, 823, 1); // RELEASE0_ENABLE
            q.set_bits(831, 830, rel.structure_size as u64); // RELEASE0_STRUCTURE_SIZE
            q.set_bits(863, 832, rel.payload & 0xFFFF_FFFF); // RELEASE0_PAYLOAD_LOWER
            q.set_bits(895, 864, (rel.payload >> 32) & 0xFFFF_FFFF); // RELEASE0_PAYLOAD_UPPER
        }

        // Dependent QMD pointer chaining.
        if let Some(dep) = spec.dependent_qmd {
            q.set_bits(511, 480, (dep.next_qmd_va >> 8) & 0xFFFF_FFFF); // DEPENDENT_QMD0_POINTER
            q.set_bits(512, 512, 1); // DEPENDENT_QMD0_ENABLE
            q.set_bits(515, 513, dep.action as u64); // DEPENDENT_QMD0_ACTION
            q.set_bits(516, 516, if dep.prefetch { 1 } else { 0 }); // DEPENDENT_QMD0_PREFETCH
        }

        // 49-bit program entry VA, local mem high size, prefetch upper/size, and DW51 SASS_VERSION.
        q.set_bits(1567, 1536, spec.prog_va & 0xFFFF_FFFF); // PROGRAM_ADDRESS_LOWER
        q.set_bits(1584, 1568, (spec.prog_va >> 32) & 0x1_FFFF); // PROGRAM_ADDRESS_UPPER
        q.set_bits(1623, 1600, spec.local_mem_high_bytes as u64); // SHADER_LOCAL_MEMORY_HIGH_SIZE
        q.set_bits(1640, 1632, (spec.prog_va >> 40) & 0x1FF); // PROGRAM_PREFETCH_ADDR_UPPER_SHIFTED
        q.set_bits(1649, 1641, prefetch_blocks); // PROGRAM_PREFETCH_SIZE
        q.set_bits(1651, 1650, 0); // PROGRAM_PREFETCH_TYPE = PREFETCH_LAUNCH
        q.set_bits(1663, 1656, classes.sass_version as u64); // SASS_VERSION (`0x86` / `0x89`)

        Ok(q)
    }

    /// Decodes core architectural and launch fields back from the 256-byte descriptor.
    pub fn decode(&self) -> QmdV03_00Decoded {
        let mut cbuf_valid_mask = 0u8;
        for bank in 0..8 {
            if self.get_bits(640 + bank, 640 + bank) != 0 {
                cbuf_valid_mask |= 1u8 << bank;
            }
        }
        let prog_lo = self.get_bits(1567, 1536);
        let prog_hi = self.get_bits(1584, 1568);
        let rel_lo = self.get_bits(799, 768);
        let rel_hi = self.get_bits(807, 800);
        let rel_p_lo = self.get_bits(863, 832);
        let rel_p_hi = self.get_bits(895, 864);
        let dep_ptr = self.get_bits(511, 480);

        QmdV03_00Decoded {
            qmd_major: self.get_bits(583, 580) as u8,
            qmd_minor: self.get_bits(579, 576) as u8,
            sass_version: self.get_bits(1663, 1656) as u8,
            grid: [
                self.get_bits(415, 384) as u32,
                self.get_bits(431, 416) as u32,
                self.get_bits(463, 448) as u32,
            ],
            block: [
                self.get_bits(607, 592) as u32,
                self.get_bits(623, 608) as u32,
                self.get_bits(639, 624) as u32,
            ],
            prog_va: prog_lo | (prog_hi << 32),
            shared_mem_bytes: self.get_bits(561, 544) as u32,
            register_count: self.get_bits(656, 648) as u32,
            cbuf_valid_mask,
            release0_enabled: self.get_bits(823, 823) != 0,
            release0_addr: rel_lo | (rel_hi << 32),
            release0_payload: rel_p_lo | (rel_p_hi << 32),
            dependent_enabled: self.get_bits(512, 512) != 0,
            dependent_va: dep_ptr << 8,
        }
    }

    /// Reads constant buffer descriptor for `bank` (`0..8`) if `CONSTANT_BUFFER_VALID(bank)` is set.
    pub fn constant_buffer(&self, bank: usize) -> Option<ConstantBufferDesc> {
        if bank >= 8 || self.get_bits(640 + bank, 640 + bank) == 0 {
            return None;
        }
        let base = 1024 + bank * 64;
        let lo = self.get_bits(base + 31, base);
        let hi = self.get_bits(base + 48, base + 32);
        let invalidate = self.get_bits(base + 50, base + 50) != 0;
        let size_shifted4 = self.get_bits(base + 63, base + 51) as u32;
        Some(ConstantBufferDesc {
            gpu_va: lo | (hi << 32),
            size_bytes: size_shifted4 << 4,
            invalidate,
        })
    }
}

/// Optional flags encoded into a 64-bit `0xC46F`/`0xC56F` GPFIFO entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpfifoEntryFlags {
    /// Set `GP_ENTRY0_FETCH_CONDITIONAL` (`bit 0`).
    pub fetch_conditional: bool,
    /// Set `GP_ENTRY1_LEVEL_SUBROUTINE` (`word1 bit 9`).
    pub subroutine: bool,
    /// Set `GP_ENTRY1_SYNC_WAIT` (`word1 bit 31`).
    pub sync_wait: bool,
}

/// Decoded fields of a 64-bit `0xC46F`/`0xC56F` GPFIFO packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpfifoEntryDecoded {
    /// 4-byte aligned 40-bit pushbuffer GPU VA.
    pub cmd_va: u64,
    /// Pushbuffer length in 32-bit DWORDs (`1..=0x1F_FFFF`).
    pub len_dwords: u32,
    /// Decoded entry control flags.
    pub flags: GpfifoEntryFlags,
}

/// Encodes one 64-bit GPFIFO ring packet (`NVC46F_GP_ENTRY` / `NVC56F_GP_ENTRY`) cleanly.
pub fn encode_gpfifo_entry(
    cmd_va: u64,
    len_dwords: u32,
    flags: GpfifoEntryFlags,
) -> Result<u64, HalError> {
    validate_va("gpfifo.cmd_va", cmd_va, 4, MAX_GPU_VA_40, 40)?;
    if len_dwords == 0 {
        return Err(HalError::ZeroDimension {
            field: "gpfifo.len_dwords",
        });
    }
    if len_dwords > 0x1F_FFFF {
        return Err(HalError::MalformedCommand {
            reason: "gpfifo len_dwords exceeds 21-bit limit",
        });
    }
    let word0 = (cmd_va as u32 & 0xFFFF_FFFC) | u32::from(flags.fetch_conditional);
    let word1 = (((cmd_va >> 32) as u32) & 0xFF)
        | (u32::from(flags.subroutine) << 9)
        | ((len_dwords & 0x1F_FFFF) << 10)
        | (u32::from(flags.sync_wait) << 31);
    Ok((word0 as u64) | ((word1 as u64) << 32))
}

/// Decodes one 64-bit GPFIFO ring packet back into VA, DWORD count, and control flags.
pub fn decode_gpfifo_entry(entry: u64) -> Result<GpfifoEntryDecoded, HalError> {
    let word0 = entry as u32;
    let word1 = (entry >> 32) as u32;
    let len_dwords = (word1 >> 10) & 0x1F_FFFF;
    if len_dwords == 0 {
        return Err(HalError::MalformedCommand {
            reason: "gpfifo entry has zero length",
        });
    }
    let cmd_va = ((word0 & 0xFFFF_FFFC) as u64) | (((word1 & 0xFF) as u64) << 32);
    if cmd_va == 0 {
        return Err(HalError::MalformedCommand {
            reason: "gpfifo entry has zero command VA",
        });
    }
    Ok(GpfifoEntryDecoded {
        cmd_va,
        len_dwords,
        flags: GpfifoEntryFlags {
            fetch_conditional: (word0 & 1) != 0,
            subroutine: ((word1 >> 9) & 1) != 0,
            sync_wait: ((word1 >> 31) & 1) != 0,
        },
    })
}

/// Semaphore release attached to a DMA copy operation (`0xC5B5` / `0xC7B5`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaSemaphoreRelease {
    /// 4-byte aligned 49-bit semaphore GPU virtual address.
    pub gpu_va: u64,
    /// 32-bit release payload written after copy completion flush.
    pub payload: u32,
}

/// Linear pitch DMA copy specification for `0xC5B5` / `0xC7B5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaCopyDesc {
    /// Source GPU virtual address (`<= 49` bits).
    pub src_va: u64,
    /// Destination GPU virtual address (`<= 49` bits).
    pub dst_va: u64,
    /// Transfer byte length (`> 0`).
    pub len_bytes: u32,
    /// Optional 1-word release semaphore appended after the transfer.
    pub semaphore: Option<DmaSemaphoreRelease>,
}

/// 2D strided DMA copy specification for `0xC5B5` / `0xC7B5`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaCopy2dDesc {
    /// Source GPU virtual address (`<= 49` bits).
    pub src_va: u64,
    /// Source pitch stride in bytes (`>= line_length_in`).
    pub src_pitch: u32,
    /// Destination GPU virtual address (`<= 49` bits).
    pub dst_va: u64,
    /// Destination pitch stride in bytes (`>= line_length_in`).
    pub dst_pitch: u32,
    /// Copied bytes per scanline (`> 0`).
    pub line_length_in: u32,
    /// Number of lines (`> 0`).
    pub line_count: u32,
    /// Optional 1-word release semaphore appended after the transfer.
    pub semaphore: Option<DmaSemaphoreRelease>,
}

/// Decoded NVIDIA pushbuffer packet header and payload slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedMethod<'a> {
    /// Packet mode (`2` = increasing, `6` = non-increasing).
    pub mode: u8,
    /// Subchannel index (`0..=7`).
    pub subchannel: u8,
    /// Starting byte method offset (`4`-byte aligned).
    pub method: u16,
    /// Argument DWORDs following the header.
    pub data: &'a [u32],
}

/// Fixed-capacity pushbuffer slice writer with zero hidden allocations on hot emit.
pub struct PushbufBuilder<'a> {
    buf: &'a mut [u32],
    len: usize,
}

impl<'a> PushbufBuilder<'a> {
    /// Creates a pushbuffer writer over caller-provided backing storage.
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self { buf, len: 0 }
    }

    /// Number of DWORDs emitted so far.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero DWORDs have been written.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total capacity of the backing buffer in DWORDs.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Returns the committed command stream DWORD slice.
    pub fn as_slice(&self) -> &[u32] {
        &self.buf[..self.len]
    }

    /// Resets the write cursor to zero without touching backing capacity.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Encodes a type-2 increasing-method header (`count` consecutive DWORDs starting at `method`).
    pub const fn inc_method_header(
        subchannel: u8,
        method: u16,
        count: u16,
    ) -> Result<u32, HalError> {
        method_header(2, subchannel, method, count)
    }

    /// Encodes a type-6 non-increasing-method header (`count` writes to the same `method`).
    pub const fn non_inc_method_header(
        subchannel: u8,
        method: u16,
        count: u16,
    ) -> Result<u32, HalError> {
        method_header(6, subchannel, method, count)
    }

    /// Emits `SET_OBJECT` (`0x0000`) binding an engine `class_id` to `subchannel`.
    pub fn set_object(&mut self, subchannel: u8, class_id: u32) -> Result<(), HalError> {
        if class_id == 0 {
            return Err(HalError::MalformedCommand {
                reason: "SET_OBJECT class_id cannot be zero",
            });
        }
        self.emit_method1(subchannel, method::SET_OBJECT, class_id)
    }

    /// Emits `INVALIDATE_SHADER_CACHES` (`0x021C` when `wfi`, `0x1698` when no-WFI) on a compute subchannel.
    pub fn invalidate_shader_caches(
        &mut self,
        subchannel: u8,
        flags: u32,
        wfi: bool,
    ) -> Result<(), HalError> {
        let mthd = if wfi {
            method::compute::INVALIDATE_SHADER_CACHES
        } else {
            method::compute::INVALIDATE_SHADER_CACHES_NO_WFI
        };
        self.emit_method1(subchannel, mthd, flags)
    }

    /// Emits `SET_SHADER_LOCAL_MEMORY_WINDOW_A/B` (`0x07B0`..=`0x07B4`).
    pub fn set_shader_local_memory_window(
        &mut self,
        subchannel: u8,
        base_va: u64,
    ) -> Result<(), HalError> {
        validate_va("local_memory_window", base_va, 256, MAX_GPU_VA_49, 49)?;
        let words = [(base_va >> 32) as u32 & 0x1_FFFF, base_va as u32];
        self.emit_methods(
            subchannel,
            method::compute::SET_SHADER_LOCAL_MEMORY_WINDOW_A,
            &words,
        )
    }

    /// Emits `SET_SHADER_SHARED_MEMORY_WINDOW_A/B` (`0x02A0`..=`0x02A4`).
    pub fn set_shader_shared_memory_window(
        &mut self,
        subchannel: u8,
        base_va: u64,
    ) -> Result<(), HalError> {
        validate_va("shared_memory_window", base_va, 256, MAX_GPU_VA_49, 49)?;
        let words = [(base_va >> 32) as u32 & 0x1_FFFF, base_va as u32];
        self.emit_methods(
            subchannel,
            method::compute::SET_SHADER_SHARED_MEMORY_WINDOW_A,
            &words,
        )
    }

    /// Emits `SEND_PCAS_A` (`0x02B4`) and optional `SEND_PCAS_B` (`0x02B8`) when `from`/`delta` are provided.
    pub fn send_pcas(
        &mut self,
        subchannel: u8,
        qmd_va: u64,
        inline_range: Option<(u32, u8)>,
    ) -> Result<(), HalError> {
        validate_va("send_pcas.qmd_va", qmd_va, 256, MAX_GPU_VA_40, 40)?;
        match inline_range {
            Some((from, delta)) => {
                if from > 0x00FF_FFFF {
                    return Err(HalError::MalformedCommand {
                        reason: "SEND_PCAS_B from offset exceeds 24-bit range",
                    });
                }
                let pcas_b = (from & 0x00FF_FFFF) | ((delta as u32) << 24);
                let words = [(qmd_va >> 8) as u32, pcas_b];
                self.emit_methods(subchannel, method::compute::SEND_PCAS_A, &words)
            }
            None => self.emit_method1(
                subchannel,
                method::compute::SEND_PCAS_A,
                (qmd_va >> 8) as u32,
            ),
        }
    }

    /// Emits `SEND_SIGNALING_PCAS2_B` (`0x02C0`) for `0xC7C0` Ampere / `0xC9C0` Ada QMD launch.
    pub fn send_signaling_pcas2_b(
        &mut self,
        subchannel: u8,
        action: Pcas2Action,
    ) -> Result<(), HalError> {
        self.emit_method1(
            subchannel,
            method::compute::SEND_SIGNALING_PCAS2_B,
            action as u32,
        )
    }

    /// Emits `SEND_SIGNALING_PCAS_B` (`0x02BC`) for legacy `0xC5C0` Turing signaling (`invalidate | schedule`).
    pub fn send_signaling_pcas_b(
        &mut self,
        subchannel: u8,
        invalidate: bool,
        schedule: bool,
    ) -> Result<(), HalError> {
        let flags = u32::from(invalidate) | (u32::from(schedule) << 1);
        self.emit_method1(subchannel, method::compute::SEND_SIGNALING_PCAS_B, flags)
    }

    /// Emits a complete QMD launch sequence (`invalidate caches` + `SEND_PCAS_A` + arch-matched signaling).
    pub fn launch_qmd(
        &mut self,
        subchannel: u8,
        arch: GpuArch,
        qmd_va: u64,
        invalidate_caches: bool,
    ) -> Result<(), HalError> {
        let classes = arch.classes().ok_or(HalError::UnsupportedArch(arch))?;
        let needed = if invalidate_caches { 6 } else { 4 };
        self.ensure_space(needed)?;
        if invalidate_caches {
            let flags = method::compute::INVAL_INSTRUCTION
                | method::compute::INVAL_DATA
                | method::compute::INVAL_CONSTANT;
            self.invalidate_shader_caches(subchannel, flags, false)?;
        }
        self.send_pcas(subchannel, qmd_va, None)?;
        if classes.qmd_major >= 3 {
            self.send_signaling_pcas2_b(subchannel, Pcas2Action::InvalidateCopySchedule)
        } else {
            self.send_signaling_pcas_b(subchannel, true, true)
        }
    }

    /// Emits `SEMAPHORE_A/B/C/D` (`0x1B00..=0x1B0C`) releasing one 32-bit word on a compute subchannel.
    pub fn compute_semaphore_release(
        &mut self,
        subchannel: u8,
        sem_va: u64,
        payload: u32,
        disable_flush: bool,
    ) -> Result<(), HalError> {
        validate_va("compute.semaphore", sem_va, 4, MAX_GPU_VA_40, 40)?;
        let exec = method::compute::SEMAPHORE_D_ONE_WORD | (u32::from(disable_flush) << 2);
        let words = [(sem_va >> 32) as u32 & 0xFF, sem_va as u32, payload, exec];
        self.emit_methods(subchannel, method::compute::SEMAPHORE_A, &words)
    }

    /// Emits a validated linear pitch DMA copy (`0xC5B5` / `0xC7B5`) with optional trailing semaphore release.
    pub fn dma_copy(&mut self, subchannel: u8, desc: &DmaCopyDesc) -> Result<(), HalError> {
        if desc.len_bytes == 0 {
            return Err(HalError::InvalidDmaRange {
                reason: "linear DMA length must be positive",
            });
        }
        validate_va("dma.src_va", desc.src_va, 1, MAX_GPU_VA_49, 49)?;
        validate_va("dma.dst_va", desc.dst_va, 1, MAX_GPU_VA_49, 49)?;
        let src_end =
            desc.src_va
                .checked_add(desc.len_bytes as u64)
                .ok_or(HalError::InvalidDmaRange {
                    reason: "source span arithmetic overflow",
                })?;
        let dst_end =
            desc.dst_va
                .checked_add(desc.len_bytes as u64)
                .ok_or(HalError::InvalidDmaRange {
                    reason: "destination span arithmetic overflow",
                })?;
        if src_end > MAX_GPU_VA_49 + 1 || dst_end > MAX_GPU_VA_49 + 1 {
            return Err(HalError::AddressOverflow {
                field: "dma.end_va",
                addr: src_end.max(dst_end),
                max_bits: 49,
            });
        }
        if ranges_overlap(desc.src_va, src_end, desc.dst_va, dst_end) {
            return Err(HalError::InvalidDmaRange {
                reason: "source and destination ranges overlap",
            });
        }
        if let Some(sem) = desc.semaphore {
            validate_va("dma.semaphore", sem.gpu_va, 4, MAX_GPU_VA_49, 49)?;
        }

        let needed = 9 + if desc.semaphore.is_some() { 6 } else { 0 };
        self.ensure_space(needed)?;

        let addrs = [
            (desc.src_va >> 32) as u32 & 0x1_FFFF,
            desc.src_va as u32,
            (desc.dst_va >> 32) as u32 & 0x1_FFFF,
            desc.dst_va as u32,
        ];
        self.emit_methods(subchannel, method::dma::OFFSET_IN_UPPER, &addrs)?;
        self.emit_method1(subchannel, method::dma::LINE_LENGTH_IN, desc.len_bytes)?;
        let launch_flags = method::dma::LAUNCH_DMA_TRANSFER_NON_PIPELINED
            | method::dma::LAUNCH_DMA_FLUSH_ENABLE
            | method::dma::LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH
            | method::dma::LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH;
        self.emit_method1(subchannel, method::dma::LAUNCH_DMA, launch_flags)?;

        if let Some(sem) = desc.semaphore {
            self.dma_release_semaphore(subchannel, sem)?;
        }
        Ok(())
    }

    /// Emits a validated 2D pitch DMA copy (`0xC5B5` / `0xC7B5`) with optional trailing semaphore release.
    pub fn dma_copy_2d(&mut self, subchannel: u8, desc: &DmaCopy2dDesc) -> Result<(), HalError> {
        if desc.line_length_in == 0 || desc.line_count == 0 {
            return Err(HalError::InvalidDmaRange {
                reason: "2D DMA line_length_in and line_count must be positive",
            });
        }
        if desc.src_pitch < desc.line_length_in || desc.dst_pitch < desc.line_length_in {
            return Err(HalError::InvalidDmaRange {
                reason: "2D DMA pitch cannot be smaller than line_length_in",
            });
        }
        validate_va("dma2d.src_va", desc.src_va, 1, MAX_GPU_VA_49, 49)?;
        validate_va("dma2d.dst_va", desc.dst_va, 1, MAX_GPU_VA_49, 49)?;
        let src_span = span_2d(desc.src_pitch, desc.line_count, desc.line_length_in)?;
        let dst_span = span_2d(desc.dst_pitch, desc.line_count, desc.line_length_in)?;
        let src_end = desc
            .src_va
            .checked_add(src_span)
            .ok_or(HalError::InvalidDmaRange {
                reason: "2D source span overflow",
            })?;
        let dst_end = desc
            .dst_va
            .checked_add(dst_span)
            .ok_or(HalError::InvalidDmaRange {
                reason: "2D destination span overflow",
            })?;
        if ranges_overlap(desc.src_va, src_end, desc.dst_va, dst_end) {
            return Err(HalError::InvalidDmaRange {
                reason: "2D DMA source and destination spans overlap",
            });
        }
        if let Some(sem) = desc.semaphore {
            validate_va("dma2d.semaphore", sem.gpu_va, 4, MAX_GPU_VA_49, 49)?;
        }

        let needed = 11 + if desc.semaphore.is_some() { 6 } else { 0 };
        self.ensure_space(needed)?;

        let regs = [
            (desc.src_va >> 32) as u32 & 0x1_FFFF,
            desc.src_va as u32,
            (desc.dst_va >> 32) as u32 & 0x1_FFFF,
            desc.dst_va as u32,
            desc.src_pitch,
            desc.dst_pitch,
            desc.line_length_in,
            desc.line_count,
        ];
        self.emit_methods(subchannel, method::dma::OFFSET_IN_UPPER, &regs)?;
        let launch_flags = method::dma::LAUNCH_DMA_TRANSFER_NON_PIPELINED
            | method::dma::LAUNCH_DMA_FLUSH_ENABLE
            | method::dma::LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH
            | method::dma::LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH
            | method::dma::LAUNCH_DMA_MULTI_LINE_ENABLE;
        self.emit_method1(subchannel, method::dma::LAUNCH_DMA, launch_flags)?;

        if let Some(sem) = desc.semaphore {
            self.dma_release_semaphore(subchannel, sem)?;
        }
        Ok(())
    }

    fn dma_release_semaphore(
        &mut self,
        subchannel: u8,
        sem: DmaSemaphoreRelease,
    ) -> Result<(), HalError> {
        let sem_words = [
            (sem.gpu_va >> 32) as u32 & 0x1_FFFF,
            sem.gpu_va as u32,
            sem.payload,
        ];
        self.emit_methods(subchannel, method::dma::SET_SEMAPHORE_A, &sem_words)?;
        let launch_sem = method::dma::LAUNCH_DMA_FLUSH_ENABLE
            | method::dma::LAUNCH_DMA_SEMAPHORE_RELEASE_ONE_WORD;
        self.emit_method1(subchannel, method::dma::LAUNCH_DMA, launch_sem)
    }

    fn emit_method1(&mut self, subchannel: u8, method: u16, data: u32) -> Result<(), HalError> {
        self.ensure_space(2)?;
        let hdr = Self::inc_method_header(subchannel, method, 1)?;
        self.buf[self.len] = hdr;
        self.buf[self.len + 1] = data;
        self.len += 2;
        Ok(())
    }

    fn emit_methods(
        &mut self,
        subchannel: u8,
        start_method: u16,
        data: &[u32],
    ) -> Result<(), HalError> {
        if data.is_empty() || data.len() > u16::MAX as usize {
            return Err(HalError::MalformedCommand {
                reason: "method count must be 1..=65535",
            });
        }
        self.ensure_space(1 + data.len())?;
        let hdr = Self::inc_method_header(subchannel, start_method, data.len() as u16)?;
        self.buf[self.len] = hdr;
        self.buf[self.len + 1..self.len + 1 + data.len()].copy_from_slice(data);
        self.len += 1 + data.len();
        Ok(())
    }

    fn ensure_space(&self, needed_dwords: usize) -> Result<(), HalError> {
        let remaining_dwords = self.buf.len().saturating_sub(self.len);
        if needed_dwords > remaining_dwords {
            return Err(HalError::PushbufOverflow {
                needed_dwords,
                remaining_dwords,
            });
        }
        Ok(())
    }
}

/// Stack-backed fixed-capacity pushbuffer container for zero-allocation command building.
#[derive(Clone, Copy, Debug)]
pub struct FixedPushbuf<const N: usize> {
    words: [u32; N],
    len: usize,
}

impl<const N: usize> FixedPushbuf<N> {
    /// Creates an empty fixed pushbuffer of capacity `N` DWORDs.
    pub const fn new() -> Self {
        Self {
            words: [0u32; N],
            len: 0,
        }
    }

    /// Emits commands into this fixed buffer through a scoped [`PushbufBuilder`].
    pub fn build(
        &mut self,
        f: impl FnOnce(&mut PushbufBuilder<'_>) -> Result<(), HalError>,
    ) -> Result<&[u32], HalError> {
        let mut pb = PushbufBuilder::new(&mut self.words);
        f(&mut pb)?;
        let written = pb.len();
        self.len = written;
        Ok(&self.words[..written])
    }

    /// Returns the emitted command DWORDs.
    pub fn as_slice(&self) -> &[u32] {
        &self.words[..self.len]
    }
}

impl<const N: usize> Default for FixedPushbuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

/// Iterates and structurally validates an encoded type-2/type-6 pushbuffer DWORD stream.
pub struct PushbufDecoder<'a> {
    words: &'a [u32],
    pos: usize,
}

impl<'a> PushbufDecoder<'a> {
    /// Constructs a decoder over a raw pushbuffer DWORD stream.
    pub const fn new(words: &'a [u32]) -> Self {
        Self { words, pos: 0 }
    }

    /// Reads the next decoded packet or returns `Err` on truncated/invalid headers.
    pub fn next_packet(&mut self) -> Option<Result<DecodedMethod<'a>, HalError>> {
        if self.pos >= self.words.len() {
            return None;
        }
        let hdr = self.words[self.pos];
        let mode = (hdr >> 28) as u8;
        if mode != 2 && mode != 6 {
            self.pos = self.words.len();
            return Some(Err(HalError::MalformedCommand {
                reason: "unsupported pushbuffer packet mode (expected type 2 or 6)",
            }));
        }
        let count = ((hdr >> 16) & 0x1FFF) as usize;
        let subchannel = ((hdr >> 13) & 0x7) as u8;
        let method = ((hdr & 0x1FFF) << 2) as u16;
        if count == 0 || self.pos + 1 + count > self.words.len() {
            self.pos = self.words.len();
            return Some(Err(HalError::MalformedCommand {
                reason: "truncated or zero-length pushbuffer packet",
            }));
        }
        let data = &self.words[self.pos + 1..self.pos + 1 + count];
        self.pos += 1 + count;
        Some(Ok(DecodedMethod {
            mode,
            subchannel,
            method,
            data,
        }))
    }
}

/// Result summary from running the built-in multi-architecture HAL verification checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalSelfCheckReport {
    /// All cross-architecture checks passed cleanly.
    pub ok: bool,
    /// Verified Ampere `sm_86` `QMD v03_00` `SASS_VERSION` byte (`0x86`).
    pub sm86_sass_version: u8,
    /// Verified Ada `sm_89` `QMD v03_00` `SASS_VERSION` byte (`0x89`).
    pub sm89_sass_version: u8,
    /// Verified compute pushbuffer DWORD count emitted per launch.
    pub compute_pushbuf_dwords: usize,
    /// Verified DMA linear + semaphore pushbuffer DWORD count emitted.
    pub dma_pushbuf_dwords: usize,
}

/// Runs a zero-allocation built-in self-check across `sm_86` and `sm_89` `QMD v03_00`,
/// `0xC7C0`/`0xC9C0` compute pushbuf, `0xC7B5` DMA copy stream, and `0xC56F` GPFIFO codecs.
pub fn self_check() -> Result<HalSelfCheckReport, HalError> {
    let sm86_plan = arch_dispatch_plan(GpuArch::AmpereSm86, 86)?;
    let sm89_plan = arch_dispatch_plan(GpuArch::AdaSm89, 89)?;
    if arch_dispatch_plan(GpuArch::AdaSm89, 86).is_ok() {
        return Err(HalError::MalformedCommand {
            reason: "cross-SM guard failed to reject sm_86 binary on sm_89",
        });
    }

    let cbuf0 = ConstantBufferDesc {
        gpu_va: 0x0010_2000_1000,
        size_bytes: 0x400,
        invalidate: true,
    };
    let rel0 = QmdRelease0 {
        address: 0x0010_3000_0100,
        payload: 0xCAFE_BABE_0000_0007,
        structure_size: SemaphoreSize::OneWord,
        membar: ReleaseMembar::FeSysmembar,
    };
    let qmd86 = QmdV03_00::encode(&QmdV03_00Spec {
        arch: sm86_plan.arch,
        binary_sm: Some(86),
        prog_va: 0x0010_1000_0100,
        code_size_bytes: 512,
        grid: [4, 2, 1],
        block: [128, 2, 1],
        shared_mem_bytes: 16 * 1024,
        register_count: 48,
        local_mem_high_bytes: 0,
        barrier_count: 1,
        constant_buffers: [Some(cbuf0), None, None, None, None, None, None, None],
        release0: Some(rel0),
        dependent_qmd: None,
    })?;
    let qmd89 = QmdV03_00::encode(&QmdV03_00Spec {
        arch: sm89_plan.arch,
        binary_sm: Some(89),
        prog_va: 0x0010_1000_0100,
        code_size_bytes: 512,
        grid: [4, 2, 1],
        block: [128, 2, 1],
        shared_mem_bytes: 16 * 1024,
        register_count: 48,
        local_mem_high_bytes: 0,
        barrier_count: 1,
        constant_buffers: [Some(cbuf0), None, None, None, None, None, None, None],
        release0: Some(rel0),
        dependent_qmd: Some(QmdDependent {
            next_qmd_va: 0x0010_4000_0200,
            action: DependentQmdAction::InvalidateCopySchedule,
            prefetch: true,
        }),
    })?;

    let d86 = qmd86.decode();
    let d89 = qmd89.decode();
    if d86.qmd_major != 3
        || d86.sass_version != 0x86
        || d89.qmd_major != 3
        || d89.sass_version != 0x89
    {
        return Err(HalError::MalformedCommand {
            reason: "QMD v03_00 self-check header mismatch",
        });
    }

    let mut compute_pb = FixedPushbuf::<32>::new();
    let c_words = compute_pb.build(|pb| {
        pb.set_object(SUBCH_COMPUTE, sm89_plan.classes.compute)?;
        pb.set_shader_local_memory_window(SUBCH_COMPUTE, 0x0011_0000_0000)?;
        pb.set_shader_shared_memory_window(SUBCH_COMPUTE, 0x0012_0000_0000)?;
        pb.launch_qmd(SUBCH_COMPUTE, GpuArch::AdaSm89, 0x0010_4000_0000, true)?;
        pb.compute_semaphore_release(SUBCH_COMPUTE, 0x0010_3000_0100, 7, false)
    })?;
    let compute_pushbuf_dwords = c_words.len();

    let mut dec = PushbufDecoder::new(c_words);
    while let Some(pkt) = dec.next_packet() {
        let _ = pkt?;
    }

    let mut dma_pb = FixedPushbuf::<24>::new();
    let d_words = dma_pb.build(|pb| {
        pb.set_object(SUBCH_DMA_COPY, sm89_plan.classes.dma_copy)?;
        pb.dma_copy(
            SUBCH_DMA_COPY,
            &DmaCopyDesc {
                src_va: 0x0010_5000_0000,
                dst_va: 0x0010_6000_0000,
                len_bytes: 4096,
                semaphore: Some(DmaSemaphoreRelease {
                    gpu_va: 0x0010_3000_0100,
                    payload: 9,
                }),
            },
        )
    })?;
    let dma_pushbuf_dwords = d_words.len();

    let gp = encode_gpfifo_entry(
        0x0010_7000_0000,
        compute_pushbuf_dwords as u32,
        GpfifoEntryFlags::default(),
    )?;
    let gp_dec = decode_gpfifo_entry(gp)?;
    if gp_dec.cmd_va != 0x0010_7000_0000 || gp_dec.len_dwords as usize != compute_pushbuf_dwords {
        return Err(HalError::MalformedCommand {
            reason: "GPFIFO self-check round-trip mismatch",
        });
    }

    Ok(HalSelfCheckReport {
        ok: true,
        sm86_sass_version: d86.sass_version,
        sm89_sass_version: d89.sass_version,
        compute_pushbuf_dwords,
        dma_pushbuf_dwords,
    })
}

const fn method_header(mode: u8, subchannel: u8, method: u16, count: u16) -> Result<u32, HalError> {
    if subchannel > 7 {
        return Err(HalError::InvalidSubchannel { subchannel });
    }
    if (method & 0x3) != 0 || (method >> 2) > 0x1FFF {
        return Err(HalError::MalformedCommand {
            reason: "method offset must be 4-byte aligned and <= 0x7FFC",
        });
    }
    if count == 0 || count > 0x1FFF {
        return Err(HalError::MalformedCommand {
            reason: "packet count must fit in 13 bits (1..=8191)",
        });
    }
    Ok(((mode as u32) << 28)
        | ((count as u32) << 16)
        | ((subchannel as u32) << 13)
        | ((method as u32) >> 2))
}

fn validate_qmd_v3_spec(spec: &QmdV03_00Spec) -> Result<GpuClassIds, HalError> {
    let classes = spec
        .arch
        .classes()
        .ok_or(HalError::UnsupportedArch(spec.arch))?;
    if classes.qmd_major != 3 {
        return Err(HalError::IncompatibleQmdArch {
            arch: spec.arch,
            expected_qmd_major: 3,
        });
    }
    let limits = spec
        .arch
        .limits()
        .ok_or(HalError::UnsupportedArch(spec.arch))?;

    if let Some(binary_sm) = spec.binary_sm {
        let device_sm = spec
            .arch
            .sm_number()
            .ok_or(HalError::UnsupportedArch(spec.arch))?;
        if binary_sm != device_sm {
            return Err(HalError::BinarySmMismatch {
                device_sm,
                binary_sm,
            });
        }
    }

    validate_va(
        "prog_va",
        spec.prog_va,
        256,
        MAX_GPU_VA_49,
        limits.program_va_bits,
    )?;
    validate_launch_dims(spec.grid, spec.block, limits)?;

    if spec.shared_mem_bytes > limits.max_shared_mem_bytes {
        return Err(HalError::SharedMemoryExceedsLimit {
            bytes: spec.shared_mem_bytes,
            max_bytes: limits.max_shared_mem_bytes,
        });
    }
    if spec.register_count > limits.max_registers_per_thread {
        return Err(HalError::RegisterCountExceedsLimit {
            regs: spec.register_count,
            max_regs: limits.max_registers_per_thread,
        });
    }

    for (idx, slot) in spec.constant_buffers.iter().enumerate() {
        let Some(cb) = slot else { continue };
        validate_va(
            "constant_buffer.gpu_va",
            cb.gpu_va,
            256,
            MAX_GPU_VA_49,
            limits.program_va_bits,
        )?;
        let max_cb_bytes = 0x1FFFu32 << 4;
        if cb.size_bytes == 0 || (cb.size_bytes & 0xF) != 0 || cb.size_bytes > max_cb_bytes {
            return Err(HalError::InvalidConstantBufferSize {
                bank: idx as u8,
                bytes: cb.size_bytes,
                max_bytes: max_cb_bytes,
            });
        }
    }

    if let Some(rel) = spec.release0 {
        let rel_align = match rel.structure_size {
            SemaphoreSize::OneWord => 4,
            SemaphoreSize::TwoWords => 8,
            SemaphoreSize::FourWords => 16,
        };
        validate_va(
            "release0.address",
            rel.address,
            rel_align,
            MAX_GPU_VA_40,
            limits.semaphore_va_bits,
        )?;
    }

    if let Some(dep) = spec.dependent_qmd {
        validate_va(
            "dependent_qmd.next_qmd_va",
            dep.next_qmd_va,
            256,
            MAX_GPU_VA_40,
            limits.semaphore_va_bits,
        )?;
    }

    Ok(classes)
}

fn validate_launch_dims(
    grid: [u32; 3],
    block: [u32; 3],
    limits: GpuArchLimits,
) -> Result<(), HalError> {
    let axes = ["x", "y", "z"];
    for i in 0..3 {
        if grid[i] == 0 {
            return Err(HalError::ZeroDimension { field: "grid" });
        }
        if grid[i] > limits.max_grid_dim[i] {
            return Err(HalError::GridExceedsLimit {
                axis: axes[i],
                value: grid[i],
                max: limits.max_grid_dim[i],
            });
        }
        if block[i] == 0 {
            return Err(HalError::ZeroDimension { field: "block" });
        }
        if block[i] > limits.max_block_dim[i] {
            return Err(HalError::BlockExceedsLimit {
                dims: block,
                threads_per_cta: block[i],
                max_threads: limits.max_block_dim[i],
            });
        }
    }
    let total_threads = block[0]
        .checked_mul(block[1])
        .and_then(|v| v.checked_mul(block[2]))
        .ok_or(HalError::BlockExceedsLimit {
            dims: block,
            threads_per_cta: u32::MAX,
            max_threads: limits.max_threads_per_cta,
        })?;
    if total_threads > limits.max_threads_per_cta {
        return Err(HalError::BlockExceedsLimit {
            dims: block,
            threads_per_cta: total_threads,
            max_threads: limits.max_threads_per_cta,
        });
    }
    Ok(())
}

fn validate_va(
    field: &'static str,
    addr: u64,
    align: u64,
    max_val: u64,
    max_bits: u8,
) -> Result<(), HalError> {
    if addr == 0 || (addr & (align - 1)) != 0 {
        return Err(HalError::UnalignedAddress { field, addr, align });
    }
    if addr > max_val {
        return Err(HalError::AddressOverflow {
            field,
            addr,
            max_bits,
        });
    }
    Ok(())
}

fn align_up_u32(val: u32, align: u32) -> u32 {
    (val + align - 1) & !(align - 1)
}

fn align_up_u64(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

fn smem_config_code(shared_mem_bytes: u32) -> u8 {
    let kib = if shared_mem_bytes <= 32 * 1024 {
        32
    } else if shared_mem_bytes <= 64 * 1024 {
        64
    } else {
        100
    };
    (kib / 4 + 1) as u8
}

fn ranges_overlap(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> bool {
    a_start < b_end && b_start < a_end
}

fn span_2d(pitch: u32, line_count: u32, line_length_in: u32) -> Result<u64, HalError> {
    let stride_span =
        (pitch as u64)
            .checked_mul((line_count - 1) as u64)
            .ok_or(HalError::InvalidDmaRange {
                reason: "2D stride span overflow",
            })?;
    stride_span
        .checked_add(line_length_in as u64)
        .ok_or(HalError::InvalidDmaRange {
            reason: "2D total span overflow",
        })
}
