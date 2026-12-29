//! Ring-0 bare-metal workbench: fault-trapped MMIO/RAM/MSR/PCI/IO access,
//! NVIDIA/PCIe GPU BAR0 mapping & live register inspection, executable 256 KiB
//! `JIT_CODE_ARENA` with a built-in x86_64 mini-assembler, and `F8` write-lock gate.

mod gpu;
mod jit;
mod pci_mmio;
mod state;
mod trap_io;

pub(crate) use crate::pci::pci_read32;
pub use gpu::{GpuDeviceInfo, gpu_devices, gpu_report, primary_gpu_bars};
pub use jit::{assemble_x86_64, exec_x86};
pub(crate) use pci_mmio::pci_enable_bus_master;
pub use pci_mmio::{map_ecam_func_uc, pci_read32_ext, pci_write32_ext};
pub use state::{
    alloc_script_dma, init, is_write_unlocked, jit_arena_phys, map_mmio_uc, toggle_write_unlock,
};
pub use trap_io::{
    cpu_control_regs, cpuid_read, safe_io_in, safe_io_out, safe_mem_read_le, safe_mem_read64,
    safe_mem_write64, safe_mmio_read32, safe_mmio_write32, safe_rdmsr, safe_wrmsr,
};
