use alloc::format;
use alloc::string::String;
use alloc::vec;

use cranos_runtime::builder::{decode_output, required_workspace_disk_mib};
use cranos_runtime::builder_volumes::{
    BUILDER_CACHE_MMIO_GPA, BUILDER_TOOLCHAIN_MMIO_GPA, BUILDER_TOOLCHAIN_SERIAL,
};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::sparse_ram_disk::SparseRamDisk;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, VTX_LINUX_MAX_RAM_BYTES,
    VTX_LINUX_MIN_RAM_BYTES, VtxLinuxBootPlan,
};
use cranos_runtime::vtx_virtio::{VtxBlkStorage, VtxVirtioBlk};

use crate::builder_volumes::BuilderScratchDisk;
use crate::mem;
use crate::svm::VmExecOutput;
use crate::svm_mmio::GuestDiskFile;

use super::super::ept::{EptTable, VmArenaGuard};
use super::super::vcpu::{VtxVcpu, read_vtx_boot_file};
use super::super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, VTX_LINUX_MAX_BZIMAGE_BYTES,
    VTX_LINUX_MAX_INITRD_BYTES, probe,
};
use super::backing::{
    CacheDisk, RoDisk, SparseRwDisk, VTX_WS_BLK_CACHE_GSI, VTX_WS_BLK_RO_GPA, VTX_WS_BLK_RO_GSI,
    VTX_WS_BLK_RW_GPA, VTX_WS_BLK_RW_GSI, VTX_WS_BLK_TOOLCHAIN_GSI,
};
use super::mmio::BlockDevices;
use super::vm_loop::run_workspace_loop;

// Boots a disposable Intel VT-x + EPT Linux micro-VM with a read-only image at `0xD000_1000`
// (GSI 5), a read-write `CRWS0001` workspace block disk at `0xD000_2000` (GSI 6), an optional
// persistent writable scratch/cache disk at `0xD000_4000` (GSI 3), and an optional read-only
// offline toolchain image at `0xD000_5000` (GSI 7), reclaiming 100% of guest RAM on return.
#[allow(clippy::too_many_arguments)]
pub fn exec_workspace_in_linux_vm_with_volumes(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
    cache_disk: Option<BuilderScratchDisk>,
    toolchain_disk: Option<GuestDiskFile>,
) -> Result<VmExecOutput, String> {
    let p = probe();
    let Some(caps) = p.caps else {
        return Err(String::from(
            p.unavailable_reason().unwrap_or("Intel VT-x unavailable"),
        ));
    };

    let owned_bzimage;
    let bzimage: &[u8] = if kernel_path == guest_kernel::OWN {
        if EMBEDDED_LINUX_KERNEL.is_empty() {
            return Err(String::from(guest_kernel::MISSING));
        }
        EMBEDDED_LINUX_KERNEL
    } else {
        owned_bzimage = read_vtx_boot_file(kernel_path, VTX_LINUX_MAX_BZIMAGE_BYTES)?;
        &owned_bzimage
    };

    let initrd = if initrd_path.is_empty() {
        vec![]
    } else {
        read_vtx_boot_file(initrd_path, VTX_LINUX_MAX_INITRD_BYTES)?
    };

    let ro_backing = RoDisk::from_path(blk_ro_path)?;
    let disk_bytes = required_workspace_disk_mib(files, disk_mib) << 20;
    let mut ws_disk = SparseRamDisk::new(disk_bytes);
    ws_disk.pack_workspace(files).map_err(String::from)?;

    let mut blocks = BlockDevices {
        ro: VtxVirtioBlk::with_storage(VTX_WS_BLK_RO_GPA, VTX_WS_BLK_RO_GSI, ro_backing),
        rw: VtxVirtioBlk::with_storage(
            VTX_WS_BLK_RW_GPA,
            VTX_WS_BLK_RW_GSI,
            SparseRwDisk::new(ws_disk, "cranos-blk-rw"),
        ),
        cache: cache_disk.map(|disk| {
            VtxVirtioBlk::with_storage(
                BUILDER_CACHE_MMIO_GPA,
                VTX_WS_BLK_CACHE_GSI,
                CacheDisk::new(disk),
            )
        }),
        toolchain: toolchain_disk.map(|file| {
            VtxVirtioBlk::with_storage(
                BUILDER_TOOLCHAIN_MMIO_GPA,
                VTX_WS_BLK_TOOLCHAIN_GSI,
                RoDisk::from_file_with_serial(file, BUILDER_TOOLCHAIN_SERIAL),
            )
        }),
    };

    let mut base_cmd = String::with_capacity(DEFAULT_VTX_LINUX_CMDLINE.len() + 192);
    base_cmd.push_str(DEFAULT_VTX_LINUX_CMDLINE);
    base_cmd.push_str(
        " printk.devkmsg=on virtio_mmio.device=4K@0xd0001000:5 virtio_mmio.device=4K@0xd0002000:6",
    );
    if blocks.cache.is_some() {
        base_cmd.push_str(" virtio_mmio.device=4K@0xd0004000:3");
    }
    if blocks.toolchain.is_some() {
        base_cmd.push_str(" virtio_mmio.device=4K@0xd0005000:7");
    }
    let cmdline = guest_kernel::command_line(kernel_path, &base_cmd)?;

    let requested_bytes = mem_mib
        .saturating_mul(1024 * 1024)
        .clamp(VTX_LINUX_MIN_RAM_BYTES, VTX_LINUX_MAX_RAM_BYTES)
        & !((PAGE_2M as usize) - 1);
    let plan = VtxLinuxBootPlan::plan(bzimage, initrd.len(), &cmdline, requested_bytes)
        .map_err(|err| format!("invalid VT-x Linux workspace boot plan: {err:?}"))?;

    let arena_baseline = mem::vm_arena_used_bytes();
    let stats = {
        let mut arena = VmArenaGuard::acquire(plan.ram_bytes)?;
        plan.write_into_guest_ram(arena.as_mut_slice(), bzimage, &initrd, &cmdline)
            .map_err(|err| format!("failed to populate VT-x Linux workspace RAM: {err:?}"))?;

        let ept_plan = EptPlan::from_ranges(
            &[EptRangeRequest {
                guest_gpa: 0,
                host_hpa: arena.phys_addr(),
                size: plan.ram_bytes as u64,
                memory_type: EptMemoryType::WriteBack,
                permissions: EptPermissions::RWX,
                ignore_pat: false,
            }],
            caps.ept_2m_pages,
            caps.ept_execute_only,
        )
        .map_err(|err| format!("failed to build VT-x workspace EPT plan: {err:?}"))?;
        let ept = EptTable::from_plan(&caps, &ept_plan)?;

        let mut vcpu = VtxVcpu::new_linux(caps, ept, arena, &plan)?;
        let clamped_exits = max_exits.clamp(10_000, 20_000_000);
        run_workspace_loop(&mut vcpu, &mut blocks, clamped_exits)
    };
    if let Some(cache_dev) = blocks.cache.as_mut() {
        let _ = cache_dev.storage_mut().flush();
    }
    drop(blocks.cache);
    drop(blocks.toolchain);
    // `vcpu`, `ept`, and `VmArenaGuard` are dropped before sampling arena usage or decoding output.
    let arena_bytes_after = mem::vm_arena_used_bytes();
    if let Some(err) = stats.error {
        return Err(err);
    }
    if arena_bytes_after != arena_baseline {
        return Err(format!(
            "VT-x Linux workspace leaked guest RAM (before={arena_baseline} after={arena_bytes_after})"
        ));
    }
    let out_files = decode_output(blocks.rw.storage().as_written_bytes(), stats.shutdown_code)?;
    Ok(VmExecOutput {
        exit_code: stats.shutdown_code.unwrap_or(0),
        total_exits: stats.exits,
        blk_reads: stats.blk_reads,
        arena_bytes_after,
        serial_out: stats.serial_out,
        out_files,
    })
}

#[allow(dead_code)]
pub fn exec_workspace_in_linux_vm(
    kernel_path: &str,
    initrd_path: &str,
    blk_ro_path: Option<&str>,
    mem_mib: usize,
    disk_mib: usize,
    max_exits: u32,
    files: &[(&str, &[u8])],
) -> Result<VmExecOutput, String> {
    exec_workspace_in_linux_vm_with_volumes(
        kernel_path,
        initrd_path,
        blk_ro_path,
        mem_mib,
        disk_mib,
        max_exits,
        files,
        None,
        None,
    )
}
