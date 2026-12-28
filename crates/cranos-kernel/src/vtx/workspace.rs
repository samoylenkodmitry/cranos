use alloc::format;
use alloc::string::String;
use alloc::vec;

use cranos_runtime::builder::{decode_output, pack_workspace_into, required_workspace_disk_mib};
use cranos_runtime::builder_volumes::{
    BUILDER_CACHE_MMIO_GPA, BUILDER_CACHE_SERIAL, BUILDER_TOOLCHAIN_MMIO_GPA,
    BUILDER_TOOLCHAIN_SERIAL,
};
use cranos_runtime::guest_kernel;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{
    EptMemoryType, EptPermissions, EptPlan, EptRangeRequest, EptViolationInfo, IoExitInfo,
    MsrExitInfo, VTX_LINUX_MAX_RAM_BYTES, VTX_LINUX_MIN_RAM_BYTES, VmcsField, VmxExitReason,
    VtxLinuxBootPlan, advance_guest_rip,
};
use cranos_runtime::vtx_virtio::{VtxBlkStorage, VtxMemDisk, VtxVirtioBlk};

use crate::builder_volumes::BuilderScratchDisk;
use crate::svm::VmExecOutput;
use crate::svm_mmio::GuestDiskFile;
use crate::{cpu, mem};

use cranos_runtime::vtx_mmio::{apply_mmio_load, decode_mmio_insn};

use super::ept::{EptTable, VmArenaGuard};
use super::vcpu::{VtxVcpu, filter_linux_cpuid, read_vtx_boot_file};
use super::vmx_ops::{
    DEFAULT_VTX_LINUX_CMDLINE, EMBEDDED_LINUX_KERNEL, GuestSyscallMsrGuard, IrqDisableGuard,
    ShadowMsrMap, VTX_HLT_TIMER_WAIT_CAP_NS, VTX_LINUX_MAX_BZIMAGE_BYTES,
    VTX_LINUX_MAX_INITRD_BYTES, VtxGuestRegs, probe, vmread, vmwrite, vtx_enter_guest,
};

const VTX_WS_BLK_RO_GPA: u64 = 0xD000_1000;
const VTX_WS_BLK_RO_GSI: u8 = 5;
const VTX_WS_BLK_RW_GPA: u64 = 0xD000_2000;
const VTX_WS_BLK_RW_GSI: u8 = 6;
const VTX_WS_BLK_CACHE_GSI: u8 = 3;
const VTX_WS_BLK_TOOLCHAIN_GSI: u8 = 7;
const VTX_WS_VIRTIO_WINDOW_BASE: u64 = 0xD000_0000;
const VTX_WS_VIRTIO_WINDOW_END: u64 = 0xD000_8000;
const VTX_WS_MAX_WALL_NS: u64 = 60_000_000_000;
const HC_SHUTDOWN: u64 = 0xC4A0_0003;
const HC_CLOCK: u64 = 0xC4A0_0005;

#[repr(C, align(16))]
struct GuestFxState([u8; 512]);

impl GuestFxState {
    fn reset_default() -> Self {
        let mut s = Self([0u8; 512]);
        s.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes()); // x87 FCW
        s.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes()); // SSE MXCSR
        s
    }
}

// Preserves x87/MMX/SSE/XMM0..15/MXCSR across VM-entry and VM-exit so host kernel SSE2 code
// never corrupts guest userspace vector registers (e.g. ld-linux/glibc SSE2 memset/memcpy).
#[inline(never)]
unsafe fn vtx_enter_guest_with_fx(
    regs: *mut VtxGuestRegs,
    launched: u64,
    host_fx: *mut GuestFxState,
    guest_fx: *mut GuestFxState,
) -> u64 {
    let status: u64;
    unsafe {
        core::arch::asm!(
            "fxsave64 [rdx]",
            "fxrstor64 [rcx]",
            "push rdx",
            "push rcx",
            "call {enter}",
            "pop rcx",
            "pop rdx",
            "fxsave64 [rcx]",
            "fxrstor64 [rdx]",
            enter = sym vtx_enter_guest,
            inout("rdi") regs => _,
            inout("rsi") launched => _,
            inout("rdx") host_fx => _,
            inout("rcx") guest_fx => _,
            lateout("rax") status,
            clobber_abi("sysv64"),
        );
    }
    status
}

enum RoDiskBacking {
    Empty {
        device_id: [u8; 20],
    },
    Image {
        image: GuestDiskFile,
        device_id: [u8; 20],
    },
}

impl RoDiskBacking {
    fn from_path(path: Option<&str>) -> Result<Self, String> {
        let mut device_id = [0u8; 20];
        let tag = b"cranos-virtio-blk";
        device_id[..tag.len()].copy_from_slice(tag);
        match path {
            Some(p) if !p.is_empty() => Ok(Self::Image {
                image: GuestDiskFile::open(p)?,
                device_id,
            }),
            _ => Ok(Self::Empty { device_id }),
        }
    }

    fn from_file_with_serial(image: GuestDiskFile, serial: &str) -> Self {
        let mut device_id = [0u8; 20];
        let raw = serial.as_bytes();
        let n = raw.len().min(device_id.len());
        device_id[..n].copy_from_slice(&raw[..n]);
        Self::Image { image, device_id }
    }
}

struct CacheDiskBacking {
    disk: BuilderScratchDisk,
    device_id: [u8; 20],
}

impl CacheDiskBacking {
    fn new(disk: BuilderScratchDisk) -> Self {
        let mut device_id = [0u8; 20];
        let raw = BUILDER_CACHE_SERIAL.as_bytes();
        let n = raw.len().min(device_id.len());
        device_id[..n].copy_from_slice(&raw[..n]);
        Self { disk, device_id }
    }
}

impl VtxBlkStorage for CacheDiskBacking {
    fn byte_len(&self) -> u64 {
        self.disk.byte_len() & !511u64
    }

    fn is_read_only(&self) -> bool {
        false
    }

    fn device_id(&self) -> &[u8; 20] {
        &self.device_id
    }

    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        self.disk.read(offset, dst)
    }

    fn write_range(&mut self, offset: u64, src: &[u8]) -> bool {
        self.disk.write(offset, src)
    }

    fn flush(&mut self) -> bool {
        self.disk.flush()
    }
}

impl VtxBlkStorage for RoDiskBacking {
    fn byte_len(&self) -> u64 {
        match self {
            Self::Empty { .. } => 0,
            Self::Image { image, .. } => image.size() & !511u64,
        }
    }

    fn is_read_only(&self) -> bool {
        true
    }

    fn device_id(&self) -> &[u8; 20] {
        match self {
            Self::Empty { device_id } | Self::Image { device_id, .. } => device_id,
        }
    }

    fn read_range(&mut self, offset: u64, dst: &mut [u8]) -> bool {
        match self {
            Self::Empty { .. } => false,
            Self::Image { image, .. } => match image.read_at(offset, dst) {
                Ok(n) if n == dst.len() => true,
                Ok(n) => {
                    dst[n..].fill(0);
                    true
                }
                Err(_) => false,
            },
        }
    }

    fn write_range(&mut self, _offset: u64, _src: &[u8]) -> bool {
        false
    }
}

fn handle_absent_virtio_mmio(vcpu: &mut VtxVcpu, gpa: u64, guest_rip: u64) -> Result<bool, String> {
    if !(VTX_WS_VIRTIO_WINDOW_BASE..VTX_WS_VIRTIO_WINDOW_END).contains(&gpa) {
        return Ok(false);
    }
    let guest_cr3 = unsafe { vmread(VmcsField::GuestCr3) }.unwrap_or(0);
    let mut insn_buf = [0u8; 15];
    let n = vcpu.read_guest_insn_bytes(guest_cr3, guest_rip, &mut insn_buf);
    let access = decode_mmio_insn(&insn_buf[..n]).map_err(|err| {
        format!("absent VirtIO MMIO decode failed at rip={guest_rip:#x} gpa={gpa:#x}: {err:?}")
    })?;
    if !access.is_write
        && let Some(reg) = access.reg
    {
        let old = vcpu.regs.read_mmio_reg(reg);
        vcpu.regs
            .write_mmio_reg(reg, apply_mmio_load(old, 0, &access));
    }
    let next_rip = advance_guest_rip(guest_rip, access.insn_len as u32).ok_or_else(|| {
        format!(
            "invalid decoded absent VirtIO MMIO insn_len={} at rip={guest_rip:#x}",
            access.insn_len
        )
    })?;
    unsafe { vmwrite(VmcsField::GuestRip, next_rip) }
        .map_err(|err| format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"))?;
    Ok(true)
}

struct WorkspaceRunStats {
    shutdown_code: Option<u64>,
    exits: u32,
    blk_reads: u32,
    serial_out: alloc::vec::Vec<u8>,
    error: Option<String>,
}

fn run_vtx_workspace_loop(
    vcpu: &mut VtxVcpu,
    blk_ro: &mut VtxVirtioBlk<RoDiskBacking>,
    blk_rw: &mut VtxVirtioBlk<VtxMemDisk>,
    blk_cache: &mut Option<VtxVirtioBlk<CacheDiskBacking>>,
    blk_toolchain: &mut Option<VtxVirtioBlk<RoDiskBacking>>,
    max_exits: u32,
) -> WorkspaceRunStats {
    let irq_guard = IrqDisableGuard::acquire();
    let mut syscall_msrs = GuestSyscallMsrGuard::capture_host();
    let max_intr_exits = max_exits.saturating_mul(8).max(16_384);
    let mut bus = VtxDeviceBus::new(cpu::tsc_hz());
    let start_ns = cpu::now_nanos();
    let mut last_ns = start_ns;
    let mut exits = 0u32;
    let mut intr_exits = 0u32;
    let mut shutdown_code = None;
    let mut error: Option<String> = None;
    let mut last_exit_reason: Option<u16> = None;
    let mut shadow_msrs = ShadowMsrMap::new();
    let mut host_fx = GuestFxState::reset_default();
    let mut guest_fx = GuestFxState::reset_default();

    while exits < max_exits {
        let now = cpu::now_nanos();
        if now.saturating_sub(start_ns) >= VTX_WS_MAX_WALL_NS {
            let rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
            let ros = blk_ro.stats();
            let rws = blk_rw.stats();
            error = Some(format!(
                "VT-x Linux workspace exceeded wall timeout ({} ms) at exits={exits} last_exit={last_exit_reason:?} rip={rip:#x} ro=(ok={} err={} rd={} irq={}/{}) rw=(ok={} err={} rd={} wr={} irq={}/{})",
                VTX_WS_MAX_WALL_NS / 1_000_000,
                ros.requests_ok,
                ros.requests_ioerr,
                ros.sectors_read,
                ros.irqs_raised,
                ros.irqs_acked,
                rws.requests_ok,
                rws.requests_ioerr,
                rws.sectors_read,
                rws.sectors_written,
                rws.irqs_raised,
                rws.irqs_acked,
            ));
            break;
        }
        let elapsed = now.saturating_sub(last_ns);
        last_ns = now;
        bus.poll_interrupts(elapsed, &mut vcpu.irq_injector);
        if let Err(err) = vcpu.prepare_irq_injection() {
            error = Some(err);
            break;
        }

        syscall_msrs.load_guest();
        let status = unsafe {
            vtx_enter_guest_with_fx(
                &mut vcpu.regs as *mut VtxGuestRegs,
                u64::from(vcpu.launched),
                &mut host_fx as *mut GuestFxState,
                &mut guest_fx as *mut GuestFxState,
            )
        };
        syscall_msrs.save_guest_and_restore_host();
        if status != 0 {
            let vm_err = if status == 2 {
                unsafe { vmread(VmcsField::VmInstructionError) }.ok()
            } else {
                None
            };
            error = Some(format!(
                "VMLAUNCH/VMRESUME failed status={status} vm_err={vm_err:?}"
            ));
            break;
        }
        vcpu.launched = true;
        vcpu.requeue_idt_vectoring_if_aborted();

        let raw_reason = match unsafe { vmread(VmcsField::VmExitReason) } {
            Ok(v) => v as u32,
            Err(err) => {
                error = Some(format!("VMREAD(VmExitReason) failed: {err:?}"));
                break;
            }
        };
        let qual = unsafe { vmread(VmcsField::ExitQualification) }.unwrap_or(0);
        let inst_len = unsafe { vmread(VmcsField::VmExitInstructionLen) }.unwrap_or(0) as u32;
        let guest_rip = unsafe { vmread(VmcsField::GuestRip) }.unwrap_or(0);
        let decoded = VmxExitReason::decode_raw(raw_reason);
        last_exit_reason = Some(decoded.basic_code);

        if decoded.vm_entry_failure {
            error = Some(format!(
                "VM-entry failure reason={:?} (code={}) qual={qual:#x}",
                decoded.reason, decoded.basic_code
            ));
            break;
        }

        if decoded.reason == VmxExitReason::ExternalInterrupt {
            intr_exits += 1;
            irq_guard.service_pending_interrupt();
            if intr_exits >= max_intr_exits {
                error = Some(format!(
                    "excessive host ExternalInterrupt exits ({intr_exits}) at rip={guest_rip:#x}"
                ));
                break;
            }
            continue;
        }

        exits += 1;
        match decoded.reason {
            VmxExitReason::InterruptWindow | VmxExitReason::NmiWindow => continue,
            VmxExitReason::VmxPreemptionTimerExpired => {
                if vcpu.preempt_ticks != 0 {
                    let _ =
                        unsafe { vmwrite(VmcsField::VmxPreemptionTimerValue, vcpu.preempt_ticks) };
                }
                continue;
            }
            VmxExitReason::Cpuid => {
                let (eax, ebx, ecx, edx) =
                    filter_linux_cpuid(vcpu.regs.rax as u32, vcpu.regs.rcx as u32);
                vcpu.regs.rax = eax;
                vcpu.regs.rbx = ebx;
                vcpu.regs.rcx = ecx;
                vcpu.regs.rdx = edx;
            }
            VmxExitReason::IoInstruction => {
                let Some(io) = IoExitInfo::from_qualification(qual) else {
                    error = Some(format!("invalid IO_INSTRUCTION qualification {qual:#x}"));
                    break;
                };
                vcpu.dispatch_device_pio(&mut bus, io);
                if bus.reset_requested() {
                    break;
                }
            }
            VmxExitReason::Rdmsr | VmxExitReason::Wrmsr => {
                let Some(msr_info) = MsrExitInfo::decode(
                    decoded.reason,
                    vcpu.regs.rcx,
                    vcpu.regs.rax,
                    vcpu.regs.rdx,
                ) else {
                    error = Some(format!("failed to decode MSR exit {decoded:?}"));
                    break;
                };
                vcpu.handle_linux_msr_exit(msr_info, &mut syscall_msrs, &mut shadow_msrs);
            }
            VmxExitReason::Vmcall => match vcpu.regs.rax {
                HC_SHUTDOWN => {
                    shutdown_code = Some(vcpu.regs.rbx);
                    break;
                }
                HC_CLOCK => {
                    vcpu.regs.rax = crate::local_time::guest_answer(vcpu.regs.rcx);
                }
                _ => {
                    vcpu.regs.rax = 0;
                }
            },
            VmxExitReason::Pause | VmxExitReason::Mwait | VmxExitReason::Monitor => {}
            VmxExitReason::Hlt => {
                match vcpu.handle_interruptible_hlt(
                    &mut bus,
                    &mut last_ns,
                    guest_rip,
                    inst_len,
                    VTX_HLT_TIMER_WAIT_CAP_NS,
                ) {
                    Ok(true) => break,
                    Ok(false) => continue,
                    Err(_) => break,
                }
            }
            VmxExitReason::EptViolation => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                let info = EptViolationInfo::from_qualification(qual);
                match vcpu.dispatch_virtio_mmio(blk_ro, &mut bus, gpa, guest_rip) {
                    Ok(true) => continue,
                    Ok(false) => {}
                    Err(err) => {
                        error = Some(err);
                        break;
                    }
                }
                match vcpu.dispatch_virtio_mmio(blk_rw, &mut bus, gpa, guest_rip) {
                    Ok(true) => continue,
                    Ok(false) => {}
                    Err(err) => {
                        error = Some(err);
                        break;
                    }
                }
                if let Some(cache_dev) = blk_cache.as_mut() {
                    match vcpu.dispatch_virtio_mmio(cache_dev, &mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            error = Some(err);
                            break;
                        }
                    }
                }
                if let Some(tc_dev) = blk_toolchain.as_mut() {
                    match vcpu.dispatch_virtio_mmio(tc_dev, &mut bus, gpa, guest_rip) {
                        Ok(true) => continue,
                        Ok(false) => {}
                        Err(err) => {
                            error = Some(err);
                            break;
                        }
                    }
                }
                match handle_absent_virtio_mmio(vcpu, gpa, guest_rip) {
                    Ok(true) => continue,
                    Ok(false) => {}
                    Err(err) => {
                        error = Some(err);
                        break;
                    }
                }
                match vcpu.dispatch_device_mmio(&mut bus, gpa, guest_rip) {
                    Ok(true) => continue,
                    Ok(false) => {
                        error = Some(format!(
                            "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
                            info.read,
                            info.write,
                            info.execute,
                            info.is_not_present(),
                            info.is_write_protect()
                        ));
                        break;
                    }
                    Err(err) => {
                        error = Some(err);
                        break;
                    }
                }
            }
            VmxExitReason::EptMisconfiguration => {
                let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
                error = Some(format!("EPT misconfiguration at GPA {gpa:#x}"));
                break;
            }
            VmxExitReason::TripleFault => {
                error = Some(format!(
                    "unexpected VM-exit TripleFault at rip={guest_rip:#x}"
                ));
                break;
            }
            other => {
                error = Some(format!(
                    "unexpected VM-exit {other:?} (code={}) rip={guest_rip:#x} qual={qual:#x}",
                    decoded.basic_code
                ));
                break;
            }
        }

        let Some(next_rip) = advance_guest_rip(guest_rip, inst_len) else {
            error = Some(format!(
                "invalid VM-exit instruction length {inst_len} at rip={guest_rip:#x}"
            ));
            break;
        };
        if let Err(err) = unsafe { vmwrite(VmcsField::GuestRip, next_rip) } {
            error = Some(format!("VMWRITE(GuestRip, {next_rip:#x}) failed: {err:?}"));
            break;
        }
    }

    let blk_reads = blk_ro
        .stats()
        .requests_ok
        .saturating_add(blk_rw.stats().requests_ok)
        .saturating_add(blk_cache.as_ref().map_or(0, |d| d.stats().requests_ok))
        .saturating_add(blk_toolchain.as_ref().map_or(0, |d| d.stats().requests_ok))
        .min(u64::from(u32::MAX)) as u32;
    WorkspaceRunStats {
        shutdown_code,
        exits,
        blk_reads,
        serial_out: bus.serial_bytes().to_vec(),
        error,
    }
}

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

    let ro_backing = RoDiskBacking::from_path(blk_ro_path)?;
    let disk_bytes = required_workspace_disk_mib(files, disk_mib) << 20;
    let mut ws_disk = vec![0u8; disk_bytes];
    pack_workspace_into(files, &mut ws_disk).map_err(String::from)?;

    let mut blk_ro = VtxVirtioBlk::with_storage(VTX_WS_BLK_RO_GPA, VTX_WS_BLK_RO_GSI, ro_backing);
    let mut blk_rw = VtxVirtioBlk::new(
        VTX_WS_BLK_RW_GPA,
        VTX_WS_BLK_RW_GSI,
        VtxMemDisk::from_bytes(ws_disk, false).with_device_id("cranos-blk-rw"),
    );
    let mut blk_cache = cache_disk.map(|disk| {
        VtxVirtioBlk::with_storage(
            BUILDER_CACHE_MMIO_GPA,
            VTX_WS_BLK_CACHE_GSI,
            CacheDiskBacking::new(disk),
        )
    });
    let mut blk_toolchain = toolchain_disk.map(|file| {
        VtxVirtioBlk::with_storage(
            BUILDER_TOOLCHAIN_MMIO_GPA,
            VTX_WS_BLK_TOOLCHAIN_GSI,
            RoDiskBacking::from_file_with_serial(file, BUILDER_TOOLCHAIN_SERIAL),
        )
    });

    let mut base_cmd = String::with_capacity(DEFAULT_VTX_LINUX_CMDLINE.len() + 192);
    base_cmd.push_str(DEFAULT_VTX_LINUX_CMDLINE);
    base_cmd.push_str(
        " printk.devkmsg=on virtio_mmio.device=4K@0xd0001000:5 virtio_mmio.device=4K@0xd0002000:6",
    );
    if blk_cache.is_some() {
        base_cmd.push_str(" virtio_mmio.device=4K@0xd0004000:3");
    }
    if blk_toolchain.is_some() {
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
        run_vtx_workspace_loop(
            &mut vcpu,
            &mut blk_ro,
            &mut blk_rw,
            &mut blk_cache,
            &mut blk_toolchain,
            clamped_exits,
        )
    };
    if let Some(cache_dev) = blk_cache.as_mut() {
        let _ = cache_dev.storage_mut().flush();
    }
    drop(blk_cache);
    drop(blk_toolchain);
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
    let out_files = decode_output(blk_rw.disk().as_bytes(), stats.shutdown_code)?;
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
