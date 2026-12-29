use alloc::format;
use alloc::string::String;

use cranos_runtime::vtx_devices::VtxDeviceBus;
use cranos_runtime::vtx_ept::{EptViolationInfo, VmcsField, advance_guest_rip};
use cranos_runtime::vtx_mmio::{apply_mmio_load, decode_mmio_insn};
use cranos_runtime::vtx_virtio::VtxVirtioBlk;

use super::super::vcpu::VtxVcpu;
use super::super::vmx_ops::{vmread, vmwrite};
use super::backing::{CacheDisk, RoDisk, SparseRwDisk};

const VTX_WS_VIRTIO_WINDOW_BASE: u64 = 0xD000_0000;
const VTX_WS_VIRTIO_WINDOW_END: u64 = 0xD000_8000;

pub(super) struct BlockDevices {
    pub(super) ro: VtxVirtioBlk<RoDisk>,
    pub(super) rw: VtxVirtioBlk<SparseRwDisk>,
    pub(super) cache: Option<VtxVirtioBlk<CacheDisk>>,
    pub(super) toolchain: Option<VtxVirtioBlk<RoDisk>>,
}

impl BlockDevices {
    pub(super) fn total_requests_ok(&self) -> u32 {
        self.ro
            .stats()
            .requests_ok
            .saturating_add(self.rw.stats().requests_ok)
            .saturating_add(self.cache.as_ref().map_or(0, |d| d.stats().requests_ok))
            .saturating_add(self.toolchain.as_ref().map_or(0, |d| d.stats().requests_ok))
            .min(u64::from(u32::MAX)) as u32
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

pub(super) fn handle_ept_violation(
    vcpu: &mut VtxVcpu,
    blocks: &mut BlockDevices,
    bus: &mut VtxDeviceBus,
    qual: u64,
    guest_rip: u64,
) -> Result<(), String> {
    let gpa = unsafe { vmread(VmcsField::GuestPhysicalAddress) }.unwrap_or(0);
    let info = EptViolationInfo::from_qualification(qual);
    if vcpu.dispatch_virtio_mmio(&mut blocks.ro, bus, gpa, guest_rip)? {
        return Ok(());
    }
    if vcpu.dispatch_virtio_mmio(&mut blocks.rw, bus, gpa, guest_rip)? {
        return Ok(());
    }
    if let Some(cache_dev) = blocks.cache.as_mut()
        && vcpu.dispatch_virtio_mmio(cache_dev, bus, gpa, guest_rip)?
    {
        return Ok(());
    }
    if let Some(tc_dev) = blocks.toolchain.as_mut()
        && vcpu.dispatch_virtio_mmio(tc_dev, bus, gpa, guest_rip)?
    {
        return Ok(());
    }
    if handle_absent_virtio_mmio(vcpu, gpa, guest_rip)? {
        return Ok(());
    }
    if vcpu.dispatch_device_mmio(bus, gpa, guest_rip)? {
        return Ok(());
    }
    Err(format!(
        "EPT violation at GPA {gpa:#x} (r={} w={} x={} not_present={} wp={})",
        info.read,
        info.write,
        info.execute,
        info.is_not_present(),
        info.is_write_protect()
    ))
}
