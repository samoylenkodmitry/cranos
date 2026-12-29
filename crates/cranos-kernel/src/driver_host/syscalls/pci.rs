use cranos_runtime::driver_sdk::{
    GrantHandle, GrantTable, PCI_DMA_BUF_HDR_LEN, PCI_MMIO_REQ_WIRE_LEN, PciDmaBufHeader,
    PciMmioReq,
};
use cranos_runtime::worker::{EACCES, EFAULT, EINVAL};

use crate::process::Space;

use super::super::pci_binding::PciDriverBinding;
use super::super::state::SyscallRxScratch;
use super::dispatch::SyscallArgs;

fn map_pci_err(grants: &mut GrantTable, err: i64) -> i64 {
    if err == EACCES {
        grants.record_unauthorized();
    }
    err
}

fn decode_mmio_req(
    grants: &mut GrantTable,
    space: &mut Space,
    args: SyscallArgs,
) -> Result<PciMmioReq, i64> {
    if args.arg1 != PCI_MMIO_REQ_WIRE_LEN as u64 {
        grants.record_unauthorized();
        return Err(EINVAL);
    }
    let mut rx = SyscallRxScratch::take();
    if !space.read_user_into(args.arg0, PCI_MMIO_REQ_WIRE_LEN, &mut rx.0) {
        grants.record_unauthorized();
        return Err(EFAULT);
    }
    let Some(req) = PciMmioReq::decode(&rx.0) else {
        grants.record_unauthorized();
        return Err(EINVAL);
    };
    Ok(req)
}

pub(super) fn handle_pci_cfg_read(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    args: SyscallArgs,
) -> i64 {
    if args.arg1 != 0 {
        grants.record_unauthorized();
        return EINVAL;
    }
    let Ok(offset) = u32::try_from(args.arg0) else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let (bus, dev, func) = match grants.check_pci_cfg_read(GrantHandle(args.handle_raw), offset) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(pci) = pci_binding else {
        grants.record_unauthorized();
        return EACCES;
    };
    match pci.cfg_read32(bus, dev, func, offset) {
        Ok(val) => {
            grants.record_granted();
            i64::from(val)
        }
        Err(e) => map_pci_err(grants, e),
    }
}

pub(super) fn handle_pci_mmio_read(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let mut req = match decode_mmio_req(grants, space, args) {
        Ok(req) => req,
        Err(e) => return e,
    };
    let (bus, dev, func, bar_index) =
        match grants.check_pci_mmio_read(GrantHandle(args.handle_raw), req) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let Some(pci) = pci_binding else {
        grants.record_unauthorized();
        return EACCES;
    };
    let val = match pci.mmio_read(bus, dev, func, bar_index, req) {
        Ok(v) => v,
        Err(e) => return map_pci_err(grants, e),
    };
    req.value = val;
    if !space.write_user(args.arg0, &req.encode()) {
        grants.record_unauthorized();
        return EFAULT;
    }
    grants.record_granted();
    0
}

pub(super) fn handle_pci_mmio_write(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let req = match decode_mmio_req(grants, space, args) {
        Ok(req) => req,
        Err(e) => return e,
    };
    let (bus, dev, func, bar_index) =
        match grants.check_pci_mmio_write(GrantHandle(args.handle_raw), req) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let Some(pci) = pci_binding else {
        grants.record_unauthorized();
        return EACCES;
    };
    match pci.mmio_write(bus, dev, func, bar_index, req) {
        Ok(()) => {
            grants.record_granted();
            0
        }
        Err(e) => map_pci_err(grants, e),
    }
}

pub(super) fn handle_pci_dma_info(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let active_bdf = pci_binding
        .as_deref()
        .and_then(PciDriverBinding::active_iommu_bdf);
    let (bus, dev, func, _) =
        match grants.check_pci_dma_info(GrantHandle(args.handle_raw), active_bdf) {
            Ok(v) => v,
            Err(e) => return e,
        };
    let Some(pci) = pci_binding else {
        grants.record_unauthorized();
        return EACCES;
    };
    let info = match pci.dma_info(bus, dev, func) {
        Ok(v) => v,
        Err(e) => return map_pci_err(grants, e),
    };
    let encoded = info.encode();
    let reply = crate::worker::write_sized_reply(space, &encoded, args.arg0, args.arg1);
    if reply >= 0 {
        grants.record_granted();
    } else if reply == EFAULT {
        grants.record_unauthorized();
    }
    reply
}

pub(super) fn handle_pci_dma_write(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let Ok(req_len) = usize::try_from(args.arg1) else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let mut rx = SyscallRxScratch::take();
    if !space.read_user_into(args.arg0, PCI_DMA_BUF_HDR_LEN, &mut rx.0) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let Some((dma_offset, payload_len)) = PciDmaBufHeader::validate_copy_request(req_len, &rx.0)
    else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let active_bdf = pci_binding
        .as_deref()
        .and_then(PciDriverBinding::active_iommu_bdf);
    let (bus, dev, func) = match grants.check_pci_dma_copy(
        GrantHandle(args.handle_raw),
        dma_offset,
        payload_len,
        active_bdf,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(data_va) = args.arg0.checked_add(PCI_DMA_BUF_HDR_LEN as u64) else {
        grants.record_unauthorized();
        return EFAULT;
    };
    if !space.read_user_into(data_va, payload_len, &mut rx.0) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let Some(pci) = pci_binding else {
        grants.record_unauthorized();
        return EACCES;
    };
    match pci.dma_write(bus, dev, func, dma_offset, &rx.0) {
        Ok(n) => {
            grants.record_granted();
            n as i64
        }
        Err(e) => map_pci_err(grants, e),
    }
}

pub(super) fn handle_pci_dma_read(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let Ok(req_len) = usize::try_from(args.arg1) else {
        grants.record_unauthorized();
        return EINVAL;
    };
    let mut rx = SyscallRxScratch::take();
    if !space.read_user_into(args.arg0, PCI_DMA_BUF_HDR_LEN, &mut rx.0) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let Some((dma_offset, payload_len)) = PciDmaBufHeader::validate_copy_request(req_len, &rx.0)
    else {
        grants.record_unauthorized();
        return EINVAL;
    };
    drop(rx);
    let active_bdf = pci_binding
        .as_deref()
        .and_then(PciDriverBinding::active_iommu_bdf);
    let (bus, dev, func) = match grants.check_pci_dma_copy(
        GrantHandle(args.handle_raw),
        dma_offset,
        payload_len,
        active_bdf,
    ) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(data_va) = args.arg0.checked_add(PCI_DMA_BUF_HDR_LEN as u64) else {
        grants.record_unauthorized();
        return EFAULT;
    };
    if !space.user_writable(data_va, payload_len) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let Some(pci) = pci_binding else {
        grants.record_unauthorized();
        return EACCES;
    };
    // Stream DMA reads through a 512-byte stack scratch buffer so high-frequency Ring-3
    // virtqueue/IGB polling and sector reads execute with zero kernel heap allocations.
    let mut scratch = [0u8; 512];
    let mut copied = 0usize;
    while copied < payload_len {
        let chunk = (payload_len - copied).min(scratch.len());
        match pci.dma_read(bus, dev, func, dma_offset + copied, &mut scratch[..chunk]) {
            Ok(n) => {
                if !space.write_user(data_va + copied as u64, &scratch[..n]) {
                    grants.record_unauthorized();
                    return EFAULT;
                }
                copied += n;
            }
            Err(e) => return map_pci_err(grants, e),
        }
    }
    grants.record_granted();
    copied as i64
}
