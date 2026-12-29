use cranos_runtime::driver_sdk::{
    GRANT_INFO_WIRE_LEN, GrantHandle, GrantTable, HID_REPORT_WIRE_LEN, IrqGrantTarget,
    MAX_DRIVER_GRANTS,
};
use cranos_runtime::worker::{EACCES, EFAULT, EINVAL, ENOENT, ENOSPC};

use crate::process::Space;

use super::super::pci_binding::PciDriverBinding;
use super::super::state::HOST;
use super::dispatch::SyscallArgs;

pub(super) fn handle_info(grants: &mut GrantTable, space: &mut Space, args: SyscallArgs) -> i64 {
    if args.handle_raw != 0 {
        grants.record_unauthorized();
        return EACCES;
    }
    let mut scratch = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
    let len = grants.encode_active_grants_into(&mut scratch).unwrap_or(0);
    let reply = crate::worker::write_sized_reply(space, &scratch[..len], args.arg0, args.arg1);
    if reply == EFAULT {
        grants.record_unauthorized();
    }
    reply
}

pub(super) fn handle_reg_read(grants: &mut GrantTable, args: SyscallArgs) -> i64 {
    let Ok(reg) = u16::try_from(args.arg0) else {
        grants.record_unauthorized();
        return EACCES;
    };
    let dev_id = match grants.authorize_sim_read(GrantHandle(args.handle_raw), reg) {
        Ok(id) => id,
        Err(e) => return e,
    };
    let mut host = HOST.lock();
    host.ensure_default_sim();
    match host.sim_devices.get_mut(&dev_id) {
        Some(dev) => match dev.read_reg(reg) {
            Ok(v) => i64::from(v),
            Err(e) => e,
        },
        None => ENOENT,
    }
}

pub(super) fn handle_reg_write(grants: &mut GrantTable, args: SyscallArgs) -> i64 {
    let (Ok(reg), Ok(val)) = (u16::try_from(args.arg0), u32::try_from(args.arg1)) else {
        grants.record_unauthorized();
        return EACCES;
    };
    let dev_id = match grants.authorize_sim_write(GrantHandle(args.handle_raw), reg) {
        Ok(id) => id,
        Err(e) => return e,
    };
    let mut host = HOST.lock();
    host.ensure_default_sim();
    match host.sim_devices.get_mut(&dev_id) {
        Some(dev) => match dev.write_reg(reg, val) {
            Ok(()) => 0,
            Err(EACCES) => {
                grants.granted_ops = grants.granted_ops.saturating_sub(1);
                grants.record_unauthorized();
                EACCES
            }
            Err(e) => e,
        },
        None => ENOENT,
    }
}

pub(super) fn handle_irq_poll(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    args: SyscallArgs,
) -> i64 {
    match grants.authorize_irq_target(GrantHandle(args.handle_raw)) {
        Ok(IrqGrantTarget::Sim(dev_id)) => {
            let mut host = HOST.lock();
            host.ensure_default_sim();
            match host.sim_devices.get_mut(&dev_id) {
                Some(dev) => i64::from(dev.poll_irq()),
                None => ENOENT,
            }
        }
        Ok(IrqGrantTarget::Pci { bus, dev, func }) => {
            let Some(binding) = pci_binding.as_deref() else {
                grants.record_unauthorized();
                return EACCES;
            };
            match binding.poll_pci_irq(bus, dev, func) {
                Ok(count) => i64::from(count),
                Err(e) => {
                    grants.record_unauthorized();
                    e
                }
            }
        }
        Err(e) => e,
    }
}

pub(super) fn handle_dma_request(
    grants: &mut GrantTable,
    pci_binding: Option<&mut PciDriverBinding>,
    args: SyscallArgs,
) -> i64 {
    let Ok(bytes) = usize::try_from(args.arg0) else {
        grants.record_unauthorized();
        return EACCES;
    };
    let active_bdf = pci_binding
        .as_deref()
        .and_then(PciDriverBinding::active_iommu_bdf);
    match grants.authorize_dma_for_bdf(GrantHandle(args.handle_raw), bytes, active_bdf) {
        Ok(_) => 0,
        Err(e) => e,
    }
}

pub(super) fn handle_hid_poll(
    grants: &mut GrantTable,
    space: &mut Space,
    args: SyscallArgs,
) -> i64 {
    let (vid, pid, iface) = match grants.authorize_hid_poll(GrantHandle(args.handle_raw)) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Ok(cap) = usize::try_from(args.arg1) else {
        grants.record_unauthorized();
        return EINVAL;
    };
    if cap < HID_REPORT_WIRE_LEN {
        return ENOSPC;
    }
    // Peek first so a faulting user pointer never drops a hardware report.
    let peeked = {
        let host = HOST.lock();
        host.hid_queue.peek_matching(vid, pid, iface)
    };
    let Some(rep) = peeked else {
        return 0;
    };
    if !space.write_user(args.arg0, &rep.encode()) {
        grants.record_unauthorized();
        return EFAULT;
    }
    let _ = HOST.lock().hid_queue.pop_matching(vid, pid, iface);
    HID_REPORT_WIRE_LEN as i64
}
