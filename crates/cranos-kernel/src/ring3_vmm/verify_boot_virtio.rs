use alloc::vec::Vec;

use cranos_runtime::ring3_vmm::{
    LINUX_BOOT_FLAG, LINUX_HDR_MAGIC, LINUX_TYPE_OF_LOADER_CUSTOM, RING3_VMM_VIRTUAL_ECAM_BASE,
    RING3_VMM_VIRTUAL_ECAM_SIZE, Ring3BootParamsReply, Ring3BootParamsReq, Ring3VirtioMmioReply,
    Ring3VirtqDesc, Ring3VirtqValidateReply, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VENDOR_CRAN,
    VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, boot_cmdline_fnv1a32,
};
use cranos_runtime::worker::{EFAULT, EINVAL, ELOOP};

use super::slot::VmmServiceSlot;

pub(super) fn verify_boot_params_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u64, u32), &'static str> {
    let cmd = b"console=ttyS0 root=/dev/vda1 quiet cranos.vmm=ring3";
    let low_ram = 2u64 << 30;
    let high_start = 0x1_0000_0000u64;
    let high_end = 0x1_8000_0000u64;
    let rd_addr = 0x0400_0000u64;
    let rd_size = 0x0020_0000u64;
    Ring3BootParamsReq {
        low_ram_bytes: low_ram,
        high_ram_start: high_start,
        high_ram_end: high_end,
        include_ecam: true,
        ramdisk_addr: rd_addr,
        ramdisk_size: rd_size,
        cmdline: cmd,
    }
    .encode_into(req)
    .map_err(|_| "boot_params_encode")?;
    let ok = slot
        .call_ring3(req, None)
        .map_err(|_| "boot_params_call_failed")?;
    if ok.status != 0 || ok.cpl != 3 {
        return Err("boot_params_bad_status_or_cpl");
    }
    let rep = Ring3BootParamsReply::decode(&ok.payload).ok_or("boot_params_decode")?;
    if rep.cpl != 3
        || rep.e820_count != 4
        || rep.boot_flag != LINUX_BOOT_FLAG
        || rep.hdr_magic != LINUX_HDR_MAGIC
        || rep.type_of_loader != LINUX_TYPE_OF_LOADER_CUSTOM
        || rep.cmdline_len as usize != cmd.len()
        || rep.cmdline_fnv32 != boot_cmdline_fnv1a32(cmd)
        || rep.ramdisk_image != rd_addr as u32
        || rep.ramdisk_size != rd_size as u32
    {
        return Err("boot_params_header_mismatch");
    }
    let expected_usable = 0x0009_FC00u64 + (low_ram - 0x0010_0000) + (high_end - high_start);
    if rep.usable_ram_bytes != expected_usable {
        return Err("boot_params_usable_ram_mismatch");
    }
    let e2 = rep.entry(2).ok_or("boot_params_missing_ecam")?;
    if e2.addr != RING3_VMM_VIRTUAL_ECAM_BASE
        || e2.size != RING3_VMM_VIRTUAL_ECAM_SIZE
        || e2.entry_type != 2
    {
        return Err("boot_params_ecam_mismatch");
    }
    let e3 = rep.entry(3).ok_or("boot_params_missing_high")?;
    if e3.addr != high_start || e3.size != (high_end - high_start) || e3.entry_type != 1 {
        return Err("boot_params_high_mismatch");
    }
    let mut zero_page = [0u8; 4096];
    rep.apply_to_zero_page(&mut zero_page, 0x0002_0000);
    if zero_page[0x1E8] != 4
        || u16::from_le_bytes([zero_page[0x1FE], zero_page[0x1FF]]) != LINUX_BOOT_FLAG
        || u32::from_le_bytes([
            zero_page[0x202],
            zero_page[0x203],
            zero_page[0x204],
            zero_page[0x205],
        ]) != LINUX_HDR_MAGIC
    {
        return Err("boot_params_zero_page_mismatch");
    }

    // Adversarial: control byte in cmdline must be rejected inside Ring 3 (-EINVAL).
    Ring3BootParamsReq {
        low_ram_bytes: low_ram,
        high_ram_start: 0,
        high_ram_end: 0,
        include_ecam: false,
        ramdisk_addr: 0,
        ramdisk_size: 0,
        cmdline: b"quiet\ninit=/bin/evil",
    }
    .encode_into(req)
    .map_err(|_| "boot_params_bad_cmd_encode")?;
    let bad_cmd = slot
        .call_ring3(req, None)
        .map_err(|_| "boot_params_bad_cmd_call")?;
    if bad_cmd.status != EINVAL as i32 {
        return Err("boot_params_bad_cmd_not_rejected");
    }

    // Adversarial: ramdisk extending past low_ram_bytes must fail closed (-EINVAL).
    Ring3BootParamsReq {
        low_ram_bytes: 0x0100_0000,
        high_ram_start: 0,
        high_ram_end: 0,
        include_ecam: false,
        ramdisk_addr: 0x00F0_0000,
        ramdisk_size: 0x0020_0000,
        cmdline: b"quiet",
    }
    .encode_into(req)
    .map_err(|_| "boot_params_bad_rd_encode")?;
    let bad_rd = slot
        .call_ring3(req, None)
        .map_err(|_| "boot_params_bad_rd_call")?;
    if bad_rd.status != EINVAL as i32 {
        return Err("boot_params_bad_rd_not_rejected");
    }

    Ok((rep.usable_ram_bytes, rep.cmdline_fnv32))
}

pub(super) fn verify_virtio_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u32, u64, u64), &'static str> {
    let call_mmio =
        |slot: &mut VmmServiceSlot, req: &[u8]| -> Result<Ring3VirtioMmioReply, &'static str> {
            let ok = slot
                .call_ring3(req, None)
                .map_err(|_| "virtio_call_failed")?;
            if ok.status != 0 || ok.cpl != 3 {
                return Err("virtio_bad_status_or_cpl");
            }
            let rep = Ring3VirtioMmioReply::decode(&ok.payload).ok_or("virtio_decode")?;
            if rep.cpl != 3 {
                return Err("virtio_rep_cpl");
            }
            Ok(rep)
        };

    Ring3VirtioMmioReply::encode_init(2, 0x0000_1040, 2, 64, 0x0000_0002_0001_0000, req)
        .map_err(|_| "virtio_init_encode")?;
    let init = call_mmio(slot, req)?;
    if init.value != 2 || init.status != 0 || init.notifies != 0 {
        return Err("virtio_init_mismatch");
    }

    for (off, expected) in [
        (0x000u32, VIRTIO_MMIO_MAGIC),
        (0x004, 2),
        (0x008, 2),
        (0x00C, VIRTIO_MMIO_VENDOR_CRAN),
        (0x010, 0x0000_1040),
        (0x034, 64),
        (0x0B0, u32::MAX),
        (0x100, 0x0001_0000),
        (0x104, 0x0000_0002),
    ] {
        Ring3VirtioMmioReply::encode_read32(off, req);
        let r = call_mmio(slot, req)?;
        if r.value != expected {
            return Err("virtio_read32_mismatch");
        }
    }

    // Feature bank 1 -> VIRTIO_F_VERSION_1 (1).
    Ring3VirtioMmioReply::encode_write32(0x014, 1, req);
    let _ = call_mmio(slot, req)?;
    Ring3VirtioMmioReply::encode_read32(0x010, req);
    if call_mmio(slot, req)?.value != 1 {
        return Err("virtio_feat_hi_mismatch");
    }

    // Configure queue 0, set DRIVER_OK (0x0F), notify, verify IRQ latch & ACK, then reset.
    for (off, val) in [
        (0x070u32, 0x0F),
        (0x030, 0),
        (0x038, 32),
        (0x080, 0x0010_0000),
        (0x090, 0x0010_1000),
        (0x0A0, 0x0010_2000),
        (0x044, 1),
    ] {
        Ring3VirtioMmioReply::encode_write32(off, val, req);
        let _ = call_mmio(slot, req)?;
    }
    Ring3VirtioMmioReply::encode_read32(0x044, req);
    if call_mmio(slot, req)?.value != 1 {
        return Err("virtio_qready_mismatch");
    }
    Ring3VirtioMmioReply::encode_write32(0x050, 0, req);
    let notified = call_mmio(slot, req)?;
    if !notified.notify_triggered || notified.irq_status != 1 || notified.notifies != 1 {
        return Err("virtio_notify_mismatch");
    }
    Ring3VirtioMmioReply::encode_write32(0x064, 1, req);
    let acked = call_mmio(slot, req)?;
    if acked.irq_status != 0 {
        return Err("virtio_irq_ack_mismatch");
    }
    Ring3VirtioMmioReply::encode_write32(0x070, 0, req);
    let reset = call_mmio(slot, req)?;
    if reset.status != 0 || reset.notifies != 0 {
        return Err("virtio_reset_mismatch");
    }
    Ring3VirtioMmioReply::encode_read32(0x044, req);
    if call_mmio(slot, req)?.value != 0 {
        return Err("virtio_reset_qready_not_cleared");
    }

    // Valid 3-descriptor virtio-blk style chain (header read + sector write + status write).
    let ram_limit = 512u64 << 20;
    let good_descs = [
        Ring3VirtqDesc {
            addr: 0x0020_0000,
            len: 16,
            flags: VRING_DESC_F_NEXT,
            next: 1,
        },
        Ring3VirtqDesc {
            addr: 0x0020_1000,
            len: 4096,
            flags: VRING_DESC_F_NEXT | VRING_DESC_F_WRITE,
            next: 2,
        },
        Ring3VirtqDesc {
            addr: 0x0020_2000,
            len: 1,
            flags: VRING_DESC_F_WRITE,
            next: 0,
        },
    ];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &good_descs, req)
        .map_err(|_| "virtq_good_encode")?;
    let vq_ok = slot.call_ring3(req, None).map_err(|_| "virtq_good_call")?;
    if vq_ok.status != 0 || vq_ok.cpl != 3 {
        return Err("virtq_good_status");
    }
    let vq_rep = Ring3VirtqValidateReply::decode(&vq_ok.payload).ok_or("virtq_good_decode")?;
    if vq_rep.chain_len != 3 || vq_rep.readable_bytes != 16 || vq_rep.writable_bytes != 4097 {
        return Err("virtq_good_accounting");
    }

    // Adversarial: cyclic descriptor ring (0 -> 1 -> 0) must return -ELOOP (-40) inside Ring 3.
    let cyclic = [
        Ring3VirtqDesc {
            addr: 0x0020_0000,
            len: 512,
            flags: VRING_DESC_F_NEXT,
            next: 1,
        },
        Ring3VirtqDesc {
            addr: 0x0020_1000,
            len: 512,
            flags: VRING_DESC_F_NEXT,
            next: 0,
        },
    ];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &cyclic, req)
        .map_err(|_| "virtq_cycle_encode")?;
    let vq_cyc = slot.call_ring3(req, None).map_err(|_| "virtq_cycle_call")?;
    if vq_cyc.status != ELOOP as i32 || vq_cyc.cpl != 3 {
        return Err("virtq_cycle_not_eloop");
    }

    // Adversarial: out-of-RAM and u64 wrap-around descriptors must return -EFAULT (-14).
    let oob = [Ring3VirtqDesc {
        addr: ram_limit - 128,
        len: 4096,
        flags: 0,
        next: 0,
    }];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &oob, req)
        .map_err(|_| "virtq_oob_encode")?;
    let vq_oob = slot.call_ring3(req, None).map_err(|_| "virtq_oob_call")?;
    if vq_oob.status != EFAULT as i32 || vq_oob.cpl != 3 {
        return Err("virtq_oob_not_efault");
    }

    let wrap = [Ring3VirtqDesc {
        addr: u64::MAX - 16,
        len: 64,
        flags: 0,
        next: 0,
    }];
    Ring3VirtqValidateReply::encode_request(0, ram_limit, &wrap, req)
        .map_err(|_| "virtq_wrap_encode")?;
    let vq_wrap = slot.call_ring3(req, None).map_err(|_| "virtq_wrap_call")?;
    if vq_wrap.status != EFAULT as i32 || vq_wrap.cpl != 3 {
        return Err("virtq_wrap_not_efault");
    }

    Ok((
        notified.notifies,
        vq_rep.readable_bytes,
        vq_rep.writable_bytes,
    ))
}
