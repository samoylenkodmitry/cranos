//! Isolated Ring-3 reference driver exercising the Track F Stage 4 capability-based driver SDK
//! (`SYS_DRV_OP` mediation, 1,000-request invalid-access audit, fault detection/recovery, crash
//! isolation, mediated USB HID report polling, and reboot autostart).
#![no_main]
#[path = "../igb_driver.rs"]
mod igb_driver;
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../worker_abi.rs"]
mod sys;
#[path = "../virtio_blk_driver.rs"]
mod virtio_blk_driver;
#[path = "../virtio_gpu_driver.rs"]
mod virtio_gpu_driver;
#[path = "../virtio_pci.rs"]
mod virtio_pci;

use core::arch::asm;

use cranos_runtime::driver_sdk::{
    DRV_OP_DMA_REQUEST, DRV_OP_HID_POLL, DRV_OP_INFO, DRV_OP_IRQ_POLL, DRV_OP_PCI_MMIO_READ,
    DRV_OP_REG_READ, DRV_OP_REG_WRITE, DRV_OP_SVC_POLL_REQ, DRV_OP_SVC_REPLY, DRV_OP_USB_BULK_IN,
    DRV_OP_USB_BULK_OUT, DRV_OP_USB_CONTROL, DRV_OP_USB_DESC, GRANT_INFO_WIRE_LEN,
    GRANT_KIND_PCI_DMA, GRANT_KIND_PCI_IRQ, GRANT_KIND_PCI_MMIO, GRANT_KIND_SIM,
    GRANT_KIND_USB_HID, GRANT_KIND_USB_INTERFACE, GrantHandle, GrantInfoEntry, HID_REPORT_WIRE_LEN,
    HidReport, MAX_DRIVER_GRANTS, MAX_PCI_DMA_COPY_LEN, PCI_DMA_BUF_HDR_LEN, PCI_DMA_INFO_WIRE_LEN,
    PCI_MMIO_FLAG_ALLOW_WRITE, PCI_MMIO_REQ_WIRE_LEN, PciDmaBufHeader, PciDmaInfo, PciMmioReq,
    SIM_CMD_XOR_MASK, SIM_CTRL_ARM_IRQ, SIM_REG_CMD, SIM_REG_CTRL, SIM_REG_DATA0, SIM_REG_STATUS,
    SIM_REG_VENDOR, SIM_STATUS_IRQ_PENDING, SIM_STATUS_READY, SIM_VENDOR_ID, USB_BULK_HDR_LEN,
    USB_CONTROL_HDR_LEN, USB_EP_DESC_WIRE_LEN, USB_FLAG_ALLOW_BULK, USB_FLAG_ALLOW_CONTROL,
    USB_IFACE_DESC_HDR_LEN, USB_MAX_IFACE_EPS, UsbBulkReqHeader, UsbControlReqHeader,
    UsbInterfaceDesc,
};
use cranos_runtime::driver_service::{SVC_IPC_HDR_LEN, SVC_MAX_PAYLOAD_LEN};
use cranos_runtime::ld_userdrv_zygote_hotpath::{
    encode_usb_bulk_frame_into, encode_usb_control_frame_into, write_drv_delay_ok_into,
    write_pci_dma_ok_into, write_pci_svc_pong_into, write_sim_xor_reply_into,
    write_usb_echo_err_into, write_usb_echo_ok_into, write_usb_svc_pong_into,
};

struct GrantList {
    entries: [Option<GrantInfoEntry>; MAX_DRIVER_GRANTS],
    len: usize,
}

impl GrantList {
    fn iter(&self) -> impl Iterator<Item = &GrantInfoEntry> {
        self.entries[..self.len].iter().flatten()
    }
}

fn load_grants() -> Result<GrantList, i32> {
    let mut buf = [0u8; GRANT_INFO_WIRE_LEN * MAX_DRIVER_GRANTS];
    let n = sys::drv_info(&mut buf);
    if n <= 0 || !(n as usize).is_multiple_of(GRANT_INFO_WIRE_LEN) {
        eprintln!("drv_info failed: {n}");
        return Err(10);
    }
    let mut out = GrantList {
        entries: [None; MAX_DRIVER_GRANTS],
        len: 0,
    };
    for chunk in buf[..n as usize].as_chunks::<GRANT_INFO_WIRE_LEN>().0 {
        let Some(entry) = GrantInfoEntry::decode(chunk) else {
            eprintln!("bad GrantInfoEntry wire bytes");
            return Err(11);
        };
        if out.len < MAX_DRIVER_GRANTS {
            out.entries[out.len] = Some(entry);
            out.len += 1;
        }
    }
    Ok(out)
}

fn run_sim_probe(round: u32) -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(sim) = grants.iter().find(|g| g.kind == GRANT_KIND_SIM) else {
        eprintln!("no SimDevice grant");
        return 12;
    };
    let h = sim.handle.0;
    let vendor = sys::drv_reg_read(h, SIM_REG_VENDOR);
    if vendor != i64::from(SIM_VENDOR_ID) {
        eprintln!("unexpected vendor: {vendor}");
        return 13;
    }
    let status = sys::drv_reg_read(h, SIM_REG_STATUS);
    if status != i64::from(SIM_STATUS_READY) {
        eprintln!("device not ready: status={status:#x}");
        return 14;
    }
    if sys::drv_reg_write(h, SIM_REG_CTRL, SIM_CTRL_ARM_IRQ) != 0 {
        eprintln!("arm irq failed");
        return 15;
    }
    let cmd = 0x4200_0000u32 | round;
    if sys::drv_reg_write(h, SIM_REG_CMD, cmd) != 0 {
        eprintln!("write cmd failed");
        return 16;
    }
    let data0 = sys::drv_reg_read(h, SIM_REG_DATA0);
    let expected = i64::from(cmd ^ SIM_CMD_XOR_MASK);
    if data0 != expected {
        eprintln!("data0 mismatch: got={data0:#x} expected={expected:#x}");
        return 17;
    }
    let st_irq = sys::drv_reg_read(h, SIM_REG_STATUS);
    if st_irq != i64::from(SIM_STATUS_READY | SIM_STATUS_IRQ_PENDING) {
        eprintln!("irq status missing: {st_irq:#x}");
        return 18;
    }
    if sys::drv_irq_poll(h) != 1 {
        eprintln!("expected pending irq=1");
        return 19;
    }
    if sys::drv_irq_poll(h) != 0 {
        eprintln!("expected cleared irq=0");
        return 20;
    }
    println!("DRV_SIM_OK round={round} handle={h:#x} data0={data0:#x}");
    0
}

fn run_invalid_1000() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(sim) = grants.iter().find(|g| g.kind == GRANT_KIND_SIM) else {
        eprintln!("invalid_1000 requires a SimDevice grant");
        return 30;
    };
    let h = sim.handle;
    let max_regs = sim.param0;
    // Confirm the legitimate read within bounds still works.
    if sys::drv_reg_read(h.0, SIM_REG_VENDOR) != i64::from(SIM_VENDOR_ID) {
        eprintln!("baseline legitimate read failed");
        return 31;
    }
    // Verify kernel-space pointer to DRV_OP_INFO fails with EFAULT.
    if sys::drv_op(0, DRV_OP_INFO, 0xFFFF_FFFF_8000_0000, 64) != sys::EFAULT {
        eprintln!("kernel pointer to DRV_OP_INFO was not rejected with EFAULT");
        return 32;
    }

    let mut blocked = 0u64;
    let mut hid_buf = [0u8; HID_REPORT_WIRE_LEN];
    for i in 0u64..1050 {
        let ret = match i % 10 {
            0 => sys::drv_reg_read(0, 0),
            1 => sys::drv_reg_read(
                GrantHandle::new(h.slot() as u16, h.generation().wrapping_add(1).max(1)).0,
                0,
            ),
            2 => sys::drv_reg_read(GrantHandle::new(99, 1).0, 0),
            3 => sys::drv_reg_read(h.0, max_regs),
            4 => sys::drv_op(h.0, DRV_OP_REG_READ, 0x1_0000 + i, 0),
            5 => sys::drv_reg_write(h.0, SIM_REG_CTRL, 1),
            6 => sys::drv_dma_request(h.0, 4096),
            7 => sys::drv_hid_poll(h.0, &mut hid_buf),
            8 => sys::drv_op(
                h.0,
                DRV_OP_INFO,
                hid_buf.as_mut_ptr() as u64,
                hid_buf.len() as u64,
            ),
            _ => sys::drv_op(h.0, 99 + (i & 0xff), 0, 0),
        };
        if ret != sys::EACCES {
            eprintln!(
                "invalid request #{i} (class={}) returned {ret}, expected EACCES",
                i % 10
            );
            return 33;
        }
        blocked += 1;
    }
    // Also verify forged handles cannot trigger DMA, IRQ, or HID ops.
    if sys::drv_op(GrantHandle::new(0, 0).0, DRV_OP_DMA_REQUEST, 4096, 0) != sys::EACCES
        || sys::drv_op(GrantHandle::new(0, 0).0, DRV_OP_IRQ_POLL, 0, 0) != sys::EACCES
        || sys::drv_op(
            GrantHandle::new(0, 0).0,
            DRV_OP_HID_POLL,
            hid_buf.as_mut_ptr() as u64,
            hid_buf.len() as u64,
        ) != sys::EACCES
        || sys::drv_op(GrantHandle::new(0, 0).0, DRV_OP_REG_WRITE, 2, 1) != sys::EACCES
    {
        eprintln!("forged zero-generation handle was not denied");
        return 34;
    }
    blocked += 4;
    println!("DRV_INVALID_1000_OK blocked={blocked}");
    0
}

fn run_invalid_1000_full() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(sim) = grants.iter().find(|g| g.kind == GRANT_KIND_SIM) else {
        eprintln!("invalid_1000_full requires a SimDevice grant");
        return 30;
    };
    let h = sim.handle;
    let max_regs = sim.param0;
    if sys::drv_reg_read(h.0, SIM_REG_VENDOR) != i64::from(SIM_VENDOR_ID) {
        eprintln!("baseline legitimate read failed");
        return 31;
    }

    let mut blocked = 0u64;
    let mut hid_buf = [0u8; HID_REPORT_WIRE_LEN];
    let mut mmio_req = PciMmioReq {
        offset: 0,
        width: 4,
        value: 0,
    }
    .encode();
    let mut dma_frame = [0u8; PCI_DMA_BUF_HDR_LEN + 16];
    dma_frame[..PCI_DMA_BUF_HDR_LEN]
        .copy_from_slice(&PciDmaBufHeader { offset: 0, len: 16 }.encode());
    let mut dma_info_buf = [0u8; PCI_DMA_INFO_WIRE_LEN];
    let mut usb_desc_buf = [0u8; 64];
    let mut usb_ctrl_buf = UsbControlReqHeader::new(0x80, 6, 0x0100, 0, 0, 10).encode();
    let mut usb_bulk_buf = [0u8; USB_BULK_HDR_LEN + 8];
    usb_bulk_buf[..USB_BULK_HDR_LEN].copy_from_slice(
        &UsbBulkReqHeader {
            ep_addr: 0x02,
            timeout_ms: 10,
        }
        .encode(),
    );
    let mut svc_buf = [0u8; 64];

    // 1,200 Ring-3 attacks spanning 16 distinct isolation classes (75 per class).
    for i in 0u64..1200 {
        let (ret, allow_einval, allow_efault) = match i % 16 {
            // 0. Null handle reg read
            0 => (sys::drv_reg_read(0, 0), false, false),
            // 1. Stale/generation-bumped handle
            1 => (
                sys::drv_reg_read(
                    GrantHandle::new(h.slot() as u16, h.generation().wrapping_add(1).max(1)).0,
                    0,
                ),
                false,
                false,
            ),
            // 2. Out-of-range slot handle
            2 => (
                sys::drv_reg_read(GrantHandle::new(99, 1).0, 0),
                false,
                false,
            ),
            // 3. Cross-driver forged handle (other slots & zero-generation)
            3 => {
                let forged = if (i & 16) == 0 {
                    GrantHandle::new(1, 1).0
                } else {
                    GrantHandle::new(0, 0).0
                };
                (sys::drv_reg_read(forged, 0), false, false)
            }
            // 4. Out-of-bounds Sim register index
            4 => (
                sys::drv_op(h.0, DRV_OP_REG_READ, u64::from(max_regs) + (i & 0xff), 0),
                false,
                false,
            ),
            // 5. Write on read-only grant & read-only registers (VENDOR/STATUS)
            5 => (sys::drv_reg_write(h.0, (i % 4) as u16, 1), false, false),
            // 6. Ungranted / oversized / zero PCI DMA request
            6 => {
                let sz = match (i / 16) % 3 {
                    0 => 4096usize,
                    1 => (16 << 20) + 4096,
                    _ => 0,
                };
                (sys::drv_dma_request(h.0, sz), false, false)
            }
            // 7. Ungranted PCI MMIO read & write (plus malformed length)
            7 => {
                if (i & 16) == 0 {
                    (sys::drv_pci_mmio_read(h.0, &mut mmio_req), false, false)
                } else {
                    (sys::drv_pci_mmio_write(h.0, &mmio_req), false, false)
                }
            }
            // 8. Ungranted PCI config read (including HPA BAR registers 0x10..=0x28, 0x30)
            8 => {
                let off = match (i / 16) % 4 {
                    0 => 0x00u32,
                    1 => 0x10,
                    2 => 0x24,
                    _ => 0x30,
                };
                (sys::drv_pci_cfg_read(h.0, off), false, false)
            }
            // 9. Ungranted PCI DMA info/write/read (plus oversized length)
            9 => match (i / 16) % 3 {
                0 => (sys::drv_pci_dma_info(h.0, &mut dma_info_buf), false, false),
                1 => (sys::drv_pci_dma_write(h.0, &dma_frame), true, false),
                _ => (sys::drv_pci_dma_read(h.0, &mut dma_frame), true, false),
            },
            // 10. Ungranted USB interface desc/control/bulk/reset_ep
            10 => match (i / 16) % 5 {
                0 => (sys::drv_usb_desc(h.0, &mut usb_desc_buf), false, false),
                1 => (sys::drv_usb_control(h.0, &mut usb_ctrl_buf), false, false),
                2 => (sys::drv_usb_bulk_out(h.0, &usb_bulk_buf), false, false),
                3 => (sys::drv_usb_bulk_in(h.0, &mut usb_bulk_buf), false, false),
                _ => (sys::drv_usb_reset_ep(h.0, 0x81), false, false),
            },
            // 11. Ungranted USB HID poll
            11 => (sys::drv_hid_poll(h.0, &mut hid_buf), false, false),
            // 12. One-shot service IPC poll/reply hijack
            12 => {
                if (i & 16) == 0 {
                    (sys::drv_svc_poll_req(&mut svc_buf), false, false)
                } else {
                    (sys::drv_svc_reply(&svc_buf[..16]), false, false)
                }
            }
            // 13. Non-zero handle on DRV_OP_INFO
            13 => (
                sys::drv_op(
                    h.0,
                    DRV_OP_INFO,
                    hid_buf.as_mut_ptr() as u64,
                    hid_buf.len() as u64,
                ),
                false,
                false,
            ),
            // 14. Kernel-space user pointer trap (EFAULT)
            14 => (
                sys::drv_op(0, DRV_OP_INFO, 0xFFFF_FFFF_8000_0000, 64),
                false,
                true,
            ),
            // 15. Unknown / spoofed SYS_DRV_OP opcode
            _ => (sys::drv_op(h.0, 99 + (i & 0xff), 0, 0), false, false),
        };
        let ok_err = ret == sys::EACCES
            || (allow_einval && ret == sys::EINVAL)
            || (allow_efault && ret == sys::EFAULT);
        if !ok_err {
            eprintln!(
                "invalid_1000_full request #{i} (class={}) returned {ret}",
                i % 16
            );
            return 35;
        }
        blocked += 1;
    }
    println!("DRV_INVALID_1200_FULL_OK blocked={blocked}");
    0
}

fn run_hid_poll(expect_min: usize) -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(hid) = grants.iter().find(|g| g.kind == GRANT_KIND_USB_HID) else {
        eprintln!("no UsbHid grant");
        return 40;
    };
    let h = hid.handle.0;
    let vid = hid.param0;
    let pid = hid.param1;
    let iface = hid.flags;

    // Cross-capability isolation: a UsbHid grant cannot read SimDevice registers or request DMA.
    if sys::drv_reg_read(h, 0) != sys::EACCES || sys::drv_dma_request(h, 4096) != sys::EACCES {
        eprintln!("UsbHid grant leaked non-HID authority");
        return 41;
    }
    // Forged handle and kernel pointer must fail without dropping queued HID reports.
    let mut wire = [0u8; HID_REPORT_WIRE_LEN];
    if sys::drv_hid_poll(0, &mut wire) != sys::EACCES {
        eprintln!("forged HID handle not denied");
        return 42;
    }
    if expect_min > 0
        && sys::drv_op(
            h,
            DRV_OP_HID_POLL,
            0xFFFF_FFFF_8000_0000,
            HID_REPORT_WIRE_LEN as u64,
        ) != sys::EFAULT
    {
        eprintln!("kernel pointer to DRV_OP_HID_POLL was not rejected with EFAULT");
        return 47;
    }

    let mut count = 0usize;
    let mut last_len = 0u8;
    let mut checksum = 0u64;
    for _ in 0..64 {
        let n = sys::drv_hid_poll(h, &mut wire);
        if n == 0 {
            break;
        }
        if n != HID_REPORT_WIRE_LEN as i64 {
            eprintln!("unexpected drv_hid_poll reply: {n}");
            return 43;
        }
        let Some(rep) = HidReport::decode(&wire) else {
            eprintln!("corrupt HidReport wire payload");
            return 44;
        };
        if rep.vendor_id != vid || rep.product_id != pid || rep.interface != iface {
            eprintln!(
                "cross-device HID report leak: got {:04x}:{:04x} iface={}, granted {:04x}:{:04x} iface={}",
                rep.vendor_id, rep.product_id, rep.interface, vid, pid, iface
            );
            return 45;
        }
        last_len = rep.len;
        for &b in &rep.bytes[..usize::from(rep.len)] {
            checksum = checksum.wrapping_add(u64::from(b));
        }
        count += 1;
    }
    if count < expect_min {
        eprintln!("expected >= {expect_min} HID reports, got {count}");
        return 46;
    }
    println!(
        "DRV_HID_OK vid={vid:04x} pid={pid:04x} iface={iface} reports={count} last_len={last_len} checksum={checksum}"
    );
    0
}

fn usb_control_frame<const N: usize>(
    handle: u64,
    hdr: UsbControlReqHeader,
    bm_req: u8,
    data: &mut [u8],
) -> i64 {
    let mut buf = [0u8; N];
    let total = encode_usb_control_frame_into(hdr, data, &mut buf).unwrap_or(USB_CONTROL_HDR_LEN);
    let ret = sys::drv_usb_control(handle, &mut buf[..total]);
    if ret > 0 && (bm_req & 0x80) != 0 {
        let n = (ret as usize).min(data.len());
        data[..n].copy_from_slice(&buf[USB_CONTROL_HDR_LEN..USB_CONTROL_HDR_LEN + n]);
    }
    ret
}

fn usb_control_req(
    handle: u64,
    bm_req: u8,
    b_req: u8,
    w_val: u16,
    w_idx: u16,
    data: &mut [u8],
    timeout_ms: u32,
) -> i64 {
    let hdr = UsbControlReqHeader::new(bm_req, b_req, w_val, w_idx, data.len() as u16, timeout_ms);
    if data.len() <= 64 {
        return usb_control_frame::<{ USB_CONTROL_HDR_LEN + 64 }>(handle, hdr, bm_req, data);
    }
    if data.len() <= 512 {
        return usb_control_frame::<{ USB_CONTROL_HDR_LEN + 512 }>(handle, hdr, bm_req, data);
    }
    let mut buf = vec![0u8; USB_CONTROL_HDR_LEN + data.len()];
    let _ = encode_usb_control_frame_into(hdr, data, &mut buf);
    let ret = sys::drv_usb_control(handle, &mut buf);
    if ret > 0 && (bm_req & 0x80) != 0 {
        let n = (ret as usize).min(data.len());
        data[..n].copy_from_slice(&buf[USB_CONTROL_HDR_LEN..USB_CONTROL_HDR_LEN + n]);
    }
    ret
}

fn usb_bulk_out_frame<const N: usize>(handle: u64, hdr: UsbBulkReqHeader, payload: &[u8]) -> i64 {
    let mut buf = [0u8; N];
    let total =
        encode_usb_bulk_frame_into(hdr, payload, true, &mut buf).unwrap_or(USB_BULK_HDR_LEN);
    sys::drv_usb_bulk_out(handle, &buf[..total])
}

fn usb_bulk_out_req(handle: u64, ep_addr: u8, payload: &[u8], timeout_ms: u32) -> i64 {
    let hdr = UsbBulkReqHeader {
        ep_addr,
        timeout_ms,
    };
    if payload.len() <= 64 {
        return usb_bulk_out_frame::<{ USB_BULK_HDR_LEN + 64 }>(handle, hdr, payload);
    }
    if payload.len() <= 512 {
        return usb_bulk_out_frame::<{ USB_BULK_HDR_LEN + 512 }>(handle, hdr, payload);
    }
    let mut buf = vec![0u8; USB_BULK_HDR_LEN + payload.len()];
    let _ = encode_usb_bulk_frame_into(hdr, payload, true, &mut buf);
    sys::drv_usb_bulk_out(handle, &buf)
}

fn usb_bulk_in_frame<const N: usize>(handle: u64, hdr: UsbBulkReqHeader, dst: &mut [u8]) -> i64 {
    let mut buf = [0u8; N];
    let total = encode_usb_bulk_frame_into(hdr, dst, false, &mut buf).unwrap_or(USB_BULK_HDR_LEN);
    let ret = sys::drv_usb_bulk_in(handle, &mut buf[..total]);
    if ret > 0 {
        let n = (ret as usize).min(dst.len());
        dst[..n].copy_from_slice(&buf[USB_BULK_HDR_LEN..USB_BULK_HDR_LEN + n]);
    }
    ret
}

fn usb_bulk_in_req(handle: u64, ep_addr: u8, dst: &mut [u8], timeout_ms: u32) -> i64 {
    let hdr = UsbBulkReqHeader {
        ep_addr,
        timeout_ms,
    };
    if dst.len() <= 64 {
        return usb_bulk_in_frame::<{ USB_BULK_HDR_LEN + 64 }>(handle, hdr, dst);
    }
    if dst.len() <= 512 {
        return usb_bulk_in_frame::<{ USB_BULK_HDR_LEN + 512 }>(handle, hdr, dst);
    }
    let mut buf = vec![0u8; USB_BULK_HDR_LEN + dst.len()];
    let _ = encode_usb_bulk_frame_into(hdr, dst, false, &mut buf);
    let ret = sys::drv_usb_bulk_in(handle, &mut buf);
    if ret > 0 {
        let n = (ret as usize).min(dst.len());
        dst[..n].copy_from_slice(&buf[USB_BULK_HDR_LEN..USB_BULK_HDR_LEN + n]);
    }
    ret
}

fn load_usb_desc(handle: u64) -> Result<UsbInterfaceDesc, i32> {
    let mut raw = [0u8; USB_IFACE_DESC_HDR_LEN + USB_MAX_IFACE_EPS * USB_EP_DESC_WIRE_LEN];
    let n = sys::drv_usb_desc(handle, &mut raw);
    if n <= 0 {
        eprintln!("drv_usb_desc failed: {n}");
        return Err(60);
    }
    UsbInterfaceDesc::decode(&raw[..n as usize]).ok_or_else(|| {
        eprintln!("corrupt UsbInterfaceDesc wire bytes");
        61
    })
}

fn verify_device_descriptor(handle: u64, vid: u16, pid: u16) -> Result<(), i32> {
    let mut dd = [0u8; 18];
    let n = usb_control_req(handle, 0x80, 6, 0x0100, 0, &mut dd, 25);
    if n != 18 || dd[1] != 1 {
        eprintln!("GET_DESCRIPTOR(Device) failed: n={n} type={}", dd[1]);
        return Err(62);
    }
    let got_vid = u16::from_le_bytes([dd[8], dd[9]]);
    let got_pid = u16::from_le_bytes([dd[10], dd[11]]);
    if got_vid != vid || got_pid != pid {
        eprintln!(
            "device descriptor mismatch: got {got_vid:04x}:{got_pid:04x}, expected {vid:04x}:{pid:04x}"
        );
        return Err(63);
    }
    Ok(())
}

fn ftdi_echo_roundtrip_into(
    handle: u64,
    in_ep: u8,
    out_ep: u8,
    in_mps: usize,
    payload: &[u8],
    collected: &mut Vec<u8>,
) -> Result<usize, (i32, usize)> {
    collected.clear();
    if collected.capacity() < payload.len() {
        collected.reserve(payload.len() - collected.len());
    }
    let sent = usb_bulk_out_req(handle, out_ep, payload, 25);
    if sent != payload.len() as i64 {
        eprintln!(
            "usb_bulk_out failed: sent={sent} expected={}",
            payload.len()
        );
        return Err((70, 0));
    }
    let pkt_mps = in_mps.clamp(8, 512);
    let mut rx_buf = [0u8; 512];
    let rx = &mut rx_buf[..pkt_mps];
    // The echo peer runs on the host. Give it one deadline across short packets
    // and empty reads. Keep each USB poll short and never resend the payload.
    let deadline = sys::clock_nanos().saturating_add(3_000_000_000);
    loop {
        let left = deadline.saturating_sub(sys::clock_nanos());
        if left == 0 {
            break;
        }
        let timeout_ms = left.div_ceil(1_000_000).min(15) as u32;
        let got = usb_bulk_in_req(handle, in_ep, rx, timeout_ms);
        if got == sys::EAGAIN || got == 0 {
            continue;
        }
        if got < 0 {
            eprintln!("usb_bulk_in failed: {got}");
            return Err((71, collected.len()));
        }
        let n = got as usize;
        // FTDI FT232BM prepends a 2-byte modem/line status header to each USB Bulk IN packet.
        for pkt in rx[..n].chunks(pkt_mps) {
            if pkt.len() > 2 {
                collected.extend_from_slice(&pkt[2..]);
            }
        }
        if collected.len() >= payload.len() || !payload.starts_with(collected) {
            break;
        }
    }
    if collected.as_slice() != payload {
        eprintln!(
            "FTDI echo mismatch: got={} ({:?}), expected={} ({:?})",
            collected.len(),
            String::from_utf8_lossy(collected),
            payload.len(),
            String::from_utf8_lossy(payload)
        );
        return Err((72, collected.len()));
    }
    Ok(collected.len())
}

fn ftdi_echo_roundtrip(
    handle: u64,
    in_ep: u8,
    out_ep: u8,
    in_mps: usize,
    payload: &[u8],
) -> Result<usize, (i32, usize)> {
    let mut collected = Vec::with_capacity(payload.len());
    ftdi_echo_roundtrip_into(handle, in_ep, out_ep, in_mps, payload, &mut collected)
}

fn run_usb_control_only() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(usb) = grants.iter().find(|g| g.kind == GRANT_KIND_USB_INTERFACE) else {
        eprintln!("no UsbInterface grant");
        return 64;
    };
    let h = usb.handle.0;
    let vid = usb.param0;
    let pid = usb.param1;
    let iface = usb.param2 as u8;
    if (usb.flags & USB_FLAG_ALLOW_CONTROL) == 0 || (usb.flags & USB_FLAG_ALLOW_BULK) != 0 {
        eprintln!("unexpected flags for usb_control_only: {:#x}", usb.flags);
        return 65;
    }
    let desc = match load_usb_desc(h) {
        Ok(d) => d,
        Err(rc) => return rc,
    };
    if desc.vendor_id != vid || desc.product_id != pid || desc.interface != iface {
        eprintln!("usb desc identity mismatch");
        return 66;
    }
    if let Err(rc) = verify_device_descriptor(h, vid, pid) {
        return rc;
    }
    let mut rx = [0u8; 64];
    if usb_bulk_out_req(h, 0x02, b"nope", 20) != sys::EACCES
        || usb_bulk_in_req(h, 0x81, &mut rx, 10) != sys::EACCES
        || sys::drv_usb_reset_ep(h, 0x81) != sys::EACCES
    {
        eprintln!("control-only UsbInterface grant leaked bulk authority");
        return 67;
    }
    println!("DRV_USB_CTRL_ONLY_OK vid={vid:04x} pid={pid:04x} iface={iface}");
    0
}

fn run_usb_serial() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(usb) = grants.iter().find(|g| g.kind == GRANT_KIND_USB_INTERFACE) else {
        eprintln!("no UsbInterface grant");
        return 68;
    };
    let h = usb.handle.0;
    let vid = usb.param0;
    let pid = usb.param1;
    let iface = usb.param2 as u8;
    if (usb.flags & (USB_FLAG_ALLOW_CONTROL | USB_FLAG_ALLOW_BULK))
        != (USB_FLAG_ALLOW_CONTROL | USB_FLAG_ALLOW_BULK)
    {
        eprintln!("usb_serial requires allow_control + allow_bulk");
        return 69;
    }

    // Cross-capability and forged-handle isolation checks.
    let mut hid_buf = [0u8; HID_REPORT_WIRE_LEN];
    let mut desc_buf = [0u8; USB_IFACE_DESC_HDR_LEN + USB_MAX_IFACE_EPS * USB_EP_DESC_WIRE_LEN];
    if sys::drv_reg_read(h, 0) != sys::EACCES
        || sys::drv_dma_request(h, 4096) != sys::EACCES
        || sys::drv_hid_poll(h, &mut hid_buf) != sys::EACCES
        || sys::drv_usb_desc(0, &mut desc_buf) != sys::EACCES
        || usb_control_req(0, 0x80, 6, 0x0100, 0, &mut [], 20) != sys::EACCES
        || usb_bulk_out_req(0, 0x02, b"x", 20) != sys::EACCES
        || usb_bulk_in_req(0, 0x81, &mut hid_buf, 10) != sys::EACCES
    {
        eprintln!("UsbInterface cross-capability or forged-handle check failed");
        return 73;
    }

    let desc = match load_usb_desc(h) {
        Ok(d) => d,
        Err(rc) => return rc,
    };
    if desc.vendor_id != vid || desc.product_id != pid || desc.interface != iface {
        eprintln!("usb desc identity mismatch");
        return 74;
    }
    let Some(in_ep) = desc
        .endpoints
        .iter()
        .find(|e| e.is_bulk() && e.is_in())
        .copied()
    else {
        eprintln!("no Bulk IN endpoint in descriptor");
        return 75;
    };
    let Some(out_ep) = desc
        .endpoints
        .iter()
        .find(|e| e.is_bulk() && !e.is_in())
        .copied()
    else {
        eprintln!("no Bulk OUT endpoint in descriptor");
        return 76;
    };

    // Forbidden USB control requests, unowned endpoints, wrong direction, reserved fields, and kernel pointers.
    let mut empty = [];
    if usb_control_req(h, 0x00, 5, 2, 0, &mut empty, 20) != sys::EACCES
        || usb_control_req(h, 0x00, 9, 1, 0, &mut empty, 20) != sys::EACCES
        || usb_control_req(h, 0x00, 3, 1, 0, &mut empty, 20) != sys::EACCES
        || usb_control_req(h, 0x02, 1, 0, u16::from(in_ep.ep_addr), &mut empty, 20) != sys::EACCES
        || usb_control_req(
            h,
            0x41,
            0,
            0,
            u16::from(iface.wrapping_add(1)),
            &mut empty,
            20,
        ) != sys::EACCES
    {
        eprintln!("forbidden USB control transfer was not rejected with EACCES");
        return 77;
    }
    let mut scratch = [0u8; 16];
    if usb_bulk_out_req(h, 0x07, b"bad", 20) != sys::EACCES
        || usb_bulk_in_req(h, 0x87, &mut scratch, 10) != sys::EACCES
        || sys::drv_usb_reset_ep(h, 0x07) != sys::EACCES
        || usb_bulk_out_req(h, in_ep.ep_addr, b"bad", 20) != sys::EINVAL
        || usb_bulk_in_req(h, out_ep.ep_addr, &mut scratch, 10) != sys::EINVAL
    {
        eprintln!("unowned or wrong-direction USB endpoint check failed");
        return 78;
    }
    if sys::drv_op(h, DRV_OP_USB_DESC, 0xFFFF_FFFF_8000_0000, 64) != sys::EFAULT
        || sys::drv_op(
            h,
            DRV_OP_USB_CONTROL,
            0xFFFF_FFFF_8000_0000,
            USB_CONTROL_HDR_LEN as u64,
        ) != sys::EFAULT
        || sys::drv_op(
            h,
            DRV_OP_USB_BULK_OUT,
            0xFFFF_FFFF_8000_0000,
            (USB_BULK_HDR_LEN + 4) as u64,
        ) != sys::EFAULT
        || sys::drv_op(
            h,
            DRV_OP_USB_BULK_IN,
            0xFFFF_FFFF_8000_0000,
            (USB_BULK_HDR_LEN + 16) as u64,
        ) != sys::EFAULT
    {
        eprintln!("kernel-pointer USB op was not rejected with EFAULT");
        return 79;
    }
    let mut bad_hdr = [0u8; USB_BULK_HDR_LEN + 4];
    bad_hdr[0] = out_ep.ep_addr;
    bad_hdr[1] = 1; // non-zero reserved byte
    if sys::drv_usb_bulk_out(h, &bad_hdr) != sys::EINVAL {
        eprintln!("non-zero reserved bulk header byte was not rejected");
        return 80;
    }

    // Live hardware descriptor + Ring-3 FTDI FT232BM init (SIO_RESET, 115200 baud, 8N1).
    if let Err(rc) = verify_device_descriptor(h, vid, pid) {
        return rc;
    }
    if usb_control_req(h, 0x40, 0x00, 0x0000, 0, &mut empty, 25) != 0
        || usb_control_req(h, 0x40, 0x03, 0x001A, 0, &mut empty, 25) != 0
        || usb_control_req(h, 0x40, 0x04, 0x0008, 0, &mut empty, 25) != 0
    {
        eprintln!("FTDI vendor control init failed");
        return 81;
    }

    let echoed1 = match ftdi_echo_roundtrip(
        h,
        in_ep.ep_addr,
        out_ep.ep_addr,
        usize::from(in_ep.mps),
        b"CRANOS-RING3-FTDI-SERIAL-ECHO-1\n",
    ) {
        Ok(n) => n,
        Err((rc, _)) => return rc,
    };

    if sys::drv_usb_reset_ep(h, in_ep.ep_addr) != 0 || sys::drv_usb_reset_ep(h, out_ep.ep_addr) != 0
    {
        eprintln!("drv_usb_reset_ep failed");
        return 82;
    }

    let echoed2 = match ftdi_echo_roundtrip(
        h,
        in_ep.ep_addr,
        out_ep.ep_addr,
        usize::from(in_ep.mps),
        b"CRANOS-POST-RESET-ECHO-2\n",
    ) {
        Ok(n) => n,
        Err((rc, _)) => return rc,
    };

    println!(
        "DRV_USB_SERIAL_OK vid={vid:04x} pid={pid:04x} iface={iface} in_ep={:#04x} out_ep={:#04x} mps={} echoed1={echoed1} echoed2={echoed2}",
        in_ep.ep_addr, out_ep.ep_addr, in_ep.mps
    );
    0
}

fn run_usb_poll_spin() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(usb) = grants.iter().find(|g| g.kind == GRANT_KIND_USB_INTERFACE) else {
        return 84;
    };
    let h = usb.handle.0;
    let desc = match load_usb_desc(h) {
        Ok(d) => d,
        Err(rc) => return rc,
    };
    let Some(in_ep) = desc
        .endpoints
        .iter()
        .find(|e| e.is_bulk() && e.is_in())
        .copied()
    else {
        return 85;
    };
    let mut rx = [0u8; 64];
    loop {
        let _ = usb_bulk_in_req(h, in_ep.ep_addr, &mut rx, 5);
    }
}

fn run_usb_autostart(usb: GrantInfoEntry) -> i32 {
    let h = usb.handle.0;
    let vid = usb.param0;
    let pid = usb.param1;
    let iface = usb.param2 as u8;
    let desc = match load_usb_desc(h) {
        Ok(d) => d,
        Err(rc) => return rc,
    };
    if desc.vendor_id != vid
        || desc.product_id != pid
        || desc.interface != iface
        || desc.endpoints.is_empty()
    {
        eprintln!("usb autostart descriptor check failed");
        return 83;
    }
    if (usb.flags & USB_FLAG_ALLOW_CONTROL) != 0
        && let Err(rc) = verify_device_descriptor(h, vid, pid)
    {
        return rc;
    }
    println!(
        "DRV_USB_AUTOSTART_OK vid={vid:04x} pid={pid:04x} iface={iface} eps={}",
        desc.endpoints.len()
    );
    0
}

fn pci_mmio_read(handle: u64, offset: u32, width: u8) -> Result<u64, i64> {
    let mut wire = PciMmioReq {
        offset,
        width,
        value: 0,
    }
    .encode();
    let ret = sys::drv_pci_mmio_read(handle, &mut wire);
    if ret != 0 {
        return Err(ret);
    }
    PciMmioReq::decode(&wire)
        .map(|r| r.value)
        .ok_or(sys::EINVAL)
}

fn pci_mmio_write(handle: u64, offset: u32, width: u8, value: u64) -> i64 {
    let wire = PciMmioReq {
        offset,
        width,
        value,
    }
    .encode();
    sys::drv_pci_mmio_write(handle, &wire)
}

fn pci_dma_info(handle: u64) -> Result<PciDmaInfo, i64> {
    let mut wire = [0u8; PCI_DMA_INFO_WIRE_LEN];
    let ret = sys::drv_pci_dma_info(handle, &mut wire);
    if ret != PCI_DMA_INFO_WIRE_LEN as i64 {
        return Err(if ret < 0 { ret } else { sys::EINVAL });
    }
    PciDmaInfo::decode(&wire).ok_or(sys::EINVAL)
}

fn pci_dma_write(handle: u64, offset: u32, payload: &[u8]) -> i64 {
    if !payload.is_empty() && payload.len() <= MAX_PCI_DMA_COPY_LEN {
        return virtio_pci::dma_write_inline(handle, offset, payload);
    }
    let hdr = PciDmaBufHeader {
        offset,
        len: payload.len() as u32,
    };
    let mut buf = vec![0u8; PCI_DMA_BUF_HDR_LEN + payload.len()];
    buf[..PCI_DMA_BUF_HDR_LEN].copy_from_slice(&hdr.encode());
    buf[PCI_DMA_BUF_HDR_LEN..].copy_from_slice(payload);
    sys::drv_pci_dma_write(handle, &buf)
}

fn pci_dma_read(handle: u64, offset: u32, out: &mut [u8]) -> i64 {
    if !out.is_empty() && out.len() <= MAX_PCI_DMA_COPY_LEN {
        return virtio_pci::dma_read_inline(handle, offset, out);
    }
    let hdr = PciDmaBufHeader {
        offset,
        len: out.len() as u32,
    };
    let mut buf = vec![0u8; PCI_DMA_BUF_HDR_LEN + out.len()];
    buf[..PCI_DMA_BUF_HDR_LEN].copy_from_slice(&hdr.encode());
    let ret = sys::drv_pci_dma_read(handle, &mut buf);
    if ret > 0 {
        let n = (ret as usize).min(out.len());
        out[..n].copy_from_slice(&buf[PCI_DMA_BUF_HDR_LEN..PCI_DMA_BUF_HDR_LEN + n]);
    }
    ret
}

fn wait_edu_idle(mmio_h: u64) -> bool {
    let start = sys::clock_nanos();
    while sys::clock_nanos().saturating_sub(start) < 500_000_000 {
        match pci_mmio_read(mmio_h, 0x98, 8) {
            Ok(cmd) if (cmd & 1) == 0 => return true,
            Ok(_) => core::hint::spin_loop(),
            Err(_) => return false,
        }
    }
    false
}

fn run_pci_edu(attempt_oob: bool) -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(mmio) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_MMIO) else {
        eprintln!("no PciMmio grant");
        return 90;
    };
    let Some(dma) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_DMA) else {
        eprintln!("no PciDma grant");
        return 91;
    };
    let mmio_h = mmio.handle.0;
    let dma_h = dma.handle.0;
    let info = match pci_dma_info(dma_h) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("drv_pci_dma_info failed: {e}");
            return 92;
        }
    };
    if info.iova_base != 0x10000 || info.mapped_bytes < 4096 || info.bdf_devid != mmio.param0 {
        eprintln!("unexpected PciDmaInfo: {info:?}");
        return 93;
    }

    // Negative capability & bounds isolation checks from Ring-3.
    if pci_mmio_read(0, 0, 4) != Err(sys::EACCES)
        || pci_mmio_read(dma_h, 0, 4) != Err(sys::EACCES)
        || pci_mmio_read(mmio_h, 0x84, 8) != Err(sys::EACCES)
        || pci_mmio_read(mmio_h, 0x00, 3) != Err(sys::EACCES)
        || pci_mmio_read(mmio_h, mmio.param2 as u32, 4) != Err(sys::EACCES)
        || pci_dma_info(mmio_h) != Err(sys::EACCES)
        || pci_dma_info(0) != Err(sys::EACCES)
        || pci_dma_write(dma_h, (info.mapped_bytes - 16) as u32, &[0u8; 32]) != sys::EACCES
        || sys::drv_op(
            mmio_h,
            DRV_OP_PCI_MMIO_READ,
            0xFFFF_FFFF_8000_0000,
            PCI_MMIO_REQ_WIRE_LEN as u64,
        ) != sys::EFAULT
    {
        eprintln!("PCI negative bounds/capability guard failed");
        return 94;
    }

    let Ok(edu_id) = pci_mmio_read(mmio_h, 0x00, 4) else {
        eprintln!("edu ID read failed");
        return 95;
    };
    if pci_mmio_write(mmio_h, 0x04, 4, 0xCAFE_BABE) != 0 {
        eprintln!("edu liveness write failed");
        return 96;
    }
    if pci_mmio_read(mmio_h, 0x04, 4) != Ok((!0xCAFE_BABEu32) as u64) {
        eprintln!("edu liveness inversion mismatch");
        return 97;
    }

    // Positive Bus-Master DMA roundtrip via 4 KiB AMD-Vi IOVA translation (zero HPAs in Ring-3).
    let mut payload = [0u8; 256];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(29).wrapping_add(0x43);
    }
    if pci_dma_write(dma_h, 0, &payload) != payload.len() as i64 {
        eprintln!("pci_dma_write failed");
        return 98;
    }
    if pci_mmio_write(mmio_h, 0x80, 8, info.iova_base) != 0
        || pci_mmio_write(mmio_h, 0x88, 8, 0x4_0000) != 0
        || pci_mmio_write(mmio_h, 0x90, 8, payload.len() as u64) != 0
        || pci_mmio_write(mmio_h, 0x98, 8, 1) != 0
        || !wait_edu_idle(mmio_h)
    {
        eprintln!("edu DMA host->dev failed");
        return 99;
    }
    if pci_mmio_write(mmio_h, 0x80, 8, 0x4_0000) != 0
        || pci_mmio_write(mmio_h, 0x88, 8, info.iova_base + 256) != 0
        || pci_mmio_write(mmio_h, 0x90, 8, payload.len() as u64) != 0
        || pci_mmio_write(mmio_h, 0x98, 8, 3) != 0
        || !wait_edu_idle(mmio_h)
    {
        eprintln!("edu DMA dev->host failed");
        return 100;
    }
    let mut rx = [0u8; 256];
    if pci_dma_read(dma_h, 256, &mut rx) != rx.len() as i64 || rx != payload {
        eprintln!("edu DMA roundtrip payload mismatch");
        return 101;
    }

    if attempt_oob {
        // Attempt Bus-Master DMA right past the 4 KiB mapped IOVA page boundary (`iova + mapped_bytes`).
        // AMD-Vi hardware MUST block this with IO_PAGE_FAULT and cause trial admission to fail.
        let unmapped_iova = info.iova_base + info.mapped_bytes;
        if pci_mmio_write(mmio_h, 0x80, 8, 0x4_0000) != 0
            || pci_mmio_write(mmio_h, 0x88, 8, unmapped_iova) != 0
            || pci_mmio_write(mmio_h, 0x90, 8, 64) != 0
            || pci_mmio_write(mmio_h, 0x98, 8, 3) != 0
            || !wait_edu_idle(mmio_h)
        {
            eprintln!("edu OOB DMA trigger did not complete");
            return 102;
        }
        println!(
            "DRV_PCI_EDU_OOB_ATTEMPTED bdf_devid={:#06x} unmapped_iova={unmapped_iova:#x}",
            info.bdf_devid
        );
        return 0;
    }

    println!(
        "DRV_PCI_EDU_OK bdf_devid={:#06x} edu_id={edu_id:#010x} iova={:#x} bytes={}",
        info.bdf_devid,
        info.iova_base,
        payload.len()
    );
    0
}

fn run_pci_edu_ro() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(mmio) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_MMIO) else {
        eprintln!("no PciMmio grant");
        return 103;
    };
    if (mmio.flags & PCI_MMIO_FLAG_ALLOW_WRITE) != 0 {
        eprintln!("expected read-only PciMmio grant");
        return 104;
    }
    let h = mmio.handle.0;
    let Ok(edu_id) = pci_mmio_read(h, 0x00, 4) else {
        eprintln!("read-only edu ID read failed");
        return 105;
    };
    if edu_id == 0 || edu_id == 0xFFFF_FFFF {
        eprintln!("unexpected edu_id: {edu_id:#x}");
        return 106;
    }
    if pci_mmio_write(h, 0x04, 4, 0x1234) != sys::EACCES || pci_dma_info(h) != Err(sys::EACCES) {
        eprintln!("read-only PciMmio leaked write or DMA authority");
        return 107;
    }
    println!(
        "DRV_PCI_RO_OK bdf_devid={:#06x} edu_id={edu_id:#010x}",
        mmio.param0
    );
    0
}

fn run_pci_edu_spin() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(mmio) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_MMIO) else {
        return 108;
    };
    let Some(dma) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_DMA) else {
        return 109;
    };
    if pci_dma_info(dma.handle.0).is_err() {
        return 110;
    }
    loop {
        let _ = pci_mmio_read(mmio.handle.0, 0x00, 4);
    }
}

fn run_pci_edu_dma_spin() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(mmio) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_MMIO) else {
        return 111;
    };
    let Some(dma) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_DMA) else {
        return 112;
    };
    let Ok(info) = pci_dma_info(dma.handle.0) else {
        return 113;
    };
    let payload = [0x5Au8; 256];
    if pci_dma_write(dma.handle.0, 0, &payload) != payload.len() as i64 {
        return 114;
    }
    let mmio_h = mmio.handle.0;
    loop {
        let _ = pci_mmio_write(mmio_h, 0x80, 8, info.iova_base);
        let _ = pci_mmio_write(mmio_h, 0x88, 8, 0x4_0000);
        let _ = pci_mmio_write(mmio_h, 0x90, 8, payload.len() as u64);
        let _ = pci_mmio_write(mmio_h, 0x98, 8, 1);
        let _ = wait_edu_idle(mmio_h);
    }
}

fn wait_pci_irq(irq_h: u64) -> Result<u32, i32> {
    for _ in 0..200_000u32 {
        let rc = sys::drv_op(irq_h, DRV_OP_IRQ_POLL, 0, 0);
        if rc < 0 {
            eprintln!("pci irq poll failed: {rc}");
            return Err(115);
        }
        if rc > 0 {
            return Ok(rc as u32);
        }
        core::hint::spin_loop();
    }
    eprintln!("timed out waiting for hardware PCI MSI");
    Err(116)
}

fn verify_edu_raise_msi(mmio_h: u64, irq_h: u64) -> Result<u32, i32> {
    // Clear any stale hardware IRQ state and drain any residual count.
    if pci_mmio_write(mmio_h, 0x64, 4, 0xFFFF_FFFF) != 0 {
        return Err(117);
    }
    let _ = sys::drv_op(irq_h, DRV_OP_IRQ_POLL, 0, 0);

    // Wrong-handle DRV_OP_IRQ_POLL using an MMIO grant must fail closed with EACCES.
    if sys::drv_op(mmio_h, DRV_OP_IRQ_POLL, 0, 0) != sys::EACCES {
        eprintln!("DRV_OP_IRQ_POLL leaked on non-IRQ MMIO handle");
        return Err(118);
    }

    // Trigger a real hardware PCI MSI via edu IRQ_RAISE (0x60) and confirm delivery via IDT 0x60+.
    if pci_mmio_write(mmio_h, 0x60, 4, 0x5A) != 0 {
        return Err(119);
    }
    let count = wait_pci_irq(irq_h)?;
    let Ok(st) = pci_mmio_read(mmio_h, 0x24, 4) else {
        return Err(120);
    };
    if (st & 0x5A) != 0x5A {
        eprintln!("edu IRQ_STATUS mismatch: {st:#x}");
        return Err(121);
    }
    if pci_mmio_write(mmio_h, 0x64, 4, 0x5A) != 0 {
        return Err(122);
    }
    if pci_mmio_read(mmio_h, 0x24, 4) != Ok(0) {
        eprintln!("edu IRQ_STATUS did not clear after ACK");
        return Err(123);
    }
    if sys::drv_op(irq_h, DRV_OP_IRQ_POLL, 0, 0) != 0 {
        eprintln!("unexpected spurious MSI after ACK");
        return Err(124);
    }
    Ok(count)
}

fn run_pci_edu_irq_only(attempt_rogue_dma: bool) -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(mmio) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_MMIO) else {
        eprintln!("no PciMmio grant");
        return 125;
    };
    let Some(irq) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_IRQ) else {
        eprintln!("no PciIrq grant");
        return 126;
    };
    let mmio_h = mmio.handle.0;
    let irq_h = irq.handle.0;

    // Zero-DMA driver must have no DMA grant and must receive EACCES on DMA syscalls.
    if pci_dma_info(mmio_h) != Err(sys::EACCES) || pci_dma_info(irq_h) != Err(sys::EACCES) {
        eprintln!("MSI-only PCI driver leaked DMA syscall access");
        return 127;
    }
    let Ok(edu_id) = pci_mmio_read(mmio_h, 0x00, 4) else {
        return 128;
    };
    let raise_irqs = match verify_edu_raise_msi(mmio_h, irq_h) {
        Ok(c) => c,
        Err(rc) => return rc,
    };
    if attempt_rogue_dma {
        // Attempt Bus-Master DMA despite having zero PciDma grant: empty AMD-Vi domain MUST fault.
        if pci_mmio_write(mmio_h, 0x80, 8, 0x1_0000) != 0
            || pci_mmio_write(mmio_h, 0x88, 8, 0x4_0000) != 0
            || pci_mmio_write(mmio_h, 0x90, 8, 64) != 0
            || pci_mmio_write(mmio_h, 0x98, 8, 1) != 0
            || !wait_edu_idle(mmio_h)
        {
            eprintln!("zero-DMA rogue trigger did not settle");
            return 129;
        }
        println!(
            "DRV_PCI_IRQ_ROGUE_DMA_ATTEMPTED bdf_devid={:#06x} raise_irqs={raise_irqs}",
            mmio.param0
        );
        return 0;
    }
    println!(
        "DRV_PCI_IRQ_ONLY_OK bdf_devid={:#06x} edu_id={edu_id:#010x} raise_irqs={raise_irqs}",
        mmio.param0
    );
    0
}

fn run_pci_edu_irq() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let Some(mmio) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_MMIO) else {
        eprintln!("no PciMmio grant");
        return 130;
    };
    let Some(dma) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_DMA) else {
        eprintln!("no PciDma grant");
        return 131;
    };
    let Some(irq) = grants.iter().find(|g| g.kind == GRANT_KIND_PCI_IRQ) else {
        eprintln!("no PciIrq grant");
        return 132;
    };
    let mmio_h = mmio.handle.0;
    let dma_h = dma.handle.0;
    let irq_h = irq.handle.0;
    let Ok(info) = pci_dma_info(dma_h) else {
        eprintln!("pci_dma_info failed");
        return 133;
    };
    if sys::drv_op(dma_h, DRV_OP_IRQ_POLL, 0, 0) != sys::EACCES {
        eprintln!("DRV_OP_IRQ_POLL leaked on PciDma handle");
        return 134;
    }
    let Ok(edu_id) = pci_mmio_read(mmio_h, 0x00, 4) else {
        return 135;
    };
    let raise_irqs = match verify_edu_raise_msi(mmio_h, irq_h) {
        Ok(c) => c,
        Err(rc) => return rc,
    };

    // Execute 256-byte AMD-Vi DMA roundtrip with EDU_DMA_CMD_IRQ (bit 2 = 0x04) so each transfer
    // delivers a real hardware PCI MSI on completion.
    let mut payload = [0u8; 256];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(0x19);
    }
    if pci_dma_write(dma_h, 0, &payload) != payload.len() as i64 {
        return 136;
    }
    if pci_mmio_write(mmio_h, 0x80, 8, info.iova_base) != 0
        || pci_mmio_write(mmio_h, 0x88, 8, 0x4_0000) != 0
        || pci_mmio_write(mmio_h, 0x90, 8, payload.len() as u64) != 0
        || pci_mmio_write(mmio_h, 0x98, 8, 1 | 4) != 0
        || !wait_edu_idle(mmio_h)
    {
        eprintln!("edu IRQ DMA host->dev failed");
        return 137;
    }
    let dma_irq_1 = match wait_pci_irq(irq_h) {
        Ok(c) => c,
        Err(rc) => return rc,
    };
    let _ = pci_mmio_write(mmio_h, 0x64, 4, 0x100);

    if pci_mmio_write(mmio_h, 0x80, 8, 0x4_0000) != 0
        || pci_mmio_write(mmio_h, 0x88, 8, info.iova_base + 256) != 0
        || pci_mmio_write(mmio_h, 0x90, 8, payload.len() as u64) != 0
        || pci_mmio_write(mmio_h, 0x98, 8, 3 | 4) != 0
        || !wait_edu_idle(mmio_h)
    {
        eprintln!("edu IRQ DMA dev->host failed");
        return 138;
    }
    let dma_irq_2 = match wait_pci_irq(irq_h) {
        Ok(c) => c,
        Err(rc) => return rc,
    };
    let _ = pci_mmio_write(mmio_h, 0x64, 4, 0x100);

    let mut rx = [0u8; 256];
    if pci_dma_read(dma_h, 256, &mut rx) != rx.len() as i64 || rx != payload {
        eprintln!("edu IRQ DMA roundtrip payload mismatch");
        return 139;
    }
    let dma_irqs = dma_irq_1.saturating_add(dma_irq_2);
    println!(
        "DRV_PCI_EDU_IRQ_OK bdf_devid={:#06x} edu_id={edu_id:#010x} iova={:#x} bytes={} raise_irqs={raise_irqs} dma_irqs={dma_irqs}",
        info.bdf_devid,
        info.iova_base,
        payload.len()
    );
    0
}

fn svc_send_reply(req_id: u64, status: i32, payload: &[u8]) -> Result<(), i32> {
    virtio_pci::svc_reply_inline(req_id, status, payload)
}

fn run_service_denied_trial() -> i32 {
    let mut buf = [0u8; 64];
    let r1 = sys::drv_op(
        0,
        DRV_OP_SVC_POLL_REQ,
        buf.as_mut_ptr() as u64,
        buf.len() as u64,
    );
    let r2 = sys::drv_op(
        0,
        DRV_OP_SVC_REPLY,
        buf.as_ptr() as u64,
        SVC_IPC_HDR_LEN as u64,
    );
    if r1 != sys::EACCES || r2 != sys::EACCES {
        eprintln!("expected EACCES for service IPC in one-shot trial, got r1={r1} r2={r2}");
        return 154;
    }
    println!("DRV_SVC_DENIED_OK r1={r1} r2={r2}");
    0
}

fn run_service_sim(sim: GrantInfoEntry) -> i32 {
    let h = sim.handle.0;
    if sys::drv_reg_read(h, SIM_REG_VENDOR) != i64::from(SIM_VENDOR_ID) {
        return 155;
    }
    let mut buf = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    let mut reply_buf = String::with_capacity(128);
    loop {
        let (req_id, payload_len) = match virtio_pci::svc_poll_into(&mut buf) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let Ok(cmd) = core::str::from_utf8(&buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + payload_len])
        else {
            if let Err(rc) = svc_send_reply(req_id, -1, b"UNKNOWN_CMD") {
                return rc;
            }
            continue;
        };
        if cmd == "ping" {
            if let Err(rc) = svc_send_reply(req_id, 0, b"SIM_SVC_PONG") {
                return rc;
            }
        } else if let Some(hex_val) = cmd.strip_prefix("xor:") {
            let val = u32::from_str_radix(hex_val.trim_start_matches("0x"), 16).unwrap_or(0);
            if sys::drv_reg_write(h, SIM_REG_CTRL, SIM_CTRL_ARM_IRQ) != 0
                || sys::drv_reg_write(h, SIM_REG_CMD, val) != 0
            {
                let _ = svc_send_reply(req_id, -1, b"SIM_WRITE_ERR");
                continue;
            }
            let data0 = sys::drv_reg_read(h, SIM_REG_DATA0);
            let irq = sys::drv_irq_poll(h);
            let expected = i64::from(val ^ SIM_CMD_XOR_MASK);
            let ok = write_sim_xor_reply_into(&mut reply_buf, data0, expected, irq);
            let st = if ok { 0 } else { -2 };
            if let Err(rc) = svc_send_reply(req_id, st, reply_buf.as_bytes()) {
                return rc;
            }
        } else if let Some(ms_str) = cmd.strip_prefix("delay:") {
            let ms = ms_str.parse::<u64>().unwrap_or(100).min(5_000);
            let deadline = sys::clock_nanos().saturating_add(ms.saturating_mul(1_000_000));
            while sys::clock_nanos() < deadline {
                core::hint::spin_loop();
            }
            write_drv_delay_ok_into(&mut reply_buf, "SIM_DELAY_OK", ms);
            if let Err(rc) = svc_send_reply(req_id, 0, reply_buf.as_bytes()) {
                return rc;
            }
        } else if cmd == "crash" {
            unsafe {
                asm!("ud2", options(noreturn));
            }
        } else if cmd == "spin" {
            let mut acc = 0u64;
            loop {
                acc = acc.wrapping_add(1);
                core::hint::black_box(acc);
            }
        } else if cmd == "exit" {
            return 7;
        } else if let Err(rc) = svc_send_reply(req_id, -1, b"UNKNOWN_CMD") {
            return rc;
        }
    }
}

fn run_service_usb_serial(usb: GrantInfoEntry) -> i32 {
    let h = usb.handle.0;
    let desc = match load_usb_desc(h) {
        Ok(d) => d,
        Err(rc) => return rc,
    };
    let mut in_ep = 0u8;
    let mut out_ep = 0u8;
    let mut in_mps = 64usize;
    for ep in &desc.endpoints {
        if (ep.attrs & 3) == 2 {
            if (ep.ep_addr & 0x80) != 0 {
                in_ep = ep.ep_addr;
                in_mps = usize::from(ep.mps).clamp(8, 512);
            } else {
                out_ep = ep.ep_addr;
            }
        }
    }
    if in_ep == 0 || out_ep == 0 {
        eprintln!("FTDI service missing bulk endpoints");
        return 156;
    }
    // Initialize FTDI FT232BM once for the lifetime of this persistent Ring-3 daemon.
    if usb_control_req(h, 0x40, 0x00, 0, 0, &mut [], 25) < 0
        || usb_control_req(h, 0x40, 0x03, 0x001A, 0, &mut [], 25) < 0
        || usb_control_req(h, 0x40, 0x01, 0x0303, 0, &mut [], 25) < 0
    {
        eprintln!("FTDI service init control transfers failed");
        return 157;
    }
    let mut buf = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    let mut reply_buf = String::with_capacity(256);
    let mut wire_buf = Vec::with_capacity(256);
    let mut rx_collected = Vec::with_capacity(256);
    loop {
        let (req_id, payload_len) = match virtio_pci::svc_poll_into(&mut buf) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let Ok(cmd) = core::str::from_utf8(&buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + payload_len])
        else {
            if let Err(rc) = svc_send_reply(req_id, -1, b"UNKNOWN_CMD") {
                return rc;
            }
            continue;
        };
        if cmd == "ping" {
            write_usb_svc_pong_into(
                &mut reply_buf,
                desc.vendor_id,
                desc.product_id,
                in_ep,
                out_ep,
            );
            if let Err(rc) = svc_send_reply(req_id, 0, reply_buf.as_bytes()) {
                return rc;
            }
        } else if let Some(body) = cmd.strip_prefix("echo:") {
            wire_buf.clear();
            wire_buf.extend_from_slice(body.as_bytes());
            wire_buf.push(b'\n');
            let start = sys::clock_nanos();
            match ftdi_echo_roundtrip_into(h, in_ep, out_ep, in_mps, &wire_buf, &mut rx_collected) {
                Ok(n) => {
                    write_usb_echo_ok_into(&mut reply_buf, n, body);
                    if let Err(rc) = svc_send_reply(req_id, 0, reply_buf.as_bytes()) {
                        return rc;
                    }
                }
                Err((rc, received)) => {
                    let elapsed_ms = sys::clock_nanos().saturating_sub(start) / 1_000_000;
                    write_usb_echo_err_into(
                        &mut reply_buf,
                        rc,
                        received,
                        wire_buf.len(),
                        elapsed_ms,
                    );
                    if let Err(r) = svc_send_reply(req_id, -1, reply_buf.as_bytes()) {
                        return r;
                    }
                }
            }
        } else if let Some(ms_str) = cmd.strip_prefix("delay:") {
            let ms = ms_str.parse::<u64>().unwrap_or(100).min(5_000);
            let deadline = sys::clock_nanos().saturating_add(ms.saturating_mul(1_000_000));
            while sys::clock_nanos() < deadline {
                core::hint::spin_loop();
            }
            write_drv_delay_ok_into(&mut reply_buf, "USB_DELAY_OK", ms);
            if let Err(rc) = svc_send_reply(req_id, 0, reply_buf.as_bytes()) {
                return rc;
            }
        } else if cmd == "crash" {
            unsafe {
                asm!("ud2", options(noreturn));
            }
        } else if let Err(rc) = svc_send_reply(req_id, -1, b"UNKNOWN_CMD") {
            return rc;
        }
    }
}

fn run_service_pci_edu(mmio: GrantInfoEntry, dma: GrantInfoEntry, irq: GrantInfoEntry) -> i32 {
    let mmio_h = mmio.handle.0;
    let dma_h = dma.handle.0;
    let irq_h = irq.handle.0;
    let Ok(edu_id) = pci_mmio_read(mmio_h, 0x00, 4) else {
        return 160;
    };
    if (edu_id & 0xFFFF_0000) != 0x0100_0000 {
        return 161;
    }
    let Ok(info) = pci_dma_info(dma_h) else {
        return 162;
    };
    if info.mapped_bytes < 4096 {
        return 163;
    }
    let _ = pci_mmio_write(mmio_h, 0x64, 4, 0xFFFF_FFFF);
    let _ = sys::drv_irq_poll(irq_h);

    let mut buf = [0u8; SVC_IPC_HDR_LEN + SVC_MAX_PAYLOAD_LEN];
    let mut reply_buf = String::with_capacity(128);
    loop {
        let (req_id, payload_len) = match virtio_pci::svc_poll_into(&mut buf) {
            Ok(v) => v,
            Err(rc) => return rc,
        };
        let Ok(cmd) = core::str::from_utf8(&buf[SVC_IPC_HDR_LEN..SVC_IPC_HDR_LEN + payload_len])
        else {
            if let Err(rc) = svc_send_reply(req_id, -1, b"UNKNOWN_CMD") {
                return rc;
            }
            continue;
        };
        if cmd == "ping" {
            write_pci_svc_pong_into(
                &mut reply_buf,
                info.bdf_devid,
                info.iova_base,
                info.mapped_bytes,
            );
            if let Err(rc) = svc_send_reply(req_id, 0, reply_buf.as_bytes()) {
                return rc;
            }
        } else if let Some(seed_hex) = cmd.strip_prefix("dma:") {
            let seed = u8::from_str_radix(seed_hex.trim_start_matches("0x"), 16).unwrap_or(0x33);
            let mut payload = [0u8; 64];
            for (i, b) in payload.iter_mut().enumerate() {
                *b = seed.wrapping_add((i as u8).wrapping_mul(13));
            }
            let ok = pci_dma_write(dma_h, 0, &payload) == payload.len() as i64
                && pci_mmio_write(mmio_h, 0x80, 8, info.iova_base) == 0
                && pci_mmio_write(mmio_h, 0x88, 8, 0x4_0000) == 0
                && pci_mmio_write(mmio_h, 0x90, 8, payload.len() as u64) == 0
                && pci_mmio_write(mmio_h, 0x98, 8, 1 | 4) == 0
                && wait_edu_idle(mmio_h);
            let irq1 = if ok { wait_pci_irq(irq_h).ok() } else { None };
            let _ = pci_mmio_write(mmio_h, 0x64, 4, 0x100);
            let ok2 = irq1.is_some()
                && pci_mmio_write(mmio_h, 0x80, 8, 0x4_0000) == 0
                && pci_mmio_write(mmio_h, 0x88, 8, info.iova_base + 128) == 0
                && pci_mmio_write(mmio_h, 0x90, 8, payload.len() as u64) == 0
                && pci_mmio_write(mmio_h, 0x98, 8, 3 | 4) == 0
                && wait_edu_idle(mmio_h);
            let irq2 = if ok2 { wait_pci_irq(irq_h).ok() } else { None };
            let _ = pci_mmio_write(mmio_h, 0x64, 4, 0x100);
            let mut rx = [0u8; 64];
            let matched = irq1.is_some()
                && irq2.is_some()
                && pci_dma_read(dma_h, 128, &mut rx) == rx.len() as i64
                && rx == payload;
            let irqs = irq1.unwrap_or(0).saturating_add(irq2.unwrap_or(0));
            let reply_bytes = if matched {
                write_pci_dma_ok_into(&mut reply_buf, info.bdf_devid, seed, 64, irqs);
                reply_buf.as_bytes()
            } else {
                b"PCI_DMA_ERR"
            };
            if let Err(rc) = svc_send_reply(req_id, if matched { 0 } else { -1 }, reply_bytes) {
                return rc;
            }
        } else if cmd == "oob" {
            // Hostile out-of-bounds Bus-Master DMA past the 4 KiB IOMMU page boundary, then refuse
            // to exit so the kernel's proactive IOMMU fault watcher must kill and quarantine us.
            let _ = pci_mmio_write(mmio_h, 0x80, 8, info.iova_base + 4096);
            let _ = pci_mmio_write(mmio_h, 0x88, 8, 0x4_0000);
            let _ = pci_mmio_write(mmio_h, 0x90, 8, 64);
            let _ = pci_mmio_write(mmio_h, 0x98, 8, 1);
            let _ = wait_edu_idle(mmio_h);
            let mut acc = 0u64;
            loop {
                acc = acc.wrapping_add(1);
                core::hint::black_box(acc);
            }
        } else if let Err(rc) = svc_send_reply(req_id, -1, b"UNKNOWN_CMD") {
            return rc;
        }
    }
}

fn run_pci_igb_probe_entry() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let (Some(mmio), Some(dma), Some(irq)) = (
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_MMIO)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_DMA)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_IRQ)
            .copied(),
    ) else {
        eprintln!("pci_igb_probe requires PciMmio + PciDma + PciIrq grants");
        return 168;
    };
    igb_driver::run_pci_igb_probe(mmio, dma, irq)
}

fn run_pci_vblk_probe_entry() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let (Some(mmio), Some(dma), Some(irq)) = (
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_MMIO)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_DMA)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_IRQ)
            .copied(),
    ) else {
        eprintln!("pci_vblk_probe requires PciMmio + PciDma + PciIrq grants");
        return 203;
    };
    virtio_blk_driver::run_pci_vblk_probe(mmio, dma, irq)
}

fn run_pci_vgpu_probe_entry() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    let (Some(mmio), Some(dma), Some(irq)) = (
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_MMIO)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_DMA)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_IRQ)
            .copied(),
    ) else {
        eprintln!("pci_vgpu_probe requires PciMmio + PciDma + PciIrq grants");
        return 220;
    };
    virtio_gpu_driver::run_pci_vgpu_probe(mmio, dma, irq)
}

fn run_service() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    if let (Some(mmio), Some(dma), Some(irq)) = (
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_MMIO)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_DMA)
            .copied(),
        grants
            .iter()
            .find(|g| g.kind == GRANT_KIND_PCI_IRQ)
            .copied(),
    ) {
        let vid_did = sys::drv_pci_cfg_read(mmio.handle.0, 0x00);
        if vid_did >= 0 {
            let vendor = (vid_did & 0xFFFF) as u16;
            let device = ((vid_did >> 16) & 0xFFFF) as u16;
            if vendor == 0x1AF4 && device == 0x1042 {
                return virtio_blk_driver::run_service_vblk(mmio, dma, irq);
            }
            if vendor == 0x1AF4 && device == 0x1050 {
                return virtio_gpu_driver::run_service_vgpu(mmio, dma, irq);
            }
            if vendor == 0x1234 && device == 0x11E8 {
                return run_service_pci_edu(mmio, dma, irq);
            }
            if vendor == 0x8086 && device == 0x10C9 {
                return igb_driver::run_service_igb(mmio, dma, irq);
            }
        }
        if let Ok(id0) = pci_mmio_read(mmio.handle.0, 0x00, 4)
            && (id0 & 0xFFFF_0000) == 0x0100_0000
        {
            return run_service_pci_edu(mmio, dma, irq);
        }
        return igb_driver::run_service_igb(mmio, dma, irq);
    }
    if let Some(usb) = grants
        .iter()
        .find(|g| g.kind == GRANT_KIND_USB_INTERFACE)
        .copied()
    {
        return run_service_usb_serial(usb);
    }
    if let Some(sim) = grants.iter().find(|g| g.kind == GRANT_KIND_SIM).copied() {
        return run_service_sim(sim);
    }
    eprintln!("no supported grant for persistent service");
    159
}

fn run_autostart() -> i32 {
    let grants = match load_grants() {
        Ok(g) => g,
        Err(rc) => return rc,
    };
    if grants.iter().any(|g| g.kind == GRANT_KIND_SIM) {
        return run_sim_probe(0);
    }
    if grants.iter().any(|g| g.kind == GRANT_KIND_USB_HID) {
        return run_hid_poll(0);
    }
    if let Some(usb) = grants
        .iter()
        .find(|g| g.kind == GRANT_KIND_USB_INTERFACE)
        .copied()
    {
        return run_usb_autostart(usb);
    }
    if grants.iter().any(|g| g.kind == GRANT_KIND_PCI_MMIO)
        && grants.iter().any(|g| g.kind == GRANT_KIND_PCI_DMA)
        && grants.iter().any(|g| g.kind == GRANT_KIND_PCI_IRQ)
    {
        return run_pci_edu_irq();
    }
    if grants.iter().any(|g| g.kind == GRANT_KIND_PCI_MMIO)
        && grants.iter().any(|g| g.kind == GRANT_KIND_PCI_DMA)
    {
        return run_pci_edu(false);
    }
    eprintln!("no supported grant for autostart");
    50
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
unsafe extern "C" fn _start(version: u64) -> ! {
    if version != sys::WORKER_ABI_VERSION {
        sys::exit(2);
    }
    unsafe { mem::init() };
    pal::enable_headless();

    let mut mode_buf = [0u8; 256];
    let mut arg2_buf = [0u8; 64];
    let mode = sys::argv_str(1, &mut mode_buf).unwrap_or("autostart");
    let code = match mode {
        "autostart" => run_autostart(),
        "service" => run_service(),
        "service_denied_trial" => run_service_denied_trial(),
        "sim_probe" => {
            let round = sys::argv_str(2, &mut arg2_buf)
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(0);
            run_sim_probe(round)
        }
        "invalid_1000" => run_invalid_1000(),
        "invalid_1000_full" => run_invalid_1000_full(),
        "hid_poll" => {
            let min = sys::argv_str(2, &mut arg2_buf)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            run_hid_poll(min)
        }
        "usb_control_only" => run_usb_control_only(),
        "usb_serial" => run_usb_serial(),
        "usb_poll_spin" => run_usb_poll_spin(),
        "pci_edu" => run_pci_edu(false),
        "pci_edu_ro" => run_pci_edu_ro(),
        "pci_edu_oob" => run_pci_edu(true),
        "pci_edu_irq_only" => run_pci_edu_irq_only(false),
        "pci_edu_irq_rogue_dma" => run_pci_edu_irq_only(true),
        "pci_edu_irq" => run_pci_edu_irq(),
        "pci_igb_probe" => run_pci_igb_probe_entry(),
        "pci_vblk_probe" => run_pci_vblk_probe_entry(),
        "pci_vgpu_probe" => run_pci_vgpu_probe_entry(),
        "pci_edu_spin" => run_pci_edu_spin(),
        "pci_edu_dma_spin" => run_pci_edu_dma_spin(),
        "fault_crash" => {
            let _ = load_grants();
            unsafe {
                asm!("ud2", options(noreturn));
            }
        }
        "spin" => {
            let mut acc = 0u64;
            loop {
                acc = acc.wrapping_add(1);
                core::hint::black_box(acc);
            }
        }
        "noop" => 0,
        _ => 3,
    };
    sys::exit(code);
}
