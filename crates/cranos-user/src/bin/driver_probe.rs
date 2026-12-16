//! Isolated Ring-3 reference driver exercising the Track F Stage 4 capability-based driver SDK
//! (`SYS_DRV_OP` mediation, 1,000-request invalid-access audit, fault detection/recovery, crash
//! isolation, mediated USB HID report polling, and reboot autostart).
#![no_main]
#[path = "../mem.rs"]
mod mem;
#[path = "../pal.rs"]
mod pal;
#[path = "../worker_abi.rs"]
mod sys;

use core::arch::asm;

use cranos_runtime::driver_sdk::{
    DRV_OP_DMA_REQUEST, DRV_OP_HID_POLL, DRV_OP_INFO, DRV_OP_IRQ_POLL, DRV_OP_REG_READ,
    DRV_OP_REG_WRITE, GRANT_INFO_WIRE_LEN, GRANT_KIND_SIM, GRANT_KIND_USB_HID, GrantHandle,
    GrantInfoEntry, HID_REPORT_WIRE_LEN, HidReport, MAX_DRIVER_GRANTS, SIM_CMD_XOR_MASK,
    SIM_CTRL_ARM_IRQ, SIM_REG_CMD, SIM_REG_CTRL, SIM_REG_DATA0, SIM_REG_STATUS, SIM_REG_VENDOR,
    SIM_STATUS_IRQ_PENDING, SIM_STATUS_READY, SIM_VENDOR_ID,
};

fn read_arg(index: usize) -> Option<String> {
    let mut buf = [0u8; 256];
    let n = sys::argv(index, &mut buf);
    if n < 0 {
        return None;
    }
    String::from_utf8(buf[..n as usize].to_vec()).ok()
}

fn load_grants() -> Result<Vec<GrantInfoEntry>, i32> {
    let mut buf = [0u8; GRANT_INFO_WIRE_LEN * MAX_DRIVER_GRANTS];
    let n = sys::drv_info(&mut buf);
    if n <= 0 || (n as usize) % GRANT_INFO_WIRE_LEN != 0 {
        eprintln!("drv_info failed: {n}");
        return Err(10);
    }
    let mut out = Vec::new();
    for chunk in buf[..n as usize].chunks_exact(GRANT_INFO_WIRE_LEN) {
        let Some(entry) = GrantInfoEntry::decode(chunk) else {
            eprintln!("bad GrantInfoEntry wire bytes");
            return Err(11);
        };
        out.push(entry);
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

    let mode = read_arg(1).unwrap_or_else(|| String::from("autostart"));
    let code = match mode.as_str() {
        "autostart" => run_autostart(),
        "sim_probe" => {
            let round = read_arg(2).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            run_sim_probe(round)
        }
        "invalid_1000" => run_invalid_1000(),
        "hid_poll" => {
            let min = read_arg(2)
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1);
            run_hid_poll(min)
        }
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
