#!/usr/bin/env python3
"""Verify scripted 10-task native driver/API closed-loop coverage strictly through CranOS's
structured 11-op development API (`/dev/llm_op`, `DevCaller::Llm`) and pinned native Ring-3
`rustc` + `cranos-ld` toolchain (`CRANBLD1`) — zero Linux VM, zero external compiler, zero
prebuilt `DRVPROBE.ELF` on the ESP.

Scope note: this harness supplies fixed Rust driver templates and fixed repair patches through
`/dev/llm_op` to prove the native compiler, diagnostics, policy enforcement, trial/install/rollback
state machine, tamper-evident `CRNDEV01` receipt chain, and Boot 2 cold-reboot persistence without
an external compiler or Linux guest. It does not invoke a live local LLM to author or repair code;
model-generated driver authoring remains unverified by this suite.

Task matrix (all 10 tasks run as `DevCaller::Llm` under user-authorized `AutonomyPolicy`, with
independent cryptographic SHA-256 chain recomputation across every kernel-issued `CRNDEV01` receipt):
  1. `t01-sim-probe`: SimDevice register/XOR/IRQ handshake (`hardware.inspect` -> `source.patch`
     -> `source.search` -> native `build.submit` -> 0-grant `test.run` -> `driver.trial` -> `driver.install`).
  2. `t02-sim-irq-multi`: Multi-command SimDevice checksum + 3 consecutive IRQ arm/poll cycles.
  3. `t03-compile-repair`: Intentional Rust compile error (`E0425`) -> failed native `build.submit`
     receipt + compiler diagnostics -> `source.patch(parent_id)` repair -> rebuild -> trial -> install.
  4. `t04-trial-repair`: Compiles cleanly but fails `driver.trial` (install rejected fail-closed) ->
     `source.patch(parent_id)` repair -> rebuild -> passing `driver.trial` -> `driver.install`.
  5. `t05-cap-audit`: Least-privilege boundary audit driver verifying invalid handle/offset/DMA ops
     return `EACCES`/`EINVAL` without crashing, then completing authorized hardware handshake.
  6. `t06-sim-service`: Long-lived persistent Ring-3 driver service daemon (`launch_mode="service"`,
     `device_id=1`, native `DRV_OP_SVC_POLL_REQ`/`DRV_OP_SVC_REPLY`), serving live IPC (`ping` +
     `xor`) in Boot 1 AND auto-starting persistently on Boot 2 without toolchain or LLM.
  7. `t07-upgrade-rollback`: Multi-revision upgrade (`rev 1 -> rev 2` via `source.patch(parent_id)`
     with distinct chained trial->install parent receipt IDs) followed by `rollback(target="driver")`
     restoring `rev 1` cleanly.
  8. `t08-usb-hid`: Discovers live xHCI `usb-tablet` (`0627:0001`), natively compiles Ring-3 USB HID
     driver (`GRANT_KIND_USB_HID`, `DRV_OP_HID_POLL`), trials on xHCI hardware, installs persistently.
  9. `t09-usb-serial-ftdi`: Discovers live xHCI mediated `usb-serial` (`0403:6001`), natively
     compiles Ring-3 FTDI driver (`DRV_OP_USB_DESC`/`CONTROL`/`BULK_OUT`/`BULK_IN`), echoes live
     bytes over an in-process Unix socket during Boot 1 trial AND again on Boot 2 cold reboot!
 10. `t10-pci-iommu-dma`: Enforces PCI policy boundary (`403` while `allow_llm_pci_driver_install`
     is false), then under explicit user authorization natively compiles a Ring-3 PCI `edu`
     (`1234:11e8`) 4 KiB hardware IOMMU DMA + physical MSI + HPA-masking driver, installs
     persistently, and auto-verifies on Boot 2 cold reboot without toolchain or LLM.

Boot 2 (cold reboot on Boot 1's ESP with NO compiler volume, NO Linux disk, NO LLM):
- Proves the `CRNDEV01` receipt ledger and `AutonomyPolicy` restore intact with exact `chain_head_hash`.
- Proves ALL 9 installed one-shot natively compiled drivers (`t01..t05`, `t07` rev 1 after rollback,
  `t08` USB HID, `t09` USB Serial FTDI with live socket echo, `t10` PCI IOMMU DMA+MSI) pass
  automatic boot verification with `active_grants_after=0 leaked=0`.
- Proves `t06-sim-service` auto-starts persistently without LLM and serves live IPC (`ping` + `xor`).
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_dev_loop_boot import (
    verify_receipt_chain,
    wait_dev_build,
    wait_dev_test,
    wait_scan,
)
from test_driver_boot import UsbSerialEchoServer
from test_driver_service_boot import service_call_and_wait, wait_service_state
from test_igb_nic_boot import find_pci_bdf
from test_iommu_boot import amd_iommu_device_arg, get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
PCI_EDU_SLOT = 7
FTDI_ECHO_PAYLOAD = b"CRANOS-AUTO-T09-FTDI-OK\n"

# ---------------------------------------------------------------------------
# 10 distinct standalone #![no_std] Rust driver sources compiled natively
# inside CranOS via `bin/rustc` + `bin/ld` (zero external compiler).
# ---------------------------------------------------------------------------

T01_SIM_PROBE_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const OP_REG_WRITE: u64 = 3;
const OP_IRQ_POLL: u64 = 4;
const SIM_VENDOR_ID: i64 = 0x4352_5349;
const SIM_CTRL_ARM_IRQ: u64 = 2;
const SIM_CMD_XOR: u32 = 0xA5A5_5A5A;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut arg = [0u8; 32];
    if sys::argv(1, &mut arg) == 8 && &arg[..8] == b"selftest" {
        let _ = sys::write(1, b"T01_SELFTEST_OK\n");
        return 0;
    }
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 10; }
    let mut handle = 0u64;
    for c in info[..n as usize].chunks_exact(24) {
        if c[8] == 1 { handle = u64::from_le_bytes(c[0..8].try_into().unwrap()); break; }
    }
    if handle == 0 { return 11; }
    if drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID { return 12; }
    if drv(handle, OP_REG_WRITE, 2, SIM_CTRL_ARM_IRQ) != 0 { return 13; }
    let cmd = 0x1122_3344u32;
    if drv(handle, OP_REG_WRITE, 3, u64::from(cmd)) != 0 { return 14; }
    if drv(handle, OP_REG_READ, 4, 0) != i64::from(cmd ^ SIM_CMD_XOR) { return 15; }
    if drv(handle, OP_IRQ_POLL, 0, 0) != 1 || drv(handle, OP_IRQ_POLL, 0, 0) != 0 { return 16; }
    let _ = sys::write(1, b"T01_SIM_PROBE_OK\n");
    0
}
"""

T02_SIM_IRQ_MULTI_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const OP_REG_WRITE: u64 = 3;
const OP_IRQ_POLL: u64 = 4;
const SIM_VENDOR_ID: i64 = 0x4352_5349;
const SIM_CTRL_ARM_IRQ: u64 = 2;
const SIM_CMD_XOR: u32 = 0xA5A5_5A5A;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 20; }
    let mut handle = 0u64;
    for c in info[..n as usize].chunks_exact(24) {
        if c[8] == 1 { handle = u64::from_le_bytes(c[0..8].try_into().unwrap()); break; }
    }
    if handle == 0 || drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID { return 21; }
    let cmds = [0xCAFE_0001u32, 0xDEAD_BEEF, 0x1357_9BDF];
    let mut total_irqs = 0i64;
    for cmd in cmds {
        if drv(handle, OP_REG_WRITE, 2, SIM_CTRL_ARM_IRQ) != 0 { return 22; }
        if drv(handle, OP_REG_WRITE, 3, u64::from(cmd)) != 0 { return 23; }
        if drv(handle, OP_REG_READ, 4, 0) != i64::from(cmd ^ SIM_CMD_XOR) { return 24; }
        let irq = drv(handle, OP_IRQ_POLL, 0, 0);
        if irq != 1 { return 25; }
        total_irqs += irq;
    }
    if total_irqs != 3 || drv(handle, OP_IRQ_POLL, 0, 0) != 0 { return 26; }
    let _ = sys::write(1, b"T02_SIM_IRQ_MULTI_OK\n");
    0
}
"""

T03_COMPILE_BROKEN_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let _ = UNDEFINED_HARDWARE_REGISTER_SYMBOL;
    0
}
"""

T03_COMPILE_FIXED_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const SIM_VENDOR_ID: i64 = 0x4352_5349;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 30; }
    let handle = u64::from_le_bytes(info[0..8].try_into().unwrap());
    if drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID { return 31; }
    let _ = sys::write(1, b"T03_COMPILE_REPAIRED_OK\n");
    0
}
"""

T04_TRIAL_BROKEN_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let _ = sys::write(2, b"T04_BAD_REGISTER_EXPECTATION\n");
    42
}
"""

T04_TRIAL_FIXED_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const OP_REG_WRITE: u64 = 3;
const SIM_VENDOR_ID: i64 = 0x4352_5349;
const SIM_CMD_XOR: u32 = 0xA5A5_5A5A;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 40; }
    let handle = u64::from_le_bytes(info[0..8].try_into().unwrap());
    if drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID { return 41; }
    let v = 0x4444_0004u32;
    if drv(handle, OP_REG_WRITE, 3, u64::from(v)) != 0 { return 42; }
    if drv(handle, OP_REG_READ, 4, 0) != i64::from(v ^ SIM_CMD_XOR) { return 43; }
    let _ = sys::write(1, b"T04_TRIAL_REPAIRED_OK\n");
    0
}
"""

T05_CAP_AUDIT_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const OP_DMA_REQ: u64 = 5;
const OP_PCI_CFG_READ: u64 = 19;
const SIM_VENDOR_ID: i64 = 0x4352_5349;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 50; }
    let handle = u64::from_le_bytes(info[0..8].try_into().unwrap());
    // Probe unauthorized handles, out-of-range registers, ungranted DMA, and PCI cfg on Sim grant:
    // kernel must deny every single one with a negative errno without faulting the process.
    if drv(0xDEAD_BEEF, OP_REG_READ, 0, 0) >= 0 { return 51; }
    if drv(handle, OP_REG_READ, 99, 0) >= 0 { return 52; }
    if drv(handle, OP_DMA_REQ, 0x1000, 4096) >= 0 { return 53; }
    if drv(handle, OP_PCI_CFG_READ, 0, 0) >= 0 { return 54; }
    if drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID { return 55; }
    let _ = sys::write(1, b"T05_CAP_AUDIT_OK\n");
    0
}
"""

T06_SIM_SERVICE_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const EAGAIN: i64 = -11;
const EACCES: i64 = -13;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const OP_REG_WRITE: u64 = 3;
const OP_SVC_POLL_REQ: u64 = 17;
const OP_SVC_REPLY: u64 = 18;
const SIM_VENDOR_ID: i64 = 0x4352_5349;
const SIM_CMD_XOR: u32 = 0xA5A5_5A5A;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

fn send_reply(req_id: u64, status: i32, payload: &[u8]) -> bool {
    let mut frame = [0u8; 16 + 64];
    if payload.len() > 64 { return false; }
    frame[0..8].copy_from_slice(&req_id.to_le_bytes());
    frame[8..12].copy_from_slice(&status.to_le_bytes());
    frame[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    frame[16..16 + payload.len()].copy_from_slice(payload);
    drv(0, OP_SVC_REPLY, frame.as_ptr() as u64, (16 + payload.len()) as u64) == 0
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut arg = [0u8; 32];
    let alen = sys::argv(1, &mut arg);
    if alen == 8 && &arg[..8] == b"selftest" {
        let _ = sys::write(1, b"T06_SELFTEST_OK\n");
        return 0;
    }
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 60; }
    let mut handle = 0u64;
    for c in info[..n as usize].chunks_exact(24) {
        if c[8] == 1 { handle = u64::from_le_bytes(c[0..8].try_into().unwrap()); break; }
    }
    if handle == 0 || drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID { return 61; }

    if !(alen == 7 && &arg[..7] == b"service") {
        // One-shot trial: verify service IPC is refused in one-shot context and hardware works.
        let mut probe_buf = [0u8; 32];
        if drv(0, OP_SVC_POLL_REQ, probe_buf.as_mut_ptr() as u64, probe_buf.len() as u64) != EACCES {
            return 62;
        }
        let v = 0x0606_0606u32;
        if drv(handle, OP_REG_WRITE, 3, u64::from(v)) != 0 { return 63; }
        if drv(handle, OP_REG_READ, 4, 0) != i64::from(v ^ SIM_CMD_XOR) { return 64; }
        let _ = sys::write(1, b"T06_SVC_TRIAL_OK\n");
        return 0;
    }

    // Persistent Ring-3 service daemon loop (`argv[1] == "service"`).
    let mut buf = [0u8; 16 + 128];
    loop {
        let got = drv(0, OP_SVC_POLL_REQ, buf.as_mut_ptr() as u64, buf.len() as u64);
        if got == EAGAIN {
            core::hint::spin_loop();
            continue;
        }
        if got < 16 { return 65; }
        let req_id = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let plen = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        if 16 + plen != got as usize { return 66; }
        let payload = &buf[16..16 + plen];
        if payload == b"ping" {
            if !send_reply(req_id, 0, b"T06_SVC_PONG") { return 67; }
        } else if payload == b"xor" {
            let v = 0x1234_5678u32;
            if drv(handle, OP_REG_WRITE, 3, u64::from(v)) != 0 { return 68; }
            let ok = drv(handle, OP_REG_READ, 4, 0) == i64::from(v ^ SIM_CMD_XOR);
            let msg: &[u8] = if ok { b"T06_XOR_OK" } else { b"T06_XOR_BAD" };
            if !send_reply(req_id, if ok { 0 } else { -1 }, msg) { return 69; }
        } else if !send_reply(req_id, -1, b"T06_UNKNOWN") {
            return 70;
        }
    }
}
"""

T07_REV1_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const SIM_VENDOR_ID: i64 = 0x4352_5349;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 70; }
    let handle = u64::from_le_bytes(info[0..8].try_into().unwrap());
    if drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID { return 71; }
    let _ = sys::write(1, b"T07_REV1_OK\n");
    0
}
"""

T07_REV2_RS = T07_REV1_RS.replace("T07_REV1_OK", "T07_REV2_OK")

T08_USB_HID_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const EACCES: i64 = -13;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const OP_HID_POLL: u64 = 6;
const HID_WIRE_LEN: usize = 22;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 80; }
    let mut handle = 0u64;
    let mut vid = 0u16;
    let mut pid = 0u16;
    for c in info[..n as usize].chunks_exact(24) {
        if c[8] == 2 {
            handle = u64::from_le_bytes(c[0..8].try_into().unwrap());
            vid = u16::from_le_bytes([c[10], c[11]]);
            pid = u16::from_le_bytes([c[12], c[13]]);
            break;
        }
    }
    if handle == 0 || vid != 0x0627 || pid != 0x0001 { return 81; }
    // Cross-capability check: UsbHid grant cannot read SimDevice registers.
    if drv(handle, OP_REG_READ, 0, 0) != EACCES { return 83; }
    // Verify mediated HID poll returns 0 (idle) or a full 22-byte wire report.
    let mut pkt = [0u8; HID_WIRE_LEN];
    let rc = drv(handle, OP_HID_POLL, pkt.as_mut_ptr() as u64, pkt.len() as u64);
    if rc != 0 && rc != HID_WIRE_LEN as i64 { return 82; }
    let _ = sys::write(1, b"T08_USB_HID_OK vid=0627 pid=0001\n");
    0
}
"""

T09_USB_SERIAL_FTDI_RS = r"""#![no_std]
#![no_main]
extern crate alloc;
extern crate cranos_hosted;

use alloc::vec::Vec;
use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const EAGAIN: i64 = -11;
const OP_INFO: u64 = 1;
const OP_USB_DESC: u64 = 7;
const OP_USB_CTRL: u64 = 8;
const OP_USB_BULK_OUT: u64 = 9;
const OP_USB_BULK_IN: u64 = 10;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

fn ctrl(h: u64, bm: u8, req: u8, val: u16, idx: u16) -> i64 {
    let mut b = [0u8; 16];
    b[0] = bm;
    b[1] = req;
    b[2..4].copy_from_slice(&val.to_le_bytes());
    b[4..6].copy_from_slice(&idx.to_le_bytes());
    b[8..12].copy_from_slice(&25u32.to_le_bytes());
    drv(h, OP_USB_CTRL, b.as_mut_ptr() as u64, b.len() as u64)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 90; }
    let mut handle = 0u64;
    for c in info[..n as usize].chunks_exact(24) {
        if c[8] == 5 { handle = u64::from_le_bytes(c[0..8].try_into().unwrap()); break; }
    }
    if handle == 0 { return 91; }
    let mut desc = [0u8; 12 + 16 * 6];
    let dn = drv(handle, OP_USB_DESC, desc.as_mut_ptr() as u64, desc.len() as u64);
    if dn < 12 { return 92; }
    let vid = u16::from_le_bytes([desc[0], desc[1]]);
    let pid = u16::from_le_bytes([desc[2], desc[3]]);
    let ep_cnt = usize::from(desc[10]);
    if vid != 0x0403 || pid != 0x6001 { return 93; }
    let (mut in_ep, mut out_ep) = (0u8, 0u8);
    for i in 0..ep_cnt {
        let base = 12 + i * 6;
        if base + 6 > dn as usize { break; }
        let addr = desc[base];
        let attrs = desc[base + 1];
        if (attrs & 0x03) == 2 {
            if (addr & 0x80) != 0 { in_ep = addr; } else { out_ep = addr; }
        }
    }
    if in_ep == 0 || out_ep == 0 { return 94; }
    // FTDI reset + 115200 baud + 8N1 + DTR/RTS
    if ctrl(handle, 0x40, 0, 0, 0) < 0 || ctrl(handle, 0x40, 3, 0x001A, 0) < 0
        || ctrl(handle, 0x40, 4, 0x0008, 0) < 0 || ctrl(handle, 0x40, 1, 0x0303, 0) < 0
    {
        return 95;
    }
    let payload = b"CRANOS-AUTO-T09-FTDI-OK\n";
    let mut out_buf = [0u8; 8 + 64];
    out_buf[0] = out_ep;
    out_buf[4..8].copy_from_slice(&50u32.to_le_bytes());
    out_buf[8..8 + payload.len()].copy_from_slice(payload);
    if drv(handle, OP_USB_BULK_OUT, out_buf.as_ptr() as u64, (8 + payload.len()) as u64)
        != payload.len() as i64
    {
        return 96;
    }
    let mut got = Vec::new();
    let start = sys::clock_nanos();
    while got.len() < payload.len() && sys::clock_nanos().wrapping_sub(start) < 2_000_000_000 {
        let mut in_buf = [0u8; 8 + 64];
        in_buf[0] = in_ep;
        in_buf[4..8].copy_from_slice(&25u32.to_le_bytes());
        let r = drv(handle, OP_USB_BULK_IN, in_buf.as_mut_ptr() as u64, in_buf.len() as u64);
        if r == EAGAIN || r == 0 { continue; }
        if r < 2 { return 97; }
        if r > 2 {
            got.extend_from_slice(&in_buf[10..8 + r as usize]);
        }
    }
    if got.as_slice() != payload { return 98; }
    let _ = sys::write(1, b"T09_USB_SERIAL_FTDI_OK\n");
    0
}
"""

T10_PCI_IOMMU_DMA_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const EACCES: i64 = -13;
const OP_INFO: u64 = 1;
const OP_IRQ_POLL: u64 = 4;
const OP_PCI_MMIO_RD: u64 = 12;
const OP_PCI_MMIO_WR: u64 = 13;
const OP_PCI_DMA_INFO: u64 = 14;
const OP_PCI_DMA_WR: u64 = 15;
const OP_PCI_DMA_RD: u64 = 16;
const OP_PCI_CFG_READ: u64 = 19;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

fn mmio_rd(h: u64, off: u32, w: u8) -> Result<u64, i32> {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&off.to_le_bytes());
    b[4] = w;
    if drv(h, OP_PCI_MMIO_RD, b.as_mut_ptr() as u64, 16) != 0 { return Err(100); }
    Ok(u64::from_le_bytes(b[8..16].try_into().unwrap()))
}

fn mmio_wr(h: u64, off: u32, w: u8, val: u64) -> Result<(), i32> {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&off.to_le_bytes());
    b[4] = w;
    b[8..16].copy_from_slice(&val.to_le_bytes());
    if drv(h, OP_PCI_MMIO_WR, b.as_ptr() as u64, 16) != 0 { return Err(101); }
    Ok(())
}

fn wait_dma_irq(h_mmio: u64, h_irq: u64) -> Result<u64, i32> {
    let mut irqs = 0u64;
    let start = sys::clock_nanos();
    while sys::clock_nanos().wrapping_sub(start) < 2_000_000_000 {
        let n = drv(h_irq, OP_IRQ_POLL, 0, 0);
        if n > 0 { irqs += n as u64; }
        if (mmio_rd(h_mmio, 0x98, 8)? & 1) == 0 && irqs > 0 {
            let st = mmio_rd(h_mmio, 0x24, 4)? as u32;
            if st != 0 { mmio_wr(h_mmio, 0x64, 4, u64::from(st))?; }
            return Ok(irqs);
        }
        core::hint::spin_loop();
    }
    Err(102)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 { return 103; }
    let (mut h_mmio, mut h_dma, mut h_irq) = (0u64, 0u64, 0u64);
    for c in info[..n as usize].chunks_exact(24) {
        let h = u64::from_le_bytes(c[0..8].try_into().unwrap());
        match c[8] { 6 => h_mmio = h, 3 => h_dma = h, 7 => h_irq = h, _ => {} }
    }
    if h_mmio == 0 || h_dma == 0 || h_irq == 0 { return 104; }
    // Verify kernel exposes safe vendor/device ID and blocks BAR HPA leakage in PCI config space.
    if drv(h_mmio, OP_PCI_CFG_READ, 0x00, 0) != 0x11E8_1234 { return 105; }
    if drv(h_mmio, OP_PCI_CFG_READ, 0x10, 0) != EACCES { return 114; }
    let Ok(id) = mmio_rd(h_mmio, 0x00, 4) else { return 106; };
    if (id & 0xFF) != 0xED { return 107; }
    let mut dinfo = [0u8; 24];
    if drv(h_dma, OP_PCI_DMA_INFO, dinfo.as_mut_ptr() as u64, 24) != 24 { return 108; }
    let iova = u64::from_le_bytes(dinfo[0..8].try_into().unwrap());

    let mut wr = [0u8; 8 + 64];
    wr[4..8].copy_from_slice(&64u32.to_le_bytes());
    for i in 0..64usize { wr[8 + i] = (i as u8).wrapping_mul(17).wrapping_add(0x31); }
    if drv(h_dma, OP_PCI_DMA_WR, wr.as_ptr() as u64, wr.len() as u64) != 64 { return 109; }
    if mmio_wr(h_mmio, 0x80, 8, iova).is_err()
        || mmio_wr(h_mmio, 0x88, 8, 0x4_0000).is_err()
        || mmio_wr(h_mmio, 0x90, 8, 64).is_err()
        || mmio_wr(h_mmio, 0x98, 8, 0x05).is_err()
        || wait_dma_irq(h_mmio, h_irq).is_err()
    {
        return 110;
    }
    if mmio_wr(h_mmio, 0x80, 8, 0x4_0000).is_err()
        || mmio_wr(h_mmio, 0x88, 8, iova + 64).is_err()
        || mmio_wr(h_mmio, 0x90, 8, 64).is_err()
        || mmio_wr(h_mmio, 0x98, 8, 0x07).is_err()
        || wait_dma_irq(h_mmio, h_irq).is_err()
    {
        return 111;
    }
    let mut rd = [0u8; 8 + 64];
    rd[0..4].copy_from_slice(&64u32.to_le_bytes());
    rd[4..8].copy_from_slice(&64u32.to_le_bytes());
    if drv(h_dma, OP_PCI_DMA_RD, rd.as_mut_ptr() as u64, rd.len() as u64) != 64 { return 112; }
    if rd[8..72] != wr[8..72] { return 113; }
    let _ = sys::write(1, b"T10_PCI_IOMMU_DMA_OK\n");
    0
}
"""


def patch_and_build(
    client: CranosClient,
    src: str,
    *,
    parent_id: int | None = None,
    expect_ok: bool = True,
) -> tuple[dict, dict]:
    payload: dict = {"op": "source.patch", "files": {"src/main.rs": src}}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    snap = post_json(client, "/dev/llm_op", payload)
    assert snap["ok"] and snap["snapshot_id"] >= 1 and len(snap["source_sha256"]) == 64, snap
    sub = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "build.submit",
            "snapshot_id": snap["snapshot_id"],
            "source_sha256": snap["source_sha256"],
        },
    )
    assert sub["ok"] and sub["backend"] == "native_process", sub
    res = wait_dev_build(client, sub["build_id"], timeout_s=180.0)
    assert res["source_sha256"] == snap["source_sha256"], res
    assert res["receipt_id"] is not None and res["allocated_bytes"] == 0, res
    if expect_ok:
        assert res["ok"] and res["artifact_name"] == "app.elf" and res["artifact_sha256"], res
    else:
        assert not res["ok"], res
    return snap, res


def trial_and_install(
    client: CranosClient,
    *,
    name: str,
    revision: int,
    build_res: dict,
    device: dict,
    capabilities: list[dict],
    expect_stdout: str,
    launch_mode: str = "one_shot",
    dma_budget_bytes: int = 0,
    install: bool = True,
    expect_install_status: int = 200,
) -> tuple[dict, dict | None]:
    trial_req: dict = {
        "op": "driver.trial",
        "name": name,
        "revision": revision,
        "launch_mode": launch_mode,
        "build_id": build_res["build_id"],
        "artifact": "app.elf",
        "source_sha256": build_res["source_sha256"],
        "device": device,
        "capabilities": capabilities,
        "args": [name, "trial"],
    }
    if dma_budget_bytes:
        trial_req["dma_budget_bytes"] = dma_budget_bytes
    t_sub = post_json(client, "/dev/llm_op", trial_req)
    t_res = wait_driver_job(client, t_sub["id"], timeout_s=30.0)
    assert (
        t_res["ok"]
        and t_res["passed"]
        and t_res["exit_code"] == 0
        and t_res["active_grants_after"] == 0
        and t_res["leaked_bytes"] == 0
        and expect_stdout in t_res["stdout"]
    ), (name, t_res)
    if not install:
        return t_res, None
    inst = post_json(
        client,
        "/dev/llm_op",
        {"op": "driver.install", "name": name, "revision": revision},
        expected=expect_install_status,
    )
    if expect_install_status == 200:
        assert inst["ok"] and inst.get("receipt_id"), (name, inst)
    else:
        assert not inst["ok"], (name, inst)
    return t_res, inst


def verify_task_receipts(
    recs_payload: dict,
    *,
    patch_build_links: list[tuple[dict, dict]],
    install_links: list[tuple[str, int, dict]],
    failed_build_id: int,
    rollback_receipt_id: int,
) -> None:
    """Verify 56 fresh consecutive LLM receipts and full cryptographic provenance across all 10 tasks."""
    receipts = recs_payload["receipts"]
    assert recs_payload["chain_anchor_id"] == 0, recs_payload
    assert len(receipts) == 56, len(receipts)
    assert [r["id"] for r in receipts] == list(range(1, 57)), [r["id"] for r in receipts]
    assert all(r["caller"] == "llm" for r in receipts), receipts
    by_id = {r["id"]: r for r in receipts}

    # Zero Linux VM builds anywhere in the receipt log.
    for r in receipts:
        assert "linux_guest" not in (r.get("detail") or "").lower(), r

    # Every source.patch -> build.submit pair must match receipt IDs, parent links, and digests.
    for snap, build_res in patch_build_links:
        r_patch = by_id[snap["receipt_id"]]
        assert (
            r_patch["op"] == "source.patch"
            and r_patch["ok"] is True
            and r_patch["policy_denied"] is False
            and r_patch["artifact_sha256"] == snap["source_sha256"]
        ), (snap, r_patch)
        r_build = by_id[build_res["receipt_id"]]
        assert (
            r_build["op"] == "build.submit"
            and r_build["ok"] is build_res["ok"]
            and r_build["policy_denied"] is False
            and r_build["input_sha256"] == snap["source_sha256"]
            and r_build["artifact_sha256"] == build_res["artifact_sha256"]
            and r_build["parent_receipt_id"] == snap["receipt_id"]
        ), (snap, build_res, r_build)

    # Task 3: failed native compile receipt recorded cleanly (not policy-denied).
    r_b3 = by_id[failed_build_id]
    assert (
        r_b3["op"] == "build.submit"
        and r_b3["ok"] is False
        and r_b3["policy_denied"] is False
    ), r_b3

    # Task 4: failed trial receipt + fail-closed rejected install receipt.
    assert any(
        r["op"] == "driver.trial"
        and r["subject"] == "t04-trial-repair"
        and r["ok"] is False
        and r["policy_denied"] is False
        for r in receipts
    ), receipts
    assert any(
        r["op"] == "driver.install"
        and r["subject"] == "t04-trial-repair"
        and r["ok"] is False
        and r["policy_denied"] is False
        for r in receipts
    ), receipts

    # Task 7: rollback receipt for t07-upgrade-rollback.
    r_rb7 = by_id[rollback_receipt_id]
    assert (
        r_rb7["op"] == "rollback"
        and r_rb7["caller"] == "llm"
        and r_rb7["subject"] == "t07-upgrade-rollback"
        and r_rb7["ok"] is True
    ), r_rb7

    # Task 10: 403 PCI autonomy policy denial receipt before user authorization.
    assert any(
        r["op"] == "driver.install"
        and r["subject"] == "t10-pci-iommu-dma"
        and r["ok"] is False
        and r["policy_denied"] is True
        for r in receipts
    ), receipts

    # Every passing install must chain driver.install -> driver.trial -> build.submit with exact digests.
    for name, inst_id, build_res in install_links:
        r_inst = by_id[inst_id]
        assert (
            r_inst["op"] == "driver.install"
            and r_inst["caller"] == "llm"
            and r_inst["subject"] == name
            and r_inst["ok"] is True
            and r_inst["policy_denied"] is False
            and r_inst["artifact_sha256"] == build_res["artifact_sha256"]
            and r_inst["input_sha256"] == build_res["source_sha256"]
            and r_inst["parent_receipt_id"] is not None
        ), (name, r_inst)
        r_trial = by_id[r_inst["parent_receipt_id"]]
        assert (
            r_trial["op"] == "driver.trial"
            and r_trial["caller"] == "llm"
            and r_trial["subject"] == name
            and r_trial["ok"] is True
            and r_trial["artifact_sha256"] == build_res["artifact_sha256"]
            and r_trial["input_sha256"] == build_res["source_sha256"]
            and r_trial["parent_receipt_id"] == build_res["receipt_id"]
        ), (name, r_trial)
        r_build = by_id[r_trial["parent_receipt_id"]]
        assert (
            r_build["op"] == "build.submit"
            and r_build["caller"] == "llm"
            and r_build["ok"] is True
            and r_build["artifact_sha256"] == build_res["artifact_sha256"]
            and r_build["input_sha256"] == build_res["source_sha256"]
        ), (name, r_build)


def exercise_boot1(
    port: int,
    toolchain_info: tuple[str, str],
    scan_only: bool,
    state: dict,
    label: str,
    echo_srv: UsbSerialEchoServer,
):
    client = CranosClient("127.0.0.1", port)
    pin, commit = toolchain_info

    # Reject an untrusted pin first, then verify the caller-supplied trusted CRANBLD1 pin.
    bad_scan = post_json(client, "/build/toolchain/verify", {"sha256": "0" * 64, "commit": commit})
    st_bad = wait_scan(client, bad_scan["id"])
    assert st_bad["state"] == "failed", st_bad

    scan = post_json(client, "/build/toolchain/verify", {"sha256": pin, "commit": commit})
    st_scan = wait_scan(client, scan["id"])
    assert st_scan["state"] == "verified", st_scan

    # Verify hardware discovery via structured LLM `hardware.inspect` sees Sim, USB HID, USB Serial,
    # and PCI `edu` (1234:11e8) behind active hardware IOMMU.
    hw = post_json(client, "/dev/llm_op", {"op": "hardware.inspect"})
    assert hw["ok"] and hw["iommu_hw_present"] and hw["iommu_pci_isolatable"], hw
    assert any(u["id"] == "0627:0001" for u in hw["usb"]), hw
    assert any(u["id"] == "0403:6001" for u in hw["mediated_usb"]), hw
    edu_b, edu_d, edu_f, _ = find_pci_bdf(client, "1234:11e8")

    # Verify default policy denies LLM driver install fail-closed before user authorization.
    st0 = get_json(client, "/dev/status")
    assert st0["ok"] and st0["chain_valid"] and not st0["policy"]["allow_llm_driver_install"], st0

    if scan_only:
        sources = [
            T01_SIM_PROBE_RS,
            T02_SIM_IRQ_MULTI_RS,
            T03_COMPILE_FIXED_RS,
            T04_TRIAL_FIXED_RS,
            T05_CAP_AUDIT_RS,
            T06_SIM_SERVICE_RS,
            T07_REV1_RS,
            T08_USB_HID_RS,
            T09_USB_SERIAL_FTDI_RS,
            T10_PCI_IOMMU_DMA_RS,
        ]
        assert len({hashlib.sha256(s.encode()).hexdigest() for s in sources}) == 10
        print(f"PASS [{label}] Scan-only verified 10 distinct driver task specs + hardware discovery + pinned toolchain", flush=True)
        return

    assert st_scan["result"]["compiler_present"] and st_scan["result"]["linker_present"], st_scan

    # User authorizes routine non-PCI driver installs first (keeping PCI driver install FALSE so
    # Task 10 proves the PCI autonomy policy boundary!).
    pol1 = post_json(client, "/dev/policy", {"allow_llm_driver_install": True})
    assert pol1["ok"] and pol1["policy"]["allow_llm_driver_install"] is True, pol1
    assert pol1["policy"]["allow_llm_pci_driver_install"] is False, pol1

    sim1_dev = {"kind": "sim", "device_id": 1}
    sim1_caps = [
        {"kind": "sim_device", "device_id": 1},
        {"kind": "irq_notify", "device_id": 1},
    ]
    completed = []
    patch_build_links: list[tuple[dict, dict]] = []
    install_links: list[tuple[str, int, dict]] = []

    def build_step(src: str, *, parent_id: int | None = None, expect_ok: bool = True):
        snap, build_res = patch_and_build(client, src, parent_id=parent_id, expect_ok=expect_ok)
        patch_build_links.append((snap, build_res))
        return snap, build_res

    # --- Task 1: SimDevice register/XOR/IRQ handshake + source.search + 0-grant test.run ---
    s1, b1 = build_step(T01_SIM_PROBE_RS)
    srch = post_json(
        client,
        "/dev/llm_op",
        {"op": "source.search", "query": "T01_SIM_PROBE_OK", "snapshot_id": s1["snapshot_id"]},
    )
    assert srch["ok"] and len(srch["snapshot_hits"]) == 1, srch
    t1_sub = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "test.run",
            "build_id": b1["build_id"],
            "artifact": "app.elf",
            "artifact_sha256": b1["artifact_sha256"],
            "args": ["t01", "selftest"],
        },
    )
    t1_test = wait_dev_test(client, t1_sub["test_id"])
    assert t1_test["ok"] and "T01_SELFTEST_OK" in t1_test["stdout"], t1_test
    _, i1 = trial_and_install(
        client,
        name="t01-sim-probe",
        revision=1,
        build_res=b1,
        device=sim1_dev,
        capabilities=sim1_caps,
        expect_stdout="T01_SIM_PROBE_OK",
    )
    install_links.append(("t01-sim-probe", i1["receipt_id"], b1))
    completed.append("t01-sim-probe")
    print(f"PASS [{label}] Task 1/10 t01-sim-probe (native build + test.run + trial + install)", flush=True)

    # --- Task 2: SimDevice multi-command & 3-cycle IRQ edge driver ---
    _, b2 = build_step(T02_SIM_IRQ_MULTI_RS)
    assert b2["artifact_sha256"] != b1["artifact_sha256"]
    _, i2 = trial_and_install(
        client,
        name="t02-sim-irq-multi",
        revision=1,
        build_res=b2,
        device=sim1_dev,
        capabilities=sim1_caps,
        expect_stdout="T02_SIM_IRQ_MULTI_OK",
    )
    install_links.append(("t02-sim-irq-multi", i2["receipt_id"], b2))
    completed.append("t02-sim-irq-multi")
    print(f"PASS [{label}] Task 2/10 t02-sim-irq-multi (3-cycle IRQ + distinct native ELF)", flush=True)

    # --- Task 3: Compile-error repair loop (E0425 -> patch(parent_id) -> build -> install) ---
    s3_bad, b3_bad = build_step(T03_COMPILE_BROKEN_RS, expect_ok=False)
    b3_diag = f"{b3_bad.get('log') or ''}\n{b3_bad.get('error') or ''}"
    assert "E0425" in b3_diag and "UNDEFINED_HARDWARE_REGISTER_SYMBOL" in b3_diag, b3_bad
    _, b3_ok = build_step(T03_COMPILE_FIXED_RS, parent_id=s3_bad["snapshot_id"])
    _, i3 = trial_and_install(
        client,
        name="t03-compile-repair",
        revision=1,
        build_res=b3_ok,
        device=sim1_dev,
        capabilities=[{"kind": "sim_device", "device_id": 1}],
        expect_stdout="T03_COMPILE_REPAIRED_OK",
    )
    install_links.append(("t03-compile-repair", i3["receipt_id"], b3_ok))
    completed.append("t03-compile-repair")
    print(f"PASS [{label}] Task 3/10 t03-compile-repair (native E0425 caught -> patched -> installed)", flush=True)

    # --- Task 4: Failing-trial repair loop (bad trial -> install refused -> patch -> install) ---
    s4_bad, b4_bad = build_step(T04_TRIAL_BROKEN_RS)
    bad_t = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.trial",
            "name": "t04-trial-repair",
            "revision": 1,
            "build_id": b4_bad["build_id"],
            "artifact": "app.elf",
            "source_sha256": b4_bad["source_sha256"],
            "device": sim1_dev,
            "capabilities": [{"kind": "sim_device", "device_id": 1}],
            "args": ["t04", "trial"],
        },
    )
    bad_tr = wait_driver_job(client, bad_t["id"])
    assert not bad_tr["passed"] and bad_tr["exit_code"] == 42, bad_tr
    refused_inst = post_json(
        client,
        "/dev/llm_op",
        {"op": "driver.install", "name": "t04-trial-repair", "revision": 1},
        expected=422,
    )
    assert not refused_inst["ok"], refused_inst
    _, b4_ok = build_step(T04_TRIAL_FIXED_RS, parent_id=s4_bad["snapshot_id"])
    _, i4 = trial_and_install(
        client,
        name="t04-trial-repair",
        revision=1,
        build_res=b4_ok,
        device=sim1_dev,
        capabilities=[{"kind": "sim_device", "device_id": 1}],
        expect_stdout="T04_TRIAL_REPAIRED_OK",
    )
    install_links.append(("t04-trial-repair", i4["receipt_id"], b4_ok))
    completed.append("t04-trial-repair")
    print(f"PASS [{label}] Task 4/10 t04-trial-repair (failed trial blocked install -> repaired -> installed)", flush=True)

    # --- Task 5: Least-privilege capability boundary audit driver ---
    _, b5 = build_step(T05_CAP_AUDIT_RS)
    _, i5 = trial_and_install(
        client,
        name="t05-cap-audit",
        revision=1,
        build_res=b5,
        device=sim1_dev,
        capabilities=[{"kind": "sim_device", "device_id": 1}],
        expect_stdout="T05_CAP_AUDIT_OK",
    )
    install_links.append(("t05-cap-audit", i5["receipt_id"], b5))
    completed.append("t05-cap-audit")
    print(f"PASS [{label}] Task 5/10 t05-cap-audit (boundary probe + authorized op verified)", flush=True)

    # --- Task 6: Native persistent Ring-3 driver service daemon (`launch_mode="service"`, sim dev 1) ---
    _, b6 = build_step(T06_SIM_SERVICE_RS)
    t6_sub = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "test.run",
            "build_id": b6["build_id"],
            "artifact": "app.elf",
            "artifact_sha256": b6["artifact_sha256"],
            "args": ["t06", "selftest"],
        },
    )
    t6_test = wait_dev_test(client, t6_sub["test_id"])
    assert t6_test["ok"] and "T06_SELFTEST_OK" in t6_test["stdout"], t6_test
    _, i6 = trial_and_install(
        client,
        name="t06-sim-service",
        revision=1,
        build_res=b6,
        device=sim1_dev,
        capabilities=[{"kind": "sim_device", "device_id": 1}],
        expect_stdout="T06_SVC_TRIAL_OK",
        launch_mode="service",
    )
    install_links.append(("t06-sim-service", i6["receipt_id"], b6))
    start6 = post_json(client, "/drivers/service/start", {"name": "t06-sim-service"})
    assert start6["ok"], start6
    wait_service_state(client, "t06-sim-service", state="running")
    ping6 = service_call_and_wait(client, "t06-sim-service", "ping")
    assert ping6["ok"] and ping6["payload"] == "T06_SVC_PONG", ping6
    xor6 = service_call_and_wait(client, "t06-sim-service", "xor")
    assert xor6["ok"] and xor6["payload"] == "T06_XOR_OK", xor6
    stop6 = post_json(client, "/drivers/service/stop", {"name": "t06-sim-service"})
    assert (
        stop6["ok"]
        and stop6["was_running"]
        and stop6["active_grants_after"] == 0
        and stop6["leaked_bytes"] == 0
    ), stop6
    completed.append("t06-sim-service")
    print(f"PASS [{label}] Task 6/10 t06-sim-service (native Ring-3 persistent daemon live IPC + clean stop ok)", flush=True)

    # --- Task 7: Multi-revision upgrade (rev 1 -> rev 2) + rollback (rev 2 -> rev 1) ---
    s7_v1, b7_v1 = build_step(T07_REV1_RS)
    _, i7_v1 = trial_and_install(
        client,
        name="t07-upgrade-rollback",
        revision=1,
        build_res=b7_v1,
        device=sim1_dev,
        capabilities=[{"kind": "sim_device", "device_id": 1}],
        expect_stdout="T07_REV1_OK",
    )
    install_links.append(("t07-upgrade-rollback", i7_v1["receipt_id"], b7_v1))
    _, b7_v2 = build_step(T07_REV2_RS, parent_id=s7_v1["snapshot_id"])
    assert b7_v2["artifact_sha256"] != b7_v1["artifact_sha256"]
    _, i7_v2 = trial_and_install(
        client,
        name="t07-upgrade-rollback",
        revision=2,
        build_res=b7_v2,
        device=sim1_dev,
        capabilities=[{"kind": "sim_device", "device_id": 1}],
        expect_stdout="T07_REV2_OK",
    )
    install_links.append(("t07-upgrade-rollback", i7_v2["receipt_id"], b7_v2))
    # Confirm rev 2 actually became the active installed driver before rolling back to rev 1.
    drv7_pre = {d["name"]: d for d in get_json(client, "/drivers")["installed"]}
    assert (
        drv7_pre["t07-upgrade-rollback"]["revision"] == 2
        and drv7_pre["t07-upgrade-rollback"]["elf_sha256"] == b7_v2["artifact_sha256"]
    ), drv7_pre["t07-upgrade-rollback"]
    rb7 = post_json(
        client,
        "/dev/llm_op",
        {"op": "rollback", "target": "driver", "name": "t07-upgrade-rollback"},
    )
    assert rb7["ok"] and rb7.get("receipt_id"), rb7
    drv7_post = {d["name"]: d for d in get_json(client, "/drivers")["installed"]}
    assert (
        drv7_post["t07-upgrade-rollback"]["revision"] == 1
        and drv7_post["t07-upgrade-rollback"]["elf_sha256"] == b7_v1["artifact_sha256"]
    ), drv7_post["t07-upgrade-rollback"]
    completed.append("t07-upgrade-rollback")
    print(f"PASS [{label}] Task 7/10 t07-upgrade-rollback (native rev 1->2 upgrade + rollback to rev 1)", flush=True)

    # --- Task 8: Mediated USB HID peripheral driver (`0627:0001` behind xHCI) ---
    _, b8 = build_step(T08_USB_HID_RS)
    _, i8 = trial_and_install(
        client,
        name="t08-usb-hid",
        revision=1,
        build_res=b8,
        device={"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0},
        capabilities=[
            {"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0}
        ],
        expect_stdout="T08_USB_HID_OK",
    )
    install_links.append(("t08-usb-hid", i8["receipt_id"], b8))
    completed.append("t08-usb-hid")
    print(f"PASS [{label}] Task 8/10 t08-usb-hid (native xHCI USB HID 0627:0001 driver installed)", flush=True)

    # --- Task 9: Mediated USB Serial FTDI driver (`0403:6001` behind xHCI with live echo) ---
    before_echo = echo_srv.bytes_echoed
    _, b9 = build_step(T09_USB_SERIAL_FTDI_RS)
    _, i9 = trial_and_install(
        client,
        name="t09-usb-serial-ftdi",
        revision=1,
        build_res=b9,
        device={"kind": "usb_interface", "vendor_id": 0x0403, "product_id": 0x6001, "interface": 0},
        capabilities=[
            {
                "kind": "usb_interface",
                "vendor_id": 0x0403,
                "product_id": 0x6001,
                "interface": 0,
                "allow_control": True,
                "allow_bulk": True,
            }
        ],
        expect_stdout="T09_USB_SERIAL_FTDI_OK",
    )
    install_links.append(("t09-usb-serial-ftdi", i9["receipt_id"], b9))
    assert echo_srv.bytes_echoed >= before_echo + len(FTDI_ECHO_PAYLOAD), echo_srv.bytes_echoed
    completed.append("t09-usb-serial-ftdi")
    print(f"PASS [{label}] Task 9/10 t09-usb-serial-ftdi (native FTDI driver echoed live {len(FTDI_ECHO_PAYLOAD)} B)", flush=True)

    # --- Task 10: Policy-gated PCIe IOMMU DMA + physical MSI driver (`1234:11e8`) ---
    _, b10 = build_step(T10_PCI_IOMMU_DMA_RS)
    edu_dev = {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8}
    edu_caps = [
        {
            "kind": "pci_mmio",
            "bus": edu_b,
            "dev": edu_d,
            "func": edu_f,
            "bar_index": 0,
            "max_bytes": 0x1000,
            "allow_write": True,
        },
        {
            "kind": "pci_dma",
            "bus": edu_b,
            "dev": edu_d,
            "func": edu_f,
            "max_dma_bytes": 4096,
            "iommu_required": True,
        },
        {"kind": "pci_irq", "bus": edu_b, "dev": edu_d, "func": edu_f},
    ]
    # First: trial passes, but LLM PCI install MUST be rejected HTTP 403 while policy disallows PCI!
    trial_and_install(
        client,
        name="t10-pci-iommu-dma",
        revision=1,
        build_res=b10,
        device=edu_dev,
        capabilities=edu_caps,
        expect_stdout="T10_PCI_IOMMU_DMA_OK",
        dma_budget_bytes=4096,
        install=True,
        expect_install_status=403,
    )
    # User explicitly authorizes PCI driver installs via `/dev/policy`, then LLM installs succeeds!
    pol2 = post_json(client, "/dev/policy", {"allow_llm_pci_driver_install": True})
    assert pol2["ok"] and pol2["policy"]["allow_llm_pci_driver_install"] is True, pol2
    inst10 = post_json(
        client,
        "/dev/llm_op",
        {"op": "driver.install", "name": "t10-pci-iommu-dma", "revision": 1},
    )
    assert inst10["ok"] and inst10.get("receipt_id"), inst10
    install_links.append(("t10-pci-iommu-dma", inst10["receipt_id"], b10))
    completed.append("t10-pci-iommu-dma")
    print(f"PASS [{label}] Task 10/10 t10-pci-iommu-dma (403 PCI boundary + native 4 KiB IOMMU DMA+MSI installed)", flush=True)

    assert len(completed) == 10 and len(patch_build_links) == 13 and len(install_links) == 11, (
        completed,
        len(patch_build_links),
        len(install_links),
    )
    expected_hashes = {
        "t01-sim-probe": b1["artifact_sha256"],
        "t02-sim-irq-multi": b2["artifact_sha256"],
        "t03-compile-repair": b3_ok["artifact_sha256"],
        "t04-trial-repair": b4_ok["artifact_sha256"],
        "t05-cap-audit": b5["artifact_sha256"],
        "t06-sim-service": b6["artifact_sha256"],
        "t07-upgrade-rollback": b7_v1["artifact_sha256"],
        "t08-usb-hid": b8["artifact_sha256"],
        "t09-usb-serial-ftdi": b9["artifact_sha256"],
        "t10-pci-iommu-dma": b10["artifact_sha256"],
    }
    assert len(set(expected_hashes.values())) == 10, expected_hashes
    recs = get_json(client, "/dev/receipts")
    head = verify_receipt_chain(recs)
    verify_task_receipts(
        recs,
        patch_build_links=patch_build_links,
        install_links=install_links,
        failed_build_id=b3_bad["receipt_id"],
        rollback_receipt_id=rb7["receipt_id"],
    )
    state["boot1_head"] = head
    state["boot1_ftdi_bytes"] = echo_srv.bytes_echoed
    state["expected_elf_sha256"] = expected_hashes
    print(
        f"PASS [{label}] Boot 1 completed 10/10 scripted native driver/API tasks (10 distinct ELFs, 11 install provenance chains, chain={head[:16]}, receipts={len(recs['receipts'])}, zero Linux VM)",
        flush=True,
    )


def exercise_boot2(port: int, state: dict, label: str, echo_srv: UsbSerialEchoServer):
    client = CranosClient("127.0.0.1", port)

    # 1. Verify full policy + tamper-evident receipt chain restored intact from two-bank ESP.
    st = get_json(client, "/dev/status")
    assert (
        st["ok"]
        and st["chain_valid"]
        and st["policy"]["allow_llm_driver_install"] is True
        and st["policy"]["allow_llm_pci_driver_install"] is True
        and st["policy"]["revision"] == 2
    ), st
    recs = get_json(client, "/dev/receipts")
    assert verify_receipt_chain(recs) == state["boot1_head"], recs

    # 2. Verify ALL 9 one-shot natively compiled drivers pass Boot 2 automatic verification without
    #    toolchain volume, Linux disk, or LLM (including t07 rolled back to rev 1, t08 USB HID,
    #    t09 USB Serial FTDI live echo, and t10 PCI 4 KiB IOMMU DMA+MSI)!
    expected_oneshot = {
        "t01-sim-probe": 1,
        "t02-sim-irq-multi": 1,
        "t03-compile-repair": 1,
        "t04-trial-repair": 1,
        "t05-cap-audit": 1,
        "t07-upgrade-rollback": 1,
        "t08-usb-hid": 1,
        "t09-usb-serial-ftdi": 1,
        "t10-pci-iommu-dma": 1,
    }
    deadline = time.monotonic() + 30.0
    drv = None
    while time.monotonic() < deadline:
        drv = get_json(client, "/drivers")
        restored = {b["name"]: b for b in drv.get("boot_restored", [])}
        if all(
            name in restored and restored[name]["ok"] and restored[name]["revision"] == rev
            for name, rev in expected_oneshot.items()
        ):
            break
        time.sleep(0.1)
    restored = {b["name"]: b for b in (drv or {}).get("boot_restored", [])}
    installed = {d["name"]: d for d in (drv or {}).get("installed", [])}
    assert set(installed.keys()) == set(state["expected_elf_sha256"].keys()), installed
    for name, exp_sha in state["expected_elf_sha256"].items():
        entry = installed[name]
        assert entry["revision"] == 1 and entry["elf_sha256"] == exp_sha, (name, entry)
    for name, rev in expected_oneshot.items():
        assert name in restored, (name, restored)
        b = restored[name]
        assert (
            b["ok"]
            and b["revision"] == rev
            and b["elf_sha256"] == state["expected_elf_sha256"][name]
            and b["active_grants_after"] == 0
        ), (name, b)

    # Verify Boot 2 FTDI driver echoed live bytes over the Unix socket a second time!
    assert echo_srv.bytes_echoed >= state["boot1_ftdi_bytes"] + len(FTDI_ECHO_PAYLOAD), (
        state["boot1_ftdi_bytes"],
        echo_srv.bytes_echoed,
    )

    # 3. Verify natively compiled persistent service daemon `t06-sim-service` auto-started without
    #    LLM and serves live IPC (`ping` + `xor`), matching Boot 1's exact native ELF digest!
    assert installed["t06-sim-service"]["elf_sha256"] == state["expected_elf_sha256"]["t06-sim-service"]
    svc = wait_service_state(client, "t06-sim-service", state="running", timeout_s=20.0)
    assert svc["running"] and svc["instance_id"] == 1, svc
    ping = service_call_and_wait(client, "t06-sim-service", "ping")
    assert ping["ok"] and ping["payload"] == "T06_SVC_PONG", ping
    xor_rep = service_call_and_wait(client, "t06-sim-service", "xor")
    assert xor_rep["ok"] and xor_rep["payload"] == "T06_XOR_OK", xor_rep
    stop_b2 = post_json(client, "/drivers/service/stop", {"name": "t06-sim-service"})
    assert (
        stop_b2["ok"]
        and stop_b2["was_running"]
        and stop_b2["active_grants_after"] == 0
        and stop_b2["leaked_bytes"] == 0
    ), stop_b2
    drv_final = get_json(client, "/drivers")
    assert drv_final["allocated_bytes"] == 0, drv_final

    print(
        f"PASS [{label}] Boot 2 cold reboot (NO toolchain/Linux/LLM): 9/9 one-shot drivers auto-verified + t06-sim-service live IPC + FTDI live echo + chain {state['boot1_head'][:16]} intact",
        flush=True,
    )


def run_for_iommu(iommu: str, efi: Path, toolchain_volume: Path, pin: str, scan_only: bool):
    label = "AMD-Vi" if iommu == "amd" else "Intel-VT-d"
    with tempfile.TemporaryDirectory(prefix=f"cranos-auto10-{iommu}-") as directory:
        tmp = Path(directory)
        image = tmp / "boot.img"
        # ZERO prebuilt driver binary on the ESP — every single driver is compiled from source!
        build_image(str(efi), str(image), None, net_cfg=NETWORK)

        toolchain_disk = tmp / "toolchain.img"
        shutil.copyfile(toolchain_volume, toolchain_disk)
        with toolchain_disk.open("rb") as f:
            header = f.read(4096)
            manifest = f.read(struct.unpack_from("<I", header, 8)[0])
        actual_pin = hashlib.sha256(manifest).hexdigest()
        assert actual_pin == pin, f"toolchain manifest pin mismatch: expected {pin}, got {actual_pin}"
        commit = manifest.decode("ascii").splitlines()[1].split("=")[1]
        toolchain_info = (pin, commit)

        iommu_dev = amd_iommu_device_arg() if iommu == "amd" else "intel-iommu,intremap=off"
        sock_path = tmp / "ftdi.sock"
        echo_srv = UsbSerialEchoServer(sock_path)
        try:
            extra = (
                "-device",
                iommu_dev,
                "-device",
                "qemu-xhci,id=xhci",
                "-device",
                "usb-tablet,bus=xhci.0",
                "-chardev",
                f"socket,id=ftdi0,path={sock_path}",
                "-device",
                "usb-serial,bus=xhci.0,chardev=ftdi0",
                "-device",
                f"edu,addr={PCI_EDU_SLOT:#x}",
            )
            state: dict = {}
            b1 = tmp / "boot1"
            b1.mkdir()
            probe(
                b1,
                image,
                model_disk=toolchain_disk,
                extra_devices=extra,
                exercise=lambda port: exercise_boot1(
                    port, toolchain_info, scan_only, state, label, echo_srv
                ),
            )
            if not scan_only:
                b2 = tmp / "boot2"
                b2.mkdir()
                probe(
                    b2,
                    image,
                    extra_devices=extra,
                    exercise=lambda port: exercise_boot2(port, state, label, echo_srv),
                )
        finally:
            echo_srv.close()


def run_self_test() -> None:
    """Host-only negative regression checks for `verify_task_receipts` & `verify_receipt_chain`."""
    from test_dev_loop_boot import CALLER_CODE, OP_CODE

    zero = "00" * 32

    def seal(rows: list[dict], anchor_id: int = 0) -> dict:
        prev = zero
        out = []
        for r in rows:
            rec = dict(r)
            rec["prev_hash"] = prev
            h = hashlib.sha256()
            h.update(
                b"CRNDEV_R1"
                + struct.pack(
                    "<QQ4B",
                    rec["id"],
                    rec["timestamp_ns"],
                    OP_CODE[rec["op"]],
                    CALLER_CODE[rec["caller"]],
                    int(rec["ok"]),
                    int(rec["policy_denied"]),
                )
                + bytes.fromhex(prev)
            )
            for k in ("input_sha256", "artifact_sha256"):
                val = rec[k]
                h.update(b"\x01" + bytes.fromhex(val) if val is not None else b"\x00")
            pid = rec["parent_receipt_id"]
            h.update(b"\x01" + struct.pack("<Q", pid) if pid is not None else b"\x00")
            for k in ("subject", "detail"):
                raw = rec[k].encode("utf-8")
                h.update(struct.pack("<I", len(raw)) + raw)
            prev = rec["entry_hash"] = h.hexdigest()
            out.append(rec)
        return {
            "ok": True,
            "chain_valid": True,
            "chain_anchor_hash": zero,
            "chain_anchor_id": anchor_id,
            "chain_head_hash": prev,
            "receipts": out,
        }

    rows: list[dict] = []

    def add(op: str, subject: str, *, src=None, elf=None, parent=None, ok=True, denied=False, detail="ok") -> int:
        rid = len(rows) + 1
        rows.append(
            {
                "id": rid,
                "timestamp_ns": rid * 1000,
                "op": op,
                "caller": "llm",
                "ok": ok,
                "policy_denied": denied,
                "subject": subject,
                "input_sha256": src,
                "artifact_sha256": elf,
                "parent_receipt_id": parent,
                "detail": detail,
            }
        )
        return rid

    add("hardware.inspect", "hardware")
    patch_build_links: list[tuple[dict, dict]] = []
    install_links: list[tuple[str, int, dict]] = []
    failed_build_id = 0
    rollback_id = 0

    def add_build(tag: str, ok: bool = True) -> tuple[dict, dict]:
        src = hashlib.sha256(f"src:{tag}".encode()).hexdigest()
        elf = hashlib.sha256(f"elf:{tag}".encode()).hexdigest() if ok else None
        p_id = add("source.patch", f"snap:{tag}", elf=src)
        b_id = add("build.submit", f"build:{tag}", src=src, elf=elf, parent=p_id, ok=ok)
        snap = {"receipt_id": p_id, "source_sha256": src}
        bres = {"receipt_id": b_id, "source_sha256": src, "artifact_sha256": elf, "ok": ok}
        patch_build_links.append((snap, bres))
        return snap, bres

    def add_install(name: str, bres: dict) -> None:
        t_id = add(
            "driver.trial",
            name,
            src=bres["source_sha256"],
            elf=bres["artifact_sha256"],
            parent=bres["receipt_id"],
        )
        i_id = add(
            "driver.install",
            name,
            src=bres["source_sha256"],
            elf=bres["artifact_sha256"],
            parent=t_id,
        )
        install_links.append((name, i_id, bres))

    _, b1 = add_build("t01")
    add("source.search", "T01_SIM_PROBE_OK")
    add("test.run", "t01", src=b1["artifact_sha256"], elf=b1["artifact_sha256"], parent=b1["receipt_id"])
    add_install("t01-sim-probe", b1)
    _, b2 = add_build("t02")
    add_install("t02-sim-irq-multi", b2)
    _, b3_bad = add_build("t03-bad", ok=False)
    failed_build_id = b3_bad["receipt_id"]
    _, b3_ok = add_build("t03-ok")
    add_install("t03-compile-repair", b3_ok)
    _, b4_bad = add_build("t04-bad")
    add("driver.trial", "t04-trial-repair", src=b4_bad["source_sha256"], elf=b4_bad["artifact_sha256"], parent=b4_bad["receipt_id"], ok=False)
    add("driver.install", "t04-trial-repair", ok=False)
    _, b4_ok = add_build("t04-ok")
    add_install("t04-trial-repair", b4_ok)
    _, b5 = add_build("t05")
    add_install("t05-cap-audit", b5)
    _, b6 = add_build("t06")
    add("test.run", "t06", src=b6["artifact_sha256"], elf=b6["artifact_sha256"], parent=b6["receipt_id"])
    add_install("t06-sim-service", b6)
    _, b7_v1 = add_build("t07-v1")
    add_install("t07-upgrade-rollback", b7_v1)
    _, b7_v2 = add_build("t07-v2")
    add_install("t07-upgrade-rollback", b7_v2)
    rollback_id = add("rollback", "t07-upgrade-rollback")
    _, b8 = add_build("t08")
    add_install("t08-usb-hid", b8)
    _, b9 = add_build("t09")
    add_install("t09-usb-serial-ftdi", b9)
    _, b10 = add_build("t10")
    t10_id = add("driver.trial", "t10-pci-iommu-dma", src=b10["source_sha256"], elf=b10["artifact_sha256"], parent=b10["receipt_id"])
    add("driver.install", "t10-pci-iommu-dma", src=b10["source_sha256"], elf=b10["artifact_sha256"], ok=False, denied=True)
    i10_id = add("driver.install", "t10-pci-iommu-dma", src=b10["source_sha256"], elf=b10["artifact_sha256"], parent=t10_id)
    install_links.append(("t10-pci-iommu-dma", i10_id, b10))
    assert len(rows) == 56, len(rows)

    def check(mutated_rows: list[dict], *, anchor_id: int = 0, break_hash: bool = False) -> None:
        payload = seal(mutated_rows, anchor_id=anchor_id)
        if break_hash:
            payload["receipts"][0]["entry_hash"] = zero
        verify_receipt_chain(payload)
        verify_task_receipts(
            payload,
            patch_build_links=patch_build_links,
            install_links=install_links,
            failed_build_id=failed_build_id,
            rollback_receipt_id=rollback_id,
        )

    # Positive control must pass.
    check(rows)

    # Negative controls: every mutation MUST be rejected!
    negatives: list[tuple[str, object]] = [
        ("empty", lambda: check([])),
        ("nonzero-anchor", lambda: check(rows, anchor_id=1)),
        ("broken-chain", lambda: check(rows, break_hash=True)),
        ("wrong-caller", lambda: check([dict(r, caller="user") if r["id"] == 5 else r for r in rows])),
        ("wrong-patch-digest", lambda: check([dict(r, artifact_sha256=zero) if r["op"] == "source.patch" and r["id"] == 2 else r for r in rows])),
        ("wrong-build-parent", lambda: check([dict(r, parent_receipt_id=1) if r["op"] == "build.submit" and r["id"] == 3 else r for r in rows])),
        ("wrong-trial-parent", lambda: check([dict(r, parent_receipt_id=1) if r["op"] == "driver.trial" and r["id"] == 6 else r for r in rows])),
        ("wrong-install-parent", lambda: check([dict(r, parent_receipt_id=1) if r["op"] == "driver.install" and r["id"] == 7 else r for r in rows])),
        ("wrong-install-digest", lambda: check([dict(r, artifact_sha256=zero) if r["op"] == "driver.install" and r["id"] == 7 else r for r in rows])),
        ("wrong-install-subject", lambda: check([dict(r, subject="other") if r["op"] == "driver.install" and r["id"] == 7 else r for r in rows])),
        ("missing-pci-denial", lambda: check([dict(r, policy_denied=False) if r["policy_denied"] else r for r in rows])),
        ("linux-guest-leak", lambda: check([dict(r, detail="linux_guest build") if r["id"] == 3 else r for r in rows])),
    ]
    for label, fn in negatives:
        try:
            fn()
        except (AssertionError, KeyError):
            continue
        raise AssertionError(f"negative self-test case '{label}' unexpectedly passed")
    print(f"PASS self-test: 1 positive + {len(negatives)} negative receipt/provenance cases", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path)
    parser.add_argument("--toolchain-volume", type=Path)
    parser.add_argument("--pin", help="Independent trusted SHA-256 manifest pin for CRANBLD1")
    parser.add_argument("--iommu", choices=("amd", "intel", "both"), default="amd")
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Validate pinned toolchain scan, hardware discovery, and 10 task specs without compiling",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run host-only positive/negative regression checks on receipt and provenance assertions",
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not (args.efi and args.toolchain_volume and args.pin):
        parser.error("--efi, --toolchain-volume, and --pin are required unless --self-test is given")
    backends = ("amd", "intel") if args.iommu == "both" else (args.iommu,)
    for iommu in backends:
        run_for_iommu(iommu, args.efi, args.toolchain_volume, args.pin, args.scan_only)


if __name__ == "__main__":
    main()
