#!/usr/bin/env python3
"""Verify Track F Stage 4 closed loop: zero-NIC, zero-Linux-disk, native-compiled Ring-3 hardware
drivers (USB Serial FTDI behind xHCI AND PCI DMA+MSI behind hardware IOMMU) with cold-reboot
persistence without the compiler volume or LLM.

Boot 1 (`-nic none -cpu host,-svm,-vmx`, air-gapped ESP with NO prebuilt `DRVPROBE.ELF`):
- Attaches ONLY the disposable air-gapped ESP, a pinned `CRANBLD1` native Rust compiler volume,
  QEMU xHCI + `usb-serial` (FTDI `0403:6001` backed by an in-process Unix socket echo server), and
  optionally a hardware IOMMU (`amd-iommu` or `intel-iommu`) + QEMU `edu` (`1234:11e8`) at `00:07.0`.
- Rejects an untrusted toolchain pin and verifies the pinned `CRANBLD1` manifest via Terminal.
- Authors a standalone `#![no_std]` Rust USB Serial FTDI driver in `/ram/src/main.rs` via Terminal
  `write_file`, compiles and links it natively inside CranOS via `vm_exec` (`native_process`,
  `bin/rustc` + `bin/ld`, zero Linux guest), trials `build_id` + `artifact="app.elf"` via Terminal
  `driver` against the live xHCI FTDI device (verifying real echoed bytes on the Unix socket), and
  installs the natively compiled driver onto the persistent two-bank ESP store.
- When `--iommu` is enabled (default: `amd`), repeats the same closed loop for a standalone
  `#![no_std]` Rust PCI `edu` 4 KiB IOMMU DMA + physical MSI driver (`native-edu`).

Boot 2 (cold reboot of Boot 1's ESP with NO compiler volume, NO Linux disk, NO NIC, and NO LLM):
- Boots ONLY the persisted ESP + live hardware (`usb-serial` + optional IOMMU/`edu`).
- Proves the natively compiled Ring-3 drivers launch automatically from ESP without LLM, pass their
  hardware probes (`ok=true active_grants_after=0 leaked=0`), and echo live bytes over the FTDI
  Unix socket again on Boot 2.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from make_usb_image import build_image
from test_driver_boot import UsbSerialEchoServer
from test_iommu_boot import amd_iommu_device_arg
from test_native_offline_boot import Console
from test_task_boot import ovmf_paths

USB_PAYLOAD = b"CRANOS-NATIVE-USB-DRV-OK\n"
PCI_EDU_SLOT = 7

# Standalone no_std Ring-3 USB Serial (FTDI 0403:6001) driver compiled natively inside CranOS.
NATIVE_USB_DRIVER_RS = r"""#![no_std]
#![no_main]
extern crate alloc;
extern crate cranos_hosted;

use alloc::format;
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
    unsafe { cranos_hosted::run(version, driver_main) }
}

fn driver_main() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 {
        return 10;
    }
    let mut handle = 0u64;
    for chunk in info[..n as usize].chunks_exact(24) {
        if chunk[8] == 5 {
            handle = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            break;
        }
    }
    if handle == 0 {
        return 11;
    }

    let mut desc = [0u8; 12 + 16 * 6];
    let dn = drv(handle, OP_USB_DESC, desc.as_mut_ptr() as u64, desc.len() as u64);
    if dn < 12 {
        return 12;
    }
    let vid = u16::from_le_bytes([desc[0], desc[1]]);
    let pid = u16::from_le_bytes([desc[2], desc[3]]);
    let eps = usize::from(desc[10]);
    let mut in_ep = 0u8;
    let mut out_ep = 0u8;
    let mut in_mps = 64usize;
    for i in 0..eps {
        let o = 12 + i * 6;
        if o + 6 > dn as usize {
            break;
        }
        let addr = desc[o];
        let attrs = desc[o + 1];
        if (attrs & 3) == 2 {
            if (addr & 0x80) != 0 {
                in_ep = addr;
                in_mps = usize::from(u16::from_le_bytes([desc[o + 2], desc[o + 3]])).clamp(8, 512);
            } else {
                out_ep = addr;
            }
        }
    }
    if in_ep == 0 || out_ep == 0 {
        return 13;
    }

    if ctrl(handle, 0x40, 0x00, 0x0000, 0) != 0
        || ctrl(handle, 0x40, 0x03, 0x001A, 0) != 0
        || ctrl(handle, 0x40, 0x04, 0x0008, 0) != 0
    {
        return 14;
    }

    let payload = b"CRANOS-NATIVE-USB-DRV-OK\n";
    let mut tx = [0u8; 8 + 25];
    tx[0] = out_ep;
    tx[4..8].copy_from_slice(&25u32.to_le_bytes());
    tx[8..].copy_from_slice(payload);
    if drv(handle, OP_USB_BULK_OUT, tx.as_ptr() as u64, tx.len() as u64) != payload.len() as i64 {
        return 15;
    }

    let mut rx = [0u8; 8 + 64];
    rx[0] = in_ep;
    rx[4..8].copy_from_slice(&15u32.to_le_bytes());
    let mut got_bytes = Vec::with_capacity(payload.len());
    for _ in 0..120 {
        let got = drv(handle, OP_USB_BULK_IN, rx.as_mut_ptr() as u64, (8 + in_mps.min(64)) as u64);
        if got == EAGAIN || got == 0 {
            continue;
        }
        if got < 0 {
            return 16;
        }
        for pkt in rx[8..8 + got as usize].chunks(in_mps.min(64)) {
            if pkt.len() > 2 {
                got_bytes.extend_from_slice(&pkt[2..]);
            }
        }
        if got_bytes.len() >= payload.len() {
            break;
        }
    }
    if got_bytes.as_slice() != payload {
        return 17;
    }
    let msg = format!(
        "NATIVE_USB_DRV_OK vid={vid:04x} pid={pid:04x} in={in_ep:#04x} out={out_ep:#04x} echoed={}\n",
        got_bytes.len()
    );
    let _ = sys::write(1, msg.as_bytes());
    0
}
"""

# Standalone no_std Ring-3 PCI `edu` (1234:11e8) 4 KiB IOMMU DMA + physical MSI driver.
NATIVE_PCI_DRIVER_RS = r"""#![no_std]
#![no_main]
extern crate alloc;
extern crate cranos_hosted;

use alloc::format;
use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_IRQ_POLL: u64 = 4;
const OP_PCI_MMIO_RD: u64 = 12;
const OP_PCI_MMIO_WR: u64 = 13;
const OP_PCI_DMA_INFO: u64 = 14;
const OP_PCI_DMA_WR: u64 = 15;
const OP_PCI_DMA_RD: u64 = 16;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

fn mmio_rd(h: u64, off: u32, w: u8) -> Result<u64, i32> {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&off.to_le_bytes());
    b[4] = w;
    if drv(h, OP_PCI_MMIO_RD, b.as_mut_ptr() as u64, 16) != 0 {
        return Err(20);
    }
    Ok(u64::from_le_bytes(b[8..16].try_into().unwrap()))
}

fn mmio_wr(h: u64, off: u32, w: u8, val: u64) -> Result<(), i32> {
    let mut b = [0u8; 16];
    b[0..4].copy_from_slice(&off.to_le_bytes());
    b[4] = w;
    b[8..16].copy_from_slice(&val.to_le_bytes());
    if drv(h, OP_PCI_MMIO_WR, b.as_ptr() as u64, 16) != 0 {
        return Err(21);
    }
    Ok(())
}

fn wait_dma_irq(h_mmio: u64, h_irq: u64) -> Result<u64, i32> {
    let mut irqs = 0u64;
    let start = sys::clock_nanos();
    while sys::clock_nanos().wrapping_sub(start) < 2_000_000_000 {
        let n = drv(h_irq, OP_IRQ_POLL, 0, 0);
        if n > 0 {
            irqs += n as u64;
        }
        let cmd = mmio_rd(h_mmio, 0x98, 8)?;
        if (cmd & 1) == 0 && irqs > 0 {
            let status = mmio_rd(h_mmio, 0x24, 4)? as u32;
            if status != 0 {
                mmio_wr(h_mmio, 0x64, 4, u64::from(status))?;
            }
            return Ok(irqs);
        }
        core::hint::spin_loop();
    }
    Err(22)
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, driver_main) }
}

fn driver_main() -> i32 {
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 {
        return 30;
    }
    let (mut h_mmio, mut h_dma, mut h_irq) = (0u64, 0u64, 0u64);
    for c in info[..n as usize].chunks_exact(24) {
        let h = u64::from_le_bytes(c[0..8].try_into().unwrap());
        match c[8] {
            6 => h_mmio = h,
            3 => h_dma = h,
            7 => h_irq = h,
            _ => {}
        }
    }
    if h_mmio == 0 || h_dma == 0 || h_irq == 0 {
        return 31;
    }
    let Ok(id) = mmio_rd(h_mmio, 0x00, 4) else {
        return 32;
    };
    if (id & 0xFF) != 0xED {
        return 33;
    }
    let mut dinfo = [0u8; 24];
    if drv(h_dma, OP_PCI_DMA_INFO, dinfo.as_mut_ptr() as u64, 24) != 24 {
        return 34;
    }
    let iova = u64::from_le_bytes(dinfo[0..8].try_into().unwrap());
    let devid = u16::from_le_bytes([dinfo[16], dinfo[17]]);

    let mut wr = [0u8; 8 + 64];
    wr[4..8].copy_from_slice(&64u32.to_le_bytes());
    for i in 0..64usize {
        wr[8 + i] = (i as u8).wrapping_mul(13).wrapping_add(0x42);
    }
    if drv(h_dma, OP_PCI_DMA_WR, wr.as_ptr() as u64, wr.len() as u64) != 64 {
        return 35;
    }

    if mmio_wr(h_mmio, 0x80, 8, iova).is_err()
        || mmio_wr(h_mmio, 0x88, 8, 0x4_0000).is_err()
        || mmio_wr(h_mmio, 0x90, 8, 64).is_err()
        || mmio_wr(h_mmio, 0x98, 8, 0x05).is_err()
    {
        return 36;
    }
    let Ok(i1) = wait_dma_irq(h_mmio, h_irq) else {
        return 37;
    };

    if mmio_wr(h_mmio, 0x80, 8, 0x4_0000).is_err()
        || mmio_wr(h_mmio, 0x88, 8, iova + 64).is_err()
        || mmio_wr(h_mmio, 0x90, 8, 64).is_err()
        || mmio_wr(h_mmio, 0x98, 8, 0x07).is_err()
    {
        return 38;
    }
    let Ok(i2) = wait_dma_irq(h_mmio, h_irq) else {
        return 39;
    };

    let mut rd = [0u8; 8 + 64];
    rd[0..4].copy_from_slice(&64u32.to_le_bytes());
    rd[4..8].copy_from_slice(&64u32.to_le_bytes());
    if drv(h_dma, OP_PCI_DMA_RD, rd.as_mut_ptr() as u64, rd.len() as u64) != 64 {
        return 40;
    }
    if rd[8..] != wr[8..] {
        return 41;
    }
    let msg = format!(
        "NATIVE_PCI_DRV_OK devid={devid:#06x} iova={iova:#x} bytes=64 irqs={}\n",
        i1 + i2
    );
    let _ = sys::write(1, msg.as_bytes());
    0
}
"""


MAX_TERMINAL_LINE_BYTES = 2048
MAX_WRITE_FILE_LINE_BYTES = 1536


def send_raw_line(term: Console, line: str, reply: bytes, timeout: float = 30.0, *, suffix: bytes = b"\r"):
    """Send a raw Terminal line paced for QEMU's 16-byte 16550 RX FIFO (may exceed 2048 B)."""
    term.proc.stdin.write(b"\x14")
    time.sleep(0.15)
    raw = line.encode("utf-8") + suffix
    # 8 bytes per burst fits strictly inside the 16-byte 16550 FIFO even under desktop frame load.
    for i in range(0, len(raw), 8):
        term.proc.stdin.write(raw[i : i + 8])
        term.proc.stdin.flush()
        time.sleep(0.03)
    return term.expect(reply, timeout)


def send_cmd(term: Console, command: str, reply: bytes, timeout: float = 30.0):
    """Send a bounded Terminal command (<= 2048 UTF-8 bytes) paced for the 16550 RX FIFO."""
    encoded_len = len(command.encode("utf-8"))
    assert encoded_len <= MAX_TERMINAL_LINE_BYTES, (
        f"Terminal command length {encoded_len} exceeds {MAX_TERMINAL_LINE_BYTES}-byte limit"
    )
    return send_raw_line(term, command, reply, timeout=timeout)


def build_write_file_commands(path: str, content: str, max_line_bytes: int = MAX_WRITE_FILE_LINE_BYTES) -> list[str]:
    """Split `content` into `write_file` Terminal lines bounded by encoded UTF-8 byte length.

    Handles empty content (emitting one explicit overwrite command) and heavy JSON/non-BMP
    escaping without ever exceeding `max_line_bytes`.
    """
    if content == "":
        line = "write_file " + json.dumps({"path": path, "content": "", "append": False}, separators=(",", ":"))
        assert len(line.encode("utf-8")) <= max_line_bytes, f"empty write_file line exceeds {max_line_bytes}B"
        return [line]

    commands: list[str] = []
    pos = 0
    total = len(content)
    while pos < total:
        append = pos > 0
        lo = 1
        hi = total - pos
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = "write_file " + json.dumps(
                {"path": path, "content": content[pos : pos + mid], "append": append},
                separators=(",", ":"),
            )
            if len(cand.encode("utf-8")) <= max_line_bytes:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        assert best > 0, f"single character at offset {pos} exceeds {max_line_bytes}-byte budget for path {path!r}"
        line = "write_file " + json.dumps(
            {"path": path, "content": content[pos : pos + best], "append": append},
            separators=(",", ":"),
        )
        assert len(line.encode("utf-8")) <= max_line_bytes
        commands.append(line)
        pos += best
    return commands


def write_ram_file(term: Console, path: str, content: str):
    """Stage an arbitrary text/Rust file in `/ram` over COM1 using byte-budgeted `write_file`."""
    for cmd in build_write_file_commands(path, content):
        send_cmd(term, cmd, rb"\[terminal\] write_file ok", timeout=30)


@contextmanager
def boot_airgap(tmp: Path, esp: Path, *, compiler: Path | None, ser_sock: Path, iommu: str):
    code, template = ovmf_paths()
    variables = tmp / "vars.fd"
    shutil.copyfile(template, variables)
    cmd = [
        "qemu-system-x86_64",
        "-machine",
        "q35,kernel-irqchip=split",
        "-enable-kvm",
        "-cpu",
        "host,-svm,-vmx",
        "-m",
        "4096",
        "-smp",
        "2",
        "-nic",
        "none",
        "-display",
        "none",
        "-vga",
        "std",
        "-serial",
        "stdio",
        "-monitor",
        "none",
        "-no-reboot",
        "-drive",
        f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive",
        f"if=pflash,format=raw,file={variables}",
        "-drive",
        f"id=esp,if=none,format=raw,cache=writethrough,file={esp}",
        "-device",
        "nvme,drive=esp,serial=CRANESP",
        "-device",
        "qemu-xhci,id=usb,p2=6",
        "-chardev",
        f"socket,id=usbser0,path={ser_sock},server=off",
        "-device",
        "usb-serial,bus=usb.0,chardev=usbser0,always-plugged=on",
    ]
    if iommu == "amd":
        cmd.extend(["-device", amd_iommu_device_arg()])
        cmd.extend(["-device", f"edu,addr={PCI_EDU_SLOT:#x},dma_mask=0xffffffffffffffff"])
    elif iommu == "intel":
        cmd.extend(["-device", "intel-iommu,intremap=off"])
        cmd.extend(["-device", f"edu,addr={PCI_EDU_SLOT:#x},dma_mask=0xffffffffffffffff"])
    elif iommu != "none":
        raise ValueError(f"unsupported --iommu {iommu!r}")

    if compiler is not None:
        cmd.extend(
            [
                "-drive",
                f"id=compiler,if=none,format=raw,readonly=on,file={compiler}",
                "-device",
                "nvme,drive=compiler,serial=CRANCOMPILER",
            ]
        )

    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    ) as proc:
        term = Console(proc)
        try:
            term.expect(rb"\[CRANOS_READY\].*model_loaded=false", 120)
            assert b"[net] AIR-GAP MODE active" in term.log
            yield term
        except Exception:
            print(term.log[-3500:].decode(errors="replace"), flush=True)
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def native_build_driver(term: Console, source: str) -> int:
    write_ram_file(term, "/ram/src/main.rs", source)
    build_req = json.dumps(
        {
            "action": "run",
            "backend": "native_process",
            "cmd": "build",
            "inputs": "src/main.rs",
        },
        separators=(",", ":"),
    )
    send_cmd(term, "vm_exec " + build_req, rb"\[terminal\] vm_exec ok", timeout=180)
    matches = re.findall(rb"\[tool\] vm_exec\(native_process\) -> queued build_id=(\d+)", term.log)
    assert matches, "missing native vm_exec queued build_id"
    return int(matches[-1])


def run(tmp: Path, args):
    esp = tmp / "esp.img"
    # Air-gapped ESP with ZERO prebuilt DRVPROBE.ELF and ZERO Linux disk!
    build_image(str(args.efi), str(esp), None, airgap=True)
    ser_sock = tmp / "usbser.sock"
    echo_server = UsbSerialEchoServer(ser_sock)
    try:
        # Boot 1: Air-gapped native compile -> trial -> install.
        boot1_dir = tmp / "boot1"
        boot1_dir.mkdir()
        with boot_airgap(
            boot1_dir,
            esp,
            compiler=args.volume.resolve(),
            ser_sock=ser_sock,
            iommu=args.iommu,
        ) as term:
            wrong = ("1" if args.pin[0] == "0" else "0") + args.pin[1:]
            term.scan(wrong, b"failed")
            term.scan(args.pin, b"verified")
            send_cmd(term, 'driver {"action":"status"}', rb"\[terminal\] driver ok")
            write_ram_file(term, "/ram/smoke.txt", "hello-airgap")
            # Malformed append/missing-content/syntax requests must fail without overwriting.
            send_cmd(
                term,
                'write_file {"path":"/ram/smoke.txt","content":"BAD","append":null}',
                rb"\[terminal\] write_file error",
            )
            send_cmd(
                term,
                'write_file {"path":"/ram/smoke.txt","content":"BAD","append":"true"}',
                rb"\[terminal\] write_file error",
            )
            send_cmd(
                term,
                'write_file {"path":"/ram/smoke.txt"}',
                rb"\[terminal\] write_file error",
            )
            send_cmd(
                term,
                'write_file {"path":"/ram/smoke.txt","content":"BAD"',
                rb"\[terminal\] write_file error",
            )
            # Explicit empty overwrite must send a valid command and succeed.
            write_ram_file(term, "/ram/smoke.txt", "")
            # Valid write_file JSON padded past 2048 B with trailing spaces + double Enter (\r\r)
            # in the same burst MUST be rejected by overflow (NOT JSON parse failure, and the second
            # Enter must NOT execute the truncated valid JSON prefix!).
            oversized_valid = 'write_file {"path":"/ram/smoke.txt","content":"OVERFLOW"}' + (" " * 2050)
            assert len(oversized_valid.encode("utf-8")) > MAX_TERMINAL_LINE_BYTES
            send_raw_line(
                term,
                oversized_valid,
                rb"\[terminal\] error: command exceeds 2048-byte limit",
                timeout=30,
                suffix=b"\r\r",
            )
            # Confirm no `[terminal] write_file ok` leaked after the double Enter.
            send_cmd(term, 'driver {"action":"status"}', rb"\[terminal\] driver ok")
            assert b"[terminal] write_file ok" not in term.log.rsplit(b"command exceeds 2048-byte limit", 1)[1], (
                "double-Enter oversized valid write_file executed truncated prefix!"
            )
            print(
                "PASS Boot 1 air-gapped toolchain verify + Terminal write_file (empty/malformed/double-Enter overflow) + driver status",
                flush=True,
            )
            if args.scan_only:
                return

            # 1. Native-compile, trial, and install standalone Ring-3 USB Serial (FTDI 0403:6001) driver.
            #    Prove malformed write_file/append AND valid-JSON oversized double-Enter requests
            #    never corrupt staged `/ram/src/main.rs` before compile.
            write_ram_file(term, "/ram/src/main.rs", NATIVE_USB_DRIVER_RS)
            send_cmd(
                term,
                'write_file {"path":"/ram/src/main.rs","content":"BROKEN","append":null}',
                rb"\[terminal\] write_file error",
            )
            send_cmd(
                term,
                'write_file {"path":"/ram/src/main.rs","content":"BROKEN","append":1}',
                rb"\[terminal\] write_file error",
            )
            send_cmd(
                term,
                'write_file {"path":"/ram/src/main.rs"}',
                rb"\[terminal\] write_file error",
            )
            oversized_src = 'write_file {"path":"/ram/src/main.rs","content":"BROKEN"}' + (" " * 2050)
            send_raw_line(
                term,
                oversized_src,
                rb"\[terminal\] error: command exceeds 2048-byte limit",
                timeout=30,
                suffix=b"\r\r",
            )
            usb_build_req = json.dumps(
                {
                    "action": "run",
                    "backend": "native_process",
                    "cmd": "build",
                    "inputs": "src/main.rs",
                },
                separators=(",", ":"),
            )
            send_cmd(term, "vm_exec " + usb_build_req, rb"\[terminal\] vm_exec ok", timeout=180)
            matches = re.findall(rb"\[tool\] vm_exec\(native_process\) -> queued build_id=(\d+)", term.log)
            assert matches, "missing native vm_exec queued build_id"
            usb_build_id = int(matches[-1])
            print(f"PASS Boot 1 native rustc+ld built USB Serial driver (build_id={usb_build_id}, zero Linux)", flush=True)

            usb_trial = json.dumps(
                {
                    "action": "trial",
                    "name": "native-ftdi",
                    "revision": 1,
                    "build_id": usb_build_id,
                    "artifact": "app.elf",
                    "device": {
                        "kind": "usb_interface",
                        "vendor_id": 0x0403,
                        "product_id": 0x6001,
                        "interface": 0,
                    },
                    "capabilities": [
                        {
                            "kind": "usb_interface",
                            "vendor_id": 0x0403,
                            "product_id": 0x6001,
                            "interface": 0,
                            "allow_control": True,
                            "allow_bulk": True,
                        }
                    ],
                },
                separators=(",", ":"),
            )
            send_cmd(term, "driver " + usb_trial, rb"\[terminal\] driver ok", timeout=30)
            term.expect(
                rb"\[driver\] trial finished name=native-ftdi rev=1 passed=true exit=0 fault=None "
                rb"ops=\d+ active_grants_after=0 leaked=0 out=NATIVE_USB_DRV_OK vid=0403 pid=6001",
                timeout=45,
            )
            assert echo_server.bytes_echoed == len(USB_PAYLOAD), (
                f"expected {len(USB_PAYLOAD)} echoed bytes in Boot 1, got {echo_server.bytes_echoed}"
            )
            send_cmd(
                term,
                'driver {"action":"install","name":"native-ftdi","revision":1}',
                rb"\[driver\] installed name=native-ftdi rev=1",
                timeout=30,
            )
            print("PASS Boot 1 natively compiled USB Serial driver trialed (25 B live FTDI echo) & installed to ESP", flush=True)

            # Confirm explicit empty overwrite actually empties `/ram/src/main.rs` (compile must fail).
            write_ram_file(term, "/ram/src/main.rs", "")
            send_cmd(term, "vm_exec " + usb_build_req, rb"\[terminal\] vm_exec error", timeout=180)
            print("PASS Boot 1 explicit empty write_file overwrite cleared /ram/src/main.rs", flush=True)

            # 2. Native-compile, trial, and install standalone Ring-3 PCI edu (1234:11e8) 4 KiB IOMMU DMA+MSI driver.
            if args.iommu != "none":
                pci_build_id = native_build_driver(term, NATIVE_PCI_DRIVER_RS)
                print(
                    f"PASS Boot 1 native rustc+ld built PCI DMA+MSI driver (build_id={pci_build_id}, zero Linux)",
                    flush=True,
                )
                pci_trial = json.dumps(
                    {
                        "action": "trial",
                        "name": "native-edu",
                        "revision": 1,
                        "build_id": pci_build_id,
                        "artifact": "app.elf",
                        "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
                        "capabilities": [
                            {
                                "kind": "pci_mmio",
                                "bus": 0,
                                "dev": PCI_EDU_SLOT,
                                "func": 0,
                                "bar_index": 0,
                                "max_bytes": 0x10_0000,
                                "allow_write": True,
                            },
                            {
                                "kind": "pci_dma",
                                "bus": 0,
                                "dev": PCI_EDU_SLOT,
                                "func": 0,
                                "max_dma_bytes": 4096,
                                "iommu_required": True,
                            },
                            {
                                "kind": "pci_irq",
                                "bus": 0,
                                "dev": PCI_EDU_SLOT,
                                "func": 0,
                            },
                        ],
                        "dma_budget_bytes": 4096,
                    },
                    separators=(",", ":"),
                )
                send_cmd(term, "driver " + pci_trial, rb"\[terminal\] driver ok", timeout=30)
                term.expect(
                    rb"\[driver\] trial finished name=native-edu rev=1 passed=true exit=0 fault=None "
                    rb"ops=\d+ active_grants_after=0 leaked=0 out=NATIVE_PCI_DRV_OK "
                    rb"devid=0x0038 iova=0x10000 bytes=64 irqs=2",
                    timeout=45,
                )
                send_cmd(
                    term,
                    'driver {"action":"install","name":"native-edu","revision":1}',
                    rb"\[driver\] installed name=native-edu rev=1",
                    timeout=30,
                )
                print(
                    f"PASS Boot 1 natively compiled PCI DMA+MSI driver ({args.iommu}) trialed & installed to ESP",
                    flush=True,
                )

        # Boot 2: Cold reboot with ZERO compiler disk, ZERO Linux disk, ZERO NIC, ZERO LLM!
        boot2_dir = tmp / "boot2"
        boot2_dir.mkdir()
        with boot_airgap(
            boot2_dir,
            esp,
            compiler=None,
            ser_sock=ser_sock,
            iommu=args.iommu,
        ) as term:
            expected_count = 2 if args.iommu != "none" else 1
            assert re.search(
                f"\\[driver\\] Restored {expected_count} installed driver\\(s\\)".encode("ascii"),
                term.log,
            ), "missing Boot 2 restored driver summary before CRANOS_READY"
            expected_probes = [
                rb"\[driver\] One-shot boot probe 'native-ftdi' rev=1 ok=true ops=\d+ active_grants_after=0 leaked=0"
            ]
            if args.iommu != "none":
                expected_probes.append(
                    rb"\[driver\] One-shot boot probe 'native-edu' rev=1 ok=true ops=\d+ active_grants_after=0 leaked=0"
                )
            deadline = time.monotonic() + 60.0
            while not all(re.search(pat, term.log) for pat in expected_probes):
                remaining = deadline - time.monotonic()
                assert remaining > 0, "timed out waiting for Boot 2 native driver probes"
                term.expect(rb"\[driver\] One-shot boot probe '[^']+' rev=\d+ ok=\w+[^\n]*\n", timeout=remaining)
            assert echo_server.bytes_echoed == 2 * len(USB_PAYLOAD), (
                f"expected {2 * len(USB_PAYLOAD)} echoed bytes after Boot 2 autostart, got {echo_server.bytes_echoed}"
            )
            print(
                f"PASS Boot 2 cold reboot (NO compiler disk, NO Linux, NO NIC, NO LLM): "
                f"{expected_count} natively compiled driver(s) auto-restored & verified "
                f"(total live FTDI echo={echo_server.bytes_echoed} B)",
                flush=True,
            )
    finally:
        echo_server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--volume", required=True, type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument(
        "--iommu",
        choices=("amd", "intel", "none"),
        default="amd",
        help="PCI IOMMU backend to exercise alongside USB Serial (default: amd)",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Verify air-gapped toolchain scan + Terminal write_file/driver status without compiling",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-native-drv-") as directory:
        run(Path(directory), args)


if __name__ == "__main__":
    main()
