#!/usr/bin/env python3
"""Verify Track F Stage 4i: isolated Ring-3 PCIe Gigabit NIC driver (`igb` 8086:10c9) running as
a persistent long-lived Ring-3 service daemon behind 4 KiB hardware AMD-Vi & Intel VT-d IOMMU with
real PCIe FLR hardware recovery, physical PCI MSI interrupts, and lossless binary Ethernet L2 frame
TX/RX over QEMU `-netdev socket`, while primary host `eth0` stays kernel-claimed and isolated.

Boot 1 (per IOMMU backend: AMD-Vi and Intel VT-d):
- Confirms host `eth0` (`8086:100e`) serves HTTP `:8080` and rejects any Ring-3 driver trial
  targeting `eth0`'s BDF (`already owned by a kernel driver`).
- Trials `svc-igb` (`launch_mode="service"`, `pci 8086:10c9` at `00:08.0`, BAR0 128 KiB RW, 64 KiB
  4 KiB-isolated DMA, physical PCI MSI) with `pci_igb_probe`, verifying live wire Ethernet TX/RX,
  physical PCI MSI delivery, AND hardware PCIe FLR teardown (`iommu_flr_attempted == 1`,
  `iommu_flr_ok == true`, `iommu_ram_reusable == true`, `iommu_quarantined == false`).
- Installs `svc-igb` to persistent two-bank ESP storage and starts the persistent daemon.
- Verifies strict `payload` vs `payload_hex` mutual-exclusion and hex validation on `service_call`.
- Queries `"info"` (`52:54:00:aa:bb:cc`, `link=1`, `iova=0x10000`, `mapped=65536`) and transmits
  2 distinct raw binary L2 Ethernet frames (containing `0x00, 0x7F, 0x80, 0xFE, 0xFF`) via
  `payload_hex` on the SAME `instance_id`, verifying exact wire reception by the peer and
  byte-exact lossless `payload_hex` replies via physical PCI MSI.
- Triggers `"crash"` (`#UD`) while TX/RX rings & Bus Master are live: proves real hardware PCIe
  FLR teardown (`last_flr_attempted == 1`, `last_flr_ok == true`, `last_iommu_quarantined == false`,
  zero quarantine), automatic service restart (`restarts == 1`, `instance_id + 1`), and live
  post-FLR binary Ethernet TX/RX.
- Sends `"rx_wait"`, cancels mid-op, and calls `service_stop`: proves real hardware PCIe FLR clean
  stop (`flr_attempted == 1`, `flr_ok == true`, `iommu_quarantined == false`, `state == "stopped"`,
  `allocated_bytes == 0`), and confirms manual `service_start` succeeds cleanly afterwards.

Boot 2 (cold reboot of Boot 1's ESP with NO LLM):
- Proves `svc-igb` auto-starts persistently at boot without LLM (`state == "running"`,
  `iommu_active == true`, `boot_service_start` receipt `ok=true`) and immediately exchanges a live
  binary Ethernet L2 frame with the peer.
- Triggers `"oob"` (hostile TX descriptor pointing to `iova_base + 65536`, first unmapped 4 KiB
  page): proves hardware AMD-Vi / Intel VT-d logs `IO_PAGE_FAULT`, proactive kernel watcher kills
  and permanently quarantines `svc-igb` (`state == "quarantined"`, `allocated_bytes == 0`), rejects
  manual restart, and leaves host `eth0` completely unaffected.
"""
import argparse
from pathlib import Path
import re
import socket
import struct
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_driver_service_boot import (
    find_service,
    service_call_and_wait,
    wait_inflight,
    wait_service_state,
)
from test_iommu_boot import amd_iommu_device_arg, get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
PCI_IGB_SLOT = 8
NIC_MAC_STR = "52:54:00:aa:bb:cc"
NIC_MAC_BYTES = bytes.fromhex(NIC_MAC_STR.replace(":", ""))
PEER_MAC_BYTES = bytes.fromhex("0242ac110099")
TEST_ETHERTYPE = b"\x88\xb5"


def expected_peer_reply(tx_frame: bytes) -> bytes:
    assert len(tx_frame) >= 14
    payload = tx_frame[14:]
    reply_payload = b"\xca\xfe\x00\xff" + bytes((b ^ 0x5A) for b in payload)
    return NIC_MAC_BYTES + PEER_MAC_BYTES + TEST_ETHERTYPE + reply_payload


def make_eth_frame(tag: bytes, seq: int) -> bytes:
    # 64-byte frame (>= 60 B minimum Ethernet payload) containing non-UTF-8 binary bytes.
    body = tag + bytes([seq & 0xFF, 0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF])
    while len(body) < 50:
        body += bytes([(len(body) * 19 + seq) & 0xFF])
    return PEER_MAC_BYTES + NIC_MAC_BYTES + TEST_ETHERTYPE + body[:50]


class EthernetEchoPeer:
    """In-process QEMU `-netdev socket` L2 Ethernet peer verifying wire TX frames and returning
    deterministic binary Ethernet replies."""

    def __init__(self):
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self.port = self._srv.getsockname()[1]
        self._srv.listen(4)
        self._srv.settimeout(0.2)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.received: list[bytes] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @staticmethod
    def _recv_exact(conn: socket.socket, n: int, stop: threading.Event) -> bytes | None:
        buf = bytearray()
        while len(buf) < n and not stop.is_set():
            try:
                chunk = conn.recv(n - len(buf))
            except socket.timeout:
                continue
            except OSError:
                return None
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf) if len(buf) == n else None

    def _run(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(0.2)
            try:
                while not self._stop.is_set():
                    hdr = self._recv_exact(conn, 4, self._stop)
                    if hdr is None:
                        break
                    (frame_len,) = struct.unpack("!I", hdr)
                    if frame_len == 0 or frame_len > 65536:
                        break
                    frame = self._recv_exact(conn, frame_len, self._stop)
                    if frame is None:
                        break
                    if (
                        len(frame) >= 14
                        and frame[6:12] == NIC_MAC_BYTES
                        and frame[12:14] == TEST_ETHERTYPE
                    ):
                        with self._lock:
                            self.received.append(frame)
                        reply = expected_peer_reply(frame)
                        conn.sendall(struct.pack("!I", len(reply)) + reply)
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def snapshot_received(self) -> list[bytes]:
        with self._lock:
            return list(self.received)

    def close(self):
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def service_call_hex_and_wait(
    client: CranosClient,
    name: str,
    payload: bytes,
    *,
    expect_ok: bool = True,
    timeout_s: float = 20.0,
) -> dict:
    call = post_json(client, "/drivers/service/call", {"name": name, "payload_hex": payload.hex()})
    assert call["ok"] and call["req_id"] > 0, call
    req_id = call["req_id"]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rep = get_json(client, f"/drivers/service/reply?name={name}&id={req_id}")
        if not rep.get("pending", False):
            if expect_ok:
                assert rep.get("ok"), (name, payload.hex(), rep)
            return rep
        time.sleep(0.02)
    raise AssertionError(f"service_call_hex {name!r} req_id={req_id} timed out")


def find_pci_bdf(client: CranosClient, vendor_device: str) -> tuple[int, int, int, str]:
    res = post_json(client, "/tool", {"name": "pci_list", "args": {"all": True}})
    report = res.get("result", "")
    for line in report.splitlines():
        if vendor_device.lower() in line.lower():
            m = re.match(r"^\s*([0-9a-f]{2}):([0-9a-f]{2})\.(\d)\s+", line, re.IGNORECASE)
            if m:
                b, d, f = int(m.group(1), 16), int(m.group(2), 16), int(m.group(3), 16)
                return b, d, f, f"{b:02x}:{d:02x}.{f}"
    raise AssertionError(f"PCI device {vendor_device} not found in pci_list:\n{report}")


def igb_capabilities(bus: int, dev: int, func: int) -> list[dict]:
    return [
        {
            "kind": "pci_mmio",
            "bus": bus,
            "dev": dev,
            "func": func,
            "bar_index": 0,
            "max_bytes": 0x20000,
            "allow_write": True,
        },
        {
            "kind": "pci_dma",
            "bus": bus,
            "dev": dev,
            "func": func,
            "max_dma_bytes": 65536,
            "iommu_required": True,
        },
        {"kind": "pci_irq", "bus": bus, "dev": dev, "func": func},
    ]


def exercise_boot1(port: int, label: str, peer: EthernetEchoPeer):
    client = CranosClient("127.0.0.1", port)
    st0 = get_json(client, "/drivers")
    assert st0["ok"] and st0["iommu_hw_present"] and st0["iommu_pci_isolatable"], st0

    # 1. Confirm host kernel-claimed `eth0` (8086:100e) is rejected from Ring-3 takeover.
    eth_b, eth_d, eth_f, eth_bdf = find_pci_bdf(client, "8086:100e")
    igb_b, igb_d, igb_f, igb_bdf = find_pci_bdf(client, "8086:10c9")
    assert (igb_b, igb_d, igb_f) == (0, PCI_IGB_SLOT, 0), f"unexpected igb BDF {igb_bdf}"

    hijack = post_json(
        client,
        "/drivers/trial",
        {
            "name": "steal-host-eth0",
            "revision": 1,
            "launch_mode": "service",
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x8086, "device_id": 0x100E},
            "dma_budget_bytes": 65536,
            "capabilities": igb_capabilities(eth_b, eth_d, eth_f),
            "args": ["drvprobe", "pci_igb_probe"],
        },
    )
    hijack_res = wait_driver_job(client, hijack["id"])
    assert not hijack_res["passed"], hijack_res
    assert "already owned by a kernel driver" in (hijack_res.get("error") or ""), hijack_res
    print(f"PASS [{label}] kernel-claimed host eth0 ({eth_bdf}) refused from Ring-3", flush=True)

    # 2. One-shot trial of Ring-3 `igb` driver: real wire TX/RX + MSI + hardware PCIe FLR teardown.
    probe_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "svc-igb",
            "revision": 1,
            "launch_mode": "service",
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x8086, "device_id": 0x10C9},
            "dma_budget_bytes": 65536,
            "capabilities": igb_capabilities(igb_b, igb_d, igb_f),
            "args": ["drvprobe", "pci_igb_probe"],
        },
    )
    probe_res = wait_driver_job(client, probe_job["id"])
    assert probe_res["ok"] and probe_res["passed"], (probe_res, len(peer.snapshot_received()))
    assert f"DRV_PCI_IGB_OK mac={NIC_MAC_STR} link=1" in probe_res["stdout"], probe_res
    assert probe_res["iommu_had_domain"] and probe_res["iommu_ram_reusable"], probe_res
    assert not probe_res["iommu_quarantined"] and probe_res["iommu_evt_count"] == 0, probe_res
    assert probe_res["iommu_flr_attempted"] == 1 and probe_res["iommu_flr_ok"], probe_res
    assert probe_res["active_grants_after"] == 0 and probe_res["leaked_bytes"] == 0, probe_res
    assert len(peer.snapshot_received()) == 1, peer.snapshot_received()
    print(
        f"PASS [{label}] igb trial ok ({igb_bdf} {NIC_MAC_STR}, FLR=1/ok, IOMMU clean): {probe_res['stdout'].strip()}",
        flush=True,
    )

    # 3. Install `svc-igb` persistently and launch persistent Ring-3 NIC daemon.
    post_json(client, "/drivers/install", {"name": "svc-igb", "revision": 1})
    started = post_json(client, "/drivers/service/start", {"name": "svc-igb"})
    assert started["ok"] and started["instance_id"] > 0, started
    inst1 = started["instance_id"]
    st_live = get_json(client, "/drivers")
    assert st_live["iommu_driver_domain_active"] is True, st_live

    # Negative validation on `service_call` payload/payload_hex inputs.
    for bad_body in (
        {"name": "svc-igb"},
        {"name": "svc-igb", "payload": "info", "payload_hex": "696e666f"},
        {"name": "svc-igb", "payload_hex": "abc"},
        {"name": "svc-igb", "payload_hex": "0g"},
    ):
        bad = post_json(client, "/drivers/service/call", bad_body, expected=422)
        assert not bad["ok"], (bad_body, bad)

    # Query NIC info and exchange 2 lossless binary L2 Ethernet frames on SAME instance_id.
    info_rep = service_call_and_wait(client, "svc-igb", "info")
    assert info_rep["instance_id"] == inst1, info_rep
    assert f"IGB_INFO mac={NIC_MAC_STR} link=1" in info_rep["payload"], info_rep
    assert "iova=0x10000 mapped=65536" in info_rep["payload"], info_rep
    assert bytes.fromhex(info_rep["payload_hex"]) == info_rep["payload"].encode(), info_rep

    for seq in (1, 2):
        frame = make_eth_frame(b"CRANOS-IGB-BIN-", seq)
        rep = service_call_hex_and_wait(client, "svc-igb", frame)
        assert rep["instance_id"] == inst1, rep
        expected = expected_peer_reply(frame)
        assert rep["payload_hex"] == expected.hex(), (rep, expected.hex())
    assert len(peer.snapshot_received()) == 3
    info_after = service_call_and_wait(client, "svc-igb", "info")
    assert info_after["instance_id"] == inst1, info_after
    assert "tx=2 rx=2 " in info_after["payload"], info_after
    irq_match = re.search(r"\birqs=(\d+)\b", info_after["payload"])
    assert irq_match and int(irq_match.group(1)) >= 2, info_after

    # Concurrent trial targeting `igb` while `svc-igb` holds it must fail closed (exclusivity).
    conflict_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "igb-conflict",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x8086, "device_id": 0x10C9},
            "dma_budget_bytes": 65536,
            "capabilities": igb_capabilities(igb_b, igb_d, igb_f),
            "args": ["drvprobe", "pci_igb_probe"],
        },
    )
    conflict_res = wait_driver_job(client, conflict_job["id"])
    assert not conflict_res["passed"], conflict_res
    assert "already reserved" in (conflict_res.get("error") or ""), conflict_res
    print(
        f"PASS [{label}] svc-igb served info + 2 lossless binary Ethernet frames (irqs={irq_match.group(1)}) & enforced PCI exclusivity on instance={inst1}",
        flush=True,
    )

    # 4. Inject `#UD` crash while NIC rings + Bus Master are live -> prove REAL PCIe FLR recovery
    #    (flr_attempted=1, flr_ok=true, quarantined=false) + automatic restart + live wire TX/RX!
    crash_call = post_json(client, "/drivers/service/call", {"name": "svc-igb", "payload": "crash"})
    assert crash_call["ok"], crash_call
    svc_after_crash = wait_service_state(client, "svc-igb", state="running", min_instance_id=inst1 + 1)
    inst2 = svc_after_crash["instance_id"]
    assert svc_after_crash["restarts"] == 1 and svc_after_crash["faults"] == 1, svc_after_crash
    assert svc_after_crash["last_flr_attempted"] == 1 and svc_after_crash["last_flr_ok"], svc_after_crash
    assert svc_after_crash["last_iommu_quarantined"] is False, svc_after_crash
    assert svc_after_crash["last_leaked_bytes"] == 0, svc_after_crash
    crash_rep = get_json(client, f"/drivers/service/reply?name=svc-igb&id={crash_call['req_id']}")
    assert not crash_rep["ok"] and not crash_rep["pending"], crash_rep

    frame_post_flr = make_eth_frame(b"POST-FLR-CRASH-", 3)
    rep_post_flr = service_call_hex_and_wait(client, "svc-igb", frame_post_flr)
    assert rep_post_flr["instance_id"] == inst2, rep_post_flr
    assert rep_post_flr["payload_hex"] == expected_peer_reply(frame_post_flr).hex(), rep_post_flr
    print(
        f"PASS [{label}] svc-igb #UD crash recovered via PCIe FLR (instance {inst1}->{inst2}, restarts=1) & passed live Ethernet frame",
        flush=True,
    )

    # 5. Mid-op cancel + stop while NIC is active -> prove REAL PCIe FLR clean stop (NOT quarantined,
    #    unlike legacy non-FLR devices) and clean manual restart afterwards.
    wait_call = post_json(client, "/drivers/service/call", {"name": "svc-igb", "payload": "rx_wait"})
    assert wait_call["ok"], wait_call
    wait_inflight(client, "svc-igb")
    cancel = post_json(
        client,
        "/drivers/service/cancel_call",
        {"name": "svc-igb", "req_id": wait_call["req_id"]},
    )
    assert cancel["ok"] and cancel["cancelled"] is True, cancel
    stopped = post_json(client, "/drivers/service/stop", {"name": "svc-igb"})
    assert stopped["ok"] and stopped["was_running"] is True, stopped
    assert stopped["state"] == "stopped" and stopped["iommu_quarantined"] is False, stopped
    assert stopped["flr_attempted"] == 1 and stopped["flr_ok"] is True, stopped
    assert stopped["active_grants_after"] == 0 and stopped["leaked_bytes"] == 0, stopped
    assert stopped["allocated_bytes"] == 0, stopped

    restarted = post_json(client, "/drivers/service/start", {"name": "svc-igb"})
    assert restarted["ok"] and restarted["instance_id"] > inst2, restarted
    frame_restarted = make_eth_frame(b"POST-STOP-START", 4)
    rep_restarted = service_call_hex_and_wait(client, "svc-igb", frame_restarted)
    assert rep_restarted["payload_hex"] == expected_peer_reply(frame_restarted).hex(), rep_restarted
    print(
        f"PASS [{label}] svc-igb mid-op cancel+stop cleaned via PCIe FLR (quarantined=false, allocated=0) & restarted cleanly",
        flush=True,
    )


def exercise_boot2(port: int, label: str, peer: EthernetEchoPeer):
    client = CranosClient("127.0.0.1", port)
    # 1. Cold reboot with NO LLM: `svc-igb` must auto-start persistently and exchange a live frame.
    svc = wait_service_state(client, "svc-igb", state="running", timeout_s=20.0)
    assert svc["running"] and svc["iommu_active"] and svc["active_grants"] >= 3, svc
    receipts = get_json(client, "/drivers/receipts")["receipts"]
    assert any(
        r["action"] == "boot_service_start" and r["driver"] == "svc-igb" and r["ok"]
        for r in receipts
    ), receipts

    before_cnt = len(peer.snapshot_received())
    frame_boot2 = make_eth_frame(b"BOOT2-AUTOSTART", 5)
    rep = service_call_hex_and_wait(client, "svc-igb", frame_boot2)
    assert rep["payload_hex"] == expected_peer_reply(frame_boot2).hex(), rep
    assert len(peer.snapshot_received()) == before_cnt + 1
    info_rep = service_call_and_wait(client, "svc-igb", "info")
    assert "tx=1 rx=1" in info_rep["payload"], info_rep
    print(
        f"PASS [{label}] Boot 2 autostarted svc-igb without LLM & passed live binary Ethernet TX/RX",
        flush=True,
    )

    # 2. Trigger hostile out-of-bounds TX DMA (`iova_base + 65536`) -> hardware AMD-Vi / Intel VT-d
    #    must raise IO_PAGE_FAULT, kernel proactive watcher must kill + FLR + permanently quarantine
    #    `svc-igb`, while host `eth0` keeps serving HTTP `:8080`.
    oob_call = post_json(client, "/drivers/service/call", {"name": "svc-igb", "payload": "oob"})
    assert oob_call["ok"], oob_call
    q_svc = wait_service_state(client, "svc-igb", state="quarantined", timeout_s=20.0)
    assert not q_svc["running"] and q_svc["last_iommu_quarantined"] is True, q_svc
    assert q_svc["last_flr_attempted"] == 1 and q_svc["last_flr_ok"] is True, q_svc
    assert q_svc["last_leaked_bytes"] == 0, q_svc
    oob_rep = get_json(client, f"/drivers/service/reply?name=svc-igb&id={oob_call['req_id']}")
    assert not oob_rep["ok"] and "hardware IOMMU fault" in (oob_rep.get("error") or ""), oob_rep

    retry = post_json(client, "/drivers/service/start", {"name": "svc-igb"}, expected=422)
    assert not retry["ok"] and "quarantined" in retry.get("error", ""), retry

    # Verify host `eth0` and kernel remain completely healthy with zero leaked Ring-3 pages.
    final_st = get_json(client, "/drivers")
    assert final_st["ok"] and final_st["services_running"] == 0, final_st
    assert final_st["allocated_bytes"] == 0, final_st
    assert find_service(final_st, "svc-igb")["state"] == "quarantined", final_st
    print(
        f"PASS [{label}] Boot 2 hostile OOB TX DMA caught by hardware IOMMU, FLR-reset & permanently quarantined while host eth0 stayed healthy",
        flush=True,
    )


def run_backend(tmp: Path, efi: Path, driver: Path, iommu: str):
    label = "AMD-Vi" if iommu == "amd" else "Intel-VT-d"
    sub = tmp / iommu
    sub.mkdir()
    image = sub / "boot.img"
    build_image(
        str(efi),
        str(image),
        None,
        extra_esp_files=[("DRVPROBE.ELF", str(driver))],
        net_cfg=NETWORK,
    )
    peer = EthernetEchoPeer()
    try:
        iommu_dev = amd_iommu_device_arg() if iommu == "amd" else "intel-iommu,intremap=off"
        devices = (
            "-device",
            iommu_dev,
            "-netdev",
            f"socket,id=drvnet,connect=127.0.0.1:{peer.port}",
            "-device",
            f"igb,addr={PCI_IGB_SLOT:#x},netdev=drvnet,mac={NIC_MAC_STR}",
        )
        boot1 = sub / "boot1"
        boot1.mkdir()
        probe(
            boot1,
            image,
            extra_devices=devices,
            exercise=lambda port: exercise_boot1(port, label, peer),
        )
        boot2 = sub / "boot2"
        boot2.mkdir()
        probe(
            boot2,
            image,
            extra_devices=devices,
            exercise=lambda port: exercise_boot2(port, label, peer),
        )
    finally:
        peer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument(
        "--iommu",
        choices=("amd", "intel", "both"),
        default="both",
        help="Hardware IOMMU backend(s) to verify (default: both)",
    )
    args = parser.parse_args()
    backends = ("amd", "intel") if args.iommu == "both" else (args.iommu,)
    with tempfile.TemporaryDirectory(prefix="cranos-igb-nic-") as directory:
        tmp = Path(directory)
        for backend in backends:
            run_backend(tmp, args.efi, args.driver, backend)


if __name__ == "__main__":
    main()
