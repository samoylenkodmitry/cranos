#!/usr/bin/env python3
"""Probe disconnected boot, DHCP retries, late link recovery and multi-NIC isolation under KVM."""
import argparse
import json
from pathlib import Path
import socket
import tempfile
import time
import urllib.error

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_boot_timing import record
from test_cranos_ctl import run_tests as run_cranos_ctl_tests
from test_disk_faults_boot import Monitor
from test_task_boot import probe


def run(efi, mode):
    with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX) as sock:
        tmp = Path(directory)
        image = tmp / "desktop.img"
        fallback = "ip=10.0.2.42 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
        build_image(str(efi), str(image), None, net_cfg=fallback if mode in ("static", "late") else None)
        isolated = mode in ("static", "retry", "early")
        port_a = None
        if mode == "multi":
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port_a = s.getsockname()[1]
        monitor = None

        def start(path):
            nonlocal monitor
            sock.settimeout(5)
            deadline = time.monotonic() + 10
            while True:
                try:
                    sock.connect(str(path))
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    assert time.monotonic() < deadline
                    time.sleep(.02)
            monitor = Monitor(sock, sock.makefile("rb"))
            if mode == "late":
                monitor.call("set_link", name="first", up=False)
            if not isolated and mode != "multi":
                monitor.call("set_link", name="ethernet", up=False)
            monitor.call("cont")
            if mode == "early":
                # The kernel has configured PS/2. Queue a real key during
                # first paint, before the guest can accept remote input.
                wait("[sandbox] exchange verified", timeout=90, interval=.002)
                monitor.call("send-key", keys=[{"type": "qcode", "data": "f9"}])

        def wait(marker, count=1, timeout=10, interval=.025):
            end = time.monotonic() + timeout
            while True:
                text = (tmp / "serial.log").read_text(errors="replace")
                if text.count(marker) >= count and text.endswith("\n"):
                    return text
                assert time.monotonic() < end, (marker, text[-500:])
                time.sleep(interval)

        def check(port):
            if mode == "multi":
                run_cranos_ctl_tests()
                wait("DHCP lease IP=10.0.3.15", timeout=20)
                wait("DHCP lease IP=10.0.2.15", timeout=20)
                client_a = CranosClient("127.0.0.1", port_a)
                client_b = CranosClient("127.0.0.1", port)
                ha = json.loads(client_a.get("/health")[0].decode())
                hb = json.loads(client_b.get("/health")[0].decode())
                assert ha["status"] == "ok" and hb["status"] == "ok", (ha, hb)
                by_ip = {i["ip"]: i for i in hb["interfaces"]}
                assert "10.0.3.15" in by_ip and "10.0.2.15" in by_ip, hb["interfaces"]
                eth_a_name = by_ip["10.0.3.15"]["name"]
                eth_b_name = by_ip["10.0.2.15"]["name"]
                assert eth_a_name != eth_b_name, hb["interfaces"]
                # Drop link on first NIC; second NIC must keep its IP and serve HTTP + ICMP.
                monitor.call("set_link", name="first", up=False)
                wait(f"Interface {eth_a_name} link DOWN", timeout=10)
                # Cross the send window and compact the queue during one reply, then verify
                # HTTP/1.1 persistent keep-alive reuses the same TCP connection across requests
                # (including multi-megabyte transfers) and still honors explicit Connection: close.
                conns_before = client_b.connect_count
                data, bench_hdrs = client_b.get("/bench.bin?mb=2", timeout=20)
                block = bytes((i * 31 ^ 0xA5) & 255 for i in range(256))
                assert data == block * 8192, f"wrong download on {eth_b_name} ({len(data)} bytes)"
                assert bench_hdrs.get("Connection", "").lower() == "keep-alive", bench_hdrs
                for _ in range(4):
                    _, h_hdrs = client_b.get("/health", timeout=15)
                    assert h_hdrs.get("Connection", "").lower() == "keep-alive", h_hdrs
                assert client_b.connect_count == conns_before, (
                    f"expected persistent keep-alive reuse, connects grew {conns_before} -> {client_b.connect_count}"
                )
                _, close_hdrs = client_b.get("/health", timeout=15, headers={"Connection": "close"})
                assert close_hdrs.get("Connection", "").lower() == "close", close_hdrs
                print("PASS 2 MiB download + HTTP/1.1 keep-alive reuse + Connection: close on remaining interface", flush=True)
                # Verify a client that opens all 24 server slots and sends nothing cannot hold
                # every place or starve a real HTTP client.
                silent_socks = []
                try:
                    for _ in range(26):
                        silent_socks.append(socket.create_connection(("127.0.0.1", port), timeout=5))
                    time.sleep(0.25)
                    probe_client = CranosClient("127.0.0.1", port)
                    try:
                        h_probe = json.loads(probe_client.get("/health", timeout=10)[0].decode())
                        assert h_probe["status"] == "ok", h_probe
                    finally:
                        probe_client.close()
                finally:
                    for sock_item in silent_socks:
                        try:
                            sock_item.close()
                        except OSError:
                            pass
                print("PASS silent 26-socket client cannot starve HTTP server", flush=True)
                hb2 = json.loads(client_b.get("/health")[0].decode())
                by_name = {i["name"]: i for i in hb2["interfaces"]}
                assert not by_name[eth_a_name]["link_up"] and by_name[eth_a_name]["ip"] == "0.0.0.0", by_name
                assert by_name[eth_b_name]["link_up"] and by_name[eth_b_name]["ip"] == "10.0.2.15", by_name
                status, body = client_b.post_json("/tool", {"name": "net_diag", "action": "ping",
                                                            "target": "10.0.2.2"})
                assert status == 200 and "/4 replies" in body and "0/4 replies" not in body, body
                # Bring first NIC back up; DHCP must rebind it independently.
                monitor.call("set_link", name="first", up=True)
                wait("DHCP lease IP=10.0.3.15", count=2, timeout=20)
                ha3 = json.loads(client_a.get("/health")[0].decode())
                by_name3 = {i["name"]: i for i in ha3["interfaces"]}
                assert by_name3[eth_a_name]["link_up"] and by_name3[eth_a_name]["ip"] == "10.0.3.15", by_name3
                assert by_name3[eth_b_name]["link_up"] and by_name3[eth_b_name]["ip"] == "10.0.2.15", by_name3
                # Verify Wi-Fi API fails cleanly without hardware and private WIFI.KEY / WIFI.BAK /
                # implicit-backup-colliding paths are inaccessible across HTTP and tools.
                wstatus = json.loads(client_b.get("/wifi/status")[0].decode())
                assert wstatus["available"] is False and wstatus["state"] == "unavailable", wstatus
                sc_code, _ = client_b.post_json("/wifi/scan", {})
                assert sc_code == 503, sc_code
                for secret_url in (
                    "/esp/read?path=/esp/EFI/cranos/WIFI.KEY",
                    "/esp/read?path=/esp/EFI/cranos/WIFI.BAK",
                    "/esp/read?path=/EFI/cranos/wifi.bak",
                    "/esp/read?path=/EFI/cranos/WIFI.KEY.BAK",
                    "/fs?path=/esp/EFI/cranos/WIFI.KEY",
                    "/fs?path=/esp/EFI/cranos/WIFI.BAK",
                ):
                    try:
                        client_b.get(secret_url)
                        raise AssertionError(f"expected 403 for {secret_url}")
                    except urllib.error.HTTPError as e:
                        assert e.code == 403, (secret_url, e.code)
                for write_path in (
                    "/esp/EFI/cranos/WIFI.KEY",
                    "/esp/EFI/cranos/WIFI.BAK",
                    "/esp/EFI/cranos/WIFI.TXT",
                    "/esp/EFI/cranos/sub/../WIFI.TXT",
                ):
                    wr_code, _ = client_b.post_json(
                        "/esp/write",
                        {"path": write_path, "content": "x", "confirm": True},
                    )
                    assert wr_code == 403, (write_path, wr_code)
                # Unrelated WIFI.TXT outside /esp/EFI/cranos must NOT be blocked as a secret path.
                try:
                    client_b.get("/esp/read?path=/esp/docs/WIFI.TXT")
                except urllib.error.HTTPError as e:
                    assert e.code == 404, ("/esp/docs/WIFI.TXT read", e.code)
                wr_ok_code, _ = client_b.post_json(
                    "/esp/write",
                    {"path": "/esp/docs/WIFI.TXT", "content": "x", "confirm": True},
                )
                assert wr_ok_code != 403, ("/esp/docs/WIFI.TXT write", wr_ok_code)
                for tool_req in (
                    {"name": "esp_rescue", "action": "read", "path": "/esp/EFI/cranos/WIFI.KEY"},
                    {"name": "esp_rescue", "action": "read", "path": "/esp/EFI/cranos/WIFI.BAK"},
                    {"name": "esp_rescue", "action": "write", "path": "/esp/EFI/cranos/WIFI.TXT", "content": "x"},
                ):
                    t_code, t_body = client_b.post_json("/tool", tool_req)
                    assert t_code == 200 and "access denied" in t_body, (tool_req, t_code, t_body)
                w_code, w_body = client_b.post_json("/tool", {"name": "wifi", "action": "status"})
                w_tool = json.loads(w_body)
                w_inner = json.loads(w_tool["result"])
                assert w_code == 200 and w_tool["ok"] is True and w_inner["available"] is False, (w_code, w_body)
                # Ensure synthetic passphrase passed to LLM wifi tool is rejected and never echoed.
                synthetic_secret = "SYNTHETIC-TEST-SECRET-9999"
                wp_code, wp_body = client_b.post_json(
                    "/tool",
                    {
                        "name": "wifi",
                        "action": "connect",
                        "ssid": "TestNet",
                        "passphrase": synthetic_secret,
                    },
                )
                assert wp_code == 200 and synthetic_secret not in wp_body and "model transcripts" in wp_body, (wp_code, wp_body)
                # Ensure synthetic passphrase passed to POST /wifi/connect is never echoed back on error.
                wc_code, wc_body = client_b.post_json(
                    "/wifi/connect",
                    {"ssid": "TestNet", "passphrase": synthetic_secret},
                )
                assert wc_code == 400 and synthetic_secret not in wc_body, (wc_code, wc_body)
                print("PASS multi dual-NIC concurrent DHCP + link-down isolation + Wi-Fi/secret gates", flush=True)
                return

            boot = record(wait("[BOOT_US]"), "BOOT_US")
            elapsed = int(boot["network"]) - int(boot["audio"])
            assert 0 <= elapsed < 500_000, (mode, elapsed)
            if mode == "static":
                wait("Static IPv4 fallback active IP=10.0.2.42")
            if mode == "late":
                # Both links stay down past the fast polling window. Neither
                # interface should claim the configured fallback yet.
                time.sleep(4.6)
                assert "Static IPv4 fallback active" not in (tmp / "serial.log").read_text(errors="replace")
            if mode == "retry":
                # Include the first background retry and both reply deadlines.
                time.sleep(5.2)
            if mode != "early":
                monitor.call("send-key", keys=[{"type": "qcode", "data": "f9"}])
            text = wait('"System & Triage"@(')
            if mode == "early":
                assert text.index("[DESKTOP_FRAME]") < text.index("[BOOT_INPUT_US]") < text.index("[ahci] Ready")
                assert text.index('"System & Triage"@(') < text.index("[ahci] Ready")
            gap = int(record(text, "BOOT_INPUT_US")["max_dispatch_gap"])
            assert 0 < gap < 500_000, (mode, gap)
            assert "DHCP lease IP=" not in text
            if not isolated:
                monitor.call("set_link", name="ethernet", up=True)
                wait("DHCP lease IP=10.0.2.15")
                client = CranosClient("127.0.0.1", port)
                assert b"10.0.2.15" in client.get("/health")[0]
                status, body = client.post_json("/tool", {"name": "net_diag", "action": "renew"})
                assert status == 200 and "DHCP renewal started" in body, body
                wait("DHCP lease IP=10.0.2.15", count=2)
                status, body = client.post_json("/tool", {"name": "net_diag", "action": "ping",
                                                         "target": "10.0.2.2"})
                assert status == 200 and "/4 replies" in body and "0/4 replies" not in body, body
            print("PASS", mode, "network_us", elapsed, "max_dispatch_gap_us", gap, flush=True)

        if mode == "multi":
            extra = (
                "-netdev",
                f"user,id=na,restrict=on,net=10.0.3.0/24,dhcpstart=10.0.3.15,hostfwd=tcp:127.0.0.1:{port_a}-:8080",
                "-device",
                "e1000,id=first,netdev=na,mac=52:54:00:12:34:31,romfile=",
            )
        elif mode == "late":
            extra = (
                "-netdev",
                "hubport,id=h,hubid=1",
                "-device",
                "e1000,id=first,netdev=h,mac=52:54:00:12:34:21,romfile=",
            )
        else:
            extra = ()
        # OVMF can stall before the first kernel message with KVM's in-kernel
        # interrupt controller. Use the same split as the offline NVMe boot.
        probe(tmp, image, exercise=check, before_start=start, split_irqchip=True,
              extra_devices=extra,
              netdev="hubport,id=n,hubid=0" if isolated else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--cases", nargs="*", default=["early", "late", "link", "retry", "static", "multi"])
    args = parser.parse_args()
    for case in args.cases:
        run(args.efi, case)
