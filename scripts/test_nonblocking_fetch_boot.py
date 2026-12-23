#!/usr/bin/env python3
"""KVM regression test proving Web Reader / HTTP fetches never block the desktop loop.

Starts a local HTTP server reachable from the guest over QEMU user-mode networking
(`10.0.2.2`), holds two concurrent fetches on an event until both arrive at the server
and both `/health` checks and real Launcher open/close transitions complete, verifies
both fetches succeed once released, and verifies TCP RST closes the upstream socket
before a follow-up fetch runs.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def start_mock_http_server():
    slow_started = threading.Event()
    slow2_started = threading.Event()
    release_slow = threading.Event()
    hang_started = threading.Event()
    hang_closed = threading.Event()
    release_hang = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/slow2"):
                slow2_started.set()
                release_slow.wait(timeout=10.0)
                body = b"<!DOCTYPE html><html><body><p>Second concurrent OK</p></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/slow"):
                slow_started.set()
                release_slow.wait(timeout=10.0)
                body = (
                    b"<!DOCTYPE html><html><head><title>Async Test</title></head>"
                    b"<body><h1>Hello Nonblocking CranOS</h1>"
                    b"<p>Fetched cooperatively across desktop frames.</p></body></html>"
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/fast"):
                body = b"<!DOCTYPE html><html><body><p>Fast OK</p></body></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/hang"):
                hang_started.set()
                self.connection.settimeout(0.1)
                end = time.monotonic() + 4.0
                while time.monotonic() < end and not release_hang.is_set():
                    try:
                        data = self.connection.recv(1)
                        if not data:
                            hang_closed.set()
                            return
                    except socket.timeout:
                        continue
                    except OSError:
                        hang_closed.set()
                        return
                try:
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(b"ok")
                except OSError:
                    hang_closed.set()
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, port, slow_started, slow2_started, release_slow, hang_started, hang_closed, release_hang


def get_json(port: int, path: str, *, timeout: float = 15.0):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_launcher(desktop: Desktop, expected: bool, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = desktop.get("/desktop")
        if last.get("launcher") is expected:
            return
        time.sleep(0.02)
    raise AssertionError(f"launcher did not reach {expected}; last={last}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    (
        server,
        srv_port,
        slow_started,
        slow2_started,
        release_slow,
        hang_started,
        hang_closed,
        release_hang,
    ) = start_mock_http_server()
    try:
        with tempfile.TemporaryDirectory(prefix="cranos-async-fetch-") as folder:
            tmp = Path(folder)
            esp = tmp / "esp.img"
            build_image(str(args.efi), str(esp), None, self_test=False, net_cfg=NET_CFG)

            def exercise(port: int) -> None:
                # 1. Start TWO fetches concurrently and hold both on `release_slow`.
                #    Both must reach the mock server simultaneously (proving real overlap).
                slow_url = urllib.parse.quote(f"http://10.0.2.2:{srv_port}/slow", safe="")
                slow2_url = urllib.parse.quote(f"http://10.0.2.2:{srv_port}/slow2", safe="")
                fetch_box: dict[str, object] = {}
                fetch2_box: dict[str, object] = {}

                def run_slow(url: str, box: dict[str, object]):
                    try:
                        t0 = time.monotonic()
                        box["resp"] = get_json(port, f"/search/fetch?url={url}", timeout=15.0)
                        box["elapsed"] = time.monotonic() - t0
                    except Exception as exc:
                        box["err"] = exc

                worker = threading.Thread(target=run_slow, args=(slow_url, fetch_box), daemon=True)
                worker2 = threading.Thread(target=run_slow, args=(slow2_url, fetch2_box), daemon=True)
                worker.start()
                worker2.start()
                try:
                    assert slow_started.wait(timeout=8.0), "guest never reached mock /slow server"
                    assert slow2_started.wait(timeout=8.0), "guest never reached mock /slow2 server"

                    # 2. While BOTH fetches remain held on the remote server, prove `/health`
                    #    stays fast (< 250 ms) and real Launcher open/close transitions succeed.
                    max_health_ms = 0.0
                    for _ in range(6):
                        t0 = time.monotonic()
                        health = get_json(port, "/health", timeout=2.0)
                        dt_ms = (time.monotonic() - t0) * 1000.0
                        assert health.get("status") == "ok", health
                        max_health_ms = max(max_health_ms, dt_ms)
                        time.sleep(0.05)
                    assert max_health_ms < 250.0, (
                        f"/health stalled during slow fetches: max={max_health_ms:.1f} ms"
                    )

                    desktop = Desktop(CranosClient("127.0.0.1", port), None)
                    assert desktop.get("/desktop").get("launcher") is False
                    t_click = time.monotonic()
                    launcher = desktop.center(desktop.control(tag="dock:launcher"))
                    desktop.click(launcher)
                    wait_launcher(desktop, True)
                    desktop.click(launcher)
                    wait_launcher(desktop, False)
                    click_ms = (time.monotonic() - t_click) * 1000.0
                    assert click_ms < 1500.0, f"desktop toggle stalled during fetch: {click_ms:.1f} ms"
                    assert worker.is_alive() and worker2.is_alive(), (
                        "held fetches returned before release_slow was set"
                    )
                finally:
                    release_slow.set()

                # 3. Verify BOTH released fetches complete cleanly with expected Markdown.
                worker.join(timeout=10.0)
                worker2.join(timeout=10.0)
                assert not worker.is_alive() and not worker2.is_alive(), "slow fetches timed out"
                assert "err" not in fetch_box, f"slow fetch 1 failed: {fetch_box.get('err')}"
                assert "err" not in fetch2_box, f"slow fetch 2 failed: {fetch2_box.get('err')}"
                resp = fetch_box["resp"]
                resp2 = fetch2_box["resp"]
                assert isinstance(resp, dict) and resp.get("ok") is True, resp
                assert isinstance(resp2, dict) and resp2.get("ok") is True, resp2
                assert resp.get("status") == 200 and resp2.get("status") == 200, (resp, resp2)
                assert "Hello Nonblocking CranOS" in resp.get("content", ""), resp
                assert "Second concurrent OK" in resp2.get("content", ""), resp2

                # 4. Abort an in-flight /hang request with TCP RST and verify the guest closes
                #    its upstream /hang connection promptly before running a follow-up /fast fetch.
                hang_url = urllib.parse.quote(f"http://10.0.2.2:{srv_port}/hang", safe="")
                raw_sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
                raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                raw_sock.sendall(
                    f"GET /search/fetch?url={hang_url} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n".encode()
                )
                assert hang_started.wait(timeout=8.0), "guest never reached mock /hang server"
                t_rst = time.monotonic()
                raw_sock.close()  # triggers TCP RST
                assert hang_closed.wait(timeout=3.0), (
                    "guest did not close upstream /hang connection after client RST"
                )
                rst_close_ms = (time.monotonic() - t_rst) * 1000.0

                fast_url = urllib.parse.quote(f"http://10.0.2.2:{srv_port}/fast", safe="")
                t_fast = time.monotonic()
                fast_resp = get_json(port, f"/search/fetch?url={fast_url}", timeout=5.0)
                fast_ms = (time.monotonic() - t_fast) * 1000.0
                assert fast_resp.get("ok") is True and "Fast OK" in fast_resp.get("content", ""), fast_resp
                assert fast_ms < 1500.0, f"follow-up /fast fetch took too long: {fast_ms:.1f} ms"

                print(
                    f"PASS non-blocking fetch: max_health={max_health_ms:.1f}ms "
                    f"launcher_toggle={click_ms:.1f}ms rst_close={rst_close_ms:.1f}ms "
                    f"post_rst_fast={fast_ms:.1f}ms",
                    flush=True,
                )

            probe(tmp, esp, exercise=exercise, allow_web=True)
            print("NONBLOCKING_FETCH_PASS", flush=True)
    finally:
        release_slow.set()
        release_hang.set()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
