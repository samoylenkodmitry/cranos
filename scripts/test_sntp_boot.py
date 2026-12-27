#!/usr/bin/env python3
"""KVM regression test proving non-blocking SNTP network time sync.

Boot 1 (`ntp=10.0.2.2:<port>`, hardware RTC pinned to 2021-03-14T08:15:00Z):
  1. Captures the first automatic SNTPv4 request after the network comes up and holds it while
     proving `/health` stays fast and Launcher open/close never stalls.
  2. Sends three invalid replies (wrong Originate Timestamp, Stratum 0 Kiss-o'-Death, LI=3
     unsynchronized) and proves all three are actively rejected while the clock stays on RTC.
  3. Sends one valid Stratum-2 RFC 4330 reply for 2028-11-20T16:42:10Z (with T2/T3 reflecting
     the server hold duration). The time is years away, so the clock stays until the second reply of
     the only server. Then `GET /time`, desktop clock, calendar month, and screenshot filename switch
     to 2028-11-20 while `rtc_unix` stays untouched in 2021 UTC. A third request does not follow.

Boot 2 (`ntp=off`, hardware RTC pinned to 2021-03-14T08:15:00Z):
  Proves disabling network time sends zero SNTP packets and falls back cleanly to hardware RTC.

Boot 3 (two servers, hardware RTC some minutes from the time of the first one):
  One reply sets the clock and nobody asks the second server. The settings name the source of the time.
  The person turns the time servers off. The next start asks nobody until the person turns them on.

Boot 4 (two servers, hardware RTC wrong by a day):
  The servers disagree, so the clock stays. It changes when both give one time at a later question.

Boot 5 (two servers that give a time before the build of this CranOS):
  Both agree and the clock stays.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
from pathlib import Path
import re
import socket
import struct
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_settings_boot import wait
from test_task_boot import probe

RTC = ("-rtc", "base=2021-03-14T08:15:00")
RTC_DT = datetime.datetime(2021, 3, 14, 8, 15, 0, tzinfo=datetime.timezone.utc)
RTC_UNIX = int(RTC_DT.timestamp())
TARGET_DT = datetime.datetime(2028, 11, 20, 16, 42, 10, tzinfo=datetime.timezone.utc)
TARGET_UNIX = int(TARGET_DT.timestamp())
NTP_UNIX_EPOCH_DELTA = 2_208_988_800


def unix_to_ntp(ts: float) -> tuple[int, int]:
    whole = int(ts)
    frac = int((ts - whole) * (1 << 32)) & 0xFFFF_FFFF
    return (whole + NTP_UNIX_EPOCH_DELTA) & 0xFFFF_FFFF, frac


def build_sntp_reply(
    *,
    li: int,
    vn: int,
    mode: int,
    stratum: int,
    orig: bytes,
    t2_ts: float,
    t3_ts: float,
) -> bytes:
    pkt = bytearray(48)
    pkt[0] = ((li & 0x03) << 6) | ((vn & 0x07) << 3) | (mode & 0x07)
    pkt[1] = stratum & 0xFF
    pkt[24:32] = orig
    t2_s, t2_f = unix_to_ntp(t2_ts)
    t3_s, t3_f = unix_to_ntp(t3_ts)
    struct.pack_into("!IIII", pkt, 32, t2_s, t2_f, t3_s, t3_f)
    return bytes(pkt)


class MockSntpServer:
    def __init__(self, *, respond: bool) -> None:
        self.respond = respond
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.05)
        self.port = self.sock.getsockname()[1]
        self.stop_event = threading.Event()
        self.request_seen = threading.Event()
        self.send_bad = threading.Event()
        self.send_good = threading.Event()
        self.requests: list[tuple[bytes, tuple[str, int], float]] = []
        self.first_mono = 0.0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def request_count(self) -> int:
        with self._lock:
            return len(self.requests)

    def _serve(self) -> None:
        handled_first = False
        while not self.stop_event.is_set():
            try:
                data, addr = self.sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break
            rx_mono = time.monotonic()
            with self._lock:
                self.requests.append((data, addr, rx_mono))
            if handled_first and self.respond:
                now = TARGET_UNIX + rx_mono - self.first_mono
                self.sock.sendto(
                    build_sntp_reply(li=0, vn=4, mode=4, stratum=2, orig=data[40:48], t2_ts=now, t3_ts=now), addr
                )
            if self.respond and not handled_first and len(data) == 48 and (data[0] & 0x07) == 3:
                handled_first = True
                self.first_mono = rx_mono
                self.request_seen.set()
                threading.Thread(
                    target=self._respond_once,
                    args=(data, addr, rx_mono),
                    daemon=True,
                ).start()

    def _respond_once(self, req: bytes, addr: tuple[str, int], rx_mono: float) -> None:
        orig = req[40:48]
        if not self.send_bad.wait(timeout=10.0) or self.stop_event.is_set():
            return
        spoof_orig = bytearray(orig)
        spoof_orig[-1] ^= 0x01
        bad_replies = [
            build_sntp_reply(
                li=0,
                vn=4,
                mode=4,
                stratum=2,
                orig=bytes(spoof_orig),
                t2_ts=float(TARGET_UNIX),
                t3_ts=float(TARGET_UNIX),
            ),
            build_sntp_reply(
                li=0,
                vn=4,
                mode=4,
                stratum=0,
                orig=orig,
                t2_ts=float(TARGET_UNIX),
                t3_ts=float(TARGET_UNIX),
            ),
            build_sntp_reply(
                li=3,
                vn=4,
                mode=4,
                stratum=2,
                orig=orig,
                t2_ts=float(TARGET_UNIX),
                t3_ts=float(TARGET_UNIX),
            ),
        ]
        for pkt in bad_replies:
            try:
                self.sock.sendto(pkt, addr)
            except OSError:
                return

        if not self.send_good.wait(timeout=10.0) or self.stop_event.is_set():
            return
        proc_dt = max(0.0, time.monotonic() - rx_mono)
        good = build_sntp_reply(
            li=0,
            vn=4,
            mode=4,
            stratum=2,
            orig=orig,
            t2_ts=float(TARGET_UNIX),
            t3_ts=float(TARGET_UNIX) + proc_dt,
        )
        try:
            self.sock.sendto(good, addr)
        except OSError:
            pass

    def close(self) -> None:
        self.stop_event.set()
        self.send_bad.set()
        self.send_good.set()
        try:
            self.sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def wait_launcher(desktop: Desktop, expected: bool, *, timeout: float = 2.0) -> None:
    wait(
        lambda: desktop.get("/desktop").get("launcher") is expected,
        lambda: (expected, desktop.get("/desktop")),
        timeout=timeout,
    )


def run_sync_boot(tmp: Path, efi: Path) -> None:
    server = MockSntpServer(respond=True)
    server.start()
    try:
        esp = tmp / "esp-sync.img"
        net_cfg = f"ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3 ntp=10.0.2.2:{server.port}"
        build_image(str(efi), str(esp), None, self_test=False, net_cfg=net_cfg)

        def exercise(port: int) -> None:
            desktop = Desktop(CranosClient("127.0.0.1", port), None)
            assert server.request_seen.wait(timeout=10.0), "guest never sent initial SNTP request"
            req_pkt = server.requests[0][0]
            assert len(req_pkt) == 48 and req_pkt[0] == 0x23, (len(req_pkt), hex(req_pkt[0]))
            assert req_pkt[40:48] != b"\x00" * 8, "SNTP transmit nonce must be non-zero"

            # 1. While the server holds the reply, prove desktop + HTTP API never block.
            max_health_ms = 0.0
            for _ in range(4):
                t0 = time.monotonic()
                health = desktop.get("/health")
                dt_ms = (time.monotonic() - t0) * 1000.0
                assert health.get("status") == "ok", health
                max_health_ms = max(max_health_ms, dt_ms)
            assert max_health_ms < 250.0, f"/health stalled during SNTP wait: {max_health_ms:.1f}ms"

            t_click = time.monotonic()
            launcher = desktop.center(desktop.control(tag="dock:launcher"))
            desktop.click(launcher)
            wait_launcher(desktop, True)
            desktop.click(launcher)
            wait_launcher(desktop, False)
            click_ms = (time.monotonic() - t_click) * 1000.0
            assert click_ms < 1500.0, f"launcher stalled during SNTP wait: {click_ms:.1f}ms"

            before = desktop.get("/time")
            assert before["synced"] is False and before["syncs"] == 0, before
            assert abs(before["rtc_unix"] - RTC_UNIX) <= 120, before

            # 2. Send 3 invalid replies and verify all 3 are rejected without changing clock.
            server.send_bad.set()
            wait(
                lambda: desktop.get("/time")["rejected"] >= 3,
                lambda: desktop.get("/time"),
                timeout=3.0,
            )
            after_bad = desktop.get("/time")
            assert after_bad["synced"] is False and after_bad["syncs"] == 0, after_bad
            assert re.fullmatch(r"Sun Mar 14   08:1\d UTC", desktop.get("/desktop")["clock"]), (
                desktop.get("/desktop")["clock"]
            )

            # 3. Release valid Stratum-2 reply and verify clock, calendar, screenshot, and untouched RTC.
            server.send_good.set()
            wait(
                lambda: desktop.get("/time")["synced"] is True,
                lambda: desktop.get("/time"),
                timeout=10.0,
            )
            synced = desktop.get("/time")
            log = (tmp / "serial.log").read_text(errors="replace")
            assert "far from the present time" in log, "one reply was enough for a step of years"
            assert synced["syncs"] == 1, synced
            assert synced["stratum"] == 2, synced
            assert synced["rejected"] >= 3, synced
            assert synced["server"] == f"10.0.2.2:{server.port}", synced
            assert synced["delay_ms"] is not None and synced["delay_ms"] < 500, synced
            assert abs(synced["unix"] - TARGET_UNIX) <= 15, synced
            assert abs(synced["rtc_unix"] - RTC_UNIX) <= 120, (
                f"hardware RTC should stay untouched in UTC: {synced}"
            )

            expected_day = TARGET_DT.strftime("%a %b ") + str(TARGET_DT.day)
            clock_re = rf"{re.escape(expected_day)}   16:4[23] UTC"
            wait(
                lambda: re.fullmatch(clock_re, desktop.get("/desktop")["clock"]),
                lambda: (clock_re, desktop.get("/desktop")["clock"]),
                timeout=2.0,
            )

            desktop.press(tag="bar:clock")
            wait(lambda: desktop.get("/desktop")["calendar"] == "November 2028", lambda: desktop.get("/desktop"))
            desktop.post("/input", dict(type="key", code="Escape"))
            wait(lambda: desktop.get("/desktop")["calendar"] == "", lambda: desktop.get("/desktop"))

            shot = desktop.post("/vr/captures/screenshot", {})["name"]
            assert re.search(r"-2028-11-20-164[23]\d\d-", shot), shot

            # 4. Confirm slow repeat: no third SNTP request is sent immediately.
            time.sleep(3.0)
            assert server.request_count() == 2, f"expected 2 SNTP requests, saw {server.request_count()}"

            print(
                f"PASS SNTP sync: health={max_health_ms:.1f}ms launcher={click_ms:.1f}ms "
                f"delay={synced['delay_ms']}ms rejected={synced['rejected']} "
                f"clock={synced['clock']!r} shot={shot}",
                flush=True,
            )

        probe(tmp, esp, extra_devices=RTC, exercise=exercise, allow_web=True)
    finally:
        server.close()


def run_disabled_boot(tmp: Path, efi: Path) -> None:
    server = MockSntpServer(respond=False)
    server.start()
    try:
        esp = tmp / "esp-disabled.img"
        net_cfg = (
            f"ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3 "
            f"ntp=10.0.2.2:{server.port} ntp=off"
        )
        build_image(str(efi), str(esp), None, self_test=False, net_cfg=net_cfg)

        def exercise(port: int) -> None:
            desktop = Desktop(CranosClient("127.0.0.1", port), None)
            time.sleep(1.5)
            info = desktop.get("/time")
            assert info["synced"] is False and info["syncs"] == 0 and info["rejected"] == 0, info
            assert abs(info["unix"] - RTC_UNIX) <= 120, info
            assert abs(info["rtc_unix"] - RTC_UNIX) <= 120, info
            assert re.fullmatch(r"Sun Mar 14   08:1\d UTC", desktop.get("/desktop")["clock"]), (
                desktop.get("/desktop")["clock"]
            )
            assert desktop.get("/config")["time"] == {"zone": None, "found": None, "clock": "24h", "network": True}
            assert server.request_count() == 0, f"unexpected SNTP traffic: {server.request_count()}"
            print(f"PASS SNTP disabled (ntp=off): clock={info['clock']!r}", flush=True)

        probe(tmp, esp, extra_devices=RTC, exercise=exercise, allow_web=True)
    finally:
        server.close()


class TimeServer:
    """A time server on this machine whose clock is `off` seconds ahead. `None` means no reply."""

    def __init__(self, off: float | None = 0.0) -> None:
        self.off, self.asked = off, 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self) -> None:
        while True:
            try:
                data, addr = self.sock.recvfrom(512)
            except OSError:
                return
            if len(data) != 48:
                continue
            self.asked += 1
            if self.off is not None:
                now = time.time() + self.off
                self.sock.sendto(
                    build_sntp_reply(li=0, vn=4, mode=4, stratum=2, orig=data[40:48], t2_ts=now, t3_ts=now), addr
                )


def hardware_clock(off: float) -> tuple[str, str]:
    """The option for a hardware clock that is `off` seconds ahead of this machine."""
    date = datetime.datetime.fromtimestamp(time.time() + off, datetime.timezone.utc)
    return "-rtc", f"base={date:%Y-%m-%dT%H:%M:%S}"


def two_servers(tmp: Path, efi: Path, offs: tuple[float, float], clock: float, *steps) -> None:
    servers = [TimeServer(off) for off in offs]
    esp = tmp / "esp-two.img"
    names = " ".join(f"ntp=10.0.2.2:{server.port}" for server in servers)
    build_image(str(efi), str(esp), None, self_test=False,
                net_cfg=f"ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3 {names}")

    for step in steps:
        # CranOS can ask before it answers this script.
        for server in servers:
            server.asked = 0

        def run(port: int) -> None:
            step(Desktop(CranosClient("127.0.0.1", port), None), servers)

        probe(tmp, esp, extra_devices=hardware_clock(clock), exercise=run, allow_web=True)


def error_of(desktop: Desktop) -> float:
    return desktop.get("/time")["unix"] - time.time()


def turned_off(desktop: Desktop, servers: list[TimeServer]) -> None:
    time.sleep(4)
    now = desktop.get("/time")
    assert not now["synced"] and abs(error_of(desktop) - 2400) < 30, now
    assert [server.asked for server in servers] == [0, 0]
    # CranOS asks at once when the person turns the time servers on.
    desktop.post("/config", {"network_time": True})
    wait(lambda: desktop.get("/time")["synced"], lambda: desktop.get("/time"), timeout=15.0)
    assert abs(error_of(desktop)) < 5, desktop.get("/time")
    print("PASS the choice stays after a restart and turning it on asks at once", flush=True)


def one_answer(desktop: Desktop, servers: list[TimeServer]) -> None:
    wait(lambda: desktop.get("/time")["synced"], lambda: desktop.get("/time"), timeout=15.0)
    assert abs(error_of(desktop)) < 5, desktop.get("/time")
    time.sleep(3)
    assert [server.asked for server in servers] == [1, 0], [server.asked for server in servers]
    print("PASS a near answer counts alone", flush=True)

    # The settings name the source of the time and turn it off.
    desktop.post("/desktop", dict(action="open", app="triage"))
    desktop.press(tag="settings:general")
    texts = lambda: " | ".join(control["label"] for control in desktop.controls())
    wait(lambda: re.search(r"Time from the network, last at \d\d:\d\d", texts()), texts)
    desktop.press(tag="time:network")
    wait(lambda: re.search(r"CranOS asks no time server. The last answer came at \d\d:\d\d.", texts()), texts)
    assert desktop.get("/config")["time"]["network"] is False
    assert abs(error_of(desktop)) < 5, desktop.get("/time")
    print("PASS the settings name the source of the time and turn the time servers off", flush=True)


def disagree(desktop: Desktop, servers: list[TimeServer]) -> None:
    wait(lambda: all(server.asked for server in servers), "nobody asked the second server", timeout=20.0)
    time.sleep(2)
    now = desktop.get("/time")
    assert not now["synced"] and abs(error_of(desktop) - DAY) < 30, now
    servers[0].off = 0.0
    # CranOS asks again after 15 seconds.
    wait(lambda: desktop.get("/time")["synced"], lambda: desktop.get("/time"), timeout=45.0)
    assert abs(error_of(desktop)) < 5, desktop.get("/time")
    print("PASS two servers that disagree leave the clock alone until they agree", flush=True)


def too_old(desktop: Desktop, servers: list[TimeServer]) -> None:
    wait(lambda: desktop.get("/time")["rejected"] == 2, lambda: desktop.get("/time"), timeout=20.0)
    now = desktop.get("/time")
    assert not now["synced"] and abs(error_of(desktop)) < 30, now
    assert now["built"] > time.time() + OLD, now
    print("PASS a time before the build of CranOS never counts", flush=True)


DAY = 86_400.0
# A build without Git takes the start of 2020 as its time.
OLD = -8 * 365 * DAY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-sntp-") as folder:
        tmp = Path(folder)
        # Keep the initial latency-checked sync boot solo before overlapping the sleep-bound cases.
        run_sync_boot(tmp, args.efi)

        def sub(name: str) -> Path:
            path = tmp / name
            path.mkdir()
            return path

        tasks = (
            lambda: two_servers(sub("disagree"), args.efi, (9 * DAY, 0.0), DAY, disagree),
            lambda: two_servers(sub("toggle"), args.efi, (0.0, 0.0), 40 * 60.0, one_answer, turned_off),
            lambda: run_disabled_boot(sub("disabled"), args.efi),
            lambda: two_servers(sub("old"), args.efi, (OLD, OLD), 0.0, too_old),
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            for fut in [pool.submit(fn) for fn in tasks]:
                fut.result()
        print("SNTP_BOOT_PASS", flush=True)


if __name__ == "__main__":
    main()
