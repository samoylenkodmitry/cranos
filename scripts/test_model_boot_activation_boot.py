#!/usr/bin/env python3
"""KVM end-to-end gate for Issue #5 boot-time model activation, failure recovery & cancellation.

Verifies all four acceptance contracts under QEMU Q35 + OVMF + KVM using synthetic GGUF fixtures
(zero external model downloads):
1. Unconfigured manual boot: `model=""`, `loading=false`, zero boot-time GGUF scan, HTTP 503 on
   `/v1/chat/completions`, responsive desktop and non-black framebuffer.
2. Configured structured `MODEL.CFG` boot (`open_chat=off`, `backend=cpu`): auto-activates the
   configured GGUF without any keypress or UI click, aligns `/health`, `/models`, and
   `/gpu/vram_arbiter`, honors `open_chat=off`, and answers `POST /v1/chat/completions` immediately
   with monotonic `desktop_interactive_ms <= model_ready_ms <= first_token_ms`.
3. Missing & Corrupt/Truncated GGUF configured boots: both fail closed cleanly into the recovery
   desktop (`loading=false`, `model=""`, explicit `recovery_reason`, zero leaked Model Arena),
   never enter a retry loop across a dwell window (exact single attempt), and allow loading a
   valid fallback model afterwards.
4. Boot-time & runtime cancellation:
   - Hardware PS/2 `Escape` (`send-key esc` via QMP) during throttled configured `MODEL.CFG`
     streaming cancels boot activation immediately (`load_cancelled=true`, zero retries).
   - Runtime `POST /models/load` cancellation with a dropped-client `TCP_RST` check (proving
     `queued_api_prompt` clears on disconnect), a live queued API prompt (`503`), clean reload,
     and live generation cancel + recovery completion (`"READY"`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import fixture_gguf, ovmf_paths

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


class QmpClient:
    """Minimal synchronous QMP client over a Unix domain socket."""

    def __init__(self, sock_path: Path, timeout: float = 15.0):
        deadline = time.monotonic() + timeout
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        while True:
            try:
                sock.connect(str(sock_path))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    sock.close()
                    raise TimeoutError(f"QMP socket did not appear at {sock_path}")
                time.sleep(0.05)
        self.sock = sock
        self.file = sock.makefile("rwb", buffering=0)
        greeting = self._read_msg()
        assert "QMP" in greeting, f"unexpected QMP greeting: {greeting}"
        reply = self.command("qmp_capabilities")
        assert "return" in reply, f"qmp_capabilities failed: {reply}"

    def _read_msg(self) -> dict:
        line = self.file.readline()
        if not line:
            raise EOFError("QMP connection closed unexpectedly")
        return json.loads(line.decode("utf-8"))

    def command(self, name: str, arguments: dict | None = None) -> dict:
        payload: dict = {"execute": name}
        if arguments is not None:
            payload["arguments"] = arguments
        self.file.write((json.dumps(payload) + "\n").encode("utf-8"))
        while True:
            msg = self._read_msg()
            if "event" in msg:
                continue
            return msg

    def close(self) -> None:
        try:
            self.file.close()
        finally:
            self.sock.close()


def truncated_gguf(*, size_mib: int = 2) -> bytes:
    """Build a >= 1 MiB file with valid GGUF v3 header whose tensor payload extends past EOF."""
    def string(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    metadata = [
        string("general.architecture") + struct.pack("<I", 8) + string("qwen3"),
        string("general.name") + struct.pack("<I", 8) + string("CranOS-Truncated"),
    ]
    # Declare one F32 tensor of 1024 x 4096 floats (16 MiB) inside a 2 MiB file.
    tensor_info = (
        string("token_embd.weight")
        + struct.pack("<IQQIQ", 2, 1024, 4096, 0, 0)
    )
    header = struct.pack("<4sIQQ", b"GGUF", 3, 1, len(metadata)) + b"".join(metadata) + tensor_info
    pad = bytes(-len(header) % 32)
    return (header + pad).ljust(size_mib << 20, b"\x5a")


def build_multi_model_ext4_disk(models: dict[str, bytes], out_img: Path, stage_dir: Path) -> None:
    """Build a GPT ext4 disk containing multiple `.gguf` files under `/cranos/`."""
    assert models, "expected at least one model"
    items = list(models.items())
    first_name, first_bytes = items[0]
    first_file = stage_dir.parent / first_name
    first_file.write_bytes(first_bytes)
    others: dict[str, str] = {}
    for name, raw in items[1:]:
        p = stage_dir.parent / name
        p.write_bytes(raw)
        others[f"cranos/{name}"] = str(p)
    build_gpt_ext4_disk(str(first_file), str(out_img), str(stage_dir), others=others or None)


def http_json(port: int, path: str, payload=None, *, timeout: float = 30.0) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers=headers,
        method="GET" if data is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return err.code, body


def fetch_bmp_nonblack(port: int) -> None:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/screen.bmp?scale=2", timeout=20.0) as resp:
        raw = resp.read()
    assert raw[:2] == b"BM" and len(raw) > 54, f"invalid BMP ({len(raw)} bytes)"
    off = struct.unpack_from("<I", raw, 10)[0]
    pixels = raw[off:]
    assert pixels and any(pixels), "screen.bmp is completely black"


def launch_qemu(
    tmp: Path,
    esp: Path,
    *,
    model_disk: Path | None = None,
    disk_bps: int | None = None,
    cpus: int = 2,
    memory_mib: int = 4096,
    use_qmp: bool = False,
    force_tcg: bool = False,
):
    code, template = ovmf_paths()
    variables = tmp / "vars.fd"
    shutil.copyfile(template, variables)
    log = tmp / "serial.log"
    log.write_text("")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    use_kvm = (not force_tcg) and os.access("/dev/kvm", os.R_OK | os.W_OK)
    accel = ["-enable-kvm", "-cpu", "host"] if use_kvm else ["-cpu", "max"]
    cmd = [
        "qemu-system-x86_64",
        "-machine", "q35",
        *accel,
        "-m", str(memory_mib),
        "-smp", str(cpus),
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={variables}",
        "-drive", f"id=esp,if=none,format=raw,file={esp}",
        "-device", "nvme,drive=esp,serial=BOOTACT",
        "-netdev", f"user,id=n,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:8080",
        "-device", "e1000,netdev=n,id=ethernet,bus=pcie.0",
        "-vga", "std",
        "-display", "none",
        "-serial", f"file:{log}",
        "-monitor", "none",
        "-no-reboot",
    ]
    qmp_path: Path | None = None
    if use_qmp:
        qmp_path = tmp / "qmp.sock"
        cmd.extend(["-qmp", f"unix:{qmp_path},server=on,wait=off"])
    if model_disk is not None:
        throttle = f",throttling.bps-total={int(disk_bps)}" if disk_bps else ""
        cmd.extend([
            "-drive", f"id=models,if=none,format=raw,file={model_disk}{throttle}",
            "-device", "nvme,drive=models,serial=MODELS",
        ])

    proc = subprocess.Popen(cmd)
    return proc, port, log, qmp_path


def wait_log(log: Path, proc: subprocess.Popen, pred, desc: str, *, timeout: float = 60.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and proc.poll() is None:
        text = log.read_bytes().rpartition(b"\n")[0].decode(errors="replace")
        if pred(text):
            return text
        time.sleep(0.05)
    tail = log.read_text(errors="replace")[-3000:]
    raise AssertionError(f"Timed out waiting for {desc} (rc={proc.poll()}):\n{tail}")


def wait_health(port: int, pred, desc: str, *, timeout: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout
    last: object = None
    while time.monotonic() < deadline:
        try:
            code, body = http_json(port, "/health", timeout=2.0)
            last = (code, body)
            if code == 200 and pred(body):
                return body
        except Exception as exc:
            last = exc
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for /health {desc}: last={last}")


def wait_dock_ready(port: int, *, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    last: object = None
    while time.monotonic() < deadline:
        try:
            code, body = http_json(port, "/desktop/controls", timeout=2.0)
            last = (code, body)
            if code == 200 and any(
                c.get("tag") == "dock:launcher" and c.get("reachable")
                for c in body.get("controls", [])
            ):
                return
        except Exception as exc:
            last = exc
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for reachable dock:launcher: last={last}")


def stop_qemu(proc: subprocess.Popen, qmp: QmpClient | None = None) -> None:
    if qmp is not None:
        try:
            qmp.close()
        except Exception:
            pass
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_unconfigured_boot(efi: Path, force_tcg: bool) -> None:
    """Case 1: Unconfigured boot stays manual, skips GGUF scan, and keeps desktop responsive."""
    with tempfile.TemporaryDirectory(prefix="cranos-mboot-unconf-") as raw:
        tmp = Path(raw)
        esp = tmp / "esp.img"
        build_image(str(efi), str(esp), None, self_test=False, net_cfg=NET_CFG)
        model_disk = tmp / "models.img"
        build_multi_model_ext4_disk(
            {"probe.gguf": fixture_gguf(size_mib=1)}, model_disk, tmp / "stage"
        )
        proc, port, log, _ = launch_qemu(tmp, esp, model_disk=model_disk, force_tcg=force_tcg)
        try:
            text = wait_log(log, proc, lambda t: "[CRANOS_READY]" in t, "CRANOS_READY")
            assert "model_loaded=false" in text, text[-1500:]
            assert "[ext4] Discovered" not in text, text[-1500:]
            health = wait_health(port, lambda h: h.get("status") == "ok", "status=ok")
            assert health["model"] == "" and health["loading"] is False, health
            assert health["inference"] is None, health
            ms = health["milestones"]
            assert isinstance(ms["desktop_interactive_ms"], int), ms
            assert ms["model_ready_ms"] is None and ms["first_token_ms"] is None, ms
            assert ms["load_cancelled"] is False and ms["recovery_reason"] is None, ms
            code_desk, desk = http_json(port, "/desktop")
            assert code_desk == 200 and desk["models_scanned"] is False, (code_desk, desk)
            code_chat, _ = http_json(
                port,
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1},
            )
            assert code_chat == 503, code_chat
            wait_dock_ready(port)
            fetch_bmp_nonblack(port)
            # Triggering HTTP discovery for a missing model must return 404 cleanly without stranding state.
            code_miss, body_miss = http_json(
                port, "/models/load?name=no_such_model.gguf&backend=cpu", {}
            )
            assert code_miss == 404, (code_miss, body_miss)
            h_after = wait_health(port, lambda h: h.get("loading") is False, "after 404 discovery")
            assert h_after["model"] == "" and not h_after["milestones"]["queued_api_prompt"], h_after
            print(
                f"PASS case 1 (unconfigured): desktop={ms['desktop_interactive_ms']}ms "
                f"model='' loading=False models_scanned=False (404 discovery clean)",
                flush=True,
            )
        except Exception:
            print("=== Case 1 serial tail ===\n" + log.read_text(errors="replace")[-3000:], flush=True)
            raise
        finally:
            stop_qemu(proc)


def test_configured_valid_boot(efi: Path, force_tcg: bool) -> None:
    """Case 2: Structured MODEL.CFG auto-activates and answers one API request without keypress."""
    with tempfile.TemporaryDirectory(prefix="cranos-mboot-valid-") as raw:
        tmp = Path(raw)
        cfg = tmp / "MODEL.CFG"
        cfg.write_text(
            "# Structured configured boot\n"
            "model=vol0:/cranos/probe.gguf\n"
            "backend=cpu\n"
            "open_chat=off\n",
            encoding="utf-8",
        )
        esp = tmp / "esp.img"
        build_image(
            str(efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            extra_esp_files=[("MODEL.CFG", str(cfg))],
        )
        model_disk = tmp / "models.img"
        build_multi_model_ext4_disk(
            {"probe.gguf": fixture_gguf(size_mib=2)}, model_disk, tmp / "stage"
        )
        proc, port, log, _ = launch_qemu(tmp, esp, model_disk=model_disk, force_tcg=force_tcg)
        try:
            text = wait_log(log, proc, lambda t: "[CRANOS_READY]" in t, "CRANOS_READY")
            assert "model_loaded=true" in text, text[-1500:]
            assert "[MODEL_READY]" in text and "backend=cpu" in text, text[-1500:]
            assert "[MODEL_RECOVERY]" not in text, text[-1500:]

            health = wait_health(port, lambda h: h.get("status") == "ok", "status=ok")
            code_m, models = http_json(port, "/models")
            code_a, arbiter = http_json(port, "/gpu/vram_arbiter")
            code_d, desk = http_json(port, "/desktop")
            assert code_m == 200 and code_a == 200 and code_d == 200
            assert health["model"] == models["active"] == "CranOS-Probe", (health, models)
            assert health["loading"] is False, health
            expected_inf = {
                "backend": "cpu",
                "supports_tools": False,
                "fallback_reason": "configured_cpu_backend",
            }
            assert health["inference"] == models["inference"] == expected_inf, (health, models)
            assert arbiter["llm_loaded"] is True and arbiter["backend"] == "cpu", arbiter
            assert desk["focused"] != "Chat", f"open_chat=off was ignored: {desk}"

            ms = health["milestones"]
            assert isinstance(ms["desktop_interactive_ms"], int), ms
            assert isinstance(ms["model_ready_ms"], int), ms
            assert ms["model_ready_ms"] >= ms["desktop_interactive_ms"], ms
            assert ms["load_cancelled"] is False and ms["recovery_reason"] is None, ms

            # Zero keypresses / zero UI clicks: answer one OpenAI chat request directly.
            code_c, resp = http_json(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "boot activation check"}],
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "clear": True,
                },
                timeout=30.0,
            )
            assert code_c == 200, (code_c, resp)
            content = resp["choices"][0]["message"]["content"]
            assert "READY" in content, resp
            wait_log(log, proc, lambda t: "[FIRST_TOKEN]" in t, "FIRST_TOKEN")
            health2 = wait_health(
                port,
                lambda h: isinstance(h["milestones"]["first_token_ms"], int),
                "first_token_ms set",
            )
            ms2 = health2["milestones"]
            assert ms2["first_token_ms"] >= ms2["model_ready_ms"], ms2
            wait_dock_ready(port)
            fetch_bmp_nonblack(port)
            print(
                f"PASS case 2 (configured valid): desktop={ms2['desktop_interactive_ms']}ms "
                f"model_ready={ms2['model_ready_ms']}ms first_token={ms2['first_token_ms']}ms "
                f"reply={content!r}",
                flush=True,
            )
        except Exception:
            print("=== Case 2 serial tail ===\n" + log.read_text(errors="replace")[-3000:], flush=True)
            raise
        finally:
            stop_qemu(proc)


def test_missing_model_no_retry(efi: Path, force_tcg: bool) -> None:
    """Case 3a: Missing MODEL.CFG target fails closed once with zero retry loops."""
    with tempfile.TemporaryDirectory(prefix="cranos-mboot-missing-") as raw:
        tmp = Path(raw)
        esp = tmp / "esp.img"
        build_image(
            str(efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            boot_model="vol0:/cranos/absent.gguf",
        )
        proc, port, log, _ = launch_qemu(tmp, esp, force_tcg=force_tcg)
        try:
            text = wait_log(log, proc, lambda t: "[CRANOS_READY]" in t, "CRANOS_READY")
            assert "model_loaded=false" in text, text[-1500:]
            assert text.count("[MODEL_RECOVERY] Configured model unavailable") == 1, text[-2000:]

            health = wait_health(port, lambda h: h.get("status") == "ok", "status=ok")
            assert health["model"] == "" and health["loading"] is False, health
            assert health["inference"] is None, health
            ms = health["milestones"]
            assert ms["model_ready_ms"] is None and ms["load_cancelled"] is False, ms
            assert ms["recovery_reason"] == "Configured model unavailable", ms
            wait_dock_ready(port)
            fetch_bmp_nonblack(port)

            # Dwell 2.0s to prove zero retry loops occur.
            for _ in range(4):
                time.sleep(0.5)
                h = wait_health(port, lambda x: x.get("status") == "ok", "dwell health")
                assert h["model"] == "" and h["loading"] is False, h
                assert h["milestones"]["recovery_reason"] == "Configured model unavailable", h
            after = log.read_text(errors="replace")
            assert after.count("[MODEL_RECOVERY]") == 1, after[-2000:]
            assert after.count("[ext4] Discovered") == 1, after[-2000:]
            assert after.count("[llm] Streaming") == 0, after[-2000:]
            print(
                f"PASS case 3a (missing model, zero retry loop): "
                f"recovery={ms['recovery_reason']!r} attempts=1",
                flush=True,
            )
        except Exception:
            print("=== Case 3a serial tail ===\n" + log.read_text(errors="replace")[-3000:], flush=True)
            raise
        finally:
            stop_qemu(proc)


def test_corrupt_model_no_retry_and_recover(efi: Path, force_tcg: bool) -> None:
    """Case 3b: Truncated/corrupt GGUF fails closed once with zero retries, then recovers."""
    with tempfile.TemporaryDirectory(prefix="cranos-mboot-corrupt-") as raw:
        tmp = Path(raw)
        esp = tmp / "esp.img"
        build_image(
            str(efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            boot_model="vol0:/cranos/corrupt.gguf",
        )
        model_disk = tmp / "models.img"
        build_multi_model_ext4_disk(
            {
                "corrupt.gguf": truncated_gguf(size_mib=2),
                "good.gguf": fixture_gguf(size_mib=2),
            },
            model_disk,
            tmp / "stage",
        )
        proc, port, log, _ = launch_qemu(tmp, esp, model_disk=model_disk, force_tcg=force_tcg)
        try:
            text = wait_log(log, proc, lambda t: "[CRANOS_READY]" in t, "CRANOS_READY")
            assert "model_loaded=false" in text, text[-1500:]
            assert text.count("[llm] Streaming vol0:/cranos/corrupt.gguf") == 1, text[-2000:]
            assert text.count("[MODEL_RECOVERY]") == 1, text[-2000:]

            health = wait_health(port, lambda h: h.get("status") == "ok", "status=ok")
            assert health["model"] == "" and health["loading"] is False, health
            ms = health["milestones"]
            assert ms["model_ready_ms"] is None and ms["load_cancelled"] is False, ms
            reason = str(ms["recovery_reason"] or "")
            assert "tensor extends past end of GGUF" in reason, ms
            code_t, sysinfo = http_json(port, "/tool", {"name": "sys_info", "args": {}})
            assert code_t == 200 and "arena=0/" in sysinfo["result"], (code_t, sysinfo)
            wait_dock_ready(port)
            fetch_bmp_nonblack(port)

            # Dwell 2.0s to prove zero retry loops on the corrupt configured GGUF.
            for _ in range(4):
                time.sleep(0.5)
                h = wait_health(port, lambda x: x.get("status") == "ok", "corrupt dwell health")
                assert h["model"] == "" and h["loading"] is False, h
            after = log.read_text(errors="replace")
            assert after.count("[llm] Streaming") == 1, after[-2000:]
            assert after.count("[MODEL_RECOVERY]") == 1, after[-2000:]

            # Verify clean recovery onto the valid sibling model on the same disk.
            code_l, loaded = http_json(port, "/models/load?name=good.gguf&backend=cpu", {})
            assert code_l == 200 and loaded.get("ok") is True, (code_l, loaded)
            h_ok = wait_health(port, lambda x: x.get("model") == "CranOS-Probe", "recovered model")
            assert h_ok["milestones"]["recovery_reason"] is None, h_ok
            code_c, resp = http_json(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "recovered"}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "clear": True,
                },
            )
            assert code_c == 200 and resp["choices"][0]["message"]["content"] == "READY", (code_c, resp)
            print(
                f"PASS case 3b (corrupt GGUF, zero retry loop + recovery): "
                f"recovery={reason!r} attempts=1 recovered='READY'",
                flush=True,
            )
        except Exception:
            print("=== Case 3b serial tail ===\n" + log.read_text(errors="replace")[-3000:], flush=True)
            raise
        finally:
            stop_qemu(proc)


def test_boot_and_runtime_cancellation(efi: Path, force_tcg: bool) -> None:
    """Case 4: Boot-time Escape cancel, runtime load+queued-API cancel, TCP_RST hygiene, recovery."""
    with tempfile.TemporaryDirectory(prefix="cranos-mboot-cancel-") as raw:
        tmp = Path(raw)
        esp = tmp / "esp.img"
        build_image(
            str(efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            boot_model="vol0:/cranos/probe.gguf",
        )
        model_disk = tmp / "models.img"
        # 4 MiB valid GGUF throttled to 384 KiB/s -> ~10.7s full stream so Escape cancels early.
        build_multi_model_ext4_disk(
            {"probe.gguf": fixture_gguf(size_mib=4)}, model_disk, tmp / "stage"
        )
        throttle_bps = 384 * 1024
        proc, port, log, qmp_path = launch_qemu(
            tmp,
            esp,
            model_disk=model_disk,
            disk_bps=throttle_bps,
            use_qmp=True,
            force_tcg=force_tcg,
        )
        qmp: QmpClient | None = None
        try:
            assert qmp_path is not None
            qmp = QmpClient(qmp_path, timeout=20.0)

            # 4a) Wait for boot-time streaming to start, then press hardware PS/2 Escape via QMP.
            wait_log(log, proc, lambda t: "[llm] Streaming vol0:/cranos/probe.gguf" in t, "boot stream")
            t_esc = time.monotonic()
            for _ in range(3):
                reply = qmp.command(
                    "send-key",
                    {"keys": [{"type": "qcode", "data": "esc"}], "hold-time": 40},
                )
                assert "return" in reply, reply
                time.sleep(0.1)
                if "[MODEL_RECOVERY] Model load cancelled" in log.read_text(errors="replace"):
                    break
            text = wait_log(log, proc, lambda t: "[CRANOS_READY]" in t, "CRANOS_READY after boot cancel")
            cancel_wall_ms = int((time.monotonic() - t_esc) * 1000)
            assert "model_loaded=false" in text, text[-1500:]
            assert text.count("[MODEL_RECOVERY] Model load cancelled") == 1, text[-2000:]

            h_cancel = wait_health(port, lambda h: h.get("status") == "ok", "post-boot-cancel health")
            assert h_cancel["model"] == "" and h_cancel["loading"] is False, h_cancel
            ms = h_cancel["milestones"]
            assert ms["load_cancelled"] is True, ms
            assert ms["recovery_reason"] == "Model load cancelled", ms
            assert ms["model_ready_ms"] is None, ms

            # Dwell 1.5s: boot cancel must NEVER trigger a retry loop.
            time.sleep(1.5)
            after_boot_cancel = log.read_text(errors="replace")
            assert after_boot_cancel.count("[llm] Streaming") == 1, after_boot_cancel[-2000:]
            assert after_boot_cancel.count("[MODEL_RECOVERY]") == 1, after_boot_cancel[-2000:]

            # 4b) Runtime throttled load: prove dropped-client TCP_RST clears queued_api_prompt,
            #     then cancel a live queued API prompt cleanly via POST /models/cancel.
            load_box: dict[str, object] = {}

            def run_load() -> None:
                try:
                    load_box["resp"] = http_json(port, "/models/load?index=0&backend=cpu", {}, timeout=60.0)
                except Exception as exc:
                    load_box["exc"] = exc

            lt = threading.Thread(target=run_load, daemon=True)
            lt.start()
            wait_health(port, lambda h: h.get("loading") is True, "runtime loading=true")

            # Send a raw POST /v1/chat/completions then force TCP_RST (SO_LINGER=1,0) mid-load.
            raw_body = json.dumps({
                "messages": [{"role": "user", "content": "dropped"}],
                "max_tokens": 1,
                "temperature": 0.0,
            }).encode("utf-8")
            raw_req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(raw_body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("ascii") + raw_body
            with socket.create_connection(("127.0.0.1", port), timeout=5.0) as drop_sock:
                drop_sock.sendall(raw_req)
                wait_health(
                    port,
                    lambda h: h["milestones"]["queued_api_prompt"] is True,
                    "dropped client queued_api_prompt=true",
                )
                drop_sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            wait_health(
                port,
                lambda h: h["milestones"]["queued_api_prompt"] is False,
                "TCP_RST cleared queued_api_prompt",
            )

            # Queue a second live API request, then cancel the load via POST /models/cancel.
            api_box: dict[str, object] = {}

            def run_queued_api() -> None:
                try:
                    api_box["resp"] = http_json(
                        port,
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "cancel_me"}],
                            "max_tokens": 1,
                            "temperature": 0.0,
                            "enable_thinking": False,
                        },
                        timeout=30.0,
                    )
                except Exception as exc:
                    api_box["exc"] = exc

            at = threading.Thread(target=run_queued_api, daemon=True)
            at.start()
            wait_health(
                port,
                lambda h: h["milestones"]["queued_api_prompt"] is True,
                "live queued_api_prompt=true",
            )
            code_can, can_body = http_json(port, "/models/cancel", {})
            assert code_can == 200 and can_body["ok"] and can_body["loading"] and can_body["cancel_requested"], (
                code_can,
                can_body,
            )
            lt.join(timeout=20.0)
            at.join(timeout=20.0)
            assert not lt.is_alive() and "resp" in load_box, load_box
            assert not at.is_alive() and "resp" in api_box, api_box
            l_code, l_body = load_box["resp"]
            a_code, a_body = api_box["resp"]
            assert l_code == 500 and "Model load cancelled" in json.dumps(l_body), (l_code, l_body)
            assert a_code == 503 and "Model load cancelled" in json.dumps(a_body), (a_code, a_body)

            # Unthrottle NVMe, reload cleanly, and verify inference answers "READY".
            qmp.command(
                "block_set_io_throttle",
                {
                    "device": "models",
                    "bps": 0,
                    "bps_rd": 0,
                    "bps_wr": 0,
                    "iops": 0,
                    "iops_rd": 0,
                    "iops_wr": 0,
                },
            )
            code_ok, ok_body = http_json(port, "/models/load?index=0&backend=cpu", {}, timeout=30.0)
            assert code_ok == 200 and ok_body.get("ok") is True, (code_ok, ok_body)
            h_ok = wait_health(port, lambda h: h.get("model") == "CranOS-Probe", "reloaded")
            assert h_ok["milestones"]["load_cancelled"] is False, h_ok
            assert h_ok["milestones"]["recovery_reason"] is None, h_ok
            code_c, resp = http_json(
                port,
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "after all cancels"}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "clear": True,
                },
            )
            assert code_c == 200 and resp["choices"][0]["message"]["content"] == "READY", (code_c, resp)
            print(
                f"PASS case 4 (boot Escape cancel {cancel_wall_ms}ms, TCP_RST queued_api cleanup, "
                f"runtime cancel + clean reload -> 'READY')",
                flush=True,
            )
        except Exception:
            print("=== Case 4 serial tail ===\n" + log.read_text(errors="replace")[-3000:], flush=True)
            raise
        finally:
            stop_qemu(proc, qmp)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path, help="Path to built CranOS UEFI EFI")
    parser.add_argument("--force-tcg", action="store_true", help="Force TCG even when /dev/kvm exists")
    args = parser.parse_args()
    test_unconfigured_boot(args.efi, args.force_tcg)
    test_configured_valid_boot(args.efi, args.force_tcg)
    test_missing_model_no_retry(args.efi, args.force_tcg)
    test_corrupt_model_no_retry_and_recover(args.efi, args.force_tcg)
    test_boot_and_runtime_cancellation(args.efi, args.force_tcg)
    print("MODEL_BOOT_ACTIVATION_GATE_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
