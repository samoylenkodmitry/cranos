#!/usr/bin/env python3
"""Boot disposable UEFI sessions and exercise the live task service and compositor."""
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk

ROOT = Path(__file__).resolve().parents[1]
MODEL = "vol0:/cranos/absent.gguf"
NAME = "qemu_heat"
SOURCE = "gpu_c 250 60 1 line"
# The loader polls input and HTTP between disk reads. Give both clients
# enough read boundaries for enqueue and cancellation, even when a TCP
# exchange spans several callbacks. Keep the overall I/O budget constant.
STREAMED_MIB = 4
MODEL_BPS = STREAMED_MIB * 48 * 1024


def fixture_gguf(tool=False, *, size_mib=1):
    """One small deterministic transformer. Exercises real GGUF, prefill and
    decoding without fetching model weights or testing model intelligence."""
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    vocab = ["<|im_end|>", "<|im_start|>", "READY", "Ġ", "Ċ"]
    if tool:
        # Give the probe one padding token and a complete three-token call.
        # The punctuation in the call body is part of a single vocabulary row.
        call = json.dumps({"name": "compose_app", "arguments": {
            "action": "run", "name": "watch", "code": "fn App(){Text(42);}",
        }}, separators=(",", ":"))
        vocab += ["@", "<tool_call>", call, "</tool_call>", "<function",
                  "</function>", "<tool_response>"]
    else:
        vocab.extend(chr(i) for i in range(33, 127))
    vocab.extend(f"unused{i}" for i in range(128 - len(vocab)))
    metadata = [
        string("general.architecture") + struct.pack("<I", 8) + string("qwen3"),
        string("general.name") + struct.pack("<I", 8) + string("CranOS-Probe"),
        string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(vocab))
        + b"".join(map(string, vocab)),
    ]
    # At 2,048 positions the two F16 banks occupy exactly one MiB. sys_info
    # reports whole MiB, so it can distinguish weights from the cache.
    width = 32 if tool else 128
    for key, value in [("block_count", 1), ("embedding_length", width),
                       ("feed_forward_length", width), ("attention.head_count", 1)]:
        metadata.append(string("qwen3." + key) + struct.pack("<II", 4, value))
    info = []
    data = bytearray()

    def tensor(name, shape, values):
        info.append(string(name + ".weight") + struct.pack("<I", len(shape))
                    + b"".join(struct.pack("<Q", dim) for dim in shape)
                    + struct.pack("<IQ", 0, len(data)))
        data.extend(struct.pack(f"<{len(values)}f", *values))

    output = [0.] * (width * 128)
    if tool:
        # Zero residuals leave each one-hot embedding intact. The output head
        # maps input to open, open to body, then body to close. A tool response
        # begins another call, so the generation budget controls the test.
        embedding = [0.] * (width * 128)
        start = vocab.index("<tool_call>")
        for row in range(128):
            predicted = row + 1 if row in (start, start + 1) else start
            embedding[row * width + predicted] = 1.
            output[predicted * width + predicted] = 1.
    else:
        embedding = [1.] * (width * 128)
        output[2 * width:3 * width] = [1.] * width
    tensor("token_embd", [width, 128], embedding)
    tensor("output", [width, 128], output)
    for name in ("output_norm", "blk.0.attn_norm", "blk.0.ffn_norm"):
        tensor(name, [width], [1.] * width)
    for name in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
        tensor("blk.0." + name, [width, width], [0.] * (width * width))
    header = (struct.pack("<4sIQQ", b"GGUF", 3, len(info), len(metadata))
              + b"".join(metadata) + b"".join(info))
    # Discovery ignores files smaller than one MiB. Use non-zero trailing padding
    # past the declared tensors so mkfs.ext4 -d allocates real disk blocks instead
    # of punching a sparse hole that bypasses QMP NVMe read throttling.
    return (header + bytes(-len(header) % 32) + data).ljust(size_mib << 20, b"\x5a")


def check_tool_turns(request, log):
    def run(padding, limit, calls, overflow=False):
        desktop = request("/desktop", {"action": "close", "app": "apps"})
        assert desktop["focused"] == "Chat", desktop
        offset = log.stat().st_size
        answer = request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "@" * padding}],
            "tools": True, "temperature": 0.0, "enable_thinking": False,
            "max_tokens": limit, "clear": True,
        })
        content = answer["choices"][0]["message"]["content"]
        assert content.count("[tool compose_app(run) -> ok]") == calls, answer
        assert ("Context full" in content) == overflow, answer
        # A context-full turn can finish in the same step that queues WinOpen.
        # The next desktop iteration applies it. Only observe the result here:
        # sending the completion again would repeat the tool's side effects.
        deadline = time.monotonic() + 5
        desktop = request("/desktop")
        while calls and desktop["focused"] != "Apps" and time.monotonic() < deadline:
            time.sleep(0.05)
            desktop = request("/desktop")
        assert desktop["focused"] == ("Apps" if calls else "Chat"), desktop
        apps = next(w for w in desktop["windows"] if w["app"] == "apps")
        assert apps["open"] == bool(calls), apps
        turn = log.read_bytes()[offset:].decode(errors="replace")
        assert turn.count("[tool] compose_app(") == calls, turn
        assert turn.count("saved to /ram/apps/watch.cp.cs") == calls, turn
        done = re.findall(r"\[llm\] Done: .*?ctx=(\d+).*?tools=(\d+)", turn)
        assert len(done) == 1 and int(done[0][1]) == calls, turn
        return int(done[0][0])

    # Measure declaration and result overhead so schema changes cannot move
    # the boundary. An extra @ consumes exactly one more token.
    overhead = run(1, 4, 1) - 1
    boundary = 2048 - 48 - overhead
    assert boundary > 0
    assert run(boundary, 4, 1) == 2000
    run(boundary + 1, 4, 1, overflow=True)
    stored = request("/tool", {"name": "tool_result", "id": 1})
    assert stored["ok"] and "saved to /ram/apps/watch.cp.cs" in stored["result"], stored
    run(1, 2, 0)   # Incomplete call after a completed turn.
    run(1, 28, 8)  # The ninth complete call exceeds the per-turn limit.
    print("PASS native tool effects at context boundary, overflow, truncation and hop limit")


def ovmf_paths():
    return next(
        (Path(folder) / code, Path(folder) / variables)
        for folder, code, variables in [
            ("/usr/share/OVMF", "OVMF_CODE_4M.fd", "OVMF_VARS_4M.fd"),
            ("/usr/share/OVMF", "OVMF_CODE.fd", "OVMF_VARS.fd"),
            ("/usr/share/edk2/x64", "OVMF_CODE.4m.fd", "OVMF_VARS.4m.fd"),
        ] if (Path(folder) / code).exists()
    )


def probe(tmp, image, second=False, model_disk=None, preloaded=False, tool=False, *,
          exercise=None, memory_mib=4096, volumes=(), virtual_clock=False, cpus=2,
          audio_capture=None, disk_bps=None, esp_read_bps=None, allow_web=False,
          console_token=None, no_vnc=False, nvme_monitor=None, netdev=None,
          before_start=None, first_devices=(), extra_devices=(), esp_device="nvme", vga="std", esp_readonly=False,
          allow_reboot=False, fast_forward_idle=True, split_irqchip=False, force_tcg=False, remote_screen=None,
          keep_variables=False, card="e1000"):
    """`keep_variables`: the firmware of this start has the variables of the last one. `card`: the network card. An
    e1000e has an interrupt for CranOS and an e1000 has none."""
    code, template = ovmf_paths()
    variables = tmp / "vars.fd"
    if not (keep_variables and variables.exists()):
        shutil.copyfile(template, variables)
    log = tmp / "serial.log"
    log.write_text("")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        extra = ""
        if console_token is not None:
            with socket.socket() as vnc:
                vnc.bind(("127.0.0.1", 0))
                vnc_port = vnc.getsockname()[1]
                extra = f",hostfwd=tcp:127.0.0.1:{vnc_port}-:5900"
        elif remote_screen is not None:
            extra = f",hostfwd=tcp:127.0.0.1:{remote_screen}-:5900"
    accel = (
        ["-enable-kvm", "-cpu", "host"]
        if (not force_tcg and os.access("/dev/kvm", os.R_OK | os.W_OK))
        else ["-cpu", "max"]
    )
    if virtual_clock and "-enable-kvm" not in accel:
        # Charge emulated instruction time instead of host translation time
        # against a user-mode deadline. KVM always uses its native clock.
        # A second CPU looks for work in a loop before it sleeps. Under
        # instruction counting that can cost more than 90 host seconds
        # per guest second before a DHCP retry. Let QEMU advance to the
        # next timer when the guest halts. Regular TCG and KVM keep SMP.
        cpus = 1
        # A short watchdog can expire between a guest halt and the first
        # host request. Those tests need idle time to follow the host clock.
        sleep = "off" if fast_forward_idle else "on"
        accel.extend(["-icount", f"shift=0,sleep={sleep}"])
    esp_limit = f",throttling.bps-read={int(esp_read_bps)}" if esp_read_bps else ""
    esp_ro = ",readonly=on" if esp_readonly else ""
    machine = "q35,kernel-irqchip=split" if split_irqchip and "-enable-kvm" in accel else "q35"
    cmd = [
        "qemu-system-x86_64", "-machine", machine, *accel, "-m", str(memory_mib), "-smp", str(cpus),
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={variables}",
        "-drive", f"id=esp,if=none,format=raw,file={image}{esp_limit}{esp_ro}",
        *first_devices,
        "-device", f"{esp_device},drive=esp,serial=TASKTEST",
        *extra_devices,
        "-netdev", netdev or f"user,id=n,restrict={'off' if allow_web else 'on'},hostfwd=tcp:127.0.0.1:{port}-:8080{extra}",
        "-device", f"{card},netdev=n,id=ethernet,bus=pcie.0", "-vga", vga, "-display", "none",
        "-serial", f"file:{log}", "-monitor", "none",
    ]
    if not allow_reboot:
        cmd.append("-no-reboot")
    if model_disk is not None:
        throttle = f",throttling.bps-total={int(disk_bps)}" if disk_bps else ""
        cmd.extend(["-drive", f"id=models,if=none,format=raw,file={model_disk}{throttle}"])
        if nvme_monitor is None:
            cmd.extend(["-device", "nvme,drive=models,serial=MODELS"])
        else:
            # Keep the controller on the bus while the test swaps its namespace.
            cmd.extend(["-qmp", f"unix:{nvme_monitor},server=on,wait=off",
                        "-device", "nvme,id=files,serial=MODELS",
                        "-device", "nvme-ns,id=volume,bus=files,drive=models,nsid=1"])
    for index, volume in enumerate(volumes):
        cmd.extend(["-drive", f"id=home{index},if=none,format=raw,file={volume}",
                    "-device", f"nvme,drive=home{index},serial=HOME{index}"])
    if audio_capture is not None:
        cmd.extend(["-audiodev", f"wav,id=record,out.frequency=48000,path={audio_capture}",
                    "-device", "intel-hda", "-device", "hda-output,audiodev=record"])
    if before_start:
        cmd.extend(["-S", "-qmp", f"unix:{tmp}/boot.qmp,server=on,wait=off"])
    proc = subprocess.Popen(cmd)

    def wait_for(condition, timeout=35):
        end = time.monotonic() + timeout
        while time.monotonic() < end and proc.poll() is None:
            # QEMU can flush a serial line between the ready marker and
            # model_loaded, or midway through the desktop window list.
            text = log.read_bytes().rpartition(b"\n")[0].decode(errors="replace")
            if condition(text):
                return text
            time.sleep(0.1)
        raise RuntimeError("Missing expected kernel state")

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{port}{path}", data,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as response:
            return json.load(response)

    def task(action, source="", invalid=False):
        reply = request("/tool", {"name": "task", "args": {
            "action": action, "id": NAME, "source": source}})
        result = reply["result"]
        print(action, result, flush=True)
        assert result.startswith("error:") == invalid, result
        return result

    def window(visible):
        def matches(text):
            lines = [line for line in text.splitlines() if "[cranpose-host] desktop " in line]
            return lines and ((f'"{NAME}"@(' in lines[-1]) == visible)
        wait_for(matches)

    try:
        if before_start:
            before_start(tmp / "boot.qmp")
        text = wait_for(lambda t: "[CRANOS_READY]" in t, 180)
        ready = re.search(r"\[CRANOS_READY\].*model_loaded=(\w+)", text)
        if before_start is None:
            # Network clients require an address. The desktop now starts even
            # when the NIC has no link. Older images log the IP at NIC init.
            wait_for(lambda t: any(line.startswith("[net] ") and "IP=10.0.2.15" in line
                                   for line in t.splitlines()), timeout=90)
        if console_token is not None:
            # User networking can accept TCP even when CranOS drops the SYN.
            # Complete the RFB 3.8 exchange through ServerInit on enabled boots.
            with socket.create_connection(("127.0.0.1", vnc_port), timeout=4) as vnc:
                try:
                    banner = vnc.recv(12, socket.MSG_WAITALL)
                except (TimeoutError, ConnectionResetError):
                    banner = b""
                if no_vnc:
                    assert not banner, banner
                else:
                    assert banner == b"RFB 003.008\n", banner
                    vnc.sendall(banner)
                    assert vnc.recv(2, socket.MSG_WAITALL) == b"\x01\x01"
                    vnc.sendall(b"\x01")
                    assert vnc.recv(4, socket.MSG_WAITALL) == bytes(4)
                    vnc.sendall(b"\x01")
                    init = vnc.recv(24, socket.MSG_WAITALL)
                    width, height, length = struct.unpack(">HH16xI", init)
                    assert width and height and 0 < length <= 128
                    assert vnc.recv(length, socket.MSG_WAITALL).startswith(b"CranOS")
            health = request("/health")
            assert health["auth_required"] == bool(console_token)
            for field in ("syn_retries", "late_syns", "overlaps", "gaps", "full"):
                assert isinstance(health["tcp_rx"][field], int) and health["tcp_rx"][field] >= 0
            assert health["vnc_port"] == (0 if no_vnc else 5900)
            if console_token:
                try:
                    request("/desktop")
                except HTTPError as error:
                    assert error.code == 401
                else:
                    raise AssertionError("Desktop exposed without a token")
                req = Request(f"http://127.0.0.1:{port}/desktop",
                              headers={"Authorization": f"Bearer {console_token}"})
                with urlopen(req, timeout=10) as response:
                    assert "windows" in json.load(response)
            else:
                assert "windows" in request("/desktop")
            print("PASS remote console", "HTTP bearer" if console_token else "HTTP open",
                  "VNC disabled" if no_vnc else "RFB 3.8 connected", flush=True)
        if exercise is not None:
            assert ready and ready.group(1) == "false", text[-1200:]
            return exercise(port)
        assert ready and ready.group(1) == ("true" if model_disk or preloaded else "false"), text[-1200:]
        assert ("[MODEL_RECOVERY] Configured model unavailable" in text) == second
        if second:
            assert request("/health")["milestones"]["recovery_reason"] == "Configured model unavailable"
        if tool:
            assert request("/health")["inference"]["supports_tools"]
            check_tool_turns(request, log)
            return

        def check_model(name, expected_backend="cpu", expected_reason="gpu_compute_unavailable"):
            health = request("/health")
            models = request("/models")
            arbiter = request("/gpu/vram_arbiter")
            assert health["status"] == "ok"
            assert models["active"] == health["model"] == name
            expected = {
                "backend": expected_backend,
                "supports_tools": False,
                "fallback_reason": expected_reason,
            } if name else None
            assert models["inference"] == health["inference"] == expected, (models, health)
            assert arbiter["llm_loaded"] == bool(name), arbiter
            assert arbiter["backend"] == (expected_backend if name else "none"), arbiter
            ms = health["milestones"]
            assert isinstance(ms["desktop_interactive_ms"], int), ms
            assert (isinstance(ms["model_ready_ms"], int) and ms["model_ready_ms"] >= ms["desktop_interactive_ms"]) == bool(name), ms
            summary = request("/tool", {"name": "sys_info", "args": {}})["result"]
            # UEFI owns preloaded weights. Only streamed weights use the arena.
            expected_mib = (1 if preloaded else 1 + STREAMED_MIB) if name else 0
            assert f"arena={expected_mib}/" in summary, summary

        check_model("CranOS-Probe" if model_disk or preloaded else "")
        assert "[selftest] cranpose_window_host ok=true" in text
        assert "[sandbox] Ring-3 W^X hardware isolation verified" in text
        assert "[sandbox] exchange verified owner=exclusive fault=discarded pages=clean" in text
        if model_disk or preloaded:
            assert ("Parsing preloaded GGUF" in text) == preloaded
            assert "[MODEL_READY]" in text and "backend=cpu" in text
            answer = request("/v1/chat/completions", {
                "messages": [{"role": "user", "content": "probe"}], "max_tokens": 1,
                "temperature": 0.0,
            })
            assert answer["choices"][0]["message"]["content"] == "READY", answer
            wait_for(lambda t: "[FIRST_TOKEN]" in t)
            assert isinstance(request("/health")["milestones"]["first_token_ms"], int)
            original = task("run", SOURCE)
            request("/models/unload", {})
            check_model("")
            if model_disk:
                # Strict fallback=fail on GPU-only profile must refuse silent CPU fallback.
                try:
                    request("/models/load?index=0&backend=gpu&fallback=fail", {})
                except HTTPError as err:
                    assert err.code == 500
                else:
                    raise AssertionError("Expected backend=gpu&fallback=fail to reject CPU fallback")
                check_model("")
                assert request("/health")["milestones"]["recovery_reason"] == "gpu_compute_unavailable"
                # Invalid backend selector must return 400.
                try:
                    request("/models/load?index=0&backend=bogus", {})
                except HTTPError as err:
                    assert err.code == 400
                else:
                    raise AssertionError("Expected backend=bogus to return 400")
                # Headless HTTP load keeps Chat separate (does not force Chat focus).
                request("/desktop", {"action": "close", "app": "chat"})
                loaded = request("/models/load?index=0&backend=cpu", {})
                check_model("CranOS-Probe", expected_backend="cpu", expected_reason="configured_cpu_backend")
                assert loaded["inference"] == request("/models")["inference"]
                assert request("/desktop")["focused"] != "Chat"
                # Idle cancel reports idle cleanly without poisoning future loads.
                cancel_res = request("/models/cancel", {})
                assert cancel_res["ok"] and not cancel_res["loading"] and not cancel_res["cancel_requested"], cancel_res
                request("/models/unload", {})
                check_model("")
                if nvme_monitor is not None:
                    with socket.socket(socket.AF_UNIX) as qmp_sock:
                        qmp_sock.settimeout(12)
                        qmp_sock.connect(str(nvme_monitor))
                        with qmp_sock.makefile("rb") as qmp_stream:
                            assert "QMP" in json.loads(qmp_stream.readline())

                            def qmp_call(command, **arguments):
                                qmp_sock.sendall(
                                    json.dumps({"execute": command, "arguments": arguments}).encode() + b"\n"
                                )
                                while True:
                                    reply = json.loads(qmp_stream.readline())
                                    if "event" not in reply:
                                        assert "return" in reply, (command, reply)
                                        return reply["return"]

                            qmp_call("qmp_capabilities")

                            def set_throttle(bps):
                                qmp_call(
                                    "block_set_io_throttle",
                                    device="models",
                                    bps=bps,
                                    bps_rd=0,
                                    bps_wr=0,
                                    iops=0,
                                    iops_rd=0,
                                    iops_wr=0,
                                )

                            def done_count():
                                return log.read_text(errors="replace").count("[llm] Done:")

                            def start_load_thread():
                                box = {}

                                def worker():
                                    try:
                                        box["ok"] = request("/models/load?index=0&backend=cpu", {})
                                    except HTTPError as err:
                                        box["err"] = (err.code, err.read().decode(errors="replace"))
                                    except Exception as exc:
                                        box["exc"] = exc

                                t = threading.Thread(target=worker, daemon=True)
                                t.start()
                                return t, box

                            def wait_health(pred, label):
                                end = time.monotonic() + 20
                                last = None
                                while time.monotonic() < end:
                                    last = request("/health")
                                    if pred(last):
                                        return last
                                    time.sleep(0.05)
                                raise AssertionError(f"Timed out waiting for {label}: {last}")

                            # 1) Negative headless test: unfocused Chat must NOT capture unrelated input as a prompt.
                            before_done = done_count()
                            request("/desktop", {"action": "close", "app": "chat"})
                            assert request("/desktop")["focused"] != "Chat"
                            set_throttle(MODEL_BPS)
                            t0, box0 = start_load_thread()
                            wait_health(lambda h: h["loading"], "loading=true (headless negative leg)")
                            request("/input", {"type": "text", "text": "not_a_prompt\n"})
                            h_neg = request("/health")
                            assert not h_neg["milestones"]["queued_prompt"], h_neg
                            set_throttle(0)
                            t0.join(timeout=20)
                            assert not t0.is_alive() and "ok" in box0, box0
                            time.sleep(0.3)
                            assert done_count() == before_done, "headless load turned unfocused input into a prompt"
                            assert request("/desktop")["focused"] != "Chat"
                            request("/models/unload", {})
                            check_model("")

                            # 2) Positive focused Chat test: in-flight enqueue + reject second enqueue -> single delivery.
                            request("/tool", {"name": "os_tune", "args": {"max_tokens": 64}})
                            request("/desktop", {"action": "open", "app": "chat"})
                            assert request("/desktop")["focused"] == "Chat"
                            set_throttle(MODEL_BPS)
                            t1, box1 = start_load_thread()
                            wait_health(lambda h: h["loading"], "loading=true (enqueue leg)")
                            request("/input", {"type": "text", "text": "queued\n"})
                            wait_health(lambda h: h["milestones"]["queued_prompt"], "queued_prompt=true")
                            request("/input", {"type": "text", "text": "second_rejected\n"})
                            wait_for(lambda text: "Rejected extra queued prompt" in text, timeout=15)
                            set_throttle(0)
                            t1.join(timeout=20)
                            assert not t1.is_alive() and "ok" in box1, box1
                            wait_for(lambda text: text.count("[llm] Done:") == before_done + 1, timeout=25)
                            time.sleep(0.4)
                            log_text = log.read_text(errors="replace")
                            assert log_text.count("[chat] User: queued") == 1, "queued prompt dispatched more than once"
                            assert done_count() == before_done + 1, "queued prompt delivered more than once"
                            check_model("CranOS-Probe", expected_backend="cpu", expected_reason="configured_cpu_backend")
                            assert not request("/health")["milestones"]["queued_prompt"]
                            request("/models/unload", {})
                            check_model("")

                            # 3) Second throttled load with focused Chat + API prompt -> cancelled mid-stream -> no replay.
                            request("/desktop", {"action": "open", "app": "chat"})
                            set_throttle(MODEL_BPS)
                            t2, box2 = start_load_thread()
                            wait_health(lambda h: h["loading"], "loading=true (cancel leg)")
                            request("/input", {"type": "text", "text": "cancelled\n"})
                            wait_health(lambda h: h["milestones"]["queued_prompt"], "queued_prompt=true (cancel leg)")
                            api_box = {}

                            def api_worker():
                                try:
                                    api_box["ok"] = request("/v1/chat/completions", {
                                        "messages": [{"role": "user", "content": "api_cancelled"}],
                                        "temperature": 0.0,
                                        "enable_thinking": False,
                                        "max_tokens": 1,
                                    })
                                except HTTPError as err:
                                    api_box["err"] = (err.code, err.read().decode(errors="replace"))
                                except Exception as exc:
                                    api_box["exc"] = exc

                            t_api = threading.Thread(target=api_worker, daemon=True)
                            t_api.start()
                            wait_health(lambda h: h["milestones"]["queued_api_prompt"], "queued_api_prompt=true")
                            live_cancel = request("/models/cancel", {})
                            assert live_cancel["ok"] and live_cancel["loading"] and live_cancel["cancel_requested"], live_cancel
                            t2.join(timeout=20)
                            t_api.join(timeout=20)
                            set_throttle(0)
                            assert not t2.is_alive() and "err" in box2, box2
                            assert box2["err"][0] == 500 and "Model load cancelled" in box2["err"][1], box2
                            assert not t_api.is_alive() and "err" in api_box, api_box
                            assert api_box["err"][0] == 503 and "Model load cancelled" in api_box["err"][1], api_box
                            cancelled_health = request("/health")
                            assert not cancelled_health["loading"] and cancelled_health["model"] == "", cancelled_health
                            assert cancelled_health["milestones"]["load_cancelled"], cancelled_health
                            assert cancelled_health["milestones"]["recovery_reason"] == "Model load cancelled", cancelled_health
                            assert not cancelled_health["milestones"]["queued_prompt"], cancelled_health
                            assert not cancelled_health["milestones"]["queued_api_prompt"], cancelled_health
                            check_model("")

                            # 4) Unthrottled fresh load after cancel must complete fast (no per-chunk spin) and not replay.
                            t_fast = time.monotonic()
                            reloaded = request("/models/load?index=0&backend=cpu", {})
                            fast_elapsed = time.monotonic() - t_fast
                            assert reloaded["ok"] and fast_elapsed < 3.0, (reloaded, fast_elapsed)
                            reloaded_health = request("/health")
                            assert not reloaded_health["milestones"]["load_cancelled"], reloaded_health
                            assert reloaded_health["milestones"]["recovery_reason"] is None, reloaded_health
                            time.sleep(0.5)
                            assert done_count() == before_done + 1, "cancelled prompt replayed after reload"
                            request("/models/unload", {})
                            check_model("")
                            print(f"PASS headless focus guard, queued prompt single delivery, mid-stream cancel, unthrottled load {fast_elapsed:.2f}s", flush=True)
            assert re.search(r"instance=(\d+)", original).group() in task("open")
            window(True)
            task("remove")
            return
        if second:
            restored = task("query")
            assert "pinned=true" in restored and "instance=stopped" in restored
            assert SOURCE in restored and "samples=0" in restored
            def route(action, entry=None, stale=False, **parameters):
                args = dict(action=action, **parameters)
                if entry:
                    args.update({key: entry[key] for key in ("handle", "run", "surface")})
                result = request("/tool", {"name": "application", "args": args})["result"]
                if stale:
                    assert "retired" in result, result
                    return
                return json.loads(result)

            item, = route("list")
            assert item["pinned"] and item["name"] == NAME and not item["run"]
            first = route("open", item)
            window(True)
            assert route("open", first) == first
            hidden = route("close", first)
            window(False)
            assert not hidden["surface"] and hidden["run"] == first["run"]
            second_view = route("open", hidden)
            assert second_view["surface"] != first["surface"]
            route("close", first, stale=True)
            route("invoke", first, stale=True, control="expired")
            window(True)
            assert route("list") == [second_view]
            stopped = route("stop", second_view)
            window(False)
            restarted = route("start", stopped)
            assert not restarted["surface"] and restarted["run"] != first["run"]
            route("stop", first, stale=True)
            assert route("list") == [restarted]
            task("remove")
            assert not route("list")
            print("PASS launcher routing and retired handles")
            return
        assert "gpu_c=" in task("sources")
        # No compiler image is installed. Both automatic waits and detached
        # requests must surface failure without publishing an ELF or hanging.
        def vm(**args):
            return request("/tool", {"name": "vm_exec", "args": args})["result"]
        def failed(build_id):
            """CranOS has a Linux kernel. The job ends when it finds no start files on the disk."""
            end = time.monotonic() + 10
            while not (status := vm(action="status", build_id=build_id)).startswith("error:"):
                assert time.monotonic() < end, status
                time.sleep(0.05)
        assert vm(cmd="true").startswith("error:")
        virt_ready = bool(request("/vm/virt/status")["hardware_virt_ready"])
        expected_linux = "available" if virt_ready else "unsupported"
        assert vm(action="backends") == f"default=linux_guest backends=linux_guest({expected_linux}),native_process(not_installed)"
        schemas_raw = request("/tool", {"name": "find_tools", "args": {"names": "rust_app,vm_exec"}})["result"]
        for tool_name in ("rust_app", "vm_exec"):
            match = re.search(rf'\{{[^\n]*"name":"{tool_name}"[^\n]*\}}', schemas_raw)
            assert match, (tool_name, schemas_raw)
            schema = json.loads(match[0])
            props = schema["parameters"]["properties"]
            assert props["backend"]["enum"] == ["auto", "linux_guest", "native_process"], (tool_name, props)
            if tool_name == "vm_exec":
                assert "backends" in props["action"]["enum"], props
        assert vm(action="pinned") == "pinned_builds=0"
        assert vm(action="pin", build_id=999).startswith("error: stale build_id")
        bad_backend = vm(action="run", backend="bogus", cmd="true")
        assert "unknown build backend" in bad_backend, bad_backend
        bad_type_backend = vm(action="run", backend=123, cmd="true")
        assert "invalid 'backend' parameter" in bad_type_backend, bad_type_backend
        native_win = vm(action="window", backend="native_process")
        assert "does not support interactive guest windows" in native_win, native_win
        assert not request("/vm/window")["active"]
        native_run = vm(action="run", backend="native_process", inputs="", cmd="true")
        assert "native_process build backend is not installed" in native_run and "arena_bytes_after=0" in native_run, native_run
        native_ticket = vm(action="start", backend="native_process", inputs="", cmd="true")
        native_id = int(re.search(r"build_id=(\d+)", native_ticket)[1])
        native_status = vm(action="status", build_id=native_id)
        assert "native_process build backend is not installed" in native_status and "arena_bytes_after=0" in native_status, native_status
        missing_in = vm(action="run", inputs="missing_source.rs", cmd="true")
        assert "declared input not found" in missing_in and "arena_bytes_after=0" in missing_in, missing_in
        bad_in = vm(action="run", inputs="../escape.rs", cmd="true")
        assert "invalid declared input path" in bad_in and "arena_bytes_after=0" in bad_in, bad_in
        bad_type_in = vm(action="run", inputs=123, cmd="true")
        assert "invalid 'inputs' parameter" in bad_type_in, bad_type_in
        try:
            request("/script", {"code": "return elf_run_build(999, 'app.elf');"})
        except HTTPError as err:
            assert err.code == 400, err.code
            script_stale = json.loads(err.read().decode())
            assert not script_stale["ok"] and "stale build_id" in script_stale["error"], script_stale
        else:
            raise AssertionError("Expected HTTP 400 from stale elf_run_build")
        ticket = vm(action="start", cmd="true")
        build_id = int(re.search(r"build_id=(\d+)", ticket)[1])
        failed(build_id)
        # A failed launch must retire its surface even before the first frame.
        ticket = vm(action="window")
        assert "surface_id=" in ticket, ticket
        build_id = int(re.search(r"build_id=(\d+)", ticket)[1])
        failed(build_id)
        assert not request("/vm/window")["active"]
        assert request("/vm/status")["vm_arena_used_bytes"] == 0
        assert not next(w for w in request("/desktop")["windows"] if w["app"] == "guest")["open"]
        # Failed Rust builds must return to the correct tool and publish no app.
        def rust_app(action, **args):
            reply = request("/tool", {"name": "rust_app", "args": dict(action=action, **args)})
            assert reply["tool"] == "rust_app", reply
            return reply["result"]
        assert rust_app("build", name="Test", source="Go: running=true;").startswith("error:")
        native_app = rust_app("build", name="Test", backend="native_process", source="Go: running=true;")
        assert "native_process build backend is not installed" in native_app, native_app
        assert rust_app("list") == "[]"
        assert request("/vm/status")["vm_arena_used_bytes"] == 0
        for action in ("check", "run"):
            bad = request("/tool", {"name": "compose_app", "args": {
                "action": action, "name": "bad", "code": "fn App(){Column(||{NoSuchControl();});}"}})
            assert "unknown control" in bad["result"], bad
        started = task("run", SOURCE)
        assert "visible=false" in started
        instance = re.search(r"instance=(\d+)", started).group()
        window(False)
        task("open")
        window(True)
        edit = task("run", "gpu_c 250 60 5 bars")
        assert instance in edit and "5 bars" in edit
        assert "smoothing=mean(5) plotted_average=unavailable" in edit, edit
        task("run", "gpu_c 250 60 999 bars", invalid=True)
        assert "5 bars" in task("query")
        assert SOURCE in task("undo")
        task("close")
        window(False)
        time.sleep(1)
        hidden = task("query")
        assert instance in hidden and int(re.search(r"samples=(\d+)", hidden)[1]) >= 2
        # A QEMU guest has no GPU temperature sensor. Time slots advance
        # without producing any real temperature readings.
        assert "smoothing=off" in hidden and "valid=0 [since_start] readings=0" in hidden, hidden
        result = request("/script", {"code": "return task_value('qemu_heat','peak');"})
        assert result["ok"] and "return" in result
        assert "pinned=true" in task("pin")
        assert "instance=stopped" in task("stop")
        assert request("/esp/write", {"path": "/EFI/cranos/MODEL.CFG",
                                      "content": MODEL, "confirm": True})["ok"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        print(log.read_text(errors="replace")[-4500:])


def check_console(tmp, efi, token, no_vnc):
    image = tmp / "console.img"
    build_image(str(efi), str(image), None, token=token, no_vnc=no_vnc,
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
    probe(tmp, image, exercise=lambda port: None, console_token=token, no_vnc=no_vnc)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        image = tmp / "esp.img"
        build_image(str(ROOT / "dist/cranos.efi"), str(image), None, self_test=True,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, False, console_token="")
        probe(tmp, image, True)
        for token, no_vnc in [(secrets.token_hex(32), False), ("", True), (secrets.token_hex(32), True)]:
            check_console(tmp, ROOT / "dist/cranos.efi", token, no_vnc)
        gguf = tmp / "probe.gguf"
        gguf.write_bytes(fixture_gguf(size_mib=STREAMED_MIB))
        disk = tmp / "models.img"
        build_gpt_ext4_disk(str(gguf), str(disk), str(tmp / "tree"))
        configured = tmp / "configured.img"
        build_image(str(ROOT / "dist/cranos.efi"), str(configured), None, self_test=True,
                    boot_model="vol0:/cranos/probe.gguf")
        gguf.write_bytes(fixture_gguf())
        preloaded = tmp / "preload.img"
        build_image(str(ROOT / "dist/cranos.efi"), str(preloaded), str(gguf), self_test=True)
        errors = []
        for kind, esp, options in [("ext4", configured, {"model_disk": disk, "nvme_monitor": tmp / "models.qmp"}),
                                   ("firmware", preloaded, {"preloaded": True})]:
            try:
                probe(tmp, esp, **options)
            except Exception as error:
                error.add_note(kind)
                errors.append(error)
        if errors:
            raise ExceptionGroup("Inference boot checks", errors)
        gguf.write_bytes(fixture_gguf(tool=True))
        build_image(str(ROOT / "dist/cranos.efi"), str(preloaded), str(gguf), self_test=True)
        probe(tmp, preloaded, preloaded=True, tool=True)
        print("PASS manual boot, live task, recovery, pin, ext4 and firmware first tokens")
