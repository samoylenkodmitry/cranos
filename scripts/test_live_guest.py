#!/usr/bin/env python3
"""Exercise a live Linux guest on an idle CranOS host with a builder disk."""
import argparse
import json
from pathlib import Path
import re
import socket
import statistics
import struct
import threading
import time

from cranos_ctl import CranosClient



# A separate Linux guest sends a complete frame followed by a bad stride.
# It sends another frame only after losing focus, while the window is hidden.
PENDING_FRAME = r"""set -e
cat > pending.rs <<'RS'
#![no_std]
core::arch::global_asm!(r#"
.section .data
pixels: .fill 4096,4,0xff87451e
.section .text
.global _start
_start:
    lea rbx,[rip+pixels]
    mov edi,[rbx]
    mov edi,[rbx+4096]
    mov edi,[rbx+8192]
    mov edi,[rbx+12288]
    mov edi,[rbx+16380]
    mov rcx,0x4000000040
    mov edx,256
    mov eax,0xc4a00004
    vmmcall
    mov edx,1
    mov eax,0xc4a00004
    vmmcall
again:
    mov eax,0xc4a00002
    vmmcall
    mov rdi,0x6000000000000
    cmp rax,rdi
    jne again
    mov edx,256
    mov eax,0xc4a00004
    vmmcall
    jmp again
"#);
RS
rustc --edition 2024 --crate-type lib --emit=obj -C panic=abort --sysroot /mnt/rust pending.rs -o pending.o
ld -nostdlib -static -o pending pending.o
./pending
"""


def check(client, capture=None, chat=False):
    def get(path):
        return json.loads(client.get(path)[0])

    def post(path, data, expected=200):
        code, text = client.post_json(path, data)
        assert code == expected, (path, code, text)
        return json.loads(text)

    def vm(action, **args):
        result = post("/tool", {"name": "vm_exec", "args": dict(action=action, **args)})["result"]
        print("vm_exec", action, result[:350], flush=True)
        return result

    def wait(condition, timeout=10):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = get("/vm/window")
            if condition(state):
                return state
            time.sleep(0.04)
        raise AssertionError(state)

    def frame(label):
        data = client.get("/screen.bmp?scale=1", timeout=45)[0]
        assert data[:2] == b"BM"
        if capture:
            (capture / f"{label}.bmp").write_bytes(data)
        return data

    def talk():
        # Enter a local prompt while Linux remains alive behind Chat.
        prompt = "What is 17 plus 25? Reply with just the number."
        marker = "[chat] User: " + prompt
        def logs():
            return client.get("/logs")[0].decode(errors="replace")
        assert marker not in logs(), "use a fresh chat"
        post("/input", dict(type="text", text=prompt + "\n"))
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            time.sleep(0.25)
            text = logs()
            if marker in text and "[llm] Done:" in text.split(marker)[-1]:
                turn = text.split(marker)[-1]
                assert re.search(r"(?m)^\s*42(?:\b|$)", turn), turn
                print("PASS local chat answered 42 during the Linux session")
                return
        raise AssertionError(text[-1500:])

    def start(**kwargs):
        ticket = vm("window", **kwargs)
        match = re.match(r"build_id=(\d+) queued surface_id=(\d+)", ticket)
        assert match, ticket
        return tuple(map(int, match.groups()))

    def ready(job):
        state = wait(lambda s: not s["active"] or s["presented"], 75)
        if not state["active"]:
            raise AssertionError(vm("status", build_id=job))
        print("status", state, flush=True)
        assert state["instance"] == job and state["focused"] and state["frame_bytes"] > 0
        assert get("/vm/status")["vm_arena_used_bytes"] > 0
        return state

    def released():
        state = wait(lambda s: not s["active"])
        assert not state["pending"] and state["queued"] == state["frame_bytes"] == 0
        assert get("/vm/status")["vm_arena_used_bytes"] == 0
        assert get("/health")["model"] == model

    model = get("/health")["model"]
    assert not get("/vm/window")["active"] and get("/vm/status")["vm_arena_used_bytes"] == 0
    assert get("/desktop")["layout"] == "floating"
    job, surface = start()
    try:
        first = ready(job)
        assert "busy" in vm("start", cmd="true")
        # A previous remote connection can leave Guest anywhere on the desktop.
        # Establish the same overlap before sampling the visible pixel counts.
        layout = post("/desktop", dict(action="focus", app="guest", surface_id=surface,
                                       x=100, y=84, w=768, h=483))
        assert any(w["app"] == "guest" and w["open"] for w in layout["windows"]), layout
        wait(lambda s: s["focused"] and s["viewport"] == [768, 448])
        initial = frame("first")
        picture = next(c for c in get("/desktop/controls")["controls"] if c["tag"] == "guest:view")
        mouse = dict(type="mouse", action="click", x=round(picture["x"]) + 114, y=round(picture["y"]) + 80)
        post("/input", mouse)
        changed = wait(lambda s: s["input_frames"] > first["input_frames"])
        assert changed["presented"] > first["presented"]
        painted = frame("painted")
        amber = bytes.fromhex("4eb4fd")  # BGR in the 24-bit desktop capture.
        mint = bytes.fromhex("bada41")
        assert painted.count(amber) > initial.count(amber) + 100, "no painted tile"
        visible = painted.count(mint)
        assert visible > 10000, visible
        print("status after click", changed)
        assert post("/desktop", dict(action="focus", app="chat", x=240, y=24,
                                     w=930, h=655))["focused"] == "Chat"
        wait(lambda s: not s["focused"])
        if chat:
            talk()
        assert frame("occluded").count(mint) < visible // 2
        assert get("/vm/window")["instance"] == job
        w = post("/desktop", dict(action="focus", app="guest", surface_id=surface,
                                   x=100, y=72, w=624, h=398))
        assert w["focused"] == "Guest"
        state = wait(lambda s: s["focused"] and s["viewport"][0] == 624)
        timings = []
        for key in ["ArrowRight", "ArrowLeft"] * 10:
            post("/input", dict(type="key", code=key))
            state = wait(lambda s: s["input_frames"] > state["input_frames"])
            timings.append(state["input_to_present_us"])
        assert frame("resized").count(mint) > visible // 2, "guest is still occluded"
        assert state["instance"] == job and state["dropped"] == 0
        print("status before close", state)
        print("Input to present in microseconds", timings, "p95", statistics.quantiles(
            timings, n=20, method="inclusive")[18])
        start_close = time.monotonic()
        post("/desktop", dict(action="close", app="guest", surface_id=surface))
        print("Close round trip ms", round((time.monotonic() - start_close) * 1000, 1))
        result = vm("status", build_id=job)
        assert "cancelled arena_bytes_after=0" in result
        released()
        job, new = start()
        assert new != surface
        post("/desktop", dict(action="close", app="guest", surface_id=surface), 409)
        ready(job)
        post("/input", dict(type="key", code="Escape"))
        released()
        assert "exit_status=0" in vm("status", build_id=job)
        job, _ = start(cmd="exit 17")
        released()
        assert vm("status", build_id=job).startswith("error:")
        print("PASS Linux input, resize, cancellation, restart, normal exit and failed guest")

        job, new = start(cmd=PENDING_FRAME)
        first = ready(job)
        assert first["rejected"] == 1 and first["frames"] == 1, first
        assert frame("retained").count(bytes.fromhex("87451e")) > 50000
        post("/desktop", dict(action="minimize", app="guest", surface_id=new))
        queued = wait(lambda s: s["pending"])
        assert queued["frames"] == 2 and queued["presented"] == 1
        post("/desktop", dict(action="close", app="guest", surface_id=new))
        released()
        print("PASS rejected guest frame kept previous pixels and close discarded pending frame")
    finally:
        if get("/vm/window")["active"]:
            vm("cancel", build_id=job)



def check_remote(client, bind_ip, peer_ip):
    """Serve a synthetic CRNW stream, then interrupt its second frame."""
    def status(path):
        return json.loads(client.get(path)[0])

    def send(conn, complete):
        command = conn.makefile("rb", buffering=0)
        packet = bytearray()
        while len(packet) < 16:
            part = command.read(16 - len(packet))
            assert part, packet
            packet.extend(part)
        assert packet[:6] == b"CRNW\x01\x01", packet
        payload = bytes.fromhex("163ebaFF") * (480 * 270)
        conn.sendall(struct.pack("<4sBBHIIII", b"CRNF", 1, 1, 0, 480, 270,
                                 1 if complete else 2, len(payload)))
        conn.sendall(payload if complete else payload[:400])

    with socket.socket() as listener:
        listener.bind((bind_ip, 0))
        listener.settimeout(20)
        listener.listen(1)
        port = listener.getsockname()[1]

        def peer():
            with listener.accept()[0] as conn:
                conn.settimeout(45)
                send(conn, True)
                send(conn, False)

        worker = threading.Thread(target=peer, daemon=True)
        worker.start()
        code, text = client.post_json(f"/remote/connect?host={peer_ip}&port={port}", {})
        assert code == 200, text
        try:
            code, text = client.post_json("/remote/pull?present=1", {})
            assert code == 200 and json.loads(text)["center"] == [186, 62, 22, 255], text
            deadline = time.monotonic() + 10
            while not status("/vm/window").get("presented"):
                assert time.monotonic() < deadline, status("/vm/window")
                time.sleep(0.1)
            frame = client.get("/screen.bmp?scale=1", timeout=45)[0]
            assert frame.count(bytes.fromhex("163eba")) > 50000
            code, text = client.post_json("/remote/pull?present=1", {})
            assert code == 502, text
            assert not status("/remote/status")["connected"]
            assert not status("/vm/window")["active"]
            assert not status("/vm/status")["vm_arena_used_bytes"]
            print("PASS remote frame and mid-frame disconnect", text.strip())
        finally:
            client.post_json("/remote/disconnect", {})
            worker.join(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--chat", action="store_true", help="Send one local inference request during the test")
    parser.add_argument("--remote-ip", help="Serve test pixels on this local IPv4 address reachable from CranOS")
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir()
    client = CranosClient(args.host, args.port)
    check(client, args.capture, args.chat)
    if args.remote_ip:
        check_remote(client, args.remote_ip, args.remote_ip)
