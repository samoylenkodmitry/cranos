#!/usr/bin/env python3
"""KVM regression test for off-BSP CPU LLM inference and 0-spare-AP cancellation (#415 point 92).

Verifies two host topologies against a deterministic multi-layer synthetic GGUF:
1. Multi-core host (`cpus=4`, spare APs free): CPU prefill + decode runs off Core 0 while
   concurrent `/desktop/controls` polls stay responsive, and completion returns "READY".
2. Single-core host (`cpus=1`, zero spare APs): CPU prefill runs in 1-token cooperative slices
   with layer-level cancel, keeping `/desktop/controls` responsive and accepting Escape cancel
   without leaving the session wedged for the next turn.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def multi_layer_gguf(
    *, layers: int = 16, width: int = 1024, ffn: int = 2048, size_mib: int = 4
) -> bytes:
    """Deterministic multi-layer Qwen3 GGUF heavy enough to stall Core 0 on main during prefill."""
    def string(value: str) -> bytes:
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw

    vocab = ["<|im_end|>", "<|im_start|>", "READY", "Ġ", "Ċ"]
    vocab.extend(chr(i) for i in range(33, 127))
    vocab.extend(f"unused{i}" for i in range(128 - len(vocab)))
    metadata = [
        string("general.architecture") + struct.pack("<I", 8) + string("qwen3"),
        string("general.name") + struct.pack("<I", 8) + string("CranOS-OffBspProbe"),
        string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(vocab))
        + b"".join(map(string, vocab)),
    ]
    for key, value in [
        ("block_count", layers),
        ("embedding_length", width),
        ("feed_forward_length", ffn),
        ("attention.head_count", 1),
    ]:
        metadata.append(string("qwen3." + key) + struct.pack("<II", 4, value))

    info = []
    chunks: list[bytes] = []
    data_offset = 0

    def tensor_bytes(name: str, shape: list[int], raw: bytes) -> None:
        nonlocal data_offset
        info.append(
            string(name + ".weight")
            + struct.pack("<I", len(shape))
            + b"".join(struct.pack("<Q", dim) for dim in shape)
            + struct.pack("<IQ", 0, data_offset)
        )
        chunks.append(raw)
        data_offset += len(raw)

    one_f32 = struct.pack("<f", 1.0)
    ones_vec = one_f32 * width
    embedding_raw = one_f32 * (width * 128)
    output_raw = (b"\x00" * (width * 4 * 2)) + (one_f32 * width) + (b"\x00" * (width * 4 * (128 - 3)))
    zero_attn = b"\x00" * (width * width * 4)
    zero_ffn = b"\x00" * (width * ffn * 4)
    tensor_bytes("token_embd", [width, 128], embedding_raw)
    tensor_bytes("output", [width, 128], output_raw)
    tensor_bytes("output_norm", [width], ones_vec)
    for l in range(layers):
        tensor_bytes(f"blk.{l}.attn_norm", [width], ones_vec)
        tensor_bytes(f"blk.{l}.ffn_norm", [width], ones_vec)
        for suffix in ("attn_q", "attn_k", "attn_v", "attn_output"):
            tensor_bytes(f"blk.{l}.{suffix}", [width, width], zero_attn)
        tensor_bytes(f"blk.{l}.ffn_gate", [width, ffn], zero_ffn)
        tensor_bytes(f"blk.{l}.ffn_up", [width, ffn], zero_ffn)
        tensor_bytes(f"blk.{l}.ffn_down", [ffn, width], zero_ffn)

    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, len(info), len(metadata))
        + b"".join(metadata)
        + b"".join(info)
    )
    pad = bytes(-len(header) % 32)
    total = len(header) + len(pad) + data_offset
    tail = b"\x5a" * max(0, (size_mib << 20) - total)
    return b"".join([header, pad, *chunks, tail])


def make_requester(port: int):
    def request(path: str, payload=None, *, timeout: float = 30.0):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method="GET" if data is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return request


def run_case(efi: Path, cpus: int, gguf_bytes: bytes) -> None:
    with tempfile.TemporaryDirectory(prefix=f"cranos-llm-offbsp-{cpus}c-") as folder:
        tmp = Path(folder)
        esp = tmp / "esp.img"
        build_image(str(efi), str(esp), None, self_test=False, net_cfg=NET_CFG)

        gguf = tmp / "probe.gguf"
        gguf.write_bytes(gguf_bytes)
        model_disk = tmp / "models.img"
        build_gpt_ext4_disk(str(gguf), str(model_disk), str(tmp / "model_stage"))

        def exercise(port: int) -> None:
            request = make_requester(port)
            models = request("/models")
            assert len(models["models"]) == 1, models
            loaded = request("/models/load?index=0&backend=cpu", {})
            assert loaded.get("ok") is True, loaded

            # Reset pause high-water mark before running CPU LLM prompt.
            request("/desktop/pause")

            # 1) Run a prompt while concurrently polling /desktop/controls.
            chat_box: dict[str, object] = {}

            def run_chat() -> None:
                try:
                    chat_box["resp"] = request(
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "probe " * 20}],
                            "return_token_ids": True,
                            "max_tokens": 3,
                            "temperature": 0.0,
                            "enable_thinking": False,
                            "clear": True,
                        },
                        timeout=90.0,
                    )
                except Exception as exc:
                    chat_box["err"] = exc

            t = threading.Thread(target=run_chat, daemon=True)
            t.start()
            latencies_ms: list[float] = []
            max_pause_ms = 0.0
            while t.is_alive():
                t0 = time.monotonic()
                ctrls = request("/desktop/controls", timeout=5.0)
                dt_ms = (time.monotonic() - t0) * 1000.0
                assert "controls" in ctrls, ctrls
                latencies_ms.append(dt_ms)
                pause = request("/desktop/pause", timeout=5.0)
                max_pause_ms = max(max_pause_ms, pause.get("longest_us", 0) / 1000.0)
                time.sleep(0.05)
            t.join(timeout=5.0)
            pause = request("/desktop/pause", timeout=5.0)
            max_pause_ms = max(max_pause_ms, pause.get("longest_us", 0) / 1000.0)
            assert "err" not in chat_box, chat_box
            resp = chat_box["resp"]
            content = resp["choices"][0]["message"]["content"]
            assert "READY" in content, resp
            # The test model emits READY (vocabulary index 2) for each output token.
            assert resp["choices"][0]["token_ids"] == [2] * resp["usage"]["completion_tokens"], resp
            max_lat = max(latencies_ms) if latencies_ms else 0.0
            print(
                f"PASS cpus={cpus}: chat returned {content!r}, "
                f"{len(latencies_ms)} /desktop/controls polls, max_http={max_lat:.1f}ms, "
                f"max_desktop_pause={max_pause_ms:.1f}ms",
                flush=True,
            )
            assert max_lat < 150.0, f"desktop HTTP stalled during CPU LLM ({max_lat:.1f}ms)"
            assert max_pause_ms < 150.0, (
                f"desktop core stalled during CPU LLM ({max_pause_ms:.1f}ms)"
            )

            # 2) Popover Escape preservation + back-to-back Escape cancel during a Chat UI prompt
            #    followed immediately (0 sleep) by POST /v1/chat/completions.
            def find_ctrl(tag: str):
                ctrls = request("/desktop/controls", timeout=5.0)["controls"]
                return next((c for c in ctrls if c.get("tag") == tag), None)

            def wait_ctrl(tag: str, *, present: bool, timeout: float = 5.0):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    ctrls = request("/desktop/controls", timeout=5.0)["controls"]
                    has_bar = any(c.get("tag") == "bar:system" for c in ctrls)
                    hit = next((c for c in ctrls if c.get("tag") == tag), None)
                    if present and hit is not None:
                        return hit
                    if not present and has_bar and hit is None:
                        return None
                    time.sleep(0.05)
                raise AssertionError(
                    f"timed out waiting for control {tag!r} present={present}"
                )

            sys_btn = find_ctrl("bar:system")
            assert sys_btn is not None, "bar:system control missing"
            request(
                "/input",
                {
                    "type": "mouse",
                    "action": "click",
                    "x": round(sys_btn["x"] + sys_btn["w"] / 2),
                    "y": round(sys_btn["y"] + sys_btn["h"] / 2),
                },
            )
            wait_ctrl("menu:about", present=True)
            request("/input", {"type": "key", "code": "Escape"})
            wait_ctrl("menu:about", present=False)

            request("/desktop", {"action": "open", "app": "chat"})
            for round_idx in range(2):
                request("/input", {"type": "text", "text": (f"cancel{round_idx} " * 30) + "\n"})
                time.sleep(0.10)
                request("/input", {"type": "key", "code": "Escape"})
                follow = request(
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": f"after cancel {round_idx}"}],
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "enable_thinking": False,
                        "clear": True,
                    },
                    timeout=30.0,
                )
                assert follow["choices"][0]["message"]["content"] == "READY", follow
                assert "token_ids" not in follow["choices"][0], follow

            # 3) Clicking Stop (or fresh Escape) while a live API completion is running must
            #    deliver a clean terminal HTTP response instead of stranding the client.
            stop_box: dict[str, object] = {}

            def run_stopped_api() -> None:
                try:
                    stop_box["resp"] = request(
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "stoppable " * 30}],
                            "return_token_ids": True,
                            "max_tokens": 4,
                            "temperature": 0.0,
                            "enable_thinking": False,
                            "clear": True,
                        },
                        timeout=30.0,
                    )
                except Exception as exc:
                    stop_box["err"] = exc

            st = threading.Thread(target=run_stopped_api, daemon=True)
            st.start()
            time.sleep(0.15)
            request("/input", {"type": "key", "code": "Escape"})
            st.join(timeout=15.0)
            assert not st.is_alive(), "live API request hung after StopGeneration"
            assert "err" not in stop_box, stop_box
            assert "choices" in stop_box["resp"], stop_box
            stopped = stop_box["resp"]
            assert stopped["choices"][0]["token_ids"] == [2] * stopped["usage"]["completion_tokens"], stopped
            # A subsequent completion must still succeed cleanly after stopping the live API turn.
            after_stop = request(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "after api stop"}],
                    "return_token_ids": True,
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "clear": True,
                },
                timeout=30.0,
            )
            assert after_stop["choices"][0]["message"]["content"] == "READY", after_stop
            assert after_stop["choices"][0]["token_ids"] == [2], after_stop
            print(
                f"PASS cpus={cpus}: back-to-back Escape cancels + live API stop recovered cleanly",
                flush=True,
            )

        probe(tmp, esp, model_disk=model_disk, exercise=exercise, cpus=cpus, memory_mib=4096)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--efi", required=True, type=Path)
    args = ap.parse_args()
    gguf_bytes = multi_layer_gguf()
    run_case(args.efi, cpus=4, gguf_bytes=gguf_bytes)
    run_case(args.efi, cpus=1, gguf_bytes=gguf_bytes)
    print("LLM_OFFBSP_PASS", flush=True)


if __name__ == "__main__":
    main()
