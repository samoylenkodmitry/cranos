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


def multi_layer_gguf(*, layers: int = 8, width: int = 256, size_mib: int = 4) -> bytes:
    """Deterministic multi-layer Qwen3 GGUF heavy enough to exercise real prefill overlap."""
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
        ("feed_forward_length", width),
        ("attention.head_count", 1),
    ]:
        metadata.append(string("qwen3." + key) + struct.pack("<II", 4, value))

    info = []
    data = bytearray()

    def tensor(name: str, shape: list[int], values: list[float]) -> None:
        info.append(
            string(name + ".weight")
            + struct.pack("<I", len(shape))
            + b"".join(struct.pack("<Q", dim) for dim in shape)
            + struct.pack("<IQ", 0, len(data))
        )
        data.extend(struct.pack(f"<{len(values)}f", *values))

    embedding = [1.0] * (width * 128)
    output = [0.0] * (width * 128)
    output[2 * width : 3 * width] = [1.0] * width
    ones = [1.0] * width
    zeros = [0.0] * (width * width)
    tensor("token_embd", [width, 128], embedding)
    tensor("output", [width, 128], output)
    tensor("output_norm", [width], ones)
    for l in range(layers):
        tensor(f"blk.{l}.attn_norm", [width], ones)
        tensor(f"blk.{l}.ffn_norm", [width], ones)
        for suffix in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
            tensor(f"blk.{l}.{suffix}", [width, width], zeros)

    header = (
        struct.pack("<4sIQQ", b"GGUF", 3, len(info), len(metadata))
        + b"".join(metadata)
        + b"".join(info)
    )
    raw = header + bytes(-len(header) % 32) + data
    return raw.ljust(max(len(raw), size_mib << 20), b"\x5a")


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

            # 1) Run a prompt while concurrently polling /desktop/controls.
            chat_box: dict[str, object] = {}

            def run_chat() -> None:
                try:
                    chat_box["resp"] = request(
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "probe " * 16}],
                            "max_tokens": 3,
                            "temperature": 0.0,
                            "enable_thinking": False,
                            "clear": True,
                        },
                        timeout=45.0,
                    )
                except Exception as exc:
                    chat_box["err"] = exc

            t = threading.Thread(target=run_chat, daemon=True)
            t.start()
            latencies_ms: list[float] = []
            while t.is_alive():
                t0 = time.monotonic()
                ctrls = request("/desktop/controls", timeout=5.0)
                dt_ms = (time.monotonic() - t0) * 1000.0
                assert "controls" in ctrls, ctrls
                latencies_ms.append(dt_ms)
                time.sleep(0.05)
            t.join(timeout=5.0)
            assert "err" not in chat_box, chat_box
            resp = chat_box["resp"]
            content = resp["choices"][0]["message"]["content"]
            assert "READY" in content, resp
            max_lat = max(latencies_ms) if latencies_ms else 0.0
            print(
                f"PASS cpus={cpus}: chat returned {content!r}, "
                f"{len(latencies_ms)} /desktop/controls polls, max={max_lat:.1f}ms",
                flush=True,
            )
            assert max_lat < 1500.0, f"desktop stalled during CPU LLM ({max_lat:.1f}ms)"

            # 2) Exercise Escape cancel during a Chat UI prompt and verify recovery on next turn.
            request("/desktop", {"action": "open", "app": "chat"})
            request("/input", {"type": "text", "text": ("cancel " * 20) + "\n"})
            time.sleep(0.15)
            request("/input", {"type": "key", "key": "Escape"})
            # Next API turn must still succeed cleanly after cancelling mid-flight.
            follow = request(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "after cancel"}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "clear": True,
                },
                timeout=30.0,
            )
            assert follow["choices"][0]["message"]["content"] == "READY", follow
            print(f"PASS cpus={cpus}: Escape cancel recovered cleanly for follow-up turn", flush=True)

        probe(tmp, esp, model_disk=model_disk, exercise=exercise, cpus=cpus, memory_mib=2048)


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
