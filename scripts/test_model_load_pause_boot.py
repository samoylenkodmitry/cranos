#!/usr/bin/env python3
"""KVM regression test for non-blocking model load and cancellation (#415).

Verifies that streaming, parsing, and dense-KV zeroing of a large GGUF model from NVMe
never stalls the desktop main loop:
1. Multi-core host (`cpus=4`): concurrent `/desktop/controls` and `/desktop/pause` polls stay
   responsive throughout `POST /models/load?index=0&backend=cpu`, `max_desktop_pause_ms < 100`,
   and the loaded model produces `"READY"` via `/v1/chat/completions`.
2. Mid-load cancellation: `POST /models/cancel` aborts an in-flight `POST /models/load` cleanly
   without wedging the HTTP client, NVMe Queue #2, AP parser, or Model Arena, and a subsequent
   load + completion succeeds.
3. Single-core host (`cpus=1`, zero spare APs): fallback streaming + BSP parse + stepped KV
   zeroing stays bounded and produces `"READY"`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_llm_offbsp_boot import NET_CFG, make_requester, multi_layer_gguf
from test_task_boot import probe


def request_raw(port: int, path: str, payload=None, *, timeout: float = 60.0):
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


def run_case(efi: Path, cpus: int, gguf_bytes: bytes, *, test_cancel: bool) -> None:
    with tempfile.TemporaryDirectory(prefix=f"cranos-model-load-{cpus}c-") as folder:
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

            # Reset high-water desktop pause counter before starting the model load.
            request("/desktop/pause")

            load_box: dict[str, object] = {}

            def run_load() -> None:
                try:
                    load_box["resp"] = request_raw(
                        port, "/models/load?index=0&backend=cpu", {}, timeout=120.0
                    )
                except Exception as exc:
                    load_box["err"] = exc

            t = threading.Thread(target=run_load, daemon=True)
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
                time.sleep(0.02)
            t.join(timeout=5.0)
            pause = request("/desktop/pause", timeout=5.0)
            max_pause_ms = max(max_pause_ms, pause.get("longest_us", 0) / 1000.0)

            assert "err" not in load_box, load_box
            status, loaded = load_box["resp"]
            assert status == 200 and loaded.get("ok") is True, (status, loaded)

            max_lat = max(latencies_ms) if latencies_ms else 0.0
            print(
                f"PASS cpus={cpus}: loaded {loaded.get('size_mib')} MiB, "
                f"{len(latencies_ms)} /desktop/controls polls, max_http={max_lat:.1f}ms, "
                f"max_desktop_pause={max_pause_ms:.1f}ms",
                flush=True,
            )
            assert len(latencies_ms) >= 3, (
                f"expected concurrent desktop polls during load, got {len(latencies_ms)}"
            )
            assert max_lat < 150.0, f"desktop HTTP stalled during model load ({max_lat:.1f}ms)"
            limit_ms = 100.0 if cpus >= 4 else 150.0
            assert max_pause_ms < limit_ms, (
                f"desktop core stalled during model load ({max_pause_ms:.1f}ms >= {limit_ms:.1f}ms)"
            )

            # Verify the async-streamed weights and incrementally zeroed KV cache run cleanly.
            chat = request(
                "/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "check"}],
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "enable_thinking": False,
                    "clear": True,
                },
                timeout=60.0,
            )
            content = chat["choices"][0]["message"]["content"]
            assert "READY" in content, chat

            if test_cancel:
                unloaded = request("/models/unload", {})
                assert unloaded.get("ok") is True, unloaded
                request("/desktop/pause")

                cancel_box: dict[str, object] = {}

                def run_cancelable_load() -> None:
                    try:
                        cancel_box["resp"] = request_raw(
                            port, "/models/load?index=0&backend=cpu", {}, timeout=60.0
                        )
                    except Exception as exc:
                        cancel_box["err"] = exc

                ct = threading.Thread(target=run_cancelable_load, daemon=True)
                ct.start()
                cancel_sent = False
                deadline = time.monotonic() + 15.0
                while ct.is_alive() and time.monotonic() < deadline:
                    resp = request("/models/cancel", {})
                    if resp.get("loading"):
                        cancel_sent = True
                        break
                    time.sleep(0.01)
                ct.join(timeout=20.0)
                assert not ct.is_alive(), "cancelled POST /models/load hung"
                assert "err" not in cancel_box, cancel_box
                c_status, c_body = cancel_box["resp"]
                cancel_pause_ms = request("/desktop/pause", timeout=5.0).get("longest_us", 0) / 1000.0
                print(
                    f"PASS cpus={cpus}: cancel_sent={cancel_sent} status={c_status} "
                    f"body={c_body} max_pause={cancel_pause_ms:.1f}ms",
                    flush=True,
                )
                assert cancel_pause_ms < 150.0, f"cancel stalled desktop ({cancel_pause_ms:.1f}ms)"
                if cancel_sent:
                    assert c_status == 500 and c_body.get("ok") is False, (c_status, c_body)

                # Reload cleanly after cancellation and verify inference still works.
                r_status, reloaded = request_raw(
                    port, "/models/load?index=0&backend=cpu", {}, timeout=120.0
                )
                assert r_status == 200 and reloaded.get("ok") is True, (r_status, reloaded)
                after = request(
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "after cancel"}],
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "enable_thinking": False,
                        "clear": True,
                    },
                    timeout=60.0,
                )
                assert after["choices"][0]["message"]["content"] == "READY", after
                print(f"PASS cpus={cpus}: reload + inference after cancel succeeded", flush=True)

        probe(tmp, esp, model_disk=model_disk, exercise=exercise, cpus=cpus, memory_mib=4096)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--efi", required=True, type=Path)
    args = ap.parse_args()
    # 16 layers x (4*1024^2 + 3*1024*2048) x 4 B = ~641 MiB valid Qwen3 GGUF.
    gguf_bytes = multi_layer_gguf()
    run_case(args.efi, cpus=4, gguf_bytes=gguf_bytes, test_cancel=True)
    run_case(args.efi, cpus=1, gguf_bytes=gguf_bytes, test_cancel=False)
    print("MODEL_LOAD_PAUSE_PASS", flush=True)


if __name__ == "__main__":
    main()
