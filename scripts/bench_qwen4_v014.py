#!/usr/bin/env python3
"""Focused bare-metal benchmark runner for CranOS v0.14 Qwen4-35B-A3B."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request


def req_json(base: str, method: str, path: str, body: dict | None = None, timeout: float = 180.0) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", errors="replace"))


def req_text(base: str, path: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(f"{base}{path}", timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def wait_up(base: str, max_s: float = 90.0) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_s:
        try:
            return req_json(base, "GET", "/health", timeout=3.0)
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"CranOS did not answer at {base} within {max_s}s")


def tail_matching(logs: str, pattern: str, n: int = 8) -> list[str]:
    rx = re.compile(pattern)
    hits = [ln for ln in logs.splitlines() if rx.search(ln)]
    return hits[-n:]


def make_long_prompt(target_words: int = 1900, mode: str = "needle") -> str:
    # ~1.98 tokens/word on structured telemetry lines (1900w ~= 3.8K tok, 4100w ~= 8.1K tok, 6200w ~= 12.2K tok).
    fact = "CRITICAL_NODE_KEY=CRAN-7741-OMEGA in rack B14 port 9."
    filler = (
        "Telemetry heartbeat nominal on ring-zero node: NVMe queue depth 4, "
        "DRAM ECC zero uncorrected errors, PCIe Gen3 x16 link active at 8.0 GT/s, "
        "power rail 12.04V steady, fan curve linear across thermal zone two. "
    )
    chunks = ["Below is a hardware log archive.\n", fact, "\n"]
    w = len(fact.split()) + 6
    idx = 0
    while w < target_words:
        line = f"[{idx:04d}] {filler}\n"
        chunks.append(line)
        w += len(line.split())
        idx += 1
    if mode == "summary":
        chunks.append(
            "\nQuestion: State the exact CRITICAL_NODE_KEY, rack, and port from the log archive, "
            "then write a concise 4-line JSON health report summarizing the nominal telemetry metrics."
        )
    else:
        chunks.append(
            "\nQuestion: What is the exact CRITICAL_NODE_KEY, rack, and port? "
            "Reply concisely with the key, rack, and port only."
        )
    return "".join(chunks)


def run_chat(base: str, label: str, prompt: str, max_tokens: int = 80, greedy: bool = True, clear: bool = True) -> None:
    t0 = time.monotonic()
    res = req_json(
        base,
        "POST",
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "greedy": greedy,
            "clear": clear,
        },
        timeout=240.0,
    )
    dt = time.monotonic() - t0
    txt = ""
    choices = res.get("choices") or []
    if choices:
        txt = (choices[0].get("message") or {}).get("content", "")
    logs = req_text(base, "/logs")
    done = tail_matching(logs, r"\[llm\] Done:", 1)
    pref = tail_matching(logs, r"\[nvgpu-qwen4\] prefill", 1)
    dec = tail_matching(logs, r"\[nvgpu-qwen4\] decode:", 1)
    print(f"\n--- {label} (wall={dt:.2f}s) ---")
    if pref:
        print(" ", pref[-1])
    if done:
        print(" ", done[-1])
    if dec:
        print(" ", dec[-1])
    preview = txt.replace("\n", "\\n")[:220]
    print(f"  out: {preview}")


def run_config(
    base: str,
    model_sel: str,
    dense_q4: bool,
    long_words: list[int],
    ctx: int = 16384,
    dflash: bool = True,
    draft_max: int = 7,
    p_min: int = 0,
    moe_spec: int = 0,
    do_sweep: bool = False,
    do_prose: bool = True,
    do_sampled: bool = False,
) -> None:
    tag = (
        f"{model_sel} dense={'Q4_0' if dense_q4 else 'Q8_0'} ctx={ctx} "
        f"df={'on' if dflash else 'off'}(k={draft_max},p={p_min}) mspec={moe_spec}"
    )
    print(f"\n==================== {tag} ====================")
    req_json(base, "POST", "/models/unload", timeout=30.0)
    cfg = req_json(
        base,
        "POST",
        f"/gpu/config?dense_q4={'1' if dense_q4 else '0'}&promote_min_freq=2&max_promote=1"
        f"&max_inflight=2&ctx={ctx}&dflash={'1' if dflash else '0'}"
        f"&draft_max={draft_max}&p_min={p_min}&moe_spec={moe_spec}",
        timeout=15.0,
    )
    print("  cfg:", json.dumps({k: cfg.get(k) for k in ("dense_q4", "ctx", "dflash", "draft_max", "p_min", "moe_spec")}))
    t0 = time.monotonic()
    ld = req_json(base, "POST", f"/models/load?name={model_sel}", timeout=240.0)
    print(f"  load ({time.monotonic()-t0:.1f}s):", ld)
    logs = req_text(base, "/logs")
    for ln in tail_matching(logs, r"\[q4-cache\]|\[nvgpu-qwen4\] READY|\[nvgpu-dflash2\]|\[nvgpu-llm\] parity|mapped host", 14):
        print(" ", ln)

    code1 = "Write a clean, idiomatic Rust binary_search function on &[i32] returning Option<usize> with a brief explanation."
    code2 = "Write a clean, idiomatic Rust ring buffer RingBuf<T, const N: usize> with push and pop methods."
    math_p = "A train travels 180 km at 60 km/h and then 240 km at 80 km/h. Compute the average speed for the entire trip step by step."
    json_p = "Return a valid JSON object listing 4 PCIe device health fields (link_speed, link_width, aer_uncorr, status) with realistic sample values for an RTX 2070."
    prose_p = "Explain in one clear technical paragraph how PCIe BAR2 write-combining differs from coherent DMA system memory on x86_64."

    run_chat(base, f"{tag} | code-1 (cold)", code1, max_tokens=96, greedy=True, clear=True)
    run_chat(base, f"{tag} | code-2 (warm)", code2, max_tokens=128, greedy=True, clear=True)
    run_chat(base, f"{tag} | math (warm)", math_p, max_tokens=128, greedy=True, clear=True)
    run_chat(base, f"{tag} | json (warm)", json_p, max_tokens=128, greedy=True, clear=True)
    if do_prose:
        run_chat(base, f"{tag} | prose (warm)", prose_p, max_tokens=128, greedy=True, clear=True)
    if do_sampled:
        run_chat(base, f"{tag} | code-2 (sampled)", code2, max_tokens=96, greedy=False, clear=True)

    if do_sweep:
        for df_on, dm, pm, ms in (
            (False, 0, 0, 0),
            (True, 5, 0, 0),
            (True, 7, 20, 0),
            (True, 7, 40, 0),
            (True, 7, 0, 24),
            (True, 7, 0, 16),
        ):
            req_json(
                base,
                "POST",
                f"/gpu/config?dflash={'1' if df_on else '0'}&draft_max={dm}&p_min={pm}&moe_spec={ms}",
                timeout=15.0,
            )
            sub = f"df={'on' if df_on else 'off'} k={dm} p={pm} mspec={ms}"
            run_chat(base, f"{model_sel} | sweep {sub} | code-2", code2, max_tokens=128, greedy=True, clear=True)
        # Restore exact lossless settings before long-context tests.
        req_json(
            base,
            "POST",
            f"/gpu/config?dflash={'1' if dflash else '0'}&draft_max={draft_max}&p_min={p_min}&moe_spec={moe_spec}",
            timeout=15.0,
        )

    for w in long_words:
        run_chat(
            base,
            f"{tag} | long-ctx (w={w}, summary+needle)",
            make_long_prompt(w, mode="summary"),
            max_tokens=96,
            greedy=True,
            clear=True,
        )


def cache_curve(base: str, sizes: list[int]) -> None:
    """Runs the same questions with several sizes of the expert cache, with the model that is loaded."""
    questions = (
        "Write a clean, idiomatic Rust ring buffer RingBuf<T, const N: usize> with push and pop methods.",
        "Explain in one clear technical paragraph how PCIe BAR2 write-combining differs from coherent DMA system memory on x86_64.",
        "A train travels 180 km at 60 km/h and then 240 km at 80 km/h. Compute the average speed for the entire trip step by step.",
    )
    for mib in sizes:
        req_json(base, "POST", f"/gpu/config?cache_mib={mib}", timeout=15.0)
        # The first round fills the cache. Only the second one counts.
        for turn in ("fill", "count"):
            req_json(base, "POST", "/gpu/config?reset_prof=1", timeout=15.0)
            for number, question in enumerate(questions):
                run_chat(base, f"cache={mib} MiB | {turn} {number}", question, max_tokens=256, greedy=True, clear=True)
            print(f"CACHE {mib} MiB {turn}:", req_json(base, "GET", "/gpu/config", timeout=15.0).get("prof"))
    req_json(base, "POST", "/gpu/config?cache_mib=0", timeout=15.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default="192.168.50.28")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--long-words", default="1900,4100,6200", help="comma-separated word counts (empty to skip)")
    ap.add_argument("--only", default="all", help="all | q4 | q2 | q4q8 | q4q4 | q2q8 | q2q4")
    ap.add_argument("--no-dflash", action="store_true")
    ap.add_argument("--draft-max", type=int, default=7)
    ap.add_argument("--p-min", type=int, default=0)
    ap.add_argument("--moe-spec", type=int, default=0)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--sampled", action="store_true")
    ap.add_argument("--cache-mib", default="", help="sizes for the expert cache, 0 is all: 0,4849,3825,1777")
    ap.add_argument("--unload-reboot", action="store_true")
    args = ap.parse_args()
    base = f"http://{args.ip}:{args.port}"
    long_words = [int(x) for x in args.long_words.split(",") if x.strip()]

    h = wait_up(base)
    print("HEALTH:", json.dumps(h))
    models = req_json(base, "GET", "/models")
    print("MODELS:", json.dumps(models))
    if not h.get("gpu"):
        print("GPU INIT:", req_json(base, "POST", "/gpu/init", timeout=60.0))

    dflash = not args.no_dflash
    matrix = []
    if args.only in ("all", "q4", "q4q8"):
        matrix.append(("Q4_K_M", False, long_words if args.only in ("all", "q4", "q4q8") else []))
    if args.only in ("all", "q4", "q4q4"):
        matrix.append(("Q4_K_M", True, long_words if args.only in ("q4q4",) else long_words[:1]))
    if args.only in ("all", "q2", "q2q8"):
        matrix.append(("Q2_K", False, long_words if args.only in ("q2q8",) else long_words[:1]))
    if args.only in ("all", "q2", "q2q4"):
        matrix.append(("Q2_K", True, long_words))

    for i, (m, dq4, lw) in enumerate(matrix):
        run_config(
            base,
            m,
            dense_q4=dq4,
            long_words=lw,
            ctx=args.ctx,
            dflash=dflash,
            draft_max=args.draft_max,
            p_min=args.p_min,
            moe_spec=args.moe_spec,
            do_sweep=args.sweep and (i == len(matrix) - 1 or args.only in ("q4q8", "q4q4", "q2q8", "q2q4")),
            do_sampled=args.sampled,
        )

    if args.cache_mib:
        cache_curve(base, [int(x) for x in args.cache_mib.split(",")])

    print("\nFINAL HEALTH:", json.dumps(req_json(base, "GET", "/health")))
    if args.unload_reboot:
        req_json(base, "POST", "/models/unload", timeout=30.0)
        print("GPU UNLOAD:", req_json(base, "POST", "/gpu/unload", timeout=30.0))
        print("REBOOT:", req_json(base, "POST", "/reboot", timeout=10.0))


if __name__ == "__main__":
    main()
