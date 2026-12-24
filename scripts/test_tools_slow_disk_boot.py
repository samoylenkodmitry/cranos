#!/usr/bin/env python3
"""Exercise Kiwix, file search indexing, Terminal disk commands and the look for models on a slow NVMe disk.

With every read on the ext4 data disk taking 0.5 s, Kiwix discovery/search/read, file search
indexing, and Terminal `ls` / `cat` / `smart` / `zims` must keep desktop passes and disk waits
short while completing with exact results.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_ext4_boot import build_test_zim
from test_rust_app import Desktop
from test_task_boot import fixture_gguf, probe

READ_SECONDS = 0.5
MAX_DISK_WAIT_MS = 20.0
MAX_HEALTH_MS = 500.0


def wait(check, message, timeout=45):
    end = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < end, message() if callable(message) else message
        time.sleep(0.05)
    return value


class PauseTracker:
    def __init__(self, client):
        self.client = client
        self.longest_ms = 0.0
        self.disk_ms = 0.0

    def sample(self):
        raw, _ = self.client.get("/desktop/pause", timeout=15)
        reply = json.loads(raw)
        self.longest_ms = max(self.longest_ms, reply["longest_us"] / 1000.0)
        self.disk_ms = max(self.disk_ms, reply["disk_us"] / 1000.0)
        return reply

    def reset(self):
        self.sample()
        self.longest_ms = 0.0
        self.disk_ms = 0.0

    def check(self, label):
        self.sample()
        print(
            f"  [{label}] longest pass={self.longest_ms:.1f} ms, longest disk wait={self.disk_ms:.1f} ms",
            flush=True,
        )
        assert self.disk_ms < MAX_DISK_WAIT_MS, (label, self.disk_ms, self.longest_ms)


def http_while_checking_health(port, pause, method, path, body=None):
    result = {}

    def fetch():
        try:
            c = CranosClient("127.0.0.1", port)
            if method == "GET":
                result["body"], _ = c.get(path, timeout=45)
            else:
                code, text = c.post_json(path, body or {}, timeout=45)
                result["code"] = code
                result["body"] = text.encode("utf-8")
        except BaseException as err:
            result["error"] = err

    worker = threading.Thread(target=fetch)
    worker.start()
    probe_client = CranosClient("127.0.0.1", port)
    worst_health_ms = 0.0
    while worker.is_alive():
        t0 = time.monotonic()
        probe_client.get("/health", timeout=10)
        worst_health_ms = max(worst_health_ms, (time.monotonic() - t0) * 1000.0)
        pause.sample()
        time.sleep(0.05)
    worker.join()
    assert "error" not in result, result
    assert worst_health_ms < MAX_HEALTH_MS, (path, worst_health_ms)
    return result["body"].decode("utf-8", errors="replace"), worst_health_ms


def exercise(port, disk, log):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, None)
    pause = PauseTracker(client)

    # Let boot-time disk looks settle before enabling slow reads.
    wait(lambda: not pause.sample()["saving"], "boot save did not finish")
    time.sleep(1.5)
    disk.slow = {"read": READ_SECONDS}

    # 1. Kiwix: discover, search, and read article over HTTP on slow disk.
    reads_before = disk.count["read"]
    pause.reset()
    text, worst = http_while_checking_health(port, pause, "GET", "/zim/list?rescan=1")
    cat = json.loads(text)
    assert cat["count"] >= 1 and any(a["filename"] == "test_wiki.zim" for a in cat["archives"]), cat
    assert disk.count["read"] > reads_before, "expected slow reads during /zim/list"
    pause.check("kiwix-list")
    print(f"PASS Kiwix /zim/list async (worst /health={worst:.1f} ms)", flush=True)

    reads_before = disk.count["read"]
    pause.reset()
    text, worst = http_while_checking_health(
        port, pause, "GET", "/zim/search?q=Rust&archive=test_wiki.zim"
    )
    hits = json.loads(text)
    assert hits["ok"] and any("Rust" in h["title"] for h in hits["hits"]), hits
    assert disk.count["read"] > reads_before, "expected slow reads during /zim/search"
    pause.check("kiwix-search")
    print(f"PASS Kiwix /zim/search async (worst /health={worst:.1f} ms)", flush=True)

    reads_before = disk.count["read"]
    pause.reset()
    text, worst = http_while_checking_health(
        port, pause, "GET", "/zim/read?archive=test_wiki.zim&path=Rust_OS"
    )
    art = json.loads(text)
    assert art["ok"] and "Bare-metal Zstd article" in art["content"], art
    assert disk.count["read"] > reads_before, "expected slow reads during /zim/read"
    pause.check("kiwix-read")
    print(f"PASS Kiwix /zim/read async (worst /health={worst:.1f} ms)", flush=True)

    # 2. File search indexing on slow disk + query verification.
    reads_before = disk.count["read"]
    pause.reset()
    text, worst = http_while_checking_health(
        port, pause, "POST", "/search/index", {"path": "vol0:/docs", "max_files": 50, "max_mb": 4}
    )
    st = json.loads(text)
    assert st["ok"] and st["docs"] == 3, st
    assert disk.count["read"] > reads_before, "expected slow reads during /search/index"
    pause.check("search-index")
    raw, _ = client.get("/search/files?q=needle_token_42", timeout=15)
    found = json.loads(raw)
    assert found["ok"] and any("beta.txt" in h["path"] for h in found["hits"]), found
    print(f"PASS /search/index async ({st['docs']} docs, worst /health={worst:.1f} ms)", flush=True)

    # 3. Terminal built-ins (`ls`, `cat`, `smart`, `zims`) on slow disk.
    d.post("/desktop", dict(action="open", app="terminal", x=60, y=40, w=960, h=760))

    def term_labels():
        return [c["label"] for c in d.controls() if c["window"] == "Terminal"]

    wait(lambda: any(c["tag"] == "terminal:command" for c in d.controls()), "Terminal did not open")

    def run_term(cmd, expect, require_reads=True):
        d.press(tag="terminal:clear")
        reads0 = disk.count["read"]
        pause.reset()
        d.press(tag="terminal:command")
        d.post("/input", dict(type="text", text=cmd))
        wait(
            lambda: any(c["tag"] == "terminal:command" and cmd in c["label"] for c in d.controls()),
            lambda: f"terminal input did not accept {cmd!r}",
            timeout=10,
        )
        d.press(tag="terminal:run")
        wait(
            lambda: any(expect in t for t in term_labels()),
            lambda: f"terminal `{cmd}` missing {expect!r}: {term_labels()}",
            timeout=30,
        )
        if require_reads:
            assert disk.count["read"] > reads0, f"terminal `{cmd}` did not hit slow disk"
        pause.check(f"terminal-{cmd.split()[0]}")
        print(f"PASS Terminal `{cmd}` async", flush=True)

    run_term("ls vol0:/docs", "alpha.txt")
    run_term("cat vol0:/docs/alpha.txt", "asynchronously")
    run_term("smart", "QEMU NVMe Ctrl")
    # `zims` reuses the already-cached catalog unless rescanned, so reads may be 0.
    run_term("zims", "test_wiki.zim", require_reads=False)

    # 4. The look for models. A reader runs many times on a slow disk, but the log gets one list.
    def lists():
        return log.read_text(errors="replace").count("[ext4] Discovered 1 .gguf model(s)")

    for path in ("/models", "/bundle.json"):
        before, reads_before = lists(), disk.count["read"]
        pause.reset()
        text, worst = http_while_checking_health(port, pause, "GET", path)
        assert "/models/small.gguf" in text, text[:2000]
        assert disk.count["read"] > reads_before, f"expected slow reads during {path}"
        pause.check(path)
        assert lists() == before + 1 and "Discovered 0 .gguf" not in log.read_text(errors="replace"), path
        print(f"PASS {path} async (worst /health={worst:.1f} ms)", flush=True)

    d.post("/desktop", dict(action="open", app="models"))
    before = lists()
    pause.reset()
    d.press(tag="models:scan", label="Scan Disks")
    wait(lambda: d.controls(tag="models:scan", label="Scanning Disks"), "the button does not show the look")
    wait(lambda: d.controls(tag="models:scan", label="Scan Again"), "the look for models does not end")
    pause.check("models-window")
    assert lists() == before + 1
    # The first load looks for the models itself, but this list is there already.
    code, text = client.post_json("/models/load?name=missing", {}, timeout=45)
    assert code == 404 and lists() == before + 1, (code, text)
    print("PASS the Models window looks for models async", flush=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-tools-slow-") as directory:
        tmp = Path(directory)
        (tmp / "tree/kiwix").mkdir(parents=True)
        (tmp / "tree/docs/sub").mkdir(parents=True)
        (tmp / "tree/models").mkdir()
        (tmp / "tree/models/small.gguf").write_bytes(fixture_gguf(size_mib=1))
        (tmp / "tree/kiwix/test_wiki.zim").write_bytes(build_test_zim())
        (tmp / "tree/docs/alpha.txt").write_text("The quick brown fox searches asynchronously.\n")
        (tmp / "tree/docs/beta.txt").write_text("CranOS bare-metal needle_token_42 inside beta.\n")
        (tmp / "tree/docs/sub/gamma.txt").write_text("Nested directory file for search indexing.\n")
        subprocess.run(
            ["mke2fs", "-q", "-t", "ext4", "-b", "4096", "-d", tmp / "tree", tmp / "data.img", "32M"],
            check=True,
        )
        build_image(str(args.efi), str(tmp / "esp.img"), None)
        disk = FaultDisk(tmp / "data.img", tmp / "disk")
        try:
            probe(tmp, tmp / "esp.img", volumes=[disk.uri], exercise=lambda port: exercise(port, disk, tmp / "serial.log"))
        finally:
            disk.close()
    print("PASS Kiwix, file search indexing, Terminal commands and the look for models stay non-blocking on a slow disk", flush=True)


if __name__ == "__main__":
    main()
