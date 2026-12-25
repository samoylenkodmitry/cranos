#!/usr/bin/env python3
"""Zero-dependency host CLI for operating bare-metal CranOS rescue nodes over LAN."""

import argparse
import http.client
import io
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse


class CranosClient:
    def __init__(self, host: str, port: int = 8080, token: str | None = None):
        self.host, self.port = host, port
        self.base = f"http://{host}:{port}"
        self.token = token or os.environ.get("CRANOS_TOKEN") or ""
        self._lock = threading.Lock()
        self._idle: list[tuple[http.client.HTTPConnection, float]] = []
        self.connect_count = 0
        self.requests_sent = 0

    def close(self) -> None:
        with self._lock:
            conns, self._idle = self._idle, []
        for conn, _ in conns:
            try:
                conn.close()
            except OSError:
                pass

    def _headers(self, extra: dict | None = None, *, keep_alive: bool = True) -> dict:
        h = dict(extra or {})
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        if not any(k.lower() == "connection" for k in h):
            h["Connection"] = "keep-alive" if keep_alive else "close"
        return h

    def _acquire(self, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        now = time.monotonic()
        stale: list[http.client.HTTPConnection] = []
        picked = None
        with self._lock:
            while self._idle:
                conn, idle_since = self._idle.pop()
                if now - idle_since <= 15.0:
                    picked = conn
                    break
                stale.append(conn)
            if picked is None:
                self.connect_count += 1
        for conn in stale:
            try:
                conn.close()
            except OSError:
                pass
        if picked is not None:
            picked.timeout = timeout
            sock = getattr(picked, "sock", None)
            if sock is not None:
                sock.settimeout(timeout)
            return picked, True
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout), False

    def _release(self, conn: http.client.HTTPConnection) -> None:
        drop = None
        with self._lock:
            if len(self._idle) < 4:
                self._idle.append((conn, time.monotonic()))
            else:
                drop = conn
        if drop is not None:
            try:
                drop.close()
            except OSError:
                pass

    def _request(
        self,
        method: str,
        path: str,
        body: bytes | None = None,
        extra_headers: dict | None = None,
        timeout: float = 20,
    ) -> tuple[int, str, http.client.HTTPMessage, bytes]:
        # Only idempotent GET requests reuse pooled keep-alive sockets or retry a
        # dropped pooled connection. Mutating requests (POST, DELETE, ...) always
        # open a fresh connection and never retry automatically, so a lost reply
        # after the server executed a write never duplicates side effects.
        is_get = method.upper() == "GET"
        headers = self._headers(extra_headers, keep_alive=is_get)
        wants_close = any(
            k.lower() == "connection" and "close" in str(v).lower()
            for k, v in headers.items()
        )
        for attempt in range(2 if is_get else 1):
            if attempt == 0 and is_get and not wants_close:
                conn, reused = self._acquire(timeout)
            else:
                with self._lock:
                    self.connect_count += 1
                conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
                reused = False
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status, reason, msg = resp.status, resp.reason, resp.headers
                conn_hdr = (resp.getheader("Connection") or "").lower()
                keep = (
                    is_get
                    and not wants_close
                    and not bool(getattr(resp, "will_close", False))
                    and "close" not in conn_hdr
                )
                if keep:
                    self._release(conn)
                else:
                    conn.close()
                with self._lock:
                    self.requests_sent += 1
                return status, reason, msg, raw
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.CannotSendRequest,
                BrokenPipeError,
                ConnectionResetError,
                ConnectionAbortedError,
            ) as exc:
                try:
                    conn.close()
                except OSError:
                    pass
                if is_get and reused and attempt == 0:
                    continue
                raise urllib.error.URLError(exc) from exc
            except http.client.HTTPException as exc:
                try:
                    conn.close()
                except OSError:
                    pass
                raise urllib.error.URLError(exc) from exc
            except OSError:
                try:
                    conn.close()
                except OSError:
                    pass
                raise
        raise urllib.error.URLError("HTTP request retry exhausted")

    def get(
        self,
        path: str,
        timeout: int = 20,
        headers: dict | None = None,
    ) -> tuple[bytes, dict]:
        status, reason, msg, raw = self._request("GET", path, extra_headers=headers, timeout=timeout)
        if status >= 400:
            raise urllib.error.HTTPError(self.base + path, status, reason, msg, io.BytesIO(raw))
        return raw, dict(msg.items())

    def post_json(self, path: str, obj: dict, timeout: int = 30) -> tuple[int, str]:
        data = json.dumps(obj).encode("utf-8")
        status, _, _, raw = self._request(
            "POST",
            path,
            body=data,
            extra_headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        return status, raw.decode("utf-8", errors="replace")

    def end_session(self, path: str, payload: dict, seconds: float = 90) -> dict:
        """Restart the computer with /reboot or turn it off with /poweroff.

        CranOS asks the open programs to end first. It gives up after 75 seconds in which nothing closed and no
        person used the computer. The result has `done` and the names in `waiting_for`. `active` says that CranOS
        still waits after `seconds`.
        """
        _, body = self.post_json(path, payload)
        state = json.loads(body)
        if not state.get("waiting_for"):
            return state | {"done": bool(state.get("ok"))}
        deadline, silent = time.monotonic() + seconds, 0
        while time.monotonic() < deadline:
            try:
                state, silent = json.loads(self.get("/reboot", timeout=5)[0]), 0
            except (OSError, ValueError):
                silent += 1
                if silent == 3:
                    return {"ok": True, "done": True}
            if not state.get("active", True):
                break
            time.sleep(0.5)
        return state | {"ok": False, "done": False}

    def delete(self, path: str, payload=None, timeout: int = 20) -> bytes:
        data = None if payload is None else json.dumps(payload).encode()
        status, reason, msg, raw = self._request("DELETE", path, body=data, timeout=timeout)
        if status >= 400:
            raise urllib.error.HTTPError(self.base + path, status, reason, msg, io.BytesIO(raw))
        return raw

    def pull_file(self, remote_path: str, local_out: str, chunk_bytes: int = 1024 * 1024) -> int:
        enc = urllib.parse.quote(remote_path, safe="/:")
        offset = 0
        total = None
        with open(local_out, "wb") as f:
            while total is None or offset < total:
                data, hdrs = self.get(f"/fs?path={enc}&offset={offset}&len={chunk_bytes}", timeout=30)
                if total is None:
                    sz_h = hdrs.get("X-File-Size") or hdrs.get("x-file-size")
                    total = int(sz_h) if sz_h else len(data)
                if not data:
                    break
                f.write(data)
                offset += len(data)
        return offset

    def image_sectors(self, disk: int, start_lba: int, count: int, local_out: str) -> int:
        done = 0
        chunk_secs = 2048  # 1 MiB per request for 512B sectors
        written = 0
        with open(local_out, "wb") as f:
            while done < count:
                take = min(chunk_secs, count - done)
                data, _ = self.get(f"/disk/raw?disk={disk}&lba={start_lba + done}&count={take}", timeout=30)
                if not data:
                    break
                f.write(data)
                written += len(data)
                done += take
        return written


def discover_nodes(timeout_s: float = 5.0) -> list[dict]:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    except (AttributeError, OSError):
        pass
    sock.bind(("", 9999))
    sock.settimeout(0.5)
    found: dict[str, dict] = {}
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            try:
                raw, (src_ip, _) = sock.recvfrom(1024)
            except socket.timeout:
                continue
            text = raw.decode("utf-8", errors="replace").strip()
            if text.startswith("CRANOS"):
                entry = {"src_ip": src_ip, "beacon": text}
                for tok in text.split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        entry[k] = v
                found[entry.get("ip", src_ip)] = entry
    finally:
        sock.close()
    return list(found.values())


def main() -> None:
    p = argparse.ArgumentParser(description="CranOS bare-metal rescue & forensics CLI")
    p.add_argument("--host", default=os.environ.get("CRANOS_HOST", "192.168.50.28"), help="CranOS IP/hostname")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--token", default=os.environ.get("CRANOS_TOKEN"), help="Optional Bearer token")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("discover", help="Listen on UDP :9999 for booting CranOS nodes")
    d.add_argument("--timeout", type=float, default=5.0)

    sub.add_parser("health")
    sub.add_parser("triage")
    sub.add_parser("logs")
    sub.add_parser("boot")
    sub.add_parser("tools")
    sub.add_parser("models")

    ld = sub.add_parser("load", help="Load a GGUF model by index or name")
    ld.add_argument("selector")
    sub.add_parser("unload")

    b = sub.add_parser("bundle", help="Download structured JSON diagnostic bundle")
    b.add_argument("-o", "--out", default="cranos-bundle.json")

    pc = sub.add_parser("pcap", help="Capture Wireshark libpcap from NIC")
    pc.add_argument("-o", "--out", default="cranos.pcap")
    pc.add_argument("--ms", type=int, default=2000)

    sc = sub.add_parser("screen", help="Capture framebuffer BMP screenshot")
    sc.add_argument("-o", "--out", default="cranos-screen.bmp")
    sc.add_argument("--scale", type=int, default=1, choices=[1, 2, 4])

    bn = sub.add_parser("bench", help="Benchmark bare-metal Gigabit TCP transfer")
    bn.add_argument("--mb", type=int, default=4)

    nl = sub.add_parser("ntfs-ls", help="List Windows NTFS directory (e.g. /ntfs0/)")
    nl.add_argument("path", nargs="?", default="/ntfs")

    el = sub.add_parser("esp-ls", help="List FAT32 EFI System Partition directory")
    el.add_argument("path", nargs="?", default="/EFI")

    er = sub.add_parser("esp-read", help="Read file from FAT32 ESP")
    er.add_argument("path")

    ew = sub.add_parser("esp-write", help="Safe backup-first write to FAT32 ESP")
    ew.add_argument("path")
    ew.add_argument("local_file")
    ew.add_argument("--confirm", action="store_true", required=True)

    pl = sub.add_parser("pull", help="Pull file from ext4, /ntfs0/..., /esp/..., or /ram/...")
    pl.add_argument("remote_path")
    pl.add_argument("local_out")

    im = sub.add_parser("image", help="Pull raw NVMe sectors to a local file")
    im.add_argument("--disk", type=int, default=0)
    im.add_argument("--lba", type=int, default=0)
    im.add_argument("--count", type=int, default=2048)
    im.add_argument("local_out")

    tl = sub.add_parser("tool", help="Invoke a bare-metal CranOS tool directly")
    tl.add_argument("name")
    tl.add_argument("args_json", nargs="?", default="{}")

    sr = sub.add_parser("script", help="Execute CranScript directly in Ring-0 VM")
    sr.add_argument("code")

    sb = sub.add_parser("sandbox", help="Assemble and run x86_64 code in hardware Ring-3 W^X+NX sandbox")
    sb.add_argument("code")
    sb.add_argument("--a0", type=int, default=0)
    sb.add_argument("--a1", type=int, default=0)
    sb.add_argument("--a2", type=int, default=0)
    sb.add_argument("--a3", type=int, default=0)
    sb.add_argument("--timeout-ms", type=int, default=100)

    rb = sub.add_parser("reboot", help="Cleanly reboot target (optional UEFI BootNext hex id)")
    rb.add_argument("--entry", default=None)
    po = sub.add_parser("poweroff", help="Save everything and turn the target off")
    for end in (rb, po):
        end.add_argument("--force", action="store_true", help="do not wait for open programs")

    args = p.parse_args()
    if args.cmd == "discover":
        nodes = discover_nodes(args.timeout)
        print(json.dumps(nodes, indent=2))
        return

    c = CranosClient(args.host, args.port, args.token)
    if args.cmd == "health":
        print(c.get("/health")[0].decode("utf-8", errors="replace").strip())
    elif args.cmd == "triage":
        print(c.get("/triage", timeout=25)[0].decode("utf-8", errors="replace"))
    elif args.cmd == "logs":
        print(c.get("/logs")[0].decode("utf-8", errors="replace"))
    elif args.cmd == "boot":
        print(c.get("/boot/entries")[0].decode("utf-8", errors="replace").strip())
    elif args.cmd == "tools":
        print(c.get("/tools")[0].decode("utf-8", errors="replace").strip())
    elif args.cmd == "models":
        print(c.get("/models")[0].decode("utf-8", errors="replace").strip())
    elif args.cmd == "load":
        key = "index" if args.selector.isdigit() else "name"
        st, body = c.post_json("/models/load", {key: args.selector}, timeout=90)
        print(f"HTTP {st}: {body.strip()}")
    elif args.cmd == "unload":
        st, body = c.post_json("/models/unload", {})
        print(f"HTTP {st}: {body.strip()}")
    elif args.cmd == "bundle":
        raw, _ = c.get("/bundle.json", timeout=25)
        with open(args.out, "wb") as f:
            f.write(raw)
        print(f"Saved {len(raw)} bytes to {args.out}")
    elif args.cmd == "pcap":
        raw, hdrs = c.get(f"/capture.pcap?ms={args.ms}", timeout=15)
        with open(args.out, "wb") as f:
            f.write(raw)
        print(f"Saved {len(raw)} bytes ({hdrs.get('X-Pcap-Packets', '?')} packets) to {args.out}")
    elif args.cmd == "screen":
        raw, _ = c.get(f"/screen.bmp?scale={args.scale}", timeout=15)
        with open(args.out, "wb") as f:
            f.write(raw)
        print(f"Saved {len(raw)} bytes to {args.out}")
    elif args.cmd == "bench":
        t0 = time.monotonic()
        raw, _ = c.get(f"/bench.bin?mb={args.mb}", timeout=30)
        dt = max(1e-6, time.monotonic() - t0)
        mib_s = (len(raw) / (1024 * 1024)) / dt
        print(f"{len(raw)} bytes in {dt*1000:.1f} ms ({mib_s:.1f} MiB/s / {mib_s*8.3886:.1f} Mbps)")
    elif args.cmd == "ntfs-ls":
        enc = urllib.parse.quote(args.path, safe="/:")
        print(c.get(f"/ntfs/list?path={enc}")[0].decode("utf-8", errors="replace").strip())
    elif args.cmd == "esp-ls":
        enc = urllib.parse.quote(args.path, safe="/:")
        print(c.get(f"/esp/list?path={enc}")[0].decode("utf-8", errors="replace").strip())
    elif args.cmd == "esp-read":
        enc = urllib.parse.quote(args.path, safe="/:")
        sys.stdout.buffer.write(c.get(f"/esp/read?path={enc}")[0])
    elif args.cmd == "esp-write":
        content = open(args.local_file, "r", encoding="utf-8").read()
        st, body = c.post_json("/esp/write", {"path": args.path, "content": content, "confirm": True})
        print(f"HTTP {st}: {body.strip()}")
    elif args.cmd == "pull":
        t0 = time.monotonic()
        n = c.pull_file(args.remote_path, args.local_out)
        dt = max(1e-6, time.monotonic() - t0)
        print(f"Pulled {n} bytes from {args.remote_path} -> {args.local_out} ({n/(1024*1024)/dt:.1f} MiB/s)")
    elif args.cmd == "image":
        t0 = time.monotonic()
        n = c.image_sectors(args.disk, args.lba, args.count, args.local_out)
        dt = max(1e-6, time.monotonic() - t0)
        print(f"Imaged {n} bytes (disk {args.disk} LBA {args.lba}+{args.count}) -> {args.local_out} ({n/(1024*1024)/dt:.1f} MiB/s)")
    elif args.cmd == "tool":
        payload = json.loads(args.args_json)
        st, body = c.post_json("/tool", {"name": args.name, "args": payload}, timeout=45)
        try:
            d = json.loads(body)
            print(d.get("result", body))
        except Exception:
            print(f"HTTP {st}: {body}")
    elif args.cmd == "script":
        st, body = c.post_json("/script", {"code": args.code}, timeout=30)
        print(f"HTTP {st}: {body.strip()}")
    elif args.cmd == "sandbox":
        st, body = c.post_json(
            "/sandbox",
            {
                "code": args.code,
                "a0": args.a0,
                "a1": args.a1,
                "a2": args.a2,
                "a3": args.a3,
                "timeout_ms": args.timeout_ms,
            },
            timeout=15,
        )
        print(f"HTTP {st}: {body.strip()}")
    elif args.cmd in ("reboot", "poweroff"):
        payload = {"force": True} if args.force else {}
        if args.cmd == "reboot" and args.entry:
            payload["entry"] = args.entry
        state = c.end_session("/" + args.cmd, payload, seconds=600)
        print(json.dumps(state))
        if state.get("active") and not state["done"]:
            sys.exit("CranOS still waits for these programs, because a person uses it: " + ", ".join(state["waiting_for"]))
        if not state["done"]:
            sys.exit("CranOS still runs. Close these programs or use --force: " + ", ".join(state.get("waiting_for", [])))


if __name__ == "__main__":
    main()
