#!/usr/bin/env python3
"""On-demand CRNW v1 LAN window streamer for CranOS (`remote_window.rs`).

Run on an Apple Silicon Mac to stream one window (`--window-id <CGWindowID>`)
or the main display over TCP to CranOS on demand, or pass `--test-pattern WxH`
for headless cross-platform verification under QEMU user-mode networking.

Wire protocol (little-endian):
  Request  (16 B): b"CRNW", ver=1 (u8), kind (u8), flags (u16), a (i32), b (i32)
                   kind: 1=PullFrame, 2=PointerMove, 3=PointerButton, 4=KeyEvent, 5=Close
  Response (24 B + pixels): b"CRNF", ver=1 (u8), fmt (u8: 1=BGRA8, 2=RGBA8),
                            reserved (u16), width (u32), height (u32),
                            seq (u32), payload_len (u32), raw pixels
"""

import argparse
import json
import socket
import struct
import sys

REQ_FMT = "<4sBBHii"
RESP_HDR_FMT = "<4sBBHIIII"
REQ_MAGIC = b"CRNW"
RESP_MAGIC = b"CRNF"
PROTO_VERSION = 1
FMT_BGRA8 = 1
FMT_RGBA8 = 2


def recv_exact(conn: socket.socket, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = conn.recv(size - len(buf))
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


def build_test_frame(width: int, height: int, seq: int) -> tuple[int, int, int, bytes]:
    bg = bytes((32, 128, 224, 255))
    fg = bytes((240, (100 + seq * 20) & 0xFF, 48, 255))
    buf = bytearray(bg * (width * height))
    x0, x1 = width // 4, (width * 3) // 4
    y0, y1 = height // 4, (height * 3) // 4
    row_fg = fg * (x1 - x0)
    for y in range(y0, y1):
        off = (y * width + x0) * 4
        buf[off : off + len(row_fg)] = row_fg
    return FMT_RGBA8, width, height, bytes(buf)


def capture_macos_frame(window_id: int) -> tuple[int, int, int, bytes]:
    import Quartz  # type: ignore[import-not-found]

    if window_id > 0:
        img = Quartz.CGWindowListCreateImage(
            Quartz.CGRectNull,
            Quartz.kCGWindowListOptionIncludingWindow,
            window_id,
            Quartz.kCGWindowImageBoundsIgnoreFraming | Quartz.kCGWindowImageNominalResolution,
        )
    else:
        img = Quartz.CGDisplayCreateImage(Quartz.CGMainDisplayID())
    if img is None:
        raise RuntimeError(f"Quartz failed to capture window_id={window_id}")
    w = min(int(Quartz.CGImageGetWidth(img)), 1920)
    h = min(int(Quartz.CGImageGetHeight(img)), 1080)
    bpr = int(Quartz.CGImageGetBytesPerRow(img))
    raw = Quartz.CFDataGetBytes(
        Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(img)),
        Quartz.CFRangeMake(0, bpr * h),
        None,
    )
    if bpr == w * 4:
        return FMT_BGRA8, w, h, bytes(raw)
    tight = bytearray(w * h * 4)
    row_len = w * 4
    for y in range(h):
        tight[y * row_len : (y + 1) * row_len] = raw[y * bpr : y * bpr + row_len]
    return FMT_BGRA8, w, h, bytes(tight)


def inject_macos_input(kind: int, flags: int, a: int, b: int) -> None:
    import Quartz  # type: ignore[import-not-found]

    pt = Quartz.CGPointMake(float(a), float(b))
    if kind == 2:
        ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, pt, Quartz.kCGMouseButtonLeft)
    elif kind == 3:
        etype = Quartz.kCGEventLeftMouseDown if (flags & 1) else Quartz.kCGEventLeftMouseUp
        ev = Quartz.CGEventCreateMouseEvent(None, etype, pt, Quartz.kCGMouseButtonLeft)
    elif kind == 4:
        ev = Quartz.CGEventCreateKeyboardEvent(None, a & 0xFFFF, bool(flags & 1))
    else:
        return
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def serve(args: argparse.Namespace) -> None:
    events: list[dict[str, int]] = []
    seq = 0
    bad_sent = False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((args.bind, args.port))
        srv.listen(4)
        print(f"CRNW_LISTENING {args.bind}:{srv.getsockname()[1]}", flush=True)
        handled = 0
        while args.max_sessions == 0 or handled < args.max_sessions:
            conn, _ = srv.accept()
            handled += 1
            with conn:
                while True:
                    raw = recv_exact(conn, struct.calcsize(REQ_FMT))
                    if not raw:
                        break
                    magic, ver, kind, flags, a, b = struct.unpack(REQ_FMT, raw)
                    if magic != REQ_MAGIC or ver != PROTO_VERSION:
                        break
                    if kind == 1:
                        seq += 1
                        if args.send_oversized_once and not bad_sent:
                            bad_sent = True
                            conn.sendall(struct.pack(RESP_HDR_FMT, RESP_MAGIC, 1, FMT_RGBA8, 0, 4096, 4096, seq, 16))
                            break
                        if args.test_pattern:
                            pw, ph = (int(x) for x in args.test_pattern.lower().split("x", 1))
                            fmt, w, h, pixels = build_test_frame(pw, ph, seq)
                        else:
                            fmt, w, h, pixels = capture_macos_frame(args.window_id)
                        hdr = struct.pack(RESP_HDR_FMT, RESP_MAGIC, 1, fmt, 0, w, h, seq, len(pixels))
                        conn.sendall(hdr + pixels)
                    elif kind in (2, 3, 4):
                        events.append({"kind": kind, "flags": flags, "a": a, "b": b})
                        if not args.test_pattern and not args.no_input:
                            inject_macos_input(kind, flags, a, b)
                    elif kind == 5:
                        events.append({"kind": kind, "flags": flags, "a": a, "b": b})
                        break
    if args.events_out:
        with open(args.events_out, "w", encoding="utf-8") as fh:
            json.dump(events, fh)


def main() -> int:
    ap = argparse.ArgumentParser(description="Stream a window to CranOS over CRNW v1 TCP.")
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5920)
    ap.add_argument("--window-id", type=int, default=0, help="macOS CGWindowID (0 = main display)")
    ap.add_argument("--test-pattern", default="", help="Synthetic RGBA8 frame WxH for headless testing")
    ap.add_argument("--no-input", action="store_true", help="Record input without injecting Quartz events")
    ap.add_argument("--max-sessions", type=int, default=0, help="Stop after N TCP sessions (0 = forever)")
    ap.add_argument("--send-oversized-once", action="store_true", help="Emit an invalid 4096x4096 header once")
    ap.add_argument("--events-out", default="", help="Optional JSON path for received client events")
    serve(ap.parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
