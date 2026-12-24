#!/usr/bin/env python3
"""Unit and loopback tests for CranosClient HTTP/1.1 keep-alive and retry safety."""
import http.client
import http.server
import socket
import threading
import unittest.mock
import urllib.error

from cranos_ctl import CranosClient


class _FakeResponse:
    def __init__(self, status: int, body: bytes, conn_hdr: str = "keep-alive"):
        self.status = status
        self.reason = "OK" if status < 400 else "ERR"
        self._body = body
        self.headers = http.client.HTTPMessage()
        self.headers["Connection"] = conn_hdr
        self.headers["Content-Length"] = str(len(body))
        self.will_close = conn_hdr.lower() == "close"

    def getheader(self, name: str, default=None):
        return self.headers.get(name, default)

    def read(self) -> bytes:
        return self._body


class _ScriptedConn:
    def __init__(self, cid: int, replies: list, trace: list):
        self.cid = cid
        self._replies = list(replies)
        self._trace = trace
        self.timeout = 20
        self.sock = None
        self.closed = False

    def request(self, method: str, path: str, body=None, headers=None):
        self._trace.append((self.cid, method, path, dict(headers or {})))

    def getresponse(self):
        outcome = self._replies.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self):
        self.closed = True


def test_post_lost_reply_does_not_retry():
    """GET warms conn 1; POST uses a fresh conn 2 and surfaces a lost reply without retrying."""
    trace: list = []
    conns = [
        _ScriptedConn(1, [_FakeResponse(200, b"warm"), _FakeResponse(200, b"still-warm")], trace),
        _ScriptedConn(2, [http.client.RemoteDisconnected("lost reply after POST")], trace),
    ]
    created = iter(conns)

    def factory(host, port, timeout=20):
        return next(created)

    with unittest.mock.patch.object(http.client, "HTTPConnection", side_effect=factory):
        client = CranosClient("127.0.0.1", 8080)
        body, _ = client.get("/health")
        assert body == b"warm"
        assert client.connect_count == 1

        try:
            client.post_json("/click", {"x": 10, "y": 20})
            raise AssertionError("expected URLError on lost POST reply")
        except urllib.error.URLError as exc:
            assert isinstance(exc.reason, http.client.RemoteDisconnected), exc

        # Strictly one POST on a fresh connection (conn 2), never retried on conn 1 or a 3rd conn.
        assert [(cid, m, p) for cid, m, p, _ in trace] == [
            (1, "GET", "/health"),
            (2, "POST", "/click"),
        ], trace
        assert trace[1][3].get("Connection") == "close", trace[1][3]
        assert conns[1].closed is True
        assert client.connect_count == 2

        # Warm GET socket (conn 1) remained untouched in the pool for subsequent GETs.
        body2, _ = client.get("/desktop")
        assert body2 == b"still-warm"
        assert client.connect_count == 2
        assert [(cid, m, p) for cid, m, p, _ in trace] == [
            (1, "GET", "/health"),
            (2, "POST", "/click"),
            (1, "GET", "/desktop"),
        ], trace
        client.close()


def test_delete_lost_reply_does_not_retry():
    """DELETE also uses a fresh connection and never retries after a lost reply."""
    trace: list = []
    conns = [
        _ScriptedConn(1, [_FakeResponse(200, b"warm")], trace),
        _ScriptedConn(2, [http.client.RemoteDisconnected("lost reply after DELETE")], trace),
    ]
    created = iter(conns)

    with unittest.mock.patch.object(http.client, "HTTPConnection", side_effect=lambda *a, **k: next(created)):
        client = CranosClient("127.0.0.1", 8080)
        client.get("/health")
        try:
            client.delete("/apps/demo")
            raise AssertionError("expected URLError on lost DELETE reply")
        except urllib.error.URLError as exc:
            assert isinstance(exc.reason, http.client.RemoteDisconnected), exc
        assert [(cid, m, p) for cid, m, p, _ in trace] == [
            (1, "GET", "/health"),
            (2, "DELETE", "/apps/demo"),
        ], trace
        client.close()


def test_get_recovers_from_stale_pooled_connection():
    """A GET that hits RemoteDisconnected on a reused pooled socket retries once on a fresh socket."""
    trace: list = []
    conns = [
        _ScriptedConn(
            1,
            [
                _FakeResponse(200, b"first"),
                http.client.RemoteDisconnected("server closed idle socket"),
            ],
            trace,
        ),
        _ScriptedConn(
            2,
            [
                _FakeResponse(200, b"recovered"),
                _FakeResponse(200, b"reused-after-recovery"),
            ],
            trace,
        ),
    ]
    created = iter(conns)

    with unittest.mock.patch.object(http.client, "HTTPConnection", side_effect=lambda *a, **k: next(created)):
        client = CranosClient("127.0.0.1", 8080)
        assert client.get("/a")[0] == b"first"
        assert client.connect_count == 1

        # Reuses conn 1 -> RemoteDisconnected -> transparently retries once on fresh conn 2.
        assert client.get("/b")[0] == b"recovered"
        assert conns[0].closed is True
        assert client.connect_count == 2

        # Subsequent GET reuses conn 2.
        assert client.get("/c")[0] == b"reused-after-recovery"
        assert client.connect_count == 2
        assert [(cid, m, p) for cid, m, p, _ in trace] == [
            (1, "GET", "/a"),
            (1, "GET", "/b"),
            (2, "GET", "/b"),
            (2, "GET", "/c"),
        ], trace
        client.close()


def test_fresh_get_failure_does_not_retry():
    """A brand-new GET connection that drops on its first request fails without retrying."""
    trace: list = []
    conns = [
        _ScriptedConn(1, [http.client.RemoteDisconnected("dropped on fresh GET")], trace),
    ]
    created = iter(conns)

    with unittest.mock.patch.object(http.client, "HTTPConnection", side_effect=lambda *a, **k: next(created)):
        client = CranosClient("127.0.0.1", 8080)
        try:
            client.get("/a")
            raise AssertionError("expected URLError on fresh GET disconnect")
        except urllib.error.URLError as exc:
            assert isinstance(exc.reason, http.client.RemoteDisconnected), exc
        assert [(cid, m, p) for cid, m, p, _ in trace] == [(1, "GET", "/a")], trace
        assert client.connect_count == 1
        client.close()


def test_loopback_keep_alive_and_post_safety():
    """Real TCP loopback test for keep-alive GET reuse, idle drop recovery, and single-shot POST."""
    state = {"accepts": 0, "posts": 0, "drop_next_get": False, "drop_next_post_reply": False}
    lock = threading.Lock()

    class CountingServer(http.server.ThreadingHTTPServer):
        allow_reuse_address = True

        def get_request(self):
            conn, addr = super().get_request()
            with lock:
                state["accepts"] += 1
            return conn, addr

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            with lock:
                drop = state["drop_next_get"]
                if drop:
                    state["drop_next_get"] = False
            if drop:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            if self.path == "/denied":
                body = b"forbidden"
                self.send_response(403)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(body)
                return
            wants_close = "close" in (self.headers.get("Connection") or "").lower()
            body = f"ok:{self.path}".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close" if wants_close else "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            if wants_close:
                self.close_connection = True

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length)
            with lock:
                state["posts"] += 1
                drop = state["drop_next_post_reply"]
                if drop:
                    state["drop_next_post_reply"] = False
            if drop:
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            body = b"echo:" + raw
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True

    srv = CountingServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    client = CranosClient("127.0.0.1", port)
    try:
        # 5 sequential GETs (including a 403 HTTPError) share a single TCP accept.
        for i in range(4):
            data, hdrs = client.get(f"/item/{i}")
            assert data == f"ok:/item/{i}".encode(), data
            assert hdrs.get("Connection") == "keep-alive", hdrs
        try:
            client.get("/denied")
            raise AssertionError("expected 403 HTTPError")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403 and exc.read() == b"forbidden"
        assert client.connect_count == 1 and state["accepts"] == 1, (client.connect_count, state)

        # Normal POST opens a fresh socket without disturbing the pooled GET socket.
        st, body = client.post_json("/action", {"ok": True})
        assert st == 200 and '"ok": true' in body, (st, body)
        assert client.connect_count == 2 and state["accepts"] == 2 and state["posts"] == 1
        assert client.get("/after-post")[0] == b"ok:/after-post"
        assert client.connect_count == 2 and state["accepts"] == 2

        # POST whose reply is lost after the server receives it MUST NOT retry.
        with lock:
            state["drop_next_post_reply"] = True
        try:
            client.post_json("/click", {"once": 1})
            raise AssertionError("expected URLError on lost POST reply")
        except urllib.error.URLError:
            pass
        assert state["posts"] == 2, f"POST was retried! posts={state['posts']}"
        assert client.connect_count == 3 and state["accepts"] == 3

        # Pooled GET recovers automatically when the server drops the idle socket.
        with lock:
            state["drop_next_get"] = True
        assert client.get("/recover")[0] == b"ok:/recover"
        assert client.connect_count == 4 and state["accepts"] == 4
        assert client.get("/after-recover")[0] == b"ok:/after-recover"
        assert client.connect_count == 4 and state["accepts"] == 4

        # Explicit Connection: close opens a fresh connection and does not pool it.
        data, hdrs = client.get("/once", headers={"Connection": "close"})
        assert data == b"ok:/once" and hdrs.get("Connection") == "close"
        assert client.connect_count == 5 and state["accepts"] == 5
    finally:
        client.close()
        srv.shutdown()
        srv.server_close()


def run_tests() -> None:
    test_post_lost_reply_does_not_retry()
    test_delete_lost_reply_does_not_retry()
    test_get_recovers_from_stale_pooled_connection()
    test_fresh_get_failure_does_not_retry()
    test_loopback_keep_alive_and_post_safety()


if __name__ == "__main__":
    run_tests()
    print("PASS test_cranos_ctl (5/5)", flush=True)
