"""Check exclusive socket ownership with real GPU service worker processes."""
import os
import select
import signal
import socket
import struct
import subprocess
import sys

from test_gpu_service import (
    HDR_FMT, HDR_SIZE, MAGIC, VERSION, OK, ERR_RENDERER, OP_CLIENT_CLOSE,
    OP_CLIENT_OPEN, OP_HELLO, OP_PING_WORKER, OP_RENDERER_DRAIN, recv_exact, rpc,
)


def exercise(exe: str, crash: bool) -> None:
    host, service = socket.socketpair()
    owner, sender = socket.socketpair(type=socket.SOCK_SEQPACKET)
    host.settimeout(10)
    owner.settimeout(2)
    receipt, done = os.pipe()
    proc = subprocess.Popen(
        [exe, "--fd", str(service.fileno()), "--display-fd", str(sender.fileno()), "20", str(receipt)],
        pass_fds=(service.fileno(), sender.fileno(), receipt),
    )
    os.close(receipt)
    service.close()
    sender.close()
    try:
        assert rpc(host, OP_HELLO, 0, 1)[0] == OK
        for gen in (10, 20, 30):
            status, body = rpc(host, OP_CLIENT_OPEN, gen, gen)
            assert status == OK, (gen, status, body)
            if gen == 20:
                pid = struct.unpack_from("<I", body)[0]
        assert rpc(host, OP_CLIENT_CLOSE, 30, 31)[0] == OK
        assert not select.select([owner], [], [], 0)[0]
        assert rpc(host, OP_PING_WORKER, 20, 32)[0] == OK
        if crash:
            assert pid > 1
            os.kill(pid, signal.SIGKILL)
            assert owner.recv(16) == b""
            assert rpc(host, OP_CLIENT_CLOSE, 20, 33)[0] == OK
        else:
            # The supervisor reaps the selected client while the owner
            # acknowledges restoration. The sibling must not hold the socket.
            host.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, OP_CLIENT_CLOSE, 0, 0, 20, 0, 33))
            assert owner.recv(16) == b""
            owner.sendall(struct.pack("=QQ", 0, 0))
            assert recv_exact(host, HDR_SIZE) == struct.pack(
                HDR_FMT, MAGIC, VERSION, OP_CLIENT_CLOSE, OK, 0, 20, 0, 33
            )
        assert rpc(host, OP_PING_WORKER, 10, 34)[0] == OK
        assert rpc(host, OP_CLIENT_CLOSE, 10, 35)[0] == OK
        if crash:
            # The host sends one terminal request. An early failure
            # before a pending console flip finishes is also a bug.
            host.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, OP_RENDERER_DRAIN, 0, 0, 0, 0, 36))
            assert not select.select([host], [], [], 0.03)[0]
            os.write(done, b"R")
            assert recv_exact(host, HDR_SIZE) == struct.pack(
                HDR_FMT, MAGIC, VERSION, OP_RENDERER_DRAIN, OK, 0, 0, 0, 36
            )
        else:
            assert rpc(host, OP_RENDERER_DRAIN, 0, 36) == (ERR_RENDERER, b"")
            os.write(done, b"R")
            assert rpc(host, OP_RENDERER_DRAIN, 0, 37) == (OK, b"")
    finally:
        os.close(done)
        host.close()
        owner.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    assert proc.returncode == 0
    print("PASS renderer display endpoint and independent sibling", "crash" if crash else "close")


if __name__ == "__main__":
    exercise(sys.argv[1], crash=False)
    exercise(sys.argv[1], crash=True)
