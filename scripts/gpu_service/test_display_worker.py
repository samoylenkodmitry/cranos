#!/usr/bin/env python3
"""Check worker rejection and peer close before Vulkan initialization."""
import array
from pathlib import Path
import socket
import subprocess
import sys
import unittest


class WorkerTest(unittest.TestCase):
    def exchange(self, *, width=1024, height=640, payload=None, descriptors=0,
                 kind=socket.SOCK_SEQPACKET, expected=1):
        client, worker = socket.socketpair(type=kind)
        with client, worker, subprocess.Popen(
            [BINARY, str(width), str(height)], stdin=worker, stderr=subprocess.PIPE
        ) as process:
            worker.close()
            try:
                if payload is not None:
                    rights = []
                    if descriptors:
                        fds = array.array('i', [client.fileno()] * descriptors)
                        rights = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds)]
                    client.sendmsg([payload], rights)
                client.close()
                _, error = process.communicate(timeout=3)
            finally:
                if process.poll() is None:
                    process.kill()
            self.assertEqual(process.returncode, expected, error)
            self.assertNotIn(b'vkCreateInstance', error)
            if expected:
                self.assertIn(b'display worker:', error)

    def test_close_before_first_frame(self):
        self.exchange(expected=0)

    def test_bad_endpoint(self):
        self.exchange(kind=socket.SOCK_STREAM)

    def test_invalid_geometry(self):
        for w, h in ((0, 1), (67, 33), (4097, 1), (64, 0), (64, 2161), ('64x', 1)):
            with self.subTest(w=w, h=h):
                self.exchange(width=w, height=h)

    def test_malformed_or_truncated_frame(self):
        for data, count in ((b'\x02', 0), (b'\x02', 1), (b'\x02', 3), (b'\x01', 2), (b'\x02Z', 2)):
            with self.subTest(data=data, count=count):
                self.exchange(payload=data, descriptors=count)

    def test_socket_cannot_substitute_for_a_fence(self):
        self.exchange(payload=b'\x02', descriptors=2)


if __name__ == '__main__':
    BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
