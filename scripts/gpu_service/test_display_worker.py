#!/usr/bin/env python3
"""Check worker rejection and peer close before Vulkan initialization."""
import array
from pathlib import Path
import socket
import struct
import subprocess
import sys
import unittest


def packet(width=1024, height=640, pitch=4096, version=1):
    return struct.pack("=IIII", version, width, height, pitch)


class WorkerTest(unittest.TestCase):
    def exchange(self, *, payload=None, descriptors=0, stage=None,
                 kind=socket.SOCK_SEQPACKET, expected=1):
        client, worker = socket.socketpair(type=kind)
        with client, worker, subprocess.Popen(
            [BINARY], stdin=worker, stderr=subprocess.PIPE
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
                if stage:
                    self.assertIn(stage, error)

    def test_close_before_first_frame(self):
        self.exchange(expected=0)

    def test_bad_endpoint(self):
        self.exchange(kind=socket.SOCK_STREAM)

    def test_invalid_geometry(self):
        for data in (packet(width=0), packet(width=4097), packet(height=0),
                     packet(height=2161), packet(pitch=4092), packet(pitch=4097),
                     packet(pitch=65540), packet(version=0)):
            with self.subTest(data=data):
                self.exchange(payload=data, descriptors=2, stage=b'valid_display_frame')

    def test_malformed_or_truncated_frame(self):
        for data, count in ((packet(), 0), (packet(), 1), (packet(), 3),
                            (packet()[:-1], 2), (packet() + b'Z', 2)):
            with self.subTest(data=data, count=count):
                self.exchange(payload=data, descriptors=count)

    def test_socket_cannot_substitute_for_a_fence(self):
        for data in (packet(), packet(485, 319, 2048)):
            self.exchange(payload=data, descriptors=2, stage=b'SYNC_IOC_FILE_INFO')


if __name__ == '__main__':
    BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
