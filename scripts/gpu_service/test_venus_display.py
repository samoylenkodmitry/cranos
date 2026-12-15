#!/usr/bin/env python3
"""Exercise per-client renderer targets on a Linux GPU with Venus support."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def main():
    with tempfile.TemporaryDirectory() as tmp:
        share = Path(tmp) / "share"
        renderer = Path(tmp) / "renderer"
        cc = ["cc", "-O2", "-Wall", "-Wextra", "-Werror"]
        flags = subprocess.check_output(["pkg-config", "--cflags", "--libs", "virglrenderer"],
                                        text=True).split()
        subprocess.run([*cc, HERE.parent / "venus_test/share.c", "-o", share, "-lvulkan"], check=True)
        subprocess.run([*cc, HERE / "test_venus_display.c", "-o", renderer, *flags, "-lvulkan"], check=True)

        def command(gen):
            return [share, "host-display", renderer, str(gen)]

        held = []
        try:
            for gen in (17, 18):
                control, worker = socket.socketpair()
                control.settimeout(20)
                with worker:
                    fd = worker.fileno()
                    proc = subprocess.Popen(command(gen), start_new_session=True, pass_fds=(fd,),
                                            env=dict(os.environ, CRANOS_TEST_HOLD=str(fd)),
                                            stdout=subprocess.PIPE)
                held.append((proc, control))
                assert control.recv(1) == b"H"
            # Both clients own target zero and virgl handle 7. Kill only the
            # first producer/renderer/reader group before either reader runs.
            os.killpg(held[0][0].pid, signal.SIGKILL)
            assert held[0][0].wait(timeout=5) == -signal.SIGKILL
            survivor, control = held[1]
            control.sendall(b"R")
            output = survivor.communicate(timeout=30)[0]
            assert survivor.returncode == 0 and b"PASS_DISPLAY_RING client=18" in output
            print(output.decode().strip())
        finally:
            for proc, control in held:
                control.close()
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate(timeout=5)
        output = subprocess.check_output(command(19), timeout=30)
        assert b"PASS_DISPLAY_RING client=19" in output
        print(output.decode().strip())


if __name__ == "__main__":
    main()
