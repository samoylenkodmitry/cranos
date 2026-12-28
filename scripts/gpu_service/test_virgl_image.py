#!/usr/bin/env python3
"""Build the shipped renderer in a disposable image tree on Linux."""
import argparse
import hashlib
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from build import HERE, VIRGL_MIRROR, VIRGL_SOURCE, VIRGL_URL, ServiceImage, download_virgl, prepare_virgl
from test_gpu_service import check_encoder_isolation
from test_host_slots import check_host_slots


def check_download():
    class Stalled(BytesIO):
        def read(self, size):
            raise TimeoutError("stalled read")

    primary = b"primary"
    mirror = b"mirror"
    with (
        patch("build.VIRGL_SHA256", hashlib.sha256(primary).hexdigest()),
        patch("build.VIRGL_MIRROR_SHA256", hashlib.sha256(mirror).hexdigest()),
    ):
        with patch("build.urlopen", return_value=BytesIO(primary)) as fetch:
            assert download_virgl() == primary
            assert [call.args[0] for call in fetch.call_args_list] == [VIRGL_URL]

        # A successful HTTP response can still contain an error page or a truncated archive.
        for first in (Stalled(), BytesIO(b"<html>unavailable</html>"), BytesIO(primary[:-1])):
            with patch("build.urlopen", side_effect=[first, BytesIO(mirror)]) as fetch:
                assert download_virgl() == mirror
                assert [call.args[0] for call in fetch.call_args_list] == [VIRGL_URL, VIRGL_MIRROR]

        for replies in (
            [TimeoutError("offline"), BytesIO(b"wrong mirror")],
            [BytesIO(b"wrong source"), BytesIO(b"wrong mirror")],
            [BytesIO(mirror), BytesIO(primary)],
        ):
            with patch("build.urlopen", side_effect=replies) as fetch:
                try:
                    download_virgl()
                except ValueError as exc:
                    assert "SHA-256" in str(exc)
                    assert fetch.call_count == 2
                else:
                    raise AssertionError("accepted the wrong renderer download")

    with patch("build.urlopen", side_effect=TimeoutError("offline")) as fetch:
        try:
            download_virgl()
        except TimeoutError:
            assert fetch.call_count == 2
        else:
            raise AssertionError("ignored a failed mirror")


def check(archive: Path | None):
    with patch("build.print"):
        check_download()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        work.chmod(0o755)  # The workers of the service are other users. They read the files here.
        tree = work / "tree"
        bad = work / "bad.tar.gz"
        bad.write_bytes(b"wrong source")
        with patch("build.urlopen") as fetch:
            try:
                prepare_virgl(work, bad)
            except ValueError as exc:
                assert "SHA-256" in str(exc)
            else:
                raise AssertionError("accepted the wrong renderer source")
            fetch.assert_not_called()
        assert not (work / VIRGL_SOURCE).exists()

        ServiceImage(tree).install_renderer(work, archive=archive)
        queue = (work / VIRGL_SOURCE / "src/venus/vkr_queue.c").read_text()
        alloc = queue.split("vkr_device_alloc_queue_sync(", 1)[1].split("return sync;", 1)[0]
        assert "vk->CreateFence(" in alloc and "VkExportFenceCreateInfo" not in alloc
        assert "vk->GetFenceFdKHR(" in queue, "guest fence export must remain available"

        # Some builds link the queue implementation directly into the server.
        # Both artifacts must come from this build even if the host has its own pair.
        lib = tree / "usr/lib"
        for name in ("virgl_render_server", "libvirglrenderer.so.1"):
            assert (lib / name).read_bytes() == (work / "virgl-install/usr/lib" / name).read_bytes()
        assert not (tree / "usr/libexec/virgl_render_server").exists()
        server = lib / "virgl_render_server"
        daemon = tree / "usr/bin/cranos_gpu_service"
        env = dict(os.environ, LD_LIBRARY_PATH=str(lib), RENDER_SERVER_EXEC_PATH=str(server))
        deps = subprocess.check_output(["ldd", daemon], env=env, text=True)
        assert f"libvirglrenderer.so.1 => {lib}/libvirglrenderer.so.1 " in deps, deps
        check_encoder_isolation(daemon, work, env=env)
        check_host_slots(daemon, work, env=env)
        for script, args in (("test_fenced_submit.py", ["--count", "32"]),
                             ("test_display_client.py", []),
                             ("test_parked_card.py", []),
                             ("test_ready_instance.py", []),
                             ("test_ready_worker.py", []),
                             ("test_ready_device.py", []),
                             ("test_ready_contexts.py", []),
                             ("test_end_thread.py", []),
                             ("test_worker_users.py", [])):
            subprocess.run([sys.executable, HERE / script, daemon, *args], env=env, check=True, timeout=90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--virgl-archive", type=Path)
    check(parser.parse_args().virgl_archive)
