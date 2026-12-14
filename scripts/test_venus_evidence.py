"""Negative controls for the guest queue probe and CranOS framebuffer snapshots."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from capture_venus_scroll import difference, observe
from test_venus_guest import verify


CHROME = """GUEST_EXIT=0
*   Compositing: Hardware accelerated
*   Rasterization: Hardware accelerated
*   WebGL: Hardware accelerated
*   WebGPU: Hardware accelerated
GL_RENDERER : ANGLE Venus RTX
You are adequately sandboxed.
PASS_WEBGPU_MATRIX 65536 nvidia level=compatibility
PASS_WEBGPU_CANVAS
PASS_SCROLL_PIXELS
PASS_VENUS_SCROLL idle_buffers=0 submits=6 buffers=9
"""


STAGED = CHROME.replace("GL_RENDERER : ", "WEBGL_RENDERER ").replace(
    "You are adequately sandboxed.", "PASS_RENDERER_SANDBOX count=3")
TIMINGS = "WHEEL first_submit_us=1025 sample_us=1241000 late=0\n" + "".join(
    f"TIMING {name} count=14 max_us=25000 timeout=1 error=0 "
    "wheel_count=3 wheel_max_us=17999 wheel_timeout=0 wheel_error=0\n"
    for name in ("buffer", "readback", "canvas", "submit", "fence"))


class EvidenceTests(unittest.TestCase):
    def test_core_requires_device_and_canvas(self):
        def check(log):
            verify("chrome", log, "RTX", wayland=True, require_core=True)

        core = CHROME.replace("level=compatibility", "level=core")
        check(core)
        for log in (CHROME, core.replace("level=core", ""), core.replace("PASS_WEBGPU_CANVAS", ""),
                    core.replace("Venus", "Venus SwiftShader")):
            with self.assertRaises(SystemExit):
                check(log)

    def test_staged_image_requires_real_renderer_and_sandbox(self):
        def check(log):
            verify("chrome", log, "RTX", wayland=True, queue_counts=True, staged=True)

        staged = STAGED + TIMINGS
        check(staged)
        for log in (CHROME, staged.replace("Venus", "SwiftShader Venus"),
                    staged.replace("count=3", "count=0"),
                    staged.replace("RTX", "unavailable"), STAGED, staged.replace("late=0", "late=1"),
                    staged.replace("1025", "1241001"), staged.replace("TIMING buffer", "unknown"),
                    staged.replace("TIMING submit", "unknown"), staged.replace("TIMING fence", "unknown"),
                    staged.replace("wheel_timeout=0", "wheel_timeout=1"),
                    staged.replace("wheel_count=3", "wheel_count=0"),
                    staged.replace("17999", "25100")):
            with self.assertRaises(SystemExit):
                check(log)

    def test_staged_groups_need_correct_member_and_close_order(self):
        log = STAGED.split("PASS_SCROLL_PIXELS")[0] + "PASS_GROUP_CLOSE calc chrome\n"
        verify("shared", log, "RTX", wayland=True, staged=True)
        with self.assertRaises(SystemExit):
            verify("shared", log, "RTX", wayland=True, staged=True, close_first="calc")
        wine = log.replace("calc", "wine")
        with self.assertRaises(SystemExit):
            verify("shared", wine, "RTX", wayland=True, staged=True)
        with self.assertRaises(SystemExit):
            verify("shared-wine", wine, "RTX", wayland=True, staged=True, close_first="chrome")
        wine += "DXVK: 3.2.1\nPASS_DXGI_PRESENT\nPASS_QUAD_PIXELS\ninfo: Found device: Venus RTX\n"
        verify("shared-wine", wine, "RTX", wayland=True, staged=True, close_first="chrome")

    def test_chrome_requires_more_work_than_idle(self):
        def check(log):
            verify("chrome", log, "RTX", wayland=True, queue_counts=True)

        check(CHROME)
        for log in (CHROME.replace("idle_buffers=0", "idle_buffers=9"),
                    CHROME.replace("submits=6", "submits=0"), CHROME.replace("buffers=9", "buffers=5"),
                    CHROME.replace("PASS_SCROLL_PIXELS", ""), CHROME.replace("PASS_VENUS_SCROLL", "")):
            with self.assertRaises(SystemExit):
                check(log)

    def test_wine_requires_its_own_submission(self):
        log = "GUEST_EXIT=0\nDXVK: 3.2.1\nPASS_DXGI_PRESENT\nPASS_QUAD_PIXELS\ninfo: Found device: Venus RTX\n"
        with self.assertRaises(SystemExit):
            verify("wine", log + "VENUS_SUBMIT 2 1\n", "RTX", wayland=True, queue_counts=True)
        verify("wine", log + "PASS_VENUS_QUAD submits=2 buffers=4\n", "RTX", wayland=True, queue_counts=True)

    @patch("capture_venus_scroll.time.sleep", return_value=None)
    def test_observe_rejects_replaced_window_before_report(self, _sleep):
        class Capture:
            def __init__(self, replace):
                self.replace = replace
                self.frame = 0
                self.colors = iter(("2277dd", "cc8833", "3a2411", "3a2411"))

            def get(self, path, timeout):
                if not 0 < timeout <= 4:
                    raise AssertionError(timeout)
                if not getattr(self, "retried", False):
                    self.retried = True
                    raise TimeoutError("lost response")
                if path.startswith("/screen.bmp"):
                    return bytes.fromhex(next(self.colors)) * 90000, {}
                if path == "/gpu/service/status":
                    data = dict(ready=True, clients=1)
                elif path == "/desktop":
                    data = dict(ui_present=dict(cpu_blits=self.frame, gpu_blits=0,
                                                total_bytes=self.frame * 1024))
                elif path == "/vm/window":
                    self.frame += 1
                    instance = 2 if self.replace and self.frame >= 4 else 1
                    data = dict(active=True, sessions=[{}], saved=False, surface_id=5,
                                instance=instance, frames=self.frame, cpu_imports=self.frame,
                                gpu_imports=0)
                else:
                    raise AssertionError(path)
                return json.dumps(data).encode(), {}

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with self.assertRaisesRegex(ValueError, "guest changed"):
                observe(Capture(True), directory, 5)
            self.assertFalse((directory / "queues.bmp").exists())
            late = Capture(False)
            late.colors = iter(("2277dd", "cc8833", "322149", "322149"))
            with self.assertRaisesRegex(RuntimeError, "missed the scroll deadline"):
                observe(late, directory, 5)
            self.assertTrue((directory / "late.bmp").exists())
            self.assertFalse((directory / "queues.bmp").exists())
            result = observe(Capture(False), directory, 5)
            self.assertEqual(result["delta"]["cpu_blits"], 2)
            self.assertTrue((directory / "queues.bmp").exists())

    def test_desktop_is_independent_of_guest(self):
        start = dict(surface=7, instance=1, frames=21, cpu_imports=0, gpu_imports=0,
                     cpu_blits=30, gpu_blits=11, total_bytes=1000)
        end = dict(start, frames=24, cpu_imports=3, cpu_blits=35, total_bytes=3048)
        self.assertEqual(difference(start, end),
                         dict(frames=3, cpu_imports=3, gpu_imports=0, cpu_blits=5, gpu_blits=0, total_bytes=2048))
        for wrong in (dict(end, surface=9), dict(end, instance=2), dict(end, frames=21),
                      dict(end, cpu_blits=30), dict(end, gpu_blits=1), dict(end, total_bytes=1000)):
            with self.assertRaises(ValueError):
                difference(start, wrong)


if __name__ == "__main__":
    unittest.main()
