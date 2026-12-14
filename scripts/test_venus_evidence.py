"""Negative controls for the guest queue probe and CranOS framebuffer snapshots."""
import unittest

from capture_venus_scroll import difference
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

        staged = CHROME.replace("GL_RENDERER : ", "WEBGL_RENDERER ")
        check(staged)
        for log in (CHROME, staged.replace("Venus", "SwiftShader Venus"),
                    staged.replace("adequately", "inadequately"),
                    staged.replace("RTX", "unavailable")):
            with self.assertRaises(SystemExit):
                check(log)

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
