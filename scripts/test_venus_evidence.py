"""Negative controls for the guest queue probe and CranOS framebuffer snapshots."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import capture_prompt_parity as parity
from capture_model_switch import capture, progress, unload
from capture_shared_gpu import measure as measure_chat, sample as sample_chat, sample_windows
from capture_venus_input import CYAN, MAGENTA, browser_stamp, browser_timing, colour, response, sample, summarize
from capture_venus_scroll import difference, observe
from test_venus_guest import check_flip_trace, check_live_output, compositor_fences, verify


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
TIMINGS += ("GPU_WHEEL calibrated=3 fence_ns=17999042 work_ns=64000 post_ns=17620000 "
            "error_ns=4700 late_ns=16610000\n"
            "FENCE_POLLS first_ns=315042 count=2 call_ns=22000 final_ns=11000 negative_ns=0 timer_ns=16610000\n")


class PromptProbeTests(unittest.TestCase):
    class Machine:
        def __init__(self):
            self.original = dict(dflash=False, mtp=True)
            self.config = self.original.copy()
            self.prompts = []
            self.loads = []
            self.active = None
            self.gpu = False
            self.logs = b"prior state\n"
            self.pause = 4_056_781
            self.count = 0
            self.fault = None

        def get(self, path, timeout):
            if path == "/logs":
                return self.logs, {}
            if path == "/desktop/pause":
                old, self.pause = self.pause, 0
                row = dict(longest_us=old, disk_us=123)
            elif path == "/models":
                row = dict(models=[dict(index=i) for i in range(3)])
            elif path == "/gpu/config":
                row = self.config | dict(status="100 cached exp slots")
            elif path == "/gpu/service/status":
                row = dict(ready=True, alive=True, stopping=False, card_lost=False,
                           card_open=self.gpu, active_spans=42, pending_unmaps=0)
            elif path == "/health":
                row = dict(loading=False, model=self.active, gpu_llm=self.gpu,
                           cpu_c=80 + self.count, cpu_mhz=3500 - self.count * 10,
                           inference=dict(backend="hybrid" if self.gpu else "cpu"),
                           milestones=dict(model_ready_ms=len(self.loads)))
            else:
                raise AssertionError(path)
            return json.dumps(row), {}

        def post_json(self, path, body, timeout):
            if path == "/gpu/config":
                assert self.active is None
                self.config = body
                row = body
            elif path == "/models/load":
                assert self.active is None and body["fallback"] == "fail"
                self.gpu = body["backend"] == "gpu"
                index = int(body["index"])
                self.loads.append((index, self.gpu))
                self.active = f"test-{index}"
                row = dict(ok=True, index=index, model=self.active)
            elif path == "/models/unload":
                self.active = None
                self.gpu = False
                row = dict(ok=True, unloaded=True)
            elif path == "/v1/chat/completions":
                assert body["greedy"] and body["clear"] and body["return_token_ids"]
                assert not body["stream"] and not body["enable_thinking"]
                self.prompts.append(body["messages"][0]["content"])
                self.count += 1
                self.pause = 8_000
                ids = [5, 7]
                if self.fault and self.gpu:
                    self.fault(self, ids)
                active = str(self.gpu).lower()
                self.logs += (f"[llm] Done: 2 tok | ctx=39 | TTFT=77ms | 36.9 tok/s | 116.0 GB/s | "
                              f"gpu={active} | DF2=2/7 (28%) | LoopCD=OFF | tools=0\n").encode()
                row = dict(choices=[dict(token_ids=ids, message=dict(content="private reply"))],
                           usage=dict(completion_tokens=2))
            else:
                raise AssertionError(path)
            return 200, json.dumps(row)

    def probe(self, client, **kwargs):
        trace = io.StringIO()
        public = io.StringIO()

        def windows(machine, service, surfaces):
            return [dict(identity=(i,), commits=machine.count, retired=3 * machine.count)
                    for i in surfaces]

        with patch("capture_prompt_parity.venus_windows", windows), redirect_stdout(public):
            passed = parity.capture(client, 0, [4, 7], trace=trace, **kwargs)
        self.assertNotIn("private reply", public.getvalue())
        self.assertIn("private reply", trace.getvalue())
        self.assertIsNone(client.active)
        self.assertEqual(client.config, client.original)
        return passed, [json.loads(line) for line in public.getvalue().splitlines()]

    def test_comparison_repeats_the_interlude_and_separates_prompt_pauses(self):
        client = self.Machine()
        passed, rows = self.probe(client, source=1, interlude=2)
        self.assertTrue(passed)
        self.assertEqual(client.loads, [(0, False)] + 2 * [(1, True), (2, False), (0, True)])
        self.assertEqual(len(rows), 13)
        self.assertEqual(client.prompts[:3], client.prompts[-3:])
        for row in rows:
            self.assertEqual((row["longest_us"], row["disk_us"]), (8000, 123))
            self.assertEqual((row["ttft_ms"], row["ctx"], row["accepted"], row["drafted"]), (77, 39, 2, 7))
            self.assertEqual(row["windows"], [dict(commits=1, retired=3)] * 2)

        client = self.Machine()
        client.fault = lambda c, ids: setattr(c, "pause", 724_978) if c.count == 4 else None
        passed, rows = self.probe(client)
        self.assertFalse(passed)
        self.assertEqual([r["longest_us"] for r in rows[3:6]], [724_978, 8000, 8000])

    def test_worker_sample_belongs_only_to_its_prompt(self):
        client = self.Machine()
        legacy = b"[nvgpu-qwen4] cpu miss worker pool: requested=16 actual=1 b_tok=1 miss_cnt=7\n"
        client.logs += legacy  # Pre-existing log from a previous model.

        def sample(machine, ids):
            if machine.count == 4:
                machine.logs += legacy
            if machine.count == 7:
                machine.logs += (b"[nvgpu-qwen4] cpu miss worker pool: requested=16 actual=12 "
                                 b"phys=16 reserved_mask=0x0e unreserved=13 cpu_c=90 "
                                 b"cpu_mhz=3200 b_tok=2 miss_cnt=12 private=12345\n")

        client.fault = sample
        passed, rows = self.probe(client)
        self.assertTrue(passed)
        for i, row in enumerate(rows):
            for point, n in (("before", i), ("after", i + 1)):
                self.assertEqual(row[point]["cpu_c"], 80 + n)
                self.assertEqual(row[point]["cpu_mhz"], 3500 - n * 10)
            if i not in (3, 6):
                self.assertIsNone(row["worker_pool"])
        self.assertEqual(rows[3]["worker_pool"], dict(requested=16, actual=1, b_tok=1, miss_cnt=7))
        self.assertEqual(rows[6]["worker_pool"], dict(requested=16, actual=12, phys=16, reserved_mask=14,
                                                     unreserved=13, cpu_c=90, cpu_mhz=3200, b_tok=2, miss_cnt=12))

    def test_first_token_and_later_draft_mismatches(self):
        for index in (0, 1):
            client = self.Machine()
            client.fault = lambda c, ids: ids.__setitem__(index, 99) if c.config["dflash"] else None
            passed, rows = self.probe(client)
            self.assertFalse(passed)
            self.assertEqual(rows[3]["first_cpu_mismatch"], index)
            self.assertTrue(rows[3]["cpu_text_matches"])
            self.assertEqual(rows[6]["first_draft_mismatch"], index)
        self.assertEqual(parity.difference([1], [1, 2]), 1)

    def test_rejects_stale_logs_and_restores_settings_after_bad_replies(self):
        done = "[llm] Done: 2 tok | ctx=39 | TTFT=7ms | speed | gpu=true | DF2=2/7"
        overlap = "x" * 70 + done
        metrics, _ = parity.diagnostics("old" + overlap, overlap + "\n" + done, 2, True)
        self.assertEqual(metrics["ttft_ms"], 7)
        with self.assertRaises(ValueError):
            parity.diagnostics(done, done, 2, True)
        with self.assertRaises(ValueError):
            parity.diagnostics("missing", done, 2, True)
        client = self.Machine()
        client.fault = lambda c, ids: ids.clear()
        with self.assertRaisesRegex(ValueError, "one ID"):
            self.probe(client)
        self.assertEqual(client.config, client.original)
        self.assertIsNone(client.active)
        client = self.Machine()
        client.active = "existing"
        with self.assertRaisesRegex(ValueError, "unloaded model"):
            self.probe(client)
        self.assertEqual(client.active, "existing")
        self.assertEqual(client.loads, [])

    def test_probe_does_not_unload_a_replacement_with_the_same_name(self):
        client = self.Machine()
        with self.assertRaisesRegex(ValueError, "no longer owns"):
            with parity.model(client, 0, True):
                client.loads.append((0, True))  # New activation timestamp.
        self.assertEqual(client.active, "test-0")

    def test_probe_rejects_a_lost_backend_even_with_valid_token_ids(self):
        client = self.Machine()
        client.fault = lambda c, ids: setattr(c, "gpu", False)
        with self.assertRaisesRegex(ValueError, "backend changed"):
            self.probe(client)
        self.assertEqual(client.config, client.original)
        self.assertIsNone(client.active)


class EvidenceTests(unittest.TestCase):
    def test_cooling_counts_only_neighboring_hot_samples_in_the_same_reply(self):
        def point(t, count, cooling):
            return dict(start=t, end=t + 0.1, backend="hybrid", identity=(1, 2, 3),
                        model="test", commits=count, retired=count * 2, gpu_cooling=cooling)

        samples = [point(0, 0, True), point(2, 10, True), point(3, 14, True),
                   point(4, 20, False), point(6, 40, True), point(7, 50, None),
                   point(8, 60, True), point(10, 70, False)]
        result = measure_chat(samples, 0, [1, 5, 9], 6)
        self.assertEqual(result["cooling"], dict(samples=4, resumes=1, commits=4, retired=8))
        samples[2].update(commits=10, retired=20)
        stalled = measure_chat(samples, 0, [1, 5, 9], 6)
        self.assertEqual(stalled["cooling"]["commits"], 0)
        self.assertEqual(stalled["cooling"]["retired"], 0)

    def test_chat_counts_only_frames_between_content_chunks(self):
        def point(t, n):
            return dict(start=t, end=t + 0.1, backend="gpu", identity=(1, 2, 3), model="test",
                        copies=n, imports=n, frames=n, presented=n)

        samples = [point(0, 0), point(2, 10), point(4, 35), point(6, 36)]
        report = measure_chat(samples, 0, [1, 3, 5], 6)
        self.assertNotIn("cooling", report)
        self.assertEqual(report["frames"], 25)
        self.assertEqual(report["samples"], 2)
        for change in (dict(copies=10), dict(imports=10), dict(presented=10),
                       dict(identity=(1, 2, 4)), dict(model="another"), dict(frames=9)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                measure_chat([*samples[:2], samples[2] | change, samples[3]], 0, [1, 3, 5], 6)
        for events in ([1, 5], [3, 4, 5]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                measure_chat(samples, 0, events, 6)

    def test_chat_requires_a_live_compute_worker_and_matching_window(self):
        health = dict(inference=dict(backend="hybrid"), gpu_llm=True, loading=False, model="test")
        output = dict(instance=1, surface_id=2, generation=3, copies=7)
        service = dict(alive=True, ready=True, card_open=True, card_lost=False, stopping=False,
                       display_clients=[output])
        window = dict(active=True, saved=False, focused=True, instance=1, surface_id=2,
                      frames=7, presented=7, venus_imports=7)
        replies = {"/health": health, "/gpu/service/status": service, "/vm/window": window}

        class Server:
            def get(self, path, timeout):
                return json.dumps(replies[path]), {}

        self.assertEqual(sample_chat(Server())["identity"], (1, 2, 3))
        with patch.dict(health["inference"], gpu_cooling=True):
            self.assertTrue(sample_chat(Server())["gpu_cooling"])
        for target, change in ((health, dict(inference=dict(backend="cpu"))),
                               (health, dict(gpu_llm=False)), (service, dict(card_open=False)),
                               (service, dict(card_lost=True)), (window, dict(instance=2))):
            with self.subTest(change=change), patch.dict(target, change), self.assertRaises(ValueError):
                sample_chat(Server())

        window.update(sessions=[{}], v2_windows=[dict(focused=True, has_frame=False, minimized=False,
                                                      picture_w=1260, picture_h=700,
                                                      host_id=10, launch_id=1, commit_seq=18)])
        service["fence_clients"] = [dict(generation=4, retired=9), dict(generation=3, retired=12)]
        point = sample_chat(Server())
        self.assertEqual((point["retired"], point["commits"]), (12, 18))
        with patch.dict(window["v2_windows"][0], picture_w=0), self.assertRaises(ValueError):
            sample_chat(Server())
        window["sessions"].append({})
        with self.assertRaises(ValueError):
            sample_chat(Server())
        a = point | dict(start=2, end=2.2)
        b = point | dict(start=4, end=4.2, commits=45)
        with self.assertRaises(ValueError):
            measure_chat([a, b], 0, [1, 3, 5], 4)
        b["retired"] += 6
        self.assertEqual(measure_chat([a, b], 0, [1, 3, 5], 4)["commits"], 27)

    def test_chat_matches_two_live_windows_beside_a_saved_session(self):
        def session(n):
            return dict(surface_id=n, instance=n+10, saved=False)

        def view(n):
            return dict(host_id=n+20, launch_id=0, minimized=False, focused=False,
                        picture_w=320, picture_h=240, commit_seq=n*5)

        def owner(n):
            return dict(host_id=n+20, launch_id=0, session_surface=n, hidden_by_recovery=False)

        sessions = [session(1), session(2), session(3) | dict(saved=True)]
        views = [view(3), view(2), view(1)]
        owners = [owner(2), owner(3), owner(1)]
        clients = [session(1) | dict(generation=8), session(2) | dict(generation=7)]
        fences = [dict(generation=7, retired=31), dict(generation=8, retired=64)]
        replies = {
            "/health": dict(inference=dict(backend="gpu"), gpu_llm=True, loading=False, model="m"),
            "/gpu/service/status": dict(alive=True, ready=True, card_open=True, card_lost=False,
                                        stopping=False, display_clients=clients, fence_clients=fences),
            "/vm/window": dict(active=True, saved=True, sessions=sessions, v2_windows=views),
            "/desktop": dict(managed_windows=owners),
        }

        class Server:
            def get(self, path, timeout):
                return json.dumps(replies[path]), {}

        a, b = sample_windows(Server(), [1, 2])
        self.assertEqual((a["commits"], a["retired"], b["commits"], b["retired"]), (5, 64, 10, 31))
        self.assertEqual((a["start"], a["end"]), (b["start"], b["end"]))
        for target, change in ((views[1], dict(minimized=True)), (owners[0], dict(session_surface=3)),
                               (owners[0], dict(launch_id=1)), (owners[0], dict(hidden_by_recovery=True)),
                               (clients[1], dict(generation=8)), (sessions[0], dict(saved=True))):
            with self.subTest(change=change), patch.dict(target, change), self.assertRaises(ValueError):
                sample_windows(Server(), [1, 2])
        for choice in ([1, 1], [1, 3], [1, 4]):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                sample_windows(Server(), choice)

    def test_switch_rejects_replaced_or_stalled_clients(self):
        point = dict(identity=(1, 2, 3, 4, 5), commits=7, retired=12)
        next_point = point | dict(commits=10, retired=19)
        self.assertEqual(progress([point], [next_point]), [dict(commits=3, retired=7)])
        for change in (dict(identity=(1, 2, 6, 4, 5)), dict(retired=12), dict(commits=6)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                progress([point, point], [next_point, next_point | change])

    @patch("capture_model_switch.time.sleep")
    @patch("capture_model_switch.venus_windows")
    def test_unload_measures_through_channel_close(self, windows, sleep):
        before = dict(identity=(1, 2, 3, 4, 5), commits=4, retired=9)
        windows.return_value = [before | dict(commits=6, retired=12)]

        class Server:
            def __init__(self, pause):
                self.open = True
                self.pauses = iter([4_056_781, pause])

            def post_json(self, path, body, timeout):
                self.closing = True
                return 200, '{"ok":true,"unloaded":true}'

            def get(self, path, timeout):
                if path == "/desktop/pause":
                    # A read at acknowledgement would miss the delayed stall.
                    row = dict(longest_us=0 if self.open and hasattr(self, "closing") else next(self.pauses))
                elif path == "/gpu/service/status":
                    row = dict(alive=True, ready=True, stopping=False, card_lost=False, card_open=self.open)
                    self.open = False
                elif path == "/health":
                    row = dict(model="", gpu_llm=False, loading=False)
                return json.dumps(row), {}

        result, _ = unload(Server(7970), [2], [before], 50_000)
        self.assertEqual(result["longest_us"], 7970)
        with self.assertRaisesRegex(ValueError, "4056781"):
            unload(Server(4_056_781), [2], [before], 50_000)

    @patch("capture_model_switch.run")
    @patch("capture_model_switch.sample_windows")
    @patch("capture_model_switch.venus_windows")
    @patch("capture_model_switch.time.sleep")
    def test_switch_separates_reply_and_unload_pauses(self, sleep, windows, samples, reply):
        class Server:
            model = ""
            pause = 4_056_781

            def get(self, path, timeout):
                if path == "/desktop/pause":
                    row = dict(longest_us=self.pause, disk_us=0)
                    self.pause = 0
                elif path == "/gpu/service/status":
                    row = dict(alive=True, ready=True, stopping=False, card_lost=False,
                               card_open=bool(self.model))
                elif path == "/models":
                    row = dict(models=[dict(index=0), dict(index=1)])
                elif path == "/health":
                    row = dict(model=self.model, gpu_llm=bool(self.model), loading=False)
                return json.dumps(row), {}

            def post_json(self, path, body, timeout):
                self.model = "test" if path == "/models/load" else ""
                if not self.model:
                    self.pause = max(self.pause, 15_625)
                return 200, json.dumps(dict(ok=True, model=self.model, index=0, unloaded=not self.model))

        def point(i):
            return [dict(identity=(1,), model="test", commits=i, retired=i)]

        def stream(server, tokens, surfaces):
            server.pause = max(server.pause, pause)
            return {2: dict(completion_tokens=96)}

        reply.side_effect = stream
        for pause in (149_999, 150_000, 399_898):
            with self.subTest(pause=pause):
                windows.side_effect = [point(1), point(4)]
                samples.side_effect = [point(2), point(3)]
                server = Server()
                rows = capture(server, [0, 1], [2])
                if pause < 150_000:
                    row = next(rows)
                    self.assertEqual(row["reply_pause"]["longest_us"], pause)
                    self.assertEqual(row["unload"]["longest_us"], 15_625)
                else:
                    with self.assertRaisesRegex(ValueError, f"{pause} us during reply"):
                        next(rows)
                self.assertEqual(server.model, "")

    @patch("capture_model_switch.run")
    @patch("capture_model_switch.venus_windows")
    def test_gpu_switch_rejects_cpu_fallback_on_first_prompt(self, windows, reply):
        idle = dict(model="", loading=False, gpu_llm=False)
        running = dict(model="test", loading=False, gpu_llm=True, inference=dict(backend="gpu"))
        service = dict(ready=True, alive=True, stopping=False, card_open=True, card_lost=False)
        calls = []

        class Server:
            health = idle

            def get(self, path, timeout):
                row = {"/health": self.health, "/gpu/service/status": service,
                       "/desktop/pause": dict(longest_us=100),
                       "/models": dict(models=[dict(index=0), dict(index=1)])}[path]
                return json.dumps(row), {}

            def post_json(self, path, body, timeout):
                calls.append((path, body))
                self.health = running if path == "/models/load" else idle
                return 200, '{"ok":true,"index":0,"model":"test","unloaded":true}'

        def fallback(client, tokens, surfaces):
            client.health = running | dict(gpu_llm=False, inference=dict(backend="cpu"))

        server = Server()
        reply.side_effect = fallback
        windows.return_value = [dict(identity=(1,), commits=1, retired=1)]
        point = dict(identity=(1,), commits=3, retired=3)
        with patch("capture_shared_gpu.venus_windows", return_value=[point]):
            with self.assertRaisesRegex(ValueError, "active GPU backend"):
                list(capture(server, [0, 1], [2]))
        self.assertEqual([path for path, body in calls], ["/models/load", "/models/unload"])
        self.assertEqual(calls[0][1]["fallback"], "fail")
        server.health = running
        with self.assertRaisesRegex(ValueError, "unloaded model"):
            list(capture(server, [0, 1], [2]))
        self.assertEqual(len(calls), 2)

    def test_qemu_fences_match_context_id_and_reply_even_across_minute_rollover(self):
        lines = [
            "2026-01-01T00:00:58.000000Z virtio_gpu_cmd_ctx_create ctx 0x2, name wl_headless",
            "2026-01-01T00:00:58.001000Z virtio_gpu_cmd_ctx_create ctx 0x4, name chrome",
            "2026-01-01T00:00:59.990000Z virtio_gpu_cmd_ctx_submit ctx 0x2, size 24",
            "2026-01-01T00:00:59.991000Z virtio_gpu_fence_ctrl fence 0xa, type 0x207",
            "2026-01-01T00:00:59.992000Z virtio_gpu_cmd_ctx_submit ctx 0x4, size 24",
            "2026-01-01T00:00:59.993000Z virtio_gpu_fence_ctrl fence 0xb, type 0x207",
            "2026-01-01T00:00:59.994000Z virtio_gpu_fence_resp fence 0xb",
            "2026-01-01T00:01:00.001208Z virtio_gpu_fence_resp fence 0xa",
        ]
        self.assertEqual(compositor_fences(lines), [10208])
        for bad in (lines[:-1], lines[1:], lines[:4] + lines[2:], lines + lines[-1:],
                    lines[:-1] + [lines[-1].replace("00:01:", "00:00:")],
                    lines[:2] + lines[3:], [line.replace("wl_headless", "chrome") for line in lines]):
            with self.assertRaises(ValueError):
                compositor_fences(bad)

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
                    staged.replace("17999", "25100"), staged.replace("GPU_WHEEL", "unknown"),
                    staged.replace("calibrated=3", "calibrated=2"),
                    staged.replace("work_ns=64000", "work_ns=0"),
                    staged.replace("FENCE_POLLS", "unknown"), staged.replace("first_ns=315042", "first_ns=1"),
                    staged.replace("count=2 ", "count=0 "), staged.replace("call_ns=22000", "call_ns=1"),
                    staged.replace("timer_ns=16610000", "timer_ns=17999042"),
                    staged.replace("negative_ns=0", "negative_ns=17620001"),
                    staged.replace("17999042", "15899301"),
                    staged.replace("17620000", "1700000"),
                    staged.replace("17620000", "18000000")):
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

    def test_browser_timing_requires_consistent_rows_and_fresh_sequence(self):
        def stripe(seq, age, wait, flip=0):
            check = (0xa5 ^ seq ^ age ^ (age >> 8) ^ wait ^ (wait >> 8)) & 255
            bits = (age | seq << 12 | wait << 20 | check << 32) ^ flip
            guard = bytes((0, 128, 255)) * 8
            colours = (bytes((0, 0, 255)), bytes((255, 0, 0)))
            return guard + b"".join(colours[bits >> i & 1] * 6 for i in range(40)) + guard

        def frame(*rows, top_down=False):
            header = bytearray(54)
            header[:2] = b"BM"
            height = -len(rows) if top_down else len(rows)
            struct.pack_into("<IIiiHHI", header, 10, 54, 40, 267, height, 1, 24, 0)
            return header + b"".join(bytes(18) + row + bytes(18) for row in rows)

        a = stripe(255, 321, 36)
        b = stripe(0, 0, 0)
        self.assertEqual(browser_timing(frame(a, a, top_down=True), 255, 408123),
                         dict(event_age_us=321000, animation_wait_us=36000, client_remainder_us=51123))
        self.assertEqual(browser_stamp(frame(b, b)), (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "stale"):
            browser_timing(frame(a, a), 0, 408123)
        for rows in [(a,), (a, b), (stripe(1, 1, 2, 8),) * 4,
                     (stripe(1, 4095, 3),) * 2, (stripe(1, 5, 4095),) * 2]:
            with self.assertRaises(ValueError):
                browser_stamp(frame(*rows))

    def test_response_requires_the_matching_frame_and_ordered_stages(self):
        before = dict(consumed=4, presented=11)
        mark = dict(event=5, frame=15, guest_us=[3, 75, 81, 90, 94],
                    delivered_us=30, marked_us=125, published_us=128, presented_us=150)
        after = dict(consumed=6, presented=17, frame_timing=mark, input_to_present_us=70)
        data = response(before, after, 174)
        self.assertEqual(data["client_us"], 72)
        self.assertEqual(data["guest_gap_us"], 1)
        self.assertEqual(sum(data.values()) - data["response_us"], 150)
        for bad in (None, dict(mark, event=4), dict(mark, frame=11), dict(mark, frame=18),
                    dict(mark, guest_us=[3, 85, 81, 90, 94]), dict(mark, presented_us=201),
                    dict(mark, published_us=153)):
            with self.assertRaises(ValueError):
                response(before, dict(after, frame_timing=bad), 174)
        with self.assertRaises(ValueError):
            response(before, dict(after, consumed=8), 174)

    def test_busy_requires_both_active_devices_and_visible_keys(self):
        log = "GUEST_EXIT=0\nPASS_RENDERER_SANDBOX count=6\nPASS_BUSY keys=4 buffers=57\n"
        for marker in ("", "PASS_BUSY_RESIZE 896x645 samples=16\n",
                       "PASS_BUSY_RESIZE 896x645 samples=119\n",
                       "PASS_BUSY_RESIZE 1024x640 samples=120\n"):
            with self.assertRaises(SystemExit):
                verify("busy", log + marker, "RTX", wayland=True, staged=True)
        resized = log + "PASS_BUSY_RESIZE 896x645 samples=120\n"
        verify("busy", resized, "RTX", wayland=True, staged=True)
        stamps = "".join(f"INPUT_STAGES {i} 5 45 60 90 140\n" for i in (1, 3, 5, 7))
        verify("busy", log + stamps, "RTX", wayland=True, staged=True, probe="auto")
        for bad in ("", stamps.replace("STAGES 5", "STAGES 1"), stamps.replace("60", "91")):
            with self.assertRaises(SystemExit):
                verify("busy", log + bad, "RTX", wayland=True, staged=True, probe="scalar")
        for bad in ("count=6", "keys=4", "buffers=57", "GUEST_EXIT=0"):
            with self.assertRaises(SystemExit):
                verify("busy", resized.replace(bad, "missing"), "RTX", wayland=True, staged=True)

        pair = [dict(instance=10, surface_id=30, focused=False, frames=5),
                dict(instance=20, surface_id=40, focused=True, frames=8)]
        before = dict(active=True, focused=True, saved=False, web=None, menu=False, instance=20,
                      surface_id=40, sessions=pair, queued=0, dropped=0, rejected=0, presented=8,
                      input_frames=3, consumed=4)
        after = dict(before, sessions=[dict(s, frames=s["frames"] + 3) for s in pair],
                     consumed=6, presented=11, input_frames=4, input_to_present_us=39000)
        entry = sample(before, after, 2, 63000)
        self.assertEqual(entry["frames"], [3, 3])
        self.assertEqual(summarize([entry, entry])["first_present_us"]["p95"], 39000)
        for bad in (dict(after, sessions=after["sessions"][1:]), dict(after, menu=True),
                    dict(after, saved=True), dict(after, consumed=4), dict(after, dropped=1),
                    dict(after, input_frames=3), dict(after, input_frames=5),
                    dict(after, input_to_present_us=64000), dict(after, presented=8),
                    dict(after, sessions=[dict(pair[0], instance=17), after["sessions"][1]])):
            with self.assertRaises(ValueError):
                sample(before, bad, 2, 63000)
        stalled = dict(entry, frames=[0, 2])
        with self.assertRaisesRegex(ValueError, "stalled"):
            summarize([entry, stalled, stalled])
        def frame(pixel):
            header = bytearray(54)
            header[:2] = b"BM"
            struct.pack_into("<IIiiHHI", header, 10, 54, 40, 103, 100, 1, 24, 0)
            return header + (pixel * 103 + bytes(3)) * 100
        self.assertEqual(colour(frame(CYAN)), 0)
        self.assertEqual(colour(frame(MAGENTA)), 1)
        self.assertIsNone(colour(frame(bytes(3))))
        with self.assertRaises(ValueError):
            colour(frame(CYAN)[:-1])

    def test_timeline_requires_verified_samples_and_device(self):
        log = ("GUEST_EXIT=0\npid=1 device=Venus RTX\n"
               "PASS_WAIT_AHEAD n=200 early=200 timeouts=0 total_ns=42 p95_ns=66\n"
               "PASS_FENCE n=200 wait_ns=11 total_ns=12 p95_ns=14\n"
               "PASS_TIMELINE n=200 submit_ns=14 wait_ns=30 total_ns=48 p95_ns=122\n")
        verify("timeline", log, "RTX", wayland=True)
        verify("timeline", log + log, "RTX", wayland=True)
        with self.assertRaises(SystemExit):
            verify("timeline", log + log.replace("wait_ns=30", "wait_ns=12"), "RTX", wayland=True)
        for old, new in [("n=200", "n=20"), ("Venus", "host"), ("p95_ns=122", "p95_ns=1"),
                         ("wait_ns=30", "wait_ns=0"), ("EXIT=0", "EXIT=1"),
                         ("PASS_FENCE", "missing"), ("early=200", "early=0"), ("timeouts=0", "timeouts=201")]:
            with self.assertRaises(SystemExit):
                verify("timeline", log.replace(old, new), "RTX", wayland=True)

    def test_opaque_needs_alias_reuse_and_optimal_pixels(self):
        log = ("GUEST_EXIT=0\npid=1 device=Venus RTX\nPASS_SHARED_IMAGE_SYNC_FD dma-buf\n"
               "PASS_SHARED_IMAGE_SYNC_FD opaque-fd\nPASS_SHARED_IMAGE_SYNC_FD optimal\n"
               "PASS_OPAQUE_SEMAPHORE cycles=6\nPASS_DISPLAY_TRANSFER frames=3 pixels=1465435\n"
               "PASS_DISPLAY_RING client=17 frames=6 pixels=2430225 reused=2\n"
               "PASS_DISPLAY_RING client=23 frames=6 pixels=2430225 reused=2\n")
        verify("share", log, "RTX", wayland=True, require_opaque=True)
        for marker in ("optimal", "cycles=6", "opaque-fd", "dma-buf", "pixels=1465435",
                       "client=17", "client=23", "reused=2"):
            with self.assertRaises(SystemExit):
                verify("share", log.replace(marker, "missing"), "RTX", wayland=True, require_opaque=True)

        flips = ("PASS_VENUS_FLIP frames=6 events=7 retired=6 cancel=0 restored=1\n"
                 "PASS_VENUS_FLIP frames=2 events=3 retired=2 cancel=1 restored=1\n")
        verify("share", log + flips, "RTX", wayland=True, test_flips=True)
        for marker in ("events=7", "retired=6", "cancel=1", "restored=1", "events=3"):
            with self.assertRaises(SystemExit):
                verify("share", log + flips.replace(marker, "missing"), "RTX", wayland=True,
                       test_flips=True)

    def test_display_trace_requires_flushed_targets_and_console(self):
        rect = "w 1280, h 800, x 0, y 0"
        console = f"virtio_gpu_cmd_set_scanout id 0, res 0x2, {rect}"
        lines = [console]
        for run in ("ABABAB", "CD"):
            for name in run[:2]:
                lines.append(f"virtio_gpu_cmd_res_create_blob res 0x{name}, size 4096000")
            for name in run:
                lines.append(f"virtio_gpu_cmd_set_scanout_blob id 0, res 0x{name}, {rect}")
                lines.append(f"virtio_gpu_cmd_res_flush res 0x{name}, {rect}")
            lines.extend([console, f"virtio_gpu_cmd_res_flush res 0x2, {rect}"])
        check_flip_trace(lines)
        for invalid in (lines[:-1], lines[1:], lines[:4] + lines[5:],
                        [line.replace("0xB", "0xA") for line in lines],
                        [line.replace("4096000", "512") for line in lines],
                        lines[:-2] + [console.replace("0x2", "0x9"), lines[-1]]):
            with self.assertRaises(ValueError):
                check_flip_trace(invalid)

    def test_live_output_requires_actual_flips(self):
        rect = "w 1280, h 800, x 0, y 0"
        console = f"virtio_gpu_cmd_set_scanout id 0, res 0x2, {rect}"
        lines = [console]
        for name in "AB":
            lines.append(f"virtio_gpu_cmd_res_create_blob res 0x{name}, size 4096000")
        for name in "ABA":
            lines.append(f"virtio_gpu_cmd_set_scanout_blob id 0, res 0x{name}, {rect}")
            lines.append(f"virtio_gpu_cmd_res_flush res 0x{name}, {rect}")
        lines.extend([console, f"virtio_gpu_cmd_res_flush res 0x2, {rect}"])
        summary = "VENUS_OUTPUT frames=3 width=1280 height=800 restored=1 error=0"
        for i, colour in enumerate(("00ff00", "dd7722", "3388cc"), 1):
            summary += f"\nOUTPUT_SAMPLE {i} ffffff ffffff ffffff ffffff {colour}"
        self.assertEqual(check_live_output(summary, lines, "chrome"), 3)
        disabled = [console.replace("0x2", "0x0"), *lines[1:-2],
                    "virtio_gpu_cmd_set_scanout id 0, res 0x0, w 0, h 0, x 0, y 0"]
        self.assertEqual(check_live_output(summary, disabled, "chrome", idle=True), 3)
        with self.assertRaises(ValueError):
            check_live_output(summary, disabled, "chrome")
        with self.assertRaises(ValueError):
            check_live_output(summary, disabled[:-1], "chrome", idle=True)
        wine = summary.replace("ffffff ffffff ffffff ffffff 00ff00", "ff0000 00ff00 0000ff 00ffff 10141c")
        self.assertEqual(check_live_output(wine, lines, "wine"), 3)
        with self.assertRaises(ValueError):
            check_live_output(wine.replace("10141c", "000000"), lines, "wine")
        for bad in ("", summary.replace("3388cc", "000000"), summary.replace("SAMPLE 1", "SAMPLE 2"),
                    summary.replace("frames=3", "frames=0"), summary.replace("frames=3", "frames=2"),
                    summary.replace("restored=1", "restored=0"), summary.replace("error=0", "error=1")):
            with self.assertRaises(ValueError):
                check_live_output(bad, lines, "chrome")
        with self.assertRaises(ValueError):
            check_live_output(summary, lines[:-1], "chrome")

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
