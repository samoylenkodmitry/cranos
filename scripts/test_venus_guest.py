#!/usr/bin/env python3
"""Exercise a disposable Arch Linux KVM guest with a real virtio_gpu DRM node.

This is a Linux comparison. It does not boot CranOS. See docs/venus-guest.md.
"""
import argparse
from datetime import datetime, timedelta
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import tempfile

SOURCES = Path(__file__).resolve().parent / "venus_test"


def install_modules(root, release):
    deps = subprocess.check_output(
        ["modprobe", "-S", release, "--show-depends", "virtio_gpu"], text=True)
    for i, line in enumerate(line for line in deps.splitlines() if line.startswith("insmod ")):
        path = Path(line.split()[1])
        with (root / f"mod{i}").open("wb") as out:
            if path.suffix == ".ko":
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out)
            else:
                subprocess.run(["zstd", "-qdc", path], stdout=out, check=True)


def build(root, args):
    for directory in ("dev", "mnt", "proc", "tmp", "testbin"):
        (root / directory).mkdir()
    for link, target in (("bin", "/usr/bin"), ("lib", "/usr/lib"),
                         ("lib64", "/usr/lib"), ("usr", "/mnt/usr")):
        (root / link).symlink_to(target)
    install_modules(root, args.release)
    cc = ["cc", "-Wall", "-Wextra", "-Werror", "-O2"]
    program = "share" if args.app == "timeline" else args.app
    if args.app == "busy":
        program = {None: "gpubusy", "scalar": "gpuref", "auto": "gpuprobe"}[args.probe]
    elif args.staged:
        program = "chrometest" if args.app == "chrome" else (
            "closechrome" if args.close_first == "chrome" else "closepeer")
    subprocess.run([*cc, "-static", f'-DAPP="{program}"', f"-DSTAGED={int(args.staged)}",
                    f'-DCLOSE_FIRST="{args.close_first or "chrome"}"',
                    f"-DTEST_OUTPUT={int(args.test_output)}", f"-DTEST_FLIPS={int(args.test_flips)}", f"-DWAYLAND={int(args.wayland)}",
                    f"-DQUEUE_COUNTS={int(args.queue_counts)}",
                    SOURCES / "init.c",
                    "-o", root / "init"], check=True)
    if args.test_output:
        from linux_app.build import build_compositor, build_output
        with tempfile.TemporaryDirectory() as build_dir:
            for builder in (build_compositor, build_output):
                binary = builder(Path(build_dir))
                shutil.copy2(binary, root / binary.name)
        scripts = SOURCES.parent / "linux_app"
        shutil.copyfile(scripts / "session.sh", root / "session.sh")
        # The image can be older than this part of the start script.
        subprocess.run([*cc, "-static", scripts / "cranos_root.c", "-o", root / "cranos_root"], check=True)
        launch = (scripts / "launch.sh").read_text()
        (root / "launch.sh").write_text(launch.replace("/mnt/cranos_root", "/cranos_root"))
    if args.queue_counts and not args.staged:
        layers = root / "layers"
        layers.mkdir()
        shutil.copyfile(SOURCES / "queue_layer.json", layers / "queue_layer.json")
        subprocess.run([*cc, "-fPIC", "-shared", "-pthread", SOURCES / "queue_layer.c",
                        "-o", layers / "queue_layer.so"], check=True)
    if args.wayland and not args.staged:
        subprocess.run([*cc, SOURCES / "wl_observer.c", "-o", root / "wl_observer"], check=True)
    elif not args.wayland:
        subprocess.run([*cc, SOURCES / "observer.c", "-lX11", "-lXtst",
                        "-o", root / "observer"], check=True)
    if args.virgl_xwayland:
        # Only the X server uses VirGL. The clients retain the Venus ICD.
        server = root / "testbin/Xwayland"
        server.write_text('#!/usr/bin/bash\nexport MESA_LOADER_DRIVER_OVERRIDE=virtio_gpu '
                          'GALLIUM_DRIVER=virgl\nexec /usr/bin/Xwayland "$@"\n')
        server.chmod(0o755)
    if args.app in ("wine", "shared-wine") and not args.staged:
        exe = root / "d3dcheck.exe"
        if args.quad:
            shutil.copyfile(args.quad, exe)
        else:
            subprocess.run(["x86_64-w64-mingw32-gcc", "-O2", SOURCES / "quad.c",
                            "-ld3d11", "-ld3dcompiler", "-ldxguid", "-o", exe], check=True)
        exe.chmod(0o755)
    if args.app in ("share", "timeline"):
        extra = []
        if args.test_flips:
            extra = ["-DCRANOS_TEST_FLIPS", *subprocess.check_output(
                ["pkg-config", "--cflags", "--libs", "libdrm"], text=True).split()]
        subprocess.run([*cc, SOURCES / "share.c", "-lvulkan", "-pthread", *extra, "-o", root / "share"], check=True)
    if args.app == "timeline":
        (root / "share.sh").write_text("/share timeline\n")
    elif args.app == "share":
        subprocess.run([*cc, "-DCRANOS_TEST_VENUS",
                        SOURCES.parent / "gpu_service/cranos_display_worker.c",
                        "-lvulkan", "-o", root / "display-worker"], check=True)
        command = "set -e\n/share dma-buf\n/share opaque-fd\n/share display /display-worker\n"
        command += ("/share display /display-worker 17 &\nfirst=$!\n"
                    "/share display /display-worker 23\nwait $first\n")
        if args.test_flips:
            command += "/share flip /display-worker 31\n/share cancel /display-worker 32\n"
        if args.require_opaque:
            command += "/share semaphore\n/share optimal\n"
        (root / "share.sh").write_text(command)
    if not args.staged and args.app in ("chrome", "shared", "shared-wine"):
        shutil.copyfile(SOURCES / "webgpu.html", root / "webgpu.html")
        shutil.copyfile(SOURCES / "scroll.html", root / "scroll.html")
    archive = root.parent / "initrd"
    with archive.open("wb") as out:
        subprocess.run(["cpio", "--quiet", "-o", "-H", "newc", "-R", "0:0"],
                       input="".join(f"{p.relative_to(root)}\n" for p in sorted(root.rglob("*"))).encode(),
                       cwd=root, stdout=out, check=True)
    return archive


def compositor_fences(lines):
    """Pair QEMU control events across all contexts before selecting the compositor."""
    names = {}
    pending = {}
    samples = []
    submit = None
    for line in lines:
        match = re.match(r"^(\S+) virtio_gpu_(cmd_ctx_create|cmd_ctx_submit|fence_ctrl|fence_resp) (.*)$",
                         line.rstrip())
        if not match:
            continue
        stamp, event, fields = match.groups()
        now = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if event == "cmd_ctx_create":
            ctx, name = fields.removeprefix("ctx ").split(", name ", 1)
            names[ctx] = name
        elif event == "cmd_ctx_submit":
            submit = fields.removeprefix("ctx ").split(", size ", 1)[0]
            continue
        elif event == "fence_ctrl":
            key, kind = fields.removeprefix("fence ").split(", type ", 1)
            if key in pending:
                raise ValueError("duplicate pending fence")
            # QEMU emits cmd_ctx_submit immediately before the fenced
            # SUBMIT_3D. Other requests may also carry a fence ID.
            if int(kind, 16) == 0x207:
                if submit not in names:
                    raise ValueError("missing context for submit fence")
                pending[key] = now, names[submit] == "wl_headless"
            else:
                pending[key] = now, False
        else:
            item = pending.pop(fields.removeprefix("fence "), None)
            if not item or now < item[0]:
                raise ValueError("missing or reordered fence request")
            if item[1]:
                samples.append((now - item[0]) // timedelta(microseconds=1))
        submit = None
    if pending or not samples:
        raise ValueError("incomplete compositor fence trace")
    return samples


def valid_counts(idle, submits, buffers):
    return 0 < submits <= buffers and buffers > idle


def check_flip_trace(lines, expected=(6, 2), *, group=False, idle=False):
    """Correlate guest page flips with VirtIO resources on output zero."""
    sizes = {}
    runs, frames = [], []
    baseline = pending = None
    extent = "w 1280, h 800, x 0, y 0"
    for line in lines:
        _, mark, command = line.strip().partition("virtio_gpu_cmd_")
        if not mark:
            continue
        if command.startswith("res_create_blob "):
            resource, size = command.removeprefix("res_create_blob res ").split(", size ")
            sizes[resource] = int(size)
        elif command.startswith("res_flush "):
            resource, rect = command.removeprefix("res_flush res ").split(", ", 1)
            if resource == pending:
                if rect != extent:
                    raise ValueError("partial scanout flush")
                pending = None
        elif command.startswith("set_scanout"):
            if pending is not None:
                raise ValueError("scanout replaced before its flush")
            kind, resource, rect = command.split(", ", 2)
            resource = resource.removeprefix("res ")
            if kind == "set_scanout_blob id 0":
                if (not baseline or (baseline == "0x0") != idle or rect != extent or
                        sizes.get(resource, 0) < 1280 * 800 * 4):
                    raise ValueError("missing baseline or incomplete display blob")
                pending = resource
                frames.append(resource)
            elif kind == "set_scanout id 0":
                if frames:
                    restored = "w 0, h 0, x 0, y 0" if idle else extent
                    if resource != baseline or rect != restored:
                        raise ValueError("different framebuffer after handback")
                    runs.append(frames)
                    frames = []
                    pending = None if idle else resource
                baseline = resource
            else:
                raise ValueError("unexpected output")
    if pending or frames or tuple(len(run) for run in runs) != expected:
        raise ValueError("incomplete scanout or handback")
    for run in runs:
        # A shared session may retain one inactive window across an Alt+Tab.
        limit = 3 if group else 2
        if not 2 <= len(set(run)) <= limit or any(a == b for a, b in zip(run, run[1:])):
            raise ValueError("display target reused before retirement or pool limit exceeded")


def check_live_output(log, lines, app, idle=False):
    summaries = [line for line in log.splitlines() if line.startswith("VENUS_OUTPUT ")]
    if len(summaries) != 1:
        raise ValueError("missing or duplicate output summary")
    match = re.fullmatch(r"VENUS_OUTPUT frames=(\d+) width=1280 height=800 restored=1 error=0", summaries[0])
    if not match or int(match[1]) < 2:
        raise ValueError("missing compositor frames or console handback")
    frames = int(match[1])
    check_flip_trace(lines, (frames,), group=app == "shared-wine", idle=idle)
    samples = re.findall(r"OUTPUT_SAMPLE (\d+) ((?:[a-f0-9]{6} ){4}[a-f0-9]{6})", log)
    if [int(serial) for serial, _ in samples] != list(range(1, frames + 1)):
        raise ValueError("incomplete compositor target samples")
    if app in ("wine", "shared-wine"):
        if not any(rgb == "ff0000 00ff00 0000ff 00ffff 10141c" for _, rgb in samples):
            raise ValueError("missing scaled DXGI quad or background")
    if app in ("chrome", "shared-wine"):
        centres = iter(rgb.split()[-1] for _, rgb in samples)
        if any(colour not in centres for colour in ("00ff00", "dd7722", "3388cc")):
            raise ValueError("missing WebGPU or wheel response on display target")
    return frames


def valid_timings(log):
    wheel = re.findall(r"^WHEEL first_submit_us=(\d+) sample_us=(\d+) late=0\s*$", log, re.M)
    if len(wheel) != 1 or not 0 < int(wheel[0][0]) <= int(wheel[0][1]):
        return False
    for phase in ("buffer", "readback", "canvas", "submit", "fence"):
        stats = re.findall(rf"^TIMING {phase} count=(\d+) max_us=(\d+) timeout=(\d+) error=(\d+) "
                           r"wheel_count=(\d+) wheel_max_us=(\d+) wheel_timeout=0 wheel_error=0\s*$",
                           log, re.M)
        if len(stats) != 1:
            return False
        count, peak, expired, failed, work, during = map(int, stats[0])
        if not (0 < work <= count - expired - failed and 0 < during <= peak):
            return False
        if phase == "fence":
            pairs = re.findall(r"^GPU_WHEEL calibrated=(\d+) fence_ns=(\d+) work_ns=(\d+) "
                               r"post_ns=(\d+) error_ns=(\d+) late_ns=(\d+)\s*$", log, re.M)
            if len(pairs) != 1:
                return False
            sampled, wait, gpu, post, uncertainty, late = map(int, pairs[0])
            if (sampled != work or wait // 1000 != during or not gpu or
                    not late <= post <= wait or uncertainty >= 1_000_000_000):
                return False
            history = re.findall(r"^FENCE_POLLS first_ns=(\d+) count=(\d+) call_ns=(\d+) final_ns=(\d+) "
                                 r"negative_ns=(\d+) timer_ns=(\d+)\s*$", log, re.M)
            if len(history) != 1:
                return False
            first, polls, calls, final, negative, timers = map(int, history[0])
            if (not polls or final > calls or calls + timers > wait or negative > post or
                    (negative and polls < 2) or first > wait + uncertainty or
                    abs(first - max(0, wait - post - gpu)) > uncertainty):
                return False
    return True


def verify(app, log, gpu, wayland=False, close_first=None, queue_counts=False, require_core=False,
           staged=False, require_opaque=False, probe=None, test_flips=False):
    required = ["GUEST_EXIT=0"]
    if not wayland:
        required.append("PASS_DRI3")
    if app == "busy":
        if (not staged or not wayland or "GUEST_EXIT=0" not in log or
                not re.search(r"^PASS_RENDERER_SANDBOX count=[1-9][0-9]*\s*$", log, re.M) or
                not re.search(r"^PASS_BUSY keys=4 buffers=[1-9][0-9]*\s*$", log, re.M)):
            raise SystemExit("missing busy guest key transitions or hardware submissions")
        if not probe and not re.search(r"^PASS_BUSY_RESIZE 896x645 samples=120\s*$", log, re.M):
            raise SystemExit("missing stable resized WebGPU frames")
        if probe:
            rows = re.findall(r"^INPUT_STAGES (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)\s*$", log, re.M)
            if [int(r[0]) for r in rows] != [1, 3, 5, 7]:
                raise SystemExit("missing or reordered key timings")
            for row in rows:
                us = list(map(int, row[1:]))
                if us != sorted(us) or not 0 < us[-1] <= 10_000_000:
                    raise SystemExit("invalid stage timings")
        return
    if app == "shared-wine":
        # Require independent adapter names and presentation from both clients.
        verify("wine", log, gpu, wayland=True)
        if staged:
            required.append(f"PASS_GROUP_CLOSE wine {close_first or 'wine'}")
        else:
            required.append("PASS_NATIVE_GROUP")
    if app == "shared":
        if staged:
            required.append(f"PASS_GROUP_CLOSE calc {close_first or 'chrome'}")
        else:
            required += ["PASS_SHARED_SWITCH", f"PASS_SHARED_CLOSE {close_first or 'chrome'}"]
    if app in ("chrome", "shared", "shared-wine"):
        if not staged:
            required += [f"*   {feature}: Hardware accelerated"
                         for feature in ("Compositing", "Rasterization", "WebGL", "WebGPU")]
            required.append("You are adequately sandboxed.")
        elif not re.search(r"^PASS_RENDERER_SANDBOX count=[1-9][0-9]*\s*$", log, re.M):
            required.append("kernel sandbox evidence for live renderers")
        if not staged or app == "chrome":
            required.append("PASS_SCROLL_PIXELS")
        required += ["PASS_WEBGPU_MATRIX 65536", "PASS_WEBGPU_CANVAS"]
        renderer = r"^WEBGL_RENDERER .*ANGLE.*Venus" if staged else r"^GL_RENDERER\s*:.*ANGLE.*Venus"
    elif app == "wine":
        required += ["DXVK: 3.2.1", "PASS_DXGI_PRESENT", "PASS_QUAD_PIXELS"]
        renderer = r"^info:\s+Found device: .*Venus"
    elif app == "timeline":
        # init replays the session tail. Require one distinct set of results.
        times = set(re.findall(r"^PASS_TIMELINE n=200 submit_ns=(\d+) wait_ns=(\d+) "
                               r"total_ns=(\d+) p95_ns=(\d+)\s*$", log, re.M))
        if len(times) != 1:
            raise SystemExit("missing timeline samples")
        submit, wait, total, p95 = map(int, times.pop())
        if not (0 < submit <= total <= p95 and 0 < wait <= total):
            raise SystemExit("invalid timeline measurements")
        fences = set(re.findall(r"^PASS_FENCE n=200 wait_ns=(\d+) total_ns=(\d+) p95_ns=(\d+)\s*$",
                                log, re.M))
        ahead = set(re.findall(r"^PASS_WAIT_AHEAD n=200 early=(\d+) timeouts=(\d+) "
                               r"total_ns=(\d+) p95_ns=(\d+)\s*$", log, re.M))
        if len(fences) != 1 or len(ahead) != 1:
            raise SystemExit("missing or inconsistent wait measurements")
        wait, total, p95 = map(int, fences.pop())
        early, timeouts, wake, tail = map(int, ahead.pop())
        if not (0 < wait <= total <= p95 and 0 < early <= 200 and timeouts <= 200 and 0 < wake <= tail):
            raise SystemExit("invalid wait measurements")
        renderer = r"^pid=\d+ device=.*Venus"
    elif app == "share":
        required += ["PASS_SHARED_IMAGE_SYNC_FD dma-buf", "PASS_SHARED_IMAGE_SYNC_FD opaque-fd"]
        required.append("PASS_DISPLAY_TRANSFER frames=3 pixels=1465435")
        required += [f"PASS_DISPLAY_RING client={client} frames=6 pixels=2430225 reused=2"
                     for client in (17, 23)]
        if test_flips:
            flips = [line for line in log.splitlines() if line.startswith("PASS_VENUS_FLIP")]
            if flips != ["PASS_VENUS_FLIP frames=6 events=7 retired=6 cancel=0 restored=1",
                         "PASS_VENUS_FLIP frames=2 events=3 retired=2 cancel=1 restored=1"]:
                raise SystemExit("missing page flip or display handback")
        if require_opaque:
            required += ["PASS_OPAQUE_SEMAPHORE cycles=6", "PASS_SHARED_IMAGE_SYNC_FD optimal"]
        renderer = r"^pid=\d+ device=.*Venus"
    elif wayland:
        required += ["PASS_VENUS_WAYLAND_GUEST"]
        renderer = r"^\s*deviceName\s*=\s*.*Venus"
    else:
        required += ["PASS_VENUS_ZINK_GUEST"]
        renderer = r"^OpenGL renderer string: zink .*Venus"
    missing = [item for item in required if item not in log]
    if staged and app == "chrome" and not valid_timings(log):
        missing.append("on-time wheel sample with complete compositor timings")
    if require_core and not re.search(r"^PASS_WEBGPU_MATRIX 65536 [^\r\n]* level=core\s*$", log, re.M):
        missing.append("core WebGPU device with matrix readback")
    if queue_counts:
        if app == "chrome":
            match = re.search(r"^PASS_VENUS_SCROLL idle_buffers=(\d+) submits=(\d+) buffers=(\d+)\s*$",
                              log, re.M)
            if not match or not valid_counts(*map(int, match.groups())):
                missing.append("increased Venus command buffers during scroll")
        else:
            match = re.search(r"^PASS_VENUS_QUAD submits=(\d+) buffers=(\d+)\s*$", log, re.M)
            if not match or not valid_counts(0, *map(int, match.groups())):
                missing.append("Venus command buffers during DXVK presentation")
    match = re.search(renderer + r".*$", log, re.MULTILINE)
    if not match or gpu.lower() not in match[0].lower() or re.search(
            r"swiftshader|llvmpipe|lavapipe", match[0], re.IGNORECASE):
        missing.append(f"Venus renderer on {gpu}")
    if missing:
        raise SystemExit(f"{app} missing evidence: {', '.join(missing)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--kernel", required=True)
    parser.add_argument("--release", required=True)
    parser.add_argument("--rendernode", default="/dev/dri/renderD128")
    parser.add_argument("--test-output", action="store_true",
                        help="present live compositor images on the disposable VirtIO display")
    parser.add_argument("--idle-output", action="store_true",
                        help="start and restore a disabled virtual output without a guest console")
    parser.add_argument("--test-flips", action="store_true",
                        help="check DRM page flips in the disposable VirtIO display guest")
    parser.add_argument("--trace-fences", action="store_true",
                        help="measure QEMU compositor fence requests and replies for staged Chrome")
    parser.add_argument("--gpu", required=True, help="expected hardware name in the application renderer")
    parser.add_argument("--app", default="venuscheck",
                        choices=("venuscheck", "share", "timeline", "busy", "chrome", "wine", "shared", "shared-wine"))
    parser.add_argument("--close-first", choices=("chrome", "calc", "wine"),
                        help="first program to close during the shared window test (default chrome)")
    parser.add_argument("--quad", type=Path, help="precompiled quad.c executable for Wine")
    parser.add_argument("--wayland", action="store_true",
                        help="run native Venus clients, with Xwayland only for X11 group members")
    parser.add_argument("--virgl-xwayland", action="store_true",
                        help="use QEMU's additional VirGL capability for Xwayland only")
    parser.add_argument("--queue-counts", action="store_true",
                        help="trace accepted Venus command buffers for a single native Wayland client")
    parser.add_argument("--staged", action="store_true",
                        help="exercise the installed Chrome scroll image made by stage_scroll.py")
    parser.add_argument("--require-core", action="store_true",
                        help="fail unless the Chrome page gets a core WebGPU device")
    parser.add_argument("--require-opaque", action="store_true",
                        help="test reusable binary semaphores and optimal opaque Vulkan images")
    parser.add_argument("--probe", choices=("auto", "scalar"),
                        help="require four input traces with automatic or scalar readback")
    args = parser.parse_args()
    if args.idle_output and not args.test_output:
        parser.error("--idle-output requires --test-output")
    if args.test_output and (args.staged or not args.wayland or args.app not in ("chrome", "wine", "shared-wine")):
        parser.error("--test-output requires an unstaged Wayland Chrome or Wine session")
    if args.test_flips and not (args.app == "share" and args.wayland):
        parser.error("--test-flips requires --app share --wayland")
    if args.trace_fences and not (args.staged and args.app == "chrome" and args.wayland):
        parser.error("--trace-fences requires --staged --app chrome --wayland")
    if args.probe and args.app != "busy":
        parser.error("--probe requires --app busy")
    if args.require_opaque and args.app != "share":
        parser.error("--require-opaque requires --app share")
    if args.app == "busy" and not args.staged:
        parser.error("--app busy needs a staged image")
    if args.staged:
        if not args.wayland or args.app not in ("busy", "chrome", "shared", "shared-wine"):
            parser.error("--staged requires a native Wayland browser or shared group")
        if args.app == "chrome":
            args.queue_counts = True
        if args.app == "shared" and not args.close_first:
            args.close_first = "chrome"
    if args.queue_counts and (not args.wayland or args.app not in ("chrome", "wine")):
        parser.error("--queue-counts requires --wayland and --app chrome or wine")
    if args.require_core and args.app not in ("chrome", "shared", "shared-wine"):
        parser.error("--require-core requires a Chrome workload")
    if args.app in ("shared", "shared-wine") and not args.wayland:
        parser.error("the shared group check requires --wayland")
    if args.close_first:
        mixed = args.app == "shared" and args.close_first in ("chrome", "calc")
        native = args.app == "shared-wine" and args.staged and args.close_first in ("chrome", "wine")
        if not mixed and not native:
            parser.error("--close-first requires the matching shared group")
    if args.wayland and args.virgl_xwayland:
        parser.error("--wayland and --virgl-xwayland are mutually exclusive")
    if not args.gpu.strip() or (args.quad and args.app not in ("wine", "shared-wine")):
        parser.error("provide a GPU name and use --quad only for a Wine check")
    if args.wayland:
        server = "Wayland and Xwayland SHM" if args.app == "shared" else "native Wayland (pure Venus)"
    else:
        server = "Xwayland VirGL override" if args.virgl_xwayland else "Xwayland image default"
    print(f"Linux KVM comparison, {args.app}, display: {server}", flush=True)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp) / "root"
        root.mkdir()
        initrd = build(root, args)
        image = str(args.image.resolve()).replace(",", ",,")
        # The stock app catalog reserves 1344 MiB per app and 2048 MiB
        # for a group without Steam. Match those launch budgets here.
        memory = 2048 if args.app in ("shared", "shared-wine") else 1344
        cmd = ["qemu-system-x86_64", "-nodefaults", "-machine", "q35,accel=kvm",
               "-cpu", "host", "-m", str(memory), "-smp", "4", "-no-reboot",
               "-nic", "none", "-serial", "stdio", "-monitor", "none",
               "-display", f"egl-headless,gl=on,rendernode={args.rendernode}",
               "-device", "virtio-gpu-gl-pci,venus=on,blob=on,hostmem=512M",
               "-kernel", args.kernel, "-initrd", initrd,
               "-drive", f"if=none,id=app,file={image},format=raw,readonly=on",
               "-device", "virtio-blk-pci,drive=app",
               "-append", "console=ttyS0 loglevel=4 panic=-1"]
        if args.idle_output:
            cmd[-1] += " drm_kms_helper.fbdev_emulation=0"
        if args.trace_fences or args.test_flips or args.test_output:
            trace = Path(temp) / "gpu.log"
            events = Path(temp) / "events"
            if args.test_flips or args.test_output:
                events.write_text("virtio_gpu_cmd_res_create_blob\nvirtio_gpu_cmd_set_scanout_blob\n"
                                  "virtio_gpu_cmd_set_scanout\nvirtio_gpu_cmd_res_flush\n")
            else:
                events.write_text("virtio_gpu_cmd_ctx_create\nvirtio_gpu_cmd_ctx_submit\n"
                                  "virtio_gpu_fence_ctrl\nvirtio_gpu_fence_resp\n")
            cmd += ["-msg", "timestamp=on", "-D", str(trace), "-trace", f"events={events}"]
        try:
            result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
                                    errors="replace", timeout=75)
        except subprocess.TimeoutExpired as error:
            print((error.stdout or b"").decode(errors="replace"))
            raise SystemExit("guest timed out") from error
        print(result.stdout)
        result.check_returncode()
        verify(args.app, result.stdout, args.gpu, wayland=args.wayland, close_first=args.close_first,
               queue_counts=args.queue_counts, require_core=args.require_core, staged=args.staged,
               require_opaque=args.require_opaque, probe=args.probe, test_flips=args.test_flips)
        if args.trace_fences:
            with trace.open(errors="replace") as lines:
                samples = compositor_fences(lines)
            print(f"QEMU_FENCES count={len(samples)} min_us={min(samples)} "
                  f"median_us={median(samples):g} max_us={max(samples)}")
        if args.test_flips:
            with trace.open(errors="replace") as lines:
                check_flip_trace(lines)
            print("PASS_VIRTIO_SCANOUT blob_flips=8 handbacks=2")
        if args.test_output:
            with trace.open(errors="replace") as lines:
                frames = check_live_output(result.stdout, lines, args.app, args.idle_output)
            print(f"PASS_LIVE_OUTPUT blob_flips={frames} handbacks=1")
        print(f"PASS {args.app} Linux KVM comparison ({server})")


if __name__ == "__main__":
    main()
