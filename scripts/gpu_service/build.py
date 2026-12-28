#!/usr/bin/env python3
"""Build CranOS's on-demand Linux GPU-service micro-VM ext4 image from installed Arch packages.

Bundles only the minimal userspace, NVIDIA kernel modules + GSP firmware for the selected kernel
release, NVIDIA Vulkan/NVENC shared libraries, libvirglrenderer + virgl_render_server, and the
per-client isolated `cranos_gpu_service` Venus supervisor daemon.
"""
import argparse
import hashlib
from http.client import HTTPException
import io
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent

KERNEL_MODULES = (
    "wmi",
    "video",
    "cec",
    "drm_display_helper",
    "ttm",
    "drm_ttm_helper",
    "nvidia",
    "nvidia-modeset",
    "nvidia-uvm",
    "nvidia-drm",
)

NVIDIA_LIB_PREFIXES = (
    "libGLX_nvidia.so",
    "libEGL_nvidia.so",
    "libGLESv1_CM_nvidia.so",
    "libGLESv2_nvidia.so",
    "libnvcuvid.so",
    "libnvidia-egl-",
    "libnvidia-wayland-client.so",
    "libnvidia-glcore.so",
    "libnvidia-eglcore.so",
    "libnvidia-glsi.so",
    "libnvidia-glvkspirv.so",
    "libnvidia-gpucomp.so",
    "libnvidia-tls.so",
    "libnvidia-allocator.so",
    "libnvidia-encode.so",
    "libcuda.so",
    "libnvidia-ml.so",
    "libnvidia-ptxjitcompiler.so",
    "libnvidia-nvvm.so",
    "libnvidia-rtcore.so",
    "libnvidia-present.so",
    "libnvidia-cfg.so",
    "libnvidia-sandboxutils.so",
)


# Pin the library and its render server together. The upstream queue fix
# postdates 1.3.0. Remove the backport when updating to a release with !1742.
VIRGL_TAG = "virglrenderer-1.3.0"
VIRGL_SOURCE = f"virglrenderer-{VIRGL_TAG}"
VIRGL_URL = f"https://gitlab.freedesktop.org/virgl/virglrenderer/-/archive/{VIRGL_TAG}/{VIRGL_SOURCE}.tar.gz"
VIRGL_SHA256 = "56170f8caa1bb642a2624b649e3bcca095ec2834814e5c308efc8a85a709e4ce"
# Gentoo mirrors the same tar stream. Recompressing it with GNU gzip -n -6
# reproduces VIRGL_SHA256. The mirror directory depends on the filename.
VIRGL_MIRROR = f"https://distfiles.gentoo.org/distfiles/bb/{VIRGL_SOURCE}.tar.bz2"
VIRGL_MIRROR_SHA256 = "a3486ff05c01d6a091176128d569138b01a36f173d56fd3195f1f24e4551be87"
QUEUE_SHA256 = "287d392c5058e57ff7a0cefbba1a54eb5c4b35e985d10d868dbd9b713d72f1df"


def verified_virgl(data: bytes, *expected: str) -> bytes:
    if hashlib.sha256(data).hexdigest() not in expected:
        raise ValueError(f"Unexpected SHA-256 for {VIRGL_TAG}")
    return data


def download_virgl() -> bytes:
    try:
        with urlopen(VIRGL_URL, timeout=20) as response:
            return verified_virgl(response.read(4 << 20), VIRGL_SHA256)
    except (OSError, HTTPException, ValueError) as exc:
        print(f"GitLab download failed ({exc}). Trying the Gentoo mirror.", flush=True)
    with urlopen(VIRGL_MIRROR, timeout=20) as response:
        return verified_virgl(response.read(4 << 20), VIRGL_MIRROR_SHA256)


def prepare_virgl(build_dir: Path, archive: Path | None) -> Path:
    if archive is None:
        data = download_virgl()
    else:
        data = verified_virgl(archive.read_bytes(), VIRGL_SHA256, VIRGL_MIRROR_SHA256)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
        tar.extractall(build_dir, filter="data")
    src = build_dir / VIRGL_SOURCE
    for change in ("virgl-queue-fences.patch", "virgl-ready-instance.patch", "virgl-ready-device.patch",
                   "virgl-ready-contexts.patch", "virgl-end-thread.patch"):
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", HERE / change], cwd=src, check=True)
    if hashlib.sha256((src / "src/venus/vkr_queue.c").read_bytes()).hexdigest() != QUEUE_SHA256:
        raise ValueError("Unexpected virglrenderer queue implementation after patch")
    return src


def build_virgl(build_dir: Path, archive: Path | None) -> Path:
    src = prepare_virgl(build_dir, archive)
    build = build_dir / "virgl-build"
    dest = build_dir / "virgl-install"
    subprocess.run(["meson", "setup", build, src, "--prefix=/usr", "--libdir=lib",
                    "--libexecdir=lib", "--buildtype=release", "--wrap-mode=nodownload",
                    "-Dvenus=true", "-Drender-server-worker=process", "-Dplatforms=egl",
                    "-Dtests=false", "-Dunstable-apis=true"], check=True)
    subprocess.run(["meson", "install", "-C", build, "--destdir", dest.resolve()], check=True)
    return dest / "usr"


class NvidiaImage:
    def __init__(self, root: Path):
        self.root = root

    def put(self, src: Path, dst: str | None = None):
        src = Path(src)
        target = self.root / str(dst or src).lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(src, target)
            target.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)

    def put_symlink(self, link_rel: str, target_name: str):
        link = self.root / link_rel.lstrip("/")
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target_name)

    def binary(self, src: Path, dst: str | None = None, *, lib_dir: Path | None = None):
        src = Path(src)
        self.put(src, dst)
        env = {"PATH": "/usr/bin", "LC_ALL": "C"}
        if lib_dir:
            env["LD_LIBRARY_PATH"] = str(lib_dir.resolve())
        report = subprocess.check_output(
            ["ldd", str(src)],
            text=True,
            env=env,
        )
        if "not found" in report:
            raise RuntimeError(report)
        for dep in re.findall(r"(/[^\s()]+) \(0x", report):
            dep_path = Path(dep)
            self.put(dep_path, "usr/lib/" + dep_path.name)

    def module(self, release: str, name: str):
        path = subprocess.check_output(
            ["modinfo", "-k", release, "-F", "filename", name],
            text=True,
        ).strip()
        if not path or path == "(builtin)":
            return
        dst = self.root / "modules" / f"{name}.ko"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if path.endswith(".zst"):
            subprocess.run(["zstd", "-dq", path, "-o", str(dst)], check=True)
        else:
            shutil.copyfile(path, dst)

    def build_kernel_module(self, build_dir: Path, release: str, name: str, headers: tuple[str, ...] = ()):
        kbuild = Path("/lib/modules") / release / "build"
        if not kbuild.is_dir():
            raise RuntimeError(
                f"missing kernel headers directory required for {name}.ko: {kbuild}"
            )
        mod_dir = (build_dir / name).resolve()
        mod_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(HERE / f"{name}.c", mod_dir / f"{name}.c")
        for hdr in headers:
            shutil.copyfile(HERE / hdr, mod_dir / hdr)
        (mod_dir / "Makefile").write_text(f"obj-m += {name}.o\n")
        subprocess.run(
            ["make", "-s", "-C", str(kbuild), f"M={mod_dir}", "modules"],
            check=True,
        )
        self.put(mod_dir / f"{name}.ko", f"modules/{name}.ko")

    def driver(self, build_dir: Path, release: str):
        """Install the same headless driver stack in either kind of GPU owner."""
        for mod in KERNEL_MODULES:
            self.module(release, mod)
        self.build_kernel_module(build_dir, release, "acpi_video_headless")

        version = subprocess.check_output(
            ["modinfo", "-k", release, "-F", "version", "nvidia"], text=True
        ).strip()
        if not re.fullmatch(r"\d+(?:\.\d+)+", version):
            raise ValueError("missing NVIDIA kernel driver version")
        firmware = Path("/usr/lib/firmware/nvidia") / version
        if not any(firmware.glob("gsp_*.bin")):
            raise ValueError(f"missing NVIDIA GSP firmware for driver {version}")
        for fw in firmware.glob("*.bin"):
            self.put(fw)

        # The Vulkan loader opens GLX and EGL at runtime. ldd cannot find these dependencies.
        self.put(Path("/usr/share/vulkan/icd.d/nvidia_icd.json"))
        self.put(Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json"))
        self.binary(Path("/usr/lib/libEGL.so.1"))
        self.binary(Path("/usr/lib/libvulkan.so.1"))
        for name in ("libGLX_nvidia.so.0", "libEGL_nvidia.so.0", "libcuda.so.1", "libnvidia-encode.so.1"):
            path = Path("/usr/lib") / name
            if not path.is_file() or not path.resolve().name.endswith("." + version):
                raise ValueError(f"{path} does not match NVIDIA kernel driver {version}")

        usr_lib = Path("/usr/lib")
        for prefix in NVIDIA_LIB_PREFIXES:
            for candidate in sorted(usr_lib.glob(prefix + "*")):
                if candidate.is_symlink():
                    target = candidate.resolve()
                    if target.is_file():
                        self.binary(target, "usr/lib/" + target.name)
                        self.put_symlink("usr/lib/" + candidate.name, target.name)
                elif candidate.is_file():
                    self.binary(candidate, "usr/lib/" + candidate.name)

    def nvenc_worker(self, build_dir: Path, worker: Path | None = None):
        if worker is None:
            worker = build_dir / "cranos_nvenc_worker"
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror",
                            HERE / "cranos_nvenc_worker.c", "-o", worker, "-ldl"], check=True)
        self.binary(worker, "usr/bin/cranos_nvenc_worker")


class ServiceImage(NvidiaImage):
    def build_daemon(self, build_dir: Path, prefix: Path | None = None) -> Path:
        daemon = build_dir / "cranos_gpu_service"
        if prefix:
            cflags = ["-I", str(prefix / "include")]
            libs = ["-L", str(prefix / "lib"), "-lvirglrenderer"]
        else:
            cflags = subprocess.check_output(["pkg-config", "--cflags", "virglrenderer"], text=True).split()
            libs = subprocess.check_output(["pkg-config", "--libs", "virglrenderer"], text=True).split()
        drm_cflags = subprocess.check_output(["pkg-config", "--cflags", "libdrm"], text=True).split()
        drm_libs = subprocess.check_output(["pkg-config", "--libs", "libdrm"], text=True).split()
        subprocess.run(
            [
                "cc",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                *cflags,
                *drm_cflags,
                str(HERE / "cranos_gpu_service.c"),
                "-o",
                str(daemon),
                *libs, *drm_libs, "-lvulkan", "-ldl",
            ],
            check=True,
        )
        return daemon

    def build_display_owner(self, build_dir: Path) -> Path:
        exe = build_dir / "cranos_display_owner"
        drm = subprocess.check_output(["pkg-config", "--cflags", "--libs", "libdrm"], text=True).split()
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror",
                        HERE / "cranos_display_owner.c", *drm, "-o", exe], check=True)
        return exe

    def build_compute_worker(self, build_dir: Path, *, driver_source: Path | None = None) -> Path:
        exe = build_dir / "cranos_compute_worker"
        cmd = ["cc", "-O2", "-Wall", "-Wextra", "-Werror"]
        if driver_source is not None:
            cmd += [
                "-DCRANOS_COMPUTE_NVIDIA",
                "-Wno-missing-field-initializers",
                f"-I{driver_source / 'src/common/sdk/nvidia/inc'}",
                f"-I{driver_source / 'kernel-open/common/inc'}",
                f"-I{driver_source / 'src/nvidia/arch/nvalloc/unix/include'}",
            ]
        cmd += [str(HERE / "cranos_compute_worker.c"), "-o", str(exe)]
        subprocess.run(cmd, check=True)
        return exe

    def install_renderer(self, build_dir: Path, *, archive: Path | None = None,
                         system: bool = False):
        prefix = None if system else build_virgl(build_dir, archive)
        lib = prefix / "lib" if prefix else Path("/usr/lib")
        # Stage the matching pair before collecting any host dependencies.
        self.binary(lib / "libvirglrenderer.so.1", "usr/lib/libvirglrenderer.so.1")
        if prefix:
            self.put(build_dir / VIRGL_SOURCE / "COPYING", "usr/share/licenses/virglrenderer/COPYING")
            self.binary(lib / "virgl_render_server", "usr/lib/virgl_render_server", lib_dir=lib)
        else:
            servers = [Path("/usr/lib/virgl_render_server"), Path("/usr/libexec/virgl_render_server")]
            if not any(path.is_file() for path in servers):
                raise FileNotFoundError("the GPU service requires virgl_render_server")
            for path in servers:
                if path.is_file():
                    self.binary(path)
        daemon = self.build_daemon(build_dir, prefix)
        self.binary(daemon, "usr/bin/cranos_gpu_service", lib_dir=lib)

    def populate(self, build_dir: Path, release: str, *, archive: Path | None = None,
                 system: bool = False, driver_source: Path | None = None):
        self.install_renderer(build_dir, archive=archive, system=system)
        # Minimal base shell utilities + init script.
        for prog in ("bash", "awk", "cat", "chmod", "grep", "insmod", "ln", "ls", "mkdir", "mknod", "mount", "rmmod", "sleep"):
            self.binary(Path("/usr/bin") / prog)
        self.put(Path("/usr/bin/bash"), "usr/bin/sh")
        self.put(HERE / "init.sh", "init.sh")
        (self.root / "init.sh").chmod(0o755)
        self.put_symlink("run_builder.sh", "init.sh")
        for d in ("proc", "sys", "dev", "tmp", "run", "etc"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.put_symlink("lib64", "usr/lib")
        self.put_symlink("lib", "usr/lib")
        self.put_symlink("bin", "usr/bin")

        self.module(release, "virtio_mmio")
        self.driver(build_dir, release)
        self.build_kernel_module(build_dir, release, "cranos_pfnmap", ("cranos_pfnmap_uapi.h",))
        self.binary(self.build_display_owner(build_dir), "usr/bin/cranos_display_owner")
        display = build_dir / "cranos_display_worker"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror",
                        HERE / "cranos_display_worker.c", "-lvulkan", "-o", display], check=True)
        self.binary(display, "usr/bin/cranos_display_worker")
        if driver_source is None:
            version = subprocess.check_output(
                ["modinfo", "-k", release, "-F", "version", "nvidia"], text=True
            ).strip()
            candidate = Path(f"/usr/src/nvidia-{version}")
            if candidate.is_dir():
                driver_source = candidate
        if driver_source is not None:
            self.binary(self.build_compute_worker(build_dir, driver_source=driver_source),
                        "usr/bin/cranos_compute_worker")
        if Path("/usr/include/ffnvcodec/nvEncodeAPI.h").is_file():
            self.nvenc_worker(build_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-release", required=True, help="target guest kernel release (e.g. 6.18.65-1-lts)")
    parser.add_argument("--out", required=True, type=Path, help="new output ext4 image path (must not exist)")
    parser.add_argument("--check-console", action="store_true",
                        help="check the render device's KMS return target at startup without a modeset")
    parser.add_argument("--driver-source", type=Path,
                        help="NVIDIA open-gpu-kernel-modules source directory for cranos_compute_worker")
    renderer = parser.add_mutually_exclusive_group()
    renderer.add_argument("--virgl-archive", type=Path, help=f"pinned {VIRGL_TAG} archive (.tar.gz or .tar.bz2)")
    renderer.add_argument("--system-virgl", action="store_true",
                          help="use the host renderer and server without the pinned queue fix")
    args = parser.parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("build on the x86-64 Linux host with NVIDIA packages installed")
    if args.out.exists():
        parser.error("output image already exists")

    with tempfile.TemporaryDirectory(dir=args.out.parent) as td:
        tmp = Path(td)
        tree = tmp / "tree"
        tree.mkdir()
        os.umask(0o022)  # The workers of the service are other users. They read the image too.
        img = ServiceImage(tree)
        img.populate(tmp, args.kernel_release, archive=args.virgl_archive, system=args.system_virgl,
                     driver_source=args.driver_source)
        if args.check_console:
            (tree / "etc/cranos-check-console").touch()

        total_bytes = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file() and not p.is_symlink())
        img_bytes = ((total_bytes + max(96 << 20, total_bytes // 5) + (1 << 20) - 1) >> 20) << 20
        staged = tmp / "gpu-service.img"
        with staged.open("xb") as f:
            f.truncate(img_bytes)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", str(tree), str(staged)], check=True)
        staged.rename(args.out)
        print(f"Wrote {args.out} ({img_bytes >> 20} MiB) for kernel {args.kernel_release}")


if __name__ == "__main__":
    main()
