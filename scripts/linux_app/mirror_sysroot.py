#!/usr/bin/env python3
"""Stage official Arch Linux packages directly from mirrors into an isolated sysroot.

Provides the mirror-to-sysroot pipeline shared by CranOS image builders so container images
can be built from Arch repositories without an installed host Arch system:
- Fetches repository sync databases (`<repo>.db`) from configured HTTPS/HTTP/`file://` mirrors.
- Resolves transitive runtime dependencies (including virtual `%PROVIDES%` and version constraints).
- Verifies every package archive's `%SHA256SUM%` (and optional GnuPG signature via `--gpg-dir`).
- Extracts verified packages safely into an isolated sysroot (enforcing path/symlink boundaries,
  stripping setuid/setgid bits, skipping docs/man/headers) and populates `var/lib/pacman/local`
  so both `arch_pkg.py` and `pacman --root` read the sysroot identically.
"""
import argparse
import base64
import hashlib
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import NamedTuple
from urllib.error import URLError
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

DEFAULT_MIRRORS = (
    "https://geo.mirror.pkgbuild.com/$repo/os/$arch",
    "https://mirror.rackspace.com/archlinux/$repo/os/$arch",
)
DEFAULT_REPOS = ("core", "extra")
DEFAULT_ARCH = "x86_64"
ALLOWED_SCHEMES = ("https", "http", "file")
SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

# Matches pkgbuilder.sh's NoExtract rules so mirror-staged sysroots stay minimal and clean.
NO_EXTRACT_PREFIXES = (
    "usr/share/man/",
    "usr/share/doc/",
    "usr/share/gtk-doc/",
    "usr/share/info/",
    "usr/include/",
)

# Host-only system packages that add bloat or are provided by CranOS's guest init/kernel.
SKIP_DEP_PACKAGES = frozenset({
    "filesystem",
    "linux",
    "linux-lts",
    "linux-zen",
    "linux-firmware",
    "mkinitcpio",
    "systemd",
    "systemd-sysvcompat",
    "pacman",
    "base",
})

METADATA_DOTFILES = frozenset({
    ".PKGINFO",
    ".MTREE",
    ".BUILDINFO",
    ".INSTALL",
    ".CHANGELOG",
})


class MirrorSysrootError(RuntimeError):
    """Raised when mirror download, verification, resolution, or extraction fails."""


class RepoPackage(NamedTuple):
    repo: str
    name: str
    version: str
    filename: str
    sha256: str
    csize: int
    isize: int
    arch: str
    depends: tuple[str, ...]
    provides: tuple[str, ...]
    pgpsig: str
    raw_desc: str


def strip_dep_constraint(dep: str) -> str:
    return re.split(r"[<>=:]", dep.strip(), maxsplit=1)[0].strip()


def parse_mirrorlist(text: str) -> list[str]:
    """Parse `Server = <url>` entries from a pacman mirrorlist file."""
    mirrors: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        if key.strip().lower() == "server":
            url = val.strip()
            if url:
                mirrors.append(url)
    return mirrors


def expand_mirror_url(template: str, repo: str, arch: str = DEFAULT_ARCH) -> str:
    """Expand `$repo` and `$arch` in a mirror URL or local path template."""
    if not REPO_NAME_RE.fullmatch(repo):
        raise MirrorSysrootError(f"invalid repository name: {repo!r}")
    if not REPO_NAME_RE.fullmatch(arch):
        raise MirrorSysrootError(f"invalid architecture: {arch!r}")
    raw = template.strip()
    if not raw:
        raise MirrorSysrootError("empty mirror URL")
    expanded = raw.replace("$repo", repo).replace("$arch", arch).rstrip("/")
    parsed = urlsplit(expanded)
    if not parsed.scheme:
        # Treat bare filesystem paths as file:// mirrors.
        return Path(expanded).resolve().as_uri().rstrip("/")
    if parsed.scheme not in ALLOWED_SCHEMES:
        raise MirrorSysrootError(f"unsupported mirror URL scheme {parsed.scheme!r}: {expanded}")
    return expanded


def safe_archive_filename(filename: str) -> str:
    """Validate a package `%FILENAME%` so a hostile mirror DB cannot escape cache or URL paths."""
    if not filename or "\x00" in filename or "/" in filename or "\\" in filename:
        raise MirrorSysrootError(f"unsafe package filename in repository database: {filename!r}")
    if filename in (".", "..") or filename.startswith("."):
        raise MirrorSysrootError(f"unsafe package filename in repository database: {filename!r}")
    return filename


def parse_pacman_desc(text: str) -> dict[str, list[str]]:
    """Parse pacman's `%KEY%\\nvalue...` database format (used for both sync and local DBs)."""
    fields: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            current = None
            continue
        if len(line) >= 3 and line.startswith("%") and line.endswith("%"):
            current = line[1:-1]
            fields.setdefault(current, [])
            continue
        if current is not None:
            fields[current].append(line)
    return fields


def _decompress_zstd_bytes(data: bytes) -> bytes:
    try:
        from compression import zstd as std_zstd  # type: ignore[import-not-found]
        return std_zstd.decompress(data)
    except ImportError:
        pass
    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        raise MirrorSysrootError("cannot decompress .zst archive: install zstd or Python 3.14+")
    proc = subprocess.run([zstd_bin, "-dc"], input=data, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise MirrorSysrootError(f"zstd decompression failed: {err}")
    return proc.stdout


def _tar_bytes_for_archive(data: bytes) -> io.BytesIO:
    if data.startswith(ZSTD_MAGIC):
        return io.BytesIO(_decompress_zstd_bytes(data))
    return io.BytesIO(data)


def load_repo_db(db_bytes: bytes, repo: str) -> dict[str, RepoPackage]:
    """Parse a pacman `<repo>.db` tar archive into a map of package name -> RepoPackage."""
    packages: dict[str, RepoPackage] = {}
    stream = _tar_bytes_for_archive(db_bytes)
    try:
        with tarfile.open(fileobj=stream, mode="r:*") as tar:
            for member in tar.getmembers():
                if not member.isfile():
                    continue
                norm = member.name.lstrip("./")
                if not (norm.endswith("/desc") and norm.count("/") == 1):
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                raw_desc = extracted.read().decode("utf-8", errors="replace")
                fields = parse_pacman_desc(raw_desc)
                name = (fields.get("NAME") or [""])[0]
                version = (fields.get("VERSION") or [""])[0]
                filename = (fields.get("FILENAME") or [""])[0]
                sha256 = (fields.get("SHA256SUM") or [""])[0].lower()
                if not name or not version or not filename:
                    continue
                safe_archive_filename(filename)
                try:
                    csize = int((fields.get("CSIZE") or ["0"])[0])
                    isize = int((fields.get("ISIZE") or ["0"])[0])
                except ValueError:
                    csize, isize = 0, 0
                arch = (fields.get("ARCH") or ["any"])[0]
                depends = tuple(fields.get("DEPENDS") or ())
                provides = tuple(fields.get("PROVIDES") or ())
                pgpsig = "".join(fields.get("PGPSIG") or ())
                packages[name] = RepoPackage(
                    repo=repo,
                    name=name,
                    version=version,
                    filename=filename,
                    sha256=sha256,
                    csize=csize,
                    isize=isize,
                    arch=arch,
                    depends=depends,
                    provides=provides,
                    pgpsig=pgpsig,
                    raw_desc=raw_desc,
                )
    except (tarfile.TarError, EOFError, OSError) as err:
        raise MirrorSysrootError(f"invalid repository database for {repo}: {err}") from err
    return packages


def _fetch_url_bytes(url: str, *, timeout: float = 30.0) -> bytes:
    parsed = urlsplit(url)
    if parsed.scheme == "file":
        local_path = Path(unquote(parsed.path))
        try:
            return local_path.read_bytes()
        except OSError as err:
            raise MirrorSysrootError(f"failed to read {local_path}: {err}") from err
    if parsed.scheme not in ("http", "https"):
        raise MirrorSysrootError(f"unsupported URL scheme: {url}")
    try:
        with urlopen(url, timeout=timeout) as resp:
            return resp.read()
    except (URLError, OSError) as err:
        raise MirrorSysrootError(f"failed to download {url}: {err}") from err


def _stream_url_to_file(url: str, dst: Path, *, timeout: float = 60.0) -> str:
    """Download `url` to `dst` while computing and returning its lowercase SHA-256 hex digest."""
    parsed = urlsplit(url)
    hasher = hashlib.sha256()
    if parsed.scheme == "file":
        src = Path(unquote(parsed.path))
        try:
            with src.open("rb") as fin, dst.open("wb") as fout:
                while chunk := fin.read(1 << 20):
                    hasher.update(chunk)
                    fout.write(chunk)
        except OSError as err:
            raise MirrorSysrootError(f"failed to copy {src}: {err}") from err
        return hasher.hexdigest()
    if parsed.scheme not in ("http", "https"):
        raise MirrorSysrootError(f"unsupported URL scheme: {url}")
    try:
        with urlopen(url, timeout=timeout) as resp, dst.open("wb") as fout:
            while chunk := resp.read(1 << 20):
                hasher.update(chunk)
                fout.write(chunk)
    except (URLError, OSError) as err:
        raise MirrorSysrootError(f"failed to download {url}: {err}") from err
    return hasher.hexdigest()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            hasher.update(chunk)
    return hasher.hexdigest()


def fetch_sync_databases(
    mirrors: list[str] | tuple[str, ...],
    *,
    repos: list[str] | tuple[str, ...] = DEFAULT_REPOS,
    arch: str = DEFAULT_ARCH,
    timeout: float = 30.0,
) -> dict[str, dict[str, RepoPackage]]:
    """Download and parse `<repo>.db` for each repository from the first working mirror."""
    if not mirrors:
        raise MirrorSysrootError("at least one mirror is required")
    databases: dict[str, dict[str, RepoPackage]] = {}
    for repo in repos:
        last_err: Exception | None = None
        for tmpl in mirrors:
            base = expand_mirror_url(tmpl, repo, arch)
            url = f"{base}/{repo}.db"
            try:
                raw = _fetch_url_bytes(url, timeout=timeout)
                databases[repo] = load_repo_db(raw, repo)
                last_err = None
                break
            except MirrorSysrootError as err:
                last_err = err
        if last_err is not None:
            raise MirrorSysrootError(f"could not load sync database for repo {repo!r}: {last_err}") from last_err
    return databases


def resolve_closure(
    requested: list[str] | tuple[str, ...],
    repo_dbs: dict[str, dict[str, RepoPackage]],
    *,
    include_deps: bool = True,
    skip_packages: frozenset[str] | set[str] = SKIP_DEP_PACKAGES,
) -> list[RepoPackage]:
    """Compute transitive dependency closure across synced repos in deterministic BFS order."""
    if not requested:
        raise MirrorSysrootError("no packages requested")
    by_name: dict[str, RepoPackage] = {}
    provides_map: dict[str, list[str]] = {}
    for pkgs in repo_dbs.values():
        for name, pkg in pkgs.items():
            # First repository in order takes precedence, matching pacman.
            if name not in by_name:
                by_name[name] = pkg
            for raw_prov in pkg.provides:
                prov = strip_dep_constraint(raw_prov)
                if prov:
                    providers = provides_map.setdefault(prov, [])
                    if name not in providers:
                        providers.append(name)
    for providers in provides_map.values():
        providers.sort()

    def lookup(dep_name: str, *, required: bool) -> list[str]:
        if dep_name in by_name:
            return [dep_name]
        if dep_name in provides_map:
            # Prefer a non-skipped provider deterministically.
            candidates = [p for p in provides_map[dep_name] if p not in skip_packages]
            if candidates:
                return [candidates[0]]
            return []
        if dep_name in skip_packages:
            return []
        if dep_name.endswith(".so"):
            # Soname dependencies without explicit provider entries are satisfied by linked packages.
            return []
        if required:
            raise MirrorSysrootError(f"package or dependency not found in configured mirrors: {dep_name}")
        return []

    queue: list[str] = []
    for req in requested:
        clean = strip_dep_constraint(req)
        resolved = lookup(clean, required=True)
        if not resolved:
            raise MirrorSysrootError(f"requested package not available in configured mirrors: {req}")
        queue.extend(resolved)

    ordered: list[RepoPackage] = []
    seen: set[str] = set()
    requested_names = set(queue)
    while queue:
        name = queue.pop(0)
        if name in seen:
            continue
        if name in skip_packages and name not in requested_names:
            continue
        pkg = by_name.get(name)
        if pkg is None:
            continue
        seen.add(name)
        ordered.append(pkg)
        if not include_deps:
            continue
        for raw_dep in pkg.depends:
            dep_name = strip_dep_constraint(raw_dep)
            if not dep_name or dep_name in seen or dep_name in skip_packages:
                continue
            for provider in lookup(dep_name, required=True):
                if provider not in seen and provider not in skip_packages:
                    queue.append(provider)
    return ordered


def _verify_pgp_signature(pkg_path: Path, sig_bytes: bytes, gpg_dir: Path) -> None:
    gpg_bin = shutil.which("gpg")
    if gpg_bin is None:
        raise MirrorSysrootError("PGP verification requested (--verify-sig) but gpg is not installed")
    if not gpg_dir.is_dir():
        raise MirrorSysrootError(f"missing GnuPG directory: {gpg_dir}")
    with tempfile.NamedTemporaryFile(prefix="cranos-sig-", suffix=".sig", delete=False) as tmp:
        tmp.write(sig_bytes)
        sig_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [gpg_bin, "--homedir", str(gpg_dir), "--batch", "--status-fd", "1",
             "--verify", str(sig_path), str(pkg_path)],
            capture_output=True,
            text=True,
        )
    finally:
        sig_path.unlink(missing_ok=True)
    status = proc.stdout
    has_valid = "[GNUPG:] VALIDSIG " in status
    has_trust = "[GNUPG:] TRUST_FULLY" in status or "[GNUPG:] TRUST_ULTIMATE" in status
    if proc.returncode != 0 or not has_valid or not has_trust:
        detail = (proc.stderr or status).strip().splitlines()
        msg = detail[-1] if detail else "invalid or untrusted PGP signature"
        raise MirrorSysrootError(f"signature verification failed for {pkg_path.name}: {msg}")


def fetch_verified_package(
    pkg: RepoPackage,
    mirrors: list[str] | tuple[str, ...],
    *,
    arch: str = DEFAULT_ARCH,
    cache_dir: Path,
    verify_sig: bool = False,
    gpg_dir: Path | None = None,
    timeout: float = 60.0,
) -> Path:
    """Fetch `pkg` into `cache_dir` (or validate cached copy), verifying SHA-256 and optional PGP sig."""
    fname = safe_archive_filename(pkg.filename)
    if not SHA256_HEX_RE.fullmatch(pkg.sha256):
        raise MirrorSysrootError(f"missing or malformed SHA256SUM for {pkg.name} ({fname})")
    expected_sha = pkg.sha256.lower()
    if verify_sig and gpg_dir is None:
        raise MirrorSysrootError("--verify-sig requires --gpg-dir")

    cache_dir.mkdir(parents=True, exist_ok=True)
    final_path = cache_dir / fname

    def _obtain_sig(base_url: str | None) -> bytes:
        if pkg.pgpsig:
            try:
                return base64.b64decode(pkg.pgpsig, validate=True)
            except ValueError as err:
                raise MirrorSysrootError(f"malformed %PGPSIG% for {pkg.name}: {err}") from err
        if base_url is not None:
            try:
                return _fetch_url_bytes(f"{base_url}/{fname}.sig", timeout=timeout)
            except MirrorSysrootError as err:
                raise MirrorSysrootError(f"missing detached signature {fname}.sig for {pkg.name}: {err}") from err
        for tmpl in mirrors:
            base = expand_mirror_url(tmpl, pkg.repo, arch)
            try:
                return _fetch_url_bytes(f"{base}/{fname}.sig", timeout=timeout)
            except MirrorSysrootError:
                continue
        raise MirrorSysrootError(f"missing detached signature {fname}.sig for {pkg.name}")

    if final_path.is_file():
        cached_sha = _sha256_file(final_path)
        if cached_sha == expected_sha:
            if verify_sig:
                _verify_pgp_signature(final_path, _obtain_sig(None), gpg_dir)  # type: ignore[arg-type]
            return final_path
        # Cached file does not match database hash; discard and re-fetch cleanly.
        final_path.unlink(missing_ok=True)

    last_err: Exception | None = None
    for tmpl in mirrors:
        base = expand_mirror_url(tmpl, pkg.repo, arch)
        url = f"{base}/{fname}"
        fd, part_str = tempfile.mkstemp(prefix=".cranos-pkg-", suffix=".part", dir=cache_dir)
        os.close(fd)
        part_path = Path(part_str)
        try:
            actual_sha = _stream_url_to_file(url, part_path, timeout=timeout)
            if actual_sha != expected_sha:
                raise MirrorSysrootError(
                    f"SHA-256 mismatch for {pkg.name} ({fname}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )
            if verify_sig:
                _verify_pgp_signature(part_path, _obtain_sig(base), gpg_dir)  # type: ignore[arg-type]
            part_path.replace(final_path)
            return final_path
        except MirrorSysrootError as err:
            part_path.unlink(missing_ok=True)
            last_err = err
        except Exception as err:
            part_path.unlink(missing_ok=True)
            last_err = MirrorSysrootError(f"failed staging {pkg.name}: {err}")
    raise MirrorSysrootError(f"failed to fetch verified package {pkg.name}: {last_err}")


def _sanitize_member_relpath(raw_name: str) -> str | None:
    """Validate and normalize a tar member path inside a sysroot; returns None for root '.'."""
    if "\x00" in raw_name:
        raise MirrorSysrootError(f"NUL byte in package member path: {raw_name!r}")
    name = raw_name
    while name.startswith("./"):
        name = name[2:]
    if name in ("", "."):
        return None
    if name.startswith("/"):
        raise MirrorSysrootError(f"absolute path in package archive: {raw_name!r}")
    parts = [p for p in name.split("/") if p and p != "."]
    if not parts:
        return None
    if any(p == ".." for p in parts):
        raise MirrorSysrootError(f"path traversal in package archive: {raw_name!r}")
    return "/".join(parts)


def _check_symlink_in_root(rel_path: str, link_target: str) -> None:
    if "\x00" in link_target:
        raise MirrorSysrootError(f"NUL byte in symlink target for {rel_path!r}")
    if link_target.startswith("/"):
        norm = os.path.normpath(link_target)
    else:
        norm = os.path.normpath(os.path.join("/" + os.path.dirname(rel_path), link_target))
    if not norm.startswith("/") or ".." in Path(norm).parts:
        raise MirrorSysrootError(f"symlink escapes sysroot: {rel_path!r} -> {link_target!r}")


def _ensure_safe_parent(dst: Path, sysroot_resolved: Path) -> None:
    parent = dst.parent
    if parent.is_symlink():
        resolved = parent.resolve()
        if not resolved.is_relative_to(sysroot_resolved):
            raise MirrorSysrootError(f"package entry escapes sysroot via symlink parent: {dst}")
        resolved.mkdir(parents=True, exist_ok=True)
        return
    parent.mkdir(parents=True, exist_ok=True)
    if not parent.resolve().is_relative_to(sysroot_resolved):
        raise MirrorSysrootError(f"package entry escapes sysroot via symlink parent: {dst}")


def _write_local_db_entry(sysroot: Path, pkg: RepoPackage, installed_entries: list[str]) -> None:
    local_root = sysroot / "var/lib/pacman/local"
    local_root.mkdir(parents=True, exist_ok=True)
    db_ver = local_root / "ALPM_DB_VERSION"
    if not db_ver.exists():
        db_ver.write_text("9\n", encoding="utf-8")
    entry_dir = local_root / f"{pkg.name}-{pkg.version}"
    entry_dir.mkdir(parents=True, exist_ok=True)

    desc_blocks = [
        ("NAME", [pkg.name]),
        ("VERSION", [pkg.version]),
        ("ARCH", [pkg.arch]),
        ("SIZE", [str(pkg.isize)]),
    ]
    if pkg.depends:
        desc_blocks.append(("DEPENDS", list(pkg.depends)))
    if pkg.provides:
        desc_blocks.append(("PROVIDES", list(pkg.provides)))
    desc_text = "".join(f"%{key}%\n" + "\n".join(vals) + "\n\n" for key, vals in desc_blocks)
    (entry_dir / "desc").write_text(desc_text, encoding="utf-8")

    unique_files = sorted(dict.fromkeys(installed_entries))
    files_text = "%FILES%\n" + "".join(f"{item}\n" for item in unique_files) + "\n"
    (entry_dir / "files").write_text(files_text, encoding="utf-8")


def extract_package_to_sysroot(
    pkg_path: Path,
    pkg: RepoPackage,
    sysroot: Path,
    *,
    no_extract: tuple[str, ...] = NO_EXTRACT_PREFIXES,
) -> list[str]:
    """Safely extract a verified `.pkg.tar.*` archive into `sysroot` and record its pacman local DB."""
    sysroot.mkdir(parents=True, exist_ok=True)
    sysroot_resolved = sysroot.resolve()
    raw_bytes = pkg_path.read_bytes()
    stream = _tar_bytes_for_archive(raw_bytes)
    installed_entries: list[str] = []

    try:
        with tarfile.open(fileobj=stream, mode="r:*") as tar:
            for member in tar.getmembers():
                rel = _sanitize_member_relpath(member.name)
                if rel is None or rel in METADATA_DOTFILES:
                    continue
                if any(rel == pref.rstrip("/") or rel.startswith(pref) for pref in no_extract):
                    continue
                if member.isdev() or member.isfifo():
                    raise MirrorSysrootError(f"disallowed special file in package {pkg.name}: {rel}")

                dst = sysroot / rel
                _ensure_safe_parent(dst, sysroot_resolved)

                if member.isdir():
                    if dst.is_symlink():
                        if not dst.resolve().is_relative_to(sysroot_resolved):
                            raise MirrorSysrootError(f"directory symlink escapes sysroot: {rel}")
                    else:
                        dst.mkdir(parents=True, exist_ok=True)
                        dst.chmod(0o755)
                    installed_entries.append(rel + "/")
                elif member.issym():
                    _check_symlink_in_root(rel, member.linkname)
                    if dst.is_symlink() or dst.is_file():
                        dst.unlink()
                    elif dst.is_dir():
                        continue
                    dst.symlink_to(member.linkname)
                    installed_entries.append(rel)
                elif member.islnk():
                    link_rel = _sanitize_member_relpath(member.linkname)
                    if link_rel is None:
                        raise MirrorSysrootError(f"invalid hardlink target in {pkg.name}: {member.linkname!r}")
                    target = sysroot / link_rel
                    if not target.exists() or not target.resolve().is_relative_to(sysroot_resolved):
                        raise MirrorSysrootError(f"hardlink target missing or outside sysroot: {link_rel}")
                    if dst.is_symlink() or dst.is_file():
                        dst.unlink()
                    os.link(target, dst)
                    installed_entries.append(rel)
                elif member.isfile():
                    src_f = tar.extractfile(member)
                    if src_f is None:
                        continue
                    if dst.is_symlink() or dst.is_file():
                        dst.unlink()
                    with dst.open("wb") as fout:
                        shutil.copyfileobj(src_f, fout, length=1 << 16)
                    # Strip setuid/setgid bits and keep files readable/writable by the staging user.
                    safe_mode = (member.mode & 0o777) & ~0o6000
                    dst.chmod(0o755 if safe_mode & 0o111 else 0o644)
                    installed_entries.append(rel)
                else:
                    raise MirrorSysrootError(f"unsupported tar entry type in {pkg.name}: {rel}")
    except (tarfile.TarError, EOFError, OSError) as err:
        raise MirrorSysrootError(f"failed extracting {pkg_path.name}: {err}") from err

    _write_local_db_entry(sysroot, pkg, installed_entries)
    return installed_entries


def stage_sysroot(
    packages: list[str] | tuple[str, ...],
    sysroot: Path,
    *,
    mirrors: list[str] | tuple[str, ...] | None = None,
    mirrorlist: Path | None = None,
    repos: list[str] | tuple[str, ...] = DEFAULT_REPOS,
    arch: str = DEFAULT_ARCH,
    include_deps: bool = True,
    cache_dir: Path | None = None,
    verify_sig: bool = False,
    gpg_dir: Path | None = None,
    skip_packages: frozenset[str] | set[str] = SKIP_DEP_PACKAGES,
) -> list[RepoPackage]:
    """Fetch, verify, and extract `packages` (and their runtime deps) into `sysroot`."""
    resolved_mirrors: list[str] = []
    if mirrors:
        resolved_mirrors.extend(mirrors)
    if mirrorlist is not None:
        if not mirrorlist.is_file():
            raise MirrorSysrootError(f"mirrorlist file not found: {mirrorlist}")
        resolved_mirrors.extend(parse_mirrorlist(mirrorlist.read_text(encoding="utf-8")))
    if not resolved_mirrors:
        resolved_mirrors = list(DEFAULT_MIRRORS)

    repo_dbs = fetch_sync_databases(resolved_mirrors, repos=repos, arch=arch)
    closure = resolve_closure(
        packages,
        repo_dbs,
        include_deps=include_deps,
        skip_packages=skip_packages,
    )

    if cache_dir is not None:
        for pkg in closure:
            archive_path = fetch_verified_package(
                pkg,
                resolved_mirrors,
                arch=arch,
                cache_dir=cache_dir,
                verify_sig=verify_sig,
                gpg_dir=gpg_dir,
            )
            extract_package_to_sysroot(archive_path, pkg, sysroot)
    else:
        with tempfile.TemporaryDirectory(prefix="cranos-mirror-cache-") as tmp_cache:
            tmp_dir = Path(tmp_cache)
            for pkg in closure:
                archive_path = fetch_verified_package(
                    pkg,
                    resolved_mirrors,
                    arch=arch,
                    cache_dir=tmp_dir,
                    verify_sig=verify_sig,
                    gpg_dir=gpg_dir,
                )
                extract_package_to_sysroot(archive_path, pkg, sysroot)
    return closure


def read_local_pacman_db(
    sysroot: Path,
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]]]:
    """Read `<sysroot>/var/lib/pacman/local` directly in pure Python (no `pacman` binary required).

    Returns `(depends_map, provides_map, files_map)` matching `arch_pkg.parse_pacman_qi_db` and
    `parse_pacman_ql_files` (absolute container paths with leading `/`, excluding directories).
    """
    local_dir = sysroot / "var/lib/pacman/local"
    if not local_dir.is_dir():
        raise MirrorSysrootError(f"sysroot has no local pacman database: {local_dir}")

    depends_map: dict[str, list[str]] = {}
    provides_map: dict[str, list[str]] = {}
    files_map: dict[str, list[str]] = {}

    for entry in sorted(local_dir.iterdir()):
        if not entry.is_dir():
            continue
        desc_path = entry / "desc"
        if not desc_path.is_file():
            continue
        desc = parse_pacman_desc(desc_path.read_text(encoding="utf-8", errors="replace"))
        names = desc.get("NAME") or []
        if not names:
            continue
        pkg_name = names[0]
        deps: list[str] = []
        for raw_dep in desc.get("DEPENDS") or ():
            dep = strip_dep_constraint(raw_dep)
            if dep and not dep.endswith(".so"):
                deps.append(dep)
        depends_map[pkg_name] = deps

        for raw_prov in desc.get("PROVIDES") or ():
            prov = strip_dep_constraint(raw_prov)
            if prov and not prov.endswith(".so"):
                providers = provides_map.setdefault(prov, [])
                if pkg_name not in providers:
                    providers.append(pkg_name)

        files_path = entry / "files"
        pkg_files: list[str] = []
        if files_path.is_file():
            parsed_files = parse_pacman_desc(files_path.read_text(encoding="utf-8", errors="replace"))
            for rel in parsed_files.get("FILES") or ():
                if not rel or rel.endswith("/"):
                    continue
                pkg_files.append("/" + rel.lstrip("/"))
        files_map[pkg_name] = pkg_files

    for providers in provides_map.values():
        providers.sort()
    return depends_map, provides_map, files_map


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="destination sysroot directory")
    parser.add_argument("--pkg", action="append", required=True, metavar="PKG",
                        help="official Arch package name to stage (repeatable)")
    parser.add_argument("--mirror", action="append", default=[], metavar="URL",
                        help="Arch mirror URL template or local path (repeatable)")
    parser.add_argument("--mirrorlist", type=Path, help="pacman mirrorlist file")
    parser.add_argument("--repo", action="append", metavar="REPO",
                        help="repository name to sync (repeatable; default: core, extra)")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help="target Arch architecture (default: x86_64)")
    parser.add_argument("--cache-dir", type=Path, help="optional persistent package download cache")
    parser.add_argument("--gpg-dir", type=Path, help="trusted GnuPG home directory for --verify-sig")
    parser.add_argument("--verify-sig", action="store_true",
                        help="require valid trusted PGP signatures via --gpg-dir")
    parser.add_argument("--no-deps", action="store_true", help="stage only listed --pkg archives")
    args = parser.parse_args(argv)
    if args.verify_sig and args.gpg_dir is None:
        parser.error("--verify-sig requires --gpg-dir")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        staged = stage_sysroot(
            args.pkg,
            args.out,
            mirrors=args.mirror or None,
            mirrorlist=args.mirrorlist,
            repos=args.repo or DEFAULT_REPOS,
            arch=args.arch,
            include_deps=not args.no_deps,
            cache_dir=args.cache_dir,
            verify_sig=args.verify_sig,
            gpg_dir=args.gpg_dir,
        )
    except MirrorSysrootError as err:
        raise SystemExit(str(err)) from err
    print(f"Staged {len(staged)} package(s) into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
