#!/usr/bin/env python3
"""Verify build_native_rustc.py checkout safety before any filesystem writes."""
from pathlib import Path
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).resolve().parent / "build_native_rustc.py"
sys.path.insert(0, str(SCRIPT.parent))
import build_native_rustc  # noqa: E402


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def make_repo(root: Path) -> str:
    root.mkdir(parents=True, exist_ok=True)
    git(root, "init", "-q")
    git(root, "config", "user.name", "Test")
    git(root, "config", "user.email", "test@example.com")
    tracked = root / "README.txt"
    tracked.write_text("original\n")
    git(root, "add", "README.txt")
    git(root, "commit", "-q", "-m", "initial")
    return git(root, "rev-parse", "HEAD")


def test_wrong_repo_is_never_modified():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        repo = base / "unrelated"
        make_repo(repo)
        tracked = repo / "README.txt"
        tracked.write_text("edited-by-user\n")
        sentinel = repo / "library" / "sentinel"
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text("keep-me\n")
        work_dir = base / "work_should_not_exist"
        out_elf = base / "out.elf"

        # Run with relative paths from a different cwd to test resolution & fail-closed guard.
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--mode",
                "patch",
                "--rust-dir",
                "unrelated",
                "--work-dir",
                "work_should_not_exist",
                "--out",
                "out.elf",
            ],
            cwd=base,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.returncode != 0, proc
        assert "expected pinned rust-lang/rust commit" in proc.stderr, proc.stderr
        assert tracked.read_text() == "edited-by-user\n", "tracked edit was reverted"
        assert sentinel.read_text() == "keep-me\n", "untracked sentinel was deleted"
        assert not work_dir.exists(), "work_dir was created before checkout verification"
        assert not out_elf.exists(), "out_elf was created"
        rs_files = sorted(repo.rglob("*.rs"))
        assert not rs_files, f"unexpected Rust files written: {rs_files}"


def test_subdir_and_unrelated_edits_on_matching_commit_are_rejected():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        repo = base / "fake_rust"
        head = make_repo(repo)

        # Subdirectory must be rejected even when commit matches.
        sub = repo / "library"
        sub.mkdir()
        try:
            build_native_rustc.verify_rust_checkout(sub, expected_commit=head)
            raise AssertionError("expected subdir rejection")
        except RuntimeError as exc:
            assert "Git repository root" in str(exc), exc

        # Clean root at matching commit passes.
        planned = {
            "compiler/rustc_codegen_cranelift/src/driver/aot.rs": "orig\n// exact patch\n",
            "library/std/src/sys/pal/cranos/mod.rs": "// exact generated module\n",
        }
        assert build_native_rustc.verify_rust_checkout(repo, expected_commit=head, planned=planned) == repo.resolve()

        # Pre-existing untracked generated module with custom content must be rejected and preserved.
        gen = repo / "library/std/src/sys/pal/cranos/mod.rs"
        gen.parent.mkdir(parents=True, exist_ok=True)
        gen.write_text("// user-authored custom module\n")
        try:
            build_native_rustc.verify_rust_checkout(repo, expected_commit=head, planned=planned)
            raise AssertionError("expected pre-existing generated module rejection")
        except RuntimeError as exc:
            assert "library/std/src/sys/pal/cranos/mod.rs" in str(exc), exc
        assert gen.read_text() == "// user-authored custom module\n"

        # Dirty tracked file even at an owned path (aot.rs) must be rejected when bytes differ.
        aot = repo / "compiler/rustc_codegen_cranelift/src/driver/aot.rs"
        aot.parent.mkdir(parents=True, exist_ok=True)
        aot.write_text("orig\n")
        git(repo, "add", "compiler/rustc_codegen_cranelift/src/driver/aot.rs")
        git(repo, "commit", "-q", "-m", "add aot")
        head = git(repo, "rev-parse", "HEAD")
        aot.write_text("orig\n// user manual edit\n")
        gen.write_text("// exact generated module\n")
        try:
            build_native_rustc.verify_rust_checkout(repo, expected_commit=head, planned=planned)
            raise AssertionError("expected dirty owned-path rejection")
        except RuntimeError as exc:
            assert "compiler/rustc_codegen_cranelift/src/driver/aot.rs" in str(exc), exc
        assert aot.read_text() == "orig\n// user manual edit\n"

        # Exact post-patch bytes on every owned path allow idempotent repeat runs.
        aot.write_text("orig\n// exact patch\n")
        assert build_native_rustc.verify_rust_checkout(repo, expected_commit=head, planned=planned) == repo.resolve()

        # Unrelated tracked edit or untracked file at matching commit must still be rejected cleanly.
        (repo / "README.txt").write_text("user-edit\n")
        (repo / "library" / "sentinel").write_text("keep\n")
        try:
            build_native_rustc.verify_rust_checkout(repo, expected_commit=head, planned=planned)
            raise AssertionError("expected unrelated edit rejection")
        except RuntimeError as exc:
            msg = str(exc)
            assert "README.txt" in msg and "library/sentinel" in msg, msg
        assert (repo / "README.txt").read_text() == "user-edit\n"
        assert (repo / "library" / "sentinel").read_text() == "keep\n"


def test_reset_flag_is_removed():
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        repo = base / "unrelated"
        make_repo(repo)
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--mode",
                "patch",
                "--reset",
                "--rust-dir",
                str(repo),
                "--work-dir",
                str(base / "w"),
                "--out",
                str(base / "o.elf"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert proc.returncode == 2 and "--reset" in proc.stderr, proc


if __name__ == "__main__":
    test_wrong_repo_is_never_modified()
    test_subdir_and_unrelated_edits_on_matching_commit_are_rejected()
    test_reset_flag_is_removed()
    print("PASS build_native_rustc.py checkout safety tests")
