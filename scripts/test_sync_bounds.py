#!/usr/bin/env python3
"""Verify SpinMutex / SpinMutexGuard Send and Sync trait bounds in isolation.

Positive cases must compile cleanly; negative cases must fail to compile due to
missing `Send` or `Sync` bounds on `SpinMutexGuard`.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
SYNC_RS = ROOT / "crates" / "cranos-kernel" / "src" / "sync.rs"

CASES = [
    (
        "spin_mutex_cell_is_sync_and_send",
        True,
        """
        fn needs_sync<T: Sync>() {}
        fn needs_send<T: Send>() {}
        pub fn check() {
            needs_sync::<sync::SpinMutex<core::cell::Cell<u32>>>();
            needs_send::<sync::SpinMutex<core::cell::Cell<u32>>>();
            needs_sync::<sync::SpinMutexGuard<'static, u32>>();
        }
        """,
    ),
    (
        "spin_mutex_guard_cell_is_not_sync",
        False,
        """
        fn needs_sync<T: Sync>() {}
        pub fn check() {
            needs_sync::<sync::SpinMutexGuard<'static, core::cell::Cell<u32>>>();
        }
        """,
    ),
    (
        "spin_mutex_guard_u32_is_not_send",
        False,
        """
        fn needs_send<T: Send>() {}
        pub fn check() {
            needs_send::<sync::SpinMutexGuard<'static, u32>>();
        }
        """,
    ),
    (
        "spin_mutex_guard_cell_is_not_send",
        False,
        """
        fn needs_send<T: Send>() {}
        pub fn check() {
            needs_send::<sync::SpinMutexGuard<'static, core::cell::Cell<u32>>>();
        }
        """,
    ),
]


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="cranos-sync-bounds-") as td:
        tmp = Path(td)
        for name, should_pass, body in CASES:
            src = tmp / f"{name}.rs"
            out = tmp / f"lib{name}.rmeta"
            src.write_text(
                f'#[path = {json.dumps(str(SYNC_RS))}]\nmod sync;\n{body}\n',
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    "rustc",
                    "+nightly",
                    "--edition",
                    "2024",
                    "--crate-type=lib",
                    "--emit=metadata",
                    "-o",
                    str(out),
                    str(src),
                ],
                capture_output=True,
                text=True,
            )
            ok = proc.returncode == 0
            if should_pass and not ok:
                print(f"FAIL {name}: expected compile success, got:\n{proc.stderr}", file=sys.stderr)
                return 1
            if not should_pass and ok:
                print(f"FAIL {name}: expected compile error, but compiled!", file=sys.stderr)
                return 1
            if not should_pass and "is not implemented for" not in proc.stderr:
                print(
                    f"FAIL {name}: failed for unexpected reason (expected trait-bound error):\n{proc.stderr}",
                    file=sys.stderr,
                )
                return 1
            kind = "compile-pass" if should_pass else "compile-fail"
            print(f"PASS {name} ({kind})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
