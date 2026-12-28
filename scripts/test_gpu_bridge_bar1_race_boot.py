#!/usr/bin/env python3
"""Live QEMU/KVM gate verifying GPU-service BAR1 TeardownSuspended re-attach race invariants."""
import argparse
import json
from pathlib import Path
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe


def exercise(port):
    client = CranosClient("127.0.0.1", port)

    def get_json(path):
        raw, _ = client.get(path)
        return json.loads(raw.decode())

    def post_json(path, body):
        code, text = client.post_json(path, body)
        return code, json.loads(text)

    # 1. Verify initial BAR1 scanout status is live and matches RAM shadow.
    st0 = get_json("/gpu/service/status")
    assert st0["bar1_writes_allowed"] is True, st0
    assert st0["bar1_shift_bytes"] == 0, st0
    assert st0["bar1_top_shadow"] is not None, st0
    assert st0["bar1_top_pixel"] == st0["bar1_top_shadow"], st0
    assert st0["bar1_mid_shadow"] is not None, st0
    assert st0["bar1_mid_pixel"] == st0["bar1_mid_shadow"], st0

    # 2. Run the in-kernel BAR1 teardown/re-attach race selftest (directed regressions + 1,024-step
    #    multi-actor interleaving stress + live framebuffer BAR1 parity check).
    code, res = post_json("/gpu/service/bar1_race_selftest", {})
    assert code == 200 and res.get("ok") is True, (code, res)
    assert res["selftest_ok"] is True, res
    assert res["directed_cases_passed"] == 3, res
    assert res["interleaving_steps"] == 1024, res
    assert res["stranded_teardown_count"] == 0, res
    assert res["stale_releases_ignored"] >= 1, res
    assert res["wait_yields_enforced"] >= 2, res
    assert res["bar1_writes_allowed"] is True, res
    assert res["bar1_teardown_suspended"] is False, res
    assert res["slot_busy"] is False, res
    assert res["pixels_match"] is True, res

    # 3. Exercise idle /gpu/service/stop (normal + force) and pointer redraws; confirm BAR1 never
    #    strands false and desktop stays responsive with exact shadow/BAR1 pixel parity.
    for body in ({}, {"force": True}):
        code, stop = post_json("/gpu/service/stop", body)
        assert code == 200 and stop.get("ok") is True and stop.get("stopping") is False, (code, stop)
    code, _ = client.post_json("/input", {"type": "mouse", "action": "move", "x": 360, "y": 240})
    assert code == 200, code
    health = get_json("/health")
    assert health.get("status") == "ok", health

    st1 = get_json("/gpu/service/status")
    assert st1["bar1_writes_allowed"] is True, st1
    assert st1["bar1_top_pixel"] == st1["bar1_top_shadow"], st1
    assert st1["bar1_mid_pixel"] == st1["bar1_mid_shadow"], st1
    print(
        f"PASS gpu_bridge BAR1 teardown race gate: directed={res['directed_cases_passed']} "
        f"steps={res['interleaving_steps']} spawns={res['spawn_cycles']} "
        f"stale_ignored={res['stale_releases_ignored']} waits={res['wait_yields_enforced']} "
        f"stranded={res['stranded_teardown_count']} writes_allowed={st1['bar1_writes_allowed']}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--efi", required=True, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-bar1-race-") as d:
        tmp = Path(d)
        image = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(tmp, image, exercise=exercise)


if __name__ == "__main__":
    main()
