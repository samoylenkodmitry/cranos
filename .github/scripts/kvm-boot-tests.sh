#!/bin/bash
# kvm-boot-tests.sh devices|programs: run the boot tests that need the speed of KVM.
# Each test runs, also after a failure. The summary lists the time and the result of each one.
set -uo pipefail
tmp=${RUNNER_TEMP:-$(mktemp -d)}
summary=${GITHUB_STEP_SUMMARY:-/dev/stdout}
efi=(--efi dist/cranos.efi)
driver=("${efi[@]}" --driver dist/driver-probe.elf)
kernel=target/x86_64-cranos/release/cranos-kernel
failed=0

# A runner has the device, but its user has no right to open it. A skipped list looks like a pass.
test -w /dev/kvm || sudo chmod a+rw /dev/kvm
test -r /dev/kvm && test -w /dev/kvm || { echo "KVM is not available"; exit 1; }

check() {
  local start=$SECONDS result=pass
  echo "::group::$*"
  timeout 900 "$@" || { result="FAIL ($?)"; failed=1; }
  echo "::endgroup::"
  echo "$result, $((SECONDS - start)) s: ${*##*/}" | tee -a "$summary"
}
boot() { local name=$1; shift; check python3 "scripts/test_${name}_boot.py" "$@"; }

devices() {
  boot network "${efi[@]}"
  boot io "${efi[@]}" --app dist/cadence.elf --store dist/private.elf --capture "$tmp/delayed"
  boot disk_faults "${efi[@]}" --app dist/private.elf --capture "$tmp/disk-faults"
  boot nvme_namespace "${efi[@]}" --app dist/private.elf
  boot worker "${efi[@]}" --worker dist/worker.elf
  boot driver "${driver[@]}"
  boot driver_service "${driver[@]}" --iommu both
  boot igb_nic "${driver[@]}" --iommu both
  boot virtio_blk "${driver[@]}" --iommu both
  boot virtio_gpu "${driver[@]}" --iommu both
  boot dev_loop "${driver[@]}"
  check python3 scripts/test_efi_slots.py "${efi[@]}" --app dist/cadence.elf --kernel "$kernel" --ten-gen-only
}

toolchain() {
  # check_toolchain runs its Cargo example offline on a fresh runner.
  rustup toolchain install nightly --profile minimal --component rust-src
  cargo +nightly fetch --locked
  local volume=$tmp/toolchain.img worker=$tmp/toolchain.elf pin
  pin=$(python3 scripts/pack_toolchain.py "$volume") || { failed=1; return; }
  check python3 scripts/check_toolchain.py "$volume" "$pin" "$worker"
  boot toolchain "${efi[@]}" --volume "$volume" --pin "$pin" --worker "$worker"
  boot native_offline "${efi[@]}" --volume "$volume" --pin "$pin" --scan-only
  boot native_driver "${efi[@]}" --volume "$volume" --pin "$pin" --scan-only
  boot autonomous_drivers "${efi[@]}" --toolchain-volume "$volume" --pin "$pin" --iommu both --scan-only
  boot native_linker "${efi[@]}" --linker dist/cranos-ld.elf
}

programs() {
  boot launch "${efi[@]}" --app dist/cranos-user.elf --clock dist/cadence.elf --capture "$tmp/launch"
  boot frame "${efi[@]}" --app dist/cadence.elf --stalled dist/stalled.elf --store dist/private.elf \
    --capture "$tmp/frames"
  boot input "${efi[@]}" --app dist/input.elf --capture "$tmp/input"
  boot scheduler "${efi[@]}" --app dist/schedule.elf --stalled dist/stalled.elf --capture "$tmp/scheduling"
  boot audio "${efi[@]}" --app dist/music.elf --capture "$tmp/audio"
  boot audio "${efi[@]}" --stream --app dist/stream.elf --capture "$tmp/streams"
  boot wifi_input "${efi[@]}"
  boot persistent_captures "${efi[@]}"
  check python3 scripts/test_fastboot_lazy_scan.py "${efi[@]}"
  boot cranvr_displays "${efi[@]}"
  boot candidate_guest "${efi[@]}" --kernel-elf "$kernel"
}

for group in "$@"; do "$group"; done
exit $failed
