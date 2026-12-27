#!/bin/bash
# kvm-boot-tests.sh desktop|devices|programs|storage|toolchain|updates|workers: run the boot tests that need KVM.
# Each test runs, also after a failure. The summary lists the time and the result of each one.
# Exit code 77 of a test means that this machine cannot run it.
set -uo pipefail
tmp=${RUNNER_TEMP:-$(mktemp -d)}
summary=${GITHUB_STEP_SUMMARY:-/dev/stdout}
efi=(--efi dist/cranos.efi)
driver=("${efi[@]}" --driver dist/driver-probe.elf)
kernel=target/x86_64-cranos/release/cranos-kernel
failed=0

# A runner has the device, but its user has no right to open it.
test -w /dev/kvm || sudo chown "$(id -un)" /dev/kvm
test -r /dev/kvm && test -w /dev/kvm || { echo "KVM is not available"; exit 1; }
{ qemu-system-x86_64 --version | head -1; echo "Accelerator: KVM on $(uname -r), $(nproc) CPUs"; } | tee -a "$summary"

check() {
  local start=$SECONDS result=pass code=0
  echo "::group::$*"
  timeout 900 "$@" || code=$?
  echo "::endgroup::"
  case $code in
    0) ;;
    77) result=SKIP ;;
    *) result="FAIL ($code)"; failed=1 ;;
  esac
  echo "$result, $((SECONDS - start)) s: ${*##*/}" | tee -a "$summary"
}
boot() { local name=$1; shift; check python3 "scripts/test_${name}_boot.py" "$@"; }
# Keep runner disk stalls out of guest deadlines. QEMU still throttles the data drive in io.
timed() { TMPDIR=/dev/shm boot "$@"; }

desktop() {
  boot settings "${efi[@]}" --capture "$tmp/settings"
  boot local_time "${efi[@]}" --capture "$tmp/local-time"
  boot keyboard "${efi[@]}" --capture "$tmp/keyboard"
  boot text_fields "${efi[@]}" --capture "$tmp/text-fields"
  boot installer_readiness "${efi[@]}"
  boot shared_container_home "${efi[@]}" --ui-only
  boot launch_failure_notice "${efi[@]}"
}

devices() {
  boot firmware_exit "${efi[@]}"
  boot bad_memory "${efi[@]}" --capture "$tmp/bad-memory"
  timed network "${efi[@]}"
  timed nonblocking_fetch "${efi[@]}"
  timed sntp "${efi[@]}"
  timed usb_stick "${efi[@]}" --capture "$tmp/usb-stick"
  timed io "${efi[@]}" --app dist/cadence.elf --store dist/private.elf --capture "$tmp/delayed"
  timed worker "${efi[@]}" --worker dist/worker.elf
  timed driver "${driver[@]}"
  timed driver_service "${driver[@]}" --iommu both
  timed igb_nic "${driver[@]}" --iommu both
  timed virtio_blk "${driver[@]}" --iommu both
  timed virtio_gpu "${driver[@]}" --iommu both
  timed dev_loop "${driver[@]}"
}

storage() {
  boot disk_faults "${efi[@]}" --app dist/private.elf --capture "$tmp/disk-faults"
  boot nvme_namespace "${efi[@]}" --app dist/private.elf
  boot settings_save "${efi[@]}"
  boot diagnostics_slow_disk "${efi[@]}"
  timed stored_memory "${efi[@]}"
}

updates() {
  check python3 scripts/test_efi_slots.py "${efi[@]}" --app dist/cadence.elf --kernel "$kernel" --group updates
  check python3 scripts/test_efi_slots.py "${efi[@]}" --app dist/cadence.elf --kernel "$kernel" --group compatibility
  boot update_slow_disk "${efi[@]}" --kernel "$kernel"
  boot files "${efi[@]}" --capture "$tmp/files"
  boot files_slow_disk "${efi[@]}"
  boot tools_slow_disk "${efi[@]}"
  boot key_press "${efi[@]}" --capture "$tmp/keys"
  boot wifi_input "${efi[@]}"
  boot persistent_captures "${efi[@]}"
  check python3 scripts/test_fastboot_lazy_scan.py "${efi[@]}"
  boot cranvr_displays "${efi[@]}"
  boot candidate_guest "${efi[@]}" --kernel-elf "$kernel"
}

toolchain() {
  local volume=$tmp/toolchain.img worker=$tmp/toolchain.elf pin
  # Run the long EFI upgrade test independently of compiler setup.
  check python3 scripts/test_efi_slots.py "${efi[@]}" --app dist/cadence.elf --kernel "$kernel" --ten-gen-only
  # check_toolchain runs its Cargo example offline on a fresh runner.
  rustup toolchain install nightly --profile minimal --component rust-src \
    && cargo +nightly fetch --locked \
    || { echo "FAIL: the compiler setup" | tee -a "$summary"; failed=1; return; }
  boot native_linker "${efi[@]}" --linker dist/cranos-ld.elf
  pin=$(python3 scripts/pack_toolchain.py "$volume") \
    || { echo "FAIL: the toolchain volume" | tee -a "$summary"; failed=1; return; }
  check python3 scripts/check_toolchain.py "$volume" "$pin" "$worker"
  boot toolchain "${efi[@]}" --volume "$volume" --pin "$pin" --worker "$worker"
  boot native_offline "${efi[@]}" --volume "$volume" --pin "$pin" --scan-only
  boot native_driver "${efi[@]}" --volume "$volume" --pin "$pin" --scan-only
  boot autonomous_drivers "${efi[@]}" --toolchain-volume "$volume" --pin "$pin" --iommu both --scan-only
}

programs() {
  boot launch "${efi[@]}" --app dist/cranos-user.elf --clock dist/cadence.elf --capture "$tmp/launch"
  boot frame "${efi[@]}" --app dist/cadence.elf --stalled dist/stalled.elf --store dist/private.elf \
    --capture "$tmp/frames"
  boot input "${efi[@]}" --app dist/input.elf --capture "$tmp/input"
  boot scheduler "${efi[@]}" --app dist/schedule.elf --stalled dist/stalled.elf --capture "$tmp/scheduling"
  boot s3_resume "${efi[@]}" --cycles 3
  boot warm_handoff "${efi[@]}" --kernel-elf "$kernel" --require-kvm
}

workers() {
  boot system_config "${efi[@]}"
  boot intents "${efi[@]}"
  boot llm_offbsp "${efi[@]}"
  boot audio "${efi[@]}" --app dist/music.elf --capture "$tmp/audio"
  boot audio "${efi[@]}" --stream --app dist/stream.elf --capture "$tmp/streams"
  boot audio_loss "${efi[@]}" --app dist/stream.elf --capture "$tmp/loss"
}

for group in "$@"; do "$group"; done
exit $failed
