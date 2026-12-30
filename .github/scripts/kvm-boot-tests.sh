#!/bin/bash
# kvm-boot-tests.sh desktop|devices|programs|storage|toolchain|updates|workers: run the boot tests that need KVM.
# Each test runs, also after a failure. The summary lists the time and the result of each one.
# Exit code 77 of a test means that this machine cannot run it.
set -uo pipefail
tmp=${RUNNER_TEMP:-$(mktemp -d)}
summary=${GITHUB_STEP_SUMMARY:-/dev/stdout}
efi=(--efi dist/cranos.efi)
driver=("${efi[@]}" --driver dist/driver-probe.elf)
# The kernel inside the EFI. The slots compare its hash.
kernel=target/x86_64-cranos/release/cranos-kernel.elf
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

queue_labels=()
queue_shorts=()
queue_cmds=()
queue_tmpdirs=()

queue_check() {
  queue_labels+=("$*")
  queue_shorts+=("${*##*/}")
  queue_cmds+=("$(printf '%q ' "$@")")
  queue_tmpdirs+=("")
}
queue_boot() { local name=$1; shift; queue_check python3 "scripts/test_${name}_boot.py" "$@"; }
queue_timed() {
  local name=$1; shift
  set -- python3 "scripts/test_${name}_boot.py" "$@"
  queue_labels+=("$*")
  queue_shorts+=("${*##*/}")
  queue_cmds+=("$(printf '%q ' "$@")")
  queue_tmpdirs+=("/dev/shm")
}

emit_job_result() {
  local idx=$1 job_dir=$2
  local code=1 elapsed=0 result=pass
  if [[ -f "$job_dir/$idx.meta" ]]; then
    read -r code elapsed < "$job_dir/$idx.meta"
  fi
  echo "::group::${queue_labels[$idx]}"
  [[ -f "$job_dir/$idx.log" ]] && cat "$job_dir/$idx.log"
  echo "::endgroup::"
  case $code in
    0) ;;
    77) result=SKIP ;;
    *) result="FAIL ($code)"; failed=1 ;;
  esac
  echo "$result, ${elapsed} s: ${queue_shorts[$idx]}" | tee -a "$summary"
}

drain_parallel() {
  local max_jobs=${1:-2}
  local total=${#queue_cmds[@]}
  if (( total == 0 )); then
    return
  fi
  local job_dir
  job_dir=$(mktemp -d "$tmp/par.XXXXXX")
  local -a active_pids=()
  local -a active_idxs=()
  local next=0

  start_one() {
    local idx=$1
    local log="$job_dir/$idx.log"
    local meta="$job_dir/$idx.meta"
    local cmd="${queue_cmds[$idx]}"
    local td="${queue_tmpdirs[$idx]}"
    (
      local start=$SECONDS code=0
      if [[ -n "$td" ]]; then
        TMPDIR="$td" eval "timeout 900 $cmd" >"$log" 2>&1 || code=$?
      else
        eval "timeout 900 $cmd" >"$log" 2>&1 || code=$?
      fi
      printf '%s %s\n' "$code" "$((SECONDS - start))" >"$meta.tmp"
      mv "$meta.tmp" "$meta"
    ) &
    active_pids+=("$!")
    active_idxs+=("$idx")
  }

  reap_finished() {
    local -a next_pids=()
    local -a next_idxs=()
    local i pid idx
    for (( i = 0; i < ${#active_pids[@]}; i++ )); do
      pid="${active_pids[$i]}"
      idx="${active_idxs[$i]}"
      if [[ -f "$job_dir/$idx.meta" ]] || ! kill -0 "$pid" 2>/dev/null; then
        wait "$pid" 2>/dev/null || true
        emit_job_result "$idx" "$job_dir"
      else
        next_pids+=("$pid")
        next_idxs+=("$idx")
      fi
    done
    active_pids=("${next_pids[@]}")
    active_idxs=("${next_idxs[@]}")
  }

  while (( next < total )); do
    while (( ${#active_pids[@]} >= max_jobs )); do
      wait -n 2>/dev/null || true
      reap_finished
    done
    start_one "$next"
    next=$((next + 1))
  done

  while (( ${#active_pids[@]} > 0 )); do
    wait -n 2>/dev/null || true
    reap_finished
  done

  rm -rf "$job_dir"
  queue_labels=()
  queue_shorts=()
  queue_cmds=()
  queue_tmpdirs=()
}

desktop() {
  queue_boot settings "${efi[@]}" --capture "$tmp/settings"
  queue_boot local_time "${efi[@]}" --capture "$tmp/local-time"
  queue_boot keyboard "${efi[@]}" --capture "$tmp/keyboard"
  queue_boot text_fields "${efi[@]}" --capture "$tmp/text-fields"
  queue_boot installer_readiness "${efi[@]}"
  queue_boot launch_failure_notice "${efi[@]}"
  queue_boot shared_container_home "${efi[@]}" --ui-only
  drain_parallel 2
}

devices() {
  # Overlap bad_memory (slot 1) with the lighter driver/network tests (slot 2),
  # keeping latency-checked sntp, 4-CPU usb_stick, and throttled io solo.
  queue_boot bad_memory "${efi[@]}" --capture "$tmp/bad-memory"
  queue_timed network "${efi[@]}"
  queue_timed driver_service "${driver[@]}" --iommu both
  queue_timed igb_nic "${driver[@]}" --iommu both
  queue_timed virtio_gpu "${driver[@]}" --iommu both
  queue_timed virtio_blk "${driver[@]}" --iommu both
  queue_boot firmware_exit "${efi[@]}"
  queue_timed driver "${driver[@]}"
  queue_timed uvc_camera "${efi[@]}" --camera dist/uvc-camera.elf
  queue_timed services_ipc "${efi[@]}" --probe dist/services-probe.elf
  queue_timed gpu_vas "${efi[@]}"
  queue_timed intel_vtx "${efi[@]}"
  queue_timed nonblocking_fetch "${efi[@]}"
  queue_timed dev_loop "${driver[@]}"
  queue_timed worker "${efi[@]}" --worker dist/worker.elf
  drain_parallel 2
  timed sntp "${efi[@]}"
  timed usb_stick "${efi[@]}" --capture "$tmp/usb-stick"
  timed io "${efi[@]}" --app dist/cadence.elf --store dist/private.elf --capture "$tmp/delayed"
}

storage() {
  boot disk_faults "${efi[@]}" --app dist/private.elf --capture "$tmp/disk-faults"
  boot nvme_namespace "${efi[@]}" --app dist/private.elf
  boot personal_volume_quota "${efi[@]}"
  boot unified_vfs "${efi[@]}"
  boot pkg_shared_homes "${efi[@]}"
  boot settings_save "${efi[@]}"
  boot diagnostics_slow_disk "${efi[@]}"
  timed stored_memory "${efi[@]}"
}

updates() {
  # test_efi_slots --group updates runs two VMs internally; keep all slow-disk and
  # frame-latency tests strictly solo.
  check python3 scripts/test_efi_slots.py "${efi[@]}" --app dist/cadence.elf --kernel "$kernel" --group updates
  queue_boot files "${efi[@]}" --capture "$tmp/files"
  queue_boot key_press "${efi[@]}" --capture "$tmp/keys"
  queue_check python3 scripts/test_efi_slots.py "${efi[@]}" --app dist/cadence.elf --kernel "$kernel" --group compatibility
  queue_boot candidate_guest "${efi[@]}" --kernel-elf "$kernel"
  queue_boot wifi_input "${efi[@]}"
  queue_check python3 scripts/test_fastboot_lazy_scan.py "${efi[@]}"
  queue_boot cranvr_displays "${efi[@]}"
  drain_parallel 2
  boot update_slow_disk "${efi[@]}" --kernel "$kernel"
  boot files_slow_disk "${efi[@]}"
  boot tools_slow_disk "${efi[@]}"
  boot persistent_captures "${efi[@]}"
}

toolchain() {
  local volume=$tmp/toolchain.img worker=$tmp/toolchain.elf pin setup_ok=1
  local ten_gen_dir ten_gen_pid
  ten_gen_dir=$(mktemp -d "$tmp/ten-gen.XXXXXX")
  local ten_gen_cmd=(python3 scripts/test_efi_slots.py "${efi[@]}" --app dist/cadence.elf --kernel "$kernel" --ten-gen-only)
  local ten_gen_label="${ten_gen_cmd[*]}"
  local ten_gen_short="${ten_gen_cmd[*]##*/}"
  # Run the independent EFI ten-generation upgrade matrix concurrently with toolchain setup and linking.
  (
    local start=$SECONDS code=0
    timeout 900 "${ten_gen_cmd[@]}" >"$ten_gen_dir/out.log" 2>&1 || code=$?
    printf '%s %s\n' "$code" "$((SECONDS - start))" >"$ten_gen_dir/meta.tmp"
    mv "$ten_gen_dir/meta.tmp" "$ten_gen_dir/meta"
  ) &
  ten_gen_pid=$!

  # check_toolchain runs its Cargo example offline on a fresh runner.
  if rustup toolchain install nightly --profile minimal --component rust-src \
    && cargo +nightly fetch --locked; then
    boot native_linker "${efi[@]}" --linker dist/cranos-ld.elf
    if pin=$(python3 scripts/pack_toolchain.py "$volume"); then
      check python3 scripts/check_toolchain.py "$volume" "$pin" "$worker"
    else
      echo "FAIL: the toolchain volume" | tee -a "$summary"
      failed=1
      setup_ok=0
    fi
  else
    echo "FAIL: the compiler setup" | tee -a "$summary"
    failed=1
    setup_ok=0
  fi

  wait "$ten_gen_pid" 2>/dev/null || true
  local tg_code=1 tg_elapsed=0 tg_result=pass
  if [[ -f "$ten_gen_dir/meta" ]]; then
    read -r tg_code tg_elapsed < "$ten_gen_dir/meta"
  fi
  echo "::group::$ten_gen_label"
  [[ -f "$ten_gen_dir/out.log" ]] && cat "$ten_gen_dir/out.log"
  echo "::endgroup::"
  case $tg_code in
    0) ;;
    77) tg_result=SKIP ;;
    *) tg_result="FAIL ($tg_code)"; failed=1 ;;
  esac
  echo "$tg_result, ${tg_elapsed} s: $ten_gen_short" | tee -a "$summary"
  rm -rf "$ten_gen_dir"

  if (( setup_ok )); then
    queue_boot leaf_parity "${efi[@]}"
    queue_boot stage3_offline_store "${efi[@]}" --linker dist/cranos-ld.elf
    queue_boot native_llvm_lld_shader "${efi[@]}" --linker dist/cranos-ld.elf
    queue_boot builder_limits "${efi[@]}"
    queue_boot native_driver "${efi[@]}" --volume "$volume" --pin "$pin" --scan-only
    queue_boot autonomous_drivers "${efi[@]}" --toolchain-volume "$volume" --pin "$pin" --iommu both --scan-only
    queue_boot toolchain "${efi[@]}" --volume "$volume" --pin "$pin" --worker "$worker"
    queue_boot native_offline "${efi[@]}" --volume "$volume" --pin "$pin" --scan-only
    drain_parallel 2
  fi
}

programs() {
  queue_boot launch "${efi[@]}" --app dist/cranos-user.elf --clock dist/cadence.elf --capture "$tmp/launch"
  queue_boot input "${efi[@]}" --app dist/input.elf --capture "$tmp/input"
  queue_boot ring3_ui_elf "${efi[@]}" --liquid-app dist/liquid-ui.elf --cranscript-app dist/cranscript-ui.elf --capture "$tmp/ring3-ui"
  queue_boot ring3_shader_compiler "${efi[@]}"
  drain_parallel 2
  boot frame "${efi[@]}" --app dist/cadence.elf --stalled dist/stalled.elf --store dist/private.elf \
    --capture "$tmp/frames"
  boot scheduler "${efi[@]}" --app dist/schedule.elf --stalled dist/stalled.elf --capture "$tmp/scheduling"
  boot s3_resume "${efi[@]}" --cycles 3
  boot warm_handoff "${efi[@]}" --kernel-elf "$kernel" --require-kvm
}

workers() {
  queue_boot llm_offbsp "${efi[@]}"
  queue_boot model_boot_activation "${efi[@]}"
  queue_boot vram_budget "${efi[@]}"
  queue_boot gpu_bridge_bar1_race "${efi[@]}"
  queue_boot ring3_services "${efi[@]}"
  queue_boot pv_vulkan_vsock "${efi[@]}"
  queue_boot ring3_vmm "${efi[@]}"
  queue_boot gpu_hal_arch "${efi[@]}"
  queue_boot system_config "${efi[@]}"
  queue_boot intents "${efi[@]}"
  queue_boot known_images "${efi[@]}"
  queue_boot vmm_guest_profiles "${efi[@]}"
  drain_parallel 2
  boot audio "${efi[@]}" --app dist/music.elf --capture "$tmp/audio"
  boot audio "${efi[@]}" --stream --app dist/stream.elf --capture "$tmp/streams"
  boot audio "${efi[@]}" --disconnect-restart --app dist/stream.elf --capture "$tmp/audio-disconnect"
  boot audio_loss "${efi[@]}" --app dist/stream.elf --capture "$tmp/loss"
}

for group in "$@"; do "$group"; done
exit $failed
