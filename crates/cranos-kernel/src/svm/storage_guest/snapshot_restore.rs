use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::kernel_svm_smp_uefi_hotpath::{
    SnapshotRestoreJsonView, write_snapshot_restore_json_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_joined_3;

use super::super::guest_run::{RunGuestExtras, run_guest_sliced_ex};
use super::super::vm_exec::GuestLaunch;

/// Restores a real 64-bit Linux `CRANSNP2` snapshot via sub-millisecond hardware 2 MiB AMD NPT
/// CoW fork (optionally round-tripping through `CRANDSK2` persistent disk format first), injects
/// a fresh per-clone [`cranos_runtime::vm_snapshot::SnapshotCookie`], runs the clone to shutdown,
/// and verifies the original immutable snapshot chunks remain 100% unmodified.
pub async fn restore_linux_snapshot_http(
    name: &str,
    open_url: &str,
    open_file: &str,
    blk_ro_path: Option<&str>,
    disk_roundtrip: bool,
    timeout_ms: u64,
) -> Result<String, String> {
    let orig_snap = crate::vm_snapshot_host::get_snapshot(name)
        .ok_or_else(|| format_joined_3("unknown snapshot '", name, "'"))?;
    let tsc_hz = crate::cpu::tsc_hz().max(1);
    let tsc_to_us = |dt: u64| -> u64 { ((dt as u128) * 1_000_000u128 / (tsc_hz as u128)) as u64 };

    let mut disk_bytes_len = 0usize;
    let mut disk_encode_us = 0u64;
    let mut disk_decode_us = 0u64;
    let active_snap = if disk_roundtrip {
        let t0 = unsafe { core::arch::x86_64::_rdtsc() };
        let bytes = orig_snap.to_disk_bytes()?;
        disk_encode_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t0));
        disk_bytes_len = bytes.len();
        let t1 = unsafe { core::arch::x86_64::_rdtsc() };
        let reloaded = crate::vm_snapshot_host::LiveVmSnapshot::from_disk_bytes(&bytes)?;
        disk_decode_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t1));
        reloaded
    } else {
        Arc::clone(&orig_snap)
    };

    // The clone must change no chunk of the snapshot.
    let chunks_before = orig_snap.manifest_with_hashes().chunks;
    let restore_gen = orig_snap.clones_spawned.load(Ordering::Relaxed) + 1;
    let cookie = crate::vm_snapshot_host::make_fresh_cookie(restore_gen, open_url, open_file);
    let blk_ro = match blk_ro_path {
        Some(p) if !p.is_empty() => {
            crate::svm_mmio::BlkBacking::File(crate::svm_mmio::GuestDiskFile::open_later(p).await?)
        }
        _ => crate::svm_mmio::BlkBacking::Slice(&[]),
    };
    let t_run0 = unsafe { core::arch::x86_64::_rdtsc() };
    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib: active_snap.manifest.mem_mib as usize,
                load_gpa: 0x0100_0000,
                entry_gpa: 0x0100_0200,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0,
                linux_gdt: true,
                image: &[],
                input_events: &[],
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: 4_000_000,
                deadline_ns: Some(
                    crate::cpu::now_nanos()
                        .saturating_add(timeout_ms.clamp(1_000, 180_000) * 1_000_000),
                ),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |_| {},
            |_| {},
            true,
            None,
            RunGuestExtras {
                asked_ns: 0,
                demand_premap: None,
                storage_service: None,
                snapshot_capture: None,
                smp_snapshot_capture: None,
                snapshot_restore: Some((Arc::clone(&active_snap), cookie.clone())),
                ..Default::default()
            },
        )
        .await?
    };
    let total_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_run0));
    if disk_roundtrip {
        orig_snap.clones_spawned.fetch_add(1, Ordering::Relaxed);
        orig_snap.record_cow_faults(res.cow_faults);
    }
    let snapshot_intact = orig_snap.manifest_with_hashes().chunks == chunks_before;

    let ok = res.shutdown == Some(0) && snapshot_intact && !res.timed_out;
    let mut out = String::with_capacity(384 + res.serial_out.len().min(2048));
    write_snapshot_restore_json_into(
        &mut out,
        &SnapshotRestoreJsonView {
            ok,
            name,
            restore_gen,
            fork_us: res.fork_us,
            total_us,
            cow_faults: res.cow_faults,
            demand_faults: res.demand_faults,
            exits: u64::from(res.total_exits),
            shutdown: res.shutdown,
            timed_out: res.timed_out,
            disk_roundtrip,
            disk_bytes: disk_bytes_len,
            disk_encode_us,
            disk_decode_us,
            snapshot_intact,
            epoch_secs: cookie.epoch_secs,
            rng0: cookie.rng64[0],
            serial_out: &res.serial_out,
        },
    );
    Ok(out)
}
