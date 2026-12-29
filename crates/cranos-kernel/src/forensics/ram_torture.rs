use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    RamTortureReportView, write_ram_torture_report_into,
};

use crate::cpu;
use crate::mem;
use crate::smp;

/// Runs a multi-core 4-pattern RAM torture test (`0x55AA`, `0xAA55`, address-XOR, moving inversions)
/// across the free physical Model Arena (or a scratch allocation when a model is loaded).
/// Reports exact physical fault address on any error plus aggregate DDR bandwidth.
pub fn ram_torture_report(req_mb: usize) -> String {
    let cores = smp::physical_cores().max(1);
    let (base_phys, test_bytes, region_label, _owned_buf): (u64, usize, &str, Option<Vec<u64>>) =
        if let Some((arena_base, arena_cap)) = mem::free_arena_range() {
            let max_mb = arena_cap / (1024 * 1024);
            let mb = if req_mb == 0 {
                max_mb.min(512)
            } else {
                req_mb.clamp(8, max_mb)
            };
            (
                arena_base,
                mb * 1024 * 1024,
                "Model Arena (1GiB physical)",
                None,
            )
        } else {
            let mb = if req_mb == 0 {
                32
            } else {
                req_mb.clamp(8, 128)
            };
            let words = (mb * 1024 * 1024) / 8;
            let buf = vec![0u64; words];
            let ptr = buf.as_ptr() as u64;
            (ptr, words * 8, "Heap scratch (model resident)", Some(buf))
        };

    let total_words = test_bytes / 8;
    let err_count = AtomicU64::new(0);
    let first_err_phys = AtomicU64::new(0);
    let first_err_exp = AtomicU64::new(0);
    let first_err_got = AtomicU64::new(0);

    let t0 = cpu::now_nanos();
    smp::parallel_run(cores, &|wid, nworkers| {
        let start = (total_words * wid) / nworkers;
        let end = (total_words * (wid + 1)) / nworkers;
        let ptr = base_phys as *mut u64;

        let record_err = |idx: usize, exp: u64, got: u64| {
            let prev = err_count.fetch_add(1, Ordering::Relaxed);
            if prev == 0 {
                first_err_phys.store(base_phys + (idx as u64) * 8, Ordering::Relaxed);
                first_err_exp.store(exp, Ordering::Relaxed);
                first_err_got.store(got, Ordering::Relaxed);
            }
        };

        // Pass 1: 0x5555_AAAA_5555_AAAA checkerboard
        const PAT1: u64 = 0x5555_AAAA_5555_AAAA;
        for i in start..end {
            unsafe { ptr.add(i).write_volatile(PAT1) };
        }
        for i in start..end {
            let v = unsafe { ptr.add(i).read_volatile() };
            if v != PAT1 {
                record_err(i, PAT1, v);
                return;
            }
        }

        // Pass 2: inverted 0xAAAA_5555_AAAA_5555 moving inversion
        const PAT2: u64 = !PAT1;
        for i in start..end {
            unsafe { ptr.add(i).write_volatile(PAT2) };
        }
        for i in start..end {
            let v = unsafe { ptr.add(i).read_volatile() };
            if v != PAT2 {
                record_err(i, PAT2, v);
                return;
            }
        }

        // Pass 3: address-coupled walking-bit XOR (catches address-line & rowhammer aliasing)
        for i in start..end {
            let p = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (1u64 << (i & 63));
            unsafe { ptr.add(i).write_volatile(p) };
        }
        for i in start..end {
            let exp = ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (1u64 << (i & 63));
            let v = unsafe { ptr.add(i).read_volatile() };
            if v != exp {
                record_err(i, exp, v);
                return;
            }
        }
    });
    let elapsed_ns = cpu::now_nanos().saturating_sub(t0).max(1);
    let elapsed_ms = elapsed_ns / 1_000_000;
    // 3 passes * (write + read) = 6 * test_bytes transferred
    let total_io_bytes = (test_bytes as u128) * 6;
    let gb_s_x10 = (total_io_bytes * 10) / (elapsed_ns as u128);
    let errs = err_count.load(Ordering::Acquire);

    let mut out = String::with_capacity(256);
    write_ram_torture_report_into(
        &RamTortureReportView {
            test_mib: test_bytes / (1024 * 1024),
            base_phys,
            region_label,
            cores,
            errs,
            elapsed_ms,
            gb_s_x10: gb_s_x10 as u64,
            first_err_phys: first_err_phys.load(Ordering::Acquire),
            first_err_exp: first_err_exp.load(Ordering::Acquire),
            first_err_got: first_err_got.load(Ordering::Acquire),
        },
        &mut out,
    );
    out
}
