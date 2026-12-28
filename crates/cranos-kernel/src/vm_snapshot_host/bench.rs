use crate::mem;
use crate::npt::NptTable;
use crate::svm::{
    EFER_SVME, GuestRegs, MSR_EFER, MSR_VM_HSAVE_PA, SAVE_RAX, VMCB_EXITCODE, VMCB_EXITINFO1,
    VMCB_EXITINFO2, VMCB_GUEST_ASID, VMCB_INTERCEPT_EXCEPTIONS, VMCB_INTERCEPT_MISC1,
    VMCB_INTERCEPT_MISC2, VMCB_N_CR3, VMCB_NP_ENABLE, VMCB_TLB_CONTROL, VMEXIT_INTR, VMEXIT_NMI,
    VMEXIT_NPF, VMEXIT_VMMCALL, XsaveState, execute_vmrun_regs, get_or_alloc_pages, rd_u64, rdmsr,
    require_svm_caps, wr_u8, wr_u32, wr_u64, wrmsr,
};
use alloc::string::String;
use alloc::vec;
use core::sync::atomic::{AtomicBool, Ordering};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_memory::SLOTS;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    CowBenchCloneView, CowBenchParallelView, CowBenchSummaryView,
    write_cow_snapshot_bench_json_into,
};
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{DeviceSnapshot, SegmentSnapshot, VcpuSnapshot};

use super::bench_parallel::verify_parallel_cow_races;
use super::cache::{delete_snapshot, insert_snapshot};
use super::snapshot::LiveVmSnapshot;
use super::vmcb::restore_vcpu_to_vmcb;

static BENCH_BUSY: AtomicBool = AtomicBool::new(false);

struct CloneRunReport {
    fork_us: u64,
    run_us: u64,
    exit_code: u64,
    guest_eax: u32,
    expected_eax: u32,
    cow_faults: u64,
    demand_faults: u64,
    mutated_word: u32,
    snapshot_word_intact: bool,
    ok: bool,
}

fn pattern_word(chunk_idx: usize, page_in_chunk: usize, slot: u32) -> u32 {
    let base = ((chunk_idx as u32) << 16) ^ ((page_in_chunk as u32) << 4) ^ slot;
    base.wrapping_mul(0x9E37_79B1).wrapping_add(0xC4A0_0001)
}

fn expected_checksum(mutated_chunk: Option<usize>, mutated_val: u32) -> u32 {
    let mut eax = 0u32;
    for chunk_idx in 1..16usize {
        for page in 0..512usize {
            let w0 = if mutated_chunk == Some(chunk_idx) && page == 0 {
                mutated_val
            } else {
                pattern_word(chunk_idx, page, 0)
            };
            let w1 = pattern_word(chunk_idx, page, 1);
            eax ^= w0;
            eax = eax.rotate_left(5);
            eax = eax.wrapping_add(w1);
        }
    }
    eax
}

/// Runs a live bare-metal AMD SVM hardware Copy-on-Write VM snapshot proof:
/// 1. Populates a 64 MiB sparse guest (16 chunks = 32 MiB active) with a 32-bit flat guest
///    program + deterministic pattern across 7,680 4 KiB pages.
/// 2. Captures a SHA-256-verified `CRANSNP1` [`LiveVmSnapshot`] (32 MiB immutable frames).
/// 3. Forks **3 isolated CoW clones** (`CRANSNP1` decode + read-only 2 MiB NPT leaves):
///    - Clone 1 writes `0xCAFE_BABE` into Chunk 2 (`0x0040_0000`) -> 1 hardware CoW NPF.
///    - Clone 2 writes `0xDEAD_BEEF` into Chunk 3 (`0x0060_0000`) -> 1 hardware CoW NPF,
///      must NOT observe Clone 1's write.
///    - Clone 3 reads all 30 MiB with ZERO writes -> 0 CoW NPFs, 0 private frames allocated,
///      exact original checksum across all 7,680 pages.
/// 4. Drops all 3 clones and verifies every private CoW frame is returned to `FramePool`.
pub fn run_cow_snapshot_hardware_bench(keep_snapshot: bool) -> Result<String, String> {
    if BENCH_BUSY.swap(true, Ordering::AcqRel) {
        return Err(String::from("VM snapshot benchmark already running"));
    }
    struct BusyReset;
    impl Drop for BusyReset {
        fn drop(&mut self) {
            BENCH_BUSY.store(false, Ordering::Release);
        }
    }
    let _busy = BusyReset;

    let caps = require_svm_caps()?;
    let pages = get_or_alloc_pages(SLOTS)?;
    let tsc_hz = crate::cpu::tsc_hz().max(1);
    let tsc_to_us = |dt: u64| -> u64 { ((dt as u128) * 1_000_000u128 / (tsc_hz as u128)) as u64 };

    // Remove any stale benchmark snapshot first so `sparse_before` is clean.
    let _ = delete_snapshot("bench-cow-32m");
    let sparse_before = mem::sparse_guest_ram_bytes();

    // 32-bit flat protected-mode guest at GPA 0x1000:
    //   test edi, edi        (85 FF)
    //   jz +2                (74 02)
    //   mov [edi], edx       (89 17)         <- triggers hardware AMD NPT CoW write NPF!
    //   xor eax, eax         (31 C0)
    // loop:
    //   xor eax, [esi]       (33 06)
    //   rol eax, 5           (C1 C0 05)
    //   add eax, [esi+4]     (03 46 04)
    //   add esi, 4096        (81 C6 00 10 00 00)
    //   dec ecx              (49)
    //   jnz loop             (75 EF)
    //   vmmcall              (0F 01 D9)
    //   hlt                  (F4)
    const GUEST_CODE_32: [u8; 29] = [
        0x85, 0xFF, 0x74, 0x02, 0x89, 0x17, 0x31, 0xC0, 0x33, 0x06, 0xC1, 0xC0, 0x05, 0x03, 0x46,
        0x04, 0x81, 0xC6, 0x00, 0x10, 0x00, 0x00, 0x49, 0x75, 0xEF, 0x0F, 0x01, 0xD9, 0xF4,
    ];

    const GUEST_RAM_BYTES: usize = 64 * 1024 * 1024;
    const ACTIVE_CHUNKS: usize = 16; // 32 MiB active out of 64 MiB guest RAM

    let src_vm_id = mem::next_sparse_vm_id();
    struct SparseGuard(SparseVmId);
    impl Drop for SparseGuard {
        fn drop(&mut self) {
            let _ = mem::release_all_sparse_guest_frames(self.0);
        }
    }
    let src_guard = SparseGuard(src_vm_id);
    let src_npt = NptTable::new_guest_ram_sparse(
        GUEST_RAM_BYTES,
        ACTIVE_CHUNKS * (PAGE_2M as usize),
        || mem::alloc_sparse_guest_frame(src_vm_id),
    )?;
    let src_mem = src_npt.mem_table();
    unsafe {
        let _ = src_mem.write_bytes(0x1000, &GUEST_CODE_32);
        for chunk_idx in 1..ACTIVE_CHUNKS {
            let chunk_gpa = (chunk_idx as u64) * PAGE_2M;
            for page in 0..512usize {
                let p_gpa = chunk_gpa + (page as u64) * 4096;
                let w0 = pattern_word(chunk_idx, page, 0);
                let w1 = pattern_word(chunk_idx, page, 1);
                let _ = src_mem.write_bytes(p_gpa, &w0.to_le_bytes());
                let _ = src_mem.write_bytes(p_gpa + 4, &w1.to_le_bytes());
            }
        }
    }

    let code_seg = SegmentSnapshot {
        selector: 0x08,
        attrib: 0x0C9B,
        limit: 0xFFFF_FFFF,
        base: 0,
    };
    let data_seg = SegmentSnapshot {
        selector: 0x10,
        attrib: 0x0C93,
        limit: 0xFFFF_FFFF,
        base: 0,
    };
    let table_seg = SegmentSnapshot {
        selector: 0,
        attrib: 0,
        limit: 0xFFFF,
        base: 0,
    };
    let base_vcpu = VcpuSnapshot {
        vcpu_id: 0,
        rsi: PAGE_2M,
        rcx: ((ACTIVE_CHUNKS - 1) * 512) as u64,
        rip: 0x1000,
        rsp: 0x8000,
        rflags: 0x0002,
        cr0: 0x0011, // PE=1, ET=1 (32-bit flat protected mode, PG=0)
        efer: EFER_SVME,
        g_pat: 0x0007_0406_0007_0406,
        dr6: 0xFFFF_0FF0,
        dr7: 0x0400,
        es: data_seg,
        cs: code_seg,
        ss: data_seg,
        ds: data_seg,
        fs: data_seg,
        gs: data_seg,
        gdtr: table_seg,
        idtr: table_seg,
        ..VcpuSnapshot::default()
    };

    let t_cap0 = unsafe { core::arch::x86_64::_rdtsc() };
    let snap = LiveVmSnapshot::capture_from_npt(
        "bench-cow-32m",
        &src_npt,
        tsc_hz,
        vec![base_vcpu],
        DeviceSnapshot::default(),
    )?;
    let capture_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_cap0));

    // Free source VM frames completely — proving clones depend ONLY on the immutable snapshot.
    drop(src_npt);
    drop(src_guard);

    let run_clone = |asid: u32,
                     target_chunk: Option<usize>,
                     write_val: u32|
     -> Result<CloneRunReport, String> {
        let t_fork0 = unsafe { core::arch::x86_64::_rdtsc() };
        let (mut npt, clone_vm_id) = snap.fork_cow_npt()?;
        let _clone_guard = SparseGuard(clone_vm_id);
        let fork_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_fork0));

        let target_gpa = target_chunk.map_or(0u64, |c| (c as u64) * PAGE_2M);
        let orig_snap_word = target_chunk.map(|c| pattern_word(c, 0, 0)).unwrap_or(0);
        let mut regs = GuestRegs::default();
        let v = pages.vmcb_pa;

        let t_run0 = unsafe { core::arch::x86_64::_rdtsc() };
        unsafe {
            core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
            core::ptr::write_bytes(v as *mut u8, 0, 4096);
            wr_u32(
                v,
                VMCB_INTERCEPT_EXCEPTIONS,
                (1 << 8) | (1 << 13) | (1 << 14),
            );
            wr_u32(
                v,
                VMCB_INTERCEPT_MISC1,
                (1 << 0) | (1 << 1) | (1 << 24) | (1 << 31),
            );
            wr_u32(v, VMCB_INTERCEPT_MISC2, (1 << 0) | (1 << 1));
            let safe_asid = asid.min(caps.nasid.saturating_sub(1)).max(1);
            wr_u32(v, VMCB_GUEST_ASID, safe_asid);
            wr_u8(v, VMCB_TLB_CONTROL, 1);
            wr_u64(v, VMCB_NP_ENABLE, 1);
            wr_u64(v, VMCB_N_CR3, npt.root_pa());
            restore_vcpu_to_vmcb(v, &snap.manifest.vcpus[0], &mut regs);
            regs.rdi = target_gpa;
            regs.rdx = write_val as u64;
        }

        let mut host_fx = XsaveState::reset_default();
        let mut guest_fx = XsaveState::reset_default();
        let orig_efer = unsafe { rdmsr(MSR_EFER) };
        unsafe {
            wrmsr(MSR_EFER, orig_efer | EFER_SVME);
            wrmsr(MSR_VM_HSAVE_PA, pages.hsave_pa);
        }

        let mut exit_code = 0u64;
        for _ in 0..128u32 {
            unsafe {
                execute_vmrun_regs(
                    v,
                    pages.host_vmcb_pa,
                    &mut regs,
                    &mut host_fx,
                    &mut guest_fx,
                );
                wr_u8(v, VMCB_TLB_CONTROL, 0);
            }
            exit_code = unsafe { rd_u64(v, VMCB_EXITCODE) };
            let exit_info1 = unsafe { rd_u64(v, VMCB_EXITINFO1) };
            let exit_info2 = unsafe { rd_u64(v, VMCB_EXITINFO2) };
            match exit_code {
                VMEXIT_INTR | VMEXIT_NMI => continue,
                VMEXIT_NPF => {
                    if (exit_info1 & 0x03) == 0x03 && npt.is_cow_gpa(exit_info2) {
                        let flush_ctrl = if caps.flush_by_asid { 3u8 } else { 1u8 };
                        let handled = npt.fault_cow_write_with(
                            exit_info2,
                            || mem::alloc_sparse_guest_frame(clone_vm_id),
                            || unsafe { wr_u8(v, VMCB_TLB_CONTROL, flush_ctrl) },
                        )?;
                        if handled {
                            continue;
                        }
                    }
                    break;
                }
                _ => break,
            }
        }

        unsafe {
            wrmsr(MSR_VM_HSAVE_PA, 0);
            wrmsr(MSR_EFER, orig_efer);
        }
        let run_us = tsc_to_us(unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_run0));
        let guest_eax = unsafe { rd_u64(v, SAVE_RAX) } as u32;
        let cow_faults = npt.cow_fault_count();
        let demand_faults = npt.demand_fault_count();
        snap.record_cow_faults(cow_faults);

        let expected_eax = expected_checksum(target_chunk, write_val);
        let mutated_word = if let Some(c) = target_chunk {
            let mut b = [0u8; 4];
            let _ = unsafe { npt.mem_table().read_bytes((c as u64) * PAGE_2M, &mut b) };
            u32::from_le_bytes(b)
        } else {
            0
        };
        let snapshot_word_intact = if let Some(c) = target_chunk {
            snap.chunk_frames
                .iter()
                .find(|&&(idx, _)| idx == c)
                .is_some_and(|&(_, ro_hpa)| {
                    let w = unsafe { *(ro_hpa as *const u32) };
                    w == orig_snap_word
                })
        } else {
            true
        };
        let expected_cow = if target_chunk.is_some() { 1 } else { 0 };
        let ok = exit_code == VMEXIT_VMMCALL
            && guest_eax == expected_eax
            && cow_faults == expected_cow
            && demand_faults == 0
            && snapshot_word_intact
            && (target_chunk.is_none() || mutated_word == write_val);

        Ok(CloneRunReport {
            fork_us,
            run_us,
            exit_code,
            guest_eax,
            expected_eax,
            cow_faults,
            demand_faults,
            mutated_word,
            snapshot_word_intact,
            ok,
        })
    };

    let c1 = run_clone(2, Some(2), 0xCAFE_BABE)?;
    let c2 = run_clone(3, Some(3), 0xDEAD_BEEF)?;
    let c3 = run_clone(4, None, 0)?;
    let parallel_cow = verify_parallel_cow_races(&snap)?;

    let sparse_with_snap = mem::sparse_guest_ram_bytes();
    let expected_snap_bytes = ACTIVE_CHUNKS * (PAGE_2M as usize);
    let snap_frames_exact = sparse_with_snap == sparse_before + expected_snap_bytes;

    let manifest_bytes = snap.manifest_bytes;
    let chunks = snap.chunk_frames.len();
    if keep_snapshot {
        insert_snapshot(snap);
    } else {
        drop(snap);
    }
    let sparse_after = mem::sparse_guest_ram_bytes();
    let cleanup_exact = if keep_snapshot {
        sparse_after == sparse_before + expected_snap_bytes
    } else {
        sparse_after == sparse_before
    };
    let all_ok = c1.ok && c2.ok && c3.ok && parallel_cow.ok && snap_frames_exact && cleanup_exact;

    let to_clone_view = |id: u8, write_chunk: Option<u32>, c: &CloneRunReport| CowBenchCloneView {
        id,
        write_chunk,
        fork_us: c.fork_us,
        run_us: c.run_us,
        exit_code: c.exit_code,
        guest_eax: c.guest_eax,
        expected_eax: c.expected_eax,
        cow_faults: c.cow_faults,
        demand_faults: c.demand_faults,
        mutated_word: c.mutated_word,
        snapshot_intact: c.snapshot_word_intact,
        ok: c.ok,
    };
    let clones = [
        to_clone_view(1, Some(2), &c1),
        to_clone_view(2, Some(3), &c2),
        to_clone_view(3, None, &c3),
    ];
    let view = CowBenchSummaryView {
        ok: all_ok,
        chunks,
        manifest_bytes,
        capture_us,
        flush_by_asid: caps.flush_by_asid,
        sparse_before_bytes: sparse_before,
        sparse_with_snap_bytes: sparse_with_snap,
        sparse_after_bytes: sparse_after,
        snap_frames_exact,
        cleanup_exact,
        parallel: CowBenchParallelView {
            workers: parallel_cow.workers,
            barrier_timeouts: parallel_cow.barrier_timeouts,
            diff_ok: parallel_cow.diff_ok,
            same_cow_wins: parallel_cow.same_cow_wins,
            same_cow_losses: parallel_cow.same_cow_losses,
            same_cow_exact_frame: parallel_cow.same_cow_exact_frame,
            span_detected: parallel_cow.span_detected,
            span_cleared: parallel_cow.span_cleared,
            span_private_kept: parallel_cow.span_private_kept,
            same_demand_wins: parallel_cow.same_demand_wins,
            same_demand_losses: parallel_cow.same_demand_losses,
            same_demand_exact_frame: parallel_cow.same_demand_exact_frame,
            cleanup_exact: parallel_cow.cleanup_exact,
            ok: parallel_cow.ok,
        },
        clones: &clones,
    };
    let mut out = String::with_capacity(1024);
    write_cow_snapshot_bench_json_into(&view, &mut out);
    Ok(out)
}
