use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::npt_plan::PAGE_2M;
use cranos_runtime::vm_snapshot::{DeviceSnapshot, SegmentSnapshot, VcpuSnapshot};

use crate::mem;
use crate::npt::NptTable;
use crate::svm::EFER_SVME;
use crate::vm_snapshot_host::snapshot::LiveVmSnapshot;

const GUEST_RAM_BYTES: usize = 64 * 1024 * 1024;
pub(super) const ACTIVE_CHUNKS: usize = 16; // 32 MiB active out of 64 MiB guest RAM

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
    0x85, 0xFF, 0x74, 0x02, 0x89, 0x17, 0x31, 0xC0, 0x33, 0x06, 0xC1, 0xC0, 0x05, 0x03, 0x46, 0x04,
    0x81, 0xC6, 0x00, 0x10, 0x00, 0x00, 0x49, 0x75, 0xEF, 0x0F, 0x01, 0xD9, 0xF4,
];

pub(super) struct SparseGuard(pub(super) SparseVmId);

impl Drop for SparseGuard {
    fn drop(&mut self) {
        let _ = mem::release_all_sparse_guest_frames(self.0);
    }
}

pub(super) fn tsc_to_us(dt: u64, tsc_hz: u64) -> u64 {
    ((dt as u128) * 1_000_000u128 / (tsc_hz as u128)) as u64
}

pub(super) fn pattern_word(chunk_idx: usize, page_in_chunk: usize, slot: u32) -> u32 {
    let base = ((chunk_idx as u32) << 16) ^ ((page_in_chunk as u32) << 4) ^ slot;
    base.wrapping_mul(0x9E37_79B1).wrapping_add(0xC4A0_0001)
}

pub(super) fn expected_checksum(mutated_chunk: Option<usize>, mutated_val: u32) -> u32 {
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

pub(super) fn capture_bench_snapshot(tsc_hz: u64) -> Result<(Arc<LiveVmSnapshot>, u64), String> {
    let src_vm_id = mem::next_sparse_vm_id();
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
    let capture_us = tsc_to_us(
        unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_cap0),
        tsc_hz,
    );

    // Free source VM frames completely — proving clones depend ONLY on the immutable snapshot.
    drop(src_npt);
    drop(src_guard);
    Ok((snap, capture_us))
}
