use alloc::string::String;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{EptMemoryType, EptPageSize, EptPermissions, EptSpan};
use cranos_runtime::vtx_pci_smp_linux::{
    VTX_BALLOON_GSI, VTX_BALLOON_MMIO_GPA, VTX_BALLOON_QUEUE_DEFLATE, VTX_BALLOON_QUEUE_INFLATE,
    VtxVirtioBalloon, VtxVirtioBalloonSnapshot,
};

use crate::vtx::ept::{EptTable, SparseVmFramesGuard};
use crate::{cpu, mem};

use super::runner::{VTX_PSB_BALLOON_CHUNKS, VTX_PSB_LINUX_CHUNKS};

pub(super) struct BalloonStageResult {
    pub(super) balloon_snapshot_bytes: usize,
    pub(super) balloon_snapshot_crc_ok: bool,
    pub(super) inflate_us: u64,
    pub(super) deflate_us: u64,
    pub(super) reclaimed_pages: u32,
    pub(super) reclaimed_2m_chunks: u32,
    pub(super) restored_2m_chunks: u32,
    pub(super) lazy_unmap_splits: usize,
    pub(super) arena_bytes_before_inflate: usize,
    pub(super) arena_bytes_after_inflate: usize,
    pub(super) arena_bytes_after_deflate: usize,
    pub(super) deflate_writeback_ok: bool,
    pub(super) ept_unmap_err: Option<String>,
    pub(super) ept_remap_err: Option<String>,
}

pub(super) fn run_balloon_reclaim_stage(
    sparse: SparseVmFramesGuard,
    shared_ept: &mut EptTable,
    linux_ram_bytes: usize,
) -> (SparseVmFramesGuard, BalloonStageResult) {
    let arena_bytes_before_inflate = mem::vm_arena_used_bytes();
    let scratch_base = ((VTX_PSB_LINUX_CHUNKS + VTX_PSB_BALLOON_CHUNKS) as u64) * PAGE_2M; // 0x0900_0000
    let partial_gpa = scratch_base + 0x0010_0000; // 0x0910_0000 (inside chunk #72 -> lazy 2M->4K split!)
    let partial_pfn = (partial_gpa / PAGE_4K) as u32;
    let first_balloon_pfn = ((VTX_PSB_LINUX_CHUNKS as u64) * PAGE_2M / PAGE_4K) as u32; // 32768
    let total_balloon_pfns = (VTX_PSB_BALLOON_CHUNKS * 512) as u32 + 1; // 4,097 PFNs!

    let mut balloon = VtxVirtioBalloon::new(
        VTX_BALLOON_MMIO_GPA,
        VTX_BALLOON_GSI,
        sparse.total_bytes(),
        linux_ram_bytes as u64,
    );
    balloon.mmio_write(0x70, 4, 0x04); // VIRTIO_STATUS_DRIVER_OK
    let setup_vq = |dev: &mut VtxVirtioBalloon, q: u32, desc: u64, avail: u64, used: u64| {
        dev.mmio_write(0x30, 4, q);
        dev.mmio_write(0x38, 4, 16);
        dev.mmio_write(0x80, 4, desc as u32);
        dev.mmio_write(0x84, 4, (desc >> 32) as u32);
        dev.mmio_write(0x90, 4, avail as u32);
        dev.mmio_write(0x94, 4, (avail >> 32) as u32);
        dev.mmio_write(0xA0, 4, used as u32);
        dev.mmio_write(0xA4, 4, (used >> 32) as u32);
        dev.mmio_write(0x44, 4, 1);
    };
    let desc_inf = scratch_base + 0x1000;
    let avail_inf = scratch_base + 0x2000;
    let used_inf = scratch_base + 0x3000;
    let desc_def = scratch_base + 0x4000;
    let avail_def = scratch_base + 0x5000;
    let used_def = scratch_base + 0x6000;
    let pfn_arr_gpa = scratch_base + 0x10000; // 4097 * 4 = 16,388 bytes cleanly inside scratch page!
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_INFLATE,
        desc_inf,
        avail_inf,
        used_inf,
    );
    setup_vq(
        &mut balloon,
        VTX_BALLOON_QUEUE_DEFLATE,
        desc_def,
        avail_def,
        used_def,
    );
    balloon.set_target_pages(total_balloon_pfns);

    // Populate guest PFN array (4,096 PFNs across chunks 64..72 + 1 partial PFN in chunk 72).
    for i in 0u32..(VTX_PSB_BALLOON_CHUNKS as u32 * 512) {
        let pfn = first_balloon_pfn + i;
        sparse.write_gpa(pfn_arr_gpa + u64::from(i) * 4, &pfn.to_le_bytes());
    }
    sparse.write_gpa(
        pfn_arr_gpa + u64::from(VTX_PSB_BALLOON_CHUNKS as u32 * 512) * 4,
        &partial_pfn.to_le_bytes(),
    );
    write_vq_entry(
        &sparse,
        pfn_arr_gpa,
        total_balloon_pfns,
        desc_inf,
        avail_inf,
    );

    let sparse_cell = core::cell::RefCell::new(sparse);
    let splits_before = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let inf_t0 = cpu::now_nanos();
    let mut reclaimed_2m_chunks = 0u32;
    let mut ept_unmap_err: Option<String> = None;
    let inf_res = balloon.process_inflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_unmap_err.is_none()
                && let Err(err) = shared_ept.unmap_4k(gpa_4k)
            {
                ept_unmap_err = Some(err);
            }
        },
        |chunk_idx| {
            if sparse_cell.borrow_mut().free_chunk_2m(chunk_idx) {
                reclaimed_2m_chunks += 1;
            }
        },
    );
    let inflate_us = cpu::now_nanos().saturating_sub(inf_t0) / 1_000;
    let splits_after = shared_ept
        .hugepage_stats(sparse_cell.borrow().total_bytes(), 0)
        .lazy_splits_2m_to_4k;
    let lazy_unmap_splits = splits_after.saturating_sub(splits_before);
    let arena_bytes_after_inflate = mem::vm_arena_used_bytes();

    // Capture & verify CRNVTXB1 balloon snapshot while 16 MiB is actively reclaimed!
    let balloon_snap = balloon.capture_snapshot();
    let balloon_blob = balloon_snap.encode();
    let balloon_snapshot_crc_ok =
        VtxVirtioBalloonSnapshot::decode(&balloon_blob).is_ok_and(|dec| dec == balloon_snap);

    // Deflate all 4,097 pages -> re-allocate fresh zeroed 2 MiB frames + remap EPT + verify!
    write_vq_entry(
        &sparse_cell.borrow(),
        pfn_arr_gpa,
        total_balloon_pfns,
        desc_def,
        avail_def,
    );
    let def_t0 = cpu::now_nanos();
    let mut ept_remap_err: Option<String> = None;
    let mut restored_2m_chunks = 0u32;
    let def_res = balloon.process_deflate_queue(
        |g, d| sparse_cell.borrow().read_gpa(g, d),
        |g, s| sparse_cell.borrow().write_gpa(g, s),
        |gpa_4k| {
            if ept_remap_err.is_some() {
                return;
            }
            let chunk = (gpa_4k / PAGE_2M) as usize;
            let off = gpa_4k & (PAGE_2M - 1);
            let hpa_opt = sparse_cell.borrow().frames.get(chunk).copied().flatten();
            if let Some(base_hpa) = hpa_opt
                && let Err(err) = shared_ept.map_span(EptSpan {
                    guest_gpa: gpa_4k,
                    host_hpa: base_hpa + off,
                    page_size: EptPageSize::Page4K,
                    page_count: 1,
                    memory_type: EptMemoryType::WriteBack,
                    permissions: EptPermissions::RWX,
                    ignore_pat: false,
                })
            {
                ept_remap_err = Some(err);
            }
        },
        |chunk_idx| {
            if sparse_cell
                .borrow_mut()
                .restore_chunk_2m(chunk_idx)
                .is_some()
            {
                restored_2m_chunks += 1;
            }
        },
    );
    let deflate_us = cpu::now_nanos().saturating_sub(def_t0) / 1_000;
    let arena_bytes_after_deflate = mem::vm_arena_used_bytes();
    let sparse = sparse_cell.into_inner();

    let deflate_writeback_ok = ept_unmap_err.is_none()
        && ept_remap_err.is_none()
        && inf_res.pages_changed == total_balloon_pfns
        && def_res.pages_changed == total_balloon_pfns
        && restored_2m_chunks == VTX_PSB_BALLOON_CHUNKS as u32
        && verify_restored_writeback(&sparse, shared_ept, partial_gpa);

    (
        sparse,
        BalloonStageResult {
            balloon_snapshot_bytes: balloon_blob.len(),
            balloon_snapshot_crc_ok,
            inflate_us,
            deflate_us,
            reclaimed_pages: inf_res.pages_changed,
            reclaimed_2m_chunks,
            restored_2m_chunks,
            lazy_unmap_splits,
            arena_bytes_before_inflate,
            arena_bytes_after_inflate,
            arena_bytes_after_deflate,
            deflate_writeback_ok,
            ept_unmap_err,
            ept_remap_err,
        },
    )
}

fn write_vq_entry(
    sparse: &SparseVmFramesGuard,
    pfn_arr_gpa: u64,
    total_balloon_pfns: u32,
    desc_base: u64,
    avail_base: u64,
) {
    let mut d = [0u8; 16];
    d[0..8].copy_from_slice(&pfn_arr_gpa.to_le_bytes());
    d[8..12].copy_from_slice(&(total_balloon_pfns * 4).to_le_bytes());
    sparse.write_gpa(desc_base, &d);
    sparse.write_gpa(avail_base + 2, &1u16.to_le_bytes());
    sparse.write_gpa(avail_base + 4, &0u16.to_le_bytes());
}

fn verify_restored_writeback(
    sparse: &SparseVmFramesGuard,
    shared_ept: &EptTable,
    partial_gpa: u64,
) -> bool {
    for c in 0..VTX_PSB_BALLOON_CHUNKS {
        let gpa = ((VTX_PSB_LINUX_CHUNKS + c) as u64) * PAGE_2M + 0x2000;
        let sentinel = 0xBA11_0000_0000_0000u64 | (c as u64);
        let mut before = [0u8; 8];
        let mut after = [0u8; 8];
        let mapped = shared_ept.lookup_leaf(gpa).is_some();
        let read_ok = sparse.read_gpa(gpa, &mut before);
        let write_ok = sparse.write_gpa(gpa, &sentinel.to_le_bytes());
        let back_ok = sparse.read_gpa(gpa, &mut after);
        if !mapped
            || !read_ok
            || !write_ok
            || !back_ok
            || u64::from_le_bytes(before) != 0
            || u64::from_le_bytes(after) != sentinel
        {
            return false;
        }
    }
    // Also verify the partial 4 KiB split page at `partial_gpa`!
    let mut p_after = [0u8; 8];
    let p_sentinel = 0x5171_4B00_C4A0_0015u64;
    shared_ept.lookup_leaf(partial_gpa).is_some()
        && sparse.write_gpa(partial_gpa, &p_sentinel.to_le_bytes())
        && sparse.read_gpa(partial_gpa, &mut p_after)
        && u64::from_le_bytes(p_after) == p_sentinel
}
