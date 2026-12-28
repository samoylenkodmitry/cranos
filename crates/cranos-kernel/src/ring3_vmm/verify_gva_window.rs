use alloc::vec::Vec;

use cranos_runtime::ring3_vmm::{
    GVA_WALK_FLAG_LA57, GVA_WALK_FLAG_USER, GVA_WALK_FLAG_WRITE, GvaLeafPageSize,
    GvaWalkFaultReason, RING3_VMM_WINDOW_EVENT_RING_CAP, Ring3GvaWalkEntry, Ring3GvaWalkReply,
    Ring3WindowEventReply, Ring3WindowSurfaceReply, WINDOW_FMT_ARGB8888,
};
use cranos_runtime::worker::{EACCES, EAGAIN, EFAULT, EINVAL};

use super::slot::VmmServiceSlot;

pub(super) fn verify_gva_walk_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u64, u64), &'static str> {
    let ram_limit = 4u64 << 30;
    let cr3 = 0x0010_0000u64;
    let pwu = 0x7u64; // PRESENT | WRITABLE | USER

    // 1. 4-level 4 KiB user read/write walk.
    let gva4k = 0x0000_0000_0040_2345u64; // PML4[0], PDPT[0], PD[2], PT[2], off=0x345
    let pts_4k = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3,
            pte_value: 0x0010_1000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_1000,
            pte_value: 0x0010_2000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_2000 + 2 * 8,
            pte_value: 0x0010_3000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_3000 + 2 * 8,
            pte_value: 0x0055_0000 | pwu,
        },
    ];
    Ring3GvaWalkReply::encode_request(
        GVA_WALK_FLAG_WRITE | GVA_WALK_FLAG_USER,
        cr3,
        gva4k,
        ram_limit,
        &pts_4k,
        req,
    )
    .map_err(|_| "walk4k_encode")?;
    let w4k = slot.call_ring3(req, None).map_err(|_| "walk4k_call")?;
    let r4k = Ring3GvaWalkReply::decode(&w4k.payload).ok_or("walk4k_decode")?;
    if w4k.status != 0
        || r4k.cpl != 3
        || r4k.levels_walked != 4
        || r4k.page_size != GvaLeafPageSize::Page4KiB
        || r4k.gpa != 0x0055_0345
    {
        return Err("walk4k_mismatch");
    }

    // 2. 4-level 2 MiB huge page walk.
    let gva2m = 0x0000_0000_0061_2345u64; // PML4[0], PDPT[0], PD[3], off=0x01_2345
    let pts_2m = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3,
            pte_value: 0x0010_1000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_1000,
            pte_value: 0x0010_2000 | pwu,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_2000 + 3 * 8,
            pte_value: 0x0200_0000 | 0x80 | pwu,
        },
    ];
    Ring3GvaWalkReply::encode_request(GVA_WALK_FLAG_USER, cr3, gva2m, ram_limit, &pts_2m, req)
        .map_err(|_| "walk2m_encode")?;
    let w2m = slot.call_ring3(req, None).map_err(|_| "walk2m_call")?;
    let r2m = Ring3GvaWalkReply::decode(&w2m.payload).ok_or("walk2m_decode")?;
    if w2m.status != 0
        || r2m.cpl != 3
        || r2m.levels_walked != 3
        || r2m.page_size != GvaLeafPageSize::Page2MiB
        || r2m.gpa != 0x0201_2345
    {
        return Err("walk2m_mismatch");
    }

    // 3. 4-level 1 GiB huge page walk in kernel high half (0xFFFF_8000_4000_0ABC).
    let gva1g = 0xFFFF_8000_4000_0ABCu64; // PML4[256], PDPT[1], off=0x0ABC
    let pts_1g = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3 + 256 * 8,
            pte_value: 0x0010_4000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0010_4000 + 8,
            pte_value: 0x4000_0000 | 0x80 | 0x3,
        },
    ];
    Ring3GvaWalkReply::encode_request(GVA_WALK_FLAG_WRITE, cr3, gva1g, ram_limit, &pts_1g, req)
        .map_err(|_| "walk1g_encode")?;
    let w1g = slot.call_ring3(req, None).map_err(|_| "walk1g_call")?;
    let r1g = Ring3GvaWalkReply::decode(&w1g.payload).ok_or("walk1g_decode")?;
    if w1g.status != 0
        || r1g.cpl != 3
        || r1g.levels_walked != 2
        || r1g.page_size != GvaLeafPageSize::Page1GiB
        || r1g.gpa != 0x4000_0ABC
    {
        return Err("walk1g_mismatch");
    }

    // 4. 5-level (CR4.LA57) 57-bit canonical walk (0xFF00_0000_0000_1777).
    let gva_la57 = 0xFF00_0000_0000_1777u64; // PML5[256], PML4[0], PDPT[0], PD[0], PT[1], off=0x777
    let pts_la57 = [
        Ring3GvaWalkEntry {
            entry_gpa: cr3 + 256 * 8,
            pte_value: 0x0011_0000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_0000,
            pte_value: 0x0011_1000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_1000,
            pte_value: 0x0011_2000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_2000,
            pte_value: 0x0011_3000 | 0x3,
        },
        Ring3GvaWalkEntry {
            entry_gpa: 0x0011_3000 + 8,
            pte_value: 0x0077_0000 | 0x3,
        },
    ];
    Ring3GvaWalkReply::encode_request(
        GVA_WALK_FLAG_LA57 | GVA_WALK_FLAG_WRITE,
        cr3,
        gva_la57,
        ram_limit,
        &pts_la57,
        req,
    )
    .map_err(|_| "walk_la57_encode")?;
    let w5 = slot.call_ring3(req, None).map_err(|_| "walk_la57_call")?;
    let r5 = Ring3GvaWalkReply::decode(&w5.payload).ok_or("walk_la57_decode")?;
    if w5.status != 0
        || r5.cpl != 3
        || r5.levels_walked != 5
        || r5.page_size != GvaLeafPageSize::Page4KiB
        || r5.gpa != 0x0077_0777
    {
        return Err("walk_la57_mismatch");
    }

    // 5. Adversarial GVA checks: non-canonical 48-bit, user perm denial on supervisor page,
    //    reserved PS bit at PML4, and translated GPA past guest RAM limit.
    Ring3GvaWalkReply::encode_request(0, cr3, 0x0000_8000_0000_1000, ram_limit, &pts_4k, req)
        .map_err(|_| "walk_nc_encode")?;
    let wnc = slot.call_ring3(req, None).map_err(|_| "walk_nc_call")?;
    let rnc = Ring3GvaWalkReply::decode(&wnc.payload).ok_or("walk_nc_decode")?;
    if wnc.status != EFAULT as i32 || rnc.fault_reason != GvaWalkFaultReason::NonCanonical {
        return Err("walk_nc_not_rejected");
    }

    Ring3GvaWalkReply::encode_request(GVA_WALK_FLAG_USER, cr3, gva1g, ram_limit, &pts_1g, req)
        .map_err(|_| "walk_perm_encode")?;
    let wperm = slot.call_ring3(req, None).map_err(|_| "walk_perm_call")?;
    let rperm = Ring3GvaWalkReply::decode(&wperm.payload).ok_or("walk_perm_decode")?;
    if wperm.status != EACCES as i32 || rperm.fault_reason != GvaWalkFaultReason::PermissionDenied {
        return Err("walk_perm_not_denied");
    }

    let pts_bad_ps = [Ring3GvaWalkEntry {
        entry_gpa: cr3,
        pte_value: 0x0010_1000 | 0x80 | 0x3,
    }];
    Ring3GvaWalkReply::encode_request(0, cr3, gva4k, ram_limit, &pts_bad_ps, req)
        .map_err(|_| "walk_ps_encode")?;
    let wps = slot.call_ring3(req, None).map_err(|_| "walk_ps_call")?;
    let rps = Ring3GvaWalkReply::decode(&wps.payload).ok_or("walk_ps_decode")?;
    if wps.status != EINVAL as i32 || rps.fault_reason != GvaWalkFaultReason::ReservedPsBit {
        return Err("walk_resv_ps_not_rejected");
    }

    Ring3GvaWalkReply::encode_request(0, cr3, gva4k, 0x0050_0000, &pts_4k, req)
        .map_err(|_| "walk_oob_encode")?;
    let woob = slot.call_ring3(req, None).map_err(|_| "walk_oob_call")?;
    let roob = Ring3GvaWalkReply::decode(&woob.payload).ok_or("walk_oob_decode")?;
    if woob.status != EFAULT as i32 || roob.fault_reason != GvaWalkFaultReason::GpaOutOfBounds {
        return Err("walk_oob_not_rejected");
    }

    Ok((r4k.gpa, r5.gpa))
}

pub(super) fn verify_window_transport_suite(
    slot: &mut VmmServiceSlot,
    req: &mut Vec<u8>,
) -> Result<(u32, u64, u32), &'static str> {
    // 1. Valid 1280x720 ARGB8888 surface at unaligned offset +0x200.
    Ring3WindowSurfaceReply::encode_present_request(
        WINDOW_FMT_ARGB8888,
        1280,
        720,
        1280 * 4,
        0x0000_7F00_0000_0200,
        req,
    );
    let p_ok = slot.call_ring3(req, None).map_err(|_| "win_present_call")?;
    let p_rep = Ring3WindowSurfaceReply::decode(&p_ok.payload).ok_or("win_present_decode")?;
    if p_ok.status != 0
        || p_rep.cpl != 3
        || !p_rep.accepted
        || p_rep.row_bytes != 5120
        || p_rep.total_bytes != 3_686_400
        || p_rep.page_count != 901
    {
        return Err("win_present_mismatch");
    }

    // 2. Adversarial window geometries must fail closed inside Ring 3 (-EINVAL).
    for (fmt, w, h, stride, gva) in [
        (
            WINDOW_FMT_ARGB8888,
            0u32,
            720u32,
            5120u32,
            0x0000_1000_0000u64,
        ),
        (WINDOW_FMT_ARGB8888, 4096, 720, 4096 * 4, 0x0000_1000_0000),
        (
            WINDOW_FMT_ARGB8888,
            1280,
            720,
            1280 * 4 - 4,
            0x0000_1000_0000,
        ),
        (
            WINDOW_FMT_ARGB8888,
            1280,
            720,
            1280 * 4,
            0x0000_8000_0000_0000,
        ),
        (
            WINDOW_FMT_ARGB8888,
            1280,
            720,
            1280 * 4,
            0x0000_7FFF_FFFF_F000,
        ),
        (2, 640, 480, 640 * 4, 0x0000_1000_0000),
    ] {
        Ring3WindowSurfaceReply::encode_present_request(fmt, w, h, stride, gva, req);
        let rej = slot.call_ring3(req, None).map_err(|_| "win_rej_call")?;
        let r = Ring3WindowSurfaceReply::decode(&rej.payload).ok_or("win_rej_decode")?;
        if rej.status != EINVAL as i32 || r.cpl != 3 || r.accepted {
            return Err("win_bad_geometry_not_rejected");
        }
    }

    // 3. Input event FIFO push/poll + 32-slot full backpressure (-EAGAIN) + clean drain.
    let sample_events = [
        0x0100_0000_0010_0020u64,
        0x0200_0000_0000_001Eu64,
        0x0300_0000_0040_0080u64,
    ];
    for &ev in &sample_events {
        Ring3WindowEventReply::encode_push_event(ev, req);
        let pr = slot.call_ring3(req, None).map_err(|_| "win_push_call")?;
        let rep = Ring3WindowEventReply::decode(&pr.payload).ok_or("win_push_decode")?;
        if pr.status != 0 || rep.cpl != 3 || rep.event != ev {
            return Err("win_push_mismatch");
        }
    }
    for &expected_ev in &sample_events {
        Ring3WindowEventReply::encode_poll_event(req);
        let po = slot.call_ring3(req, None).map_err(|_| "win_poll_call")?;
        let rep = Ring3WindowEventReply::decode(&po.payload).ok_or("win_poll_decode")?;
        if po.status != 0 || rep.cpl != 3 || rep.event != expected_ev {
            return Err("win_poll_fifo_mismatch");
        }
    }
    // Empty poll must return 0 (HC_WINDOW_POLL_EVENT idle).
    Ring3WindowEventReply::encode_poll_event(req);
    let empty = slot
        .call_ring3(req, None)
        .map_err(|_| "win_empty_poll_call")?;
    let empty_rep = Ring3WindowEventReply::decode(&empty.payload).ok_or("win_empty_poll_decode")?;
    if empty.status != 0 || empty_rep.event != 0 || empty_rep.pending_count != 0 {
        return Err("win_empty_poll_mismatch");
    }

    // Fill all 32 slots and confirm 33rd returns -EAGAIN with dropped_count >= 1.
    for i in 1..=(RING3_VMM_WINDOW_EVENT_RING_CAP as u64) {
        Ring3WindowEventReply::encode_push_event(0xAA00_0000 + i, req);
        let pr = slot.call_ring3(req, None).map_err(|_| "win_fill_call")?;
        if pr.status != 0 {
            return Err("win_fill_failed");
        }
    }
    Ring3WindowEventReply::encode_push_event(0xBB00_0001, req);
    let full = slot.call_ring3(req, None).map_err(|_| "win_full_call")?;
    let full_rep = Ring3WindowEventReply::decode(&full.payload).ok_or("win_full_decode")?;
    if full.status != EAGAIN as i32 || full_rep.cpl != 3 || full_rep.dropped_count == 0 {
        return Err("win_full_not_eagain");
    }
    for i in 1..=(RING3_VMM_WINDOW_EVENT_RING_CAP as u64) {
        Ring3WindowEventReply::encode_poll_event(req);
        let po = slot.call_ring3(req, None).map_err(|_| "win_drain_call")?;
        let rep = Ring3WindowEventReply::decode(&po.payload).ok_or("win_drain_decode")?;
        if po.status != 0 || rep.event != 0xAA00_0000 + i {
            return Err("win_drain_mismatch");
        }
    }

    Ok((p_rep.page_count, p_rep.total_bytes, full_rep.dropped_count))
}
