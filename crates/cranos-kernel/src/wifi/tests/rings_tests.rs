extern crate alloc;
use alloc::vec::Vec;

use super::*;

#[test]
fn rx_ring_prime_same_batch_duplicate_short_batches_and_aligned_suffix() {
    // 1. Prime on N=16 publishes exactly 8 buffers (0..8) with initial trigger 8;
    //    unprimed reserve IDs (8..16) remain HostOwned and cannot be accepted.
    let mut ring = RxRingState::<16>::new();
    let mut primed = Vec::new();
    let init_trg = ring.prime(|slot, id| primed.push((slot, id)));
    assert_eq!(init_trg, 8);
    assert_eq!(primed.len(), 8);
    assert_eq!(ring.published_widx(), 8);
    assert_eq!(ring.free_wr(), 8);
    assert_eq!(ring.pending_count(), 0);
    for id in 0..8 {
        assert_eq!(ring.owner(id), Some(RxBufOwner::InHw));
    }
    for id in 8..16 {
        assert_eq!(ring.owner(id), Some(RxBufOwner::HostOwned));
    }

    // 2. Duplicate rbid inside the SAME batch ([3, 1, 3]) must execute only [3, 1] once,
    //    count 1 invalid return, NOT ring doorbell (< 8 pending), and keep [3, 1] PendingPublish.
    let mut used = [0u32; 16];
    used[0] = 3 | (1 << 16);
    used[1] = 1;
    used[2] = 3;
    let mut parsed = Vec::new();
    let mut staged = Vec::new();
    let mut doorbells = Vec::new();
    let trg = ring.consume_used(
        3,
        |slot| used[slot],
        |rbid| parsed.push(rbid),
        |free_slot, rbid| staged.push((free_slot, rbid)),
        |widx| doorbells.push(widx),
    );
    assert_eq!(parsed, [3, 1]);
    assert_eq!(staged, [(8, 3), (9, 1)]);
    assert_eq!(ring.invalid_returns, 1);
    assert_eq!(trg, None);
    assert!(doorbells.is_empty());
    assert_eq!(ring.published_widx(), 8);
    assert_eq!(ring.free_wr(), 10);
    assert_eq!(ring.pending_count(), 2);
    assert_eq!(ring.owner(3), Some(RxBufOwner::PendingPublish));
    assert_eq!(ring.owner(1), Some(RxBufOwner::PendingPublish));

    // 3. Cross-batch duplicate across pending publication + unprimed ID (9) + out-of-range ID
    //    must all be rejected while valid IDs accumulate toward the 8-aligned boundary.
    used[3] = 3; // still PendingPublish -> rejected
    used[4] = 9; // unprimed HostOwned -> rejected
    used[5] = 0x0FFF; // out of range -> rejected
    used[6] = 5; // valid
    used[7] = 0; // valid
    parsed.clear();
    staged.clear();
    let trg2 = ring.consume_used(
        8,
        |slot| used[slot],
        |rbid| parsed.push(rbid),
        |free_slot, rbid| staged.push((free_slot, rbid)),
        |widx| doorbells.push(widx),
    );
    assert_eq!(parsed, [5, 0]);
    assert_eq!(staged, [(10, 5), (11, 0)]);
    assert_eq!(ring.invalid_returns, 4);
    assert_eq!(trg2, None);
    assert_eq!(ring.pending_count(), 4);

    // 4. Complete the remaining 4 primed IDs [2, 4, 6, 7] -> pending reaches 8 -> publishes
    //    doorbell 0 (wrapping 8 + 8 -> 0) and moves all 8 back to InHw.
    used[8] = 2;
    used[9] = 4;
    used[10] = 6;
    used[11] = 7;
    parsed.clear();
    staged.clear();
    let trg3 = ring.consume_used(
        12,
        |slot| used[slot],
        |rbid| parsed.push(rbid),
        |free_slot, rbid| staged.push((free_slot, rbid)),
        |widx| doorbells.push(widx),
    );
    assert_eq!(parsed, [2, 4, 6, 7]);
    assert_eq!(staged, [(12, 2), (13, 4), (14, 6), (15, 7)]);
    assert_eq!(trg3, Some(0));
    assert_eq!(doorbells, [0]);
    assert_eq!(ring.published_widx(), 0);
    assert_eq!(ring.free_wr(), 0);
    assert_eq!(ring.pending_count(), 0);
    for id in 0..8 {
        assert_eq!(ring.owner(id), Some(RxBufOwner::InHw));
    }

    // 5. Larger ring (N=32, primed 0..24, published_widx=24): a single batch of 11 valid
    //    buffers + 1 same-batch duplicate of buffer 0 AFTER 8 staged entries must reject the
    //    same-batch duplicate, publish ONLY the first 8 (0..8) at doorbell 0, and keep the
    //    trailing 3-buffer suffix (8, 9, 10) PendingPublish until their own aligned publish.
    let mut big = RxRingState::<32>::new();
    assert_eq!(big.prime(|_, _| {}), 24);
    let mut used32 = [0u32; 32];
    for i in 0..8 {
        used32[i] = i as u32;
    }
    used32[8] = 0; // same-batch duplicate after 8 staged entries (still not published!)
    used32[9] = 8;
    used32[10] = 9;
    used32[11] = 10;
    parsed.clear();
    doorbells.clear();
    let trg_big = big.consume_used(
        12,
        |slot| used32[slot],
        |rbid| parsed.push(rbid),
        |_, _| {},
        |widx| doorbells.push(widx),
    );
    assert_eq!(parsed, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    assert_eq!(big.invalid_returns, 1);
    assert_eq!(trg_big, Some(0));
    assert_eq!(doorbells, [0]);
    assert_eq!(big.published_widx(), 0);
    assert_eq!(big.free_wr(), 3);
    assert_eq!(big.pending_count(), 3);
    for id in 0..8 {
        assert_eq!(big.owner(id), Some(RxBufOwner::InHw));
    }
    for id in 8..11 {
        assert_eq!(big.owner(id), Some(RxBufOwner::PendingPublish));
    }

    // Returning buffer 7 (published) succeeds while returning suffix buffer 8 (still pending)
    // is rejected until 5 more buffers advance free_wr past 8.
    used32[12] = 7;
    used32[13] = 8; // still PendingPublish -> rejected
    used32[14] = 11;
    used32[15] = 12;
    used32[16] = 13;
    used32[17] = 14;
    parsed.clear();
    doorbells.clear();
    let trg_big2 = big.consume_used(
        18,
        |slot| used32[slot],
        |rbid| parsed.push(rbid),
        |_, _| {},
        |widx| doorbells.push(widx),
    );
    assert_eq!(parsed, [7, 11, 12, 13, 14]);
    assert_eq!(big.invalid_returns, 2);
    assert_eq!(trg_big2, Some(8));
    assert_eq!(doorbells, [8]);
    assert_eq!(big.published_widx(), 8);
    assert_eq!(big.free_wr(), 8);
    assert_eq!(big.pending_count(), 0);
    for id in [8, 9, 10, 7, 11, 12, 13, 14] {
        assert_eq!(big.owner(id), Some(RxBufOwner::InHw));
    }

    // 6. Production ring size N=256 primes 248 descriptors (0..248) with initial trigger 248.
    let mut prod = RxRingState::<256>::new();
    assert_eq!(prod.prime(|_, _| {}), 248);
    assert_eq!(prod.published_widx(), 248);
    assert_eq!(prod.free_wr(), 248);
    assert!(prod.is_in_hw(247));
    assert!(!prod.is_in_hw(248));
}

#[test]
fn q0_cmd_ring_occupancy_matching_and_timeout_quarantine() {
    let mut q0 = CmdRingState::<4>::new();
    let s0 = q0.alloc_slot(1, 0x0C, true).unwrap();
    let s1 = q0.alloc_slot(5, 0x17, false).unwrap();
    assert_eq!((s0, s1), (0, 1));
    assert_eq!(q0.queued(), 2);

    // Mismatched opcode or group must not reclaim the live slot
    assert_eq!(q0.complete(0, 1, 0x99), CmdComplete::Unexpected);
    assert_eq!(q0.complete(0, 5, 0x0C), CmdComplete::Unexpected);
    assert_eq!(q0.queued(), 2);

    // Timeout quarantines slot 0 instead of freeing it
    q0.quarantine(0);
    assert_eq!(q0.queued(), 1);
    assert_eq!(q0.quarantined(), 1);

    // Fill remaining free slots 2 and 3; wrapping onto quarantined slot 0 must fail closed
    assert_eq!(q0.alloc_slot(1, 0x0D, false).unwrap(), 2);
    assert_eq!(q0.alloc_slot(1, 0x0E, false).unwrap(), 3);
    assert!(q0.alloc_slot(1, 0x0F, true).is_err());

    // Async completion matches slot 1
    assert_eq!(
        q0.complete(1, 5, 0x17),
        CmdComplete::Matched { sync: false }
    );
    // Late completion for quarantined slot 0 releases quarantine without waking a new waiter
    assert_eq!(q0.complete(0, 1, 0x0C), CmdComplete::ReleasedQuarantined);
    assert_eq!(q0.quarantined(), 0);
    // Slot 0 is now reusable
    assert_eq!(q0.alloc_slot(1, 0x18, true).unwrap(), 0);
    assert_eq!(q0.complete(0, 1, 0x18), CmdComplete::Matched { sync: true });
}

#[test]
fn q1_tx_ring_wrap_delayed_and_duplicate_ssn() {
    let mut q1 = TxRingState::<8>::new();
    // Enqueue 6 slots (0..6)
    for expected in 0..6 {
        assert_eq!(q1.enqueue().unwrap(), expected);
    }
    assert_eq!(q1.queued(), 6);

    // Delayed batched completion up to SSN 4 (reclaims 0, 1, 2, 3)
    let mut reclaimed = Vec::new();
    assert_eq!(
        q1.complete_to_ssn(0x8000_0004, |s| reclaimed.push(s)),
        TxAdvance::Reclaimed(4)
    );
    assert_eq!(reclaimed, [0, 1, 2, 3]);
    assert_eq!(q1.tail(), 4);
    assert_eq!(q1.queued(), 2);

    // Duplicate SSN 4 -> noop
    reclaimed.clear();
    assert_eq!(
        q1.complete_to_ssn(4, |s| reclaimed.push(s)),
        TxAdvance::DuplicateOrNoop
    );
    assert!(reclaimed.is_empty());

    // Stale SSN 2 behind tail (delta = 6 > queued 2) -> out of bounds, never walks past queued
    assert_eq!(
        q1.complete_to_ssn(2, |s| reclaimed.push(s)),
        TxAdvance::OutOfBounds
    );
    assert_eq!(q1.queued(), 2);

    // Enqueue 5 more to wrap cur past 8: slots 6, 7, 0, 1, 2 -> cur=3, tail=4, queued=7
    for expected in [6, 7, 0, 1, 2] {
        assert_eq!(q1.enqueue().unwrap(), expected);
    }
    assert_eq!(q1.queued(), 7);
    assert_eq!(q1.cur(), 3);

    // Wraparound completion to SSN 2 reclaims 4, 5, 6, 7, 0, 1 (6 slots)
    reclaimed.clear();
    assert_eq!(
        q1.complete_to_ssn(2, |s| reclaimed.push(s)),
        TxAdvance::Reclaimed(6)
    );
    assert_eq!(reclaimed, [4, 5, 6, 7, 0, 1]);
    assert_eq!(q1.tail(), 2);
    assert_eq!(q1.queued(), 1);

    // Invalid SSN >= N rejected
    assert_eq!(
        q1.complete_to_ssn(9, |s| reclaimed.push(s)),
        TxAdvance::InvalidSsn
    );
}

#[test]
fn ccmp_replay_gtk_rsc_per_tid_and_verified_amsdu_continuation() {
    let mut st = CcmpReplayState::new();
    // Reject uninstalled PTK and GTK keys
    assert_eq!(
        st.check_and_advance(false, 0, 0, 1, 10, None),
        Err(CcmpReplayError::UninstalledKey)
    );
    assert_eq!(
        st.check_and_advance(true, 1, 0, 1, 10, None),
        Err(CcmpReplayError::UninstalledKey)
    );

    st.install_ptk();
    // Wrong unicast key_id rejected
    assert_eq!(
        st.check_and_advance(false, 1, 0, 1, 10, None),
        Err(CcmpReplayError::UninstalledKey)
    );

    // Install GTK key_id 2 with authenticated RSC = 100 (LE)
    st.install_gtk(2, [100, 0, 0, 0, 0, 0]);
    // Uninstalled GTK key_id 1 rejected
    assert_eq!(
        st.check_and_advance(true, 1, 0, 200, 1, None),
        Err(CcmpReplayError::UninstalledKey)
    );
    // PN <= RSC (100) rejected as replay on every TID
    assert_eq!(
        st.check_and_advance(true, 2, 0, 100, 1, None),
        Err(CcmpReplayError::Replay)
    );
    assert_eq!(
        st.check_and_advance(true, 2, 5, 99, 1, None),
        Err(CcmpReplayError::Replay)
    );
    // Independent per-TID tracking on GTK key_id 2: TID 0 advances to 150, TID 5 still accepts 101
    assert_eq!(st.check_and_advance(true, 2, 0, 150, 1, None), Ok(()));
    assert_eq!(st.check_and_advance(true, 2, 5, 101, 2, None), Ok(()));

    // Verified A-MSDU continuation: subframe 0 sets PN=10, subframe 1 and 2 with same (kid,tid,seq,pn) succeed
    assert_eq!(st.check_and_advance(false, 0, 3, 10, 42, Some(0)), Ok(()));
    assert_eq!(st.check_and_advance(false, 0, 3, 10, 42, Some(1)), Ok(()));
    assert_eq!(st.check_and_advance(false, 0, 3, 10, 42, Some(2)), Ok(()));
    // Duplicate subframe index 2 rejected
    assert_eq!(
        st.check_and_advance(false, 0, 3, 10, 42, Some(2)),
        Err(CcmpReplayError::Replay)
    );
    // Forged A-MSDU continuation with different seq_num or after chain broken is rejected
    assert_eq!(st.check_and_advance(false, 0, 3, 11, 43, Some(0)), Ok(()));
    assert_eq!(
        st.check_and_advance(false, 0, 3, 11, 44, Some(1)),
        Err(CcmpReplayError::Replay)
    );
    assert_eq!(st.check_and_advance(false, 0, 3, 12, 45, Some(0)), Ok(()));
    st.break_amsdu_chain();
    assert_eq!(
        st.check_and_advance(false, 0, 3, 12, 45, Some(1)),
        Err(CcmpReplayError::Replay)
    );

    // QoS control offset helper: 3-addr vs 4-addr
    assert_eq!(qos_control_offset(FC_FROM_DS), 24);
    assert_eq!(qos_control_offset(FC_TO_DS | FC_FROM_DS), 30);

    // IEEE 802.11-2020 Table 12-5: non-QoS Data (NON_QOS_TID = 16) uses its own replay counter
    // separate from QoS TID 0 on both PTK and GTK, while keeping strict monotonic enforcement.
    assert_eq!(st.check_and_advance(false, 0, 0, 500, 100, None), Ok(()));
    assert_eq!(
        st.check_and_advance(false, 0, NON_QOS_TID, 1, 200, None),
        Ok(())
    );
    assert_eq!(st.last_accepted(false, 0, 0), Some((500, 100)));
    assert_eq!(st.last_accepted(false, 0, NON_QOS_TID), Some((1, 200)));
    // Exact duplicate on either counter is still rejected.
    assert_eq!(
        st.check_and_advance(false, 0, NON_QOS_TID, 1, 200, None),
        Err(CcmpReplayError::Replay)
    );
    assert_eq!(
        st.check_and_advance(false, 0, 0, 499, 99, None),
        Err(CcmpReplayError::Replay)
    );
    // GTK RSC floor applies to NON_QOS_TID too, independent of QoS TID 0 advancement.
    assert_eq!(
        st.check_and_advance(true, 2, NON_QOS_TID, 100, 1, None),
        Err(CcmpReplayError::Replay)
    );
    assert_eq!(
        st.check_and_advance(true, 2, NON_QOS_TID, 101, 2, None),
        Ok(())
    );
}

#[test]
fn vht_ctrl_pos_mcs_masks_and_rate_decoding() {
    // 5 GHz 80 MHz channel 100..112 (center 106)
    assert_eq!(vht_ctrl_pos_for_center(100, 106), 0x1); // 2_BELOW
    assert_eq!(vht_ctrl_pos_for_center(104, 106), 0x0); // 1_BELOW
    assert_eq!(vht_ctrl_pos_for_center(108, 106), 0x4); // 1_ABOVE
    assert_eq!(vht_ctrl_pos_for_center(112, 106), 0x5); // 2_ABOVE

    // VHT MCS mask: 2x2 MCS 0..9 (0xFFFA) on 80 MHz keeps MCS 9; 20 MHz strips MCS 9.
    assert_eq!(vht_mcs_mask_for_nss(0xFFFA, 1, false), 0x03FF);
    assert_eq!(vht_mcs_mask_for_nss(0xFFFA, 2, false), 0x03FF);
    assert_eq!(vht_mcs_mask_for_nss(0xFFFA, 1, true), 0x01FF);
    assert_eq!(vht_mcs_mask_for_nss(0xFFFE, 2, false), 0);

    // v2 rate_n_flags decoding
    let v2_vht_80_2ss_mcs9_sgi = (3u32 << 8) | (2u32 << 11) | (1u32 << 20) | (1u32 << 4) | 9;
    assert_eq!(
        decode_iwl_rate_mbps(v2_vht_80_2ss_mcs9_sgi, true),
        Some(866)
    );
    let v2_ht_40_2ss_mcs7_sgi = (2u32 << 8) | (1u32 << 11) | (1u32 << 20) | (1u32 << 4) | 7;
    assert_eq!(decode_iwl_rate_mbps(v2_ht_40_2ss_mcs7_sgi, true), Some(300));
    let v2_ofdm_54 = (1u32 << 8) | 7;
    assert_eq!(decode_iwl_rate_mbps(v2_ofdm_54, true), Some(54));

    // v1 rate_n_flags decoding
    let v1_vht_80_2ss_mcs9_sgi = (1u32 << 26) | (2u32 << 11) | (1u32 << 13) | (1u32 << 4) | 9;
    assert_eq!(
        decode_iwl_rate_mbps(v1_vht_80_2ss_mcs9_sgi, false),
        Some(866)
    );
    let v1_ht_20_2ss_mcs7_sgi = (1u32 << 8) | (1u32 << 13) | (1u32 << 3) | 7;
    assert_eq!(
        decode_iwl_rate_mbps(v1_ht_20_2ss_mcs7_sgi, false),
        Some(144)
    );
    assert_eq!(decode_iwl_rate_mbps(0x03, false), Some(54));
}
