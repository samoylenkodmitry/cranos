use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::npt_plan::{PAGE_2M, PAGE_4K};
use cranos_runtime::vtx_ept::{
    CR0_NE, CR0_PE, CR0_PG, CR4_VMXE, EPT_CAP_1G_PAGES, EPT_CAP_2M_PAGES, EPT_CAP_AD_FLAGS,
    EPT_CAP_EXECUTE_ONLY, EPT_CAP_INVEPT, EPT_CAP_INVEPT_ALL_CONTEXT,
    EPT_CAP_INVEPT_SINGLE_CONTEXT, EPT_CAP_INVVPID, EPT_CAP_INVVPID_ALL_CONTEXT,
    EPT_CAP_INVVPID_SINGLE_CONTEXT, EPT_CAP_MEMORY_TYPE_UC, EPT_CAP_MEMORY_TYPE_WB,
    EPT_CAP_PAGE_WALK_4, FEATURE_CONTROL_LOCK, FEATURE_CONTROL_VMXON_OUTSIDE_SMX, PROC2_ENABLE_EPT,
    PROC2_ENABLE_INVPCID, PROC2_ENABLE_RDTSCP, PROC2_ENABLE_VPID, PROC2_UNRESTRICTED_GUEST,
    VmxCapabilities, VmxMsrSnapshot,
};
use cranos_runtime::vtx_host_services::{
    CRNVTXH2_MAGIC, CRNVTXH2_VERSION, HC_VTX_CLIP_COPY, HC_VTX_CLIP_PASTE, HC_VTX_INTENT_RECV,
    HC_VTX_INTENT_SEND, HC_VTX_STOR_CLAIM, HC_VTX_STOR_READ, HC_VTX_STOR_RELEASE,
    HC_VTX_STOR_RENAME_FSYNC, HC_VTX_STOR_WRITE, HC_VTX_VR_SUBMIT_FRAME, VTX_CLIP_MAX_BYTES,
    VTX_INTENT_MAX_PENDING, VTX_P23_BALLOON_TRANSFER_CHUNKS, VTX_P23_CLIP_COPY_DATA,
    VTX_P23_CLIP_MIME, VTX_P23_HOST_CLIP_DATA, VTX_P23_INTENT_URI, VTX_P23_LINUX_CONTAINER_ID,
    VTX_P23_OVMF_CONTAINER_ID, VTX_P23_ROGUE_CONTAINER_ID, VTX_P23_STOR_DST_PATH,
    VTX_P23_STOR_PAYLOAD, VTX_P23_STOR_SRC_PATH, VTX_P23_STOR_TRAVERSAL_PATH,
    VTX_STOR_MAX_FILE_BYTES, VTX_VR_DEFAULT_EYE_H, VTX_VR_DEFAULT_EYE_W, VTX_VR_DESC_MAGIC,
    VTX_VR_DESC_VERSION, VTX_VR_DESC_WIRE_BYTES, VTX_VR_MAX_AV_SKEW_US,
    VtxHostServicesDualOsSummary, VtxHostServicesHub, VtxVrEyeAudioDescriptor,
    build_vtx_host_services_init_elf, build_vtx_host_services_initramfs, crc32_ieee_fast,
    is_safe_storage_path, populate_vtx_host_services_fallback_ram, validate_and_classify_intent,
    verify_crnvtxh2_noalloc, vtx_host_services_fallback_guest_state,
};
use cranos_runtime::vtx_linux_zygote::VTX_LZ2_FALLBACK_CHUNKS;
use cranos_runtime::vtx_virtio_dual_os::VtxVirtioModernError;

// Pure thread-local CountingAlloc (ZERO shared global AtomicUsize across parallel tests!).
struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|t| {
            if t.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> (usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|t| t.set(true));
    f();
    TRACK_ALLOCS.with(|t| t.set(false));
    (
        ALLOC_COUNT.with(Cell::get),
        REALLOC_COUNT.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn sample_caps() -> VmxCapabilities {
    let basic = (1u64 << 55) | (6u64 << 50) | (4096u64 << 32) | 0x1234_5678;
    let ept_vpid = EPT_CAP_EXECUTE_ONLY
        | EPT_CAP_PAGE_WALK_4
        | EPT_CAP_MEMORY_TYPE_UC
        | EPT_CAP_MEMORY_TYPE_WB
        | EPT_CAP_2M_PAGES
        | EPT_CAP_1G_PAGES
        | EPT_CAP_INVEPT
        | EPT_CAP_AD_FLAGS
        | EPT_CAP_INVEPT_SINGLE_CONTEXT
        | EPT_CAP_INVEPT_ALL_CONTEXT
        | EPT_CAP_INVVPID
        | EPT_CAP_INVVPID_SINGLE_CONTEXT
        | EPT_CAP_INVVPID_ALL_CONTEXT;
    let proc2_hi = (PROC2_ENABLE_EPT
        | PROC2_ENABLE_VPID
        | PROC2_UNRESTRICTED_GUEST
        | PROC2_ENABLE_RDTSCP
        | PROC2_ENABLE_INVPCID) as u64;
    let msrs = VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: basic,
        pinbased_ctls: 0xFFFF_FFFF_0000_0000,
        procbased_ctls: 0xFFFF_FFFF_0000_0000,
        procbased_ctls2: proc2_hi << 32,
        exit_ctls: 0xFFFF_FFFF_0000_0000,
        entry_ctls: 0xFFFF_FFFF_0000_0000,
        ept_vpid_cap: ept_vpid,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: u64::MAX,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: u64::MAX,
    };
    VmxCapabilities::from_msrs(msrs).expect("valid synthetic Intel VMX caps")
}

fn valid_summary() -> VtxHostServicesDualOsSummary {
    VtxHostServicesDualOsSummary {
        real_linux_present: true,
        ovmf_present: true,
        balloon_transfer_bytes: (VTX_P23_BALLOON_TRANSFER_CHUNKS as u64) * PAGE_2M,
        balloon_transfer_conserved_ok: true,
        sound_pcm_crc32: 0x5012_ABCD,
        input_events_delivered: 6,
        storage_claim_write_read_ok: true,
        storage_rename_fsync_receipt: (1u64 << 32) | 0x1234_5678,
        storage_traversal_denied: true,
        clipboard_copy_ok: true,
        clipboard_manual_denied_ok: true,
        clipboard_approved_paste_ok: true,
        intent_delivered_to_ovmf_ok: true,
        vr_frame_seq: 1,
        vr_venus_fence: 1,
        vr_av_skew_us: 3_500,
        vr_left_crc: 0xAAAA_1111,
        vr_right_crc: 0xBBBB_2222,
        crnvtxh2_noalloc_ok: true,
        arena_bytes_mid: 0,
        dual_os_simultaneous: true,
        linux_host_apic: 1,
        ovmf_host_apic: 2,
        linux_vpid: 2,
        ovmf_vpid: 3,
        linux_eptp: 0x1_0000_001E,
        ovmf_eptp: 0x2_0000_001E,
        linux_win_count: 2,
        linux_ok: true,
        ovmf_ok: true,
        ovmf_pid: 4001,
        rogue_malformed_vmcalls_rejected: 5,
        rogue_triple_fault_trapped: true,
        rogue_ept_violation_trapped: true,
        rogue_locks_revoked: 1,
        rogue_arena_peak_delta: PAGE_2M,
        rogue_arena_reclaimed_bytes: PAGE_2M,
        linux_base_preserved: true,
        ovmf_base_preserved: true,
        arena_bytes_after: 0,
    }
}

fn fill_distinct_eyes(ram: &mut [u8], left_gpa: usize, right_gpa: usize, len: usize) {
    for i in 0..len {
        ram[left_gpa + i] = ((i.wrapping_mul(37)) ^ 0xA5) as u8;
        ram[right_gpa + i] = ((i.wrapping_mul(73)) ^ 0x5A) as u8;
    }
}

#[test]
fn vtx_host_services_end_to_end_and_crnvtxh2_roundtrip() {
    let mut hub = VtxHostServicesHub::new_phase23_default();
    let mut ram = vec![0u8; 64 * 1024];

    let put = |buf: &mut [u8], off: usize, src: &[u8]| {
        buf[off..off + src.len()].copy_from_slice(src);
    };

    // Place strings & payloads inside guest RAM.
    let src_path_gpa = 0x1000usize;
    let dst_path_gpa = 0x1100usize;
    let payload_gpa = 0x1200usize;
    let read_out_gpa = 0x1400usize;
    let mime_gpa = 0x1600usize;
    let clip_copy_gpa = 0x1700usize;
    let clip_paste_gpa = 0x1800usize;
    let intent_uri_gpa = 0x1900usize;
    let intent_recv_gpa = 0x1A00usize;
    let vr_desc_gpa = 0x2000usize;
    let left_eye_gpa = 0x3000usize;
    let right_eye_gpa = 0x3800usize;
    let rogue_path_gpa = 0x1C00usize;

    put(&mut ram, src_path_gpa, VTX_P23_STOR_SRC_PATH.as_bytes());
    put(&mut ram, dst_path_gpa, VTX_P23_STOR_DST_PATH.as_bytes());
    put(&mut ram, payload_gpa, VTX_P23_STOR_PAYLOAD);
    put(&mut ram, mime_gpa, VTX_P23_CLIP_MIME.as_bytes());
    put(&mut ram, clip_copy_gpa, VTX_P23_CLIP_COPY_DATA);
    put(&mut ram, intent_uri_gpa, VTX_P23_INTENT_URI.as_bytes());
    put(&mut ram, rogue_path_gpa, b"/rogue/scratch.bin");
    fill_distinct_eyes(&mut ram, left_eye_gpa, right_eye_gpa, 512);

    let call = |h: &mut VtxHostServicesHub,
                mem: &mut [u8],
                cid: u32,
                nr: u64,
                a0: u64,
                a1: u64,
                a2: u64,
                a3: u64,
                fence: u64|
     -> Option<u64> {
        let ram_len = mem.len() as u64;
        let cell = std::cell::RefCell::new(mem);
        let mut r = |g: u64, dst: &mut [u8]| {
            let b = cell.borrow();
            let s = g as usize;
            if s.checked_add(dst.len()).is_none_or(|e| e > b.len()) {
                return false;
            }
            dst.copy_from_slice(&b[s..s + dst.len()]);
            true
        };
        let mut w = |g: u64, src: &[u8]| {
            let mut b = cell.borrow_mut();
            let s = g as usize;
            if s.checked_add(src.len()).is_none_or(|e| e > b.len()) {
                return false;
            }
            b[s..s + src.len()].copy_from_slice(src);
            true
        };
        h.dispatch_vmcall(cid, nr, a0, a1, a2, a3, fence, ram_len, &mut r, &mut w)
    };

    // 0. Bit-exact parity check: slice-by-4 `crc32_ieee_fast` == `vtx_mmio::crc32_ieee` across
    //    all tail remainders & sizes (0..=517 bytes).
    let mut pattern = [0u8; 517];
    for (i, b) in pattern.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131)) ^ (i >> 3) ^ 0x5C) as u8;
    }
    for n in 0..=pattern.len() {
        assert_eq!(
            crc32_ieee_fast(&pattern[..n]),
            cranos_runtime::vtx_mmio::crc32_ieee(&pattern[..n]),
            "crc32_ieee_fast diverged from reference at len={n}"
        );
    }

    // 1. Storage Claim + Write + Read + Atomic Rename/Fsync + Release + Crash Revocation.
    let tok = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_STOR_CLAIM,
        src_path_gpa as u64,
        VTX_P23_STOR_SRC_PATH.len() as u64,
        1,
        0,
        0,
    )
    .unwrap();
    assert_ne!(tok, 0);
    assert_eq!(
        hub.storage
            .container_claim_count(VTX_P23_LINUX_CONTAINER_ID),
        1
    );

    // Rogue acquires its own claim in /rogue; revoking Rogue must NOT disturb Linux's claim!
    let rogue_tok = call(
        &mut hub,
        &mut ram,
        VTX_P23_ROGUE_CONTAINER_ID,
        HC_VTX_STOR_CLAIM,
        rogue_path_gpa as u64,
        b"/rogue/scratch.bin".len() as u64,
        1,
        0,
        0,
    )
    .unwrap();
    assert_ne!(rogue_tok, 0);
    let rev = hub.revoke_container(VTX_P23_ROGUE_CONTAINER_ID);
    assert_eq!(rev.storage_claims_revoked, 1);
    assert_eq!(
        hub.storage
            .container_claim_count(VTX_P23_ROGUE_CONTAINER_ID),
        0
    );
    assert_eq!(
        hub.storage
            .container_claim_count(VTX_P23_LINUX_CONTAINER_ID),
        1
    );

    let wr = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_STOR_WRITE,
        tok,
        payload_gpa as u64,
        VTX_P23_STOR_PAYLOAD.len() as u64,
        0,
        0,
    )
    .unwrap();
    assert_eq!(wr as usize, VTX_P23_STOR_PAYLOAD.len());

    let rd = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_STOR_READ,
        tok,
        read_out_gpa as u64,
        64,
        0,
        0,
    )
    .unwrap();
    assert_eq!(rd as usize, VTX_P23_STOR_PAYLOAD.len());
    assert_eq!(
        &ram[read_out_gpa..read_out_gpa + VTX_P23_STOR_PAYLOAD.len()],
        VTX_P23_STOR_PAYLOAD
    );

    let receipt = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_STOR_RENAME_FSYNC,
        tok,
        dst_path_gpa as u64,
        VTX_P23_STOR_DST_PATH.len() as u64,
        0,
        0,
    )
    .unwrap();
    assert_ne!(receipt, 0);
    assert_eq!(
        hub.storage.file_bytes(VTX_P23_STOR_DST_PATH),
        Some(VTX_P23_STOR_PAYLOAD)
    );
    assert_eq!(hub.storage.file_bytes(VTX_P23_STOR_SRC_PATH), None);

    let rel = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_STOR_RELEASE,
        tok,
        0,
        0,
        0,
        0,
    )
    .unwrap();
    assert_eq!(rel, 1);
    assert_eq!(hub.storage.active_claim_count(), 0);

    // 2. Clipboard Immediate Copy + Manual Fail-Closed Deny + Explicit Approval + Auto Non-Echo.
    let cgen = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_CLIP_COPY,
        mime_gpa as u64,
        VTX_P23_CLIP_MIME.len() as u64,
        clip_copy_gpa as u64,
        VTX_P23_CLIP_COPY_DATA.len() as u64,
        0,
    )
    .unwrap();
    assert_eq!(cgen, 1);
    assert_eq!(hub.clip_intent.current_mime(), VTX_P23_CLIP_MIME);
    assert_eq!(hub.clip_intent.current_data(), VTX_P23_CLIP_COPY_DATA);

    let hgen = hub
        .clip_intent
        .set_host_clipboard(VTX_P23_CLIP_MIME, VTX_P23_HOST_CLIP_DATA)
        .unwrap();
    assert_eq!(hgen, 2);

    // Manual policy denies unapproved paste!
    assert_eq!(
        call(
            &mut hub,
            &mut ram,
            VTX_P23_LINUX_CONTAINER_ID,
            HC_VTX_CLIP_PASTE,
            clip_paste_gpa as u64,
            64,
            0,
            0,
            0,
        ),
        Some(0)
    );
    // Approving stale generation fails; approving exact hgen succeeds!
    assert!(!hub.clip_intent.approve_paste(VTX_P23_LINUX_CONTAINER_ID, 1));
    assert!(
        hub.clip_intent
            .approve_paste(VTX_P23_LINUX_CONTAINER_ID, hgen)
    );
    let paste_ret = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_CLIP_PASTE,
        clip_paste_gpa as u64,
        64,
        0,
        0,
        0,
    )
    .unwrap();
    assert_eq!(paste_ret >> 32, hgen);
    assert_eq!(
        (paste_ret & 0xFFFF_FFFF) as usize,
        VTX_P23_HOST_CLIP_DATA.len()
    );
    assert_eq!(
        &ram[clip_paste_gpa..clip_paste_gpa + VTX_P23_HOST_CLIP_DATA.len()],
        VTX_P23_HOST_CLIP_DATA
    );

    // Auto policy exposes host clipboard to OVMF Container 2, but suppresses self-echo!
    assert!(
        hub.clip_intent
            .set_policy(VTX_P23_OVMF_CONTAINER_ID, ClipboardPolicy::Auto)
    );
    let ovmf_paste = call(
        &mut hub,
        &mut ram,
        VTX_P23_OVMF_CONTAINER_ID,
        HC_VTX_CLIP_PASTE,
        clip_paste_gpa as u64,
        64,
        0,
        0,
        0,
    )
    .unwrap();
    assert_eq!(ovmf_paste >> 32, hgen);
    let ovmf_copy = call(
        &mut hub,
        &mut ram,
        VTX_P23_OVMF_CONTAINER_ID,
        HC_VTX_CLIP_COPY,
        mime_gpa as u64,
        VTX_P23_CLIP_MIME.len() as u64,
        clip_copy_gpa as u64,
        VTX_P23_CLIP_COPY_DATA.len() as u64,
        0,
    )
    .unwrap();
    assert_eq!(ovmf_copy, 3);
    // OVMF Container 2 must NOT echo back its own generation under Auto policy!
    assert_eq!(
        call(
            &mut hub,
            &mut ram,
            VTX_P23_OVMF_CONTAINER_ID,
            HC_VTX_CLIP_PASTE,
            clip_paste_gpa as u64,
            64,
            0,
            0,
            0,
        ),
        Some(0)
    );

    // 3. Typed Intent Handoff: Linux Container 1 -> OVMF Container 2 (invisible to Container 1/3).
    let iid = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_INTENT_SEND,
        u64::from(VTX_P23_OVMF_CONTAINER_ID),
        intent_uri_gpa as u64,
        VTX_P23_INTENT_URI.len() as u64,
        0,
        0,
    )
    .unwrap();
    assert_eq!(iid, 1);
    assert_eq!(
        call(
            &mut hub,
            &mut ram,
            VTX_P23_ROGUE_CONTAINER_ID,
            HC_VTX_INTENT_RECV,
            intent_recv_gpa as u64,
            192,
            0,
            0,
            0,
        ),
        Some(0)
    );
    let irecv = call(
        &mut hub,
        &mut ram,
        VTX_P23_OVMF_CONTAINER_ID,
        HC_VTX_INTENT_RECV,
        intent_recv_gpa as u64,
        192,
        0,
        0,
        0,
    )
    .unwrap();
    assert_eq!(irecv >> 32, 1); // MediaType::WebLink
    assert_eq!((irecv & 0xFFFF_FFFF) as usize, VTX_P23_INTENT_URI.len());
    assert_eq!(
        &ram[intent_recv_gpa..intent_recv_gpa + VTX_P23_INTENT_URI.len()],
        VTX_P23_INTENT_URI.as_bytes()
    );

    // 4. CranVR Dual-Eye + Venus 3D Fence + 48 kHz Audio Sync VMCALL.
    let desc = VtxVrEyeAudioDescriptor {
        magic: VTX_VR_DESC_MAGIC,
        version: VTX_VR_DESC_VERSION,
        eye_w: VTX_VR_DEFAULT_EYE_W,
        eye_h: VTX_VR_DEFAULT_EYE_H,
        left_eye_gpa: left_eye_gpa as u64,
        right_eye_gpa: right_eye_gpa as u64,
        eye_bytes: 512,
        audio_rate_hz: 48_000,
        venus_fence_id: 7,
        frame_pts_us: 100_000,
        audio_pts_us: 96_500,
        frame_seq: 1,
    };
    let wire = desc.encode_wire();
    assert_eq!(VtxVrEyeAudioDescriptor::decode_wire(&wire), Some(desc));
    put(&mut ram, vr_desc_gpa, &wire);
    let vr_ret = call(
        &mut hub,
        &mut ram,
        VTX_P23_LINUX_CONTAINER_ID,
        HC_VTX_VR_SUBMIT_FRAME,
        vr_desc_gpa as u64,
        VTX_VR_DESC_WIRE_BYTES as u64,
        0,
        0,
        7,
    )
    .unwrap();
    assert_eq!(vr_ret >> 32, 1);
    assert_eq!(vr_ret & 0xFFFF_FFFF, 3_500);
    assert_ne!(hub.vr_sync.last_left_crc32, 0);
    assert_ne!(hub.vr_sync.last_right_crc32, 0);
    assert_ne!(hub.vr_sync.last_left_crc32, hub.vr_sync.last_right_crc32);

    // 5. CRNVTXH2 encode/verify/decode round-trip + EVERY-BYTE tamper detection!
    let blob = hub.encode_crnvtxh2();
    assert_eq!(&blob[0..8], &CRNVTXH2_MAGIC);
    assert_eq!(
        u32::from_le_bytes(blob[8..12].try_into().unwrap()),
        CRNVTXH2_VERSION
    );
    assert!(verify_crnvtxh2_noalloc(&blob).is_ok());
    let decoded = VtxHostServicesHub::decode_crnvtxh2(&blob).unwrap();
    assert_eq!(decoded, hub);
    for i in 0..blob.len() {
        let mut tampered = blob.clone();
        tampered[i] ^= 0x55;
        assert!(
            verify_crnvtxh2_noalloc(&tampered).is_err(),
            "CRNVTXH2 byte {i} tamper escaped verification"
        );
        assert!(VtxHostServicesHub::decode_crnvtxh2(&tampered).is_err());
    }

    // 6. Embedded Linux /init ELF, CPIO initramfs, and 4 MiB fallback guest validation.
    let elf = build_vtx_host_services_init_elf();
    assert_eq!(&elf[0..4], b"\x7FELF");
    assert!(elf.len() > 256 && elf.len() < 4096);
    let cpio = build_vtx_host_services_initramfs();
    assert_eq!(&cpio[0..6], b"070701");
    assert!(cpio.windows(10).any(|w| w == b"TRAILER!!!"));

    let mut fb = vec![0u8; VTX_LZ2_FALLBACK_CHUNKS * (PAGE_2M as usize)];
    populate_vtx_host_services_fallback_ram(&mut fb, 2).unwrap();
    let caps = sample_caps();
    let gs = vtx_host_services_fallback_guest_state(&caps).unwrap();
    assert_eq!(gs.rip, 0x0003_0000);
    assert!(valid_summary().passed());
}

#[test]
fn vtx_host_services_zero_alloc_steady_state_canary_10k() {
    let mut hub = VtxHostServicesHub::new_phase23_default();
    assert!(
        hub.clip_intent
            .set_policy(VTX_P23_OVMF_CONTAINER_ID, ClipboardPolicy::Auto)
    );
    let mut ram = vec![0u8; 64 * 1024];
    let src_gpa = 0x1000u64;
    let dst_gpa = 0x1100u64;
    let pay_gpa = 0x1200u64;
    let out_gpa = 0x1400u64;
    let mime_gpa = 0x1600u64;
    let clip_gpa = 0x1700u64;
    let paste_gpa = 0x1800u64;
    let uri_gpa = 0x1900u64;
    let recv_gpa = 0x1A00u64;
    let vrd_gpa = 0x2000u64;
    let leye_gpa = 0x3000u64;
    let reye_gpa = 0x3800u64;

    ram[src_gpa as usize..src_gpa as usize + VTX_P23_STOR_SRC_PATH.len()]
        .copy_from_slice(VTX_P23_STOR_SRC_PATH.as_bytes());
    ram[dst_gpa as usize..dst_gpa as usize + VTX_P23_STOR_DST_PATH.len()]
        .copy_from_slice(VTX_P23_STOR_DST_PATH.as_bytes());
    ram[pay_gpa as usize..pay_gpa as usize + VTX_P23_STOR_PAYLOAD.len()]
        .copy_from_slice(VTX_P23_STOR_PAYLOAD);
    ram[mime_gpa as usize..mime_gpa as usize + VTX_P23_CLIP_MIME.len()]
        .copy_from_slice(VTX_P23_CLIP_MIME.as_bytes());
    ram[clip_gpa as usize..clip_gpa as usize + VTX_P23_CLIP_COPY_DATA.len()]
        .copy_from_slice(VTX_P23_CLIP_COPY_DATA);
    ram[uri_gpa as usize..uri_gpa as usize + VTX_P23_INTENT_URI.len()]
        .copy_from_slice(VTX_P23_INTENT_URI.as_bytes());
    fill_distinct_eyes(&mut ram, leye_gpa as usize, reye_gpa as usize, 512);
    let snap = hub.encode_crnvtxh2();

    let mut ops = 0usize;
    let ram_len = ram.len() as u64;

    let run_cycle = |h: &mut VtxHostServicesHub, mem: &mut [u8], step: u64| {
        let cell = std::cell::RefCell::new(mem);
        let mut r = |g: u64, d: &mut [u8]| {
            let b = cell.borrow();
            let s = g as usize;
            if s.checked_add(d.len()).is_none_or(|e| e > b.len()) {
                return false;
            }
            d.copy_from_slice(&b[s..s + d.len()]);
            true
        };
        let mut w = |g: u64, src: &[u8]| {
            let mut b = cell.borrow_mut();
            let s = g as usize;
            if s.checked_add(src.len()).is_none_or(|e| e > b.len()) {
                return false;
            }
            b[s..s + src.len()].copy_from_slice(src);
            true
        };

        // 5 Storage VMCALLs: CLAIM -> WRITE -> READ -> RENAME_FSYNC -> RELEASE (toggling path).
        let (from_p, from_l, to_p, to_l) = if step.is_multiple_of(2) {
            (
                src_gpa,
                VTX_P23_STOR_SRC_PATH.len() as u64,
                dst_gpa,
                VTX_P23_STOR_DST_PATH.len() as u64,
            )
        } else {
            (
                dst_gpa,
                VTX_P23_STOR_DST_PATH.len() as u64,
                src_gpa,
                VTX_P23_STOR_SRC_PATH.len() as u64,
            )
        };
        let tok = h
            .dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_STOR_CLAIM,
                from_p,
                from_l,
                1,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            )
            .unwrap();
        assert_ne!(tok, 0);
        assert_eq!(
            h.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_STOR_WRITE,
                tok,
                pay_gpa,
                VTX_P23_STOR_PAYLOAD.len() as u64,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            ),
            Some(VTX_P23_STOR_PAYLOAD.len() as u64)
        );
        assert_eq!(
            h.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_STOR_READ,
                tok,
                out_gpa,
                64,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            ),
            Some(VTX_P23_STOR_PAYLOAD.len() as u64)
        );
        assert_ne!(
            h.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_STOR_RENAME_FSYNC,
                tok,
                to_p,
                to_l,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            )
            .unwrap(),
            0
        );
        assert_eq!(
            h.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_STOR_RELEASE,
                tok,
                0,
                0,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            ),
            Some(1)
        );

        // 4 Clipboard + Intent VMCALLs: COPY -> PASTE(Auto) -> INTENT_SEND -> INTENT_RECV.
        assert_ne!(
            h.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_CLIP_COPY,
                mime_gpa,
                VTX_P23_CLIP_MIME.len() as u64,
                clip_gpa,
                VTX_P23_CLIP_COPY_DATA.len() as u64,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            )
            .unwrap(),
            0
        );
        assert_ne!(
            h.dispatch_vmcall(
                VTX_P23_OVMF_CONTAINER_ID,
                HC_VTX_CLIP_PASTE,
                paste_gpa,
                64,
                0,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            )
            .unwrap(),
            0
        );
        assert_ne!(
            h.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_INTENT_SEND,
                u64::from(VTX_P23_OVMF_CONTAINER_ID),
                uri_gpa,
                VTX_P23_INTENT_URI.len() as u64,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            )
            .unwrap(),
            0
        );
        assert_ne!(
            h.dispatch_vmcall(
                VTX_P23_OVMF_CONTAINER_ID,
                HC_VTX_INTENT_RECV,
                recv_gpa,
                192,
                0,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            )
            .unwrap(),
            0
        );

        // 1 CranVR Dual-Eye + Audio Sync VMCALL + 1 CRNVTXH2 no-alloc verify = 11 ops/cycle!
        let d = VtxVrEyeAudioDescriptor {
            magic: VTX_VR_DESC_MAGIC,
            version: VTX_VR_DESC_VERSION,
            eye_w: VTX_VR_DEFAULT_EYE_W,
            eye_h: VTX_VR_DEFAULT_EYE_H,
            left_eye_gpa: leye_gpa,
            right_eye_gpa: reye_gpa,
            eye_bytes: 512,
            audio_rate_hz: 48_000,
            venus_fence_id: step + 1,
            frame_pts_us: (step + 1) * 11_111,
            audio_pts_us: (step + 1) * 11_111 - 2_200,
            frame_seq: step + 1,
        }
        .encode_wire();
        assert!(w(vrd_gpa, &d));
        assert_ne!(
            h.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                HC_VTX_VR_SUBMIT_FRAME,
                vrd_gpa,
                VTX_VR_DESC_WIRE_BYTES as u64,
                0,
                0,
                step + 1,
                ram_len,
                &mut r,
                &mut w,
            )
            .unwrap(),
            0
        );
        assert!(verify_crnvtxh2_noalloc(&snap).is_ok());
    };

    // Warm up 2 cycles (leaves path back at /work/draft.txt).
    run_cycle(&mut hub, &mut ram, 0);
    run_cycle(&mut hub, &mut ram, 1);
    let mut seq = 2u64;

    // 1,000 full steady-state cycles × 11 ops = 11,000 steady-state operations at (0, 0, 0) allocs!
    let (allocs, reallocs, bytes) = measure_allocs(|| {
        for _ in 0..1_000 {
            run_cycle(&mut hub, &mut ram, seq);
            seq += 1;
            ops += 11;
        }
    });
    assert_eq!(ops, 11_000);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "Phase 23 steady-state VMCALL path allocated: ({allocs}, {reallocs}, {bytes})"
    );
}

#[test]
fn vtx_host_services_adversarial_250_plus_probes() {
    let mut probes = 0usize;
    let mut hub = VtxHostServicesHub::new_phase23_default();
    let mut ram = vec![0u8; 64 * 1024];
    fill_distinct_eyes(&mut ram, 0x3000, 0x3800, 512);

    // 1. Storage path validation & traversal/escape attacks (45+ probes).
    let bad_paths: [&[u8]; 24] = [
        b"",
        b"/",
        b"work/file.txt",
        b"/work/",
        b"/work//a",
        b"/work/.",
        b"/work/..",
        b"/work/../etc/shadow",
        b"/work/sub/../../etc/passwd",
        b"/work/a\0b",
        b"/work/a\\b",
        b"/work/a b",
        b"/work/a\nb",
        b"/work/a\rb",
        b"/work/a\tb",
        b"/work/\x7f",
        b"/work/\x01",
        b"/work/\x1f",
        b"../draft.txt",
        b"/./draft.txt",
        b"//work/draft.txt",
        b"/work/a/./b",
        b"/work/a/../b",
        &[b'/'; 130],
    ];
    for p in bad_paths {
        assert!(!is_safe_storage_path(p));
        assert!(
            hub.storage
                .claim(VTX_P23_LINUX_CONTAINER_ID, p, false)
                .is_none()
        );
        probes += 2;
    }

    // Symlink, read-only mount, cross-container mount, double-claim, forged/OOB tokens (25+ probes).
    assert!(
        hub.storage
            .claim(VTX_P23_LINUX_CONTAINER_ID, b"/shared/escape_link", false)
            .is_none()
    );
    assert!(
        hub.storage
            .claim(VTX_P23_LINUX_CONTAINER_ID, b"/shared/readme.txt", true)
            .is_none()
    );
    assert!(
        hub.storage
            .claim(VTX_P23_LINUX_CONTAINER_ID, b"/win_work/state.dat", false)
            .is_none()
    );
    assert!(
        hub.storage
            .claim(VTX_P23_LINUX_CONTAINER_ID, b"/rogue/scratch.bin", false)
            .is_none()
    );
    assert!(
        hub.storage
            .claim(
                VTX_P23_ROGUE_CONTAINER_ID,
                VTX_P23_STOR_SRC_PATH.as_bytes(),
                false
            )
            .is_none()
    );
    assert!(
        hub.storage
            .claim(0, VTX_P23_STOR_SRC_PATH.as_bytes(), false)
            .is_none()
    );
    assert!(
        hub.storage
            .claim(999, VTX_P23_STOR_SRC_PATH.as_bytes(), false)
            .is_none()
    );
    assert!(
        hub.storage
            .claim(VTX_P23_LINUX_CONTAINER_ID, b"/work/nonexistent.txt", false)
            .is_none()
    );
    probes += 8;

    let ro_tok = hub
        .storage
        .claim(VTX_P23_LINUX_CONTAINER_ID, b"/shared/readme.txt", false)
        .unwrap();
    // Double-claim on already claimed file must fail!
    assert!(
        hub.storage
            .claim(VTX_P23_LINUX_CONTAINER_ID, b"/shared/readme.txt", false)
            .is_none()
    );
    let mut noop_r = |_: u64, _: &mut [u8]| true;
    let mut noop_w = |_: u64, _: &[u8]| true;
    let mut fail_r = |_: u64, _: &mut [u8]| false;
    let mut fail_w = |_: u64, _: &[u8]| false;
    // Write/rename through RO claim must fail!
    assert!(
        hub.storage
            .write_claimed(
                VTX_P23_LINUX_CONTAINER_ID,
                ro_tok,
                0,
                4,
                0x1000,
                &mut noop_r
            )
            .is_none()
    );
    assert!(
        hub.storage
            .rename_and_fsync(VTX_P23_LINUX_CONTAINER_ID, ro_tok, b"/work/stolen.txt")
            .is_none()
    );
    // Forged / cross-container / zero token ops must fail!
    for bad_tok in [0u64, ro_tok ^ 1, u64::MAX] {
        assert!(
            hub.storage
                .read_claimed(
                    VTX_P23_LINUX_CONTAINER_ID,
                    bad_tok,
                    0,
                    8,
                    0x1000,
                    &mut noop_w
                )
                .is_none()
        );
        assert!(
            hub.storage
                .write_claimed(
                    VTX_P23_LINUX_CONTAINER_ID,
                    bad_tok,
                    0,
                    8,
                    0x1000,
                    &mut noop_r
                )
                .is_none()
        );
        assert!(!hub.storage.release(VTX_P23_LINUX_CONTAINER_ID, bad_tok));
        probes += 3;
    }
    assert!(
        hub.storage
            .read_claimed(VTX_P23_OVMF_CONTAINER_ID, ro_tok, 0, 8, 0x1000, &mut noop_w)
            .is_none()
    );
    assert!(!hub.storage.release(VTX_P23_OVMF_CONTAINER_ID, ro_tok));
    assert!(
        hub.storage
            .read_claimed(
                VTX_P23_LINUX_CONTAINER_ID,
                ro_tok,
                999,
                8,
                0x1000,
                &mut noop_w
            )
            .is_none()
    );
    assert!(
        hub.storage
            .read_claimed(VTX_P23_LINUX_CONTAINER_ID, ro_tok, 0, 8, 0, &mut noop_w)
            .is_none()
    );
    assert!(
        hub.storage
            .read_claimed(
                VTX_P23_LINUX_CONTAINER_ID,
                ro_tok,
                0,
                0,
                0x1000,
                &mut noop_w
            )
            .is_none()
    );
    assert!(
        hub.storage
            .read_claimed(
                VTX_P23_LINUX_CONTAINER_ID,
                ro_tok,
                0,
                8,
                0x1000,
                &mut fail_w
            )
            .is_none()
    );
    assert!(hub.storage.release(VTX_P23_LINUX_CONTAINER_ID, ro_tok));
    probes += 9;

    // Writable claim OOB / fail-read / cross-mount rename / collision rename attacks.
    let rw_tok = hub
        .storage
        .claim(
            VTX_P23_LINUX_CONTAINER_ID,
            VTX_P23_STOR_SRC_PATH.as_bytes(),
            true,
        )
        .unwrap();
    assert!(
        hub.storage
            .write_claimed(
                VTX_P23_LINUX_CONTAINER_ID,
                rw_tok,
                0,
                VTX_STOR_MAX_FILE_BYTES + 1,
                0x1000,
                &mut noop_r
            )
            .is_none()
    );
    assert!(
        hub.storage
            .write_claimed(
                VTX_P23_LINUX_CONTAINER_ID,
                rw_tok,
                VTX_STOR_MAX_FILE_BYTES,
                1,
                0x1000,
                &mut noop_r
            )
            .is_none()
    );
    assert!(
        hub.storage
            .write_claimed(
                VTX_P23_LINUX_CONTAINER_ID,
                rw_tok,
                0,
                16,
                0x1000,
                &mut fail_r
            )
            .is_none()
    );
    assert!(
        hub.storage
            .rename_and_fsync(VTX_P23_LINUX_CONTAINER_ID, rw_tok, b"/win_work/escape.txt")
            .is_none()
    );
    assert!(
        hub.storage
            .rename_and_fsync(
                VTX_P23_LINUX_CONTAINER_ID,
                rw_tok,
                VTX_P23_STOR_TRAVERSAL_PATH.as_bytes()
            )
            .is_none()
    );
    assert!(hub.storage.seed_file("/work/existing.txt", b"KEEP", false));
    assert!(
        hub.storage
            .rename_and_fsync(VTX_P23_LINUX_CONTAINER_ID, rw_tok, b"/work/existing.txt")
            .is_none()
    );
    assert!(hub.storage.release(VTX_P23_LINUX_CONTAINER_ID, rw_tok));
    probes += 6;

    // 2. Clipboard exfiltration & malformed MIME/size attacks (35+ probes).
    let bad_mimes: [&[u8]; 12] = [
        b"",
        b"text/plain\0",
        b"text/plain\r\n",
        b"text/ plain",
        b" text/plain",
        b"text/plain\t",
        b"TEXT/\x01",
        b"a/b\x1b[31m",
        b"a/b\x7f",
        b"image/png;x=\n",
        b"text/\xff",
        &[b'a'; 70],
    ];
    for m in bad_mimes {
        assert!(
            hub.clip_intent
                .copy_from_container(VTX_P23_LINUX_CONTAINER_ID, m, b"ok")
                .is_none()
        );
        probes += 1;
    }
    let big_clip = vec![b'X'; VTX_CLIP_MAX_BYTES + 1];
    assert!(
        hub.clip_intent
            .copy_from_container(VTX_P23_LINUX_CONTAINER_ID, b"text/plain", &big_clip)
            .is_none()
    );
    assert!(
        hub.clip_intent
            .copy_from_container(VTX_P23_LINUX_CONTAINER_ID, b"text/plain", b"")
            .is_none()
    );
    assert!(
        hub.clip_intent
            .copy_from_container(999, b"text/plain", b"hi")
            .is_none()
    );
    let g1 = hub
        .clip_intent
        .set_host_clipboard("text/plain", b"SECRET_CLIP")
        .unwrap();
    // Unapproved Manual paste denied for all 3 containers + unregistered container.
    for cid in [
        0u32,
        VTX_P23_LINUX_CONTAINER_ID,
        VTX_P23_OVMF_CONTAINER_ID,
        VTX_P23_ROGUE_CONTAINER_ID,
        777,
    ] {
        assert!(
            hub.clip_intent
                .paste_to_container(cid, 0x1000, 64, &mut noop_w)
                .is_none()
        );
        probes += 1;
    }
    // Wrong-gen approval rejected; approved paste with tiny cap/null GVA/fail write rejected;
    // new generation invalidates previous approval!
    assert!(!hub.clip_intent.approve_paste(VTX_P23_LINUX_CONTAINER_ID, 0));
    assert!(
        !hub.clip_intent
            .approve_paste(VTX_P23_LINUX_CONTAINER_ID, g1 + 1)
    );
    assert!(
        hub.clip_intent
            .approve_paste(VTX_P23_LINUX_CONTAINER_ID, g1)
    );
    assert!(
        hub.clip_intent
            .paste_to_container(VTX_P23_LINUX_CONTAINER_ID, 0, 64, &mut noop_w)
            .is_none()
    );
    assert!(
        hub.clip_intent
            .paste_to_container(VTX_P23_LINUX_CONTAINER_ID, 0x1000, 4, &mut noop_w)
            .is_none()
    );
    assert!(
        hub.clip_intent
            .paste_to_container(VTX_P23_LINUX_CONTAINER_ID, 0x1000, 64, &mut fail_w)
            .is_none()
    );
    let _g2 = hub
        .clip_intent
        .set_host_clipboard("text/plain", b"NEWER_SECRET")
        .unwrap();
    assert!(
        hub.clip_intent
            .paste_to_container(VTX_P23_LINUX_CONTAINER_ID, 0x1000, 64, &mut noop_w)
            .is_none()
    );
    probes += 10;

    // 3. Hostile typed intents & cross-container bleed attacks (45+ probes).
    let bad_uris: [&[u8]; 20] = [
        b"",
        b"ab",
        b"javascript:alert(1)",
        b"JAVASCRIPT:void(0)",
        b"file:///etc/passwd",
        b"FILE:///C:/Windows/System32/cmd.exe",
        b"data:text/html,<script>",
        b"vbscript:msgbox(1)",
        b"https://cranos.dev/../../etc/shadow",
        b"https://cranos.dev/\r\nX-Injected: 1",
        b"https://cranos.dev/\0evil",
        b"https://cranos.dev/a\\b",
        b"/etc/passwd",
        b"dir/sub.txt",
        b"ftp://evil.example/x",
        b"ssh://root@host",
        b"mailto:a@b\ncc:evil",
        b"https://ok.dev/\x1b[31m",
        b"https://ok.dev/\x7f",
        &[b'a'; 200],
    ];
    for u in bad_uris {
        assert!(validate_and_classify_intent(u).is_none());
        assert!(
            hub.clip_intent
                .send_intent(VTX_P23_LINUX_CONTAINER_ID, VTX_P23_OVMF_CONTAINER_ID, u)
                .is_none()
        );
        probes += 2;
    }
    // Self-send, unauthorized Rogue sender, unknown target, queue overflow!
    assert!(
        hub.clip_intent
            .send_intent(
                VTX_P23_LINUX_CONTAINER_ID,
                VTX_P23_LINUX_CONTAINER_ID,
                b"https://cranos.dev/self"
            )
            .is_none()
    );
    assert!(
        hub.clip_intent
            .send_intent(
                VTX_P23_ROGUE_CONTAINER_ID,
                VTX_P23_OVMF_CONTAINER_ID,
                b"https://cranos.dev/from-rogue"
            )
            .is_none()
    );
    assert!(
        hub.clip_intent
            .send_intent(
                VTX_P23_LINUX_CONTAINER_ID,
                999,
                b"https://cranos.dev/nobody"
            )
            .is_none()
    );
    for _ in 0..VTX_INTENT_MAX_PENDING {
        assert!(
            hub.clip_intent
                .send_intent(
                    VTX_P23_LINUX_CONTAINER_ID,
                    VTX_P23_OVMF_CONTAINER_ID,
                    b"https://cranos.dev/q"
                )
                .is_some()
        );
    }
    // 17th queued intent MUST fail closed!
    assert!(
        hub.clip_intent
            .send_intent(
                VTX_P23_LINUX_CONTAINER_ID,
                VTX_P23_OVMF_CONTAINER_ID,
                b"https://cranos.dev/overflow"
            )
            .is_none()
    );
    // Container 1 & Rogue cannot steal intents addressed to OVMF Container 2!
    assert!(
        hub.clip_intent
            .recv_intent(VTX_P23_LINUX_CONTAINER_ID, 0x1000, 192, &mut noop_w)
            .is_none()
    );
    assert!(
        hub.clip_intent
            .recv_intent(VTX_P23_ROGUE_CONTAINER_ID, 0x1000, 192, &mut noop_w)
            .is_none()
    );
    // Drain queue cleanly.
    let mut drain = [0u8; 64];
    for _ in 0..VTX_INTENT_MAX_PENDING {
        assert!(
            hub.clip_intent
                .pop_intent_for_host(VTX_P23_OVMF_CONTAINER_ID, &mut drain)
                .is_some()
        );
    }
    probes += 6;

    // 4. CranVR Dual-Eye + Venus Fence + 48 kHz Audio Sync attacks (30+ probes).
    let base_vr = VtxVrEyeAudioDescriptor {
        magic: VTX_VR_DESC_MAGIC,
        version: VTX_VR_DESC_VERSION,
        eye_w: VTX_VR_DEFAULT_EYE_W,
        eye_h: VTX_VR_DEFAULT_EYE_H,
        left_eye_gpa: 0x3000,
        right_eye_gpa: 0x3800,
        eye_bytes: 512,
        audio_rate_hz: 48_000,
        venus_fence_id: 2,
        frame_pts_us: 100_000,
        audio_pts_us: 97_000,
        frame_seq: 1,
    };
    let mut read_ram = |g: u64, d: &mut [u8]| {
        let s = g as usize;
        if s.checked_add(d.len()).is_none_or(|e| e > ram.len()) {
            return false;
        }
        d.copy_from_slice(&ram[s..s + d.len()]);
        true
    };
    let vr_mutations: [(&str, u32, VtxVrEyeAudioDescriptor, u64); 24] = [
        ("bad_owner_ovmf", VTX_P23_OVMF_CONTAINER_ID, base_vr, 2),
        ("bad_owner_rogue", VTX_P23_ROGUE_CONTAINER_ID, base_vr, 2),
        ("bad_owner_zero", 0, base_vr, 2),
        (
            "bad_magic",
            1,
            VtxVrEyeAudioDescriptor {
                magic: 0,
                ..base_vr
            },
            2,
        ),
        (
            "bad_version",
            1,
            VtxVrEyeAudioDescriptor {
                version: 9,
                ..base_vr
            },
            2,
        ),
        (
            "odd_eye_w",
            1,
            VtxVrEyeAudioDescriptor {
                eye_w: 1681,
                ..base_vr
            },
            2,
        ),
        (
            "odd_eye_h",
            1,
            VtxVrEyeAudioDescriptor {
                eye_h: 1679,
                ..base_vr
            },
            2,
        ),
        (
            "tiny_eye",
            1,
            VtxVrEyeAudioDescriptor {
                eye_w: 32,
                eye_h: 32,
                ..base_vr
            },
            2,
        ),
        (
            "huge_eye",
            1,
            VtxVrEyeAudioDescriptor {
                eye_w: 8192,
                eye_h: 8192,
                ..base_vr
            },
            2,
        ),
        (
            "bad_audio_44k",
            1,
            VtxVrEyeAudioDescriptor {
                audio_rate_hz: 44_100,
                ..base_vr
            },
            2,
        ),
        (
            "bad_audio_0",
            1,
            VtxVrEyeAudioDescriptor {
                audio_rate_hz: 0,
                ..base_vr
            },
            2,
        ),
        (
            "zero_eye_bytes",
            1,
            VtxVrEyeAudioDescriptor {
                eye_bytes: 0,
                ..base_vr
            },
            2,
        ),
        (
            "huge_eye_bytes",
            1,
            VtxVrEyeAudioDescriptor {
                eye_bytes: 8192,
                ..base_vr
            },
            2,
        ),
        (
            "zero_left_gpa",
            1,
            VtxVrEyeAudioDescriptor {
                left_eye_gpa: 0,
                ..base_vr
            },
            2,
        ),
        (
            "zero_right_gpa",
            1,
            VtxVrEyeAudioDescriptor {
                right_eye_gpa: 0,
                ..base_vr
            },
            2,
        ),
        (
            "equal_eye_gpa",
            1,
            VtxVrEyeAudioDescriptor {
                right_eye_gpa: 0x3000,
                ..base_vr
            },
            2,
        ),
        (
            "overlap_eyes",
            1,
            VtxVrEyeAudioDescriptor {
                right_eye_gpa: 0x3100,
                ..base_vr
            },
            2,
        ),
        (
            "oob_left_gpa",
            1,
            VtxVrEyeAudioDescriptor {
                left_eye_gpa: 0x20_0000,
                ..base_vr
            },
            2,
        ),
        (
            "oob_right_gpa",
            1,
            VtxVrEyeAudioDescriptor {
                right_eye_gpa: 0x20_0000,
                ..base_vr
            },
            2,
        ),
        (
            "unretired_fence",
            1,
            VtxVrEyeAudioDescriptor {
                venus_fence_id: 3,
                ..base_vr
            },
            2,
        ),
        (
            "zero_fence",
            1,
            VtxVrEyeAudioDescriptor {
                venus_fence_id: 0,
                ..base_vr
            },
            2,
        ),
        (
            "zero_seq",
            1,
            VtxVrEyeAudioDescriptor {
                frame_seq: 0,
                ..base_vr
            },
            2,
        ),
        (
            "skew_8001us",
            1,
            VtxVrEyeAudioDescriptor {
                audio_pts_us: 100_000 - (VTX_VR_MAX_AV_SKEW_US + 1),
                ..base_vr
            },
            2,
        ),
        (
            "skew_25ms",
            1,
            VtxVrEyeAudioDescriptor {
                audio_pts_us: 75_000,
                ..base_vr
            },
            2,
        ),
    ];
    for (name, cid, d, retired) in vr_mutations {
        assert!(
            hub.vr_sync
                .submit_frame(cid, &d, retired, ram.len() as u64, &mut read_ram)
                .is_none(),
            "VR mutation {name} must fail closed"
        );
        probes += 1;
    }
    // Identical left/right eye pixels & all-zero eye pixels must be rejected!
    let mut identical_r = |_: u64, dst: &mut [u8]| {
        dst.fill(0x55);
        true
    };
    assert!(
        hub.vr_sync
            .submit_frame(1, &base_vr, 2, ram.len() as u64, &mut identical_r)
            .is_none()
    );
    let mut zero_r = |_: u64, dst: &mut [u8]| {
        dst.fill(0);
        true
    };
    assert!(
        hub.vr_sync
            .submit_frame(1, &base_vr, 2, ram.len() as u64, &mut zero_r)
            .is_none()
    );
    // Accept one valid frame, then verify fence replay & non-monotonic seq/pts rejection!
    assert!(
        hub.vr_sync
            .submit_frame(1, &base_vr, 2, ram.len() as u64, &mut read_ram)
            .is_some()
    );
    assert!(
        hub.vr_sync
            .submit_frame(1, &base_vr, 5, ram.len() as u64, &mut read_ram)
            .is_none()
    );
    let replayed_fence = VtxVrEyeAudioDescriptor {
        frame_seq: 2,
        frame_pts_us: 111_111,
        audio_pts_us: 110_000,
        venus_fence_id: 2,
        ..base_vr
    };
    assert!(
        hub.vr_sync
            .submit_frame(1, &replayed_fence, 5, ram.len() as u64, &mut read_ram)
            .is_none()
    );
    let backwards_pts = VtxVrEyeAudioDescriptor {
        frame_seq: 2,
        frame_pts_us: 99_000,
        audio_pts_us: 99_000,
        venus_fence_id: 3,
        ..base_vr
    };
    assert!(
        hub.vr_sync
            .submit_frame(1, &backwards_pts, 5, ram.len() as u64, &mut read_ram)
            .is_none()
    );
    probes += 5;

    // Unknown VMCALL increments unknown_vmcalls_rejected and returns None.
    for unk in [0xDEAD_0001u64, 0xDEAD_0002, 0xFFFF_FFFF, 0xC4A0_00FF] {
        assert_eq!(
            hub.dispatch_vmcall(
                VTX_P23_ROGUE_CONTAINER_ID,
                unk,
                0,
                0,
                0,
                0,
                5,
                ram.len() as u64,
                &mut noop_r,
                &mut noop_w
            ),
            None
        );
        probes += 1;
    }
    assert_eq!(hub.unknown_vmcalls_rejected, 4);

    // 5. CRNVTXH2 malformed / truncated / bad-magic / bad-version / trailing probes (25+ probes).
    let good_blob = hub.encode_crnvtxh2();
    for cut in [0usize, 1, 7, 8, 11, 12, 20, 47] {
        assert_eq!(
            verify_crnvtxh2_noalloc(&good_blob[..cut]),
            Err(VtxVirtioModernError::BufferTooShort)
        );
        probes += 1;
    }
    let mut bad_magic = good_blob.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        verify_crnvtxh2_noalloc(&bad_magic),
        Err(VtxVirtioModernError::BadMagic)
    );
    let mut bad_ver = good_blob.clone();
    bad_ver[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        verify_crnvtxh2_noalloc(&bad_ver),
        Err(VtxVirtioModernError::UnsupportedVersion(99))
    );
    let mut trailing = good_blob.clone();
    trailing.insert(trailing.len() - 4, 0xEE);
    let new_crc = cranos_runtime::vtx_mmio::crc32_ieee(&trailing[..trailing.len() - 4]);
    let tlen = trailing.len();
    trailing[tlen - 4..].copy_from_slice(&new_crc.to_le_bytes());
    assert!(VtxHostServicesHub::decode_crnvtxh2(&trailing).is_err());
    probes += 3;

    // 6. 36 single-field invalid VtxHostServicesDualOsSummary mutations (fail-closed!).
    let base_sum = valid_summary();
    assert!(base_sum.passed());
    type SummaryMutator = (&'static str, fn(&mut VtxHostServicesDualOsSummary));
    let summary_mutators: [SummaryMutator; 36] = [
        ("balloon_bytes", |s| s.balloon_transfer_bytes = PAGE_2M),
        ("balloon_conserved", |s| {
            s.balloon_transfer_conserved_ok = false
        }),
        ("sound_crc", |s| s.sound_pcm_crc32 = 0),
        ("input_events", |s| s.input_events_delivered = 3),
        ("stor_rw", |s| s.storage_claim_write_read_ok = false),
        ("stor_receipt", |s| s.storage_rename_fsync_receipt = 0),
        ("stor_trav", |s| s.storage_traversal_denied = false),
        ("clip_copy", |s| s.clipboard_copy_ok = false),
        ("clip_man_deny", |s| s.clipboard_manual_denied_ok = false),
        ("clip_app_paste", |s| s.clipboard_approved_paste_ok = false),
        ("intent_ovmf", |s| s.intent_delivered_to_ovmf_ok = false),
        ("vr_seq", |s| s.vr_frame_seq = 0),
        ("vr_fence", |s| s.vr_venus_fence = 0),
        ("vr_skew", |s| s.vr_av_skew_us = VTX_VR_MAX_AV_SKEW_US + 1),
        ("vr_lcrc_0", |s| s.vr_left_crc = 0),
        ("vr_rcrc_0", |s| s.vr_right_crc = 0),
        ("vr_crc_eq", |s| s.vr_right_crc = s.vr_left_crc),
        ("h2_noalloc", |s| s.crnvtxh2_noalloc_ok = false),
        ("arena_mid", |s| s.arena_bytes_mid = PAGE_4K),
        ("dual_sim", |s| s.dual_os_simultaneous = false),
        ("same_apic", |s| s.ovmf_host_apic = s.linux_host_apic),
        ("linux_vpid_0", |s| s.linux_vpid = 0),
        ("ovmf_vpid_0", |s| s.ovmf_vpid = 0),
        ("same_vpid", |s| s.ovmf_vpid = s.linux_vpid),
        ("linux_eptp_0", |s| s.linux_eptp = 0),
        ("ovmf_eptp_0", |s| s.ovmf_eptp = 0),
        ("same_eptp", |s| s.ovmf_eptp = s.linux_eptp),
        ("win_count", |s| s.linux_win_count = 1),
        ("linux_ok", |s| s.linux_ok = false),
        ("ovmf_ok", |s| s.ovmf_ok = false),
        ("ovmf_pid", |s| s.ovmf_pid = 9999),
        ("rogue_vmcalls", |s| s.rogue_malformed_vmcalls_rejected = 3),
        ("rogue_tf", |s| s.rogue_triple_fault_trapped = false),
        ("rogue_ept", |s| s.rogue_ept_violation_trapped = false),
        ("rogue_locks", |s| s.rogue_locks_revoked = 0),
        ("arena_after", |s| s.arena_bytes_after = PAGE_4K),
    ];
    for (label, mutate) in summary_mutators {
        let mut s = base_sum.clone();
        mutate(&mut s);
        assert!(!s.passed(), "Summary mutation {label} must fail closed");
        probes += 1;
    }
    let mut bad_reclaim = base_sum.clone();
    bad_reclaim.rogue_arena_reclaimed_bytes = PAGE_2M - PAGE_4K;
    assert!(!bad_reclaim.passed());
    let mut bad_lbase = base_sum.clone();
    bad_lbase.linux_base_preserved = false;
    assert!(!bad_lbase.passed());
    let mut bad_wbase = base_sum;
    bad_wbase.ovmf_base_preserved = false;
    assert!(!bad_wbase.passed());
    probes += 3;

    // 7. Malformed VMCALL ABI boundary & truncated CRNVTXH2 length matrix (30+ probes).
    let vmcall_bad_args: [(u64, u64, u64, u64, u64); 14] = [
        (HC_VTX_STOR_CLAIM, 0, 10, 0, 0),
        (HC_VTX_STOR_CLAIM, 0x1000, 0, 0, 0),
        (HC_VTX_STOR_CLAIM, 0x1000, 512, 0, 0),
        (HC_VTX_STOR_CLAIM, 0x1000, 10, 2, 0),
        (HC_VTX_STOR_RENAME_FSYNC, 1, 0, 10, 0),
        (HC_VTX_STOR_RENAME_FSYNC, 1, 0x1000, 0, 0),
        (HC_VTX_STOR_RENAME_FSYNC, 1, 0x1000, 512, 0),
        (HC_VTX_CLIP_COPY, 0, 10, 0x1000, 10),
        (HC_VTX_CLIP_COPY, 0x1000, 10, 0, 10),
        (HC_VTX_CLIP_COPY, 0x1000, 0, 0x1000, 10),
        (HC_VTX_CLIP_COPY, 0x1000, 10, 0x1000, 0),
        (HC_VTX_INTENT_SEND, 2, 0, 10, 0),
        (HC_VTX_INTENT_SEND, 2, 0x1000, 0, 0),
        (HC_VTX_VR_SUBMIT_FRAME, 0x1000, 32, 0, 0),
    ];
    for (nr, a0, a1, a2, a3) in vmcall_bad_args {
        assert_eq!(
            hub.dispatch_vmcall(
                VTX_P23_LINUX_CONTAINER_ID,
                nr,
                a0,
                a1,
                a2,
                a3,
                5,
                ram.len() as u64,
                &mut fail_r,
                &mut fail_w
            ),
            Some(0)
        );
        probes += 1;
    }
    // Truncated CRNVTXH2 blobs at 20 intermediate offsets must all fail decode!
    for cut in (48..good_blob.len()).step_by((good_blob.len() - 48).max(1) / 20 + 1) {
        assert!(verify_crnvtxh2_noalloc(&good_blob[..cut]).is_err());
        assert!(VtxHostServicesHub::decode_crnvtxh2(&good_blob[..cut]).is_err());
        probes += 2;
    }

    assert!(
        probes >= 250,
        "Expected >= 250 adversarial fail-closed probes, ran {probes}"
    );
}

#[test]
#[ignore]
fn bench_vtx_host_services_abab_throughput() {
    const ITERS: usize = 20_000;
    let mut hub = VtxHostServicesHub::new_phase23_default();
    assert!(
        hub.clip_intent
            .set_policy(VTX_P23_OVMF_CONTAINER_ID, ClipboardPolicy::Auto)
    );
    let mut ram = vec![0u8; 64 * 1024];
    let src_gpa = 0x1000u64;
    let pay_gpa = 0x1200u64;
    let out_gpa = 0x1400u64;
    let mime_gpa = 0x1600u64;
    let clip_gpa = 0x1700u64;
    let uri_gpa = 0x1900u64;
    let recv_gpa = 0x1A00u64;
    let vrd_gpa = 0x2000u64;
    let leye_gpa = 0x3000u64;
    let reye_gpa = 0x3800u64;
    ram[src_gpa as usize..src_gpa as usize + VTX_P23_STOR_SRC_PATH.len()]
        .copy_from_slice(VTX_P23_STOR_SRC_PATH.as_bytes());
    ram[pay_gpa as usize..pay_gpa as usize + VTX_P23_STOR_PAYLOAD.len()]
        .copy_from_slice(VTX_P23_STOR_PAYLOAD);
    ram[mime_gpa as usize..mime_gpa as usize + VTX_P23_CLIP_MIME.len()]
        .copy_from_slice(VTX_P23_CLIP_MIME.as_bytes());
    ram[clip_gpa as usize..clip_gpa as usize + VTX_P23_CLIP_COPY_DATA.len()]
        .copy_from_slice(VTX_P23_CLIP_COPY_DATA);
    ram[uri_gpa as usize..uri_gpa as usize + VTX_P23_INTENT_URI.len()]
        .copy_from_slice(VTX_P23_INTENT_URI.as_bytes());
    fill_distinct_eyes(&mut ram, leye_gpa as usize, reye_gpa as usize, 512);
    let snap = hub.encode_crnvtxh2();
    let ram_len = ram.len() as u64;

    let mut run_zero_alloc = |mem: &mut [u8], seq_base: u64| -> (u128, usize) {
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (allocs, _, _) = measure_allocs(|| {
            let cell = std::cell::RefCell::new(mem);
            let mut r = |g: u64, d: &mut [u8]| {
                let b = cell.borrow();
                let s = g as usize;
                if s.checked_add(d.len()).is_none_or(|e| e > b.len()) {
                    return false;
                }
                d.copy_from_slice(&b[s..s + d.len()]);
                true
            };
            let mut w = |g: u64, src: &[u8]| {
                let mut b = cell.borrow_mut();
                let s = g as usize;
                if s.checked_add(src.len()).is_none_or(|e| e > b.len()) {
                    return false;
                }
                b[s..s + src.len()].copy_from_slice(src);
                true
            };
            for i in 0..ITERS as u64 {
                let step = seq_base + i + 1;
                let tok = hub
                    .dispatch_vmcall(
                        1,
                        HC_VTX_STOR_CLAIM,
                        src_gpa,
                        VTX_P23_STOR_SRC_PATH.len() as u64,
                        1,
                        0,
                        step,
                        ram_len,
                        &mut r,
                        &mut w,
                    )
                    .unwrap();
                sink ^= hub
                    .dispatch_vmcall(
                        1,
                        HC_VTX_STOR_READ,
                        tok,
                        out_gpa,
                        64,
                        0,
                        step,
                        ram_len,
                        &mut r,
                        &mut w,
                    )
                    .unwrap();
                sink ^= hub
                    .dispatch_vmcall(
                        1,
                        HC_VTX_STOR_RELEASE,
                        tok,
                        0,
                        0,
                        0,
                        step,
                        ram_len,
                        &mut r,
                        &mut w,
                    )
                    .unwrap();
                sink ^= hub
                    .dispatch_vmcall(
                        1,
                        HC_VTX_CLIP_COPY,
                        mime_gpa,
                        VTX_P23_CLIP_MIME.len() as u64,
                        clip_gpa,
                        VTX_P23_CLIP_COPY_DATA.len() as u64,
                        step,
                        ram_len,
                        &mut r,
                        &mut w,
                    )
                    .unwrap();
                sink ^= hub
                    .dispatch_vmcall(
                        1,
                        HC_VTX_INTENT_SEND,
                        2,
                        uri_gpa,
                        VTX_P23_INTENT_URI.len() as u64,
                        0,
                        step,
                        ram_len,
                        &mut r,
                        &mut w,
                    )
                    .unwrap();
                sink ^= hub
                    .dispatch_vmcall(
                        2,
                        HC_VTX_INTENT_RECV,
                        recv_gpa,
                        192,
                        0,
                        0,
                        step,
                        ram_len,
                        &mut r,
                        &mut w,
                    )
                    .unwrap();
                let wire = VtxVrEyeAudioDescriptor {
                    magic: VTX_VR_DESC_MAGIC,
                    version: VTX_VR_DESC_VERSION,
                    eye_w: VTX_VR_DEFAULT_EYE_W,
                    eye_h: VTX_VR_DEFAULT_EYE_H,
                    left_eye_gpa: leye_gpa,
                    right_eye_gpa: reye_gpa,
                    eye_bytes: 512,
                    audio_rate_hz: 48_000,
                    venus_fence_id: step,
                    frame_pts_us: step * 11_111,
                    audio_pts_us: step * 11_111 - 2_000,
                    frame_seq: step,
                }
                .encode_wire();
                let _ = w(vrd_gpa, &wire);
                sink ^= hub
                    .dispatch_vmcall(
                        1,
                        HC_VTX_VR_SUBMIT_FRAME,
                        vrd_gpa,
                        VTX_VR_DESC_WIRE_BYTES as u64,
                        0,
                        0,
                        step,
                        ram_len,
                        &mut r,
                        &mut w,
                    )
                    .unwrap();
                sink ^= u64::from(verify_crnvtxh2_noalloc(&snap).is_ok());
            }
        });
        black_box(sink);
        (t0.elapsed().as_nanos(), allocs)
    };

    let run_naive_alloc = |mem: &[u8]| -> (u128, usize) {
        let mut sink = 0u64;
        let t0 = Instant::now();
        let (allocs, _, _) = measure_allocs(|| {
            for i in 0..ITERS as u64 {
                let p: String = String::from(VTX_P23_STOR_SRC_PATH);
                let data: Vec<u8> = VTX_P23_STOR_PAYLOAD.to_vec();
                let mime: String = String::from(VTX_P23_CLIP_MIME);
                let clip: Vec<u8> = VTX_P23_CLIP_COPY_DATA.to_vec();
                let uri: String = String::from(VTX_P23_INTENT_URI);
                let leye: Vec<u8> = mem[leye_gpa as usize..leye_gpa as usize + 512].to_vec();
                let reye: Vec<u8> = mem[reye_gpa as usize..reye_gpa as usize + 512].to_vec();
                let snap_copy: Vec<u8> = snap.clone();
                sink ^= u64::from(cranos_runtime::vtx_mmio::crc32_ieee(&leye))
                    ^ u64::from(cranos_runtime::vtx_mmio::crc32_ieee(&reye))
                    ^ u64::from(cranos_runtime::vtx_mmio::crc32_ieee(&data))
                    ^ u64::from(cranos_runtime::vtx_mmio::crc32_ieee(&clip))
                    ^ u64::from(verify_crnvtxh2_noalloc(&snap_copy).is_ok())
                    ^ (p.len() + mime.len() + uri.len()) as u64
                    ^ i;
            }
        });
        black_box(sink);
        (t0.elapsed().as_nanos(), allocs)
    };

    let (a1, al_a1) = run_zero_alloc(&mut ram, 0);
    let (b1, al_b1) = run_naive_alloc(&ram);
    let (a2, al_a2) = run_zero_alloc(&mut ram, ITERS as u64);
    let (b2, al_b2) = run_naive_alloc(&ram);

    let a_avg = ((a1 + a2) / 2) as f64 / (ITERS as f64);
    let b_avg = ((b1 + b2) / 2) as f64 / (ITERS as f64);
    println!(
        "Phase 23 ABAB ({ITERS} cycles x 8 ops): zero-alloc A=({a1}ns/{a2}ns, {a_avg:.1}ns/cycle, allocs={al_a1}/{al_a2}) vs naive-alloc B=({b1}ns/{b2}ns, {b_avg:.1}ns/cycle, allocs={al_b1}/{al_b2}), speedup={:.2}x",
        b_avg / a_avg.max(1.0)
    );
    assert_eq!(al_a1, 0);
    assert_eq!(al_a2, 0);
    assert!(al_b1 >= ITERS * 5);
    assert!(al_b2 >= ITERS * 5);
    assert!(
        a_avg < b_avg,
        "Expected zero-alloc table-CRC path A ({a_avg:.1}ns) to beat naive-alloc bit-CRC path B ({b_avg:.1}ns)"
    );
}
