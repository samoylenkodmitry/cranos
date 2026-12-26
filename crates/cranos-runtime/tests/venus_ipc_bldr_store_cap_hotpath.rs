use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::PhysicalExtent;
use cranos_runtime::builder::{
    Builds, application_failure, application_failure_into, decode_application, decode_output,
    decode_output_into, log_tail, log_tail_into, normalize_ram_path, normalize_ram_path_into,
    parse_workspace_entries_into,
};
use cranos_runtime::capture_pipeline::{
    AudioCaptureMix, CaptureEnvironment, CaptureLedgerSnapshot, CapturePipeline, CaptureRect,
    CaptureSavePolicy, CaptureSource, EncodedMediaChunk, MediaChunkKind, RecordingChunkStatus,
    RecordingStartConfig, RedactionMask, VideoCodec, VisibleSurfaceDescriptor,
    apply_redaction_masks_rgba, collect_redaction_masks_into, decode_ledger, decode_ledger_into,
    encode_ledger_snapshot,
};
use cranos_runtime::gpu_protocol::{
    CLIENT_FLAG_EVENT_FIRST, CLIENT_FLAG_FENCE_READY, CLIENT_FLAG_RENDERER_DRAIN,
    CLIENT_FLAG_SUBMIT_FENCED, FrameHeader, HEADER_BYTES, Opcode, ServiceBackingRegions,
    WireStatus,
};
use cranos_runtime::gpu_service::{ShmWindow, VIRTIO_GPU_CAPSET_VENUS};
use cranos_runtime::lock::{
    self, Derive, Disk, File as LockFile, Key, Press, Protection, Screen, Task, Typed,
};
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::sealed::{self, MainKey, Save};
use cranos_runtime::service_ipc::{
    CameraFrame, HttpHeadersRef, HttpMethod, SERVICE_IPC_HEADER_LEN, ServiceBroker,
    ServiceCapability, ServiceProvider, ServiceRequest, ServiceRequestRef, ServiceResponseRef,
    TlsHttpReply, decode_response_ref, encode_request_into, encode_request_ref_into,
};
use cranos_runtime::storage_service::{
    FsKind, PartitionDesc, StorageLeaseTable, parts_from_bytes_into, parts_to_bytes_into,
};
use cranos_runtime::store_keys::{Keys, Kind, Name, Older, Outside, State, Write};
use cranos_runtime::venus_bridge::{
    CardToken, VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE, VIRTIO_GPU_BLOB_MEM_HOST3D,
    VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB,
    VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, VIRTIO_GPU_CMD_SUBMIT_3D, VIRTIO_GPU_FLAG_FENCE, VenusBridge,
};
use cranos_runtime::windows_disk::WindowsDisk;

struct CountingAlloc;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ACTIVE.with(|a| {
            if a.get() {
                ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ACTIVE.with(|a| {
            if a.get() {
                ALLOCS.with(|c| c.set(c.get().saturating_add(1)));
                BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    ACTIVE.with(|a| a.set(true));
    let out = f();
    ACTIVE.with(|a| a.set(false));
    (out, ALLOCS.with(|c| c.get()), BYTES.with(|b| b.get()))
}

fn write_reply(
    dst: &mut [u8],
    op: Opcode,
    status: WireStatus,
    client_gen: u32,
    seq: u64,
    payload: &[u8],
) -> usize {
    let hdr = FrameHeader {
        opcode: op,
        status_or_flags: status as u32,
        payload_len: payload.len() as u32,
        client_generation: client_gen,
        seq,
    }
    .encode();
    dst[..HEADER_BYTES].copy_from_slice(&hdr);
    dst[HEADER_BYTES..HEADER_BYTES + payload.len()].copy_from_slice(payload);
    HEADER_BYTES + payload.len()
}

fn setup_venus() -> (VenusBridge, cranos_runtime::gpu_service::ClientGrant, u64) {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 256 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut tx = [0u8; 512];
    let mut rx = [0u8; 512];
    let mut reply_buf = [0u8; 64];

    let _n = bridge.drain_service_tx_into(&mut tx);
    let seq_hello = u64::from_le_bytes(tx[24..32].try_into().unwrap());
    let mut hp = [0u8; 16];
    hp[0..4].copy_from_slice(&4u32.to_le_bytes());
    hp[4..8].copy_from_slice(&1u32.to_le_bytes());
    hp[8..12].copy_from_slice(&64u32.to_le_bytes());
    let rn = write_reply(&mut rx, Opcode::Hello, WireStatus::Ok, 0, seq_hello, &hp);
    bridge.push_service_rx(&rx[..rn]).unwrap();

    let shm = ShmWindow::new(0x4_0000_0000, 16 << 20).unwrap();
    let grant = bridge.register_client(shm, 8 << 20, 1280, 720).unwrap();
    let _n = bridge.drain_service_tx_into(&mut tx);
    let seq_open = u64::from_le_bytes(tx[24..32].try_into().unwrap());
    let mut op = [0u8; 16];
    op[0..4].copy_from_slice(&1001u32.to_le_bytes());
    op[4..8].copy_from_slice(&1u32.to_le_bytes());
    op[8..12].copy_from_slice(&64u32.to_le_bytes());
    let flags = CLIENT_FLAG_RENDERER_DRAIN
        | CLIENT_FLAG_FENCE_READY
        | CLIENT_FLAG_SUBMIT_FENCED
        | CLIENT_FLAG_EVENT_FIRST;
    op[12..16].copy_from_slice(&flags.to_le_bytes());
    let rn = write_reply(
        &mut rx,
        Opcode::ClientOpen,
        WireStatus::Ok,
        grant.client_generation as u32,
        seq_open,
        &op,
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();

    let mut ctx_cmd = [0u8; 96];
    ctx_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_CTX_CREATE.to_le_bytes());
    ctx_cmd[16..20].copy_from_slice(&1u32.to_le_bytes());
    ctx_cmd[24..28].copy_from_slice(&5u32.to_le_bytes());
    ctx_cmd[28..32].copy_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    ctx_cmd[32..37].copy_from_slice(b"venus");
    bridge.submit_guest_cmd(grant, 1, &ctx_cmd, 64).unwrap();
    let n = bridge.drain_service_tx_into(&mut tx);
    let seq_ctx = u64::from_le_bytes(tx[24..32].try_into().unwrap());
    let rn = write_reply(
        &mut rx,
        Opcode::CtxCreate,
        WireStatus::Ok,
        grant.client_generation as u32,
        seq_ctx,
        &[],
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();
    let _ = bridge
        .pop_guest_completion_into(grant, &mut reply_buf)
        .unwrap();

    let mut create = [0u8; 56];
    create[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB.to_le_bytes());
    create[16..20].copy_from_slice(&1u32.to_le_bytes());
    create[24..28].copy_from_slice(&1u32.to_le_bytes());
    create[28..32].copy_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    create[32..36].copy_from_slice(&VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE.to_le_bytes());
    create[40..48].copy_from_slice(&1u64.to_le_bytes());
    create[48..56].copy_from_slice(&(4 * PAGE_4K).to_le_bytes());
    bridge.submit_guest_cmd(grant, 2, &create, 64).unwrap();
    let _ = bridge.drain_service_tx_into(&mut tx);
    let seq_b = u64::from_le_bytes(tx[24..32].try_into().unwrap());
    let rn = write_reply(
        &mut rx,
        Opcode::CreateBlob,
        WireStatus::Ok,
        grant.client_generation as u32,
        seq_b,
        &[1, 0, 0, 0, 0, 0, 0, 0],
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();
    let _ = bridge
        .pop_guest_completion_into(grant, &mut reply_buf)
        .unwrap();

    let mut map_cmd = [0u8; 40];
    map_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB.to_le_bytes());
    map_cmd[16..20].copy_from_slice(&1u32.to_le_bytes());
    map_cmd[24..28].copy_from_slice(&1u32.to_le_bytes());
    map_cmd[32..40].copy_from_slice(&(8 * PAGE_4K).to_le_bytes());
    bridge.submit_guest_cmd(grant, 3, &map_cmd, 64).unwrap();
    let _ = bridge.drain_service_tx_into(&mut tx);
    let seq_m = u64::from_le_bytes(tx[24..32].try_into().unwrap());
    let mut mp = [0u8; 32];
    mp[0..8].copy_from_slice(&(4 * PAGE_4K).to_le_bytes());
    mp[8..12].copy_from_slice(&1u32.to_le_bytes());
    mp[12..16].copy_from_slice(&1u32.to_le_bytes());
    mp[16..24].copy_from_slice(&16u64.to_le_bytes());
    mp[24..32].copy_from_slice(&4u64.to_le_bytes());
    let rn = write_reply(
        &mut rx,
        Opcode::MapBlob,
        WireStatus::Ok,
        grant.client_generation as u32,
        seq_m,
        &mp,
    );
    bridge.push_service_rx(&rx[..rn]).unwrap();
    let _ = bridge
        .pop_guest_completion_into(grant, &mut reply_buf)
        .unwrap();
    let _ = n;
    (bridge, grant, 0x4_0000_0000 + 8 * PAGE_4K)
}

fn build_crws_archive(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(b"CRWS0001");
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for &(name, data) in entries {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
    }
    out
}

#[derive(Default)]
struct CountingTlsProvider {
    seen_header_bytes: usize,
}

impl ServiceProvider for CountingTlsProvider {
    fn on_tls_http_ref(
        &mut self,
        _proc_id: u64,
        _method: HttpMethod,
        _host: &str,
        _port: u16,
        _path: &str,
        headers: HttpHeadersRef<'_>,
        _body: &[u8],
    ) -> Result<TlsHttpReply, i64> {
        for (k, v) in headers.iter() {
            self.seen_header_bytes = self.seen_header_bytes.wrapping_add(k.len() + v.len());
        }
        Ok(TlsHttpReply {
            status_code: 204,
            headers: Vec::new(),
            body: Vec::new(),
        })
    }
}

fn test_random(out: &mut [u8]) -> Result<(), &'static str> {
    for (i, b) in out.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(37).wrapping_add(11);
    }
    Ok(())
}

#[derive(Default)]
struct TestDisk {
    files: BTreeMap<Name, Vec<u8>>,
}

impl TestDisk {
    fn file(&self, name: Name) -> LockFile<'_> {
        match self.files.get(&name) {
            Some(bytes) => LockFile::Content(bytes),
            None => LockFile::Missing,
        }
    }
}

impl Outside for TestDisk {
    fn write(&mut self, name: Name, data: &[u8]) -> Result<(), String> {
        self.files.insert(name, data.to_vec());
        Ok(())
    }
    fn retire(&mut self, _board: &[u8; 16]) -> Result<(), String> {
        Ok(())
    }
}

struct TestHands {
    keys: Keys,
    disk: TestDisk,
    works: Vec<(u64, Derive)>,
    old_works: Vec<(u64, Derive)>,
}

impl TestHands {
    fn new(files: &BTreeMap<Name, Vec<u8>>) -> Self {
        let disk = TestDisk {
            files: files.clone(),
        };
        let prot = lock::protection(disk.file(Name::LockKey), disk.file(Name::LockCopy));
        let mut raw = [9u8; 32];
        let board = Some(MainKey {
            id: [9u8; 16],
            key: sealed::Key::take(&mut raw),
        });
        let keys = Keys::at_start(
            disk.file(Name::StoreKey),
            disk.file(Name::StoreCopy),
            &prot,
            board,
        );
        Self {
            keys,
            disk,
            works: Vec::new(),
            old_works: Vec::new(),
        }
    }

    fn run(&mut self) {
        for (num, mut work) in self.works.drain(..) {
            let mut res = work.step(u32::MAX).unwrap();
            self.keys.derived(num, sealed::Key::take(&mut res));
        }
        if let Some(writes) = self.keys.step(&test_random) {
            self.bring(writes);
        }
    }

    fn bring(&mut self, writes: Vec<Write>) {
        let mut ok = 0usize;
        for (n, d) in &writes {
            if self.disk.write(*n, d).is_ok() {
                ok += 1;
            } else {
                break;
            }
        }
        self.keys.written(ok);
    }
}

impl Disk for TestHands {
    fn write_attempts(&mut self, _: u32) -> Result<(), String> {
        Ok(())
    }
    fn typed(&mut self, typed: &Typed, key: &Key) {
        if let Some(w) = self.keys.typed(typed, key, [7u8; 16]) {
            self.works.push(w);
        }
    }
    fn checked(&mut self, right: bool) {
        self.keys.checked(right);
    }
    fn typed_new(&mut self, typed: &Typed, rounds: u32) {
        self.works
            .push(self.keys.typed_new(typed, [5u8; 16], rounds));
    }
    fn is_ready(&mut self) -> bool {
        self.run();
        self.keys.is_ready()
    }
    fn typed_old(&mut self, typed: &Typed) {
        self.keys.typed_old_into(typed, &mut self.old_works);
        self.works.append(&mut self.old_works);
    }
    fn old_end(&mut self) -> Option<Older> {
        self.run();
        self.keys.old_end()
    }
    fn write_key(&mut self, key: Option<&Key>) -> Result<(), String> {
        self.keys.write(key, &test_random, &mut self.disk)
    }
}

fn drive_screen(screen: &mut Screen, hands: &mut TestHands, text: &str) {
    for ch in text.chars() {
        screen.press(Press::Char(ch), 0, hands);
    }
    screen.press(Press::Enter, 0, hands);
    while screen.has_work(0) {
        screen.work(1, 0, hands);
    }
    hands.run();
}

#[test]
fn bit_exact_parity_across_all_six_modules() {
    // 1. venus_bridge & parking parity
    let (mut bridge, grant, map_va) = setup_venus();
    let mut ram_out = Vec::new();
    let tr = |va: u64| Some((va, 0x2_0001_0000 + (va - map_va)));
    bridge
        .mapped_ram_into(grant, map_va, 8192, tr, &mut ram_out)
        .unwrap();
    assert_eq!(
        Some(ram_out.clone()),
        bridge.mapped_ram(grant, map_va, 8192, tr)
    );

    let tok = CardToken {
        program: String::from("beat-saber"),
        copy: 42,
    };
    let park_actions = bridge.park(grant, tok.clone(), 123).unwrap();
    assert_eq!(park_actions.len(), 1);
    let mut parked_buf = Vec::new();
    bridge.parked_into(&mut parked_buf);
    assert_eq!(parked_buf, bridge.parked());
    let mut parked_buf2 = Vec::new();
    bridge.parked_into(&mut parked_buf2);
    assert_eq!(parked_buf2[0].program, "beat-saber");
    if let cranos_runtime::venus_bridge::GuestNptAction::Unmap { revocation_id, .. } =
        park_actions[0]
    {
        bridge.confirm_guest_npt_unmapped(revocation_id).unwrap();
    }
    assert!(bridge.holds(&tok));
    let mut close_out = Vec::new();
    let grant2 = bridge
        .register_client(
            ShmWindow::new(0x5_0000_0000, 4 << 20).unwrap(),
            2 << 20,
            800,
            600,
        )
        .unwrap();
    bridge.close_client_into(grant2, &mut close_out).unwrap();
    assert!(close_out.is_empty());

    // 2. service_ipc camera pool + tls_http_ref parity
    let mut broker = ServiceBroker::new();
    let proc_id = 77u64;
    let cam_grant = broker
        .grant(
            proc_id,
            ServiceCapability::CameraLease {
                device_id: 1,
                max_leases: 2,
                max_frame_bytes: 16384,
                max_inflight_frames: 4,
            },
        )
        .unwrap();
    let mut wire_req = [0u8; 512];
    let mut wire_resp = [0u8; 8192];
    let rn = encode_request_ref_into(
        1,
        &ServiceRequestRef::CameraAcquireLease { device_id: 1 },
        &mut wire_req,
    )
    .unwrap();
    let wn = broker
        .dispatch_frame_into(proc_id, &wire_req[..rn], &mut wire_resp)
        .unwrap();
    let (_, _, _, Ok(ServiceResponseRef::CameraLeaseAcquired { lease_id, .. })) =
        decode_response_ref(&wire_resp[..wn]).unwrap()
    else {
        panic!("expected camera lease");
    };
    let frame_bytes = vec![0x5Au8; 1024];
    broker
        .enqueue_camera_frame_slice(1, 32, 32, &frame_bytes)
        .unwrap();
    let an = encode_request_ref_into(
        2,
        &ServiceRequestRef::CameraAcquireFrame { lease_id },
        &mut wire_req,
    )
    .unwrap();
    let aw = broker
        .dispatch_frame_into(proc_id, &wire_req[..an], &mut wire_resp)
        .unwrap();
    let (_, _, _, Ok(ServiceResponseRef::CameraFrameAcquired { bytes, .. })) =
        decode_response_ref(&wire_resp[..aw]).unwrap()
    else {
        panic!("expected acquired camera frame");
    };
    assert_eq!(bytes, frame_bytes.as_slice());
    let rev = broker.revoke_grant(proc_id, cam_grant);
    assert_eq!(
        (
            rev.grants_revoked,
            rev.camera_leases_closed,
            rev.camera_frames_reclaimed
        ),
        (1, 1, 1)
    );
    assert!(
        broker
            .enqueue_camera_frame(
                1,
                CameraFrame {
                    width: 8,
                    height: 8,
                    bytes: vec![1; 64]
                }
            )
            .is_ok()
    );

    // 3. builder parity (normalize_ram_path_into, decode_output_into, log_tail_into, application_failure_into)
    let mut path_buf = String::new();
    normalize_ram_path_into("  /ram/src/main.rs ", &mut path_buf);
    assert_eq!(path_buf, normalize_ram_path("  /ram/src/main.rs "));

    let archive = build_crws_archive(&[
        (".vm_status.txt", b"0\n"),
        (".vm_log.txt", b"compiling\nfinished ok\n"),
        ("app.elf", b"\x7fELFdummy"),
    ]);
    let mut decoded_files = Vec::new();
    decode_output_into(&archive, Some(0), &mut decoded_files).unwrap();
    assert_eq!(decoded_files, decode_output(&archive, Some(0)).unwrap());
    let mut tail_buf = String::new();
    assert!(log_tail_into(&decoded_files, &mut tail_buf));
    assert_eq!(Some(tail_buf), log_tail(&decoded_files));

    let failed_archive = build_crws_archive(&[
        (".vm_status.txt", b"7\n"),
        (".vm_log.txt", b"line 1\npanic at root\n"),
        ("big.bin", &[0x99u8; 4096]),
    ]);
    let app_files = decode_application(&failed_archive, Some(2)).unwrap();
    let mut fail_buf = String::new();
    assert!(application_failure_into(
        "cranos-app",
        &app_files,
        &mut fail_buf
    ));
    assert_eq!(
        Some(fail_buf),
        application_failure("cranos-app", &app_files)
    );
    assert_eq!(
        decode_output(&failed_archive, Some(2)).unwrap_err(),
        decode_output(&failed_archive, None).unwrap_err().replace(
            "guest interrupted before shutdown",
            "exit_status=7 shutdown=2"
        )
    );

    let mut builds = Builds::new();
    let b1 = builds.begin();
    builds
        .publish_with_backend(
            b1,
            cranos_runtime::builder::BuildBackend::NativeProcess,
            vec![(String::from("app.elf"), b"\x7fELF123".to_vec())],
            None,
        )
        .unwrap();
    builds.pin(b1).unwrap();
    let mut visited = Vec::new();
    builds.visit_pinned(|id, name, sz, k| visited.push((id, name.to_string(), sz, k)));
    assert_eq!(visited.len(), 1);

    // 4. storage_service parity
    let mut st = StorageLeaseTable::new();
    assert!(st.register_partition(PartitionDesc {
        vol_name: String::from("vol0"),
        disk_idx: 0,
        part_num: 1,
        byte_start: 1 << 20,
        byte_len: 128 << 20,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: vec![1, 2, 3],
    }));
    let (sgen, slots) = st.claim_partitions_for_service(|_| true);
    assert!(st.confirm_mounted(sgen, "vol0", true));
    let mut fname = String::new();
    st.free_name_into(FsKind::Ext4, &mut fname);
    assert_eq!(fname, st.free_name(FsKind::Ext4));
    assert_eq!(slots[0].desc.virtio_serial(0, true, false), {
        let mut s = String::new();
        slots[0].desc.write_virtio_serial(0, true, false, &mut s);
        s
    });
    assert_eq!(
        st.file_map_by_vol_ref("vol0").unwrap().1,
        st.file_map_by_vol("vol0").unwrap().1
    );
    assert_eq!(
        st.file_map_ref(0, 1 << 20).unwrap().1,
        st.file_map(0, 1 << 20).unwrap().1
    );
    let mut slots_buf = Vec::new();
    st.mounted_slots_into(sgen, &mut slots_buf);
    assert_eq!(slots_buf, st.mounted_slots(sgen));
    let mut snap_buf = Vec::new();
    st.snapshot_into(&mut snap_buf);
    assert_eq!(snap_buf, st.snapshot());
    let cid = st
        .claim_file(
            0,
            "/vol0/swap.bin",
            vec![
                PhysicalExtent {
                    log_start: 0,
                    phys_start: 2 << 20,
                    len: 8192,
                },
                PhysicalExtent {
                    log_start: 8192,
                    phys_start: 4 << 20,
                    len: 8192,
                },
            ],
        )
        .unwrap();
    assert!(cid > 0);
    let mut fos = Vec::new();
    st.files_of_service_into(sgen, &mut fos);
    assert_eq!(fos, st.files_of_service(sgen));
    let mut looked = Vec::new();
    st.looked_at_into(0, None, &[(1 << 20, WindowsDisk::Closed)], &mut looked);
    assert!(looked.is_empty());

    // 5. store_keys parity across password set/unlock/change/remove
    let mut hands = TestHands::new(&BTreeMap::new());
    let init_prot = lock::protection(LockFile::Missing, LockFile::Missing);
    let mut scr = Screen::at_start(init_prot, 0, 0);
    scr.open(Task::Change, [3u8; 16], 2);
    for _ in 0..3 {
        drive_screen(&mut scr, &mut hands, "alpha");
    }
    let files_with_pw = hands.disk.files.clone();
    let main_sys = hands.keys.for_save(Kind::Systems).unwrap().unwrap();
    let sealed_blob = Save::new(main_sys, &test_random)
        .unwrap()
        .finish("sys", b"meta", &[])
        .unwrap();
    let mut hands2 = TestHands::new(&files_with_pw);
    let prot2 = lock::protection(
        hands2.disk.file(Name::LockKey),
        hands2.disk.file(Name::LockCopy),
    );
    let mut scr2 = Screen::at_start(prot2, 0, 0);
    drive_screen(&mut scr2, &mut hands2, "alpha");
    assert_eq!(hands2.keys.state(), State::Ready);
    assert_eq!(
        hands2.keys.open("sys", &sealed_blob).unwrap().about,
        b"meta"
    );
    let mut tbl_enc = Vec::new();
    assert!(hands2.keys.encode_table_into(&mut tbl_enc));
    assert!(!tbl_enc.is_empty());

    // Change password and unlock old copy with typed_old_into
    scr2.open(Task::Change, [4u8; 16], 2);
    drive_screen(&mut scr2, &mut hands2, "alpha");
    for _ in 0..3 {
        drive_screen(&mut scr2, &mut hands2, "beta");
    }
    let mut hands3 = TestHands::new(&hands2.disk.files);
    let prot3 = lock::protection(
        hands3.disk.file(Name::LockKey),
        hands3.disk.file(Name::LockCopy),
    );
    let mut scr3 = Screen::at_start(prot3, 0, 0);
    drive_screen(&mut scr3, &mut hands3, "beta");
    assert_eq!(hands3.keys.state(), State::Ready);

    // 6. capture_pipeline parity (summary, streamed header hash, ledger roundtrip)
    let policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    let mut pipe = CapturePipeline::new(policy).unwrap();
    let src = CaptureSource::DesktopDisplay {
        display_id: 2,
        crop: Some(CaptureRect {
            x: 0,
            y: 0,
            width: 640,
            height: 360,
        }),
    };
    let mut sum_buf = String::new();
    src.write_summary_into(&mut sum_buf);
    assert_eq!(sum_buf, src.summary());
    let env = CaptureEnvironment {
        vr_eye_dims: Some((1920, 1920)),
        desktop_displays: &[(2, 1920, 1080)],
        surfaces: &[],
    };
    let sid = pipe
        .start_recording(
            RecordingStartConfig {
                source: src,
                codec: VideoCodec::H264,
                fps: 60,
                bitrate_kbps: 20_000,
                audio_mix: AudioCaptureMix::SystemAndMicrophone,
                started_ms: 100,
                unix_secs: 1_766_620_800,
            },
            &env,
            64 << 20,
        )
        .unwrap();
    let mut masks = Vec::new();
    pipe.push_encoded_chunk_into(
        EncodedMediaChunk {
            session_id: sid,
            kind: MediaChunkKind::VideoFrame,
            timestamp_ms: 116,
            payload: b"FRAME1",
            redaction_applied: true,
        },
        64 << 20,
        &[],
        &mut masks,
    )
    .unwrap();
    let rec = pipe.finish_recording(sid, 132, b"TRAILER").unwrap();
    assert_eq!(rec.source_summary, "display:2:crop");
    assert_eq!(
        rec.canonical_path,
        "/data0/Captures/recordings/cranos-desktop-20251225-000000.mp4"
    );
    let mut body = String::new();
    let mut encoded = String::new();
    pipe.encode_ledger_into(&mut body, &mut encoded);
    let mut snap = CaptureLedgerSnapshot {
        next_receipt_id: 1,
        receipts: Vec::new(),
    };
    decode_ledger_into(&encoded, &mut snap).unwrap();
    assert_eq!(snap, decode_ledger(&encoded).unwrap());
    assert_eq!(encode_ledger_snapshot(&snap), encoded);
}

#[test]
fn steady_state_zero_allocations_across_all_six_modules() {
    // 1. venus_bridge & parking: submit fused fence + fence ready + pop + mapped_ram_into + attach_state
    let (mut bridge, grant, map_va) = setup_venus();
    let mut tx = [0u8; 512];
    let mut rx = [0u8; 512];
    let mut reply_buf = [0u8; 64];
    let mut ram_out = Vec::with_capacity(8);
    let tr = |va: u64| Some((va, 0x2_0001_0000 + (va - map_va)));
    let mut f_cmd = [0u8; 40];
    f_cmd[0..4].copy_from_slice(&VIRTIO_GPU_CMD_SUBMIT_3D.to_le_bytes());
    f_cmd[4..8].copy_from_slice(&VIRTIO_GPU_FLAG_FENCE.to_le_bytes());
    f_cmd[16..20].copy_from_slice(&1u32.to_le_bytes());
    f_cmd[24..28].copy_from_slice(&8u32.to_le_bytes());

    // Warm 512 fence retirements first so FenceSubmissionLedger capacity settles cleanly.
    for i in 1..=514u64 {
        f_cmd[8..16].copy_from_slice(&i.to_le_bytes());
        bridge.submit_guest_cmd(grant, 1, &f_cmd, 64).unwrap();
        let _n = bridge.drain_service_tx_into(&mut tx);
        let seq = u64::from_le_bytes(tx[24..32].try_into().unwrap());
        let mut fe = [0u8; 16];
        fe[0..4].copy_from_slice(&1u32.to_le_bytes());
        fe[8..16].copy_from_slice(&i.to_le_bytes());
        let rn = write_reply(
            &mut rx,
            Opcode::SubmitFenced,
            WireStatus::Ok,
            grant.client_generation as u32,
            seq,
            &fe,
        );
        bridge.push_service_rx(&rx[..rn]).unwrap();
        let _ = bridge
            .pop_guest_completion_into(grant, &mut reply_buf)
            .unwrap();
    }
    bridge
        .mapped_ram_into(grant, map_va, 4096, tr, &mut ram_out)
        .unwrap();
    let (_, a1, b1) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 515..1_015u64 {
            f_cmd[8..16].copy_from_slice(&i.to_le_bytes());
            bridge.submit_guest_cmd(grant, 1, &f_cmd, 64).unwrap();
            let _ = bridge.drain_service_tx_into(&mut tx);
            let seq = u64::from_le_bytes(tx[24..32].try_into().unwrap());
            let mut fe = [0u8; 16];
            fe[0..4].copy_from_slice(&1u32.to_le_bytes());
            fe[8..16].copy_from_slice(&i.to_le_bytes());
            let rn = write_reply(
                &mut rx,
                Opcode::SubmitFenced,
                WireStatus::Ok,
                grant.client_generation as u32,
                seq,
                &fe,
            );
            bridge.push_service_rx(&rx[..rn]).unwrap();
            let (tok, len, _) = bridge
                .pop_guest_completion_into(grant, &mut reply_buf)
                .unwrap();
            bridge
                .mapped_ram_into(grant, map_va, 4096, tr, &mut ram_out)
                .unwrap();
            let _ = bridge.is_quiet(grant);
            acc += usize::from(tok) + len + ram_out.len();
        }
        acc
    });
    assert_eq!((a1, b1), (0, 0), "venus_bridge allocated {a1}/{b1}");

    // 2. service_ipc: continuous pooled camera stream + borrowed TLS headers (0 allocs!)
    let mut broker = ServiceBroker::new();
    let pid = 9u64;
    broker
        .grant(
            pid,
            ServiceCapability::CameraLease {
                device_id: 2,
                max_leases: 1,
                max_frame_bytes: 4096,
                max_inflight_frames: 4,
            },
        )
        .unwrap();
    broker
        .grant(
            pid,
            ServiceCapability::TlsHttp {
                allowed_hosts: vec![String::from("api.example.com")],
                max_request_bytes: 4096,
                max_response_bytes: 4096,
                allow_write_methods: false,
            },
        )
        .unwrap();
    let mut tls_prov = CountingTlsProvider::default();
    let mut req_buf = [0u8; 512];
    let mut resp_buf = [0u8; 4096];
    let ln = encode_request_ref_into(
        1,
        &ServiceRequestRef::CameraAcquireLease { device_id: 2 },
        &mut req_buf,
    )
    .unwrap();
    let lw = broker
        .dispatch_frame_into_with(pid, &req_buf[..ln], &mut tls_prov, &mut resp_buf)
        .unwrap();
    let (_, _, _, Ok(ServiceResponseRef::CameraLeaseAcquired { lease_id, .. })) =
        decode_response_ref(&resp_buf[..lw]).unwrap()
    else {
        panic!("lease");
    };
    let cam_bytes = [0x33u8; 1024];
    // Warm recycled camera frame pool.
    for s in 2..6u64 {
        broker
            .enqueue_camera_frame_slice(2, 32, 32, &cam_bytes)
            .unwrap();
        let an = encode_request_ref_into(
            s,
            &ServiceRequestRef::CameraAcquireFrame { lease_id },
            &mut req_buf,
        )
        .unwrap();
        let aw = broker
            .dispatch_frame_into_with(pid, &req_buf[..an], &mut tls_prov, &mut resp_buf)
            .unwrap();
        let (_, _, _, Ok(ServiceResponseRef::CameraFrameAcquired { frame_id, .. })) =
            decode_response_ref(&resp_buf[..aw]).unwrap()
        else {
            panic!("frame");
        };
        let rn = encode_request_ref_into(
            s + 100,
            &ServiceRequestRef::CameraReleaseFrame { lease_id, frame_id },
            &mut req_buf,
        )
        .unwrap();
        broker
            .dispatch_frame_into_with(pid, &req_buf[..rn], &mut tls_prov, &mut resp_buf)
            .unwrap();
    }
    let mut tls_req = [0u8; 512];
    let tls_owned = ServiceRequest::TlsHttpRequest {
        method: HttpMethod::Get,
        host: String::from("api.example.com"),
        port: 443,
        path: String::from("/health"),
        headers: vec![(String::from("x-cran-id"), String::from("42"))],
        body: Vec::new(),
    };
    let tls_bytes = encode_request_into(900, &tls_owned, &mut tls_req).unwrap();
    let (tls_resp_sz, a2, b2) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 10..510u64 {
            broker
                .enqueue_camera_frame_slice(2, 32, 32, &cam_bytes)
                .unwrap();
            let an = encode_request_ref_into(
                i,
                &ServiceRequestRef::CameraAcquireFrame { lease_id },
                &mut req_buf,
            )
            .unwrap();
            let aw = broker
                .dispatch_frame_into_with(pid, &req_buf[..an], &mut tls_prov, &mut resp_buf)
                .unwrap();
            let (_, _, _, Ok(ServiceResponseRef::CameraFrameAcquired { frame_id, .. })) =
                decode_response_ref(&resp_buf[..aw]).unwrap()
            else {
                panic!("frame");
            };
            let rn = encode_request_ref_into(
                i + 1000,
                &ServiceRequestRef::CameraReleaseFrame { lease_id, frame_id },
                &mut req_buf,
            )
            .unwrap();
            acc += broker
                .dispatch_frame_into_with(pid, &req_buf[..rn], &mut tls_prov, &mut resp_buf)
                .unwrap();
            acc += broker
                .dispatch_frame_into_with(pid, &tls_req[..tls_bytes], &mut tls_prov, &mut resp_buf)
                .unwrap();
        }
        acc
    });
    assert!(tls_resp_sz > 0);
    assert_eq!((a2, b2), (0, 0), "service_ipc allocated {a2}/{b2}");

    // 3. builder: reusable workspace decode + normalize + log_tail + failure (0 allocs!)
    let archive = build_crws_archive(&[
        (".vm_status.txt", b"0\n"),
        (".vm_log.txt", b"step 1\nstep 2\n"),
        ("app.elf", &[0x7Fu8, b'E', b'L', b'F', 1, 2, 3, 4]),
    ]);
    let mut files_buf = Vec::with_capacity(8);
    decode_output_into(&archive, Some(0), &mut files_buf).unwrap();
    let fail_files = vec![
        (String::from(".vm_status.txt"), b"3".to_vec()),
        (String::from(".vm_log.txt"), b"line a\nerror line".to_vec()),
    ];
    let mut norm_buf = String::with_capacity(64);
    let mut tail_buf = String::with_capacity(128);
    let mut fail_buf = String::with_capacity(128);
    let mut builds = Builds::new();
    let bid = builds.begin();
    builds
        .publish(
            bid,
            vec![(String::from("app.elf"), b"\x7fELF1".to_vec())],
            None,
        )
        .unwrap();
    builds.pin(bid).unwrap();
    let (_, a3, b3) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..500 {
            parse_workspace_entries_into(&archive, &mut files_buf).unwrap();
            decode_output_into(&archive, Some(0), &mut files_buf).unwrap();
            normalize_ram_path_into("/ram/src/lib.rs", &mut norm_buf);
            let _ = log_tail_into(&files_buf, &mut tail_buf);
            let _ = application_failure_into("demo", &fail_files, &mut fail_buf);
            builds.visit_pinned(|_, name, sz, _| acc += name.len() + sz);
            acc += files_buf.len() + norm_buf.len() + tail_buf.len() + fail_buf.len();
        }
        acc
    });
    assert_eq!((a3, b3), (0, 0), "builder allocated {a3}/{b3}");

    // 4. storage_service: borrowed lookups + serial + bounds_check_io + parts codec (0 allocs!)
    let mut st = StorageLeaseTable::new();
    st.register_partition(PartitionDesc {
        vol_name: String::from("vol0"),
        disk_idx: 0,
        part_num: 1,
        byte_start: 1 << 20,
        byte_len: 128 << 20,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: Vec::new(),
    });
    let (sgen, _) = st.claim_partitions_for_service(|_| true);
    st.confirm_mounted(sgen, "vol0", true);
    let mut serial_buf = String::with_capacity(32);
    let mut fname_buf = String::with_capacity(16);
    let mut slots_buf = Vec::with_capacity(8);
    let part = st.file_map_by_vol_ref("vol0").unwrap().0.clone();
    let ext = [PhysicalExtent {
        log_start: 0,
        phys_start: (1 << 20) + 4096,
        len: 8192,
    }];
    let mut raw_ext = Vec::with_capacity(64);
    let mut ext_out = Vec::with_capacity(4);
    let (_, a4, b4) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            let (desc, map) = st.file_map_by_vol_ref("vol0").unwrap();
            let (_, _) = st.file_map_ref(0, 1 << 20).unwrap();
            desc.write_virtio_serial(0, true, false, &mut serial_buf);
            st.free_name_into(FsKind::Ext4, &mut fname_buf);
            st.mounted_slots_into(sgen, &mut slots_buf);
            let (_, off) = st.bounds_check_io(sgen, 0, 4096, 4096, true).unwrap();
            parts_to_bytes_into(&part, &ext, &mut raw_ext);
            assert!(parts_from_bytes_into(&part, 8192, &raw_ext, &mut ext_out));
            acc += serial_buf.len()
                + fname_buf.len()
                + slots_buf.len()
                + off as usize
                + usize::from(matches!(
                    map,
                    cranos_runtime::storage_service::FileMap::Service(_)
                ));
        }
        acc
    });
    assert_eq!((a4, b4), (0, 0), "storage_service allocated {a4}/{b4}");

    // 5. store_keys: find/open/for_save/state/is_behind_old/encode_table_into (0 allocs!)
    let mut hands = TestHands::new(&BTreeMap::new());
    let mut scr = Screen::at_start(Protection::Open, 0, 0);
    scr.open(Task::Change, [3u8; 16], 2);
    for _ in 0..3 {
        drive_screen(&mut scr, &mut hands, "secret");
    }
    let main_id = hands.keys.for_save(Kind::Systems).unwrap().unwrap().id;
    let mut tbl_buf = Vec::with_capacity(4096);
    assert!(hands.keys.encode_table_into(&mut tbl_buf));
    let (_, a5, b5) = measure_allocs(|| {
        let mut acc = 0usize;
        for _ in 0..1_000 {
            let _ = hands.keys.find(&main_id);
            let _ = hands.keys.for_save(Kind::Systems).unwrap();
            let _ = hands.keys.state();
            let _ = hands.keys.is_behind_old(&main_id);
            let _ = hands.keys.encode_table_into(&mut tbl_buf);
            acc += tbl_buf.len();
        }
        acc
    });
    assert_eq!((a5, b5), (0, 0), "store_keys allocated {a5}/{b5}");

    // 6. capture_pipeline: write_summary_into, push_encoded_chunk_into, encode_ledger_into, apply_redaction (0 allocs!)
    let policy = CaptureSavePolicy::with_root("/data0/Captures").unwrap();
    let mut pipe = CapturePipeline::new(policy).unwrap();
    let src = CaptureSource::DesktopDisplay {
        display_id: 0,
        crop: None,
    };
    let env = CaptureEnvironment {
        vr_eye_dims: Some((1920, 1920)),
        desktop_displays: &[(0, 1920, 1080)],
        surfaces: &[],
    };
    let sid = pipe
        .start_recording(
            RecordingStartConfig {
                source: src,
                codec: VideoCodec::Hevc,
                fps: 120,
                bitrate_kbps: 24_000,
                audio_mix: AudioCaptureMix::SystemAndVrGame,
                started_ms: 1_000,
                unix_secs: 1_766_620_800,
            },
            &env,
            512 << 20,
        )
        .unwrap();
    let mut masks = Vec::with_capacity(4);
    let mut sum_out = String::with_capacity(64);
    let mut body_out = String::with_capacity(512);
    let mut enc_out = String::with_capacity(512);
    pipe.encode_ledger_into(&mut body_out, &mut enc_out);
    let mut rgba = [0xAAu8; 64 * 64 * 4];
    let surf = [VisibleSurfaceDescriptor {
        surface_id: 5,
        bounds: CaptureRect {
            x: 0,
            y: 0,
            width: 16,
            height: 16,
        },
        protected_content: true,
        lock_screen_active: false,
        on_vr_eye: false,
        display_id: Some(0),
    }];
    collect_redaction_masks_into(
        src,
        CaptureRect {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        },
        &surf,
        &mut masks,
    );
    let (_, a6, b6) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 1..1_001u64 {
            src.write_summary_into(&mut sum_out);
            let st_c = pipe
                .push_encoded_chunk_into(
                    EncodedMediaChunk {
                        session_id: sid,
                        kind: MediaChunkKind::VideoFrame,
                        timestamp_ms: 1_000 + i,
                        payload: b"HEVC",
                        redaction_applied: true,
                    },
                    512 << 20,
                    &[],
                    &mut masks,
                )
                .unwrap();
            assert!(matches!(st_c, RecordingChunkStatus::Recorded(_)));
            pipe.encode_ledger_into(&mut body_out, &mut enc_out);
            apply_redaction_masks_rgba(
                &mut rgba,
                64,
                64,
                &[RedactionMask {
                    surface_id: 5,
                    rect: CaptureRect {
                        x: 0,
                        y: 0,
                        width: 16,
                        height: 16,
                    },
                    reason: cranos_runtime::capture_pipeline::RedactionReason::ProtectedContent,
                }],
            )
            .unwrap();
            acc += sum_out.len() + enc_out.len();
        }
        acc
    });
    assert_eq!((a6, b6), (0, 0), "capture_pipeline allocated {a6}/{b6}");
}

#[test]
fn adversarial_malformed_inputs_never_panic_500_plus() {
    // 1. venus_bridge (120 probes)
    let (mut bridge, grant, _) = setup_venus();
    for len in 0..120usize {
        let buf = vec![0xFFu8; len];
        let _ = bridge.submit_guest_cmd(grant, 1, &buf, 64);
        let _ = bridge.push_service_rx(&buf);
    }

    // 2. service_ipc (120 probes)
    let mut broker = ServiceBroker::new();
    let mut out = [0u8; 256];
    for len in 0..120usize {
        let mut raw = vec![0xA5u8; len];
        let _ = broker.dispatch_frame_into(1, &raw, &mut out);
        if len >= SERVICE_IPC_HEADER_LEN {
            raw[0..4].copy_from_slice(&0x4352_5356u32.to_le_bytes());
            let _ = broker.dispatch_frame_into(1, &raw, &mut out);
        }
    }

    // 3. builder (100 probes)
    let mut files_out = Vec::new();
    for i in 0..100usize {
        let mut bad = b"CRWS0001".to_vec();
        bad.extend_from_slice(&((i as u32) + 1).to_le_bytes());
        bad.extend_from_slice(&[i as u8; 16]);
        let _ = parse_workspace_entries_into(&bad, &mut files_out);
        let _ = decode_output(&bad, Some(0));
        let _ = decode_output(&bad, None);
    }

    // 4. storage_service (100 probes)
    let mut st = StorageLeaseTable::new();
    let desc = PartitionDesc {
        vol_name: String::from("vol0"),
        disk_idx: 0,
        part_num: 1,
        byte_start: 1 << 20,
        byte_len: 4 << 20,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: Vec::new(),
    };
    st.register_partition(desc.clone());
    let mut p_out = Vec::new();
    for i in 0..100usize {
        let buf = vec![0x11u8; i];
        let _ = parts_from_bytes_into(&desc, 4096, &buf, &mut p_out);
        let _ = st.bounds_check_io(1, 0, i as u64, 4096, true);
    }

    // 5. store_keys (80 probes)
    let k = Keys::new();
    for i in 0..80usize {
        let head = vec![i as u8; i];
        let _ = k.open("sys", &head);
    }

    // 6. capture_pipeline (100 probes)
    let mut snap = CaptureLedgerSnapshot {
        next_receipt_id: 1,
        receipts: Vec::new(),
    };
    for i in 0..100usize {
        let bad = format!(
            "CRNCAP01\ncrc32=deadbeef\nNEXT_ID {i}\nRECEIPT 1 invalid %ZZ /bad/../p 0 0 0 0 zz 0 none none\n"
        );
        let _ = decode_ledger_into(&bad, &mut snap);
    }
}

#[test]
fn paired_abab_release_suite() {
    let iters = if cfg!(debug_assertions) { 40 } else { 1_000 };
    let mut st = StorageLeaseTable::new();
    st.register_partition(PartitionDesc {
        vol_name: String::from("vol0"),
        disk_idx: 0,
        part_num: 1,
        byte_start: 1 << 20,
        byte_len: 128 << 20,
        sector_size: 512,
        fs_kind: FsKind::Ext4,
        is_esp: false,
        writable_backing: true,
        volume_id: vec![7u8; 16],
    });
    let mut b_ms = [0.0f64; 4];
    let mut o_ms = [0.0f64; 4];
    let mut sink = 0usize;
    for r in 0..4 {
        if r % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= black_box(st.file_map_by_vol("vol0").unwrap().0.vol_name.len());
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            for _ in 0..iters {
                sink ^= black_box(st.file_map_by_vol_ref("vol0").unwrap().0.vol_name.len());
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
        } else {
            let t1 = Instant::now();
            for _ in 0..iters {
                sink ^= black_box(st.file_map_by_vol_ref("vol0").unwrap().0.vol_name.len());
            }
            o_ms[r] = t1.elapsed().as_secs_f64() * 1e3;
            let t0 = Instant::now();
            for _ in 0..iters {
                sink ^= black_box(st.file_map_by_vol("vol0").unwrap().0.vol_name.len());
            }
            b_ms[r] = t0.elapsed().as_secs_f64() * 1e3;
        }
    }
    black_box(sink);
    b_ms.sort_by(f64::total_cmp);
    o_ms.sort_by(f64::total_cmp);
    println!(
        "BENCH storage::file_map_by_vol iters={iters}: owned={:.3} ms -> ref={:.3} ms",
        (b_ms[1] + b_ms[2]) * 0.5,
        (o_ms[1] + o_ms[2]) * 0.5,
    );
}
