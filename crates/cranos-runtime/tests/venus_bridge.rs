use cranos_runtime::container_shaders::StartFiles;
use cranos_runtime::gpu_protocol::{CLIENT_FLAG_FENCE_READY, CLIENT_FLAG_RENDERER_DRAIN};
use cranos_runtime::gpu_protocol::{
    Frame, FrameDecoder, FrameHeader, Opcode, ServiceBackingRegions, WireStatus,
};
use cranos_runtime::gpu_service::{ClientGrant, ShmWindow, VIRTIO_GPU_CAPSET_VENUS};
use cranos_runtime::npt_plan::{NptMemoryType, NptPageSize, PAGE_4K};
use cranos_runtime::venus_bridge::{CancelHit, Container, RENDERER_DRAIN_TIMEOUT_NS, RendererDrain};
use cranos_runtime::venus_bridge::{
    GuestNptAction, VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE,
    VIRTIO_GPU_CMD_CTX_CREATE, VIRTIO_GPU_CMD_CTX_DESTROY, VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE,
    VIRTIO_GPU_CMD_GET_CAPSET, VIRTIO_GPU_CMD_GET_CAPSET_INFO, VIRTIO_GPU_CMD_GET_DISPLAY_INFO,
    VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB,
    VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, VIRTIO_GPU_CMD_RESOURCE_UNREF, VIRTIO_GPU_CMD_SUBMIT_3D, VIRTIO_GPU_FLAG_FENCE,
    VIRTIO_GPU_FLAG_INFO_RING_IDX, VIRTIO_GPU_RESP_ERR_UNSPEC, VIRTIO_GPU_RESP_OK_CAPSET,
    VIRTIO_GPU_RESP_OK_CAPSET_INFO, VIRTIO_GPU_RESP_OK_DISPLAY_INFO, VIRTIO_GPU_RESP_OK_MAP_INFO,
    VIRTIO_GPU_RESP_OK_NODATA, VenusBridge, VirtioGpuConfig,
};

fn ctrl_hdr(cmd: u32, flags: u32, fence_id: u64, ctx_id: u32, ring_idx: u8) -> Vec<u8> {
    let mut b = Vec::with_capacity(24);
    b.extend_from_slice(&cmd.to_le_bytes());
    b.extend_from_slice(&flags.to_le_bytes());
    b.extend_from_slice(&fence_id.to_le_bytes());
    b.extend_from_slice(&ctx_id.to_le_bytes());
    b.push(ring_idx);
    b.extend_from_slice(&[0u8; 3]);
    b
}

fn reply_frame(op: Opcode, status: WireStatus, client_gen: u32, seq: u64, payload: Vec<u8>) -> Vec<u8> {
    Frame {
        header: FrameHeader {
            opcode: op,
            status_or_flags: status as u32,
            payload_len: payload.len() as u32,
            client_generation: client_gen,
            seq,
        },
        payload,
    }
    .encode()
    .unwrap()
}

fn map_payload(pfn: u64) -> Vec<u8> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    payload.extend_from_slice(&1u32.to_le_bytes()); // Cached
    payload.extend_from_slice(&1u32.to_le_bytes()); // One run
    payload.extend_from_slice(&pfn.to_le_bytes());
    payload.extend_from_slice(&4u64.to_le_bytes());
    payload
}

fn pump_mock_service(
    bridge: &mut VenusBridge,
    dead_client_gen: Option<u32>,
    revocations_seen: &mut Vec<(u32, u64)>,
    blob_pfn_for_client: impl Fn(u32) -> u64,
) {
    let tx = bridge.drain_service_tx(1 << 20);
    if tx.is_empty() {
        return;
    }
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&tx).unwrap();
    let mut rx = Vec::new();
    while let Some(f) = dec.next_frame().unwrap() {
        let gen_id = f.header.client_generation;
        if f.header.opcode == Opcode::ConfirmRevocation {
            let pin_id = u64::from_le_bytes(f.payload[0..8].try_into().unwrap());
            revocations_seen.push((gen_id, pin_id));
            rx.extend_from_slice(&reply_frame(
                Opcode::ConfirmRevocation,
                WireStatus::Ok,
                gen_id,
                f.header.seq,
                Vec::new(),
            ));
            continue;
        }
        if dead_client_gen == Some(gen_id) && f.header.opcode != Opcode::ClientClose {
            rx.extend_from_slice(&reply_frame(
                f.header.opcode,
                WireStatus::WorkerDead,
                gen_id,
                f.header.seq,
                Vec::new(),
            ));
            continue;
        }
        match f.header.opcode {
            Opcode::Hello => {
                let mut p = Vec::new();
                for v in [8u32, 0, 16, 1] {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                rx.extend_from_slice(&reply_frame(Opcode::Hello, WireStatus::Ok, 0, f.header.seq, p));
            }
            Opcode::ClientOpen => {
                let mut p = Vec::new();
                let flags = CLIENT_FLAG_RENDERER_DRAIN | (f.header.status_or_flags & CLIENT_FLAG_FENCE_READY);
                for v in [1000 + gen_id, 0, 16, flags] {
                    p.extend_from_slice(&v.to_le_bytes());
                }
                rx.extend_from_slice(&reply_frame(
                    Opcode::ClientOpen,
                    WireStatus::Ok,
                    gen_id,
                    f.header.seq,
                    p,
                ));
            }
            Opcode::GetCapset => {
                let mut caps = Vec::new();
                for v in [1u32, 0x40414E, 1, 0] {
                    caps.extend_from_slice(&v.to_le_bytes());
                }
                rx.extend_from_slice(&reply_frame(
                    Opcode::GetCapset,
                    WireStatus::Ok,
                    gen_id,
                    f.header.seq,
                    caps,
                ));
            }
            Opcode::CtxCreate | Opcode::CtxDestroy | Opcode::CtxAttachResource
            | Opcode::CtxDetachResource | Opcode::SubmitCmd | Opcode::UnmapBlob
            | Opcode::UnrefResource | Opcode::ClientClose => {
                rx.extend_from_slice(&reply_frame(
                    f.header.opcode,
                    WireStatus::Ok,
                    gen_id,
                    f.header.seq,
                    Vec::new(),
                ));
            }
            Opcode::CreateBlob => {
                let mut p = Vec::new();
                p.extend_from_slice(&1u32.to_le_bytes());
                p.extend_from_slice(&0u32.to_le_bytes());
                rx.extend_from_slice(&reply_frame(
                    Opcode::CreateBlob,
                    WireStatus::Ok,
                    gen_id,
                    f.header.seq,
                    p,
                ));
            }
            Opcode::MapBlob => {
                let p = map_payload(blob_pfn_for_client(gen_id));
                rx.extend_from_slice(&reply_frame(
                    Opcode::MapBlob,
                    WireStatus::Ok,
                    gen_id,
                    f.header.seq,
                    p,
                ));
            }
            Opcode::CreateFence => {
                let ctx_id = u32::from_le_bytes(f.payload[0..4].try_into().unwrap());
                let ring_idx = u32::from_le_bytes(f.payload[8..12].try_into().unwrap());
                let svc_fence = u64::from_le_bytes(f.payload[16..24].try_into().unwrap());
                let mut ev = Vec::new();
                ev.extend_from_slice(&ctx_id.to_le_bytes());
                ev.extend_from_slice(&ring_idx.to_le_bytes());
                ev.extend_from_slice(&svc_fence.to_le_bytes());
                rx.extend_from_slice(&reply_frame(
                    Opcode::CreateFence,
                    WireStatus::Ok,
                    gen_id,
                    f.header.seq,
                    ev,
                ));
            }
            _ => {}
        }
    }
    bridge.push_service_rx(&rx).unwrap();
}

#[test]
fn parallel_chrome_and_steam_venus_lifecycle_map_unmap_fences_and_crash_isolation() {
    let cfg = VirtioGpuConfig::venus_default();
    assert_eq!(cfg.read_mmio_reg(0x108), 1);
    assert_eq!(cfg.read_mmio_reg(0x10C), 1);
    assert_eq!(cfg.read_mmio_reg(0x110), 4096);

    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0xE000_0000)),
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut revocations = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert_eq!(bridge.hello().unwrap().venus_capset_max_size, 16);

    let shm = ShmWindow::new(0x4_0000_0000, 256 << 20).unwrap();
    let chrome = bridge.register_client(shm, 64 << 20, 1280, 720).unwrap();
    let steam = bridge.register_client(shm, 64 << 20, 1920, 1080).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert!(bridge.is_client_ready(chrome));
    assert!(bridge.is_client_ready(steam));

    // Local immediate GET_DISPLAY_INFO and GET_CAPSET_INFO need zero GPU-service roundtrip.
    bridge
        .submit_guest_cmd(chrome, 1, &ctrl_hdr(VIRTIO_GPU_CMD_GET_DISPLAY_INFO, 0, 0, 0, 0), 512)
        .unwrap();
    let disp = bridge.pop_guest_completion(chrome).unwrap();
    assert_eq!(u32::from_le_bytes(disp.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_DISPLAY_INFO);
    assert_eq!(u32::from_le_bytes(disp.reply[32..36].try_into().unwrap()), 1280);

    let mut ci = ctrl_hdr(VIRTIO_GPU_CMD_GET_CAPSET_INFO, 0, 0, 0, 0);
    ci.extend_from_slice(&0u32.to_le_bytes());
    ci.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(chrome, 2, &ci, 64).unwrap();
    let cap_info = bridge.pop_guest_completion(chrome).unwrap();
    assert_eq!(u32::from_le_bytes(cap_info.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_CAPSET_INFO);
    assert_eq!(u32::from_le_bytes(cap_info.reply[24..28].try_into().unwrap()), VIRTIO_GPU_CAPSET_VENUS);

    // GET_CAPSET + CTX_CREATE + CREATE_BLOB + MAP_BLOB on BOTH Chrome and Steam simultaneously!
    for (grant, name) in [(chrome, b"chrome"), (steam, b"steam ")] {
        let mut gc = ctrl_hdr(VIRTIO_GPU_CMD_GET_CAPSET, 0, 0, 0, 0);
        gc.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        gc.extend_from_slice(&0u32.to_le_bytes());
        bridge.submit_guest_cmd(grant, 3, &gc, 64).unwrap();

        let mut cc = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
        cc.extend_from_slice(&(name.len() as u32).to_le_bytes());
        cc.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        let mut dbg_name = [0u8; 64];
        dbg_name[..name.len()].copy_from_slice(name);
        cc.extend_from_slice(&dbg_name);
        bridge.submit_guest_cmd(grant, 4, &cc, 64).unwrap();
    }
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);

    for grant in [chrome, steam] {
        let c1 = bridge.pop_guest_completion(grant).unwrap();
        assert_eq!(u32::from_le_bytes(c1.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_CAPSET);
        let c2 = bridge.pop_guest_completion(grant).unwrap();
        assert_eq!(u32::from_le_bytes(c2.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);

        let mut cb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
        cb.extend_from_slice(&10u32.to_le_bytes()); // res_id=10
        cb.extend_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
        cb.extend_from_slice(&1u32.to_le_bytes()); // USE_MAPPABLE
        cb.extend_from_slice(&0u32.to_le_bytes()); // nr_entries
        cb.extend_from_slice(&0u64.to_le_bytes()); // blob_id=0 (Venus shmem)
        cb.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
        bridge.submit_guest_cmd(grant, 5, &cb, 64).unwrap();
    }
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    for grant in [chrome, steam] {
        let c = bridge.pop_guest_completion(grant).unwrap();
        assert_eq!(u32::from_le_bytes(c.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);

        let mut mb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0, 0, 1, 0);
        mb.extend_from_slice(&10u32.to_le_bytes());
        mb.extend_from_slice(&0u32.to_le_bytes());
        mb.extend_from_slice(&0u64.to_le_bytes()); // SHM offset 0
        bridge.submit_guest_cmd(grant, 6, &mb, 64).unwrap();
    }
    // Give Chrome PFN 0x100 (disjoint) and Steam PFN 0x200 (disjoint).
    pump_mock_service(&mut bridge, None, &mut revocations, |gen_id| {
        if gen_id == 1 { 0x100 } else { 0x200 }
    });
    assert_eq!(bridge.active_page_span_count(), 2);

    let mc = bridge.pop_guest_completion(chrome).unwrap();
    assert_eq!(u32::from_le_bytes(mc.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_MAP_INFO);
    match mc.npt_action.unwrap() {
        GuestNptAction::Map(spans) => {
            assert_eq!(spans.len(), 1);
            assert_eq!(spans[0].page_size, NptPageSize::Page4K);
            assert_eq!(spans[0].memory_type, NptMemoryType::WriteBack);
            assert_eq!(spans[0].host_hpa, 0x2_0010_0000);
        }
        other => panic!("expected Map action, got {other:?}"),
    }
    let ms = bridge.pop_guest_completion(steam).unwrap();
    assert_eq!(u32::from_le_bytes(ms.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_MAP_INFO);

    // Fenced SUBMIT_3D on Steam completes ONLY after fence event returns!
    let mut sub = ctrl_hdr(
        VIRTIO_GPU_CMD_SUBMIT_3D,
        VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX,
        55,
        1,
        2,
    );
    sub.extend_from_slice(&4u32.to_le_bytes());
    sub.extend_from_slice(&0u32.to_le_bytes());
    sub.extend_from_slice(&[1, 2, 3, 4]);
    bridge.submit_guest_cmd(steam, 7, &sub, 64).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0); // processes SUBMIT_3D -> queues CREATE_FENCE
    assert!(bridge.pop_guest_completion(steam).is_none()); // still awaiting fence!
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0); // processes CREATE_FENCE -> retires fence 55!
    let sf = bridge.pop_guest_completion(steam).unwrap();
    assert_eq!(sf.token, 7);
    assert_eq!(u32::from_le_bytes(sf.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);
    assert_eq!(u64::from_le_bytes(sf.reply[8..16].try_into().unwrap()), 55);

    // Two-phase UNMAP_BLOB on Steam holds host pages in PendingUnmapAck until hypervisor acks!
    let mut ub = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 0, 0, 1, 0);
    ub.extend_from_slice(&10u32.to_le_bytes());
    ub.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(steam, 8, &ub, 64).unwrap();
    let uc = bridge.pop_guest_completion(steam).unwrap();
    assert_eq!(bridge.pending_unmap_span_count(), 1);
    let rev_id = match uc.npt_action.unwrap() {
        GuestNptAction::Unmap { revocation_id, guest_range } => {
            assert_eq!(guest_range, 0x4_0000_0000..(0x4_0000_0000 + 4 * PAGE_4K));
            revocation_id
        }
        other => panic!("expected Unmap action, got {other:?}"),
    };
    bridge.confirm_guest_npt_unmapped(rev_id).unwrap();
    assert_eq!(bridge.pending_unmap_span_count(), 0);
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert_eq!(revocations.len(), 1);
    assert_eq!(revocations[0].0, steam.client_generation as u32);

    // Crash Chrome's worker: Chrome gets ERR_UNSPEC + forced NPT unmap action; Steam keeps working!
    let mut sub_c = ctrl_hdr(VIRTIO_GPU_CMD_SUBMIT_3D, 0, 0, 1, 0);
    sub_c.extend_from_slice(&4u32.to_le_bytes());
    sub_c.extend_from_slice(&0u32.to_le_bytes());
    sub_c.extend_from_slice(&[9, 9, 9, 9]);
    bridge.submit_guest_cmd(chrome, 9, &sub_c, 64).unwrap();
    pump_mock_service(&mut bridge, Some(chrome.client_generation as u32), &mut revocations, |_| 0);
    assert!(bridge.is_client_dead(chrome));
    assert!(!bridge.is_client_dead(steam));

    let dead_reply = bridge.pop_guest_completion(chrome).unwrap();
    assert_eq!(u32::from_le_bytes(dead_reply.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_ERR_UNSPEC);
    let forced_unmap = bridge.pop_guest_completion(chrome).unwrap();
    let chrome_rev_id = match forced_unmap.npt_action.unwrap() {
        GuestNptAction::Unmap { revocation_id, .. } => revocation_id,
        other => panic!("expected Unmap action for crashed client, got {other:?}"),
    };
    bridge.confirm_guest_npt_unmapped(chrome_rev_id).unwrap();
    pump_mock_service(&mut bridge, Some(chrome.client_generation as u32), &mut revocations, |_| 0);
    assert_eq!(revocations.len(), 2);
    assert_eq!(revocations[1].0, chrome.client_generation as u32);

    // Steam continues submitting commands cleanly after Chrome's worker crash!
    let mut sub_s2 = ctrl_hdr(VIRTIO_GPU_CMD_SUBMIT_3D, 0, 0, 1, 0);
    sub_s2.extend_from_slice(&4u32.to_le_bytes());
    sub_s2.extend_from_slice(&0u32.to_le_bytes());
    sub_s2.extend_from_slice(&[5, 6, 7, 8]);
    bridge.submit_guest_cmd(steam, 10, &sub_s2, 64).unwrap();
    pump_mock_service(&mut bridge, Some(chrome.client_generation as u32), &mut revocations, |_| 0);
    let ok_s2 = bridge.pop_guest_completion(steam).unwrap();
    assert_eq!(u32::from_le_bytes(ok_s2.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);
}

#[test]
fn a_guest_names_its_container_only_when_the_container_stays() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    pump_mock_service(&mut bridge, None, &mut Vec::new(), |_| 0);
    let open = |bridge: &mut VenusBridge, container| {
        let shm = ShmWindow::new(0x2_4000_0000, 256 << 20).unwrap();
        bridge.register_container(shm, 64 << 20, 1280, 720, container).unwrap()
    };
    let sent = |bridge: &mut VenusBridge| {
        let mut frames = FrameDecoder::new();
        frames.push_bytes(&bridge.drain_service_tx(1 << 20)).unwrap();
        let mut all = Vec::new();
        while let Some(frame) = frames.next_frame().unwrap() {
            all.push((frame.header.opcode, frame.header.seq, frame.payload));
        }
        all
    };
    let seven = 7u64.to_le_bytes();
    let clean = vec![(String::from("clean:program@1"), b"files"[..].into())];
    let files = StartFiles { own: Some(b"own"[..].into()), clean };
    let stored = Container { number: core::num::NonZeroU64::new(7), files: Some(&files) };
    let clean_part = |container: &[u8], at: u64| [container, &at.to_le_bytes(), &[0; 6]].concat();

    // The own files go before the first worker of the container and never again.
    let kept = open(&mut bridge, stored);
    let frames = sent(&mut bridge);
    assert_eq!((frames[0].0, &frames[0].2[..]), (Opcode::ShadersGive, &[&seven[..], &[0; 8], b"own"].concat()[..]));
    assert_eq!((frames[1].0, &frames[1].2), (Opcode::ShadersGive, &clean_part(&seven, 3)));
    assert_eq!((frames[2].0, frames[2].2.ends_with(b"files")), (Opcode::ShadersGive, true));
    assert_eq!((frames[3].0, &frames[3].2[..]), (Opcode::ClientOpen, &seven[..]));
    let temporary = open(&mut bridge, Container::default());
    assert_eq!(sent(&mut bridge).iter().map(|frame| (frame.0, frame.2.len())).collect::<Vec<_>>(), [(Opcode::ClientOpen, 0)]);

    // A temporary start gives nothing back.
    bridge.close_client(temporary).unwrap();
    assert_eq!(sent(&mut bridge).iter().map(|frame| frame.0).collect::<Vec<_>>(), [Opcode::ClientClose]);
    assert!(bridge.waits_for_shaders());
    bridge.close_client(kept).unwrap();
    let frames = sent(&mut bridge);
    assert_eq!(frames.iter().map(|frame| frame.0).collect::<Vec<_>>(), [Opcode::ClientClose, Opcode::ShadersTake]);
    let answer = [&3u64.to_le_bytes()[..], b"new"].concat();
    bridge.push_service_rx(&reply_frame(Opcode::ShadersTake, WireStatus::Ok, 0, frames[1].1, answer)).unwrap();
    assert_eq!(bridge.take_ready_shaders(), Some((stored.number.unwrap(), b"new".to_vec())));
    assert!(!bridge.waits_for_shaders());

    // The next start gets the files of the clean starts again.
    open(&mut bridge, stored);
    let frames = sent(&mut bridge);
    assert_eq!((frames[0].0, &frames[0].2), (Opcode::ShadersGive, &clean_part(&seven, 0)));
    assert_eq!((frames[2].0, frames.len()), (Opcode::ClientOpen, 3));

    // Each temporary start gets the files of a clean start and leaves none.
    let files = StartFiles { own: None, clean: files.clean.clone() };
    for _ in 0..2 {
        let temporary = open(&mut bridge, Container { number: None, files: Some(&files) });
        let frames = sent(&mut bridge);
        assert_eq!((frames[0].0, &frames[0].2), (Opcode::ShadersGive, &clean_part(&[0; 8], 0)));
        assert_eq!((frames[2].0, frames[2].2.len(), frames.len()), (Opcode::ClientOpen, 0, 3));
        // An older service takes no files for such a start. The start goes on.
        let refused = reply_frame(Opcode::ShadersGive, WireStatus::Invalid, 0, frames[0].1, Vec::new());
        bridge.push_service_rx(&refused).unwrap();
        bridge.close_client(temporary).unwrap();
        assert_eq!(sent(&mut bridge).iter().map(|frame| frame.0).collect::<Vec<_>>(), [Opcode::ClientClose]);
    }
}

#[test]
fn delayed_async_fence_polling_bar1_vram_mapping_quarantine_and_service_death() {
    let hcfg = VirtioGpuConfig::venus_headless();
    assert_eq!(hcfg.read_mmio_reg(0x108), 0); // headless render node
    assert_eq!(hcfg.read_mmio_reg(0x10C), 1);

    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: Some((0xE000_0000..0xF000_0000, 0x3_E000_0000)),
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut revocations = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert!(bridge.is_service_ready());

    let shm = ShmWindow::new(0x4_0000_0000, 256 << 20).unwrap();
    let c1 = bridge.register_client(shm, 64 << 20, 1280, 720).unwrap();
    let c2 = bridge.register_client(shm, 64 << 20, 1280, 720).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert_eq!(bridge.active_client_count(), 2);

    for grant in [c1, c2] {
        let mut cc = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
        cc.extend_from_slice(&4u32.to_le_bytes());
        cc.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        let mut name = [0u8; 64];
        name[..4].copy_from_slice(b"test");
        cc.extend_from_slice(&name);
        bridge.submit_guest_cmd(grant, 1, &cc, 64).unwrap();
    }
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert!(bridge.pop_guest_completion(c1).is_some());
    assert!(bridge.pop_guest_completion(c2).is_some());

    // Create and map a BAR1 VRAM host-visible blob (WriteCombining, guest PFN 0xE0000 -> HPA 0x3_E000_0000).
    for (grant, res_id) in [(c1, 20u32), (c2, 21u32)] {
        let mut cb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
        cb.extend_from_slice(&res_id.to_le_bytes());
        cb.extend_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
        cb.extend_from_slice(&1u32.to_le_bytes());
        cb.extend_from_slice(&0u32.to_le_bytes());
        cb.extend_from_slice(&1u64.to_le_bytes());
        cb.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
        bridge.submit_guest_cmd(grant, 2, &cb, 64).unwrap();
    }
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert!(bridge.pop_guest_completion(c1).is_some());
    assert!(bridge.pop_guest_completion(c2).is_some());

    // Map c1 into BAR1 PFN 0xE0000 with cache_mode = WriteCombining (3).
    let mut mb1 = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0, 0, 1, 0);
    mb1.extend_from_slice(&20u32.to_le_bytes());
    mb1.extend_from_slice(&0u32.to_le_bytes());
    mb1.extend_from_slice(&0u64.to_le_bytes());
    bridge.submit_guest_cmd(c1, 3, &mb1, 64).unwrap();
    let tx = bridge.drain_service_tx(1 << 20);
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&tx).unwrap();
    let map_req = dec.next_frame().unwrap().unwrap();
    assert_eq!(map_req.header.opcode, Opcode::MapBlob);
    let mut p = Vec::new();
    p.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    p.extend_from_slice(&3u32.to_le_bytes()); // WriteCombining
    p.extend_from_slice(&1u32.to_le_bytes());
    p.extend_from_slice(&(0xE000_0000u64 / PAGE_4K).to_le_bytes());
    p.extend_from_slice(&4u64.to_le_bytes());
    bridge
        .push_service_rx(&reply_frame(
            Opcode::MapBlob,
            WireStatus::Ok,
            c1.client_generation as u32,
            map_req.header.seq,
            p,
        ))
        .unwrap();
    let m1 = bridge.pop_guest_completion(c1).unwrap();
    match m1.npt_action.unwrap() {
        GuestNptAction::Map(spans) => {
            assert_eq!(spans[0].memory_type, NptMemoryType::WriteCombining);
            assert_eq!(spans[0].host_hpa, 0x3_E000_0000);
            assert_eq!(bridge.mapped_ram(c1, 0, 4, |_| {
                Some((spans[0].guest_gpa, spans[0].host_hpa))
            }), None);
        }
        other => panic!("expected BAR1 Map action, got {other:?}"),
    }

    // Attempting to map the SAME BAR1 PFN into c2 must be rejected AND emit OP_CONFIRM_REVOCATION
    // so the supervisor releases the pinned blob fd immediately.
    let mut mb2 = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0, 0, 1, 0);
    mb2.extend_from_slice(&21u32.to_le_bytes());
    mb2.extend_from_slice(&0u32.to_le_bytes());
    mb2.extend_from_slice(&0u64.to_le_bytes());
    bridge.submit_guest_cmd(c2, 4, &mb2, 64).unwrap();
    let tx2 = bridge.drain_service_tx(1 << 20);
    let mut dec2 = FrameDecoder::new();
    dec2.push_bytes(&tx2).unwrap();
    let map_req2 = dec2.next_frame().unwrap().unwrap();
    let mut p2 = Vec::new();
    p2.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    p2.extend_from_slice(&3u32.to_le_bytes());
    p2.extend_from_slice(&1u32.to_le_bytes());
    p2.extend_from_slice(&(0xE000_0000u64 / PAGE_4K).to_le_bytes());
    p2.extend_from_slice(&4u64.to_le_bytes());
    bridge
        .push_service_rx(&reply_frame(
            Opcode::MapBlob,
            WireStatus::Ok,
            c2.client_generation as u32,
            map_req2.header.seq,
            p2,
        ))
        .unwrap();
    let m2 = bridge.pop_guest_completion(c2).unwrap();
    assert_eq!(u32::from_le_bytes(m2.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_ERR_UNSPEC);
    assert!(m2.npt_action.is_none());
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert_eq!(revocations.len(), 1);
    assert_eq!(revocations[0].0, c2.client_generation as u32);

    // Verify CTX_ATTACH_RESOURCE, empty fenced SUBMIT_3D (ndw == 0 ring kick), and CTX_DETACH_RESOURCE.
    let mut att = ctrl_hdr(VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE, 0, 0, 1, 0);
    att.extend_from_slice(&20u32.to_le_bytes());
    att.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(c1, 20, &att, 64).unwrap();
    let mut empty_sub = ctrl_hdr(VIRTIO_GPU_CMD_SUBMIT_3D, 0, 0, 1, 0);
    empty_sub.extend_from_slice(&0u32.to_le_bytes()); // ndw == 0
    empty_sub.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(c1, 21, &empty_sub, 64).unwrap();
    let mut det = ctrl_hdr(VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE, 0, 0, 1, 0);
    det.extend_from_slice(&20u32.to_le_bytes());
    det.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(c1, 22, &det, 64).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    for expected_tok in [20u16, 21, 22] {
        let comp = bridge.pop_guest_completion(c1).unwrap();
        assert_eq!(comp.token, expected_tok);
        assert_eq!(u32::from_le_bytes(comp.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);
    }

    // Delayed async GPU fence: CREATE_FENCE returns 0 events -> poll_waiting_fences() deduplicates
    // and later PollFences reply retires the waiting SUBMIT_3D cleanly.
    let mut sub = ctrl_hdr(
        VIRTIO_GPU_CMD_SUBMIT_3D,
        VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX,
        77,
        1,
        1,
    );
    sub.extend_from_slice(&4u32.to_le_bytes());
    sub.extend_from_slice(&0u32.to_le_bytes());
    sub.extend_from_slice(&[1, 2, 3, 4]);
    bridge.submit_guest_cmd(c1, 5, &sub, 64).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0); // completes SUBMIT_3D -> queues CREATE_FENCE
    let tx_cf = bridge.drain_service_tx(1 << 20);
    let mut dec_cf = FrameDecoder::new();
    dec_cf.push_bytes(&tx_cf).unwrap();
    let cf = dec_cf.next_frame().unwrap().unwrap();
    assert_eq!(cf.header.opcode, Opcode::CreateFence);
    let svc_fence = u64::from_le_bytes(cf.payload[16..24].try_into().unwrap());
    // GPU still busy: CREATE_FENCE returns empty event list!
    bridge
        .push_service_rx(&reply_frame(
            Opcode::CreateFence,
            WireStatus::Ok,
            c1.client_generation as u32,
            cf.header.seq,
            Vec::new(),
        ))
        .unwrap();
    assert!(bridge.has_waiting_fences());
    assert!(bridge.pop_guest_completion(c1).is_none());

    // First poll enqueues one OP_POLL_FENCES; second poll before reply is deduplicated (0).
    assert_eq!(bridge.poll_waiting_fences().unwrap(), 1);
    assert_eq!(bridge.poll_waiting_fences().unwrap(), 0);
    let tx_pf = bridge.drain_service_tx(1 << 20);
    let mut dec_pf = FrameDecoder::new();
    dec_pf.push_bytes(&tx_pf).unwrap();
    let pf = dec_pf.next_frame().unwrap().unwrap();
    assert_eq!(pf.header.opcode, Opcode::PollFences);
    let mut ev = Vec::new();
    ev.extend_from_slice(&1u32.to_le_bytes()); // ctx_id
    ev.extend_from_slice(&1u32.to_le_bytes()); // ring_idx
    ev.extend_from_slice(&svc_fence.to_le_bytes());
    bridge
        .push_service_rx(&reply_frame(
            Opcode::PollFences,
            WireStatus::Ok,
            c1.client_generation as u32,
            pf.header.seq,
            ev,
        ))
        .unwrap();
    assert!(!bridge.has_waiting_fences());
    let done = bridge.pop_guest_completion(c1).unwrap();
    assert_eq!(done.token, 5);
    assert_eq!(u64::from_le_bytes(done.reply[8..16].try_into().unwrap()), 77);

    // Unmap c1 and QUARANTINE instead of confirming -> no OP_CONFIRM_REVOCATION sent, pages stay blocked!
    let mut ub = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 0, 0, 1, 0);
    ub.extend_from_slice(&20u32.to_le_bytes());
    ub.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(c1, 6, &ub, 64).unwrap();
    let uc = bridge.pop_guest_completion(c1).unwrap();
    let rev_q = match uc.npt_action.unwrap() {
        GuestNptAction::Unmap { revocation_id, .. } => revocation_id,
        other => panic!("expected Unmap, got {other:?}"),
    };
    bridge.quarantine_guest_npt_unmap(rev_q);
    assert!(!bridge.has_service_tx()); // MUST NOT release supervisor pin!

    // Service death marks all remaining live clients dead.
    bridge.mark_service_dead();
    assert!(bridge.is_client_dead(c1));
    assert!(bridge.is_client_dead(c2));
}

#[test]
fn pipelined_linux_virtio_gpu_startup_and_teardown_burst_executes_strictly_in_order() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut revocations = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    let shm = ShmWindow::new(0x0004_0000_0000, 16 << 20).unwrap();
    let client = bridge.register_client(shm, 8 << 20, 1024, 640).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);

    // Submit the exact pipelined burst Linux virtio-gpu emits on Mesa Venus vkCreateInstance:
    // CTX_CREATE -> RESOURCE_CREATE_BLOB -> CTX_ATTACH_RESOURCE -> RESOURCE_MAP_BLOB -> SUBMIT_3D
    // all back-to-back BEFORE the GPU-service VM processes a single reply.
    let mut cc = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
    cc.extend_from_slice(&5u32.to_le_bytes());
    cc.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    let mut name = [0u8; 64];
    name[..5].copy_from_slice(b"venus");
    cc.extend_from_slice(&name);
    bridge.submit_guest_cmd(client, 1, &cc, 64).unwrap();

    let mut cb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
    cb.extend_from_slice(&1u32.to_le_bytes());
    cb.extend_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    cb.extend_from_slice(&1u32.to_le_bytes());
    cb.extend_from_slice(&0u32.to_le_bytes());
    cb.extend_from_slice(&0u64.to_le_bytes());
    cb.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    bridge.submit_guest_cmd(client, 2, &cb, 64).unwrap();

    let mut att = ctrl_hdr(VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE, 0, 0, 1, 0);
    att.extend_from_slice(&1u32.to_le_bytes());
    att.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 3, &att, 64).unwrap();

    let mut mb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0, 0, 1, 0);
    mb.extend_from_slice(&1u32.to_le_bytes());
    mb.extend_from_slice(&0u32.to_le_bytes());
    mb.extend_from_slice(&0u64.to_le_bytes());
    bridge.submit_guest_cmd(client, 4, &mb, 64).unwrap();

    let mut sub = ctrl_hdr(VIRTIO_GPU_CMD_SUBMIT_3D, 0, 0, 1, 0);
    sub.extend_from_slice(&4u32.to_le_bytes());
    sub.extend_from_slice(&0u32.to_le_bytes());
    sub.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 5, &sub, 64).unwrap();

    for _ in 0..8 {
        pump_mock_service(&mut bridge, None, &mut revocations, |_| 0x2000);
    }

    let mut saw_map = false;
    for (tok, expected_resp) in [
        (1u16, VIRTIO_GPU_RESP_OK_NODATA),
        (2, VIRTIO_GPU_RESP_OK_NODATA),
        (3, VIRTIO_GPU_RESP_OK_NODATA),
        (4, VIRTIO_GPU_RESP_OK_MAP_INFO),
        (5, VIRTIO_GPU_RESP_OK_NODATA),
    ] {
        let comp = bridge
            .pop_guest_completion(client)
            .unwrap_or_else(|| panic!("missing completion for pipelined token {tok}"));
        assert_eq!(comp.token, tok);
        let resp = u32::from_le_bytes(comp.reply[0..4].try_into().unwrap());
        assert_eq!(resp, expected_resp, "unexpected response for token {tok}: {resp:#x}");
        if tok == 4 {
            assert!(matches!(comp.npt_action, Some(GuestNptAction::Map(_))));
            saw_map = true;
        }
    }
    assert!(saw_map);
    assert_eq!(bridge.active_page_span_count(), 1);

    // Now pipeline teardown: CTX_DETACH -> UNMAP_BLOB -> RESOURCE_UNREF -> CTX_DESTROY in one burst.
    let mut det = ctrl_hdr(VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE, 0, 0, 1, 0);
    det.extend_from_slice(&1u32.to_le_bytes());
    det.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 6, &det, 64).unwrap();

    let mut ub = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 0, 0, 1, 0);
    ub.extend_from_slice(&1u32.to_le_bytes());
    ub.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 7, &ub, 64).unwrap();

    let mut unref = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNREF, 0, 0, 1, 0);
    unref.extend_from_slice(&1u32.to_le_bytes());
    unref.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 8, &unref, 64).unwrap();

    let cd = ctrl_hdr(VIRTIO_GPU_CMD_CTX_DESTROY, 0, 0, 1, 0);
    bridge.submit_guest_cmd(client, 9, &cd, 64).unwrap();

    let mut rev_id = None;
    let mut completed = Vec::new();
    for _ in 0..8 {
        pump_mock_service(&mut bridge, None, &mut revocations, |_| 0x2000);
        while let Some(comp) = bridge.pop_guest_completion(client) {
            let resp = u32::from_le_bytes(comp.reply[0..4].try_into().unwrap());
            assert_eq!(resp, VIRTIO_GPU_RESP_OK_NODATA, "teardown token {} failed", comp.token);
            completed.push(comp.token);
            if let Some(GuestNptAction::Unmap { revocation_id, .. }) = comp.npt_action {
                rev_id = Some(revocation_id);
            }
        }
    }
    let rev_id = rev_id.expect("UNMAP_BLOB must emit GuestNptAction::Unmap");
    assert_eq!(completed, vec![6, 7]);
    bridge.confirm_guest_npt_unmapped(rev_id).unwrap();
    for _ in 0..8 {
        pump_mock_service(&mut bridge, None, &mut revocations, |_| 0x2000);
        while let Some(comp) = bridge.pop_guest_completion(client) {
            let resp = u32::from_le_bytes(comp.reply[0..4].try_into().unwrap());
            assert_eq!(resp, VIRTIO_GPU_RESP_OK_NODATA, "teardown token {} failed", comp.token);
            completed.push(comp.token);
        }
    }
    assert_eq!(completed, vec![6, 7, 8, 9]);
    assert_eq!(bridge.active_page_span_count(), 0);
    assert_eq!(revocations.len(), 1);
}

fn submit_blob_commands(bridge: &mut VenusBridge, client: ClientGrant) -> Vec<u8> {
    let mut cc = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
    cc.extend_from_slice(&5u32.to_le_bytes());
    cc.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    let mut name = [0u8; 64];
    name[..5].copy_from_slice(b"venus");
    cc.extend_from_slice(&name);
    bridge.submit_guest_cmd(client, 1, &cc, 64).unwrap();

    let mut cb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
    cb.extend_from_slice(&1u32.to_le_bytes());
    cb.extend_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
    cb.extend_from_slice(&1u32.to_le_bytes());
    cb.extend_from_slice(&0u32.to_le_bytes());
    cb.extend_from_slice(&0u64.to_le_bytes());
    cb.extend_from_slice(&(4 * PAGE_4K).to_le_bytes());
    bridge.submit_guest_cmd(client, 2, &cb, 64).unwrap();

    let mut att = ctrl_hdr(VIRTIO_GPU_CMD_CTX_ATTACH_RESOURCE, 0, 0, 1, 0);
    att.extend_from_slice(&1u32.to_le_bytes());
    att.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 3, &att, 64).unwrap();

    let mut mb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_MAP_BLOB, 0, 0, 1, 0);
    mb.extend_from_slice(&1u32.to_le_bytes());
    mb.extend_from_slice(&0u32.to_le_bytes());
    mb.extend_from_slice(&0u64.to_le_bytes());
    bridge.submit_guest_cmd(client, 4, &mb, 64).unwrap();

    cb
}

#[test]
fn same_resource_id_recreate_waits_for_unmap_confirm_and_service_unref() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut revocations = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    let shm = ShmWindow::new(0x0004_0000_0000, 16 << 20).unwrap();
    let client = bridge.register_client(shm, 8 << 20, 1024, 640).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);

    let cb = submit_blob_commands(&mut bridge, client);
    for _ in 0..8 {
        pump_mock_service(&mut bridge, None, &mut revocations, |_| 0x2000);
    }
    for tok in 1u16..=4 {
        let comp = bridge.pop_guest_completion(client).unwrap();
        assert_eq!(comp.token, tok);
    }

    // Queue DETACH, UNMAP, UNREF, and same-ID CREATE_BLOB back-to-back before DETACH replies.
    let mut det = ctrl_hdr(VIRTIO_GPU_CMD_CTX_DETACH_RESOURCE, 0, 0, 1, 0);
    det.extend_from_slice(&1u32.to_le_bytes());
    det.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 6, &det, 64).unwrap();

    let mut ub = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 0, 0, 1, 0);
    ub.extend_from_slice(&1u32.to_le_bytes());
    ub.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 7, &ub, 64).unwrap();

    let mut unref = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNREF, 0, 0, 1, 0);
    unref.extend_from_slice(&1u32.to_le_bytes());
    unref.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(client, 8, &unref, 64).unwrap();

    bridge.submit_guest_cmd(client, 9, &cb, 64).unwrap();

    // Complete DETACH: UNMAP emits GuestNptAction::Unmap, while UNREF and same-ID CREATE wait behind pending_unmaps.
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0x2000);
    let first = bridge.drain_service_tx(1 << 20);
    assert!(first.is_empty(), "must not emit UNREF or CREATE before NPT unmap confirmation");

    let mut rev_id = None;
    while let Some(comp) = bridge.pop_guest_completion(client) {
        if let Some(GuestNptAction::Unmap { revocation_id, .. }) = comp.npt_action {
            rev_id = Some(revocation_id);
        }
    }
    bridge.confirm_guest_npt_unmapped(rev_id.unwrap()).unwrap();

    let second = bridge.drain_service_tx(1 << 20);
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&second).unwrap();
    let mut ops = Vec::new();
    while let Some(f) = dec.next_frame().unwrap() {
        ops.push(f.header.opcode);
    }
    assert_eq!(
        ops,
        vec![Opcode::ConfirmRevocation, Opcode::UnmapBlob, Opcode::UnrefResource],
        "same-ID CREATE must wait until UNREF has been sent and completed on the service",
    );

    // Feed replies for the drained frames, then pump CREATE_BLOB (token 9) and confirm it succeeds.
    dec.push_bytes(&second).unwrap();
    let mut rx = Vec::new();
    while let Some(f) = dec.next_frame().unwrap() {
        rx.extend_from_slice(&reply_frame(
            f.header.opcode,
            WireStatus::Ok,
            f.header.client_generation,
            f.header.seq,
            Vec::new(),
        ));
    }
    bridge.push_service_rx(&rx).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0x2000);
    let comp8 = bridge.pop_guest_completion(client).unwrap();
    assert_eq!(comp8.token, 8);
    assert_eq!(u32::from_le_bytes(comp8.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);
    let comp9 = bridge.pop_guest_completion(client).unwrap();
    assert_eq!(comp9.token, 9);
    assert_eq!(u32::from_le_bytes(comp9.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);
}

#[test]
fn service_poll_predicate_covers_lockless_shm_ring_clients_and_idle_teardown() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut revocations = Vec::new();
    // Before OP_HELLO completes, GPU-service VM must be polled.
    assert!(bridge.needs_service_poll());
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    // Ready with 0 clients and empty TX: idle, no priority ticks needed.
    assert!(!bridge.needs_service_poll());

    let shm1 = ShmWindow::new(0x0004_0000_0000, 16 << 20).unwrap();
    let shm2 = ShmWindow::new(0x0004_0000_0000, 16 << 20).unwrap();
    let c1 = bridge.register_client(shm1, 8 << 20, 1024, 640).unwrap();
    let c2 = bridge.register_client(shm2, 8 << 20, 1024, 640).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    // With live clients and empty TX + no waiting fences, lockless SHM ring traffic still needs polling.
    assert!(!bridge.has_service_tx());
    assert!(!bridge.has_waiting_fences());
    assert!(bridge.needs_service_poll());

    // Closing one of two clients keeps polling active for the remaining client.
    let _ = bridge.close_client(c1).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert!(bridge.needs_service_poll());

    // Closing the last client keeps polling until OP_CLIENT_CLOSE drains, then goes idle.
    let _ = bridge.close_client(c2).unwrap();
    assert!(bridge.needs_service_poll());
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert!(!bridge.needs_service_poll());
}

fn two_open_clients() -> (VenusBridge, ClientGrant, ClientGrant) {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 2).unwrap();
    let mut revocations = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    let shm = ShmWindow::new(0x0004_0000_0000, 16 << 20).unwrap();
    let first = bridge.register_client(shm, 8 << 20, 1024, 640).unwrap();
    let sibling = bridge.register_client(shm, 8 << 20, 1024, 640).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    (bridge, first, sibling)
}

fn two_clients_during_map() -> (VenusBridge, ClientGrant, ClientGrant) {
    let (mut bridge, first, sibling) = two_open_clients();
    let mut revocations = Vec::new();
    submit_blob_commands(&mut bridge, first);
    // Complete context and blob creation. The next batch contains ATTACH and MAP.
    for token in 1..=2 {
        pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
        assert_eq!(bridge.pop_guest_completion(first).unwrap().token, token);
    }
    (bridge, first, sibling)
}

#[test]
fn close_during_map_releases_only_a_successful_late_pin() {
    for status in [WireStatus::Ok, WireStatus::Renderer] {
        let (mut bridge, first, sibling) = two_clients_during_map();
        let mut decoder = FrameDecoder::new();
        decoder.push_bytes(&bridge.drain_service_tx(1 << 20)).unwrap();
        assert_eq!(
            decoder.next_frame().unwrap().unwrap().header.opcode,
            Opcode::CtxAttachResource
        );
        let map = decoder.next_frame().unwrap().unwrap();
        assert_eq!(map.header.opcode, Opcode::MapBlob);
        let pin = u64::from_le_bytes(map.payload[8..16].try_into().unwrap());
        let generation = first.client_generation as u32;
        let seq = map.header.seq;

        assert!(bridge.close_client(first).unwrap().is_empty());
        let mut revoked = Vec::new();
        let payload = if status == WireStatus::Ok { map_payload(0x2000) } else { Vec::new() };
        // A stale response must neither release the real pin nor consume its reply.
        let foreign = reply_frame(
            Opcode::MapBlob,
            WireStatus::Ok,
            sibling.client_generation as u32,
            seq,
            payload.clone(),
        );
        bridge.push_service_rx(&foreign).unwrap();
        let response = reply_frame(Opcode::MapBlob, status, generation, seq, payload);
        bridge.push_service_rx(&response).unwrap();
        bridge.push_service_rx(&response).unwrap();
        pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
        if status == WireStatus::Ok {
            assert_eq!(revoked, [(generation, pin)]);
        } else {
            assert!(revoked.is_empty());
        }
        assert!(bridge.is_client_ready(sibling));
        assert!(bridge.pop_guest_completion(first).is_none());
        assert_eq!(bridge.inflight_op_count(), 0);
        assert_eq!(bridge.active_page_span_count(), 0);
        assert_eq!(bridge.pending_unmap_span_count(), 0);
    }
}

#[test]
fn cancellation_probe_holds_only_an_explicit_unmap_for_its_live_grant() {
    for (cmd, lose_peer) in [
        (VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, false),
        (VIRTIO_GPU_CMD_RESOURCE_UNREF, false),
        (VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, true),
    ] {
        let (mut bridge, first, sibling) = two_clients_during_map();
        let mut revoked = Vec::new();
        pump_mock_service(&mut bridge, None, &mut revoked, |_| 0x2000);
        assert_eq!(bridge.pop_guest_completion(first).unwrap().token, 3);
        let map = bridge.pop_guest_completion(first).unwrap();
        assert!(matches!(map.npt_action, Some(GuestNptAction::Map(_))));
        let stale = ClientGrant { service_generation: first.service_generation + 1, ..first };
        assert!(!bridge.arm_unmap_probe(stale));
        assert!(bridge.arm_unmap_probe(first));
        assert!(!bridge.arm_unmap_probe(first));
        assert_eq!(bridge.pending_probe(first), None);
        if lose_peer {
            assert!(bridge.close_client(sibling).unwrap().is_empty());
        }
        let mut req = ctrl_hdr(cmd, 0, 0, 1, 0);
        req.extend_from_slice(&1u32.to_le_bytes());
        req.extend_from_slice(&0u32.to_le_bytes());
        bridge.submit_guest_cmd(first, 5, &req, 64).unwrap();
        assert_eq!(bridge.pending_probe(stale), None);
        assert_eq!(bridge.pending_probe(sibling), None);
        let hit = bridge.pending_probe(first);
        if lose_peer || cmd == VIRTIO_GPU_CMD_RESOURCE_UNREF {
            assert_eq!(hit, None);
            assert_eq!(bridge.pop_guest_completion(first).unwrap().token, 5);
        } else {
            assert!(matches!(hit, Some(CancelHit::Unmap(_))));
            assert!(bridge.pop_guest_completion(first).is_none());
        }
        let actions = bridge.close_client(first).unwrap();
        let [GuestNptAction::Unmap { revocation_id, .. }] = actions.as_slice() else {
            panic!("missing revocation");
        };
        if let Some(CancelHit::Unmap(id)) = hit {
            assert_eq!(*revocation_id, id);
        }
        assert_eq!(bridge.pending_probe(first), None);
        assert_eq!(bridge.pending_unmap_span_count(), 1);
        assert!(revoked.is_empty());
        bridge.confirm_guest_npt_unmapped(*revocation_id).unwrap();
        pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
        assert_eq!(bridge.pending_unmap_span_count(), 0);
        assert_eq!(revoked.len(), 1);
        if !lose_peer {
            assert!(bridge.is_client_ready(sibling));
            assert!(!bridge.arm_unmap_probe(sibling));
        }
    }
}

#[test]
fn close_recovers_unconfirmed_unmaps_even_after_the_guest_takes_the_completion() {
    for cmd in [VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, VIRTIO_GPU_CMD_RESOURCE_UNREF] {
        for take_completion in [false, true] {
            let (mut bridge, first, sibling) = two_clients_during_map();
            let mut revoked = Vec::new();
            pump_mock_service(&mut bridge, None, &mut revoked, |_| 0x2000);
            assert_eq!(bridge.pop_guest_completion(first).unwrap().token, 3);
            let map = bridge.pop_guest_completion(first).unwrap();
            assert!(matches!(map.npt_action, Some(GuestNptAction::Map(_))));
            let mut req = ctrl_hdr(cmd, 0, 0, 1, 0);
            req.extend_from_slice(&1u32.to_le_bytes());
            req.extend_from_slice(&0u32.to_le_bytes());
            bridge.submit_guest_cmd(first, 5, &req, 64).unwrap();
            if take_completion {
                assert_eq!(bridge.pop_guest_completion(first).unwrap().token, 5);
            }
            let actions = bridge.close_client(first).unwrap();
            let [
                GuestNptAction::Unmap {
                    revocation_id,
                    guest_range,
                },
            ] = actions.as_slice()
            else {
                panic!("missing pending unmap on close: {actions:?}");
            };
            let base = 0x0004_0000_0000;
            assert_eq!(*guest_range, base..base + 4 * PAGE_4K);
            assert!(bridge.close_client(first).unwrap().is_empty());
            pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
            assert!(revoked.is_empty());
            assert_eq!(bridge.pending_unmap_span_count(), 1);
            bridge.confirm_guest_npt_unmapped(*revocation_id).unwrap();
            bridge.confirm_guest_npt_unmapped(*revocation_id).unwrap();
            pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
            assert_eq!(revoked.len(), 1);
            assert_eq!(revoked[0].0, first.client_generation as u32);
            assert_eq!(bridge.pending_unmap_span_count(), 0);

            // The sibling can map the very same physical pages after confirmation.
            submit_blob_commands(&mut bridge, sibling);
            for _ in 0..3 {
                pump_mock_service(&mut bridge, None, &mut revoked, |_| 0x2000);
            }
            for token in 1..=4 {
                let done = bridge.pop_guest_completion(sibling).unwrap();
                assert_eq!(done.token, token);
                if token == 4 {
                    assert!(matches!(done.npt_action, Some(GuestNptAction::Map(_))));
                }
            }
            assert_eq!(bridge.active_page_span_count(), 1);
            assert_eq!(revoked.len(), 1);
        }
    }
}

#[test]
fn worker_failure_retires_a_late_map_without_exposing_it_to_the_guest() {
    let (mut bridge, first, sibling) = two_clients_during_map();
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&bridge.drain_service_tx(1 << 20)).unwrap();
    let attach = dec.next_frame().unwrap().unwrap();
    let map = dec.next_frame().unwrap().unwrap();
    let generation = first.client_generation as u32;
    let pin = u64::from_le_bytes(map.payload[8..16].try_into().unwrap());
    let failed = reply_frame(
        Opcode::CtxAttachResource,
        WireStatus::WorkerDead,
        generation,
        attach.header.seq,
        vec![],
    );
    bridge.push_service_rx(&failed).unwrap();
    assert!(bridge.is_client_dead(first));
    for token in 3..=4 {
        let result = bridge.pop_guest_completion(first).unwrap();
        assert_eq!(result.token, token);
        assert!(result.npt_action.is_none());
    }
    let reply = reply_frame(
        Opcode::MapBlob,
        WireStatus::Ok,
        generation,
        map.header.seq,
        map_payload(0x2000),
    );
    bridge.push_service_rx(&reply).unwrap();
    assert!(bridge.pop_guest_completion(first).is_none());
    assert!(bridge.close_client(first).unwrap().is_empty());
    let mut revoked = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    assert_eq!(revoked, [(generation, pin)]);
    assert!(bridge.is_client_ready(sibling));
    assert_eq!(bridge.inflight_op_count(), 0);
}

#[test]
fn service_exit_discards_unanswered_maps_after_last_close() {
    let (mut bridge, first, sibling) = two_clients_during_map();
    bridge.close_client(first).unwrap();
    bridge.close_client(sibling).unwrap();
    let _ = bridge.drain_service_tx(1 << 20);
    assert!(bridge.needs_service_poll());
    bridge.mark_service_dead();
    assert!(!bridge.needs_service_poll());
    assert_eq!(bridge.inflight_op_count(), 0);
}

#[test]
fn resource_incarnation_is_monotonic_across_unref_recreate_and_client_close() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 2).unwrap();
    let mut revoked = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);

    let shm = ShmWindow::new(0x4_0000_0000, 64 << 20).unwrap();
    let c1 = bridge.register_client(shm, 64 << 20, 1280, 720).unwrap();
    let c2 = bridge.register_client(shm, 64 << 20, 1280, 720).unwrap();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);

    let mut ctx_cmd = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
    ctx_cmd.extend_from_slice(&0u32.to_le_bytes());
    ctx_cmd.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    ctx_cmd.extend_from_slice(&[0u8; 64]);
    let make_blob_cmd = |res_id: u32, size: u64| {
        let mut cmd = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
        cmd.extend_from_slice(&res_id.to_le_bytes());
        cmd.extend_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
        cmd.extend_from_slice(&1u32.to_le_bytes());
        cmd.extend_from_slice(&0u32.to_le_bytes());
        cmd.extend_from_slice(&1u64.to_le_bytes());
        cmd.extend_from_slice(&size.to_le_bytes());
        cmd
    };
    let make_unref_cmd = |res_id: u32| {
        let mut cmd = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNREF, 0, 0, 0, 0);
        cmd.extend_from_slice(&res_id.to_le_bytes());
        cmd.extend_from_slice(&0u32.to_le_bytes());
        cmd
    };

    // Create resource 10 on c1 (size 16 KiB).
    bridge.submit_guest_cmd(c1, 1, &ctx_cmd, 64).unwrap();
    bridge
        .submit_guest_cmd(c1, 2, &make_blob_cmd(10, 0x4000), 64)
        .unwrap();
    for _ in 0..2 {
        pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    }
    let info1 = bridge
        .live_resource_info(c1, 10)
        .expect("resource 10 must be live on c1");
    assert_eq!(info1.size, 0x4000);
    assert!(
        bridge.live_resource_info(c2, 10).is_none(),
        "sibling c2 must never see c1's resource"
    );

    // UNREF resource 10 -> immediately disappears and queues invalidation.
    bridge
        .submit_guest_cmd(c1, 3, &make_unref_cmd(10), 64)
        .unwrap();
    assert!(bridge.live_resource_info(c1, 10).is_none());
    assert_eq!(bridge.drain_invalidated_resources(), vec![(c1, 10)]);
    assert!(bridge.drain_invalidated_resources().is_empty());
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);

    // Re-create the SAME resource ID 10 -> must receive a strictly larger incarnation.
    bridge
        .submit_guest_cmd(c1, 4, &make_blob_cmd(10, 0x8000), 64)
        .unwrap();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    let info2 = bridge
        .live_resource_info(c1, 10)
        .expect("recreated resource 10 must be live");
    assert_eq!(info2.size, 0x8000);
    assert!(info2.incarnation > info1.incarnation);

    // Closing c1 invalidates its remaining live resources.
    bridge.close_client(c1).unwrap();
    assert!(bridge.live_resource_info(c1, 10).is_none());
    assert_eq!(bridge.drain_invalidated_resources(), vec![(c1, 10)]);
}

#[test]
fn has_guest_ready_completions_tracks_only_the_target_client() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 2).unwrap();
    let mut revoked = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    let c1 = bridge
        .register_client(ShmWindow::new(0x4_0000_0000, 16 << 20).unwrap(), 16 << 20, 800, 600)
        .unwrap();
    let c2 = bridge
        .register_client(ShmWindow::new(0x4_0000_0000, 16 << 20).unwrap(), 16 << 20, 800, 600)
        .unwrap();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);

    assert!(!bridge.has_guest_ready_completions(c1));
    assert!(!bridge.has_guest_ready_completions(c2));

    // Local display info completes immediately for c1 without marking c2 ready.
    let disp_cmd = ctrl_hdr(VIRTIO_GPU_CMD_GET_DISPLAY_INFO, 0, 0, 0, 0);
    bridge.submit_guest_cmd(c1, 1, &disp_cmd, 512).unwrap();
    assert!(bridge.has_guest_ready_completions(c1));
    assert!(!bridge.has_guest_ready_completions(c2));

    let comp = bridge.pop_guest_completion(c1).unwrap();
    assert_eq!(comp.token, 1);
    assert!(!bridge.has_guest_ready_completions(c1));

    // Closed clients never report ready completions.
    bridge.close_client(c1).unwrap();
    assert!(!bridge.has_guest_ready_completions(c1));
}

#[test]
fn poll_waiting_fences_paced_throttles_retries_and_resets_after_retirement() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 2).unwrap();
    let mut revoked = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    let c1 = bridge
        .register_client(ShmWindow::new(0x4_0000_0000, 16 << 20).unwrap(), 16 << 20, 800, 600)
        .unwrap();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);

    // Create context 1.
    let mut ctx = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
    ctx.extend_from_slice(&5u32.to_le_bytes());
    ctx.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    ctx.extend_from_slice(b"venus");
    ctx.resize(96, 0);
    bridge.submit_guest_cmd(c1, 1, &ctx, 64).unwrap();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    let _ = bridge.pop_guest_completion(c1).unwrap();

    // Submit empty fenced SUBMIT_3D #1 -> fastpath skips no-op OP_SUBMIT_CMD and emits OP_CREATE_FENCE directly.
    let submit_fenced = |bridge: &mut VenusBridge, tok: u16, fid: u64| {
        let mut sub = ctrl_hdr(
            VIRTIO_GPU_CMD_SUBMIT_3D,
            VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX,
            fid,
            1,
            1,
        );
        sub.extend_from_slice(&0u32.to_le_bytes());
        sub.extend_from_slice(&0u32.to_le_bytes());
        bridge.submit_guest_cmd(c1, tok, &sub, 64).unwrap();
        let tx = bridge.drain_service_tx(1 << 20);
        let mut dec = FrameDecoder::new();
        dec.push_bytes(&tx).unwrap();
        let cf = dec.next_frame().unwrap().unwrap();
        assert_eq!(cf.header.opcode, Opcode::CreateFence);
        assert!(dec.next_frame().unwrap().is_none());
        let svc_fid = u64::from_le_bytes(cf.payload[16..24].try_into().unwrap());
        bridge
            .push_service_rx(&reply_frame(
                Opcode::CreateFence,
                WireStatus::Ok,
                c1.client_generation as u32,
                cf.header.seq,
                Vec::new(),
            ))
            .unwrap();
        svc_fid
    };

    let interval = cranos_runtime::venus_bridge::FENCE_POLL_INTERVAL_NS;
    let svc_fid1 = submit_fenced(&mut bridge, 2, 10);
    assert!(bridge.has_waiting_fences());

    // First poll of a waiting batch fires immediately.
    assert_eq!(bridge.poll_waiting_fences_paced(5_000_000, interval).unwrap(), 1);
    let mut dec = FrameDecoder::new();
    dec.push_bytes(&bridge.drain_service_tx(1 << 20)).unwrap();
    let pf1 = dec.next_frame().unwrap().unwrap();
    assert_eq!(pf1.header.opcode, Opcode::PollFences);
    bridge
        .push_service_rx(&reply_frame(
            Opcode::PollFences,
            WireStatus::Ok,
            c1.client_generation as u32,
            pf1.header.seq,
            Vec::new(),
        ))
        .unwrap();

    // Retry within FENCE_POLL_INTERVAL_NS is suppressed; once interval elapses, retry fires.
    assert_eq!(
        bridge
            .poll_waiting_fences_paced(5_000_000 + interval - 1, interval)
            .unwrap(),
        0
    );
    assert_eq!(
        bridge
            .poll_waiting_fences_paced(5_000_000 + interval, interval)
            .unwrap(),
        1
    );
    dec.push_bytes(&bridge.drain_service_tx(1 << 20)).unwrap();
    let pf2 = dec.next_frame().unwrap().unwrap();
    let mut ev = Vec::new();
    ev.extend_from_slice(&1u32.to_le_bytes());
    ev.extend_from_slice(&1u32.to_le_bytes());
    ev.extend_from_slice(&svc_fid1.to_le_bytes());
    bridge
        .push_service_rx(&reply_frame(
            Opcode::PollFences,
            WireStatus::Ok,
            c1.client_generation as u32,
            pf2.header.seq,
            ev,
        ))
        .unwrap();
    assert!(!bridge.has_waiting_fences());
    assert_eq!(bridge.pop_guest_completion(c1).unwrap().token, 2);

    // Starting a new fence batch immediately after the previous batch retires (even without
    // an intervening idle poll) must poll immediately instead of waiting out the old cooldown.
    let svc_fid2 = submit_fenced(&mut bridge, 3, 11);
    let start = 5_000_000 + interval + 20;
    // No desktop pass. The service must make an immediate request and
    // schedule a retry by itself on a subsequent timer wake.
    assert!(!bridge.has_service_tx()); // A passive port check would return idle.
    assert!(bridge.prepare_service_read(start).unwrap());
    let first = service_frames(&mut bridge).remove(0);
    assert_eq!(first.header.opcode, Opcode::PollFences);
    assert_eq!(bridge.poll_waiting_fences_paced(start, interval).unwrap(), 0);
    assert!(!bridge.prepare_service_read(start + 1).unwrap());
    let generation = c1.client_generation as u32;
    bridge.push_service_rx(&reply_frame(
        Opcode::PollFences, WireStatus::Ok, generation, first.header.seq, vec![],
    )).unwrap();
    assert!(!bridge.prepare_service_read(start + interval - 1).unwrap());
    assert!(bridge.prepare_service_read(start + interval).unwrap());
    let retry = service_frames(&mut bridge).remove(0);
    assert_eq!(retry.header.opcode, Opcode::PollFences);
    assert_eq!(bridge.service_fence_polls(), 2);
    // A delayed response must suppress duplicates from either scheduler.
    assert!(!bridge.prepare_service_read(start + 4 * interval).unwrap());
    assert_eq!(bridge.poll_waiting_fences_paced(start + 4 * interval, interval).unwrap(), 0);
    let mut ev = vec![];
    ev.extend_from_slice(&1u32.to_le_bytes());
    ev.extend_from_slice(&1u32.to_le_bytes());
    ev.extend_from_slice(&svc_fid2.to_le_bytes());
    bridge.push_service_rx(&reply_frame(
        Opcode::PollFences, WireStatus::Ok, generation, retry.header.seq, ev,
    )).unwrap();
    assert_eq!(bridge.pop_guest_completion(c1).unwrap().token, 3);
    assert!(!bridge.prepare_service_read(start + 5 * interval).unwrap());
    assert_eq!(bridge.service_fence_polls(), 2);

    // A notification may race a pending fallback poll.
    let fid = submit_fenced(&mut bridge, 4, 12);
    assert!(bridge.prepare_service_read(start + 6 * interval).unwrap());
    let outstanding = service_frames(&mut bridge).remove(0);
    let mut event = vec![];
    event.extend_from_slice(&1u32.to_le_bytes());
    event.extend_from_slice(&1u32.to_le_bytes());
    event.extend_from_slice(&fid.to_le_bytes());
    let notify = |generation, seq, bytes| {
        reply_frame(Opcode::FenceReady, WireStatus::Ok, generation, seq, bytes)
    };
    for bad in [
        notify(generation + 1, 0, event.clone()),
        notify(generation, 1, event.clone()),
        notify(generation, 0, vec![1]),
    ] {
        bridge.push_service_rx(&bad).unwrap();
        assert!(bridge.pop_guest_completion(c1).is_none());
    }
    assert_eq!(bridge.fence_notifications(), 0);
    let ready = notify(generation, 0, event.clone());
    bridge.push_service_rx(&ready).unwrap();
    assert_eq!(bridge.fence_notifications(), 1);
    assert_eq!(bridge.pop_guest_completion(c1).unwrap().token, 4);
    let _next = submit_fenced(&mut bridge, 5, 13);
    assert!(!bridge.prepare_service_read(start + 9 * interval).unwrap());
    bridge.push_service_rx(&reply_frame(
        Opcode::PollFences, WireStatus::Ok, generation, outstanding.header.seq, event,
    )).unwrap();
    assert!(bridge.pop_guest_completion(c1).is_none());
    assert!(bridge.prepare_service_read(start + 10 * interval).unwrap());
    bridge.close_client(c1).unwrap();
    bridge.push_service_rx(&ready).unwrap();
    assert_eq!(bridge.fence_notifications(), 1);
}
#[test]
fn mapped_ram_checks_the_live_pin_for_every_translation() {
    let (mut bridge, first, sibling) = two_clients_during_map();
    pump_mock_service(&mut bridge, None, &mut Vec::new(), |_| 0x2000);
    assert_eq!(bridge.pop_guest_completion(first).unwrap().token, 3);
    let Some(GuestNptAction::Map(spans)) = bridge.pop_guest_completion(first).unwrap().npt_action else {
        panic!("missing map")
    };
    let gpa = spans[0].guest_gpa;
    let hpa = spans[0].host_hpa;
    let good = |v| Some((gpa + v, hpa + v));
    let stale = ClientGrant { service_generation: first.service_generation + 1, ..first };
    assert_eq!(bridge.mapped_ram(first, 12, 8120, good), Some(vec![hpa + 12..hpa + 8132]));
    assert_eq!(bridge.mapped_ram(stale, 12, 8120, good), None);
    assert_eq!(bridge.mapped_ram(sibling, 12, 8120, good), None);
    assert_eq!(bridge.mapped_ram(first, 0, 0, good), None);
    assert_eq!(bridge.mapped_ram(first, 0, 16385, good), None);
    assert_eq!(bridge.mapped_ram(first, u64::MAX, 2, good), None);
    assert_eq!(bridge.mapped_ram(first, 0, 8192, |v| good(v % 4096)), None);
    assert_eq!(bridge.mapped_ram(first, 0, 8192, |v| (v == 0).then_some((gpa, hpa))), None);
    assert_eq!(bridge.mapped_ram(first, 0, 1024, |v| Some((gpa + v, hpa + 4096 + v))), None);
    assert_eq!(bridge.mapped_ram(first, 0, 1024, |v| Some((gpa + v, u64::MAX))), None);
    let mut req = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_UNMAP_BLOB, 0, 0, 1, 0);
    req.extend_from_slice(&1u32.to_le_bytes());
    req.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(first, 5, &req, 64).unwrap();
    assert_eq!(bridge.pending_unmap_span_count(), 1);
    assert_eq!(bridge.mapped_ram(first, 12, 8120, good), None);
}

#[test]
fn heavy_vr_client_exceeds_old_512_blob_and_512mib_quota_ceilings() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 3072u64 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut revocations = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    let shm = ShmWindow::new(0x0004_0000_0000, 4096u64 << 20).unwrap();
    let client = bridge.register_client(shm, 4096u64 << 20, 1120, 700).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);

    let mut cc = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
    cc.extend_from_slice(&5u32.to_le_bytes());
    cc.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    let mut name = [0u8; 64];
    name[..5].copy_from_slice(b"venus");
    cc.extend_from_slice(&name);
    bridge.submit_guest_cmd(client, 1, &cc, 64).unwrap();
    pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
    assert_eq!(
        u32::from_le_bytes(bridge.pop_guest_completion(client).unwrap().reply[0..4].try_into().unwrap()),
        VIRTIO_GPU_RESP_OK_NODATA
    );

    // Allocate 600 blobs of 2 MiB each (1,200 MiB total, exceeding both the old 512-blob count
    // limit and the old 512 MiB client quota) and confirm every RESOURCE_CREATE_BLOB succeeds.
    for i in 1..=600u32 {
        let mut cb = ctrl_hdr(VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 0, 0, 1, 0);
        cb.extend_from_slice(&i.to_le_bytes());
        cb.extend_from_slice(&VIRTIO_GPU_BLOB_MEM_HOST3D.to_le_bytes());
        cb.extend_from_slice(&1u32.to_le_bytes());
        cb.extend_from_slice(&0u32.to_le_bytes());
        cb.extend_from_slice(&(i as u64).to_le_bytes());
        cb.extend_from_slice(&(2u64 << 20).to_le_bytes());
        bridge.submit_guest_cmd(client, (i % 60 + 1) as u16, &cb, 64).unwrap();
        pump_mock_service(&mut bridge, None, &mut revocations, |_| 0);
        let comp = bridge.pop_guest_completion(client).unwrap();
        let resp = u32::from_le_bytes(comp.reply[0..4].try_into().unwrap());
        assert_eq!(resp, VIRTIO_GPU_RESP_OK_NODATA, "blob {i} failed with {resp:#x}");
    }
}

fn service_frames(bridge: &mut VenusBridge) -> Vec<Frame> {
    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&bridge.drain_service_tx(1 << 20)).unwrap();
    let mut frames = Vec::new();
    while let Some(frame) = decoder.next_frame().unwrap() {
        frames.push(frame);
    }
    frames
}

#[test]
fn renderer_drain_follows_both_closes_and_late_map_revocation() {
    let (mut bridge, first, sibling) = two_clients_during_map();
    let request = service_frames(&mut bridge).pop().unwrap();
    assert_eq!(request.header.opcode, Opcode::MapBlob);
    assert!(bridge.close_client(first).unwrap().is_empty());
    bridge.begin_renderer_drain(4);
    assert_eq!(bridge.renderer_drain(), RendererDrain::Available);
    assert!(bridge.is_client_ready(sibling));
    assert!(bridge.close_client(sibling).unwrap().is_empty());
    bridge.begin_renderer_drain(5);
    assert!(bridge.waiting_for_renderers(6));
    let closes = service_frames(&mut bridge);
    assert_eq!(closes.len(), 2);
    assert!(closes.iter().all(|f| f.header.opcode == Opcode::ClientClose));
    let reply = reply_frame(
        Opcode::MapBlob,
        WireStatus::Ok,
        request.header.client_generation,
        request.header.seq,
        map_payload(0x2000),
    );
    bridge.push_service_rx(&reply).unwrap();
    let frames = service_frames(&mut bridge);
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].header.opcode, Opcode::ConfirmRevocation);
    assert_eq!(frames[0].payload, request.payload[8..16]);
    let drain = &frames[1];
    assert_eq!(drain.header.opcode, Opcode::RendererDrain);
    assert_eq!(drain.header.client_generation, 0);
    assert!(drain.payload.is_empty());
    assert!(bridge.needs_service_poll());
    let seq = drain.header.seq;
    for (generation, wrong_seq) in [(0, seq - 1), (1, seq)] {
        bridge
            .push_service_rx(&reply_frame(Opcode::RendererDrain, WireStatus::Ok, generation, wrong_seq, vec![]))
            .unwrap();
        assert!(bridge.waiting_for_renderers(7));
    }
    let ack = reply_frame(Opcode::RendererDrain, WireStatus::Ok, 0, seq, vec![]);
    bridge.push_service_rx(&ack[..31]).unwrap();
    assert!(bridge.waiting_for_renderers(8));
    bridge.push_service_rx(&ack[31..]).unwrap();
    assert_eq!(bridge.renderer_drain(), RendererDrain::Confirmed);
    assert!(!bridge.needs_service_poll());
}

#[test]
fn renderer_drain_requires_support_and_rejects_stale_or_failed_completion() {
    for expected in [
        RendererDrain::Legacy,
        RendererDrain::TimedOut,
        RendererDrain::Rejected,
        RendererDrain::Confirmed,
    ] {
        let regions = ServiceBackingRegions {
            service_ram_hpa: 0x0002_0000_0000,
            service_ram_bytes: 512 << 20,
            gpu_bar1: None,
        };
        let mut bridge = VenusBridge::new(regions, 1).unwrap();
        pump_mock_service(&mut bridge, None, &mut Vec::new(), |_| 0);
        let shm = ShmWindow::new(0x0004_0000_0000, 16 << 20).unwrap();
        let client = bridge.register_client(shm, 8 << 20, 1024, 640).unwrap();
        let open = service_frames(&mut bridge).pop().unwrap();
        let mut payload = vec![0; 16];
        if expected != RendererDrain::Legacy {
            payload[12..].copy_from_slice(&CLIENT_FLAG_RENDERER_DRAIN.to_le_bytes());
        }
        let response = reply_frame(
            Opcode::ClientOpen,
            WireStatus::Ok,
            open.header.client_generation,
            open.header.seq,
            payload,
        );
        bridge.push_service_rx(&response).unwrap();
        bridge.close_client(client).unwrap();
        bridge.begin_renderer_drain(100);
        bridge.begin_renderer_drain(200);
        let frames = service_frames(&mut bridge);
        if expected == RendererDrain::Legacy {
            assert_eq!(frames.len(), 1);
            assert!(!bridge.waiting_for_renderers(101));
            assert_eq!(bridge.renderer_drain(), expected);
            continue;
        }
        assert_eq!(frames.len(), 2);
        assert!(bridge.register_client(shm, 8 << 20, 1024, 640).is_err());
        let seq = frames[1].header.seq;
        assert!(bridge.waiting_for_renderers(99 + RENDERER_DRAIN_TIMEOUT_NS));
        match expected {
            RendererDrain::TimedOut => assert!(!bridge.waiting_for_renderers(100 + RENDERER_DRAIN_TIMEOUT_NS)),
            RendererDrain::Rejected => bridge
                .push_service_rx(&reply_frame(Opcode::RendererDrain, WireStatus::Renderer, 0, seq, vec![]))
                .unwrap(),
            _ => {}
        }
        bridge.push_service_rx(&reply_frame(Opcode::RendererDrain, WireStatus::Ok, 0, seq, vec![])).unwrap();
        assert_eq!(bridge.renderer_drain(), expected);
    }
}

#[test]
fn only_opted_in_service_guests_advertise_a_display() {
    for local in [false, true] {
        for enabled in [false, true] {
            let config = VirtioGpuConfig::for_venus_client(local, enabled);
            assert_eq!(config.read_mmio_reg(0x108), u32::from(enabled && !local));
            assert_eq!(config.read_mmio_reg(0x10c), 1);
        }
    }
}

fn display_command(cmd: u32, ctx: u32, words: &[u32]) -> Vec<u8> {
    let mut bytes = ctrl_hdr(cmd, 0, 0, ctx, 0);
    for word in words {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn display_commands() -> [Vec<u8>; 4] {
    use cranos_runtime::venus_bridge::{
        VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE, VIRTIO_GPU_CMD_RESOURCE_FLUSH, VIRTIO_GPU_CMD_SET_SCANOUT_BLOB,
    };
    let mut ctx = display_command(VIRTIO_GPU_CMD_CTX_CREATE, 1, &[0, VIRTIO_GPU_CAPSET_VENUS]);
    ctx.resize(96, 0);
    let blob = display_command(
        VIRTIO_GPU_CMD_RESOURCE_CREATE_BLOB, 1,
        &[7, VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_BLOB_FLAG_USE_SHAREABLE, 0, 1, 0, 4096, 0],
    );
    let bind = display_command(
        VIRTIO_GPU_CMD_SET_SCANOUT_BLOB, 0,
        &[0, 0, 32, 32, 0, 7, 32, 32, 1, 0, 128, 0, 0, 0, 0, 0, 0, 0],
    );
    let flush = display_command(VIRTIO_GPU_CMD_RESOURCE_FLUSH, 0, &[1, 0, 31, 32, 7, 0]);
    [ctx, blob, bind, flush]
}

#[test]
fn display_copy_is_fenced_and_scoped_to_the_live_blob_and_guest() {
    use cranos_runtime::venus_bridge::{
        VIRTIO_GPU_CMD_SET_SCANOUT, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER,
    };
    let (mut bridge, a, b) = two_open_clients();
    let response = |bridge: &mut VenusBridge, guest, expected: u32| {
        let reply = bridge.pop_guest_completion(guest).unwrap();
        assert_eq!(reply.reply[..4], expected.to_le_bytes());
    };
    let [ctx, blob, bind, flush] = display_commands();
    let reply = |bridge: &mut VenusBridge, f: &Frame, status| {
        let h = &f.header;
        bridge.push_service_rx(&reply_frame(h.opcode, status, h.client_generation, h.seq, vec![])).unwrap();
    };
    let mut copies = Vec::new();
    for guest in [a, b] {
        bridge.submit_guest_cmd(guest, 1, &ctx, 64).unwrap();
        pump_mock_service(&mut bridge, None, &mut Vec::new(), |_| 0);
        response(&mut bridge, guest, VIRTIO_GPU_RESP_OK_NODATA);
        bridge.submit_guest_cmd(guest, 2, &blob, 64).unwrap();
        let create = service_frames(&mut bridge).remove(0);
        reply(&mut bridge, &create, WireStatus::Ok);
        response(&mut bridge, guest, VIRTIO_GPU_RESP_OK_NODATA);
        // Bad geometry, format, offset, plane, stride, allocation size or scanout.
        for (off, val) in [(24, 1u32), (40, 1), (56, 3), (80, 4), (68, 4), (64, 124), (64, 132)] {
            let mut bad = bind.clone();
            bad[off..off + 4].copy_from_slice(&val.to_le_bytes());
            bridge.submit_guest_cmd(guest, 3, &bad, 64).unwrap();
            response(&mut bridge, guest, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        }
        bridge.submit_guest_cmd(guest, 4, &bind, 64).unwrap();
        response(&mut bridge, guest, VIRTIO_GPU_RESP_OK_NODATA);
        // Linux uses SET_SCANOUT (without BLOB) for a disabled output.
        let disable = display_command(VIRTIO_GPU_CMD_SET_SCANOUT, 0, &[0; 6]);
        bridge.submit_guest_cmd(guest, 40, &disable, 64).unwrap();
        response(&mut bridge, guest, VIRTIO_GPU_RESP_OK_NODATA);
        bridge.submit_guest_cmd(guest, 41, &flush, 64).unwrap();
        response(&mut bridge, guest, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        bridge.submit_guest_cmd(guest, 42, &bind, 64).unwrap();
        response(&mut bridge, guest, VIRTIO_GPU_RESP_OK_NODATA);
        for words in [[0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 7]] {
            let wrong = display_command(VIRTIO_GPU_CMD_SET_SCANOUT, 0, &words);
            bridge.submit_guest_cmd(guest, 43, &wrong, 64).unwrap();
            response(&mut bridge, guest, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        }
        let mut bad = flush.clone();
        bad[24..28].copy_from_slice(&u32::MAX.to_le_bytes());
        bridge.submit_guest_cmd(guest, 5, &bad, 64).unwrap();
        response(&mut bridge, guest, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
        bridge.submit_guest_cmd(guest, 6, &flush, 64).unwrap();
        assert!(bridge.pop_guest_completion(guest).is_none());
        let frames = service_frames(&mut bridge);
        assert_eq!(frames.len(), 1);
        let copy = &frames[0];
        assert_eq!(copy.header.opcode, Opcode::DisplayCopy);
        assert_eq!(copy.header.client_generation, guest.client_generation as u32);
        assert_eq!(copy.payload.len(), 24);
        assert_eq!(&copy.payload[16..], &create.header.seq.to_le_bytes());
        copies.push(copy.clone());
    }
    bridge.close_client(a).unwrap();
    reply(&mut bridge, &copies[0], WireStatus::Ok);
    assert!(bridge.pop_guest_completion(a).is_none());
    assert_eq!(bridge.display_copies(), 0);
    assert_eq!(service_frames(&mut bridge)[0].header.opcode, Opcode::ClientClose);
    let unref = display_command(VIRTIO_GPU_CMD_RESOURCE_UNREF, 0, &[7, 0]);
    bridge.submit_guest_cmd(b, 7, &unref, 64).unwrap();
    bridge.submit_guest_cmd(b, 8, &blob, 64).unwrap();
    bridge.submit_guest_cmd(b, 9, &flush, 64).unwrap();
    assert!(!bridge.has_service_tx());
    reply(&mut bridge, &copies[1], WireStatus::Ok);
    response(&mut bridge, b, VIRTIO_GPU_RESP_OK_NODATA);
    assert_eq!(bridge.display_copies(), 1);
    for op in [Opcode::UnrefResource, Opcode::CreateBlob] {
        let f = service_frames(&mut bridge).remove(0);
        assert_eq!(f.header.opcode, op);
        reply(&mut bridge, &f, WireStatus::Ok);
        response(&mut bridge, b, VIRTIO_GPU_RESP_OK_NODATA);
    }
    // The old binding must not authorize a flush on the replacement.
    response(&mut bridge, b, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
    assert!(!bridge.has_service_tx());
    bridge.submit_guest_cmd(b, 10, &bind, 64).unwrap();
    response(&mut bridge, b, VIRTIO_GPU_RESP_OK_NODATA);
    bridge.submit_guest_cmd(b, 11, &flush, 64).unwrap();
    let replacement = service_frames(&mut bridge).remove(0);
    assert_ne!(replacement.payload[16..], copies[1].payload[16..]);
    assert_eq!(bridge.client_display_copies(b), Some(1));
    reply(&mut bridge, &replacement, WireStatus::Unsupported);
    response(&mut bridge, b, VIRTIO_GPU_RESP_ERR_UNSPEC);
    assert_eq!(bridge.display_copies(), 1);
    assert_eq!(bridge.client_display_copies(b), Some(1));
    let mut disable = bind;
    disable[44..48].fill(0);
    bridge.submit_guest_cmd(b, 12, &disable, 64).unwrap();
    response(&mut bridge, b, VIRTIO_GPU_RESP_OK_NODATA);
    bridge.submit_guest_cmd(b, 13, &flush, 64).unwrap();
    response(&mut bridge, b, VIRTIO_GPU_RESP_ERR_INVALID_PARAMETER);
    assert!(!bridge.has_service_tx());
}

#[test]
fn display_cancel_requires_two_drawing_generations_and_preserves_the_survivor() {
    for (reply_first, lose_peer) in [(false, false), (true, false), (true, true)] {
        let (mut bridge, a, b) = two_open_clients();
        let [ctx, blob, bind, flush] = display_commands();
        let stale = ClientGrant { service_generation: b.service_generation + 1, ..b };
        let finish = |bridge: &mut VenusBridge, f: &Frame, status| {
            let h = &f.header;
            bridge.push_service_rx(&reply_frame(h.opcode, status, h.client_generation, h.seq, vec![])).unwrap();
        };
        for guest in [a, b] {
            bridge.submit_guest_cmd(guest, 1, &ctx, 64).unwrap();
            pump_mock_service(&mut bridge, None, &mut Vec::new(), |_| 0);
            assert_eq!(bridge.pop_guest_completion(guest).unwrap().token, 1);
            bridge.submit_guest_cmd(guest, 2, &blob, 64).unwrap();
            let create = service_frames(&mut bridge).remove(0);
            finish(&mut bridge, &create, WireStatus::Ok);
            assert_eq!(bridge.pop_guest_completion(guest).unwrap().token, 2);
            bridge.submit_guest_cmd(guest, 3, &bind, 64).unwrap();
            assert_eq!(bridge.pop_guest_completion(guest).unwrap().token, 3);
            if guest == a {
                assert!(!bridge.arm_display_probe(b));
            } else {
                assert!(!bridge.arm_display_probe(stale));
                assert!(bridge.arm_display_probe(b));
                assert!(!bridge.arm_display_probe(b));
                assert!(!bridge.arm_unmap_probe(b));
            }
            bridge.submit_guest_cmd(guest, 4, &flush, 64).unwrap();
            let copy = service_frames(&mut bridge).remove(0);
            assert!(bridge.pending_probe(guest).is_none());
            finish(&mut bridge, &copy, WireStatus::Ok);
            assert_eq!(bridge.pop_guest_completion(guest).unwrap().token, 4);
            assert_eq!(bridge.client_display_copies(guest), Some(1));
        }
        if lose_peer {
            bridge.close_client(a).unwrap();
            service_frames(&mut bridge);
        }
        bridge.submit_guest_cmd(b, 5, &flush, 64).unwrap();
        let copy = service_frames(&mut bridge).remove(0);
        assert_eq!(bridge.pending_probe(stale), None);
        assert_eq!(bridge.pending_probe(a), None);
        assert_eq!(bridge.pending_probe(b), (!lose_peer).then_some(CancelHit::Display {
            seq: copy.header.seq, copies: 1, renderer_pending: true,
        }));
        if reply_first {
            finish(&mut bridge, &copy, WireStatus::Ok);
            if lose_peer {
                assert_eq!(bridge.pop_guest_completion(b).unwrap().token, 5);
                assert!(bridge.pending_probe(b).is_none());
                continue;
            }
            assert_eq!(bridge.pending_probe(b), Some(CancelHit::Display {
                seq: copy.header.seq, copies: 2, renderer_pending: false,
            }));
            assert!(bridge.pop_guest_completion(b).is_none());
            bridge.submit_guest_cmd(b, 6, &flush, 64).unwrap();
            assert!(!bridge.has_service_tx());
        }
        bridge.close_client(b).unwrap();
        if !reply_first {
            finish(&mut bridge, &copy, WireStatus::Ok);
        }
        assert!(bridge.client_display_copies(b).is_none());
        assert!(bridge.pending_probe(b).is_none());
        assert_eq!(service_frames(&mut bridge)[0].header.opcode, Opcode::ClientClose);
        assert_eq!(bridge.client_display_copies(a), Some(1));
        bridge.submit_guest_cmd(a, 7, &flush, 64).unwrap();
        let survivor = service_frames(&mut bridge).remove(0);
        finish(&mut bridge, &survivor, WireStatus::Ok);
        assert_eq!(bridge.pop_guest_completion(a).unwrap().token, 7);
        assert_eq!(bridge.client_display_copies(a), Some(2));
        assert_eq!(bridge.display_copies(), if reply_first { 4 } else { 3 });
    }
}

#[test]
fn empty_fenced_submit_3d_skips_noop_submit_cmd_while_nonempty_submits_first() {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x0002_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 2).unwrap();
    let mut revoked = Vec::new();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    let c1 = bridge
        .register_client(ShmWindow::new(0x4_0000_0000, 16 << 20).unwrap(), 16 << 20, 800, 600)
        .unwrap();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);

    // Create Venus context 1.
    let mut ctx = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
    ctx.extend_from_slice(&5u32.to_le_bytes());
    ctx.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
    ctx.extend_from_slice(b"venus");
    ctx.resize(96, 0);
    bridge.submit_guest_cmd(c1, 1, &ctx, 64).unwrap();
    pump_mock_service(&mut bridge, None, &mut revoked, |_| 0);
    assert_eq!(bridge.pop_guest_completion(c1).unwrap().token, 1);

    // Empty fenced SUBMIT_3D (cmd_len == 0) skips OP_SUBMIT_CMD and emits OP_CREATE_FENCE directly.
    let mut empty_sub = ctrl_hdr(
        VIRTIO_GPU_CMD_SUBMIT_3D,
        VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX,
        42,
        1,
        2,
    );
    empty_sub.extend_from_slice(&0u32.to_le_bytes());
    empty_sub.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(c1, 10, &empty_sub, 64).unwrap();
    let frames = service_frames(&mut bridge);
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].header.opcode, Opcode::CreateFence);
    let svc_fid = u64::from_le_bytes(frames[0].payload[16..24].try_into().unwrap());
    assert!(bridge.has_waiting_fences());

    // Retiring that fence completes token 10 with VIRTIO_GPU_RESP_OK_NODATA.
    let mut ev = Vec::new();
    ev.extend_from_slice(&1u32.to_le_bytes());
    ev.extend_from_slice(&2u32.to_le_bytes());
    ev.extend_from_slice(&svc_fid.to_le_bytes());
    bridge
        .push_service_rx(&reply_frame(
            Opcode::CreateFence,
            WireStatus::Ok,
            c1.client_generation as u32,
            frames[0].header.seq,
            ev,
        ))
        .unwrap();
    let done = bridge.pop_guest_completion(c1).unwrap();
    assert_eq!(done.token, 10);
    assert_eq!(u32::from_le_bytes(done.reply[0..4].try_into().unwrap()), VIRTIO_GPU_RESP_OK_NODATA);
    assert!(!bridge.has_waiting_fences());

    // Error reply on direct OP_CREATE_FENCE completes the guest descriptor cleanly with ERR_UNSPEC.
    let mut empty_sub_err = ctrl_hdr(
        VIRTIO_GPU_CMD_SUBMIT_3D,
        VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX,
        43,
        1,
        2,
    );
    empty_sub_err.extend_from_slice(&0u32.to_le_bytes());
    empty_sub_err.extend_from_slice(&0u32.to_le_bytes());
    bridge.submit_guest_cmd(c1, 11, &empty_sub_err, 64).unwrap();
    let err_frames = service_frames(&mut bridge);
    assert_eq!(err_frames.len(), 1);
    assert_eq!(err_frames[0].header.opcode, Opcode::CreateFence);
    bridge
        .push_service_rx(&reply_frame(
            Opcode::CreateFence,
            WireStatus::Renderer,
            c1.client_generation as u32,
            err_frames[0].header.seq,
            Vec::new(),
        ))
        .unwrap();
    let err_done = bridge.pop_guest_completion(c1).unwrap();
    assert_eq!(err_done.token, 11);
    assert_eq!(
        u32::from_le_bytes(err_done.reply[0..4].try_into().unwrap()),
        VIRTIO_GPU_RESP_ERR_UNSPEC
    );
    assert!(!bridge.has_waiting_fences());

    // Non-empty fenced SUBMIT_3D (cmd_len == 4) still emits OP_SUBMIT_CMD first, then OP_CREATE_FENCE.
    let mut nonempty_sub = ctrl_hdr(
        VIRTIO_GPU_CMD_SUBMIT_3D,
        VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX,
        44,
        1,
        2,
    );
    nonempty_sub.extend_from_slice(&4u32.to_le_bytes());
    nonempty_sub.extend_from_slice(&0u32.to_le_bytes());
    nonempty_sub.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    bridge.submit_guest_cmd(c1, 12, &nonempty_sub, 64).unwrap();
    let sub_frames = service_frames(&mut bridge);
    assert_eq!(sub_frames.len(), 1);
    assert_eq!(sub_frames[0].header.opcode, Opcode::SubmitCmd);
    bridge
        .push_service_rx(&reply_frame(
            Opcode::SubmitCmd,
            WireStatus::Ok,
            c1.client_generation as u32,
            sub_frames[0].header.seq,
            Vec::new(),
        ))
        .unwrap();
    let fence_frames = service_frames(&mut bridge);
    assert_eq!(fence_frames.len(), 1);
    assert_eq!(fence_frames[0].header.opcode, Opcode::CreateFence);
}

mod fenced_transport {
    use super::*;
    use cranos_runtime::gpu_protocol::{
        CLIENT_FLAG_EVENT_FIRST, CLIENT_FLAG_SUBMIT_FENCED, MAX_FENCED_COMMAND, MAX_PAYLOAD,
    };
    use cranos_runtime::venus_bridge::FENCE_POLL_INTERVAL_NS;

    const FEATURES: u32 = CLIENT_FLAG_FENCE_READY | CLIENT_FLAG_SUBMIT_FENCED | CLIENT_FLAG_EVENT_FIRST;

    fn setup(flags: u32) -> (VenusBridge, ClientGrant) {
        let regions = ServiceBackingRegions {
            service_ram_hpa: 0x0002_0000_0000,
            service_ram_bytes: 512 << 20,
            gpu_bar1: None,
        };
        let mut bridge = VenusBridge::new(regions, 2).unwrap();
        pump_mock_service(&mut bridge, None, &mut Vec::new(), |_| 0);
        let grant = open_client(&mut bridge, flags, 0x0004_0000_0000);
        (bridge, grant)
    }

    fn open_client(bridge: &mut VenusBridge, flags: u32, base: u64) -> ClientGrant {
        let shm = ShmWindow::new(base, 16 << 20).unwrap();
        let grant = bridge.register_client(shm, 8 << 20, 1024, 640).unwrap();
        let open = service_frames(bridge).remove(0);
        assert_eq!(open.header.status_or_flags & FEATURES, FEATURES);
        let body = [123u32, 0, 156, flags].into_iter().flat_map(u32::to_le_bytes).collect();
        answer(bridge, &open, WireStatus::Ok, body);
        let mut ctx = ctrl_hdr(VIRTIO_GPU_CMD_CTX_CREATE, 0, 0, 1, 0);
        ctx.extend_from_slice(&5u32.to_le_bytes());
        ctx.extend_from_slice(&VIRTIO_GPU_CAPSET_VENUS.to_le_bytes());
        ctx.extend_from_slice(b"venus");
        ctx.resize(96, 0);
        bridge.submit_guest_cmd(grant, 1, &ctx, 64).unwrap();
        pump_mock_service(bridge, None, &mut Vec::new(), |_| 0);
        assert_eq!(bridge.pop_guest_completion(grant).unwrap().token, 1);
        grant
    }

    fn answer(bridge: &mut VenusBridge, f: &Frame, status: WireStatus, data: Vec<u8>) {
        let h = f.header;
        bridge.push_service_rx(&reply_frame(h.opcode, status, h.client_generation, h.seq, data)).unwrap();
    }

    fn submit(bridge: &mut VenusBridge, grant: ClientGrant, id: u16, size: usize) {
        let mut cmd = ctrl_hdr(
            VIRTIO_GPU_CMD_SUBMIT_3D,
            VIRTIO_GPU_FLAG_FENCE | VIRTIO_GPU_FLAG_INFO_RING_IDX,
            u64::from(id), 1, 3,
        );
        cmd.extend_from_slice(&(size as u32).to_le_bytes());
        cmd.extend_from_slice(&[0; 4]);
        cmd.resize(32 + size, 0xab);
        bridge.submit_guest_cmd(grant, id, &cmd, 64).unwrap();
    }

    fn event(f: &Frame) -> Vec<u8> {
        [&f.payload[..4], &f.payload[8..12], &f.payload[16..24]].concat()
    }

    #[test]
    fn event_first_without_a_notification_channel_still_polls_immediately() {
        let (mut b, g) = setup(CLIENT_FLAG_SUBMIT_FENCED | CLIENT_FLAG_EVENT_FIRST);
        submit(&mut b, g, 2, 8);
        let frame = service_frames(&mut b).remove(0);
        assert_eq!(frame.header.opcode, Opcode::SubmitFenced);
        answer(&mut b, &frame, WireStatus::Ok, vec![]);
        assert!(b.prepare_service_read(0).unwrap());
        let poll = service_frames(&mut b).remove(0);
        assert_eq!(poll.header.opcode, Opcode::PollFences);
        answer(&mut b, &poll, WireStatus::Ok, event(&frame));
        assert_eq!(b.pop_guest_completion(g).unwrap().token, 2);
    }

    #[test]
    fn fused_worker_failure_only_fails_its_own_descriptors() {
        let (mut b, g) = setup(FEATURES);
        let sibling = open_client(&mut b, FEATURES, 0x0005_0000_0000);
        submit(&mut b, g, 2, 8);
        let failed = service_frames(&mut b).remove(0);
        submit(&mut b, sibling, 2, 8);
        let ok = service_frames(&mut b).remove(0);
        answer(&mut b, &failed, WireStatus::WorkerDead, vec![]);
        assert!(b.is_client_dead(g));
        assert!(b.is_client_ready(sibling));
        assert_eq!(b.pop_guest_completion(g).unwrap().reply[..4], VIRTIO_GPU_RESP_ERR_UNSPEC.to_le_bytes());
        answer(&mut b, &failed, WireStatus::Ok, event(&failed));
        assert!(b.pop_guest_completion(g).is_none());
        assert!(b.pop_guest_completion(sibling).is_none());
        answer(&mut b, &ok, WireStatus::Ok, event(&ok));
        assert_eq!(b.pop_guest_completion(sibling).unwrap().reply[..4], VIRTIO_GPU_RESP_OK_NODATA.to_le_bytes());
        assert!(!b.has_waiting_fences());
    }

    #[test]
    fn one_request_and_event_complete_the_descriptor_without_a_poll() {
        let (mut b, g) = setup(FEATURES);
        b.set_fence_clock(|| 100);
        submit(&mut b, g, 37, 12);
        let tx = service_frames(&mut b);
        assert_eq!(tx.len(), 1);
        let frame = &tx[0];
        assert_eq!(frame.header.opcode, Opcode::SubmitFenced);
        assert_eq!(frame.payload[..16], [1u32, 0, 3, 0].map(u32::to_le_bytes).concat());
        assert_eq!(frame.payload[24..], [0xab; 12]);
        assert!(!b.prepare_service_read(101).unwrap());
        let gen_id = frame.header.client_generation;
        let bad = reply_frame(Opcode::CreateFence, WireStatus::Renderer, gen_id, frame.header.seq, vec![]);
        b.push_service_rx(&bad).unwrap();
        b.set_fence_clock(|| 150);
        answer(&mut b, frame, WireStatus::Ok, vec![]);
        answer(&mut b, frame, WireStatus::Renderer, vec![]);
        assert!(b.pop_guest_completion(g).is_none());
        assert_eq!(b.poll_waiting_fences_paced(1000, FENCE_POLL_INTERVAL_NS).unwrap(), 0);
        b.set_fence_clock(|| 300);
        let notification = reply_frame(Opcode::FenceReady, WireStatus::Ok, gen_id, 0, event(frame));
        b.push_service_rx(&notification).unwrap();
        b.set_fence_clock(|| 325);
        let result = b.pop_guest_completion(g).unwrap();
        assert_eq!(result.token, 37);
        assert_eq!(&result.reply[8..16], &37u64.to_le_bytes());
        assert_eq!(result.reply[20], 3);
        let f = b.fence_stats(g).unwrap();
        assert_eq!((f.fused, f.polls, f.notifications, f.acknowledgements), (1, 0, 1, 1));
        assert_eq!((f.ack_ns, f.retire_ns, f.dequeue_ns), (50, 200, 25));
        b.push_service_rx(&notification).unwrap();
        assert!(b.pop_guest_completion(g).is_none());
        assert!(!b.prepare_service_read(2_000_000).unwrap());
        assert_eq!(b.fence_stats(g).unwrap().retired, 1);
    }

    #[test]
    fn safety_poll_survives_a_stream_of_submits_and_late_replies() {
        let (mut b, g) = setup(FEATURES);
        let interval = FENCE_POLL_INTERVAL_NS;
        submit(&mut b, g, 2, 0);
        let empty = service_frames(&mut b).remove(0);
        assert_eq!(empty.header.opcode, Opcode::CreateFence);
        answer(&mut b, &empty, WireStatus::Ok, vec![]);
        assert!(!b.prepare_service_read(0).unwrap());
        submit(&mut b, g, 3, 4);
        let next = service_frames(&mut b).remove(0);
        answer(&mut b, &next, WireStatus::Ok, vec![]);
        assert!(!b.prepare_service_read(interval - 1).unwrap());
        assert!(b.prepare_service_read(interval).unwrap());
        let poll = service_frames(&mut b).remove(0);
        assert_eq!(poll.header.opcode, Opcode::PollFences);
        let mut stale = poll.clone();
        stale.header.seq -= 1;
        answer(&mut b, &stale, WireStatus::Ok, event(&next));
        assert!(b.pop_guest_completion(g).is_none());
        assert!(!b.prepare_service_read(4 * interval).unwrap());
        answer(&mut b, &poll, WireStatus::Ok, event(&next));
        assert_eq!(b.pop_guest_completion(g).unwrap().token, 2);
        assert_eq!(b.pop_guest_completion(g).unwrap().token, 3);
        assert!(!b.has_waiting_fences());
        assert_eq!(b.fence_stats(g).unwrap().polls, 1);
    }

    #[test]
    fn failed_submissions_cannot_retire_an_older_fence_or_exhaust_the_ledger() {
        let (mut b, g) = setup(FEATURES);
        submit(&mut b, g, 2, 8);
        let first = service_frames(&mut b).remove(0);
        answer(&mut b, &first, WireStatus::Ok, vec![]);
        for id in 3..303 {
            submit(&mut b, g, id, 8);
            let bad = service_frames(&mut b).remove(0);
            answer(&mut b, &bad, WireStatus::Renderer, vec![]);
            let done = b.pop_guest_completion(g).unwrap();
            assert_eq!(done.token, id);
            assert_eq!(done.reply[..4], VIRTIO_GPU_RESP_ERR_UNSPEC.to_le_bytes());
            let late = reply_frame(Opcode::FenceReady, WireStatus::Ok, g.client_generation as u32, 0, event(&bad));
            b.push_service_rx(&late).unwrap();
            assert!(b.pop_guest_completion(g).is_none());
        }
        b.close_client(g).unwrap();
        answer(&mut b, &first, WireStatus::Ok, event(&first));
        assert!(b.fence_stats(g).is_none());
        assert!(!b.has_waiting_fences());
    }

    #[test]
    fn oversized_fused_payload_uses_ordered_legacy_wire_and_limit_checks() {
        let (mut b, g) = setup(FEATURES);
        assert!(Frame::submit_fenced(1, 1, 1, 0, 1, &vec![0; MAX_FENCED_COMMAND]).is_ok());
        for size in [0, 3, MAX_FENCED_COMMAND + 4] {
            assert!(Frame::submit_fenced(1, 1, 1, 0, 1, &vec![0; size]).is_err());
        }
        submit(&mut b, g, 2, MAX_PAYLOAD - 8);
        submit(&mut b, g, 3, 4);
        let mut decoder = FrameDecoder::new();
        decoder.push_bytes(&b.drain_service_tx(MAX_PAYLOAD + 32)).unwrap();
        let first = decoder.next_frame().unwrap().unwrap();
        assert_eq!(first.header.opcode, Opcode::SubmitCmd);
        assert!(!b.has_service_tx());
        answer(&mut b, &first, WireStatus::Ok, vec![]);
        let tx = service_frames(&mut b);
        assert_eq!(tx.len(), 2);
        assert_eq!(tx[0].header.opcode, Opcode::CreateFence);
        assert_eq!(tx[1].header.opcode, Opcode::SubmitFenced);
        answer(&mut b, &tx[0], WireStatus::Ok, vec![]);
        answer(&mut b, &tx[1], WireStatus::Ok, event(&tx[1]));
        assert_eq!(b.pop_guest_completion(g).unwrap().token, 2);
        assert_eq!(b.pop_guest_completion(g).unwrap().token, 3);
        let stats = b.fence_stats(g).unwrap();
        assert_eq!((stats.split, stats.fused), (1, 1));
    }
}
