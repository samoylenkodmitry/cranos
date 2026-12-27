use cranos_runtime::gpu_protocol::displays::DisplayInventory;
use cranos_runtime::gpu_protocol::{Frame, FrameDecoder, Opcode, ServiceBackingRegions};
use cranos_runtime::venus_bridge::VenusBridge;

fn query() -> (VenusBridge, u64) {
    let regions = ServiceBackingRegions {
        service_ram_hpa: 0x2_0000_0000,
        service_ram_bytes: 512 << 20,
        gpu_bar1: None,
    };
    let mut bridge = VenusBridge::new(regions, 4).unwrap();
    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&bridge.drain_service_tx(4096)).unwrap();
    let request = decoder.next_frame().unwrap().unwrap();
    assert_eq!(request.header.opcode, Opcode::Hello);
    assert_eq!(request.payload, b"DSP1");
    assert_ne!(request.header.seq, 0);
    (bridge, request.header.seq)
}

fn reply(seq: u64, generation: u32, inventory: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0; 16];
    bytes[0] = 8;
    bytes.extend_from_slice(inventory);
    Frame::new_request(Opcode::Hello, generation, seq, bytes)
        .unwrap()
        .encode()
        .unwrap()
}

fn put(bytes: &mut [u8], offset: usize, fields: &[u32]) {
    for (field, value) in bytes[offset..]
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(fields)
    {
        field.copy_from_slice(&value.to_le_bytes());
    }
}

fn snapshot() -> Vec<u8> {
    let mut bytes = vec![0; 2376];
    bytes[..4].copy_from_slice(b"DSP1");
    put(
        &mut bytes,
        4,
        &[
            2, 8, 14, 1, 1, 7, 1, 1920, 1080, 59940, 0, 1920, 1080, 59940, 1,
        ],
    );
    put(&mut bytes, 304, &[11, 11, 2, 2, 0, 0]);
    bytes
}

#[test]
fn startup_does_not_consume_the_query_and_legacy_replies_still_work() {
    let (mut bridge, seq) = query();
    bridge.push_service_rx(&reply(0, 0, &[])).unwrap();
    assert!(bridge.is_service_ready());
    assert!(bridge.displays().is_none());
    let message = reply(seq, 0, &snapshot());
    for chunk in message.chunks(31) {
        bridge.push_service_rx(chunk).unwrap();
    }
    bridge.push_service_rx(&reply(0, 0, &[])).unwrap();
    let json = bridge.displays().unwrap().json();
    assert_eq!(
        json,
        concat!(
            r#"{"total":2,"items":[{"id":8,"type":14,"name":"eDP-1","connected":true,"crtc":7,"#,
            r#""current":[1920,1080,59940,0],"mode_count":1,"modes":[[1920,1080,59940,1]]},"#,
            r#"{"id":11,"type":11,"name":"HDMI-A-2","connected":false,"crtc":0,"current":null,"mode_count":0,"modes":[]}]}"#
        )
    );
    assert!(bridge.push_service_rx(&message).is_err());
    assert_eq!(bridge.displays().unwrap().json(), json);

    let (mut old, seq) = query();
    old.push_service_rx(&reply(seq, 0, &[])).unwrap();
    assert_eq!(old.hello().unwrap().max_clients, 8);
    assert!(old.displays().is_none());
    assert!(old.push_service_rx(&message).is_err());
}

#[test]
fn unsolicited_or_invalid_reports_never_publish_partial_state() {
    for (offset, generation) in [(0, 1), (1, 0), (-1, 0)] {
        let (mut bridge, seq) = query();
        let msg = reply(seq.wrapping_add_signed(offset), generation, &snapshot());
        assert!(bridge.push_service_rx(&msg).is_err());
        assert!(!bridge.is_service_ready());
        assert!(bridge.displays().is_none());
    }
    for (offset, bad) in [
        (0, 1),
        (4, u32::MAX),
        (8, 0),
        (20, 4),
        (24, 0),
        (28, u32::MAX),
        (32, 0),
        (44, 4),
        (48, 65536),
        (52, 0),
        (304, 8),
    ] {
        let (mut bridge, seq) = query();
        let mut bytes = snapshot();
        put(&mut bytes, offset, &[bad]);
        assert!(bridge.push_service_rx(&reply(seq, 0, &bytes)).is_err());
        assert!(!bridge.is_service_ready());
        assert!(bridge.displays().is_none());
    }
    assert!(DisplayInventory::decode(&snapshot()[..2375]).is_err());
    let mut oversized = snapshot();
    oversized.push(0);
    assert!(DisplayInventory::decode(&oversized).is_err());
}

#[test]
fn counts_report_truncation_without_requesting_extra_memory() {
    let mut bytes = snapshot();
    put(&mut bytes, 4, &[100_000]);
    for i in 0..8 {
        let start = 8 + i * 296;
        put(&mut bytes, start, &[i as u32 + 1, 0, 0, 3, 7, 100_000]);
        for j in 0..16 {
            put(&mut bytes, start + 40 + j * 16, &[3840, 2160, 60000, 2]);
        }
    }
    let inventory = DisplayInventory::decode(&bytes).unwrap();
    assert_eq!(inventory.total, 100_000);
    assert_eq!(inventory.items.len(), 8);
    assert_eq!(inventory.clone(), inventory);
    for item in &inventory.items {
        assert_eq!(item.connected, None);
        assert_eq!(item.name(), "Unknown-0");
        assert_eq!(item.mode_count, 100_000);
        assert_eq!(item.modes.len(), 16);
        assert_eq!(item.modes[0].hz_rounded(), 60);
    }
    put(&mut bytes, 4, &[0]);
    assert_eq!(
        DisplayInventory::decode(&bytes).unwrap().json(),
        r#"{"total":0,"items":[]}"#
    );
}

#[test]
fn display_refresh_replaces_cached_inventory_and_rejects_duplicate_reply() {
    let (mut bridge, seq1) = query();
    // Initial reply reports HDMI-A-2 disconnected with 0 modes.
    bridge
        .push_service_rx(&reply(seq1, 0, &snapshot()))
        .unwrap();
    assert!(!bridge.has_pending_display_query());
    assert_eq!(bridge.displays().unwrap().items[1].connected, Some(false));
    assert_eq!(bridge.displays().unwrap().items[1].mode_count, 0);

    // Request a live refresh and verify a second HELLO(DSP1) frame is emitted.
    assert!(bridge.request_display_refresh().unwrap());
    assert!(bridge.has_pending_display_query());
    assert!(!bridge.request_display_refresh().unwrap());
    let mut decoder = FrameDecoder::new();
    decoder.push_bytes(&bridge.drain_service_tx(4096)).unwrap();
    let req2 = decoder.next_frame().unwrap().unwrap();
    assert_eq!(req2.header.opcode, Opcode::Hello);
    assert_eq!(req2.payload, b"DSP1");
    assert_ne!(req2.header.seq, seq1);

    // Updated reply reports HDMI-A-2 connected with 3840x2160@60Hz.
    let mut updated = snapshot();
    put(
        &mut updated,
        304,
        &[11, 11, 2, 1, 0, 1, 0, 0, 0, 0, 3840, 2160, 60000, 1],
    );
    let msg2 = reply(req2.header.seq, 0, &updated);
    bridge.push_service_rx(&msg2).unwrap();
    assert!(!bridge.has_pending_display_query());
    let hdmi = &bridge.displays().unwrap().items[1];
    assert_eq!(hdmi.connected, Some(true));
    assert_eq!(hdmi.mode_count, 1);
    assert_eq!(hdmi.modes[0].width, 3840);
    assert_eq!(hdmi.modes[0].height, 2160);
    assert_eq!(hdmi.modes[0].hz_rounded(), 60);

    // Replaying the consumed refresh reply is still rejected.
    assert!(bridge.push_service_rx(&msg2).is_err());
}

#[test]
fn append_json_into_preserves_enclosing_json_prefix() {
    let inventory = DisplayInventory::decode(&snapshot()).unwrap();
    let mut out = String::from(r#"{"running":true,"display_outputs":"#);
    inventory.append_json_into(&mut out);
    out.push_str(r#","display_clients":[]}"#);

    let expected = format!(
        r#"{{"running":true,"display_outputs":{},"display_clients":[]}}"#,
        inventory.json()
    );
    assert_eq!(out, expected);

    // write_json_into retains overwrite semantics for callers reusing a scratch buffer.
    inventory.write_json_into(&mut out);
    assert_eq!(out, inventory.json());
}
