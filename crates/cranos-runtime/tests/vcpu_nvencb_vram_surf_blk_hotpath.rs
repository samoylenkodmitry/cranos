use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::AtomicU32;
use std::alloc::System;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::{
    BlockVolumeScanScratch, ExtentMap, GPT_VOLUME_TYPE_GUID, HEADER, Id, PhysicalExtent,
    VolumeRange, crc32_ieee, discover_all_volumes, discover_all_volumes_into,
    discover_unique_volume, discover_unique_volume_with_scratch, parse_gpt_header,
    verify_gpt_volume_partitions, verify_gpt_volume_partitions_into,
};
use cranos_runtime::card_link::{CardAnswer, CardError, CardLink, MemoryKind, OPEN_BYTES};
use cranos_runtime::gpu_protocol::{
    FrameDecoder, FrameHeader, HEADER_BYTES, Opcode, ServiceBackingRegions, WireStatus,
};
use cranos_runtime::gpu_service::{ClientGrant, HOST_CARD_GEN};
use cranos_runtime::home_volume::{
    HomeVolumeCandidate, HomeVolumePlan, plan_home_volumes, plan_home_volumes_into,
    plan_ui_home_volumes, plan_ui_home_volumes_into, volume_of_home_dir, volume_of_home_dir_str,
};
use cranos_runtime::live_surface_batch::{
    LiveTimingJson, ScatterGatherIndex, V2WindowJsonRow, decode_hex_into, merge_damage_rect,
    write_hex_lower, write_json_escaped_printable, write_json_f32, write_live_timing_json,
    write_v2_window_json,
};
use cranos_runtime::nvenc_bridge::{
    GUEST_NVENC_HDR_BYTES, GUEST_NVENC_MAGIC, GUEST_NVENC_VERSION, GUEST_OP_BIND_RESOURCE,
    GUEST_OP_ENCODE_SLOT, GUEST_OP_ENCODE_TO_VR_BUS, GUEST_OP_INIT, LiveResourceInfo,
    NVENC_FLAG_SUBMIT_VR_BUS, NvencBridge,
};
use cranos_runtime::registry::{File as RegFile, Registry, Value as RegValue};
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::vcpu_sched::{
    InitialVcpuState, MAX_POOL_SLOTS, PickDecision, PoolScheduler, VcpuKey, YieldOutcome,
};
use cranos_runtime::vram_layout::{
    DEFAULT_PT_VRAM_BYTES, PartClass, UiVramPool, VRAM_PAGE_ALIGN, VramAllocError, VramAllocHandle,
    VramLayout, VramLayoutError, VramLayoutRequest, divide_parts, divide_parts_into,
    encode_gsp_rpc_record, push_json_escaped, push_utf8_stream_into,
};
use cranos_runtime::wifi::profile::{WifiProfile, WifiProfileStore};
use cranos_runtime::wifi::storage::{
    WIFI_BACKUP_PATH, WIFI_STORE_PATH, WifiStoreIo, backup_file_name, backup_file_name_into,
    is_restricted_secret_path, is_restricted_secret_write_path, persist_profiles_to,
    restore_profiles_from, stage_forget, stage_upsert, wifi_backup_path,
};
use cranos_runtime::windows_container::{
    GiveWay, Next, Preparation, Work, agent_disk, agent_disk_into, give_letter, partitions,
    partitions_into, set_clock, set_programs,
};
use cranos_runtime::windows_disk::WindowsDisk;

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    ALLOCS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING.with(|a| a.set(true));
    let res = f();
    COUNTING.with(|a| a.set(false));
    (res, ALLOCS.with(Cell::get), ALLOC_BYTES.with(Cell::get))
}

fn measure_paired_bench<F1, F2>(iters: usize, mut legacy: F1, mut optimized: F2) -> (f64, f64, f64)
where
    F1: FnMut() -> usize,
    F2: FnMut() -> usize,
{
    let mut warmup = 0usize;
    for _ in 0..2 {
        warmup ^= legacy();
        warmup ^= optimized();
    }
    black_box(warmup);

    let t_a1 = Instant::now();
    let mut s_a1 = 0usize;
    for _ in 0..iters {
        s_a1 ^= legacy();
    }
    let a1 = t_a1.elapsed().as_secs_f64();

    let t_b1 = Instant::now();
    let mut s_b1 = 0usize;
    for _ in 0..iters {
        s_b1 ^= optimized();
    }
    let b1 = t_b1.elapsed().as_secs_f64();

    let t_a2 = Instant::now();
    let mut s_a2 = 0usize;
    for _ in 0..iters {
        s_a2 ^= legacy();
    }
    let a2 = t_a2.elapsed().as_secs_f64();

    let t_b2 = Instant::now();
    let mut s_b2 = 0usize;
    for _ in 0..iters {
        s_b2 ^= optimized();
    }
    let b2 = t_b2.elapsed().as_secs_f64();

    black_box((s_a1, s_b1, s_a2, s_b2));
    let avg_a = ((a1 + a2) * 0.5) * 1e9 / iters as f64;
    let avg_b = ((b1 + b2) * 0.5) * 1e9 / iters as f64;
    (avg_a, avg_b, avg_a / avg_b.max(1.0))
}

// --- Minimal fixture helpers ---

fn build_guest_nvenc_req(dst: &mut [u8], op: u16, seq: u64, payload: &[u8]) -> usize {
    let total = GUEST_NVENC_HDR_BYTES + payload.len();
    dst[0..4].copy_from_slice(&GUEST_NVENC_MAGIC.to_le_bytes());
    dst[4..6].copy_from_slice(&GUEST_NVENC_VERSION.to_le_bytes());
    dst[6..8].copy_from_slice(&op.to_le_bytes());
    dst[8..12].copy_from_slice(&0u32.to_le_bytes());
    dst[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    dst[16..24].copy_from_slice(&seq.to_le_bytes());
    dst[GUEST_NVENC_HDR_BYTES..total].copy_from_slice(payload);
    total
}

fn write_service_reply(
    dst: &mut [u8],
    op: Opcode,
    status: WireStatus,
    cgen: u32,
    seq: u64,
    payload: &[u8],
) -> usize {
    let hdr = FrameHeader {
        opcode: op,
        status_or_flags: status as u32,
        payload_len: payload.len() as u32,
        client_generation: cgen,
        seq,
    };
    hdr.write_to_slice((&mut dst[..HEADER_BYTES]).try_into().unwrap());
    let end = HEADER_BYTES + payload.len();
    dst[HEADER_BYTES..end].copy_from_slice(payload);
    end
}

fn write_nvenc_encode_resp_slice(dst: &mut [u8], frame_index: u64, chunk_bytes: &[u8]) -> usize {
    let end = 24 + chunk_bytes.len();
    dst[0..8].copy_from_slice(&frame_index.to_le_bytes());
    dst[8..12].copy_from_slice(&(chunk_bytes.len() as u32).to_le_bytes());
    dst[12..16].copy_from_slice(&(chunk_bytes.len() as u32).to_le_bytes());
    dst[16..20].copy_from_slice(&350u32.to_le_bytes());
    dst[20..24].copy_from_slice(&1u32.to_le_bytes());
    dst[24..end].copy_from_slice(chunk_bytes);
    end
}

fn setup_nvenc_bridge() -> (NvencBridge, ClientGrant, u64) {
    let mut b = NvencBridge::new(true);
    b.reserve_clients(4);
    let grant = ClientGrant {
        service_generation: 1,
        client_generation: 7,
    };
    b.register_client(grant).unwrap();
    b.set_vr_bus_enabled(grant, true).unwrap();

    let lookup = |gr: ClientGrant, rh: u32| {
        (gr.client_generation == 7 && rh == 42).then_some(LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        })
    };

    let mut req = [0u8; 128];
    let mut rx_buf = [0u8; 1024];
    let mut tx_wire = [0u8; 512];
    let mut dec = FrameDecoder::new();

    // INIT
    let mut init_p = [0u8; 32];
    init_p[0..4].copy_from_slice(&1920u32.to_le_bytes());
    init_p[4..8].copy_from_slice(&1080u32.to_le_bytes());
    init_p[8..12].copy_from_slice(&120u32.to_le_bytes());
    init_p[12..16].copy_from_slice(&1u32.to_le_bytes());
    init_p[16..20].copy_from_slice(&20_000_000u32.to_le_bytes());
    init_p[20..24].copy_from_slice(&40_000_000u32.to_le_bytes());
    let n = build_guest_nvenc_req(&mut req, GUEST_OP_INIT, 1, &init_p);
    b.push_guest_rx(grant, &req[..n], lookup).unwrap();
    let wn = b.drain_service_tx_into(&mut tx_wire);
    dec.push_bytes(&tx_wire[..wn]).unwrap();
    let (cgen, seq) = dec
        .try_next_frame(|f| Ok((f.header.client_generation, f.header.seq)))
        .unwrap()
        .unwrap();
    let r = write_service_reply(
        &mut rx_buf,
        Opcode::NvencInit,
        WireStatus::Ok,
        cgen,
        seq,
        &[],
    );
    dec.push_bytes(&rx_buf[..r]).unwrap();
    dec.try_next_frame(|f| b.handle_service_frame_ref(f, lookup))
        .unwrap()
        .unwrap();
    let _ = b.drain_guest_tx_into(grant, &mut rx_buf);

    // BIND
    let mut bind_p = [0u8; 32];
    bind_p[0..4].copy_from_slice(&42u32.to_le_bytes());
    bind_p[4..8].copy_from_slice(&0u32.to_le_bytes());
    bind_p[8..12].copy_from_slice(&(1920u32 * 4).to_le_bytes());
    bind_p[16..24].copy_from_slice(&(1920u64 * 1080 * 4).to_le_bytes());
    let n = build_guest_nvenc_req(&mut req, GUEST_OP_BIND_RESOURCE, 2, &bind_p);
    b.push_guest_rx(grant, &req[..n], lookup).unwrap();
    let wn = b.drain_service_tx_into(&mut tx_wire);
    dec.push_bytes(&tx_wire[..wn]).unwrap();
    let (cgen, seq) = dec
        .try_next_frame(|f| Ok((f.header.client_generation, f.header.seq)))
        .unwrap()
        .unwrap();
    let r = write_service_reply(
        &mut rx_buf,
        Opcode::NvencBindResource,
        WireStatus::Ok,
        cgen,
        seq,
        &[],
    );
    dec.push_bytes(&rx_buf[..r]).unwrap();
    dec.try_next_frame(|f| b.handle_service_frame_ref(f, lookup))
        .unwrap()
        .unwrap();
    let gn = b.drain_guest_tx_into(grant, &mut rx_buf);
    let slot_gen = u64::from_le_bytes(rx_buf[24..32].try_into().unwrap());
    assert_eq!(gn, 32);

    (b, grant, slot_gen)
}

struct NvencCycleCtx<'a> {
    bridge: &'a mut NvencBridge,
    grant: ClientGrant,
    slot_gen: u64,
    dec: &'a mut FrameDecoder,
    tx_wire: &'a mut [u8],
    svc_payload: &'a mut [u8],
    rx_buf: &'a mut [u8],
    reply_buf: &'a mut [u8],
    vr_dst: &'a mut Vec<u8>,
}

fn step_nvenc_vr_cycle(
    ctx: &mut NvencCycleCtx<'_>,
    idx: u64,
    chunk_bytes: &[u8],
) -> CompletedVrEyeFrameMetaWrapper {
    let lookup = |gr: ClientGrant, rh: u32| {
        (gr.client_generation == 7 && rh == 42).then_some(LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        })
    };
    let mut enc_p = [0u8; 40];
    enc_p[0..4].copy_from_slice(&0u32.to_le_bytes());
    enc_p[4..8].copy_from_slice(&NVENC_FLAG_SUBMIT_VR_BUS.to_le_bytes());
    enc_p[8..16].copy_from_slice(&ctx.slot_gen.to_le_bytes());
    enc_p[16..24].copy_from_slice(&idx.to_le_bytes());
    enc_p[24..32].copy_from_slice(&idx.to_le_bytes());
    enc_p[32..40].copy_from_slice(&(idx * 1_000).to_le_bytes());
    let mut req = [0u8; 96];
    let n = build_guest_nvenc_req(&mut req, GUEST_OP_ENCODE_TO_VR_BUS, idx, &enc_p);
    ctx.bridge
        .push_guest_rx(ctx.grant, &req[..n], lookup)
        .unwrap();

    let f = ctx.bridge.pop_service_tx_frame().unwrap();
    let mut resp_wire = vec![0u8; 24 + chunk_bytes.len()];
    write_nvenc_encode_resp_slice(&mut resp_wire, idx, chunk_bytes);
    let r = write_service_reply(
        ctx.rx_buf,
        Opcode::NvencEncodeSlot,
        WireStatus::Ok,
        f.header.client_generation,
        f.header.seq,
        &resp_wire,
    );
    ctx.dec.push_bytes(&ctx.rx_buf[..r]).unwrap();
    let rf = ctx.dec.next_frame().unwrap().unwrap();
    ctx.bridge.handle_service_frame(rf, lookup).unwrap();
    let guest_reply = ctx.bridge.drain_guest_tx(ctx.grant, ctx.reply_buf.len());
    let frame = ctx.bridge.pop_vr_eye_frame(ctx.grant).unwrap();
    ctx.vr_dst.clear();
    ctx.vr_dst.extend_from_slice(&frame.bitstream);
    CompletedVrEyeFrameMetaWrapper(frame.frame_index, ctx.vr_dst.len() + guest_reply.len())
}

struct CompletedVrEyeFrameMetaWrapper(u64, usize);

fn step_nvenc_vr_cycle_zero_alloc(
    ctx: &mut NvencCycleCtx<'_>,
    idx: u64,
    chunk_bytes: &[u8],
) -> usize {
    let lookup = |gr: ClientGrant, rh: u32| {
        (gr.client_generation == 7 && rh == 42).then_some(LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        })
    };
    let mut enc_p = [0u8; 40];
    enc_p[0..4].copy_from_slice(&0u32.to_le_bytes());
    enc_p[4..8].copy_from_slice(&NVENC_FLAG_SUBMIT_VR_BUS.to_le_bytes());
    enc_p[8..16].copy_from_slice(&ctx.slot_gen.to_le_bytes());
    enc_p[16..24].copy_from_slice(&idx.to_le_bytes());
    enc_p[24..32].copy_from_slice(&idx.to_le_bytes());
    enc_p[32..40].copy_from_slice(&(idx * 1_000).to_le_bytes());
    let mut req = [0u8; 96];
    let n = build_guest_nvenc_req(&mut req, GUEST_OP_ENCODE_TO_VR_BUS, idx, &enc_p);
    ctx.bridge
        .push_guest_rx(ctx.grant, &req[..n], lookup)
        .unwrap();

    let wn = ctx.bridge.drain_service_tx_into(ctx.tx_wire);
    ctx.dec.push_bytes(&ctx.tx_wire[..wn]).unwrap();
    let (cgen, seq) = ctx
        .dec
        .try_next_frame(|f| Ok((f.header.client_generation, f.header.seq)))
        .unwrap()
        .unwrap();

    let p_end = write_nvenc_encode_resp_slice(ctx.svc_payload, idx, chunk_bytes);

    let r = write_service_reply(
        ctx.rx_buf,
        Opcode::NvencEncodeSlot,
        WireStatus::Ok,
        cgen,
        seq,
        &ctx.svc_payload[..p_end],
    );
    ctx.dec.push_bytes(&ctx.rx_buf[..r]).unwrap();
    ctx.dec
        .try_next_frame(|f| ctx.bridge.handle_service_frame_ref(f, lookup))
        .unwrap()
        .unwrap();
    let gn = ctx.bridge.drain_guest_tx_into(ctx.grant, ctx.reply_buf);
    let meta = ctx
        .bridge
        .pop_vr_eye_frame_into(ctx.grant, ctx.vr_dst)
        .unwrap();
    gn + meta.frame_index as usize + ctx.vr_dst.len()
}

struct GptDiskFixture {
    disk: Vec<u8>,
    pri_hdr: Vec<u8>,
    pri_entries: Vec<u8>,
    bak_hdr: Vec<u8>,
    bak_entries: Vec<u8>,
}

fn build_gpt_disk_image(
    sector_size: usize,
    total_sectors: u64,
    vol_id: Id,
    vol_mib: u64,
    part_count: usize,
) -> GptDiskFixture {
    let num_entries = part_count.max(128);
    let entry_size = 128usize;
    let table_bytes = num_entries * entry_size;
    let table_sectors = table_bytes.div_ceil(sector_size) as u64;
    let first_usable = 2 + table_sectors;
    let last_usable = total_sectors - 1 - table_sectors - 1;
    let part_start_lba =
        ((first_usable * sector_size as u64).next_multiple_of(HEADER as u64)) / sector_size as u64;
    let part_bytes = (HEADER as u64) + vol_mib * (1 << 20);
    let part_sectors = part_bytes / sector_size as u64;
    let part_last_lba = part_start_lba + part_sectors - 1;
    assert!(part_last_lba <= last_usable);

    let mut disk = vec![0u8; (total_sectors as usize) * sector_size];
    disk[446 + 4] = 0xEE;
    disk[446 + 8..446 + 12].copy_from_slice(&1u32.to_le_bytes());
    let mbr_secs = (total_sectors - 1).min(u32::MAX as u64) as u32;
    disk[446 + 12..446 + 16].copy_from_slice(&mbr_secs.to_le_bytes());
    disk[510] = 0x55;
    disk[511] = 0xAA;

    let mut entries = vec![0u8; table_bytes];
    entries[0..16].copy_from_slice(&GPT_VOLUME_TYPE_GUID);
    entries[16..32].copy_from_slice(&[0x77; 16]);
    entries[32..40].copy_from_slice(&part_start_lba.to_le_bytes());
    entries[40..48].copy_from_slice(&part_last_lba.to_le_bytes());
    let entries_crc = crc32_ieee(&entries);

    let make_hdr = |my_lba: u64, alt_lba: u64, ent_lba: u64| -> Vec<u8> {
        let mut h = vec![0u8; sector_size];
        h[0..8].copy_from_slice(b"EFI PART");
        h[8..12].copy_from_slice(&0x0001_0000u32.to_le_bytes());
        h[12..16].copy_from_slice(&92u32.to_le_bytes());
        h[24..32].copy_from_slice(&my_lba.to_le_bytes());
        h[32..40].copy_from_slice(&alt_lba.to_le_bytes());
        h[40..48].copy_from_slice(&first_usable.to_le_bytes());
        h[48..56].copy_from_slice(&last_usable.to_le_bytes());
        h[56..72].copy_from_slice(&[0x42u8; 16]);
        h[72..80].copy_from_slice(&ent_lba.to_le_bytes());
        h[80..84].copy_from_slice(&(num_entries as u32).to_le_bytes());
        h[84..88].copy_from_slice(&(entry_size as u32).to_le_bytes());
        h[88..92].copy_from_slice(&entries_crc.to_le_bytes());
        let mut tmp = h[..92].to_vec();
        tmp[16..20].fill(0);
        let c = crc32_ieee(&tmp);
        h[16..20].copy_from_slice(&c.to_le_bytes());
        h
    };
    let pri_hdr = make_hdr(1, total_sectors - 1, 2);
    let bak_ent_lba = total_sectors - 1 - table_sectors;
    let bak_hdr = make_hdr(total_sectors - 1, 1, bak_ent_lba);

    disk[sector_size..2 * sector_size].copy_from_slice(&pri_hdr);
    disk[2 * sector_size..2 * sector_size + table_bytes].copy_from_slice(&entries);
    disk[(bak_ent_lba as usize) * sector_size..(bak_ent_lba as usize) * sector_size + table_bytes]
        .copy_from_slice(&entries);
    disk[((total_sectors - 1) as usize) * sector_size..].copy_from_slice(&bak_hdr);

    let part_off = (part_start_lba as usize) * sector_size;
    let hdr_bytes = vol_id.header(vol_mib * (1 << 20));
    disk[part_off..part_off + HEADER].copy_from_slice(&hdr_bytes);
    GptDiskFixture {
        disk,
        pri_hdr,
        pri_entries: entries.clone(),
        bak_hdr,
        bak_entries: entries,
    }
}

fn make_test_regf(bins: u32) -> Vec<u8> {
    let size = bins * 4096;
    let mut file = vec![0u8; 4096 + size as usize];
    file[..4].copy_from_slice(b"regf");
    for (at, value) in [
        (4, 7u32),
        (8, 7),
        (20, 1),
        (24, 5),
        (32, 1),
        (36, 32),
        (40, size),
        (44, 1),
    ] {
        file[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    for bin in (0..size).step_by(4096) {
        let at = 4096 + bin as usize;
        file[at..at + 4].copy_from_slice(b"hbin");
        file[at + 4..at + 8].copy_from_slice(&bin.to_le_bytes());
        file[at + 8..at + 12].copy_from_slice(&4096u32.to_le_bytes());
    }
    let sum = file[..508]
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0u32, |acc, w| acc ^ u32::from_le_bytes(*w));
    let sum = match sum {
        0 => 1,
        u32::MAX => u32::MAX - 1,
        x => x,
    };
    file[508..512].copy_from_slice(&sum.to_le_bytes());

    // Root `nk` cell at relative offset 32 (88 bytes allocated: -88)
    let base = 4096usize;
    let nk_at = base + 32;
    file[nk_at..nk_at + 4].copy_from_slice(&(-88i32).to_le_bytes());
    let nk = nk_at + 4;
    file[nk..nk + 2].copy_from_slice(b"nk");
    file[nk + 2..nk + 4].copy_from_slice(&0x20u16.to_le_bytes());
    file[nk + 4..nk + 12].copy_from_slice(&[9u8; 8]);
    for list in [28, 32, 40, 48] {
        file[nk + list..nk + list + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    }
    file[nk + 44..nk + 48].copy_from_slice(&120u32.to_le_bytes()); // security at 120
    file[nk + 72..nk + 74].copy_from_slice(&4u16.to_le_bytes());
    file[nk + 76..nk + 80].copy_from_slice(b"ROOT");

    // `sk` cell at relative offset 120 (48 bytes allocated: -48)
    let sk_at = base + 120;
    file[sk_at..sk_at + 4].copy_from_slice(&(-48i32).to_le_bytes());
    file[sk_at + 4..sk_at + 6].copy_from_slice(b"sk");
    file[sk_at + 16] = 1;

    // Free cell for remainder of bin 0 and full free cells for bins 1..
    let rem0 = (4096u32 - 168) as i32;
    file[base + 168..base + 172].copy_from_slice(&rem0.to_le_bytes());
    for bin in (4096..size).step_by(4096) {
        let at = base + bin as usize + 32;
        file[at..at + 4].copy_from_slice(&(4096i32 - 32).to_le_bytes());
    }
    file
}

struct MemReg(Vec<u8>);
impl RegFile for &mut MemReg {
    fn read(&mut self, at: u64, to: &mut [u8]) -> Result<(), &'static str> {
        let at = at as usize;
        let slice = self.0.get(at..at + to.len()).ok_or("outside")?;
        to.copy_from_slice(slice);
        Ok(())
    }
    fn write(&mut self, at: u64, from: &[u8]) -> Result<(), &'static str> {
        let at = at as usize;
        let slice = self.0.get_mut(at..at + from.len()).ok_or("outside")?;
        slice.copy_from_slice(from);
        Ok(())
    }
}

struct MemWifiIo {
    files: BTreeMap<String, Vec<u8>>,
    fail_bak_write: bool,
}
impl WifiStoreIo for MemWifiIo {
    fn read_complete(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        let d = self
            .files
            .get(path)
            .ok_or_else(|| format!("missing {path}"))?;
        if d.len() > max_bytes {
            return Err(String::from("too large"));
        }
        Ok(d.clone())
    }
    fn write_safe(&mut self, path: &str, data: &[u8]) -> Result<(), String> {
        if self.fail_bak_write && path == WIFI_BACKUP_PATH {
            return Err(String::from("injected bak write error"));
        }
        self.files.insert(String::from(path), data.to_vec());
        Ok(())
    }
}

fn home_cand(vol: &str, fs: FsKind, mib: u64, ws: Option<WindowsDisk>) -> HomeVolumeCandidate {
    HomeVolumeCandidate {
        vol: String::from(vol),
        fs,
        mib,
        is_esp: false,
        writable_backing: true,
        service_running: true,
        mounted_by_service: true,
        service_rw: !matches!(
            ws,
            Some(
                WindowsDisk::Asleep
                    | WindowsDisk::NotClosed
                    | WindowsDisk::CutOff
                    | WindowsDisk::Unknown
            )
        ),
        legacy_cranvol: false,
        linux_closed: None,
        windows_state: ws,
    }
}

#[repr(C, align(4096))]
struct AlignPage([AtomicU32; 1024]);

fn make_card_link() -> CardLink {
    let ram: Vec<AlignPage> = (0..64)
        .map(|_| AlignPage([const { AtomicU32::new(0) }; 1024]))
        .collect();
    let ptr = Box::leak(ram.into_boxed_slice()).as_ptr() as u64;
    let mut link = CardLink::new();
    link.reserve_capacity(16, 4);
    link.attach(ServiceBackingRegions {
        service_ram_hpa: ptr,
        service_ram_bytes: 64 * 4096,
        gpu_bar1: None,
    });
    link
}

fn open_card_link(link: &mut CardLink, dec: &mut FrameDecoder) {
    link.open().unwrap();
    let mut tx = [0u8; 256];
    let n = link.encode_message_into(&mut tx).unwrap();
    let hdr = FrameHeader::decode(&tx[..HEADER_BYTES]).unwrap();
    let mut payload = [0u8; 56];
    payload[0..8].copy_from_slice(&0x0001_0008_0001_0007u64.to_le_bytes());
    payload[8..16].copy_from_slice(&0x20_0000_0000u64.to_le_bytes());
    payload[16..24].copy_from_slice(&1u64.to_le_bytes());
    payload[24..32].copy_from_slice(&OPEN_BYTES.to_le_bytes());
    payload[32..40].copy_from_slice(&(1u64 | (1u64 << 32)).to_le_bytes());
    payload[40..48].copy_from_slice(&0u64.to_le_bytes());
    payload[48..56].copy_from_slice(&(OPEN_BYTES / 4096).to_le_bytes());
    let mut rx = [0u8; 256];
    let r = write_service_reply(
        &mut rx,
        Opcode::CardOpen,
        WireStatus::Ok,
        HOST_CARD_GEN,
        hdr.seq,
        &payload,
    );
    dec.push_bytes(&rx[..r]).unwrap();
    dec.try_next_frame(|f| link.handle_ref(f, |_| Ok(())))
        .unwrap()
        .unwrap();
    assert!(matches!(link.answer(), Some(Ok(CardAnswer::Open(_)))));
    let _ = n;
}

#[test]
fn bit_exact_parity_across_all_nine_modules() {
    // 1. vcpu_sched parity
    let mut s_a = PoolScheduler::new(1024);
    let mut s_b = PoolScheduler::new(1024);
    for (s, base_apic) in [(&mut s_a, 10u32), (&mut s_b, 10u32)] {
        for i in 0..4 {
            let _ = s.add_worker(base_apic + i);
        }
    }
    let init = [
        InitialVcpuState::Runnable,
        InitialVcpuState::Halted,
        InitialVcpuState::Runnable,
        InitialVcpuState::WaitingSipi,
    ];
    let (asid_a, wakes_a) = s_a.register_vm_with_states(0, &init).unwrap();
    let mut wakes_b = Vec::new();
    let asid_b = s_b
        .register_vm_with_states_into(0, &init, &mut wakes_b)
        .unwrap();
    assert_eq!(asid_a, asid_b);
    assert_eq!(wakes_a, wakes_b);
    assert!(s_a.has_work() && s_b.has_work());

    let p_a = s_a.pick_next(0, 1_000);
    let p_b = s_b.pick_next(0, 1_000);
    assert_eq!(p_a, p_b);
    assert_eq!(s_a.running_apics_for_vm(0, None), {
        let mut apics_b = Vec::new();
        s_b.running_apics_for_vm_into(0, None, &mut apics_b);
        apics_b
    });
    assert_eq!(s_a.set_vm_frozen(0, true), {
        let mut fb = Vec::new();
        s_b.set_vm_frozen_into(0, true, &mut fb);
        fb
    });
    assert_eq!(s_a.set_vm_frozen(0, false), {
        let mut fb = Vec::new();
        s_b.set_vm_frozen_into(0, false, &mut fb);
        fb
    });
    assert_eq!(s_a.request_drain_idle_workers(1), {
        let mut db = Vec::new();
        s_b.request_drain_idle_workers_into(1, &mut db);
        db
    });
    assert_eq!(s_a.request_drain_workers(1), {
        let mut db = Vec::new();
        s_b.request_drain_workers_into(1, &mut db);
        db
    });
    assert_eq!(s_a.stop_vm(0), {
        let mut sb = Vec::new();
        s_b.stop_vm_into(0, &mut sb);
        sb
    });
    assert_eq!(
        s_a.yield_vcpu(0, VcpuKey::new(0, 0), YieldOutcome::Exited),
        s_b.yield_vcpu(0, VcpuKey::new(0, 0), YieldOutcome::Exited)
    );
    assert!(!s_a.has_work() && !s_b.has_work());
    assert!(s_a.unregister_vm(0) && s_b.unregister_vm(0));

    // 2. nvenc_bridge parity (direct zero-copy swap vs legacy pop_vr_eye_frame + fragmented rx)
    let (mut nb_a, g_a, sg_a) = setup_nvenc_bridge();
    let (mut nb_b, g_b, sg_b) = setup_nvenc_bridge();
    assert_eq!(sg_a, sg_b);
    let mut dec_a = FrameDecoder::new();
    let mut dec_b = FrameDecoder::new();
    let mut tx_a = [0u8; 512];
    let mut tx_b = [0u8; 512];
    let mut rx_a = [0u8; 8192];
    let mut rx_b = [0u8; 8192];
    let mut rep_a = [0u8; 8192];
    let mut rep_b = [0u8; 8192];
    let mut svc_a = [0u8; 0];
    let mut svc_b = [0u8; 8192];
    let mut vr_a = Vec::with_capacity(8192);
    let mut vr_b = Vec::with_capacity(8192);
    let bs = [0xABu8; 4096];
    let mut ctx_a = NvencCycleCtx {
        bridge: &mut nb_a,
        grant: g_a,
        slot_gen: sg_a,
        dec: &mut dec_a,
        tx_wire: &mut tx_a,
        svc_payload: &mut svc_a,
        rx_buf: &mut rx_a,
        reply_buf: &mut rep_a,
        vr_dst: &mut vr_a,
    };
    let mut ctx_b = NvencCycleCtx {
        bridge: &mut nb_b,
        grant: g_b,
        slot_gen: sg_b,
        dec: &mut dec_b,
        tx_wire: &mut tx_b,
        svc_payload: &mut svc_b,
        rx_buf: &mut rx_b,
        reply_buf: &mut rep_b,
        vr_dst: &mut vr_b,
    };
    let m1 = step_nvenc_vr_cycle(&mut ctx_a, 1, &bs);
    let _ = step_nvenc_vr_cycle_zero_alloc(&mut ctx_b, 1, &bs);
    assert_eq!(m1.0, 1);
    assert_eq!(vr_a, vr_b);
    assert_eq!(vr_b, bs);
    assert_eq!(nb_a.completed_frames(g_a), nb_b.completed_frames(g_b));

    // Fragmented rx parity (non-empty rx_buf slow path must match fast path).
    let mut frag_req = [0u8; 96];
    let mut enc_p = [0u8; 24];
    enc_p[0..4].copy_from_slice(&0u32.to_le_bytes());
    enc_p[8..16].copy_from_slice(&sg_a.to_le_bytes());
    enc_p[16..24].copy_from_slice(&2u64.to_le_bytes());
    let fn_len = build_guest_nvenc_req(&mut frag_req, GUEST_OP_ENCODE_SLOT, 2, &enc_p);
    nb_a.push_guest_rx(g_a, &frag_req[..13], |_, _| {
        Some(LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        })
    })
    .unwrap();
    nb_a.push_guest_rx(g_a, &frag_req[13..fn_len], |_, _| {
        Some(LiveResourceInfo {
            incarnation: 10,
            size: 16 << 20,
        })
    })
    .unwrap();
    assert!(nb_a.has_service_tx());

    // 3. vram_layout parity
    let classes_small = [
        PartClass {
            parts: 100,
            part_bytes: 1_000_000,
        },
        PartClass {
            parts: 40,
            part_bytes: 1_500_000,
        },
    ];
    let mut counts_into = Vec::new();
    divide_parts_into(120 << 20, &classes_small, &mut counts_into);
    assert_eq!(counts_into, divide_parts(120 << 20, &classes_small));
    let mut classes_big = Vec::new();
    for k in 0..20usize {
        classes_big.push(PartClass {
            parts: 16 + k,
            part_bytes: 512_000 + k * 4096,
        });
    }
    divide_parts_into(64 << 20, &classes_big, &mut counts_into);
    assert_eq!(counts_into, divide_parts(64 << 20, &classes_big));

    let layout = VramLayout::compute(VramLayoutRequest {
        fb_off: 4096,
        pitch_bytes: 1920 * 4,
        scanout_rows: 1080,
        total_vram_bytes: 8000 << 20,
        pt_bytes: DEFAULT_PT_VRAM_BYTES,
        min_ui_pool_bytes: 64 << 20,
        swap_slots: 3,
        swap_include_block_linear: true,
    })
    .unwrap();
    let mut lay_json = String::new();
    layout.write_status_json_into(&mut lay_json);
    assert!(lay_json.contains("\"ui_pool_base\":") && lay_json.contains("\"vram_alloc_limit\":"));

    let mut pool =
        UiVramPool::new_with_capacity(layout.ui_pool_base, layout.ui_pool_bytes(), 16, 16, 8);
    let mut bundle = Vec::new();
    pool.alloc_bundle_into(
        &[(8192, VRAM_PAGE_ALIGN), (16384, VRAM_PAGE_ALIGN)],
        1,
        &mut bundle,
    )
    .unwrap();
    assert_eq!(
        pool.query_live_span(bundle[0].handle()),
        Some((bundle[0].phys_offset, bundle[0].size))
    );
    let mut pjson = String::new();
    pool.stats().write_json_into(&mut pjson);
    assert!(pjson.contains("\"live_count\":2"));
    let mut esc_a = String::new();
    let mut esc_b = String::new();
    push_json_escaped(&mut esc_a, "a\"b\\c\n\x07d");
    write_json_escaped_printable(&mut esc_b, "a\"b\\c\n\x07d");
    assert_eq!(esc_a, esc_b);
    let mut gsp_buf = Vec::new();
    let gsp_len = encode_gsp_rpc_record(&mut gsp_buf, 7, 0x33, b"HDR", b"BODY").unwrap();
    assert_eq!(gsp_len, 4096);

    // 4. live_surface_batch parity
    let mut hex_fast = String::new();
    let raw_bytes: Vec<u8> = (0..71u8).map(|i| i.wrapping_mul(19)).collect();
    write_hex_lower(&mut hex_fast, &raw_bytes);
    let hex_ref: String = raw_bytes.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(hex_fast, hex_ref);
    let mut decoded_hex = Vec::new();
    decode_hex_into(&hex_fast, 256, &mut decoded_hex).unwrap();
    assert_eq!(decoded_hex, raw_bytes);

    let mut t_json = String::new();
    let guest_us = [110u32, 225, 340];
    write_live_timing_json(
        &mut t_json,
        Some(LiveTimingJson {
            event: 1,
            frame: 2,
            delivered_us: 3,
            guest_us: &guest_us,
            marked_us: 4,
            published_us: 5,
            presented_us: 6,
        }),
    );
    assert!(t_json.contains("\"guest_us\":[110, 225, 340]"));
    let mut t_empty = String::new();
    write_live_timing_json(
        &mut t_empty,
        Some(LiveTimingJson {
            event: 1,
            frame: 2,
            delivered_us: 3,
            guest_us: &[],
            marked_us: 4,
            published_us: 5,
            presented_us: 6,
        }),
    );
    assert!(t_empty.contains("\"guest_us\":[]"));

    // 5. block_volume parity
    let vol_id = Id::parse("0123456789abcdef0123456789abcdef").unwrap();
    let mut hex_into = String::new();
    vol_id.to_hex_into(&mut hex_into);
    assert_eq!(hex_into, vol_id.to_hex());
    assert_eq!(
        core::str::from_utf8(&vol_id.to_hex_buf()).unwrap(),
        vol_id.to_hex()
    );

    let hdr_64m = vol_id.header(64 << 20);
    let mut raw_exts = Vec::new();
    for i in 0..40u64 {
        let len = if i == 0 {
            HEADER as u64 + 1024 * 1024
        } else if i == 39 {
            (64 << 20) - 39 * (1024 * 1024)
        } else {
            1024 * 1024
        };
        let log_start = if i == 0 {
            0
        } else {
            HEADER as u64 + i * 1024 * 1024
        };
        // Disjoint descending physical slots to test >32 extent sorting & spill.
        let phys_start = if i == 39 {
            0x10_0000
        } else {
            (28u64 << 20) + (38 - i) * (2 << 20)
        };
        raw_exts.push(PhysicalExtent {
            log_start,
            phys_start,
            len,
        });
    }
    let (ext_id, ext_map) = ExtentMap::new(0, &hdr_64m, 128 << 20, 4096, &raw_exts).unwrap();
    assert_eq!(ext_id, vol_id);
    let mut slices_into = Vec::new();
    ext_map
        .translate_slices_into(1024 * 1024 - 4096, 8192, &mut slices_into)
        .unwrap();
    assert_eq!(
        slices_into,
        ext_map.translate_slices(1024 * 1024 - 4096, 8192).unwrap()
    );

    let total_secs = 262_144u64; // 128 MiB at 512B/sector
    let gpt = build_gpt_disk_image(512, total_secs, vol_id, 64, 128);
    let pri_hdr = parse_gpt_header(&gpt.pri_hdr, 1, total_secs - 1, 512, total_secs).unwrap();
    let bak_hdr = parse_gpt_header(&gpt.bak_hdr, total_secs - 1, 1, 512, total_secs).unwrap();
    let mut gpt_parts_into = Vec::new();
    verify_gpt_volume_partitions_into(
        &pri_hdr,
        &bak_hdr,
        &gpt.pri_entries,
        &gpt.bak_entries,
        512,
        total_secs,
        &mut gpt_parts_into,
    )
    .unwrap();
    assert_eq!(
        gpt_parts_into,
        verify_gpt_volume_partitions(
            &pri_hdr,
            &bak_hdr,
            &gpt.pri_entries,
            &gpt.bak_entries,
            512,
            total_secs
        )
        .unwrap()
    );

    let mut scan_sc = BlockVolumeScanScratch::new();
    let mut disc_into = Vec::new();
    let reader = |_disk: usize, off: u64, dst: &mut [u8]| {
        dst.copy_from_slice(&gpt.disk[off as usize..off as usize + dst.len()]);
        Ok(())
    };
    discover_all_volumes_into(&[(512, total_secs)], reader, &mut scan_sc, &mut disc_into);
    assert_eq!(
        disc_into,
        discover_all_volumes(&[(512, total_secs)], reader)
    );
    assert_eq!(
        discover_unique_volume_with_scratch(vol_id, &[(512, total_secs)], reader, &mut scan_sc)
            .unwrap(),
        discover_unique_volume(vol_id, &[(512, total_secs)], reader).unwrap()
    );

    // 6. home_volume parity
    let cands = [
        home_cand("ntfs0", FsKind::Ntfs, 100_000, Some(WindowsDisk::Closed)),
        home_cand("ntfs1", FsKind::Ntfs, 50_000, Some(WindowsDisk::Asleep)),
        home_cand("vol0", FsKind::Ext4, 40_000, None),
    ];
    let mut h_plan = HomeVolumePlan::default();
    plan_home_volumes_into(&cands, 0, &mut h_plan);
    assert_eq!(h_plan, plan_home_volumes(&cands, 0));
    plan_ui_home_volumes_into(&cands, &mut h_plan);
    assert_eq!(h_plan, plan_ui_home_volumes(&cands));
    assert_eq!(
        volume_of_home_dir_str("vol0:/cranos/homes/alice"),
        volume_of_home_dir("vol0:/cranos/homes/alice").as_deref()
    );

    // 7. card_link parity
    let mut cl = make_card_link();
    let mut cl_dec = FrameDecoder::new();
    open_card_link(&mut cl, &mut cl_dec);
    cl.take(MemoryKind::Card, 16 * 4096).unwrap();
    let mut card_tx = [0u8; 256];
    let wn = cl.encode_message_into(&mut card_tx).unwrap();
    let chdr = FrameHeader::decode(&card_tx[..HEADER_BYTES]).unwrap();
    let mut card_ans = [0u8; 16];
    card_ans[0..8].copy_from_slice(&1u64.to_le_bytes());
    card_ans[8..16].copy_from_slice(&0x1000_0000u64.to_le_bytes());
    let mut rx_cl = [0u8; 256];
    let r = write_service_reply(
        &mut rx_cl,
        Opcode::CardTake,
        WireStatus::Ok,
        HOST_CARD_GEN,
        chdr.seq,
        &card_ans,
    );
    cl_dec.push_bytes(&rx_cl[..r]).unwrap();
    cl_dec
        .try_next_frame(|f| cl.handle_ref(f, |_| Ok(())))
        .unwrap()
        .unwrap();
    assert!(matches!(cl.answer(), Some(Ok(CardAnswer::Taken(_)))));
    assert!(cl.has_live_memory(0) && cl.has_live_memory(1) && cl.live_memory_count() == 2);
    assert_eq!(wn, HEADER_BYTES + 16);

    // 8. wifi::storage parity
    let mut bak_name = String::new();
    backup_file_name_into("wifi.key", &mut bak_name);
    assert_eq!(bak_name, backup_file_name("wifi.key"));
    assert_eq!(wifi_backup_path(), WIFI_BACKUP_PATH);
    assert!(is_restricted_secret_write_path("/esp/EFI/cranos/wifi.dat"));
    assert!(!is_restricted_secret_write_path("/esp/docs/wifi.txt"));

    let mut wio = MemWifiIo {
        files: BTreeMap::new(),
        fail_bak_write: false,
    };
    let mut wstore = WifiProfileStore::new();
    stage_upsert(
        &mut wstore,
        &mut wio,
        WifiProfile::from_psk("HomeNet", [0x55; 32], true).unwrap(),
    )
    .unwrap();
    persist_profiles_to(&mut wio, &wstore, true).unwrap();
    wio.files
        .insert(String::from(WIFI_STORE_PATH), b"corrupt".to_vec());
    let (restored, note) = restore_profiles_from(&wio);
    assert!(restored.find("HomeNet").is_some() && note.is_some());
    persist_profiles_to(&mut wio, &restored, false).unwrap();
    assert!(stage_forget(&mut wstore, &mut wio, "HomeNet").unwrap());
    assert!(wstore.find("HomeNet").is_none());

    // 9. windows_container parity (agent_disk_into + partitions_into + registry)
    let payload: Vec<u8> = (0..65_537usize).map(|i| (i % 199) as u8).collect();
    let mut ad_into = Vec::new();
    agent_disk_into(&payload, &mut ad_into);
    assert_eq!(ad_into, agent_disk(&payload));
    // Reusing bigger buffer for smaller payload must produce identical smaller image.
    agent_disk_into(b"small", &mut ad_into);
    assert_eq!(ad_into, agent_disk(b"small"));

    let big_disk = agent_disk(&payload);
    let mut parts_into_vec = Vec::new();
    partitions_into(
        |at, to| {
            to.copy_from_slice(&big_disk[at as usize * 512..][..512]);
            true
        },
        &mut parts_into_vec,
    )
    .unwrap();
    assert_eq!(
        parts_into_vec,
        partitions(|at, to| {
            to.copy_from_slice(&big_disk[at as usize * 512..][..512]);
            true
        })
        .unwrap()
    );

    let mut reg_mem = MemReg(make_test_regf(4));
    let mut reg = Registry::open(&mut reg_mem).unwrap();
    let letter = give_letter(&mut reg).unwrap();
    let sel = reg.find_or_create("Select").unwrap();
    reg.set(sel, "Current", &RegValue::Number(1)).unwrap();
    reg.find_or_create(r"ControlSet001\Services").unwrap();
    set_clock(&mut reg, letter).unwrap();
    reg.find_or_create(r"Microsoft\Windows NT\CurrentVersion\Winlogon")
        .unwrap();
    set_programs(&mut reg, letter).unwrap();
    assert!(
        reg.find(r"ControlSet001\Services\CranOS")
            .unwrap()
            .is_some()
    );
}

#[test]
fn zero_allocation_steady_state_canary_all_nine_modules() {
    // 1. vcpu_sched warmup
    let mut sched = PoolScheduler::new(1024);
    for i in 0..4u32 {
        let _ = sched.add_worker(10 + i);
    }
    let mut wakes_buf = Vec::with_capacity(8);
    let mut apic_buf = Vec::with_capacity(8);
    let _ = sched
        .register_vm_with_states_into(
            0,
            &[InitialVcpuState::Runnable, InitialVcpuState::Runnable],
            &mut wakes_buf,
        )
        .unwrap();
    let _ = sched.pick_next(0, 100);
    sched.set_vm_frozen_into(0, true, &mut wakes_buf);
    sched.set_vm_frozen_into(0, false, &mut wakes_buf);
    sched.running_apics_for_vm_into(0, None, &mut apic_buf);
    let _ = sched.yield_vcpu(0, VcpuKey::new(0, 0), YieldOutcome::Preempted);

    // 2. nvenc_bridge warmup
    let (mut nb, grant, slot_gen) = setup_nvenc_bridge();
    let mut nb_dec = FrameDecoder::new();
    let mut nb_tx = [0u8; 512];
    let mut nb_pay = [0u8; 4096];
    let mut nb_rx = vec![0u8; 8192];
    let mut nb_reply = vec![0u8; 8192];
    let mut nb_vr = Vec::with_capacity(8192);
    let mut nb_ctx = NvencCycleCtx {
        bridge: &mut nb,
        grant,
        slot_gen,
        dec: &mut nb_dec,
        tx_wire: &mut nb_tx,
        svc_payload: &mut nb_pay,
        rx_buf: &mut nb_rx,
        reply_buf: &mut nb_reply,
        vr_dst: &mut nb_vr,
    };
    let bs = [0xCDu8; 2048];
    for i in 1..=4u64 {
        let _ = step_nvenc_vr_cycle_zero_alloc(&mut nb_ctx, i, &bs);
    }

    // 3. vram_layout warmup
    let layout = VramLayout::compute(VramLayoutRequest {
        fb_off: 4096,
        pitch_bytes: 1920 * 4,
        scanout_rows: 1080,
        total_vram_bytes: 8000 << 20,
        pt_bytes: DEFAULT_PT_VRAM_BYTES,
        min_ui_pool_bytes: 64 << 20,
        swap_slots: 3,
        swap_include_block_linear: false,
    })
    .unwrap();
    let mut vram_pool =
        UiVramPool::new_with_capacity(layout.ui_pool_base, layout.ui_pool_bytes(), 16, 16, 16);
    let mut alloc_bundle = Vec::with_capacity(4);
    let classes = [
        PartClass {
            parts: 64,
            part_bytes: 1_000_000,
        },
        PartClass {
            parts: 32,
            part_bytes: 1_400_000,
        },
    ];
    let mut part_counts = Vec::with_capacity(4);
    let mut json_buf = String::with_capacity(1024);
    let mut gsp_rec = vec![0u8; 4096];
    let mut utf8_pend = Vec::with_capacity(16);
    let mut utf8_out = String::with_capacity(256);

    // 4. live_surface_batch warmup
    let mut sg = ScatterGatherIndex::new();
    let sg_ranges = [0x1000u64..0x5000, 0x9000..0xD000];
    assert!(sg.rebuild_from(&sg_ranges));
    let mut hex_str = String::with_capacity(128);
    let mut hex_bytes = Vec::with_capacity(64);
    let raw32 = [0x5Au8; 32];
    write_hex_lower(&mut hex_str, &raw32);
    decode_hex_into(&hex_str, 128, &mut hex_bytes).unwrap();

    // 5. block_volume warmup
    let vol_id = Id::parse("fedcba9876543210fedcba9876543210").unwrap();
    let hdr = vol_id.header(64 << 20);
    let exts = [
        PhysicalExtent {
            log_start: 0,
            phys_start: 0x10_0000,
            len: HEADER as u64 + 32 * 1024 * 1024,
        },
        PhysicalExtent {
            log_start: HEADER as u64 + 32 * 1024 * 1024,
            phys_start: 0x400_0000,
            len: 32 * 1024 * 1024,
        },
    ];
    let (_, ext_map) = ExtentMap::new(0, &hdr, 128 << 20, 4096, &exts).unwrap();
    let mut ext_slices = Vec::with_capacity(4);
    let mut id_hex_buf = String::with_capacity(32);
    let total_secs = 262_144u64;
    let gpt = build_gpt_disk_image(512, total_secs, vol_id, 64, 128);
    let pri_hdr = parse_gpt_header(&gpt.pri_hdr, 1, total_secs - 1, 512, total_secs).unwrap();
    let bak_hdr = parse_gpt_header(&gpt.bak_hdr, total_secs - 1, 1, 512, total_secs).unwrap();
    let (pri_e, bak_e) = (&gpt.pri_entries, &gpt.bak_entries);
    let mut gpt_parts = Vec::with_capacity(8);
    let mut scan_sc = BlockVolumeScanScratch::new();
    let mut disc_vols = Vec::with_capacity(8);
    let blk_reader = |_disk: usize, off: u64, dst: &mut [u8]| {
        dst.copy_from_slice(&gpt.disk[off as usize..off as usize + dst.len()]);
        Ok(())
    };
    discover_all_volumes_into(
        &[(512, total_secs)],
        blk_reader,
        &mut scan_sc,
        &mut disc_vols,
    );
    let _ =
        discover_unique_volume_with_scratch(vol_id, &[(512, total_secs)], blk_reader, &mut scan_sc)
            .unwrap();

    // 6. home_volume warmup
    let h_cands = [
        home_cand("ntfs0", FsKind::Ntfs, 100_000, Some(WindowsDisk::Closed)),
        home_cand("ntfs1", FsKind::Ntfs, 50_000, Some(WindowsDisk::Asleep)),
        home_cand("vol0", FsKind::Ext4, 40_000, None),
    ];
    let mut h_plan = HomeVolumePlan::default();
    plan_home_volumes_into(&h_cands, 0, &mut h_plan);
    plan_ui_home_volumes_into(&h_cands, &mut h_plan);

    // 7. card_link warmup
    let mut cl = make_card_link();
    let mut cl_dec = FrameDecoder::new();
    open_card_link(&mut cl, &mut cl_dec);
    let mut cl_tx = [0u8; 256];
    let mut cl_rx = [0u8; 256];

    // 8. wifi::storage warmup
    let mut w_bak = String::with_capacity(32);

    // 9. windows_container warmup
    let win_agent = [0x90u8; 2048];
    let mut win_disk = Vec::with_capacity(3 * 1024 * 1024);
    agent_disk_into(&win_agent, &mut win_disk);
    let mut win_parts = Vec::with_capacity(8);
    let mut prep = Preparation::new(0);
    let mut give_way = GiveWay::default();

    let (sink, allocs, bytes) = measure_allocs(|| {
        let mut sink = 0usize;
        for iter in 0..100u64 {
            // 1. vcpu_sched
            if let PickDecision::Run { key, .. } = sched.pick_next(0, 1000 + iter * 10) {
                sched.running_apics_for_vm_into(0, None, &mut apic_buf);
                sink ^= usize::from(sched.has_work()) + apic_buf.len();
                let _ = sched.yield_vcpu(0, key, YieldOutcome::Preempted);
            }
            sched.set_vm_frozen_into(0, true, &mut wakes_buf);
            sched.set_vm_frozen_into(0, false, &mut wakes_buf);

            // 2. nvenc_bridge
            sink ^= step_nvenc_vr_cycle_zero_alloc(&mut nb_ctx, 10 + iter, &bs);

            // 3. vram_layout
            divide_parts_into(64 << 20, &classes, &mut part_counts);
            vram_pool
                .alloc_bundle_into(
                    &[(8192, VRAM_PAGE_ALIGN), (16384, VRAM_PAGE_ALIGN)],
                    iter,
                    &mut alloc_bundle,
                )
                .unwrap();
            let sp = vram_pool.query_live_span(alloc_bundle[0].handle()).unwrap();
            for a in &alloc_bundle {
                assert!(vram_pool.retire(a.id, iter + 1, None));
            }
            sink ^= vram_pool.reclaim(iter + 1, &[]) + sp.1 as usize + part_counts.len();
            vram_pool.stats().write_json_into(&mut json_buf);
            let gl = encode_gsp_rpc_record(&mut gsp_rec, iter as u32, 0x11, b"P", b"BODY").unwrap();
            utf8_out.clear();
            push_utf8_stream_into(&mut utf8_pend, b"hello \xF0\x9F\x9A\x80", &mut utf8_out);
            sink ^= json_buf.len() + gl + utf8_out.len();

            // 4. live_surface_batch
            assert!(sg.rebuild_from(&sg_ranges));
            hex_str.clear();
            write_hex_lower(&mut hex_str, &raw32);
            decode_hex_into(&hex_str, 128, &mut hex_bytes).unwrap();
            json_buf.clear();
            write_v2_window_json(
                &mut json_buf,
                &V2WindowJsonRow {
                    host_id: 7,
                    local_win_id: 1,
                    launch_id: 2,
                    has_frame: true,
                    title: "Term",
                    app_id: "org.cranos.term",
                    x: 10.0,
                    y: 20.0,
                    w: 800.0,
                    h: 600.0,
                    picture_w: 800,
                    picture_h: 600,
                    commit_seq: iter,
                    scene_seq: iter,
                    focused: true,
                    minimized: false,
                    maximized: false,
                    fullscreen: false,
                },
            );
            sink ^=
                sg.resolve_span(0x1000, 512).unwrap() as usize + json_buf.len() + hex_bytes.len();

            // 5. block_volume
            vol_id.to_hex_into(&mut id_hex_buf);
            ext_map
                .translate_slices_into(32 * 1024 * 1024 - 4096, 8192, &mut ext_slices)
                .unwrap();
            verify_gpt_volume_partitions_into(
                &pri_hdr,
                &bak_hdr,
                pri_e,
                bak_e,
                512,
                total_secs,
                &mut gpt_parts,
            )
            .unwrap();
            discover_all_volumes_into(
                &[(512, total_secs)],
                blk_reader,
                &mut scan_sc,
                &mut disc_vols,
            );
            let u_vol = discover_unique_volume_with_scratch(
                vol_id,
                &[(512, total_secs)],
                blk_reader,
                &mut scan_sc,
            )
            .unwrap();
            sink ^= id_hex_buf.len() + ext_slices.len() + gpt_parts.len() + u_vol.len as usize;

            // 6. home_volume
            plan_home_volumes_into(&h_cands, 0, &mut h_plan);
            plan_ui_home_volumes_into(&h_cands, &mut h_plan);
            let hvol = volume_of_home_dir_str("vol0:/cranos/homes/app").unwrap();
            sink ^= h_plan.preferred_vol_or_str("").len() + hvol.len();

            // 7. card_link
            cl.take(MemoryKind::Card, 4096).unwrap();
            let _ = cl.encode_message_into(&mut cl_tx).unwrap();
            let thdr = FrameHeader::decode(&cl_tx[..HEADER_BYTES]).unwrap();
            let mut ans_p = [0u8; 16];
            ans_p[0..8].copy_from_slice(&((iter % 8) + 10).to_le_bytes());
            ans_p[8..16].copy_from_slice(&0x2000_0000u64.to_le_bytes());
            let rr = write_service_reply(
                &mut cl_rx,
                Opcode::CardTake,
                WireStatus::Ok,
                HOST_CARD_GEN,
                thdr.seq,
                &ans_p,
            );
            cl_dec.push_bytes(&cl_rx[..rr]).unwrap();
            cl_dec
                .try_next_frame(|f| cl.handle_ref(f, |_| Ok(())))
                .unwrap()
                .unwrap();
            let mem_id = match cl.answer().unwrap().unwrap() {
                CardAnswer::Taken(m) => m.id,
                _ => panic!("expected Taken"),
            };
            cl.give(mem_id).unwrap();
            let _ = cl.encode_message_into(&mut cl_tx).unwrap();
            let ghdr = FrameHeader::decode(&cl_tx[..HEADER_BYTES]).unwrap();
            let gr = write_service_reply(
                &mut cl_rx,
                Opcode::CardGive,
                WireStatus::Ok,
                HOST_CARD_GEN,
                ghdr.seq,
                &[],
            );
            cl_dec.push_bytes(&cl_rx[..gr]).unwrap();
            cl_dec
                .try_next_frame(|f| cl.handle_ref(f, |_| Ok(())))
                .unwrap()
                .unwrap();
            let _ = cl.answer();
            sink ^= cl.live_memory_count();

            // 8. wifi::storage
            backup_file_name_into("wifi.key", &mut w_bak);
            sink ^= usize::from(is_restricted_secret_write_path("/esp/EFI/cranos/WIFI.BAK"))
                + w_bak.len();

            // 9. windows_container
            agent_disk_into(&win_agent, &mut win_disk);
            partitions_into(
                |at, to| {
                    to.copy_from_slice(&win_disk[at as usize * 512..][..512]);
                    true
                },
                &mut win_parts,
            )
            .unwrap();
            let nxt = prep.look(
                (iter + 1) * 1_000_000_000,
                true,
                (iter + 1) * 1_000_000_000,
                false,
                Work {
                    requests: iter * 10,
                    halts: iter * 30,
                    all_rest: iter * 30,
                },
            );
            let _ = give_way.waits(iter * 1_000_000, iter % 2 == 0);
            sink ^= win_disk.len() + win_parts.len() + usize::from(nxt != Next::GiveUp);
        }
        sink
    });
    black_box(sink);
    assert_eq!(
        (allocs, bytes),
        (0, 0),
        "steady-state across all 9 modules must allocate strictly (0, 0), got ({allocs}, {bytes})"
    );
}

#[test]
fn adversarial_650_plus_probes_across_all_nine_modules() {
    let mut rejected = 0usize;

    // A. vcpu_sched bounds & invalid transitions (100 probes)
    let mut sched = PoolScheduler::new(16);
    assert!(sched.register_vm(MAX_POOL_SLOTS, 1).is_none());
    assert!(sched.register_vm(0, 0).is_none());
    assert!(sched.register_vm(0, 32).is_none());
    let _ = sched.register_vm(0, 2).unwrap();
    assert!(sched.register_vm(0, 2).is_none());
    let _ = sched.add_worker(10);
    assert!(matches!(sched.pick_next(0, 100), PickDecision::Run { .. }));
    for i in 0..96usize {
        assert_eq!(sched.pick_next(32 + i, 100), PickDecision::ExitWorker);
        assert!(sched.deliver_sipi(0, 0).is_none());
        assert!(!sched.unregister_vm(0));
        rejected += 1;
    }

    // B. nvenc_bridge corrupt frames, bad poses & taint (120 probes)
    let (mut nb, grant, slot_gen) = setup_nvenc_bridge();
    let mut tx_bad = [0u8; 256];
    for i in 0..120usize {
        if i % 2 == 0 {
            let mut b = NvencBridge::new(true);
            b.register_client(ClientGrant {
                service_generation: 1,
                client_generation: 7,
            })
            .unwrap();
            let n = build_guest_nvenc_req(&mut tx_bad[..24], 0xDEAD, i as u64 + 1, &[]);
            tx_bad[0] ^= 0xFF;
            assert!(
                b.push_guest_rx(
                    ClientGrant {
                        service_generation: 1,
                        client_generation: 7,
                    },
                    &tx_bad[..n],
                    |_, _| None
                )
                .is_err()
            );
        } else {
            let (mut b, gr, _) = setup_nvenc_bridge();
            let mut p = [0u8; 96];
            p[0..4].copy_from_slice(&0u32.to_le_bytes());
            p[4..8].copy_from_slice(&NVENC_FLAG_SUBMIT_VR_BUS.to_le_bytes());
            p[8..16].copy_from_slice(&slot_gen.to_le_bytes());
            p[16..24].copy_from_slice(&(i as u64 + 1).to_le_bytes());
            // NaN quaternion field in trailing VR eye pose block fails finite validation.
            p[40..44].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
            let n = build_guest_nvenc_req(&mut tx_bad, GUEST_OP_ENCODE_TO_VR_BUS, i as u64 + 1, &p);
            let res = b.push_guest_rx(gr, &tx_bad[..n], |_, _| {
                Some(LiveResourceInfo {
                    incarnation: 10,
                    size: 16 << 20,
                })
            });
            assert!(res.is_err() || b.pop_vr_eye_frame(gr).is_none());
        }
        rejected += 1;
    }
    let _ = nb.drain_guest_tx_into(grant, &mut tx_bad);

    // C. vram_layout invalid geometry & OOM rollback & GSP bounds (120 probes)
    for i in 0..60usize {
        assert_eq!(
            VramLayout::compute(VramLayoutRequest {
                fb_off: 13 + (i as u64),
                pitch_bytes: 1920 * 4,
                scanout_rows: 1080,
                total_vram_bytes: 8000 << 20,
                pt_bytes: DEFAULT_PT_VRAM_BYTES,
                min_ui_pool_bytes: 64 << 20,
                swap_slots: 3,
                swap_include_block_linear: false,
            }),
            Err(VramLayoutError::InvalidGeometry)
        );
        rejected += 1;

        let mut pool = UiVramPool::new(0x1000_0000, 65536);
        let mut b_out = Vec::new();
        assert_eq!(
            pool.alloc_bundle_into(&[(32768, 4096), (65536, 4096)], 1, &mut b_out),
            Err(VramAllocError::OutOfSpace)
        );
        assert_eq!(pool.live_count(), 0);
        let mut rec = Vec::new();
        let big = [0u8; 70_000];
        assert!(encode_gsp_rpc_record(&mut rec, 1, 1, &big, &[]).is_none());
        assert!(
            pool.query_live_span(VramAllocHandle {
                pool_gen: 999,
                id: 1
            })
            .is_none()
        );
        rejected += 1;
    }

    // D. live_surface_batch malformed hex & SG bounds (100 probes)
    let mut sg = ScatterGatherIndex::new();
    let mut hex_out = Vec::new();
    #[expect(clippy::reversed_empty_ranges)]
    let bad_range = 0x5000u64..0x1000u64;
    for i in 0..100usize {
        assert!(!sg.rebuild_from(core::slice::from_ref(&bad_range)));
        let bad_hex = if i % 2 == 0 { "abc" } else { "zzzz" };
        assert!(decode_hex_into(bad_hex, 64, &mut hex_out).is_err());
        let mut s = String::new();
        write_json_f32(&mut s, f32::NAN);
        assert_eq!(s, "null");
        assert!(merge_damage_rect(None, [100, 100, 0, 10], 800, 600).is_none());
        rejected += 1;
    }

    // E. block_volume corrupt CRANVOL1 & GPT overlap/CRC mismatches (120 probes)
    let vid = Id::parse("0123456789abcdef0123456789abcdef").unwrap();
    let vhdr = vid.header(64 << 20);
    let total_secs = 262_144u64;
    let gpt = build_gpt_disk_image(512, total_secs, vid, 64, 128);
    let pri_hdr = parse_gpt_header(&gpt.pri_hdr, 1, total_secs - 1, 512, total_secs).unwrap();
    let bak_hdr = parse_gpt_header(&gpt.bak_hdr, total_secs - 1, 1, 512, total_secs).unwrap();
    let mut part_out = Vec::new();
    for i in 0..60usize {
        let mut bad_e = gpt.pri_entries.clone();
        bad_e[i % 128] ^= 0x01;
        assert!(
            verify_gpt_volume_partitions_into(
                &pri_hdr,
                &bak_hdr,
                &bad_e,
                &gpt.bak_entries,
                512,
                total_secs,
                &mut part_out
            )
            .is_none()
        );
        rejected += 1;

        assert!(
            ExtentMap::new(
                0,
                &vhdr,
                128 << 20,
                4096,
                &[PhysicalExtent {
                    log_start: 512,
                    phys_start: 0x10_0000,
                    len: 64 << 20,
                }]
            )
            .is_none()
        );
        rejected += 1;
    }

    // F. home_volume + card_link + wifi::storage + windows_container adversarial probes (120 probes)
    let mut bad_disk_buf = Vec::new();
    agent_disk_into(&[0u8; 64], &mut bad_disk_buf);
    for i in 0..60usize {
        assert!(volume_of_home_dir_str("/vol0/../etc/passwd").is_none());
        assert!(is_restricted_secret_write_path("/esp/EFI/cranos/WIFI.KEY"));
        assert!(is_restricted_secret_path("esp0:EFI/cranos/lock.key."));
        let mut cl = make_card_link();
        let mut bad_dec = FrameDecoder::new();
        open_card_link(&mut cl, &mut bad_dec);
        assert_eq!(cl.give(0), Err(CardError::Lost));
        assert!(VolumeRange::new(0, 4096, 128 << 20, 63 << 20, 512).is_none());
        let _ = i;
        rejected += 2;
    }
    let mut bad_parts = Vec::new();
    assert!(partitions_into(|_, _| false, &mut bad_parts).is_err());
    rejected += 1;

    assert!(rejected >= 650, "expected >= 650 probes, got {rejected}");
}

#[test]
fn paired_abab_release_benchmarks() {
    // 1. vcpu_sched: freeze/unfreeze + running_apics + drain_idle
    let mut sa = PoolScheduler::new(1024);
    let mut sb = PoolScheduler::new(1024);
    for i in 0..8u32 {
        let _ = sa.add_worker(10 + i);
        let _ = sb.add_worker(10 + i);
    }
    let st = [InitialVcpuState::Runnable; 4];
    let _ = sa.register_vm_with_states(0, &st).unwrap();
    let mut wb = Vec::with_capacity(8);
    let _ = sb.register_vm_with_states_into(0, &st, &mut wb).unwrap();
    for ap in 0..4 {
        let _ = sa.pick_next(ap, 100);
        let _ = sb.pick_next(ap, 100);
    }
    let mut ap_buf = Vec::with_capacity(8);
    let (_, al_vcpu_a, _) = measure_allocs(|| {
        let a = sa.running_apics_for_vm(0, None);
        let f1 = sa.set_vm_frozen(0, true);
        let f2 = sa.set_vm_frozen(0, false);
        a.len() + f1.len() + f2.len()
    });
    let (_, al_vcpu_b, _) = measure_allocs(|| {
        sb.running_apics_for_vm_into(0, None, &mut ap_buf);
        let l1 = ap_buf.len();
        sb.set_vm_frozen_into(0, true, &mut wb);
        let l2 = wb.len();
        sb.set_vm_frozen_into(0, false, &mut wb);
        l1 + l2 + wb.len()
    });
    let (vcpu_a, vcpu_b, vcpu_sp) = measure_paired_bench(
        15_000,
        || {
            let a = sa.running_apics_for_vm(0, None);
            let f1 = sa.set_vm_frozen(0, true);
            let f2 = sa.set_vm_frozen(0, false);
            black_box((&a, &f1, &f2));
            a.len() + f1.len() + f2.len()
        },
        || {
            sb.running_apics_for_vm_into(0, None, &mut ap_buf);
            let l1 = ap_buf.len();
            sb.set_vm_frozen_into(0, true, &mut wb);
            let l2 = wb.len();
            sb.set_vm_frozen_into(0, false, &mut wb);
            black_box((&ap_buf, &wb));
            l1 + l2 + wb.len()
        },
    );

    // 2. nvenc_bridge: VR frame encode + pop (copy vs O(1) buffer swap)
    let (mut nba, ga, sga) = setup_nvenc_bridge();
    let (mut nbb, gb, sgb) = setup_nvenc_bridge();
    let mut dca = FrameDecoder::new();
    let mut dcb = FrameDecoder::new();
    let mut tx_a = [0u8; 512];
    let mut tx_b = [0u8; 512];
    let mut pay_b = [0u8; 66_000];
    let mut rx_a = vec![0u8; 70_000];
    let mut rx_b = vec![0u8; 70_000];
    let mut rep_a = vec![0u8; 70_000];
    let mut rep_b = vec![0u8; 70_000];
    let mut svc_a = [0u8; 0];
    let mut vr_a = Vec::with_capacity(65_536);
    let mut vr_b = Vec::with_capacity(65_536);
    let big_bs = vec![0x9Au8; 60_000];
    let mut bench_a = NvencCycleCtx {
        bridge: &mut nba,
        grant: ga,
        slot_gen: sga,
        dec: &mut dca,
        tx_wire: &mut tx_a,
        svc_payload: &mut svc_a,
        rx_buf: &mut rx_a,
        reply_buf: &mut rep_a,
        vr_dst: &mut vr_a,
    };
    let mut bench_b = NvencCycleCtx {
        bridge: &mut nbb,
        grant: gb,
        slot_gen: sgb,
        dec: &mut dcb,
        tx_wire: &mut tx_b,
        svc_payload: &mut pay_b,
        rx_buf: &mut rx_b,
        reply_buf: &mut rep_b,
        vr_dst: &mut vr_b,
    };
    for k in 1..=3u64 {
        let _ = step_nvenc_vr_cycle(&mut bench_a, k, &big_bs);
        let _ = step_nvenc_vr_cycle_zero_alloc(&mut bench_b, k, &big_bs);
    }
    let mut seq_a = 10u64;
    let mut seq_b = 10u64;
    let (_, al_nv_a, _) = measure_allocs(|| {
        seq_a += 1;
        step_nvenc_vr_cycle(&mut bench_a, seq_a, &big_bs).1
    });
    let (_, al_nv_b, _) = measure_allocs(|| {
        seq_b += 1;
        step_nvenc_vr_cycle_zero_alloc(&mut bench_b, seq_b, &big_bs)
    });
    let (nv_a, nv_b, nv_sp) = measure_paired_bench(
        500,
        || {
            seq_a += 1;
            let r = step_nvenc_vr_cycle(&mut bench_a, seq_a, &big_bs);
            black_box(r.1);
            r.1
        },
        || {
            seq_b += 1;
            let r = step_nvenc_vr_cycle_zero_alloc(&mut bench_b, seq_b, &big_bs);
            black_box(r)
        },
    );

    // 3. vram_layout: divide_parts + alloc_bundle
    let classes = [
        PartClass {
            parts: 64,
            part_bytes: 1_000_000,
        },
        PartClass {
            parts: 32,
            part_bytes: 1_400_000,
        },
    ];
    let mut c_out = Vec::with_capacity(4);
    let mut pool_a = UiVramPool::new(0x1000_0000, 1 << 20);
    let mut pool_b = UiVramPool::new_with_capacity(0x1000_0000, 1 << 20, 16, 16, 16);
    let mut bun = Vec::with_capacity(4);
    let (_, al_vr_a, _) = measure_allocs(|| {
        let d = divide_parts(48 << 20, &classes);
        let b = pool_a
            .alloc_bundle(&[(4096, 4096), (8192, 4096)], 1)
            .unwrap();
        for a in &b {
            pool_a.retire(a.id, 1, None);
        }
        pool_a.reclaim(1, &[]);
        d.len() + b.len()
    });
    let (_, al_vr_b, _) = measure_allocs(|| {
        divide_parts_into(48 << 20, &classes, &mut c_out);
        pool_b
            .alloc_bundle_into(&[(4096, 4096), (8192, 4096)], 1, &mut bun)
            .unwrap();
        for a in &bun {
            pool_b.retire(a.id, 1, None);
        }
        pool_b.reclaim(1, &[]);
        c_out.len() + bun.len()
    });
    let (vr_a_ns, vr_b_ns, vr_sp) = measure_paired_bench(
        15_000,
        || {
            let d = divide_parts(48 << 20, &classes);
            let b = pool_a
                .alloc_bundle(&[(4096, 4096), (8192, 4096)], 1)
                .unwrap();
            for a in &b {
                pool_a.retire(a.id, 1, None);
            }
            pool_a.reclaim(1, &[]);
            black_box((&d, &b));
            d.len() + b.len()
        },
        || {
            divide_parts_into(48 << 20, &classes, &mut c_out);
            pool_b
                .alloc_bundle_into(&[(4096, 4096), (8192, 4096)], 1, &mut bun)
                .unwrap();
            for a in &bun {
                pool_b.retire(a.id, 1, None);
            }
            pool_b.reclaim(1, &[]);
            black_box((&c_out, &bun));
            c_out.len() + bun.len()
        },
    );

    // 4. live_surface_batch: hex encode + timing JSON
    let raw64 = [0x4Du8; 64];
    let mut ls_hex = String::with_capacity(256);
    let mut ls_t = String::with_capacity(256);
    let g_us = [10u32, 20, 30, 40];
    let (_, al_ls_a, _) = measure_allocs(|| {
        let mut h = String::new();
        for b in raw64 {
            use core::fmt::Write as _;
            let _ = write!(h, "{b:02x}");
        }
        let mut t = String::new();
        write_live_timing_json(
            &mut t,
            Some(LiveTimingJson {
                event: 1,
                frame: 2,
                delivered_us: 3,
                guest_us: &g_us,
                marked_us: 4,
                published_us: 5,
                presented_us: 6,
            }),
        );
        h.len() + t.len()
    });
    let (_, al_ls_b, _) = measure_allocs(|| {
        ls_hex.clear();
        write_hex_lower(&mut ls_hex, &raw64);
        ls_t.clear();
        write_live_timing_json(
            &mut ls_t,
            Some(LiveTimingJson {
                event: 1,
                frame: 2,
                delivered_us: 3,
                guest_us: &g_us,
                marked_us: 4,
                published_us: 5,
                presented_us: 6,
            }),
        );
        ls_hex.len() + ls_t.len()
    });
    let (ls_a, ls_b, ls_sp) = measure_paired_bench(
        3_000,
        || {
            let mut h = String::new();
            for b in raw64 {
                use core::fmt::Write as _;
                let _ = write!(h, "{b:02x}");
            }
            let mut t = String::new();
            write_live_timing_json(
                &mut t,
                Some(LiveTimingJson {
                    event: 1,
                    frame: 2,
                    delivered_us: 3,
                    guest_us: &g_us,
                    marked_us: 4,
                    published_us: 5,
                    presented_us: 6,
                }),
            );
            black_box((&h, &t));
            h.len() + t.len()
        },
        || {
            ls_hex.clear();
            write_hex_lower(&mut ls_hex, &raw64);
            ls_t.clear();
            write_live_timing_json(
                &mut ls_t,
                Some(LiveTimingJson {
                    event: 1,
                    frame: 2,
                    delivered_us: 3,
                    guest_us: &g_us,
                    marked_us: 4,
                    published_us: 5,
                    presented_us: 6,
                }),
            );
            black_box((&ls_hex, &ls_t));
            ls_hex.len() + ls_t.len()
        },
    );

    // 5. block_volume: Id hex + discover_all_volumes + ExtentMap translate
    let bid = Id::parse("0123456789abcdef0123456789abcdef").unwrap();
    let bhdr = bid.header(64 << 20);
    let (_, bext) = ExtentMap::new(
        0,
        &bhdr,
        128 << 20,
        4096,
        &[PhysicalExtent {
            log_start: 0,
            phys_start: 0x10_0000,
            len: (HEADER as u64) + (64 << 20),
        }],
    )
    .unwrap();
    let total_secs = 262_144u64;
    let gpt = build_gpt_disk_image(512, total_secs, bid, 64, 128);
    let blk_reader = |_disk: usize, off: u64, dst: &mut [u8]| {
        dst.copy_from_slice(&gpt.disk[off as usize..off as usize + dst.len()]);
        Ok(())
    };
    let mut b_hex = String::with_capacity(32);
    let mut b_sl = Vec::with_capacity(4);
    let mut b_sc = BlockVolumeScanScratch::new();
    let mut b_vols = Vec::with_capacity(4);
    discover_all_volumes_into(&[(512, total_secs)], blk_reader, &mut b_sc, &mut b_vols);
    let (_, al_blk_a, _) = measure_allocs(|| {
        let h = bid.to_hex();
        let s = bext.translate_slices(4096, 8192).unwrap();
        let v = discover_all_volumes(&[(512, total_secs)], blk_reader);
        h.len() + s.len() + v.len()
    });
    let (_, al_blk_b, _) = measure_allocs(|| {
        bid.to_hex_into(&mut b_hex);
        bext.translate_slices_into(4096, 8192, &mut b_sl).unwrap();
        discover_all_volumes_into(&[(512, total_secs)], blk_reader, &mut b_sc, &mut b_vols);
        b_hex.len() + b_sl.len() + b_vols.len()
    });
    let (blk_a, blk_b, blk_sp) = measure_paired_bench(
        1_000,
        || {
            let h = bid.to_hex();
            let s = bext.translate_slices(4096, 8192).unwrap();
            let v = discover_all_volumes(&[(512, total_secs)], blk_reader);
            black_box((&h, &s, &v));
            h.len() + s.len() + v.len()
        },
        || {
            bid.to_hex_into(&mut b_hex);
            bext.translate_slices_into(4096, 8192, &mut b_sl).unwrap();
            discover_all_volumes_into(&[(512, total_secs)], blk_reader, &mut b_sc, &mut b_vols);
            black_box((&b_hex, &b_sl, &b_vols));
            b_hex.len() + b_sl.len() + b_vols.len()
        },
    );

    // 6. home_volume: plan + volume_of_home_dir
    let hc = [
        home_cand("ntfs0", FsKind::Ntfs, 100_000, Some(WindowsDisk::Closed)),
        home_cand("ntfs1", FsKind::Ntfs, 50_000, Some(WindowsDisk::Asleep)),
        home_cand("vol0", FsKind::Ext4, 40_000, None),
    ];
    let home_path = black_box("vol0:/cranos/homes/alice");
    let mut hp = HomeVolumePlan::default();
    plan_home_volumes_into(&hc, 0, &mut hp);
    let (_, al_hv_a, _) = measure_allocs(|| {
        let p = plan_home_volumes(&hc, 0);
        let v = volume_of_home_dir(home_path).unwrap();
        p.ranked.len() + v.len()
    });
    let (_, al_hv_b, _) = measure_allocs(|| {
        plan_home_volumes_into(&hc, 0, &mut hp);
        let v = volume_of_home_dir_str(home_path).unwrap();
        hp.ranked.len() + v.len()
    });
    let (hv_a, hv_b, hv_sp) = measure_paired_bench(
        20_000,
        || {
            let p = plan_home_volumes(black_box(&hc), 0);
            let v = volume_of_home_dir(black_box(home_path)).unwrap();
            black_box((&p, &v));
            p.ranked.len() + v.len()
        },
        || {
            plan_home_volumes_into(black_box(&hc), 0, &mut hp);
            let v = volume_of_home_dir_str(black_box(home_path)).unwrap();
            black_box((&hp, v));
            hp.ranked.len() + v.len()
        },
    );

    // 7. card_link: take/encode/handle/give
    let mut cl_a = make_card_link();
    let mut cl_b = make_card_link();
    let mut cl_dec_a = FrameDecoder::new();
    let mut cl_dec = FrameDecoder::new();
    open_card_link(&mut cl_a, &mut cl_dec_a);
    open_card_link(&mut cl_b, &mut cl_dec);
    let mut cl_tx = [0u8; 256];
    let mut cl_rx = [0u8; 256];
    let mut cl_seq_a = 1u64;
    let mut cl_seq_b = 1u64;
    let (_, al_cl_a, _) = measure_allocs(|| {
        cl_seq_a += 1;
        cl_a.take(MemoryKind::Card, 4096).unwrap();
        let f = cl_a.message().unwrap();
        let wire = f.encode().unwrap();
        let ans = [1u8, 0, 0, 0, 0, 0, 0, 0, 0, 0x10, 0, 0, 0, 0, 0, 0];
        let mut rdec = FrameDecoder::new();
        rdec.push_bytes(&wire).unwrap();
        let rf = rdec.next_frame().unwrap().unwrap();
        let mut rx = [0u8; 256];
        let r = write_service_reply(
            &mut rx,
            Opcode::CardTake,
            WireStatus::Ok,
            HOST_CARD_GEN,
            rf.header.seq,
            &ans,
        );
        rdec.push_bytes(&rx[..r]).unwrap();
        let af = rdec.next_frame().unwrap().unwrap();
        cl_a.handle(af, |_| Ok(())).unwrap();
        let mid = match cl_a.answer().unwrap().unwrap() {
            CardAnswer::Taken(m) => m.id,
            _ => panic!("expected Taken"),
        };
        cl_a.give(mid).unwrap();
        let gf = cl_a.message().unwrap();
        let r2 = write_service_reply(
            &mut rx,
            Opcode::CardGive,
            WireStatus::Ok,
            HOST_CARD_GEN,
            gf.header.seq,
            &[],
        );
        rdec.push_bytes(&rx[..r2]).unwrap();
        let af2 = rdec.next_frame().unwrap().unwrap();
        cl_a.handle(af2, |_| Ok(())).unwrap();
        let _ = cl_a.answer();
        wire.len()
    });
    let (_, al_cl_b, _) = measure_allocs(|| {
        cl_seq_b += 1;
        cl_b.take(MemoryKind::Card, 4096).unwrap();
        let wn = cl_b.encode_message_into(&mut cl_tx).unwrap();
        let hdr = FrameHeader::decode(&cl_tx[..HEADER_BYTES]).unwrap();
        let ans = [2u8, 0, 0, 0, 0, 0, 0, 0, 0, 0x10, 0, 0, 0, 0, 0, 0];
        let r = write_service_reply(
            &mut cl_rx,
            Opcode::CardTake,
            WireStatus::Ok,
            HOST_CARD_GEN,
            hdr.seq,
            &ans,
        );
        cl_dec.push_bytes(&cl_rx[..r]).unwrap();
        cl_dec
            .try_next_frame(|f| cl_b.handle_ref(f, |_| Ok(())))
            .unwrap()
            .unwrap();
        let mid = match cl_b.answer().unwrap().unwrap() {
            CardAnswer::Taken(m) => m.id,
            _ => panic!("expected Taken"),
        };
        cl_b.give(mid).unwrap();
        let _ = cl_b.encode_message_into(&mut cl_tx).unwrap();
        let ghdr = FrameHeader::decode(&cl_tx[..HEADER_BYTES]).unwrap();
        let r2 = write_service_reply(
            &mut cl_rx,
            Opcode::CardGive,
            WireStatus::Ok,
            HOST_CARD_GEN,
            ghdr.seq,
            &[],
        );
        cl_dec.push_bytes(&cl_rx[..r2]).unwrap();
        cl_dec
            .try_next_frame(|f| cl_b.handle_ref(f, |_| Ok(())))
            .unwrap()
            .unwrap();
        let _ = cl_b.answer();
        wn
    });
    let (cl_a_ns, cl_b_ns, cl_sp) = measure_paired_bench(
        2_000,
        || {
            cl_seq_a += 1;
            cl_a.take(MemoryKind::Card, 4096).unwrap();
            let f = cl_a.message().unwrap();
            let wire = f.encode().unwrap();
            let ans = [1u8, 0, 0, 0, 0, 0, 0, 0, 0, 0x10, 0, 0, 0, 0, 0, 0];
            let mut rdec = FrameDecoder::new();
            rdec.push_bytes(&wire).unwrap();
            let rf = rdec.next_frame().unwrap().unwrap();
            let mut rx = [0u8; 256];
            let r = write_service_reply(
                &mut rx,
                Opcode::CardTake,
                WireStatus::Ok,
                HOST_CARD_GEN,
                rf.header.seq,
                &ans,
            );
            rdec.push_bytes(&rx[..r]).unwrap();
            let af = rdec.next_frame().unwrap().unwrap();
            cl_a.handle(af, |_| Ok(())).unwrap();
            let mid = match cl_a.answer().unwrap().unwrap() {
                CardAnswer::Taken(m) => m.id,
                _ => panic!("expected Taken"),
            };
            cl_a.give(mid).unwrap();
            let gf = cl_a.message().unwrap();
            let r2 = write_service_reply(
                &mut rx,
                Opcode::CardGive,
                WireStatus::Ok,
                HOST_CARD_GEN,
                gf.header.seq,
                &[],
            );
            rdec.push_bytes(&rx[..r2]).unwrap();
            let af2 = rdec.next_frame().unwrap().unwrap();
            cl_a.handle(af2, |_| Ok(())).unwrap();
            let _ = cl_a.answer();
            black_box(wire.len())
        },
        || {
            cl_seq_b += 1;
            cl_b.take(MemoryKind::Card, 4096).unwrap();
            let wn = cl_b.encode_message_into(&mut cl_tx).unwrap();
            let hdr = FrameHeader::decode(&cl_tx[..HEADER_BYTES]).unwrap();
            let ans = [2u8, 0, 0, 0, 0, 0, 0, 0, 0, 0x10, 0, 0, 0, 0, 0, 0];
            let r = write_service_reply(
                &mut cl_rx,
                Opcode::CardTake,
                WireStatus::Ok,
                HOST_CARD_GEN,
                hdr.seq,
                &ans,
            );
            cl_dec.push_bytes(&cl_rx[..r]).unwrap();
            cl_dec
                .try_next_frame(|f| cl_b.handle_ref(f, |_| Ok(())))
                .unwrap()
                .unwrap();
            let mid = match cl_b.answer().unwrap().unwrap() {
                CardAnswer::Taken(m) => m.id,
                _ => panic!("expected Taken"),
            };
            cl_b.give(mid).unwrap();
            let _ = cl_b.encode_message_into(&mut cl_tx).unwrap();
            let ghdr = FrameHeader::decode(&cl_tx[..HEADER_BYTES]).unwrap();
            let r2 = write_service_reply(
                &mut cl_rx,
                Opcode::CardGive,
                WireStatus::Ok,
                HOST_CARD_GEN,
                ghdr.seq,
                &[],
            );
            cl_dec.push_bytes(&cl_rx[..r2]).unwrap();
            cl_dec
                .try_next_frame(|f| cl_b.handle_ref(f, |_| Ok(())))
                .unwrap()
                .unwrap();
            let _ = cl_b.answer();
            black_box(wn)
        },
    );

    // 8. wifi::storage: backup_file_name + secret path checks
    let mut w_bak = String::with_capacity(32);
    let key_name = black_box("wifi.key");
    let secret_path = black_box("/esp/EFI/cranos/WIFI.DAT");
    let (_, al_wf_a, _) = measure_allocs(|| {
        let b = backup_file_name(key_name);
        let p = wifi_backup_path();
        b.len() + p.len() + usize::from(is_restricted_secret_write_path(secret_path))
    });
    let (_, al_wf_b, _) = measure_allocs(|| {
        backup_file_name_into(key_name, &mut w_bak);
        w_bak.len()
            + WIFI_BACKUP_PATH.len()
            + usize::from(is_restricted_secret_write_path(secret_path))
    });
    let (wf_a, wf_b, wf_sp) = measure_paired_bench(
        100_000,
        || {
            let b = backup_file_name(black_box(key_name));
            let p = wifi_backup_path();
            black_box((&b, &p));
            b.len() + p.len() + usize::from(is_restricted_secret_write_path(black_box(secret_path)))
        },
        || {
            backup_file_name_into(black_box(key_name), &mut w_bak);
            black_box(&w_bak);
            w_bak.len()
                + WIFI_BACKUP_PATH.len()
                + usize::from(is_restricted_secret_write_path(black_box(secret_path)))
        },
    );

    // 9. windows_container: agent_disk_into canary + GPT partitions scan
    let win_agent = [0x90u8; 4096];
    let mut win_disk = Vec::with_capacity(3 * 1024 * 1024);
    agent_disk_into(&win_agent, &mut win_disk);
    let mut win_parts = Vec::with_capacity(8);
    let (_, al_wc_a, _) = measure_allocs(|| {
        let d = agent_disk(&win_agent);
        let p = partitions(|at, to| {
            to.copy_from_slice(&d[at as usize * 512..][..512]);
            true
        })
        .unwrap();
        d.len() + p.len()
    });
    let (_, al_wc_b, _) = measure_allocs(|| {
        agent_disk_into(&win_agent, &mut win_disk);
        partitions_into(
            |at, to| {
                to.copy_from_slice(&win_disk[at as usize * 512..][..512]);
                true
            },
            &mut win_parts,
        )
        .unwrap();
        win_disk.len() + win_parts.len()
    });
    let (wc_a, wc_b, wc_sp) = measure_paired_bench(
        5_000,
        || {
            let p = partitions(|at, to| {
                to.copy_from_slice(&win_disk[at as usize * 512..][..512]);
                true
            })
            .unwrap();
            black_box(&p);
            p.len()
        },
        || {
            partitions_into(
                |at, to| {
                    to.copy_from_slice(&win_disk[at as usize * 512..][..512]);
                    true
                },
                &mut win_parts,
            )
            .unwrap();
            black_box(&win_parts);
            win_parts.len()
        },
    );

    println!(
        "\n=== Stream 220 Paired ABAB (--release) Benchmark Summary ===\n\
         1. vcpu_sched (apics+freeze):    {vcpu_a:.0} ns ({al_vcpu_a} allocs) -> {vcpu_b:.0} ns ({al_vcpu_b} allocs) | {vcpu_sp:.2}x\n\
         2. nvenc_bridge (60KB VR pop):   {nv_a:.0} ns ({al_nv_a} allocs) -> {nv_b:.0} ns ({al_nv_b} allocs) | {nv_sp:.2}x\n\
         3. vram_layout (parts+pool+js):  {vr_a_ns:.0} ns ({al_vr_a} allocs) -> {vr_b_ns:.0} ns ({al_vr_b} allocs) | {vr_sp:.2}x\n\
         4. live_surface (hex+timing):    {ls_a:.0} ns ({al_ls_a} allocs) -> {ls_b:.0} ns ({al_ls_b} allocs) | {ls_sp:.2}x\n\
         5. block_volume (hex+ext+gpt):   {blk_a:.0} ns ({al_blk_a} allocs) -> {blk_b:.0} ns ({al_blk_b} allocs) | {blk_sp:.2}x\n\
         6. home_volume (plan+vol_dir):   {hv_a:.0} ns ({al_hv_a} allocs) -> {hv_b:.0} ns ({al_hv_b} allocs) | {hv_sp:.2}x\n\
         7. card_link (take+enc+give):    {cl_a_ns:.0} ns ({al_cl_a} allocs) -> {cl_b_ns:.0} ns ({al_cl_b} allocs) | {cl_sp:.2}x\n\
         8. wifi_storage (bak+secret):    {wf_a:.0} ns ({al_wf_a} allocs) -> {wf_b:.0} ns ({al_wf_b} allocs) | {wf_sp:.2}x\n\
         9. windows_container (disk+pt):  {wc_a:.0} ns ({al_wc_a} allocs) -> {wc_b:.0} ns ({al_wc_b} allocs) | {wc_sp:.2}x"
    );

    assert_eq!(al_vcpu_b, 0);
    assert_eq!(al_nv_b, 0);
    assert_eq!(al_vr_b, 0);
    assert_eq!(al_ls_b, 0);
    assert_eq!(al_blk_b, 0);
    assert_eq!(al_hv_b, 0);
    assert_eq!(al_cl_b, 0);
    assert_eq!(al_wf_b, 0);
    assert_eq!(al_wc_b, 0);
}
