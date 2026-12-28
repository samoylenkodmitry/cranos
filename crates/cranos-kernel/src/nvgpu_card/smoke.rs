use alloc::format;
use alloc::string::String;

use cranos_runtime::card_link::{MemoryKind, window_give_timeout_ms, window_timeout_ms};
use cranos_runtime::card_queue::CardQueue;

use crate::gpu_bridge;

use super::state::{CARD_LEAVE_TIMEOUT_MS, CARD_OPEN_TIMEOUT_MS, CARD_RPC_TIMEOUT_MS};
use super::sys_buf::GpuSysBuf;

/// Exercises the full kernel <-> GPU-service <-> cranos_pfnmap <-> cranos_compute_worker
/// `CardOpen` / `CardTake(Card+Shared)` / `SharedMemory` cross-page RW / `CardGive` / `CardClose`
/// path on either software (`software-gpu-service.img`) or hardware GPU service.
pub fn run_card_link_smoke() -> Result<String, String> {
    if !gpu_bridge::is_card_service_ready() {
        return Err(String::from("GPU service not ready"));
    }
    let open = gpu_bridge::card_open(CARD_OPEN_TIMEOUT_MS)
        .map_err(|e| format!("card_open failed: {e:?}"))?;
    let software = open.software;
    let tokens = open.tokens;
    let open_va = open.address;

    let mut compute_q = CardQueue::new(open.memory.clone(), 0, open.address)
        .ok_or_else(|| String::from("CardQueue::new(0) failed"))?;
    // Verify queue submit & unsubmitted fence check work over real pinned service RAM.
    let first = compute_q.next_number();
    if compute_q.has_ended(first) != Ok(false) {
        drop(compute_q);
        drop(open);
        gpu_bridge::card_leave(2_000);
        return Err(String::from("unsubmitted fence reported ended"));
    }

    let vram = gpu_bridge::card_take(MemoryKind::Card, 64 * 1024, CARD_RPC_TIMEOUT_MS);
    let shared = gpu_bridge::card_take(MemoryKind::Shared, 64 * 1024, CARD_RPC_TIMEOUT_MS);
    let (vram, shared) = match (vram, shared) {
        (Ok(v), Ok(s)) => (v, s),
        (v, s) => {
            let msg = format!("card_take failed: vram={:?} shared={:?}", v.err(), s.err());
            drop(compute_q);
            drop(open);
            gpu_bridge::card_leave(CARD_LEAVE_TIMEOUT_MS);
            return Err(msg);
        }
    };
    let Some(shared_mem) = shared.shared.clone() else {
        drop(vram);
        drop(shared);
        drop(compute_q);
        drop(open);
        gpu_bridge::card_leave(2_000);
        return Err(String::from("shared CardMemory missing SharedMemory"));
    };

    // Exercise cross-page byte read/write through GpuSysBuf on real pinned Linux guest RAM.
    let buf = GpuSysBuf::from_shared(shared.address, shared_mem, 0, shared.bytes as usize);
    let mut pattern = [0u8; 53];
    for (i, slot) in pattern.iter_mut().enumerate() {
        *slot = (i as u8).wrapping_mul(13).wrapping_add(5);
    }
    let rw_res = (|| -> Result<(), String> {
        buf.write_bytes(4096 - 17, &pattern)?;
        let mut back = [0u8; 53];
        buf.read_bytes(4096 - 17, &mut back)?;
        if back != pattern {
            return Err(String::from("shared memory readback mismatch"));
        }
        buf.zero(4096 - 17, pattern.len())?;
        buf.read_bytes(4096 - 17, &mut back)?;
        if back.iter().any(|&b| b != 0) {
            return Err(String::from("shared memory zero verification failed"));
        }
        Ok(())
    })();

    let vram_id = vram.id;
    let shared_id = shared.id;
    let vram_va = vram.address;
    let shared_va = shared.address;
    let window_res = if software {
        match gpu_bridge::card_take(MemoryKind::Window, 4 << 20, window_timeout_ms(4 << 20)) {
            Ok(win) => {
                let win_id = win.id;
                let win_va = win.address;
                gpu_bridge::card_give(win_id, window_give_timeout_ms(4 << 20))
                    .map(|()| Some((win_id, win_va)))
                    .map_err(|e| format!("card_give(window) failed: {e:?}"))
            }
            Err(e) => Err(format!("card_take(window) failed: {e:?}")),
        }
    } else {
        Ok(None)
    };
    drop(buf);
    drop(shared);
    drop(vram);
    let give_shared = gpu_bridge::card_give(shared_id, CARD_RPC_TIMEOUT_MS);
    let give_vram = gpu_bridge::card_give(vram_id, CARD_RPC_TIMEOUT_MS);
    drop(compute_q);
    drop(open);
    gpu_bridge::card_leave(3_000);

    rw_res?;
    let win_info = window_res?;
    give_shared.map_err(|e| format!("card_give(shared) failed: {e:?}"))?;
    give_vram.map_err(|e| format!("card_give(vram) failed: {e:?}"))?;
    if gpu_bridge::is_card_link_open() {
        return Err(String::from("card link still open after card_leave"));
    }
    if let Some((id, va)) = win_info {
        Ok(format!(
            "software={software} tokens={:#x}/{:#x} open_va={:#x} vram={vram_id}@{vram_va:#x} shared={shared_id}@{shared_va:#x} window={id}@{va:#x}",
            tokens[0], tokens[1], open_va
        ))
    } else {
        Ok(format!(
            "software={software} tokens={:#x}/{:#x} open_va={:#x} vram={vram_id}@{vram_va:#x} shared={shared_id}@{shared_va:#x}",
            tokens[0], tokens[1], open_va
        ))
    }
}
