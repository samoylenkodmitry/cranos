use cranos_runtime::kernel_boot_s3_search_hotpath::build_vfs_zero_write_payload;
use cranos_runtime::snapshot_store_init::{
    CreateActivity, CreatePacer, CreateStep, STORE_TMP_PATH, STORE_VOL, StoreInitError,
    StoreInitPhase,
};
use cranos_runtime::vfs_bridge::{OP_FSYNC, OP_WRITE, STATUS_OK};

use super::activity::{guest_samples, sample_activity_into, session_is_ending};
use super::service::map_write_status;
use super::state::set_phase;

pub(super) async fn write_zero_blocks(target_bytes: u64) -> Result<(), StoreInitError> {
    let path_bytes = STORE_TMP_PATH.as_bytes();
    let path_len = path_bytes.len() as u32;
    let mut written = 0u64;
    let mut since_sync = 0u64;
    let mut was_paused = false;
    let mut guests = guest_samples();
    let mut pacer = CreatePacer::with_initial_guests(&guests, crate::cpu::now_nanos());

    loop {
        let now_ns = crate::cpu::now_nanos();
        let activity = sample_activity_into(&mut pacer, now_ns, &mut guests);
        match pacer.next_step(written, target_bytes, since_sync, activity, now_ns) {
            CreateStep::Pause { wait_ns } => {
                let deferred = activity == CreateActivity::ProgramStarting;
                was_paused = deferred;
                set_phase(StoreInitPhase::Creating {
                    done_bytes: written,
                    total_bytes: target_bytes,
                    paused: deferred,
                });
                let resume_at = now_ns.saturating_add(wait_ns);
                let mut next_sample = now_ns.saturating_add(50_000_000);
                while crate::cpu::now_nanos() < resume_at {
                    cranos_runtime::checkpoint().await;
                    if session_is_ending() {
                        break;
                    }
                    let now = crate::cpu::now_nanos();
                    if now >= next_sample {
                        next_sample = now.saturating_add(50_000_000);
                        let next_activity = sample_activity_into(&mut pacer, now, &mut guests);
                        if next_activity == CreateActivity::IdleOrEnding
                            || (deferred && next_activity == CreateActivity::ProgramRunning)
                        {
                            break;
                        }
                    }
                }
            }
            CreateStep::Write { offset, len } => {
                if was_paused {
                    was_paused = false;
                    set_phase(StoreInitPhase::Creating {
                        done_bytes: written,
                        total_bytes: target_bytes,
                        paused: false,
                    });
                }
                let payload = build_vfs_zero_write_payload(path_bytes, len);
                let rep = crate::storage_bridge::execute_vfs2_rpc_async(
                    STORE_VOL, true, OP_WRITE, offset, 0, path_len, 0, payload,
                )
                .await
                .map_err(map_write_status)?;
                if rep.status != STATUS_OK {
                    return Err(map_write_status(rep.status));
                }
                if rep.arg0 == 0 || rep.arg0 > len as u64 {
                    return Err(StoreInitError::IoFailed { status: -5 });
                }
                written = written.saturating_add(rep.arg0);
                since_sync = since_sync.saturating_add(rep.arg0);
                pacer.note_io_done(crate::cpu::now_nanos());
                set_phase(StoreInitPhase::Creating {
                    done_bytes: written,
                    total_bytes: target_bytes,
                    paused: false,
                });
            }
            CreateStep::Sync => {
                let rep = crate::storage_bridge::execute_vfs2_rpc_async(
                    STORE_VOL,
                    true,
                    OP_FSYNC,
                    0,
                    0,
                    0,
                    0,
                    STORE_TMP_PATH.as_bytes().to_vec(),
                )
                .await
                .map_err(map_write_status)?;
                if rep.status != STATUS_OK {
                    return Err(map_write_status(rep.status));
                }
                since_sync = 0;
                pacer.note_io_done(crate::cpu::now_nanos());
            }
            CreateStep::Done => return Ok(()),
        }
    }
}
