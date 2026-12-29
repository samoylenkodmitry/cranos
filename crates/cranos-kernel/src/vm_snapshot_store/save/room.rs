use super::super::STORE_FILE_PATH;
use super::head::{Rank, prefixed_err};
use super::output::Output;
use crate::vm_snapshot_host;
use alloc::string::String;
use cranos_runtime::kernel_audio_acpi_native_hotpath::StackPreparedKeys;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::write_snapshot_mib_err_into;

pub(super) async fn make_room(
    out: &Output,
    rank: Rank,
    key: &str,
    version: u64,
    byte_len: u64,
) -> Result<u64, String> {
    Ok(match rank {
        Rank::Prepared => {
            let place = out.change_index(|store| {
                store
                    .index
                    .make_room_for_prepared(store.capacity, byte_len, key, version)
            });
            let Some((place, _)) = place.await? else {
                super::super::change_note(key, |note| {
                    (note.version, note.mib) = (version, byte_len.div_ceil(1 << 20) as u32)
                });
                return Err(String::from("no free place for a prepared program"));
            };
            place
        }
        Rank::System => {
            let place = out.change_index(|store| {
                let mut quiet = StackPreparedKeys::new();
                quiet.collect_prepared(&store.index.notes);
                let (index, capacity) = (&mut store.index, store.capacity);
                let (place, mut removed) = [true, false].into_iter().find_map(|keeps_old| {
                    index.make_room_for_system(capacity, byte_len, key, keeps_old)
                })?;
                removed.retain(|k| !quiet.contains(k));
                Some((place, removed))
            });
            let (place, removed) = place.await?.ok_or_else(|| {
                super::super::grow::request_demand(byte_len);
                let mut msg = String::with_capacity(48);
                write_snapshot_mib_err_into(&mut msg, "no free place for ", byte_len);
                msg
            })?;
            if !removed.is_empty() {
                super::super::grow::request_demand(byte_len);
            }
            removed
                .iter()
                .for_each(|key| vm_snapshot_host::tell_removed(key));
            place
        }
        Rank::Person => {
            let place = out.change_index(|store| {
                // Prepared slots are reproducible; base containers are never evicted for kept apps.
                let mut quiet = StackPreparedKeys::new();
                quiet.collect_prepared(&store.index.notes);
                let (place, mut removed) = store.index.make_room(store.capacity, byte_len, key)?;
                removed.retain(|key| !quiet.contains(key));
                Some((place, removed))
            });
            let place = place.await?;
            let (place, removed) = place.ok_or_else(|| {
                super::super::grow::request_demand(byte_len);
                let prefix = prefixed_err(STORE_FILE_PATH, " is too small for ");
                let mut msg = String::with_capacity(prefix.len() + 24);
                write_snapshot_mib_err_into(&mut msg, &prefix, byte_len);
                msg
            })?;
            if !removed.is_empty() {
                super::super::grow::request_demand(byte_len);
            }
            removed
                .iter()
                .for_each(|key| vm_snapshot_host::tell_removed(key));
            place
        }
    })
}
