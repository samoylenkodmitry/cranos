use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::sealed;
use cranos_runtime::store_keys::{Found, Id};
use cranos_runtime::vm_snapshot::has_disk_magic;

use super::super::save::Output;
use super::super::{cancel_prefetch_for, closed};
use super::move_copy::{End, move_copy, read};
use super::state::{LOOKED, Looked};
use crate::store_key;

pub(super) async fn close(key: Id) -> Result<Looked, String> {
    let mut out = Output::open().await?;
    closed::look(out.number).await;
    let damaged = LOOKED.lock().take().filter(|looked| looked.key == key);
    let mut damaged = damaged.map_or(Vec::new(), |looked| looked.damaged);
    let programs = out.store(|store| {
        let mut list = Vec::with_capacity(store.index.slots.len());
        for slot in &store.index.slots {
            if !slot.app_key.starts_with("base:") {
                list.push(slot.clone());
            }
        }
        list
    })?;
    let (mut open, mut closed) = (Vec::new(), 0);
    for slot in programs {
        let Some(start) = read(&mut out, slot.offset, sealed::PREFIX).await? else {
            open.push(slot);
            continue;
        };
        let is_old = match sealed::key_id(&start) {
            // Without its key nobody reads this copy, and CranOS cannot either.
            Some(id) => id != key && store_key::find(&id) == Found::Key(()),
            None => has_disk_magic(&start),
        };
        if !is_old {
            continue;
        }
        let end = if damaged.contains(&slot) {
            End::Damaged
        } else {
            move_copy(&mut out, &slot, start).await?
        };
        match end {
            End::Closed => closed += 1,
            End::Gone => {}
            // CranOS makes a prepared program again.
            End::Stays if out.store(|store| store.index.is_prepared(&slot.app_key))? => {
                cancel_prefetch_for(|key| key == slot.app_key);
                out.change_index(|store| {
                    store.index.slots.contains(&slot) && store.index.remove(&slot.app_key)
                })
                .await?;
            }
            End::Stays => open.push(slot),
            End::Damaged => {
                open.push(slot.clone());
                damaged.retain(|old| *old != slot);
                damaged.push(slot);
            }
        }
    }
    if closed + open.len() > 0 {
        crate::kprintln!(
            "[vm-snapshot-store] {closed} copies from before the password got its key, {} stay open",
            open.len()
        );
    }
    let changes = out.store(|store| store.changes)?;
    Ok(Looked {
        number: out.number,
        key,
        changes,
        open: Some(open),
        damaged,
    })
}
