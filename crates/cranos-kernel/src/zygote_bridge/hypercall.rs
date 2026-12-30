use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::ld_userdrv_zygote_hotpath::{
    copy_utf8_prefix_into, write_zygote_error_notice_into,
};
use cranos_runtime::surface::Binding;
use cranos_runtime::zygote::{MAX_ZYGOTE_MSG_BYTES, ZygoteEvent, decode_event, encode_command};

use super::state::{CHANGED, GROUPS, NOTICE};

pub(crate) fn handle_hello(binding: Binding, caps: u32) -> u64 {
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == binding) else {
        return u64::MAX;
    };
    slot.table.mark_ready(caps);
    let mut grp_buf = [0u8; 64];
    let mut img_buf = [0u8; 64];
    let grp = copy_utf8_prefix_into(&slot.table.group, &mut grp_buf);
    let img = copy_utf8_prefix_into(&slot.table.image, &mut img_buf);
    drop(guard);
    crate::boot_trace::record_zygote_ready();
    crate::kprintln!(
        "[zygote] group='{grp}' image='{img}' ready (caps={caps:#x}, surface={})",
        binding.surface
    );
    0
}

pub(crate) fn handle_recv(binding: Binding, max_cap: usize) -> Option<Vec<u8>> {
    crate::live_window::note_alive(binding);
    let mut guard = GROUPS.lock();
    let slot = guard.iter_mut().find(|g| g.binding == binding)?;
    let cmd = slot.table.pop_command()?;
    let bytes = encode_command(&cmd).ok()?;
    if bytes.len() > max_cap || bytes.len() > MAX_ZYGOTE_MSG_BYTES {
        return None;
    }
    Some(bytes)
}

pub(crate) fn handle_event(binding: Binding, frame: &[u8]) -> u64 {
    let Ok(event) = decode_event(frame) else {
        return u64::MAX;
    };
    if let ZygoteEvent::Exited { app_id, exit_code } = event {
        // The desktop forgets the wish of the person as soon as the table says that the launch ended.
        crate::ended_programs::launch_ended(binding, app_id, exit_code);
    }
    if let ZygoteEvent::Exited { app_id, .. } | ZygoteEvent::Error { app_id, .. } = event {
        // The program counts as open until the disk has its files.
        crate::last_save::launch_ended(binding, app_id);
    }
    let mut guard = GROUPS.lock();
    let Some(slot) = guard.iter_mut().find(|g| g.binding == binding) else {
        return u64::MAX;
    };
    let mut grp_buf = [0u8; 64];
    let grp = copy_utf8_prefix_into(&slot.table.group, &mut grp_buf);
    if let ZygoteEvent::Error {
        app_id, message, ..
    } = &event
        && let Some(label) = slot.table.app_label(*app_id)
    {
        let mut notice = String::with_capacity(label.len() + message.len() + 20);
        write_zygote_error_notice_into(&mut notice, label, message);
        *NOTICE.lock() = Some(notice);
    }
    let _ = slot.table.apply_event(&event);
    crate::guest_room::set_programs(binding.instance, slot.table.active_app_count());
    drop(guard);
    CHANGED.store(true, Ordering::Relaxed);
    match event {
        ZygoteEvent::Spawned {
            app_id,
            guest_pid,
            spawn_us,
        } => {
            crate::kprintln!(
                "[zygote] group='{grp}' spawned app_id={app_id} pid={guest_pid} in {spawn_us} us"
            );
        }
        ZygoteEvent::Exited { app_id, exit_code } => {
            crate::kprintln!("[zygote] group='{grp}' app_id={app_id} exited code={exit_code}");
        }
        ZygoteEvent::Error {
            app_id,
            errno,
            message,
        } => {
            crate::kprintln!(
                "[zygote] group='{grp}' app_id={app_id} error errno={errno} msg='{message}'"
            );
        }
    }
    0
}
