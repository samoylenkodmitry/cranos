use core::sync::atomic::Ordering;

use cranos_runtime::guest_memory_wait::{GuestMemoryWait, MemoryWaitAction};
use cranos_runtime::start_record::{Part, Step};

use super::super::channels::wake_vcpu_mask;
use super::super::pool;
use super::super::shared::SmpShared;
use super::super::slots::{SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, SmpSlot, app_slot_entry};
use crate::ended_programs::MemoryQuestion;
use crate::mem;
use crate::npt::NptTable;
use crate::svm::Window;

pub(super) fn step_linux_memory_wait(
    shared: &SmpShared<'_>,
    mem_wait: &mut GuestMemoryWait,
    memory_question: &mut Option<MemoryQuestion>,
) {
    if let Some(service) = shared.storage_service {
        service.tell_memory_wait();
        return;
    }
    if !shared.memory_wait.load(Ordering::Acquire) {
        return;
    }
    let now_ns = crate::cpu::now_nanos();
    if !mem_wait.is_waiting()
        && mem_wait.on_oom_fault(now_ns) == MemoryWaitAction::EnterPause
        && let Some(slot_idx) = shared.pooled_slot
    {
        pool::set_still(slot_idx, true);
    }
    if memory_question.is_none()
        && mem_wait.asks(now_ns)
        && crate::storage_bridge::cache_comes_ns().is_none()
        && let Some(binding) = shared.surface
    {
        let label = crate::live_window::guest_label(binding);
        let name = if label.is_empty() {
            "Linux program"
        } else {
            label.as_str()
        };
        crate::kprintln!(
            "[svm-smp] '{name}' stands still: {} MiB are free",
            mem::free_guest_ram_bytes() >> 20
        );
        let is_app = matches!(shared.window, Some(Window::Application(..)));
        *memory_question = Some(MemoryQuestion::new_linux(binding, name, is_app));
    }
    mem_wait.set_ending(shared.is_ending());
    let can_grow = shared
        .npt
        .try_lock()
        .is_none_or(|guard| guard.as_ref().is_none_or(NptTable::can_grow));
    if mem_wait.poll(now_ns, mem::free_guest_ram_bytes(), can_grow) == MemoryWaitAction::Resume {
        let had_question = memory_question.take().is_some();
        if let SmpSlot::App(slot_idx) = shared.slot {
            app_slot_entry(slot_idx)
                .waits_memory
                .store(false, Ordering::Release);
        }
        shared.memory_wait.store(false, Ordering::SeqCst);
        // The first processor starts the disk requests that found no memory.
        shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
        if let Some(slot_idx) = shared.pooled_slot {
            if !app_slot_entry(slot_idx)
                .external_still
                .load(Ordering::Acquire)
            {
                pool::set_still(slot_idx, false);
            }
            let parked = shared.memory_wait_parked.take_all();
            wake_vcpu_mask(slot_idx, parked as u8 | 1);
        } else {
            let _ = shared.memory_wait_parked.take_all();
            shared.wake_all_aps();
        }
        if had_question {
            crate::kprintln!(
                "[svm-smp] Linux guest has memory and goes on ({} MiB free)",
                mem::free_guest_ram_bytes() >> 20
            );
        }
    }
}

pub(super) fn serve_disks(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    file: &mut Option<crate::svm_mmio::GuestDiskFile>,
    volume: &mut Option<crate::guest_volume::Volume>,
) -> bool {
    let image = &SMP_APP_BLK_CHANNELS[slot_idx];
    let came = file
        .as_ref()
        .is_some_and(|file| file.step_start(shared.start.picture()));
    let mut ended = file.as_mut().is_some_and(|file| image.service_once(file));
    if ended {
        let [bytes, ns, until_taken] = image.last_reply();
        shared.start.mark(Step::Read, crate::cpu::now_nanos);
        shared.start.read(bytes, ns);
        shared.start.part(Part::Taken, || until_taken);
    }
    ended |= volume
        .as_mut()
        .is_some_and(|volume| SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(volume));
    ended |= shared
        .storage_service
        .is_some_and(|service| service.disks.step());
    if ended && !shared.blk_wait.is_taken() {
        shared.complete_blk();
    }
    ended || came
}
