use core::sync::atomic::Ordering;

use cranos_runtime::audio::player::Route;

use super::engine::{PLAYER, RUNNING, SPARE, drain_headset_batch, flush_headset_batch, service};

/// Returns true while the idle core must look after the device. It ends with the stream and at once
/// with [`super::super::shutdown`].
pub fn needs_spare_core() -> bool {
    RUNNING.load(Ordering::SeqCst) && super::super::is_ready()
}

/// The idle core looks at the clock after a sleep, between two pieces of its share of a job and after
/// this share. It never waits for a lock.
pub fn spare_core_looks(woke_up: bool) {
    let refill = || {
        let mut player = PLAYER.try_lock()?;
        let now = crate::cpu::now_nanos();
        let route = crate::audio::try_route()?;
        service(&mut player, route, now, false).then(|| crate::cpu::now_nanos().saturating_sub(now))
    };
    let now = crate::cpu::now_nanos();
    if woke_up {
        SPARE.turn(now, refill);
    } else {
        SPARE.look(now, refill);
    }
}

pub(in crate::hda) fn poll() {
    let batch = {
        let Some(mut player) = PLAYER.try_lock() else {
            return;
        };
        service(
            &mut player,
            crate::audio::route(),
            crate::cpu::now_nanos(),
            true,
        );
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, crate::cpu::now_nanos());
}

pub(in crate::hda) fn poll_headset_only() {
    let route = crate::audio::route();
    if !route.headset {
        return;
    }
    let headset_route = Route {
        speakers: false,
        ..route
    };
    let batch = {
        let Some(mut player) = PLAYER.try_lock() else {
            return;
        };
        player.step(crate::cpu::now_nanos(), headset_route, None, &mut []);
        drain_headset_batch(&mut player)
    };
    flush_headset_batch(&batch, crate::cpu::now_nanos());
}
