use alloc::boxed::Box;
use alloc::string::String;
use core::task::{Context, Poll, Waker};

use cranos_runtime::gpu_service::HOST_NVENC_CHANNELS;
use cranos_runtime::host_nvenc::HostNvencEvent;
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;

use crate::gpu_bridge;
use crate::kprintln;
use crate::vr_bench::BENCH_CHANNEL;
use crate::vr_captures::{ParameterSets, inspect_annex_b};

use super::super::state::*;

impl VrHostState {
    pub(in crate::vr_host) fn poll_gpu_lease(&mut self, now_ns: u64) {
        const LEASE_IDLE_GRACE_NS: u64 = 2_000_000_000;
        let want_nvenc = self.any_nvenc_demand();
        if want_nvenc {
            self.lease_idle_since_ns = None;
            if self.lease.is_none()
                && self.lease_acquiring.is_none()
                && now_ns >= self.lease_retry_after_ns
            {
                kprintln!("[vr] acquiring on-demand GPU-service NVENC lease");
                self.lease_acquiring = Some(Box::pin(gpu_bridge::acquire_host_vr_service()));
            }
            if let Some(fut) = self.lease_acquiring.as_mut() {
                let mut cx = Context::from_waker(Waker::noop());
                if let Poll::Ready(res) = fut.as_mut().poll(&mut cx) {
                    self.lease_acquiring = None;
                    match res {
                        Ok(lease) => {
                            kprintln!("[vr] GPU-service hardware NVENC co-processor ready");
                            self.lease = Some(lease);
                            self.lease_error = None;
                        }
                        Err(err) => {
                            kprintln!("[vr] GPU-service NVENC lease failed: {err}");
                            assign_str_reusing_capacity(
                                self.lease_error.get_or_insert_with(String::new),
                                &err,
                            );
                            self.lease_retry_after_ns =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                            if let Some(sess) = self.session.as_mut() {
                                sess.menu_notice = Some(err);
                            }
                        }
                    }
                }
            }
        } else {
            // Preserve the NVENC channels/lease across transient DisplayWish(false) blinks
            // while a Quest session is still connected (prevents black display flicker).
            let session_connected = self.session.as_ref().is_some_and(|s| s.core.is_running());
            if session_connected && (self.lease.is_some() || self.lease_acquiring.is_some()) {
                let idle_since = *self.lease_idle_since_ns.get_or_insert(now_ns);
                if now_ns.saturating_sub(idle_since) < LEASE_IDLE_GRACE_NS {
                    return;
                }
            }
            self.lease_idle_since_ns = None;
            self.lease_acquiring = None;
            for ch in 0..HOST_NVENC_CHANNELS {
                self.begin_channel_close(ch);
            }
            if self.lease.is_some() && !self.any_channel_active() {
                kprintln!("[vr] releasing idle GPU-service NVENC lease (zero Linux at rest)");
                self.lease = None;
            }
        }
    }

    pub(in crate::vr_host) fn poll_nvenc_events(&mut self, now_ns: u64, outbox: &mut Ipv4Outbox) {
        while let Some(ev) = gpu_bridge::pop_host_nvenc_event() {
            if self.recommend_bench.is_some() {
                let is_bench_ev = match &ev {
                    HostNvencEvent::ServiceLost => false,
                    HostNvencEvent::Initialized { channel, .. }
                    | HostNvencEvent::SlotAllocated { channel, .. }
                    | HostNvencEvent::Encoded { channel, .. }
                    | HostNvencEvent::SlotFreed { channel, .. }
                    | HostNvencEvent::Shutdown { channel, .. } => *channel == BENCH_CHANNEL,
                };
                if matches!(ev, HostNvencEvent::ServiceLost) {
                    if let Some(bench) = self.recommend_bench.as_mut() {
                        let out = bench.on_event(HostNvencEvent::ServiceLost);
                        self.apply_bench_outcome(out, now_ns, outbox);
                    }
                } else if is_bench_ev && self.channels[BENCH_CHANNEL].is_idle() {
                    let out = self
                        .recommend_bench
                        .as_mut()
                        .expect("recommend_bench active")
                        .on_event(ev);
                    self.apply_bench_outcome(out, now_ns, outbox);
                    continue;
                }
            }
            match ev {
                HostNvencEvent::ServiceLost => {
                    kprintln!("[vr] GPU-service NVENC lost; resetting host channels");
                    for phase in &mut self.channels {
                        *phase = ChannelPhase::Idle;
                    }
                    self.lease = None;
                    self.lease_acquiring = None;
                    self.lease_retry_after_ns = now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                }
                HostNvencEvent::Initialized { channel, result } => {
                    if channel >= HOST_NVENC_CHANNELS {
                        continue;
                    }
                    match result {
                        Ok(()) => {
                            if let ChannelPhase::InitPending { cfg } = self.channels[channel] {
                                let pitch = cfg.width * 4;
                                if gpu_bridge::host_nvenc_alloc_slot(channel, 0, pitch).is_ok() {
                                    self.channels[channel] = ChannelPhase::AllocSlot {
                                        cfg,
                                        next_slot: 0,
                                        pitches: [0, 0],
                                    };
                                } else {
                                    self.begin_channel_close(channel);
                                }
                            } else if self.channels[channel].is_closing() {
                                self.drive_channel_close(channel);
                            }
                        }
                        Err(err) => {
                            kprintln!("[vr] host NVENC ch{channel} init failed: {err}");
                            self.channels[channel] = ChannelPhase::Idle;
                            self.channel_retry_after_ns[channel] =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                        }
                    }
                }
                HostNvencEvent::SlotAllocated {
                    channel,
                    slot_id,
                    result,
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    match result {
                        Ok(desc) => {
                            if let ChannelPhase::AllocSlot {
                                cfg,
                                next_slot,
                                mut pitches,
                            } = self.channels[channel]
                                && next_slot == slot_id
                            {
                                pitches[slot_id as usize] = desc.pitch_bytes;
                                if slot_id == 0 {
                                    if gpu_bridge::host_nvenc_alloc_slot(channel, 1, cfg.width * 4)
                                        .is_ok()
                                    {
                                        self.channels[channel] = ChannelPhase::AllocSlot {
                                            cfg,
                                            next_slot: 1,
                                            pitches,
                                        };
                                    } else {
                                        self.channels[channel] = ChannelPhase::Closing {
                                            has_slot: [true, false],
                                            in_flight: [false, false],
                                            freeing: [false, false],
                                            shutdown_sent: false,
                                        };
                                        self.drive_channel_close(channel);
                                    }
                                } else {
                                    self.channels[channel] = ChannelPhase::Ready {
                                        cfg,
                                        in_flight: [false, false],
                                        next_slot: 0,
                                        frame_index: 0,
                                        last_content_seq: 0,
                                        last_submit_ns: 0,
                                        force_idr: true,
                                        params: ParameterSets::default(),
                                        sent_params: false,
                                    };
                                    if !cfg.is_crop_recorder() {
                                        self.send_display_stream_params(cfg, now_ns, outbox);
                                    }
                                }
                            } else if let ChannelPhase::Closing { has_slot, .. } =
                                &mut self.channels[channel]
                            {
                                has_slot[slot_id as usize] = true;
                                self.drive_channel_close(channel);
                            }
                        }
                        Err(err) => {
                            kprintln!(
                                "[vr] host NVENC ch{channel} slot{slot_id} alloc failed: {err}"
                            );
                            let had0 = slot_id == 1;
                            self.channels[channel] = ChannelPhase::Closing {
                                has_slot: [had0, false],
                                in_flight: [false, false],
                                freeing: [false, false],
                                shutdown_sent: false,
                            };
                            self.channel_retry_after_ns[channel] =
                                now_ns.saturating_add(LEASE_RETRY_BACKOFF_NS);
                            self.drive_channel_close(channel);
                        }
                    }
                }
                HostNvencEvent::Encoded {
                    channel,
                    slot_id,
                    frame_index,
                    result,
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    if let ChannelPhase::Closing { in_flight, .. } = &mut self.channels[channel] {
                        in_flight[slot_id as usize] = false;
                        self.drive_channel_close(channel);
                        continue;
                    }
                    let needs_cached_params = self
                        .session
                        .as_ref()
                        .is_some_and(|s| s.active_recording.is_some());
                    let mut cached_params = core::mem::take(&mut self.cached_params_scratch);
                    cached_params.clear();
                    let mut encoded_ready = None;
                    if let ChannelPhase::Ready {
                        cfg,
                        in_flight,
                        params,
                        sent_params,
                        force_idr,
                        ..
                    } = &mut self.channels[channel]
                    {
                        in_flight[slot_id as usize] = false;
                        match result {
                            Ok(frame) => {
                                let info = inspect_annex_b(
                                    cfg.codec,
                                    &frame.bitstream,
                                    params,
                                    &mut self.nal_scratch,
                                );
                                let send_cfg = if (info.params_changed || !*sent_params)
                                    && !params.is_empty()
                                {
                                    *sent_params = true;
                                    Some(params.as_bytes().to_vec())
                                } else {
                                    None
                                };
                                if needs_cached_params {
                                    cached_params.extend_from_slice(params.as_bytes());
                                }
                                encoded_ready = Some((
                                    *cfg,
                                    frame_index as u32,
                                    info.keyframe,
                                    send_cfg,
                                    frame.bitstream,
                                ));
                            }
                            Err(err) => {
                                kprintln!("[vr] host NVENC ch{channel} encode error: {err}");
                                *force_idr = true;
                            }
                        }
                    }
                    if let Some((cfg, frame_idx, keyframe, send_cfg, bitstream)) = encoded_ready {
                        self.deliver_encoded_channel_frame(
                            cfg,
                            frame_idx,
                            keyframe,
                            send_cfg,
                            &cached_params,
                            &bitstream,
                            now_ns,
                            outbox,
                        );
                    }
                    cached_params.clear();
                    self.cached_params_scratch = cached_params;
                }
                HostNvencEvent::SlotFreed {
                    channel, slot_id, ..
                } => {
                    if channel >= HOST_NVENC_CHANNELS || slot_id >= 2 {
                        continue;
                    }
                    if let ChannelPhase::Closing {
                        has_slot, freeing, ..
                    } = &mut self.channels[channel]
                    {
                        has_slot[slot_id as usize] = false;
                        freeing[slot_id as usize] = false;
                        self.drive_channel_close(channel);
                    }
                }
                HostNvencEvent::Shutdown { channel, .. } => {
                    if channel < HOST_NVENC_CHANNELS {
                        self.channels[channel] = ChannelPhase::Idle;
                    }
                }
            }
        }
    }
}
