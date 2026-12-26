//! Pure-safe Intel VT-x Phase 12 runtime: modern VirtIO 1.2 `virtio-mmio` v2 PCM sound device
//! (`VtxVirtioSnd`), stereo S16LE 48 kHz integration with [`crate::audio::mixer::Mixer`],
//! multi-core parallel container execution plan (`VtxParallelPlan`), and embedded Ring-3 Linux
//! 6.18.65 dual-core audio probe image (`build_vtx_mp_initramfs`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::audio::mixer::{CHUNK_FRAMES, Mixer, RESERVE, Source};
use crate::npt_plan::PAGE_4K;
use crate::vtx_mmio::crc32_ieee;
use crate::vtx_smp::build_vtx_initramfs_with_init;
use crate::vtx_virtio::{
    REG_CONFIG_BASE, REG_CONFIG_GENERATION, REG_DEVICE_FEATURES, REG_DEVICE_FEATURES_SEL,
    REG_DEVICE_ID, REG_DRIVER_FEATURES, REG_DRIVER_FEATURES_SEL, REG_INTERRUPT_ACK,
    REG_INTERRUPT_STATUS, REG_MAGIC_VALUE, REG_QUEUE_DESC_HIGH, REG_QUEUE_DESC_LOW,
    REG_QUEUE_DEVICE_HIGH, REG_QUEUE_DEVICE_LOW, REG_QUEUE_DRIVER_HIGH, REG_QUEUE_DRIVER_LOW,
    REG_QUEUE_NOTIFY, REG_QUEUE_NUM, REG_QUEUE_NUM_MAX, REG_QUEUE_READY, REG_QUEUE_SEL, REG_STATUS,
    REG_VENDOR_ID, REG_VERSION, VIRTIO_F_VERSION_1, VIRTIO_MMIO_MAGIC, VIRTIO_MMIO_VERSION_MODERN,
    VIRTIO_STATUS_DRIVER_OK, VIRTIO_VENDOR_ID_CRANOS, VIRTQ_DESC_F_INDIRECT, VIRTQ_DESC_F_NEXT,
    VIRTQ_DESC_F_WRITE, VTX_VIRTIO_MMIO_SIZE,
};

/// VirtIO 1.2 Sound device ID (`VIRTIO_ID_SOUND = 25`).
pub const VIRTIO_DEVICE_ID_SND: u32 = 25;
/// Default `virtio-snd` MMIO GPA matching Linux guest `virtio-mmio.5` (`4K@0xd0006000`).
pub const VTX_SND_MMIO_GPA: u64 = 0xD000_6000;
/// Size of the `virtio-snd` MMIO register window (`4 KiB`).
pub const VTX_SND_MMIO_SIZE: u64 = VTX_VIRTIO_MMIO_SIZE;
/// Default IOAPIC GSI line for `VtxVirtioSnd`.
pub const VTX_SND_GSI: u8 = 4;

/// VirtIO-Sound control queue index (`Queue 0`).
pub const VTX_SND_QUEUE_CONTROL: u32 = 0;
/// VirtIO-Sound event queue index (`Queue 1`).
pub const VTX_SND_QUEUE_EVENT: u32 = 1;
/// VirtIO-Sound TX (playback) PCM queue index (`Queue 2`).
pub const VTX_SND_QUEUE_TX: u32 = 2;
/// VirtIO-Sound RX (capture) PCM queue index (`Queue 3`).
pub const VTX_SND_QUEUE_RX: u32 = 3;

/// Maximum virtqueue depth supported by [`VtxVirtioSnd`].
pub const VTX_SND_QUEUE_MAX: u32 = 64;
/// Maximum descriptors traversed per virtqueue chain (cycle/DoS cap).
pub const VTX_SND_MAX_CHAIN_DESCS: usize = 16;

/// VirtIO-Sound control request: query PCM stream info.
pub const VIRTIO_SND_R_PCM_INFO: u32 = 0x0100;
/// VirtIO-Sound control request: configure PCM stream parameters.
pub const VIRTIO_SND_R_PCM_SET_PARAMS: u32 = 0x0101;
/// VirtIO-Sound control request: prepare configured PCM stream.
pub const VIRTIO_SND_R_PCM_PREPARE: u32 = 0x0102;
/// VirtIO-Sound control request: release PCM stream back to idle.
pub const VIRTIO_SND_R_PCM_RELEASE: u32 = 0x0103;
/// VirtIO-Sound control request: start PCM stream playback.
pub const VIRTIO_SND_R_PCM_START: u32 = 0x0104;
/// VirtIO-Sound control request: stop running PCM stream.
pub const VIRTIO_SND_R_PCM_STOP: u32 = 0x0105;

/// VirtIO-Sound status: success.
pub const VIRTIO_SND_S_OK: u32 = 0x8000;
/// VirtIO-Sound status: malformed message header or invalid arguments.
pub const VIRTIO_SND_S_BAD_MSG: u32 = 0x8001;
/// VirtIO-Sound status: unsupported request, format, rate, or channel count.
pub const VIRTIO_SND_S_NOT_SUPP: u32 = 0x8002;
/// VirtIO-Sound status: stream state or I/O error.
pub const VIRTIO_SND_S_IO_ERR: u32 = 0x8003;

/// VirtIO-Sound PCM format code for signed 16-bit little-endian (`VIRTIO_SND_PCM_FMT_S16`).
pub const VIRTIO_SND_PCM_FMT_S16: u8 = 5;
/// VirtIO-Sound PCM rate code for 48 kHz (`VIRTIO_SND_PCM_RATE_48000`).
pub const VIRTIO_SND_PCM_RATE_48000: u8 = 7;
/// VirtIO-Sound stream direction: playback output (`VIRTIO_SND_D_OUTPUT`).
pub const VIRTIO_SND_D_OUTPUT: u8 = 0;

/// Supported stereo channel count (`2`).
pub const VTX_SND_CHANNELS: u8 = 2;
/// Bytes per stereo S16LE frame (`4`).
pub const VTX_SND_FRAME_BYTES: usize = 4;
/// Fixed inline TX PCM ring capacity in bytes (`8192` = 2048 stereo frames, zero heap allocs).
pub const VTX_SND_RING_BYTES: usize = 8192;
/// Maximum single TX PCM transfer payload accepted in bytes (`4096` = 1024 stereo frames).
pub const VTX_SND_MAX_TX_BYTES: usize = 4096;

/// Probe stereo frame count matching `crate::audio::mixer::RESERVE` (`960` frames = 20 ms at 48 kHz).
pub const VTX_SND_PROBE_FRAMES: usize = RESERVE;
/// Probe PCM buffer size in bytes (`960 * 4 = 3840` bytes, fits inside one 4 KiB page).
pub const VTX_SND_PROBE_BYTES: usize = VTX_SND_PROBE_FRAMES * VTX_SND_FRAME_BYTES;

/// Snapshot magic header for [`VtxVirtioSndSnapshot`] (`CRNVTXA1`).
pub const VTX_SND_SNAPSHOT_MAGIC: [u8; 8] = *b"CRNVTXA1";
/// Snapshot format version for [`VtxVirtioSndSnapshot`].
pub const VTX_SND_SNAPSHOT_VERSION: u32 = 1;

/// PCM playback stream lifecycle state for [`VtxVirtioSnd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum VtxPcmState {
    #[default]
    Idle = 0,
    ParamsSet = 1,
    Prepared = 2,
    Running = 3,
    Stopped = 4,
}

impl VtxPcmState {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Idle),
            1 => Some(Self::ParamsSet),
            2 => Some(Self::Prepared),
            3 => Some(Self::Running),
            4 => Some(Self::Stopped),
            _ => None,
        }
    }
}

/// Validated VirtIO-Sound PCM stream configuration (`SET_PARAMS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxPcmParams {
    pub buffer_bytes: u32,
    pub period_bytes: u32,
    pub features: u32,
    pub channels: u8,
    pub format: u8,
    pub rate: u8,
}

/// Split-virtqueue state for one [`VtxVirtioSnd`] queue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioSndQueue {
    pub num: u32,
    pub ready: bool,
    pub desc_gpa: u64,
    pub driver_gpa: u64,
    pub device_gpa: u64,
    pub last_avail_idx: u16,
    pub used_idx: u16,
}

/// Telemetry counters recorded by [`VtxVirtioSnd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioSndStats {
    pub ctrl_requests_ok: u64,
    pub ctrl_requests_err: u64,
    pub tx_xfers_ok: u64,
    pub tx_frames_ok: u64,
    pub tx_bytes_ok: u64,
    pub tx_dropped_full: u64,
    pub rejected_out_of_state: u64,
    pub malformed_chains: u64,
}

/// Side effect returned by [`VtxVirtioSnd::mmio_write`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioSndMmioEffect {
    pub notify_queue: Option<u32>,
    pub irq_level: bool,
}

/// Outcome of processing pending descriptors on a [`VtxVirtioSnd`] virtqueue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VtxVirtioSndProcessResult {
    pub processed: u32,
    pub malformed: u32,
    pub irq_level: bool,
}

/// Pure-safe modern VirtIO 1.2 `virtio-mmio` v2 PCM sound device with strict stream state
/// transitions, fixed-capacity zero-allocation TX PCM ring, energy/CRC32 telemetry, direct
/// [`Mixer`] drain, and CRC32-authenticated `CRNVTXA1` snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioSnd {
    mmio_base: u64,
    gsi: u8,
    device_features_sel: u32,
    driver_features_sel: u32,
    driver_features: u64,
    queue_sel: u32,
    queues: [VtxVirtioSndQueue; 4],
    interrupt_status: u32,
    status: u32,
    config_generation: u32,
    pcm_state: VtxPcmState,
    params: VtxPcmParams,
    ring: [u8; VTX_SND_RING_BYTES],
    ring_head: usize,
    ring_len: usize,
    last_tx_crc32: u32,
    last_tx_peak: u16,
    total_energy: u64,
    stats: VtxVirtioSndStats,
}

impl VtxVirtioSnd {
    /// Creates a new modern VirtIO 1.2 `virtio-snd` device at `mmio_base` driving `gsi`.
    pub fn new(mmio_base: u64, gsi: u8) -> Self {
        Self {
            mmio_base,
            gsi,
            device_features_sel: 0,
            driver_features_sel: 0,
            driver_features: 0,
            queue_sel: 0,
            queues: [VtxVirtioSndQueue::default(); 4],
            interrupt_status: 0,
            status: 0,
            config_generation: 0,
            pcm_state: VtxPcmState::Idle,
            params: VtxPcmParams::default(),
            ring: [0u8; VTX_SND_RING_BYTES],
            ring_head: 0,
            ring_len: 0,
            last_tx_crc32: 0,
            last_tx_peak: 0,
            total_energy: 0,
            stats: VtxVirtioSndStats::default(),
        }
    }

    /// Returns the MMIO base GPA of this `virtio-snd` device.
    pub const fn mmio_base(&self) -> u64 {
        self.mmio_base
    }

    /// Returns the IOAPIC GSI line asserted by this device.
    pub const fn gsi(&self) -> u8 {
        self.gsi
    }

    /// Returns `true` when `gpa` falls inside this device's 4 KiB MMIO register window.
    pub const fn contains_gpa(&self, gpa: u64) -> bool {
        gpa >= self.mmio_base && gpa < self.mmio_base.saturating_add(VTX_SND_MMIO_SIZE)
    }

    /// Returns `true` when the virtqueue interrupt status bit is currently asserted.
    pub const fn irq_level(&self) -> bool {
        (self.interrupt_status & 0x3) != 0
    }

    /// Returns the current PCM playback stream state.
    pub const fn pcm_state(&self) -> VtxPcmState {
        self.pcm_state
    }

    /// Returns the configured PCM stream parameters.
    pub const fn pcm_params(&self) -> VtxPcmParams {
        self.params
    }

    /// Returns the number of PCM bytes currently buffered in the inline TX ring.
    pub const fn buffered_bytes(&self) -> usize {
        self.ring_len
    }

    /// Returns the IEEE CRC32 of the most recently accepted TX PCM transfer.
    pub const fn last_tx_crc32(&self) -> u32 {
        self.last_tx_crc32
    }

    /// Returns the peak absolute 16-bit sample amplitude of the most recent TX PCM transfer.
    pub const fn last_tx_peak(&self) -> u16 {
        self.last_tx_peak
    }

    /// Returns accumulated absolute PCM sample energy across all accepted TX transfers.
    pub const fn total_energy(&self) -> u64 {
        self.total_energy
    }

    /// Returns accumulated VirtIO-Sound telemetry counters.
    pub const fn stats(&self) -> VtxVirtioSndStats {
        self.stats
    }

    /// Resets VirtIO transport registers, queues, PCM state, and inline TX ring.
    pub fn reset(&mut self) {
        self.device_features_sel = 0;
        self.driver_features_sel = 0;
        self.driver_features = 0;
        self.queue_sel = 0;
        self.queues = [VtxVirtioSndQueue::default(); 4];
        self.interrupt_status = 0;
        self.status = 0;
        self.pcm_state = VtxPcmState::Idle;
        self.params = VtxPcmParams::default();
        self.ring_head = 0;
        self.ring_len = 0;
    }

    /// Validates and applies `VIRTIO_SND_R_PCM_SET_PARAMS` for stream `stream_id`.
    pub fn control_pcm_set_params(&mut self, stream_id: u32, params: VtxPcmParams) -> u32 {
        if stream_id != 0 {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_BAD_MSG;
        }
        if matches!(self.pcm_state, VtxPcmState::Running) {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_IO_ERR;
        }
        if params.channels != VTX_SND_CHANNELS
            || params.format != VIRTIO_SND_PCM_FMT_S16
            || params.rate != VIRTIO_SND_PCM_RATE_48000
        {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_NOT_SUPP;
        }
        if params.period_bytes == 0
            || params.buffer_bytes < params.period_bytes
            || !(params.period_bytes as usize).is_multiple_of(VTX_SND_FRAME_BYTES)
            || !(params.buffer_bytes as usize).is_multiple_of(VTX_SND_FRAME_BYTES)
        {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_BAD_MSG;
        }
        self.params = params;
        self.pcm_state = VtxPcmState::ParamsSet;
        self.stats.ctrl_requests_ok = self.stats.ctrl_requests_ok.saturating_add(1);
        VIRTIO_SND_S_OK
    }

    /// Executes `VIRTIO_SND_R_PCM_PREPARE` on `stream_id`.
    pub fn control_pcm_prepare(&mut self, stream_id: u32) -> u32 {
        if stream_id != 0 {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_BAD_MSG;
        }
        match self.pcm_state {
            VtxPcmState::ParamsSet | VtxPcmState::Prepared | VtxPcmState::Stopped => {
                self.pcm_state = VtxPcmState::Prepared;
                self.stats.ctrl_requests_ok = self.stats.ctrl_requests_ok.saturating_add(1);
                VIRTIO_SND_S_OK
            }
            _ => {
                self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                VIRTIO_SND_S_IO_ERR
            }
        }
    }

    /// Executes `VIRTIO_SND_R_PCM_START` on `stream_id`.
    pub fn control_pcm_start(&mut self, stream_id: u32) -> u32 {
        if stream_id != 0 {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_BAD_MSG;
        }
        match self.pcm_state {
            VtxPcmState::Prepared | VtxPcmState::Stopped => {
                self.pcm_state = VtxPcmState::Running;
                self.stats.ctrl_requests_ok = self.stats.ctrl_requests_ok.saturating_add(1);
                VIRTIO_SND_S_OK
            }
            _ => {
                self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                VIRTIO_SND_S_IO_ERR
            }
        }
    }

    /// Executes `VIRTIO_SND_R_PCM_STOP` on `stream_id`.
    pub fn control_pcm_stop(&mut self, stream_id: u32) -> u32 {
        if stream_id != 0 {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_BAD_MSG;
        }
        if self.pcm_state == VtxPcmState::Running {
            self.pcm_state = VtxPcmState::Stopped;
            self.stats.ctrl_requests_ok = self.stats.ctrl_requests_ok.saturating_add(1);
            VIRTIO_SND_S_OK
        } else {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            VIRTIO_SND_S_IO_ERR
        }
    }

    /// Executes `VIRTIO_SND_R_PCM_RELEASE` on `stream_id`.
    pub fn control_pcm_release(&mut self, stream_id: u32) -> u32 {
        if stream_id != 0 {
            self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
            return VIRTIO_SND_S_BAD_MSG;
        }
        match self.pcm_state {
            VtxPcmState::ParamsSet | VtxPcmState::Prepared | VtxPcmState::Stopped => {
                self.pcm_state = VtxPcmState::Idle;
                self.ring_head = 0;
                self.ring_len = 0;
                self.stats.ctrl_requests_ok = self.stats.ctrl_requests_ok.saturating_add(1);
                VIRTIO_SND_S_OK
            }
            _ => {
                self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                VIRTIO_SND_S_IO_ERR
            }
        }
    }

    /// Zero-allocation TX PCM submission: validates stream state (`Running`), frame alignment,
    /// and bounded length, appends PCM samples into the inline ring, and updates CRC32/energy.
    pub fn submit_tx_pcm(&mut self, stream_id: u32, pcm: &[u8]) -> u32 {
        if stream_id != 0
            || pcm.is_empty()
            || pcm.len() > VTX_SND_MAX_TX_BYTES
            || !pcm.len().is_multiple_of(VTX_SND_FRAME_BYTES)
        {
            self.stats.rejected_out_of_state = self.stats.rejected_out_of_state.saturating_add(1);
            return VIRTIO_SND_S_BAD_MSG;
        }
        if self.pcm_state != VtxPcmState::Running {
            self.stats.rejected_out_of_state = self.stats.rejected_out_of_state.saturating_add(1);
            return VIRTIO_SND_S_IO_ERR;
        }
        if pcm.len() > VTX_SND_RING_BYTES - self.ring_len {
            self.stats.tx_dropped_full = self.stats.tx_dropped_full.saturating_add(1);
            return VIRTIO_SND_S_IO_ERR;
        }

        let tail = (self.ring_head + self.ring_len) % VTX_SND_RING_BYTES;
        let first = pcm.len().min(VTX_SND_RING_BYTES - tail);
        self.ring[tail..tail + first].copy_from_slice(&pcm[..first]);
        if first < pcm.len() {
            self.ring[..pcm.len() - first].copy_from_slice(&pcm[first..]);
        }
        self.ring_len += pcm.len();

        let mut peak = 0u16;
        let mut energy = 0u64;
        for sample_bytes in pcm.as_chunks::<2>().0 {
            let abs = i16::from_le_bytes(*sample_bytes).unsigned_abs();
            if abs > peak {
                peak = abs;
            }
            energy = energy.saturating_add(u64::from(abs));
        }
        self.last_tx_crc32 = crc32_ieee(pcm);
        self.last_tx_peak = peak;
        self.total_energy = self.total_energy.saturating_add(energy);
        self.stats.tx_xfers_ok = self.stats.tx_xfers_ok.saturating_add(1);
        self.stats.tx_frames_ok = self
            .stats
            .tx_frames_ok
            .saturating_add((pcm.len() / VTX_SND_FRAME_BYTES) as u64);
        self.stats.tx_bytes_ok = self.stats.tx_bytes_ok.saturating_add(pcm.len() as u64);
        VIRTIO_SND_S_OK
    }

    /// Drains buffered stereo S16LE 48 kHz PCM frames from the inline TX ring directly into
    /// CranOS's [`Mixer`] with zero heap allocations, returning total bytes pushed.
    pub fn drain_into_mixer(&mut self, now_ns: u64, owner: Source, mixer: &mut Mixer) -> usize {
        let max_chunk = (CHUNK_FRAMES * VTX_SND_FRAME_BYTES).min(VTX_SND_MAX_TX_BYTES);
        let mut chunk = [0u8; VTX_SND_MAX_TX_BYTES];
        let mut pushed = 0usize;
        while self.ring_len >= VTX_SND_FRAME_BYTES {
            let take = (self.ring_len.min(max_chunk)) & !(VTX_SND_FRAME_BYTES - 1);
            if take == 0 {
                break;
            }
            let first = take.min(VTX_SND_RING_BYTES - self.ring_head);
            chunk[..first].copy_from_slice(&self.ring[self.ring_head..self.ring_head + first]);
            if first < take {
                chunk[first..take].copy_from_slice(&self.ring[..take - first]);
            }
            match mixer.write(now_ns, owner, &chunk[..take]) {
                Some(n) if n == take => {
                    self.ring_head = (self.ring_head + take) % VTX_SND_RING_BYTES;
                    self.ring_len -= take;
                    pushed += take;
                }
                _ => break,
            }
        }
        pushed
    }

    fn selected_queue(&self) -> Option<&VtxVirtioSndQueue> {
        self.queues.get(self.queue_sel as usize)
    }

    fn selected_queue_mut(&mut self) -> Option<&mut VtxVirtioSndQueue> {
        self.queues.get_mut(self.queue_sel as usize)
    }

    fn config_read_byte(&self, off: usize) -> u8 {
        // virtio_snd_config: { jacks: u32 = 0, streams: u32 = 1, chmaps: u32 = 1 }
        let mut cfg = [0u8; 12];
        cfg[4..8].copy_from_slice(&1u32.to_le_bytes());
        cfg[8..12].copy_from_slice(&1u32.to_le_bytes());
        cfg.get(off).copied().unwrap_or(0)
    }

    /// Handles a guest MMIO read at `offset` (`0..0x1000`) of `width` bytes (`1`, `2`, or `4`).
    pub fn mmio_read(&self, offset: u64, width: u8) -> u32 {
        if offset >= REG_CONFIG_BASE {
            let base = (offset - REG_CONFIG_BASE) as usize;
            let n = usize::from(width.clamp(1, 4));
            let mut val = 0u32;
            for i in 0..n {
                val |= u32::from(self.config_read_byte(base + i)) << (i * 8);
            }
            return val;
        }
        match offset {
            REG_MAGIC_VALUE => VIRTIO_MMIO_MAGIC,
            REG_VERSION => VIRTIO_MMIO_VERSION_MODERN,
            REG_DEVICE_ID => VIRTIO_DEVICE_ID_SND,
            REG_VENDOR_ID => VIRTIO_VENDOR_ID_CRANOS,
            REG_DEVICE_FEATURES => match self.device_features_sel {
                0 => 0,
                1 => (VIRTIO_F_VERSION_1 >> 32) as u32,
                _ => 0,
            },
            REG_QUEUE_NUM_MAX => {
                if self.selected_queue().is_some() {
                    VTX_SND_QUEUE_MAX
                } else {
                    0
                }
            }
            REG_QUEUE_READY => self.selected_queue().map_or(0, |q| u32::from(q.ready)),
            REG_INTERRUPT_STATUS => self.interrupt_status,
            REG_STATUS => self.status,
            REG_CONFIG_GENERATION => self.config_generation,
            _ => 0,
        }
    }

    /// Handles a guest MMIO write at `offset` (`0..0x1000`), returning any queue notify trigger
    /// and updated IOAPIC IRQ level.
    pub fn mmio_write(&mut self, offset: u64, _width: u8, val: u32) -> VtxVirtioSndMmioEffect {
        let mut notify_queue = None;
        match offset {
            REG_DEVICE_FEATURES_SEL => self.device_features_sel = val,
            REG_DRIVER_FEATURES_SEL => self.driver_features_sel = val,
            REG_DRIVER_FEATURES => match self.driver_features_sel {
                0 => {
                    self.driver_features =
                        (self.driver_features & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
                1 => {
                    self.driver_features =
                        (self.driver_features & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
                _ => {}
            },
            REG_QUEUE_SEL => self.queue_sel = val,
            REG_QUEUE_NUM => {
                if let Some(q) = self.selected_queue_mut() {
                    q.num = val.min(VTX_SND_QUEUE_MAX);
                }
            }
            REG_QUEUE_READY => {
                if let Some(q) = self.selected_queue_mut() {
                    q.ready = (val & 1) != 0;
                    if !q.ready {
                        q.last_avail_idx = 0;
                        q.used_idx = 0;
                    }
                }
            }
            REG_QUEUE_NOTIFY => {
                if val <= VTX_SND_QUEUE_RX {
                    notify_queue = Some(val);
                }
            }
            REG_INTERRUPT_ACK => {
                self.interrupt_status &= !val;
            }
            REG_STATUS => {
                if val == 0 {
                    self.reset();
                } else {
                    self.status = val;
                }
            }
            REG_QUEUE_DESC_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_gpa = (q.desc_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DESC_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.desc_gpa = (q.desc_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DRIVER_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.driver_gpa = (q.driver_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DRIVER_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.driver_gpa = (q.driver_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            REG_QUEUE_DEVICE_LOW => {
                if let Some(q) = self.selected_queue_mut() {
                    q.device_gpa = (q.device_gpa & 0xFFFF_FFFF_0000_0000) | u64::from(val);
                }
            }
            REG_QUEUE_DEVICE_HIGH => {
                if let Some(q) = self.selected_queue_mut() {
                    q.device_gpa = (q.device_gpa & 0x0000_0000_FFFF_FFFF) | (u64::from(val) << 32);
                }
            }
            _ => {}
        }
        VtxVirtioSndMmioEffect {
            notify_queue,
            irq_level: self.irq_level(),
        }
    }

    /// Processes available requests on `VTX_SND_QUEUE_CONTROL` (`Queue 0`) using stack-only buffers.
    pub fn process_control_queue<R, W>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioSndProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        self.process_queue_inner(VTX_SND_QUEUE_CONTROL, &mut read_gpa, &mut write_gpa)
    }

    /// Processes available PCM playback transfers on `VTX_SND_QUEUE_TX` (`Queue 2`) using
    /// stack-only buffers (zero heap allocations on steady-state playback).
    pub fn process_tx_queue<R, W>(
        &mut self,
        mut read_gpa: R,
        mut write_gpa: W,
    ) -> VtxVirtioSndProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        self.process_queue_inner(VTX_SND_QUEUE_TX, &mut read_gpa, &mut write_gpa)
    }

    fn process_queue_inner<R, W>(
        &mut self,
        queue_idx: u32,
        read_gpa: &mut R,
        write_gpa: &mut W,
    ) -> VtxVirtioSndProcessResult
    where
        R: FnMut(u64, &mut [u8]) -> bool,
        W: FnMut(u64, &[u8]) -> bool,
    {
        let mut out = VtxVirtioSndProcessResult {
            processed: 0,
            malformed: 0,
            irq_level: self.irq_level(),
        };
        if (self.status & VIRTIO_STATUS_DRIVER_OK) == 0 {
            return out;
        }
        let Some(&q_copy) = self.queues.get(queue_idx as usize) else {
            return out;
        };
        if !q_copy.ready
            || q_copy.num == 0
            || q_copy.num > VTX_SND_QUEUE_MAX
            || !q_copy.num.is_power_of_two()
            || q_copy.desc_gpa == 0
            || q_copy.driver_gpa == 0
            || q_copy.device_gpa == 0
        {
            return out;
        }

        let mut avail_hdr = [0u8; 4];
        if !read_gpa(q_copy.driver_gpa, &mut avail_hdr) {
            self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
            out.malformed += 1;
            return out;
        }
        let avail_idx = u16::from_le_bytes([avail_hdr[2], avail_hdr[3]]);
        let mut last_avail = q_copy.last_avail_idx;
        let mut used_idx = q_copy.used_idx;
        let q_num = q_copy.num as u16;
        let pending = avail_idx.wrapping_sub(last_avail).min(q_num);

        // Stack-only scratch buffers keep both control and TX PCM paths 100% zero-alloc!
        let mut req_buf = [0u8; 8 + VTX_SND_MAX_TX_BYTES];
        let mut resp_buf = [0u8; 40];

        for _ in 0..pending {
            let avail_slot = u64::from(last_avail % q_num);
            last_avail = last_avail.wrapping_add(1);
            let mut head_bytes = [0u8; 2];
            if !read_gpa(q_copy.driver_gpa + 4 + avail_slot * 2, &mut head_bytes) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            let head = u16::from_le_bytes(head_bytes);
            if head >= q_num {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let mut cur = head;
            let mut visited_mask = 0u64;
            let mut steps = 0usize;
            let mut req_len = 0usize;
            let mut seen_write_desc = false;
            let mut write_descs = [(0u64, 0u32); VTX_SND_MAX_CHAIN_DESCS];
            let mut write_desc_count = 0usize;
            let mut chain_ok = true;

            loop {
                if steps >= VTX_SND_MAX_CHAIN_DESCS || cur >= q_num {
                    chain_ok = false;
                    break;
                }
                let bit = 1u64 << cur;
                if (visited_mask & bit) != 0 {
                    chain_ok = false;
                    break;
                }
                visited_mask |= bit;
                steps += 1;

                let mut raw_desc = [0u8; 16];
                if !read_gpa(q_copy.desc_gpa + u64::from(cur) * 16, &mut raw_desc) {
                    chain_ok = false;
                    break;
                }
                let addr = u64::from_le_bytes(raw_desc[0..8].try_into().unwrap());
                let len = u32::from_le_bytes(raw_desc[8..12].try_into().unwrap());
                let flags = u16::from_le_bytes(raw_desc[12..14].try_into().unwrap());
                let next = u16::from_le_bytes(raw_desc[14..16].try_into().unwrap());

                if (flags & VIRTQ_DESC_F_INDIRECT) != 0 || addr == 0 || len == 0 {
                    chain_ok = false;
                    break;
                }
                if (flags & VIRTQ_DESC_F_WRITE) != 0 {
                    seen_write_desc = true;
                    if write_desc_count >= VTX_SND_MAX_CHAIN_DESCS {
                        chain_ok = false;
                        break;
                    }
                    write_descs[write_desc_count] = (addr, len);
                    write_desc_count += 1;
                } else {
                    if seen_write_desc {
                        chain_ok = false;
                        break;
                    }
                    let dlen = len as usize;
                    if req_len.saturating_add(dlen) > req_buf.len() {
                        chain_ok = false;
                        break;
                    }
                    if !read_gpa(addr, &mut req_buf[req_len..req_len + dlen]) {
                        chain_ok = false;
                        break;
                    }
                    req_len += dlen;
                }

                if (flags & VIRTQ_DESC_F_NEXT) == 0 {
                    break;
                }
                cur = next;
            }

            if !chain_ok || req_len < 4 || write_desc_count == 0 {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let resp_total = if queue_idx == VTX_SND_QUEUE_CONTROL {
                self.handle_control_msg(&req_buf[..req_len], &mut resp_buf)
            } else if queue_idx == VTX_SND_QUEUE_TX {
                if req_len < 8 {
                    self.stats.rejected_out_of_state =
                        self.stats.rejected_out_of_state.saturating_add(1);
                    resp_buf[0..4].copy_from_slice(&VIRTIO_SND_S_BAD_MSG.to_le_bytes());
                    resp_buf[4..8].copy_from_slice(&0u32.to_le_bytes());
                } else {
                    let stream_id = u32::from_le_bytes(req_buf[0..4].try_into().unwrap());
                    let st = self.submit_tx_pcm(stream_id, &req_buf[8..req_len]);
                    resp_buf[0..4].copy_from_slice(&st.to_le_bytes());
                    resp_buf[4..8].copy_from_slice(&(self.ring_len as u32).to_le_bytes());
                }
                8
            } else {
                resp_buf[0..4].copy_from_slice(&VIRTIO_SND_S_NOT_SUPP.to_le_bytes());
                4
            };

            let mut written_total = 0usize;
            let mut write_ok = true;
            for &(w_addr, w_len) in &write_descs[..write_desc_count] {
                if written_total >= resp_total {
                    break;
                }
                let take = (resp_total - written_total).min(w_len as usize);
                if !write_gpa(w_addr, &resp_buf[written_total..written_total + take]) {
                    write_ok = false;
                    break;
                }
                written_total += take;
            }
            if !write_ok || written_total < 4 {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }

            let used_slot = u64::from(used_idx % q_num);
            let mut used_elem = [0u8; 8];
            used_elem[0..4].copy_from_slice(&u32::from(head).to_le_bytes());
            used_elem[4..8].copy_from_slice(&(written_total as u32).to_le_bytes());
            if !write_gpa(q_copy.device_gpa + 4 + used_slot * 8, &used_elem) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            used_idx = used_idx.wrapping_add(1);
            if !write_gpa(q_copy.device_gpa + 2, &used_idx.to_le_bytes()) {
                self.stats.malformed_chains = self.stats.malformed_chains.saturating_add(1);
                out.malformed += 1;
                continue;
            }
            self.interrupt_status |= 1;
            out.processed += 1;
        }

        self.queues[queue_idx as usize].last_avail_idx = last_avail;
        self.queues[queue_idx as usize].used_idx = used_idx;
        out.irq_level = self.irq_level();
        out
    }

    fn handle_control_msg(&mut self, req: &[u8], resp: &mut [u8; 40]) -> usize {
        let code = u32::from_le_bytes(req[0..4].try_into().unwrap());
        match code {
            VIRTIO_SND_R_PCM_INFO => {
                // Request: code(4), start_id(4), count(4), size(4) = 16B
                if req.len() < 16 {
                    self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                    resp[0..4].copy_from_slice(&VIRTIO_SND_S_BAD_MSG.to_le_bytes());
                    return 4;
                }
                let start_id = u32::from_le_bytes(req[4..8].try_into().unwrap());
                let count = u32::from_le_bytes(req[8..12].try_into().unwrap());
                if start_id != 0 || count != 1 {
                    self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                    resp[0..4].copy_from_slice(&VIRTIO_SND_S_BAD_MSG.to_le_bytes());
                    return 4;
                }
                // Response: status(4) + virtio_snd_pcm_info(32) = 36B
                resp.fill(0);
                resp[0..4].copy_from_slice(&VIRTIO_SND_S_OK.to_le_bytes());
                // hda_fn_nid(4)=0, features(4)=0, formats(8)=1<<S16, rates(8)=1<<48000,
                // direction=OUTPUT, channels_min=2, channels_max=2
                let fmts: u64 = 1u64 << VIRTIO_SND_PCM_FMT_S16;
                let rates: u64 = 1u64 << VIRTIO_SND_PCM_RATE_48000;
                resp[12..20].copy_from_slice(&fmts.to_le_bytes());
                resp[20..28].copy_from_slice(&rates.to_le_bytes());
                resp[28] = VIRTIO_SND_D_OUTPUT;
                resp[29] = VTX_SND_CHANNELS;
                resp[30] = VTX_SND_CHANNELS;
                self.stats.ctrl_requests_ok = self.stats.ctrl_requests_ok.saturating_add(1);
                36
            }
            VIRTIO_SND_R_PCM_SET_PARAMS => {
                // Request: code(4), stream_id(4), buffer_bytes(4), period_bytes(4),
                //          features(4), channels(1), format(1), rate(1), padding(1) = 24B
                if req.len() < 24 {
                    self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                    resp[0..4].copy_from_slice(&VIRTIO_SND_S_BAD_MSG.to_le_bytes());
                    return 4;
                }
                let stream_id = u32::from_le_bytes(req[4..8].try_into().unwrap());
                let params = VtxPcmParams {
                    buffer_bytes: u32::from_le_bytes(req[8..12].try_into().unwrap()),
                    period_bytes: u32::from_le_bytes(req[12..16].try_into().unwrap()),
                    features: u32::from_le_bytes(req[16..20].try_into().unwrap()),
                    channels: req[20],
                    format: req[21],
                    rate: req[22],
                };
                let st = self.control_pcm_set_params(stream_id, params);
                resp[0..4].copy_from_slice(&st.to_le_bytes());
                4
            }
            VIRTIO_SND_R_PCM_PREPARE
            | VIRTIO_SND_R_PCM_START
            | VIRTIO_SND_R_PCM_STOP
            | VIRTIO_SND_R_PCM_RELEASE => {
                if req.len() < 8 {
                    self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                    resp[0..4].copy_from_slice(&VIRTIO_SND_S_BAD_MSG.to_le_bytes());
                    return 4;
                }
                let stream_id = u32::from_le_bytes(req[4..8].try_into().unwrap());
                let st = match code {
                    VIRTIO_SND_R_PCM_PREPARE => self.control_pcm_prepare(stream_id),
                    VIRTIO_SND_R_PCM_START => self.control_pcm_start(stream_id),
                    VIRTIO_SND_R_PCM_STOP => self.control_pcm_stop(stream_id),
                    VIRTIO_SND_R_PCM_RELEASE => self.control_pcm_release(stream_id),
                    _ => unreachable!(),
                };
                resp[0..4].copy_from_slice(&st.to_le_bytes());
                4
            }
            _ => {
                self.stats.ctrl_requests_err = self.stats.ctrl_requests_err.saturating_add(1);
                resp[0..4].copy_from_slice(&VIRTIO_SND_S_NOT_SUPP.to_le_bytes());
                4
            }
        }
    }

    /// Captures a complete CRC32-authenticated [`VtxVirtioSndSnapshot`] (`CRNVTXA1`).
    pub fn capture_snapshot(&self) -> VtxVirtioSndSnapshot {
        let mut ring_bytes = Vec::with_capacity(self.ring_len);
        if self.ring_len > 0 {
            let first = self.ring_len.min(VTX_SND_RING_BYTES - self.ring_head);
            ring_bytes.extend_from_slice(&self.ring[self.ring_head..self.ring_head + first]);
            if first < self.ring_len {
                ring_bytes.extend_from_slice(&self.ring[..self.ring_len - first]);
            }
        }
        VtxVirtioSndSnapshot {
            mmio_base: self.mmio_base,
            gsi: self.gsi,
            device_features_sel: self.device_features_sel,
            driver_features_sel: self.driver_features_sel,
            driver_features: self.driver_features,
            queue_sel: self.queue_sel,
            queues: self.queues,
            interrupt_status: self.interrupt_status,
            status: self.status,
            config_generation: self.config_generation,
            pcm_state: self.pcm_state,
            params: self.params,
            ring_bytes,
            last_tx_crc32: self.last_tx_crc32,
            last_tx_peak: self.last_tx_peak,
            total_energy: self.total_energy,
            stats: self.stats,
        }
    }

    /// Restores full transport, PCM state, ring buffer, and telemetry from a decoded snapshot.
    pub fn restore_snapshot(
        &mut self,
        snap: &VtxVirtioSndSnapshot,
    ) -> Result<(), VtxVirtioSndSnapshotError> {
        if snap.ring_bytes.len() > VTX_SND_RING_BYTES {
            return Err(VtxVirtioSndSnapshotError::InvalidPayload);
        }
        self.mmio_base = snap.mmio_base;
        self.gsi = snap.gsi;
        self.device_features_sel = snap.device_features_sel;
        self.driver_features_sel = snap.driver_features_sel;
        self.driver_features = snap.driver_features;
        self.queue_sel = snap.queue_sel;
        self.queues = snap.queues;
        self.interrupt_status = snap.interrupt_status;
        self.status = snap.status;
        self.config_generation = snap.config_generation;
        self.pcm_state = snap.pcm_state;
        self.params = snap.params;
        self.ring.fill(0);
        self.ring[..snap.ring_bytes.len()].copy_from_slice(&snap.ring_bytes);
        self.ring_head = 0;
        self.ring_len = snap.ring_bytes.len();
        self.last_tx_crc32 = snap.last_tx_crc32;
        self.last_tx_peak = snap.last_tx_peak;
        self.total_energy = snap.total_energy;
        self.stats = snap.stats;
        Ok(())
    }
}

/// Errors decoding or restoring a [`VtxVirtioSndSnapshot`] (`CRNVTXA1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VtxVirtioSndSnapshotError {
    TooShort,
    BadMagic,
    UnsupportedVersion(u32),
    CrcMismatch { expected: u32, actual: u32 },
    InvalidPayload,
}

/// CRC32-authenticated snapshot of a [`VtxVirtioSnd`] device (`CRNVTXA1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxVirtioSndSnapshot {
    pub mmio_base: u64,
    pub gsi: u8,
    pub device_features_sel: u32,
    pub driver_features_sel: u32,
    pub driver_features: u64,
    pub queue_sel: u32,
    pub queues: [VtxVirtioSndQueue; 4],
    pub interrupt_status: u32,
    pub status: u32,
    pub config_generation: u32,
    pub pcm_state: VtxPcmState,
    pub params: VtxPcmParams,
    pub ring_bytes: Vec<u8>,
    pub last_tx_crc32: u32,
    pub last_tx_peak: u16,
    pub total_energy: u64,
    pub stats: VtxVirtioSndStats,
}

fn push_snd_queue(out: &mut Vec<u8>, q: &VtxVirtioSndQueue) {
    out.extend_from_slice(&q.num.to_le_bytes());
    out.push(u8::from(q.ready));
    out.extend_from_slice(&q.desc_gpa.to_le_bytes());
    out.extend_from_slice(&q.driver_gpa.to_le_bytes());
    out.extend_from_slice(&q.device_gpa.to_le_bytes());
    out.extend_from_slice(&q.last_avail_idx.to_le_bytes());
    out.extend_from_slice(&q.used_idx.to_le_bytes());
}

fn take_bytes<'a>(slice: &mut &'a [u8], n: usize) -> Result<&'a [u8], VtxVirtioSndSnapshotError> {
    if slice.len() < n {
        return Err(VtxVirtioSndSnapshotError::TooShort);
    }
    let (head, rest) = slice.split_at(n);
    *slice = rest;
    Ok(head)
}

fn take_u8(s: &mut &[u8]) -> Result<u8, VtxVirtioSndSnapshotError> {
    Ok(take_bytes(s, 1)?[0])
}

fn take_u16(s: &mut &[u8]) -> Result<u16, VtxVirtioSndSnapshotError> {
    Ok(u16::from_le_bytes(take_bytes(s, 2)?.try_into().unwrap()))
}

fn take_u32(s: &mut &[u8]) -> Result<u32, VtxVirtioSndSnapshotError> {
    Ok(u32::from_le_bytes(take_bytes(s, 4)?.try_into().unwrap()))
}

fn take_u64(s: &mut &[u8]) -> Result<u64, VtxVirtioSndSnapshotError> {
    Ok(u64::from_le_bytes(take_bytes(s, 8)?.try_into().unwrap()))
}

fn read_snd_queue(s: &mut &[u8]) -> Result<VtxVirtioSndQueue, VtxVirtioSndSnapshotError> {
    let num = take_u32(s)?;
    let ready = match take_u8(s)? {
        0 => false,
        1 => true,
        _ => return Err(VtxVirtioSndSnapshotError::InvalidPayload),
    };
    Ok(VtxVirtioSndQueue {
        num,
        ready,
        desc_gpa: take_u64(s)?,
        driver_gpa: take_u64(s)?,
        device_gpa: take_u64(s)?,
        last_avail_idx: take_u16(s)?,
        used_idx: take_u16(s)?,
    })
}

impl VtxVirtioSndSnapshot {
    /// Serializes this snapshot into the CRC32-authenticated `CRNVTXA1` binary format.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(320 + self.ring_bytes.len());
        out.extend_from_slice(&VTX_SND_SNAPSHOT_MAGIC);
        out.extend_from_slice(&VTX_SND_SNAPSHOT_VERSION.to_le_bytes());
        out.extend_from_slice(&self.mmio_base.to_le_bytes());
        out.push(self.gsi);
        out.extend_from_slice(&self.device_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features_sel.to_le_bytes());
        out.extend_from_slice(&self.driver_features.to_le_bytes());
        out.extend_from_slice(&self.queue_sel.to_le_bytes());
        for q in &self.queues {
            push_snd_queue(&mut out, q);
        }
        out.extend_from_slice(&self.interrupt_status.to_le_bytes());
        out.extend_from_slice(&self.status.to_le_bytes());
        out.extend_from_slice(&self.config_generation.to_le_bytes());
        out.push(self.pcm_state as u8);
        out.extend_from_slice(&self.params.buffer_bytes.to_le_bytes());
        out.extend_from_slice(&self.params.period_bytes.to_le_bytes());
        out.extend_from_slice(&self.params.features.to_le_bytes());
        out.push(self.params.channels);
        out.push(self.params.format);
        out.push(self.params.rate);
        out.extend_from_slice(&(self.ring_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.ring_bytes);
        out.extend_from_slice(&self.last_tx_crc32.to_le_bytes());
        out.extend_from_slice(&self.last_tx_peak.to_le_bytes());
        out.extend_from_slice(&self.total_energy.to_le_bytes());
        out.extend_from_slice(&self.stats.ctrl_requests_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.ctrl_requests_err.to_le_bytes());
        out.extend_from_slice(&self.stats.tx_xfers_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.tx_frames_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.tx_bytes_ok.to_le_bytes());
        out.extend_from_slice(&self.stats.tx_dropped_full.to_le_bytes());
        out.extend_from_slice(&self.stats.rejected_out_of_state.to_le_bytes());
        out.extend_from_slice(&self.stats.malformed_chains.to_le_bytes());
        let crc = crc32_ieee(&out);
        out.extend_from_slice(&crc.to_le_bytes());
        out
    }

    /// Decodes and verifies a CRC32-authenticated `CRNVTXA1` snapshot blob.
    pub fn decode(bytes: &[u8]) -> Result<Self, VtxVirtioSndSnapshotError> {
        if bytes.len() < 16 {
            return Err(VtxVirtioSndSnapshotError::TooShort);
        }
        if bytes[0..8] != VTX_SND_SNAPSHOT_MAGIC {
            return Err(VtxVirtioSndSnapshotError::BadMagic);
        }
        let crc_off = bytes.len() - 4;
        let expected = u32::from_le_bytes(bytes[crc_off..].try_into().unwrap());
        let actual = crc32_ieee(&bytes[..crc_off]);
        if expected != actual {
            return Err(VtxVirtioSndSnapshotError::CrcMismatch { expected, actual });
        }
        let mut s = &bytes[8..crc_off];
        let version = take_u32(&mut s)?;
        if version != VTX_SND_SNAPSHOT_VERSION {
            return Err(VtxVirtioSndSnapshotError::UnsupportedVersion(version));
        }
        let mmio_base = take_u64(&mut s)?;
        let gsi = take_u8(&mut s)?;
        let device_features_sel = take_u32(&mut s)?;
        let driver_features_sel = take_u32(&mut s)?;
        let driver_features = take_u64(&mut s)?;
        let queue_sel = take_u32(&mut s)?;
        let queues = [
            read_snd_queue(&mut s)?,
            read_snd_queue(&mut s)?,
            read_snd_queue(&mut s)?,
            read_snd_queue(&mut s)?,
        ];
        let interrupt_status = take_u32(&mut s)?;
        let status = take_u32(&mut s)?;
        let config_generation = take_u32(&mut s)?;
        let pcm_state = VtxPcmState::from_u8(take_u8(&mut s)?)
            .ok_or(VtxVirtioSndSnapshotError::InvalidPayload)?;
        let params = VtxPcmParams {
            buffer_bytes: take_u32(&mut s)?,
            period_bytes: take_u32(&mut s)?,
            features: take_u32(&mut s)?,
            channels: take_u8(&mut s)?,
            format: take_u8(&mut s)?,
            rate: take_u8(&mut s)?,
        };
        let rlen = take_u32(&mut s)? as usize;
        if rlen > VTX_SND_RING_BYTES {
            return Err(VtxVirtioSndSnapshotError::InvalidPayload);
        }
        let ring_bytes = take_bytes(&mut s, rlen)?.to_vec();
        let last_tx_crc32 = take_u32(&mut s)?;
        let last_tx_peak = take_u16(&mut s)?;
        let total_energy = take_u64(&mut s)?;
        let stats = VtxVirtioSndStats {
            ctrl_requests_ok: take_u64(&mut s)?,
            ctrl_requests_err: take_u64(&mut s)?,
            tx_xfers_ok: take_u64(&mut s)?,
            tx_frames_ok: take_u64(&mut s)?,
            tx_bytes_ok: take_u64(&mut s)?,
            tx_dropped_full: take_u64(&mut s)?,
            rejected_out_of_state: take_u64(&mut s)?,
            malformed_chains: take_u64(&mut s)?,
        };
        if !s.is_empty() {
            return Err(VtxVirtioSndSnapshotError::InvalidPayload);
        }
        Ok(Self {
            mmio_base,
            gsi,
            device_features_sel,
            driver_features_sel,
            driver_features,
            queue_sel,
            queues,
            interrupt_status,
            status,
            config_generation,
            pcm_state,
            params,
            ring_bytes,
            last_tx_crc32,
            last_tx_peak,
            total_energy,
            stats,
        })
    }
}

// ============================================================================
// Multi-Core Parallel Execution Plan, Deterministic Audio Tones & Mixer Bridge
// ============================================================================

/// Half-period in samples at 48 kHz for Container A's ~444 Hz tone (`48000 / 108`).
pub const VTX_MP_TONE_A_HALF_PERIOD: usize = 54;
/// Left-channel amplitude for Container A's stereo S16LE tone.
pub const VTX_MP_TONE_A_AMP_L: i16 = 10_000;
/// Right-channel amplitude for Container A's stereo S16LE tone.
pub const VTX_MP_TONE_A_AMP_R: i16 = 8_000;

/// Half-period in samples at 48 kHz for Container B's ~889 Hz tone (`48000 / 54`).
pub const VTX_MP_TONE_B_HALF_PERIOD: usize = 27;
/// Left-channel amplitude for Container B's stereo S16LE tone.
pub const VTX_MP_TONE_B_AMP_L: i16 = 9_000;
/// Right-channel amplitude for Container B's stereo S16LE tone.
pub const VTX_MP_TONE_B_AMP_R: i16 = 7_000;

/// Ring-3 multi-core probe `VMCALL`: checkpoint base Linux Zygote (`rdi = rw_base_va`).
pub const VTX_MP_VMCALL_CHECKPOINT: u64 = 0xC4A0_0400;
/// Ring-3 multi-core probe `VMCALL`: submit stereo S16LE PCM buffer (`rdi = pcm_va`, `rsi = bytes`).
/// Returns `((virtio_snd_status as u64) << 32) | (pcm_crc32 as u64)` in `rax`.
pub const VTX_MP_VMCALL_SND_TX: u64 = 0xC4A0_0401;
/// Ring-3 multi-core probe `VMCALL`: finish parallel container (`rdi = slot_id`, `rsi = mutated_state`, `rdx = pcm_crc32`).
pub const VTX_MP_VMCALL_DONE: u64 = 0xC4A0_0402;

/// Virtual address of the Ring-3 RW state scratch page (`0x0040_1000`).
pub const VTX_MP_RW_BASE_VA: u64 = 0x0040_1000;
/// Virtual address of the Ring-3 3840-byte stereo S16LE PCM buffer (`0x0040_2000`).
pub const VTX_MP_PCM_VA: u64 = 0x0040_2000;
/// Immutable base RAM sentinel planted before Zygote checkpoint (`"MPAU"` = `0x4D50_4155`).
pub const VTX_MP_BASE_SENTINEL: u64 = 0x4D50_4155;
/// XOR base mixed with `slot_id` by each parallel container into `[0x0040_1000]`.
pub const VTX_MP_STATE_XOR_BASE: u64 = 0x534E_4400;

/// Serial banner emitted by base Linux `/init` before Zygote checkpoint.
pub const VTX_MP_BASE_BANNER: &str = "CRANOS_VTX_MP_BASE_READY\n";
/// Serial banner emitted by parallel Container A on Core A.
pub const VTX_MP_A_BANNER: &str = "CRANOS_VTX_MP_A_OK\n";
/// Serial banner emitted by parallel Container B on Core B.
pub const VTX_MP_B_BANNER: &str = "CRANOS_VTX_MP_B_OK\n";

/// Deterministic stereo S16LE 48 kHz tone generator matching the Ring-3 guest assembly bit-for-bit.
pub fn generate_tone_pcm(half_period: usize, amp_l: i16, amp_r: i16, dst: &mut [u8]) -> u32 {
    let frames = dst.len() / VTX_SND_FRAME_BYTES;
    let mut cur_l = amp_l;
    let mut cur_r = amp_r;
    let mut rem = half_period.max(1);
    for i in 0..frames {
        let off = i * VTX_SND_FRAME_BYTES;
        dst[off..off + 2].copy_from_slice(&cur_l.to_le_bytes());
        dst[off + 2..off + 4].copy_from_slice(&cur_r.to_le_bytes());
        rem -= 1;
        if rem == 0 {
            cur_l = cur_l.wrapping_neg();
            cur_r = cur_r.wrapping_neg();
            rem = half_period.max(1);
        }
    }
    crc32_ieee(&dst[..frames * VTX_SND_FRAME_BYTES])
}

/// Computes the exact expected IEEE CRC32 for Container A's 960-frame ~444 Hz tone (`slot 0`)
/// and Container B's 960-frame ~889 Hz tone (`slot 1`).
pub fn expected_mp_tone_crcs() -> (u32, u32) {
    let mut a = [0u8; VTX_SND_PROBE_BYTES];
    let mut b = [0u8; VTX_SND_PROBE_BYTES];
    let crc_a = generate_tone_pcm(
        VTX_MP_TONE_A_HALF_PERIOD,
        VTX_MP_TONE_A_AMP_L,
        VTX_MP_TONE_A_AMP_R,
        &mut a,
    );
    let crc_b = generate_tone_pcm(
        VTX_MP_TONE_B_HALF_PERIOD,
        VTX_MP_TONE_B_AMP_L,
        VTX_MP_TONE_B_AMP_R,
        &mut b,
    );
    (crc_a, crc_b)
}

/// Result of mixing two [`VtxVirtioSnd`] streams through CranOS's [`Mixer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxAudioMixResult {
    pub bytes_from_a: usize,
    pub bytes_from_b: usize,
    pub frames_rendered: usize,
    pub mixed_peak: u16,
    pub mixed_crc32: u32,
    pub underruns: u64,
}

/// Drains Container A's and Container B's [`VtxVirtioSnd`] rings into CranOS's real-time
/// [`Mixer`], renders `VTX_SND_PROBE_FRAMES` (`960`) stereo frames, and returns peak/CRC32/underrun
/// verification metrics.
pub fn mix_two_virtio_snd_streams(
    snd_a: &mut VtxVirtioSnd,
    snd_b: &mut VtxVirtioSnd,
    now_ns: u64,
) -> VtxAudioMixResult {
    let mut mixer = Mixer::new();
    let src_a = Source::Process(1);
    let src_b = Source::Process(2);
    let _ = mixer.open(src_a);
    let _ = mixer.open(src_b);
    let bytes_from_a = snd_a.drain_into_mixer(now_ns, src_a, &mut mixer);
    let bytes_from_b = snd_b.drain_into_mixer(now_ns, src_b, &mut mixer);
    mixer.admit(now_ns, RESERVE);

    let mut out_frames = vec![[0i16; 2]; VTX_SND_PROBE_FRAMES];
    let mixed_peak = mixer.render_scaled(&mut out_frames, 100, false);
    let mut flat = Vec::with_capacity(VTX_SND_PROBE_BYTES);
    for [l, r] in &out_frames {
        flat.extend_from_slice(&l.to_le_bytes());
        flat.extend_from_slice(&r.to_le_bytes());
    }
    let mixed_crc32 = crc32_ieee(&flat);
    let underruns = mixer.underruns;
    let _ = mixer.close(src_a);
    let _ = mixer.close(src_b);

    VtxAudioMixResult {
        bytes_from_a,
        bytes_from_b,
        frames_rendered: out_frames.len(),
        mixed_peak,
        mixed_crc32,
        underruns,
    }
}

/// Computes the exact expected `(mixed_peak, mixed_crc32)` when Container A's 444 Hz tone and
/// Container B's 889 Hz tone are mixed together through [`Mixer`].
pub fn expected_mixed_audio_metrics() -> (u16, u32) {
    let mut snd_a = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);
    let mut snd_b = VtxVirtioSnd::new(VTX_SND_MMIO_GPA, VTX_SND_GSI);
    let params = VtxPcmParams {
        buffer_bytes: (VTX_SND_PROBE_BYTES * 2) as u32,
        period_bytes: VTX_SND_PROBE_BYTES as u32,
        features: 0,
        channels: VTX_SND_CHANNELS,
        format: VIRTIO_SND_PCM_FMT_S16,
        rate: VIRTIO_SND_PCM_RATE_48000,
    };
    for s in [&mut snd_a, &mut snd_b] {
        let _ = s.control_pcm_set_params(0, params);
        let _ = s.control_pcm_prepare(0);
        let _ = s.control_pcm_start(0);
    }
    let mut pcm_a = [0u8; VTX_SND_PROBE_BYTES];
    let mut pcm_b = [0u8; VTX_SND_PROBE_BYTES];
    let _ = generate_tone_pcm(
        VTX_MP_TONE_A_HALF_PERIOD,
        VTX_MP_TONE_A_AMP_L,
        VTX_MP_TONE_A_AMP_R,
        &mut pcm_a,
    );
    let _ = generate_tone_pcm(
        VTX_MP_TONE_B_HALF_PERIOD,
        VTX_MP_TONE_B_AMP_L,
        VTX_MP_TONE_B_AMP_R,
        &mut pcm_b,
    );
    let _ = snd_a.submit_tx_pcm(0, &pcm_a);
    let _ = snd_b.submit_tx_pcm(0, &pcm_b);
    let res = mix_two_virtio_snd_streams(&mut snd_a, &mut snd_b, 1_000_000);
    (res.mixed_peak, res.mixed_crc32)
}

/// Pure host-testable multi-core dispatch plan selecting which `smp::parallel_run` worker ranks
/// execute Container A and Container B based on available unreserved physical cores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VtxParallelPlan {
    pub parallel_workers: usize,
    pub worker_a: usize,
    pub worker_b: usize,
    pub dual_ap_mode: bool,
}

impl VtxParallelPlan {
    /// Plans parallel core placement:
    /// - `>= 3` unreserved cores: spawns 3 workers so **AP Core 1 (`worker 1`)** runs Container A
    ///   and **AP Core 2 (`worker 2`)** runs Container B simultaneously while BSP (`worker 0`)
    ///   coordinates.
    /// - `2` unreserved cores: spawns 2 workers so **BSP (`worker 0`)** runs Container A and
    ///   **AP Core 1 (`worker 1`)** runs Container B simultaneously.
    /// - `< 2` unreserved cores: returns `None` fail-closed.
    pub const fn for_unreserved_cores(unreserved_cores: usize) -> Option<Self> {
        if unreserved_cores >= 3 {
            Some(Self {
                parallel_workers: 3,
                worker_a: 1,
                worker_b: 2,
                dual_ap_mode: true,
            })
        } else if unreserved_cores == 2 {
            Some(Self {
                parallel_workers: 2,
                worker_a: 0,
                worker_b: 1,
                dual_ap_mode: false,
            })
        } else {
            None
        }
    }
}

/// Builds the static 64-bit Ring-3 Linux `/init` ELF exercised by `POST /vm/vtx_mp_snd_probe`.
///
/// Cold-boots once to `VTX_MP_VMCALL_CHECKPOINT`. Upon parallel CoW fork resume on two distinct
/// physical Intel cores (`eax = 0` on Core A, `eax = 1` on Core B):
/// 1. Mutates `[0x0040_1000] = sentinel ^ (VTX_MP_STATE_XOR_BASE + slot)` (EPT CoW split).
/// 2. Synthesizes 960 stereo S16LE frames (`3840` bytes) of ~444 Hz (slot 0) or ~889 Hz (slot 1)
///    into `0x0040_2000` (EPT CoW split).
/// 3. Submits the PCM buffer to its own `VtxVirtioSnd` via `VTX_MP_VMCALL_SND_TX` -> `r14 = crc32`.
/// 4. Prints `CRANOS_VTX_MP_A_OK\n` (slot 0) or `CRANOS_VTX_MP_B_OK\n` (slot 1) + `TCSBRK`.
/// 5. Exits via `VTX_MP_VMCALL_DONE(slot, mutated_state, (snd_status<<32)|pcm_crc32)`.
pub fn build_vtx_mp_init_elf() -> Vec<u8> {
    const BASE_VADDR: u64 = 0x0040_0000;
    const ELF_HDR_LEN: usize = 64;
    const PHDR_LEN: usize = 56;
    const PHDR_COUNT: usize = 2;
    const CODE_OFF: usize = ELF_HDR_LEN + PHDR_LEN * PHDR_COUNT; // 0xB0

    let base_msg = VTX_MP_BASE_BANNER.as_bytes();
    let msg_a = VTX_MP_A_BANNER.as_bytes();
    let msg_b = VTX_MP_B_BANNER.as_bytes();

    // Label IDs: 0=base_msg, 1=msg_a, 2=msg_b
    let mut c = Vec::with_capacity(512);
    let mut patches: Vec<(usize, usize, usize)> = Vec::new();
    let emit_lea_rsi = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x48, 0x8D, 0x35, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };
    let emit_lea_r9 = |c: &mut Vec<u8>, patches: &mut Vec<(usize, usize, usize)>, label: usize| {
        c.extend_from_slice(&[0x4C, 0x8D, 0x0D, 0, 0, 0, 0]);
        patches.push((c.len() - 4, c.len(), label));
    };

    // 1. Pre-touch RW state page (`0x0040_1000`) & PCM page (`0x0040_2000`), plant sentinel.
    c.push(0xBB);
    c.extend_from_slice(&(VTX_MP_RW_BASE_VA as u32).to_le_bytes()); // mov ebx, 0x00401000
    c.extend_from_slice(&[0x48, 0xC7, 0x03]); // mov qword ptr [rbx], VTX_MP_BASE_SENTINEL
    c.extend_from_slice(&(VTX_MP_BASE_SENTINEL as u32).to_le_bytes());
    c.extend_from_slice(&[0xC7, 0x83, 0x00, 0x10, 0x00, 0x00, 0, 0, 0, 0]); // [rbx+0x1000] = 0

    // Print CRANOS_VTX_MP_BASE_READY\n + TCSBRK drain, then CHECKPOINT VMCALL.
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // SYS_write
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    emit_lea_rsi(&mut c, &mut patches, 0);
    c.push(0xBA);
    c.extend_from_slice(&(base_msg.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // SYS_ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    c.push(0xB8);
    c.extend_from_slice(&(VTX_MP_VMCALL_CHECKPOINT as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0xDF]); // mov rdi, rbx
    c.extend_from_slice(&[0x31, 0xF6, 0x31, 0xD2]);
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (CHECKPOINT)

    // 2. Post-resume on Core A (`eax == 0`) or Core B (`eax == 1`) simultaneously in parallel!
    c.extend_from_slice(&[0x89, 0xC5]); // mov ebp, eax (rbp = slot_id)

    // Mutate private CoW state `[rbx] = sentinel ^ (VTX_MP_STATE_XOR_BASE + slot)` -> r13.
    c.extend_from_slice(&[0x48, 0x8B, 0x03]); // mov rax, [rbx]
    c.extend_from_slice(&[0x48, 0x8D, 0x95]); // lea rdx, [rbp + disp32]
    c.extend_from_slice(&(VTX_MP_STATE_XOR_BASE as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x31, 0xD0]); // xor rax, rdx
    c.extend_from_slice(&[0x48, 0x89, 0x03]); // mov [rbx], rax (CoW split on 0x0040_1000!)
    c.extend_from_slice(&[0x4C, 0x8B, 0x2B]); // mov r13, [rbx] (readback)

    // Select waveform parameters:
    //   slot 0 (A): r8d = 54, eax = 10000, edx = 8000
    //   slot 1 (B): r8d = 27, eax = 9000,  edx = 7000
    c.extend_from_slice(&[0x41, 0xB8]); // mov r8d, 54
    c.extend_from_slice(&(VTX_MP_TONE_A_HALF_PERIOD as u32).to_le_bytes());
    c.extend_from_slice(&[0x41, 0xBA]); // mov r10d, 27
    c.extend_from_slice(&(VTX_MP_TONE_B_HALF_PERIOD as u32).to_le_bytes());
    c.push(0xB8); // mov eax, 10000
    c.extend_from_slice(&(VTX_MP_TONE_A_AMP_L as u32).to_le_bytes());
    c.extend_from_slice(&[0x41, 0xBB]); // mov r11d, 9000
    c.extend_from_slice(&(VTX_MP_TONE_B_AMP_L as u32).to_le_bytes());
    c.push(0xBA); // mov edx, 8000
    c.extend_from_slice(&(VTX_MP_TONE_A_AMP_R as u32).to_le_bytes());
    c.push(0xBE); // mov esi, 7000
    c.extend_from_slice(&(VTX_MP_TONE_B_AMP_R as u32).to_le_bytes());
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x45, 0x0F, 0x45, 0xC2]); // cmovnz r8d, r10d
    c.extend_from_slice(&[0x41, 0x0F, 0x45, 0xC3]); // cmovnz eax, r11d
    c.extend_from_slice(&[0x0F, 0x45, 0xD6]); // cmovnz edx, esi

    // Synthesize 960 stereo S16LE frames (3840 bytes) into 0x0040_2000 (CoW split!).
    c.push(0xBF);
    c.extend_from_slice(&(VTX_MP_PCM_VA as u32).to_le_bytes()); // mov edi, 0x00402000
    c.extend_from_slice(&[0x45, 0x89, 0xC1]); // mov r9d, r8d (countdown = half_period)
    c.push(0xB9);
    c.extend_from_slice(&(VTX_SND_PROBE_FRAMES as u32).to_le_bytes()); // mov ecx, 960
    let tone_loop = c.len();
    c.extend_from_slice(&[0x66, 0x89, 0x07]); // mov word ptr [rdi], ax
    c.extend_from_slice(&[0x66, 0x89, 0x57, 0x02]); // mov word ptr [rdi + 2], dx
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 0x04]); // add rdi, 4
    c.extend_from_slice(&[0x41, 0xFF, 0xC9]); // dec r9d
    c.extend_from_slice(&[0x75, 0x07]); // jnz +7 (skip 2 + 2 + 3 = 7 bytes)
    c.extend_from_slice(&[0xF7, 0xD8]); // neg eax (2B)
    c.extend_from_slice(&[0xF7, 0xDA]); // neg edx (2B)
    c.extend_from_slice(&[0x45, 0x89, 0xC1]); // mov r9d, r8d (3B)
    c.extend_from_slice(&[0xFF, 0xC9]); // dec ecx
    let jnz_tone_rel = ((tone_loop as isize) - ((c.len() + 2) as isize)) as i8;
    c.extend_from_slice(&[0x75, jnz_tone_rel as u8]); // jnz tone_loop

    // Submit 3840-byte stereo PCM buffer via VTX_MP_VMCALL_SND_TX -> r14 = (status<<32)|crc32.
    c.push(0xB8);
    c.extend_from_slice(&(VTX_MP_VMCALL_SND_TX as u32).to_le_bytes());
    c.push(0xBF);
    c.extend_from_slice(&(VTX_MP_PCM_VA as u32).to_le_bytes());
    c.push(0xBE);
    c.extend_from_slice(&(VTX_SND_PROBE_BYTES as u32).to_le_bytes());
    c.extend_from_slice(&[0x31, 0xD2]);
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (SND_TX)
    c.extend_from_slice(&[0x49, 0x89, 0xC6]); // mov r14, rax

    // Emit CRANOS_VTX_MP_A_OK\n or CRANOS_VTX_MP_B_OK\n + TCSBRK drain.
    emit_lea_rsi(&mut c, &mut patches, 1); // msg_a (19B)
    emit_lea_r9(&mut c, &mut patches, 2); // msg_b (19B)
    c.extend_from_slice(&[0x85, 0xED]); // test ebp, ebp
    c.extend_from_slice(&[0x49, 0x0F, 0x45, 0xF1]); // cmovnz rsi, r9
    c.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00]); // SYS_write
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.push(0xBA);
    c.extend_from_slice(&(msg_a.len() as u32).to_le_bytes());
    c.extend_from_slice(&[0x0F, 0x05]);

    c.extend_from_slice(&[0xB8, 0x10, 0x00, 0x00, 0x00]); // SYS_ioctl(1, TCSBRK, 1)
    c.extend_from_slice(&[0xBF, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0xBE, 0x09, 0x54, 0x00, 0x00]);
    c.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    c.extend_from_slice(&[0x0F, 0x05]);

    // Exit via VTX_MP_VMCALL_DONE(slot_id, mutated_state, (snd_status<<32)|pcm_crc32).
    c.push(0xB8);
    c.extend_from_slice(&(VTX_MP_VMCALL_DONE as u32).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0xEF]); // mov rdi, rbp (slot_id)
    c.extend_from_slice(&[0x4C, 0x89, 0xEE]); // mov rsi, r13 (mutated_state)
    c.extend_from_slice(&[0x4C, 0x89, 0xF2]); // mov rdx, r14 ((snd_status<<32)|pcm_crc32)
    c.extend_from_slice(&[0x0F, 0x01, 0xC1]); // vmcall (DONE)
    c.extend_from_slice(&[0xEB, 0xFE]); // jmp short -2

    // Append read-only message blobs and patch RIP-relative displacements.
    let mut label_offs = [0usize; 3];
    let blobs: [&[u8]; 3] = [base_msg, msg_a, msg_b];
    for (idx, blob) in blobs.iter().enumerate() {
        label_offs[idx] = c.len();
        c.extend_from_slice(blob);
    }
    for (disp_off, next_ip, label) in patches {
        let rel = ((label_offs[label] as isize) - (next_ip as isize)) as i32;
        c[disp_off..disp_off + 4].copy_from_slice(&rel.to_le_bytes());
    }

    let total_len = (CODE_OFF + c.len()) as u64;
    let mut elf = Vec::with_capacity(total_len as usize);

    // 64-byte ELF64 header (ET_EXEC, EM_X86_64, entry = BASE_VADDR + CODE_OFF).
    elf.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    elf.extend_from_slice(&2u16.to_le_bytes());
    elf.extend_from_slice(&62u16.to_le_bytes());
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&(BASE_VADDR + CODE_OFF as u64).to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u64).to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&0u32.to_le_bytes());
    elf.extend_from_slice(&(ELF_HDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_LEN as u16).to_le_bytes());
    elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());
    elf.extend_from_slice(&0u16.to_le_bytes());

    // PT_LOAD #0: RX code + read-only strings at 0x0040_0000.
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&BASE_VADDR.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&total_len.to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    // PT_LOAD #1: 12 KiB zero-initialized RW BSS at 0x0040_1000..0x0040_4000.
    elf.extend_from_slice(&1u32.to_le_bytes());
    elf.extend_from_slice(&6u32.to_le_bytes()); // PF_R | PF_W
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&VTX_MP_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&VTX_MP_RW_BASE_VA.to_le_bytes());
    elf.extend_from_slice(&0u64.to_le_bytes());
    elf.extend_from_slice(&(3 * PAGE_4K).to_le_bytes());
    elf.extend_from_slice(&PAGE_4K.to_le_bytes());

    elf.extend_from_slice(&c);
    elf
}

/// Builds the SVR4 `070701` newc CPIO initramfs carrying the Ring-3 dual-core audio probe `/init`.
pub fn build_vtx_mp_initramfs() -> Vec<u8> {
    let init_elf = build_vtx_mp_init_elf();
    build_vtx_initramfs_with_init(&init_elf)
}

/// Pure host-testable summary evaluating all Phase 12 multi-core VMX + `VtxVirtioSnd` + `Mixer`
/// invariants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtxMpSndProbeSummary {
    pub checkpoint_cpl: u8,
    pub base_vpid: u16,
    pub a_vpid: u16,
    pub b_vpid: u16,
    pub lapic_id_a: u32,
    pub lapic_id_b: u32,
    pub both_in_vmx_simultaneously: bool,
    pub a_cpl: u8,
    pub b_cpl: u8,
    pub a_mutated: u64,
    pub b_mutated: u64,
    pub a_cow_pages: usize,
    pub b_cow_pages: usize,
    pub a_snd_status: u32,
    pub b_snd_status: u32,
    pub a_pcm_crc32: u32,
    pub b_pcm_crc32: u32,
    pub snd_a_snapshot_crc_ok: bool,
    pub snd_b_snapshot_crc_ok: bool,
    pub mixed_peak: u16,
    pub mixed_crc32: u32,
    pub mixer_underruns: u64,
    pub a_serial: String,
    pub b_serial: String,
    pub base_sentinel_preserved: bool,
    pub arena_bytes_after: usize,
}

impl VtxMpSndProbeSummary {
    /// Evaluates every multi-core parallel VMX, audio streaming, mixer, and isolation invariant.
    pub fn all_passed(&self, vpid_supported: bool) -> bool {
        let (exp_crc_a, exp_crc_b) = expected_mp_tone_crcs();
        let (exp_mix_peak, exp_mix_crc) = expected_mixed_audio_metrics();
        let distinct_vpids = !vpid_supported
            || (self.a_vpid != 0
                && self.b_vpid != 0
                && self.a_vpid != self.b_vpid
                && self.a_vpid != self.base_vpid
                && self.b_vpid != self.base_vpid);
        self.checkpoint_cpl == 3
            && self.a_cpl == 3
            && self.b_cpl == 3
            && distinct_vpids
            && self.lapic_id_a != self.lapic_id_b
            && self.both_in_vmx_simultaneously
            && self.a_mutated == (VTX_MP_BASE_SENTINEL ^ VTX_MP_STATE_XOR_BASE)
            && self.b_mutated == (VTX_MP_BASE_SENTINEL ^ (VTX_MP_STATE_XOR_BASE + 1))
            && self.a_cow_pages >= 2
            && self.b_cow_pages >= 2
            && self.a_snd_status == VIRTIO_SND_S_OK
            && self.b_snd_status == VIRTIO_SND_S_OK
            && self.a_pcm_crc32 == exp_crc_a
            && self.b_pcm_crc32 == exp_crc_b
            && self.a_pcm_crc32 != self.b_pcm_crc32
            && self.snd_a_snapshot_crc_ok
            && self.snd_b_snapshot_crc_ok
            && self.mixed_peak == exp_mix_peak
            && self.mixed_peak > 0
            && self.mixed_crc32 == exp_mix_crc
            && self.mixed_crc32 != self.a_pcm_crc32
            && self.mixed_crc32 != self.b_pcm_crc32
            && self.mixer_underruns == 0
            && self.a_serial.contains(VTX_MP_A_BANNER.trim_end())
            && self.b_serial.contains(VTX_MP_B_BANNER.trim_end())
            && self.base_sentinel_preserved
            && self.arena_bytes_after == 0
    }
}
