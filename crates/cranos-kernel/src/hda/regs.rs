use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

use cranos_runtime::hda_xhci_hotpath::HdaMicRing;
use cranos_runtime::kernel_hw_nv3d_netcli_hda_hotpath::HdaSynthWave;

use crate::cpu;
use crate::sync::SpinMutex;

use super::codec::HdaController;

// Intel HDA Global Registers
pub(super) const REG_GCAP: usize = 0x00;
pub(super) const REG_GCTL: usize = 0x08;
pub(super) const REG_WAKEEN: usize = 0x0C;
pub(super) const REG_STATESTS: usize = 0x0E;
pub(super) const REG_INTCTL: usize = 0x20;
pub(super) const REG_CORBLBASE: usize = 0x40;
pub(super) const REG_CORBUBASE: usize = 0x44;
pub(super) const REG_CORBWP: usize = 0x48;
pub(super) const REG_CORBRP: usize = 0x4A;
pub(super) const REG_CORBCTL: usize = 0x4C;
pub(super) const REG_CORBSIZE: usize = 0x4E;
pub(super) const REG_RIRBLBASE: usize = 0x50;
pub(super) const REG_RIRBUBASE: usize = 0x54;
pub(super) const REG_RIRBWP: usize = 0x58;
pub(super) const REG_RINTCNT: usize = 0x5A;
pub(super) const REG_RIRBCTL: usize = 0x5C;
pub(super) const REG_RIRBSTS: usize = 0x5D;
pub(super) const REG_RIRBSIZE: usize = 0x5E;
pub(super) const REG_ICW: usize = 0x60;
pub(super) const REG_IRR: usize = 0x64;
pub(super) const REG_ICS: usize = 0x68;

// Stream Descriptor Register Offsets (from `sd_base`)
pub(super) const SD_CTL: usize = 0x00;
pub(super) const SD_STS: usize = 0x03;
pub(super) const SD_LPIB: usize = 0x04;
pub(super) const SD_CBL: usize = 0x08;
pub(super) const SD_LVI: usize = 0x0C;
pub(super) const SD_FMT: usize = 0x12;
pub(super) const SD_BDPL: usize = 0x18;
pub(super) const SD_BDPU: usize = 0x1C;

pub(super) const SAMPLE_RATE: usize = 48_000;
pub(super) const FMT_48KHZ_16BIT_MONO: u16 = 0x0010;
pub(super) const FMT_48KHZ_16BIT_STEREO: u16 = 0x0011;
pub(super) const STREAM_TAG: u32 = 1;
pub(super) const MIC_STREAM_TAG: u32 = 2;
pub(super) const PCM_BUF_BYTES: usize = cranos_runtime::audio::PLAYBACK_BYTES;
pub(super) const MIC_BUF_BYTES: usize = 64 * 1024;
pub(super) const MIC_CHUNK_BYTES: usize = 2048;
pub(super) const STACK_PCM_BYTES: usize = 8192;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BdlEntry {
    pub(super) addr: u64,
    pub(super) len: u32,
    pub(super) ioc: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaveKind {
    Sine,
    Square,
    Triangle,
    Saw,
    Noise,
}

impl WaveKind {
    pub fn parse(s: &str) -> Self {
        let t = s.trim();
        if t.eq_ignore_ascii_case("square") || t.eq_ignore_ascii_case("sq") || t == "1" {
            Self::Square
        } else if t.eq_ignore_ascii_case("triangle") || t.eq_ignore_ascii_case("tri") || t == "2" {
            Self::Triangle
        } else if t.eq_ignore_ascii_case("saw") || t.eq_ignore_ascii_case("sawtooth") || t == "3" {
            Self::Saw
        } else if t.eq_ignore_ascii_case("noise") || t == "4" {
            Self::Noise
        } else {
            Self::Sine
        }
    }

    #[inline]
    pub(super) const fn to_synth(self) -> HdaSynthWave {
        match self {
            Self::Sine => HdaSynthWave::Sine,
            Self::Square => HdaSynthWave::Square,
            Self::Triangle => HdaSynthWave::Triangle,
            Self::Saw => HdaSynthWave::Saw,
            Self::Noise => HdaSynthWave::Noise,
        }
    }
}

pub(super) static HDA_READY: AtomicBool = AtomicBool::new(false);
pub(super) static HDA_MIC_READY: AtomicBool = AtomicBool::new(false);
pub(super) static MIC_RUNNING: AtomicBool = AtomicBool::new(false);
pub(super) static MIC_RING: SpinMutex<HdaMicRing> = SpinMutex::new(HdaMicRing::new());
pub(super) static ASYNC_STOP_NS: AtomicU64 = AtomicU64::new(0);
pub(super) static DEVICE: SpinMutex<Option<HdaController>> = SpinMutex::new(None);
pub(super) static LOCATION: AtomicU32 = AtomicU32::new(u32::MAX);
pub(super) static LOST: AtomicBool = AtomicBool::new(false);
pub(super) static DISCONNECTED: AtomicBool = AtomicBool::new(false);
pub(super) static DISCONNECTS: AtomicU64 = AtomicU64::new(0);
pub(super) static RESTARTS: AtomicU64 = AtomicU64::new(0);

// All submissions run on the desktop core. The driver can also receive
// legacy sounds. Every stream reset clears ownership before another start.
pub(super) static OWNER: AtomicU64 = AtomicU64::new(0);
pub(super) static NEXT_OUTPUT: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(super) fn mmio_r8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}

#[inline]
pub(super) fn mmio_w8(base: u64, off: usize, v: u8) {
    unsafe { ((base as usize + off) as *mut u8).write_volatile(v) }
}

#[inline]
pub(super) fn mmio_r16(base: u64, off: usize) -> u16 {
    unsafe { ((base as usize + off) as *const u16).read_volatile() }
}

#[inline]
pub(super) fn mmio_w16(base: u64, off: usize, v: u16) {
    unsafe { ((base as usize + off) as *mut u16).write_volatile(v) }
}

#[inline]
pub(super) fn mmio_r32(base: u64, off: usize) -> u32 {
    unsafe { ((base as usize + off) as *const u32).read_volatile() }
}

#[inline]
pub(super) fn mmio_w32(base: u64, off: usize, v: u32) {
    unsafe { ((base as usize + off) as *mut u32).write_volatile(v) }
}

pub(super) fn configure_ring_size(reg_val: u8) -> (u8, usize) {
    let cap = (reg_val >> 4) & 0xF;
    if (cap & 0x4) != 0 {
        (0x02, 256)
    } else if (cap & 0x2) != 0 {
        (0x01, 16)
    } else {
        (0x00, 2)
    }
}

pub(super) fn reset_link(bar0: u64) -> Option<u16> {
    for run in [0, 1] {
        mmio_w32(bar0, REG_GCTL, run);
        let deadline = cpu::now_nanos() + 20_000_000;
        while mmio_r32(bar0, REG_GCTL) & 1 != run {
            if cpu::now_nanos() >= deadline {
                return None;
            }
            core::hint::spin_loop();
        }
    }
    cpu::busy_wait_us(2_000);
    mmio_w16(bar0, REG_WAKEEN, 0);
    mmio_w32(bar0, REG_INTCTL, 0);
    Some(mmio_r16(bar0, REG_STATESTS))
}

pub(super) fn start_rings(bar0: u64, corb_phys: u64, rirb_phys: u64) -> (usize, usize) {
    // Stop CORB & RIRB DMA before configuring
    mmio_w8(bar0, REG_CORBCTL, 0);
    mmio_w8(bar0, REG_RIRBCTL, 0);
    cpu::busy_wait_us(200);

    let (corb_sel, corb_entries) = configure_ring_size(mmio_r8(bar0, REG_CORBSIZE));
    let (rirb_sel, rirb_entries) = configure_ring_size(mmio_r8(bar0, REG_RIRBSIZE));
    mmio_w8(bar0, REG_CORBSIZE, corb_sel);
    mmio_w8(bar0, REG_RIRBSIZE, rirb_sel);

    mmio_w32(bar0, REG_CORBLBASE, corb_phys as u32);
    mmio_w32(bar0, REG_CORBUBASE, (corb_phys >> 32) as u32);
    mmio_w32(bar0, REG_RIRBLBASE, rirb_phys as u32);
    mmio_w32(bar0, REG_RIRBUBASE, (rirb_phys >> 32) as u32);

    // Reset CORB Read Pointer (bit 15 -> 1 -> 0) and Write Pointer = 0
    mmio_w16(bar0, REG_CORBRP, 0x8000);
    let dr1 = cpu::now_nanos() + 2_000_000;
    while (mmio_r16(bar0, REG_CORBRP) & 0x8000) == 0 && cpu::now_nanos() < dr1 {
        core::hint::spin_loop();
    }
    mmio_w16(bar0, REG_CORBRP, 0x0000);
    let dr2 = cpu::now_nanos() + 2_000_000;
    while (mmio_r16(bar0, REG_CORBRP) & 0x8000) != 0 && cpu::now_nanos() < dr2 {
        core::hint::spin_loop();
    }
    mmio_w16(bar0, REG_CORBWP, 0);

    // Reset RIRB Write Pointer and enable CORB + RIRB DMA
    mmio_w16(bar0, REG_RIRBWP, 0x8000);
    mmio_w16(bar0, REG_RINTCNT, 0xFF);
    mmio_w8(bar0, REG_RIRBSTS, 0x05);
    fence(Ordering::SeqCst);
    mmio_w8(bar0, REG_CORBCTL, 0x02);
    mmio_w8(bar0, REG_RIRBCTL, 0x02);
    cpu::busy_wait_us(200);
    (corb_entries, rirb_entries)
}
