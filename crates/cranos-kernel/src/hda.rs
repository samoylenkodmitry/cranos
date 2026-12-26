//! Pure bare-metal Intel High Definition Audio (HDA 1.0a) PCIe driver & synthesizer.
//!
//! Talks directly to PCIe class `04:03` controllers (tested on QEMU `intel-hda` / `hda-duplex`
//! and bare-metal AMD Starship/Matisse `1022:1487` + Realtek ALC293 speakers/headphones):
//! - Auto-maps HDA BAR0 as PAT UC and enables PCI Memory Space + Bus Master.
//! - Uses CORB/RIRB DMA verb transport (with Immediate Command fallback).
//! - Dynamically walks the codec AFG widget graph (Speaker / Line-Out / HP-Out Pin ->
//!   Mixer/Selector -> Audio Output DAC), powers D0, enables EAPD + Pin Out/HP, and
//!   routes Output Stream 1 at 48 kHz 16-bit stereo PCM via a Buffer Descriptor List (BDL).
//! - Provides both blocking melody synthesis (`play_melody`, `play_tone`) and non-blocking
//!   fire-and-forget hardware DMA sound effects (`play_sfx_async`) for 60 FPS CranScript apps.

pub mod stream;

use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};

use cranos_runtime::kernel_io_drivers_hotpath::{
    HdaSummaryView, HdaVisitedSet, write_hda_summary_line_into,
};
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    HdaConnList, HdaPinCandidates, HdaWidgetPath,
};
use cranos_runtime::process::is_device_range;

use crate::cpu;
use crate::fb;
use crate::input::{self, InputEvent, KeyCode};
use crate::kprintln;
use crate::mem;
use crate::pci::{self, pci_read32, pci_write32};
use crate::ps2;
use crate::sync::SpinMutex;
use crate::xhci;
use cranos_runtime::audio::retry::{Attempt, Retry};
use cranos_runtime::hda_xhci_hotpath::{
    HdaMicRing, convert_f32_stereo_to_s16le, plan_hda_capture_chunk, scale_s16le_exact,
    upmix_mono_s16le_to_stereo,
};

// Intel HDA Global Registers
const REG_GCAP: usize = 0x00;
const REG_GCTL: usize = 0x08;
const REG_WAKEEN: usize = 0x0C;
const REG_STATESTS: usize = 0x0E;
const REG_INTCTL: usize = 0x20;
const REG_CORBLBASE: usize = 0x40;
const REG_CORBUBASE: usize = 0x44;
const REG_CORBWP: usize = 0x48;
const REG_CORBRP: usize = 0x4A;
const REG_CORBCTL: usize = 0x4C;
const REG_CORBSIZE: usize = 0x4E;
const REG_RIRBLBASE: usize = 0x50;
const REG_RIRBUBASE: usize = 0x54;
const REG_RIRBWP: usize = 0x58;
const REG_RINTCNT: usize = 0x5A;
const REG_RIRBCTL: usize = 0x5C;
const REG_RIRBSTS: usize = 0x5D;
const REG_RIRBSIZE: usize = 0x5E;
const REG_ICW: usize = 0x60;
const REG_IRR: usize = 0x64;
const REG_ICS: usize = 0x68;

// Stream Descriptor Register Offsets (from `sd_base`)
const SD_CTL: usize = 0x00;
const SD_STS: usize = 0x03;
const SD_LPIB: usize = 0x04;
const SD_CBL: usize = 0x08;
const SD_LVI: usize = 0x0C;
const SD_FMT: usize = 0x12;
const SD_BDPL: usize = 0x18;
const SD_BDPU: usize = 0x1C;

const SAMPLE_RATE: usize = 48_000;
const FMT_48KHZ_16BIT_MONO: u16 = 0x0010;
const FMT_48KHZ_16BIT_STEREO: u16 = 0x0011;
const STREAM_TAG: u32 = 1;
const MIC_STREAM_TAG: u32 = 2;
const PCM_BUF_BYTES: usize = cranos_runtime::audio::PLAYBACK_BYTES;
const MIC_BUF_BYTES: usize = 64 * 1024;
const MIC_CHUNK_BYTES: usize = 2048;
const STACK_PCM_BYTES: usize = 8192;

#[repr(C)]
#[derive(Clone, Copy)]
struct BdlEntry {
    addr: u64,
    len: u32,
    ioc: u32,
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
}

struct HdaController {
    pci_loc: (u8, u8, u8),
    vendor: u16,
    device: u16,
    bar0: u64,
    sd_out_base: u64,
    sd_in_base: Option<u64>,
    codec_addr: u8,
    codec_vendor: u32,
    dac_nids: Vec<u8>,
    dac_amps: Vec<(u8, u32)>,
    pin_nids: Vec<u8>,
    adc_nids: Vec<u8>,
    mic_pin_nids: Vec<u8>,
    mic_channels: u8,
    mic_fmt: u16,
    /// The answered settings of the output and input paths. A controller reset clears them.
    setup: Vec<(u8, u32)>,
    corb_phys: u64,
    rirb_phys: u64,
    corb_entries: usize,
    rirb_entries: usize,
    corb_wp: usize,
    rirb_rp: usize,
    use_immediate: bool,
    bdl_phys: u64,
    pcm_phys: u64,
    mic_bdl_phys: u64,
    mic_pcm_phys: u64,
    mic_read_pos: usize,
    dma_verified: bool,
    retry: Retry,
}

static HDA_READY: AtomicBool = AtomicBool::new(false);
static HDA_MIC_READY: AtomicBool = AtomicBool::new(false);
static MIC_RUNNING: AtomicBool = AtomicBool::new(false);
static MIC_RING: SpinMutex<HdaMicRing> = SpinMutex::new(HdaMicRing::new());
/// The end of the current clip, or zero.
static ASYNC_STOP_NS: AtomicU64 = AtomicU64::new(0);
static DEVICE: SpinMutex<Option<HdaController>> = SpinMutex::new(None);
/// The PCI address `bus << 16 | dev << 8 | func` of the claimed controller.
static LOCATION: AtomicU32 = AtomicU32::new(u32::MAX);
static LOST: AtomicBool = AtomicBool::new(false);
static RESTARTS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn mmio_r8(base: u64, off: usize) -> u8 {
    unsafe { ((base as usize + off) as *const u8).read_volatile() }
}

#[inline]
fn mmio_w8(base: u64, off: usize, v: u8) {
    unsafe { ((base as usize + off) as *mut u8).write_volatile(v) }
}

#[inline]
fn mmio_r16(base: u64, off: usize) -> u16 {
    unsafe { ((base as usize + off) as *const u16).read_volatile() }
}

#[inline]
fn mmio_w16(base: u64, off: usize, v: u16) {
    unsafe { ((base as usize + off) as *mut u16).write_volatile(v) }
}

#[inline]
fn mmio_r32(base: u64, off: usize) -> u32 {
    unsafe { ((base as usize + off) as *const u32).read_volatile() }
}

#[inline]
fn mmio_w32(base: u64, off: usize, v: u32) {
    unsafe { ((base as usize + off) as *mut u32).write_volatile(v) }
}

fn configure_ring_size(reg_val: u8) -> (u8, usize) {
    let cap = (reg_val >> 4) & 0xF;
    if (cap & 0x4) != 0 {
        (0x02, 256)
    } else if (cap & 0x2) != 0 {
        (0x01, 16)
    } else {
        (0x00, 2)
    }
}

/// Reset the controller and its link. Return the codecs that answer.
fn reset_link(bar0: u64) -> Option<u16> {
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

/// Start both verb rings from entry zero. Return their lengths.
fn start_rings(bar0: u64, corb_phys: u64, rirb_phys: u64) -> (usize, usize) {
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

impl HdaController {
    fn send_verb_imm(&self, cmd: u32) -> Option<u32> {
        let deadline = cpu::now_nanos() + 10_000_000;
        while (mmio_r16(self.bar0, REG_ICS) & 1) != 0 {
            if cpu::now_nanos() >= deadline {
                return None;
            }
            core::hint::spin_loop();
        }
        // Clear IRV (write 1 to bit 1)
        mmio_w16(self.bar0, REG_ICS, 0x02);
        mmio_w32(self.bar0, REG_ICW, cmd);
        mmio_w16(self.bar0, REG_ICS, 0x01);
        let deadline2 = cpu::now_nanos() + 10_000_000;
        loop {
            let ics = mmio_r16(self.bar0, REG_ICS);
            if (ics & 0x02) != 0 && (ics & 0x01) == 0 {
                let resp = mmio_r32(self.bar0, REG_IRR);
                mmio_w16(self.bar0, REG_ICS, 0x02);
                return Some(resp);
            }
            if cpu::now_nanos() >= deadline2 {
                return None;
            }
            core::hint::spin_loop();
        }
    }

    fn send_verb_corb(&mut self, cmd: u32) -> Option<u32> {
        let next_wp = (self.corb_wp + 1) % self.corb_entries;
        unsafe {
            (self.corb_phys as *mut u32).add(next_wp).write_volatile(cmd);
        }
        fence(Ordering::SeqCst);
        self.corb_wp = next_wp;
        mmio_w16(self.bar0, REG_CORBWP, next_wp as u16);

        let deadline = cpu::now_nanos() + 12_000_000;
        loop {
            let hw_wp = (mmio_r16(self.bar0, REG_RIRBWP) as usize) % self.rirb_entries;
            if hw_wp != self.rirb_rp {
                fence(Ordering::SeqCst);
                while self.rirb_rp != hw_wp {
                    self.rirb_rp = (self.rirb_rp + 1) % self.rirb_entries;
                    let entry = unsafe {
                        let ptr = (self.rirb_phys as *const u32).add(self.rirb_rp * 2);
                        let resp = ptr.read_volatile();
                        let resp_ex = ptr.add(1).read_volatile();
                        (resp, resp_ex)
                    };
                    // Skip unsolicited responses (bit 4 in resp_ex)
                    if (entry.1 & 0x10) == 0 {
                        // Clear RINTFL/RIRBOIS so hardware/QEMU resets its RIRB response counter
                        mmio_w8(self.bar0, REG_RIRBSTS, 0x05);
                        return Some(entry.0);
                    }
                }
            }
            if cpu::now_nanos() >= deadline {
                return None;
            }
            core::hint::spin_loop();
        }
    }

    fn verb(&mut self, nid: u8, payload: u32) -> Option<u32> {
        let cmd = ((self.codec_addr as u32) << 28) | ((nid as u32) << 20) | (payload & 0xF_FFFF);
        if self.use_immediate {
            self.send_verb_imm(cmd)
        } else {
            self.send_verb_corb(cmd)
        }
    }

    fn get_param(&mut self, nid: u8, param: u8) -> u32 {
        self.verb(nid, 0xF0000 | (param as u32)).unwrap_or(0)
    }

    fn get_conn_list(&mut self, nid: u8) -> HdaConnList {
        let raw_len = self.get_param(nid, 0x0E);
        let long_form = (raw_len & 0x80) != 0;
        let count = (raw_len & 0x7F) as usize;
        let mut raw_nodes = [0u16; 128];
        let step = if long_form { 2 } else { 4 };
        let mut idx = 0usize;
        while idx < count {
            let word = self.verb(nid, 0xF0200 | (idx as u32)).unwrap_or(0);
            for k in 0..step {
                if idx + k >= count {
                    break;
                }
                raw_nodes[idx + k] = if long_form {
                    ((word >> (k * 16)) & 0xFFFF) as u16
                } else {
                    ((word >> (k * 8)) & 0xFF) as u16
                };
            }
            idx += step;
        }
        HdaConnList::expand(&raw_nodes[..count], long_form)
    }

    fn find_dac_path(
        &mut self,
        nid: u8,
        depth: u8,
        visited: &mut HdaVisitedSet,
    ) -> Option<HdaWidgetPath> {
        if depth > 4 || visited.contains(nid) {
            return None;
        }
        visited.insert(nid);
        let wcaps = self.get_param(nid, 0x09);
        let wtype = (wcaps >> 20) & 0xF;
        if wtype == 0x0 && depth > 0 {
            return Some(HdaWidgetPath::empty());
        }
        let conns = self.get_conn_list(nid);
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_wcaps = self.get_param(child, 0x09);
            let c_type = (c_wcaps >> 20) & 0xF;
            if c_type == 0x0 {
                // Direct Audio Output DAC (prefer analog over digital if possible)
                if (c_wcaps & (1 << 9)) == 0 {
                    return Some(HdaWidgetPath::single(child, idx as u8));
                }
            }
        }
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_wcaps = self.get_param(child, 0x09);
            let c_type = (c_wcaps >> 20) & 0xF;
            // Recurse through Audio Mixers (0x2) and Audio Selectors (0x3)
            if matches!(c_type, 0x2 | 0x3)
                && let Some(mut sub) = self.find_dac_path(child, depth + 1, visited)
                && sub.push_front(child, idx as u8)
            {
                return Some(sub);
            }
        }
        None
    }

    /// Send a setting and keep it for the restoration of the codec.
    fn set(&mut self, nid: u8, payload: u32) {
        if self.verb(nid, payload).is_some() {
            self.setup.push((nid, payload));
        }
    }

    fn configure_output_path(&mut self, pin_nid: u8, pincap: u32, path: &[(u8, u8)]) -> Option<(u8, u32)> {
        // Power pin to D0
        self.set(pin_nid, 0x70500);
        if let Some(&(_, first_idx)) = path.first() {
            let pin_conns = self.get_conn_list(pin_nid);
            if pin_conns.len() > 1 {
                self.set(pin_nid, 0x70100 | (first_idx as u32));
            }
        }
        // Enable Pin Widget OUT (+ HP amp if supported) and EAPD (critical for laptop speaker amps!)
        let mut pin_ctl = 0x40u32; // OUT_EN
        if (pincap & 0x08) != 0 {
            pin_ctl |= 0x80; // HP_EN
        }
        self.set(pin_nid, 0x70700 | pin_ctl);
        if (pincap & (1 << 16)) != 0 {
            self.set(pin_nid, 0x70C02); // EAPD enable
        }
        // Unmute pin output amplifier
        self.set(pin_nid, 0x3B000);

        let mut dac_info = None;
        for i in 0..path.len() {
            let (nid, _) = path[i];
            self.set(nid, 0x70500); // D0
            let wcaps = self.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if let Some(&(_, next_idx)) = path.get(i + 1) {
                // Select connection on selector & unmute input amp on mixer/selector
                if wtype == 0x3 {
                    self.set(nid, 0x70100 | (next_idx as u32));
                }
                self.set(nid, 0x37000 | ((next_idx as u32) << 8));
                // Also unmute output amp if mixer/selector has one
                self.set(nid, 0x3B000);
            }
            if wtype == 0x0 {
                // Configure Audio Output DAC: Stream 1, Channel 0, 48 kHz 16-bit stereo
                // Set the format first. QEMU ends the clock of a converter that
                // receives a format while its stream runs.
                self.set(nid, 0x20000 | (FMT_48KHZ_16BIT_STEREO as u32));
                self.set(nid, 0x70600 | (STREAM_TAG << 4));
                // Set DAC hardware amp to 0 dB / max clean step; software mixer scales live volume
                // and `set_hw_volume` tracks user Master Volume + Mute on hardware DAC amps.
                let amp_cap = self.get_param(nid, 0x12);
                let nsteps = (amp_cap >> 8) & 0x7F;
                let init_vol = crate::audio::config().volume_pct as u32;
                let gain = if nsteps > 0 {
                    ((nsteps * init_vol) / 100).min(nsteps).min(0x7F)
                } else {
                    0
                };
                self.set(nid, 0x3B000 | gain);
                dac_info = Some((nid, nsteps));
            }
        }
        dac_info
    }

    fn find_input_pin_path(
        &mut self,
        nid: u8,
        depth: u8,
        visited: &mut HdaVisitedSet,
    ) -> Option<(u8, HdaWidgetPath)> {
        if depth > 4 || visited.contains(nid) {
            return None;
        }
        visited.insert(nid);
        let conns = self.get_conn_list(nid);
        let mut best: Option<(u8, HdaWidgetPath)> = None;
        for (idx, &child) in conns.as_slice().iter().enumerate() {
            let c_wcaps = self.get_param(child, 0x09);
            let c_type = (c_wcaps >> 20) & 0xF;
            let candidate = if c_type == 0x4 {
                let pincap = self.get_param(child, 0x0C);
                if (pincap & (1 << 5)) == 0 {
                    None
                } else {
                    let cfg = self.verb(child, 0xF1C00).unwrap_or(0);
                    let port_conn = (cfg >> 30) & 0x3;
                    let def_dev = (cfg >> 20) & 0xF;
                    if port_conn == 1 {
                        None
                    } else {
                        let prio = match (def_dev, port_conn) {
                            (0xA, 2) => Some(0u8), // Integrated/fixed mic
                            (0xA, _) => Some(1u8), // Mic-in jack
                            (0x8, _) => Some(2u8), // Line-in (QEMU hda-duplex)
                            (0x9, _) => Some(3u8), // Aux-in
                            _ => None,
                        };
                        prio.map(|p| (p, HdaWidgetPath::single(child, idx as u8)))
                    }
                }
            } else if matches!(c_type, 0x2 | 0x3) {
                self.find_input_pin_path(child, depth + 1, visited)
                    .and_then(|(p, mut sub)| sub.push_front(child, idx as u8).then_some((p, sub)))
            } else {
                None
            };
            if let Some((prio, path)) = candidate
                && best.as_ref().is_none_or(|(bp, _)| prio < *bp)
            {
                best = Some((prio, path));
            }
        }
        visited.remove(nid);
        best
    }

    fn amp_gain_step(
        &mut self,
        afg_nid: u8,
        nid: u8,
        wcaps: u32,
        is_input: bool,
        prefer_mid: bool,
    ) -> u32 {
        let present = if is_input {
            (wcaps & (1 << 1)) != 0
        } else {
            (wcaps & (1 << 2)) != 0
        };
        if !present {
            return 0;
        }
        let param = if is_input { 0x0D } else { 0x12 };
        let cap_nid = if (wcaps & (1 << 7)) != 0 { nid } else { afg_nid };
        let amp_cap = self.get_param(cap_nid, param);
        let nsteps = (amp_cap >> 8) & 0x7F;
        let offset = amp_cap & 0x7F;
        if nsteps == 0 {
            0
        } else if offset > 0 {
            offset.min(nsteps)
        } else if prefer_mid {
            nsteps / 2
        } else {
            0
        }
        .min(0x7F)
    }

    fn configure_input_path(
        &mut self,
        afg_nid: u8,
        adc_nid: u8,
        path: &[(u8, u8)],
    ) -> Option<(u8, u8, u16)> {
        let &(_, first_idx) = path.first()?;
        self.set(adc_nid, 0x70500); // Power ADC to D0
        let adc_wcaps = self.get_param(adc_nid, 0x09);
        let stereo = (adc_wcaps & 1) != 0;
        let channels = if stereo { 2u8 } else { 1u8 };
        let fmt = if stereo {
            FMT_48KHZ_16BIT_STEREO
        } else {
            FMT_48KHZ_16BIT_MONO
        };
        if self.get_conn_list(adc_nid).len() > 1 {
            self.set(adc_nid, 0x70100 | (first_idx as u32));
        }
        if (adc_wcaps & (1 << 1)) != 0 {
            let gain = self.amp_gain_step(afg_nid, adc_nid, adc_wcaps, true, true);
            self.set(adc_nid, 0x37000 | ((first_idx as u32) << 8) | gain);
        }
        // Set format before stream tag while the input stream is stopped.
        self.set(adc_nid, 0x20000 | (fmt as u32));
        self.set(adc_nid, 0x70600 | (MIC_STREAM_TAG << 4));

        let mut pin_nid = None;
        for i in 0..path.len() {
            let (nid, _) = path[i];
            self.set(nid, 0x70500); // D0
            let wcaps = self.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if let Some(&(_, next_idx)) = path.get(i + 1) {
                if wtype == 0x3 && self.get_conn_list(nid).len() > 1 {
                    self.set(nid, 0x70100 | (next_idx as u32));
                }
                if (wcaps & (1 << 1)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, true, false);
                    self.set(nid, 0x37000 | ((next_idx as u32) << 8) | gain);
                }
                if (wcaps & (1 << 2)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, false, false);
                    self.set(nid, 0x3B000 | gain);
                }
            } else {
                let pincap = self.get_param(nid, 0x0C);
                let cfg = self.verb(nid, 0xF1C00).unwrap_or(0);
                let def_dev = (cfg >> 20) & 0xF;
                let mut pin_ctl = 0x20u32; // IN_EN
                if def_dev == 0xA {
                    if (pincap & (1 << 12)) != 0 {
                        pin_ctl |= 0x04; // 80% VREF bias
                    } else if (pincap & (1 << 10)) != 0 {
                        pin_ctl |= 0x01; // 50% VREF bias
                    } else if (pincap & (1 << 13)) != 0 {
                        pin_ctl |= 0x05; // 100% VREF bias
                    }
                }
                self.set(nid, 0x70700 | pin_ctl);
                if (wcaps & (1 << 1)) != 0 {
                    let gain = self.amp_gain_step(afg_nid, nid, wcaps, true, false);
                    self.set(nid, 0x37000 | gain);
                }
                pin_nid = Some(nid);
            }
        }
        pin_nid.map(|pin| (pin, channels, fmt))
    }

    fn init_mic_path(&mut self, afg_nid: u8, w_start: u8, w_count: u8) {
        if self.sd_in_base.is_none() {
            return;
        }
        let mut best: Option<(u8, u8, HdaWidgetPath)> = None;
        for nid in w_start..w_start.saturating_add(w_count) {
            let wcaps = self.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if wtype != 0x1 || (wcaps & (1 << 9)) != 0 {
                continue; // Not an analog Audio Input (ADC)
            }
            let mut visited = HdaVisitedSet::new();
            if let Some((prio, path)) = self.find_input_pin_path(nid, 0, &mut visited)
                && best.as_ref().is_none_or(|(bp, _, _)| prio < *bp)
            {
                best = Some((prio, nid, path));
            }
        }
        let Some((_, adc_nid, path)) = best else {
            return;
        };
        let (Some(bdl_phys), Some(pcm_phys)) = (
            mem::alloc_dma_zeroed(4096, 4096),
            mem::alloc_dma_zeroed(MIC_BUF_BYTES, 4096),
        ) else {
            return;
        };
        if let Some((pin_nid, channels, fmt)) =
            self.configure_input_path(afg_nid, adc_nid, path.as_slice())
        {
            self.mic_bdl_phys = bdl_phys;
            self.mic_pcm_phys = pcm_phys;
            self.mic_channels = channels;
            self.mic_fmt = fmt;
            self.adc_nids.push(adc_nid);
            self.mic_pin_nids.push(pin_nid);
        }
    }

    fn stop_mic_dma(&mut self) {
        MIC_RUNNING.store(false, Ordering::Release);
        let Some(sd) = self.sd_in_base else {
            return;
        };
        let ctl = mmio_r32(sd, SD_CTL);
        mmio_w32(sd, SD_CTL, ctl & !(1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & (1 << 1)) != 0 && cpu::now_nanos() < deadline {
            core::hint::spin_loop();
        }
        mmio_w8(sd, SD_STS, 0x1C);
    }

    fn start_mic_dma(&mut self) -> bool {
        let Some(sd) = self.sd_in_base else {
            return false;
        };
        if self.mic_bdl_phys == 0 || self.mic_pcm_phys == 0 || self.adc_nids.is_empty() {
            return false;
        }
        self.stop_mic_dma();
        unsafe {
            core::ptr::write_bytes(self.mic_pcm_phys as *mut u8, 0, MIC_BUF_BYTES);
        }

        mmio_w32(sd, SD_CTL, 1);
        let d1 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) == 0 {
            if cpu::now_nanos() >= d1 {
                return false;
            }
            core::hint::spin_loop();
        }
        mmio_w32(sd, SD_CTL, 0);
        let d2 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) != 0 {
            if cpu::now_nanos() >= d2 {
                return false;
            }
            core::hint::spin_loop();
        }

        let part0 = MIC_BUF_BYTES / 2;
        let part1 = MIC_BUF_BYTES - part0;
        let bdl = self.mic_bdl_phys as *mut BdlEntry;
        unsafe {
            bdl.add(0).write_volatile(BdlEntry {
                addr: self.mic_pcm_phys,
                len: part0 as u32,
                ioc: 0,
            });
            bdl.add(1).write_volatile(BdlEntry {
                addr: self.mic_pcm_phys + part0 as u64,
                len: part1 as u32,
                ioc: 0,
            });
        }
        fence(Ordering::SeqCst);

        mmio_w8(sd, SD_STS, 0x1C);
        mmio_w32(sd, SD_CBL, MIC_BUF_BYTES as u32);
        mmio_w16(sd, SD_LVI, 1);
        mmio_w16(sd, SD_FMT, self.mic_fmt);
        mmio_w32(sd, SD_BDPL, self.mic_bdl_phys as u32);
        mmio_w32(sd, SD_BDPU, (self.mic_bdl_phys >> 32) as u32);
        fence(Ordering::SeqCst);

        self.mic_read_pos = 0;
        mmio_w32(sd, SD_CTL, (MIC_STREAM_TAG << 20) | (1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & (1 << 1)) == 0 {
            if cpu::now_nanos() >= deadline {
                self.stop_mic_dma();
                return false;
            }
            core::hint::spin_loop();
        }
        MIC_RUNNING.store(true, Ordering::Release);
        true
    }

    fn stop_stream(&mut self) -> bool {
        self.stop_dma(false)
    }

    fn stop_dma(&mut self, cancel_headset_clip: bool) -> bool {
        let sd = self.sd_out_base;
        let ctl = mmio_r32(sd, SD_CTL);
        mmio_w32(sd, SD_CTL, ctl & !(1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & (1 << 1)) != 0 {
            if cpu::now_nanos() >= deadline {
                self.lose("the stream did not stop");
                return false;
            }
            core::hint::spin_loop();
        }
        mmio_w8(sd, SD_STS, 0x1C);
        stream::RUNNING.store(false, Ordering::Release);
        if cancel_headset_clip {
            crate::vr_runtime::stop_host_pcm();
        }
        OWNER.store(0, Ordering::Release);
        ASYNC_STOP_NS.store(0, Ordering::Release);
        true
    }

    fn reset_and_start_stream(&mut self, total_bytes: usize) -> bool {
        let sd = self.sd_out_base;
        if !self.stop_dma(false) {
            return false;
        }

        // Reset stream descriptor (SRST bit 0 -> 1 -> 0)
        mmio_w32(sd, SD_CTL, 1);
        let d1 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) == 0 {
            if cpu::now_nanos() >= d1 {
                return false;
            }
            core::hint::spin_loop();
        }
        mmio_w32(sd, SD_CTL, 0);
        let d2 = cpu::now_nanos() + 5_000_000;
        while (mmio_r32(sd, SD_CTL) & 1) != 0 {
            if cpu::now_nanos() >= d2 {
                return false;
            }
            core::hint::spin_loop();
        }

        // HDA requires >= 2 BDL entries and 128-byte-aligned total_bytes.
        let aligned = ((total_bytes + 255) & !255).clamp(256, PCM_BUF_BYTES);
        let half = (aligned / 2) & !127;
        let part0 = half.max(128);
        let part1 = aligned - part0;
        let bdl = self.bdl_phys as *mut BdlEntry;
        unsafe {
            bdl.add(0).write_volatile(BdlEntry {
                addr: self.pcm_phys,
                len: part0 as u32,
                ioc: 0,
            });
            bdl.add(1).write_volatile(BdlEntry {
                addr: self.pcm_phys + part0 as u64,
                len: part1 as u32,
                ioc: 0,
            });
        }
        fence(Ordering::SeqCst);

        mmio_w8(sd, SD_STS, 0x1C);
        mmio_w32(sd, SD_CBL, aligned as u32);
        mmio_w16(sd, SD_LVI, 1);
        mmio_w16(sd, SD_FMT, FMT_48KHZ_16BIT_STEREO);
        mmio_w32(sd, SD_BDPL, self.bdl_phys as u32);
        mmio_w32(sd, SD_BDPU, (self.bdl_phys >> 32) as u32);
        fence(Ordering::SeqCst);

        // Start output DMA with Stream Tag 1 + RUN bit
        mmio_w32(sd, SD_CTL, (STREAM_TAG << 20) | (1 << 1));
        let deadline = cpu::now_nanos() + 5_000_000;
        while mmio_r32(sd, SD_CTL) & (1 << 1) == 0 {
            if cpu::now_nanos() >= deadline {
                self.stop_stream();
                return false;
            }
            core::hint::spin_loop();
        }
        true
    }

    /// Give up the device until the next restoration. A device that still reads
    /// the DMA buffer finds silence there.
    fn lose(&mut self, reason: &str) {
        unsafe { (self.pcm_phys as *mut u8).write_bytes(0, PCM_BUF_BYTES) };
        stream::RUNNING.store(false, Ordering::Release);
        OWNER.store(0, Ordering::Release);
        ASYNC_STOP_NS.store(0, Ordering::Release);
        if self.retry.lose(cpu::now_nanos()) {
            kprintln!("[hda] Output lost: {}", reason);
            LOST.store(true, Ordering::Release);
        }
    }

    /// Program a returned controller and its codec again. Use the same DMA memory.
    fn restore(&mut self) -> Attempt {
        let (bus, dev, func) = self.pci_loc;
        if pci_read32(bus, dev, func, 0) as u16 != self.vendor {
            return Attempt::Empty;
        }
        // A power cycle clears the bus address and the command register.
        if pci_read32(bus, dev, func, 0x10) & !0xF != self.bar0 as u32 {
            pci_write32(bus, dev, func, 0x10, self.bar0 as u32);
            if self.bar0 >> 32 != 0 {
                pci_write32(bus, dev, func, 0x14, (self.bar0 >> 32) as u32);
            }
        }
        let command = pci_read32(bus, dev, func, 0x04) & 0xFFFF;
        pci_write32(bus, dev, func, 0x04, command | 0x06 | (1 << 10));
        // The specification requires a stopped stream before the reset.
        mmio_w32(self.sd_out_base, SD_CTL, 0);
        if let Some(sd_in) = self.sd_in_base {
            mmio_w32(sd_in, SD_CTL, 0);
            MIC_RUNNING.store(false, Ordering::Release);
        }
        if matches!(mmio_r16(self.bar0, REG_GCAP), 0 | 0xFFFF)
            || reset_link(self.bar0).is_none_or(|codecs| codecs & (1 << self.codec_addr) == 0)
        {
            return Attempt::Failed;
        }
        start_rings(self.bar0, self.corb_phys, self.rirb_phys);
        self.corb_wp = 0;
        self.rirb_rp = 0;
        let setup = core::mem::take(&mut self.setup);
        let done = setup.iter().enumerate().all(|(i, &(nid, payload))| {
            let answered = self.verb(nid, payload).is_some();
            if i == 0 {
                // The first setting powers the function group.
                cpu::busy_wait_us(1_000);
            }
            answered
        });
        self.setup = setup;
        if !done {
            return Attempt::Failed;
        }
        Attempt::Restored
    }

    /// Program the output amplifiers of all configured DACs.
    fn set_volume(&mut self, config: cranos_runtime::audio::AudioConfig) {
        let vol = u32::from(config.effective_speakers_volume_pct());
        for i in 0..self.dac_amps.len() {
            let (nid, nsteps) = self.dac_amps[i];
            let payload = if vol == 0 {
                0x3B080u32 // Output Left+Right amp mute bit (bit 7)
            } else {
                0x3B000u32 | (nsteps * vol / 100).min(0x7F)
            };
            let _ = self.verb(nid, payload);
        }
    }

    /// The stream position in frames, or None for a stopped or dead device.
    fn position(&self) -> Option<usize> {
        let control = mmio_r32(self.sd_out_base, SD_CTL);
        cranos_runtime::audio::player::position(control, self.read_lpib())
    }

    fn read_lpib(&self) -> u32 {
        mmio_r32(self.sd_out_base, SD_LPIB)
    }

    fn verify_dma_silent(&mut self) -> (bool, u32) {
        let frames = (SAMPLE_RATE * 25) / 1000; // 25 ms
        let bytes = ((frames * 4 + 255) & !255).min(PCM_BUF_BYTES);
        unsafe {
            core::ptr::write_bytes(self.pcm_phys as *mut u8, 0, bytes);
        }
        if !self.reset_and_start_stream(bytes) {
            return (false, 0);
        }
        let mut max_lpib = 0u32;
        let deadline = cpu::now_nanos() + 30_000_000;
        while cpu::now_nanos() < deadline {
            let p = self.read_lpib();
            if p > max_lpib {
                max_lpib = p;
            }
            if max_lpib >= 256 {
                break;
            }
            cpu::busy_wait_us(500);
        }
        self.stop_stream();
        (max_lpib > 0, max_lpib)
    }
}

fn try_init_controller(pml4_phys: u64, dev: &pci::Device) -> Option<HdaController> {
    let lo = pci_read32(dev.bus, dev.dev, dev.func, 0x10);
    if lo == 0 || lo == 0xFFFF_FFFF || (lo & 1) != 0 {
        return None;
    }
    let is_64 = ((lo >> 1) & 0x3) == 2;
    let hi = if is_64 {
        pci_read32(dev.bus, dev.dev, dev.func, 0x14) as u64
    } else {
        0
    };
    let bar0 = (hi << 32) | ((lo & !0xF) as u64);
    if !is_device_range(bar0, 64 * 1024) {
        return None;
    }

    // Enable PCI Memory Space + Bus Master + disable legacy INTx (polling mode)
    let cmd = pci_read32(dev.bus, dev.dev, dev.func, 0x04);
    pci_write32(dev.bus, dev.dev, dev.func, 0x04, (cmd | 0x06) | (1 << 10));

    // Map 64 KiB HDA MMIO BAR0 as PAT UC
    cpu::set_identity_range_cache_attr(pml4_phys, bar0, 64 * 1024, cpu::PAT_UC_BITS);

    let gcap = mmio_r16(bar0, REG_GCAP);
    if gcap == 0 || gcap == 0xFFFF {
        kprintln!("[hda] {:02x}:{:02x}.{} invalid GCAP={:#x} @ BAR0={:#x}", dev.bus, dev.dev, dev.func, gcap, bar0);
        return None;
    }
    let iss = ((gcap >> 8) & 0xF) as u64;
    let oss = ((gcap >> 12) & 0xF) as u64;
    if oss == 0 {
        kprintln!("[hda] {:02x}:{:02x}.{} oss=0 GCAP={:#x}", dev.bus, dev.dev, dev.func, gcap);
        return None;
    }
    let sd_in_base = (iss > 0).then_some(bar0 + 0x80);
    let sd_out_base = bar0 + 0x80 + iss * 0x20;

    let Some(statests) = reset_link(bar0) else {
        kprintln!("[hda] {:02x}:{:02x}.{} CRST timeout", dev.bus, dev.dev, dev.func);
        return None;
    };
    kprintln!(
        "[hda] Probe {:02x}:{:02x}.{} {:04x}:{:04x} BAR0={:#x} GCAP={:#x} STATESTS={:#x}",
        dev.bus, dev.dev, dev.func, dev.vendor, dev.device, bar0, gcap, statests
    );
    if statests == 0 {
        return None;
    }

    // Allocate DMA rings for CORB, RIRB, BDL, and 512 KiB PCM buffer
    let corb_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let rirb_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let bdl_phys = mem::alloc_dma_zeroed(4096, 4096)?;
    let pcm_phys = mem::alloc_dma_zeroed(PCM_BUF_BYTES, 4096)?;

    let (corb_entries, rirb_entries) = start_rings(bar0, corb_phys, rirb_phys);

    // Probe each responding codec address for an analog output path
    for cad in 0..15u8 {
        if (statests & (1 << cad)) == 0 {
            continue;
        }
        let mut ctrl = HdaController {
            pci_loc: (dev.bus, dev.dev, dev.func),
            vendor: dev.vendor,
            device: dev.device,
            bar0,
            sd_out_base,
            sd_in_base,
            codec_addr: cad,
            codec_vendor: 0,
            dac_nids: Vec::new(),
            dac_amps: Vec::new(),
            pin_nids: Vec::new(),
            adc_nids: Vec::new(),
            mic_pin_nids: Vec::new(),
            mic_channels: 2,
            mic_fmt: FMT_48KHZ_16BIT_STEREO,
            setup: Vec::new(),
            corb_phys,
            rirb_phys,
            corb_entries,
            rirb_entries,
            corb_wp: 0,
            rirb_rp: 0,
            use_immediate: false,
            bdl_phys,
            pcm_phys,
            mic_bdl_phys: 0,
            mic_pcm_phys: 0,
            mic_read_pos: 0,
            dma_verified: false,
            retry: Retry::new(),
        };

        let vendor_id = match ctrl.verb(0, 0xF0000) {
            Some(v) if v != 0 && v != 0xFFFF_FFFF => v,
            corb_res => {
                // Try Immediate Command transport fallback
                ctrl.use_immediate = true;
                match ctrl.verb(0, 0xF0000) {
                    Some(v) if v != 0 && v != 0xFFFF_FFFF => v,
                    imm_res => {
                        kprintln!("[hda] cad={} vendor probe failed corb={:?} imm={:?}", cad, corb_res, imm_res);
                        continue;
                    }
                }
            }
        };
        ctrl.codec_vendor = vendor_id;

        // Discover Audio Function Group (AFG, type 0x01)
        let root_nodes = ctrl.get_param(0, 0x04);
        let start_fg = ((root_nodes >> 16) & 0xFF) as u8;
        let count_fg = (root_nodes & 0xFF) as u8;
        let mut afg_nid = None;
        for fg in start_fg..start_fg.saturating_add(count_fg) {
            let fg_type = ctrl.get_param(fg, 0x05) & 0xFF;
            if fg_type == 0x01 {
                afg_nid = Some(fg);
                break;
            }
        }
        let Some(afg) = afg_nid else {
            kprintln!("[hda] cad={} vendor={:#x} no AFG (root_nodes={:#x})", cad, vendor_id, root_nodes);
            continue;
        };

        // Power AFG to D0 without resetting vendor BIOS pin configs
        ctrl.set(afg, 0x70500);
        cpu::busy_wait_us(1_000);

        // Scan AFG widgets for connected output pins (Speaker=1, LineOut=0, HPOut=2)
        let sub = ctrl.get_param(afg, 0x04);
        let w_start = ((sub >> 16) & 0xFF) as u8;
        let w_count = (sub & 0xFF) as u8;
        let mut candidate_pins = HdaPinCandidates::new();
        for nid in w_start..w_start.saturating_add(w_count) {
            let wcaps = ctrl.get_param(nid, 0x09);
            let wtype = (wcaps >> 20) & 0xF;
            if wtype != 0x4 {
                continue;
            }
            let pincap = ctrl.get_param(nid, 0x0C);
            if (pincap & (1 << 4)) == 0 {
                continue; // Not output capable
            }
            let cfg = ctrl.verb(nid, 0xF1C00).unwrap_or(0);
            let port_conn = (cfg >> 30) & 0x3;
            let def_dev = (cfg >> 20) & 0xF;
            if port_conn == 1 {
                continue; // No physical connection
            }
            let prio = match def_dev {
                0x1 => 0u8, // Speaker (top priority)
                0x0 => 1u8, // Line Out (QEMU hda-duplex)
                0x2 => 2u8, // Headphone Out
                _ => continue,
            };
            candidate_pins.push(prio, nid, pincap);
        }
        candidate_pins.sort_by_priority();

        for &(_, pin_nid, pincap) in candidate_pins.as_slice() {
            let mut visited = HdaVisitedSet::new();
            if let Some(path) = ctrl.find_dac_path(pin_nid, 0, &mut visited)
                && let Some((dac, nsteps)) =
                    ctrl.configure_output_path(pin_nid, pincap, path.as_slice())
            {
                if !ctrl.pin_nids.contains(&pin_nid) {
                    ctrl.pin_nids.push(pin_nid);
                }
                if !ctrl.dac_nids.contains(&dac) {
                    ctrl.dac_nids.push(dac);
                    ctrl.dac_amps.push((dac, nsteps));
                }
            }
        }

        if !ctrl.dac_nids.is_empty() {
            ctrl.init_mic_path(afg, w_start, w_count);
            let (dma_ok, lpib) = ctrl.verify_dma_silent();
            ctrl.dma_verified = dma_ok;
            kprintln!(
                "[hda] Ready {:02x}:{:02x}.{} {:04x}:{:04x} BAR0={:#x} codec={:#010x} pins={:?} dacs={:?} mic_pins={:?} adcs={:?} mic_ch={} mode={} dma_ok={} lpib={}",
                dev.bus,
                dev.dev,
                dev.func,
                dev.vendor,
                dev.device,
                bar0,
                vendor_id,
                ctrl.pin_nids,
                ctrl.dac_nids,
                ctrl.mic_pin_nids,
                ctrl.adc_nids,
                ctrl.mic_channels,
                if ctrl.use_immediate { "IMM" } else { "CORB" },
                dma_ok,
                lpib
            );
            return Some(ctrl);
        } else {
            kprintln!(
                "[hda] cad={} vendor={:#x} afg={} sub={:#x} found 0 DAC paths",
                cad, vendor_id, afg, sub
            );
        }
    }
    None
}

/// Discovers and initializes the primary analog Intel HD Audio PCIe controller.
pub fn init(pml4_phys: u64) -> bool {
    let mut devs: Vec<_> = pci::devices()
        .iter()
        .filter(|d| d.class == 0x04 && d.subclass == 0x03)
        .collect();
    if devs.is_empty() {
        kprintln!("[hda] No PCIe HD Audio controller detected");
        return false;
    }
    // Prefer motherboard analog HDA (AMD/Intel) ahead of GPU HDMI HDA (NVIDIA 0x10DE).
    devs.sort_by_key(|d| if d.vendor == 0x10DE { 1u8 } else { 0u8 });

    for d in devs.iter().copied() {
        if let Some(ctrl) = try_init_controller(pml4_phys, d) {
            let (bus, dev, func) = ctrl.pci_loc;
            let mic_ready = ctrl.sd_in_base.is_some()
                && !ctrl.adc_nids.is_empty()
                && ctrl.mic_pcm_phys != 0;
            LOCATION.store(u32::from_be_bytes([0, bus, dev, func]), Ordering::Release);
            *DEVICE.lock() = Some(ctrl);
            HDA_READY.store(true, Ordering::Release);
            HDA_MIC_READY.store(mic_ready, Ordering::Release);
            let cfg = crate::audio::config();
            crate::audio::sync_from_system_config(cfg);
            return true;
        }
    }
    kprintln!("[hda] Found {} HDA device(s), none exposed an analog output codec", devs.len());
    false
}

pub fn is_ready() -> bool {
    HDA_READY.load(Ordering::Acquire)
}

/// Returns true when an analog Intel HDA input stream (ADC + connected input pin) is ready.
pub fn is_mic_ready() -> bool {
    HDA_MIC_READY.load(Ordering::Acquire) && !LOST.load(Ordering::Acquire)
}

/// Starts non-blocking 48 kHz 16-bit Intel HDA microphone DMA capture on input stream tag 2.
pub fn start_mic() -> bool {
    if !is_mic_ready() {
        return false;
    }
    if MIC_RUNNING.load(Ordering::Acquire) {
        return true;
    }
    MIC_RING.lock().clear();
    let mut device = DEVICE.lock();
    let Some(c) = device.as_mut() else {
        return false;
    };
    c.start_mic_dma()
}

/// Stops Intel HDA microphone DMA capture while preserving already-buffered samples for drain.
pub fn stop_mic() {
    if let Some(c) = DEVICE.lock().as_mut() {
        c.stop_mic_dma();
    } else {
        MIC_RUNNING.store(false, Ordering::Release);
    }
}

/// Advances the HDA microphone DMA read cursor, pushes decoded stereo frames into the bounded
/// ring buffer, and forwards S16LE audio to [`crate::audio::push_mic_pcm`] when `MicSource::Auto`
/// has no connected VR headset microphone.
pub fn poll_mic() {
    if !MIC_RUNNING.load(Ordering::Acquire) || !is_mic_ready() {
        return;
    }
    let mut raw = [0u8; MIC_CHUNK_BYTES];
    for _ in 0..(MIC_BUF_BYTES / MIC_CHUNK_BYTES) {
        let chunk = {
            let Some(mut device) = DEVICE.try_lock() else {
                break;
            };
            let Some(c) = device.as_mut() else {
                break;
            };
            let Some(sd) = c.sd_in_base else {
                c.stop_mic_dma();
                break;
            };
            if c.mic_pcm_phys == 0 {
                c.stop_mic_dma();
                break;
            }
            if (mmio_r32(sd, SD_CTL) & (1 << 1)) == 0 {
                c.stop_mic_dma();
                break;
            }
            let channels = c.mic_channels.max(1);
            let frame_bytes = usize::from(channels) * 2;
            let lpib = mmio_r32(sd, SD_LPIB) as usize;
            let rp = c.mic_read_pos;
            let raw_take = plan_hda_capture_chunk(lpib, rp, MIC_BUF_BYTES, frame_bytes, MIC_CHUNK_BYTES);
            if raw_take == 0 {
                break;
            }
            fence(Ordering::Acquire);
            let src_base = c.mic_pcm_phys as usize + rp;
            if (src_base & 3) == 0 && (raw_take & 3) == 0 {
                let (dst_dwords, _) = raw[..raw_take].as_chunks_mut::<4>();
                for (slot, dst_dw) in dst_dwords.iter_mut().enumerate() {
                    let word = unsafe { (src_base as *const u32).add(slot).read_volatile() };
                    *dst_dw = word.to_le_bytes();
                }
            } else {
                let (dst_words, _) = raw[..raw_take].as_chunks_mut::<2>();
                for (slot, dst_w) in dst_words.iter_mut().enumerate() {
                    let sample = unsafe { (src_base as *const u16).add(slot).read_volatile() };
                    *dst_w = sample.to_le_bytes();
                }
            }
            c.mic_read_pos = (rp + raw_take) % MIC_BUF_BYTES;
            (raw_take, channels)
        };
        let (raw_take, channels) = chunk;
        let forward_auto = crate::audio::config().mic_source == cranos_runtime::audio::MicSource::Auto
            && !crate::vr_runtime::is_connected();
        if channels == 1 {
            let mut stereo = [0u8; MIC_CHUNK_BYTES * 2];
            let out_len = upmix_mono_s16le_to_stereo(&raw[..raw_take], &mut stereo);
            let stereo_bytes = &stereo[..out_len];
            MIC_RING.lock().push_stereo_s16le(stereo_bytes);
            if forward_auto {
                crate::audio::push_mic_pcm(stereo_bytes);
            }
        } else {
            let stereo_bytes = &raw[..raw_take];
            MIC_RING.lock().push_stereo_s16le(stereo_bytes);
            if forward_auto {
                crate::audio::push_mic_pcm(stereo_bytes);
            }
        }
    }
}

/// Drains captured 48 kHz interleaved stereo `f32` samples (`[-1.0, 1.0)`) from the HDA mic ring.
pub fn drain_mic_f32(dst: &mut [f32]) -> usize {
    MIC_RING.lock().drain_f32(dst)
}

/// The output exists and has not lost its device.
pub fn is_usable() -> bool {
    is_ready() && !LOST.load(Ordering::Acquire)
}

pub fn restarts() -> u64 {
    RESTARTS.load(Ordering::Acquire)
}

pub fn is_playing() -> bool {
    is_usable() && (stream::RUNNING.load(Ordering::Acquire) || ASYNC_STOP_NS.load(Ordering::Acquire) != 0)
}

pub fn state() -> &'static str {
    if !is_ready() {
        "none"
    } else if !is_usable() {
        "lost"
    } else if is_playing() {
        "playing"
    } else {
        "idle"
    }
}

pub fn summary_line() -> String {
    let stream::Status { underruns, dropped_frames, .. } = stream::status();
    match DEVICE.lock().as_ref().filter(|_| is_ready()) {
        Some(c) => {
            let view = HdaSummaryView {
                pci_loc: c.pci_loc,
                vendor: c.vendor,
                device: c.device,
                codec_vendor: c.codec_vendor,
                pin_nids: &c.pin_nids,
                dac_nids: &c.dac_nids,
                dma_verified: c.dma_verified,
                output_state: state(),
                restarts: restarts(),
                underruns,
                dropped_frames,
            };
            let mut out = String::with_capacity(160);
            let _ = write_hda_summary_line_into(&mut out, &view);
            out
        }
        None => String::from("none"),
    }
}

/// Returns the PCI `(bus, dev, func)` of the initialized HDA audio controller, if any.
pub fn claimed_pci_bdf() -> Option<(u8, u8, u8)> {
    let [none, bus, dev, func] = LOCATION.load(Ordering::Acquire).to_be_bytes();
    (is_ready() && none == 0).then_some((bus, dev, func))
}

/// Programs real Intel HDA DAC output amplifier gain and mute bits across all configured DACs.
/// The restoration of a lost output applies the current volume.
pub fn set_hw_volume(config: cranos_runtime::audio::AudioConfig) {
    if is_usable()
        && let Some(c) = DEVICE.lock().as_mut()
    {
        c.set_volume(config);
    }
}

/// Stops local Intel HDA DMA playback without clearing CranVR headset audio state.
pub fn stop_speakers_only() {
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        let _ = c.stop_dma(false);
        unsafe { (c.pcm_phys as *mut u8).write_bytes(0, PCM_BUF_BYTES) };
    }
}

pub fn stop() {
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        c.stop_dma(true);
    } else {
        crate::vr_runtime::stop_host_pcm();
    }
}

fn stop_natural() {
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(c) = DEVICE.lock().as_mut().filter(|_| is_usable()) {
        c.stop_dma(false);
    }
}

/// Stops stream, CORB, and RIRB DMA engines before ACPI S3 sleep while keeping controller
/// metadata intact so [`resume_after_s3`] can restore the codec without reallocation.
pub fn suspend_for_s3() {
    let Some((bus, dev, func)) = claimed_pci_bdf() else {
        return;
    };
    ASYNC_STOP_NS.store(0, Ordering::Release);
    if let Some(mut device) = DEVICE.try_lock()
        && let Some(c) = device.as_mut()
    {
        c.stop_mic_dma();
        c.stop_stream();
        mmio_w32(c.bar0, REG_INTCTL, 0);
        mmio_w8(c.bar0, REG_CORBCTL, 0);
        mmio_w8(c.bar0, REG_RIRBCTL, 0);
    }
    pci::pci_disable_bus_master(bus, dev, func);
}

fn finish_restore(c: &mut HdaController) {
    LOST.store(false, Ordering::Release);
    c.set_volume(crate::audio::amplifier_config());
}

/// Restores the Intel HD Audio controller and codec verbs after ACPI S3 resume.
pub fn resume_after_s3() -> bool {
    if !is_ready() {
        return false;
    }
    if let Some(c) = DEVICE.lock().as_mut() {
        match c.restore() {
            Attempt::Restored => {
                finish_restore(c);
                return true;
            }
            other => {
                c.retry.tried(cpu::now_nanos(), other);
                LOST.store(true, Ordering::Release);
            }
        }
    }
    false
}

/// Stops stream, CORB, and RIRB DMA engines and clears PCI bus-mastering before reboot.
pub fn shutdown() {
    let Some((bus, dev, func)) = claimed_pci_bdf() else {
        return;
    };
    HDA_READY.store(false, Ordering::Release);
    HDA_MIC_READY.store(false, Ordering::Release);
    // A fault can reboot the machine while this core holds the lock. The end of
    // bus mastering stops all DMA of the controller in that case.
    let deadline = cpu::now_nanos() + 5_000_000;
    while cpu::now_nanos() < deadline {
        if let Some(mut device) = DEVICE.try_lock() {
            if let Some(c) = device.as_mut() {
                c.stop_mic_dma();
                c.stop_stream();
                mmio_w32(c.bar0, REG_INTCTL, 0);
                mmio_w8(c.bar0, REG_CORBCTL, 0);
                mmio_w8(c.bar0, REG_RIRBCTL, 0);
            }
            break;
        }
        core::hint::spin_loop();
    }
    pci::pci_disable_bus_master(bus, dev, func);
}

/// Stops an expired clip, restores a lost output and feeds the stream. Called from the kernel
/// idle/present loops.
pub fn poll() {
    let now = cpu::now_nanos();
    if LOST.load(Ordering::Acquire)
        && let Some(c) = DEVICE.lock().as_mut()
        && c.retry.is_due(now)
    {
        let attempt = c.restore();
        c.retry.tried(cpu::now_nanos(), attempt);
        if attempt == Attempt::Restored {
            RESTARTS.fetch_add(1, Ordering::AcqRel);
            finish_restore(c);
            kprintln!("[hda] Output restored");
        }
    }
    let stop_at = ASYNC_STOP_NS.load(Ordering::Acquire);
    if stop_at == 0 {
        stream::poll();
    } else if now >= stop_at {
        stop_natural();
        stream::poll();
    } else {
        stream::poll_headset_only();
    }
    poll_mic();
}

fn synth_sample(wave: WaveKind, phase: f64, rng: &mut u32) -> f64 {
    match wave {
        WaveKind::Sine => libm::sin(phase * core::f64::consts::TAU),
        WaveKind::Square => {
            if phase < 0.5 {
                0.75
            } else {
                -0.75
            }
        }
        WaveKind::Triangle => {
            if phase < 0.25 {
                4.0 * phase
            } else if phase < 0.75 {
                2.0 - 4.0 * phase
            } else {
                4.0 * phase - 4.0
            }
        }
        WaveKind::Saw => 2.0 * phase - 1.0,
        WaveKind::Noise => {
            *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*rng >> 16) as i16 as f64) / 32768.0
        }
    }
}

#[derive(Clone, Copy)]
enum SynthVoice {
    Tone(f64, WaveKind),
    Kick,
    Snare,
    HiHat,
    Clap,
    Tom,
}

#[derive(Clone, Copy)]
struct StepEvent {
    voices: [Option<SynthVoice>; 6],
    count: usize,
    ms: u32,
}

impl StepEvent {
    fn empty(ms: u32) -> Self {
        Self {
            voices: [None; 6],
            count: 0,
            ms,
        }
    }

    fn push(&mut self, v: SynthVoice) {
        if self.count < self.voices.len() {
            self.voices[self.count] = Some(v);
            self.count += 1;
        }
    }
}

static HEADSET_SCALE_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());
static F32_PCM_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());
static SYNTH_PCM_SCRATCH: SpinMutex<Vec<u8>> = SpinMutex::new(Vec::new());

// Render synthesized events directly into `pcm`, returning duration in milliseconds.
fn render_events_into(events: &[StepEvent], volume: f64, pcm: &mut Vec<u8>) -> u64 {
    let max_frames = (PCM_BUF_BYTES / 4).saturating_sub(512);
    let mut total_frames = 0usize;
    for ev in events {
        let dur_ms = ev.ms.clamp(12, 2400);
        let n = ((SAMPLE_RATE * dur_ms as usize) / 1000).min(max_frames.saturating_sub(total_frames));
        if n == 0 {
            break;
        }
        total_frames += n;
    }
    let tail_frames = SAMPLE_RATE * 12 / 1000;
    let total_bytes = (total_frames + tail_frames) * 4;
    pcm.clear();
    pcm.resize(total_bytes, 0);
    let mut frame_idx = 0usize;
    let mut total_ms = 0u64;
    let mut rng = 0x1234_5678u32;
    let master_amp = volume.clamp(0.05, 0.9) * 19500.0;

    for ev in events {
        let dur_ms = ev.ms.clamp(12, 2400);
        let n_frames = ((SAMPLE_RATE * dur_ms as usize) / 1000).min(max_frames.saturating_sub(frame_idx));
        if n_frames == 0 {
            break;
        }
        total_ms += dur_ms as u64;
        let fade_in = (SAMPLE_RATE * 4 / 1000).min(n_frames / 4).max(1);
        let fade_out = (SAMPLE_RATE * 8 / 1000).min(n_frames / 3).max(1);
        let inv_sr = 1.0 / (SAMPLE_RATE as f64);
        let mix_gain = if ev.count <= 1 {
            1.0
        } else {
            1.0 / libm::sqrt(ev.count as f64)
        };

        let mut phases = [0.0f64; 6];
        let mut prev_noise = [0.0f64; 6];
        let (out_frames, _) = pcm[frame_idx * 4..(frame_idx + n_frames) * 4].as_chunks_mut::<4>();

        for (i, dst_frame) in out_frames.iter_mut().enumerate() {
            let t = (i as f64) * inv_sr;
            let mut sum = 0.0f64;
            for v_idx in 0..ev.count {
                let Some(voice) = ev.voices[v_idx] else {
                    continue;
                };
                match voice {
                    SynthVoice::Tone(freq, wave) => {
                        if freq > 20.0 {
                            let env = if i < fade_in {
                                (i as f64) / (fade_in as f64)
                            } else if i + fade_out > n_frames {
                                ((n_frames - i) as f64) / (fade_out as f64)
                            } else {
                                1.0
                            };
                            sum += synth_sample(wave, phases[v_idx], &mut rng) * env;
                            phases[v_idx] += freq * inv_sr;
                            if phases[v_idx] >= 1.0 {
                                phases[v_idx] -= 1.0;
                            }
                        }
                    }
                    SynthVoice::Kick => {
                        let f = 42.0 + 135.0 * libm::exp(-t * 28.0);
                        let env = libm::exp(-t * 11.5);
                        sum += libm::sin(phases[v_idx] * core::f64::consts::TAU) * env * 1.25;
                        phases[v_idx] += f * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                    }
                    SynthVoice::Snare => {
                        let body = libm::sin(phases[v_idx] * core::f64::consts::TAU) * libm::exp(-t * 22.0);
                        phases[v_idx] += 195.0 * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                        let n = synth_sample(WaveKind::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx] * 0.65;
                        prev_noise[v_idx] = n;
                        sum += body * 0.55 + hp * 0.85 * libm::exp(-t * 17.0);
                    }
                    SynthVoice::HiHat => {
                        let n = synth_sample(WaveKind::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx];
                        prev_noise[v_idx] = n;
                        sum += hp * 0.55 * libm::exp(-t * 62.0);
                    }
                    SynthVoice::Clap => {
                        let n = synth_sample(WaveKind::Noise, 0.0, &mut rng);
                        let hp = n - prev_noise[v_idx] * 0.5;
                        prev_noise[v_idx] = n;
                        let burst = if t < 0.026 {
                            let b = (t * 115.0) - libm::floor(t * 115.0);
                            if b < 0.55 { 1.0 } else { 0.2 }
                        } else {
                            libm::exp(-(t - 0.026) * 24.0)
                        };
                        sum += hp * 0.85 * burst;
                    }
                    SynthVoice::Tom => {
                        let f = 68.0 + 66.0 * libm::exp(-t * 16.0);
                        let env = libm::exp(-t * 10.5);
                        sum += libm::sin(phases[v_idx] * core::f64::consts::TAU) * env;
                        phases[v_idx] += f * inv_sr;
                        if phases[v_idx] >= 1.0 {
                            phases[v_idx] -= 1.0;
                        }
                    }
                }
            }
            // Gentle soft saturation keeps chords + drums punchy without clipping
            let scaled = sum * mix_gain;
            let shaped = if scaled > 1.0 {
                1.0 - 0.15 / scaled
            } else if scaled < -1.0 {
                -1.0 - 0.15 / scaled
            } else {
                scaled
            };
            let s = ((shaped * master_amp) as i32).clamp(-30000, 30000) as i16;
            let [a, b] = s.to_le_bytes();
            *dst_frame = [a, b, a, b];
        }
        frame_idx += n_frames;
    }

    total_ms
}

fn parse_voice(token: &str, wave: WaveKind) -> Option<SynthVoice> {
    let t = token.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("R") || t.eq_ignore_ascii_case("REST") || t == "-" {
        return None;
    }
    if t.eq_ignore_ascii_case("K") || t.eq_ignore_ascii_case("KICK") || t.eq_ignore_ascii_case("BD") {
        return Some(SynthVoice::Kick);
    }
    if t.eq_ignore_ascii_case("S") || t.eq_ignore_ascii_case("SNARE") || t.eq_ignore_ascii_case("SD") {
        return Some(SynthVoice::Snare);
    }
    if t.eq_ignore_ascii_case("H") || t.eq_ignore_ascii_case("HIHAT") || t.eq_ignore_ascii_case("HH") || t.eq_ignore_ascii_case("HAT") {
        return Some(SynthVoice::HiHat);
    }
    if t.eq_ignore_ascii_case("P") || t.eq_ignore_ascii_case("CLAP") || t.eq_ignore_ascii_case("CP") {
        return Some(SynthVoice::Clap);
    }
    if t.eq_ignore_ascii_case("T") || t.eq_ignore_ascii_case("TOM") {
        return Some(SynthVoice::Tom);
    }
    note_name_to_hz(t).filter(|&hz| hz > 20.0).map(|hz| SynthVoice::Tone(hz, wave))
}

fn parse_step_event(pitch_spec: &str, ms: u32, wave: WaveKind) -> StepEvent {
    let mut ev = StepEvent::empty(ms.clamp(15, 2200));
    for part in pitch_spec.split('+') {
        if let Some(v) = parse_voice(part, wave) {
            ev.push(v);
        }
    }
    ev
}

// All submissions run on the desktop core. The driver can also receive
// legacy sounds. Every stream reset clears ownership before another start.
static OWNER: AtomicU64 = AtomicU64::new(0);
static NEXT_OUTPUT: AtomicU64 = AtomicU64::new(1);

pub enum OutputError {
    Busy,
    Unavailable,
    Invalid,
    Timeout,
}

pub struct Output(u64);

impl Output {
    pub fn new() -> Self {
        Self(NEXT_OUTPUT.fetch_add(1, Ordering::Relaxed))
    }

    pub fn stream(&self, pcm: &[u8]) -> Result<(), OutputError> {
        stream::submit(self.0, pcm)
    }

    pub fn release(&self) -> Result<(), OutputError> {
        stream::release(self.0);
        if self.0 != 0 && OWNER.load(Ordering::Acquire) == self.0 {
            stop();
            if OWNER.load(Ordering::Acquire) == self.0 {
                return Err(OutputError::Timeout);
            }
        }
        Ok(())
    }

    /// Interleaved signed 16-bit stereo at 48 kHz. Keep at least as much
    /// silence as sound to cover a delayed timer poll.
    pub fn play(&self, pcm: &[u8]) -> Result<(), OutputError> {
        const FRAME_BYTES: usize = 4;
        if !is_ready() || self.0 == 0 {
            return Err(OutputError::Unavailable);
        }
        if pcm.is_empty() || pcm.len() % FRAME_BYTES != 0 || pcm.len() > PCM_BUF_BYTES / 2 {
            return Err(OutputError::Invalid);
        }
        poll();
        if stream::RUNNING.load(Ordering::Acquire)
            || (ASYNC_STOP_NS.load(Ordering::Acquire) != 0 && OWNER.load(Ordering::Acquire) != self.0)
        {
            return Err(OutputError::Busy);
        }
        clip(pcm, self.0)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = self.release();
    }
}

fn scale_s16le(src: &[u8], dst: &mut [u8], vol_pct: u8) {
    scale_s16le_exact(src, dst, vol_pct);
}

/// Play one clip on the selected outputs. A muted or lost output plays nothing.
fn clip(pcm: &[u8], owner: u64) -> Result<(), OutputError> {
    let cfg = crate::audio::config();
    let (to_speakers, to_headset) = cfg.sink_route(crate::vr_runtime::is_connected(), is_usable());
    let now = cpu::now_nanos();
    if to_speakers {
        let spk_vol = cfg.effective_speakers_volume_pct();
        let mut device = DEVICE.lock();
        let c = device.as_mut().filter(|c| c.dma_verified).ok_or(OutputError::Unavailable)?;
        if !c.stop_dma(false) {
            return Err(OutputError::Timeout);
        }
        // The device sees only its own DMA allocation. A zero tail keeps the
        // clip from looping immediately if the desktop misses its deadline.
        unsafe {
            let dst = core::slice::from_raw_parts_mut(c.pcm_phys as *mut u8, PCM_BUF_BYTES);
            let (sound, tail) = dst.split_at_mut_checked(pcm.len()).ok_or(OutputError::Invalid)?;
            scale_s16le(pcm, sound, spk_vol);
            tail.fill(0);
        }
        if !c.reset_and_start_stream(PCM_BUF_BYTES) {
            c.lose("the clip did not start");
            return Err(OutputError::Timeout);
        }
        let duration = (pcm.len() / 4) as u64 * 1_000_000_000 / SAMPLE_RATE as u64;
        OWNER.store(owner, Ordering::Release);
        ASYNC_STOP_NS.store(now + duration + 8_000_000, Ordering::Release);
    }
    if to_headset {
        let vr_vol = cfg.effective_headset_volume_pct();
        if vr_vol >= 100 {
            crate::vr_runtime::push_host_pcm_s16le(pcm, now);
        } else if vr_vol > 0 {
            if pcm.len() <= STACK_PCM_BYTES {
                let mut scaled = [0u8; STACK_PCM_BYTES];
                let dst = &mut scaled[..pcm.len()];
                scale_s16le(pcm, dst, vr_vol);
                crate::vr_runtime::push_host_pcm_s16le(dst, now);
            } else {
                let mut scaled = HEADSET_SCALE_SCRATCH.lock();
                if scaled.len() < pcm.len() {
                    scaled.resize(pcm.len(), 0);
                }
                let dst = &mut scaled[..pcm.len()];
                scale_s16le(pcm, dst, vr_vol);
                crate::vr_runtime::push_host_pcm_s16le(dst, now);
            }
        }
    }
    Ok(())
}

fn audible() -> bool {
    crate::audio::effective_sinks() != (false, false)
}

/// Plays interleaved 48 kHz stereo `f32` PCM samples (`[-1.0, 1.0]`).
/// Used by `cranpose-audio`'s bare-metal output backend (`demo_host`).
#[allow(dead_code)]
pub fn play_pcm_f32_stereo(samples: &[f32]) -> bool {
    if samples.len() < 2 || !audible() {
        return false;
    }
    let count = samples.len().min(PCM_BUF_BYTES / 2) & !1usize;
    let byte_len = count * 2;
    let submit = |pcm: &[u8]| -> bool {
        if stream::RUNNING.load(Ordering::Acquire) {
            let max_len = cranos_runtime::audio::mixer::CAPACITY & !3usize;
            return stream::submit_chime(&pcm[..pcm.len().min(max_len)]);
        }
        clip(pcm, 0).is_ok()
    };
    if byte_len <= STACK_PCM_BYTES {
        let mut stack_pcm = [0u8; STACK_PCM_BYTES];
        let written = convert_f32_stereo_to_s16le(&samples[..count], &mut stack_pcm[..byte_len]);
        return submit(&stack_pcm[..written]);
    }
    let mut pcm = F32_PCM_SCRATCH.lock();
    if pcm.len() < byte_len {
        pcm.resize(byte_len, 0);
    }
    let written = convert_f32_stereo_to_s16le(&samples[..count], &mut pcm[..byte_len]);
    submit(&pcm[..written])
}

/// Fires a non-blocking hardware DMA sound effect (single tone).
pub fn play_sfx_async(freq_hz: f64, ms: u32, wave: WaveKind) -> bool {
    let mut ev = StepEvent::empty(ms.clamp(15, 2200));
    if freq_hz > 20.0 {
        ev.push(SynthVoice::Tone(freq_hz, wave));
    }
    play_event_async(ev)
}

/// Fires a non-blocking polyphonic chord + drum hit (e.g. `"K+H+C3+E3+G3"`).
pub fn play_chord_async(spec: &str, ms: u32, wave: WaveKind) -> bool {
    let ev = parse_step_event(spec, ms, wave);
    if ev.count == 0 {
        return false;
    }
    play_event_async(ev)
}

/// Fires a non-blocking synthesized drum hit (`kick`, `snare`, `hihat`, `clap`, `tom`).
pub fn play_drum_async(kind: &str) -> bool {
    play_chord_async(kind, 180, WaveKind::Sine)
}

fn play_event_async(ev: StepEvent) -> bool {
    if !audible() {
        return false;
    }
    let mut pcm = SYNTH_PCM_SCRATCH.lock();
    let _ = render_events_into(&[ev], 0.70, &mut pcm);
    if stream::RUNNING.load(Ordering::Acquire) {
        let max_len = cranos_runtime::audio::mixer::CAPACITY & !3usize;
        return stream::submit_chime(&pcm[..pcm.len().min(max_len)]);
    }
    clip(&pcm, 0).is_ok()
}

fn play_events_blocking(events: &[StepEvent]) -> Result<(usize, u64), &'static str> {
    if !is_ready() && !audible() {
        return Err("no Intel HDA audio device ready");
    }
    if events.is_empty() {
        return Ok((0, 0));
    }
    let mut played_steps = 0usize;
    let mut played_ms = 0u64;
    let mut idx = 0usize;

    while idx < events.len() {
        let mut chunk_ms = 0u32;
        let start = idx;
        while idx < events.len() {
            let d = events[idx].ms.clamp(15, 2200);
            if idx > start && chunk_ms + d > 2200 {
                break;
            }
            chunk_ms += d;
            idx += 1;
        }
        let slice = &events[start..idx];
        let dur_ms = {
            let mut pcm = SYNTH_PCM_SCRATCH.lock();
            let dur_ms = render_events_into(slice, 0.74, &mut pcm);
            clip(&pcm, 0).map_err(|_| "HDA start failed")?;
            dur_ms
        };
        let deadline = cpu::now_nanos() + (dur_ms + 18) * 1_000_000;
        let mut aborted = false;
        while cpu::now_nanos() < deadline && !aborted {
            ps2::poll();
            xhci::poll_transfers_only();
            input::poll_serial();
            while let Some(ev) = input::pop() {
                if matches!(ev, InputEvent::KeyDown { key: KeyCode::Escape, .. }) {
                    aborted = true;
                }
            }
            fb::pump_live_mid_inference();
            // The desktop loop cannot service the headset during a blocking tone.
            if crate::vr_runtime::is_connected() {
                crate::vr_host::poll();
            }
            cpu::busy_wait_us(2_000);
        }
        stop();
        played_steps += slice.len();
        played_ms += dur_ms;
        if aborted {
            break;
        }
    }
    Ok((played_steps, played_ms))
}

pub fn play_tone_blocking(freq_hz: f64, ms: u32, wave: WaveKind) -> Result<u64, &'static str> {
    let mut ev = StepEvent::empty(ms.clamp(15, 2200));
    if freq_hz > 20.0 {
        ev.push(SynthVoice::Tone(freq_hz, wave));
    }
    let (_, dur) = play_events_blocking(&[ev])?;
    Ok(dur)
}

fn note_name_to_hz(token: &str) -> Option<f64> {
    let t = token.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("R") || t.eq_ignore_ascii_case("REST") || t == "-" {
        return Some(0.0);
    }
    if t.as_bytes()[0].is_ascii_digit() {
        return t.parse::<f64>().ok().map(|f| f.clamp(0.0, 12000.0));
    }
    let bytes = t.as_bytes();
    let base_semi: i32 = match bytes[0].to_ascii_uppercase() {
        b'C' => 0,
        b'D' => 2,
        b'E' => 4,
        b'F' => 5,
        b'G' => 7,
        b'A' => 9,
        b'B' => 11,
        _ => return None,
    };
    let mut i = 1usize;
    let mut acc = 0i32;
    if i < bytes.len() && (bytes[i] == b'#' || bytes[i] == b's' || bytes[i] == b'S') {
        acc = 1;
        i += 1;
    } else if i < bytes.len() && (bytes[i] == b'b' || bytes[i] == b'B') {
        acc = -1;
        i += 1;
    }
    let octave: i32 = if i < bytes.len() {
        t[i..].parse::<i32>().ok()?.clamp(1, 8)
    } else {
        4
    };
    let midi = (octave + 1) * 12 + base_semi + acc;
    Some(440.0 * libm::pow(2.0, ((midi - 69) as f64) / 12.0))
}

/// Parses and plays polyphonic chords, drums, and melodies such as:
/// `"C4+E4+G4:220 F4+A4+C5:220 G4+B4+D5:220 C5+E5+G5:400"`
/// or `"saw: K+C3:140 H+G3:140 S+C4+E4:140 H+G3:140"`.
pub fn play_melody(spec: &str, default_wave: WaveKind) -> Result<(usize, u64), &'static str> {
    let mut wave = default_wave;
    let mut body = spec.trim();
    if let Some((prefix, rest)) = body.split_once(':') {
        let p = prefix.trim();
        if p.eq_ignore_ascii_case("sine")
            || p.eq_ignore_ascii_case("square")
            || p.eq_ignore_ascii_case("triangle")
            || p.eq_ignore_ascii_case("tri")
            || p.eq_ignore_ascii_case("saw")
            || p.eq_ignore_ascii_case("noise")
        {
            wave = WaveKind::parse(p);
            body = rest.trim();
        }
    }

    let mut events = [StepEvent::empty(180); 128];
    let mut event_count = 0usize;
    for raw_tok in body.split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ';') {
        let tok = raw_tok.trim();
        if tok.is_empty() {
            continue;
        }
        let (pitch_s, dur_ms) = if let Some((p, d)) = tok.split_once(':') {
            (p, d.trim().parse::<u32>().unwrap_or(180))
        } else {
            (tok, 180)
        };
        let is_rest = pitch_s.eq_ignore_ascii_case("R")
            || pitch_s.eq_ignore_ascii_case("REST")
            || pitch_s == "-";
        let ev = parse_step_event(pitch_s, dur_ms, wave);
        if ev.count > 0 || is_rest {
            events[event_count] = ev;
            event_count += 1;
            if event_count >= events.len() {
                break;
            }
        }
    }
    if event_count == 0 {
        return Err("melody contained no valid notes/chords/drums (example: 'K+C3:150 H+E4:150 S+G4+C5:250')");
    }
    play_events_blocking(&events[..event_count])
}
