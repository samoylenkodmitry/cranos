use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use super::locate::read_candidate_source;
use super::parse::parse_tlv_firmware;
use super::types::{CandidateFirmware, MAX_DECOMPRESSED_BYTES, ParsedFirmware};

fn write_zstd_err(stage: &str, err: impl core::fmt::Debug) -> String {
    let mut out = String::with_capacity(48);
    let _ = write!(out, "zstd {stage} failed: {err:?}");
    out
}

pub enum FirmwareLoadProgress {
    Deferred,
    More,
    Ready(ParsedFirmware),
}

struct DecompressState {
    source_name: String,
    compressed: Vec<u8>,
    cursor: usize,
    dec: ruzstd::decoding::FrameDecoder,
    out: Vec<u8>,
    scratch: Vec<u8>,
}

enum LoaderStage {
    Locate,
    Deferred,
    Decompressing(Box<DecompressState>),
    Done,
}

/// Incremental AX200 firmware loader that decodes zstd blocks in bounded slices
/// so the desktop loop never stalls during boot.
pub struct IncrementalFirmwareLoader {
    stage: LoaderStage,
}

impl IncrementalFirmwareLoader {
    pub fn new() -> Self {
        Self {
            stage: LoaderStage::Locate,
        }
    }

    pub fn step(
        &mut self,
        now_ns: impl Fn() -> u64,
        budget_ns: u64,
        volumes_ready: bool,
    ) -> Result<FirmwareLoadProgress, String> {
        let stage = core::mem::replace(&mut self.stage, LoaderStage::Done);
        match stage {
            LoaderStage::Locate => match read_candidate_source() {
                None if !volumes_ready => {
                    self.stage = LoaderStage::Deferred;
                    Ok(FirmwareLoadProgress::Deferred)
                }
                None => Err(String::from(
                    "no iwlwifi-cc-a0-*.ucode[.zst] firmware found on ext4 or ESP",
                )),
                Some(CandidateFirmware::Plain { source_name, data }) => {
                    let parsed = parse_tlv_firmware(source_name, &data)?;
                    Ok(FirmwareLoadProgress::Ready(parsed))
                }
                Some(CandidateFirmware::Compressed { source_name, data }) => {
                    let mut dec = ruzstd::decoding::FrameDecoder::new();
                    let mut src = data.as_slice();
                    dec.init(&mut src).map_err(|e| write_zstd_err("init", e))?;
                    let cursor = data.len() - src.len();
                    let out = Vec::with_capacity((data.len() * 3).min(MAX_DECOMPRESSED_BYTES));
                    let scratch = vec![0u8; 65536];
                    self.stage = LoaderStage::Decompressing(Box::new(DecompressState {
                        source_name,
                        compressed: data,
                        cursor,
                        dec,
                        out,
                        scratch,
                    }));
                    Ok(FirmwareLoadProgress::More)
                }
            },
            LoaderStage::Deferred => {
                if !volumes_ready {
                    self.stage = LoaderStage::Deferred;
                    return Ok(FirmwareLoadProgress::Deferred);
                }
                self.stage = LoaderStage::Locate;
                self.step(now_ns, budget_ns, true)
            }
            LoaderStage::Decompressing(mut state) => {
                let start = now_ns();
                loop {
                    if !state.dec.is_finished() {
                        if state.cursor >= state.compressed.len() {
                            return Err(String::from("truncated zstd firmware stream"));
                        }
                        let mut src = &state.compressed[state.cursor..];
                        state
                            .dec
                            .decode_blocks(
                                &mut src,
                                ruzstd::decoding::BlockDecodingStrategy::UptoBytes(65536),
                            )
                            .map_err(|e| write_zstd_err("decode", e))?;
                        state.cursor = state.compressed.len() - src.len();
                    }
                    while state.dec.can_collect() > 0 {
                        let want = state.dec.can_collect().min(state.scratch.len());
                        let got = ruzstd::io_nostd::Read::read(
                            &mut state.dec,
                            &mut state.scratch[..want],
                        )
                        .map_err(|e| write_zstd_err("read", e))?;
                        if got == 0 {
                            break;
                        }
                        if state.out.len().saturating_add(got) > MAX_DECOMPRESSED_BYTES {
                            return Err(String::from("decompressed firmware exceeds size limit"));
                        }
                        state.out.extend_from_slice(&state.scratch[..got]);
                    }
                    if state.dec.is_finished() && state.dec.can_collect() == 0 {
                        let parsed = parse_tlv_firmware(state.source_name, &state.out)?;
                        return Ok(FirmwareLoadProgress::Ready(parsed));
                    }
                    if now_ns().saturating_sub(start) >= budget_ns {
                        self.stage = LoaderStage::Decompressing(state);
                        return Ok(FirmwareLoadProgress::More);
                    }
                }
            }
            LoaderStage::Done => Err(String::from("firmware loader already finished")),
        }
    }
}
