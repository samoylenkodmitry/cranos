use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::fb_kvm_stream_hotpath::{
    RfbClientMsg, RfbParseStatus, RfbPixelFormat, parse_rfb_running_msg, write_rfb_server_init,
};

use crate::fb;

pub(super) const TILE_SIZE: u32 = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum VncState {
    AwaitVersion,
    AwaitSecSelect,
    AwaitClientInit,
    Running,
}

pub struct VncSession {
    pub(super) state: VncState,
    pub(super) fmt: RfbPixelFormat,
    pub(super) shift_down: bool,
    pub(super) ctrl_down: bool,
    pub(super) alt_down: bool,
    pub(super) prev_buttons: u8,
    pub(super) last_frame_seq: u64,
    pub(super) pending_fbu: Option<(bool, u16, u16, u16, u16)>,
    pub(super) tile_hashes: Vec<u64>,
    pub(super) dirty_rects: Vec<(u32, u32, u32, u32)>,
    pub(super) tiles_x: usize,
    pub(super) tiles_y: usize,
}

impl VncSession {
    pub fn new() -> Self {
        Self {
            state: VncState::AwaitVersion,
            fmt: RfbPixelFormat::DEFAULT_BGRX32,
            shift_down: false,
            ctrl_down: false,
            alt_down: false,
            prev_buttons: 0,
            last_frame_seq: 0,
            pending_fbu: None,
            tile_hashes: Vec::new(),
            dirty_rects: Vec::new(),
            tiles_x: 0,
            tiles_y: 0,
        }
    }

    pub fn on_accept(&mut self, tx_buf: &mut Vec<u8>) {
        tx_buf.extend_from_slice(b"RFB 003.008\n");
    }

    /// Consumes complete RFB messages from `rx_buf` and appends replies to `tx_buf`.
    /// Returns `false` if the client violated the protocol and should be disconnected.
    pub fn on_rx(&mut self, rx_buf: &mut Vec<u8>, tx_buf: &mut Vec<u8>) -> bool {
        let mut cursor = 0usize;
        let mut ok_protocol = true;
        loop {
            let rem = &rx_buf[cursor..];
            match self.state {
                VncState::AwaitVersion => {
                    if rem.len() < 12 {
                        break;
                    }
                    let ok = rem.starts_with(b"RFB ");
                    cursor += 12;
                    if !ok {
                        ok_protocol = false;
                        break;
                    }
                    // Advertise 1 security type: 1 = None (LAN bare-metal KVM)
                    tx_buf.extend_from_slice(&[1u8, 1u8]);
                    self.state = VncState::AwaitSecSelect;
                }
                VncState::AwaitSecSelect => {
                    if rem.is_empty() {
                        break;
                    }
                    let sec = rem[0];
                    cursor += 1;
                    if sec != 1 {
                        // SecurityResult = 1 (Failed)
                        tx_buf.extend_from_slice(&1u32.to_be_bytes());
                        ok_protocol = false;
                        break;
                    }
                    // SecurityResult = 0 (OK)
                    tx_buf.extend_from_slice(&0u32.to_be_bytes());
                    self.state = VncState::AwaitClientInit;
                }
                VncState::AwaitClientInit => {
                    if rem.is_empty() {
                        break;
                    }
                    let _shared = rem[0];
                    cursor += 1;
                    let (w, h) = fb::screen_dims();
                    write_rfb_server_init(tx_buf, w, h, b"CranOS Bare-Metal KVM");

                    self.tiles_x = (w as usize).div_ceil(TILE_SIZE as usize);
                    self.tiles_y = (h as usize).div_ceil(TILE_SIZE as usize);
                    let tile_count = self.tiles_x * self.tiles_y;
                    self.tile_hashes = vec![0u64; tile_count];
                    self.dirty_rects.clear();
                    self.dirty_rects.reserve(tile_count);
                    self.state = VncState::Running;
                }
                VncState::Running => match parse_rfb_running_msg(rem) {
                    RfbParseStatus::NeedMore => break,
                    RfbParseStatus::ProtocolError => {
                        ok_protocol = false;
                        break;
                    }
                    RfbParseStatus::Message { msg, consumed } => {
                        cursor += consumed;
                        match msg {
                            RfbClientMsg::SetPixelFormat(Some(fmt)) => {
                                self.fmt = fmt;
                                // Invalidate tile cache so next frame re-encodes in new format
                                self.tile_hashes.fill(0);
                                self.last_frame_seq = 0;
                            }
                            RfbClientMsg::SetPixelFormat(None)
                            | RfbClientMsg::SetEncodings
                            | RfbClientMsg::ClientCutText => {}
                            RfbClientMsg::FramebufferUpdateRequest {
                                incremental,
                                x,
                                y,
                                w,
                                h,
                            } => {
                                self.pending_fbu = Some((incremental, x, y, w, h));
                                self.maybe_flush_fbu(tx_buf);
                            }
                            RfbClientMsg::KeyEvent { down, keysym } => {
                                self.handle_key_event(down, keysym);
                            }
                            RfbClientMsg::PointerEvent { mask, x, y } => {
                                self.handle_pointer_event(mask, x, y);
                            }
                        }
                    }
                },
            }
        }
        if cursor > 0 {
            if cursor >= rx_buf.len() {
                rx_buf.clear();
            } else {
                rx_buf.drain(..cursor);
            }
        }
        ok_protocol
    }
}
