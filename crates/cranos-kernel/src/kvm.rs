//! Bare-metal Remote KVM: RFB 3.8 VNC Server (`:5900`) & HTTP KVM Console (`:8080/kvm`).
//!
//! Reads directly from CranOS's RAM-backed framebuffer shadow (`fb::tile_hash`,
//! `fb::encode_rect_rfb`, `fb::encode_screen_bmp`) and injects keyboard/mouse events
//! straight into `crate::input` with zero external libraries or Linux userspace.

use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::fb_kvm_stream_hotpath::{
    RfbClientMsg, RfbParseStatus, RfbPixelFormat, kvm_json_bool, kvm_json_int, kvm_json_str_cow,
    kvm_scale_param, parse_rfb_running_msg, write_rfb_fbu_header, write_rfb_raw_rect_header,
    write_rfb_server_init,
};

use crate::fb;
use crate::input::{self, InputEvent, KeyCode};

const TILE_SIZE: u32 = 64;

#[derive(Clone, Copy, PartialEq, Eq)]
enum VncState {
    AwaitVersion,
    AwaitSecSelect,
    AwaitClientInit,
    Running,
}

pub struct VncSession {
    state: VncState,
    fmt: RfbPixelFormat,
    shift_down: bool,
    ctrl_down: bool,
    alt_down: bool,
    prev_buttons: u8,
    last_frame_seq: u64,
    pending_fbu: Option<(bool, u16, u16, u16, u16)>,
    tile_hashes: Vec<u64>,
    dirty_rects: Vec<(u32, u32, u32, u32)>,
    tiles_x: usize,
    tiles_y: usize,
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

    /// Flushes a deferred incremental `FramebufferUpdate` once the shadow framebuffer changes.
    pub fn maybe_flush_fbu(&mut self, tx_buf: &mut Vec<u8>) {
        if self.state != VncState::Running || tx_buf.len() > 262_144 {
            return;
        }
        let Some((incremental, rx, ry, rw, rh)) = self.pending_fbu else {
            return;
        };
        let cur_seq = fb::screen_frame_seq();
        if incremental && cur_seq == self.last_frame_seq {
            return;
        }
        // Synchronize the live GPU front swapchain slot into `fb.shadow` ONCE before tile
        // hashing and encoding. If GPU readback is busy or fails, keep `pending_fbu` and
        // `last_frame_seq` pending so a VNC-only viewer never misses a GPU update!
        if !crate::gpu_compositor::sync_front_to_shadow_if_needed() {
            return;
        }
        let (fw, fh) = fb::screen_dims();
        if fw == 0 || fh == 0 {
            return;
        }
        let x0 = (rx as u32).min(fw);
        let y0 = (ry as u32).min(fh);
        let x1 = ((rx as u32) + (rw as u32)).min(fw);
        let y1 = ((ry as u32) + (rh as u32)).min(fh);
        if x1 <= x0 || y1 <= y0 {
            self.pending_fbu = None;
            return;
        }

        let tx0 = (x0 / TILE_SIZE) as usize;
        let ty0 = (y0 / TILE_SIZE) as usize;
        let tx1 = (((x1 - 1) / TILE_SIZE) as usize + 1).min(self.tiles_x);
        let ty1 = (((y1 - 1) / TILE_SIZE) as usize + 1).min(self.tiles_y);

        self.dirty_rects.clear();
        for ty in ty0..ty1 {
            let py = (ty as u32) * TILE_SIZE;
            let ph = TILE_SIZE.min(fh - py);
            for tx in tx0..tx1 {
                let px = (tx as u32) * TILE_SIZE;
                let pw = TILE_SIZE.min(fw - px);
                let idx = ty * self.tiles_x + tx;
                let h = fb::tile_hash(px, py, pw, ph);
                if !incremental || self.tile_hashes.get(idx).copied() != Some(h) {
                    if idx < self.tile_hashes.len() {
                        self.tile_hashes[idx] = h;
                    }
                    self.dirty_rects.push((px, py, pw, ph));
                }
            }
        }

        self.last_frame_seq = cur_seq;
        if self.dirty_rects.is_empty() && incremental {
            return;
        }

        self.pending_fbu = None;
        let fmt = self.fmt;
        if !incremental && self.dirty_rects.len() == (tx1 - tx0) * (ty1 - ty0) {
            // Single full rectangle for initial non-incremental frame (minimal RFB framing)
            let w = x1 - x0;
            let h = y1 - y0;
            tx_buf.reserve(16 + (w as usize) * (h as usize) * fmt.bytes_per_pixel());
            write_rfb_fbu_header(tx_buf, 1);
            write_rfb_raw_rect_header(tx_buf, x0 as u16, y0 as u16, w as u16, h as u16);
            fb::encode_rect_rfb(
                x0,
                y0,
                w,
                h,
                fmt.bpp,
                fmt.r_max,
                fmt.g_max,
                fmt.b_max,
                fmt.r_shift,
                fmt.g_shift,
                fmt.b_shift,
                fmt.big_endian,
                tx_buf,
            );
            return;
        }

        let rect_count = self.dirty_rects.len().min(u16::MAX as usize);
        let bpp_bytes = fmt.bytes_per_pixel();
        let total_px_bytes: usize = self.dirty_rects[..rect_count]
            .iter()
            .map(|&(_, _, pw, ph)| (pw as usize) * (ph as usize) * bpp_bytes)
            .sum();
        tx_buf.reserve(4 + rect_count * 12 + total_px_bytes);
        write_rfb_fbu_header(tx_buf, rect_count as u16);
        for &(px, py, pw, ph) in &self.dirty_rects[..rect_count] {
            write_rfb_raw_rect_header(tx_buf, px as u16, py as u16, pw as u16, ph as u16);
            fb::encode_rect_rfb(
                px,
                py,
                pw,
                ph,
                fmt.bpp,
                fmt.r_max,
                fmt.g_max,
                fmt.b_max,
                fmt.r_shift,
                fmt.g_shift,
                fmt.b_shift,
                fmt.big_endian,
                tx_buf,
            );
        }
    }

    fn handle_key_event(&mut self, down: bool, keysym: u32) {
        if crate::lock_screen::is_shown() {
            return;
        }
        let held = match keysym {
            0xFFE1 | 0xFFE2 => Some(&mut self.shift_down),
            0xFFE3 | 0xFFE4 => Some(&mut self.ctrl_down),
            0xFFE9 | 0xFFEA => Some(&mut self.alt_down),
            _ => None,
        };
        if let Some(held) = held {
            *held = down;
            let (shift, ctrl, alt) = (self.shift_down, self.ctrl_down, self.alt_down);
            input::push(InputEvent::ModifiersChanged {
                shift,
                ctrl,
                alt,
                meta: false,
            });
            return;
        }
        let key = match keysym {
            0x0020..=0x007E => KeyCode::Char((keysym as u8) as char),
            0xFF0D | 0xFF8D => KeyCode::Enter,
            0xFF08 => KeyCode::Backspace,
            0xFFFF => KeyCode::Delete,
            0xFF09 => KeyCode::Tab,
            0xFF1B => KeyCode::Escape,
            0xFF50 => KeyCode::Home,
            0xFF51 => KeyCode::Left,
            0xFF52 => KeyCode::Up,
            0xFF53 => KeyCode::Right,
            0xFF54 => KeyCode::Down,
            0xFF55 => KeyCode::PageUp,
            0xFF56 => KeyCode::PageDown,
            0xFF57 => KeyCode::End,
            0xFFBE => KeyCode::F1,
            0xFFBF => KeyCode::F2,
            0xFFC0 => KeyCode::F3,
            0xFFC1 => KeyCode::F4,
            0xFFC2 => KeyCode::F5,
            0xFFC3 => KeyCode::F6,
            0xFFC4 => KeyCode::F7,
            0xFFC5 => KeyCode::F8,
            0xFFC6 => KeyCode::F9,
            0xFFC7 => KeyCode::F10,
            0xFFC8 => KeyCode::F11,
            0xFFC9 => KeyCode::F12,
            0xFFCA => KeyCode::F13,
            0xFF61 => KeyCode::PrintScreen,
            _ => return,
        };
        if down {
            input::push(InputEvent::KeyDown {
                key,
                shift: self.shift_down,
                ctrl: self.ctrl_down,
                alt: self.alt_down,
            });
        } else {
            input::push(InputEvent::KeyUp { key });
        }
    }

    fn handle_pointer_event(&mut self, mask: u8, px: u16, py: u16) {
        if crate::lock_screen::is_shown() {
            return;
        }
        let (fw, fh) = fb::screen_dims();
        if fw > 1 && fh > 1 {
            let ax = (((px as u32).min(fw - 1) as u64) * 32767 / (fw - 1) as u64) as u16;
            let ay = (((py as u32).min(fh - 1) as u64) * 32767 / (fh - 1) as u64) as u16;
            input::push(InputEvent::MouseAbs { x: ax, y: ay });
        }
        let changed = mask ^ self.prev_buttons;
        if (changed & 0x01) != 0 {
            input::push(InputEvent::MouseButton {
                button: 0,
                pressed: (mask & 0x01) != 0,
            });
        }
        if (changed & 0x02) != 0 {
            input::push(InputEvent::MouseButton {
                button: 2,
                pressed: (mask & 0x02) != 0,
            });
        }
        if (changed & 0x04) != 0 {
            input::push(InputEvent::MouseButton {
                button: 1,
                pressed: (mask & 0x04) != 0,
            });
        }
        if (changed & 0x08) != 0 && (mask & 0x08) != 0 {
            input::push(InputEvent::MouseWheel { delta: 1 });
        }
        if (changed & 0x10) != 0 && (mask & 0x10) != 0 {
            input::push(InputEvent::MouseWheel { delta: -1 });
        }
        self.prev_buttons = mask;
    }
}

// ============================================================================
// HTTP KVM Input Injection & Embedded HTML5 Remote Console
// ============================================================================

pub fn parse_scale_param(path: &str) -> u32 {
    kvm_scale_param(path)
}

fn parse_key_code(code: &str) -> Option<KeyCode> {
    match code {
        "Enter" | "Return" => Some(KeyCode::Enter),
        "Backspace" => Some(KeyCode::Backspace),
        "Delete" => Some(KeyCode::Delete),
        "Tab" => Some(KeyCode::Tab),
        "Escape" | "Esc" => Some(KeyCode::Escape),
        "ArrowLeft" | "Left" => Some(KeyCode::Left),
        "ArrowRight" | "Right" => Some(KeyCode::Right),
        "ArrowUp" | "Up" => Some(KeyCode::Up),
        "ArrowDown" | "Down" => Some(KeyCode::Down),
        "Home" => Some(KeyCode::Home),
        "End" => Some(KeyCode::End),
        "PageUp" => Some(KeyCode::PageUp),
        "PageDown" => Some(KeyCode::PageDown),
        "F1" => Some(KeyCode::F1),
        "F2" => Some(KeyCode::F2),
        "F3" => Some(KeyCode::F3),
        "F4" => Some(KeyCode::F4),
        "F5" => Some(KeyCode::F5),
        "F6" => Some(KeyCode::F6),
        "F7" => Some(KeyCode::F7),
        "F8" => Some(KeyCode::F8),
        "F9" => Some(KeyCode::F9),
        "F10" => Some(KeyCode::F10),
        "F11" => Some(KeyCode::F11),
        "F12" => Some(KeyCode::F12),
        "F13" => Some(KeyCode::F13),
        "PrintScreen" | "PrtScr" | "SysRq" => Some(KeyCode::PrintScreen),
        s if s.chars().count() == 1 => {
            let ch = s.chars().next()?;
            if ch.is_ascii() && !ch.is_ascii_control() {
                Some(KeyCode::Char(ch))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parses a JSON payload from `POST /input` and injects events into `crate::input`.
/// Returns `Ok(true)` if a deferred clean reboot was requested (so the HTTP `200 OK` flushes first).
pub fn handle_input_json(body: &str) -> Result<bool, &'static str> {
    let kind = kvm_json_str_cow(body, "type").ok_or("missing type")?;
    if crate::lock_screen::is_shown() && kind.as_ref() != "reboot" {
        return Err("The lock screen takes keys and clicks only from this computer.");
    }
    match kind.as_ref() {
        "reboot" => Ok(true),
        "text" => {
            let text = crate::tools::extract_json_str(body, "text").ok_or("missing text")?;
            input::push_text(&text, |ch| {
                let key = match ch {
                    '\n' | '\r' => KeyCode::Enter,
                    '\t' => KeyCode::Tab,
                    '\x08' => KeyCode::Backspace,
                    '\x1b' => KeyCode::Escape,
                    c if !c.is_control() => KeyCode::Char(c),
                    _ => return None,
                };
                Some((key, ch.is_ascii_uppercase()))
            })?;
            Ok(false)
        }
        "key" => {
            let code = kvm_json_str_cow(body, "code").ok_or("missing code")?;
            let key = parse_key_code(code.as_ref()).ok_or("unknown key code")?;
            let ctrl = kvm_json_bool(body, "ctrl");
            let alt = kvm_json_bool(body, "alt");
            let shift = kvm_json_bool(body, "shift");
            let action = kvm_json_str_cow(body, "action");
            match action.as_deref().unwrap_or("tap") {
                "down" => input::push(InputEvent::KeyDown {
                    key,
                    shift,
                    ctrl,
                    alt,
                }),
                "up" => input::push(InputEvent::KeyUp { key }),
                _ => {
                    input::push(InputEvent::KeyDown {
                        key,
                        shift,
                        ctrl,
                        alt,
                    });
                    input::push(InputEvent::KeyUp { key });
                    // A click after this key must not see a held Ctrl.
                    if shift || ctrl || alt {
                        input::push(InputEvent::ModifiersChanged {
                            shift: false,
                            ctrl: false,
                            alt: false,
                            meta: false,
                        });
                    }
                }
            }
            Ok(false)
        }
        "mouse" => {
            let (fw, fh) = fb::screen_dims();
            if let (Some(x), Some(y)) = (kvm_json_int(body, "x"), kvm_json_int(body, "y"))
                && fw > 1
                && fh > 1
            {
                let cx = x.clamp(0, (fw - 1) as i64) as u64;
                let cy = y.clamp(0, (fh - 1) as i64) as u64;
                let ax = (cx * 32767 / (fw - 1) as u64) as u16;
                let ay = (cy * 32767 / (fh - 1) as u64) as u16;
                input::push(InputEvent::MouseAbs { x: ax, y: ay });
            }
            let action = kvm_json_str_cow(body, "action");
            let button = kvm_json_int(body, "button").unwrap_or(0).clamp(0, 2) as u8;
            match action.as_deref().unwrap_or("move") {
                "down" => input::push(InputEvent::MouseButton {
                    button,
                    pressed: true,
                }),
                "up" => input::push(InputEvent::MouseButton {
                    button,
                    pressed: false,
                }),
                "click" => {
                    input::push(InputEvent::MouseButton {
                        button,
                        pressed: true,
                    });
                    input::push(InputEvent::MouseButton {
                        button,
                        pressed: false,
                    });
                }
                "wheel" => {
                    let delta = kvm_json_int(body, "delta").unwrap_or(0).clamp(-12, 12) as i8;
                    if delta != 0 {
                        input::push(InputEvent::MouseWheel { delta });
                    }
                }
                _ => {}
            }
            Ok(false)
        }
        _ => Err("unsupported input type"),
    }
}

pub fn kvm_html_page() -> &'static str {
    r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>CranOS Bare-Metal KVM</title>
<style>
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:#090d14;color:#e2e8f0;font:13px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;height:100vh;display:flex;flex-direction:column;overflow:hidden}
  #bar{display:flex;align-items:center;gap:8px;padding:8px 12px;background:#111827;border-bottom:1px solid #1f2937;flex-wrap:wrap}
  .pill{background:#1e293b;border:1px solid #334155;border-radius:6px;padding:3px 8px;color:#38bdf8}
  button{background:#1e293b;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 10px;cursor:pointer;font:inherit}
  button:hover{background:#334155}
  button.warn{border-color:#ef4444;color:#fca5a5}
  #stage{flex:1;display:flex;align-items:center;justify-content:center;overflow:hidden;position:relative;background:#020617}
  #fb{max-width:100%;max-height:100%;object-fit:contain;cursor:crosshair;user-select:none;outline:none}
  #logs{display:none;height:210px;background:#020617;border-top:1px solid #1f2937;padding:8px 12px;overflow:auto;white-space:pre-wrap;color:#94a3b8;font-size:12px}
</style>
</head>
<body>
<div id="bar">
  <strong>CranOS KVM</strong>
  <span id="stat" class="pill">connecting...</span>
  <button onclick="toggleScale()">Scale: <span id="sc">2x</span></button>
  <button onclick="sendKey('F2')">F2 Bench</button>
  <button onclick="sendKey('F5')">F5 Power</button>
  <button onclick="sendKey('F7')">F7 Models</button>
  <button onclick="sendKey('F8')">F8 Ring-0</button>
  <button onclick="sendKey('Escape')">Esc</button>
  <button onclick="showDrawer('triage')">Triage</button>
  <button onclick="showDrawer('boot')">Boot Entries</button>
  <button onclick="downloadFile('/capture.pcap?ms=2000','cranos.pcap')">PCAP 2s</button>
  <button onclick="downloadFile('/bundle.json','cranos-bundle.json')">Bundle</button>
  <button onclick="showDrawer('logs')">Serial Logs</button>
  <button class="warn" onclick="if(confirm('Reboot back to default OS?')) post({type:'reboot'})">Reboot</button>
</div>
<div id="stage">
  <img id="fb" tabindex="0" draggable="false" alt="CranOS Framebuffer">
</div>
<pre id="logs"></pre>
<script>
let scale = 2, natW = 1920, natH = 1080, drawerMode = '', lastMove = 0;
const img = document.getElementById('fb');
const stat = document.getElementById('stat');
const logsEl = document.getElementById('logs');
const authTok = new URLSearchParams(location.search).get('token') || '';
function withTok(url) {
  if (!authTok) return url;
  return url + (url.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(authTok);
}
function authHeaders(extra) {
  const h = Object.assign({}, extra || {});
  if (authTok) h['Authorization'] = 'Bearer ' + authTok;
  return h;
}
function post(obj) {
  fetch('/input', {method:'POST', headers:authHeaders({'Content-Type':'application/json'}), body:JSON.stringify(obj)}).catch(()=>{});
}
function sendKey(code) { post({type:'key', code}); img.focus(); }
function toggleScale() {
  scale = (scale === 2) ? 1 : 2;
  document.getElementById('sc').textContent = (scale === 1) ? '1x Native' : '2x Fast';
}
function downloadFile(path, name) {
  const a = document.createElement('a');
  a.href = withTok(path);
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
}
function showDrawer(mode) {
  if (drawerMode === mode) {
    drawerMode = '';
    logsEl.style.display = 'none';
    return;
  }
  drawerMode = mode;
  logsEl.style.display = 'block';
  logsEl.textContent = 'loading ' + mode + '...';
  if (mode === 'logs') refreshLogs();
  else if (mode === 'triage') {
    fetch('/triage', {headers:authHeaders()}).then(r => r.text()).then(t => { logsEl.textContent = t; }).catch(()=>{});
  } else if (mode === 'boot') {
    fetch('/boot/entries', {headers:authHeaders()}).then(r => r.text()).then(t => { logsEl.textContent = t; }).catch(()=>{});
  }
}
function coords(e) {
  const r = img.getBoundingClientRect();
  const x = Math.round(((e.clientX - r.left) / r.width) * (natW - 1));
  const y = Math.round(((e.clientY - r.top) / r.height) * (natH - 1));
  return {x: Math.max(0, Math.min(natW - 1, x)), y: Math.max(0, Math.min(natH - 1, y))};
}
img.addEventListener('mousedown', e => {
  e.preventDefault(); img.focus();
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'down', button:e.button === 2 ? 1 : (e.button === 1 ? 2 : 0)});
});
img.addEventListener('mouseup', e => {
  e.preventDefault();
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'up', button:e.button === 2 ? 1 : (e.button === 1 ? 2 : 0)});
});
img.addEventListener('mousemove', e => {
  const now = performance.now();
  if (now - lastMove < 35) return;
  lastMove = now;
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'move'});
});
img.addEventListener('contextmenu', e => e.preventDefault());
img.addEventListener('wheel', e => {
  e.preventDefault();
  const c = coords(e);
  post({type:'mouse', x:c.x, y:c.y, action:'wheel', delta: e.deltaY < 0 ? 1 : -1});
}, {passive:false});
window.addEventListener('keydown', e => {
  if (e.metaKey) return;
  e.preventDefault();
  // The page sends each event as a press and a release. A repeat of the restart keys would count as a new press.
  if (e.repeat && e.key === 'Delete' && e.ctrlKey && e.altKey) return;
  const code = e.key.length === 1 ? e.key : e.key;
  post({type:'key', code, ctrl:e.ctrlKey, alt:e.altKey, shift:e.shiftKey});
});

function nextFrame() {
  const loader = new Image();
  const curScale = scale;
  loader.onload = () => {
    img.src = loader.src;
    natW = loader.naturalWidth * curScale;
    natH = loader.naturalHeight * curScale;
    setTimeout(nextFrame, 90);
  };
  loader.onerror = () => setTimeout(nextFrame, 500);
  loader.src = withTok('/screen.bmp?scale=' + curScale + '&t=' + Date.now());
}
function refreshHealth() {
  fetch('/health').then(r => r.json()).then(d => {
    stat.textContent = `${d.ip} | CPU ${d.cpu_c}C ${d.cpu_mhz}MHz | GPU ${d.gpu_c}C | ${d.model || 'Model Chooser'} | ${d.vnc_port ? "VNC :" + d.vnc_port : "VNC off"}`;
  }).catch(() => { stat.textContent = 'reconnecting...'; });
}
function refreshLogs() {
  if (drawerMode !== 'logs') return;
  fetch('/logs', {headers:authHeaders()}).then(r => r.text()).then(t => {
    logsEl.textContent = t;
    logsEl.scrollTop = logsEl.scrollHeight;
  }).catch(()=>{});
}
nextFrame();
refreshHealth();
setInterval(refreshHealth, 1500);
setInterval(refreshLogs, 2000);
img.focus();
</script>
</body>
</html>
"#
}
