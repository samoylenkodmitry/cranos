#![forbid(unsafe_code)]

use alloc::vec::Vec;

use super::descriptor::{FtdiVariant, SerialChipset, SerialError, UsbSerialPortDesc};

const FTDI_SUB_INT_INV: [u8; 8] = [0, 4, 2, 1, 3, 5, 6, 7];

/// Supported UART baud rate bounds enforced before touching hardware control pipes.
pub const SERIAL_MIN_BAUD: u32 = 300;
pub const SERIAL_MAX_BAUD: u32 = 3_000_000;

/// CDC-ACM class-specific control requests.
pub const CDC_REQ_SET_LINE_CODING: u8 = 0x20;
pub const CDC_REQ_GET_LINE_CODING: u8 = 0x21;
pub const CDC_REQ_SET_CONTROL_LINE_STATE: u8 = 0x22;

/// FTDI SIO vendor-specific control requests.
pub const FTDI_REQ_RESET: u8 = 0x00;
pub const FTDI_REQ_SET_MODEM_CTRL: u8 = 0x01;
pub const FTDI_REQ_SET_BAUD_RATE: u8 = 0x03;
pub const FTDI_REQ_SET_DATA: u8 = 0x04;

/// Silicon Labs CP210x vendor interface control requests.
pub const CP210X_REQ_IFC_ENABLE: u8 = 0x00;
pub const CP210X_REQ_SET_LINE_CTL: u8 = 0x03;
pub const CP210X_REQ_SET_MHS: u8 = 0x07;
pub const CP210X_REQ_SET_BAUDRATE: u8 = 0x1E;

const FTDI_SUB_INT_CODES: [u16; 8] = [0, 3, 2, 4, 1, 5, 6, 7];

/// Serial frame parity mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Parity {
    #[default]
    None,
    Odd,
    Even,
    Mark,
    Space,
}

impl Parity {
    /// USB CDC / CP210x / FTDI numeric parity code (`0..=4`).
    pub const fn code(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Odd => 1,
            Self::Even => 2,
            Self::Mark => 3,
            Self::Space => 4,
        }
    }

    /// Parses a numeric parity code (`0..=4`).
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::None),
            1 => Some(Self::Odd),
            2 => Some(Self::Even),
            3 => Some(Self::Mark),
            4 => Some(Self::Space),
            _ => None,
        }
    }
}

/// Serial frame stop-bit count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StopBits {
    #[default]
    One,
    OnePointFive,
    Two,
}

impl StopBits {
    /// USB CDC / CP210x stop-bit wire encoding (`0 = 1`, `1 = 1.5`, `2 = 2`).
    pub const fn code(self) -> u8 {
        match self {
            Self::One => 0,
            Self::OnePointFive => 1,
            Self::Two => 2,
        }
    }

    /// Decodes a wire stop-bit code (`0..=2`).
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::One),
            1 => Some(Self::OnePointFive),
            2 => Some(Self::Two),
            _ => None,
        }
    }
}

/// DTR / RTS modem handshaking control lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModemLines {
    pub dtr: bool,
    pub rts: bool,
}

impl ModemLines {
    /// Bitmask value (`bit 0 = DTR`, `bit 1 = RTS`) shared by CDC, FTDI, and CP210x.
    pub const fn bits(self) -> u16 {
        (if self.dtr { 1 } else { 0 }) | (if self.rts { 2 } else { 0 })
    }
}

/// Validated serial UART configuration (baud, framing, and modem control signals).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineCoding {
    pub baud_rate: u32,
    pub data_bits: u8,
    pub parity: Parity,
    pub stop_bits: StopBits,
    pub modem: ModemLines,
}

impl LineCoding {
    /// Standard 115200 8N1 configuration with DTR and RTS asserted.
    pub const fn default_115200_8n1() -> Self {
        Self {
            baud_rate: 115_200,
            data_bits: 8,
            parity: Parity::None,
            stop_bits: StopBits::One,
            modem: ModemLines {
                dtr: true,
                rts: true,
            },
        }
    }

    /// Validates generic USB serial ranges (`baud: 300..=3_000_000`, `data_bits: 5..=8`,
    /// 1.5 stop bits permitted only with 5 data bits).
    pub const fn validate(&self) -> Result<(), SerialError> {
        if self.baud_rate < SERIAL_MIN_BAUD || self.baud_rate > SERIAL_MAX_BAUD {
            return Err(SerialError::InvalidLineCoding(
                "baud rate out of 300..=3_000_000 range",
            ));
        }
        if self.data_bits < 5 || self.data_bits > 8 {
            return Err(SerialError::InvalidLineCoding("data bits must be 5..=8"));
        }
        if matches!(self.stop_bits, StopBits::OnePointFive) && self.data_bits != 5 {
            return Err(SerialError::InvalidLineCoding(
                "1.5 stop bits is only valid with 5 data bits",
            ));
        }
        Ok(())
    }

    /// Validates generic bounds plus chipset-specific UART limitations.
    pub fn validate_for(&self, chipset: SerialChipset) -> Result<(), SerialError> {
        self.validate()?;
        if matches!(chipset, SerialChipset::Ftdi(_)) {
            if self.data_bits < 7 {
                return Err(SerialError::InvalidLineCoding(
                    "FTDI bridges require 7 or 8 data bits",
                ));
            }
            if matches!(self.stop_bits, StopBits::OnePointFive) {
                return Err(SerialError::InvalidLineCoding(
                    "FTDI bridges support 1 or 2 stop bits only",
                ));
            }
        }
        Ok(())
    }
}

impl Default for LineCoding {
    fn default() -> Self {
        Self::default_115200_8n1()
    }
}

/// Encoded USB EP0 control transfer emitted by the serial driver.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsbControlOp {
    pub setup: [u8; 8],
    pub data_out: Vec<u8>,
    pub data_in_len: usize,
}

impl UsbControlOp {
    fn out(bm_req: u8, b_req: u8, w_value: u16, w_index: u16, payload: Vec<u8>) -> Self {
        let val = w_value.to_le_bytes();
        let idx = w_index.to_le_bytes();
        let len = (payload.len() as u16).to_le_bytes();
        Self {
            setup: [
                bm_req, b_req, val[0], val[1], idx[0], idx[1], len[0], len[1],
            ],
            data_out: payload,
            data_in_len: 0,
        }
    }

    fn in_req(bm_req: u8, b_req: u8, w_value: u16, w_index: u16, in_len: usize) -> Self {
        let val = w_value.to_le_bytes();
        let idx = w_index.to_le_bytes();
        let len = (in_len as u16).to_le_bytes();
        Self {
            setup: [
                bm_req, b_req, val[0], val[1], idx[0], idx[1], len[0], len[1],
            ],
            data_out: Vec::new(),
            data_in_len: in_len,
        }
    }
}

/// Zero-allocation stack-allocated USB EP0 control transfer frame (`Copy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsbControlFrame {
    pub setup: [u8; 8],
    data: [u8; 8],
    len: u8,
    pub data_in_len: usize,
}

impl Default for UsbControlFrame {
    fn default() -> Self {
        Self::empty()
    }
}

impl UsbControlFrame {
    /// Returns an empty zero-initialized control frame placeholder.
    pub const fn empty() -> Self {
        Self {
            setup: [0; 8],
            data: [0; 8],
            len: 0,
            data_in_len: 0,
        }
    }

    const fn out_empty(bm_req: u8, b_req: u8, w_value: u16, w_index: u16) -> Self {
        let val = w_value.to_le_bytes();
        let idx = w_index.to_le_bytes();
        Self {
            setup: [bm_req, b_req, val[0], val[1], idx[0], idx[1], 0, 0],
            data: [0; 8],
            len: 0,
            data_in_len: 0,
        }
    }

    fn out_bytes(bm_req: u8, b_req: u8, w_value: u16, w_index: u16, payload: &[u8]) -> Self {
        let val = w_value.to_le_bytes();
        let idx = w_index.to_le_bytes();
        let len_le = (payload.len() as u16).to_le_bytes();
        let mut data = [0u8; 8];
        let copy_len = payload.len().min(8);
        data[..copy_len].copy_from_slice(&payload[..copy_len]);
        Self {
            setup: [
                bm_req, b_req, val[0], val[1], idx[0], idx[1], len_le[0], len_le[1],
            ],
            data,
            len: copy_len as u8,
            data_in_len: 0,
        }
    }

    /// Borrowed OUT payload bytes (`0..=8` bytes).
    pub fn payload(&self) -> &[u8] {
        &self.data[..usize::from(self.len)]
    }

    /// Converts this stack-backed frame into an owned [`UsbControlOp`].
    pub fn to_usb_control_op(&self) -> UsbControlOp {
        UsbControlOp {
            setup: self.setup,
            data_out: if self.len == 0 {
                Vec::new()
            } else {
                self.payload().to_vec()
            },
            data_in_len: self.data_in_len,
        }
    }
}

/// Encodes CDC-ACM `SET_LINE_CODING` into a zero-allocation [`UsbControlFrame`].
pub fn cdc_set_line_coding_frame(
    comm_iface: u8,
    coding: &LineCoding,
) -> Result<UsbControlFrame, SerialError> {
    coding.validate()?;
    let baud = coding.baud_rate.to_le_bytes();
    let payload = [
        baud[0],
        baud[1],
        baud[2],
        baud[3],
        coding.stop_bits.code(),
        coding.parity.code(),
        coding.data_bits,
    ];
    Ok(UsbControlFrame::out_bytes(
        0x21,
        CDC_REQ_SET_LINE_CODING,
        0,
        u16::from(comm_iface),
        &payload,
    ))
}

/// Encodes CDC-ACM `SET_LINE_CODING` (`bmRequestType=0x21`, 7-byte payload).
pub fn cdc_set_line_coding(
    comm_iface: u8,
    coding: &LineCoding,
) -> Result<UsbControlOp, SerialError> {
    Ok(cdc_set_line_coding_frame(comm_iface, coding)?.to_usb_control_op())
}

/// Encodes CDC-ACM `GET_LINE_CODING` (`bmRequestType=0xA1`, 7-byte IN).
pub fn cdc_get_line_coding(comm_iface: u8) -> UsbControlOp {
    UsbControlOp::in_req(0xA1, CDC_REQ_GET_LINE_CODING, 0, u16::from(comm_iface), 7)
}

/// Decodes a 7-byte CDC-ACM `LINE_CODING` payload and validates field bounds.
pub fn cdc_decode_line_coding(raw: &[u8], modem: ModemLines) -> Result<LineCoding, SerialError> {
    if raw.len() != 7 {
        return Err(SerialError::InvalidLineCoding(
            "CDC line coding must be 7 bytes",
        ));
    }
    let baud_rate = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
    let stop_bits = StopBits::from_code(raw[4])
        .ok_or(SerialError::InvalidLineCoding("invalid CDC stop bits"))?;
    let parity =
        Parity::from_code(raw[5]).ok_or(SerialError::InvalidLineCoding("invalid CDC parity"))?;
    let coding = LineCoding {
        baud_rate,
        data_bits: raw[6],
        parity,
        stop_bits,
        modem,
    };
    coding.validate()?;
    Ok(coding)
}

/// Encodes CDC-ACM `SET_CONTROL_LINE_STATE` (`DTR`/`RTS`).
pub fn cdc_set_control_line_state(comm_iface: u8, modem: ModemLines) -> UsbControlOp {
    UsbControlOp::out(
        0x21,
        CDC_REQ_SET_CONTROL_LINE_STATE,
        modem.bits(),
        u16::from(comm_iface),
        Vec::new(),
    )
}

/// Encodes FTDI `(wValue, wIndex)` baud divisor registers for the target bridge variant.
pub fn ftdi_encode_baud_divisor(
    variant: FtdiVariant,
    baud_rate: u32,
    channel: u8,
) -> Result<(u16, u16), SerialError> {
    if !(SERIAL_MIN_BAUD..=SERIAL_MAX_BAUD).contains(&baud_rate) {
        return Err(SerialError::InvalidLineCoding(
            "baud rate out of 300..=3_000_000 range",
        ));
    }
    let high_clk = variant.is_high_speed_clock() && baud_rate >= 1200;
    let base_hz: u64 = if high_clk { 12_000_000 } else { 3_000_000 };
    let (raw_div, high_clk_flag) = if baud_rate == 3_000_000 && !high_clk {
        (0u32, false)
    } else if baud_rate == 2_000_000 && !high_clk {
        (1u32, false)
    } else {
        let div_x8 = ((base_hz * 8) + u64::from(baud_rate / 2)) / u64::from(baud_rate);
        let int_part = (div_x8 >> 3).clamp(1, 0x3FFF) as u32;
        let sub_code = FTDI_SUB_INT_CODES[(div_x8 & 7) as usize] as u32;
        (int_part | (sub_code << 14), high_clk)
    };
    let w_value = (raw_div & 0xFFFF) as u16;
    let div_hi = ((raw_div >> 16) & 1) as u16;
    let hi_clk_bit = if high_clk_flag { 0x0200 } else { 0 };
    let w_index = if channel == 0 {
        div_hi | hi_clk_bit
    } else {
        ((div_hi << 8) | hi_clk_bit) | u16::from(channel)
    };
    Ok((w_value, w_index))
}

/// Computes the approximate actual baud rate encoded by an FTDI `(wValue, wIndex)` register pair.
pub fn ftdi_decode_baud_rate(variant: FtdiVariant, w_value: u16, w_index: u16, channel: u8) -> u32 {
    let high_clk = variant.is_high_speed_clock() && (w_index & 0x0200) != 0;
    let div_hi = if channel == 0 {
        u32::from(w_index & 1)
    } else {
        u32::from((w_index >> 8) & 1)
    };
    let raw_div = u32::from(w_value) | (div_hi << 16);
    if !high_clk && raw_div == 0 {
        return 3_000_000;
    }
    if !high_clk && raw_div == 1 {
        return 2_000_000;
    }
    let int_part = (raw_div & 0x3FFF) as u64;
    let sub_code = ((raw_div >> 14) & 7) as usize;
    let frac_eighth = u64::from(FTDI_SUB_INT_INV[sub_code]);
    let div_x8 = (int_part << 3) | frac_eighth;
    if div_x8 == 0 {
        return 0;
    }
    let base_hz: u64 = if high_clk { 12_000_000 } else { 3_000_000 };
    (((base_hz * 8) + (div_x8 / 2)) / div_x8) as u32
}

/// Encodes FTDI `SIO_RESET` (`0 = reset`, `1 = purge RX`, `2 = purge TX`).
pub fn ftdi_reset_setup(channel: u8, reset_op: u16) -> UsbControlOp {
    UsbControlOp::out(
        0x40,
        FTDI_REQ_RESET,
        reset_op,
        u16::from(channel),
        Vec::new(),
    )
}

/// Encodes FTDI `SIO_SET_BAUD_RATE`.
pub fn ftdi_set_baudrate(
    variant: FtdiVariant,
    channel: u8,
    baud_rate: u32,
) -> Result<UsbControlOp, SerialError> {
    let (w_value, w_index) = ftdi_encode_baud_divisor(variant, baud_rate, channel)?;
    Ok(UsbControlOp::out(
        0x40,
        FTDI_REQ_SET_BAUD_RATE,
        w_value,
        w_index,
        Vec::new(),
    ))
}

/// Encodes FTDI `SIO_SET_DATA` framing register (`data_bits`, `parity`, `stop_bits`).
pub fn ftdi_set_data(channel: u8, coding: &LineCoding) -> Result<UsbControlOp, SerialError> {
    coding.validate_for(SerialChipset::Ftdi(FtdiVariant::Ft232r))?;
    let stop_bit = if matches!(coding.stop_bits, StopBits::Two) {
        1u16 << 11
    } else {
        0
    };
    let w_value = u16::from(coding.data_bits) | (u16::from(coding.parity.code()) << 8) | stop_bit;
    Ok(UsbControlOp::out(
        0x40,
        FTDI_REQ_SET_DATA,
        w_value,
        u16::from(channel),
        Vec::new(),
    ))
}

/// Encodes FTDI `SIO_SET_MODEM_CTRL` with explicit write-enable mask bits (`8..=9`).
pub fn ftdi_set_modem_ctrl(channel: u8, modem: ModemLines) -> UsbControlOp {
    UsbControlOp::out(
        0x40,
        FTDI_REQ_SET_MODEM_CTRL,
        0x0300 | modem.bits(),
        u16::from(channel),
        Vec::new(),
    )
}

/// Prepends the 2-byte FTDI hardware modem + line status header directly into `out` with zero
/// heap allocations once `out` has capacity.
pub fn ftdi_encode_rx_packet_into(
    modem_status: u8,
    line_status: u8,
    payload: &[u8],
    out: &mut Vec<u8>,
) {
    out.clear();
    out.reserve(2 + payload.len());
    out.extend_from_slice(&[modem_status, line_status]);
    out.extend_from_slice(payload);
}

/// Prepends the 2-byte FTDI hardware modem + line status header onto a Bulk IN UART slice.
pub fn ftdi_encode_rx_packet(modem_status: u8, line_status: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + payload.len());
    ftdi_encode_rx_packet_into(modem_status, line_status, payload, &mut out);
    out
}

/// Strips and validates the mandatory 2-byte FTDI hardware modem + line status header.
pub fn ftdi_decode_rx_packet(raw: &[u8]) -> Result<((u8, u8), &[u8]), SerialError> {
    if raw.len() < 2 {
        return Err(SerialError::InvalidPayload(
            "FTDI Bulk IN packet shorter than 2-byte status header",
        ));
    }
    Ok(((raw[0], raw[1]), &raw[2..]))
}

/// Encodes CP210x `IFC_ENABLE` (`bmRequestType=0x41`, interface-scoped).
pub fn cp210x_ifc_enable(iface: u8, enable: bool) -> UsbControlOp {
    UsbControlOp::out(
        0x41,
        CP210X_REQ_IFC_ENABLE,
        u16::from(enable),
        u16::from(iface),
        Vec::new(),
    )
}

/// Encodes CP210x `SET_BAUDRATE` into a zero-allocation [`UsbControlFrame`].
pub fn cp210x_set_baudrate_frame(
    iface: u8,
    baud_rate: u32,
) -> Result<UsbControlFrame, SerialError> {
    if !(SERIAL_MIN_BAUD..=SERIAL_MAX_BAUD).contains(&baud_rate) {
        return Err(SerialError::InvalidLineCoding(
            "baud rate out of 300..=3_000_000 range",
        ));
    }
    Ok(UsbControlFrame::out_bytes(
        0x41,
        CP210X_REQ_SET_BAUDRATE,
        0,
        u16::from(iface),
        &baud_rate.to_le_bytes(),
    ))
}

/// Encodes CP210x `SET_BAUDRATE` (`bmRequestType=0x41`, 4-byte LE `u32`).
pub fn cp210x_set_baudrate(iface: u8, baud_rate: u32) -> Result<UsbControlOp, SerialError> {
    Ok(cp210x_set_baudrate_frame(iface, baud_rate)?.to_usb_control_op())
}

/// Encodes CP210x `SET_LINE_CTL` (`wValue = (data_bits << 8) | (parity << 4) | stop_code`).
pub fn cp210x_set_line_ctl(iface: u8, coding: &LineCoding) -> Result<UsbControlOp, SerialError> {
    coding.validate()?;
    let w_value = (u16::from(coding.data_bits) << 8)
        | (u16::from(coding.parity.code()) << 4)
        | u16::from(coding.stop_bits.code());
    Ok(UsbControlOp::out(
        0x41,
        CP210X_REQ_SET_LINE_CTL,
        w_value,
        u16::from(iface),
        Vec::new(),
    ))
}

/// Decodes CP210x `SET_LINE_CTL` register value back into `(data_bits, parity, stop_bits)`.
pub fn cp210x_decode_line_ctl(w_value: u16) -> Result<(u8, Parity, StopBits), SerialError> {
    let data_bits = ((w_value >> 8) & 0x0F) as u8;
    let parity = Parity::from_code(((w_value >> 4) & 0x0F) as u8)
        .ok_or(SerialError::InvalidLineCoding("invalid CP210x parity"))?;
    let stop_bits = StopBits::from_code((w_value & 0x0F) as u8)
        .ok_or(SerialError::InvalidLineCoding("invalid CP210x stop bits"))?;
    let probe = LineCoding {
        baud_rate: 115_200,
        data_bits,
        parity,
        stop_bits,
        modem: ModemLines::default(),
    };
    probe.validate()?;
    Ok((data_bits, parity, stop_bits))
}

/// Encodes CP210x `SET_MHS` modem handshaking state with write-enable bits (`8..=9`).
pub fn cp210x_set_mhs(iface: u8, modem: ModemLines) -> UsbControlOp {
    UsbControlOp::out(
        0x41,
        CP210X_REQ_SET_MHS,
        0x0300 | modem.bits(),
        u16::from(iface),
        Vec::new(),
    )
}

/// Builds the ordered sequence of mediated USB control frames directly into caller stack array
/// `out` with zero heap allocations, returning the number of frames written (`2..=4`).
pub fn build_line_config_sequence_into(
    port: &UsbSerialPortDesc,
    coding: &LineCoding,
    include_open_reset: bool,
    out: &mut [UsbControlFrame; 4],
) -> Result<usize, SerialError> {
    coding.validate_for(port.chipset)?;
    match port.chipset {
        SerialChipset::CdcAcm => {
            out[0] = cdc_set_line_coding_frame(port.control_interface, coding)?;
            out[1] = UsbControlFrame::out_empty(
                0x21,
                CDC_REQ_SET_CONTROL_LINE_STATE,
                coding.modem.bits(),
                u16::from(port.control_interface),
            );
            Ok(2)
        }
        SerialChipset::Ftdi(variant) => {
            let channel = if port.device_interface_count <= 1 {
                0
            } else {
                port.control_interface.saturating_add(1)
            };
            let mut n = 0usize;
            if include_open_reset {
                out[n] = UsbControlFrame::out_empty(0x40, FTDI_REQ_RESET, 0, u16::from(channel));
                n += 1;
            }
            let (w_val, w_idx) = ftdi_encode_baud_divisor(variant, coding.baud_rate, channel)?;
            out[n] = UsbControlFrame::out_empty(0x40, FTDI_REQ_SET_BAUD_RATE, w_val, w_idx);
            n += 1;
            let stop_bit = if matches!(coding.stop_bits, StopBits::Two) {
                1u16 << 11
            } else {
                0
            };
            let data_w_val =
                u16::from(coding.data_bits) | (u16::from(coding.parity.code()) << 8) | stop_bit;
            out[n] =
                UsbControlFrame::out_empty(0x40, FTDI_REQ_SET_DATA, data_w_val, u16::from(channel));
            n += 1;
            out[n] = UsbControlFrame::out_empty(
                0x40,
                FTDI_REQ_SET_MODEM_CTRL,
                0x0300 | coding.modem.bits(),
                u16::from(channel),
            );
            n += 1;
            Ok(n)
        }
        SerialChipset::Cp210x => {
            let mut n = 0usize;
            if include_open_reset {
                out[n] = UsbControlFrame::out_empty(
                    0x41,
                    CP210X_REQ_IFC_ENABLE,
                    1,
                    u16::from(port.control_interface),
                );
                n += 1;
            }
            out[n] = cp210x_set_baudrate_frame(port.control_interface, coding.baud_rate)?;
            n += 1;
            let w_value = (u16::from(coding.data_bits) << 8)
                | (u16::from(coding.parity.code()) << 4)
                | u16::from(coding.stop_bits.code());
            out[n] = UsbControlFrame::out_empty(
                0x41,
                CP210X_REQ_SET_LINE_CTL,
                w_value,
                u16::from(port.control_interface),
            );
            n += 1;
            out[n] = UsbControlFrame::out_empty(
                0x41,
                CP210X_REQ_SET_MHS,
                0x0300 | coding.modem.bits(),
                u16::from(port.control_interface),
            );
            n += 1;
            Ok(n)
        }
    }
}

/// Builds the full ordered sequence of mediated USB control requests to program `coding` onto
/// `port`, verifying chipset compatibility before issuing any EP0 transfer.
pub fn build_line_config_sequence(
    port: &UsbSerialPortDesc,
    coding: &LineCoding,
    include_open_reset: bool,
) -> Result<Vec<UsbControlOp>, SerialError> {
    let mut frames = [UsbControlFrame::empty(); 4];
    let n = build_line_config_sequence_into(port, coding, include_open_reset, &mut frames)?;
    let mut ops = Vec::with_capacity(n);
    for frame in &frames[..n] {
        ops.push(frame.to_usb_control_op());
    }
    Ok(ops)
}
