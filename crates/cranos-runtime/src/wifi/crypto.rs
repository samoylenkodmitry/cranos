//! Pure `no_std` IEEE 802.11i cryptographic primitives:
//! SHA-1, HMAC-SHA1, PBKDF2-HMAC-SHA1 (4096-round WPA2 PSK derivation),
//! PRF-384 (PTK expansion), AES-128 block cipher, RFC 3394 AES-128 Key Wrap/Unwrap,
//! and AES-128-CCMP (RFC 3610 / IEEE 802.11i).

use alloc::vec;
use alloc::vec::Vec;

/// Constant-time equality comparison for cryptographic MACs and integrity checks.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ============================================================================
// SHA-1 (FIPS 180-4) & HMAC-SHA1 (RFC 2104)
// ============================================================================

#[derive(Clone)]
pub struct Sha1 {
    state: [u32; 5],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha1 {
    pub const fn new() -> Self {
        Self {
            state: [
                0x6745_2301,
                0xEFCD_AB89,
                0x98BA_DCFE,
                0x1032_5476,
                0xC3D2_E1F0,
            ],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            Self::compress(&mut self.state, &block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 20] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);
        let mut out = [0u8; 20];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    pub fn digest(data: &[u8]) -> [u8; 20] {
        let mut h = Self::new();
        h.update(data);
        h.finalize()
    }

    fn compress(state: &mut [u32; 5], block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }
}

pub fn hmac_sha1(key: &[u8], data: &[u8]) -> [u8; 20] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        k_block[..20].copy_from_slice(&Sha1::digest(key));
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut inner = Sha1::new();
    inner.update(&ipad);
    inner.update(data);
    let inner_hash = inner.finalize();

    let mut outer = Sha1::new();
    outer.update(&opad);
    outer.update(&inner_hash);
    outer.finalize()
}

/// Computes HMAC-SHA1-128 (truncated to first 16 bytes) used for WPA2 Key Descriptor Version 2 MIC.
pub fn hmac_sha1_128(key: &[u8], data: &[u8]) -> [u8; 16] {
    let full = hmac_sha1(key, data);
    let mut mic = [0u8; 16];
    mic.copy_from_slice(&full[..16]);
    mic
}

/// IEEE 802.11i PBKDF2-HMAC-SHA1 (4096 iterations) deriving the 32-byte WPA2 PSK/PMK.
pub fn pbkdf2_hmac_sha1_psk(passphrase: &[u8], ssid: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if passphrase.len() > 64 {
        k_block[..20].copy_from_slice(&Sha1::digest(passphrase));
    } else {
        k_block[..passphrase.len()].copy_from_slice(passphrase);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5Cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k_block[i];
        opad[i] ^= k_block[i];
    }
    let mut ipad_ctx = Sha1::new();
    ipad_ctx.update(&ipad);
    let mut opad_ctx = Sha1::new();
    opad_ctx.update(&opad);

    let hmac_fast = |msg: &[u8]| -> [u8; 20] {
        let mut inner = ipad_ctx.clone();
        inner.update(msg);
        let h = inner.finalize();
        let mut outer = opad_ctx.clone();
        outer.update(&h);
        outer.finalize()
    };

    let mut psk = [0u8; 32];
    for block_idx in 1u32..=2 {
        let mut salt_blk = Vec::with_capacity(ssid.len() + 4);
        salt_blk.extend_from_slice(ssid);
        salt_blk.extend_from_slice(&block_idx.to_be_bytes());
        let mut u = hmac_fast(&salt_blk);
        let mut acc = u;
        for _ in 1..4096 {
            u = hmac_fast(&u);
            for j in 0..20 {
                acc[j] ^= u[j];
            }
        }
        if block_idx == 1 {
            psk[..20].copy_from_slice(&acc);
        } else {
            psk[20..32].copy_from_slice(&acc[..12]);
        }
    }
    psk
}

/// Pairwise Transient Key (48 bytes for CCMP-128): KCK (16) || KEK (16) || TK (16).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Ptk {
    pub kck: [u8; 16],
    pub kek: [u8; 16],
    pub tk: [u8; 16],
}

impl core::fmt::Debug for Ptk {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Ptk { kck: [REDACTED], kek: [REDACTED], tk: [REDACTED] }")
    }
}

/// IEEE 802.11i PRF-384 deriving the 48-byte PTK for WPA2-PSK CCMP-128.
pub fn derive_ptk(
    pmk: &[u8; 32],
    aa: [u8; 6],
    spa: [u8; 6],
    anonce: &[u8; 32],
    snonce: &[u8; 32],
) -> Ptk {
    const LABEL: &[u8] = b"Pairwise key expansion";
    let (mac_lo, mac_hi) = if aa < spa { (aa, spa) } else { (spa, aa) };
    let (nonce_lo, nonce_hi) = if anonce < snonce {
        (anonce, snonce)
    } else {
        (snonce, anonce)
    };

    // Label (22) + 0x00 (1) + 2*MAC (12) + 2*Nonce (64) + counter (1) = 100 bytes
    let mut input = [0u8; 100];
    input[..22].copy_from_slice(LABEL);
    input[22] = 0;
    input[23..29].copy_from_slice(&mac_lo);
    input[29..35].copy_from_slice(&mac_hi);
    input[35..67].copy_from_slice(nonce_lo);
    input[67..99].copy_from_slice(nonce_hi);

    let mut out = [0u8; 60];
    for counter in 0u8..3 {
        input[99] = counter;
        let block = hmac_sha1(pmk, &input);
        out[counter as usize * 20..counter as usize * 20 + 20].copy_from_slice(&block);
    }

    let mut kck = [0u8; 16];
    let mut kek = [0u8; 16];
    let mut tk = [0u8; 16];
    kck.copy_from_slice(&out[0..16]);
    kek.copy_from_slice(&out[16..32]);
    tk.copy_from_slice(&out[32..48]);
    Ptk { kck, kek, tk }
}

// ============================================================================
// AES-128 (FIPS 197), RFC 3394 Key Wrap/Unwrap & AES-128-CCMP (RFC 3610)
// ============================================================================

const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline]
fn xtime(a: u8) -> u8 {
    (a << 1) ^ if (a & 0x80) != 0 { 0x1b } else { 0 }
}

#[inline]
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    p
}

#[derive(Clone)]
pub struct Aes128 {
    rk: [[u8; 16]; 11],
}

impl Aes128 {
    pub fn new(key: &[u8; 16]) -> Self {
        let mut rk = [[0u8; 16]; 11];
        rk[0] = *key;
        for r in 1..=10 {
            let prev = rk[r - 1];
            let mut w = [
                SBOX[prev[13] as usize] ^ RCON[r - 1],
                SBOX[prev[14] as usize],
                SBOX[prev[15] as usize],
                SBOX[prev[12] as usize],
            ];
            for col in 0..4 {
                for row in 0..4 {
                    w[row] ^= prev[col * 4 + row];
                    rk[r][col * 4 + row] = w[row];
                }
            }
        }
        Self { rk }
    }

    pub fn encrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for (round, rk) in self.rk.iter().enumerate().skip(1) {
            for b in &mut s {
                *b = SBOX[*b as usize];
            }
            // ShiftRows
            let t = s;
            s[1] = t[5];
            s[5] = t[9];
            s[9] = t[13];
            s[13] = t[1];
            s[2] = t[10];
            s[6] = t[14];
            s[10] = t[2];
            s[14] = t[6];
            s[3] = t[15];
            s[7] = t[3];
            s[11] = t[7];
            s[15] = t[11];

            if round < 10 {
                for c in 0..4 {
                    let i = c * 4;
                    let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                    let x = a0 ^ a1 ^ a2 ^ a3;
                    s[i] = a0 ^ x ^ xtime(a0 ^ a1);
                    s[i + 1] = a1 ^ x ^ xtime(a1 ^ a2);
                    s[i + 2] = a2 ^ x ^ xtime(a2 ^ a3);
                    s[i + 3] = a3 ^ x ^ xtime(a3 ^ a0);
                }
            }
            for i in 0..16 {
                s[i] ^= rk[i];
            }
        }
        s
    }

    pub fn decrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[10][i];
        }
        for round in (0..10).rev() {
            // InvShiftRows
            let t = s;
            s[1] = t[13];
            s[5] = t[1];
            s[9] = t[5];
            s[13] = t[9];
            s[2] = t[10];
            s[6] = t[14];
            s[10] = t[2];
            s[14] = t[6];
            s[3] = t[7];
            s[7] = t[11];
            s[11] = t[15];
            s[15] = t[3];

            for b in &mut s {
                *b = INV_SBOX[*b as usize];
            }
            for i in 0..16 {
                s[i] ^= self.rk[round][i];
            }
            if round > 0 {
                for c in 0..4 {
                    let i = c * 4;
                    let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                    s[i] = gf_mul(a0, 14) ^ gf_mul(a1, 11) ^ gf_mul(a2, 13) ^ gf_mul(a3, 9);
                    s[i + 1] = gf_mul(a0, 9) ^ gf_mul(a1, 14) ^ gf_mul(a2, 11) ^ gf_mul(a3, 13);
                    s[i + 2] = gf_mul(a0, 13) ^ gf_mul(a1, 9) ^ gf_mul(a2, 14) ^ gf_mul(a3, 11);
                    s[i + 3] = gf_mul(a0, 11) ^ gf_mul(a1, 13) ^ gf_mul(a2, 9) ^ gf_mul(a3, 14);
                }
            }
        }
        s
    }
}

const KEY_WRAP_IV: [u8; 8] = [0xA6; 8];

/// RFC 3394 AES-128 Key Wrap (plaintext length must be a multiple of 8 bytes and >= 16 bytes).
pub fn aes_key_wrap(kek: &[u8; 16], plaintext: &[u8]) -> Result<Vec<u8>, &'static str> {
    if plaintext.len() < 16 || !plaintext.len().is_multiple_of(8) {
        return Err("invalid AES-KW plaintext length");
    }
    let n = plaintext.len() / 8;
    let aes = Aes128::new(kek);
    let mut a = KEY_WRAP_IV;
    let mut r = vec![[0u8; 8]; n];
    for (dst, src) in r.iter_mut().zip(plaintext.as_chunks::<8>().0) {
        *dst = *src;
    }
    for j in 0..6u64 {
        for (i, ri) in r.iter_mut().enumerate() {
            let mut block = [0u8; 16];
            block[..8].copy_from_slice(&a);
            block[8..16].copy_from_slice(ri);
            let b = aes.encrypt_block(&block);
            let t = (n as u64) * j + (i as u64) + 1;
            let mut msb = [0u8; 8];
            msb.copy_from_slice(&b[..8]);
            let t_bytes = t.to_be_bytes();
            for k in 0..8 {
                a[k] = msb[k] ^ t_bytes[k];
            }
            ri.copy_from_slice(&b[8..16]);
        }
    }
    let mut out = Vec::with_capacity(8 + plaintext.len());
    out.extend_from_slice(&a);
    for blk in r {
        out.extend_from_slice(&blk);
    }
    Ok(out)
}

/// RFC 3394 AES-128 Key Unwrap verifying the standard `0xA6A6...A6` integrity register.
pub fn aes_key_unwrap(kek: &[u8; 16], ciphertext: &[u8]) -> Result<Vec<u8>, &'static str> {
    if ciphertext.len() < 24 || !ciphertext.len().is_multiple_of(8) {
        return Err("invalid AES-KW ciphertext length");
    }
    let n = (ciphertext.len() / 8) - 1;
    let aes = Aes128::new(kek);
    let mut a = [0u8; 8];
    a.copy_from_slice(&ciphertext[..8]);
    let mut r = vec![[0u8; 8]; n];
    for i in 0..n {
        r[i].copy_from_slice(&ciphertext[(i + 1) * 8..(i + 2) * 8]);
    }
    for j in (0..6u64).rev() {
        for i in (0..n).rev() {
            let t = (n as u64) * j + (i as u64) + 1;
            let t_bytes = t.to_be_bytes();
            let mut block = [0u8; 16];
            for k in 0..8 {
                block[k] = a[k] ^ t_bytes[k];
            }
            block[8..16].copy_from_slice(&r[i]);
            let b = aes.decrypt_block(&block);
            a.copy_from_slice(&b[..8]);
            r[i].copy_from_slice(&b[8..16]);
        }
    }
    if !ct_eq(&a, &KEY_WRAP_IV) {
        return Err("AES-KW integrity check failed");
    }
    let mut out = Vec::with_capacity(n * 8);
    for blk in r {
        out.extend_from_slice(&blk);
    }
    Ok(out)
}

/// IEEE 802.11i AES-128-CCMP (RFC 3610 CCM with M=8 byte MIC and L=2 length field, 13-byte nonce).
pub fn ccmp_encrypt(
    key: &[u8; 16],
    nonce: &[u8; 13],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if plaintext.len() > u16::MAX as usize || aad.len() > 0xFEFF {
        return Err("CCMP payload or AAD too large");
    }
    let aes = Aes128::new(key);
    let tag = ccm_cbc_mac(&aes, nonce, aad, plaintext);

    let mut out = Vec::with_capacity(plaintext.len() + 8);
    let mut ctr = [0u8; 16];
    ctr[0] = 0x01; // L' = L - 1 = 1
    ctr[1..14].copy_from_slice(nonce);

    // S_0 masks the authentication tag
    ctr[14] = 0;
    ctr[15] = 0;
    let s0 = aes.encrypt_block(&ctr);

    let mut block_idx = 1u16;
    for chunk in plaintext.chunks(16) {
        ctr[14..16].copy_from_slice(&block_idx.to_be_bytes());
        let stream = aes.encrypt_block(&ctr);
        for (i, &p) in chunk.iter().enumerate() {
            out.push(p ^ stream[i]);
        }
        block_idx = block_idx.wrapping_add(1);
    }
    for i in 0..8 {
        out.push(tag[i] ^ s0[i]);
    }
    Ok(out)
}

/// IEEE 802.11i AES-128-CCMP decryption verifying the 8-byte MIC in constant time.
pub fn ccmp_decrypt(
    key: &[u8; 16],
    nonce: &[u8; 13],
    aad: &[u8],
    ciphertext_and_mic: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if ciphertext_and_mic.len() < 8 || aad.len() > 0xFEFF {
        return Err("CCMP ciphertext too short or AAD too large");
    }
    let msg_len = ciphertext_and_mic.len() - 8;
    if msg_len > u16::MAX as usize {
        return Err("CCMP ciphertext too large");
    }
    let ciphertext = &ciphertext_and_mic[..msg_len];
    let rx_mic = &ciphertext_and_mic[msg_len..];

    let aes = Aes128::new(key);
    let mut ctr = [0u8; 16];
    ctr[0] = 0x01;
    ctr[1..14].copy_from_slice(nonce);
    let s0 = aes.encrypt_block(&ctr);

    let mut plaintext = Vec::with_capacity(msg_len);
    let mut block_idx = 1u16;
    for chunk in ciphertext.chunks(16) {
        ctr[14..16].copy_from_slice(&block_idx.to_be_bytes());
        let stream = aes.encrypt_block(&ctr);
        for (i, &c) in chunk.iter().enumerate() {
            plaintext.push(c ^ stream[i]);
        }
        block_idx = block_idx.wrapping_add(1);
    }

    let expected_tag = ccm_cbc_mac(&aes, nonce, aad, &plaintext);
    let mut expected_mic = [0u8; 8];
    for i in 0..8 {
        expected_mic[i] = expected_tag[i] ^ s0[i];
    }
    if !ct_eq(rx_mic, &expected_mic) {
        return Err("CCMP MIC verification failed");
    }
    Ok(plaintext)
}

fn ccm_cbc_mac(aes: &Aes128, nonce: &[u8; 13], aad: &[u8], plaintext: &[u8]) -> [u8; 8] {
    let has_aad = !aad.is_empty();
    let flags = (if has_aad { 0x40 } else { 0 }) | (((8 - 2) / 2) << 3) | 1;
    let mut b0 = [0u8; 16];
    b0[0] = flags;
    b0[1..14].copy_from_slice(nonce);
    b0[14..16].copy_from_slice(&(plaintext.len() as u16).to_be_bytes());
    let mut x = aes.encrypt_block(&b0);

    if has_aad {
        let mut aad_buf = Vec::with_capacity(2 + aad.len() + 16);
        aad_buf.extend_from_slice(&(aad.len() as u16).to_be_bytes());
        aad_buf.extend_from_slice(aad);
        while !aad_buf.len().is_multiple_of(16) {
            aad_buf.push(0);
        }
        for blk in aad_buf.as_chunks::<16>().0 {
            for i in 0..16 {
                x[i] ^= blk[i];
            }
            x = aes.encrypt_block(&x);
        }
    }

    for chunk in plaintext.chunks(16) {
        for (i, &p) in chunk.iter().enumerate() {
            x[i] ^= p;
        }
        x = aes.encrypt_block(&x);
    }

    let mut tag = [0u8; 8];
    tag.copy_from_slice(&x[..8]);
    tag
}
