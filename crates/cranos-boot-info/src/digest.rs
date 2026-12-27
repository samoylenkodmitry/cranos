#![forbid(unsafe_code)]

//! Compact, pure-safe FIPS 180-4 SHA-256 for zero-dependency `no_std` UEFI kernel verification.

const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

macro_rules! sha256_round {
    ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $k:expr, $w:expr) => {{
        let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
        let ch = $g ^ ($e & ($f ^ $g));
        let t1 = $h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add($k)
            .wrapping_add($w);
        let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
        let maj = ($a & $b) | ($c & ($a | $b));
        $d = $d.wrapping_add(t1);
        $h = t1.wrapping_add(s0.wrapping_add(maj));
    }};
}

macro_rules! sha256_sched {
    ($w:ident, $slot:literal) => {{
        let w15 = $w[($slot + 1) & 15];
        let w2 = $w[($slot + 14) & 15];
        let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
        let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
        let next = $w[$slot & 15]
            .wrapping_add(s0)
            .wrapping_add($w[($slot + 9) & 15])
            .wrapping_add(s1);
        $w[$slot & 15] = next;
        next
    }};
}

#[inline]
fn compress(st: &mut [u32; 8], blk: &[u8; 64]) {
    let words = blk.as_chunks::<4>().0;
    let mut w = [
        u32::from_be_bytes(words[0]),
        u32::from_be_bytes(words[1]),
        u32::from_be_bytes(words[2]),
        u32::from_be_bytes(words[3]),
        u32::from_be_bytes(words[4]),
        u32::from_be_bytes(words[5]),
        u32::from_be_bytes(words[6]),
        u32::from_be_bytes(words[7]),
        u32::from_be_bytes(words[8]),
        u32::from_be_bytes(words[9]),
        u32::from_be_bytes(words[10]),
        u32::from_be_bytes(words[11]),
        u32::from_be_bytes(words[12]),
        u32::from_be_bytes(words[13]),
        u32::from_be_bytes(words[14]),
        u32::from_be_bytes(words[15]),
    ];

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;

    // Rounds 0..16: no message schedule expansion, zero branches, zero state-register shuffles.
    sha256_round!(a, b, c, d, e, f, g, h, K[0], w[0]);
    sha256_round!(h, a, b, c, d, e, f, g, K[1], w[1]);
    sha256_round!(g, h, a, b, c, d, e, f, K[2], w[2]);
    sha256_round!(f, g, h, a, b, c, d, e, K[3], w[3]);
    sha256_round!(e, f, g, h, a, b, c, d, K[4], w[4]);
    sha256_round!(d, e, f, g, h, a, b, c, K[5], w[5]);
    sha256_round!(c, d, e, f, g, h, a, b, K[6], w[6]);
    sha256_round!(b, c, d, e, f, g, h, a, K[7], w[7]);

    sha256_round!(a, b, c, d, e, f, g, h, K[8], w[8]);
    sha256_round!(h, a, b, c, d, e, f, g, K[9], w[9]);
    sha256_round!(g, h, a, b, c, d, e, f, K[10], w[10]);
    sha256_round!(f, g, h, a, b, c, d, e, K[11], w[11]);
    sha256_round!(e, f, g, h, a, b, c, d, K[12], w[12]);
    sha256_round!(d, e, f, g, h, a, b, c, K[13], w[13]);
    sha256_round!(c, d, e, f, g, h, a, b, K[14], w[14]);
    sha256_round!(b, c, d, e, f, g, h, a, K[15], w[15]);

    // Rounds 16..64: three unrolled 16-round phases with compile-time constant w[] indices.
    let mut base = 16usize;
    while base < 64 {
        let kc = &K[base..base + 16];
        let w0 = sha256_sched!(w, 0);
        sha256_round!(a, b, c, d, e, f, g, h, kc[0], w0);
        let w1 = sha256_sched!(w, 1);
        sha256_round!(h, a, b, c, d, e, f, g, kc[1], w1);
        let w2 = sha256_sched!(w, 2);
        sha256_round!(g, h, a, b, c, d, e, f, kc[2], w2);
        let w3 = sha256_sched!(w, 3);
        sha256_round!(f, g, h, a, b, c, d, e, kc[3], w3);
        let w4 = sha256_sched!(w, 4);
        sha256_round!(e, f, g, h, a, b, c, d, kc[4], w4);
        let w5 = sha256_sched!(w, 5);
        sha256_round!(d, e, f, g, h, a, b, c, kc[5], w5);
        let w6 = sha256_sched!(w, 6);
        sha256_round!(c, d, e, f, g, h, a, b, kc[6], w6);
        let w7 = sha256_sched!(w, 7);
        sha256_round!(b, c, d, e, f, g, h, a, kc[7], w7);

        let w8 = sha256_sched!(w, 8);
        sha256_round!(a, b, c, d, e, f, g, h, kc[8], w8);
        let w9 = sha256_sched!(w, 9);
        sha256_round!(h, a, b, c, d, e, f, g, kc[9], w9);
        let w10 = sha256_sched!(w, 10);
        sha256_round!(g, h, a, b, c, d, e, f, kc[10], w10);
        let w11 = sha256_sched!(w, 11);
        sha256_round!(f, g, h, a, b, c, d, e, kc[11], w11);
        let w12 = sha256_sched!(w, 12);
        sha256_round!(e, f, g, h, a, b, c, d, kc[12], w12);
        let w13 = sha256_sched!(w, 13);
        sha256_round!(d, e, f, g, h, a, b, c, kc[13], w13);
        let w14 = sha256_sched!(w, 14);
        sha256_round!(c, d, e, f, g, h, a, b, kc[14], w14);
        let w15 = sha256_sched!(w, 15);
        sha256_round!(b, c, d, e, f, g, h, a, kc[15], w15);
        base += 16;
    }

    st[0] = st[0].wrapping_add(a);
    st[1] = st[1].wrapping_add(b);
    st[2] = st[2].wrapping_add(c);
    st[3] = st[3].wrapping_add(d);
    st[4] = st[4].wrapping_add(e);
    st[5] = st[5].wrapping_add(f);
    st[6] = st[6].wrapping_add(g);
    st[7] = st[7].wrapping_add(h);
}

#[inline]
fn finish_state(mut h: [u32; 8], rem: &[u8], total_len: u64) -> [u8; 32] {
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    if rem.len() >= 56 {
        compress(&mut h, &tail);
        tail = [0u8; 64];
    }
    let bit_len = total_len.wrapping_mul(8);
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    compress(&mut h, &tail);

    let mut out = [0u8; 32];
    for (slot, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) {
        *slot = word.to_be_bytes();
    }
    out
}

// `cranos-boot/build.rs` includes this file as a private module and calls only `sha256`.
/// Incremental, zero-allocation FIPS 180-4 SHA-256 hasher for `no_std` streaming verification.
#[allow(dead_code)]
#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

#[allow(dead_code)]
impl Sha256 {
    /// Creates a new SHA-256 hasher initialized to the standard FIPS 180-4 IV.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: IV,
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    /// Feeds `data` into the SHA-256 digest without heap allocation.
    #[inline]
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            compress(&mut self.state, &self.buf);
            self.buf_len = 0;
            data = &data[need..];
        }
        let (blocks, rem) = data.as_chunks::<64>();
        for blk in blocks {
            compress(&mut self.state, blk);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    /// Finalizes the SHA-256 digest and returns the 32-byte hash.
    #[inline]
    pub fn finalize(self) -> [u8; 32] {
        finish_state(self.state, &self.buf[..self.buf_len], self.total_len)
    }
}

impl Default for Sha256 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

/// Compact FIPS 180-4 SHA-256 for zero-dependency `no_std` UEFI kernel verification.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = IV;
    let (blocks, rem) = data.as_chunks::<64>();
    for blk in blocks {
        compress(&mut h, blk);
    }
    finish_state(h, rem, data.len() as u64)
}
