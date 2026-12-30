use crate::ring0;

pub(in crate::vtx::ovmf_zygote) fn filter_ovmf_smp_cpuid(
    leaf: u32,
    sub: u32,
    vcpu_id: u8,
    vcpu_count: u8,
) -> (u32, u32, u32, u32) {
    let (mut a, mut b, mut c, mut d) = ring0::cpuid_read(leaf, sub);
    match leaf {
        0x0000_0001 => {
            b = (b & 0x0000_FFFF)
                | (u32::from(vcpu_count.max(1)) << 16)
                | (u32::from(vcpu_id) << 24);
            c = (c | (1 << 31))
                & !((1 << 3) | (1 << 5) | (1 << 15) | (1 << 17) | (1 << 26) | (1 << 27));
            d = (d | (1 << 9) | (1 << 12) | (1 << 16)) & !(1 << 28);
            if vcpu_count > 1 {
                d |= 1 << 28; // HTT
            }
        }
        0x0000_0004 => {
            let max_ids = u32::from(vcpu_count.saturating_sub(1));
            a = (a & 0x0000_3FFF) | (max_ids << 14) | (max_ids << 26);
        }
        0x0000_000B | 0x0000_001F => match sub {
            0 => {
                a = 0;
                b = 1;
                c = 1 << 8;
                d = u32::from(vcpu_id);
            }
            1 => {
                a = 1;
                b = u32::from(vcpu_count.max(1));
                c = (2 << 8) | 1;
                d = u32::from(vcpu_id);
            }
            _ => {
                a = 0;
                b = 0;
                c = sub;
                d = u32::from(vcpu_id);
            }
        },
        0x8000_0001 => {
            c &= !((1 << 1) | (1 << 2) | (1 << 22));
        }
        0x8000_0007 => {
            d |= 1 << 8;
        }
        0x8000_0008 => {
            a = (a & !0xFF) | 39;
            c = u32::from(vcpu_count.saturating_sub(1));
        }
        _ => {}
    }
    (a, b, c, d)
}
