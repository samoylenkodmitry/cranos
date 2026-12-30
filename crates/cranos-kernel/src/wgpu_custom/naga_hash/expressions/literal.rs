use cranos_runtime::kernel_naga_net_input_pal_hotpath::write_naga_f16_bits;
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::write_naga_literal_bool;
use cranos_runtime::shader_handles::CanonicalHasher;
use wgpu::naga::Literal;

pub(super) fn hash_literal(h: &mut CanonicalHasher, lit: Literal) {
    match lit {
        Literal::F64(v) => {
            h.write_tag(1);
            h.write_f64(v);
        }
        Literal::F32(v) => {
            h.write_tag(2);
            h.write_f32(v);
        }
        Literal::F16(v) => write_naga_f16_bits(h, v.is_nan(), v.to_bits()),
        Literal::U16(v) => {
            h.write_tag(4);
            h.write_u16(v);
        }
        Literal::I16(v) => {
            h.write_tag(5);
            h.write_i16(v);
        }
        Literal::U32(v) => {
            h.write_tag(6);
            h.write_u32(v);
        }
        Literal::I32(v) => {
            h.write_tag(7);
            h.write_i32(v);
        }
        Literal::U64(v) => {
            h.write_tag(8);
            h.write_u64(v);
        }
        Literal::I64(v) => {
            h.write_tag(9);
            h.write_i64(v);
        }
        Literal::Bool(v) => write_naga_literal_bool(h, v),
        Literal::AbstractInt(v) => {
            h.write_tag(11);
            h.write_i64(v);
        }
        Literal::AbstractFloat(v) => {
            h.write_tag(12);
            h.write_f64(v);
        }
    }
}
