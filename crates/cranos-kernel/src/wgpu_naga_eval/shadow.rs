use alloc::string::String;

use naga::{Module, ShaderStage as NagaStage};

use super::eval::PixelEval;
use super::val::Val;

#[derive(Clone, Debug)]
pub(in crate::wgpu_custom) struct CompiledFragmentShadow {
    module: Module,
    entry_index: usize,
    entry: String,
    wgsl_source: String,
}

impl CompiledFragmentShadow {
    pub(in crate::wgpu_custom) fn from_module(
        module: Module,
        entry: &str,
        wgsl_source: &str,
    ) -> Option<Self> {
        let entry_index = module
            .entry_points
            .iter()
            .position(|ep| ep.stage == NagaStage::Fragment && ep.name == entry)?;
        Some(Self {
            module,
            entry_index,
            entry: String::from(entry),
            wgsl_source: String::from(wgsl_source),
        })
    }

    pub(in crate::wgpu_custom) fn entry(&self) -> &str {
        &self.entry
    }

    pub(in crate::wgpu_custom) fn wgsl_source(&self) -> &str {
        &self.wgsl_source
    }

    pub(in crate::wgpu_custom) fn render_rgba8(
        &self,
        width: u32,
        height: u32,
        out_rgba: &mut [u8],
        pitch_bytes: usize,
    ) {
        let Some(ep) = self.module.entry_points.get(self.entry_index) else {
            return;
        };
        let inv_w = 1.0 / (width.max(1) as f32);
        let inv_h = 1.0 / (height.max(1) as f32);
        for py in 0..height {
            let row_off = (py as usize).saturating_mul(pitch_bytes);
            let fy = py as f32 + 0.5;
            let v = fy * inv_h;
            for px in 0..width {
                let fx = px as f32 + 0.5;
                let u = fx * inv_w;
                let mut eval =
                    PixelEval::new(&self.module, &ep.function, [fx, fy, 0.0, 1.0], [u, v]);
                eval.exec_block(&ep.function.body);
                let c = eval.ret.unwrap_or(Val::Void).as_vec4();
                let off = row_off + (px as usize) * 4;
                if let Some(dst) = out_rgba.get_mut(off..off + 4) {
                    dst[0] = (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst[1] = (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst[2] = (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst[3] = (c[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                }
            }
        }
    }
}
