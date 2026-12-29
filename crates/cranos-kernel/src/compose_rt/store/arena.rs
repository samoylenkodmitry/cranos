use alloc::string::String;
use alloc::vec::Vec;

use cranpose::prelude::*;

use cranos_runtime::cranscript::Val;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    compose_next_node_key, push_i64_dec, write_scoped_i64_key_into,
};
use cranos_runtime::ui_frame_hotpath::{write_scoped_auto_key_into, write_scoped_key_into};

use super::anim::AnimSpec;
use super::draw::ScriptDrawOp;
use super::values::{
    IDX_MASK, TAG_ALIGNMENT, TAG_ARRANGEMENT, TAG_BRUSH, TAG_COLOR, TAG_MASK, TAG_MODIFIER,
    TAG_SPEC, TAG_STYLE, tag_id,
};

#[derive(Default)]
pub(in crate::compose_rt) struct FrameArena {
    pub(in crate::compose_rt) modifiers: Vec<Modifier>,
    pub(in crate::compose_rt) colors: Vec<Color>,
    pub(in crate::compose_rt) brushes: Vec<Brush>,
    pub(in crate::compose_rt) styles: Vec<TextStyle>,
    pub(in crate::compose_rt) arrangements: Vec<LinearArrangement>,
    pub(in crate::compose_rt) alignments: Vec<Alignment>,
    pub(in crate::compose_rt) specs: Vec<AnimSpec>,
    pub(in crate::compose_rt) draw_ops: Vec<ScriptDrawOp>,
    pub(in crate::compose_rt) draw_size: Size,
    pub(in crate::compose_rt) key_prefix: Vec<String>,
    pub(in crate::compose_rt) key_seg_pool: Vec<String>,
    pub(in crate::compose_rt) key_scratch: String,
    pub(in crate::compose_rt) dep_scratch: String,
    pub(in crate::compose_rt) slot_seq: u32,
    pub(in crate::compose_rt) node_seq: u64,
    pub(in crate::compose_rt) first_error: Option<String>,
}

impl FrameArena {
    pub(in crate::compose_rt) fn reset_for_frame(&mut self, draw_size: Size) {
        self.modifiers.clear();
        self.colors.clear();
        self.brushes.clear();
        self.styles.clear();
        self.arrangements.clear();
        self.alignments.clear();
        self.specs.clear();
        self.draw_ops.clear();
        self.draw_size = draw_size;
        while let Some(mut seg) = self.key_prefix.pop() {
            seg.clear();
            self.key_seg_pool.push(seg);
        }
        self.slot_seq = 0;
        self.node_seq = 0;
        self.first_error = None;
    }

    pub(in crate::compose_rt) fn push_key_index(&mut self, index: usize) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(12));
        seg.clear();
        cranos_runtime::openai_sse::push_u64_dec(&mut seg, index as u64);
        self.key_prefix.push(seg);
    }

    pub(in crate::compose_rt) fn pop_key_seg(&mut self) {
        if let Some(mut seg) = self.key_prefix.pop() {
            seg.clear();
            self.key_seg_pool.push(seg);
        }
    }

    pub(in crate::compose_rt) fn take_dep_scratch(&mut self) -> String {
        let mut out = core::mem::take(&mut self.dep_scratch);
        out.clear();
        out
    }

    pub(in crate::compose_rt) fn restore_dep_scratch(&mut self, mut buf: String) {
        if buf.capacity() > self.dep_scratch.capacity() {
            buf.clear();
            self.dep_scratch = buf;
        }
    }

    pub(in crate::compose_rt) fn take_auto_key_scratch(&mut self, kind: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        let mut out = core::mem::take(&mut self.key_scratch);
        out.clear();
        write_scoped_auto_key_into(&mut out, &self.key_prefix, kind, self.slot_seq);
        out
    }

    pub(in crate::compose_rt) fn take_scoped_key_scratch(&mut self, raw: &str) -> String {
        let mut out = core::mem::take(&mut self.key_scratch);
        out.clear();
        write_scoped_key_into(&mut out, &self.key_prefix, raw);
        out
    }

    pub(in crate::compose_rt) fn restore_key_scratch(&mut self, mut buf: String) {
        if buf.capacity() > self.key_scratch.capacity() {
            buf.clear();
            self.key_scratch = buf;
        }
    }

    pub(in crate::compose_rt) fn next_auto_key(&mut self, kind: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        let mut out = String::with_capacity(kind.len() + 12 + self.key_prefix.len() * 8);
        write_scoped_auto_key_into(&mut out, &self.key_prefix, kind, self.slot_seq);
        out
    }

    pub(in crate::compose_rt) fn push_key_str(&mut self, raw: &str) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(raw.len()));
        seg.clear();
        seg.push_str(raw);
        self.key_prefix.push(seg);
    }

    pub(in crate::compose_rt) fn push_key_i64(&mut self, value: i64) {
        let mut seg = self
            .key_seg_pool
            .pop()
            .unwrap_or_else(|| String::with_capacity(12));
        seg.clear();
        push_i64_dec(&mut seg, value);
        self.key_prefix.push(seg);
    }

    pub(in crate::compose_rt) fn take_scoped_i64_key_scratch(&mut self, value: i64) -> String {
        let mut out = core::mem::take(&mut self.key_scratch);
        write_scoped_i64_key_into(&mut out, &self.key_prefix, value);
        out
    }

    pub(in crate::compose_rt) fn next_node_key(&mut self) -> u64 {
        compose_next_node_key(&mut self.node_seq, &self.key_prefix)
    }

    pub(in crate::compose_rt) fn push_mod(&mut self, m: Modifier) -> Val {
        let i = self.modifiers.len();
        self.modifiers.push(m);
        tag_id(TAG_MODIFIER, i)
    }

    pub(in crate::compose_rt) fn push_color(&mut self, c: Color) -> Val {
        let i = self.colors.len();
        self.colors.push(c);
        tag_id(TAG_COLOR, i)
    }

    pub(in crate::compose_rt) fn push_brush(&mut self, b: Brush) -> Val {
        let i = self.brushes.len();
        self.brushes.push(b);
        tag_id(TAG_BRUSH, i)
    }

    pub(in crate::compose_rt) fn push_style(&mut self, s: TextStyle) -> Val {
        let i = self.styles.len();
        self.styles.push(s);
        tag_id(TAG_STYLE, i)
    }

    pub(in crate::compose_rt) fn push_arr(&mut self, a: LinearArrangement) -> Val {
        let i = self.arrangements.len();
        self.arrangements.push(a);
        tag_id(TAG_ARRANGEMENT, i)
    }

    pub(in crate::compose_rt) fn push_align(&mut self, a: Alignment) -> Val {
        let i = self.alignments.len();
        self.alignments.push(a);
        tag_id(TAG_ALIGNMENT, i)
    }

    pub(in crate::compose_rt) fn push_spec(&mut self, s: AnimSpec) -> Val {
        let i = self.specs.len();
        self.specs.push(s);
        tag_id(TAG_SPEC, i)
    }

    pub(in crate::compose_rt) fn get_mod(&self, v: &Val) -> Option<Modifier> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_MODIFIER)
            .then(|| self.modifiers.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    pub(in crate::compose_rt) fn get_color(&self, v: &Val) -> Option<Color> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_COLOR)
            .then(|| self.colors.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(in crate::compose_rt) fn get_brush(&self, v: &Val) -> Option<Brush> {
        let id = v.as_opaque()?;
        if (id & TAG_MASK) == TAG_BRUSH {
            self.brushes.get((id & IDX_MASK) as usize).cloned()
        } else if (id & TAG_MASK) == TAG_COLOR {
            self.colors
                .get((id & IDX_MASK) as usize)
                .copied()
                .map(Brush::solid)
        } else {
            None
        }
    }

    pub(in crate::compose_rt) fn get_style(&self, v: &Val) -> Option<TextStyle> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_STYLE)
            .then(|| self.styles.get((id & IDX_MASK) as usize).cloned())
            .flatten()
    }

    pub(in crate::compose_rt) fn get_arr(&self, v: &Val) -> Option<LinearArrangement> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ARRANGEMENT)
            .then(|| self.arrangements.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(in crate::compose_rt) fn get_align(&self, v: &Val) -> Option<Alignment> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_ALIGNMENT)
            .then(|| self.alignments.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(in crate::compose_rt) fn get_spec(&self, v: &Val) -> Option<AnimSpec> {
        let id = v.as_opaque()?;
        ((id & TAG_MASK) == TAG_SPEC)
            .then(|| self.specs.get((id & IDX_MASK) as usize).copied())
            .flatten()
    }

    pub(in crate::compose_rt) fn get_color_list(&self, v: &Val) -> Result<Vec<Color>, String> {
        let Val::List(items) = v else {
            return Err(String::from("expected list of Color values"));
        };
        let mut out = Vec::with_capacity(items.len());
        for it in items {
            out.push(self.get_color(it).ok_or("list entry is not a Color")?);
        }
        if out.is_empty() {
            return Err(String::from("gradient color list cannot be empty"));
        }
        Ok(out)
    }

    pub(in crate::compose_rt) fn record_error(&mut self, err: String) {
        if self.first_error.is_none() {
            self.first_error = Some(err);
        }
    }
}
