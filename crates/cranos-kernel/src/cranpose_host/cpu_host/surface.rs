use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_cranpose_clip_search_hotpath::rgba_resize_zero_once;
use cranos_shell::edge;
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::{Picture, PixelRect, PixelsRenderer};

use super::super::managed::union_rect;

pub(in crate::cranpose_host) struct CachedSurface {
    picture: Picture,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rgba: Vec<u8>,
    pub(super) content_rev: u64,
    pub(in crate::cranpose_host) corners: edge::Corners,
    pub(in crate::cranpose_host) seen: (i32, i32, i32, i32),
    pub(super) copied_from: Option<u32>,
    pub(super) wants_picture: bool,
}

impl CachedSurface {
    pub(super) fn new(width: u32, height: u32) -> Self {
        Self {
            picture: Picture::default(),
            width,
            height,
            rgba: vec![0u8; width as usize * height as usize * 4],
            content_rev: 1,
            corners: edge::Corners::default(),
            seen: (0, 0, width as i32, height as i32),
            copied_from: None,
            wants_picture: false,
        }
    }

    pub(super) fn use_scene(&mut self) {
        self.wants_picture = false;
        if self.copied_from.take().is_some() {
            self.picture = Picture::default();
        }
    }

    pub(super) fn find_edge(&mut self, transparent: bool) -> bool {
        let seen = if transparent {
            edge::visible_part(&self.rgba, self.width, self.height)
        } else {
            (0, 0, self.width as i32, self.height as i32)
        };
        core::mem::replace(&mut self.seen, seen) != seen
    }

    pub(super) fn set_corner(&mut self, radius: u32) {
        if self.corners.set(radius) {
            self.picture = Picture::default();
        }
    }

    pub(super) fn ensure_size(&mut self, width: u32, height: u32) -> bool {
        if self.width == width && self.height == height {
            return false;
        }
        self.picture = Picture::default();
        self.wants_picture |= self.copied_from.take().is_some();
        self.width = width;
        self.height = height;
        rgba_resize_zero_once(&mut self.rgba, width as usize * height as usize * 4);
        self.content_rev = self.content_rev.wrapping_add(1).max(1);
        true
    }

    pub(super) fn update_from_renderer(
        &mut self,
        renderer: &mut PixelsRenderer,
        scale: f32,
        areas: &mut Vec<PixelRect>,
    ) -> Option<PixelRect> {
        areas.clear();
        renderer.update_picture(&mut self.picture, self.width, self.height, scale, areas);
        let mut changed = None;
        for &(mut area) in areas.iter() {
            if let Some(row) = self.copied_from
                && area.y + area.height > row
            {
                area.height = row.saturating_sub(area.y);
                self.wants_picture = true;
            }
            if area.width == 0 || area.height == 0 {
                continue;
            }
            changed = union_rect(changed, area);
            renderer.draw_picture_area_in_frame(&self.picture, area, &mut self.rgba, self.width);
        }
        if changed.is_some() {
            self.corners.cut(&mut self.rgba, self.width, self.height);
            self.content_rev = self.content_rev.wrapping_add(1).max(1);
        }
        changed
    }
}

pub(super) fn new_pixels_renderer(fonts: &TextFonts, transparent: bool) -> PixelsRenderer {
    let mut renderer = PixelsRenderer::with_text_fonts(fonts.clone());
    renderer.set_transparent_background(transparent);
    renderer
}
