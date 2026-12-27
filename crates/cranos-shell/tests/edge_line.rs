// The line around a window that takes a new picture without a new drawing of its frame.

use cranos_shell::chrome::WindowEdge;
use cranos_shell::edge::Corners;
use cranos_shell::theme::{Appearance, DesktopLook, palette, radius, set_look};
use cranpose::prelude::*;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_pixels::PixelsRenderer;

const W: u32 = 90;
const H: u32 = 60;
const PICTURE: Color = Color(1.0, 0.0, 0.0, 1.0);

// The drawing of Cranpose with the corners cut by the host.
fn drawn(corner: u32) -> Vec<u8> {
    let content = move || {
        Box(
            Modifier::empty().fill_max_size().background(PICTURE),
            BoxSpec::default(),
            move || {
                WindowEdge(corner as f32);
            },
        );
    };
    let mut shell = AppShell::new_with_size_and_density(
        PixelsRenderer::default(),
        default_root_key(),
        content,
        (W, H),
        (W as f32, H as f32),
        1.0,
    );
    let mut frame = vec![0u8; (W * H * 4) as usize];
    shell.renderer().draw(&mut frame, W, H);
    frame
}

#[test]
fn a_new_picture_gets_the_line_that_cranpose_draws() {
    for appearance in [Appearance::Dark, Appearance::Light] {
        set_look(DesktopLook {
            appearance,
            ..Default::default()
        });
        for corner in [0, radius::WINDOW as u32] {
            let mut corners = Corners::default();
            corners.set(corner);
            let mut want = drawn(corner);
            let mut frame: Vec<u8> = [255, 0, 0, 255].repeat((W * H) as usize);
            corners.line(&mut frame, W, H, 0..H, palette().outline);
            corners.cut(&mut frame, W, H);
            corners.cut(&mut want, W, H);
            for (i, (got, want)) in frame
                .as_chunks::<4>()
                .0
                .iter()
                .zip(want.as_chunks::<4>().0.iter())
                .enumerate()
            {
                let (x, y) = (i as u32 % W, i as u32 / W);
                // A pixel outside the round corner is clear, so its color does not count.
                let far = want[3] > 0 && got.iter().zip(want).any(|(a, b)| a.abs_diff(*b) > 2);
                assert!(
                    !far && got[3] == want[3],
                    "{appearance:?} {corner} {x},{y}: {got:?} {want:?}"
                );
            }
        }
    }
}
