use super::*;

fn over(top: Color, base: Color) -> Color {
    let mix = |t: f32, b: f32| t * top.3 + b * (1.0 - top.3);
    Color(
        mix(top.0, base.0),
        mix(top.1, base.1),
        mix(top.2, base.2),
        1.0,
    )
}

fn luminance(c: Color) -> f32 {
    let linear = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * linear(c.0) + 0.7152 * linear(c.1) + 0.0722 * linear(c.2)
}

fn contrast(a: Color, b: Color) -> f32 {
    let (a, b) = (luminance(a), luminance(b));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

#[test]
fn a_guest_gets_the_look_with_the_numbers_of_the_portal() {
    let before = current_appearance();
    for (appearance, number) in [(Appearance::Light, 2), (Appearance::Dark, 1)] {
        set_look(DesktopLook {
            appearance,
            ..Default::default()
        });
        assert_eq!(guest_answer(), number);
    }
    set_look(DesktopLook {
        appearance: before,
        ..Default::default()
    });
}

#[test]
fn text_is_readable_on_every_surface() {
    for p in PALETTES.iter().flatten() {
        for surface in [
            p.window,
            p.title_bar,
            p.title_bar_inactive,
            p.sidebar,
            p.content,
            p.panel,
        ] {
            assert!(contrast(over(p.label, surface), surface) > 9.0);
            assert!(contrast(over(p.label_secondary, surface), surface) > 4.5);
            assert!(contrast(over(p.label_tertiary, surface), surface) > 3.0);
        }
        for state in [p.green, p.orange, p.red, p.teal, p.purple, p.pink] {
            assert!(contrast(state, p.window) > 3.0, "{state:?}");
        }
        assert!(contrast(p.on_accent, p.accent) > 3.9, "{:?}", p.accent);
    }
}
