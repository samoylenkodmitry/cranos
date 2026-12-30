use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::audio::AudioConfig;
use cranos_shell::controls::{IconButton, Label, Slider};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, radius, size, space, strong, text};
use cranpose::prelude::*;

use super::super::chrome::Shared;

#[composable]
pub(super) fn TilePair(left: impl Fn() + 'static, right: impl Fn() + 'static) {
    let (left, right) = (Rc::new(left), Rc::new(right));
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let l = Rc::clone(&left);
            Box(
                Modifier::empty().weight(1.0),
                BoxSpec::default(),
                move || l(),
            );
            let r = Rc::clone(&right);
            Box(
                Modifier::empty().weight(1.0),
                BoxSpec::default(),
                move || r(),
            );
        },
    );
}

#[composable]
pub(super) fn ControlGroup(title: String, value: String, content: impl Fn() + 'static) {
    let p = palette();
    let header = Rc::new((title, value));
    let content = Rc::new(content);
    Column(
        Modifier::empty()
            .fill_max_width()
            .background(p.group)
            .rounded_corners(radius::GROUP)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::GROUP))
            .padding_symmetric(10.0, space::S),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(6.0)),
        move || {
            let header = Rc::clone(&header);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Label(
                        header.0.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty().weight(1.0),
                    );
                    if !header.1.is_empty() {
                        Text(
                            header.1.clone(),
                            Modifier::empty(),
                            text(p.label_secondary, size::SMALL),
                        );
                    }
                },
            );
            content();
        },
    );
}

#[composable(no_skip)]
pub(super) fn SoundRow(shared: &Shared, audio: AudioConfig) {
    fn apply(shared: &Shared, edit: impl Fn(&mut AudioConfig)) {
        let mut next = crate::audio::config();
        edit(&mut next);
        let result = crate::audio::apply_config(next);
        let mut s = shared.borrow_mut();
        if let Err(err) = result {
            s.desktop.show_toast(err, crate::cpu::now_nanos());
        }
        s.notify();
    }
    let (mute, set) = (Rc::clone(shared), Rc::clone(shared));
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let symbol = if audio.muted {
                Symbol::SpeakerOff
            } else {
                Symbol::Speaker
            };
            let mute = Rc::clone(&mute);
            IconButton(
                "control:mute".into(),
                "Mute".into(),
                symbol,
                audio.muted,
                true,
                move || {
                    apply(&mute, |cfg| cfg.muted = !cfg.muted);
                },
            );
            let set = Rc::clone(&set);
            Box(
                Modifier::empty().weight(1.0),
                BoxSpec::default(),
                move || {
                    let set = Rc::clone(&set);
                    let value = f32::from(audio.volume_pct) / 100.0;
                    Slider(
                        "control:volume".into(),
                        "Volume".into(),
                        value,
                        true,
                        move |value| {
                            apply(&set, |cfg| {
                                cfg.volume_pct = libm::roundf(value * 100.0) as u8;
                                cfg.muted = false;
                            });
                        },
                    );
                },
            );
        },
    );
}
