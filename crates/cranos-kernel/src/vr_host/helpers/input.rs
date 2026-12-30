use cranos_runtime::host_desktop::{MOD_ALT, MOD_CTRL, MOD_META, MOD_SHIFT};
use cranos_runtime::vr_presentation::{GamePredictor, MotionPose};
use cranvr_host_core::pose::{DeviceMotion, Pose as CorePose, Quat, Vec3};
use cranvr_proto::message::{KeyCode, KeyModifiers};
use cranvr_proto::wire::{Motion, Pose};

pub(in crate::vr_host) fn predict_hand(
    predictor: &mut GamePredictor,
    hand: usize,
    display_time: u64,
    horizon_s: f32,
    grip_slot: &mut Option<Motion>,
    aim_slot: &mut Option<Motion>,
) {
    if let Some(grip) = *grip_slot {
        let grip_p = motion_to_pose(&grip);
        let aim_p = aim_slot.as_ref().map(motion_to_pose);
        let (gp, ap) =
            predictor.predict_controller(hand, display_time, &grip_p, aim_p.as_ref(), horizon_s);
        *grip_slot = Some(pose_to_motion(gp));
        *aim_slot = ap.map(pose_to_motion);
    } else {
        predictor.reset_hand(hand);
    }
}

pub(in crate::vr_host) fn motion_to_pose(m: &Motion) -> MotionPose {
    MotionPose {
        orientation: m.pose.orientation,
        position: m.pose.position,
        linear_velocity: m.linear_velocity,
        angular_velocity: m.angular_velocity,
    }
}

pub(in crate::vr_host) fn pose_to_motion(m: MotionPose) -> Motion {
    Motion {
        pose: Pose {
            orientation: m.orientation,
            position: m.position,
        },
        linear_velocity: m.linear_velocity,
        angular_velocity: m.angular_velocity,
    }
}

pub(in crate::vr_host) fn wire_motion_to_core(m: &Motion) -> DeviceMotion {
    DeviceMotion {
        pose: CorePose {
            orientation: Quat::from_array(m.pose.orientation).normalize(),
            position: Vec3::from_array(m.pose.position),
        },
        linear_velocity: Vec3::from_array(m.linear_velocity),
        angular_velocity: Vec3::from_array(m.angular_velocity),
    }
}

pub(in crate::vr_host) fn core_motion_to_wire(m: &DeviceMotion) -> Motion {
    Motion {
        pose: Pose {
            orientation: m.pose.orientation.to_array(),
            position: m.pose.position.to_array(),
        },
        linear_velocity: m.linear_velocity.to_array(),
        angular_velocity: m.angular_velocity.to_array(),
    }
}

pub(in crate::vr_host) fn modifiers_to_u8(m: KeyModifiers) -> u8 {
    let mut bits = 0u8;
    if m.shift {
        bits |= MOD_SHIFT;
    }
    if m.control {
        bits |= MOD_CTRL;
    }
    if m.option {
        bits |= MOD_ALT;
    }
    if m.command {
        bits |= MOD_META;
    }
    bits
}

pub(in crate::vr_host) fn keycode_to_u16(code: KeyCode) -> u16 {
    match code {
        KeyCode::A => 0,
        KeyCode::B => 1,
        KeyCode::C => 2,
        KeyCode::D => 3,
        KeyCode::E => 4,
        KeyCode::F => 5,
        KeyCode::G => 6,
        KeyCode::H => 7,
        KeyCode::I => 8,
        KeyCode::J => 9,
        KeyCode::K => 10,
        KeyCode::L => 11,
        KeyCode::M => 12,
        KeyCode::N => 13,
        KeyCode::O => 14,
        KeyCode::P => 15,
        KeyCode::Q => 16,
        KeyCode::R => 17,
        KeyCode::S => 18,
        KeyCode::T => 19,
        KeyCode::U => 20,
        KeyCode::V => 21,
        KeyCode::W => 22,
        KeyCode::X => 23,
        KeyCode::Y => 24,
        KeyCode::Z => 25,
        KeyCode::Digit0 => 26,
        KeyCode::Digit1 => 27,
        KeyCode::Digit2 => 28,
        KeyCode::Digit3 => 29,
        KeyCode::Digit4 => 30,
        KeyCode::Digit5 => 31,
        KeyCode::Digit6 => 32,
        KeyCode::Digit7 => 33,
        KeyCode::Digit8 => 34,
        KeyCode::Digit9 => 35,
        KeyCode::Return => 36,
        KeyCode::Tab => 37,
        KeyCode::Space => 38,
        KeyCode::Backspace => 39,
        KeyCode::Delete => 40,
        KeyCode::Escape => 41,
        KeyCode::Left => 42,
        KeyCode::Right => 43,
        KeyCode::Up => 44,
        KeyCode::Down => 45,
        KeyCode::Home => 46,
        KeyCode::End => 47,
        KeyCode::PageUp => 48,
        KeyCode::PageDown => 49,
        KeyCode::Minus => 50,
        KeyCode::Equal => 51,
        KeyCode::LeftBracket => 52,
        KeyCode::RightBracket => 53,
        KeyCode::Backslash => 54,
        KeyCode::Semicolon => 55,
        KeyCode::Quote => 56,
        KeyCode::Grave => 57,
        KeyCode::Comma => 58,
        KeyCode::Period => 59,
        KeyCode::Slash => 60,
        KeyCode::F1 => 61,
        KeyCode::F2 => 62,
        KeyCode::F3 => 63,
        KeyCode::F4 => 64,
        KeyCode::F5 => 65,
        KeyCode::F6 => 66,
        KeyCode::F7 => 67,
        KeyCode::F8 => 68,
        KeyCode::F9 => 69,
        KeyCode::F10 => 70,
        KeyCode::F11 => 71,
        KeyCode::F12 => 72,
    }
}
