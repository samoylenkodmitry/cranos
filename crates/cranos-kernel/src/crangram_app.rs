//! Preinstalled native CranGram Telegram client application for CranOS.
//!
//! Embeds [`crangram_ui::CrangramApp`] inside a native Cranpose [`AppWindow`]
//! registered with [`crate::embedded_apps`].

use alloc::rc::Rc;
use alloc::string::String;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_shell::controls::Action;
use cranpose::{prelude::*, rememberWindowStateAt};
use cranpose_ui::Size;

use crate::app_window::{AppWindow, Limits, first_place};
use crate::embedded_apps::{self, EmbeddedAppRegistration};

const APP_KEY: u64 = 0x4352_4752_0000_0001;
const DEFAULT_W: f32 = 1040.0;
const DEFAULT_H: f32 = 680.0;
const DEFAULT_STEP: f32 = 120.0;

static WINDOW_OPEN: AtomicBool = AtomicBool::new(false);
static WINDOW_GEN: AtomicU64 = AtomicU64::new(0);
static REGISTERED: AtomicBool = AtomicBool::new(false);

/// Registers the preinstalled `CranGram` app inside [`embedded_apps`].
pub fn register() {
    if REGISTERED.swap(true, Ordering::AcqRel) {
        return;
    }
    embedded_apps::register(EmbeddedAppRegistration {
        id: "crangram",
        label: "CranGram",
        init: || {},
        mount,
        on_launch: Some(open_window),
        on_screenshot: None,
    });
}

fn open_window() {
    WINDOW_GEN.fetch_add(1, Ordering::AcqRel);
    WINDOW_OPEN.store(true, Ordering::Release);
}

fn close_window() {
    WINDOW_OPEN.store(false, Ordering::Release);
}

fn mount() {
    cranpose::key(APP_KEY, || {
        let open = WINDOW_OPEN.load(Ordering::Acquire);
        let generation = WINDOW_GEN.load(Ordering::Acquire);
        let closed_gen = cranpose::rememberMutableStateOf(|| None::<u64>);
        if !open || closed_gen.get() == Some(generation) {
            return;
        }

        let origin = first_place(DEFAULT_STEP, DEFAULT_W, DEFAULT_H);
        let win_state = rememberWindowStateAt(origin.x, origin.y, DEFAULT_W, DEFAULT_H);
        let win = AppWindow {
            id: String::from("crangram"),
            title: String::from("CranGram"),
            detail: String::from("Telegram • MTProto 2.0 • E2E • VoIP"),
            state: win_state,
            active: true,
            limits: Some(Limits {
                min: Size::new(360.0, 480.0),
                max: Size::new(1920.0, 1080.0),
            }),
            on_close: Action::new(move || {
                close_window();
                closed_gen.set(Some(generation));
            }),
            on_resized: Rc::new(|_, _| {}),
            inset: 48.0,
        };

        AppWindow(
            win,
            Modifier::empty(),
            || {},
            || {
                crangram_ui::CrangramApp();
            },
        );
    });
}
