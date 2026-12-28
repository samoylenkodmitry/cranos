//! Program/app icon naming helpers and parallel-rendered desktop wallpaper composable.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::time::Duration;

use cranos_runtime::compose_shell_files_hotpath::mark_duplicate_names_in;
use cranos_runtime::focus_contract::V2DockTask;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    shell_wallpaper_band_rows, write_numbered_program_name_into,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    ShellDupBitset, shell_wallpaper_step_rows,
};
use cranos_runtime::ui_frame_hotpath::write_guest_name_into;
use cranos_shell::icons::AppIcon;
use cranpose::prelude::*;

use crate::applications::Entry;
use crate::desktop::AppId;

/// Name of a guest window in the dock and in the menus.
pub fn guest_name(task: &V2DockTask) -> String {
    let mut out = String::with_capacity(task.app_label.len() + task.title.len() + 5);
    write_guest_name_into(&mut out, &task.app_label, &task.title);
    out
}

/// Programs with a unique name for each one.
pub fn named_programs(shown: impl Fn(&Entry) -> bool) -> Vec<(Entry, String)> {
    let programs: Vec<Entry> = crate::applications::entries()
        .into_iter()
        .filter(shown)
        .collect();
    if programs.len() <= 1 {
        return programs
            .into_iter()
            .map(|item| {
                let label = item.name.clone();
                (item, label)
            })
            .collect();
    }
    let mut dups = ShellDupBitset::new(programs.len());
    mark_duplicate_names_in(
        &programs,
        |item| item.name.as_str(),
        |idx, dup| {
            dups.set(idx, dup);
        },
    );
    let mut out = Vec::with_capacity(programs.len());
    for (idx, item) in programs.into_iter().enumerate() {
        let label = if dups.is_set(idx) {
            let mut s = String::with_capacity(item.name.len() + 24);
            write_numbered_program_name_into(
                &mut s,
                &item.name,
                item.status.run.unwrap_or(item.status.handle),
            );
            s
        } else {
            item.name.clone()
        };
        out.push((item, label));
    }
    out
}

pub fn running_programs() -> Vec<(Entry, String)> {
    named_programs(|item| item.status.run.is_some())
}

pub fn program_icon(entry: &Entry) -> AppIcon {
    if entry.kind == "Monitor" {
        AppIcon::Monitor
    } else {
        AppIcon::Letter(entry.name.clone())
    }
}

/// Icon of a built-in app.
pub fn app_icon(id: AppId) -> AppIcon {
    match id {
        AppId::Chat => AppIcon::Chat,
        AppId::Kiwix => AppIcon::Library,
        AppId::Files => AppIcon::Files,
        AppId::Editor => AppIcon::Editor,
        AppId::Web => AppIcon::Web,
        AppId::Models => AppIcon::Models,
        AppId::Triage => AppIcon::Settings,
        AppId::Terminal => AppIcon::Terminal,
        AppId::ComposeApp => AppIcon::Scripts,
        AppId::Guest => AppIcon::Containers,
        AppId::CranVr => AppIcon::Headset,
    }
}

struct Drawing {
    picture: cranos_shell::wallpaper::Picture,
    size: (u32, u32),
    pixels: Vec<u8>,
    columns: Vec<Vec<cranos_shell::wallpaper::Column>>,
    done: usize,
}

impl Drawing {
    const STEP: usize = 1 << 18;

    fn new(look: cranos_shell::theme::Appearance, size: (u32, u32)) -> Self {
        let picture = cranos_shell::wallpaper::Picture::new(look, size.0, size.1);
        let pixels = vec![0u8; picture.row_bytes() * size.1 as usize];
        Self {
            picture,
            size,
            pixels,
            columns: Vec::new(),
            done: 0,
        }
    }

    fn draw(&mut self, rows: usize) {
        let (picture, row) = (&self.picture, self.picture.row_bytes());
        let first = self.done;
        self.done = (first + rows).min(self.size.1 as usize);
        let rows = self.done - first;
        let workers = crate::smp::physical_cores().clamp(1, 16);
        // The pooled cores must not allocate.
        if self.columns.len() < workers {
            self.columns.resize_with(workers, || picture.columns());
        }
        let (out, columns) = (
            self.pixels.as_mut_ptr() as usize,
            self.columns.as_mut_ptr() as usize,
        );
        crate::smp::parallel_run(workers, &|worker, total| {
            let (from, end) = shell_wallpaper_band_rows(first, rows, worker, total);
            // SAFETY: each worker has its own rows and its own columns, and `parallel_run` returns
            // after the last worker, while both vectors are alive.
            let (band, columns) = unsafe {
                (
                    core::slice::from_raw_parts_mut(
                        (out as *mut u8).add(from * row),
                        (end - from) * row,
                    ),
                    &mut *(columns as *mut Vec<cranos_shell::wallpaper::Column>).add(worker),
                )
            };
            picture.draw(from, band, columns);
        });
    }

    fn finish(mut self) -> Option<ImageBitmap> {
        self.draw(self.size.1 as usize);
        ImageBitmap::from_rgba8(self.size.0, self.size.1, self.pixels).ok()
    }

    async fn finish_in_steps(mut self) -> Option<ImageBitmap> {
        while self.done < self.size.1 as usize {
            self.draw(shell_wallpaper_step_rows(Self::STEP, self.size.0));
            delay(Duration::from_millis(1)).await;
        }
        self.finish()
    }
}

/// Wallpaper of the desktop. It is one picture in the size of the screen.
#[composable]
pub fn Wallpaper(width: f32, height: f32) {
    let look = cranos_shell::theme::appearance();
    let size = crate::cranpose_services_host::screen_pixels();
    let shown = cranpose::rememberMutableStateOf(|| (look, Drawing::new(look, size).finish()));
    LaunchedEffect(look, async move |_| {
        if shown.get_non_reactive().0 != look {
            delay(Duration::from_millis(1)).await;
            shown.set((look, Drawing::new(look, size).finish_in_steps().await));
        }
    });
    let picture = shown.get().1;
    Box(
        Modifier::empty().fill_max_size().draw_behind(move |scope| {
            if let Some(picture) = picture.clone() {
                let area = Rect {
                    x: 0.0,
                    y: 0.0,
                    width,
                    height,
                };
                scope.draw_image_at(area, picture, 1.0, None);
            }
        }),
        BoxSpec::default(),
        || {},
    );
}
