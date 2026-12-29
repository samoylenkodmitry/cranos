use cranpose::prelude::Color;

use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::compose_ink_is_dark;

pub(in crate::compose_rt) fn ink_on(fill: Color) -> Color {
    if compose_ink_is_dark(fill.0, fill.1, fill.2) {
        Color::BLACK
    } else {
        Color::WHITE
    }
}
