use cranos_runtime::system_config::BootApp;
use cranos_shell::menu::{Command, MenuItem};

use crate::shell_ui::{Shared, act};
use crate::system_config::ConfigChange;
use crate::ui::UiAction;

/// Commands for the dock and for the start of the system.
pub fn program_options(shared: &Shared, app: BootApp) -> [MenuItem; 3] {
    let keep = !crate::system_config::dock().contains(&app);
    let label = if keep {
        "Keep in Dock"
    } else {
        "Remove from Dock"
    };
    let on = crate::system_config::boot_on_start(&app);
    let dock = UiAction::UpdateConfig(ConfigChange::KeepInDock {
        app: app.clone(),
        keep,
    });
    let start = UiAction::UpdateConfig(ConfigChange::SetBootOnStart { app, enabled: !on });
    [
        MenuItem::Separator,
        Command::new(label, act(shared, dock))
            .tag("item:dock")
            .into(),
        Command::new("Open at Startup", act(shared, start))
            .tag("item:startup")
            .checked(on)
            .into(),
    ]
}
