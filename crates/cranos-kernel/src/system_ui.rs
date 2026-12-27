//! Structured System Configuration, Storage/Container Persistence, Network, Displays & Hardware Triage view.
//!
//! Keeps system-wide hardware storage, per-container persistence defaults, network/Wi-Fi,
//! connected physical & virtual displays, and bare-metal hardware triage in one clean surface.
//! CranVR headset streaming, runtime, playspace, and capture controls live in the standalone
//! `CranVR` app (`AppId::CranVr`) sharing `cranvr-menu-ui` with macOS.

use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

use cranos_runtime::app_model::{
    AppBackend, AppRecord, AppSource, ContainerProfile, ContainerTarget, is_demo_or_combo_entry,
    is_demo_or_combo_program, is_windows_vm_profile,
};
use cranos_runtime::audio::{AudioConfig, MicSource, OutputSink};
use cranos_runtime::block_volume::Id;
use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::gpu_protocol::displays::{Connector, DisplayInventory, Mode};
use cranos_runtime::guest_keyboard::GuestLayouts;
use cranos_runtime::health;
use cranos_runtime::home_volume::{HomeVolumePlan, plan_home_volumes, plan_ui_home_volumes, volume_of_home_dir};
use cranos_runtime::hotkeys::{HotkeyAction, HotkeyBinding, KEYBOARD_SWITCH, earlier_binding};
use cranos_runtime::installer::BuilderPresence;
use cranos_runtime::intent::MediaType;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    WifiCountersView, append_after_minutes_into, append_audio_input_buffer_into,
    append_audio_peak_level_into, append_container_summary_detail_into, append_cpu_triage_into,
    append_disk_partition_into, append_home_dir_path_into, append_iface_detail_into,
    append_iface_title_into, append_mem_triage_into, append_nvme_facts_into,
    append_nvme_namespace_into, append_open_file_detail_into, append_partition_detail_into,
    append_saved_as_label_into, append_saved_home_label_into, append_screen_dims_into,
    append_u64_suffix_into, append_volume_choice_label_into, append_wifi_connected_detail_into,
    append_wifi_counters_line_into, append_wifi_scan_detail_into, format_file_stop_tag_stack,
};
use cranos_runtime::keyboard::{Layout, MAX_LAYOUTS};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{
    collect_unique_zone_regions, format_bullets, format_paren_count, format_pct_space_stack,
    join2, join3, join_u64,
};
use cranos_runtime::idle::IdleConfig;
use cranos_runtime::linux_app::{Entry, OpenVrRuntime};
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::render::Backend;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::system_config::{
    BootApp, DisplayLayout, DisplayOutputPref, LaunchPersistence, STORE_PATH, SystemConfig,
    container_key, container_key_eq,
};
use cranos_runtime::text_edit::TextEdit;
use cranos_runtime::time_zone::{ClockStyle, Zone};
use cranos_runtime::ui_frame_hotpath::{
    ReportMarkKind, report_line_mark, write_cores_summary_into, write_display_mode_into,
    write_drawing_stats_into, write_gigabytes_into, write_ipv4_into, write_percent_into,
    write_prefixed_u64_into,
};
use cranos_runtime::user_message::{InstallFailure, NetFailure, install_notice};
use cranos_runtime::vfs_bridge::{ContainerMount, MAX_CONTAINER_MOUNTS, MountMode};
use cranos_shell::appearance::LookPicker;
use cranos_shell::controls::{
    Badge, ButtonKind, Details, Group, GroupRow, IconButton, Note, PageTitle, PushButton, SectionTitle,
    Segments, Separator, Sidebar, SidebarRow, Slider, Switch, TextField,
};
use cranos_shell::icons::{AppIcon, AppIconView, Symbol};
use cranos_shell::theme::{metric, palette, size, space, strong, text};
use cranpose::prelude::*;

use crate::app_installer::{InstallerSnapshot, PackageSource};
use crate::desktop::{ALL_APPS, AppId, InputTarget};
use crate::files_ui::volume_name;
use crate::net::InterfaceUiSummary;
use crate::storage_bridge::LivePartitionStatus;
use crate::svm_uefi::windows_base::State;
use crate::system_config::{ConfigChange, StorageSnapshot};
use crate::ui_kit::{Choice, NetworkHelp, PopUp, Shared, act, choice, edit, open_choices, type_into};
use crate::ui::{ContainerEditorDraft, SystemSummary, UiAction, UiShared, WifiUiSnapshot};
use crate::vr_host::VirtualDisplaySummary;
use crate::wifi::{WifiInterfaceInfo, WifiSavedProfileSummary, WifiScanEntry};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SystemTab {
    #[default]
    General,
    Appearance,
    Apps,
    Storage,
    Shortcuts,
    Installer,
    Audio,
    Network,
    Displays,
    Keyboard,
    LockScreen,
    Triage,
}

impl SystemTab {
    /// Name of the page in System Settings and in the launcher.
    pub const fn name(self) -> &'static str {
        match self {
            Self::General => "General",
            Self::Appearance => "Appearance",
            Self::Apps => "Applications",
            Self::Storage => "Containers & Storage",
            Self::Keyboard => "Keyboard",
            Self::Shortcuts => "Keyboard Shortcuts",
            Self::Installer => "App Installer",
            Self::Audio => "Sound",
            Self::Network => "Network",
            Self::Displays => "Displays",
            Self::LockScreen => "Lock Screen",
            Self::Triage => "Diagnostics",
        }
    }

    /// Sidebar control tag of this page.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::General => "settings:general",
            Self::Appearance => "settings:appearance",
            Self::Apps => "settings:apps",
            Self::Storage => "settings:storage",
            Self::Keyboard => "settings:keyboard",
            Self::Shortcuts => "settings:shortcuts",
            Self::Installer => "settings:installer",
            Self::Audio => "settings:audio",
            Self::Network => "settings:network",
            Self::Displays => "settings:displays",
            Self::LockScreen => "settings:lock",
            Self::Triage => "settings:triage",
        }
    }
}


/// Shows one page of System Settings and starts the reads that the page needs.
pub fn select_tab(s: &mut UiShared, tab: SystemTab) {
    s.system_tab = tab;
    let page_of_input = match s.desktop.active_input {
        InputTarget::WifiSsid | InputTarget::WifiPassphrase => Some(SystemTab::Network),
        InputTarget::ContainerLabel => Some(SystemTab::Storage),
        InputTarget::InstallerQuery => Some(SystemTab::Installer),
        _ => None,
    };
    if page_of_input.is_some_and(|page| page != tab) {
        s.desktop.active_input = InputTarget::None;
    }
    match tab {
        SystemTab::Storage => s.actions.push(UiAction::RefreshStorage),
        SystemTab::Apps => s.actions.push(UiAction::RefreshApps(false)),
        SystemTab::Displays => s.actions.push(UiAction::RefreshDisplays),
        SystemTab::Triage if s.triage_report.is_empty() => s.actions.push(UiAction::RefreshTriage),
        _ => {}
    }
}

#[derive(Clone)]
pub struct SystemViewProps {
    pub tab: SystemTab,
    pub cfg: SystemConfig,
    pub storage: StorageSnapshot,
    pub container_editor: Option<ContainerEditorDraft>,
    pub installer_query: String,
    pub installer: Rc<crate::app_installer::InstallerSnapshot>,
    pub report: String,
    pub memory: cranos_runtime::memory_check::Report,
    pub has_model: bool,
    pub sys: SystemSummary,
    pub power_label: String,
    pub ring0_unlocked: bool,
    pub vr_connected: bool,
    pub display_outputs: Option<Rc<DisplayInventory>>,
    pub virtual_displays: Rc<Vec<VirtualDisplaySummary>>,
    pub interfaces: Vec<InterfaceUiSummary>,
    pub wifi_info: WifiInterfaceInfo,
    pub wifi_scans: Vec<WifiScanEntry>,
    pub wifi_saved: Vec<WifiSavedProfileSummary>,
    pub wifi_ui: WifiUiSnapshot,
    pub audio: crate::audio::AudioUiSnapshot,
    /// Field that gets the keys, and its text cursor.
    pub input: (InputTarget, TextEdit),
    pub hotkey_recording_id: Option<String>,
}

impl SystemViewProps {
    fn cursor_in(&self, field: InputTarget) -> Option<TextEdit> {
        (self.input.0 == field).then_some(self.input.1)
    }
}

/// Callback that changes the container in the editor.
fn draft(shared: &Shared, change: impl Fn(&mut ContainerEditorDraft) + 'static) -> impl Fn() + 'static {
    edit(shared, move |s| {
        if let Some(draft) = s.container_editor.as_mut() {
            change(draft);
        }
    })
}

/// Rows of one group with a line between them.
#[derive(Default)]
struct Rows(Cell<bool>);

impl Rows {
    fn next(&self) {
        if self.0.replace(true) {
            Separator(0.0);
        }
    }

    fn row(&self, title: impl Into<String>, detail: impl Into<String>, trailing: impl Fn() + 'static) {
        self.next();
        GroupRow(title.into(), detail.into(), trailing);
    }

    fn switch(&self, tag: &str, title: &str, detail: &str, on: bool, toggle: impl Fn() + 'static) {
        let (tag, name, toggle) = (String::from(tag), String::from(title), Rc::new(toggle));
        self.row(title, detail, move || {
            let toggle = Rc::clone(&toggle);
            Switch(tag.clone(), name.clone(), on, move || toggle());
        });
    }

    /// The value stands at the end of the row. A long one stands below the title, so that it leaves
    /// room for the title.
    fn value(&self, title: impl Into<String>, value: impl Into<String>) {
        let (title, value) = (title.into(), value.into());
        if title.chars().count() + value.chars().count() > if is_narrow() { 34 } else { 60 } {
            return self.row(title, value, || {});
        }
        self.row(title, "", move || {
            Text(value.clone(), Modifier::empty(), text(palette().label_secondary, size::BODY));
        });
    }

    fn note(&self, value: impl Into<String>) {
        self.next();
        Text(
            value.into(),
            Modifier::empty().fill_max_width().padding_symmetric(0.0, space::S),
            text(palette().label_secondary, size::CAPTION),
        );
    }
}

/// A window of the settings has only 300 points for its page on such a screen.
fn is_narrow() -> bool {
    crate::fb::screen_dims().0 < 1000
}

fn button(shared: &Shared, tag: impl Into<String>, label: &str, kind: ButtonKind, action: UiAction) {
    PushButton(tag.into(), label.into(), kind, true, act(shared, action));
}

const PAGES: [&[(SystemTab, Symbol)]; 3] = [
    &[(SystemTab::General, Symbol::Gear), (SystemTab::Appearance, Symbol::Moon), (SystemTab::Network, Symbol::Globe), (SystemTab::Audio, Symbol::Speaker), (SystemTab::Displays, Symbol::Display), (SystemTab::LockScreen, Symbol::Lock)],
    &[(SystemTab::Apps, Symbol::Grid), (SystemTab::Installer, Symbol::Download), (SystemTab::Storage, Symbol::Drive)],
    &[(SystemTab::Keyboard, Symbol::Keyboard), (SystemTab::Shortcuts, Symbol::Grid), (SystemTab::Triage, Symbol::Pulse)],
];

fn tint(tab: SystemTab) -> Color {
    let p = palette();
    match tab {
        SystemTab::General | SystemTab::Storage | SystemTab::Keyboard | SystemTab::Shortcuts | SystemTab::LockScreen => p.gray,
        SystemTab::Network | SystemTab::Installer => p.blue,
        SystemTab::Audio => p.pink,
        SystemTab::Displays => p.teal,
        SystemTab::Appearance => p.orange,
        SystemTab::Apps => p.purple,
        SystemTab::Triage => p.green,
    }
}

/// System Settings: the pages on the left, one page on the right.
#[allow(non_snake_case)]
#[composable(no_skip)]
pub fn SystemWindowView(props: SystemViewProps, scroll: ScrollState, shared: Shared) {
    let props = Rc::new(props);
    Row(Modifier::empty().fill_max_size(), RowSpec::default(), move || {
        let (tab, nav) = (props.tab, Rc::clone(&shared));
        Sidebar(metric::SIDEBAR_WIDE_W, move || {
            for (index, pages) in PAGES.iter().enumerate() {
                if index > 0 {
                    Spacer(Modifier::empty().height(space::M));
                }
                for &(page, symbol) in *pages {
                    SidebarRow(
                        String::from(page.tag()),
                        symbol,
                        Some(tint(page)),
                        page.name().into(),
                        page == tab,
                        edit(&nav, move |s| {
                            scroll.scroll_to(0.0);
                            select_tab(s, page);
                        }),
                    );
                }
            }
        });
        let (props, shared) = (Rc::clone(&props), Rc::clone(&shared));
        Column(
            Modifier::empty()
                .weight(1.0)
                .fill_max_height()
                .vertical_scroll(scroll, false)
                .padding(space::L),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::XS)),
            move || match props.tab {
                SystemTab::General => general_page(&props, &shared),
                SystemTab::Appearance => appearance_page(&props, &shared),
                SystemTab::Apps => apps_page(&props, &shared),
                SystemTab::Storage => match &props.container_editor {
                    Some(draft) => container_page(draft, &props, &shared),
                    None => storage_page(&props, &shared),
                },
                SystemTab::Keyboard => keyboard_page(&props, &shared),
                SystemTab::Shortcuts => shortcuts_page(&props, &shared),
                SystemTab::Installer => installer_page(&props, &shared),
                SystemTab::Audio => sound_page(&props, &shared),
                SystemTab::Network => network_page(&props, &shared),
                SystemTab::Displays => displays_page(&props, &shared),
                SystemTab::LockScreen => lock_page(&shared),
                SystemTab::Triage => diagnostics_page(&props, &shared),
            },
        );
    });
}

fn title(tab: SystemTab, trailing: impl Fn() + 'static) {
    PageTitle(tab.name().into(), trailing);
}

fn appearance_page(props: &SystemViewProps, shared: &Shared) {
    title(SystemTab::Appearance, || {});
    let shared = Rc::clone(shared);
    LookPicker(props.cfg.look, move |look| act(&shared, UiAction::UpdateConfig(ConfigChange::SetLook(look)))());
}

/// Computer, performance, access of programs, and the apps that open at startup.
fn general_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    title(SystemTab::General, || {});
    let link = shared.borrow().sys.link.clone();
    let p_info = Rc::clone(props);
    Group(move || {
        let sys = &p_info.sys;
        let rows = Rows::default();
        rows.value("CranOS", crate::VERSION);
        rows.value("Processor", sys.cpu_brand.trim());
        let mut cores = String::with_capacity(32);
        write_cores_summary_into(&mut cores, sys.physical_cores, sys.logical_cores);
        rows.value("Cores", cores);
        let mut mem = String::with_capacity(16);
        cranos_runtime::openai_sse::push_u64_dec(&mut mem, ((sys.ram_mib + 512) / 1024) as u64);
        mem.push_str(" GB");
        rows.value("Memory", mem);
        rows.value("Screen", sys.gop_res.as_str());
        if let Some(address) = link.as_ref().and_then(|link| link.address) {
            let mut ip = String::with_capacity(16);
            write_ipv4_into(&mut ip, address);
            rows.value("Address", ip);
        }
    });
    SectionTitle("Date and Time".into());
    let sh = Rc::clone(shared);
    Group(move || date_rows(&sh));
    SectionTitle("Performance and Access".into());
    let (p_perf, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let (p_seg, sh2) = (Rc::clone(&p_perf), Rc::clone(&sh));
        rows.row("Performance", "Quiet lowers the heat. Turbo keeps the highest speed.", move || {
            let names = ["Auto", "Quiet", "Turbo"];
            let at = names.iter().position(|n| p_seg.power_label.eq_ignore_ascii_case(n)).unwrap_or(usize::MAX);
            let sh = Rc::clone(&sh2);
            Segments("settings:power".into(), names.map(String::from).to_vec(), at, move |index| {
                act(&sh, UiAction::SetPowerProfile(names[index.min(2)]))();
            });
        });
        rows.switch(
            "settings:ring0",
            "Allow programs in kernel mode",
            "A script or a tool can then run without protection. Keep it off for programs of other people.",
            p_perf.ring0_unlocked,
            act(&sh, UiAction::ToggleRing0),
        );
    });
    SectionTitle("Open at Startup".into());
    let (p_cfg, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        for id in ALL_APPS {
            let Some(app) = id.to_builtin_boot_app().map(BootApp::Builtin) else {
                continue;
            };
            let on = p_cfg.cfg.boot_on_start(&app);
            let action = UiAction::UpdateConfig(ConfigChange::SetBootOnStart { app, enabled: !on });
            let lower = id.dock_label_lower();
            let tag = join2("startup:", lower);
            rows.switch(&tag, id.name(), "", on, act(&sh, action));
        }
    });
    Note("Linux and Windows apps have their own switch under Applications and Containers.".into(), palette().label_secondary);
}

/// The password of the lock screen. A person types it only on the lock screen itself.
fn lock_page(shared: &Shared) {
    use crate::lock_screen::{Task, has_password};
    title(SystemTab::LockScreen, || {});
    let (locks, sh) = (has_password(), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let detail = if locks {
            "CranOS asks for it at each start and after each lock."
        } else {
            "Without a password every person at this computer can use the desktop."
        };
        let sh2 = Rc::clone(&sh);
        rows.row("Password", detail, move || {
            if locks {
                button(&sh2, "lock:change", "Change…", ButtonKind::Normal, UiAction::Password(Task::Change));
                Spacer(Modifier::empty().width(space::S));
                button(&sh2, "lock:remove", "Remove…", ButtonKind::Normal, UiAction::Password(Task::Remove));
            } else {
                button(&sh2, "lock:set", "Set Password…", ButtonKind::Primary, UiAction::Password(Task::Set));
            }
        });
        if let Some((state, detail)) = crate::vm_snapshot_store::close::progress() {
            rows.row("Memory from before the password", detail, move || Badge(state.into(), palette().label_secondary));
        }
        old_memory_row(&rows, &sh);
        if locks {
            let sh2 = Rc::clone(&sh);
            let keys = crate::shell_ui::shortcut(&cranos_runtime::hotkeys::HotkeyAction::LockScreen);
            rows.row("Lock the screen", keys, move || {
                button(&sh2, "lock:now", "Lock Now", ButtonKind::Normal, UiAction::LockScreen);
            });
        }
    });
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        let idle = crate::system_config::idle();
        let set = |idle| UiAction::UpdateConfig(ConfigChange::SetIdle(idle));
        let sh2 = Rc::clone(&sh);
        rows.row("Turn the display off", "Sound and a full screen program keep it on. CranOS does not see a film without sound in a window.", move || {
            let choices = IdleConfig::MINUTES.into_iter().map(|display_minutes| {
                let name = display_minutes.map_or_else(
                    || String::from("Never"),
                    |minutes| {
                        let mut s = String::with_capacity(20);
                        append_after_minutes_into(&mut s, u64::from(minutes));
                        s
                    },
                );
                choice(name, idle.display_minutes == display_minutes, act(&sh2, set(IdleConfig { display_minutes, ..idle })))
            });
            PopUp(&sh2, "idle:display", "Turn the display off", choices.collect());
        });
        if locks && idle.display_minutes.is_some() {
            let next = act(&sh, set(IdleConfig { lock: !idle.lock, ..idle }));
            rows.switch("idle:lock", "Lock when the display turns off", "", idle.lock, next);
        }
    });
    let ink = palette().label_secondary;
    for line in [
        "The lock screen takes keys only from this computer, not from the network. Open programs continue behind it.",
        "With a password CranOS encrypts the memory of the programs that you close and the prepared Windows. Your \
         files and the names of your programs are not encrypted. A person can start another system on this computer \
         and read them. A program with access to the raw disk can remove the password while the desktop is open.",
        "After you set a password, CranOS also encrypts the memory that it saved before. Then it overwrites the old \
         places. It does this while no program starts, and it can take some minutes. A drive can keep old data in \
         places that CranOS cannot reach. If you remove the password, a person with the disk can open the saved \
         memory.",
        "If you forget the password, start another system and remove the file EFI/cranos/LOCK.KEY from the EFI \
         partition. CranOS then asks for the old password before it opens the memory that it saved with it. You can \
         also delete this memory. The programs then start new, and their files stay.",
    ] {
        Note(line.into(), ink);
    }
}

/// The programs with saved memory that needs a password from before.
fn old_memory_row(rows: &Rows, shared: &Shared) {
    use cranos_runtime::old_memory::{Answer, Question, names};
    let Some(programs) = crate::old_memory::programs().filter(|programs| !programs.is_empty()) else { return };
    let (names_text, sh) = (names(programs.iter()), Rc::clone(shared));
    let question = Question::about_all(programs);
    let detail = join3(&names_text, ". ", &question.text());
    rows.row("Memory that CranOS cannot open", detail, move || {
        let act = |answer| UiAction::OldMemory { question: question.clone(), answer };
        if question.has_password() {
            button(&sh, "lock:old", "Type Old Password…", ButtonKind::Normal, act(Answer::TypePassword));
            Spacer(Modifier::empty().width(space::S));
        }
        button(&sh, "lock:delete", question.delete_button(), ButtonKind::Normal, act(Answer::Delete));
    });
}

/// The tag of the choice of the city.
pub const TIME_ZONE: &str = "time:zone";
/// Tag of the page that installs programs.
pub const INSTALLER: &str = "settings:installer";
/// Tag of the page that shows the state of the computer.
pub const DIAGNOSTICS: &str = "settings:triage";

/// Shows the page with a setting and then its choice. `tag` is the tag of its control.
pub fn show_setting(s: &mut UiShared, tag: &'static str) {
    let page = match tag {
        TIME_ZONE => SystemTab::General,
        INSTALLER => SystemTab::Installer,
        DIAGNOSTICS => SystemTab::Triage,
        _ => return,
    };
    select_tab(s, page);
    // A window that opens closes the menus, so the choice comes after it.
    s.actions.extend([UiAction::WinOpen(AppId::Triage), UiAction::OpenSetting(tag)]);
}

/// Opens the choice of a setting at the pointer.
pub fn open_choice_of(shared: &Shared, tag: &str) {
    if tag == TIME_ZONE {
        open_choices(shared, zone_choices(shared));
    }
}

/// The first line shows the present value on the button. A region opens the menu of its cities.
fn zone_choices(shared: &Shared) -> Vec<Choice> {
    let chosen = crate::system_config::time().zone;
    let set = |zone| act(shared, UiAction::UpdateConfig(ConfigChange::SetZone(zone)));
    let found = crate::local_time::found_zone();
    let none = found.map_or_else(
        || String::from("Not set, the clock shows UTC"),
        |zone| join3("Automatic (", &zone.city(), ")"),
    );
    let mut lines = vec![choice(none, chosen.is_none(), set(None))];
    if let Some(zone) = chosen.filter(|zone| *zone != Zone::UTC) {
        lines.push(choice(zone.city(), true, || {}));
    }
    let mut region_stack = [""; 32];
    let mut region_overflow = Vec::new();
    let region_count = collect_unique_zone_regions(&mut region_stack, &mut region_overflow);
    let regions: &[&str] = if region_overflow.is_empty() {
        &region_stack[..region_count]
    } else {
        &region_overflow
    };
    for &region in regions {
        let sh = Rc::clone(shared);
        lines.push(choice(join2(region, "…"), false, move || {
            let mut cities: Vec<_> = Zone::all().filter(|zone| zone.region() == region).map(|zone| (zone.city(), zone)).collect();
            cities.sort_by(|a, b| a.0.cmp(&b.0));
            let set = |zone| act(&sh, UiAction::UpdateConfig(ConfigChange::SetZone(Some(zone))));
            open_choices(&sh, cities.into_iter().map(|(city, zone)| choice(city, chosen == Some(zone), set(zone))).collect());
        }));
    }
    lines.push(choice("UTC", chosen == Some(Zone::UTC), set(Some(Zone::UTC))));
    lines
}

/// Time zone and form of the clock.
fn date_rows(shared: &Shared) {
    let rows = Rows::default();
    let time = crate::system_config::time();
    let detail = match (time.zone, crate::local_time::found_zone()) {
        (Some(_), _) => "",
        (None, Some(_)) => "CranOS uses the time zone of the Linux system on this computer.",
        (None, None) if crate::local_time::zones_differ() => {
            "The Linux systems on this computer have different time zones. Choose your city."
        }
        (None, None) => "Choose your city.",
    };
    let sh = Rc::clone(shared);
    rows.row("Time zone", detail, move || {
        PopUp(&sh, TIME_ZONE, "Time zone", zone_choices(&sh));
    });
    let hours = time.clock == ClockStyle::Hours24;
    let next = if hours { ClockStyle::Hours12 } else { ClockStyle::Hours24 };
    rows.switch("time:24h", "24-hour clock", "", hours, act(shared, UiAction::UpdateConfig(ConfigChange::SetClock(next))));
    let turn = UiAction::UpdateConfig(ConfigChange::SetNetworkTime(!time.network));
    rows.switch("time:network", "Set the time from the network", &crate::local_time::source_text(), time.network, act(shared, turn));
}

/// Menu with the containers that can hold an app.
fn target_menu(shared: &Shared, app: &AppRecord, profiles: &[ContainerProfile], windows: bool) {
    let mut choices = Vec::new();
    let mut add = |label: String, target: ContainerTarget| {
        let on = app.container_target == target;
        let next = AppRecord { container_target: target, ..app.clone() };
        choices.push(choice(label, on, act(shared, UiAction::UpdateConfig(ConfigChange::UpsertApp(next)))));
    };
    add("Any shared container".into(), ContainerTarget::AnyShared);
    add("Own container".into(), ContainerTarget::Dedicated);
    for profile in profiles.iter().filter(|p| is_windows_vm_profile(p) == windows) {
        // The menu has the name "Container", so the name of the profile needs no such ending.
        let label = profile.label.strip_suffix(" Container").unwrap_or(&profile.label);
        add(label.into(), ContainerTarget::Assigned(profile.id.clone()));
    }
    PopUp(shared, &join2("app:target:", &app.id), "Container", choices);
}

/// The other way to run a Windows app, with a container that fits it.
fn other_backend(app: &AppRecord, profiles: &[ContainerProfile]) -> AppRecord {
    let mut next = app.clone();
    let to_windows = app.backend != AppBackend::Windows11Vm;
    next.backend = if to_windows { AppBackend::Windows11Vm } else { AppBackend::LinuxWine };
    if let ContainerTarget::Assigned(id) = &app.container_target
        && !profiles.iter().any(|p| p.id == *id && is_windows_vm_profile(p) == to_windows)
    {
        next.container_target = profiles
            .iter()
            .find(|p| to_windows && p.shared && is_windows_vm_profile(p))
            .map_or(ContainerTarget::AnyShared, |p| ContainerTarget::Assigned(p.id.clone()));
    }
    next
}

fn apps_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let (profiles, apps, windows_ready) = crate::app_registry::snapshot();
    let sh = Rc::clone(shared);
    title(SystemTab::Apps, move || button(&sh, "apps:rescan", "Rescan", ButtonKind::Normal, UiAction::RefreshApps(true)));

    let (linux, mut windows): (Vec<_>, Vec<_>) = apps
        .into_iter()
        .filter(|a| matches!(a.source, AppSource::Linux | AppSource::Windows))
        .partition(|a| a.source == AppSource::Linux);
    windows.sort_by_key(|a| u8::from(a.backend != AppBackend::Windows11Vm));
    let profiles = Rc::new(profiles);

    SectionTitle("Default Programs".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for (name, tag, media) in [
            ("Web addresses", "default:web", MediaType::WebLink),
            ("Mail addresses", "default:mail", MediaType::MailLink),
        ] {
            let found = crate::links::resolve(media);
            let detail = if found.candidates.is_empty() { "No program for them is installed." } else { "" };
            let sh = Rc::clone(&sh);
            rows.row(name, detail, move || {
                let choices: Vec<_> = found
                    .candidates
                    .iter()
                    .map(|c| {
                        let change = ConfigChange::SetIntent { media, verb: found.verb, target: c.target.clone() };
                        choice(c.label.clone(), c.target == found.default, act(&sh, UiAction::UpdateConfig(change)))
                    })
                    .collect();
                if !choices.is_empty() {
                    PopUp(&sh, tag, name, choices);
                }
            });
        }
    });

    let files = crate::vfs_ro::open_files();
    if !files.is_empty() {
        SectionTitle("Open Files".into());
        let sh = Rc::clone(shared);
        Group(move || {
            let rows = Rows::default();
            for file in &files {
                let program = crate::live_window::trusted_label(file.guest, 0);
                let right = if file.change { "can change this file" } else { "can only read this file" };
                let sh = Rc::clone(&sh);
                let mut detail = String::with_capacity(program.len() + right.len() + file.path.len() + 3);
                append_open_file_detail_into(&mut detail, &program, right, &file.path);
                let (guest, grant, change) = (file.guest, file.grant, file.change);
                rows.row(file.name.clone(), detail, move || {
                    if change {
                        let stop = UiAction::StopFileChanges { guest, grant };
                        let mut tag_buf = [0u8; 64];
                        let tag = format_file_stop_tag_stack(guest.instance, grant, &mut tag_buf);
                        button(&sh, tag, "Make Read-Only", ButtonKind::Normal, stop);
                    }
                });
            }
        });
    }

    SectionTitle(format_paren_count("Linux Apps", linux.len(), ""));
    let (sh, profs, props_cfg) = (Rc::clone(shared), Rc::clone(&profiles), Rc::clone(props));
    Group(move || {
        let rows = Rows::default();
        if linux.is_empty() {
            rows.note("No Linux app is installed. App Installer adds apps from Arch and the AUR.");
        }
        for app in &linux {
            let boot = BootApp::App(app.id.clone());
            let on = props_cfg.cfg.boot_on_start(&boot);
            let (sh, app, profs) = (Rc::clone(&sh), app.clone(), Rc::clone(&profs));
            rows.row(app.label.clone(), app.command.clone(), move || {
                target_menu(&sh, &app, &profs, false);
                let change = ConfigChange::SetBootOnStart { app: boot.clone(), enabled: !on };
                hint("At startup");
                Switch(join2("app:boot:", &app.id), "Open at startup".into(), on, act(&sh, UiAction::UpdateConfig(change)));
                button(&sh, join2("app:open:", &app.id), "Open", ButtonKind::Normal, UiAction::LaunchAppRecord(app.id.clone()));
            });
        }
    });

    SectionTitle(format_paren_count("Windows Apps and Games", windows.len(), ""));
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        windows_vm_rows(&rows, &sh, windows_ready);
        if windows.is_empty() {
            rows.note("No Windows app was found on the NTFS volumes.");
        }
        for app in windows.iter().take(32) {
            let detail = join3(app.backend.label(), ", ", app.steam_app_id.as_deref().unwrap_or(&app.command));
            let (sh, app, profs) = (Rc::clone(&sh), app.clone(), Rc::clone(&profiles));
            rows.row(app.label.clone(), detail, move || {
                let on_vm = app.backend == AppBackend::Windows11Vm;
                if on_vm {
                    target_menu(&sh, &app, &profs, true);
                }
                let wine = app.steam_app_id.is_some()
                    || app.uses_host_path()
                    || app.library_root.as_deref().is_some_and(|r| r.trim().starts_with('/'));
                if wine == on_vm {
                    let label = if on_vm { "Use Linux + Wine" } else { "Use Windows 11" };
                    let next = other_backend(&app, &profs);
                    let action = UiAction::UpdateConfig(ConfigChange::UpsertApp(next));
                    button(&sh, join2("app:backend:", &app.id), label, ButtonKind::Normal, action);
                }
                button(&sh, join2("app:open:", &app.id), "Open", ButtonKind::Normal, UiAction::LaunchAppRecord(app.id.clone()));
            });
        }
    });
}

/// Small gray name before a control.
fn hint(label: &str) {
    Text(String::from(label), Modifier::empty(), text(palette().label_secondary, size::CAPTION));
}

/// State of the Windows virtual machine and of its temporary disk.
fn windows_vm_rows(rows: &Rows, shared: &Shared, ready: bool) {
    let state = crate::svm_uefi::windows_base::state();
    let running = crate::svm_uefi::is_agent_mode_enabled() && !crate::svm_uefi::is_preparing();
    let detail = match &state {
        _ if running => "Running".into(),
        _ if !ready => "The OVMF firmware or the managed win11.img is missing.".into(),
        State::Ready => "Programs open from the stored Windows.".into(),
        State::Prepares => "CranOS prepares Windows.".into(),
        State::Failed(why) => cranos_runtime::user_message::app_launch_failure("Windows", why),
        State::Nothing => String::new(),
    };
    let sh = Rc::clone(shared);
    rows.row("Windows 11", detail, move || {
        if !running {
            Badge(if ready { "Ready" } else { "Not installed" }.into(), if ready { palette().green } else { palette().orange });
            return;
        }
        let open = crate::win_agent_host::recovery_desktop_active();
        let label = if open { "Return to App Windows" } else { "Open Recovery Desktop" };
        button(&sh, "windows:recovery", label, ButtonKind::Normal, UiAction::SetWinRecoveryDesktop(!open));
    });
    if ready {
        windows_processors_row(rows, shared);
        rows.note(cranos_runtime::windows_container::PROCESSORS);
        rows.note(cranos_runtime::windows_container::CHANGES);
        rows.note(if crate::lock_screen::has_password() {
            "The prepared Windows lies on the disk and is encrypted. The password of CranOS opens it. Your files are not encrypted."
        } else if crate::store_key::can_save(crate::store_key::Kind::Systems) {
            "The prepared Windows lies on the disk and is encrypted. This computer holds the key, so a person with this \
             computer can open it. Your files and the saved memory of other programs are not encrypted."
        } else {
            "CranOS has no key from this computer, so the prepared Windows does not go to the disk. CranOS prepares it again after \
             the next start of the computer."
        });
    }
    if let Some((container, usage)) = crate::svm_uefi::active_temp_disk_usage()
        && usage.cap_pages > 0
    {
        let kind = if container.shared { "Shared temporary disk" } else { "Own temporary disk" };
        let low = usage.is_low_space();
        rows.row(join3(kind, " of ", &container.container_name), usage.format_apps_usage(), move || {
            if low {
                Badge("Almost full".into(), palette().orange);
            }
        });
    }
}

/// The processors of the one Windows for all Windows programs.
fn windows_processors_row(rows: &Rows, shared: &Shared) {
    use crate::svm_uefi::processors::{Setting, setting};
    let Setting { wanted, next, stored, too_few } = setting();
    let detail = match too_few {
        Some(_) => "This computer has too few cores for two processors, so Windows has one.",
        None if stored.is_some_and(|count| count != next) => {
            "CranOS prepares Windows again while no Windows program is open. Until then programs open with the earlier number."
        }
        None => "",
    };
    let sh = Rc::clone(shared);
    rows.row("Processors of Windows", detail, move || {
        let set = |count| act(&sh, UiAction::UpdateConfig(ConfigChange::SetWindowsProcessors(count)));
        let choices = [("One", 1), ("Two", 2)].map(|(name, count)| choice(name, wanted == usize::from(count), set(count)));
        PopUp(&sh, "windows:processors", "Processors of Windows", choices.into());
    });
}

/// Row of one shortcut. `all` has every shortcut in the order of rank.
fn shortcut_row(rows: &Rows, hotkey: &HotkeyBinding, all: &[HotkeyBinding], recording: Option<&str>, shared: &Shared) {
    let active = recording == Some(hotkey.id.as_str());
    let (sh, hotkey) = (Rc::clone(shared), hotkey.clone());
    let detail = match earlier_binding(all, &hotkey.id) {
        _ if active => "Press the new keys now. Escape keeps the old keys.".into(),
        Some(first) => join3("These keys already belong to “", &first.action.label(), "”. Choose other keys."),
        None => String::new(),
    };
    rows.row(hotkey.action.label(), detail, move || {
        let id = &hotkey.id;
        hint("In Linux apps");
        let toggle = act(&sh, UiAction::HotkeyToggleGuest(id.clone()));
        Switch(join2("shortcut:guest:", id), "Also in Linux apps".into(), hotkey.intercept_in_guest, toggle);
        if active {
            button(&sh, join2("shortcut:cancel:", id), "Cancel", ButtonKind::Primary, UiAction::HotkeyCancelRecord);
        } else {
            let record = UiAction::HotkeyStartRecord(id.clone());
            button(&sh, join2("shortcut:record:", id), &hotkey.chord.display_label(), ButtonKind::Normal, record);
        }
        let remove = act(&sh, UiAction::UpdateConfig(ConfigChange::RemoveHotkey(id.clone())));
        IconButton(join2("shortcut:remove:", id), "Remove the shortcut".into(), Symbol::Close, false, true, remove);
    });
}

fn set_layouts(shared: &Shared, layouts: Vec<Layout>) -> impl Fn() + 'static {
    act(shared, UiAction::UpdateConfig(ConfigChange::SetKeyboardLayouts(layouts)))
}

/// Keyboard layouts and the one that is active after a start.
fn keyboard_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let layouts = crate::keyboard::layouts();
    let (sh, list_add, full) = (Rc::clone(shared), layouts.clone(), layouts.len() >= MAX_LAYOUTS);
    title(SystemTab::Keyboard, move || {
        let (sh_add, list_click) = (Rc::clone(&sh), list_add.clone());
        let add = move || {
            let choices: Vec<_> = Layout::all()
                .filter(|layout| !list_click.contains(layout))
                .map(|layout| {
                    let mut next = Vec::with_capacity(list_click.len() + 1);
                    next.extend_from_slice(&list_click);
                    next.push(layout);
                    choice(layout.name(), false, set_layouts(&sh_add, next))
                })
                .collect();
            open_choices(&sh_add, choices);
        };
        PushButton("keyboard:add".into(), "Add Layout…".into(), ButtonKind::Normal, !full, add);
    });
    let (sh, list) = (Rc::clone(shared), layouts.clone());
    Group(move || {
        let rows = Rows::default();
        let last = list.len() - 1;
        for (index, layout) in list.iter().enumerate() {
            let detail = if last > 0 && index == 0 { "Active after a start" } else { "" };
            let (sh, list, id) = (Rc::clone(&sh), list.clone(), layout.id());
            rows.row(layout.name(), detail, move || {
                let moved = |to: usize| {
                    let mut next = list.clone();
                    next.swap(index, to.min(last));
                    set_layouts(&sh, next)
                };
                let mut rest = list.clone();
                rest.remove(index);
                IconButton(join2("keyboard:up:", id), "Move up".into(), Symbol::Up, false, index > 0, moved(index.saturating_sub(1)));
                IconButton(join2("keyboard:down:", id), "Move down".into(), Symbol::Down, false, index < last, moved(index + 1));
                IconButton(join2("keyboard:remove:", id), "Remove the layout".into(), Symbol::Close, false, last > 0, set_layouts(&sh, rest));
            });
        }
    });
    if layouts.iter().any(|layout| *layout != Layout::us()) {
        for (guest, text) in [
            (GuestLayouts::Us, "Some open Linux programs use the English (US) layout. They come from an older Linux image."),
            (GuestLayouts::Own, "Windows uses the layout of its own settings."),
        ] {
            if crate::live_window::has_guest(guest) {
                Note(text.into(), palette().label_secondary);
            }
        }
    }
    if layouts.len() < 2 {
        return;
    }
    SectionTitle("Change the Layout".into());
    let keys = props.cfg.effective_hotkeys();
    let (sh, p_rec) = (Rc::clone(shared), Rc::clone(props));
    Group(move || {
        if let Some(hotkey) = keys.iter().find(|hotkey| hotkey.id == KEYBOARD_SWITCH) {
            shortcut_row(&Rows::default(), hotkey, &keys, p_rec.hotkey_recording_id.as_deref(), &sh);
        }
    });
    Note("A click on the layout in the menu bar changes it too.".into(), palette().label_secondary);
}

fn shortcuts_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Shortcuts, move || {
        button(&sh, "shortcuts:reset", "Restore Defaults", ButtonKind::Normal, UiAction::UpdateConfig(ConfigChange::ResetHotkeys));
    });
    let hotkeys = Rc::new(props.cfg.effective_hotkeys());
    let (sh, keys, p_rec) = (Rc::clone(shared), Rc::clone(&hotkeys), Rc::clone(props));
    Group(move || {
        let rows = Rows::default();
        for hotkey in keys.iter() {
            shortcut_row(&rows, hotkey, &keys, p_rec.hotkey_recording_id.as_deref(), &sh);
        }
    });
    Note("Click the keys of a row to record new ones. A screenshot becomes a PNG file.".into(), palette().label_secondary);
    let (_, apps, _) = crate::app_registry::snapshot();
    let free: Vec<_> = apps
        .into_iter()
        .filter(|a| !hotkeys.iter().any(|h| matches!(&h.action, HotkeyAction::LaunchApp(id) if *id == a.id)))
        .take(16)
        .collect();
    if free.is_empty() {
        return;
    }
    SectionTitle("Apps Without a Shortcut".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for app in &free {
            let (sh, id) = (Rc::clone(&sh), app.id.clone());
            rows.row(app.label.clone(), app.source.label(), move || {
                button(&sh, join2("shortcut:add:", &id), "Add Shortcut", ButtonKind::Normal, UiAction::HotkeyAddApp(id.clone()));
            });
        }
    });
}

fn gigabytes(mib: u64) -> String {
    let mut out = String::with_capacity(16);
    write_gigabytes_into(&mut out, mib);
    out
}

fn storage_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Storage, move || button(&sh, "storage:rescan", "Rescan", ButtonKind::Normal, UiAction::RefreshStorage));

    kept_card_rows(shared);
    container_rows(props, shared);
    image_rows(props, shared);

    SectionTitle("Saved by CranOS".into());
    let p_saved = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        match &p_saved.storage.captures_root {
            Some(root) => {
                let volume = place_name(root);
                rows.value("Screenshots", join2("Pictures on ", &volume));
                rows.value("Recordings", join2("Videos on ", &volume));
            }
            None => rows.row(
                "Screenshots stay in memory until the restart",
                "Attach a FAT32 disk with the name CRANOS_DATA, or keep 128 MB free on the boot volume.",
                || Badge("Not saved".into(), palette().orange),
            ),
        }
        snapshot_store_row(&rows);
    });

    SectionTitle("Volumes".into());
    let (p_vol, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let st = &p_vol.storage;
        let rows = Rows::default();
        let service = crate::storage_bridge::snapshot_status();
        let running = service.state != "stopped";
        let sh = Rc::clone(&sh);
        let state = match service.state {
            "ready" => "Programs and Files can use them.",
            "starting" => "They open now.",
            "unmounting" => "They close now.",
            _ => "They are closed.",
        };
        rows.row("Linux and Windows disks", state, move || {
            if running {
                button(&sh, "storage:stop", "Eject All", ButtonKind::Normal, UiAction::StopStorageService);
            } else {
                button(&sh, "storage:start", "Open", ButtonKind::Primary, UiAction::StartStorageService);
            }
        });
        if let (Some(free), Some(total)) = (st.esp_free_mib, st.esp_total_mib) {
            rows.value("Boot Volume", join3(&gigabytes(free as u64), " free of ", &gigabytes(total as u64)));
        }
        for w in &st.writable_volumes {
            let name = if w.label.is_empty() { volume_name("data") } else { w.label.as_str() };
            let free = join3(&gigabytes(w.free_bytes >> 20), " free of ", &gigabytes(w.total_bytes >> 20));
            let mut place = String::with_capacity(24);
            append_disk_partition_into(&mut place, true, w.disk_idx, w.part_num);
            rows.row(name, place, move || hint(&free));
        }
        // The row above has the boot volume in use.
        let home_plan = plan_home_volumes(&crate::system_config::home_volume_candidates(), 0);
        let shown = |p: &&LivePartitionStatus| !(p.vol == "esp0" && st.esp_free_mib.is_some());
        for p in service.partitions.iter().filter(shown) {
            let (color, state) = match (p.rw, p.owner) {
                (true, "storage_service") => (palette().green, "Read and write"),
                (true, _) => (palette().orange, "Read and write"),
                (false, _) => (palette().gray, "Read only"),
            };
            let mut detail = String::with_capacity(48 + p.fs.len());
            append_partition_detail_into(&mut detail, p.mib, p.disk, p.part, p.esp, &p.fs);
            let name = numbered_name(&p.vol, &service.partitions);
            rows.row(name, detail, move || Badge(state.into(), color));
            if p.fs == "ntfs3"
                && !p.rw
                && let Some(why) = home_plan
                    .ranked
                    .iter()
                    .find(|v| v.vol == p.vol)
                    .and_then(|v| v.read_only_reason.as_deref())
            {
                rows.note(why);
            }
        }
    });

    SectionTitle("Disks".into());
    let p_disks = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        if p_disks.storage.disks.is_empty() {
            rows.note("No NVMe disk was found.");
        }
        for d in &p_disks.storage.disks {
            rows.value(d.model.trim(), gigabytes(d.size_mib as u64));
        }
    });

    SectionTitle("Homes of Containers".into());
    let p_homes = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        if p_homes.storage.volumes.is_empty() {
            rows.note("No home volume was found. The page of a container can also save the files in a folder.");
        }
        for v in &p_homes.storage.volumes {
            let owners = if v.bound_apps.is_empty() { "not in use".into() } else { v.bound_apps.join(", ") };
            let duplicate = v.duplicate;
            let size = gigabytes(v.size_mib as u64);
            rows.row(v.short_name.clone(), owners, move || {
                if duplicate {
                    Badge("Copy of another home".into(), palette().red);
                }
                hint(&size);
            });
        }
    });
    storage_details(Rc::clone(props));
}

/// Paths, addresses and numbers of the page above.
fn storage_details(props: Rc<SystemViewProps>) {
    Details("storage:details".into(), move || {
        let p_det = Rc::clone(&props);
        Group(move || {
            let st = &p_det.storage;
            let rows = Rows::default();
            if let Some(root) = &st.captures_root {
                rows.value("Screenshots", join2(root, "/Pictures/Screenshots"));
                rows.value("Recordings", join2(root, "/Videos/Recordings"));
            }
            rows.value("Settings file", STORE_PATH);
            rows.value("Container list", "/esp/EFI/cranos/LINUX.CFG");
            for d in &st.disks {
                let (bus, slot, function) = d.pci_loc;
                let mut place = String::with_capacity(24);
                append_nvme_namespace_into(&mut place, d.disk_idx, d.nsid);
                let mut facts = String::with_capacity(d.model.trim().len() + 44);
                append_nvme_facts_into(&mut facts, d.model.trim(), d.sector_size, bus, slot, function);
                rows.row(place, facts, || {});
            }
            for v in &st.volumes {
                rows.row(v.location.clone(), join2("home volume ", &v.id_hex), || {});
            }
            for entry in crate::live_window::catalog().iter() {
                if let Some(dir) = &entry.home_dir {
                    rows.row(dir.clone(), join2("home of ", &entry.label), || {});
                }
            }
        });
    });
}

/// Name of the volume `vol` with its number, as the sidebar of Files writes it.
fn numbered_name(vol: &str, partitions: &[LivePartitionStatus]) -> String {
    let kind = volume_name(vol);
    let alone = partitions.iter().filter(|other| volume_name(&other.vol) == kind).count() <= 1;
    let number = vol.trim_start_matches(|c: char| !c.is_ascii_digit()).parse::<usize>().ok().filter(|_| !alone);
    number.map_or_else(
        || String::from(kind),
        |number| {
            let mut out = String::with_capacity(kind.len() + 8);
            out.push_str(kind);
            out.push(' ');
            push_u64_dec(&mut out, (number + 1) as u64);
            out
        },
    )
}

/// Folder in words of a person, like "anna on Linux Disk 2".
fn place_name(path: &str) -> String {
    let path = path.trim_matches('/');
    let (vol, folder) = path.split_once('/').unwrap_or((path, ""));
    let vol = numbered_name(vol.trim_end_matches(':'), &crate::storage_bridge::snapshot_status().partitions);
    match folder.rsplit('/').next() {
        // The folder of CranOS is no place that a person knows.
        Some(name) if !name.is_empty() && !folder.eq_ignore_ascii_case("cranos") => join3(name, " on ", &vol),
        _ => vol,
    }
}

fn home_fs_tag(fs: FsKind) -> &'static str {
    match fs {
        FsKind::Ext4 => "ext4",
        FsKind::Ntfs => "NTFS",
        _ => fs.label(),
    }
}

/// Name of the place that keeps the home of a container.
fn home_name<'a>(entry: &Entry, store: &'a StorageSnapshot, home_plan: &HomeVolumePlan) -> Cow<'a, str> {
    if let Some(dir) = &entry.home_dir {
        let vol = volume_of_home_dir(dir);
        let read_only = vol
            .as_deref()
            .is_some_and(|v| home_plan.is_read_only_vol(v));
        let on_ntfs = vol.as_deref().is_some_and(|v| {
            home_plan
                .ranked
                .iter()
                .find(|r| r.vol == v)
                .map_or_else(|| v.starts_with("ntfs"), |r| r.fs == FsKind::Ntfs)
        });
        return Cow::Borrowed(match (on_ntfs, read_only) {
            (true, true) => "saved home on NTFS (read-only)",
            (true, false) => "saved home on NTFS",
            (false, true) => "saved home (read-only)",
            (false, false) => "saved home",
        });
    }
    let Some(id) = entry.home else {
        return Cow::Borrowed("temporary home");
    };
    let hex = id.to_hex();
    let found = store.volumes.iter().find(|v| v.id_hex == hex);
    found.map_or(Cow::Borrowed("home volume is missing"), |v| {
        Cow::Owned(join2("home on ", &v.short_name))
    })
}

/// The closed programs that keep a place on the graphics card.
fn kept_card_rows(shared: &Shared) {
    let programs = crate::kept_cards::list();
    if programs.is_empty() {
        return;
    }
    SectionTitle("Graphics Card".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for (index, (name, program)) in programs.iter().enumerate() {
            let (sh, program) = (Rc::clone(&sh), program.clone());
            rows.row(name.clone(), "Closed. It keeps its pictures on the graphics card, so it opens at once.", move || {
                let mut tag = String::with_capacity(16);
                write_prefixed_u64_into(&mut tag, "card:end:", index as u64);
                button(&sh, &tag, "End", ButtonKind::Normal, UiAction::EndKeptCard(program.clone()));
            });
        }
    });
}

fn container_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Containers".into());
    let (p_rows, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let (cfg, st) = (&p_rows.cfg, &p_rows.storage);
        let rows = Rows::default();
        let home_plan = plan_home_volumes(&crate::system_config::home_volume_candidates(), 0);
        let catalog = crate::live_window::catalog();
        let mut empty = true;
        for (index, entry) in catalog.iter().enumerate().filter(|(_, e)| !is_demo_or_combo_entry(e)) {
            empty = false;
            let key = container_key(entry);
            let home = home_name(entry, st, &home_plan);
            let mut detail = String::with_capacity(48 + home.len());
            append_container_summary_detail_into(&mut detail, entry.memory_mib as u32, entry.vcpus as u32, &home);
            let saved_home = entry.has_persistent_home();
            let temporary = cfg.default_temporary(entry);
            let changed = cfg.container_persistence(&key).is_some();
            let boot = BootApp::Container(key.clone());
            let on = cfg.boot_on_start(&boot);
            let muted = cfg.is_muted(&key);
            let sh = Rc::clone(&sh);
            rows.row(entry.label.clone(), detail, move || {
                let config = |change| act(&sh, UiAction::UpdateConfig(change));
                if saved_home {
                    let set = |persistence| ConfigChange::ContainerPersistence { key: key.clone(), persistence };
                    let mut choices = vec![
                        choice("Saved session", !temporary, config(set(LaunchPersistence::Saved))),
                        choice("Temporary session", temporary, config(set(LaunchPersistence::Temporary))),
                    ];
                    if changed {
                        let clear = ConfigChange::ClearContainerPersistence { key: key.clone() };
                        choices.push(choice("Use the default", false, config(clear)));
                    }
                    PopUp(&sh, &join_u64("container:session:", index as u64), "Session", choices);
                }
                hint("At startup");
                let toggle = config(ConfigChange::SetBootOnStart { app: boot.clone(), enabled: !on });
                Switch(join_u64("container:boot:", index as u64), "Open at startup".into(), on, toggle);
                hint("Messages");
                let toggle = config(ConfigChange::SetMuted { key: key.clone(), muted: !muted });
                Switch(join_u64("container:notices:", index as u64), "Show messages".into(), !muted, toggle);
                button(&sh, join_u64("container:edit:", index as u64), "Edit", ButtonKind::Normal, UiAction::OpenContainerEditor(Some(index)));
            });
        }
        if empty {
            rows.note("No container is configured. Add a program of an image below, or use App Installer.");
        }
        // Settings of containers that the catalog no longer has.
        let known = |key: &str| catalog.iter().any(|e| container_key_eq(e, key));
        for pref in cfg.containers.iter().filter(|p| !known(&p.key)) {
            let clear = ConfigChange::ClearContainerPersistence { key: pref.key.clone() };
            stale_row(&rows, &sh, &pref.key, join3("Session setting (", pref.persistence.as_str(), ") without a container"), clear);
        }
        for key in cfg.muted.iter().filter(|key| !known(key)) {
            let clear = ConfigChange::SetMuted { key: key.clone(), muted: false };
            stale_row(&rows, &sh, key, "Messages turned off without a container", clear);
        }
        for app in &cfg.boot_apps {
            if let BootApp::Container(key) = app
                && !known(key)
            {
                let clear = ConfigChange::SetBootOnStart { app: app.clone(), enabled: false };
                stale_row(&rows, &sh, key, "Startup entry without a container", clear);
            }
        }
    });
}

fn stale_row(rows: &Rows, shared: &Shared, key: &str, detail: impl Into<String>, clear: ConfigChange) {
    let sh = Rc::clone(shared);
    rows.row(key, detail, move || {
        button(&sh, "", "Clear", ButtonKind::Normal, UiAction::UpdateConfig(clear.clone()));
    });
}

/// Images on the disk and the programs that they can add.
fn image_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Container Images".into());
    let (p_imgs, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        if p_imgs.storage.discovered_images.is_empty() {
            let sh = Rc::clone(&sh);
            rows.row("No image was found", "App Installer makes one for each new program.", move || {
                button(&sh, "storage:installer", "Open App Installer", ButtonKind::Normal, UiAction::OpenAppInstaller);
            });
        }
        for image in &p_imgs.storage.discovered_images {
            let warm = crate::vm_snapshot_host::has_base_snapshot(&image.image);
            let mut detail = gigabytes(image.size_mib as u64);
            for (enabled, label) in [
                (image.has_venus_core, "graphics"),
                (image.has_audio, "sound"),
                (image.has_home, "home"),
                (image.has_vfs_ro, "host files"),
            ] {
                if enabled {
                    detail.push_str(", ");
                    detail.push_str(label);
                }
            }
            let (sh, image) = (Rc::clone(&sh), image.clone());
            rows.row(image.image.clone(), detail, move || {
                if warm {
                    Badge("Fast start ready".into(), palette().green);
                }
                let label = if warm { "Prepare Again" } else { "Prepare Fast Start" };
                let action = UiAction::WarmBaseContainer(image.image.clone());
                button(&sh, join2("image:warm:", &image.image), label, ButtonKind::Normal, action);
                for program in image.programs.iter().filter(|p| !is_demo_or_combo_program(p)) {
                    let action = UiAction::StartAddContainer {
                        image: image.image.clone(),
                        program: program.clone(),
                        has_venus: image.has_venus_core,
                        has_audio: image.has_audio,
                        has_vfs_ro: image.has_vfs_ro,
                    };
                    let mut tag = String::with_capacity(11 + image.image.len() + program.len());
                    tag.push_str("image:add:");
                    tag.push_str(&image.image);
                    tag.push(':');
                    tag.push_str(program);
                    button(&sh, tag, &join2("Add ", program), ButtonKind::Normal, action);
                }
            });
        }
    });
}

/// Settings of one container.
fn container_page(d: &ContainerEditorDraft, props: &Rc<SystemViewProps>, shared: &Shared) {
    let name = if d.index.is_some() { "Edit Container" } else { "Add Container" };
    let (sh, index) = (Rc::clone(shared), d.index);
    PageTitle(name.into(), move || {
        if let Some(index) = index {
            button(&sh, "container:remove", "Remove Container", ButtonKind::Destructive, UiAction::RemoveContainer(index));
        }
        button(&sh, "container:cancel", "Cancel", ButtonKind::Normal, UiAction::CancelContainerEditor);
        button(&sh, "container:save", "Save", ButtonKind::Primary, UiAction::SaveContainerDraft);
    });
    let (dr, sh) = (d.clone(), Rc::clone(shared));
    let typing = props.cursor_in(InputTarget::ContainerLabel);
    Group(move || {
        let rows = Rows::default();
        let (label, sh2) = (dr.label.clone(), Rc::clone(&sh));
        rows.row("Name", "", move || {
            let focus = type_into(&sh2, InputTarget::ContainerLabel);
            TextField("container:label".into(), None, label.clone(), "Name in the launcher".into(), typing, Modifier::empty().width(280.0), focus);
        });
        rows.value("Program", join3(&dr.program, " in ", &dr.image));
        let (sh2, now) = (Rc::clone(&sh), dr.memory_mib);
        rows.row("Memory", "", move || {
            let choices = [0usize, 512, 1344, 2048, 4096, 6144, 8192].map(|mib| {
                let label = if mib == 0 {
                    String::from("Automatic")
                } else {
                    let mut s = String::with_capacity(12);
                    append_u64_suffix_into(&mut s, mib as u64, " MB");
                    s
                };
                choice(label, now == mib, draft(&sh2, move |d| d.memory_mib = mib))
            });
            PopUp(&sh2, "container:memory", "Memory", choices.into());
        });
        let (sh2, now) = (Rc::clone(&sh), dr.vcpus);
        rows.row("Processor cores", "", move || {
            let choices = [0usize, 1, 2, 4, 6, 8].map(|n| {
                let label = if n == 0 { String::from("Automatic") } else { join_u64("", n as u64) };
                choice(label, now == n, draft(&sh2, move |d| d.vcpus = n))
            });
            PopUp(&sh2, "container:cores", "Processor cores", choices.into());
        });
        let (sh2, now) = (Rc::clone(&sh), dr.render);
        rows.row("Graphics", "", move || {
            let choices = [("Processor", None), ("Venus GPU", Some(Backend::Venus)), ("Direct GPU", Some(Backend::DirectGpu))];
            let choices = choices.map(|(label, backend)| {
                let pick = draft(&sh2, move |d| {
                    d.render = backend;
                    if backend != Some(Backend::Venus) {
                        d.nvenc = false;
                        d.vrbus = false;
                        if d.vr_grant.is_none() {
                            d.openvr = None;
                        }
                    }
                });
                choice(label, now == backend, pick)
            });
            PopUp(&sh2, "container:graphics", "Graphics", choices.into());
        });
    });

    SectionTitle("Access".into());
    let (dr, sh) = (d.clone(), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let toggle = |change: fn(&mut ContainerEditorDraft)| draft(&sh, change);
        rows.switch("container:web", "Network", "", dr.web, toggle(|d| {
            d.web = !d.web;
            if !d.web {
                d.extra = None;
            }
        }));
        rows.switch("container:audio", "Sound", "", dr.audio, toggle(|d| d.audio = !d.audio));
        rows.switch("container:files", "Read the files of CranOS", "The container cannot change them.", dr.vfs_ro, toggle(|d| d.vfs_ro = !d.vfs_ro));
        rows.switch("container:grants", "Open files from the Files app", "", dr.allow_grants, toggle(|d| d.allow_grants = !d.allow_grants));
        let auto = dr.clipboard_policy == ClipboardPolicy::Auto;
        rows.switch("container:clipboard", "Read the clipboard without a question", "", auto, toggle(|d| {
            let auto = d.clipboard_policy == ClipboardPolicy::Auto;
            d.clipboard_policy = if auto { ClipboardPolicy::Manual } else { ClipboardPolicy::Auto };
        }));
        rows.switch("container:shared", "Share the session with other apps", "", dr.share_group.is_some(), toggle(|d| {
            d.share_group = if d.share_group.is_some() { None } else { Some("desktop".into()) };
        }));
        let why = if dr.share_group.is_some() || !dr.mounts.is_empty() {
            "CranOS cannot keep the programs of a shared session or with a folder yet."
        } else {
            "Off: CranOS never saves the memory of the program. Each start is new and takes longer."
        };
        rows.switch("container:keep-memory", "Keep programs after a close", why, dr.keep_memory, toggle(|d| {
            d.keep_memory = !d.keep_memory;
        }));
        if dr.render == Some(Backend::Venus) {
            rows.switch("container:nvenc", "Video encoder", "NVENC of the graphics card", dr.nvenc, toggle(|d| {
                d.nvenc = !d.nvenc;
                if !d.nvenc {
                    d.vrbus = false;
                    d.openvr = None;
                }
            }));
            rows.switch("container:vr", "Virtual reality headset", "", dr.vrbus, toggle(|d| {
                d.vrbus = !d.vrbus;
                if d.vrbus {
                    d.nvenc = true;
                    d.audio = true;
                    d.vr_grant = None;
                } else if d.vr_grant.is_none() {
                    d.openvr = None;
                }
            }));
        }
        if dr.vrbus || dr.vr_grant.is_some() {
            let (sh2, now) = (Rc::clone(&sh), dr.openvr);
            rows.row("OpenVR runtime", "", move || {
                let choices = [("None", None), ("OpenComposite", Some(OpenVrRuntime::OpenComposite)), ("SteamVR", Some(OpenVrRuntime::SteamVr))];
                let choices = choices.map(|(label, rt)| choice(label, now == rt, draft(&sh2, move |d| d.openvr = rt)));
                PopUp(&sh2, "container:openvr", "OpenVR runtime", choices.into());
            });
        }
    });

    SectionTitle(format_paren_count("Folders", d.mounts.len(), &join_u64(" of ", MAX_CONTAINER_MOUNTS as u64)));
    let (dr, sh, p_shares) = (d.clone(), Rc::clone(shared), Rc::clone(props));
    Group(move || {
        let rows = Rows::default();
        for (index, mount) in dr.mounts.iter().enumerate() {
            let (sh2, now) = (Rc::clone(&sh), mount.mode);
            rows.row(place_name(&mount.host_path), join3("The program sees it as Host/", &mount.alias, " in its home."), move || {
                let modes = [("Read only", MountMode::ReadOnly), ("Copy on write", MountMode::CopyOnWrite), ("Read and write", MountMode::ReadWrite)];
                let choices = modes.map(|(label, mode)| {
                    let pick = draft(&sh2, move |d| {
                        if let Some(mount) = d.mounts.get_mut(index) {
                            mount.mode = mode;
                        }
                    });
                    choice(label, now == mode, pick)
                });
                PopUp(&sh2, &join_u64("mount:mode:", index as u64), "Access", choices.into());
                let remove = draft(&sh2, move |d| {
                    if index < d.mounts.len() {
                        d.mounts.remove(index);
                    }
                });
                IconButton(join_u64("mount:remove:", index as u64), "Remove the folder".into(), Symbol::Trash, false, true, remove);
            });
        }
        if dr.mounts.is_empty() {
            rows.note("The container sees only its own home. Add a folder to share it.");
        }
        let taken = |share: &ContainerMount| dr.mounts.iter().any(|m| m.alias == share.alias || m.host_path == share.host_path);
        let free: Vec<_> = p_shares.storage.shares.iter().filter(|share| !taken(share)).cloned().collect();
        if dr.mounts.len() < MAX_CONTAINER_MOUNTS && !free.is_empty() {
            let sh2 = Rc::clone(&sh);
            rows.row("Add a folder", "", move || {
                let choices = free.iter().cloned().map(|share| {
                    let label = place_name(&share.host_path);
                    let add = draft(&sh2, move |d| {
                        if d.mounts.len() < MAX_CONTAINER_MOUNTS && !d.mounts.iter().any(|m| m.alias == share.alias) {
                            d.mounts.push(share.clone());
                        }
                    });
                    choice(label, false, add)
                });
                PopUp(&sh2, "mount:add", "Add a folder", choices.collect());
            });
        }
    });

    SectionTitle("Home".into());
    let (dr, sh, p_vols) = (d.clone(), Rc::clone(shared), Rc::clone(props));
    Group(move || {
        let (dr, sh, p_vols) = (dr.clone(), Rc::clone(&sh), Rc::clone(&p_vols));
        let rows = Rows::default();
        let home_plan = plan_ui_home_volumes(&crate::system_config::home_volume_candidates());
        let plan_for_row = home_plan.clone();
        let dr_row = dr.clone();
        rows.row("Files of the user", "A saved home keeps logins and documents after the container closes. CranOS prefers ext4 over NTFS.", move || {
            let set = |home: Option<Id>, dir: Option<String>| draft(&sh, move |d| {
                d.home = home;
                d.home_dir = dir.clone();
            });
            let mut choices = vec![choice("Temporary", dr_row.home.is_none() && dr_row.home_dir.is_none(), set(None, None))];
            let partitions = crate::storage_bridge::snapshot_status().partitions;
            for v in plan_for_row.ranked.iter().filter(|v| v.writable).take(6) {
                let mut dir = String::with_capacity(15 + v.vol.len() + dr_row.program.len());
                append_home_dir_path_into(&mut dir, &v.vol, &dr_row.program);
                let on = dr_row.home_dir.as_deref() == Some(dir.as_str());
                let numbered = numbered_name(&v.vol, &partitions);
                let fs_tag = home_fs_tag(v.fs);
                let mut label = String::with_capacity(12 + numbered.len() + fs_tag.len());
                append_saved_home_label_into(&mut label, &numbered, fs_tag);
                choices.push(choice(label, on, set(None, Some(dir))));
            }
            if let Some(dir) = &dr_row.home_dir
                && !choices.iter().any(|c| c.on)
            {
                let ro = volume_of_home_dir(dir)
                    .is_some_and(|vol| plan_for_row.is_read_only_vol(&vol));
                let place = place_name(dir);
                let mut label = String::with_capacity(24 + place.len());
                append_saved_as_label_into(&mut label, &place, ro);
                choices.push(choice(label, true, set(None, Some(dir.clone()))));
            }
            for v in p_vols.storage.volumes.iter().filter(|v| !v.duplicate) {
                if let Some(id) = Id::parse(&v.id_hex) {
                    let on = dr_row.home == Some(id) && dr_row.home_dir.is_none();
                    let mut label = String::with_capacity(v.short_name.len() + 20 + v.kind.len());
                    append_volume_choice_label_into(&mut label, &v.short_name, v.size_mib, v.kind);
                    choices.push(choice(label, on, set(Some(id), None)));
                }
            }
            PopUp(&sh, "container:home", "Home", choices);
        });
        let explain = dr
            .home_dir
            .as_deref()
            .and_then(|dir| home_plan.explain_home_dir(dir))
            .or_else(|| (!home_plan.has_writable_ext4).then(|| home_plan.fallback_notice.clone()).flatten())
            .or_else(|| home_plan.ntfs_notice.clone());
        if let Some(note) = explain {
            rows.note(note);
        }
    });
}

fn sound_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    title(SystemTab::Audio, || {});
    let set = |change: fn(&mut AudioConfig)| {
        let mut next = props.audio.cfg;
        change(&mut next);
        UiAction::SetAudioConfig(next)
    };
    SectionTitle("Output".into());
    let (p_out, sh) = (Rc::clone(props), Rc::clone(shared));
    let mute = set(|cfg| cfg.muted = !cfg.muted);
    let spk_mute = set(|cfg| cfg.speakers_muted = !cfg.speakers_muted);
    let vr_mute = set(|cfg| cfg.headset_muted = !cfg.headset_muted);
    Group(move || {
        let audio = &p_out.audio;
        let rows = Rows::default();
        let cfg = audio.cfg;
        let route = match (audio.speakers_active, audio.headset_active) {
            (true, true) => "Speakers and headset play now.",
            (true, false) => "The speakers play now.",
            (false, true) => "The headset plays now.",
            (false, false) => "Nothing plays now.",
        };
        let sh2 = Rc::clone(&sh);
        rows.row("Output device", route, move || {
            let sinks = [OutputSink::Auto, OutputSink::Speakers, OutputSink::Headset, OutputSink::Both].map(|sink| {
                let next = AudioConfig { output_sink: sink, muted: false, ..cfg };
                choice(sink.label(), cfg.output_sink == sink, act(&sh2, UiAction::SetAudioConfig(next)))
            });
            PopUp(&sh2, "sound:output", "Output device", sinks.into());
        });
        let level_row = |label: &'static str,
                         key: &'static str,
                         width: f32,
                         pct: u8,
                         update: fn(&mut AudioConfig, u8)| {
            let sh = Rc::clone(&sh);
            rows.row(label, "", move || {
                let sh2 = Rc::clone(&sh);
                Box(Modifier::empty().width(width), BoxSpec::default(), move || {
                    let sh3 = Rc::clone(&sh2);
                    Slider(key.into(), label.into(), f32::from(pct) / 100.0, true, move |value| {
                        let mut next = cfg;
                        update(&mut next, libm::roundf(value * 100.0) as u8);
                        act(&sh3, UiAction::SetAudioConfig(next))();
                    });
                });
                let mut pct_buf = [0u8; 8];
                hint(format_pct_space_stack(pct, &mut pct_buf));
            });
        };
        level_row("Output volume", "sound:volume", 240.0, cfg.volume_pct, |next, v| {
            next.volume_pct = v;
            next.muted = false;
        });
        rows.switch("sound:mute", "Mute", "", cfg.muted, act(&sh, mute.clone()));
        level_row(
            "Speakers level",
            "sound:speakers_volume",
            200.0,
            cfg.speakers_volume_pct,
            |next, v| {
                next.speakers_volume_pct = v;
                next.speakers_muted = false;
            },
        );
        rows.switch("sound:speakers_mute", "Mute speakers", "", cfg.speakers_muted, act(&sh, spk_mute.clone()));
        level_row(
            "Headset level",
            "sound:headset_volume",
            200.0,
            cfg.headset_volume_pct,
            |next, v| {
                next.headset_volume_pct = v;
                next.headset_muted = false;
            },
        );
        rows.switch("sound:headset_mute", "Mute headset", "", cfg.headset_muted, act(&sh, vr_mute.clone()));
        let sh2 = Rc::clone(&sh);
        rows.row("Test sound", "", move || button(&sh2, "sound:test", "Play", ButtonKind::Normal, UiAction::PlayAudioTestChime));
    });

    SectionTitle("Input".into());
    let (cfg, sh) = (props.audio.cfg, Rc::clone(shared));
    let microphone = set(|cfg| cfg.mic_enabled = !cfg.mic_enabled);
    Group(move || {
        let rows = Rows::default();
        rows.switch("sound:microphone", "Microphone", "", cfg.mic_enabled, act(&sh, microphone.clone()));
        let sh2 = Rc::clone(&sh);
        rows.row("Input device", "", move || {
            let sources = [MicSource::Auto, MicSource::Headset, MicSource::Off].map(|source| {
                let enabled = cfg.mic_enabled || source != MicSource::Off;
                let next = AudioConfig { mic_source: source, mic_enabled: enabled, ..cfg };
                choice(source.label(), cfg.mic_source == source, act(&sh2, UiAction::SetAudioConfig(next)))
            });
            PopUp(&sh2, "sound:input", "Input device", sources.into());
        });
    });

    SectionTitle(format_paren_count("Programs with Sound", props.audio.active_streams.len(), ""));
    let p_streams = Rc::clone(props);
    Group(move || {
        let audio = &p_streams.audio;
        let rows = Rows::default();
        if audio.active_streams.is_empty() {
            rows.note("No program plays sound.");
        }
        for s in &audio.active_streams {
            let state = if s.muted {
                String::from("Muted")
            } else {
                let mut pct = String::with_capacity(8);
                write_percent_into(&mut pct, u64::from(s.gain_pct));
                pct
            };
            let mut title = String::with_capacity(s.kind.len() + 22);
            title.push_str(s.kind);
            title.push(' ');
            push_u64_dec(&mut title, s.id);
            let mut wait = String::with_capacity(24);
            append_u64_suffix_into(&mut wait, s.queued_frames as u64, " frames wait");
            rows.row(title, wait, move || hint(&state));
        }
    });

    SectionTitle("Hardware".into());
    let p_hw = Rc::clone(props);
    Group(move || {
        let audio = &p_hw.audio;
        let rows = Rows::default();
        rows.value("Speakers", if audio.hda_ready { audio.hda_summary.as_str() } else { "No sound card was found" });
        rows.value("CranVR headset", if audio.headset_connected { "Connected" } else { "Not connected" });
        let mut peaks = String::with_capacity(28);
        append_audio_peak_level_into(&mut peaks, audio.out_peak_pct, audio.mic_peak_pct);
        rows.value("Peak level", peaks);
        let mut buf_line = String::with_capacity(40);
        append_audio_input_buffer_into(&mut buf_line, audio.mic_packets, audio.mic_buffered_bytes);
        rows.value("Input buffer", buf_line);
        rows.value("Gaps in the output", join_u64("", audio.underruns));
    });
}

fn network_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Network, move || button(&sh, "network:dhcp", "Renew Address", ButtonKind::Normal, UiAction::NetworkDhcpRefresh));
    let p_if = Rc::clone(props);
    Group(move || {
        let rows = Rows::default();
        if p_if.interfaces.is_empty() {
            rows.note("No network adapter was found.");
        }
        for iface in &p_if.interfaces {
            let p = palette();
            let (state, color) = if iface.link_up { ("Connected", p.green) } else { ("Not connected", p.gray) };
            let mut detail = String::with_capacity(iface.ip.len() + iface.gw.len() + iface.driver.len() + iface.mac.len() + 44);
            append_iface_detail_into(&mut detail, &iface.ip, &iface.gw, iface.speed_mbps, &iface.driver, &iface.mac);
            let mut name = String::with_capacity(iface.kind.len() + iface.name.len() + 3);
            append_iface_title_into(&mut name, iface.kind, &iface.name);
            rows.row(name, detail, move || Badge(state.into(), color));
        }
    });

    SectionTitle("Wi-Fi".into());
    if props.wifi_info.airgap_blocked || !props.wifi_info.available {
        let airgap = props.wifi_info.airgap_blocked;
        let reason = if airgap {
            String::from("The air gap is on, so CranOS does not use the wireless adapter.")
        } else {
            props.wifi_info.last_error.clone().unwrap_or_else(|| "No supported Intel AX200 adapter was found.".into())
        };
        Group(move || {
            let color = if airgap { palette().orange } else { palette().gray };
            Rows::default().row("Wi-Fi is not available", reason.clone(), move || Badge("Off".into(), color));
        });
        return;
    }
    wifi_state(props, shared);
    wifi_join(props, shared);
    wifi_networks(props, shared);
}

fn wifi_state(props: &Rc<SystemViewProps>, shared: &Shared) {
    let notice = props.wifi_ui.notice.display_text(props.wifi_info.as_live_status());
    let (p_st, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let info = &p_st.wifi_info;
        let rows = Rows::default();
        let (name, detail) = match info.ssid.as_deref() {
            Some(ssid) if info.data_port_open => {
                let sec = info.security.unwrap_or("unknown");
                let mut d = String::with_capacity(38 + sec.len());
                append_wifi_connected_detail_into(&mut d, info.channel, info.freq_mhz, info.rssi_dbm, sec);
                (String::from(ssid), d)
            }
            Some(ssid) => (join2("Joining ", ssid), join2("State: ", info.state)),
            None => ("Not connected".into(), join2("State: ", info.state)),
        };
        let (sh, online, busy) = (Rc::clone(&sh), info.data_port_open, info.state != "idle");
        rows.row(name, detail, move || {
            if online {
                Badge("Connected".into(), palette().green);
            }
            if busy {
                button(&sh, "wifi:disconnect", "Disconnect", ButtonKind::Normal, UiAction::WifiDisconnect);
            }
        });
        if let Some(error) = &info.last_error {
            rows.note(join2("Last message: ", error));
        }
        if let Some(notice) = &notice {
            rows.note(notice.clone());
        }
        let mut stats_line = String::with_capacity(108 + info.fw_version.len());
        append_wifi_counters_line_into(
            &mut stats_line,
            &WifiCountersView {
                mac: info.mac,
                fw_version: &info.fw_version,
                tx_packets: info.tx_packets,
                rx_packets: info.rx_packets,
                tx_errors: info.tx_errors,
                rx_ccmp_errors: info.rx_ccmp_errors,
                rx_replays: info.rx_replays,
            },
        );
        rows.note(stats_line);
    });
}

/// Form for a network. The snapshot holds the length of the password only.
fn wifi_join(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Join a Network".into());
    let (p_form, sh) = (Rc::clone(props), Rc::clone(shared));
    let [name, password] = [InputTarget::WifiSsid, InputTarget::WifiPassphrase].map(|field| props.cursor_in(field));
    Group(move || {
        let form = &p_form.wifi_ui;
        let rows = Rows::default();
        let (sh2, p_ssid) = (Rc::clone(&sh), Rc::clone(&p_form));
        rows.row("Network name", "", move || {
            let focus = type_into(&sh2, InputTarget::WifiSsid);
            TextField("wifi:ssid".into(), None, p_ssid.wifi_ui.ssid_input.clone(), "Name".into(), name, Modifier::empty().width(260.0), focus);
        });
        if !form.open_network {
            let (sh2, dots) = (Rc::clone(&sh), format_bullets(form.passphrase_len));
            rows.row("Password", "", move || {
                let focus = type_into(&sh2, InputTarget::WifiPassphrase);
                TextField("wifi:password".into(), None, dots.clone(), "Password".into(), password, Modifier::empty().width(260.0), focus);
            });
        }
        rows.switch("wifi:open", "Network without a password", "", form.open_network, edit(&sh, |s| {
            s.wifi.open_network = !s.wifi.open_network;
            s.wifi.clear_passphrase();
            if s.wifi.open_network && s.desktop.active_input == InputTarget::WifiPassphrase {
                s.desktop.active_input = InputTarget::WifiSsid;
            }
        }));
        rows.switch("wifi:save", "Remember this network", "CranOS keeps the password in its private store.", form.save_profile, edit(&sh, |s| {
            s.wifi.save_profile = !s.wifi.save_profile;
            if !s.wifi.save_profile {
                s.wifi.auto_connect = false;
            }
        }));
        if form.save_profile {
            rows.switch("wifi:auto", "Join this network automatically", "", form.auto_connect, edit(&sh, |s| {
                s.wifi.auto_connect = !s.wifi.auto_connect;
            }));
        }
        let sh2 = Rc::clone(&sh);
        rows.row("", "", move || button(&sh2, "wifi:connect", "Join", ButtonKind::Primary, UiAction::WifiConnect));
    });
}

fn wifi_networks(props: &Rc<SystemViewProps>, shared: &Shared) {
    if !props.wifi_saved.is_empty() {
        SectionTitle("Known Networks".into());
        let (p_saved, sh) = (Rc::clone(props), Rc::clone(shared));
        Group(move || {
            let rows = Rows::default();
            for profile in &p_saved.wifi_saved {
                let detail = if profile.auto_connect { join2(profile.security, ", joins automatically") } else { String::from(profile.security) };
                let (sh, ssid) = (Rc::clone(&sh), profile.ssid.clone());
                rows.row(profile.ssid.clone(), detail, move || {
                    button(&sh, join2("wifi:forget:", &ssid), "Forget", ButtonKind::Destructive, UiAction::WifiForget(ssid.clone()));
                    button(&sh, join2("wifi:join:", &ssid), "Join", ButtonKind::Normal, UiAction::WifiConnectSaved(ssid.clone()));
                });
            }
        });
    }
    SectionTitle(format_paren_count("Other Networks", props.wifi_scans.len(), ""));
    let (p_scans, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let sh2 = Rc::clone(&sh);
        rows.row("Search for networks", "", move || button(&sh2, "wifi:scan", "Search", ButtonKind::Normal, UiAction::WifiScan));
        for entry in &p_scans.wifi_scans {
            let name = if entry.ssid.is_empty() { "Hidden network".into() } else { entry.ssid.clone() };
            let mut detail = String::with_capacity(36 + entry.security.len());
            append_wifi_scan_detail_into(&mut detail, entry.channel, entry.freq_mhz, entry.rssi_dbm, entry.security);
            let (ssid, open) = (entry.ssid.clone(), entry.security == "open");
            let joinable = entry.joinable && !entry.ssid.is_empty();
            let sh = Rc::clone(&sh);
            rows.row(name, detail, move || {
                let ssid = ssid.clone();
                let pick = edit(&sh, move |s| {
                    s.wifi.ssid_input = ssid.clone();
                    s.wifi.clear_passphrase();
                    s.wifi.open_network = open;
                    s.desktop.active_input = if open { InputTarget::WifiSsid } else { InputTarget::WifiPassphrase };
                });
                PushButton(String::new(), "Choose".into(), ButtonKind::Normal, joinable, pick);
            });
        }
    });
}

fn installer_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    title(SystemTab::Installer, || {});
    let (p_q, sh) = (Rc::clone(props), Rc::clone(shared));
    let focused = props.cursor_in(InputTarget::InstallerQuery);
    let searching = props.installer.searching;
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let focus = type_into(&sh, InputTarget::InstallerQuery);
            let field = Modifier::empty().weight(1.0);
            TextField("installer:query".into(), Some(Symbol::Search), p_q.installer_query.clone(), "Search Arch packages and the AUR".into(), focused, field, focus);
            let label = if searching { "Searching" } else { "Search" };
            PushButton("installer:search".into(), label.into(), ButtonKind::Primary, !searching, act(&sh, UiAction::InstallerSearch));
        },
    );
    let sh = Rc::clone(shared);
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(0.0, space::XS),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            hint("Examples");
            let names = ["keepassxc", "firefox", "vlc", "gimp", "obsidian"];
            for name in names.into_iter().take(if is_narrow() { 3 } else { 5 }) {
                let search = edit(&sh, move |s| {
                    s.installer_query = name.into();
                    s.actions.push(UiAction::InstallerSearch);
                });
                PushButton(join2("installer:example:", name), name.into(), ButtonKind::Normal, true, search);
            }
        },
    );
    let state = &props.installer;
    if let Some(notice) = &state.builder_notice {
        let (notice, sh, caps) = (notice.clone(), Rc::clone(shared), state.builder_caps.clone());
        Group(move || {
            let (looks, sh) = (caps.presence == BuilderPresence::Unknown, Rc::clone(&sh));
            let help = if looks { "" } else { "Copy the file to a disk of this computer. Then press Check Again." };
            Rows::default().row(notice.clone(), help, move || {
                button(&sh, "installer:rescan", "Check Again", ButtonKind::Normal, UiAction::InstallerRescan);
            });
            if !looks {
                let file = caps.file_note();
                Details("installer:details".into(), move || Note(file.clone(), palette().label_secondary));
            }
        });
    }
    if let Some(active) = &state.active_install {
        let (active, sh) = (active.clone(), Rc::clone(shared));
        Group(move || {
            let rows = Rows::default();
            let cancel_label = match active.stage {
                cranos_runtime::installer::InstallStage::Publishing => "Finishing",
                cranos_runtime::installer::InstallStage::Cancelling => "Cancelling",
                _ => "Cancel",
            };
            let job_id = active.job_id;
            let can_cancel = active.can_cancel;
            let sh2 = Rc::clone(&sh);
            rows.row("Installing", &active.description, move || {
                PushButton(
                    "installer:cancel".into(),
                    cancel_label.into(),
                    ButtonKind::Normal,
                    can_cancel,
                    act(&sh2, UiAction::InstallerCancel(job_id)),
                );
            });
        });
    } else if !state.status.is_empty() {
        Note(install_notice(&state.status), palette().label);
        // The person can do something about it, so the reason is one click away.
        if state.status.contains("without the GPU") {
            Details("installer:cause".into(), || Note(NO_DRIVER.into(), palette().label_secondary));
        }
    }
    // The page shows two kinds of errors in one place. Those of a search name the list of packages.
    let (search, install) = match &state.error {
        Some(error) if error.starts_with("Arch API") || error.starts_with("AUR API") => (Some(error), None),
        other => (None, other.as_ref()),
    };
    if let Some(error) = install {
        let (failure, cause) = (InstallFailure::new(error), error.clone());
        Group(move || {
            Rows::default().row(failure.text, failure.help, || {});
            let cause = cause.clone();
            Details("installer:cause".into(), move || Note(cause.clone(), palette().label_secondary));
        });
    }
    if let Some(error) = search {
        let (failure, sh) = (NetFailure::new(error), Rc::clone(shared));
        let text = if state.results.is_empty() { failure.text } else { "One of the two package lists did not answer. Some packages are missing here." };
        Group(move || {
            Rows::default().row(text, "", || {});
            NetworkHelp(&sh, "installer:search", &failure);
        });
    }
    if let Some(name) = &state.selected_pkg {
        package_details(name, state, shared);
    }
    if state.results.is_empty() {
        return;
    }
    let first = state.query.is_empty();
    SectionTitle(if first { "Suggestions".into() } else { format_paren_count("Results", state.results.len(), "") });
    let (state, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        for hit in state.results.iter().take(24) {
            let selected = state.selected_pkg.as_deref() == Some(hit.name.as_str());
            let (sh, hit) = (Rc::clone(&sh), hit.clone());
            rows.next();
            PackageRow(hit.name.clone(), hit.version.clone(), hit.description.clone(), hit.source == PackageSource::Aur, selected, move || {
                act(&sh, UiAction::InstallerSelect(hit.name.clone(), hit.source))();
            });
        }
    });
}

/// Behind "Details" of an install without the graphics card.
const NO_DRIVER: &str = "The file pkgbuilder.img has no driver for the graphics card.";

/// Icon, name and description of a package with a button that selects it.
#[composable]
fn PackageRow(name: String, version: String, description: String, aur: bool, selected: bool, on_select: impl Fn() + 'static) {
    let on_select = Rc::new(on_select);
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(0.0, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let p = palette();
            AppIconView(AppIcon::Letter(name.clone()), 36.0, String::new());
            let (title, version, description) = (name.clone(), version.clone(), description.clone());
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    let (title, version) = (title.clone(), version.clone());
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            Text(title.clone(), Modifier::empty(), strong(p.label, size::BODY));
                            Text(version.clone(), Modifier::empty(), text(p.label_secondary, size::CAPTION));
                            Badge(if aur { "AUR" } else { "Arch" }.into(), if aur { p.orange } else { p.blue });
                        },
                    );
                    if !description.is_empty() {
                        Text(description.clone(), Modifier::empty(), text(p.label_secondary, size::CAPTION));
                    }
                },
            );
            let select = Rc::clone(&on_select);
            let label = if selected { "Selected" } else { "Get" };
            PushButton(join2("installer:get:", &name), label.into(), ButtonKind::Normal, !selected, move || select());
        },
    );
}

/// Target, options and the install button of the selected package.
fn package_details(name: &str, state: &Rc<InstallerSnapshot>, shared: &Shared) {
    SectionTitle(join2("Install ", name));
    let (state, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        // The installer can only add to an image that it built.
        let mut profiles = crate::app_registry::snapshot().0;
        profiles.retain(|p| cranos_runtime::linux_app::is_package_image(&p.image));
        let joined = state.target_container.as_ref().and_then(|id| profiles.iter().find(|p| p.id == *id)).cloned();
        let rows = Rows::default();
        let (sh2, now) = (Rc::clone(&sh), state.target_container.clone());
        let profiles_row = Rc::new(profiles.clone());
        rows.row("Container", "", move || {
            let set = |id| act(&sh2, UiAction::InstallerSetTargetContainer(id));
            let mut choices = vec![choice("New container", now.is_none(), set(None))];
            for profile in profiles_row.iter() {
                let on = now.as_deref() == Some(profile.id.as_str());
                choices.push(choice(profile.label.clone(), on, set(Some(profile.id.clone()))));
            }
            PopUp(&sh2, "installer:target", "Container", choices);
        });
        if let Some(target) = &joined {
            rows.note(crate::app_installer::target_note(target, &profiles));
        } else {
            let options = [
                ("web", "Network", "", state.web),
                ("gpu", "Graphics card", "", state.gpu),
                ("audio", "Sound", "", state.audio),
                ("home", "Saved home", "Logins and documents stay after the app closes.", state.persistent_home),
                ("clipboard", "Read the clipboard without a question", "", state.auto_clipboard),
            ];
            for (key, name, detail, on) in options {
                rows.switch(&join2("installer:option:", key), name, detail, on, act(&sh, UiAction::InstallerToggleOption(key)));
            }
        }
        if (state.persistent_home || joined.is_none())
            && let Some(notice) = &state.home_notice
            && state.install_block_reason.as_deref() != Some(notice.as_str())
        {
            rows.note(notice.clone());
        }
        if let Some(reason) = &state.install_block_reason {
            rows.note(reason.clone());
        }
        let (sh2, busy, joins, blocked) = (
            Rc::clone(&sh),
            state.installing.is_some(),
            joined.is_some(),
            state.install_block_reason.is_some(),
        );
        if let Some(target) = joined.as_ref().filter(|_| state.asks_target && !busy) {
            let package = state.selected_pkg.as_deref().unwrap_or_default();
            rows.note(crate::app_installer::target_question(package, target));
            let into = join2("Install Into ", &target.label);
            rows.row("", "", move || {
                let install = act(&sh2, UiAction::InstallerInstall { confirmed: true });
                PushButton("installer:into".into(), into.clone(), ButtonKind::Normal, !blocked, install);
                let new = act(&sh2, UiAction::InstallerSetTargetContainer(None));
                PushButton("installer:new".into(), "Use a New Container".into(), ButtonKind::Primary, true, new);
            });
            return;
        }
        rows.row("", "", move || {
            let label = match (busy, joins) {
                (true, _) => "Installing",
                (false, true) => "Install Into Container",
                (false, false) => "Install",
            };
            PushButton(
                "installer:install".into(),
                label.into(),
                ButtonKind::Primary,
                !busy && !blocked,
                act(&sh2, UiAction::InstallerInstall { confirmed: false }),
            );
        });
    });
}

fn displays_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Displays, move || {
        button(&sh, "displays:vr", "Open CranVR", ButtonKind::Normal, UiAction::WinOpen(AppId::CranVr));
        button(&sh, "displays:refresh", "Detect Displays", ButtonKind::Normal, UiAction::RefreshDisplays);
    });
    let (width, height) = crate::fb::screen_dims();
    let mut main_dims = String::with_capacity(24);
    append_screen_dims_into(&mut main_dims, width, height);
    Group(move || {
        Rows::default().row("Main display", main_dims.clone(), || {
            Badge("In use".into(), palette().green);
        });
    });
    SectionTitle("Outputs of the Graphics Card".into());
    let (p_out, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let Some(outputs) = &p_out.display_outputs else {
            rows.note("The graphics service does not run. Open an app with GPU graphics or CranVR, then detect the displays again.");
            return;
        };
        if outputs.items.is_empty() {
            rows.note("The graphics service found no output.");
        }
        for output in &outputs.items {
            output_rows(&rows, output, p_out.cfg.display_pref(&output.name()), &sh);
        }
    });
    SectionTitle("Virtual Displays".into());
    let (displays, connected) = (Rc::clone(&props.virtual_displays), props.vr_connected);
    Group(move || {
        let rows = Rows::default();
        if displays.is_empty() {
            rows.note(if connected {
                "The headset is connected and shows no virtual desktop."
            } else {
                "No virtual display is active. CranVR pairs a headset and opens one."
            });
        }
        for d in displays.iter() {
            let mut mode = String::with_capacity(32);
            write_display_mode_into(&mut mode, d.width, d.height, d.fps, None, false);
            rows.row(d.label.clone(), d.transport.clone(), move || hint(&mode));
        }
    });
}

/// State, resolution and place of one output.
fn output_rows(rows: &Rows, output: &Connector, saved: Option<&DisplayOutputPref>, shared: &Shared) {
    let name = output.name();
    let p = palette();
    let (state, color) = match output.connected {
        Some(true) => ("Connected", p.green),
        Some(false) => ("Not connected", p.gray),
        None => ("Unknown", p.orange),
    };
    let best = output.current.as_ref().or(output.preferred_mode());
    let detail = match best {
        Some(m) => {
            let mut s = String::with_capacity(40);
            write_display_mode_into(&mut s, m.width, m.height, m.hz_rounded(), Some(output.mode_count as usize), false);
            s
        }
        None => {
            let mut s = String::with_capacity(16);
            append_u64_suffix_into(&mut s, u64::from(output.mode_count), " modes");
            s
        }
    };
    let layout = saved.map_or(DisplayLayout::Mirror, |s| s.layout);
    // The present mode comes first, then the saved mode, then the mode that the display prefers.
    let mode = |m: &Mode| (m.width, m.height, m.millihz);
    let now = output
        .current
        .as_ref()
        .map(mode)
        .or(saved.map(|s| (s.width, s.height, s.millihz)))
        .or(output.preferred_mode().map(mode))
        .unwrap_or((1920, 1080, 60_000));
    let ready = output.connected == Some(true) && !output.modes.is_empty();
    let modes: Vec<Mode> = output.modes.iter().cloned().collect();
    let sh = Rc::clone(shared);
    rows.row(name.clone(), detail, move || {
        Badge(state.into(), color);
        if !ready {
            return;
        }
        let set = |(width, height, millihz), layout| UiAction::ApplyDisplayMode {
            name: name.clone(),
            enabled: layout != DisplayLayout::Off,
            width,
            height,
            millihz,
            layout,
        };
        let choices = modes.iter().map(|m| {
            let mut label = String::with_capacity(32);
            write_display_mode_into(&mut label, m.width, m.height, m.hz_rounded(), None, m.is_preferred());
            let on = (m.width, m.height, m.hz_rounded()) == (now.0, now.1, (now.2 + 500) / 1000);
            let UiAction::ApplyDisplayMode { name, width, height, millihz, .. } = set(mode(m), layout) else {
                unreachable!("`set` makes this action")
            };
            choice(label, on, act(&sh, UiAction::ApplyDisplayMode { name, enabled: true, width, height, millihz, layout }))
        });
        PopUp(&sh, &join2("display:mode:", &name), "Resolution", choices.collect());
        if !name.starts_with("eDP-") {
            let layouts = [DisplayLayout::Mirror, DisplayLayout::ExtendRight, DisplayLayout::ExtendLeft, DisplayLayout::Off];
            let choices = layouts.map(|l| choice(l.label(), layout == l, act(&sh, set(now, l))));
            PopUp(&sh, &join2("display:layout:", &name), "Arrangement", choices.into());
        }
    });
}

fn snapshot_store_row(rows: &Rows) {
    use cranos_runtime::snapshot_store_init::StoreInitPhase;
    let phase = crate::vm_snapshot_store::create::phase();
    let detail = phase.detail();
    match phase {
        StoreInitPhase::Idle => rows.value("Saved program memory", detail),
        StoreInitPhase::Creating { paused: true, .. } => {
            rows.row("Saved program memory", detail, || Badge("Paused".into(), palette().orange));
        }
        StoreInitPhase::Creating { paused: false, .. } => {
            rows.row("Saved program memory", detail, || Badge("Preparing".into(), palette().accent));
        }
        StoreInitPhase::Ready { .. } => {
            rows.row("Saved program memory", detail, || Badge("Ready".into(), palette().green));
        }
        StoreInitPhase::Unavailable { .. } => {
            rows.row("Saved program memory", detail, || Badge("Not saved".into(), palette().orange));
        }
    }
}

fn diagnostics_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let (sh, has_model) = (Rc::clone(shared), props.has_model);
    title(SystemTab::Triage, move || {
        if has_model {
            button(&sh, "diagnostics:ask", "Ask the AI Model", ButtonKind::Normal, UiAction::DiagnoseTriageWithLlm);
        }
        button(&sh, "diagnostics:refresh", "Check Again", ButtonKind::Normal, UiAction::RefreshTriage);
    });
    let (p_mem, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let (runs, sh) = (p_mem.memory.runs, Rc::clone(&sh));
        rows.row(p_mem.memory.line(), p_mem.memory.detail(), move || {
            if !runs {
                button(&sh, "diagnostics:memory", "Check Memory Again", ButtonKind::Normal, UiAction::CheckMemory);
            }
        });
        snapshot_store_row(&rows);
    });
    let p_rep = Rc::clone(props);
    let checking = crate::triage_look::is_running();
    Group(move || {
        let p = palette();
        let rows = Rows::default();
        if p_rep.report.is_empty() || checking {
            rows.note("The check of the hardware runs.");
        }
        for part in health::parts(&p_rep.report) {
            let (word, color) = match part.state {
                health::State::Good => ("Good", p.green),
                health::State::Warning => ("Warning", p.orange),
                health::State::Problem => ("Problem", p.red),
            };
            rows.row(part.name, part.text, move || Badge(word.into(), color));
        }
    });
    let p_det = Rc::clone(props);
    Details("diagnostics:details".into(), move || {
        computer(&p_det.sys);
        let p_lines = Rc::clone(&p_det);
        Group(move || {
            for line in p_lines.report.lines().filter(|line| !line.trim().is_empty()) {
                ReportLine(line.into());
            }
        });
    });
}

/// Facts about the computer for a technician.
fn computer(sys: &SystemSummary) {
    let present = crate::fb::ui_present_stats();
    let mut drawing = String::with_capacity(112);
    write_drawing_stats_into(
        &mut drawing,
        present.mode,
        present.last_us,
        present.avg_us,
        present.gpu_blits,
        present.cpu_blits,
        present.total_bytes,
    );
    let mut proc_line = String::with_capacity(sys.cpu_brand.len() + sys.simd_label.len() + 36);
    append_cpu_triage_into(&mut proc_line, &sys.cpu_brand, sys.logical_cores, sys.physical_cores, &sys.simd_label);
    let mut handoff = String::with_capacity(24);
    append_u64_suffix_into(&mut handoff, sys.barrier_ns, " ns");
    let mut mem_line = String::with_capacity(56);
    append_mem_triage_into(&mut mem_line, sys.ram_mib, sys.huge_pages_1g, sys.arena_mib);
    let mut boot_line = String::with_capacity(24);
    append_u64_suffix_into(&mut boot_line, sys.boot_ms, " ms");
    let facts = [
        ("Processor", proc_line),
        ("Core handoff", handoff),
        ("Memory", mem_line),
        ("Storage", sys.storage_summary.clone()),
        ("Display", sys.gop_res.clone()),
        ("Drawing", drawing),
        ("Input", sys.input_summary.clone()),
        ("Network", sys.net_summary.clone()),
        ("Sound", sys.audio_summary.clone()),
        ("Start", boot_line),
    ];
    Group(move || {
        let rows = Rows::default();
        for (name, value) in &facts {
            rows.row(*name, value.clone(), || {});
        }
    });
}

/// Line of the hardware report. A mark at its start gives its color.
#[composable]
fn ReportLine(line: String) {
    let p = palette();
    let body = line.trim_start();
    let mark = report_line_mark(&line).map(|(kind, name, offset)| {
        let color = match kind {
            ReportMarkKind::Problem => p.red,
            ReportMarkKind::Warning => p.orange,
            ReportMarkKind::Good => p.green,
        };
        (name, color, offset)
    });
    let heading = body.ends_with(':') && !line.starts_with(' ');
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(0.0, if heading || mark.is_some() { space::XS } else { 1.0 }),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || match mark {
            Some((name, color, offset)) => {
                Badge(String::from(name), color);
                Text(String::from(&line[offset..]), Modifier::empty().weight(1.0), text(p.label, size::BODY));
            }
            None => {
                let style = if heading { strong(p.label, size::BODY) } else { text(p.label_secondary, size::CAPTION) };
                Text(line.clone(), Modifier::empty(), style);
            }
        },
    );
}
