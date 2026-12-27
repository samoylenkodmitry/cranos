use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::dock::{DockItems, MAX_DOCK_ITEMS, catalog_index};
use cranos_runtime::intent::{IntentTarget, IntentVerb, MediaType};
use cranos_runtime::linux_app;
use cranos_runtime::system_config::{
    BootApp, BuiltinBootApp, LaunchPersistence, MAGIC, SystemConfig, container_key,
};

fn linux(key: &str) -> BootApp {
    BootApp::Container(key.into())
}

fn builtin(app: BuiltinBootApp) -> BootApp {
    BootApp::Builtin(app)
}

fn body(cfg: &SystemConfig) -> String {
    String::from_utf8(cfg.encode().unwrap()[12..].to_vec()).unwrap()
}

fn read(text: &str) -> SystemConfig {
    let mut file = MAGIC.to_vec();
    file.extend_from_slice(&crc32_ieee(text.as_bytes()).to_le_bytes());
    file.extend_from_slice(text.as_bytes());
    SystemConfig::decode(&file).unwrap()
}

fn dock(cfg: &SystemConfig) -> Vec<String> {
    cfg.dock
        .programs()
        .iter()
        .map(|app| app.encode().unwrap())
        .collect()
}

const FIRST: [&str; 4] = [
    "builtin:files",
    "builtin:chat",
    "builtin:installer",
    "builtin:triage",
];
const EARLIER: [&str; 3] = ["builtin:files", "builtin:chat", "builtin:models"];

#[test]
fn an_old_file_keeps_its_dock_and_a_new_computer_gets_the_first_one() {
    let mut old = read("vr.fps=90\n");
    assert_eq!(dock(&old), EARLIER);
    // An older system does not know the line, so an unchanged dock writes none.
    assert!(!body(&old).contains("dock"));

    let new = SystemConfig::default();
    assert_eq!(dock(&new), FIRST);
    assert_eq!(dock(&read(&body(&new))), FIRST);

    // The person can bring the old dock to the order of the new one, and back.
    for app in EARLIER {
        old.dock.keep(&BootApp::parse(app).unwrap(), false).unwrap();
    }
    for app in FIRST {
        old.dock.keep(&BootApp::parse(app).unwrap(), true).unwrap();
    }
    assert_eq!(
        (dock(&old), dock(&read(&body(&old)))),
        (
            FIRST.map(String::from).to_vec(),
            FIRST.map(String::from).to_vec()
        )
    );
}

#[test]
fn the_dock_comes_back_from_the_file() {
    let mut cfg = SystemConfig::default();
    cfg.dock.keep(&linux("arch/usr/bin/gimp"), true).unwrap();
    cfg.dock
        .keep(&builtin(BuiltinBootApp::Chat), false)
        .unwrap();
    let order = [
        "builtin:files",
        "builtin:installer",
        "builtin:triage",
        "container:arch/usr/bin/gimp",
    ];
    assert_eq!(dock(&cfg), order);
    assert_eq!(dock(&read(&body(&cfg))), order);

    // A person can remove every program. The usual ones do not come back.
    for app in cfg.dock.programs() {
        cfg.dock.keep(&app, false).unwrap();
    }
    assert_eq!(dock(&read(&body(&cfg))), [""; 0]);

    for app in FIRST {
        cfg.dock.keep(&BootApp::parse(app).unwrap(), true).unwrap();
    }
    assert_eq!(cfg, SystemConfig::default());
}

#[test]
fn an_entry_of_a_later_version_stays_and_breaks_nothing() {
    let text = "dock.items=builtin:weather, builtin:files,,folder:/home?a=b,builtin:files,container:bad key,builtin:chat\n";
    let mut cfg = read(text);
    assert_eq!(dock(&cfg), ["builtin:files", "builtin:chat"]);

    cfg.dock
        .keep(&builtin(BuiltinBootApp::Files), false)
        .unwrap();
    let saved = body(&cfg);
    let line = saved
        .lines()
        .find(|line| line.starts_with("dock."))
        .unwrap();
    assert_eq!(
        line,
        "dock.items=builtin:weather,folder:/home?a=b,container:bad key,builtin:chat"
    );
}

#[test]
fn a_program_stays_in_the_dock_once() {
    let mut items = DockItems::default();
    let files = builtin(BuiltinBootApp::Files);
    let before = items.clone();
    items.keep(&files, true).unwrap();
    items.keep(&linux("a/b"), false).unwrap();
    assert_eq!(items, before);

    for n in FIRST.len()..MAX_DOCK_ITEMS {
        items.keep(&linux(&format!("arch/{n}")), true).unwrap();
    }
    assert!(items.keep(&linux("arch/last"), true).is_err());
    // A program that is there already needs no place.
    items.keep(&files, true).unwrap();
    assert!(!items.contains(&linux("arch/last")));
}

#[test]
fn a_program_takes_the_place_of_another_one() {
    let order = |app: &str, onto: &str| {
        let mut items = DockItems::parse("builtin:files,folder:/later,builtin:chat,builtin:models");
        items.move_to(
            &BootApp::parse(app).unwrap(),
            &BootApp::parse(onto).unwrap(),
        );
        items
            .programs()
            .iter()
            .map(|app| app.encode().unwrap())
            .collect::<Vec<_>>()
    };
    let [files, chat, models] = EARLIER;
    assert_eq!(order(files, models), [chat, models, files]);
    assert_eq!(order(files, chat), [chat, files, models]);
    assert_eq!(order(models, files), [models, files, chat]);
    assert_eq!(order(chat, chat), EARLIER);
    assert_eq!(order(chat, "container:a/b"), EARLIER);
    assert_eq!(order("container:a/b", chat), EARLIER);
}

#[test]
fn a_program_with_another_gpu_setting_keeps_its_choices() {
    let mut entries = linux_app::parse(b"arch gimp Image Editor\n").unwrap();
    let old = container_key(&entries[0]);
    let mut cfg = SystemConfig {
        dock: DockItems::parse(&format!("builtin:files,container:{old},builtin:chat")),
        ..SystemConfig::default()
    };
    cfg.set_boot_on_start(linux(&old), true).unwrap();
    cfg.set_container_persistence(&old, LaunchPersistence::Temporary)
        .unwrap();
    let png = MediaType::parse_mime("image/png").unwrap();
    cfg.set_intent_binding(
        png,
        IntentVerb::View,
        IntentTarget::Container { key: old.clone() },
    )
    .unwrap();
    assert_eq!(catalog_index(&entries, &old), Some(0));

    entries[0].render = Some(cranos_runtime::render::Backend::Venus);
    let new = container_key(&entries[0]);
    assert_ne!(old, new);
    cfg.rename_container(&old, &new).unwrap();
    assert_eq!(
        dock(&cfg),
        ["builtin:files", &format!("container:{new}"), "builtin:chat"]
    );
    assert_eq!(cfg.boot_apps, [linux(&new)]);
    assert!(!body(&cfg).contains(&format!("{old}=")) && !body(&cfg).contains(&format!("{old}\n")));
    assert_eq!(catalog_index(&entries, &old), None);
}
