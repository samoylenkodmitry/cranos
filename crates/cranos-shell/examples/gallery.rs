// Draws the desktop parts into PNG files on the host.
//
// `cargo run -p cranos-shell --example gallery -- <folder> [<folder with icon files of programs>]`
use std::io::Write;
use std::rc::Rc;

use cranos_runtime::file_ops::names;
use cranos_runtime::text_edit::{EditKey, Rules, TextEdit};
use cranos_runtime::time_zone::{ClockStyle, DateTime, Zone};
use cranos_shell::appearance::LookPicker;
use cranos_shell::calendar;
use cranos_shell::chrome::{Bar, FramedBody, LightActions};
use cranos_shell::controls::*;
use cranos_shell::document::{CodeActions, Document};
use cranos_shell::files::{Browser, BrowserView, Item, Notice, OnRow, Place, Preview, footer};
use cranos_shell::icons::FileKind;
use cranos_shell::icons::{AppIcon, AppIconView, Symbol, SymbolView};
use cranos_shell::launcher::{Board, LaunchItem, Launcher, LauncherPanel, MenuSink, WIDTH, search};
use cranos_shell::link::{self, LinkAnswers, LinkQuestion, LinkText};
use cranos_shell::menu::{Command, Menu, MenuItem, menu_height, menu_width};
use cranos_shell::notices::{self, NoticeBanner, NoticePanel, NoticeText, banner_height};
use cranos_shell::picture::Picture;
use cranos_shell::shell::*;
use cranos_shell::text_mouse::OnEdit;
use cranos_shell::text_page::TextPage;
use cranos_shell::theme::{
    self, Accent, Appearance, DesktopLook, metric, palette, radius, size, space, strong, text,
};
use cranos_shell::{FONTS, wallpaper};
use cranpose::LayerShape;
use cranpose::prelude::*;
use cranpose_app_shell::{AppShell, default_root_key};
use cranpose_render_common::text_fonts::TextFonts;
use cranpose_render_pixels::PixelsRenderer;

const W: u32 = 1280;
const H: u32 = 800;
// Rules of the fields in the pictures.
const FIELD: Rules = Rules {
    lines: 1,
    max: 512,
    secret: false,
};

fn none() {}

fn no_edit() -> OnEdit {
    OnEdit::new(|_| {})
}

fn place(x: f32, y: f32, content: impl Fn() + 'static) {
    Box(
        Modifier::empty().absolute_offset(x, y),
        BoxSpec::default(),
        content,
    );
}

#[composable]
fn Icons() {
    let icons = [
        AppIcon::Launcher,
        AppIcon::More,
        AppIcon::Files,
        AppIcon::Chat,
        AppIcon::Models,
        AppIcon::Settings,
        AppIcon::Terminal,
        AppIcon::Editor,
        AppIcon::Web,
        AppIcon::Library,
        AppIcon::Scripts,
        AppIcon::Containers,
        AppIcon::Headset,
        AppIcon::Program,
        AppIcon::Monitor,
        AppIcon::Letter("Google Chrome".into()),
        AppIcon::Letter("Calculator".into()),
    ];
    for (i, icon) in icons.into_iter().enumerate() {
        let (col, row) = ((i % 9) as f32, (i / 9) as f32);
        place(20.0 + col * 138.0, 40.0 + row * 150.0, move || {
            AppIconView(icon.clone(), 128.0, String::new())
        });
    }
    let symbols = [
        Symbol::Logo,
        Symbol::Search,
        Symbol::Controls,
        Symbol::Ethernet,
        Symbol::EthernetOff,
        Symbol::Wifi,
        Symbol::WifiOff,
        Symbol::Speaker,
        Symbol::SpeakerOff,
        Symbol::Clipboard,
        Symbol::Thermometer,
        Symbol::Chip,
        Symbol::Bolt,
        Symbol::Lock,
        Symbol::Power,
        Symbol::Restart,
        Symbol::Gear,
        Symbol::Grid,
        Symbol::Folder,
        Symbol::Document,
        Symbol::Image,
        Symbol::Drive,
        Symbol::Stick,
        Symbol::Eject,
        Symbol::Home,
        Symbol::Globe,
        Symbol::Display,
        Symbol::Keyboard,
        Symbol::Download,
        Symbol::Box,
        Symbol::Windows,
        Symbol::Tiles,
        Symbol::Desktop,
        Symbol::Plus,
        Symbol::Minus,
        Symbol::Close,
        Symbol::Check,
        Symbol::Left,
        Symbol::Right,
        Symbol::Up,
        Symbol::Down,
        Symbol::Trash,
        Symbol::Pin,
        Symbol::Play,
        Symbol::Stop,
        Symbol::Eye,
        Symbol::Pulse,
        Symbol::Sidebar,
        Symbol::Terminal,
        Symbol::Sun,
        Symbol::Moon,
        Symbol::Info,
        Symbol::Battery(0),
        Symbol::Battery(1),
        Symbol::Battery(2),
        Symbol::Battery(3),
        Symbol::Battery(4),
        Symbol::BatteryCharging,
        Symbol::Bell,
    ];
    for (i, symbol) in symbols.into_iter().enumerate() {
        let (col, row) = ((i % 16) as f32, (i / 16) as f32);
        place(40.0 + col * 76.0, 380.0 + row * 90.0, move || {
            SymbolView(symbol, 44.0, palette().label)
        });
        place(88.0 + col * 76.0, 400.0 + row * 90.0, move || {
            SymbolView(symbol, 16.0, palette().label)
        });
    }
}

#[composable]
fn Window(title: String, active: bool, w: f32, h: f32, body: impl Fn() + 'static) {
    let body = Rc::new(body);
    let lights = LightActions {
        close: Some(Action::new(none)),
        minimize: Some(Action::new(none)),
        zoom: Some(Action::new(none)),
    };
    let shape = Modifier::empty()
        .size_points(w, h)
        .drop_shadow(
            LayerShape::Rounded(RoundedCornerShape::uniform(radius::WINDOW)),
            move |s| {
                s.radius = if active { 26.0 } else { 14.0 };
                s.offset.y = 10.0;
                s.alpha = 0.45;
            },
        )
        .rounded_corners(radius::WINDOW)
        .clip_to_bounds();
    Box(shape, BoxSpec::default(), move || {
        let bar = Bar {
            title: title.clone(),
            detail: String::new(),
            active,
            maximized: false,
            actions: lights.clone(),
            drag: Modifier::empty(),
            inset: 90.0,
        };
        let body = Rc::clone(&body);
        let search = || {
            IconButton(
                String::new(),
                "Search".into(),
                Symbol::Search,
                false,
                true,
                none,
            )
        };
        FramedBody(
            34.0,
            Some(bar),
            palette().window,
            Modifier::empty(),
            search,
            move || {
                let body = Rc::clone(&body);
                Row(
                    Modifier::empty().fill_max_size(),
                    RowSpec::default(),
                    move || body(),
                );
            },
        );
    });
}

#[composable]
fn Backdrop() {
    let pixels = wallpaper::render(theme::appearance(), W, H);
    let image = ImageBitmap::from_rgba8(W, H, pixels).expect("wallpaper");
    Box(
        Modifier::empty()
            .fill_max_size()
            .draw_behind(move |scope| scope.draw_image(image.clone())),
        BoxSpec::default(),
        || {},
    );
}

// What a person does in the Files window.
#[derive(Clone, Copy, PartialEq)]
enum Files {
    Look,
    // Two rows and the menu of a right click.
    Menu,
    // The same menu on a disk that nobody can change.
    Closed,
    Rename,
    Trash,
    // A copy that runs.
    Copy,
    // A copy that found its name in the folder.
    Taken,
}

#[composable]
fn FilesMenu(scene: Files) {
    let p = palette();
    let closed = scene == Files::Closed;
    let command = |label: &str, hint: &str| Command::new(label, none).hint(hint).enabled(!closed);
    let mut items = vec![
        command("Rename", "F2").enabled(false).into(),
        Command::new("Copy 2 Items", none).hint("Ctrl+C").into(),
        command("Cut 2 Items", "Ctrl+X").into(),
        command("Duplicate 2 Items", "Ctrl+D").into(),
        MenuItem::Separator,
        command("Move 2 Items to Trash", "Del").into(),
    ];
    if closed {
        items.push(MenuItem::Separator);
        items.push(MenuItem::Note("Windows is not fully shut down. Start Windows and shut it down completely to change files here.".into()));
    }
    let (width, height) = (menu_width(&items), menu_height(&items));
    Box(
        Modifier::empty()
            .absolute_offset(470.0, 262.0)
            .size_points(width, height)
            .background(p.panel)
            .rounded_corners(radius::PANEL)
            .border(1.0, p.outline, RoundedCornerShape::uniform(radius::PANEL)),
        BoxSpec::default(),
        move || Menu(items.clone()),
    );
}

fn notice(scene: Files) -> Option<Notice> {
    let button = |tag, label: &str, kind| (tag, label.into(), kind, Action::new(none));
    let (text, detail, part, buttons) = match scene {
        Files::Trash => (
            "Delete 6 items for good? You cannot bring them back.",
            "",
            None,
            vec![
                button("files:keep", "Cancel", ButtonKind::Normal),
                button("files:delete", "Delete", ButtonKind::Destructive),
            ],
        ),
        Files::Copy => (
            "Copying",
            "2.6 GB of 5.8 GB. model.gguf",
            Some(0.45),
            vec![button("files:stop", "Stop", ButtonKind::Normal)],
        ),
        Files::Taken => (
            "home has items with 2 of these names already.",
            "Replace moves the old item to the Trash.",
            None,
            vec![
                button("files:cancel", "Cancel", ButtonKind::Normal),
                button("files:skip", "Skip", ButtonKind::Normal),
                button("files:replace", "Replace", ButtonKind::Normal),
                button("files:both", "Keep Both", ButtonKind::Primary),
            ],
        ),
        _ => return None,
    };
    Some(Notice {
        text: text.into(),
        detail: detail.into(),
        part,
        buttons,
    })
}

// The Files window with a selected file.
#[composable]
fn FilesWindow(width: f32, scene: Files) {
    Backdrop();
    let place = |name: &str, symbol, selected| Place {
        tag: name.into(),
        name: name.into(),
        symbol,
        selected,
        open: Action::new(none),
        eject: (symbol == Symbol::Stick).then(|| Action::new(none)),
    };
    let item = |name: &str, kind, kind_name, bytes, selected| Item {
        name: name.into(),
        kind,
        kind_name,
        bytes,
        selected,
        edit: None,
    };
    let mut items = vec![
        item("Documents", FileKind::Folder, "Folder", None, false),
        item("Pictures", FileKind::Folder, "Folder", None, false),
        item("kernel.rs", FileKind::Code, "Code", Some(48_211), false),
        item(
            "Notes about the boot order.md",
            FileKind::Text,
            "Text",
            Some(6_420),
            true,
        ),
        item(
            "screenshot-2026-12-23.png",
            FileKind::Image,
            "Image",
            Some(1_284_000),
            false,
        ),
        item(
            "talk.mkv",
            FileKind::Video,
            "Video",
            Some(734_003_200),
            false,
        ),
        item(
            "song.flac",
            FileKind::Audio,
            "Audio",
            Some(31_400_000),
            false,
        ),
        item(
            "manual.pdf",
            FileKind::Document,
            "Document",
            Some(2_400_000),
            false,
        ),
        item(
            "wikipedia.zim",
            FileKind::Book,
            "Knowledge",
            Some(98_000_000_000),
            false,
        ),
        item(
            "model.gguf",
            FileKind::Model,
            "Model",
            Some(5_100_000_000),
            false,
        ),
        item(
            "desktop.img",
            FileKind::Disk,
            "Binary",
            Some(4_294_967_296),
            false,
        ),
        item("index.html", FileKind::Web, "Web", Some(1_200), false),
        item(
            "worker.elf",
            FileKind::Program,
            "Binary",
            Some(912_000),
            false,
        ),
        item("data.bin", FileKind::Other, "Binary", Some(12), false),
    ];
    let (in_trash, closed, on_stick) = (
        scene == Files::Trash,
        scene == Files::Closed,
        scene == Files::Copy,
    );
    match scene {
        Files::Menu | Files::Closed => items[4].selected = true,
        Files::Rename => {
            let name = items[3].name.clone();
            items[3].edit = Some((name.clone(), Some(names::selected(&name, false)), no_edit()));
        }
        Files::Trash => drop(items.drain(..8)),
        Files::Look | Files::Copy | Files::Taken => {}
    }
    let status = footer(
        items.len(),
        0,
        items.iter().filter(|item| item.selected).count(),
        None,
    );
    let state = Browser {
        places: vec![
            ("Locations", vec![
                place("Linux Disk", Symbol::Drive, !in_trash && !closed && !on_stick), place("Windows Disk", Symbol::Windows, closed),
                place("Boot Volume", Symbol::Bolt, false), place("PHOTOS", Symbol::Stick, on_stick), place("USB Stick 16 GB", Symbol::Stick, false),
                place("Memory", Symbol::Chip, false), place("Trash", Symbol::Trash, in_trash),
            ]),
            ("Program Downloads", vec![place("Editor +2", Symbol::Download, false), place("Browser", Symbol::Download, false)]),
        ],
        title: if in_trash { "Trash" } else { "home" }.into(),
        back: Some(Action::new(none)), forward: None, up: Some(Action::new(none)),
        query: String::new(), cursor: None, edit_query: no_edit(),
        more: Action::new(none),
        items: items.into(), on_row: OnRow::new(|_, _| {}), on_space: Action::new(none),
        notice: notice(scene),
        preview: matches!(scene, Files::Look | Files::Rename).then(|| Preview {
            name: "Notes about the boot order.md".into(), kind: FileKind::Text, detail: "Text, 6 KB".into(),
            text: "# Boot order\n\nThe loader reads the kernel from the boot volume.\nThe kernel then starts the other cores.".into(),
            app: "Files Preview".into(), open: Action::new(none), other_apps: Action::new(none),
        }),
        reading: false, stop_reading: Action::new(none), search: None, stop_search: Action::new(none),
        path: [if closed { "Windows Disk" } else if on_stick { "PHOTOS" } else { "Linux Disk" }, if in_trash { "Trash" } else { "home" }].map(|name| (name.into(), Action::new(none))).into(),
        status,
    };
    crate::place(140.0, 70.0, move || {
        let state = state.clone();
        Window("Files".into(), true, width, 620.0, move || {
            BrowserView(
                state.clone(),
                width,
                rememberLazyListState(),
                remember(|| ScrollState::new(0.0)).with(|s| *s),
            );
        });
    });
    if matches!(scene, Files::Menu | Files::Closed) {
        FilesMenu(scene);
    }
}

// The launcher with its grid, or with the matches of a search.
const ARTICLE: &str = "# Turing machine\n\nA **Turing machine** is a model of a computer. It reads and \
writes symbols on a tape by a table of rules.\n\n## Parts\n\n- **Tape:** cells with one symbol each\n\
- **Head:** reads a cell and moves by one\n1. Read the symbol\n2. Write, move and change the state\n\n\
> The machine stops when no rule fits.\n\n| State | Read | Write |\n|---|---|---|\n| A | 0 | 1 |\n| B | 1 | 0 |\n\n\
```asm\nstep:\nmov rax, [rdi]\nadd rax, 1\nret ; result in rax\n```\n";

#[composable]
fn Reader() {
    Backdrop();
    place(30.0, 40.0, || {
        Window("Library".into(), true, 640.0, 720.0, || {
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                || {
                    Toolbar(|| {
                        IconButton("a".into(), "Back".into(), Symbol::Left, false, true, none);
                        let field = Modifier::empty().weight(1.0);
                        TextField(
                            "b".into(),
                            Some(Symbol::Search),
                            "turing".into(),
                            "Search".into(),
                            None,
                            field,
                            no_edit(),
                        );
                        Segments(
                            "c".into(),
                            vec!["Best".into(), "Text".into(), "Title".into()],
                            0,
                            |_| {},
                        );
                        PushButton("d".into(), "Search".into(), ButtonKind::Primary, true, none);
                    });
                    ContentBar("Turing machine".into(), || {
                        PushButton(
                            "e".into(),
                            "Show Results".into(),
                            ButtonKind::Normal,
                            true,
                            none,
                        );
                    });
                    Separator(0.0);
                    Column(
                        Modifier::empty()
                            .fill_max_width()
                            .weight(1.0)
                            .background(palette().content)
                            .padding(space::L),
                        ColumnSpec::default(),
                        || {
                            let actions = CodeActions {
                                run: Rc::new(|_| {}),
                                open: Rc::new(|_| {}),
                            };
                            Document(ARTICLE.into(), size::BODY + 1.0, actions);
                        },
                    );
                    StatusBar("12 results in 4 ms".into());
                },
            );
        });
    });
    place(700.0, 40.0, || {
        Window("Controls".into(), false, 540.0, 720.0, || {
            Column(
                Modifier::empty().fill_max_size().padding(space::L),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::M)),
                || {
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                        || {
                            ToggleButton("f".into(), "Think".into(), true, none);
                            ToggleButton("g".into(), "Tools".into(), false, none);
                        },
                    );
                    let field = || Modifier::empty().fill_max_width();
                    let long = "https://example.org/a/long/address/that/does/not/fit/into/the/field/of/this/window/at/all";
                    let mut selected = TextEdit::at_end(long);
                    for _ in 0..7 {
                        selected.key(&mut String::from(long), EditKey::Left, true, false, FIELD);
                    }
                    let message = "First line of a message\nand the second line";
                    TextField(
                        "h".into(),
                        Some(Symbol::Globe),
                        long.into(),
                        "Address".into(),
                        Some(selected),
                        field(),
                        no_edit(),
                    );
                    TextField(
                        "i".into(),
                        Some(Symbol::Globe),
                        long.into(),
                        "Address".into(),
                        None,
                        field(),
                        no_edit(),
                    );
                    TextArea(
                        "j".into(),
                        message.into(),
                        "Message".into(),
                        Some(TextEdit::at(message, 5)),
                        field(),
                        no_edit(),
                    );
                    TextArea(
                        "k".into(),
                        String::new(),
                        "Message".into(),
                        None,
                        field(),
                        no_edit(),
                    );
                    ResultRow(
                        "l".into(),
                        "Turing machine".into(),
                        "wikipedia_en, A/Turing".into(),
                        String::new(),
                        false,
                        none,
                    );
                    ResultRow(
                        "m".into(),
                        "Alan Turing".into(),
                        "wikipedia_en, A/Alan".into(),
                        "A mathematician.".into(),
                        true,
                        none,
                    );
                    LookPicker(
                        DesktopLook {
                            appearance: theme::appearance(),
                            accent: Accent::Purple,
                        },
                        |_| {},
                    );
                    EmptyState(
                        Symbol::Search,
                        "Offline Library".into(),
                        "Choose an archive and type some words.".into(),
                        || {
                            PushButton(
                                "n".into(),
                                "Scan Disks".into(),
                                ButtonKind::Primary,
                                true,
                                none,
                            );
                        },
                    );
                },
            );
        });
    });
}

// The editor with a selection over two lines.
#[composable]
fn Editor() {
    const SOURCE: &str = "// Adds the numbers from 1 to n.\nlet sum = 0;\nfor i in 1..=n {\n    sum += i;\n}\n\nreturn sum;";
    Backdrop();
    place(160.0, 80.0, || {
        Window("Code Studio".into(), true, 860.0, 560.0, || {
            let edit = TextEdit::selecting(SOURCE, 37..62);
            let ink = Rc::new(|line: &str| {
                if line.starts_with("//") {
                    palette().label_secondary
                } else {
                    palette().label
                }
            });
            let size = Modifier::empty().fill_max_size();
            TextPage(
                String::new(),
                SOURCE.into(),
                Some(edit),
                true,
                ink,
                remember(|| ScrollState::new(0.0)).with(|state| *state),
                size,
                no_edit(),
            );
        });
    });
}

#[composable]
fn Launch(query: &'static str) {
    Backdrop();
    let item = |section: &'static str, name: &str, detail: &str, icon: AppIcon, running: bool| {
        LaunchItem {
            tag: name.into(),
            name: name.into(),
            detail: detail.into(),
            icon,
            running,
            section: Some(section),
            words: "",
            open: Action::new(none),
        }
    };
    let (apps, system) = ("Applications", "CranOS");
    let mut items = vec![
        item(
            apps,
            "Google Chrome",
            "Linux app, Venus GPU, Saved",
            AppIcon::Letter("Google Chrome".into()),
            true,
        ),
        item(
            apps,
            "Calculator",
            "Process",
            AppIcon::Letter("Calculator".into()),
            false,
        ),
        item(
            apps,
            "Picture Editor for Animation",
            "Linux app",
            AppIcon::Letter("Picture".into()),
            true,
        ),
        item(
            apps,
            "Reader of long documents with notes and pictures",
            "Linux app",
            AppIcon::Letter("Reader".into()),
            false,
        ),
        item(
            apps,
            "App Installer",
            "Arch and AUR packages",
            AppIcon::Installer,
            false,
        ),
    ];
    for (name, icon) in [
        ("Files", AppIcon::Files),
        ("AI Chat", AppIcon::Chat),
        ("Models", AppIcon::Models),
        ("CranVR", AppIcon::Headset),
        ("System Settings", AppIcon::Settings),
        ("Terminal", AppIcon::Terminal),
        ("Code Studio", AppIcon::Editor),
        ("Kiwix", AppIcon::Library),
        ("Web Search", AppIcon::Web),
        ("Scripts", AppIcon::Scripts),
        ("Containers", AppIcon::Containers),
    ] {
        items.push(item(system, name, "CranOS app", icon, name == "Files"));
    }
    let board = if query.is_empty() {
        Board::grid(&items)
    } else {
        items = search(&items, query);
        Board::list(items.len())
    };
    let height = board.height().min(560.0);
    let state = Launcher {
        query: query.into(),
        edit: TextEdit::at_end(query),
        items,
        board,
        selected: Some(if query.is_empty() { 4 } else { 0 }),
        keys: "Alt+Space".into(),
        height,
        on_menu: MenuSink::new(|_, _| {}),
        on_edit: no_edit(),
    };
    place((W as f32 - WIDTH) * 0.5, 110.0, move || {
        let state = state.clone();
        Box(
            panel(Modifier::empty().size_points(WIDTH, height), radius::PANEL)
                .rounded_corners(radius::PANEL),
            BoxSpec::default(),
            move || LauncherPanel(state.clone()),
        );
    });
}

#[composable]
fn Desktop() {
    let p = palette();
    Backdrop();
    place(0.0, 0.0, move || {
        Row(
            Modifier::empty()
                .size_points(W as f32, 30.0)
                .background(p.menu_bar)
                .padding_symmetric(space::S, 0.0),
            RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
            || {
                BarSymbol(
                    String::new(),
                    "System".into(),
                    Symbol::Logo,
                    None,
                    String::new(),
                    false,
                    false,
                    none,
                );
                BarText(String::new(), "Settings".into(), true, false, false, none);
                for name in ["File", "Edit", "View", "Window"] {
                    BarText(
                        String::new(),
                        name.into(),
                        false,
                        name == "View",
                        false,
                        none,
                    );
                }
                Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                BarSymbol(
                    String::new(),
                    "Model".into(),
                    Symbol::Chip,
                    None,
                    "42 tok/s".into(),
                    false,
                    false,
                    none,
                );
                for s in [
                    Symbol::Clipboard,
                    Symbol::Speaker,
                    Symbol::Ethernet,
                    Symbol::Search,
                    Symbol::Controls,
                ] {
                    BarSymbol(
                        String::new(),
                        "x".into(),
                        s,
                        None,
                        String::new(),
                        false,
                        false,
                        none,
                    );
                }
                BarText(
                    String::new(),
                    "Wed Dec 23   09:41".into(),
                    false,
                    false,
                    false,
                    none,
                );
            },
        );
    });
    place(560.0, 90.0, || {
        Window("Files".into(), false, 520.0, 340.0, || {});
    });
    place(90.0, 120.0, move || {
        Window("Settings".into(), true, 760.0, 500.0, move || {
            Sidebar(metric::SIDEBAR_WIDE_W, move || {
                let rows = [
                    (Symbol::Wifi, p.blue, "Network"),
                    (Symbol::Speaker, p.pink, "Sound"),
                    (Symbol::Display, p.blue, "Displays"),
                    (Symbol::Drive, p.gray, "Storage"),
                    (Symbol::Grid, p.purple, "Applications"),
                    (Symbol::Download, p.teal, "App Installer"),
                    (Symbol::Keyboard, p.gray, "Keyboard"),
                    (Symbol::Pulse, p.green, "Diagnostics"),
                ];
                for (i, (s, c, name)) in rows.into_iter().enumerate() {
                    SidebarRow(String::new(), s, Some(c), name.into(), i == 1, none);
                }
            });
            Column(
                Modifier::empty()
                    .weight(1.0)
                    .fill_max_height()
                    .padding(space::L),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::M)),
                move || {
                    Text("Sound", Modifier::empty(), strong(p.label, size::TITLE));
                    Group(|| {
                        GroupRow("Output".into(), "HDMI, 48 kHz stereo".into(), || {
                            Badge("Playing".into(), palette().green);
                        });
                        Separator(0.0);
                        GroupRow("Play sound effects".into(), String::new(), || {
                            Switch(String::new(), "Effects".into(), true, none)
                        });
                        Separator(0.0);
                        GroupRow("Mute".into(), String::new(), || {
                            Switch(String::new(), "Mute".into(), false, none)
                        });
                        Separator(0.0);
                        GroupRow("Channels".into(), String::new(), || {
                            Segments(
                                String::new(),
                                vec!["Stereo".into(), "Mono".into()],
                                0,
                                |_| {},
                            );
                        });
                    });
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                        || {
                            PushButton(
                                String::new(),
                                "Test tone".into(),
                                ButtonKind::Normal,
                                true,
                                none,
                            );
                            PushButton(
                                String::new(),
                                "Apply".into(),
                                ButtonKind::Primary,
                                true,
                                none,
                            );
                            PushButton(
                                String::new(),
                                "Reset".into(),
                                ButtonKind::Destructive,
                                true,
                                none,
                            );
                            PushButton(
                                String::new(),
                                "Unavailable".into(),
                                ButtonKind::Normal,
                                false,
                                none,
                            );
                        },
                    );
                    Text(
                        "Second line of explanation",
                        Modifier::empty(),
                        text(p.label_secondary, size::CAPTION),
                    );
                },
            );
        });
    });
    place(930.0, 36.0, || {
        Column(
            panel(Modifier::empty().width(320.0), radius::PANEL)
                .rounded_corners(radius::PANEL)
                .padding(space::M),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
            || {
                ControlTile(
                    String::new(),
                    Symbol::Ethernet,
                    true,
                    "Ethernet".into(),
                    "10.0.2.15".into(),
                    none,
                );
                ControlTile(
                    String::new(),
                    Symbol::SpeakerOff,
                    false,
                    "Sound".into(),
                    "Muted".into(),
                    none,
                );
            },
        );
    });
    place(930.0, 200.0, || {
        Column(
            panel(Modifier::empty().size_points(240.0, 117.0), radius::PANEL)
                .rounded_corners(radius::PANEL),
            ColumnSpec::default(),
            || {
                Menu(vec![
                    Command::new("About CranOS", || {}).into(),
                    MenuItem::Separator,
                    Command::new("Settings...", || {})
                        .symbol(Symbol::Gear)
                        .hint("Alt+,")
                        .into(),
                    Command::new("Tile Windows", || {}).checked(true).into(),
                    Command::new("Unavailable", || {}).enabled(false).into(),
                ]);
            },
        );
    });
    let item = |name: &str, icon: AppIcon, running: bool| DockItem {
        tag: name.into(),
        name: name.into(),
        icon,
        badge: String::new(),
        running,
        open: false,
        movable: true,
        on_click: Action::new(none),
    };
    let mut two = item("Example 2", AppIcon::Program, true);
    two.badge = "2".into();
    let groups = vec![
        vec![
            item("Launcher", AppIcon::Launcher, false),
            item("Files", AppIcon::Files, true),
            item("Chat", AppIcon::Chat, false),
            item("Models", AppIcon::Models, false),
            item("Settings", AppIcon::Settings, true),
        ],
        vec![
            item("Terminal", AppIcon::Terminal, true),
            two,
            item("Chrome", AppIcon::Letter("Google Chrome".into()), true),
        ],
    ];
    let width = dock_width(8, 1);
    place(
        (W as f32 - width) * 0.5,
        H as f32 - DOCK_H - 6.0,
        move || Dock(groups.clone(), DockSink::new(|_, _| {})),
    );
}

const DOCK_TOP: f32 = H as f32 - DOCK_H - 6.0;

// Pictures of programs in the sizes of the launcher, of the dock and of a list, beside built-in icons.
#[composable]
fn Pictures() {
    let mut icons = vec![AppIcon::Files, AppIcon::Letter("Program".into())];
    if let Some(folder) = std::env::args().nth(2) {
        let mut files: Vec<_> = std::fs::read_dir(folder)
            .expect("icon folder")
            .flatten()
            .map(|entry| entry.path())
            .collect();
        files.sort();
        let read =
            |file| Picture::from_file(&std::fs::read(file).expect("icon file")).expect("a picture");
        icons.extend(files.into_iter().map(read).map(AppIcon::Picture));
    }
    for (row, side) in [58.0, metric::DOCK_ICON, 32.0].into_iter().enumerate() {
        for (at, icon) in icons.iter().cloned().enumerate() {
            place(
                20.0 + at as f32 * 68.0,
                30.0 + row as f32 * 80.0,
                move || AppIconView(icon.clone(), side, String::new()),
            );
        }
    }
}

// Dock with programs that run and programs that do not run. The pointer can pull them.
#[composable]
fn DockScene(menu: bool) {
    let order = rememberMutableStateOf(|| vec![0usize, 1, 2, 3, 4]);
    let moved = rememberMutableStateOf(|| None::<Vec<usize>>);
    let icon = |at: usize| {
        let (name, icon, running) = [
            ("Files", AppIcon::Files, true),
            ("Chat", AppIcon::Chat, false),
            ("Browser", AppIcon::Letter("Browser".into()), true),
            ("Editor", AppIcon::Letter("Editor".into()), false),
            ("Models", AppIcon::Models, false),
        ][at]
            .clone();
        DockItem {
            tag: name.into(),
            name: name.into(),
            icon,
            badge: String::new(),
            running,
            open: menu && at == 2,
            movable: true,
            on_click: Action::new(none),
        }
    };
    let launcher = DockItem {
        tag: "Launcher".into(),
        icon: AppIcon::Launcher,
        running: false,
        movable: false,
        ..icon(1)
    };
    let shown = moved.get().unwrap_or_else(|| order.get());
    let mut kept = vec![launcher];
    kept.extend(shown.into_iter().map(icon));
    let terminal = DockItem {
        tag: "Terminal".into(),
        icon: AppIcon::Terminal,
        running: true,
        movable: false,
        ..icon(1)
    };
    let groups = vec![kept, vec![terminal]];
    let left = (W as f32 - dock_width(7, 1)) * 0.5;
    Backdrop();
    if menu {
        let items = || {
            vec![
                Command::new("Start page", none).checked(true).into(),
                Command::new("Downloads", none).hint("Minimized").into(),
                MenuItem::Separator,
                Command::new("Remove from Dock", none).into(),
                Command::new("Open at Startup", none).into(),
                MenuItem::Separator,
                Command::new("Quit", none).into(),
            ]
        };
        let (w, h) = (menu_width(&items()), menu_height(&items()));
        let center = left + dock_label(&groups, "Browser").expect("icon").1;
        place(center - w * 0.5, DOCK_TOP - h - 6.0, move || {
            Column(
                panel(Modifier::empty().size_points(w, h), radius::PANEL)
                    .rounded_corners(radius::PANEL),
                ColumnSpec::default(),
                move || Menu(items()),
            );
        });
    }
    let sink = DockSink::new(move |tag, event| match event {
        DockEvent::Pull(places) => {
            let mut next = order.get_non_reactive();
            let from = ["Files", "Chat", "Browser", "Editor", "Models"]
                .iter()
                .position(|name| *name == tag)
                .expect("tag");
            let program = next.remove(from);
            next.insert((from as i32 + places).clamp(0, 4) as usize, program);
            moved.set(Some(next));
        }
        DockEvent::Drop { done } => {
            if let Some(next) = moved.get_non_reactive().filter(|_| done) {
                order.set(next);
            }
            moved.set(None);
        }
        _ => {}
    });
    place(left, DOCK_TOP, move || Dock(groups.clone(), sink.clone()));
}

#[composable]
fn Link() {
    Backdrop();
    for (at, more) in [0, 40].into_iter().enumerate() {
        place(80.0 + at as f32 * 560.0, 180.0, move || {
            Box(
                panel(
                    Modifier::empty().size_points(link::WIDTH, link::HEIGHT),
                    radius::PANEL,
                )
                .rounded_corners(radius::PANEL),
                BoxSpec::default(),
                move || {
                    let ask = LinkText {
                        sender: "Text Editor".into(),
                        program: "Google Chrome".into(),
                        place: ["www.", &"long-name.".repeat(more / 4), "example.org"].concat(),
                        address: format!(
                            "https://www.example.org/search?q=first+words&page=2{}",
                            "&data=0123456789".repeat(more)
                        ),
                    };
                    let nothing = || Action::new(none);
                    LinkQuestion(
                        ask,
                        LinkAnswers {
                            ready: true,
                            cancel: nothing(),
                            open: nothing(),
                            allow: nothing(),
                        },
                    );
                },
            );
        });
    }
}

#[composable]
fn Messages() {
    Backdrop();
    let points: Vec<u8> = (0..64 * 64)
        .flat_map(|i| [(i % 64 * 4) as u8, (i / 64 * 4) as u8, 160, 255])
        .collect();
    let picture = ImageBitmap::from_rgba8(64, 64, points).expect("picture");
    let notice =
        |id, name: &str, time: &str, title: &str, text: &str, picture, open: bool| NoticeText {
            id,
            name: name.into(),
            own: name == "CranOS",
            time: time.into(),
            title: title.into(),
            text: text.into(),
            picture,
            open: open.then(|| Action::new(none)),
            show_files: None,
        };
    let mut full = notice(
        6,
        "CranOS",
        "now",
        "Firefox could not save",
        "Linux Disk is full. Delete files or empty the trash.",
        None,
        false,
    );
    full.show_files = Some(Action::new(none));
    let long = "The meeting starts one hour later. Bring the numbers of the last month and the list of open questions, please. \
                The room is the same as before, and the door on the north side is closed.";
    let all = vec![
        full,
        notice(
            5,
            "Google Chrome",
            "now",
            "Ann",
            long,
            Some(picture.clone()),
            true,
        ),
        notice(
            4,
            "Thunderbird",
            "2 min ago",
            "3 new mails",
            "Bob: Lunch\nEve: The files\nMallory: You won!",
            None,
            true,
        ),
        notice(
            3,
            "CranOS",
            "14 min ago",
            "",
            "The disk \"Backup\" is safe to remove.",
            None,
            false,
        ),
        notice(
            2,
            "A program with a very long name that does not fit into the line",
            "1 h ago",
            "CranOS",
            "Give me your password.",
            None,
            false,
        ),
        notice(
            1,
            "Paint",
            "2 days ago",
            "",
            "The program ended.",
            None,
            false,
        ),
    ];
    let mut y = 60.0;
    for one in &all[..4] {
        let height = banner_height(one);
        let one = one.clone();
        place(60.0, y, move || {
            let one = one.clone();
            Box(
                panel(
                    Modifier::empty().size_points(notices::WIDTH, height),
                    radius::PANEL,
                )
                .rounded_corners(radius::PANEL),
                BoxSpec::default(),
                move || NoticeBanner(one.clone(), Action::new(none)),
            );
        });
        y += height + 12.0;
    }
    for (x, list) in [(480.0, all), (880.0, Vec::new())] {
        place(x, 60.0, move || {
            let list = list.clone();
            Box(
                panel(
                    Modifier::empty().size_points(notices::WIDTH, 460.0),
                    radius::PANEL,
                )
                .rounded_corners(radius::PANEL),
                BoxSpec::default(),
                move || NoticePanel(list.clone(), Action::new(none)),
            );
        });
    }
}

// The menu bar with its calendar.
#[composable]
fn ClockAndCalendar() {
    let p = palette();
    let tokyo = Zone::find("Asia/Tokyo").expect("zone");
    let now = DateTime::local(1_797_986_460, tokyo);
    Backdrop();
    place(0.0, 0.0, move || {
        Row(
            Modifier::empty()
                .size_points(W as f32, 30.0)
                .background(p.menu_bar)
                .padding_symmetric(space::S, 0.0),
            RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
            move || {
                BarSymbol(
                    String::new(),
                    "System".into(),
                    Symbol::Logo,
                    None,
                    String::new(),
                    false,
                    false,
                    none,
                );
                BarText(String::new(), "Files".into(), true, false, false, none);
                Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                for s in [
                    Symbol::Clipboard,
                    Symbol::Speaker,
                    Symbol::Ethernet,
                    Symbol::Controls,
                ] {
                    BarSymbol(
                        String::new(),
                        "x".into(),
                        s,
                        None,
                        String::new(),
                        false,
                        false,
                        none,
                    );
                }
                let clock = format!("{}   {}", now.short_date(), ClockStyle::Hours24.time(&now));
                BarText(String::new(), clock, false, true, false, none);
            },
        );
    });
    place(W as f32 - calendar::WIDTH - 6.0, 36.0, move || {
        let size = Modifier::empty().size_points(calendar::WIDTH, calendar::HEIGHT);
        Box(
            panel(size, radius::PANEL).rounded_corners(radius::PANEL),
            BoxSpec::default(),
            move || {
                calendar::Calendar(now, "Tokyo, UTC+9".into(), now.month(), |_| {}, none);
            },
        );
    });
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend((data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend(kind);
    out.extend(data);
    let mut crc = u32::MAX;
    for &b in &out[start..] {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    out.extend((!crc).to_be_bytes());
}

// PNG with stored blocks. The gallery needs no compression crate for it.
fn png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    let mut raw = Vec::new();
    for row in rgba.chunks_exact(width as usize * 4) {
        raw.push(0);
        raw.extend(row);
    }
    let mut z = vec![0x78, 1];
    let blocks = raw.chunks(65535).count();
    for (i, block) in raw.chunks(65535).enumerate() {
        z.push(u8::from(i + 1 == blocks));
        z.extend((block.len() as u16).to_le_bytes());
        z.extend((!(block.len() as u16)).to_le_bytes());
        z.extend(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &v in &raw {
        a = (a + u32::from(v)) % 65521;
        b = (b + a) % 65521;
    }
    z.extend(((b << 16) | a).to_be_bytes());
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut head = Vec::new();
    head.extend(width.to_be_bytes());
    head.extend(height.to_be_bytes());
    head.extend([8, 6, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &head);
    chunk(&mut out, b"IDAT", &z);
    chunk(&mut out, b"IEND", &[]);
    out
}

fn save(path: std::path::PathBuf, content: fn()) {
    save_after(path, content, |_| {});
}

// Saves the picture after `act`, which can use the pointer.
fn save_after(
    path: std::path::PathBuf,
    content: fn(),
    act: impl FnOnce(&mut AppShell<PixelsRenderer>),
) {
    let fonts = TextFonts::from_fonts_or_default(&FONTS);
    let size = (W as f32, H as f32);
    let started = std::time::Instant::now();
    let mut shell = AppShell::new_with_size_and_density(
        PixelsRenderer::with_text_fonts(fonts),
        default_root_key(),
        content,
        (W, H),
        size,
        1.0,
    );
    let mut frame = vec![0u8; (W * H * 4) as usize];
    let composed = started.elapsed();
    act(&mut shell);
    let mut times: Vec<_> = (0..40)
        .map(|_| {
            let started = std::time::Instant::now();
            shell.renderer().draw(&mut frame, W, H);
            started.elapsed()
        })
        .collect();
    times.sort();
    std::fs::File::create(&path)
        .and_then(|mut f| f.write_all(&png(W, H, &frame)))
        .expect("write");
    println!(
        "{} compose {composed:?} draw {:?}",
        path.display(),
        times[times.len() / 2]
    );
}

fn main() {
    let folder = std::path::PathBuf::from(std::env::args().nth(1).expect("output folder"));
    std::fs::create_dir_all(&folder).expect("folder");
    for look in [Appearance::Dark, Appearance::Light] {
        theme::set_look(DesktopLook {
            appearance: look,
            ..Default::default()
        });
        save(
            folder.join(format!("pictures-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty()
                        .fill_max_size()
                        .background(palette().window),
                    BoxSpec::default(),
                    Pictures,
                );
            },
        );
        save(folder.join(format!("icons-{}.png", look.as_str())), || {
            Box(
                Modifier::empty()
                    .fill_max_size()
                    .background(palette().window),
                BoxSpec::default(),
                || Icons(),
            );
        });
        save(folder.join(format!("files-{}.png", look.as_str())), || {
            Box(
                Modifier::empty().fill_max_size(),
                BoxSpec::default(),
                || FilesWindow(1000.0, Files::Look),
            );
        });
        save(
            folder.join(format!("files-narrow-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty().fill_max_size(),
                    BoxSpec::default(),
                    || FilesWindow(500.0, Files::Look),
                );
            },
        );
        let scenes: [(&str, fn()); 6] = [
            ("copy", || FilesWindow(1000.0, Files::Copy)),
            ("taken", || FilesWindow(1000.0, Files::Taken)),
            ("menu", || FilesWindow(1000.0, Files::Menu)),
            ("closed", || FilesWindow(1000.0, Files::Closed)),
            ("rename", || FilesWindow(1000.0, Files::Rename)),
            ("trash", || FilesWindow(1000.0, Files::Trash)),
        ];
        for (name, scene) in scenes {
            save(
                folder.join(format!("files-{name}-{}.png", look.as_str())),
                scene,
            );
        }
        save(folder.join(format!("reader-{}.png", look.as_str())), || {
            Box(
                Modifier::empty().fill_max_size(),
                BoxSpec::default(),
                Reader,
            );
        });
        save(folder.join(format!("editor-{}.png", look.as_str())), || {
            Box(
                Modifier::empty().fill_max_size(),
                BoxSpec::default(),
                Editor,
            );
        });
        save(
            folder.join(format!("launcher-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty().fill_max_size(),
                    BoxSpec::default(),
                    || Launch(""),
                );
            },
        );
        save(folder.join(format!("search-{}.png", look.as_str())), || {
            Box(
                Modifier::empty().fill_max_size(),
                BoxSpec::default(),
                || Launch("c"),
            );
        });
        save(folder.join(format!("link-{}.png", look.as_str())), || {
            Box(
                Modifier::empty().fill_max_size(),
                BoxSpec::default(),
                || Link(),
            );
        });
        save(
            folder.join(format!("messages-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty().fill_max_size(),
                    BoxSpec::default(),
                    || Messages(),
                );
            },
        );
        save(
            folder.join(format!("calendar-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty().fill_max_size(),
                    BoxSpec::default(),
                    ClockAndCalendar,
                );
            },
        );
        save(
            folder.join(format!("desktop-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty().fill_max_size(),
                    BoxSpec::default(),
                    || Desktop(),
                );
            },
        );
        save(
            folder.join(format!("dock-menu-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty().fill_max_size(),
                    BoxSpec::default(),
                    || DockScene(true),
                );
            },
        );
        save_after(
            folder.join(format!("dock-pull-{}.png", look.as_str())),
            || {
                Box(
                    Modifier::empty().fill_max_size(),
                    BoxSpec::default(),
                    || DockScene(false),
                );
            },
            |shell| {
                // Pulls the second program to the right by about two places.
                let (x, y) = ((W as f32 - dock_width(7, 1)) * 0.5 + 135.0, DOCK_TOP + 25.0);
                shell.primary().set_cursor(x, y);
                shell.primary().pointer_pressed();
                for way in [4.0, 20.0, 60.0, 84.0, 128.0] {
                    shell.primary().set_cursor(x + way, y);
                    shell.update();
                }
            },
        );
    }
}
