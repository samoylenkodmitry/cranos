use super::*;

const ALL: [Symbol; 59] = [
    Symbol::More,
    Symbol::Logo,
    Symbol::Search,
    Symbol::Controls,
    Symbol::Wifi,
    Symbol::WifiOff,
    Symbol::Speaker,
    Symbol::Ethernet,
    Symbol::EthernetOff,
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
];

#[test]
fn every_symbol_path_parses_inside_its_grid() {
    for symbol in ALL {
        for op in symbol.ops() {
            if let Line(d) | Fill(d) = op {
                let bounds = trace(d, 0.0, 0.0, 1.0)
                    .unwrap_or_else(|| panic!("{symbol:?}: {d}"))
                    .bounds();
                assert!(bounds.x >= 0.0 && bounds.y >= 0.0, "{symbol:?} {bounds:?}");
                assert!(
                    bounds.x + bounds.width <= 24.0 && bounds.y + bounds.height <= 24.0,
                    "{symbol:?} {bounds:?}"
                );
            }
        }
    }
}
