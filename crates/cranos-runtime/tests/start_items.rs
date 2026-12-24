use cranos_runtime::guest_net::VrPeerGrant;
use cranos_runtime::linux_app::{Entry, OpenVrRuntime, WineLaunchSpec, parse};
use cranos_runtime::render::Backend;
use cranos_runtime::start_items::{Cold, StartItems, VALUES, why_cold};

fn entry() -> Entry {
    parse(b"box editor Editor").unwrap().remove(0)
}

/// Reads all items like the guest does, in parts of `part` bytes.
fn take(items: &mut StartItems, part: usize) -> Vec<(String, Vec<u8>)> {
    let mut taken = Vec::new();
    while let Some((name, len)) = items.first() {
        let (name, len) = (name.to_string(), len as usize);
        let mut bytes = Vec::new();
        while bytes.len() < len {
            let chunk = items.read(bytes.len(), part).unwrap();
            assert!(!chunk.is_empty() && chunk.len() <= part);
            bytes.extend(chunk);
        }
        if len == 0 {
            assert_eq!(items.read(usize::MAX, 0).unwrap(), b"");
        }
        taken.push((name, bytes));
    }
    assert!(items.is_empty());
    assert_eq!(items.read(0, part), None);
    taken
}

#[test]
fn a_program_with_a_wine_file_or_a_copied_file_starts_from_the_stored_container() {
    let mut program = entry();
    assert_eq!(why_cold(&program, true, false), None);
    program.render = Some(Backend::Venus);
    program.wine_launch = Some(WineLaunchSpec {
        exe: "/host/winapp/It's an editor.exe".into(),
        workdir: Some("/host/winapp".into()),
        args: vec!["/k".into(), "a=b".into()],
    });
    assert_eq!(why_cold(&program, true, false), None);
}

#[test]
fn each_other_start_names_its_reason() {
    let cold = |change: fn(&mut Entry)| {
        let mut program = entry();
        change(&mut program);
        why_cold(&program, true, false)
    };
    assert_eq!(cold(|e| e.render = Some(Backend::DirectGpu)), Some(Cold::OwnCard));
    assert_eq!(cold(|e| e.render = Some(Backend::Reference)), Some(Cold::Renderer));
    assert_eq!(cold(|e| e.render = Some(Backend::Hardware)), Some(Cold::Renderer));
    assert_eq!(cold(|e| e.nvenc = true), Some(Cold::VideoEncoder));
    assert_eq!(cold(|e| e.vrbus = true), Some(Cold::Headset));
    assert_eq!(cold(|e| e.openvr = Some(OpenVrRuntime::SteamVr)), Some(Cold::Headset));
    assert_eq!(
        cold(|e| e.vr_grant = Some(VrPeerGrant { peer: [10, 0, 0, 2], tcp_port: 9950, udp_ports: None })),
        Some(Cold::Headset)
    );
    assert_eq!(why_cold(&entry(), false, false), Some(Cold::UnknownImage));
    assert_eq!(why_cold(&entry(), true, true), Some(Cold::OtherSize));
}

#[test]
fn the_guest_gets_the_file_before_the_values() {
    let mut program = entry();
    program.wine_launch = Some(WineLaunchSpec {
        exe: "/host/winapp/It's an editor.exe".into(),
        workdir: Some("/host/winapp".into()),
        args: vec!["/k".into(), "a=b".into()],
    });
    let content = vec![7u8; 1000];
    let file = Some(("open/notes.txt", content.as_slice()));
    for part in [1, 7, 1000, 65_536] {
        let taken = take(&mut StartItems::new(&program, file), part);
        assert_eq!(taken[0], ("notes.txt".into(), content.clone()));
        assert_eq!(taken[1].0, VALUES);
        assert_eq!(
            String::from_utf8(taken[1].1.clone()).unwrap(),
            "CRANOS_WINE_EXE=/host/winapp/It's an editor.exe\0CRANOS_WINE_WORKDIR=/host/winapp\0\
             CRANOS_WINE_ARGS=/k a=b\0CRANOS_OPEN_FILE=/work/open/notes.txt\0"
        );
        assert_eq!(taken.len(), 2);
    }
}

#[test]
fn the_start_script_has_the_same_values() {
    let mut program = entry();
    program.nvenc = true;
    program.openvr = Some(OpenVrRuntime::OpenComposite);
    program.wine_launch =
        Some(WineLaunchSpec { exe: "/host/winapp/a.exe".into(), workdir: None, args: Vec::new() });
    let script = program.script_with_open_file(Some("open/notes.txt"));
    for line in [
        "export CRANOS_NVENC=1\n",
        "export CRANVR_OPENVR=opencomposite\n",
        "export CRANOS_WINE_EXE='/host/winapp/a.exe'\n",
        "export CRANOS_OPEN_FILE=/work/open/notes.txt\n",
    ] {
        assert!(script.contains(line), "{line} is not in {script}");
    }
}

#[test]
fn a_plain_program_has_no_start_items() {
    assert!(StartItems::new(&entry(), None).is_empty());
    assert!(StartItems::new(&entry(), Some(("open/../x", b"x"))).is_empty());
}

#[test]
fn an_empty_file_and_a_refused_item_leave_the_queue() {
    let mut items = StartItems::new(&entry(), Some(("open/empty.txt", b"")));
    let taken = take(&mut items, 4096);
    assert_eq!(taken[0], ("empty.txt".into(), Vec::new()));
    assert_eq!(taken[1].1, b"CRANOS_OPEN_FILE=/work/open/empty.txt\0");
    let mut items = StartItems::new(&entry(), Some(("open/big.bin", &[1; 100])));
    assert_eq!(items.read(0, 10).unwrap().len(), 10);
    assert_eq!(items.read(usize::MAX, 0).unwrap(), b"");
    assert_eq!(items.first().unwrap().0, VALUES);
}
