use cranos_runtime::{
    lifecycle::{Command, Lifecycle},
    tasks::{Action, Registry, Sensor},
};

#[test]
fn view_detach_keeps_grant_stop_revokes_it_and_restart_rejects_old_commands() {
    let mut one = Lifecycle::register();
    let mut two = Lifecycle::register();
    assert!(one.grant(Sensor::Gpu).is_none());
    let first = one.start();
    let grant = one.grant(Sensor::Gpu).unwrap();
    let surface = one.attach();
    assert_eq!(one.attach(), surface);
    assert_ne!(two.attach(), surface);
    assert_eq!(two.resolve(grant), None);
    let close = Command::Close {
        run: first,
        surface,
    };
    one.status().validate(close).unwrap();
    one.detach();
    assert_eq!(one.resolve(grant), Some(Sensor::Gpu));
    assert_ne!(one.attach(), surface);
    assert!(one.status().validate(close).is_err());
    assert_eq!(one.status().run, Some(first));
    let stop = Command::Stop { run: first };
    one.status().validate(stop).unwrap();
    one.stop();
    assert!(one.resolve(grant).is_none());
    assert_ne!(one.start(), first);
    assert!(one.resolve(grant).is_none());
    assert!(one.status().validate(stop).is_err());
}

#[test]
fn monitor_samples_after_detach_stops_and_rejects_retired_views() {
    let mut tasks = Registry::new();
    let name = "Editor";
    let apply = |tasks: &mut Registry, action| tasks.apply(name, action, 0, |_| Ok(())).unwrap();
    apply(&mut tasks, Action::Run("gpu_c 250 60 1 line"));
    apply(&mut tasks, Action::Open);
    let original = tasks.get(name).unwrap().status();
    let mut native = Lifecycle::register();
    assert_ne!(native.status().handle, original.handle);
    assert_ne!(Some(native.attach()), original.surface);
    apply(&mut tasks, Action::Close);
    let mut reads = 0;
    tasks.tick(250, |source| {
        assert_eq!(source, Sensor::Gpu);
        reads += 1;
        Some(73)
    });
    assert_eq!(reads, 1);
    apply(&mut tasks, Action::Open);
    let reopened = tasks.get(name).unwrap();
    assert_eq!(reopened.peak(), Some(73));
    assert_eq!(reopened.status().run, original.run);
    assert_ne!(reopened.status().surface, original.surface);
    apply(&mut tasks, Action::Stop);
    tasks.tick(750, |_| panic!("stopped monitor read a sensor"));
    apply(&mut tasks, Action::Start);
    let fresh = tasks.get(name).unwrap().status();
    assert_eq!(fresh.handle, original.handle);
    assert_ne!(fresh.run, original.run);
    apply(&mut tasks, Action::Remove);
    apply(&mut tasks, Action::Run("gpu_c 250 60 1 line"));
    assert_ne!(tasks.get(name).unwrap().status().handle, original.handle);
}
