#[path = "../src/hotkey_registration.rs"]
mod hotkey_registration;

use hotkey_registration::register_adapters;
use std::cell::RefCell;

#[test]
fn ordinary_conflict_does_not_skip_other_bindings_or_native_monitor() {
    let events = RefCell::new(Vec::new());
    let report = register_adapters(
        &[0, 1],
        || {
            events.borrow_mut().push("reset");
            Ok(())
        },
        |binding| {
            events
                .borrow_mut()
                .push(if *binding == 0 { "first" } else { "second" });
            if *binding == 0 {
                Err("occupied".into())
            } else {
                Ok(())
            }
        },
        || {
            events.borrow_mut().push("native");
            Ok(())
        },
    );
    assert_eq!(*events.borrow(), ["reset", "first", "second", "native"]);
    assert_eq!(report.global, [Err("occupied".into()), Ok(())]);
    assert_eq!(report.native, Ok(()));
    assert_eq!(report.error().as_deref(), Some("occupied"));
}

#[test]
fn reset_failure_blocks_unsafe_ordinary_changes_but_still_attempts_native() {
    let report = register_adapters(
        &[0, 1],
        || Err("reset failed".into()),
        |_| panic!("ordinary registration ran after reset failure"),
        || Ok(()),
    );
    assert_eq!(
        report.global,
        [Err("reset failed".into()), Err("reset failed".into())]
    );
    assert_eq!(report.native, Ok(()));
    assert_eq!(report.error().as_deref(), Some("reset failed"));
}

#[test]
fn native_failure_does_not_erase_successful_ordinary_results() {
    let report = register_adapters(&[0, 1], || Ok(()), |_| Ok(()), || Err("no tap".into()));
    assert_eq!(report.global, [Ok(()), Ok(())]);
    assert_eq!(report.native, Err("no tap".into()));
    assert_eq!(report.error().as_deref(), Some("no tap"));
}

#[test]
fn all_adapter_errors_are_retained_without_duplicate_reset_messages() {
    let report = register_adapters(
        &[0, 1],
        || Err("reset failed".into()),
        |_| panic!("reset failed"),
        || Err("native failed".into()),
    );
    assert_eq!(
        report.error().as_deref(),
        Some("reset failed; native failed")
    );
}

#[test]
fn empty_bindings_still_runs_reset_and_native_in_order() {
    let events = RefCell::new(Vec::new());
    let report = register_adapters::<&str>(
        &[],
        || {
            events.borrow_mut().push("reset");
            Ok(())
        },
        |_| panic!("register must not run for empty bindings"),
        || {
            events.borrow_mut().push("native");
            Ok(())
        },
    );
    assert_eq!(*events.borrow(), ["reset", "native"]);
    assert!(report.global.is_empty());
    assert_eq!(report.reset, Ok(()));
    assert_eq!(report.native, Ok(()));
    assert_eq!(report.error(), None);

    let failed_reset = register_adapters::<&str>(
        &[],
        || Err("reset failed".into()),
        |_| panic!("register must not run for empty bindings"),
        || Ok(()),
    );
    assert!(failed_reset.global.is_empty());
    assert_eq!(failed_reset.error().as_deref(), Some("reset failed"));
}

#[test]
fn partial_failure_rollback_and_retry_leave_clean_adapter_state() {
    let installed = RefCell::new(Vec::<&'static str>::new());
    let fail_b = std::cell::Cell::new(true);

    let first = register_adapters(
        &["Cmd+1", "Cmd+2", "Cmd+3"],
        || {
            installed.borrow_mut().clear();
            Ok(())
        },
        |binding| {
            if *binding == "Cmd+2" && fail_b.get() {
                Err("occupied".into())
            } else {
                installed.borrow_mut().push(binding);
                Ok(())
            }
        },
        || Ok(()),
    );
    assert_eq!(first.global, [Ok(()), Err("occupied".into()), Ok(())]);
    assert_eq!(first.error().as_deref(), Some("occupied"));
    assert_eq!(*installed.borrow(), ["Cmd+1", "Cmd+3"]);

    // Rollback to last known good set clears partial state cleanly.
    let rollback = register_adapters(
        &["Cmd+1"],
        || {
            installed.borrow_mut().clear();
            Ok(())
        },
        |binding| {
            installed.borrow_mut().push(binding);
            Ok(())
        },
        || Ok(()),
    );
    assert_eq!(rollback.error(), None);
    assert_eq!(*installed.borrow(), ["Cmd+1"]);

    // Subsequent retry succeeds once transient conflict clears.
    fail_b.set(false);
    let retry = register_adapters(
        &["Cmd+1", "Cmd+2", "Cmd+3"],
        || {
            installed.borrow_mut().clear();
            Ok(())
        },
        |binding| {
            installed.borrow_mut().push(binding);
            Ok(())
        },
        || Ok(()),
    );
    assert_eq!(retry.global, [Ok(()), Ok(()), Ok(())]);
    assert_eq!(retry.error(), None);
    assert_eq!(*installed.borrow(), ["Cmd+1", "Cmd+2", "Cmd+3"]);
}

#[test]
fn duplicate_bindings_preserve_per_slot_results_and_deduplicate_errors_in_order() {
    let installed = RefCell::new(std::collections::HashSet::<&'static str>::new());
    let report = register_adapters(
        &["Ctrl+K", "Ctrl+K", "Ctrl+L", "Ctrl+K"],
        || {
            installed.borrow_mut().clear();
            Ok(())
        },
        |binding| {
            if installed.borrow_mut().insert(binding) {
                Ok(())
            } else {
                Err("already registered".into())
            }
        },
        || Ok(()),
    );
    assert_eq!(
        report.global,
        [
            Ok(()),
            Err("already registered".into()),
            Ok(()),
            Err("already registered".into()),
        ]
    );
    assert_eq!(report.error().as_deref(), Some("already registered"));

    let ordered = register_adapters(
        &[0, 1, 2],
        || Ok(()),
        |binding| match binding {
            0 | 2 => Err("occupied".into()),
            _ => Err("invalid".into()),
        },
        || Err("no tap".into()),
    );
    assert_eq!(
        ordered.error().as_deref(),
        Some("occupied; invalid; no tap")
    );
}

#[test]
fn re_registration_is_idempotent_across_repeated_installs() {
    let installed = RefCell::new(std::collections::HashSet::<&'static str>::new());
    let bindings = ["Cmd+Shift+A", "Cmd+Shift+B"];

    for _ in 0..4 {
        let report = register_adapters(
            &bindings,
            || {
                installed.borrow_mut().clear();
                Ok(())
            },
            |binding| {
                if installed.borrow_mut().insert(binding) {
                    Ok(())
                } else {
                    Err("duplicate without reset".into())
                }
            },
            || Ok(()),
        );
        assert_eq!(report.reset, Ok(()));
        assert_eq!(report.global, [Ok(()), Ok(())]);
        assert_eq!(report.native, Ok(()));
        assert_eq!(report.error(), None);
        assert_eq!(installed.borrow().len(), 2);
        assert!(installed.borrow().contains("Cmd+Shift+A"));
        assert!(installed.borrow().contains("Cmd+Shift+B"));
    }
}

#[test]
fn identical_reset_and_native_errors_are_deduplicated() {
    let report = register_adapters(
        &["Cmd+1", "Cmd+2"],
        || Err("permission denied".into()),
        |_| panic!("global registration must not run after reset error"),
        || Err("permission denied".into()),
    );
    assert_eq!(
        report.global,
        [
            Err("permission denied".into()),
            Err("permission denied".into()),
        ]
    );
    assert_eq!(report.native, Err("permission denied".into()));
    assert_eq!(report.error().as_deref(), Some("permission denied"));
}
