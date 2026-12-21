#[path = "../src/shortcut_event_consumption.rs"]
mod shortcut_event_consumption;
#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
#[path = "../src/shortcut_release.rs"]
mod shortcut_release;

use shortcut_event_consumption::ShortcutEventConsumption;
use std::cell::Cell;
use std::collections::HashMap;

#[test]
fn first_press_uses_the_business_acceptance_result_only_once() {
    let mut state = ShortcutEventConsumption::default();
    let calls = std::cell::Cell::new(0);
    assert!(!state.key_event_with_acceptance(49, true, || {
        calls.set(calls.get() + 1);
        false
    }));
    assert!(!state.key_event_with_acceptance(49, true, || {
        panic!("repeat must not attempt a new business claim")
    }));
    assert!(!state.key_event_with_acceptance(49, false, || {
        panic!("release must use original consumption ownership")
    }));
    assert_eq!(calls.get(), 1);
    assert!(state.key_event_with_acceptance(49, true, || true));
}

#[test]
fn accepted_press_owns_its_repeat_and_release_without_reclaiming_business_state() {
    let mut state = ShortcutEventConsumption::default();
    assert!(state.key_event_with_acceptance(49, true, || true));
    assert!(state.key_event_with_acceptance(49, true, || {
        panic!("repeat cannot dispatch another start")
    }));
    assert!(state.key_event_with_acceptance(49, false, || {
        panic!("release cannot take a replacement session")
    }));
    assert!(!state.key_event_with_acceptance(49, false, || {
        panic!("duplicate release cannot dispatch")
    }));
}

#[test]
fn matched_press_repeat_and_release_are_consumed_as_one_pair() {
    let mut state = ShortcutEventConsumption::default();
    assert!(state.key_event(49, true, true, true));
    assert!(state.key_event(49, true, false, true));
    assert!(state.key_event(49, false, false, true));
    assert!(!state.key_event(49, false, false, true));
}

#[test]
fn unmatched_space_and_other_keys_are_not_consumed() {
    let mut state = ShortcutEventConsumption::default();
    assert!(!state.key_event(49, true, false, true));
    assert!(!state.key_event(49, false, false, true));
    assert!(!state.key_event(0, true, false, true));
}

#[test]
fn editing_pause_does_not_take_ownership_of_a_new_press() {
    let mut state = ShortcutEventConsumption::default();
    assert!(!state.key_event(49, true, true, false));
    assert!(!state.key_event(49, false, true, true));
}

#[test]
fn consumed_press_release_is_still_consumed_after_pause_or_fn_release() {
    let mut state = ShortcutEventConsumption::default();
    assert!(state.key_event(49, true, true, true));
    assert!(state.key_event(49, false, false, false));
    assert!(!state.key_event(49, true, false, true));
}

#[test]
fn resuming_while_an_unconsumed_key_is_held_does_not_take_its_repeat() {
    let mut state = ShortcutEventConsumption::default();
    assert!(!state.key_event(49, true, true, false));
    assert!(!state.key_event(49, true, true, true));
    assert!(!state.key_event(49, false, true, true));
    assert!(state.key_event(49, true, true, true));
}

#[test]
fn multi_keycode_overlapping_modifiers_and_partial_release_stay_isolated() {
    let mut state = ShortcutEventConsumption::default();
    let shift_evals = Cell::new(0);
    let fn_evals = Cell::new(0);
    let space_evals = Cell::new(0);

    assert!(!state.key_event_with_acceptance(56, true, || {
        shift_evals.set(shift_evals.get() + 1);
        false
    }));
    assert!(state.key_event_with_acceptance(63, true, || {
        fn_evals.set(fn_evals.get() + 1);
        true
    }));
    assert!(state.key_event_with_acceptance(49, true, || {
        space_evals.set(space_evals.get() + 1);
        true
    }));

    // Repeats reuse initial ownership without re-evaluating accept closures.
    assert!(!state
        .key_event_with_acceptance(56, true, || { panic!("Shift repeat must not re-evaluate") }));
    assert!(
        state.key_event_with_acceptance(63, true, || { panic!("Fn repeat must not re-evaluate") })
    );
    assert!(state
        .key_event_with_acceptance(49, true, || { panic!("Space repeat must not re-evaluate") }));

    // Partial release of Fn leaves Space and Shift untouched.
    assert!(state
        .key_event_with_acceptance(63, false, || { panic!("Fn release must not re-evaluate") }));
    assert!(state.key_event_with_acceptance(49, true, || {
        panic!("Space repeat after Fn release must not re-evaluate")
    }));
    assert!(!state.key_event_with_acceptance(56, true, || {
        panic!("Shift repeat after Fn release must not re-evaluate")
    }));

    // Re-pressing Fn while Space is still held evaluates Fn fresh.
    assert!(!state.key_event_with_acceptance(63, true, || {
        fn_evals.set(fn_evals.get() + 1);
        false
    }));
    assert_eq!(shift_evals.get(), 1);
    assert_eq!(fn_evals.get(), 2);
    assert_eq!(space_evals.get(), 1);

    // Remaining releases return each key's own ownership decision.
    assert!(state.key_event_with_acceptance(49, false, || {
        panic!("Space release must not re-evaluate")
    }));
    assert!(!state.key_event_with_acceptance(56, false, || {
        panic!("Shift release must not re-evaluate")
    }));
    assert!(!state.key_event_with_acceptance(63, false, || {
        panic!("second Fn release must not re-evaluate")
    }));

    // Stale duplicate releases are suppressed for all keycodes.
    for keycode in [49, 56, 63] {
        assert!(!state.key_event_with_acceptance(keycode, false, || {
            panic!("stale release for {keycode} must not evaluate")
        }));
    }
}

#[test]
fn stale_releases_for_unpressed_keys_never_evaluate_or_leak() {
    let mut state = ShortcutEventConsumption::default();
    for keycode in [0_u16, 49, 56, 63, 127, u16::MAX] {
        assert!(!state.key_event_with_acceptance(keycode, false, || {
            panic!("unpressed release for {keycode} must not evaluate")
        }));
    }
    for keycode in [0_u16, 49, 56, 63, 127, u16::MAX] {
        let called = Cell::new(false);
        assert!(state.key_event_with_acceptance(keycode, true, || {
            called.set(true);
            true
        }));
        assert!(called.get());
        assert!(state
            .key_event_with_acceptance(keycode, false, || { panic!("release must not evaluate") }));
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[test]
fn seeded_property_check_single_eval_stale_suppression_and_no_leaked_keys() {
    let keycodes = [0_u16, 12, 49, 55, 56, 58, 59, 63, 127];
    for seed in 1_u64..=32 {
        let mut rng = SplitMix64(seed);
        let mut state = ShortcutEventConsumption::default();
        let mut model: HashMap<u16, bool> = HashMap::new();

        for _ in 0..256 {
            let keycode = keycodes[(rng.next_u64() as usize) % keycodes.len()];
            let pressed = (rng.next_u64() & 1) == 1;
            let decision = (rng.next_u64() & 1) == 1;
            let eval_count = Cell::new(0);

            let actual = state.key_event_with_acceptance(keycode, pressed, || {
                eval_count.set(eval_count.get() + 1);
                decision
            });

            if pressed {
                if let Some(&expected) = model.get(&keycode) {
                    assert_eq!(eval_count.get(), 0, "seed {seed}: repeat re-evaluated");
                    assert_eq!(actual, expected, "seed {seed}: repeat mismatch");
                } else {
                    assert_eq!(eval_count.get(), 1, "seed {seed}: press must evaluate once");
                    assert_eq!(actual, decision, "seed {seed}: press mismatch");
                    model.insert(keycode, decision);
                }
            } else {
                assert_eq!(eval_count.get(), 0, "seed {seed}: release evaluated");
                let expected = model.remove(&keycode).unwrap_or(false);
                assert_eq!(actual, expected, "seed {seed}: release mismatch");
            }
        }

        // Release every keycode in the universe and verify no leaked keys remain.
        for &keycode in &keycodes {
            let expected = model.remove(&keycode).unwrap_or(false);
            let actual = state.key_event_with_acceptance(keycode, false, || {
                panic!("seed {seed}: cleanup release evaluated")
            });
            assert_eq!(actual, expected);
        }
        assert!(model.is_empty());

        for &keycode in &keycodes {
            let fresh_eval = Cell::new(false);
            assert!(state.key_event_with_acceptance(keycode, true, || {
                fresh_eval.set(true);
                true
            }));
            assert!(
                fresh_eval.get(),
                "seed {seed}: keycode {keycode} leaked in held map"
            );
            assert!(state.key_event_with_acceptance(keycode, false, || {
                panic!("seed {seed}: final release evaluated")
            }));
        }
    }
}
