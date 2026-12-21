use std::time::Duration;

#[cfg(any(target_os = "macos", test))]
pub(crate) fn query_with_health_check(
    health: impl Fn() -> Result<(), String>,
    query: impl FnOnce() -> Result<bool, String>,
) -> Result<bool, String> {
    health()?;
    let result = query()?;
    health()?;
    Ok(result)
}

#[cfg(any(target_os = "macos", test))]
pub(crate) fn any_physical_key_pressed(
    keys: impl IntoIterator<Item = u16>,
    mut query: impl FnMut(u16) -> bool,
) -> bool {
    keys.into_iter().any(&mut query)
}

pub(crate) async fn wait_for_release(
    mut is_pressed: impl FnMut() -> Result<bool, String>,
    is_current: impl Fn() -> bool,
    timeout: Duration,
) -> Result<(), String> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if !is_current() {
            return Err("hotkey registration superseded".to_string());
        }
        let pressed = is_pressed()?;
        if !is_current() {
            return Err("hotkey registration superseded".to_string());
        }
        if !pressed {
            return Ok(());
        }
        if tokio::time::Instant::now() >= deadline {
            return Err("Shortcut release could not be confirmed".to_string());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

pub(crate) fn input_monitoring_trusted() -> bool {
    #[cfg(target_os = "macos")]
    {
        #[link(name = "CoreGraphics", kind = "framework")]
        extern "C" {
            fn CGPreflightListenEventAccess() -> bool;
        }
        unsafe { CGPreflightListenEventAccess() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn physical_key_snapshot() -> Result<Vec<u16>, String> {
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
        fn CGEventSourceFlagsState(state_id: i32) -> u64;
    }
    let check_permission = || -> Result<(), String> {
        if input_monitoring_trusted() {
            Ok(())
        } else {
            Err("Shortcut release query requires Input Monitoring permission".into())
        }
    };
    check_permission()?;
    let mut keys: Vec<u16> = (0..128)
        .filter(|key| unsafe { CGEventSourceKeyState(1, *key) })
        .collect();
    if unsafe { CGEventSourceFlagsState(1) } & 0x0080_0000 != 0 && !keys.contains(&63) {
        keys.push(63);
    }
    check_permission()?;
    Ok(keys)
}

pub(crate) fn native_key_pressed() -> Result<bool, String> {
    #[cfg(target_os = "macos")]
    {
        #[link(name = "CoreGraphics", kind = "framework")]
        extern "C" {
            fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
            fn CGEventSourceFlagsState(state_id: i32) -> u64;
        }
        query_with_health_check(
            || {
                if input_monitoring_trusted() {
                    Ok(())
                } else {
                    Err("Shortcut release query requires Input Monitoring permission".to_string())
                }
            },
            || {
                Ok(unsafe {
                    any_physical_key_pressed(0..128, |key| CGEventSourceKeyState(1, key))
                        || CGEventSourceFlagsState(1) & 0x0080_0000 != 0
                })
            },
        )
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
        Ok(unsafe { GetAsyncKeyState(0xA5) < 0 })
    }
    #[cfg(target_os = "linux")]
    {
        let keyboard =
            crate::linux_keyboard::X11Keyboard::connect(&crate::platform::current_session_type())?;
        keyboard.pressed_keys().map(|keys| !keys.is_empty())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Err("Native shortcut release query is unavailable".to_string())
    }
}

pub(crate) fn all_keys_released() -> Result<bool, String> {
    #[cfg(target_os = "macos")]
    {
        physical_key_snapshot().map(|keys| keys.is_empty())
    }
    #[cfg(target_os = "windows")]
    {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::GetAsyncKeyState;
        Ok(!(1..=254).any(|key| unsafe { GetAsyncKeyState(key) < 0 }))
    }
    #[cfg(target_os = "linux")]
    {
        native_key_pressed().map(|pressed| !pressed)
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        Err("Physical key release query is unavailable".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn release_query_rejects_health_lost_during_physical_scan() {
        let healthy = std::cell::Cell::new(true);
        let result = query_with_health_check(
            || {
                if healthy.get() {
                    Ok(())
                } else {
                    Err("monitor unavailable".to_string())
                }
            },
            || {
                healthy.set(false);
                Ok(false)
            },
        );
        assert_eq!(result, Err("monitor unavailable".to_string()));
    }

    #[test]
    fn release_query_does_not_scan_an_unavailable_monitor() {
        let result = query_with_health_check(
            || Err("monitor unavailable".to_string()),
            || panic!("unavailable monitor performed a physical scan"),
        );
        assert_eq!(result, Err("monitor unavailable".to_string()));
    }

    #[test]
    fn physical_release_query_checks_combo_keys_after_the_base_is_up() {
        let mut queried = Vec::new();
        let pressed = any_physical_key_pressed(0..128, |key| {
            queried.push(key);
            key == 56
        });
        assert!(pressed);
        assert!(queried.contains(&49));
        assert!(queried.contains(&56));
        assert!(!any_physical_key_pressed(0..128, |_| false));
    }

    #[tokio::test(start_paused = true)]
    async fn a_generation_changed_during_query_cannot_report_release() {
        let current = std::cell::Cell::new(true);
        let result = wait_for_release(
            || {
                current.set(false);
                Ok(false)
            },
            || current.get(),
            Duration::from_secs(2),
        )
        .await;
        assert_eq!(result.unwrap_err(), "hotkey registration superseded");
    }

    #[tokio::test(start_paused = true)]
    async fn waits_for_observed_release_instead_of_a_fixed_delay() {
        let mut readings = [Ok(true), Ok(true), Ok(false)].into_iter();
        let mut queries = 0;
        wait_for_release(
            || {
                queries += 1;
                readings.next().unwrap()
            },
            || true,
            std::time::Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert_eq!(queries, 3);
    }

    #[tokio::test(start_paused = true)]
    async fn unknown_pressed_and_superseded_states_never_report_release() {
        assert!(
            wait_for_release(|| Err("unknown".into()), || true, Duration::from_secs(2))
                .await
                .is_err()
        );
        assert!(
            wait_for_release(|| Ok(true), || true, Duration::from_secs(2))
                .await
                .is_err()
        );
        let mut queried = false;
        assert_eq!(
            wait_for_release(
                || {
                    queried = true;
                    Ok(false)
                },
                || false,
                Duration::from_secs(2),
            )
            .await
            .unwrap_err(),
            "hotkey registration superseded"
        );
        assert!(!queried);
    }

    #[test]
    fn empty_snapshot_and_multi_keycode_partial_release_behave_accurately() {
        let mut empty_queries = 0;
        assert!(!any_physical_key_pressed(std::iter::empty(), |_| {
            empty_queries += 1;
            true
        }));
        assert_eq!(empty_queries, 0);

        let mut held = std::collections::HashSet::from([49_u16, 56_u16, 63_u16]);
        let mut queried = Vec::new();
        assert!(any_physical_key_pressed(0..128, |key| {
            queried.push(key);
            held.contains(&key)
        }));
        // Short-circuits on the first pressed keycode (49).
        assert_eq!(queried.last().copied(), Some(49));

        // Partial release: base key released, modifiers still held.
        held.remove(&49);
        assert!(any_physical_key_pressed(0..128, |key| held.contains(&key)));

        // Partial release: Shift released, Fn still held.
        held.remove(&56);
        assert!(any_physical_key_pressed(0..128, |key| held.contains(&key)));

        // Final release: snapshot is empty.
        held.remove(&63);
        assert!(!any_physical_key_pressed(0..128, |key| held.contains(&key)));
    }

    #[test]
    fn health_check_propagates_os_unavailable_during_and_after_scan() {
        let health_calls = std::cell::Cell::new(0);
        let result = query_with_health_check(
            || {
                health_calls.set(health_calls.get() + 1);
                Ok(())
            },
            || Err("OS query unavailable".to_string()),
        );
        assert_eq!(result, Err("OS query unavailable".to_string()));
        assert_eq!(health_calls.get(), 1);

        let healthy = std::cell::Cell::new(true);
        let lost_after_pressed = query_with_health_check(
            || {
                if healthy.get() {
                    Ok(())
                } else {
                    Err("monitor lost".to_string())
                }
            },
            || {
                healthy.set(false);
                Ok(true)
            },
        );
        assert_eq!(lost_after_pressed, Err("monitor lost".to_string()));

        assert_eq!(query_with_health_check(|| Ok(()), || Ok(true)), Ok(true));
        assert_eq!(query_with_health_check(|| Ok(()), || Ok(false)), Ok(false));
    }

    #[tokio::test(start_paused = true)]
    async fn wait_for_release_tracks_partial_releases_until_empty_snapshot() {
        let mut snapshots = [
            vec![49_u16, 56_u16, 63_u16],
            vec![56_u16, 63_u16],
            vec![63_u16],
            vec![],
        ]
        .into_iter();
        let mut polls = 0;
        wait_for_release(
            || {
                polls += 1;
                let held = snapshots.next().unwrap();
                Ok(any_physical_key_pressed(0..128, |key| held.contains(&key)))
            },
            || true,
            Duration::from_secs(2),
        )
        .await
        .unwrap();
        assert_eq!(polls, 4);
    }

    #[tokio::test(start_paused = true)]
    async fn wait_for_release_handles_zero_timeout_mid_wait_error_and_superseded_sleep() {
        wait_for_release(|| Ok(false), || true, Duration::ZERO)
            .await
            .unwrap();

        let mut zero_timeout_polls = 0;
        assert_eq!(
            wait_for_release(
                || {
                    zero_timeout_polls += 1;
                    Ok(true)
                },
                || true,
                Duration::ZERO,
            )
            .await
            .unwrap_err(),
            "Shortcut release could not be confirmed"
        );
        assert_eq!(zero_timeout_polls, 1);

        let mut mid_wait_results = [Ok(true), Err("OS unavailable".to_string())].into_iter();
        let mut mid_wait_polls = 0;
        assert_eq!(
            wait_for_release(
                || {
                    mid_wait_polls += 1;
                    mid_wait_results.next().unwrap()
                },
                || true,
                Duration::from_secs(2),
            )
            .await
            .unwrap_err(),
            "OS unavailable"
        );
        assert_eq!(mid_wait_polls, 2);

        let current = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
        let worker_current = current.clone();
        let polls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let worker_polls = polls.clone();
        let waiter = tokio::spawn(async move {
            wait_for_release(
                move || {
                    worker_polls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Ok(true)
                },
                move || worker_current.load(std::sync::atomic::Ordering::SeqCst),
                Duration::from_secs(2),
            )
            .await
        });
        tokio::task::yield_now().await;
        current.store(false, std::sync::atomic::Ordering::SeqCst);
        tokio::time::advance(Duration::from_millis(20)).await;
        assert_eq!(
            waiter.await.unwrap().unwrap_err(),
            "hotkey registration superseded"
        );
        assert_eq!(polls.load(std::sync::atomic::Ordering::SeqCst), 1);
    }
}
