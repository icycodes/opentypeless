#[path = "../src/input_command_queue.rs"]
mod input_command_queue;
#[path = "input_session.rs"]
mod input_session_regression;
#[path = "../src/voice_operation.rs"]
mod voice_operation;
use input_session_regression::input_session;
use opentypeless_lib::retry_audio;

use input_command_queue::InputCommandQueue;
use input_session::{InputAction, InputBinding, InputMode, InputSession, SessionPhase, VoiceRole};
use std::sync::{Arc, Mutex};
use tokio::sync::Notify;
use voice_operation::VoiceOperations;

#[test]
fn input_mode_comes_from_the_same_snapshot_as_the_queued_configuration() {
    let source = include_str!("../src/hotkey.rs");
    let input = source
        .split("fn handle_dictation_input(")
        .nth(1)
        .unwrap()
        .split("fn handle_advanced_role_shortcut(")
        .next()
        .unwrap();
    assert!(!input.contains("current_hotkey_mode(handle)"));
    assert!(input.contains("session.press_committed("));
    let dispatch = source
        .split("fn dispatch_input_actions(")
        .nth(1)
        .unwrap()
        .split("pub(crate) fn recording_input_finished(")
        .next()
        .unwrap();
    assert!(dispatch.contains(".owned_snapshot(session_id, binding.revision)"));
    assert!(dispatch.contains(".cloned()"));
    assert!(!input.contains("cached_input_config()"));
    assert!(!input.contains("session.press("));
}

#[test]
fn ask_uses_the_same_owned_input_and_ordered_worker_as_dictation() {
    let source = include_str!("../src/hotkey.rs");
    let installation = source
        .split("pub(crate) fn stage_input_installation(")
        .nth(1)
        .unwrap()
        .split("pub(crate) fn publish_saved_input_configuration")
        .next()
        .unwrap();
    assert!(installation.contains("HotkeyRole::Ask => VoiceRole::Ask"));
    let worker = source
        .split("pub(crate) fn install_recording_command_queue(")
        .nth(1)
        .unwrap()
        .split("fn dispatch_input_actions(")
        .next()
        .unwrap();
    assert!(worker.contains("start_queued_ask("));
    assert!(worker.contains("stop_queued_ask("));
    assert!(worker.contains("RecordingCommand::Cancel"));
    let input = source
        .split("fn handle_dictation_input(")
        .nth(1)
        .unwrap()
        .split("fn handle_advanced_role_shortcut(")
        .next()
        .unwrap();
    assert!(input.contains("HotkeyRole::Ask => VoiceRole::Ask"));
    assert!(!input.contains("track_auto_press("));
}

#[test]
fn ask_shortcut_can_finish_an_ask_started_outside_the_input_queue() {
    let source = include_str!("../src/hotkey.rs");
    let entry = source
        .split("pub(crate) fn handle_input_binding_event_at(")
        .nth(1)
        .unwrap()
        .split("pub fn handle_shortcut_event(")
        .next()
        .unwrap();
    let ask_entry = entry
        .split("HotkeyRole::Ask => {")
        .nth(1)
        .expect("Ask entry must distinguish an external active Ask");
    assert!(ask_entry.contains("handle_active_ask_input("));
    let compatibility = source
        .split("fn handle_active_ask_input(")
        .nth(1)
        .unwrap()
        .split("pub fn handle_hotkey_role_event(")
        .next()
        .unwrap();
    assert!(compatibility.contains(".shortcut_snapshot()"));
    assert!(compatibility.contains("RecordingCommand::ExternalAskStop"));
    assert!(!compatibility.contains("tauri::async_runtime::spawn("));
}

#[test]
fn cancellation_has_no_separate_configuration_slot_to_invalidate() {
    let source = include_str!("../src/hotkey.rs");
    let invalidation = source
        .split("impl RecordingCommandQueue {")
        .nth(1)
        .unwrap()
        .split("pub(crate) fn shutdown(")
        .next()
        .unwrap();
    assert!(invalidation.contains("session.cancel(session_id)"));
    assert!(!source.contains("start_config"));
}

#[test]
fn rejected_session_claim_stops_initialization_before_reading_session_credentials() {
    let source = include_str!("../src/pipeline.rs");
    let startup = source
        .split("pub(crate) async fn start_with_owned_config(")
        .nth(1)
        .unwrap()
        .split("pub async fn stop(")
        .next()
        .unwrap();
    let rejection = startup
        .find("if !claimed(operation.clone())")
        .expect("startup must reject a cancelled input session");
    assert!(rejection < startup.find("let learning_epoch").unwrap());
    let rejection_body = startup[rejection..]
        .split("let learning_epoch")
        .next()
        .unwrap()
        .split_whitespace()
        .collect::<String>();
    assert!(rejection_body.contains("self.operations.cancel(&operation,"));
    assert!(rejection_body.contains("self.publish_state(PipelineState::Idle)"));
    assert!(rejection_body.contains("returnOk(());"));
}

#[test]
fn queued_start_receives_its_owned_token_without_reading_the_current_recording() {
    let source = include_str!("../src/hotkey.rs");
    let worker = source
        .split("pub(crate) fn install_recording_command_queue(")
        .nth(1)
        .unwrap()
        .split("fn dispatch_input_actions(")
        .next()
        .unwrap();
    assert!(worker.contains(".start_with_owned_config("));
    assert!(!worker.contains(".recording_operation()"));
}

#[test]
fn queued_start_uses_the_captured_configuration_instead_of_loading_latest_settings() {
    let source = include_str!("../src/hotkey.rs");
    let worker = source
        .split("pub(crate) fn install_recording_command_queue(")
        .nth(1)
        .unwrap()
        .split("fn dispatch_input_actions(")
        .next()
        .unwrap();
    assert!(worker.contains(".start_with_owned_config("));
    assert!(!worker.contains(".start_with_options("));
    let pipeline = include_str!("../src/pipeline.rs");
    let startup = pipeline
        .split("pub(crate) async fn start_with_config(")
        .nth(1)
        .expect("missing shared configuration-owned startup")
        .split("pub async fn stop(")
        .next()
        .unwrap();
    assert!(!startup.contains(".load()"));
    assert!(startup.contains("apply_pipeline_start_options(config, options)"));
}

#[tokio::test]
async fn shutdown_releases_the_idle_worker_and_its_captured_resources() {
    let resource = Arc::new(());
    let observer = Arc::downgrade(&resource);
    let queue = InputCommandQueue::new(8, move |_: ()| {
        let resource = resource.clone();
        async move {
            drop(resource);
        }
    });
    queue.flush().await.unwrap();
    queue.shutdown();
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while observer.upgrade().is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("stopped queue retained its worker resources");
}

#[tokio::test]
async fn hold_released_during_queued_start_stops_only_its_reserved_session() {
    let session = Arc::new(Mutex::new(InputSession::default()));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let stopped = Arc::new(Mutex::new(Vec::new()));
    let worker_session = session.clone();
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_stopped = stopped.clone();
    let queue = InputCommandQueue::new(8, move |action| {
        let session = worker_session.clone();
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let stopped = worker_stopped.clone();
        async move {
            if let InputAction::Start { session_id, .. } = action {
                entered.notify_one();
                release.notified().await;
                let actions = session.lock().unwrap().ready(session_id);
                for action in actions {
                    if let InputAction::Stop { session_id } = action {
                        stopped.lock().unwrap().push(session_id);
                        session.lock().unwrap().finish(session_id);
                    }
                }
            }
        }
    });
    let actions = session.lock().unwrap().press(
        InputBinding {
            role: VoiceRole::Dictation,
            binding_id: "Fn".into(),
            mode: InputMode::Hold,
            revision: 1,
        },
        10,
    );
    let session_id = session.lock().unwrap().session_id().unwrap();
    queue.submit(actions.into_iter().next().unwrap()).unwrap();
    entered.notified().await;
    assert!(session.lock().unwrap().release("Fn", 20).is_empty());
    assert_eq!(
        session.lock().unwrap().phase(),
        Some(SessionPhase::Preparing)
    );
    assert!(session.lock().unwrap().commit_bindings(
        2,
        vec![InputBinding {
            role: VoiceRole::Dictation,
            binding_id: "Ctrl+D".into(),
            mode: InputMode::Toggle,
            revision: 2,
        }],
    ));
    session.lock().unwrap().confirm_installation(2);
    release.notify_one();
    queue.flush().await.unwrap();
    assert_eq!(*stopped.lock().unwrap(), [session_id]);
    assert_eq!(session.lock().unwrap().session_id(), None);
    assert_eq!(session.lock().unwrap().active_revision(), Some(2));
}

#[tokio::test]
async fn cancelled_queued_start_cannot_publish_ready_or_stop_a_replacement_session() {
    let session = Arc::new(Mutex::new(InputSession::default()));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let effects = Arc::new(Mutex::new(Vec::new()));
    let worker_session = session.clone();
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_effects = effects.clone();
    let queue = InputCommandQueue::new(8, move |session_id| {
        let session = worker_session.clone();
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let effects = worker_effects.clone();
        async move {
            entered.notify_one();
            release.notified().await;
            effects
                .lock()
                .unwrap()
                .extend(session.lock().unwrap().ready(session_id));
        }
    });
    let binding = InputBinding {
        role: VoiceRole::Dictation,
        binding_id: "Fn".into(),
        mode: InputMode::Hold,
        revision: 1,
    };
    session.lock().unwrap().press(binding.clone(), 10);
    let original = session.lock().unwrap().session_id().unwrap();
    queue.submit(original).unwrap();
    entered.notified().await;
    session.lock().unwrap().cancel(original);
    session.lock().unwrap().release("Fn", 20);
    session.lock().unwrap().press(binding, 30);
    let replacement = session.lock().unwrap().session_id().unwrap();
    release.notify_one();
    queue.flush().await.unwrap();
    assert!(effects.lock().unwrap().is_empty());
    assert_eq!(session.lock().unwrap().session_id(), Some(replacement));
    assert_eq!(
        session.lock().unwrap().phase(),
        Some(SessionPhase::Preparing)
    );
}

#[tokio::test]
async fn delayed_stop_cannot_claim_a_replacement_voice_operation() {
    let operations = VoiceOperations::default();
    let original = operations.begin_if(|| true).unwrap();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let stopped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_operations = operations.clone();
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_stopped = stopped.clone();
    let queue = InputCommandQueue::new(8, move |operation| {
        let operations = worker_operations.clone();
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let stopped = worker_stopped.clone();
        async move {
            entered.notify_one();
            release.notified().await;
            operations.adopt_token_if(&operation, || {
                stopped.store(true, std::sync::atomic::Ordering::SeqCst);
                true
            });
        }
    });
    queue.submit(original).unwrap();
    entered.notified().await;
    operations.abort_current(|| {});
    let replacement = operations.begin_if(|| true).unwrap();
    release.notify_one();
    queue.flush().await.unwrap();
    assert!(!stopped.load(std::sync::atomic::Ordering::SeqCst));
    assert!(!replacement.is_cancelled());
}

#[test]
fn pipeline_cancellation_invalidates_pending_input_before_publishing_idle() {
    let source = include_str!("../src/pipeline.rs");
    let cleanup = source
        .split("fn abort_cleanup(")
        .nth(1)
        .unwrap()
        .split("fn clear_stt_session(")
        .next()
        .unwrap();
    let invalidation = cleanup
        .find("invalidate_pending_recording_commands")
        .unwrap();
    assert!(invalidation < cleanup.find("publish_state(PipelineState::Idle)").unwrap());
}

#[tokio::test]
async fn release_waits_for_the_preceding_start_instead_of_racing_it() {
    let started = Arc::new(Notify::new());
    let released = Arc::new(Notify::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let worker_started = started.clone();
    let worker_released = released.clone();
    let worker_events = events.clone();
    let queue = InputCommandQueue::new(8, move |command: &'static str| {
        let started = worker_started.clone();
        let released = worker_released.clone();
        let events = worker_events.clone();
        async move {
            if command == "start" {
                events.lock().unwrap().push("starting");
                started.notify_one();
                released.notified().await;
            }
            events.lock().unwrap().push(command);
        }
    });
    queue.submit("start").unwrap();
    started.notified().await;
    queue.submit("stop").unwrap();
    assert_eq!(*events.lock().unwrap(), ["starting"]);
    released.notify_one();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), ["starting", "start", "stop"]);
}

#[tokio::test]
async fn invalidated_pending_commands_do_not_run_after_a_new_session() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_events = events.clone();
    let queue = InputCommandQueue::new(8, move |command: &'static str| {
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let events = worker_events.clone();
        async move {
            if command == "start" {
                entered.notify_one();
                release.notified().await;
            }
            events.lock().unwrap().push(command);
        }
    });
    queue.submit("start").unwrap();
    entered.notified().await;
    queue.submit("old-stop").unwrap();
    queue.invalidate();
    queue.submit("new-start").unwrap();
    release.notify_one();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), ["start", "new-start"]);
}

#[tokio::test]
async fn shutdown_rejects_commands_and_drops_pending_work() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_events = events.clone();
    let queue = InputCommandQueue::new(8, move |command: &'static str| {
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let events = worker_events.clone();
        async move {
            entered.notify_one();
            release.notified().await;
            events.lock().unwrap().push(command);
        }
    });
    queue.submit("start").unwrap();
    entered.notified().await;
    queue.submit("stop").unwrap();
    queue.shutdown();
    assert!(queue.submit("after-exit").is_err());
    release.notify_one();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), ["start"]);
}

#[tokio::test]
async fn capacity_limit_applies_backpressure_and_recovers_after_drain() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_events = events.clone();
    let queue = InputCommandQueue::new(2, move |command: u64| {
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let events = worker_events.clone();
        async move {
            if command == 0 {
                entered.notify_one();
                release.notified().await;
            }
            events.lock().unwrap().push(command);
        }
    });

    queue.submit(0).unwrap();
    entered.notified().await;
    queue.submit(1).unwrap();
    queue.submit(2).unwrap();
    assert_eq!(
        queue.submit(3),
        Err("Input command queue is unavailable or full")
    );

    release.notify_one();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), [0, 1, 2]);

    queue.submit(4).unwrap();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), [0, 1, 2, 4]);
}

#[tokio::test]
async fn invalidation_drops_full_backlog_and_restores_capacity_for_new_generation() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_events = events.clone();
    let queue = InputCommandQueue::new(3, move |command: u64| {
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let events = worker_events.clone();
        async move {
            if command == 0 {
                entered.notify_one();
                release.notified().await;
            }
            events.lock().unwrap().push(command);
        }
    });

    queue.submit(0).unwrap();
    entered.notified().await;
    queue.submit(1).unwrap();
    queue.submit(2).unwrap();
    queue.submit(3).unwrap();
    assert_eq!(
        queue.submit(4),
        Err("Input command queue is unavailable or full")
    );

    queue.invalidate();
    queue.invalidate();
    release.notify_one();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), [0]);

    queue.submit(5).unwrap();
    queue.submit(6).unwrap();
    queue.submit(7).unwrap();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), [0, 5, 6, 7]);
}

#[tokio::test]
async fn repeated_invalidate_and_submit_interleavings_preserve_only_latest_generation() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_events = events.clone();
    let queue = InputCommandQueue::new(8, move |command: &'static str| {
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let events = worker_events.clone();
        async move {
            if command == "active" {
                entered.notify_one();
                release.notified().await;
            }
            events.lock().unwrap().push(command);
        }
    });

    queue.submit("active").unwrap();
    entered.notified().await;
    queue.submit("gen1-a").unwrap();
    queue.invalidate();
    queue.submit("gen2-a").unwrap();
    queue.submit("gen2-b").unwrap();
    queue.invalidate();
    queue.submit("gen3-a").unwrap();
    queue.submit("gen3-b").unwrap();

    release.notify_one();
    queue.flush().await.unwrap();
    assert_eq!(*events.lock().unwrap(), ["active", "gen3-a", "gen3-b"]);
}

#[tokio::test]
async fn shutdown_is_idempotent_and_reports_stopped_even_when_full() {
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let events = Arc::new(Mutex::new(Vec::new()));
    let resource = Arc::new(());
    let observer = Arc::downgrade(&resource);
    let worker_entered = entered.clone();
    let worker_release = release.clone();
    let worker_events = events.clone();
    let queue = InputCommandQueue::new(1, move |command: u64| {
        let entered = worker_entered.clone();
        let release = worker_release.clone();
        let events = worker_events.clone();
        let _resource = resource.clone();
        async move {
            if command == 0 {
                entered.notify_one();
                release.notified().await;
            }
            events.lock().unwrap().push(command);
        }
    });

    queue.submit(0).unwrap();
    entered.notified().await;
    queue.submit(1).unwrap();
    assert_eq!(
        queue.submit(2),
        Err("Input command queue is unavailable or full")
    );

    queue.invalidate();
    queue.shutdown();
    queue.shutdown();
    queue.invalidate();
    assert_eq!(queue.submit(3), Err("Input command queue is stopped"));

    release.notify_one();
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while observer.upgrade().is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("stopped queue did not drain and exit");
    assert_eq!(*events.lock().unwrap(), [0]);
    assert_eq!(queue.flush().await, Err("Input command queue is closed"));
    assert_eq!(queue.submit(4), Err("Input command queue is stopped"));
}

struct QueueRng(u64);

impl QueueRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[tokio::test]
async fn seeded_capacity_invalidation_and_shutdown_interleavings_preserve_invariants() {
    for seed in 1_u64..=24 {
        let mut rng = QueueRng(seed);
        let capacity = ((rng.next_u64() % 4) + 1) as usize;
        let resource = Arc::new(());
        let observer = Arc::downgrade(&resource);
        let executed = Arc::new(Mutex::new(Vec::<(u64, u64)>::new()));
        let worker_executed = executed.clone();
        let queue = InputCommandQueue::new(capacity, move |(id, gen): (u64, u64)| {
            let executed = worker_executed.clone();
            let _resource = resource.clone();
            async move {
                tokio::task::yield_now().await;
                executed.lock().unwrap().push((id, gen));
            }
        });

        let mut next_id = 1_u64;
        let mut current_gen = 1_u64;
        let mut stopped = false;
        let mut accepted = Vec::<(u64, u64)>::new();

        for step in 0..48 {
            match rng.next_u64() % 10 {
                0..=5 => {
                    let id = next_id;
                    next_id += 1;
                    let result = queue.submit((id, current_gen));
                    if stopped {
                        assert_eq!(
                            result,
                            Err("Input command queue is stopped"),
                            "seed {seed} step {step}: post-shutdown submit must fail with stopped"
                        );
                    } else if result.is_ok() {
                        accepted.push((id, current_gen));
                    } else {
                        assert_eq!(
                            result,
                            Err("Input command queue is unavailable or full"),
                            "seed {seed} step {step}: unexpected error"
                        );
                    }
                }
                6..=7 => {
                    queue.invalidate();
                    current_gen += 1;
                }
                8 => {
                    if !stopped {
                        queue.flush().await.unwrap();
                    }
                }
                _ => {
                    if step >= 32 && !stopped {
                        queue.shutdown();
                        stopped = true;
                        current_gen += 1;
                    } else {
                        tokio::task::yield_now().await;
                    }
                }
            }
        }

        if !stopped {
            queue.flush().await.unwrap();
            queue.shutdown();
        }
        assert_eq!(
            queue.submit((u64::MAX, current_gen)),
            Err("Input command queue is stopped")
        );

        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while observer.upgrade().is_some() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("worker did not exit after shutdown");

        let ran = executed.lock().unwrap().clone();
        // Every executed command must be strictly increasing in id and non-decreasing in generation,
        // and must have been accepted before shutdown.
        let mut prev_id = 0;
        let mut prev_gen = 0;
        for &(id, gen) in &ran {
            assert!(id > prev_id, "seed {seed}: out-of-order or duplicate id");
            assert!(gen >= prev_gen, "seed {seed}: generation regressed");
            assert!(
                accepted.contains(&(id, gen)),
                "seed {seed}: unaccepted command ran"
            );
            prev_id = id;
            prev_gen = gen;
        }
    }
}

#[tokio::test]
async fn concurrent_producers_invalidation_and_shutdown_never_execute_rejected_work() {
    let executed = Arc::new(Mutex::new(Vec::<u64>::new()));
    let worker_executed = executed.clone();
    let queue = Arc::new(InputCommandQueue::new(4, move |id: u64| {
        let executed = worker_executed.clone();
        async move {
            tokio::task::yield_now().await;
            executed.lock().unwrap().push(id);
        }
    }));

    let accepted = Arc::new(Mutex::new(std::collections::HashSet::<u64>::new()));
    let mut handles = Vec::new();
    for worker_idx in 0..4_u64 {
        let queue = queue.clone();
        let accepted = accepted.clone();
        handles.push(tokio::spawn(async move {
            for i in 0..40_u64 {
                let id = worker_idx * 1000 + i;
                if queue.submit(id).is_ok() {
                    accepted.lock().unwrap().insert(id);
                }
                if i % 7 == 0 {
                    tokio::task::yield_now().await;
                }
            }
        }));
    }

    let ctrl_queue = queue.clone();
    let controller = tokio::spawn(async move {
        for _ in 0..5 {
            tokio::task::yield_now().await;
            ctrl_queue.invalidate();
        }
        tokio::task::yield_now().await;
        ctrl_queue.shutdown();
    });

    for handle in handles {
        handle.await.unwrap();
    }
    controller.await.unwrap();

    assert_eq!(queue.submit(99_999), Err("Input command queue is stopped"));
    let ran = executed.lock().unwrap().clone();
    let accepted = accepted.lock().unwrap();
    let mut seen = std::collections::HashSet::new();
    for id in ran {
        assert!(accepted.contains(&id), "rejected command {id} executed");
        assert!(seen.insert(id), "command {id} executed more than once");
    }
}
