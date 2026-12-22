//! Deterministic seeded async simulator for the input / hotkey / shortcut-lease FSMs.
//!
//! Exercises the pure-Rust Candidate C modules together under `#[tokio::test(start_paused = true)]`:
//! - `input_session` (`InputSession`)
//! - `input_configuration` (`InputConfiguration`)
//! - `hotkey_controller` (`HotkeySupervisor`)
//! - `shortcut_lease` (`CaptureLeaseState`, `LeasePhase`)
//! - `input_command_queue` (`InputCommandQueue`)
//! - `hotkey_registration` (`register_adapters`)
//! - `shortcut_event_consumption` (`ShortcutEventConsumption`)
//! - `shortcut_release` (`wait_for_release`, `query_with_health_check`, `any_physical_key_pressed`)
//! - `system_input_recovery` (`SystemInputRecovery`)
//!
//! Environment variables:
//! - `SIM_SEED=<u64>`: replay a specific seed in `seeded_single_replay_from_env`
//! - `SIM_TRACE_PATH=<path>`: write JSONL trace lines to `<path>`

#![allow(dead_code)]

#[path = "../src/hotkey_controller.rs"]
mod hotkey_controller;
#[path = "../src/hotkey_registration.rs"]
mod hotkey_registration;
#[path = "../src/input_command_queue.rs"]
mod input_command_queue;
#[path = "../src/input_configuration.rs"]
mod input_configuration;
#[path = "../src/input_session.rs"]
mod input_session;
#[cfg(target_os = "linux")]
#[path = "../src/linux_keyboard.rs"]
mod linux_keyboard;
#[path = "../src/shortcut_event_consumption.rs"]
mod shortcut_event_consumption;
#[path = "../src/shortcut_lease.rs"]
mod shortcut_lease;
#[cfg(target_os = "linux")]
mod platform {
    pub(crate) fn current_session_type() -> String {
        "x11".to_string()
    }
}
#[path = "../src/shortcut_release.rs"]
mod shortcut_release;
#[cfg(target_os = "macos")]
mod output_target_interaction {
    pub(crate) fn invalidate() {}
}
#[path = "../src/system_input_recovery.rs"]
mod system_input_recovery;

use hotkey_controller::{
    BindingRegistration, HotkeySupervisor, HotkeySupervisorState, RecoveryFailure,
    HOTKEY_SUPERVISOR_RETRY_DELAY_SECS,
};
use hotkey_registration::register_adapters;
use input_command_queue::InputCommandQueue;
use input_configuration::InputConfiguration;
use input_session::{InputAction, InputBinding, InputMode, SessionPhase, VoiceRole};
use serde::Serialize;
use shortcut_event_consumption::ShortcutEventConsumption;
use shortcut_lease::{CaptureLease, CaptureLeaseState, LeasePhase};
use shortcut_release::{any_physical_key_pressed, query_with_health_check, wait_for_release};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use system_input_recovery::SystemInputRecovery;

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    fn gen_bool(&mut self, numerator: u64, denominator: u64) -> bool {
        (self.next_u64() % denominator) < numerator
    }
}

// ---------------------------------------------------------------------------
// JSONL Trace Record
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
struct SimTraceEntry {
    seed: u64,
    step: usize,
    virtual_ms: u64,
    op: String,
    supervisor_state: String,
    lease_phase: String,
    session_id: Option<u64>,
    session_phase: Option<String>,
    press_id: Option<u64>,
    active_rev: Option<u64>,
    pending_rev: Option<u64>,
    actions: Vec<String>,
    ok: bool,
}

fn write_trace_jsonl(path: &str, entries: &[SimTraceEntry]) -> std::io::Result<()> {
    let mut file = File::create(path)?;
    for entry in entries {
        let line = serde_json::to_string(entry).unwrap_or_else(|_| "{}".to_string());
        writeln!(file, "{line}")?;
    }
    Ok(())
}

fn format_trace_jsonl(entries: &[SimTraceEntry]) -> String {
    entries
        .iter()
        .map(|entry| serde_json::to_string(entry).unwrap_or_else(|_| "{}".to_string()))
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// Simulation Domain Types & Operations
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct SimFingerprint {
    profile: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SimConfig {
    profile: u8,
    saved_revision: u64,
    bindings: Vec<InputBinding>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SimCommand {
    seq: u64,
    generation_tag: u64,
    kind: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimRegFailure {
    Temporary,
    PermissionRequired,
    InputMonitoringRequired,
    InvalidConfiguration,
    ReleaseUnconfirmed,
}

impl SimRegFailure {
    fn to_recovery_failure(self) -> RecoveryFailure {
        match self {
            Self::Temporary => RecoveryFailure::Temporary,
            Self::PermissionRequired => RecoveryFailure::PermissionRequired,
            Self::InputMonitoringRequired => RecoveryFailure::InputMonitoringRequired,
            Self::InvalidConfiguration => RecoveryFailure::InvalidConfiguration,
            Self::ReleaseUnconfirmed => RecoveryFailure::ReleaseUnconfirmed,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SimOp {
    PressKey {
        binding_idx: usize,
        keycode: u16,
    },
    PressCombo {
        parent_idx: usize,
        combo_idx: usize,
        keycode: u16,
    },
    ReleaseKey {
        binding_idx: usize,
        keycode: u16,
    },
    AdvanceTime {
        delta_ms: u64,
    },
    WorkerReady {
        session_id_offset: i64,
    },
    WorkerFail {
        session_id_offset: i64,
    },
    WorkerFinishStop {
        session_id_offset: i64,
    },
    QueueCancel {
        invalidate: bool,
        post_count: usize,
    },
    AcquireCapture {
        window_label: String,
        capture_id: String,
    },
    WindowCloseOrBlurCapture {
        window_label: String,
    },
    ResumeCapture {
        capture_id: Option<String>,
        release_ok: bool,
        reg_failure: Option<SimRegFailure>,
    },
    UpdateSettings {
        profile: u8,
        reg_ok: bool,
        direct_wake: bool,
        refresh_only: bool,
    },
    SupervisorTick {
        reg_ok: bool,
        trigger_recovery_wake: bool,
    },
    TogglePermissions {
        accessibility: bool,
        input_monitoring: bool,
    },
    MonitorLost,
    ObservePhysicalKeys {
        keys: Option<Vec<u16>>,
    },
    DisablePause,
    Shutdown,
}

/// Controls which known pre-fix bug paths (Bugs 1–5) are exercised or avoided.
///
/// On pre-fix `main`, the default baseline sweep sets `avoid_known_bugs = true`
/// so `cargo test` stays green across >= 2,000 seeds. Once Wave 1/2 fixes land,
/// setting `avoid_known_bugs = false` exercises every path without restriction.
#[derive(Debug, Clone, Copy)]
struct SimOptions {
    avoid_bug1: bool,
    avoid_bug2: bool,
    avoid_bug3: bool,
    avoid_bug4: bool,
    avoid_bug5: bool,
}

impl SimOptions {
    fn baseline_pre_fix() -> Self {
        Self {
            avoid_bug1: true,
            avoid_bug2: true,
            avoid_bug3: true,
            avoid_bug4: true,
            avoid_bug5: true,
        }
    }

    fn unrestricted() -> Self {
        Self {
            avoid_bug1: false,
            avoid_bug2: false,
            avoid_bug3: false,
            avoid_bug4: false,
            avoid_bug5: false,
        }
    }
}

fn binding_catalog(profile: u8, revision: u64) -> Vec<InputBinding> {
    match profile % 3 {
        0 => vec![
            InputBinding {
                role: VoiceRole::Dictation,
                binding_id: "Fn".into(),
                mode: InputMode::Auto,
                revision,
            },
            InputBinding {
                role: VoiceRole::Ask,
                binding_id: "Fn+Space".into(),
                mode: InputMode::Auto,
                revision,
            },
            InputBinding {
                role: VoiceRole::Translate,
                binding_id: "Alt+T".into(),
                mode: InputMode::Hold,
                revision,
            },
            InputBinding {
                role: VoiceRole::Dictation,
                binding_id: "Ctrl+D".into(),
                mode: InputMode::Toggle,
                revision,
            },
            InputBinding {
                role: VoiceRole::EditSelection,
                binding_id: "Ctrl+Shift+E".into(),
                mode: InputMode::Auto,
                revision,
            },
        ],
        1 => vec![
            InputBinding {
                role: VoiceRole::Dictation,
                binding_id: "Fn".into(),
                mode: InputMode::Toggle,
                revision,
            },
            InputBinding {
                role: VoiceRole::Ask,
                binding_id: "Fn+Space".into(),
                mode: InputMode::Toggle,
                revision,
            },
            InputBinding {
                role: VoiceRole::Translate,
                binding_id: "Alt+T".into(),
                mode: InputMode::Auto,
                revision,
            },
            InputBinding {
                role: VoiceRole::Dictation,
                binding_id: "Ctrl+D".into(),
                mode: InputMode::Hold,
                revision,
            },
            InputBinding {
                role: VoiceRole::EditSelection,
                binding_id: "Ctrl+Shift+E".into(),
                mode: InputMode::Hold,
                revision,
            },
        ],
        _ => vec![
            InputBinding {
                role: VoiceRole::Dictation,
                binding_id: "Fn".into(),
                mode: InputMode::Hold,
                revision,
            },
            InputBinding {
                role: VoiceRole::Ask,
                binding_id: "Fn+Space".into(),
                mode: InputMode::Hold,
                revision,
            },
            InputBinding {
                role: VoiceRole::Translate,
                binding_id: "Alt+T".into(),
                mode: InputMode::Toggle,
                revision,
            },
            InputBinding {
                role: VoiceRole::Dictation,
                binding_id: "Ctrl+D".into(),
                mode: InputMode::Auto,
                revision,
            },
            InputBinding {
                role: VoiceRole::EditSelection,
                binding_id: "Ctrl+Shift+E".into(),
                mode: InputMode::Toggle,
                revision,
            },
        ],
    }
}

fn role_name(role: VoiceRole) -> &'static str {
    match role {
        VoiceRole::Dictation => "dictation",
        VoiceRole::Translate => "translate",
        VoiceRole::Ask => "ask",
        VoiceRole::EditSelection => "edit_selection",
    }
}

// ---------------------------------------------------------------------------
// Shadow Model & Combined InputSimHarness
// ---------------------------------------------------------------------------

struct PressRecord {
    press_id: u64,
    binding_id: String,
    role: VoiceRole,
    mode: InputMode,
    started_at_ms: u64,
    started_session: bool,
    session_id_at_press: Option<u64>,
    is_cross_role_stop: bool,
}

struct InputSimHarness {
    seed: u64,
    options: SimOptions,
    virtual_ms: u64,
    step: usize,

    supervisor: HotkeySupervisor,
    shadow_lease: CaptureLeaseState,
    config: InputConfiguration<SimFingerprint, SimConfig>,
    queue: InputCommandQueue<SimCommand>,
    queue_executed: Arc<Mutex<Vec<SimCommand>>>,
    queue_generation: Arc<AtomicU64>,
    queue_stopped: Arc<AtomicBool>,
    next_cmd_seq: u64,
    consumption: ShortcutEventConsumption,
    recovery: SystemInputRecovery,

    // Current saved settings model
    saved_revision: u64,
    current_profile: u8,
    saved_config: SimConfig,
    accessibility: bool,
    input_monitoring: bool,
    physical_keys: Option<Vec<u16>>,
    suspended: bool,
    stopped: bool,
    resume_release_required: bool,
    active_reservation: Option<u64>,

    // Invariant tracking state
    max_session_id: u64,
    max_press_id: u64,
    active_session_owner_role: Option<VoiceRole>,
    active_session_owned_snapshot: Option<(u64, u64, SimConfig)>,
    active_press_record: Option<PressRecord>,
    shown_guides: BTreeSet<u64>,
    hidden_guides: BTreeSet<u64>,
    visible_guides: BTreeSet<u64>,
    /// Tracks whether `finish()` occurred while a press owned by that session was still held.
    finished_session_press: Option<(String, VoiceRole, u64)>,
    /// Tracks consecutive failed supervisor ticks while `next_retry_delay().is_some()`.
    stalled_failed_ticks: usize,

    trace: Vec<SimTraceEntry>,
}

impl InputSimHarness {
    fn new(seed: u64, options: SimOptions) -> Self {
        let queue_executed = Arc::new(Mutex::new(Vec::new()));
        let queue_generation = Arc::new(AtomicU64::new(1));
        let queue_stopped = Arc::new(AtomicBool::new(false));

        let worker_executed = queue_executed.clone();
        let queue = InputCommandQueue::new(32, move |cmd: SimCommand| {
            let executed = worker_executed.clone();
            async move {
                executed.lock().unwrap().push(cmd);
            }
        });

        let initial_bindings = binding_catalog(0, 1);
        let initial_config = SimConfig {
            profile: 0,
            saved_revision: 1,
            bindings: initial_bindings.clone(),
        };

        let supervisor = HotkeySupervisor::default();
        supervisor.observe_accessibility(true);
        supervisor.observe_input_monitoring(true);

        let mut config = InputConfiguration::<SimFingerprint, SimConfig>::default();
        let gen = supervisor.begin_registration_attempt();
        let binding_regs: Vec<BindingRegistration> = initial_bindings
            .iter()
            .enumerate()
            .map(|(index, b)| BindingRegistration {
                role: role_name(b.role).to_string(),
                index,
                error: None,
            })
            .collect();
        let installed_ids: Vec<String> = initial_bindings
            .iter()
            .map(|b| b.binding_id.clone())
            .collect();
        assert!(supervisor.record_binding_results(gen, binding_regs));
        assert!(config.stage_installation(
            gen,
            SimFingerprint { profile: 0 },
            initial_bindings,
            installed_ids,
        ));
        assert!(supervisor.record_registration_result(gen, None, || {}));
        assert!(supervisor.publish_registered_configuration(gen, || {
            let published = config.publish_saved_revision(
                gen,
                1,
                &SimFingerprint { profile: 0 },
                initial_config.clone(),
            );
            assert!(published);
        }));

        Self {
            seed,
            options,
            virtual_ms: 0,
            step: 0,
            supervisor,
            shadow_lease: CaptureLeaseState::default(),
            config,
            queue,
            queue_executed,
            queue_generation,
            queue_stopped,
            next_cmd_seq: 0,
            consumption: ShortcutEventConsumption::default(),
            recovery: SystemInputRecovery::default(),
            saved_revision: 1,
            current_profile: 0,
            saved_config: initial_config,
            accessibility: true,
            input_monitoring: true,
            physical_keys: Some(Vec::new()),
            suspended: false,
            stopped: false,
            resume_release_required: false,
            active_reservation: None,
            max_session_id: 0,
            max_press_id: 0,
            active_session_owner_role: None,
            active_session_owned_snapshot: None,
            active_press_record: None,
            shown_guides: BTreeSet::new(),
            hidden_guides: BTreeSet::new(),
            visible_guides: BTreeSet::new(),
            finished_session_press: None,
            stalled_failed_ticks: 0,
            trace: Vec::new(),
        }
    }

    fn current_bindings(&self) -> &[InputBinding] {
        &self.saved_config.bindings
    }

    fn binding_at(&self, idx: usize) -> InputBinding {
        let bindings = self.current_bindings();
        bindings[idx % bindings.len()].clone()
    }

    fn resolve_session_id(&self, offset: i64) -> u64 {
        let base = self
            .config
            .session_id()
            .unwrap_or(self.max_session_id.max(1));
        if offset < 0 {
            base.saturating_sub(offset.unsigned_abs())
        } else {
            base.saturating_add(offset as u64)
        }
    }

    fn record_actions(&mut self, actions: &[InputAction]) -> Result<(), String> {
        for action in actions {
            match action {
                InputAction::Start {
                    session_id,
                    binding,
                } => {
                    if *session_id <= self.max_session_id {
                        return Err(format!(
                            "I1 violation: non-monotonic session_id {session_id} <= {}",
                            self.max_session_id
                        ));
                    }
                    self.max_session_id = *session_id;
                    self.active_session_owner_role = Some(binding.role);
                    if let Some(snap) = self.config.owned_snapshot(*session_id, binding.revision) {
                        self.active_session_owned_snapshot =
                            Some((*session_id, binding.revision, snap.clone()));
                    }
                }
                InputAction::Stop { .. } | InputAction::Cancel { .. } => {}
                InputAction::ShowGuide { press_id } => {
                    if !self.shown_guides.insert(*press_id) {
                        return Err(format!(
                            "I7 violation: duplicate ShowGuide for press_id {press_id}"
                        ));
                    }
                    self.visible_guides.insert(*press_id);
                }
                InputAction::HideGuide { press_id } => {
                    if !self.shown_guides.contains(press_id) {
                        return Err(format!(
                            "I7 violation: HideGuide for never-shown press_id {press_id}"
                        ));
                    }
                    if !self.hidden_guides.insert(*press_id) {
                        return Err(format!(
                            "I7 violation: duplicate HideGuide for press_id {press_id}"
                        ));
                    }
                    self.visible_guides.remove(press_id);
                }
            }
        }
        Ok(())
    }

    fn check_global_invariants(&mut self) -> Result<(), String> {
        // I1: Monotonic session_id and press_id
        if let Some(sid) = self.config.session_id() {
            if sid < self.max_session_id {
                return Err(format!(
                    "I1 violation: active session_id {sid} regressed below {}",
                    self.max_session_id
                ));
            }
            self.max_session_id = self.max_session_id.max(sid);
        }
        if let Some(pid) = self.config.press_id() {
            if pid < self.max_press_id {
                return Err(format!(
                    "I1 violation: active press_id {pid} regressed below {}",
                    self.max_press_id
                ));
            }
            self.max_press_id = self.max_press_id.max(pid);
        }

        // I1: Stale ready/finish/cancel/long_press_due never mutate newer sessions
        let stale_sid = self.max_session_id.saturating_add(99);
        let stale_pid = self.max_press_id.saturating_add(99);
        let before_sid = self.config.session_id();
        let before_phase = self.config.phase();
        let before_pid = self.config.press_id();
        if !self.config.ready(stale_sid).is_empty()
            || self.config.finish(stale_sid)
            || self.config.cancel(stale_sid)
            || !self
                .config
                .long_press_due(stale_pid, self.virtual_ms)
                .is_empty()
        {
            return Err("I1 violation: stale session/press id was accepted".into());
        }
        if self.config.session_id() != before_sid
            || self.config.phase() != before_phase
            || self.config.press_id() != before_pid
        {
            return Err("I1 violation: stale event mutated active session/press".into());
        }

        // I3: Cross-role stop preserves original session_binding().role until finish
        if let (Some(expected_role), Some(binding)) = (
            self.active_session_owner_role,
            self.config.session_binding(),
        ) {
            if binding.role != expected_role {
                return Err(format!(
                    "I3 violation: active session role changed from {expected_role:?} to {:?}",
                    binding.role
                ));
            }
        }
        if self.config.session_id().is_none() {
            self.active_session_owner_role = None;
            self.active_session_owned_snapshot = None;
        }

        // I3: Post-finish held press must suppress replay (Bug 1 check)
        if !self.options.avoid_bug1 {
            if let Some((ref binding_id, role, _pid)) = self.finished_session_press {
                if self.config.session_id().is_none()
                    && self.config.owns_press_binding(binding_id, role)
                    && !self.config.owns_suppressed_release(binding_id, role)
                {
                    return Err(format!(
                        "I3 violation (Bug 1): post-finish held press ({binding_id}, {role:?}) is NOT suppressed"
                    ));
                }
            }
        }

        // I4: LeasePhase != Ready => actions_allowed / role_actions_allowed / capture_allows_registration false
        let lease_phase = self.shadow_lease.phase();
        if lease_phase != LeasePhase::Ready {
            if self.supervisor.actions_allowed() {
                return Err(format!(
                    "I4 violation: actions_allowed() is true during lease phase {lease_phase:?}"
                ));
            }
            for role in ["dictation", "translate", "ask", "edit_selection"] {
                if self.supervisor.role_actions_allowed(role) {
                    return Err(format!(
                        "I4 violation: role_actions_allowed({role}) is true during lease phase {lease_phase:?}"
                    ));
                }
            }
            if self.supervisor.capture_allows_registration() {
                return Err(format!(
                    "I4 violation: capture_allows_registration() is true during lease phase {lease_phase:?}"
                ));
            }
            if self.supervisor.session_completion_allowed() {
                return Err(format!(
                    "I4 violation: session_completion_allowed() is true during lease phase {lease_phase:?}"
                ));
            }
        }

        // I4: Stale generation never commits
        let stale_gen = self.supervisor.snapshot().generation.saturating_add(50);
        if self
            .supervisor
            .record_binding_results(stale_gen, Vec::new())
            || self
                .supervisor
                .record_registration_result(stale_gen, None, || {})
            || self
                .supervisor
                .finish_capture_registration(stale_gen, None, None, || {})
            || self.supervisor.fail_capture_recovery(
                stale_gen,
                None,
                "stale".into(),
                RecoveryFailure::Temporary,
                || {},
            )
            || self
                .supervisor
                .observe_release_for_recovery(stale_gen, Some(false))
            || self
                .supervisor
                .publish_registered_configuration(stale_gen, || {})
            || self
                .supervisor
                .observe_input_for_generation(stale_gen, || {})
            || self
                .supervisor
                .record_monitor_failure(stale_gen, "stale".into())
        {
            return Err("I4 violation: stale supervisor generation was accepted".into());
        }

        // I5: Active session owned_snapshot remains immutable
        if let Some((sid, rev, ref expected_cfg)) = self.active_session_owned_snapshot {
            if self.config.session_id() == Some(sid) {
                let actual = self.config.owned_snapshot(sid, rev);
                if actual != Some(expected_cfg) {
                    return Err(format!(
                        "I5 violation: owned_snapshot({sid}, {rev}) mutated or disappeared while session active"
                    ));
                }
            }
        }

        // I5: Pending bindings must not activate while blocked; reserve_installation/needs_installation
        // must respect installation_blocked_bindings (Bug 5 check) and requires_release_observation
        if !self.stopped && self.active_reservation.is_none() {
            let has_blocked_binding = self
                .current_bindings()
                .iter()
                .any(|b| self.config.owns_installation_blocked_release(&b.binding_id));
            let fp = SimFingerprint {
                profile: self.current_profile.wrapping_add(1),
            };
            if self.config.requires_release_observation()
                && (!self.options.avoid_bug5 || !has_blocked_binding)
                && self.config.needs_installation(&fp)
            {
                return Err(
                    "I5 violation (Bug 5): needs_installation() returned true while requires_release_observation() is true"
                        .into(),
                );
            }
            if !self.options.avoid_bug5 && has_blocked_binding {
                if let Some(res) = self.config.reserve_installation() {
                    self.config.release_installation(res);
                    return Err(
                        "I5 violation (Bug 5): reserve_installation() succeeded while installation_blocked_bindings is non-empty"
                            .into(),
                    );
                }
            }
        }

        // I6: Command queue executed commands must never contain invalidated or post-shutdown commands
        {
            let executed = self.queue_executed.lock().unwrap();
            let current_gen = self.queue_generation.load(Ordering::SeqCst);
            for cmd in executed.iter() {
                if cmd.generation_tag > current_gen {
                    return Err(format!(
                        "I6 violation: command seq={} had future generation {}",
                        cmd.seq, cmd.generation_tag
                    ));
                }
            }
        }

        Ok(())
    }

    async fn step_and_check(&mut self, op: &SimOp) -> Result<(), String> {
        self.step += 1;
        let mut step_actions: Vec<String> = Vec::new();
        let result = self.execute_op(op, &mut step_actions).await;
        let check_result = match result {
            Ok(()) => self.check_global_invariants(),
            Err(err) => Err(err),
        };

        let snap = self.supervisor.snapshot();
        self.trace.push(SimTraceEntry {
            seed: self.seed,
            step: self.step,
            virtual_ms: self.virtual_ms,
            op: format!("{op:?}"),
            supervisor_state: format!("{:?}", snap.state),
            lease_phase: format!("{:?}", self.shadow_lease.phase()),
            session_id: self.config.session_id(),
            session_phase: self.config.phase().map(|p| format!("{p:?}")),
            press_id: self.config.press_id(),
            active_rev: self.config.active_revision(),
            pending_rev: self.config.pending_revision(),
            actions: step_actions,
            ok: check_result.is_ok(),
        });

        check_result
    }

    async fn execute_op(
        &mut self,
        op: &SimOp,
        step_actions: &mut Vec<String>,
    ) -> Result<(), String> {
        match op {
            SimOp::PressKey {
                binding_idx,
                keycode,
            } => {
                let binding = self.binding_at(*binding_idx);
                let allowed = self
                    .supervisor
                    .role_actions_allowed(role_name(binding.role));

                // Exercise I6 ShortcutEventConsumption: acceptance evaluated at most once per press
                let mut eval_count = 0usize;
                let first_consume =
                    self.consumption
                        .key_event_with_acceptance(*keycode, true, || {
                            eval_count += 1;
                            allowed
                        });
                let repeat_consume =
                    self.consumption
                        .key_event_with_acceptance(*keycode, true, || {
                            eval_count += 1;
                            !allowed
                        });
                if eval_count > 1 || first_consume != repeat_consume {
                    return Err(format!(
                        "I6 violation: ShortcutEventConsumption evaluated acceptance {eval_count} times or diverged ({first_consume} vs {repeat_consume})"
                    ));
                }

                if !allowed {
                    return Ok(());
                }

                let prev_session_id = self.config.session_id();
                let prev_phase = self.config.phase();
                let prev_press_id = self.config.press_id();
                let prev_session_binding = self.config.session_binding().cloned();
                let was_idle = prev_session_id.is_none();

                let actions =
                    self.config
                        .press_committed(&binding.binding_id, binding.role, self.virtual_ms);
                for a in &actions {
                    step_actions.push(format!("{a:?}"));
                }
                self.record_actions(&actions)?;

                let new_press_id = self.config.press_id();
                let press_accepted = new_press_id.is_some() && new_press_id != prev_press_id;

                if press_accepted {
                    let started_session = actions
                        .iter()
                        .any(|a| matches!(a, InputAction::Start { .. }));
                    let is_cross_role_stop = prev_session_binding.as_ref().is_some_and(|sb| {
                        sb.binding_id != binding.binding_id || sb.role != binding.role
                    });
                    self.active_press_record = Some(PressRecord {
                        press_id: new_press_id.unwrap(),
                        binding_id: binding.binding_id.clone(),
                        role: binding.role,
                        mode: binding.mode,
                        started_at_ms: self.virtual_ms,
                        started_session,
                        session_id_at_press: self.config.session_id(),
                        is_cross_role_stop,
                    });

                    // I2 checks on accepted press
                    if was_idle {
                        match (binding.role, binding.mode) {
                            (VoiceRole::Ask, _) | (_, InputMode::Hold) | (_, InputMode::Toggle) => {
                                if !started_session {
                                    return Err(format!(
                                        "I2 violation: press for ({:?}, {:?}) when idle did not emit Start",
                                        binding.role, binding.mode
                                    ));
                                }
                            }
                            (_, InputMode::Auto) => {
                                if started_session {
                                    return Err(format!(
                                        "I2 violation: Auto press for {:?} when idle unexpectedly emitted Start on press",
                                        binding.role
                                    ));
                                }
                            }
                        }
                    } else if let Some(ref sb) = prev_session_binding {
                        if is_cross_role_stop {
                            // I3: EditSelection excluded from cross-role stop
                            if sb.role == VoiceRole::EditSelection
                                || binding.role == VoiceRole::EditSelection
                            {
                                return Err(
                                    "I3 violation: EditSelection participated in cross-role stop"
                                        .into(),
                                );
                            }
                        } else if prev_phase == Some(SessionPhase::Recording) {
                            let stopped = actions
                                .iter()
                                .any(|a| matches!(a, InputAction::Stop { .. }));
                            if (binding.role == VoiceRole::Ask || binding.mode == InputMode::Toggle)
                                && !stopped
                            {
                                return Err(format!(
                                    "I2 violation: second press for ({:?}, {:?}) while Recording did not emit Stop",
                                    binding.role, binding.mode
                                ));
                            }
                        }
                    }
                }
            }

            SimOp::PressCombo {
                parent_idx,
                combo_idx,
                keycode,
            } => {
                let parent = self.binding_at(*parent_idx);
                let combo = self.binding_at(*combo_idx);
                let allowed = self.supervisor.role_actions_allowed(role_name(combo.role));
                if !allowed {
                    return Ok(());
                }

                // If avoiding Bug 4, do not call press_combo_committed when an Auto parent
                // press is active AND a release barrier (pending_bindings + unconfirmed keys) would reject press().
                let has_auto_parent_press = self.active_press_record.as_ref().is_some_and(|p| {
                    p.binding_id == parent.binding_id
                        && p.mode == InputMode::Auto
                        && self.config.press_id() == Some(p.press_id)
                });
                let release_barrier_active = self.config.session_id().is_none()
                    && (self.resume_release_required
                        || (self.config.pending_revision().is_some()
                            && self.physical_keys.as_ref().is_none_or(|k| !k.is_empty())));
                if self.options.avoid_bug4 && has_auto_parent_press && release_barrier_active {
                    return Ok(());
                }

                let _ = self.consumption.key_event(*keycode, true, true, allowed);
                let prev_press_id = self.config.press_id();

                let actions = self.config.press_combo_committed(
                    &parent.binding_id,
                    &combo.binding_id,
                    combo.role,
                    self.virtual_ms,
                );
                for a in &actions {
                    step_actions.push(format!("{a:?}"));
                }
                self.record_actions(&actions)?;

                // I5 (Bug 4 check): If an Auto parent press was active and the combo press was
                // rejected by a release barrier (no new press and no session), the parent press
                // MUST NOT have been dropped!
                if !self.options.avoid_bug4
                    && has_auto_parent_press
                    && release_barrier_active
                    && self.config.press_id().is_none()
                    && self.config.session_id().is_none()
                {
                    return Err(format!(
                        "I5 violation (Bug 4): press_combo_committed dropped Auto parent press ({prev_press_id:?}) before release-barrier check"
                    ));
                }

                if let Some(new_pid) = self.config.press_id() {
                    if Some(new_pid) != prev_press_id {
                        let started_session = actions
                            .iter()
                            .any(|a| matches!(a, InputAction::Start { .. }));
                        self.active_press_record = Some(PressRecord {
                            press_id: new_pid,
                            binding_id: combo.binding_id.clone(),
                            role: combo.role,
                            mode: combo.mode,
                            started_at_ms: self.virtual_ms,
                            started_session,
                            session_id_at_press: self.config.session_id(),
                            is_cross_role_stop: false,
                        });
                    }
                } else {
                    self.active_press_record = None;
                }
            }

            SimOp::ReleaseKey {
                binding_idx,
                keycode,
            } => {
                let binding = self.binding_at(*binding_idx);
                let _ = self.consumption.key_event(*keycode, false, false, false);

                let prev_press = self.active_press_record.as_ref().map(|p| {
                    (
                        p.press_id,
                        p.binding_id.clone(),
                        p.role,
                        p.mode,
                        p.started_at_ms,
                        p.started_session,
                        p.session_id_at_press,
                    )
                });
                let prev_session_id = self.config.session_id();
                let prev_phase = self.config.phase();
                let was_suppressed = self
                    .config
                    .owns_suppressed_release(&binding.binding_id, binding.role);
                let was_guide_visible = prev_press
                    .as_ref()
                    .is_some_and(|(pid, ..)| self.visible_guides.contains(pid));
                let was_blocked_install = self
                    .config
                    .owns_installation_blocked_release(&binding.binding_id);

                let actions = self.config.release(&binding.binding_id, self.virtual_ms);
                for a in &actions {
                    step_actions.push(format!("{a:?}"));
                }
                self.record_actions(&actions)?;

                if self.config.press_id().is_none() {
                    self.active_press_record = None;
                    self.finished_session_press = None;
                }

                // I2 checks on release (when it actually released our tracked press, not blocked install)
                if !was_blocked_install {
                    if let Some((pid, bid, role, mode, started_at, started_sess, sess_at_press)) =
                        prev_press
                    {
                        if bid == binding.binding_id && self.config.press_id() != Some(pid) {
                            let held_ms = self.virtual_ms.saturating_sub(started_at);
                            if was_guide_visible {
                                if !actions.contains(&InputAction::HideGuide { press_id: pid }) {
                                    return Err(format!(
                                        "I7 violation: releasing press {pid} with visible guide did not emit HideGuide"
                                    ));
                                }
                            } else if !was_suppressed
                                && prev_session_id.is_none()
                                && role != VoiceRole::Ask
                            {
                                // Auto non-Ask release < 600ms starts session; >= 600ms does not
                                if mode == InputMode::Auto
                                    && held_ms < 600
                                    && sess_at_press.is_none()
                                {
                                    let started = actions
                                        .iter()
                                        .any(|a| matches!(a, InputAction::Start { .. }));
                                    if !started && !self.stopped {
                                        return Err(format!(
                                            "I2 violation: Auto non-Ask release <600ms ({held_ms}ms) did not emit Start"
                                        ));
                                    }
                                }
                            } else if !was_suppressed
                                && prev_session_id.is_some()
                                && prev_phase == Some(SessionPhase::Recording)
                                && mode == InputMode::Hold
                                && role != VoiceRole::Ask
                                && sess_at_press == prev_session_id
                            {
                                let stopped = actions
                                    .iter()
                                    .any(|a| matches!(a, InputAction::Stop { .. }));
                                if !stopped {
                                    return Err(
                                        "I2 violation: Hold release while Recording did not emit Stop"
                                            .into(),
                                    );
                                }
                            } else if !was_suppressed
                                && started_sess
                                && role == VoiceRole::Dictation
                                && mode == InputMode::Toggle
                                && held_ms >= 600
                                && prev_session_id.is_some()
                                && prev_phase == Some(SessionPhase::Recording)
                                && sess_at_press == prev_session_id
                            {
                                let cancelled = actions
                                    .iter()
                                    .any(|a| matches!(a, InputAction::Cancel { .. }));
                                if !cancelled {
                                    return Err(
                                        "I2 violation: Toggle Dictation release >=600ms did not emit Cancel"
                                            .into(),
                                    );
                                }
                            }
                        }
                    }
                }
            }

            SimOp::AdvanceTime { delta_ms } => {
                let delta = (*delta_ms).clamp(1, 5_000);
                tokio::time::advance(Duration::from_millis(delta)).await;
                self.virtual_ms = self.virtual_ms.saturating_add(delta);

                // If a press has a due guide_delay == Some(0), fire long_press_due
                if let Some(pid) = self.config.press_id() {
                    if self.config.guide_delay(pid, self.virtual_ms) == Some(0) {
                        let actions = self.config.long_press_due(pid, self.virtual_ms);
                        for a in &actions {
                            step_actions.push(format!("{a:?}"));
                        }
                        self.record_actions(&actions)?;
                    }
                }
            }

            SimOp::WorkerReady { session_id_offset } => {
                let sid = self.resolve_session_id(*session_id_offset);
                let actions = self.config.ready(sid);
                for a in &actions {
                    step_actions.push(format!("{a:?}"));
                }
                self.record_actions(&actions)?;
            }

            SimOp::WorkerFail { session_id_offset } => {
                let sid = self.resolve_session_id(*session_id_offset);
                if self.options.avoid_bug1
                    && self.config.session_id() == Some(sid)
                    && self.config.press_id().is_some()
                {
                    // Avoid Bug 1: only finish while press is held if it's a Toggle-started press or cross-role stop
                    let is_safe_for_bug1 = self.active_press_record.as_ref().is_some_and(|p| {
                        p.is_cross_role_stop || (p.started_session && p.mode == InputMode::Toggle)
                    });
                    if !is_safe_for_bug1 {
                        return Ok(());
                    }
                }
                let held_press = self.active_press_record.as_ref().and_then(|p| {
                    (self.config.press_id() == Some(p.press_id)
                        && self.config.session_id() == Some(sid))
                    .then(|| (p.binding_id.clone(), p.role, p.press_id))
                });
                let finished = self.config.cancel(sid);
                if finished {
                    step_actions.push(format!("WorkerFail({sid})"));
                    if let Some(hp) = held_press {
                        self.finished_session_press = Some(hp);
                    }
                }
            }

            SimOp::WorkerFinishStop { session_id_offset } => {
                let sid = self.resolve_session_id(*session_id_offset);
                if self.options.avoid_bug1
                    && self.config.session_id() == Some(sid)
                    && self.config.press_id().is_some()
                {
                    let is_safe_for_bug1 = self.active_press_record.as_ref().is_some_and(|p| {
                        p.is_cross_role_stop || (p.started_session && p.mode == InputMode::Toggle)
                    });
                    if !is_safe_for_bug1 {
                        return Ok(());
                    }
                }
                let held_press = self.active_press_record.as_ref().and_then(|p| {
                    (self.config.press_id() == Some(p.press_id)
                        && self.config.session_id() == Some(sid))
                    .then(|| (p.binding_id.clone(), p.role, p.press_id))
                });
                let finished = self.config.finish(sid);
                if finished {
                    step_actions.push(format!("WorkerFinishStop({sid})"));
                    if let Some(hp) = held_press {
                        self.finished_session_press = Some(hp);
                    }
                }
            }

            SimOp::QueueCancel {
                invalidate,
                post_count,
            } => {
                let count = (*post_count).min(4);
                let gen_before = self.queue_generation.load(Ordering::SeqCst);
                let mut submitted_before_invalidate = Vec::new();
                for _ in 0..count {
                    self.next_cmd_seq += 1;
                    let cmd = SimCommand {
                        seq: self.next_cmd_seq,
                        generation_tag: gen_before,
                        kind: "input",
                    };
                    let res = self.queue.submit(cmd.clone());
                    if self.queue_stopped.load(Ordering::SeqCst) {
                        if res.is_ok() {
                            return Err(
                                "I6 violation: InputCommandQueue accepted submit() after shutdown"
                                    .into(),
                            );
                        }
                    } else if res.is_ok() {
                        submitted_before_invalidate.push(cmd.seq);
                    }
                }
                if *invalidate {
                    self.queue.invalidate();
                    self.queue_generation.fetch_add(1, Ordering::SeqCst);
                    step_actions.push("QueueInvalidate".into());
                }
                if !self.queue_stopped.load(Ordering::SeqCst) {
                    let _ = self.queue.flush().await;
                }
            }

            SimOp::AcquireCapture {
                window_label,
                capture_id,
            } => {
                let res = self.supervisor.acquire_capture(window_label, capture_id);
                let shadow_res = self.shadow_lease.acquire(window_label, capture_id);
                if res.is_ok() != shadow_res.is_ok() && !self.stopped {
                    return Err(format!(
                        "I4 violation: supervisor.acquire_capture ({res:?}) diverged from CaptureLeaseState ({shadow_res:?})"
                    ));
                }
                if res.is_ok() {
                    self.config.suspend();
                    self.suspended = true;
                    self.resume_release_required = true;
                    step_actions.push(format!("AcquireCapture({capture_id})"));
                }
            }

            SimOp::WindowCloseOrBlurCapture { window_label } => {
                let released = self.supervisor.release_capture_window(window_label);
                let shadow_released = self.shadow_lease.release_current_window(window_label);
                if released != shadow_released && !self.stopped {
                    return Err(format!(
                        "I4 violation: release_capture_window diverged ({released:?} vs {shadow_released:?})"
                    ));
                }
                if let Some(lease) = released {
                    step_actions.push(format!("WindowCloseCapture({})", lease.capture_id));
                }
            }

            SimOp::ResumeCapture {
                capture_id,
                release_ok,
                reg_failure,
            } => {
                // If avoiding Bug 2, don't fail capture recovery with Temporary (which enters (Failed, LeasePhase::Failed))
                let effective_failure = if self.options.avoid_bug2
                    && matches!(reg_failure, Some(SimRegFailure::Temporary))
                {
                    None
                } else {
                    *reg_failure
                };

                let res = self.supervisor.begin_capture_resume(capture_id.as_deref());
                let shadow_res = if self.stopped {
                    Err("stopped".into())
                } else {
                    self.shadow_lease.begin_resume(capture_id.as_deref())
                };
                if res.is_ok() != shadow_res.is_ok() {
                    return Err(format!(
                        "I4 violation: begin_capture_resume diverged ({res:?} vs {shadow_res:?})"
                    ));
                }
                let Ok((lease_gen, sup_gen)) = res else {
                    return Ok(());
                };

                // Exercise shortcut_release::wait_for_release & query_with_health_check
                let mut polls = 0usize;
                let release_check = wait_for_release(
                    || {
                        polls += 1;
                        query_with_health_check(
                            || {
                                if self.input_monitoring {
                                    Ok(())
                                } else {
                                    Err("Input Monitoring required".into())
                                }
                            },
                            || {
                                let pressed = any_physical_key_pressed(
                                    self.physical_keys.clone().unwrap_or_default(),
                                    |_| !*release_ok,
                                );
                                Ok(pressed || (!*release_ok && polls >= 1))
                            },
                        )
                    },
                    || {
                        lease_gen.map_or(self.supervisor.is_current_generation(sup_gen), |lg| {
                            self.supervisor.capture_recovery_is_current(lg)
                        })
                    },
                    Duration::from_millis(40),
                )
                .await;

                if let Err(err) = release_check {
                    let failure_kind = if !self.input_monitoring {
                        RecoveryFailure::InputMonitoringRequired
                    } else {
                        RecoveryFailure::ReleaseUnconfirmed
                    };
                    let ok = self.supervisor.fail_capture_recovery(
                        sup_gen,
                        lease_gen,
                        err.clone(),
                        failure_kind,
                        || {},
                    );
                    if let Some(lg) = lease_gen {
                        let _ = self.shadow_lease.recovery_failed(lg, err);
                    }
                    if ok {
                        step_actions.push(format!("ResumeCaptureFailed({failure_kind:?})"));
                    }
                    return Ok(());
                }

                if let Some(lg) = lease_gen {
                    assert!(self.supervisor.confirm_capture_released(lg, Some(false)));
                    assert!(self.shadow_lease.confirm_released(lg, Some(false)));
                }

                // Exercise hotkey_registration::register_adapters
                let bindings = self.current_bindings().to_vec();
                let report = register_adapters(
                    &bindings,
                    || Ok(()),
                    |_| Ok(()),
                    || match effective_failure {
                        Some(SimRegFailure::Temporary) => Err("temporary adapter error".into()),
                        Some(SimRegFailure::PermissionRequired) => {
                            Err("accessibility permission required".into())
                        }
                        Some(SimRegFailure::InputMonitoringRequired) => {
                            Err("input monitoring required".into())
                        }
                        Some(SimRegFailure::InvalidConfiguration) => {
                            Err("invalid configuration".into())
                        }
                        Some(SimRegFailure::ReleaseUnconfirmed) => {
                            Err("release unconfirmed".into())
                        }
                        None => Ok(()),
                    },
                );

                if let Some(fail) = effective_failure {
                    let err_msg = report.error().unwrap_or_else(|| "capture failure".into());
                    let rf = fail.to_recovery_failure();
                    let ok = self.supervisor.fail_capture_recovery(
                        sup_gen,
                        lease_gen,
                        err_msg.clone(),
                        rf,
                        || {},
                    );
                    if let Some(lg) = lease_gen {
                        let _ = self.shadow_lease.recovery_failed(lg, err_msg);
                    }
                    if ok {
                        step_actions.push(format!("ResumeCaptureRegFailed({rf:?})"));
                    }
                } else {
                    let binding_regs: Vec<BindingRegistration> = bindings
                        .iter()
                        .enumerate()
                        .map(|(index, b)| BindingRegistration {
                            role: role_name(b.role).to_string(),
                            index,
                            error: None,
                        })
                        .collect();
                    let _ = self
                        .supervisor
                        .record_binding_results(sup_gen, binding_regs);
                    let ok = self.supervisor.finish_capture_registration(
                        sup_gen,
                        lease_gen,
                        None,
                        || {},
                    );
                    if let Some(lg) = lease_gen {
                        let _ = self.shadow_lease.finish_registration(lg, None);
                    }
                    if ok {
                        let obs_actions = self.config.observe_physical_keys(Some(Vec::new()));
                        for a in &obs_actions {
                            step_actions.push(format!("{a:?}"));
                        }
                        self.record_actions(&obs_actions)?;
                        if self.config.press_id().is_none() {
                            self.active_press_record = None;
                            self.finished_session_press = None;
                        }
                        self.physical_keys = Some(Vec::new());
                        self.resume_release_required = false;
                        self.config.resume();
                        self.suspended = false;
                        self.stalled_failed_ticks = 0;
                        step_actions.push("ResumeCaptureOk".into());
                    }
                }
            }

            SimOp::UpdateSettings {
                profile,
                reg_ok,
                direct_wake,
                refresh_only,
            } => {
                if self.stopped {
                    return Ok(());
                }
                let new_profile = profile % 3;
                self.saved_revision += 1;
                let rev = self.saved_revision;
                let bindings = binding_catalog(new_profile, rev);
                let new_cfg = SimConfig {
                    profile: new_profile,
                    saved_revision: rev,
                    bindings: bindings.clone(),
                };
                let fp = SimFingerprint {
                    profile: new_profile,
                };

                if *refresh_only && new_profile == self.current_profile {
                    let refreshed = self
                        .config
                        .refresh_saved_snapshot(rev, &fp, new_cfg.clone());
                    if refreshed {
                        self.saved_config = new_cfg;
                        step_actions.push(format!("RefreshSnapshot(rev={rev})"));
                    }
                    return Ok(());
                }

                // I4 (Bug 3 check): direct wake_for_settings_change() while Disabled or !capture_allows_registration()
                if *direct_wake {
                    let before_snap = self.supervisor.snapshot();
                    let capture_allowed = self.supervisor.capture_allows_registration();
                    let should_be_protected = matches!(
                        before_snap.state,
                        HotkeySupervisorState::Disabled
                            | HotkeySupervisorState::Stopped
                            | HotkeySupervisorState::WaitingRelease
                    ) || !capture_allowed;

                    if self.options.avoid_bug3 && should_be_protected {
                        return Ok(());
                    }

                    let _new_gen = self.supervisor.wake_for_settings_change();
                    let after_snap = self.supervisor.snapshot();
                    if should_be_protected && after_snap.state != before_snap.state {
                        return Err(format!(
                            "I4 violation (Bug 3): wake_for_settings_change() overwrote {:?} (capture_allowed={capture_allowed}) to {:?}",
                            before_snap.state, after_snap.state
                        ));
                    }
                    step_actions.push(format!(
                        "WakeSettings({:?}->{:?})",
                        before_snap.state, after_snap.state
                    ));
                    return Ok(());
                }

                if !self.supervisor.settings_registration_allowed() {
                    return Ok(());
                }
                if self.options.avoid_bug5 && self.config.requires_release_observation() {
                    return Ok(());
                }

                let Some(reservation) = self.config.reserve_installation() else {
                    return Ok(());
                };
                self.active_reservation = Some(reservation);

                let gen = self.supervisor.wake_for_settings_change();
                let installed_ids: Vec<String> =
                    bindings.iter().map(|b| b.binding_id.clone()).collect();
                let binding_regs: Vec<BindingRegistration> = bindings
                    .iter()
                    .enumerate()
                    .map(|(index, b)| BindingRegistration {
                        role: role_name(b.role).to_string(),
                        index,
                        error: (!*reg_ok).then(|| "reg failed".to_string()),
                    })
                    .collect();

                let _ = self.supervisor.record_binding_results(gen, binding_regs);
                if *reg_ok {
                    let staged =
                        self.config
                            .stage_installation(gen, fp.clone(), bindings, installed_ids);
                    let recorded = self.supervisor.record_registration_result(gen, None, || {});
                    if staged && recorded {
                        self.supervisor.publish_registered_configuration(gen, || {
                            if self
                                .config
                                .publish_saved_revision(gen, rev, &fp, new_cfg.clone())
                            {
                                self.current_profile = new_profile;
                                self.saved_config = new_cfg.clone();
                            }
                        });
                        step_actions.push(format!("UpdateSettingsOk(profile={new_profile})"));
                    }
                } else {
                    let _ = self.supervisor.record_registration_result(
                        gen,
                        Some("settings registration error".into()),
                        || {},
                    );
                    step_actions.push("UpdateSettingsFail".into());
                }

                self.config.release_installation(reservation);
                self.active_reservation = None;
            }

            SimOp::SupervisorTick {
                reg_ok,
                trigger_recovery_wake,
            } => {
                if self.stopped {
                    return Ok(());
                }

                // Exercise SystemInputRecovery wake/wait
                let delay = self
                    .supervisor
                    .next_retry_delay()
                    .unwrap_or(Duration::from_secs(HOTKEY_SUPERVISOR_RETRY_DELAY_SECS));
                if *trigger_recovery_wake {
                    self.recovery.request();
                }
                let started = tokio::time::Instant::now();
                self.recovery.wait(delay).await;
                let elapsed_ms = started.elapsed().as_millis() as u64;
                self.virtual_ms = self.virtual_ms.saturating_add(elapsed_ms);

                let scanned_gen = self.supervisor.snapshot().generation;
                let physically_pressed = self.physical_keys.as_ref().map(|k| !k.is_empty());

                self.supervisor
                    .observe_input_monitoring(self.input_monitoring);
                self.supervisor.observe_accessibility(self.accessibility);
                let mut observed_actions = Vec::new();
                self.supervisor
                    .observe_input_for_generation(scanned_gen, || {
                        let actions = self
                            .config
                            .observe_physical_keys(self.physical_keys.clone());
                        if self.physical_keys.as_ref().is_some_and(Vec::is_empty) {
                            self.resume_release_required = false;
                        }
                        observed_actions = actions;
                    });
                for a in &observed_actions {
                    step_actions.push(format!("{a:?}"));
                }
                self.record_actions(&observed_actions)?;
                if self.config.press_id().is_none() {
                    self.active_press_record = None;
                    self.finished_session_press = None;
                }
                self.supervisor
                    .observe_release_for_recovery(scanned_gen, physically_pressed);

                // Model lib.rs:1723-1742 capture recovery check
                if let Some(lease) = self.supervisor.permission_recovery_capture().or_else(|| {
                    self.supervisor
                        .release_recovery_capture_for(scanned_gen, physically_pressed)
                }) {
                    self.recover_capture_lease(lease, *reg_ok, step_actions)?;
                    return Ok(());
                }

                // Model lib.rs:1743-1748 gate
                if !self.supervisor.capture_allows_registration() {
                    // Check I4 Liveness (Bug 2): If supervisor is Failed with next_retry_delay.is_some()
                    // and lease is Failed (no active capture window), supervisor is deadlocked!
                    let snap = self.supervisor.snapshot();
                    if snap.state == HotkeySupervisorState::Failed
                        && self.supervisor.next_retry_delay().is_some()
                        && self.shadow_lease.phase() == LeasePhase::Failed
                    {
                        self.stalled_failed_ticks += 1;
                        if !self.options.avoid_bug2 && self.stalled_failed_ticks >= 2 {
                            return Err(
                                "I4 Liveness violation (Bug 2): permanent recovery deadlock in (HotkeySupervisorState::Failed, LeasePhase::Failed)"
                                    .into(),
                            );
                        }
                    }
                    return Ok(());
                }

                if self.supervisor.snapshot().state == HotkeySupervisorState::WaitingRelease {
                    return Ok(());
                }

                // Check busy
                if self.config.session_id().is_some() || self.config.press_id().is_some() {
                    return Ok(());
                }

                // Check pending publication
                let fp = SimFingerprint {
                    profile: self.current_profile,
                };
                if let Some(gen) = self.config.pending_publication(&fp) {
                    if self.supervisor.publish_registered_configuration(gen, || {
                        let _ = self.config.publish_saved_revision(
                            gen,
                            self.saved_revision,
                            &fp,
                            self.saved_config.clone(),
                        );
                    }) {
                        step_actions.push(format!("SupervisorPublish(gen={gen})"));
                        return Ok(());
                    }
                }

                // Retry failed registration
                if self.options.avoid_bug5 && self.config.requires_release_observation() {
                    return Ok(());
                }
                let Some(reservation) = self.config.reserve_installation() else {
                    return Ok(());
                };
                self.active_reservation = Some(reservation);
                if let Some(gen) = self.supervisor.begin_retry_registration_attempt() {
                    let bindings = self.current_bindings().to_vec();
                    let installed_ids: Vec<String> =
                        bindings.iter().map(|b| b.binding_id.clone()).collect();
                    let binding_regs: Vec<BindingRegistration> = bindings
                        .iter()
                        .enumerate()
                        .map(|(index, b)| BindingRegistration {
                            role: role_name(b.role).to_string(),
                            index,
                            error: (!*reg_ok).then(|| "retry failed".to_string()),
                        })
                        .collect();
                    let _ = self.supervisor.record_binding_results(gen, binding_regs);
                    if *reg_ok {
                        let _ = self.config.stage_installation(
                            gen,
                            fp.clone(),
                            bindings,
                            installed_ids,
                        );
                        let _ = self.supervisor.record_registration_result(gen, None, || {});
                        self.supervisor.publish_registered_configuration(gen, || {
                            let _ = self.config.publish_saved_revision(
                                gen,
                                self.saved_revision,
                                &fp,
                                self.saved_config.clone(),
                            );
                        });
                        self.stalled_failed_ticks = 0;
                        step_actions.push(format!("SupervisorRetryOk(gen={gen})"));
                    } else {
                        let _ = self.supervisor.record_registration_result(
                            gen,
                            Some("retry failed".into()),
                            || {},
                        );
                        step_actions.push(format!("SupervisorRetryFail(gen={gen})"));
                    }
                }
                self.config.release_installation(reservation);
                self.active_reservation = None;
            }

            SimOp::TogglePermissions {
                accessibility,
                input_monitoring,
            } => {
                self.accessibility = *accessibility;
                self.input_monitoring = *input_monitoring;
                self.supervisor.observe_accessibility(*accessibility);
                self.supervisor.observe_input_monitoring(*input_monitoring);
                step_actions.push(format!(
                    "Permissions(acc={accessibility},im={input_monitoring})"
                ));
            }

            SimOp::MonitorLost => {
                let snap = self.supervisor.snapshot();
                if self
                    .supervisor
                    .record_monitor_failure(snap.generation, "monitor lost".into())
                {
                    if let Some(rev) = self.config.active_revision() {
                        let _ = self.config.monitor_lost(rev);
                        self.resume_release_required = true;
                        self.physical_keys = None;
                    }
                    step_actions.push("MonitorLost".into());
                }
            }

            SimOp::ObservePhysicalKeys { keys } => {
                self.physical_keys = keys.clone();
                let actions = self.config.observe_physical_keys(keys.clone());
                if keys.as_ref().is_some_and(Vec::is_empty) {
                    self.resume_release_required = false;
                }
                for a in &actions {
                    step_actions.push(format!("{a:?}"));
                }
                self.record_actions(&actions)?;
                if self.config.press_id().is_none() {
                    self.active_press_record = None;
                    self.finished_session_press = None;
                }
            }

            SimOp::DisablePause => {
                let _ = self.supervisor.disable();
                self.config.suspend();
                self.suspended = true;
                self.resume_release_required = true;
                step_actions.push("DisablePause".into());
            }

            SimOp::Shutdown => {
                self.stopped = true;
                self.supervisor.shutdown();
                self.config.shutdown();
                self.queue.shutdown();
                self.queue_stopped.store(true, Ordering::SeqCst);
                self.active_reservation = None;
                self.active_press_record = None;
                self.active_session_owner_role = None;
                self.active_session_owned_snapshot = None;
                self.finished_session_press = None;
                step_actions.push("Shutdown".into());
            }
        }
        Ok(())
    }

    fn recover_capture_lease(
        &mut self,
        lease: CaptureLease,
        reg_ok: bool,
        step_actions: &mut Vec<String>,
    ) -> Result<(), String> {
        let Ok((lease_gen, sup_gen)) = self
            .supervisor
            .begin_capture_resume(Some(lease.capture_id.as_str()))
        else {
            return Ok(());
        };
        let _ = self
            .shadow_lease
            .begin_resume(Some(lease.capture_id.as_str()));
        if let Some(lg) = lease_gen {
            let _ = self.supervisor.confirm_capture_released(lg, Some(false));
            let _ = self.shadow_lease.confirm_released(lg, Some(false));
        }
        if reg_ok {
            let bindings = self.current_bindings().to_vec();
            let binding_regs: Vec<BindingRegistration> = bindings
                .iter()
                .enumerate()
                .map(|(index, b)| BindingRegistration {
                    role: role_name(b.role).to_string(),
                    index,
                    error: None,
                })
                .collect();
            let _ = self
                .supervisor
                .record_binding_results(sup_gen, binding_regs);
            let _ = self
                .supervisor
                .finish_capture_registration(sup_gen, lease_gen, None, || {});
            if let Some(lg) = lease_gen {
                let _ = self.shadow_lease.finish_registration(lg, None);
            }
            let obs_actions = self.config.observe_physical_keys(Some(Vec::new()));
            for a in &obs_actions {
                step_actions.push(format!("{a:?}"));
            }
            self.record_actions(&obs_actions)?;
            if self.config.press_id().is_none() {
                self.active_press_record = None;
                self.finished_session_press = None;
            }
            self.physical_keys = Some(Vec::new());
            self.resume_release_required = false;
            self.config.resume();
            self.suspended = false;
            self.stalled_failed_ticks = 0;
            step_actions.push("SupervisorCaptureRecoveryOk".into());
        } else {
            let err = "recovery failed".to_string();
            let _ = self.supervisor.fail_capture_recovery(
                sup_gen,
                lease_gen,
                err.clone(),
                RecoveryFailure::Temporary,
                || {},
            );
            if let Some(lg) = lease_gen {
                let _ = self.shadow_lease.recovery_failed(lg, err);
            }
            step_actions.push("SupervisorCaptureRecoveryFail".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Deterministic Operation Generator
// ---------------------------------------------------------------------------

fn generate_ops(seed: u64, len: usize, options: SimOptions) -> Vec<SimOp> {
    let mut rng = SplitMix64::new(seed);
    let mut ops = Vec::with_capacity(len);
    let mut capture_counter = 0u64;
    let mut last_capture_id: Option<String> = None;

    for i in 0..len {
        // Reserve shutdown only for the very end occasionally
        if i + 1 == len && rng.gen_bool(1, 5) {
            ops.push(SimOp::Shutdown);
            continue;
        }
        let choice = rng.gen_range(100);
        let op = match choice {
            0..=17 => SimOp::PressKey {
                binding_idx: rng.gen_range(5),
                keycode: [63, 49, 17, 2, 14][rng.gen_range(5)],
            },
            18..=24 => SimOp::PressCombo {
                parent_idx: 0,
                combo_idx: 1,
                keycode: 49,
            },
            25..=40 => SimOp::ReleaseKey {
                binding_idx: rng.gen_range(5),
                keycode: [63, 49, 17, 2, 14][rng.gen_range(5)],
            },
            41..=52 => SimOp::AdvanceTime {
                delta_ms: [50, 200, 350, 600, 750, 1500, 3100][rng.gen_range(7)],
            },
            53..=60 => SimOp::WorkerReady {
                session_id_offset: if rng.gen_bool(4, 5) { 0 } else { -1 },
            },
            61..=65 => SimOp::WorkerFail {
                session_id_offset: if rng.gen_bool(4, 5) { 0 } else { -1 },
            },
            66..=72 => SimOp::WorkerFinishStop {
                session_id_offset: if rng.gen_bool(4, 5) { 0 } else { 1 },
            },
            73..=77 => SimOp::QueueCancel {
                invalidate: rng.gen_bool(1, 2),
                post_count: rng.gen_range(4),
            },
            78..=81 => {
                capture_counter += 1;
                let id = format!("cap-{capture_counter}");
                last_capture_id = Some(id.clone());
                SimOp::AcquireCapture {
                    window_label: if rng.gen_bool(9, 10) {
                        "main".into()
                    } else {
                        "other".into()
                    },
                    capture_id: id,
                }
            }
            82..=84 => SimOp::WindowCloseOrBlurCapture {
                window_label: "main".into(),
            },
            85..=88 => {
                let failure = if rng.gen_bool(3, 4) {
                    None
                } else {
                    Some(match rng.gen_range(5) {
                        0 => SimRegFailure::Temporary,
                        1 => SimRegFailure::PermissionRequired,
                        2 => SimRegFailure::InputMonitoringRequired,
                        3 => SimRegFailure::InvalidConfiguration,
                        _ => SimRegFailure::ReleaseUnconfirmed,
                    })
                };
                SimOp::ResumeCapture {
                    capture_id: last_capture_id.clone(),
                    release_ok: rng.gen_bool(4, 5),
                    reg_failure: failure,
                }
            }
            89..=92 => SimOp::UpdateSettings {
                profile: rng.gen_range(3) as u8,
                reg_ok: rng.gen_bool(4, 5),
                direct_wake: !options.avoid_bug3 && rng.gen_bool(1, 3),
                refresh_only: rng.gen_bool(1, 3),
            },
            93..=95 => SimOp::SupervisorTick {
                reg_ok: rng.gen_bool(4, 5),
                trigger_recovery_wake: rng.gen_bool(1, 2),
            },
            96 => SimOp::TogglePermissions {
                accessibility: rng.gen_bool(4, 5),
                input_monitoring: rng.gen_bool(4, 5),
            },
            97 => SimOp::MonitorLost,
            98 => SimOp::ObservePhysicalKeys {
                keys: match rng.gen_range(3) {
                    0 => Some(Vec::new()),
                    1 => Some(vec![63]),
                    _ => None,
                },
            },
            _ => SimOp::DisablePause,
        };
        ops.push(op);
    }
    ops
}

// ---------------------------------------------------------------------------
// Execution & Two-Pass ddmin Shrinker
// ---------------------------------------------------------------------------

async fn run_ops(
    seed: u64,
    ops: &[SimOp],
    options: SimOptions,
) -> Result<Vec<SimTraceEntry>, (String, Vec<SimTraceEntry>)> {
    let mut harness = InputSimHarness::new(seed, options);
    for op in ops {
        if let Err(err) = harness.step_and_check(op).await {
            return Err((err, harness.trace));
        }
    }
    Ok(harness.trace)
}

/// Two-pass ddmin shrinker over an arbitrary async check predicate:
/// 1. Chunk deletion (`k = 2, 4, 8, ...`)
/// 2. 1-op deletion pass to fixpoint
async fn ddmin_shrink_with<F, Fut>(
    original_ops: &[SimOp],
    mut check: F,
) -> (Vec<SimOp>, String, Vec<SimTraceEntry>)
where
    F: FnMut(Vec<SimOp>) -> Fut,
    Fut: std::future::Future<Output = Result<Vec<SimTraceEntry>, (String, Vec<SimTraceEntry>)>>,
{
    let mut best = original_ops.to_vec();
    let (mut last_err, mut last_trace) = match check(best.clone()).await {
        Ok(trace) => return (best, "no failure reproduced".into(), trace),
        Err(failure) => failure,
    };

    // Pass 1: chunk deletion
    let mut n = 2usize;
    while best.len() >= 2 && n <= best.len() {
        let chunk_size = best.len().div_ceil(n);
        let mut reduced = false;
        let mut start = 0usize;
        while start < best.len() {
            let end = (start + chunk_size).min(best.len());
            let mut candidate = Vec::with_capacity(best.len() - (end - start));
            candidate.extend_from_slice(&best[..start]);
            candidate.extend_from_slice(&best[end..]);
            if !candidate.is_empty() {
                if let Err((err, trace)) = check(candidate.clone()).await {
                    best = candidate;
                    last_err = err;
                    last_trace = trace;
                    n = n.saturating_sub(1).max(2);
                    reduced = true;
                    break;
                }
            }
            start = end;
        }
        if !reduced {
            if n == best.len() {
                break;
            }
            n = (n * 2).min(best.len());
        }
    }

    // Pass 2: 1-op deletion pass to fixpoint
    loop {
        let mut reduced = false;
        let mut i = best.len();
        while i > 0 {
            i -= 1;
            if best.len() <= 1 {
                break;
            }
            let mut candidate = best.clone();
            candidate.remove(i);
            if let Err((err, trace)) = check(candidate.clone()).await {
                best = candidate;
                last_err = err;
                last_trace = trace;
                reduced = true;
            }
        }
        if !reduced {
            break;
        }
    }

    (best, last_err, last_trace)
}

async fn ddmin_shrink(
    seed: u64,
    original_ops: &[SimOp],
    options: SimOptions,
) -> (Vec<SimOp>, String, Vec<SimTraceEntry>) {
    ddmin_shrink_with(original_ops, |ops| async move {
        run_ops(seed, &ops, options).await
    })
    .await
}

async fn run_seed_and_assert(seed: u64, steps: usize, options: SimOptions) {
    let ops = generate_ops(seed, steps, options);
    match run_ops(seed, &ops, options).await {
        Ok(trace) => {
            if let Ok(path) = std::env::var("SIM_TRACE_PATH") {
                let _ = write_trace_jsonl(&path, &trace);
            }
        }
        Err((err, _)) => {
            let (shrunk_ops, shrunk_err, shrunk_trace) = ddmin_shrink(seed, &ops, options).await;
            if let Ok(path) = std::env::var("SIM_TRACE_PATH") {
                let _ = write_trace_jsonl(&path, &shrunk_trace);
            }
            panic!(
                "Seed {seed} failed!\nOriginal error: {err}\nShrunk error: {shrunk_err}\nMinimal ops ({} -> {}):\n{:#?}\nShrunk JSONL:\n{}",
                ops.len(),
                shrunk_ops.len(),
                shrunk_ops,
                format_trace_jsonl(&shrunk_trace)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Baseline Passing Tests (Green on Pre-Fix `main`)
// ---------------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn seeded_single_replay_from_env() {
    let seed = std::env::var("SIM_SEED")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0xC0DE_2026_0001);
    run_seed_and_assert(seed, 80, SimOptions::baseline_pre_fix()).await;
}

#[tokio::test(start_paused = true)]
async fn baseline_sweep_2000_seeds() {
    let options = SimOptions::baseline_pre_fix();
    for seed in 1..=2_000u64 {
        run_seed_and_assert(seed, 48, options).await;
    }
}

#[tokio::test(start_paused = true)]
async fn ddmin_shrinker_reduces_synthetic_bug_sequence() {
    // Verify the two-pass ddmin shrinker collapses a 7-op sequence with a synthetic
    // invariant violation (independent of any production bug) down to its 2 minimal ops.
    let noisy_ops = vec![
        SimOp::AdvanceTime { delta_ms: 100 },
        SimOp::QueueCancel {
            invalidate: true,
            post_count: 2,
        },
        SimOp::AcquireCapture {
            window_label: "main".into(),
            capture_id: "cap-shrink".into(),
        },
        SimOp::AdvanceTime { delta_ms: 250 },
        SimOp::TogglePermissions {
            accessibility: true,
            input_monitoring: true,
        },
        SimOp::UpdateSettings {
            profile: 1,
            reg_ok: true,
            direct_wake: true,
            refresh_only: false,
        },
        SimOp::AdvanceTime { delta_ms: 500 },
    ];
    let (shrunk, err, trace) = ddmin_shrink_with(&noisy_ops, |ops| async move {
        let mut trace = run_ops(42, &ops, SimOptions::unrestricted()).await?;
        let saw_capture = trace
            .iter()
            .position(|entry| entry.op.starts_with("AcquireCapture"));
        let saw_update = saw_capture.and_then(|idx| {
            trace[idx + 1..]
                .iter()
                .position(|entry| entry.op.starts_with("UpdateSettings"))
                .map(|offset| idx + 1 + offset)
        });
        if let Some(fail_idx) = saw_update {
            trace[fail_idx].ok = false;
            trace.truncate(fail_idx + 1);
            return Err((
                "synthetic invariant violation: UpdateSettings after AcquireCapture".into(),
                trace,
            ));
        }
        Ok(trace)
    })
    .await;
    assert!(
        err.contains("synthetic invariant violation"),
        "expected synthetic invariant violation from shrinker, got: {err}"
    );
    assert_eq!(
        shrunk.len(),
        2,
        "expected ddmin to shrink 7 ops to 2 minimal ops, got {}: {shrunk:?}",
        shrunk.len()
    );
    assert!(matches!(shrunk[0], SimOp::AcquireCapture { .. }));
    assert!(matches!(shrunk[1], SimOp::UpdateSettings { .. }));
    assert!(!trace.is_empty());
    assert!(!trace.last().unwrap().ok);
}

#[tokio::test(start_paused = true)]
async fn i2_auto_hold_toggle_and_ask_semantics_have_zero_false_positives() {
    // Exercise Auto tap (<600ms), Auto hold (>=600ms guide), Hold press+release during Preparing,
    // Toggle Dictation long-press cancel, Ask across all modes, and cross-role stop.
    let ops = vec![
        // Auto Dictation short tap -> Start -> Ready -> short tap -> Stop -> Finish
        SimOp::PressKey {
            binding_idx: 0,
            keycode: 63,
        },
        SimOp::AdvanceTime { delta_ms: 150 },
        SimOp::ReleaseKey {
            binding_idx: 0,
            keycode: 63,
        },
        SimOp::WorkerReady {
            session_id_offset: 0,
        },
        SimOp::PressKey {
            binding_idx: 0,
            keycode: 63,
        },
        SimOp::AdvanceTime { delta_ms: 100 },
        SimOp::ReleaseKey {
            binding_idx: 0,
            keycode: 63,
        },
        SimOp::WorkerFinishStop {
            session_id_offset: 0,
        },
        // Auto Dictation long hold >= 600ms -> ShowGuide -> release -> HideGuide
        SimOp::PressKey {
            binding_idx: 0,
            keycode: 63,
        },
        SimOp::AdvanceTime { delta_ms: 650 },
        SimOp::ReleaseKey {
            binding_idx: 0,
            keycode: 63,
        },
        // Hold Translate released during Preparing -> WorkerReady emits Stop -> Finish
        SimOp::PressKey {
            binding_idx: 2,
            keycode: 17,
        },
        SimOp::ReleaseKey {
            binding_idx: 2,
            keycode: 17,
        },
        SimOp::WorkerReady {
            session_id_offset: 0,
        },
        SimOp::WorkerFinishStop {
            session_id_offset: 0,
        },
        // Toggle Dictation held >= 600ms -> long_press_due cancels + ShowGuide -> release HideGuide
        SimOp::PressKey {
            binding_idx: 3,
            keycode: 2,
        },
        SimOp::AdvanceTime { delta_ms: 650 },
        SimOp::ReleaseKey {
            binding_idx: 3,
            keycode: 2,
        },
        // Ask Auto starts on press, cancelled by hold >= 600ms
        SimOp::PressKey {
            binding_idx: 1,
            keycode: 49,
        },
        SimOp::AdvanceTime { delta_ms: 650 },
        SimOp::ReleaseKey {
            binding_idx: 1,
            keycode: 49,
        },
        // Cross-role stop: Dictation Toggle started, stopped by Translate Hold
        SimOp::PressKey {
            binding_idx: 3,
            keycode: 2,
        },
        SimOp::ReleaseKey {
            binding_idx: 3,
            keycode: 2,
        },
        SimOp::WorkerReady {
            session_id_offset: 0,
        },
        SimOp::PressKey {
            binding_idx: 2,
            keycode: 17,
        },
        SimOp::WorkerFinishStop {
            session_id_offset: 0,
        },
        SimOp::ReleaseKey {
            binding_idx: 2,
            keycode: 17,
        },
    ];
    let trace = run_ops(7, &ops, SimOptions::unrestricted())
        .await
        .expect("valid product semantics must pass all invariants I1-I7");
    assert_eq!(trace.len(), ops.len());
}

// ---------------------------------------------------------------------------
// Documented #[ignore] Repro Tests for Bugs 1–5 (Un-ignore in Wave 2 / #25)
// ---------------------------------------------------------------------------

#[tokio::test(start_paused = true)]
#[ignore = "Bug 1 (input_session.rs:680-687): finish() fails to suppress held Hold/Auto/Ask press, wedging input after suspend+observe+resume"]
async fn repro_bug1_permanent_input_wedge_on_finish_while_hold_pressed() {
    let ops = vec![
        // Profile 0 binding 2 is Translate (Hold)
        SimOp::PressKey {
            binding_idx: 2,
            keycode: 17,
        },
        SimOp::WorkerFail {
            session_id_offset: 0,
        },
        SimOp::DisablePause,
        SimOp::ObservePhysicalKeys {
            keys: Some(Vec::new()),
        },
    ];
    if let Err((err, trace)) = run_ops(1001, &ops, SimOptions::unrestricted()).await {
        panic!(
            "Bug 1 reproduced: {err}\nTrace:\n{}",
            format_trace_jsonl(&trace)
        );
    }
}

#[tokio::test(start_paused = true)]
#[ignore = "Bug 2 (hotkey_controller.rs + lib.rs:1723-1748): permanent recovery deadlock in (HotkeySupervisorState::Failed, LeasePhase::Failed)"]
async fn repro_bug2_permanent_recovery_deadlock_in_failed_capture_lease() {
    let ops = vec![
        SimOp::AcquireCapture {
            window_label: "main".into(),
            capture_id: "cap-bug2".into(),
        },
        SimOp::ResumeCapture {
            capture_id: Some("cap-bug2".into()),
            release_ok: true,
            reg_failure: Some(SimRegFailure::Temporary),
        },
        SimOp::SupervisorTick {
            reg_ok: true,
            trigger_recovery_wake: false,
        },
        SimOp::SupervisorTick {
            reg_ok: true,
            trigger_recovery_wake: false,
        },
    ];
    if let Err((err, trace)) = run_ops(1002, &ops, SimOptions::unrestricted()).await {
        panic!(
            "Bug 2 reproduced: {err}\nTrace:\n{}",
            format_trace_jsonl(&trace)
        );
    }
}

#[tokio::test(start_paused = true)]
#[ignore = "Bug 3 (hotkey_controller.rs:514-529): wake_for_settings_change() overwrites Disabled / active Capture to Starting"]
async fn repro_bug3_wake_for_settings_change_overwrites_disabled_capture() {
    let ops = vec![
        SimOp::AcquireCapture {
            window_label: "main".into(),
            capture_id: "cap-bug3".into(),
        },
        SimOp::UpdateSettings {
            profile: 1,
            reg_ok: true,
            direct_wake: true,
            refresh_only: false,
        },
    ];
    if let Err((err, trace)) = run_ops(1003, &ops, SimOptions::unrestricted()).await {
        panic!(
            "Bug 3 reproduced: {err}\nTrace:\n{}",
            format_trace_jsonl(&trace)
        );
    }
}

#[tokio::test(start_paused = true)]
#[ignore = "Bug 4 (input_session.rs:188-222): press_combo_committed drops Auto base press before release-barrier check"]
async fn repro_bug4_press_combo_drops_auto_parent_before_release_barrier() {
    // Directly drive InputConfiguration to set up pending_bindings + unconfirmed physical keys
    // while an Auto parent press ("Fn") is held, then invoke press_combo_committed.
    let mut harness = InputSimHarness::new(1004, SimOptions::unrestricted());
    // 1. Press Auto parent "Fn" (binding_idx 0)
    harness
        .step_and_check(&SimOp::PressKey {
            binding_idx: 0,
            keycode: 63,
        })
        .await
        .expect("parent press should succeed");
    // 2. Physical key [63] is observed held
    harness
        .step_and_check(&SimOp::ObservePhysicalKeys {
            keys: Some(vec![63]),
        })
        .await
        .expect("observe held key should succeed");
    // 3. Publish a new saved snapshot so pending_bindings becomes Some while physical key is held
    let next_rev = harness.saved_revision + 1;
    let next_bindings = binding_catalog(0, next_rev);
    let next_cfg = SimConfig {
        profile: 0,
        saved_revision: next_rev,
        bindings: next_bindings,
    };
    assert!(harness.config.refresh_saved_snapshot(
        next_rev,
        &SimFingerprint { profile: 0 },
        next_cfg
    ));
    assert!(harness.config.pending_revision().is_some());
    // 4. Now press combo "Fn+Space" — Bug 4 drops the held "Fn" press before barrier check!
    if let Err(err) = harness
        .step_and_check(&SimOp::PressCombo {
            parent_idx: 0,
            combo_idx: 1,
            keycode: 49,
        })
        .await
    {
        panic!(
            "Bug 4 reproduced: {err}\nTrace:\n{}",
            format_trace_jsonl(&harness.trace)
        );
    }
}

#[tokio::test(start_paused = true)]
#[ignore = "Bug 5 (input_configuration.rs:63-74,178-185): reserve_installation & needs_installation ignore installation_blocked_bindings"]
async fn repro_bug5_reserve_and_needs_installation_ignore_blocked_bindings() {
    let mut harness = InputSimHarness::new(1005, SimOptions::unrestricted());
    let reservation = harness
        .config
        .reserve_installation()
        .expect("initial reservation should succeed");
    // Press while installation is reserved -> recorded in installation_blocked_bindings
    let actions = harness
        .config
        .press_committed("Fn", VoiceRole::Dictation, 10);
    assert!(actions.is_empty());
    assert!(harness.config.owns_installation_blocked_release("Fn"));
    // Release reservation before key is released
    assert!(harness.config.release_installation(reservation));
    assert!(harness.config.requires_release_observation());
    // Now check I5 invariant — Bug 5 fails because needs_installation / reserve_installation ignore blocked bindings
    if let Err(err) = harness.check_global_invariants() {
        panic!("Bug 5 reproduced: {err}");
    }
}

#[tokio::test(start_paused = true)]
#[ignore = "Wave 2 (#25): full unrestricted 2000-seed sweep (enable after Bugs 1-5 are fixed)"]
async fn unrestricted_sweep_2000_seeds() {
    let options = SimOptions::unrestricted();
    for seed in 1..=2_000u64 {
        run_seed_and_assert(seed, 60, options).await;
    }
}
