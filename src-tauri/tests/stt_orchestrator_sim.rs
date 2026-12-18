//! Deterministic seeded async simulator for the STT voice pipeline orchestrator.
//!
//! Runs completely in memory under `#[tokio::test(start_paused = true)]` using:
//! - [`PipelineHandle::new_with_ports`] with an in-memory [`PipelinePorts`] implementation
//! - [`AudioCaptureHandle::synthetic_with_control`] for controllable audio readiness,
//!   PCM streaming, capture errors, and meter activity
//! - A scripted mock [`SttProvider`] & [`SttProviderFactory`]
//! - Real SQLite [`HistoryStore`] (`:memory:`) for WAV archive conservation checks
//!
//! Environment variables:
//! - `SIM_SEED=<u64>`: run a specific seed in `seeded_single_replay_from_env`
//! - `SIM_TRACE_PATH=<path>`: write JSONL trace lines to `<path>`

use anyhow::Result;
use async_trait::async_trait;
use serde::Serialize;
use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

use opentypeless_lib::audio::archive::decode_archive_wav;
use opentypeless_lib::audio::capture::{AudioCaptureHandle, AudioConfig, SyntheticCaptureControl};
use opentypeless_lib::error::AppError;
use opentypeless_lib::llm;
use opentypeless_lib::output;
use opentypeless_lib::pipeline::{PipelineHandle, PipelineState};
use opentypeless_lib::pipeline_ports::{
    AudioCapturePort, EventSink, PipelinePorts, SttProviderFactory,
};
use opentypeless_lib::recording_deadline::CaptureReadyAt;
use opentypeless_lib::retry_audio::{RetryAudio, RetryProviderKind};
use opentypeless_lib::storage::{self, AppConfig, HistoryRetentionPolicy, HistoryStore};
use opentypeless_lib::stt::whisper_compat::WhisperCompatConfig;
use opentypeless_lib::stt::{SttConfig, SttProvider, TranscriptEvent};
use opentypeless_lib::CloudSessionSnapshot;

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
    session_id: u64,
    state_before: String,
    state_after: String,
    emitted_events: Vec<String>,
    stt_calls: usize,
    retry_audio_retained: bool,
    db_rows: usize,
}

fn state_label(state: PipelineState) -> String {
    format!("{state:?}")
}

// ---------------------------------------------------------------------------
// Scripted Mock STT Provider
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum SttDisconnectMode {
    Text(String),
    Empty,
    Error(String),
}

#[derive(Clone, Debug)]
struct ScriptedSttBehavior {
    connect_delay_ms: u64,
    connect_error: Option<String>,
    send_error_after_chunks: Option<usize>,
    recv_after_chunks: usize,
    recv_events: Vec<TranscriptEvent>,
    empty_recv_count: usize,
    recv_error: Option<String>,
    disconnect_delay_ms: u64,
    disconnect_mode: SttDisconnectMode,
    retain_retry_audio_on_failure: bool,
    use_cloud_retry_audio: bool,
}

impl Default for ScriptedSttBehavior {
    fn default() -> Self {
        Self {
            connect_delay_ms: 0,
            connect_error: None,
            send_error_after_chunks: None,
            recv_after_chunks: 0,
            recv_events: Vec::new(),
            empty_recv_count: 0,
            recv_error: None,
            disconnect_delay_ms: 0,
            disconnect_mode: SttDisconnectMode::Text("simulated transcript".to_string()),
            retain_retry_audio_on_failure: true,
            use_cloud_retry_audio: false,
        }
    }
}

struct MockSttProvider {
    provider_name: String,
    behavior: ScriptedSttBehavior,
    sent_chunks: usize,
    sent_pcm: Vec<u8>,
    last_config: Option<SttConfig>,
    pending_events: VecDeque<TranscriptEvent>,
    remaining_empty_recvs: usize,
    recv_error_pending: Option<String>,
    retry_audio: Option<RetryAudio>,
    sent_pcm_sink: Option<Arc<Mutex<Vec<u8>>>>,
}

impl MockSttProvider {
    fn new(
        provider_name: String,
        behavior: ScriptedSttBehavior,
        sent_pcm_sink: Option<Arc<Mutex<Vec<u8>>>>,
    ) -> Self {
        let pending_events = behavior.recv_events.iter().cloned().collect();
        let remaining_empty_recvs = behavior.empty_recv_count;
        let recv_error_pending = behavior.recv_error.clone();
        Self {
            provider_name,
            behavior,
            sent_chunks: 0,
            sent_pcm: Vec::new(),
            last_config: None,
            pending_events,
            remaining_empty_recvs,
            recv_error_pending,
            retry_audio: None,
            sent_pcm_sink,
        }
    }

    fn build_retry_audio(&self, pcm: Vec<u8>) -> Option<RetryAudio> {
        let cfg = self.last_config.clone().unwrap_or_default();
        if self.behavior.use_cloud_retry_audio || self.provider_name == "cloud" {
            return RetryAudio::for_cloud("https://cloud.sim.local".to_string(), cfg, pcm);
        }
        let whisper_cfg = WhisperCompatConfig {
            provider_name: self.provider_name.clone(),
            endpoint: "http://127.0.0.1:0/sim".to_string(),
            model: "sim-whisper".to_string(),
            extra_fields: Vec::new(),
            api_key_required: false,
        };
        RetryAudio::new(whisper_cfg, cfg, pcm)
    }

    fn latch_retry_audio(&mut self) {
        if !self.behavior.retain_retry_audio_on_failure || self.sent_pcm.is_empty() {
            return;
        }
        if let Some(retained) = self.build_retry_audio(self.sent_pcm.clone()) {
            self.retry_audio = Some(retained);
        }
    }
}

#[async_trait]
impl SttProvider for MockSttProvider {
    async fn connect(&mut self, config: &SttConfig) -> Result<(), AppError> {
        self.last_config = Some(config.clone());
        if self.behavior.connect_delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.behavior.connect_delay_ms)).await;
        }
        if let Some(msg) = &self.behavior.connect_error {
            return Err(AppError::Network(msg.clone()));
        }
        Ok(())
    }

    async fn send_audio(&mut self, chunk: &[u8]) -> Result<(), AppError> {
        self.sent_chunks += 1;
        self.sent_pcm.extend_from_slice(chunk);
        if let Some(sink) = &self.sent_pcm_sink {
            sink.lock().unwrap().extend_from_slice(chunk);
        }
        if self
            .behavior
            .send_error_after_chunks
            .is_some_and(|limit| self.sent_chunks >= limit)
        {
            self.latch_retry_audio();
            return Err(AppError::Network(
                "simulated send_audio failure".to_string(),
            ));
        }
        Ok(())
    }

    async fn recv_transcript(&mut self) -> Result<Option<TranscriptEvent>, AppError> {
        if self.sent_chunks < self.behavior.recv_after_chunks {
            std::future::pending::<()>().await;
        }
        if let Some(ev) = self.pending_events.pop_front() {
            if matches!(ev, TranscriptEvent::Error { .. }) {
                self.latch_retry_audio();
            }
            return Ok(Some(ev));
        }
        if self.remaining_empty_recvs > 0 {
            self.remaining_empty_recvs -= 1;
            return Ok(None);
        }
        if let Some(err) = self.recv_error_pending.take() {
            self.latch_retry_audio();
            return Err(AppError::Network(err));
        }
        // Park until cancelled by tokio::select! (matches file-based providers)
        std::future::pending().await
    }

    async fn disconnect(&mut self) -> Result<Option<String>, AppError> {
        if self.behavior.disconnect_delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(self.behavior.disconnect_delay_ms)).await;
        }
        match self.behavior.disconnect_mode.clone() {
            SttDisconnectMode::Text(text) => Ok(Some(text)),
            SttDisconnectMode::Empty => Ok(None),
            SttDisconnectMode::Error(msg) => {
                self.latch_retry_audio();
                Err(AppError::Network(msg))
            }
        }
    }

    fn name(&self) -> &str {
        &self.provider_name
    }

    fn take_retry_audio(&mut self) -> Option<RetryAudio> {
        if let Some(audio) = self.retry_audio.take() {
            return Some(audio);
        }
        if !self.behavior.retain_retry_audio_on_failure || self.sent_pcm.is_empty() {
            return None;
        }
        let pcm = std::mem::take(&mut self.sent_pcm);
        self.build_retry_audio(pcm)
    }
}

// ---------------------------------------------------------------------------
// In-Memory Simulation Ports
// ---------------------------------------------------------------------------

#[derive(Default)]
struct SimEventSink {
    events: Mutex<Vec<(String, serde_json::Value)>>,
    all_events: Mutex<Vec<(String, serde_json::Value)>>,
}

impl SimEventSink {
    fn record(&self, event: String, payload: serde_json::Value) {
        self.events
            .lock()
            .unwrap()
            .push((event.clone(), payload.clone()));
        self.all_events.lock().unwrap().push((event, payload));
    }

    fn drain_events(&self) -> Vec<(String, serde_json::Value)> {
        self.events.lock().unwrap().drain(..).collect()
    }

    fn snapshot_all_events(&self) -> Vec<(String, serde_json::Value)> {
        self.all_events.lock().unwrap().clone()
    }

    fn drain_names(&self) -> Vec<String> {
        self.drain_events()
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    }
}

impl EventSink for SimEventSink {
    fn emit_json(&self, event: &str, payload: serde_json::Value) {
        self.record(event.to_string(), payload);
    }

    fn emit_owned_cloud_session_invalid(&self, _error: &AppError, expected_session_epoch: &str) {
        self.record(
            "cloud:session_invalid".to_string(),
            serde_json::json!({ "sessionEpoch": expected_session_epoch }),
        );
    }

    fn emit_device_notice_changed(&self, device_name: Option<String>) {
        self.record(
            "audio:device_notice".to_string(),
            serde_json::json!({ "deviceName": device_name }),
        );
    }
}

#[derive(Clone, Debug)]
struct CaptureScript {
    startup_error: Option<String>,
    auto_ready: bool,
    initial_heard_audio: bool,
}

impl Default for CaptureScript {
    fn default() -> Self {
        Self {
            startup_error: None,
            auto_ready: true,
            initial_heard_audio: true,
        }
    }
}

struct SimAudioCapturePort {
    scripts: Mutex<VecDeque<CaptureScript>>,
    active_control: Mutex<Option<Arc<SyntheticCaptureControl>>>,
    start_origin: tokio::time::Instant,
}

impl SimAudioCapturePort {
    fn new(start_origin: tokio::time::Instant) -> Self {
        Self {
            scripts: Mutex::new(VecDeque::new()),
            active_control: Mutex::new(None),
            start_origin,
        }
    }

    fn push_script(&self, script: CaptureScript) {
        self.scripts.lock().unwrap().push_back(script);
    }

    fn active_control(&self) -> Option<Arc<SyntheticCaptureControl>> {
        self.active_control.lock().unwrap().clone()
    }

    fn virtual_ready_at(&self) -> CaptureReadyAt {
        let now = tokio::time::Instant::now();
        let elapsed_ms = now.saturating_duration_since(self.start_origin).as_millis() as u64;
        CaptureReadyAt {
            monotonic: now.into_std(),
            unix_millis: 1_700_000_000_000u64.saturating_add(elapsed_ms),
        }
    }
}

impl AudioCapturePort for SimAudioCapturePort {
    fn start(&self, _config: AudioConfig) -> Result<(AudioCaptureHandle, mpsc::Receiver<Vec<u8>>)> {
        let script = self.scripts.lock().unwrap().pop_front().unwrap_or_default();
        let (handle, rx, control) = AudioCaptureHandle::synthetic_with_control(128);
        let control = Arc::new(control);
        if let Some(err) = script.startup_error {
            control.mark_startup_failed(err);
        } else if script.auto_ready {
            if script.initial_heard_audio {
                control.set_volume(0.35, true, true);
            } else {
                control.set_volume(0.0, false, true);
            }
            control.mark_ready(self.virtual_ready_at());
        }
        *self.active_control.lock().unwrap() = Some(control);
        Ok((handle, rx))
    }
}

struct SimSttFactory {
    scripts: Mutex<VecDeque<ScriptedSttBehavior>>,
    calls: AtomicUsize,
    last_retry_pcm: Arc<Mutex<Vec<u8>>>,
}

impl SimSttFactory {
    fn new() -> Self {
        Self {
            scripts: Mutex::new(VecDeque::new()),
            calls: AtomicUsize::new(0),
            last_retry_pcm: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn push_script(&self, script: ScriptedSttBehavior) {
        self.scripts.lock().unwrap().push_back(script);
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn last_retry_pcm(&self) -> Vec<u8> {
        self.last_retry_pcm.lock().unwrap().clone()
    }
}

impl SttProviderFactory for SimSttFactory {
    fn create(
        &self,
        provider: &str,
        _custom: Option<WhisperCompatConfig>,
        _client: Option<reqwest::Client>,
    ) -> Result<Box<dyn SttProvider>> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let behavior = self.scripts.lock().unwrap().pop_front().unwrap_or_default();
        Ok(Box::new(MockSttProvider::new(
            provider.to_string(),
            behavior,
            None,
        )))
    }

    fn create_retry_provider(
        &self,
        kind: &RetryProviderKind,
        _client: reqwest::Client,
    ) -> Box<dyn SttProvider> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let name = match kind {
            RetryProviderKind::WhisperCompat(cfg) => cfg.provider_name.clone(),
            RetryProviderKind::Cloud { .. } => "cloud".to_string(),
        };
        let behavior = self.scripts.lock().unwrap().pop_front().unwrap_or_default();
        self.last_retry_pcm.lock().unwrap().clear();
        Box::new(MockSttProvider::new(
            name,
            behavior,
            Some(self.last_retry_pcm.clone()),
        ))
    }
}

struct SimPipelinePorts {
    events: Arc<SimEventSink>,
    audio: SimAudioCapturePort,
    stt: SimSttFactory,
    history: HistoryStore,
    config: Mutex<AppConfig>,
    privacy: Mutex<Option<(HistoryRetentionPolicy, bool)>>,
    all_keys_released: AtomicBool,
    clipboard: Mutex<Vec<String>>,
    synced_ids: Mutex<Vec<i64>>,
    start_origin: tokio::time::Instant,
    virtual_epoch_counter: AtomicU64,
    dictionary_delay_ms: AtomicU64,
    in_flight_bg_tasks: Arc<AtomicUsize>,
}

impl SimPipelinePorts {
    fn new() -> Self {
        let start_origin = tokio::time::Instant::now();
        let config = AppConfig {
            stt_provider: "openai-whisper".to_string(),
            stt_api_key: "sim-secret-key".to_string(),
            polish_enabled: false,
            history_enabled: true,
            save_recording_audio: true,
            insertion_strategy: "clipboardCopyOnly".to_string(),
            ..AppConfig::default()
        };
        Self {
            events: Arc::new(SimEventSink::default()),
            audio: SimAudioCapturePort::new(start_origin),
            stt: SimSttFactory::new(),
            history: HistoryStore::new(":memory:".into()).expect("in-memory sqlite"),
            config: Mutex::new(config),
            privacy: Mutex::new(Some((HistoryRetentionPolicy::default(), true))),
            all_keys_released: AtomicBool::new(true),
            clipboard: Mutex::new(Vec::new()),
            synced_ids: Mutex::new(Vec::new()),
            start_origin,
            virtual_epoch_counter: AtomicU64::new(1),
            dictionary_delay_ms: AtomicU64::new(0),
            in_flight_bg_tasks: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn virtual_ms(&self) -> u64 {
        tokio::time::Instant::now()
            .saturating_duration_since(self.start_origin)
            .as_millis() as u64
    }
}

#[async_trait]
impl PipelinePorts for SimPipelinePorts {
    fn events(&self) -> Arc<dyn EventSink> {
        self.events.clone()
    }

    fn audio_capture(&self) -> &dyn AudioCapturePort {
        &self.audio
    }

    fn stt_factory(&self) -> &dyn SttProviderFactory {
        &self.stt
    }

    fn history_store(&self) -> Option<&HistoryStore> {
        Some(&self.history)
    }

    async fn load_config(&self) -> Result<AppConfig> {
        Ok(self.config.lock().unwrap().clone())
    }

    fn run_with_current_history_privacy(
        &self,
        callback: &mut dyn FnMut(Option<(HistoryRetentionPolicy, bool)>),
    ) {
        let privacy = *self.privacy.lock().unwrap();
        callback(privacy);
    }

    async fn dictionary_words(&self) -> Vec<String> {
        let delay_ms = self.dictionary_delay_ms.load(Ordering::SeqCst);
        if delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(delay_ms)).await;
        }
        Vec::new()
    }

    async fn enabled_correction_rules(&self) -> Vec<llm::CorrectionRule> {
        Vec::new()
    }

    fn cloud_session(&self) -> CloudSessionSnapshot {
        let epoch = self.virtual_epoch_counter.load(Ordering::SeqCst);
        CloudSessionSnapshot {
            token: Some("sim-cloud-token".to_string()),
            session_epoch: format!("sim-epoch-{epoch}"),
        }
    }

    fn resolve_stt_secret(&self, config: &AppConfig) -> Result<String> {
        Ok(config.stt_api_key.clone())
    }

    fn is_ask_busy(&self) -> bool {
        false
    }

    fn is_practice_busy(&self) -> bool {
        false
    }

    fn all_keys_released(&self) -> std::result::Result<bool, String> {
        Ok(self.all_keys_released.load(Ordering::SeqCst))
    }

    fn assume_microphone_permission_granted(&self) -> bool {
        true
    }

    fn clipboard_write(&self, text: &str) -> Result<()> {
        self.clipboard.lock().unwrap().push(text.to_string());
        Ok(())
    }

    fn deliver_text(
        &self,
        text: &str,
        strategy: output::InsertionStrategy,
    ) -> Result<output::OutputOutcome> {
        self.clipboard.lock().unwrap().push(text.to_string());
        Ok(output::OutputOutcome {
            insert_result: output::InsertResult::copied_fallback(strategy, text.chars().count()),
            warning: None,
        })
    }

    fn enqueue_history_sync(&self, id: i64) -> Result<bool> {
        self.synced_ids.lock().unwrap().push(id);
        Ok(true)
    }

    fn run_on_main_thread(&self, task: Box<dyn FnOnce() + Send>) -> Result<()> {
        task();
        Ok(())
    }

    fn spawn_background(&self, fut: Pin<Box<dyn Future<Output = ()> + Send + 'static>>) {
        struct BgTaskGuard(Arc<AtomicUsize>);
        impl Drop for BgTaskGuard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let counter = Arc::clone(&self.in_flight_bg_tasks);
        counter.fetch_add(1, Ordering::SeqCst);
        tokio::spawn(async move {
            let _guard = BgTaskGuard(counter);
            fut.await;
        });
    }

    fn on_state_changed(&self, _new_state: PipelineState) {}
    fn on_recording_input_finished(&self) {}
    fn on_invalidate_pending_recording_commands(&self) {}
    fn on_stop_audio_preview(&self) {}
    fn refresh_tray(&self, _state: PipelineState) {}

    fn now_ready_at(&self) -> CaptureReadyAt {
        self.audio.virtual_ready_at()
    }

    fn elapsed_since_ready(&self, ready_at: CaptureReadyAt) -> Duration {
        tokio::time::Instant::now()
            .saturating_duration_since(tokio::time::Instant::from_std(ready_at.monotonic))
    }
}

// ---------------------------------------------------------------------------
// Simulator Harness + Invariant Checker
// ---------------------------------------------------------------------------

struct SimHarness {
    seed: u64,
    rng: SplitMix64,
    ports: Arc<SimPipelinePorts>,
    pipeline: PipelineHandle,
    trace: Vec<SimTraceEntry>,
    step: usize,
    max_session_pcm_bytes: AtomicUsize,
}

impl SimHarness {
    fn new(seed: u64) -> Self {
        let ports = Arc::new(SimPipelinePorts::new());
        let pipeline = PipelineHandle::new_with_ports(ports.clone(), reqwest::Client::new(), None);
        Self {
            seed,
            rng: SplitMix64::new(seed),
            ports,
            pipeline,
            trace: Vec::new(),
            step: 0,
            max_session_pcm_bytes: AtomicUsize::new(0),
        }
    }

    fn note_session_pcm_bytes(&self, bytes: usize) {
        self.max_session_pcm_bytes
            .fetch_max(bytes, Ordering::SeqCst);
    }

    async fn settle(&self, ms: u64) {
        if ms > 0 {
            tokio::time::advance(Duration::from_millis(ms)).await;
        }
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    /// Wait for any in-flight `spawn_blocking` SQLite tasks to finish on the OS thread pool
    /// without advancing Tokio's paused virtual clock.
    async fn wait_for_idle(&self) {
        for _ in 0..200 {
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            if self.pipeline.current_state() == PipelineState::Idle
                && self.pipeline.is_pipeline_lock_free()
                && self.ports.in_flight_bg_tasks.load(Ordering::SeqCst) == 0
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Wait for `read_audio` (`spawn_blocking`) to finish and `stt_factory.create()` to consume
    /// its queued script while the pipeline is in `Transcribing`.
    async fn wait_for_transcribing_stt_call(&self, min_calls: usize) {
        for _ in 0..200 {
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            if self.pipeline.current_state() == PipelineState::Transcribing
                && self.ports.stt.call_count() >= min_calls
            {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn synthetic_pcm_chunk(seed_byte: u8) -> Vec<u8> {
        // 320 samples (20ms @ 16kHz mono i16) = 640 bytes
        let mut buf = Vec::with_capacity(640);
        for i in 0..320u16 {
            let sample =
                ((i.wrapping_mul(37).wrapping_add(u16::from(seed_byte))) as i16).saturating_mul(16);
            buf.extend_from_slice(&sample.to_le_bytes());
        }
        buf
    }

    async fn record_step(&mut self, op: impl Into<String>, state_before: PipelineState) {
        let state_after = self.pipeline.current_state();
        let emitted_events = self.ports.events.drain_names();
        let db_rows = self
            .ports
            .history
            .list(200, 0)
            .await
            .expect("history list")
            .len();
        let entry = SimTraceEntry {
            seed: self.seed,
            step: self.step,
            virtual_ms: self.ports.virtual_ms(),
            op: op.into(),
            session_id: self.pipeline.active_stt_session_id(),
            state_before: state_label(state_before),
            state_after: state_label(state_after),
            emitted_events,
            stt_calls: self.ports.stt.call_count(),
            retry_audio_retained: self.pipeline.has_retry_audio(),
            db_rows,
        };
        self.step += 1;
        self.trace.push(entry);
    }

    async fn assert_step_invariants(&self) {
        // Invariant: RetryAudio never retains raw API keys in memory.
        if !self.pipeline.retry_audio_credentials_stripped() {
            self.dump_trace_and_panic("RetryAudio retained non-empty api_key");
        }
    }

    async fn assert_final_invariants(&self) {
        // 1. Liveness: pipeline must settle to Idle with pipeline_lock released.
        if self.pipeline.current_state() != PipelineState::Idle {
            self.dump_trace_and_panic(&format!(
                "Liveness violation: pipeline stuck in {:?} instead of Idle",
                self.pipeline.current_state()
            ));
        }
        if !self.pipeline.is_pipeline_lock_free() {
            self.dump_trace_and_panic("Liveness violation: pipeline_lock still held after settle");
        }

        // 2. Credential hygiene
        if !self.pipeline.retry_audio_credentials_stripped() {
            self.dump_trace_and_panic("RetryAudio retained non-empty api_key at end of schedule");
        }

        // 3. Session-ID monotonicity across recorded trace steps
        let mut prev_session_id = 0u64;
        for entry in &self.trace {
            if entry.session_id < prev_session_id {
                self.dump_trace_and_panic(&format!(
                    "Session-ID monotonicity violation at step {}: {} < {}",
                    entry.step, entry.session_id, prev_session_id
                ));
            }
            prev_session_id = entry.session_id;
        }

        // 4. pipeline:state transition ordering: Idle must never fire before pipeline:failed_take
        let all_events = self.ports.events.snapshot_all_events();
        let mut saw_idle_since_transcribing = false;
        for (idx, (name, payload)) in all_events.iter().enumerate() {
            if name == "pipeline:state" {
                if payload == "transcribing" || payload == "recording" || payload == "preparing" {
                    saw_idle_since_transcribing = false;
                } else if payload == "idle" {
                    saw_idle_since_transcribing = true;
                }
            } else if name == "pipeline:failed_take" && saw_idle_since_transcribing {
                self.dump_trace_and_panic(&format!(
                    "State ordering violation at event #{idx}: pipeline:failed_take emitted after pipeline:state=idle"
                ));
            }
        }

        // 5. SQLite + WAV integrity & PCM-in vs WAV-out conservation bounds
        let max_sent_pcm = self.max_session_pcm_bytes.load(Ordering::SeqCst);
        let rows = self
            .ports
            .history
            .list(500, 0)
            .await
            .expect("list history rows");
        for row in &rows {
            if row.has_audio {
                let wav = self
                    .ports
                    .history
                    .read_audio(row.id)
                    .await
                    .expect("read_audio")
                    .unwrap_or_else(|| {
                        self.dump_trace_and_panic(&format!(
                            "Row {} has has_audio=true but missing audio blob",
                            row.id
                        ))
                    });
                let pcm = decode_archive_wav(&wav).unwrap_or_else(|err| {
                    self.dump_trace_and_panic(&format!(
                        "Row {} has invalid archive WAV: {err}",
                        row.id
                    ))
                });
                if pcm.is_empty() || !pcm.len().is_multiple_of(2) {
                    self.dump_trace_and_panic(&format!(
                        "Row {} decoded to invalid PCM length {}",
                        row.id,
                        pcm.len()
                    ));
                }
                if max_sent_pcm > 0 && pcm.len() > max_sent_pcm {
                    self.dump_trace_and_panic(&format!(
                        "Row {} WAV PCM length {} exceeded max session PCM input {}",
                        row.id,
                        pcm.len(),
                        max_sent_pcm
                    ));
                }
            }
            if matches!(
                row.output_status.as_deref(),
                Some(storage::HISTORY_STATUS_DISMISSED)
                    | Some(storage::HISTORY_STATUS_RECOGNITION_FAILED)
                    | Some(storage::HISTORY_STATUS_SILENT)
            ) && !row.has_audio
            {
                self.dump_trace_and_panic(&format!(
                    "Unfinished row {} ({:?}) persisted without audio",
                    row.id, row.output_status
                ));
            }
        }
    }

    fn render_jsonl(&self) -> String {
        self.trace
            .iter()
            .map(|entry| serde_json::to_string(entry).expect("serialize trace entry"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn maybe_write_trace_file(&self) {
        if let Ok(path) = std::env::var("SIM_TRACE_PATH") {
            let content = self.render_jsonl();
            let _ = std::fs::write(path, format!("{content}\n"));
        }
    }

    fn dump_trace_and_panic(&self, reason: &str) -> ! {
        let trace = self.render_jsonl();
        panic!(
            "Simulator invariant failed (seed={}): {reason}\n--- JSONL TRACE ---\n{trace}",
            self.seed
        );
    }

    /// Run a deterministic faulted schedule of `num_rounds` voice sessions.
    ///
    /// Note: Schedules here exercise baseline fault paths (startup errors, mid-stream
    /// capture errors, STT send/disconnect/recv errors, empty recognition, silent stops,
    /// aborts, dismisses, retry_transcription, retry_history_transcription,
    /// recover_unfinished_take) without triggering the known unfixed #14-#18 race windows
    /// (which will be turned into failing regression schedules in their respective PRs).
    async fn run_faulted_schedule(&mut self, num_rounds: usize) {
        for round in 0..num_rounds {
            let scenario = self.rng.gen_range(14);
            let before = self.pipeline.current_state();

            match scenario {
                // 0: Happy-path start -> PCM chunks -> stop -> transcript saved
                0 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        connect_delay_ms: self.rng.gen_range(3) as u64 * 10,
                        disconnect_delay_ms: self.rng.gen_range(3) as u64 * 10,
                        disconnect_mode: SttDisconnectMode::Text(format!(
                            "seed {} round {} ok",
                            self.seed, round
                        )),
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_happy", before).await;
                    let chunks = 2 + self.rng.gen_range(3);
                    self.push_chunks_and_settle(chunks, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let _ = self.pipeline.stop().await;
                    self.settle(50).await;
                    self.record_step("stop_happy", b2).await;
                }

                // 1: Audio capture startup failure
                1 => {
                    self.ports.audio.push_script(CaptureScript {
                        startup_error: Some("simulated mic unavailable".to_string()),
                        auto_ready: false,
                        initial_heard_audio: false,
                    });
                    self.ports.stt.push_script(ScriptedSttBehavior::default());
                    let _ = self.pipeline.start().await;
                    self.settle(20).await;
                    self.record_step("start_capture_startup_err", before).await;
                }

                // 2: STT connect failure
                2 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        connect_error: Some("simulated stt connect timeout".to_string()),
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.settle(20).await;
                    self.record_step("start_stt_connect_err", before).await;
                }

                // 3: STT disconnect error -> RetryAudio retained -> optional retry_transcription
                3 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        disconnect_mode: SttDisconnectMode::Error(
                            "simulated 503 on disconnect".to_string(),
                        ),
                        retain_retry_audio_on_failure: true,
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_stt_disconnect_err", before).await;
                    self.push_chunks_and_settle(3, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let _ = self.pipeline.stop().await;
                    self.settle(50).await;
                    self.record_step("stop_stt_disconnect_err", b2).await;

                    if self.pipeline.has_retry_audio() && self.rng.gen_bool(2, 3) {
                        let succeed = self.rng.gen_bool(2, 3);
                        self.ports.stt.push_script(ScriptedSttBehavior {
                            disconnect_mode: if succeed {
                                SttDisconnectMode::Text(format!("retried round {round}"))
                            } else {
                                SttDisconnectMode::Error("retry failed".to_string())
                            },
                            ..ScriptedSttBehavior::default()
                        });
                        let b3 = self.pipeline.current_state();
                        let _ = self.pipeline.retry_transcription().await;
                        self.settle(30).await;
                        self.record_step("retry_transcription", b3).await;
                    }
                }

                // 4: STT send_audio error mid-recording
                4 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        send_error_after_chunks: Some(2),
                        retain_retry_audio_on_failure: true,
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_stt_send_err", before).await;
                    self.push_chunks_and_settle(3, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let _ = self.pipeline.stop().await;
                    self.settle(50).await;
                    self.record_step("stop_after_stt_send_err", b2).await;
                }

                // 5: Mid-recording capture error -> interrupted capture cleanup
                5 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior::default());
                    let _ = self.pipeline.start().await;
                    self.record_step("start_capture_mid_err", before).await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    if let Some(ctrl) = self.ports.audio.active_control() {
                        ctrl.inject_capture_error("simulated usb unplug");
                        let _ = ctrl.try_send_chunk(Self::synthetic_pcm_chunk(0xAA));
                        ctrl.close_audio();
                    }
                    self.settle(150).await;
                    self.wait_for_idle().await;
                    self.record_step("capture_error_injected", b2).await;
                }

                // 6: Dismiss during Recording -> saves dismissed take -> optional recover_unfinished_take
                6 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior::default());
                    let _ = self.pipeline.start().await;
                    self.record_step("start_for_dismiss", before).await;
                    self.push_chunks_and_settle(3, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    self.pipeline.dismiss();
                    self.settle(100).await;
                    self.wait_for_idle().await;
                    self.record_step("dismiss_recording", b2).await;

                    // Optionally recover the dismissed take from SQLite
                    if self.rng.gen_bool(1, 2) {
                        let rows = self.ports.history.list(20, 0).await.unwrap();
                        if let Some(row) = rows.into_iter().find(|r| {
                            r.has_audio
                                && r.output_status.as_deref()
                                    == Some(storage::HISTORY_STATUS_DISMISSED)
                        }) {
                            self.ports.stt.push_script(ScriptedSttBehavior {
                                disconnect_mode: SttDisconnectMode::Text(format!(
                                    "recovered take {}",
                                    row.id
                                )),
                                ..ScriptedSttBehavior::default()
                            });
                            let b3 = self.pipeline.current_state();
                            let _ = self.pipeline.recover_unfinished_take(row.id).await;
                            self.settle(30).await;
                            self.record_step("recover_unfinished_take", b3).await;
                        }
                    }
                }

                // 7: Abort during Recording
                7 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior::default());
                    let _ = self.pipeline.start().await;
                    self.record_step("start_for_abort", before).await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    self.pipeline.abort();
                    self.settle(50).await;
                    self.record_step("abort_recording", b2).await;
                }

                // 8: Empty recognition with heard_audio -> recognition_failed -> optional retry_history_transcription
                8 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        disconnect_mode: SttDisconnectMode::Empty,
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_empty_recognition", before).await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let _ = self.pipeline.stop().await;
                    self.settle(50).await;
                    self.record_step("stop_empty_recognition", b2).await;

                    if self.rng.gen_bool(1, 2) {
                        let rows = self.ports.history.list(20, 0).await.unwrap();
                        if let Some(row) = rows.into_iter().find(|r| {
                            r.has_audio
                                && r.output_status.as_deref()
                                    == Some(storage::HISTORY_STATUS_RECOGNITION_FAILED)
                        }) {
                            self.ports.stt.push_script(ScriptedSttBehavior {
                                disconnect_mode: SttDisconnectMode::Text(format!(
                                    "history retried {}",
                                    row.id
                                )),
                                ..ScriptedSttBehavior::default()
                            });
                            let b3 = self.pipeline.current_state();
                            let _ = self.pipeline.retry_history_transcription(row.id).await;
                            self.settle(30).await;
                            self.record_step("retry_history_transcription", b3).await;
                        }
                    }
                }

                // 9: Concurrent tokio::join! stop() + abort() race
                9 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        disconnect_delay_ms: 20,
                        disconnect_mode: SttDisconnectMode::Text(format!("race abort {round}")),
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_join_stop_abort", before).await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let p_stop = self.pipeline.clone();
                    let p_abort = self.pipeline.clone();
                    let _ = tokio::join!(p_stop.stop(), async move {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        p_abort.abort();
                    });
                    self.settle(50).await;
                    self.wait_for_idle().await;
                    self.record_step("join_stop_abort", b2).await;
                }

                // 10: Concurrent tokio::join! stop() + dismiss() race
                10 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        disconnect_delay_ms: 20,
                        disconnect_mode: SttDisconnectMode::Text(format!("race dismiss {round}")),
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_join_stop_dismiss", before).await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let p_stop = self.pipeline.clone();
                    let p_dismiss = self.pipeline.clone();
                    let _ = tokio::join!(p_stop.stop(), async move {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                        p_dismiss.dismiss();
                    });
                    self.settle(50).await;
                    self.wait_for_idle().await;
                    self.record_step("join_stop_dismiss", b2).await;
                }

                // 11: Streaming Partial/Final + Ok(None) empty-recv spin guard + stop_from_capsule
                11 => {
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        recv_events: vec![
                            TranscriptEvent::SpeechStarted,
                            TranscriptEvent::Partial {
                                text: "streaming".to_string(),
                            },
                            TranscriptEvent::Final {
                                text: format!("streamed round {round}"),
                                confidence: 0.95,
                            },
                            TranscriptEvent::SpeechEnded,
                        ],
                        empty_recv_count: 6,
                        disconnect_mode: SttDisconnectMode::Empty,
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    let sid = self.pipeline.active_stt_session_id();
                    self.record_step("start_streaming_capsule_stop", before)
                        .await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let _ = self.pipeline.finish_from_capsule(Some(sid)).await;
                    self.settle(50).await;
                    self.wait_for_idle().await;
                    self.record_step("stop_from_capsule", b2).await;
                }

                // 12: NoSpeech (heard_audio = false) -> silent row
                12 => {
                    self.ports.audio.push_script(CaptureScript {
                        startup_error: None,
                        auto_ready: true,
                        initial_heard_audio: false,
                    });
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        disconnect_mode: SttDisconnectMode::Empty,
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_no_speech", before).await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let _ = self.pipeline.stop().await;
                    self.settle(50).await;
                    self.wait_for_idle().await;
                    self.record_step("stop_no_speech", b2).await;
                }

                // 13: Cloud RetryAudio::for_cloud + polish_enabled toggle
                _ => {
                    {
                        let mut cfg = self.ports.config.lock().unwrap();
                        cfg.stt_provider = "cloud".to_string();
                        cfg.polish_enabled = true;
                    }
                    self.ports.audio.push_script(CaptureScript::default());
                    self.ports.stt.push_script(ScriptedSttBehavior {
                        disconnect_mode: SttDisconnectMode::Error(
                            "simulated cloud 503".to_string(),
                        ),
                        retain_retry_audio_on_failure: true,
                        use_cloud_retry_audio: true,
                        ..ScriptedSttBehavior::default()
                    });
                    let _ = self.pipeline.start().await;
                    self.record_step("start_cloud_polish", before).await;
                    self.push_chunks_and_settle(2, round as u8).await;
                    let b2 = self.pipeline.current_state();
                    let _ = self.pipeline.stop().await;
                    self.settle(50).await;
                    self.wait_for_idle().await;
                    self.record_step("stop_cloud_polish", b2).await;
                    {
                        let mut cfg = self.ports.config.lock().unwrap();
                        cfg.stt_provider = "openai-whisper".to_string();
                        cfg.polish_enabled = false;
                    }
                }
            }

            self.assert_step_invariants().await;
        }

        self.settle(100).await;
        self.wait_for_idle().await;
        self.assert_final_invariants().await;
        self.maybe_write_trace_file();
    }

    async fn push_chunks_and_settle(&self, count: usize, salt: u8) {
        let mut sent_bytes = 0usize;
        if let Some(ctrl) = self.ports.audio.active_control() {
            for i in 0..count {
                let chunk = Self::synthetic_pcm_chunk(salt.wrapping_add(i as u8));
                sent_bytes += chunk.len();
                let _ = ctrl.send_chunk(chunk).await;
            }
        }
        // Account for an optional extra chunk (e.g., capture error tail chunk in scenario 5)
        self.note_session_pcm_bytes(sent_bytes + 640);
        self.settle(40).await;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(start_paused = true)]
async fn seeded_faulted_schedules_preserve_invariants_across_220_seeds() {
    for seed in 1u64..=220 {
        let mut sim = SimHarness::new(seed);
        sim.run_faulted_schedule(6).await;
    }
}

#[tokio::test(start_paused = true)]
async fn simulator_is_deterministic_for_identical_seeds() {
    let mut sim_a = SimHarness::new(0x5EED_CAFE);
    sim_a.run_faulted_schedule(8).await;

    let mut sim_b = SimHarness::new(0x5EED_CAFE);
    sim_b.run_faulted_schedule(8).await;

    assert_eq!(sim_a.trace, sim_b.trace);
    assert!(!sim_a.trace.is_empty());
}

#[tokio::test(start_paused = true)]
async fn initial_silence_auto_stops_deterministically_on_paused_clock() {
    let mut sim = SimHarness::new(777);
    sim.ports.audio.push_script(CaptureScript {
        startup_error: None,
        auto_ready: true,
        initial_heard_audio: false,
    });
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Empty,
        ..ScriptedSttBehavior::default()
    });
    sim.ports.all_keys_released.store(true, Ordering::SeqCst);

    let before = sim.pipeline.current_state();
    sim.pipeline.start().await.expect("start");
    sim.record_step("start_silent", before).await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);

    // Advance virtual time in small increments past InitialSilence threshold
    for _ in 0..80 {
        tokio::time::advance(Duration::from_millis(100)).await;
        tokio::task::yield_now().await;
        if sim.pipeline.current_state() == PipelineState::Idle {
            break;
        }
    }
    sim.settle(50).await;
    sim.record_step("after_initial_silence", PipelineState::Recording)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn recording_deadline_auto_stops_deterministically_on_paused_clock() {
    let mut sim = SimHarness::new(888);
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("stopped at deadline".to_string()),
        ..ScriptedSttBehavior::default()
    });

    let before = sim.pipeline.current_state();
    sim.pipeline.start().await.expect("start");
    sim.record_step("start_for_deadline", before).await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);
    sim.push_chunks_and_settle(2, 1).await;

    // Advance virtual time past the provider recording limit (default openai-whisper is 600s)
    tokio::time::advance(Duration::from_secs(605)).await;
    sim.settle(50).await;
    sim.wait_for_idle().await;
    sim.record_step("after_deadline", PipelineState::Recording)
        .await;
    assert!(
        sim.trace
            .last()
            .unwrap()
            .emitted_events
            .iter()
            .any(|ev| ev == "recording:deadline-reached"),
        "expected recording:deadline-reached event"
    );
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn jsonl_trace_contains_required_schema_fields() {
    let mut sim = SimHarness::new(42);
    sim.run_faulted_schedule(4).await;
    let jsonl = sim.render_jsonl();
    let lines: Vec<&str> = jsonl.lines().collect();
    assert!(!lines.is_empty());

    for line in lines {
        let value: serde_json::Value = serde_json::from_str(line).expect("valid json line");
        for field in [
            "seed",
            "step",
            "virtual_ms",
            "op",
            "session_id",
            "state_before",
            "state_after",
            "emitted_events",
            "stt_calls",
            "retry_audio_retained",
            "db_rows",
        ] {
            assert!(
                value.get(field).is_some(),
                "missing field {field} in trace line: {line}"
            );
        }
    }
}

#[tokio::test(start_paused = true)]
async fn seeded_single_replay_from_env() {
    let seed = std::env::var("SIM_SEED")
        .ok()
        .and_then(|raw| raw.parse::<u64>().ok())
        .unwrap_or(1337);
    let mut sim = SimHarness::new(seed);
    sim.run_faulted_schedule(10).await;
}

#[tokio::test(start_paused = true)]
async fn stale_deadline_after_rapid_abort_and_restart_never_stops_next_session() {
    let mut sim = SimHarness::new(1401);
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("session 1 should be aborted".to_string()),
        ..ScriptedSttBehavior::default()
    });

    // Start session 1 and advance right up to the 600s provider deadline.
    sim.pipeline.start().await.expect("start session 1");
    let session_1_id = sim.pipeline.active_stt_session_id();
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);
    sim.push_chunks_and_settle(2, 1).await;

    tokio::time::advance(Duration::from_secs(599)).await;
    tokio::task::yield_now().await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);

    // Abort session 1 and immediately start session 2 right before session 1's deadline fires.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("session 2 survived stale deadline".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.abort();
    sim.pipeline.start().await.expect("start session 2");
    let session_2_id = sim.pipeline.active_stt_session_id();
    assert!(
        session_2_id > session_1_id,
        "expected session 2 id ({session_2_id}) > session 1 id ({session_1_id})"
    );
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);

    // Advance well past session 1's original 600s deadline; session 2 must stay Recording.
    tokio::time::advance(Duration::from_secs(5)).await;
    sim.settle(50).await;
    assert_eq!(
        sim.pipeline.current_state(),
        PipelineState::Recording,
        "stale deadline from session 1 must not stop session 2"
    );

    // Session 2 completes normally with its own transcript.
    sim.push_chunks_and_settle(2, 2).await;
    sim.pipeline.stop().await.expect("stop session 2");
    sim.settle(50).await;
    sim.record_step("session_2_finished", PipelineState::Recording)
        .await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].raw_text, "session 2 survived stale deadline");
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn active_stt_session_id_is_strictly_monotonic_nonzero_across_wait_for_stt_timeouts() {
    let mut sim = SimHarness::new(1402);

    // Session 1: disconnect hangs longer than the provider STT finalize timeout.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_delay_ms: 600_000,
        disconnect_mode: SttDisconnectMode::Text("late transcript after timeout".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start session 1");
    let session_1_id = sim.pipeline.active_stt_session_id();
    assert!(session_1_id > 0, "first session id must be non-zero");
    sim.push_chunks_and_settle(3, 1).await;

    // Trigger stop(); under paused time, wait_for_stt will advance past the 120s timeout.
    sim.pipeline.stop().await.expect("stop session 1 (timeout)");
    sim.settle(50).await;
    sim.record_step("session_1_timed_out", PipelineState::Recording)
        .await;

    let after_timeout_id = sim.pipeline.active_stt_session_id();
    assert!(
        after_timeout_id > session_1_id,
        "active_stt_session_id must stay strictly monotonic non-zero after timeout \
         (got {after_timeout_id}, session_1_id={session_1_id})"
    );

    // Timed-out recording must still be preserved as recognition_failed with audio.
    let rows_after_timeout = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows_after_timeout.len(), 1);
    assert_eq!(
        rows_after_timeout[0].output_status.as_deref(),
        Some(storage::HISTORY_STATUS_RECOGNITION_FAILED)
    );
    assert!(rows_after_timeout[0].has_audio);

    // Session 2 must receive a strictly larger session id and never reuse session 1's id.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("session 2 after timeout".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start session 2");
    let session_2_id = sim.pipeline.active_stt_session_id();
    assert!(
        session_2_id > after_timeout_id && session_2_id > session_1_id,
        "session 2 id ({session_2_id}) must exceed after_timeout_id ({after_timeout_id}) and session 1 id ({session_1_id})"
    );
    sim.push_chunks_and_settle(2, 2).await;
    sim.pipeline.stop().await.expect("stop session 2");
    sim.settle(50).await;
    sim.record_step("session_2_finished", PipelineState::Recording)
        .await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].raw_text, "session 2 after timeout");
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn failed_and_empty_takes_emit_idle_only_after_history_save_and_survive_immediate_restart() {
    let mut sim = SimHarness::new(1501);

    // Part 1: Verify Idle is emitted only AFTER history:changed / pipeline:failed_take
    // for both empty recognition and STT disconnect errors.
    for (case_idx, disconnect_mode) in [
        SttDisconnectMode::Empty,
        SttDisconnectMode::Error("simulated 503 on disconnect".to_string()),
    ]
    .into_iter()
    .enumerate()
    {
        sim.ports.audio.push_script(CaptureScript::default());
        sim.ports.stt.push_script(ScriptedSttBehavior {
            disconnect_delay_ms: 20,
            disconnect_mode,
            ..ScriptedSttBehavior::default()
        });
        sim.pipeline.start().await.expect("start failed take");
        sim.push_chunks_and_settle(2, case_idx as u8).await;
        let _ = sim.ports.events.drain_events();

        sim.pipeline.stop().await.expect("stop failed take");
        sim.settle(30).await;

        let events = sim.ports.events.drain_events();
        let history_pos = events
            .iter()
            .position(|(name, _)| name == "history:changed")
            .expect("expected history:changed event for recoverable failed take");
        let idle_pos = events
            .iter()
            .position(|(name, payload)| name == "pipeline:state" && payload == "idle")
            .expect("expected pipeline:state=idle event");
        assert!(
            history_pos < idle_pos,
            "case {case_idx}: pipeline:state=idle (idx {idle_pos}) must not fire before \
             history:changed (idx {history_pos}); events={events:?}"
        );
    }

    // Part 2: Concurrent restart racing stop() on a failed take must not drop the failed take.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_delay_ms: 30,
        disconnect_mode: SttDisconnectMode::Empty,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start session 3");
    sim.push_chunks_and_settle(3, 3).await;

    // Queue scripts for session 4 which tries to start as soon as Idle appears.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("session 4 ok".to_string()),
        ..ScriptedSttBehavior::default()
    });

    let stop_pipeline = sim.pipeline.clone();
    let restart_pipeline = sim.pipeline.clone();
    let stop_task = tokio::spawn(async move { stop_pipeline.stop().await });
    let restart_task = tokio::spawn(async move {
        loop {
            if restart_pipeline.current_state() == PipelineState::Idle {
                return restart_pipeline.start().await;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    });

    stop_task.await.expect("stop join").expect("stop ok");
    restart_task
        .await
        .expect("restart join")
        .expect("restart ok");

    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);
    sim.push_chunks_and_settle(2, 4).await;
    sim.pipeline.stop().await.expect("stop session 4");
    sim.settle(50).await;
    sim.record_step("after_concurrent_restart", PipelineState::Recording)
        .await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    let failed_count = rows
        .iter()
        .filter(|r| {
            r.output_status.as_deref() == Some(storage::HISTORY_STATUS_RECOGNITION_FAILED)
                && r.has_audio
        })
        .count();
    assert_eq!(
        failed_count, 3,
        "all 3 failed takes must be preserved in SQLite with audio"
    );
    assert!(
        rows.iter().any(|r| r.raw_text == "session 4 ok"),
        "session 4 transcript must be saved"
    );
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn abort_and_dismiss_during_stt_errors_never_leak_retry_audio_or_stale_events() {
    let sim = SimHarness::new(1502);

    let cases: Vec<(&str, ScriptedSttBehavior, bool)> = vec![
        (
            "abort_on_disconnect_error",
            ScriptedSttBehavior {
                disconnect_delay_ms: 40,
                disconnect_mode: SttDisconnectMode::Error("503 during disconnect".to_string()),
                retain_retry_audio_on_failure: true,
                ..ScriptedSttBehavior::default()
            },
            false,
        ),
        (
            "dismiss_on_disconnect_error",
            ScriptedSttBehavior {
                disconnect_delay_ms: 40,
                disconnect_mode: SttDisconnectMode::Error("503 during disconnect".to_string()),
                retain_retry_audio_on_failure: true,
                ..ScriptedSttBehavior::default()
            },
            true,
        ),
        (
            "abort_on_send_audio_error",
            ScriptedSttBehavior {
                send_error_after_chunks: Some(2),
                retain_retry_audio_on_failure: true,
                ..ScriptedSttBehavior::default()
            },
            false,
        ),
        (
            "abort_on_transcript_error_event",
            ScriptedSttBehavior {
                recv_events: vec![TranscriptEvent::Error {
                    message: "provider stream error".to_string(),
                }],
                retain_retry_audio_on_failure: true,
                ..ScriptedSttBehavior::default()
            },
            false,
        ),
        (
            "abort_on_recv_transport_error",
            ScriptedSttBehavior {
                recv_error: Some("socket reset".to_string()),
                retain_retry_audio_on_failure: true,
                ..ScriptedSttBehavior::default()
            },
            false,
        ),
    ];

    for (idx, (label, behavior, use_dismiss)) in cases.into_iter().enumerate() {
        sim.ports.audio.push_script(CaptureScript::default());
        sim.ports.stt.push_script(behavior);
        sim.pipeline.start().await.expect(label);

        if let Some(ctrl) = sim.ports.audio.active_control() {
            let _ = ctrl
                .send_chunk(SimHarness::synthetic_pcm_chunk(idx as u8))
                .await;
            let _ = ctrl
                .send_chunk(SimHarness::synthetic_pcm_chunk((idx + 1) as u8))
                .await;
        }

        let stop_handle = if label.contains("disconnect") {
            let p = sim.pipeline.clone();
            Some(tokio::spawn(async move { p.stop().await }))
        } else {
            None
        };
        if stop_handle.is_some() {
            tokio::time::advance(Duration::from_millis(20)).await;
            tokio::task::yield_now().await;
        }

        if use_dismiss {
            sim.pipeline.dismiss();
        } else {
            sim.pipeline.abort();
        }
        // Drain everything emitted up to abort()/dismiss() returning.
        let _ = sim.ports.events.drain_events();

        if let Some(handle) = stop_handle {
            tokio::time::advance(Duration::from_millis(50)).await;
            let _ = handle.await;
        }
        sim.settle(50).await;

        assert!(
            !sim.pipeline.has_retry_audio(),
            "{label}: stale RetryAudio leaked after abort/dismiss returned"
        );
        let post_events = sim.ports.events.drain_events();
        let leaked: Vec<_> = post_events
            .into_iter()
            .filter(|(name, payload)| {
                (name == "pipeline:retry_available" && payload == &serde_json::json!(true))
                    || name == "pipeline:error"
                    || name == "stt:final"
                    || name == "stt:partial"
            })
            .collect();
        assert!(
            leaked.is_empty(),
            "{label}: stale STT events leaked after abort/dismiss returned: {leaked:?}"
        );
    }

    // Confirm a clean follow-up session is completely unpolluted.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("clean session after aborts".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start clean follow-up");
    sim.push_chunks_and_settle(2, 99).await;
    sim.pipeline.stop().await.expect("stop clean follow-up");
    sim.settle(50).await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows[0].raw_text, "clean session after aborts");
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn dismiss_at_recording_boundary_never_misses_archive_and_abort_never_orphans_state() {
    let mut sim = SimHarness::new(1601);

    // Part 1: Abort during Preparing (while STT connect is still pending) must not leave
    // orphaned recording_archive or stt_session behind.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        connect_delay_ms: 50,
        ..ScriptedSttBehavior::default()
    });
    let start_pipeline = sim.pipeline.clone();
    let start_task = tokio::spawn(async move { start_pipeline.start().await });
    tokio::time::advance(Duration::from_millis(10)).await;
    tokio::task::yield_now().await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Preparing);
    sim.pipeline.abort();
    tokio::time::advance(Duration::from_millis(60)).await;
    start_task.await.expect("start join").expect("start ok");
    sim.settle(20).await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);
    assert!(
        sim.ports
            .history
            .list(20, 0)
            .await
            .expect("list history")
            .is_empty(),
        "aborted Preparing session must not save any history row"
    );

    // Part 2: Dismiss immediately as soon as Recording becomes visible; archive and stt_session
    // must already be installed atomically so the dismissed take is never lost.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        connect_delay_ms: 20,
        ..ScriptedSttBehavior::default()
    });
    let start_pipeline = sim.pipeline.clone();
    let start_task = tokio::spawn(async move { start_pipeline.start().await });
    let expected_chunk = SimHarness::synthetic_pcm_chunk(16);
    loop {
        if sim.pipeline.current_state() == PipelineState::Recording {
            if let Some(ctrl) = sim.ports.audio.active_control() {
                ctrl.try_send_chunk(expected_chunk.clone())
                    .expect("queue chunk at Recording boundary");
            }
            sim.pipeline.dismiss();
            break;
        }
        tokio::time::advance(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
    }
    start_task.await.expect("start join").expect("start ok");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(
        rows.len(),
        1,
        "dismiss at Recording boundary must preserve the dismissed take"
    );
    assert_eq!(
        rows[0].output_status.as_deref(),
        Some(storage::HISTORY_STATUS_DISMISSED)
    );
    let wav = sim
        .ports
        .history
        .read_audio(rows[0].id)
        .await
        .expect("read dismissed wav")
        .expect("dismissed wav bytes");
    assert_eq!(
        decode_archive_wav(&wav).expect("decode wav"),
        expected_chunk
    );
    sim.record_step("dismiss_at_recording_boundary", PipelineState::Recording)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn dismiss_drains_queued_and_post_stop_flushed_chunks_into_history_wav() {
    let mut sim = SimHarness::new(1602);
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior::default());

    sim.pipeline.start().await.expect("start recording");
    let ctrl = sim
        .ports
        .audio
        .active_control()
        .expect("active capture control");
    ctrl.set_auto_close_on_stop(false);

    let chunk1 = SimHarness::synthetic_pcm_chunk(1);
    let chunk2 = SimHarness::synthetic_pcm_chunk(2);
    let chunk3 = SimHarness::synthetic_pcm_chunk(3);

    // Chunk 1 is consumed by the STT loop before dismiss.
    assert!(ctrl.send_chunk(chunk1.clone()).await);
    sim.settle(10).await;

    // Chunk 2 is queued in audio_rx right before dismiss() without yielding.
    ctrl.try_send_chunk(chunk2.clone())
        .expect("queue chunk 2 before dismiss");

    // Simulate capture flushing chunk 3 after handle.stop() and then closing the stream.
    let flush_ctrl = ctrl.clone();
    let flush_chunk3 = chunk3.clone();
    let flush_task = tokio::spawn(async move {
        while !flush_ctrl.is_stopped() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
        assert!(flush_ctrl.send_chunk(flush_chunk3).await);
        flush_ctrl.close_audio();
    });

    sim.pipeline.dismiss();
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);
    flush_task.await.expect("flush task join");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].output_status.as_deref(),
        Some(storage::HISTORY_STATUS_DISMISSED)
    );
    let wav = sim
        .ports
        .history
        .read_audio(rows[0].id)
        .await
        .expect("read wav")
        .expect("wav bytes");
    let decoded = decode_archive_wav(&wav).expect("decode wav");
    let mut expected = Vec::new();
    expected.extend_from_slice(&chunk1);
    expected.extend_from_slice(&chunk2);
    expected.extend_from_slice(&chunk3);
    assert_eq!(
        decoded, expected,
        "dismissed WAV must include pre-dismiss, queued, and post-stop flushed chunks"
    );
    sim.record_step("dismiss_drained_all_chunks", PipelineState::Recording)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn capture_error_retains_final_chunk_and_interrupted_tail_in_retry_audio() {
    let mut sim = SimHarness::new(1603);
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        retain_retry_audio_on_failure: true,
        ..ScriptedSttBehavior::default()
    });

    sim.pipeline.start().await.expect("start recording");
    let ctrl = sim
        .ports
        .audio
        .active_control()
        .expect("active capture control");
    ctrl.set_auto_close_on_stop(false);

    let chunk1 = SimHarness::synthetic_pcm_chunk(10);
    let chunk2 = SimHarness::synthetic_pcm_chunk(20);
    let chunk3 = SimHarness::synthetic_pcm_chunk(30);

    // Chunk 1 arrives normally before capture error.
    assert!(ctrl.send_chunk(chunk1.clone()).await);
    sim.settle(10).await;

    // Capture fails and delivers chunk 2 (observed with capture_status.error())
    // plus chunk 3 shortly after (drained by interrupted_tail::drain).
    ctrl.inject_capture_error("simulated USB mic unplug");
    ctrl.try_send_chunk(chunk2.clone())
        .expect("queue final chunk with capture error");
    let tail_ctrl = ctrl.clone();
    let tail_chunk3 = chunk3.clone();
    let tail_task = tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(tail_ctrl.send_chunk(tail_chunk3).await);
        tail_ctrl.close_audio();
    });

    tail_task.await.expect("tail task join");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let mut expected = Vec::new();
    expected.extend_from_slice(&chunk1);
    expected.extend_from_slice(&chunk2);
    expected.extend_from_slice(&chunk3);

    assert!(
        sim.pipeline.has_retry_audio(),
        "capture error must retain RetryAudio"
    );

    // Retry transcription must forward the complete PCM including chunk 2 and interrupted tail chunk 3.
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("retried full tail".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline
        .retry_transcription()
        .await
        .expect("retry_transcription ok");
    sim.settle(30).await;

    assert_eq!(
        sim.ports.stt.last_retry_pcm(),
        expected,
        "RetryAudio must retain pre-error chunk, final capture-error chunk, and interrupted tail"
    );
    sim.record_step("capture_error_retry_tail", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn save_recording_only_history_skips_history_changed_when_no_row_persisted() {
    let mut sim = SimHarness::new(1604);
    // Disable history retention so save_history returns None.
    *sim.ports.privacy.lock().unwrap() = Some((
        HistoryRetentionPolicy {
            enabled: false,
            ..HistoryRetentionPolicy::default()
        },
        false,
    ));

    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior::default());
    sim.pipeline.start().await.expect("start recording");
    sim.push_chunks_and_settle(2, 40).await;
    let _ = sim.ports.events.drain_events();

    sim.pipeline.dismiss();
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let events = sim.ports.events.drain_events();
    assert!(
        !events.iter().any(|(name, _)| name == "history:changed"),
        "history:changed must NOT be emitted when save_history returned None; events={events:?}"
    );
    assert!(
        sim.ports
            .history
            .list(20, 0)
            .await
            .expect("list history")
            .is_empty(),
        "no history row should be persisted when retention is disabled"
    );
    sim.record_step("privacy_disabled_dismiss", PipelineState::Recording)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn retry_history_transcription_clears_operation_on_completion_error_cancel_and_drop() {
    let mut sim = SimHarness::new(1701);

    // Seed a dismissed take with saved WAV audio in SQLite.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior::default());
    sim.pipeline.start().await.expect("start take");
    sim.push_chunks_and_settle(2, 71).await;
    sim.pipeline.dismiss();
    sim.settle(50).await;
    sim.wait_for_idle().await;
    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    let history_id = rows[0].id;

    // 1. Error path (empty recognition) must clear history_retry_operation and return to Idle.
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Empty,
        ..ScriptedSttBehavior::default()
    });
    let err = sim
        .pipeline
        .retry_history_transcription(history_id)
        .await
        .expect_err("empty speech must error");
    assert!(err.to_string().contains("No speech detected"));
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);
    assert!(
        !sim.pipeline.cancel_history_retry(),
        "stale history_retry_operation left behind after error"
    );

    // 2. Dropping the future mid-recognize_history_audio must restore Idle and clear operation.
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_delay_ms: 500,
        disconnect_mode: SttDisconnectMode::Text("dropped retry".to_string()),
        ..ScriptedSttBehavior::default()
    });
    let prev_calls = sim.ports.stt.call_count();
    let drop_pipeline = sim.pipeline.clone();
    let drop_task =
        tokio::spawn(async move { drop_pipeline.retry_history_transcription(history_id).await });
    sim.wait_for_transcribing_stt_call(prev_calls + 1).await;
    tokio::time::advance(Duration::from_millis(20)).await;
    tokio::task::yield_now().await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Transcribing);
    drop_task.abort();
    let _ = drop_task.await;
    assert_eq!(
        sim.pipeline.current_state(),
        PipelineState::Idle,
        "dropping retry_history_transcription mid-recognition must restore Idle"
    );
    assert!(
        !sim.pipeline.cancel_history_retry(),
        "dropping retry_history_transcription must clear history_retry_operation"
    );

    // 3. Cancellation during recognize_history_audio must allow immediate start() without
    //    hitting pipeline_lock ("Another voice operation is busy").
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_delay_ms: 500,
        disconnect_mode: SttDisconnectMode::Text("cancelled retry".to_string()),
        ..ScriptedSttBehavior::default()
    });
    let prev_calls = sim.ports.stt.call_count();
    let cancel_pipeline = sim.pipeline.clone();
    let cancel_task = tokio::spawn(async move {
        cancel_pipeline
            .retry_history_transcription(history_id)
            .await
    });
    sim.wait_for_transcribing_stt_call(prev_calls + 1).await;
    tokio::time::advance(Duration::from_millis(20)).await;
    tokio::task::yield_now().await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Transcribing);

    assert!(
        sim.pipeline.cancel_history_retry(),
        "cancel_history_retry must cancel active recognize_history_audio"
    );
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);

    // Immediate start() right after cancel_history_retry() must succeed!
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("recording after cancel".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline
        .start()
        .await
        .expect("immediate start() after cancel_history_retry() must not fail pipeline_lock");
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);

    let cancel_err = cancel_task
        .await
        .expect("cancel task join")
        .expect_err("cancelled retry must return Err");
    assert!(cancel_err.to_string().contains("cancelled"));

    // Finish the new recording cleanly.
    sim.push_chunks_and_settle(2, 72).await;
    sim.pipeline.stop().await.expect("stop recording");
    sim.settle(50).await;

    // 4. Normal completion must also clear history_retry_operation.
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("recovered history text".to_string()),
        ..ScriptedSttBehavior::default()
    });
    let text = sim
        .pipeline
        .retry_history_transcription(history_id)
        .await
        .expect("retry_history_transcription ok");
    assert_eq!(text, "recovered history text");
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);
    assert!(
        !sim.pipeline.cancel_history_retry(),
        "stale history_retry_operation left behind after completion"
    );

    sim.record_step("retry_history_lifecycle", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn recover_unfinished_take_remains_cancellable_after_recognition_and_allows_immediate_start()
{
    let mut sim = SimHarness::new(1702);

    // Seed a dismissed take with saved audio.
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior::default());
    sim.pipeline.start().await.expect("start take");
    sim.push_chunks_and_settle(2, 81).await;
    sim.pipeline.dismiss();
    sim.settle(50).await;
    sim.wait_for_idle().await;
    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    let history_id = rows[0].id;
    sim.ports.clipboard.lock().unwrap().clear();

    // Pause during post-recognition recovery (dictionary_words -> polish_text / output_text).
    sim.ports.dictionary_delay_ms.store(100, Ordering::SeqCst);
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("should not be delivered".to_string()),
        ..ScriptedSttBehavior::default()
    });

    let recover_pipeline = sim.pipeline.clone();
    let recover_task =
        tokio::spawn(async move { recover_pipeline.recover_unfinished_take(history_id).await });

    // Wait until recognition finishes and stt:final is emitted, while recovery is still in flight.
    let mut mid_events = Vec::new();
    for _ in 0..200 {
        tokio::task::yield_now().await;
        mid_events.extend(sim.ports.events.drain_events());
        if mid_events.iter().any(|(name, _)| name == "stt:final") {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        mid_events.iter().any(|(name, _)| name == "stt:final"),
        "expected stt:final before post-recognition cancellation; events={mid_events:?}"
    );

    // Cancel recovery AFTER recognize_history_audio has already returned!
    assert!(
        sim.pipeline.cancel_history_retry(),
        "history_retry_operation must stay registered across post-recognition recovery"
    );
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);

    // Immediate start() right after cancel_history_retry() must succeed!
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("new recording after recovery cancel".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline
        .start()
        .await
        .expect("immediate start() after cancelling recovery must succeed");
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);

    // Let the cancelled recovery task unwind and finish.
    tokio::time::advance(Duration::from_millis(120)).await;
    let recover_err = recover_task
        .await
        .expect("recover task join")
        .expect_err("cancelled recovery must return Err");
    assert!(recover_err.to_string().contains("cancelled"));

    // Cancelled recovery must NOT have delivered text to clipboard or mutated the dismissed row.
    assert!(
        sim.ports.clipboard.lock().unwrap().is_empty(),
        "cancelled recovery must not deliver text"
    );
    let dismissed_entry = sim
        .ports
        .history
        .get(history_id)
        .await
        .expect("get history")
        .expect("history row");
    assert_eq!(
        dismissed_entry.output_status.as_deref(),
        Some(storage::HISTORY_STATUS_DISMISSED),
        "cancelled recovery must leave the dismissed row unchanged"
    );

    // Finish the new recording cleanly.
    sim.ports.dictionary_delay_ms.store(0, Ordering::SeqCst);
    sim.push_chunks_and_settle(2, 82).await;
    sim.pipeline.stop().await.expect("stop new recording");
    sim.settle(50).await;

    // Now run recover_unfinished_take to completion and verify clean exit + cleared operation.
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("recovered take cleanly".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline
        .recover_unfinished_take(history_id)
        .await
        .expect("recover_unfinished_take ok");
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);
    assert!(
        !sim.pipeline.cancel_history_retry(),
        "completed recovery must clear history_retry_operation"
    );
    let recovered_entry = sim
        .ports
        .history
        .get(history_id)
        .await
        .expect("get history")
        .expect("history row");
    assert_eq!(recovered_entry.raw_text, "recovered take cleanly");

    sim.record_step(
        "recover_unfinished_take_cancel_and_complete",
        PipelineState::Idle,
    )
    .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn recovering_older_failed_take_preserves_newer_sessions_retry_audio() {
    let mut sim = SimHarness::new(1901);

    // Session 1: disconnect failure -> saves recognition_failed row 1 + RetryAudio(session 1).
    let s1_chunk = SimHarness::synthetic_pcm_chunk(11);
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Error("session 1 disconnect error".to_string()),
        retain_retry_audio_on_failure: true,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start session 1");
    if let Some(ctrl) = sim.ports.audio.active_control() {
        assert!(ctrl.send_chunk(s1_chunk.clone()).await);
    }
    sim.settle(30).await;
    sim.pipeline.stop().await.expect("stop session 1");
    sim.settle(30).await;
    sim.wait_for_idle().await;
    assert!(sim.pipeline.has_retry_audio());

    // Session 2: disconnect failure -> saves recognition_failed row 2 + replaces RetryAudio(session 2).
    let s2_chunk = SimHarness::synthetic_pcm_chunk(22);
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Error("session 2 disconnect error".to_string()),
        retain_retry_audio_on_failure: true,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start session 2");
    if let Some(ctrl) = sim.ports.audio.active_control() {
        assert!(ctrl.send_chunk(s2_chunk.clone()).await);
    }
    sim.settle(30).await;
    sim.pipeline.stop().await.expect("stop session 2");
    sim.settle(30).await;
    sim.wait_for_idle().await;
    assert!(sim.pipeline.has_retry_audio());

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 2);
    let row2_id = rows[0].id;
    let row1_id = rows[1].id;

    // Recovering OLDER row 1 must NOT wipe Session 2's in-memory RetryAudio!
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("recovered row 1".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline
        .recover_unfinished_take(row1_id)
        .await
        .expect("recover older row 1");
    assert!(
        sim.pipeline.has_retry_audio(),
        "recovering older recognition_failed row must not wipe newer session's RetryAudio"
    );

    // Replaying retry_transcription must still replay Session 2's PCM, not fail or replay Session 1.
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Error("keep retry audio for row 2 check".to_string()),
        ..ScriptedSttBehavior::default()
    });
    let _ = sim.pipeline.retry_transcription().await;
    assert_eq!(sim.ports.stt.last_retry_pcm(), s2_chunk);
    assert!(sim.pipeline.has_retry_audio());

    // Recovering row 2 (which DOES own the current RetryAudio) clears it cleanly.
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("recovered row 2".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline
        .recover_unfinished_take(row2_id)
        .await
        .expect("recover owning row 2");
    assert!(
        !sim.pipeline.has_retry_audio(),
        "recovering the owning recognition_failed row must clear its RetryAudio"
    );

    sim.record_step("scoped_retry_audio_recovery", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn retry_audio_auto_expires_after_600s_virtual_time_and_records_virtual_duration() {
    let mut sim = SimHarness::new(1902);

    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Error("disconnect failure for expiry".to_string()),
        retain_retry_audio_on_failure: true,
        ..ScriptedSttBehavior::default()
    });

    sim.pipeline.start().await.expect("start recording");
    sim.push_chunks_and_settle(2, 19).await;
    // Advance virtual clock by 3.5 seconds while recording.
    tokio::time::advance(Duration::from_millis(3500)).await;
    sim.pipeline.stop().await.expect("stop recording");
    sim.settle(30).await;
    sim.wait_for_idle().await;

    assert!(sim.pipeline.has_retry_audio());
    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    let duration_ms = rows[0].duration_ms.expect("virtual duration_ms recorded");
    assert!(
        duration_ms >= 3500,
        "expected virtual recording duration_ms >= 3500ms, got {duration_ms}ms"
    );

    // Advance virtual time to 599s — RetryAudio must still be retained.
    let _ = sim.ports.events.drain_events();
    tokio::time::advance(Duration::from_secs(598)).await;
    sim.settle(0).await;
    assert!(sim.pipeline.has_retry_audio());

    // Advance past the 600s expiry timer — RetryAudio must auto-expire deterministically!
    tokio::time::advance(Duration::from_secs(5)).await;
    sim.settle(0).await;
    assert!(
        !sim.pipeline.has_retry_audio(),
        "RetryAudio must auto-expire after 600s of virtual time"
    );
    let events = sim.ports.events.drain_events();
    assert!(
        events
            .iter()
            .any(|(name, payload)| name == "pipeline:retry_available"
                && payload == &serde_json::json!(false)),
        "expected pipeline:retry_available(false) on expiry; events={events:?}"
    );

    sim.record_step("retry_audio_virtual_expiry", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn selected_text_enabled_completes_on_current_thread_runtime_without_panic() {
    let mut sim = SimHarness::new(1903);
    sim.ports.config.lock().unwrap().selected_text_enabled = true;

    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("selected text safe".to_string()),
        ..ScriptedSttBehavior::default()
    });

    sim.pipeline.start().await.expect("start recording");
    sim.push_chunks_and_settle(2, 33).await;
    sim.pipeline
        .stop()
        .await
        .expect("stop with selected_text_enabled on current_thread runtime must not panic");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].raw_text, "selected text safe");
    sim.record_step("selected_text_current_thread", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn concurrent_join_races_stop_abort_dismiss_deadline_capsule_and_preparing_cancel() {
    let mut sim = SimHarness::new(2001);

    // 1. Mid-Preparing abort (auto_ready: false — capture never signals ready)
    sim.ports.audio.push_script(CaptureScript {
        startup_error: None,
        auto_ready: false,
        initial_heard_audio: false,
    });
    sim.ports.stt.push_script(ScriptedSttBehavior {
        connect_delay_ms: 40,
        ..ScriptedSttBehavior::default()
    });
    let p_start = sim.pipeline.clone();
    let p_abort = sim.pipeline.clone();
    let _ = tokio::join!(p_start.start(), async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        p_abort.abort();
    });
    sim.settle(50).await;
    sim.wait_for_idle().await;
    sim.record_step("mid_preparing_abort", PipelineState::Preparing)
        .await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);

    // 2. Concurrent stop() + abort() during Transcribing (disconnect_delay_ms > 0)
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_delay_ms: 30,
        disconnect_mode: SttDisconnectMode::Text("raced stop abort".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start for stop+abort");
    sim.push_chunks_and_settle(2, 1).await;
    let p_stop = sim.pipeline.clone();
    let p_abort = sim.pipeline.clone();
    let _ = tokio::join!(p_stop.stop(), async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        p_abort.abort();
    });
    sim.settle(50).await;
    sim.wait_for_idle().await;
    sim.record_step("join_stop_abort_transcribing", PipelineState::Recording)
        .await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);

    // 3. Concurrent stop() + dismiss() during Transcribing
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_delay_ms: 30,
        disconnect_mode: SttDisconnectMode::Text("raced stop dismiss".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start for stop+dismiss");
    sim.push_chunks_and_settle(2, 2).await;
    let p_stop = sim.pipeline.clone();
    let p_dismiss = sim.pipeline.clone();
    let _ = tokio::join!(p_stop.stop(), async move {
        tokio::time::sleep(Duration::from_millis(10)).await;
        p_dismiss.dismiss();
    });
    sim.settle(50).await;
    sim.wait_for_idle().await;
    sim.record_step("join_stop_dismiss_transcribing", PipelineState::Recording)
        .await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);

    // 4. Concurrent stop() + deadline firing simultaneously
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_delay_ms: 20,
        disconnect_mode: SttDisconnectMode::Text("raced stop deadline".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start for stop+deadline");
    sim.push_chunks_and_settle(2, 3).await;
    tokio::time::advance(Duration::from_secs(599)).await;
    let p_stop = sim.pipeline.clone();
    let _ = tokio::join!(p_stop.stop(), tokio::time::advance(Duration::from_secs(5)));
    sim.settle(50).await;
    sim.wait_for_idle().await;
    sim.record_step("join_stop_deadline", PipelineState::Recording)
        .await;
    assert_eq!(sim.pipeline.current_state(), PipelineState::Idle);

    // 5. abort() -> immediate start() + stop_from_capsule(stale vs active session)
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior::default());
    sim.pipeline.start().await.expect("start before abort");
    let stale_sid = sim.pipeline.active_stt_session_id();
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("capsule stopped active".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.abort();
    sim.pipeline
        .start()
        .await
        .expect("immediate start after abort");
    let active_sid = sim.pipeline.active_stt_session_id();
    assert!(active_sid > stale_sid);
    sim.push_chunks_and_settle(2, 4).await;

    // Stale session id must be ignored by stop_from_capsule
    sim.pipeline
        .finish_from_capsule(Some(stale_sid))
        .await
        .expect("stale capsule stop ignored");
    assert_eq!(sim.pipeline.current_state(), PipelineState::Recording);

    // Active session id must stop cleanly
    sim.pipeline
        .finish_from_capsule(Some(active_sid))
        .await
        .expect("active capsule stop");
    sim.settle(50).await;
    sim.wait_for_idle().await;
    sim.record_step("abort_restart_and_capsule_stop", PipelineState::Recording)
        .await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert!(
        rows.iter().any(|r| r.raw_text == "capsule stopped active"),
        "expected active capsule stop transcript in history"
    );
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn streaming_transcript_events_and_empty_recv_spin_guard_under_load() {
    let mut sim = SimHarness::new(2002);

    // 1. Streaming Partial + Final + SpeechStarted/Ended + 10 consecutive Ok(None) empty recvs
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        recv_events: vec![
            TranscriptEvent::SpeechStarted,
            TranscriptEvent::Partial {
                text: "hel".to_string(),
            },
            TranscriptEvent::Final {
                text: "hello".to_string(),
                confidence: 0.95,
            },
            TranscriptEvent::Final {
                text: "world".to_string(),
                confidence: 0.95,
            },
            TranscriptEvent::SpeechEnded,
        ],
        empty_recv_count: 10,
        disconnect_mode: SttDisconnectMode::Empty,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start streaming");
    sim.push_chunks_and_settle(3, 5).await;
    sim.pipeline.stop().await.expect("stop streaming");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let events = sim.ports.events.drain_events();
    assert!(
        events.iter().any(|(name, _)| name == "stt:partial"),
        "expected stt:partial event"
    );
    assert!(
        events.iter().any(|(name, _)| name == "stt:final"),
        "expected stt:final event"
    );
    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].raw_text.trim(), "hello world");

    // 2. TranscriptEvent::Error during recording retains RetryAudio and saves failed take
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        recv_after_chunks: 2,
        recv_events: vec![TranscriptEvent::Error {
            message: "stream protocol error".to_string(),
        }],
        retain_retry_audio_on_failure: true,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start error event");
    sim.push_chunks_and_settle(2, 6).await;
    sim.pipeline.stop().await.expect("stop after error event");
    sim.settle(50).await;
    sim.wait_for_idle().await;
    assert!(sim.pipeline.has_retry_audio());

    sim.record_step("streaming_and_spin_guard", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn no_speech_cloud_retry_polish_and_privacy_toggles() {
    let mut sim = SimHarness::new(2003);

    // 1. NoSpeech (initial_heard_audio: false, empty disconnect) -> saves silent row with audio
    sim.ports.audio.push_script(CaptureScript {
        startup_error: None,
        auto_ready: true,
        initial_heard_audio: false,
    });
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Empty,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start no speech");
    sim.push_chunks_and_settle(2, 1).await;
    sim.pipeline.stop().await.expect("stop no speech");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].output_status.as_deref(),
        Some(storage::HISTORY_STATUS_SILENT)
    );
    assert!(rows[0].has_audio);

    // 2. Cloud STT + RetryAudio::for_cloud + polish_enabled: true (graceful fallback without LLM key)
    {
        let mut cfg = sim.ports.config.lock().unwrap();
        cfg.stt_provider = "cloud".to_string();
        cfg.polish_enabled = true;
    }
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Error("cloud transient 502".to_string()),
        retain_retry_audio_on_failure: true,
        use_cloud_retry_audio: true,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start cloud");
    sim.push_chunks_and_settle(2, 2).await;
    sim.pipeline.stop().await.expect("stop cloud");
    sim.settle(50).await;
    sim.wait_for_idle().await;
    assert!(sim.pipeline.has_retry_audio());
    assert!(sim.pipeline.retry_audio_credentials_stripped());

    // Replay cloud RetryAudio cleanly
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("cloud retried ok".to_string()),
        ..ScriptedSttBehavior::default()
    });
    let replayed = sim
        .pipeline
        .retry_transcription()
        .await
        .expect("cloud retry_transcription");
    assert_eq!(replayed, "cloud retried ok");
    assert!(!sim.pipeline.has_retry_audio());

    // 3. Privacy toggle: save_recording_audio = false saves transcript without audio blob
    {
        let mut cfg = sim.ports.config.lock().unwrap();
        cfg.stt_provider = "openai-whisper".to_string();
        cfg.polish_enabled = false;
        cfg.save_recording_audio = false;
    }
    *sim.ports.privacy.lock().unwrap() = Some((HistoryRetentionPolicy::default(), false));
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("text without audio".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start no audio archive");
    sim.push_chunks_and_settle(2, 3).await;
    sim.pipeline.stop().await.expect("stop no audio archive");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let rows = sim.ports.history.list(20, 0).await.expect("list history");
    let no_audio_row = rows
        .iter()
        .find(|r| r.raw_text == "text without audio")
        .expect("saved text without audio");
    assert!(!no_audio_row.has_audio);

    // 4. Privacy toggle: history_enabled = false persists no row at all
    sim.ports.config.lock().unwrap().history_enabled = false;
    *sim.ports.privacy.lock().unwrap() = Some((
        HistoryRetentionPolicy {
            enabled: false,
            ..HistoryRetentionPolicy::default()
        },
        false,
    ));
    let count_before = sim.ports.history.list(50, 0).await.unwrap().len();
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("ephemeral private text".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start private");
    sim.push_chunks_and_settle(2, 4).await;
    sim.pipeline.stop().await.expect("stop private");
    sim.settle(50).await;
    sim.wait_for_idle().await;
    assert_eq!(
        sim.ports.history.list(50, 0).await.unwrap().len(),
        count_before
    );

    sim.record_step("no_speech_cloud_polish_privacy", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}

#[tokio::test(start_paused = true)]
async fn double_recovery_idempotency_and_silent_or_ask_rows() {
    let mut sim = SimHarness::new(2004);

    // 1. Seed a dismissed row and recover it twice — second call must be rejected cleanly
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior::default());
    sim.pipeline.start().await.expect("start dismissed");
    sim.push_chunks_and_settle(2, 11).await;
    sim.pipeline.dismiss();
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let dismissed_id = sim.ports.history.list(20, 0).await.unwrap()[0].id;
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("first recovery".to_string()),
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline
        .recover_unfinished_take(dismissed_id)
        .await
        .expect("first recover_unfinished_take ok");
    let second_recover = sim.pipeline.recover_unfinished_take(dismissed_id).await;
    assert!(
        second_recover.is_err(),
        "second recover_unfinished_take on already-recovered row must fail cleanly"
    );
    assert_eq!(
        sim.ports
            .history
            .get(dismissed_id)
            .await
            .unwrap()
            .unwrap()
            .raw_text,
        "first recovery"
    );

    // 2. Seed a recognition_failed row and call retry_history_transcription twice
    sim.ports.audio.push_script(CaptureScript::default());
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Empty,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start failed");
    sim.push_chunks_and_settle(2, 12).await;
    sim.pipeline.stop().await.expect("stop failed");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let failed_id = sim
        .ports
        .history
        .list(20, 0)
        .await
        .unwrap()
        .into_iter()
        .find(|r| r.output_status.as_deref() == Some(storage::HISTORY_STATUS_RECOGNITION_FAILED))
        .expect("failed row")
        .id;
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("first history retry".to_string()),
        ..ScriptedSttBehavior::default()
    });
    assert_eq!(
        sim.pipeline
            .retry_history_transcription(failed_id)
            .await
            .expect("first retry_history_transcription ok"),
        "first history retry"
    );
    // Second retry_history_transcription on completed row must not overwrite raw_text
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Text("second retry should not overwrite".to_string()),
        ..ScriptedSttBehavior::default()
    });
    let _ = sim.pipeline.retry_history_transcription(failed_id).await;
    assert_eq!(
        sim.ports
            .history
            .get(failed_id)
            .await
            .unwrap()
            .unwrap()
            .raw_text,
        "first history retry"
    );

    // 3. Seed a silent row — recover_unfinished_take must reject it (only dismissed/recognition_failed)
    sim.ports.audio.push_script(CaptureScript {
        startup_error: None,
        auto_ready: true,
        initial_heard_audio: false,
    });
    sim.ports.stt.push_script(ScriptedSttBehavior {
        disconnect_mode: SttDisconnectMode::Empty,
        ..ScriptedSttBehavior::default()
    });
    sim.pipeline.start().await.expect("start silent");
    sim.push_chunks_and_settle(2, 13).await;
    sim.pipeline.stop().await.expect("stop silent");
    sim.settle(50).await;
    sim.wait_for_idle().await;

    let silent_id = sim
        .ports
        .history
        .list(20, 0)
        .await
        .unwrap()
        .into_iter()
        .find(|r| r.output_status.as_deref() == Some(storage::HISTORY_STATUS_SILENT))
        .expect("silent row")
        .id;
    assert!(
        sim.pipeline
            .recover_unfinished_take(silent_id)
            .await
            .is_err(),
        "recover_unfinished_take must reject silent rows"
    );

    // 4. Seed an ask-mode dismissed row — recover_unfinished_take must reject ask rows
    let ask_wav = opentypeless_lib::stt::whisper_compat::WhisperCompatProvider::build_wav(
        &[1, 0, 2, 0],
        16000,
    );
    let ask_entry = storage::HistoryEntry {
        id: 0,
        created_at: "2026-01-01T00:00:00".to_string(),
        context_profile_id: "default".to_string(),
        context_label: "Test".to_string(),
        context_icon_key: String::new(),
        context_family: opentypeless_lib::app_detector::types::ContextFamily::General,
        browser_access_status:
            opentypeless_lib::app_detector::types::BrowserAccessStatus::NotApplicable,
        provider_kind: storage::HistoryProviderKind::Byok,
        raw_text: String::new(),
        polished_text: String::new(),
        language: None,
        duration_ms: Some(100),
        active_scene_id: None,
        active_scene_source: None,
        active_scene_name: None,
        active_scene_prompt_chars: None,
        active_scene_prompt_truncated: false,
        output_status: Some(storage::HISTORY_STATUS_DISMISSED.to_string()),
        output_error: None,
        mode: "ask".to_string(),
        answer_text: None,
        ask_intent: None,
        citations: None,
        citation_supports: None,
        has_audio: true,
    };
    let ask_id = sim
        .ports
        .history
        .add_with_audio(ask_entry, &HistoryRetentionPolicy::default(), Some(ask_wav))
        .await
        .expect("insert ask row")
        .expect("ask row id");
    assert!(
        sim.pipeline.recover_unfinished_take(ask_id).await.is_err(),
        "recover_unfinished_take must reject ask-mode rows"
    );

    sim.record_step("double_recovery_and_silent_ask_rows", PipelineState::Idle)
        .await;
    sim.assert_final_invariants().await;
}
