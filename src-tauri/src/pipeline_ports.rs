use anyhow::Result;
use async_trait::async_trait;
use serde::Serialize;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tauri::{Emitter, Manager};
use tokio::sync::mpsc;

use crate::audio::capture::{AudioCaptureHandle, AudioConfig};
use crate::credentials::{resolve_stt_config_secret, SystemCredentialVault};
use crate::error::AppError;
use crate::llm;
use crate::output;
use crate::pipeline::PipelineState;
use crate::recording_deadline::CaptureReadyAt;
use crate::retry_audio::RetryProviderKind;
use crate::storage;
use crate::stt;
use crate::SessionTokenStore;

/// Event emission boundary for the voice pipeline.
pub trait EventSink: Send + Sync {
    fn emit_json(&self, event: &str, payload: serde_json::Value);

    fn emit_owned_cloud_session_invalid(&self, error: &AppError, expected_session_epoch: &str);

    fn emit_device_notice_changed(&self, device_name: Option<String>);
}

/// Serialize a typed payload and emit it through an [`EventSink`].
pub fn emit_event<T: Serialize>(sink: &dyn EventSink, event: &str, payload: T) {
    match serde_json::to_value(payload) {
        Ok(value) => sink.emit_json(event, value),
        Err(error) => tracing::warn!(event, "Failed to serialize pipeline event payload: {error}"),
    }
}

/// Audio capture startup boundary.
pub trait AudioCapturePort: Send + Sync {
    fn start(&self, config: AudioConfig) -> Result<(AudioCaptureHandle, mpsc::Receiver<Vec<u8>>)>;
}

/// STT provider factory boundary covering both live sessions and retry replays.
pub trait SttProviderFactory: Send + Sync {
    fn create(
        &self,
        provider: &str,
        custom: Option<stt::whisper_compat::WhisperCompatConfig>,
        client: Option<reqwest::Client>,
    ) -> Result<Box<dyn stt::SttProvider>>;

    fn create_retry_provider(
        &self,
        kind: &RetryProviderKind,
        client: reqwest::Client,
    ) -> Box<dyn stt::SttProvider>;
}

/// Ergonomic config accessor returned by [`PipelinePortsExt::config`].
pub struct PipelineConfigPort<'a>(pub &'a dyn PipelinePorts);

impl<'a> PipelineConfigPort<'a> {
    pub async fn load(&self) -> Result<storage::AppConfig> {
        self.0.load_config().await
    }

    pub fn with_current_history_privacy<T>(
        &self,
        operation: impl FnOnce(Option<(storage::HistoryRetentionPolicy, bool)>) -> Result<T>,
    ) -> Result<T> {
        let mut op = Some(operation);
        let mut out: Option<Result<T>> = None;
        self.0.run_with_current_history_privacy(&mut |privacy| {
            if let Some(f) = op.take() {
                out = Some(f(privacy));
            }
        });
        out.unwrap_or_else(|| Err(anyhow::anyhow!("History privacy callback did not execute")))
    }
}

/// Extension helpers on [`PipelinePorts`] for concise call sites in `pipeline.rs`.
pub trait PipelinePortsExt {
    fn config(&self) -> PipelineConfigPort<'_>;
    fn emit<T: Serialize>(&self, event: &str, payload: T);
}

impl PipelinePortsExt for dyn PipelinePorts {
    fn config(&self) -> PipelineConfigPort<'_> {
        PipelineConfigPort(self)
    }

    fn emit<T: Serialize>(&self, event: &str, payload: T) {
        emit_event(self.events().as_ref(), event, payload);
    }
}

/// Narrow external dependency bundle for [`crate::pipeline::PipelineHandle`].
///
/// Production code uses [`TauriPipelinePorts`]; deterministic simulations and
/// tests provide an in-memory implementation without requiring a Tauri runtime.
#[async_trait]
pub trait PipelinePorts: Send + Sync {
    fn events(&self) -> Arc<dyn EventSink>;
    fn audio_capture(&self) -> &dyn AudioCapturePort;
    fn stt_factory(&self) -> &dyn SttProviderFactory;

    /// Underlying Tauri handle when running inside the real desktop app.
    /// Returns `None` in headless simulations.
    fn app_handle(&self) -> Option<&tauri::AppHandle> {
        None
    }

    fn history_store(&self) -> Option<&storage::HistoryStore>;

    async fn load_config(&self) -> Result<storage::AppConfig>;

    fn run_with_current_history_privacy(
        &self,
        callback: &mut dyn FnMut(Option<(storage::HistoryRetentionPolicy, bool)>),
    );

    async fn dictionary_words(&self) -> Vec<String>;
    async fn enabled_correction_rules(&self) -> Vec<llm::CorrectionRule>;

    fn cloud_session(&self) -> crate::CloudSessionSnapshot;
    fn resolve_stt_secret(&self, config: &storage::AppConfig) -> Result<String>;

    fn is_ask_busy(&self) -> bool;
    fn is_practice_busy(&self) -> bool;
    fn all_keys_released(&self) -> std::result::Result<bool, String>;

    /// When `true`, skips OS-level microphone TCC permission checks (for simulations).
    fn assume_microphone_permission_granted(&self) -> bool {
        false
    }

    fn clipboard_write(&self, text: &str) -> Result<()>;

    /// Headless text delivery fallback used when `app_handle()` is `None`.
    fn deliver_text(
        &self,
        text: &str,
        strategy: output::InsertionStrategy,
    ) -> Result<output::OutputOutcome> {
        Ok(output::OutputOutcome {
            insert_result: output::InsertResult::copied_fallback(strategy, text.chars().count()),
            warning: None,
        })
    }

    fn enqueue_history_sync(&self, id: i64) -> Result<bool>;
    fn run_on_main_thread(&self, task: Box<dyn FnOnce() + Send>) -> Result<()>;
    fn spawn_background(&self, fut: Pin<Box<dyn Future<Output = ()> + Send + 'static>>);

    fn on_state_changed(&self, new_state: PipelineState);
    fn on_recording_input_finished(&self);
    fn on_invalidate_pending_recording_commands(&self);
    fn on_stop_audio_preview(&self);
    fn refresh_tray(&self, state: PipelineState);

    /// Current capture-ready timestamp. Simulations can bind this to Tokio virtual time.
    fn now_ready_at(&self) -> CaptureReadyAt {
        CaptureReadyAt::now()
    }

    /// Elapsed duration since `ready_at`. Simulations can bind this to Tokio virtual time.
    fn elapsed_since_ready(&self, ready_at: CaptureReadyAt) -> Duration {
        ready_at.monotonic.elapsed()
    }

    /// Capture selected text with clipboard restoration receipt.
    /// Production implementations run blocking OS selection capture on `spawn_blocking`;
    /// headless simulations default to no selection without touching the host clipboard.
    async fn capture_selected_text_receipt(
        &self,
        _abort_flag: Arc<std::sync::atomic::AtomicBool>,
    ) -> std::result::Result<crate::selection::SelectionReceipt, crate::selection::SelectionError>
    {
        Ok(crate::selection::SelectionReceipt {
            text: None,
            restoration_error: None,
        })
    }

    /// Re-verify whether the foreground selection is still active (used by `ReplaceSelection`).
    async fn capture_selected_text_if_active(
        &self,
        _abort_flag: Arc<std::sync::atomic::AtomicBool>,
    ) -> std::result::Result<Option<String>, crate::selection::SelectionError> {
        Ok(None)
    }
}

struct TauriEventSink {
    app_handle: tauri::AppHandle,
}

impl EventSink for TauriEventSink {
    fn emit_json(&self, event: &str, payload: serde_json::Value) {
        let _ = self.app_handle.emit(event, payload);
    }

    fn emit_owned_cloud_session_invalid(&self, error: &AppError, expected_session_epoch: &str) {
        crate::error::emit_owned_cloud_session_invalid(
            &self.app_handle,
            error,
            expected_session_epoch,
        );
    }

    fn emit_device_notice_changed(&self, device_name: Option<String>) {
        crate::audio::device_notice::emit_changed(&self.app_handle, device_name);
    }
}

struct DefaultAudioCapturePort;

impl AudioCapturePort for DefaultAudioCapturePort {
    fn start(&self, config: AudioConfig) -> Result<(AudioCaptureHandle, mpsc::Receiver<Vec<u8>>)> {
        AudioCaptureHandle::start(config)
    }
}

pub struct DefaultSttProviderFactory;

impl SttProviderFactory for DefaultSttProviderFactory {
    fn create(
        &self,
        provider: &str,
        custom: Option<stt::whisper_compat::WhisperCompatConfig>,
        client: Option<reqwest::Client>,
    ) -> Result<Box<dyn stt::SttProvider>> {
        stt::create_provider(provider, custom, client).map_err(anyhow::Error::from)
    }

    fn create_retry_provider(
        &self,
        kind: &RetryProviderKind,
        client: reqwest::Client,
    ) -> Box<dyn stt::SttProvider> {
        match kind {
            RetryProviderKind::WhisperCompat(whisper_config) => {
                Box::new(stt::whisper_compat::WhisperCompatProvider::with_client(
                    whisper_config.clone(),
                    client,
                ))
            }
            RetryProviderKind::Cloud { api_base_url } => Box::new(
                stt::cloud::CloudSttProvider::with_client(api_base_url.clone(), client),
            ),
        }
    }
}

/// Default production [`PipelinePorts`] adapter backed by `tauri::AppHandle`.
pub struct TauriPipelinePorts {
    app_handle: tauri::AppHandle,
    event_sink: Arc<dyn EventSink>,
    audio_capture: DefaultAudioCapturePort,
    stt_factory: DefaultSttProviderFactory,
}

impl TauriPipelinePorts {
    pub fn new(app_handle: tauri::AppHandle) -> Self {
        let event_sink: Arc<dyn EventSink> = Arc::new(TauriEventSink {
            app_handle: app_handle.clone(),
        });
        Self {
            app_handle,
            event_sink,
            audio_capture: DefaultAudioCapturePort,
            stt_factory: DefaultSttProviderFactory,
        }
    }
}

#[async_trait]
impl PipelinePorts for TauriPipelinePorts {
    fn events(&self) -> Arc<dyn EventSink> {
        self.event_sink.clone()
    }

    fn audio_capture(&self) -> &dyn AudioCapturePort {
        &self.audio_capture
    }

    fn stt_factory(&self) -> &dyn SttProviderFactory {
        &self.stt_factory
    }

    fn app_handle(&self) -> Option<&tauri::AppHandle> {
        Some(&self.app_handle)
    }

    fn history_store(&self) -> Option<&storage::HistoryStore> {
        self.app_handle
            .try_state::<storage::HistoryStore>()
            .map(|state| state.inner())
    }

    async fn load_config(&self) -> Result<storage::AppConfig> {
        self.app_handle
            .state::<storage::ConfigManager>()
            .load()
            .await
    }

    fn run_with_current_history_privacy(
        &self,
        callback: &mut dyn FnMut(Option<(storage::HistoryRetentionPolicy, bool)>),
    ) {
        let config_manager = self.app_handle.state::<storage::ConfigManager>();
        let _ = config_manager.with_current_history_privacy(|privacy| {
            callback(privacy);
            Ok(())
        });
    }

    async fn dictionary_words(&self) -> Vec<String> {
        self.app_handle
            .state::<storage::DictionaryStore>()
            .words()
            .await
    }

    async fn enabled_correction_rules(&self) -> Vec<llm::CorrectionRule> {
        self.app_handle
            .state::<storage::DictionaryStore>()
            .enabled_correction_rules()
            .await
            .into_iter()
            .map(|rule| llm::CorrectionRule {
                id: rule.id,
                pattern: rule.pattern,
                replacement: rule.replacement,
                enabled: rule.enabled,
            })
            .collect()
    }

    fn cloud_session(&self) -> crate::CloudSessionSnapshot {
        self.app_handle.state::<SessionTokenStore>().snapshot()
    }

    fn resolve_stt_secret(&self, config: &storage::AppConfig) -> Result<String> {
        resolve_stt_config_secret(config, &SystemCredentialVault)
    }

    fn is_ask_busy(&self) -> bool {
        self.app_handle
            .state::<crate::commands::ask::AskDictationState>()
            .is_busy()
    }

    fn is_practice_busy(&self) -> bool {
        self.app_handle
            .try_state::<crate::practice::PracticeState>()
            .is_some_and(|state| state.is_busy())
    }

    fn all_keys_released(&self) -> std::result::Result<bool, String> {
        crate::shortcut_release::all_keys_released()
    }

    fn clipboard_write(&self, text: &str) -> Result<()> {
        use tauri_plugin_clipboard_manager::ClipboardExt;
        self.app_handle
            .clipboard()
            .write_text(text.to_string())
            .map_err(anyhow::Error::from)
    }

    fn enqueue_history_sync(&self, id: i64) -> Result<bool> {
        crate::history_sync_commands::enqueue_saved_history_if_authorized(&self.app_handle, id)
            .map_err(anyhow::Error::msg)
    }

    fn run_on_main_thread(&self, task: Box<dyn FnOnce() + Send>) -> Result<()> {
        self.app_handle
            .run_on_main_thread(task)
            .map_err(anyhow::Error::from)
    }

    fn spawn_background(&self, fut: Pin<Box<dyn Future<Output = ()> + Send + 'static>>) {
        tauri::async_runtime::spawn(fut);
    }

    fn on_state_changed(&self, new_state: PipelineState) {
        crate::audio::output_mute::on_recording_changed(
            &self.app_handle,
            new_state == PipelineState::Recording,
        );
        crate::escape_cancel::on_pipeline_changed(&self.app_handle, new_state);
    }

    fn on_recording_input_finished(&self) {
        crate::hotkey::recording_input_finished(&self.app_handle);
    }

    fn on_invalidate_pending_recording_commands(&self) {
        crate::hotkey::invalidate_pending_recording_commands(&self.app_handle);
    }

    fn on_stop_audio_preview(&self) {
        crate::audio::preview::stop_for_voice_operation(&self.app_handle);
    }

    fn refresh_tray(&self, state: PipelineState) {
        if let Some(tray_handle) = self.app_handle.try_state::<crate::TrayHandle>() {
            let tooltip = match state {
                PipelineState::Preparing => "OpenTypeless - Preparing...",
                PipelineState::Recording => "OpenTypeless - Recording...",
                PipelineState::Transcribing => "OpenTypeless - Transcribing...",
                PipelineState::Polishing => "OpenTypeless - Polishing...",
                PipelineState::Outputting => "OpenTypeless - Outputting...",
                PipelineState::AskRecording => "OpenTypeless - Ask...",
                PipelineState::AskThinking => "OpenTypeless - Answering...",
                PipelineState::Idle => "OpenTypeless",
            };
            if let Ok(t) = tray_handle.tray.lock() {
                let _ = t.set_tooltip(Some(tooltip));
            }
        }
        crate::refresh_tray(&self.app_handle);
    }

    async fn capture_selected_text_receipt(
        &self,
        abort_flag: Arc<std::sync::atomic::AtomicBool>,
    ) -> std::result::Result<crate::selection::SelectionReceipt, crate::selection::SelectionError>
    {
        tokio::task::spawn_blocking(move || {
            crate::selection::capture_selected_text_receipt(&|| {
                !abort_flag.load(std::sync::atomic::Ordering::SeqCst)
            })
        })
        .await
        .map_err(|_| crate::selection::SelectionError::ReadFailed)?
    }

    async fn capture_selected_text_if_active(
        &self,
        abort_flag: Arc<std::sync::atomic::AtomicBool>,
    ) -> std::result::Result<Option<String>, crate::selection::SelectionError> {
        tokio::task::spawn_blocking(move || {
            crate::selection::capture_selected_text_if_active(&|| {
                !abort_flag.load(std::sync::atomic::Ordering::SeqCst)
            })
        })
        .await
        .map_err(|_| crate::selection::SelectionError::ReadFailed)?
    }
}
