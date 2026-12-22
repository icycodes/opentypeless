use async_trait::async_trait;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::{Mutex, OnceLock};

use crate::error::{managed_cloud_error, AppError};
use crate::with_desktop_client_version;

use super::managed_audio::{
    encode_pcm_to_ogg_opus, select_managed_payload, ManagedAudioEncoderWorker,
    ManagedAudioPayloadKind,
};
use super::whisper_compat::WhisperCompatProvider;
use super::{SttConfig, SttProvider, TranscriptEvent};

/// Cloud STT provider that proxies audio through the talkmore-web API.
/// Auth token is passed via the api_key field. Quota is enforced server-side.
pub struct CloudSttProvider {
    stt_config: Option<SttConfig>,
    audio_buffer: Vec<u8>,
    retry_audio: Option<crate::retry_audio::RetryAudio>,
    managed_audio_worker: Option<ManagedAudioEncoderWorker>,
    managed_audio_failed: bool,
    client: reqwest::Client,
    api_base_url: String,
}

/// Max audio buffer: ~24 MB PCM ≈ 12.5 min at 16kHz 16-bit mono.
const MAX_AUDIO_BYTES: usize = 24 * 1024 * 1024;
const MAX_TRANSCRIPT_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
const MAX_ERROR_RESPONSE_BYTES: usize = 65536;
const MAX_UPLOAD_ATTEMPTS: u32 = 3;
const PAYLOAD_KIND_WAV: &str = "wav";
const PAYLOAD_KIND_OGG_OPUS: &str = "ogg_opus";
const WAV_HEADER_BYTES: u64 = 44;
const MANAGED_INTENT_WARMUP_INTERVAL: std::time::Duration = std::time::Duration::from_secs(4 * 60);
const MANAGED_INTENT_WARMUP_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

fn retry_backoff(attempt_number: u32) -> std::time::Duration {
    std::time::Duration::from_millis(1000 * 2u64.pow(attempt_number.saturating_sub(1)))
}

fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
}

fn is_retryable_transport_error(error: &reqwest::Error) -> bool {
    if error.is_builder()
        || error.is_redirect()
        || error.is_status()
        || error.is_body()
        || error.is_decode()
    {
        return false;
    }
    error.is_timeout() || error.is_connect() || error.is_request()
}

#[derive(Default)]
struct ManagedIntentWarmupGate {
    sessions: HashMap<u64, ManagedIntentWarmupEntry>,
}

struct ManagedIntentWarmupEntry {
    last_attempt: std::time::Instant,
    in_flight: bool,
}

impl ManagedIntentWarmupGate {
    fn try_begin(&mut self, session_key: u64, now: std::time::Instant) -> bool {
        self.sessions.retain(|_, entry| {
            entry.in_flight
                || now.saturating_duration_since(entry.last_attempt)
                    < MANAGED_INTENT_WARMUP_INTERVAL * 2
        });
        if let Some(entry) = self.sessions.get_mut(&session_key) {
            if entry.in_flight
                || now.saturating_duration_since(entry.last_attempt)
                    < MANAGED_INTENT_WARMUP_INTERVAL
            {
                return false;
            }
            entry.last_attempt = now;
            entry.in_flight = true;
        } else {
            self.sessions.insert(
                session_key,
                ManagedIntentWarmupEntry {
                    last_attempt: now,
                    in_flight: true,
                },
            );
        }
        true
    }

    fn finish(&mut self, session_key: u64) {
        if let Some(entry) = self.sessions.get_mut(&session_key) {
            entry.in_flight = false;
        }
    }
}

fn managed_intent_warmup_gate() -> &'static Mutex<ManagedIntentWarmupGate> {
    static GATE: OnceLock<Mutex<ManagedIntentWarmupGate>> = OnceLock::new();
    GATE.get_or_init(|| Mutex::new(ManagedIntentWarmupGate::default()))
}

/// Wake the managed account/quota compute only for real Cloud use. This is
/// deliberately detached from audio readiness and recording finalization.
pub fn warm_managed_cloud_on_intent(client: reqwest::Client, session_token: String) {
    if session_token.trim().is_empty() {
        return;
    }
    let mut token_hasher = std::collections::hash_map::DefaultHasher::new();
    session_token.hash(&mut token_hasher);
    let session_key = token_hasher.finish();
    let should_start = managed_intent_warmup_gate()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .try_begin(session_key, std::time::Instant::now());
    if !should_start {
        tracing::debug!("Managed Cloud intent warm-up skipped (recent or already running)");
        return;
    }

    tokio::spawn(async move {
        let result = with_desktop_client_version(
            client.get(format!("{}/api/subscription/status", crate::api_base_url())),
        )
        .header("Authorization", format!("Bearer {session_token}"))
        .timeout(MANAGED_INTENT_WARMUP_TIMEOUT)
        .send()
        .await;
        match result {
            Ok(response) => {
                let status = response.status();
                let _ = response.bytes().await;
                tracing::debug!(%status, "Managed Cloud intent warm-up completed");
            }
            Err(error) => {
                tracing::debug!(
                    "Managed Cloud intent warm-up failed without blocking capture: {error}"
                );
            }
        }
        managed_intent_warmup_gate()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .finish(session_key);
    });
}

struct CloudAudioPayload {
    bytes: Vec<u8>,
    file_name: &'static str,
    mime_type: &'static str,
    kind: &'static str,
}

fn parse_cloud_transcript(body: &str) -> Result<Option<String>, AppError> {
    let invalid = || AppError::Config("Invalid cloud transcription response".into());
    let value: serde_json::Value = serde_json::from_str(body).map_err(|_| invalid())?;
    let object = value.as_object().ok_or_else(invalid)?;
    if object.contains_key("error") {
        return Err(invalid());
    }
    let text = object
        .get("text")
        .and_then(serde_json::Value::as_str)
        .ok_or_else(invalid)?
        .trim()
        .to_string();
    Ok(if text.is_empty() { None } else { Some(text) })
}

fn stream_serial(operation_id: Option<&str>) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for byte in operation_id.unwrap_or("opentypeless-cloud-stt").bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash.max(1)
}

fn wav_safe_seconds(config: &SttConfig) -> Option<u32> {
    let managed = config.managed_audio?;
    let wav_cap = managed.preferred_wav_max_bytes.min(managed.max_audio_bytes);
    let pcm_budget = wav_cap.saturating_sub(WAV_HEADER_BYTES);
    let bytes_per_second = u64::from(config.sample_rate).checked_mul(2)?;
    let seconds = pcm_budget.checked_div(bytes_per_second)?;
    Some(seconds.min(u64::from(u32::MAX)) as u32)
}

fn contains_quota_marker(value: &str) -> bool {
    let value = value.to_ascii_lowercase();
    value.contains("quota")
        || value.contains("limit exceeded")
        || value.contains("usage exceeded")
        || value.contains("byok")
}

fn has_quota_marker(value: &serde_json::Value) -> bool {
    for field in ["code", "error_code", "type"] {
        if value
            .get(field)
            .and_then(|v| v.as_str())
            .is_some_and(contains_quota_marker)
        {
            return true;
        }
    }

    for field in ["error", "message"] {
        if let Some(item) = value.get(field) {
            if let Some(message) = item.as_str() {
                if contains_quota_marker(message) {
                    return true;
                }
            } else if has_quota_marker(item) {
                return true;
            }
        }
    }

    false
}

fn cloud_stt_forbidden_error(body: &str) -> AppError {
    let parsed = serde_json::from_str::<serde_json::Value>(body).ok();

    if let Some(value) = parsed.as_ref() {
        if has_quota_marker(value) {
            return AppError::Quota("Cloud STT quota exceeded".into());
        }
    }

    AppError::Auth("Cloud STT access denied".to_string())
}

impl CloudSttProvider {
    pub fn new(api_base_url: String) -> Self {
        Self {
            stt_config: None,
            audio_buffer: Vec::new(),
            retry_audio: None,
            managed_audio_worker: None,
            managed_audio_failed: false,
            client: crate::build_shared_http_client(),
            api_base_url,
        }
    }

    pub fn with_client(api_base_url: String, client: reqwest::Client) -> Self {
        Self {
            stt_config: None,
            audio_buffer: Vec::new(),
            retry_audio: None,
            managed_audio_worker: None,
            managed_audio_failed: false,
            client,
            api_base_url,
        }
    }

    async fn build_payload(
        &mut self,
        pcm: Vec<u8>,
        config: &SttConfig,
    ) -> Result<CloudAudioPayload, AppError> {
        let managed_audio_worker = self.managed_audio_worker.take();
        let managed_audio_failed = std::mem::replace(&mut self.managed_audio_failed, false);
        let Some(managed_config) = config.managed_audio else {
            return Ok(CloudAudioPayload {
                bytes: WhisperCompatProvider::build_wav(&pcm, config.sample_rate),
                file_name: "audio.wav",
                mime_type: "audio/wav",
                kind: PAYLOAD_KIND_WAV,
            });
        };

        let wav_len = pcm.len().saturating_add(WAV_HEADER_BYTES as usize);
        match select_managed_payload(wav_len, managed_config) {
            ManagedAudioPayloadKind::Wav => {
                // Preserve the historical short-recording payload byte for byte.
                // Dropping the sender lets the worker exit without delaying stop().
                drop(managed_audio_worker);
                Ok(CloudAudioPayload {
                    bytes: WhisperCompatProvider::build_wav(&pcm, config.sample_rate),
                    file_name: "audio.wav",
                    mime_type: "audio/wav",
                    kind: PAYLOAD_KIND_WAV,
                })
            }
            ManagedAudioPayloadKind::OggOpus => {
                if config.sample_rate != 16_000 {
                    drop(managed_audio_worker);
                    let safe_wav_max = managed_config
                        .preferred_wav_max_bytes
                        .min(managed_config.max_audio_bytes);
                    return Err(AppError::Config(format!(
                        "managed_audio_unsupported_sample_rate: managed Opus requires 16 kHz input (got {} Hz) and WAV payload ({wav_len} bytes) exceeds the safe WAV limit ({safe_wav_max} bytes)",
                        config.sample_rate,
                    )));
                }
                let input_samples = (pcm.len() / 2) as u64;
                let worker_result = match managed_audio_worker {
                    Some(worker) if !managed_audio_failed => Some(worker.finish().await),
                    Some(_) | None => None,
                };
                let encoded = match worker_result {
                    Some(Ok(encoded)) => encoded,
                    Some(Err(error)) => {
                        tracing::warn!(
                            code = error.code,
                            "Managed Opus worker failed; retrying once from retained PCM: {}",
                            error
                        );
                        encode_managed_audio_fallback(
                            pcm,
                            stream_serial(config.operation_id.as_deref()),
                            managed_config,
                        )
                        .await?
                    }
                    None => {
                        encode_managed_audio_fallback(
                            pcm,
                            stream_serial(config.operation_id.as_deref()),
                            managed_config,
                        )
                        .await?
                    }
                };
                if encoded.original_samples != input_samples {
                    return Err(AppError::Config(
                        "managed_audio_too_large: recording exceeds the supported audio limit"
                            .into(),
                    ));
                }
                Ok(CloudAudioPayload {
                    bytes: encoded.bytes,
                    file_name: "audio.ogg",
                    mime_type: "audio/ogg; codecs=opus",
                    kind: PAYLOAD_KIND_OGG_OPUS,
                })
            }
        }
    }
}

async fn encode_managed_audio_fallback(
    pcm: Vec<u8>,
    serial: u32,
    config: super::managed_audio::ManagedAudioEncodingConfig,
) -> Result<super::managed_audio::EncodedManagedAudio, AppError> {
    tokio::task::spawn_blocking(move || encode_pcm_to_ogg_opus(&pcm, serial, config))
        .await
        .map_err(|error| {
            AppError::Config(format!(
                "managed_audio_encode_failed: fallback task failed: {error}"
            ))
        })?
        .map_err(|error| AppError::Config(format!("{}: {}", error.code, error)))
}

#[async_trait]
impl SttProvider for CloudSttProvider {
    async fn connect(&mut self, config: &SttConfig) -> Result<(), AppError> {
        self.stt_config = None;
        self.audio_buffer.clear();
        self.retry_audio = None;
        self.managed_audio_worker.take();
        self.managed_audio_failed = false;
        if config.api_key.trim().is_empty() {
            return Err(AppError::Auth(
                "Cloud STT: session token is missing. Please sign in first.".to_string(),
            ));
        }
        self.stt_config = Some(config.clone());
        if let Some(managed_config) = config.managed_audio {
            if config.sample_rate != 16_000 {
                tracing::warn!(
                    sample_rate = config.sample_rate,
                    "Managed Opus requires 16 kHz input; retaining the safe WAV fallback"
                );
                self.managed_audio_failed = true;
            } else {
                match ManagedAudioEncoderWorker::start(
                    stream_serial(config.operation_id.as_deref()),
                    managed_config,
                ) {
                    Ok(worker) => self.managed_audio_worker = Some(worker),
                    Err(error) => {
                        tracing::warn!(
                            code = error.code,
                            "Managed Opus initialization failed; retaining the safe WAV fallback: {}",
                            error
                        );
                        self.managed_audio_failed = true;
                    }
                }
            }
        }
        tracing::info!("Cloud STT provider ready (buffering mode)");
        Ok(())
    }

    async fn send_audio(&mut self, chunk: &[u8]) -> Result<(), AppError> {
        if self.stt_config.is_none() {
            return Err(AppError::Config("Cloud STT is not connected".into()));
        }
        if self.audio_buffer.len() + chunk.len() > MAX_AUDIO_BYTES {
            return Err(AppError::Config(
                "Cloud STT: audio exceeds maximum length (~12 min)".to_string(),
            ));
        }
        self.audio_buffer.extend_from_slice(chunk);
        if let Some(worker) = self.managed_audio_worker.as_ref() {
            if let Err(error) = worker.try_send_pcm(chunk) {
                tracing::warn!(
                    code = error.code,
                    "Managed Opus worker fell behind; retaining PCM for one stop-time retry: {}",
                    error
                );
                self.managed_audio_failed = true;
                self.managed_audio_worker.take();
            }
        }
        Ok(())
    }

    async fn recv_transcript(&mut self) -> Result<Option<TranscriptEvent>, AppError> {
        // Cloud STT is file-upload based and returns the final transcript from
        // disconnect(); keep this future pending so the pipeline select loop
        // waits for audio chunks instead of busy-spinning while recording.
        std::future::pending().await
    }

    async fn disconnect(&mut self) -> Result<Option<String>, AppError> {
        let config = match self.stt_config.take() {
            Some(config) => config,
            None => {
                self.managed_audio_worker.take();
                self.managed_audio_failed = false;
                return Ok(None);
            }
        };

        if self.audio_buffer.is_empty() {
            self.managed_audio_worker.take();
            self.managed_audio_failed = false;
            self.retry_audio = None;
            tracing::info!("Cloud STT: no audio buffered, skipping");
            return Ok(None);
        }

        let pcm = std::mem::take(&mut self.audio_buffer);
        self.retry_audio = crate::retry_audio::RetryAudio::for_cloud(
            self.api_base_url.clone(),
            config.clone(),
            pcm.clone(),
        );
        let audio_len_secs = pcm.len() as f64 / (config.sample_rate as f64 * 2.0);
        let payload = self.build_payload(pcm, &config).await?;
        let payload_bytes = payload.bytes.len();
        let request_timeout = crate::cloud_request::stt_timeout(payload_bytes);
        let provider_name = self.name();
        tracing::info!(
            provider = provider_name,
            payload_kind = payload.kind,
            payload_bytes,
            "Cloud STT: sending {:.1}s of audio for transcription as {} ({} bytes)",
            audio_len_secs,
            payload.mime_type,
            payload_bytes
        );

        let request = async {
            let mut attempt = 0u32;
            loop {
                let attempt_number = attempt + 1;
                let file_part = reqwest::multipart::Part::bytes(payload.bytes.clone())
                    .file_name(payload.file_name)
                    .mime_str(payload.mime_type)
                    .map_err(|e| AppError::Config(e.to_string()))?;

                let mut form = reqwest::multipart::Form::new().part("audio", file_part);

                if let Some(ref lang) = config.language {
                    form = form.text("language", lang.clone());
                }
                if let Some(operation_id) = config.operation_id.as_deref() {
                    form = form
                        .text("operationId", operation_id.to_string())
                        .text("stageKey", format!("{operation_id}:stt"))
                        .text("requestType", "voice_pipeline")
                        .text("clientVersion", crate::desktop_client_version());
                }

                let attempt_started = tokio::time::Instant::now();
                let resp_result = with_desktop_client_version(
                    self.client
                        .post(format!("{}/api/proxy/stt", self.api_base_url)),
                )
                .header("Authorization", format!("Bearer {}", config.api_key))
                .multipart(form)
                .timeout(request_timeout)
                .send()
                .await;
                let elapsed_ms = attempt_started.elapsed().as_millis() as u64;

                match resp_result {
                    Ok(resp) => {
                        let status = resp.status();
                        let response_limit = if status.is_success() {
                            MAX_TRANSCRIPT_RESPONSE_BYTES
                        } else {
                            MAX_ERROR_RESPONSE_BYTES
                        };
                        let bytes =
                            crate::cloud_request::read_response_with_limit(resp, response_limit)
                                .await?;
                        let body = if status.is_success() {
                            String::from_utf8(bytes).map_err(|_| {
                                AppError::Config("Invalid cloud transcription response".into())
                            })?
                        } else {
                            String::from_utf8_lossy(&bytes).into_owned()
                        };

                        if status.is_success() {
                            let text = parse_cloud_transcript(&body)?;
                            tracing::info!(
                                provider = provider_name,
                                attempt = attempt_number,
                                status = status.as_u16(),
                                payload_kind = payload.kind,
                                payload_bytes,
                                elapsed_ms,
                                "Cloud STT transcription: {} chars",
                                text.as_ref().map_or(0, String::len)
                            );
                            return Ok(text);
                        } else if let Some(error) = managed_cloud_error(status.as_u16(), &body) {
                            tracing::warn!(
                                provider = provider_name,
                                attempt = attempt_number,
                                status = status.as_u16(),
                                payload_kind = payload.kind,
                                payload_bytes,
                                elapsed_ms,
                                "Cloud STT session invalid"
                            );
                            return Err(error);
                        } else if status.as_u16() == 403 {
                            tracing::warn!(
                                provider = provider_name,
                                attempt = attempt_number,
                                status = status.as_u16(),
                                payload_kind = payload.kind,
                                payload_bytes,
                                elapsed_ms,
                                "Cloud STT forbidden"
                            );
                            return Err(cloud_stt_forbidden_error(&body));
                        } else if is_retryable_status(status)
                            && attempt_number < MAX_UPLOAD_ATTEMPTS
                        {
                            let kind = if status == reqwest::StatusCode::TOO_MANY_REQUESTS {
                                "rate limited"
                            } else {
                                "server error"
                            };
                            tracing::warn!(
                                provider = provider_name,
                                attempt = attempt_number,
                                status = status.as_u16(),
                                payload_kind = payload.kind,
                                payload_bytes,
                                elapsed_ms,
                                "Cloud STT {} {} (attempt {}/{})",
                                kind,
                                status,
                                attempt_number,
                                MAX_UPLOAD_ATTEMPTS
                            );
                            attempt += 1;
                            tokio::time::sleep(retry_backoff(attempt)).await;
                            continue;
                        } else {
                            tracing::error!(
                                provider = provider_name,
                                attempt = attempt_number,
                                status = status.as_u16(),
                                payload_kind = payload.kind,
                                payload_bytes,
                                elapsed_ms,
                                "Cloud STT HTTP {}",
                                status
                            );
                            return Err(AppError::Api {
                                status: status.as_u16(),
                                body: String::new(),
                            });
                        }
                    }
                    Err(e)
                        if is_retryable_transport_error(&e)
                            && attempt_number < MAX_UPLOAD_ATTEMPTS =>
                    {
                        let kind = if e.is_timeout() {
                            "timeout"
                        } else if e.is_connect() {
                            "connect error"
                        } else {
                            "transport error"
                        };
                        tracing::warn!(
                            provider = provider_name,
                            attempt = attempt_number,
                            status = 0u16,
                            payload_kind = payload.kind,
                            payload_bytes,
                            elapsed_ms,
                            "Cloud STT {} (attempt {}/{})",
                            kind,
                            attempt_number,
                            MAX_UPLOAD_ATTEMPTS
                        );
                        attempt += 1;
                        tokio::time::sleep(retry_backoff(attempt)).await;
                        continue;
                    }
                    Err(e) => {
                        tracing::error!(
                            provider = provider_name,
                            attempt = attempt_number,
                            status = e.status().map_or(0u16, |s| s.as_u16()),
                            payload_kind = payload.kind,
                            payload_bytes,
                            elapsed_ms,
                            "Cloud STT upload transport failed"
                        );
                        return Err(e.into());
                    }
                }
            }
        };
        let result = tokio::time::timeout(request_timeout, request)
            .await
            .unwrap_or(Err(AppError::Timeout(request_timeout)));
        if result.is_ok() {
            self.retry_audio = None;
        }
        result
    }

    fn take_retry_audio(&mut self) -> Option<crate::retry_audio::RetryAudio> {
        if let Some(audio) = self.retry_audio.take() {
            return Some(audio);
        }
        let config = self.stt_config.clone()?;
        crate::retry_audio::RetryAudio::for_cloud(
            self.api_base_url.clone(),
            config,
            std::mem::take(&mut self.audio_buffer),
        )
    }

    fn name(&self) -> &str {
        "Cloud"
    }

    fn recording_limit_override_seconds(&self) -> Option<u32> {
        let config = self.stt_config.as_ref()?;
        let worker_unavailable =
            config.managed_audio.is_some() && self.managed_audio_worker.is_none();
        (self.managed_audio_failed || worker_unavailable)
            .then(|| wav_safe_seconds(config).unwrap_or(0))
    }

    fn recording_limit_override_explanation_key(&self) -> Option<&'static str> {
        self.recording_limit_override_seconds()
            .map(|_| "recordingLimits.reasons.encoderFallback")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct CapturedLog(std::sync::Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for CapturedLog {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    async fn read_test_upload(socket: &mut tokio::net::TcpStream) -> Vec<u8> {
        use tokio::io::AsyncReadExt;

        let mut request = Vec::new();
        let mut buffer = [0u8; 4096];
        loop {
            let read = socket.read(&mut buffer).await.unwrap();
            assert!(read > 0);
            request.extend_from_slice(&buffer[..read]);
            assert!(request.len() < 65536);
            if let Some(header_end) = request.windows(4).position(|part| part == b"\r\n\r\n") {
                let headers = String::from_utf8_lossy(&request[..header_end]);
                let length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap();
                if request.len() >= header_end + 4 + length {
                    return request;
                }
            }
        }
    }

    #[tokio::test]
    async fn cancelled_cloud_response_read_releases_provider_state() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (headers_sent, received_headers) = tokio::sync::oneshot::channel();
        let (release_server, server_release) = tokio::sync::oneshot::channel::<()>();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_test_upload(&mut socket).await;
            socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            headers_sent.send(()).unwrap();
            let _ = server_release.await;
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
        provider
            .connect(&SttConfig {
                managed_audio: None,
                ..stt_config()
            })
            .await
            .unwrap();
        provider.send_audio(&[0; 32]).await.unwrap();
        let pending = async {
            let cancellation = async {
                received_headers.await.unwrap();
                tokio::task::yield_now().await;
            };
            tokio::select! {
                result = provider.disconnect() => panic!("stalled response completed: {result:?}"),
                _ = cancellation => {}
            }
        };
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), pending).await;
        let _ = release_server.send(());
        server.await.unwrap();
        result.unwrap();
        assert!(provider.stt_config.is_none());
        assert!(provider.audio_buffer.is_empty());
        assert!(provider.managed_audio_worker.is_none());
        assert!(provider.send_audio(&[0; 32]).await.is_err());
        assert_eq!(provider.disconnect().await.unwrap(), None);
    }

    #[tokio::test]
    async fn reused_cloud_provider_uploads_only_the_current_token_and_audio() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for (token, samples, answer) in [
                ("synthetic-first-token", vec![1u8; 32], "first"),
                ("synthetic-second-token", vec![2u8; 48], "second"),
            ] {
                let (mut socket, _) = listener.accept().await.unwrap();
                let request = read_test_upload(&mut socket).await;
                let header_end = request
                    .windows(4)
                    .position(|part| part == b"\r\n\r\n")
                    .unwrap();
                let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
                assert!(headers.contains(&format!("authorization: bearer {token}\r\n")));
                let wav = WhisperCompatProvider::build_wav(&samples, 16000);
                let body = &request[header_end + 4..];
                let audio_start = body.windows(4).position(|part| part == b"RIFF").unwrap();
                assert_eq!(&body[audio_start..audio_start + wav.len()], wav.as_slice());
                assert!(body[audio_start + wav.len()..].starts_with(b"\r\n--"));
                let response = format!(r#"{{"text":"{answer}"}}"#);
                socket
                    .write_all(
                        format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",
                            response.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
            }
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
        let run = async {
            for (token, samples, answer) in [
                ("synthetic-first-token", vec![1u8; 32], "first"),
                ("synthetic-second-token", vec![2u8; 48], "second"),
            ] {
                let config = SttConfig {
                    api_key: token.into(),
                    managed_audio: None,
                    ..stt_config()
                };
                provider.connect(&config).await.unwrap();
                provider.send_audio(&samples).await.unwrap();
                assert_eq!(
                    provider.disconnect().await.unwrap().as_deref(),
                    Some(answer)
                );
                assert!(provider.stt_config.is_none());
                assert!(provider.audio_buffer.is_empty());
            }
            server.await.unwrap();
        };
        tokio::time::timeout(std::time::Duration::from_secs(5), run)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn cloud_disconnect_rejects_oversized_response_headers_before_reading_body() {
        use tokio::io::AsyncWriteExt;

        for (status, chunked, at_limit) in [
            (200, false, false),
            (200, true, false),
            (200, true, true),
            (403, false, false),
            (403, true, false),
            (403, true, true),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_test_upload(&mut socket).await;
                if chunked {
                    let mut body = if at_limit && status == 200 {
                        r#"{"text":"synthetic boundary transcript"}"#.to_string()
                    } else if at_limit {
                        r#"{"error":{"code":"stt_quota_exceeded"}}"#.to_string()
                    } else {
                        String::new()
                    };
                    let limit = if status == 200 {
                        MAX_TRANSCRIPT_RESPONSE_BYTES
                    } else {
                        MAX_ERROR_RESPONSE_BYTES
                    };
                    let length = limit + usize::from(!at_limit);
                    body.push_str(&" ".repeat(length - body.len()));
                    let response = format!(
                        "HTTP/1.1 {status} Response\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                } else {
                    socket
                        .write_all(
                            format!(
                                "HTTP/1.1 {status} Response\r\nContent-Length: 8388609\r\nConnection: close\r\n\r\n"
                            )
                            .as_bytes(),
                        )
                        .await
                        .unwrap();
                }
            });
            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
            provider
                .connect(&SttConfig {
                    managed_audio: None,
                    ..stt_config()
                })
                .await
                .unwrap();
            provider.send_audio(&[0; 32]).await.unwrap();
            let result =
                tokio::time::timeout(std::time::Duration::from_secs(5), provider.disconnect())
                    .await
                    .unwrap();
            server.await.unwrap();
            if at_limit && status == 200 {
                assert_eq!(
                    result.unwrap().as_deref(),
                    Some("synthetic boundary transcript")
                );
            } else if at_limit {
                assert!(matches!(result.unwrap_err(), AppError::Quota(_)));
            } else {
                assert_eq!(
                    result.unwrap_err().to_string(),
                    "Config error: Service response too large"
                );
            }
            assert!(provider.stt_config.is_none());
        }
    }

    #[tokio::test]
    async fn cloud_disconnect_validates_the_actual_http_transcript_response() {
        use tokio::io::AsyncWriteExt;
        use tracing::instrument::WithSubscriber;

        for (status, body, expected) in [
            (
                200,
                r#"{"text":" synthetic words "}"#,
                Some(Some("synthetic words")),
            ),
            (200, r#"{"text":""}"#, Some(None)),
            (200, r#"{"text":null}"#, None),
            (200, "synthetic-invalid-utf8", None),
            (400, "synthetic-private-transcript-detail", None),
            (500, "synthetic-private-transcript-detail", None),
            (
                503,
                "synthetic-private-transcript-detail",
                Some(Some("recovered")),
            ),
            (503, "synthetic-invalid-utf8", Some(Some("recovered"))),
            (
                401,
                r#"{"error":{"code":"AUTH_SESSION_INVALID","message":"synthetic-private-transcript-detail"}}"#,
                None,
            ),
            (
                403,
                r#"{"error":{"code":"stt_quota_exceeded","message":"synthetic-private-transcript-detail"}}"#,
                None,
            ),
            (
                403,
                r#"{"error":"synthetic-private-transcript-detail"}"#,
                None,
            ),
        ] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let mut server = tokio::spawn(async move {
                for (response_status, response_body) in if status == 503 {
                    vec![(503, body), (200, r#"{"text":"recovered"}"#)]
                } else if status == 500 {
                    vec![(500, body); 3]
                } else {
                    vec![(status, body)]
                } {
                    let (mut socket, _) = listener.accept().await.unwrap();
                    let request = read_test_upload(&mut socket).await;
                    let header_end = request
                        .windows(4)
                        .position(|part| part == b"\r\n\r\n")
                        .unwrap();
                    let headers = String::from_utf8_lossy(&request[..header_end]);
                    assert!(headers.starts_with("POST /api/proxy/stt "));
                    assert!(headers
                        .to_ascii_lowercase()
                        .contains("bearer synthetic-token"));
                    let response_bytes = if response_body == "synthetic-invalid-utf8" {
                        vec![0xff, 0xfe]
                    } else {
                        response_body.as_bytes().to_vec()
                    };
                    socket
                    .write_all(
                        format!(
                            "HTTP/1.1 {response_status} Response\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            response_bytes.len()
                        )
                        .as_bytes(),
                    )
                    .await
                    .unwrap();
                    socket.write_all(&response_bytes).await.unwrap();
                }
                if status == 500 {
                    assert!(tokio::time::timeout(
                        std::time::Duration::from_millis(100),
                        listener.accept()
                    )
                    .await
                    .is_err());
                }
            });
            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
            let config = SttConfig {
                api_key: "synthetic-token".into(),
                managed_audio: None,
                ..stt_config()
            };
            provider.connect(&config).await.unwrap();
            provider.send_audio(&[0; 32]).await.unwrap();
            let logs = CapturedLog::default();
            let writer = logs.clone();
            let subscriber = tracing_subscriber::fmt()
                .without_time()
                .with_ansi(false)
                .with_max_level(tracing::Level::INFO)
                .with_writer(move || writer.clone())
                .finish();
            let result = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                provider.disconnect().with_subscriber(subscriber),
            )
            .await
            .unwrap();
            let server_result =
                tokio::time::timeout(std::time::Duration::from_secs(2), &mut server).await;
            if server_result.is_err() {
                server.abort();
                let _ = server.await;
                panic!("server did not receive the expected retries: {result:?}");
            }
            server_result.unwrap().unwrap();
            assert!(provider.stt_config.is_none());
            assert!(provider.audio_buffer.is_empty());
            assert!(provider.send_audio(&[0; 32]).await.is_err());
            let output = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
            assert!(!output.contains("synthetic-private-transcript-detail"));
            assert!(!output.contains("synthetic-token"));
            if status == 503 {
                assert!(
                    output.contains("Cloud STT server error 503 Service Unavailable (attempt 1/3)"),
                    "{output}"
                );
            }
            match expected {
                Some(text) => assert_eq!(result.unwrap().as_deref(), text),
                None if status == 500 => {
                    assert!(matches!(
                        result.unwrap_err(),
                        AppError::Api { status: 500, ref body } if body.is_empty()
                    ));
                    assert_eq!(output.matches("Cloud STT server error 500").count(), 2);
                    assert!(output.contains("Cloud STT HTTP 500"));
                }
                None if status == 401 => {
                    assert!(matches!(result.unwrap_err(), AppError::CloudSessionInvalid));
                }
                None if status == 403 => {
                    let error = result.unwrap_err();
                    if body.contains("stt_quota_exceeded") {
                        assert!(
                            matches!(error, AppError::Quota(ref message) if message == "Cloud STT quota exceeded")
                        );
                    } else {
                        assert!(
                            matches!(error, AppError::Auth(ref message) if message == "Cloud STT access denied")
                        );
                    }
                }
                None if status == 400 => {
                    let error = result.unwrap_err();
                    assert!(
                        matches!(error, AppError::Api { status: 400, ref body } if body.is_empty())
                    );
                    assert!(output.contains("Cloud STT HTTP 400"));
                }
                None => assert_eq!(
                    result.unwrap_err().to_string(),
                    "Config error: Invalid cloud transcription response"
                ),
            }
        }
    }

    #[test]
    fn malformed_cloud_transcript_is_not_treated_as_silence() {
        for body in [
            "null",
            "[]",
            "{}",
            r#"{"text":null}"#,
            r#"{"text":42}"#,
            r#"{"text":{}}"#,
            r#"{"text":"synthetic text","error":"synthetic private detail"}"#,
            "synthetic invalid JSON",
        ] {
            let error = parse_cloud_transcript(body).unwrap_err();
            assert_eq!(
                error.to_string(),
                "Config error: Invalid cloud transcription response"
            );
        }
    }

    #[test]
    fn cloud_transcript_preserves_valid_text_and_empty_speech() {
        assert_eq!(
            parse_cloud_transcript(r#"{"text":"  synthetic words  ","language":"en"}"#).unwrap(),
            Some("synthetic words".into())
        );
        assert_eq!(parse_cloud_transcript(r#"{"text":""}"#).unwrap(), None);
        assert_eq!(parse_cloud_transcript(r#"{"text":"   "}"#).unwrap(), None);
    }

    fn managed_config() -> super::super::managed_audio::ManagedAudioEncodingConfig {
        super::super::managed_audio::ManagedAudioEncodingConfig::default()
    }

    fn stt_config() -> SttConfig {
        SttConfig {
            api_key: "session-token".to_string(),
            language: None,
            smart_format: true,
            sample_rate: 16_000,
            resource_id: None,
            operation_id: Some("operation-1".to_string()),
            managed_audio: Some(managed_config()),
            provider_region: None,
        }
    }

    #[tokio::test]
    async fn empty_cloud_disconnect_releases_state_and_allows_a_new_connection() {
        let mut provider = CloudSttProvider::new("https://example.test".into());
        let config = SttConfig {
            managed_audio: None,
            ..stt_config()
        };
        provider.connect(&config).await.unwrap();
        assert_eq!(provider.disconnect().await.unwrap(), None);
        assert!(provider.stt_config.is_none());
        assert!(provider.managed_audio_worker.is_none());
        assert!(provider.send_audio(&[0; 32]).await.is_err());
        assert_eq!(provider.disconnect().await.unwrap(), None);
        let next = SttConfig {
            api_key: "synthetic-next-token".into(),
            ..config
        };
        provider.connect(&next).await.unwrap();
        provider.send_audio(&[0; 32]).await.unwrap();
        assert_eq!(provider.audio_buffer.len(), 32);
        assert_eq!(
            provider.stt_config.as_ref().unwrap().api_key,
            "synthetic-next-token"
        );
    }

    #[tokio::test]
    async fn disconnected_cloud_provider_rejects_audio_without_buffering_it() {
        let mut provider = CloudSttProvider::new("https://example.test".into());
        assert!(provider.send_audio(&[0; 32]).await.is_err());
        assert!(provider.audio_buffer.is_empty());
        let config = SttConfig {
            managed_audio: None,
            ..stt_config()
        };
        provider.connect(&config).await.unwrap();
        provider.send_audio(&[0; 32]).await.unwrap();
        assert_eq!(provider.audio_buffer.len(), 32);
        let invalid = SttConfig {
            api_key: String::new(),
            ..config
        };
        assert!(provider.connect(&invalid).await.is_err());
        assert!(provider.send_audio(&[0; 32]).await.is_err());
        assert!(provider.audio_buffer.is_empty());
    }

    #[tokio::test]
    async fn failed_cloud_reconnect_does_not_retain_previous_credentials_or_audio() {
        let mut provider = CloudSttProvider::new("https://example.test".into());
        let config = SttConfig {
            managed_audio: None,
            ..stt_config()
        };
        provider.connect(&config).await.unwrap();
        provider.send_audio(&[0; 32]).await.unwrap();
        let invalid = SttConfig {
            api_key: " ".into(),
            ..config
        };
        assert!(provider.connect(&invalid).await.is_err());
        assert!(provider.stt_config.is_none());
        assert!(provider.audio_buffer.is_empty());
        assert!(provider.managed_audio_worker.is_none());
    }

    #[tokio::test]
    async fn cloud_connect_rejects_blank_tokens_before_preparing_audio() {
        for token in ["", " ", "\t\n"] {
            let mut provider = CloudSttProvider::new("https://example.test".into());
            let config = SttConfig {
                api_key: token.into(),
                ..stt_config()
            };
            assert!(matches!(
                provider.connect(&config).await,
                Err(AppError::Auth(_))
            ));
            assert!(provider.stt_config.is_none());
            assert!(provider.managed_audio_worker.is_none());
            assert!(provider.audio_buffer.is_empty());
        }
    }

    #[test]
    fn helper_boundaries_preserve_short_wav_and_scale_long_request_timeout() {
        let config = stt_config();
        assert_eq!(wav_safe_seconds(&config), Some(109));
        assert_eq!(crate::cloud_request::stt_timeout(32_000).as_secs(), 226);
        assert_eq!(crate::cloud_request::stt_timeout(4_000_000).as_secs(), 350);
    }

    #[test]
    fn managed_intent_warmup_is_single_flight_and_rate_limited_to_real_use() {
        let start = std::time::Instant::now();
        let mut gate = ManagedIntentWarmupGate::default();

        assert!(gate.try_begin(1, start));
        assert!(!gate.try_begin(1, start + std::time::Duration::from_secs(10)));
        assert!(gate.try_begin(2, start + std::time::Duration::from_secs(10)));
        gate.finish(1);
        assert!(!gate.try_begin(1, start + std::time::Duration::from_secs(239)));
        assert!(gate.try_begin(1, start + std::time::Duration::from_secs(240)));
    }

    #[tokio::test]
    async fn managed_payload_keeps_short_audio_as_exact_historical_wav() {
        let config = stt_config();
        let pcm = vec![0; 32_000];
        let historical = WhisperCompatProvider::build_wav(&pcm, 16_000);
        let mut provider = CloudSttProvider::new("https://example.test".to_string());
        provider.connect(&config).await.unwrap();
        provider.send_audio(&pcm).await.unwrap();

        let payload = provider.build_payload(pcm, &config).await.unwrap();
        assert_eq!(payload.file_name, "audio.wav");
        assert_eq!(payload.mime_type, "audio/wav");
        assert_eq!(payload.bytes, historical);
    }

    #[tokio::test]
    async fn managed_payload_uses_bounded_ogg_opus_above_the_wav_threshold() {
        let config = stt_config();
        let pcm = vec![0; 3_500_000];
        let mut provider = CloudSttProvider::new("https://example.test".to_string());
        provider.connect(&config).await.unwrap();
        provider.send_audio(&pcm).await.unwrap();

        let payload = provider.build_payload(pcm, &config).await.unwrap();
        assert_eq!(payload.file_name, "audio.ogg");
        assert_eq!(payload.mime_type, "audio/ogg; codecs=opus");
        assert!(payload.bytes.starts_with(b"OggS"));
        assert!(payload.bytes.len() <= managed_config().max_audio_bytes as usize);
    }

    #[test]
    fn forbidden_quota_error_does_not_retain_private_server_details() {
        for body in [
            r#"{"code":"stt_quota_exceeded","error":"synthetic-private-account-detail"}"#,
            r#"{"error":{"code":"stt_quota_exceeded","message":"synthetic-private-account-detail"}}"#,
            r#"{"error":"quota exceeded for synthetic-private-account-detail"}"#,
        ] {
            let error = cloud_stt_forbidden_error(body);
            assert!(
                matches!(error, AppError::Quota(ref message) if message == "Cloud STT quota exceeded")
            );
            assert_eq!(error.to_user_error().code, "stt_quota_exceeded");
        }
    }

    #[test]
    fn forbidden_error_uses_quota_code() {
        let err = cloud_stt_forbidden_error(r#"{"code":"stt_quota_exceeded","error":"limit hit"}"#);
        assert!(matches!(err, AppError::Quota(_)));
    }

    #[test]
    fn forbidden_error_uses_quota_message() {
        let err = cloud_stt_forbidden_error(
            r#"{"error":"STT quota exceeded. Please switch to BYOK mode."}"#,
        );
        assert!(matches!(err, AppError::Quota(_)));
    }

    #[test]
    fn forbidden_error_uses_nested_quota_message() {
        let err = cloud_stt_forbidden_error(
            r#"{"error":{"code":"stt_quota_exceeded","message":"STT quota exceeded"}}"#,
        );
        assert!(matches!(err, AppError::Quota(_)));
    }

    #[test]
    fn forbidden_error_empty_body_is_auth_not_quota() {
        let err = cloud_stt_forbidden_error("");
        assert!(matches!(err, AppError::Auth(_)));
    }

    #[test]
    fn forbidden_error_unknown_json_is_auth_not_quota() {
        let err = cloud_stt_forbidden_error(r#"{"error":"Forbidden"}"#);
        assert!(matches!(err, AppError::Auth(_)));
    }

    #[tokio::test]
    async fn recv_transcript_waits_for_buffered_cloud_provider() {
        let mut provider = CloudSttProvider::new("https://example.test".to_string());

        let result = tokio::time::timeout(
            std::time::Duration::from_millis(20),
            provider.recv_transcript(),
        )
        .await;

        assert!(result.is_err());
    }

    fn captured_subscriber(
        logs: &CapturedLog,
        level: tracing::Level,
    ) -> impl tracing::Subscriber + Send + Sync {
        let writer = logs.clone();
        tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(level)
            .with_writer(move || writer.clone())
            .finish()
    }

    #[tokio::test(start_paused = true)]
    async fn cloud_retry_backoff_sleeps_exponentially() {
        let start = tokio::time::Instant::now();
        tokio::time::sleep(retry_backoff(1)).await;
        assert_eq!(start.elapsed(), std::time::Duration::from_secs(1));
        tokio::time::sleep(retry_backoff(2)).await;
        assert_eq!(start.elapsed(), std::time::Duration::from_secs(3));
    }

    #[tokio::test]
    async fn cloud_429_retries_with_backoff_and_emits_structured_fields() {
        use tokio::io::AsyncWriteExt;
        use tracing::instrument::WithSubscriber;

        let secret = "synthetic-cloud-429-secret";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_attempts = attempts.clone();

        let server = tokio::spawn(async move {
            for attempt in 0..3 {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_test_upload(&mut socket).await;
                server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let (status_line, body) = if attempt < 2 {
                    (
                        "HTTP/1.1 429 Too Many Requests",
                        format!(r#"{{"error":"rate limited {secret}"}}"#),
                    )
                } else {
                    (
                        "HTTP/1.1 200 OK",
                        r#"{"text":"recovered-cloud-429"}"#.to_string(),
                    )
                };
                let response = format!(
                    "{status_line}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
        provider
            .connect(&SttConfig {
                api_key: secret.into(),
                managed_audio: None,
                ..stt_config()
            })
            .await
            .unwrap();
        provider.send_audio(&[0; 32]).await.unwrap();

        let logs = CapturedLog::default();
        let transcript = provider
            .disconnect()
            .with_subscriber(captured_subscriber(&logs, tracing::Level::INFO))
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(transcript.as_deref(), Some("recovered-cloud-429"));
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert!(provider.stt_config.is_none());
        assert!(provider.audio_buffer.is_empty());
        assert!(provider.managed_audio_worker.is_none());
        assert!(!provider.managed_audio_failed);

        let output = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains("provider=\"Cloud\""), "{output}");
        assert!(output.contains("attempt=1"), "{output}");
        assert!(output.contains("attempt=2"), "{output}");
        assert!(output.contains("attempt=3"), "{output}");
        assert!(output.contains("status=429"), "{output}");
        assert!(output.contains("status=200"), "{output}");
        assert!(output.contains("payload_kind=\"wav\""), "{output}");
        assert!(output.contains("payload_bytes=76"), "{output}");
        assert!(output.contains("elapsed_ms="), "{output}");
        assert!(!output.contains(secret), "{output}");
        assert!(!output.contains("Authorization"), "{output}");
    }

    #[tokio::test]
    async fn cloud_429_exhausts_after_three_attempts_and_cleans_state() {
        use tokio::io::AsyncWriteExt;
        use tracing::instrument::WithSubscriber;

        let secret = "synthetic-cloud-429-exhaust-secret";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_attempts = attempts.clone();

        let server = tokio::spawn(async move {
            for _ in 0..3 {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_test_upload(&mut socket).await;
                server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let body = format!(r#"{{"error":"still limited {secret}"}}"#);
                let response = format!(
                    "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
        provider
            .connect(&SttConfig {
                api_key: secret.into(),
                ..stt_config()
            })
            .await
            .unwrap();
        provider.send_audio(&[0; 32]).await.unwrap();

        let logs = CapturedLog::default();
        let error = provider
            .disconnect()
            .with_subscriber(captured_subscriber(&logs, tracing::Level::WARN))
            .await
            .unwrap_err();
        server.await.unwrap();

        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert!(matches!(error, AppError::Api { status: 429, ref body } if body.is_empty()));
        assert!(!error.to_string().contains(secret));
        assert!(provider.stt_config.is_none());
        assert!(provider.audio_buffer.is_empty());
        assert!(provider.managed_audio_worker.is_none());
        assert!(!provider.managed_audio_failed);

        let output = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains("attempt=3"), "{output}");
        assert!(output.contains("status=429"), "{output}");
        assert!(!output.contains(secret), "{output}");
    }

    #[tokio::test]
    async fn cloud_transient_tcp_reset_retries_and_recovers() {
        use tokio::io::AsyncWriteExt;
        use tracing::instrument::WithSubscriber;

        let secret = "synthetic-cloud-reset-secret";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_attempts = attempts.clone();

        let server = tokio::spawn(async move {
            // Attempt 1: accept and drop connection before sending HTTP response.
            let (socket, _) = listener.accept().await.unwrap();
            server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            drop(socket);

            // Attempt 2: succeed normally.
            let (mut socket, _) = listener.accept().await.unwrap();
            read_test_upload(&mut socket).await;
            server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let body = r#"{"text":"cloud-reset-recovered"}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
        provider
            .connect(&SttConfig {
                api_key: secret.into(),
                managed_audio: None,
                ..stt_config()
            })
            .await
            .unwrap();
        provider.send_audio(&[0; 32]).await.unwrap();

        let logs = CapturedLog::default();
        let transcript = provider
            .disconnect()
            .with_subscriber(captured_subscriber(&logs, tracing::Level::INFO))
            .await
            .unwrap();
        server.await.unwrap();

        assert_eq!(transcript.as_deref(), Some("cloud-reset-recovered"));
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(provider.stt_config.is_none());
        assert!(provider.audio_buffer.is_empty());
        assert!(provider.managed_audio_worker.is_none());
        assert!(!provider.managed_audio_failed);

        let output = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
        assert!(output.contains("attempt=1"), "{output}");
        assert!(output.contains("status=0"), "{output}");
        assert!(output.contains("attempt=2"), "{output}");
        assert!(output.contains("status=200"), "{output}");
        assert!(output.contains("payload_kind=\"wav\""), "{output}");
        assert!(output.contains("elapsed_ms="), "{output}");
        assert!(!output.contains(secret), "{output}");
    }

    #[tokio::test]
    async fn cloud_401_and_403_fast_fail_with_quota_vs_auth_classification() {
        use tokio::io::AsyncWriteExt;
        use tracing::instrument::WithSubscriber;

        let secret = "synthetic-cloud-auth-secret";
        let cases = [
            (
                401u16,
                format!(r#"{{"error":{{"code":"AUTH_SESSION_INVALID","message":"{secret}"}}}}"#),
                "session_invalid",
            ),
            (
                401u16,
                format!(r#"{{"error":"unauthorized {secret}"}}"#),
                "api_401",
            ),
            (
                403u16,
                format!(r#"{{"error":{{"code":"stt_quota_exceeded","message":"{secret}"}}}}"#),
                "quota",
            ),
            (
                403u16,
                format!(r#"{{"error":"forbidden {secret}"}}"#),
                "auth",
            ),
        ];

        for (status_code, body, expected_kind) in cases {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let server_attempts = attempts.clone();

            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_test_upload(&mut socket).await;
                server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let response = format!(
                    "HTTP/1.1 {status_code} Denied\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            });

            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
            provider
                .connect(&SttConfig {
                    api_key: secret.into(),
                    ..stt_config()
                })
                .await
                .unwrap();
            provider.send_audio(&[0; 32]).await.unwrap();

            let logs = CapturedLog::default();
            let error = provider
                .disconnect()
                .with_subscriber(captured_subscriber(&logs, tracing::Level::WARN))
                .await
                .unwrap_err();
            server.await.unwrap();

            assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert!(!error.to_string().contains(secret));
            assert!(!format!("{error:?}").contains(secret));
            match expected_kind {
                "session_invalid" => assert!(matches!(error, AppError::CloudSessionInvalid)),
                "api_401" => assert!(matches!(
                    error,
                    AppError::Api { status: 401, ref body } if body.is_empty()
                )),
                "quota" => assert!(matches!(
                    error,
                    AppError::Quota(ref msg) if msg == "Cloud STT quota exceeded"
                )),
                "auth" => assert!(matches!(
                    error,
                    AppError::Auth(ref msg) if msg == "Cloud STT access denied"
                )),
                _ => unreachable!(),
            }
            assert!(provider.stt_config.is_none());
            assert!(provider.audio_buffer.is_empty());
            assert!(provider.managed_audio_worker.is_none());
            assert!(!provider.managed_audio_failed);

            let output = String::from_utf8(logs.0.lock().unwrap().clone()).unwrap();
            assert!(output.contains("provider=\"Cloud\""), "{output}");
            assert!(output.contains("attempt=1"), "{output}");
            assert!(
                output.contains(&format!("status={status_code}")),
                "{output}"
            );
            assert!(output.contains("payload_kind=\"wav\""), "{output}");
            assert!(output.contains("elapsed_ms="), "{output}");
            assert!(!output.contains("attempt=2"), "{output}");
            assert!(!output.contains(secret), "{output}");
        }
    }

    #[tokio::test]
    async fn cloud_wav_to_opus_switch_and_worker_fallback_preserve_samples_without_token_leakage() {
        use tokio::io::AsyncWriteExt;
        use tracing::instrument::WithSubscriber;

        let secret = "synthetic-opus-fallback-secret";
        let small_managed = super::super::managed_audio::ManagedAudioEncodingConfig {
            preferred_wav_max_bytes: 1_000,
            max_audio_bytes: 50_000,
            bitrate_bits_per_second: super::super::managed_audio::MANAGED_OPUS_BITRATE,
        };
        let short_pcm = vec![0u8; 320 * 2]; // 640 bytes -> WAV 684 <= 1000
        let long_pcm: Vec<u8> = (0..(320 * 4))
            .flat_map(|i| ((i as i16).wrapping_mul(17)).to_le_bytes())
            .collect(); // 2560 bytes -> WAV 2604 > 1000
        let expected_opus =
            encode_pcm_to_ogg_opus(&long_pcm, stream_serial(Some("operation-1")), small_managed)
                .unwrap();
        assert_eq!(expected_opus.original_samples, (long_pcm.len() / 2) as u64);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut uploaded_requests = Vec::new();
            for answer in ["wav-ok", "opus-worker-ok", "opus-fallback-ok"] {
                let (mut socket, _) = listener.accept().await.unwrap();
                let request = read_test_upload(&mut socket).await;
                uploaded_requests.push(request);
                let body = format!(r#"{{"text":"{answer}"}}"#);
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
            uploaded_requests
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
        let config = SttConfig {
            api_key: secret.into(),
            managed_audio: Some(small_managed),
            ..stt_config()
        };

        // 1. Short audio stays WAV.
        let wav_logs = CapturedLog::default();
        provider.connect(&config).await.unwrap();
        provider.send_audio(&short_pcm).await.unwrap();
        let wav_text = provider
            .disconnect()
            .with_subscriber(captured_subscriber(&wav_logs, tracing::Level::INFO))
            .await
            .unwrap();
        assert_eq!(wav_text.as_deref(), Some("wav-ok"));
        assert!(provider.stt_config.is_none());
        assert!(provider.managed_audio_worker.is_none());
        assert!(!provider.managed_audio_failed);
        let wav_output = String::from_utf8(wav_logs.0.lock().unwrap().clone()).unwrap();
        assert!(wav_output.contains("payload_kind=\"wav\""), "{wav_output}");
        assert!(!wav_output.contains(secret), "{wav_output}");

        // 2. Longer audio switches to Ogg/Opus via background worker.
        let opus_logs = CapturedLog::default();
        provider.connect(&config).await.unwrap();
        for chunk in long_pcm.chunks(640) {
            provider.send_audio(chunk).await.unwrap();
        }
        let opus_text = provider
            .disconnect()
            .with_subscriber(captured_subscriber(&opus_logs, tracing::Level::INFO))
            .await
            .unwrap();
        assert_eq!(opus_text.as_deref(), Some("opus-worker-ok"));
        assert!(provider.stt_config.is_none());
        assert!(provider.managed_audio_worker.is_none());
        assert!(!provider.managed_audio_failed);
        let opus_output = String::from_utf8(opus_logs.0.lock().unwrap().clone()).unwrap();
        assert!(
            opus_output.contains("payload_kind=\"ogg_opus\""),
            "{opus_output}"
        );
        assert!(!opus_output.contains(secret), "{opus_output}");

        // 3. Simulated worker failure (e.g. managed_audio_queue_full) falls back to stop-time
        //    Opus encode over the full retained PCM without losing samples or leaking tokens.
        let fallback_logs = CapturedLog::default();
        provider.connect(&config).await.unwrap();
        provider.send_audio(&long_pcm[..640]).await.unwrap();
        // Simulate worker queue overflow/drop mid-stream, as send_audio does on managed_audio_queue_full.
        provider.managed_audio_failed = true;
        provider.managed_audio_worker.take();
        provider.send_audio(&long_pcm[640..]).await.unwrap();
        let fallback_text = provider
            .disconnect()
            .with_subscriber(captured_subscriber(&fallback_logs, tracing::Level::INFO))
            .await
            .unwrap();
        assert_eq!(fallback_text.as_deref(), Some("opus-fallback-ok"));
        assert!(provider.stt_config.is_none());
        assert!(provider.audio_buffer.is_empty());
        assert!(provider.managed_audio_worker.is_none());
        assert!(!provider.managed_audio_failed);
        let fallback_output = String::from_utf8(fallback_logs.0.lock().unwrap().clone()).unwrap();
        assert!(
            fallback_output.contains("payload_kind=\"ogg_opus\""),
            "{fallback_output}"
        );
        assert!(!fallback_output.contains(secret), "{fallback_output}");

        let requests = server.await.unwrap();
        assert_eq!(requests.len(), 3);
        assert!(requests[0].windows(4).any(|w| w == b"RIFF"));
        assert!(
            requests[1]
                .windows(expected_opus.bytes.len())
                .any(|w| w == expected_opus.bytes.as_slice()),
            "worker Opus upload did not match full sample encoding"
        );
        assert!(
            requests[2]
                .windows(expected_opus.bytes.len())
                .any(|w| w == expected_opus.bytes.as_slice()),
            "fallback Opus upload lost samples compared to full PCM encoding"
        );
    }

    #[tokio::test]
    async fn failed_cloud_upload_retains_credential_stripped_retry_audio_until_taken() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_test_upload(&mut socket).await;
            let body = r#"{"error":{"code":"AUTH_SESSION_INVALID"}}"#;
            let response = format!(
                "HTTP/1.1 401 Unauthorized\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let base_url = format!("http://{address}");
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(base_url.clone(), client);
        let secret = "synthetic-cloud-secret-token";
        let pcm = vec![9u8; 64];
        provider
            .connect(&SttConfig {
                api_key: secret.into(),
                language: Some("en".into()),
                managed_audio: None,
                ..stt_config()
            })
            .await
            .unwrap();
        provider.send_audio(&pcm).await.unwrap();

        let err = provider.disconnect().await.unwrap_err();
        assert!(matches!(err, AppError::CloudSessionInvalid));
        server.await.unwrap();

        let retry = provider
            .take_retry_audio()
            .expect("failed cloud upload should retain retry audio");
        assert_eq!(retry.pcm, pcm);
        assert!(retry.config.api_key.is_empty());
        assert_eq!(retry.config.language.as_deref(), Some("en"));
        assert!(matches!(
            retry.kind(),
            crate::retry_audio::RetryProviderKind::Cloud { api_base_url }
                if api_base_url == &base_url
        ));
        assert!(provider.take_retry_audio().is_none());
    }

    #[tokio::test]
    async fn successful_cloud_upload_clears_retry_audio() {
        use tokio::io::AsyncWriteExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let _ = read_test_upload(&mut socket).await;
            let body = r#"{"text":"hello cloud"}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let mut provider = CloudSttProvider::with_client(format!("http://{address}"), client);
        provider
            .connect(&SttConfig {
                api_key: "synthetic-cloud-ok-token".into(),
                managed_audio: None,
                ..stt_config()
            })
            .await
            .unwrap();
        provider.send_audio(&[3u8; 64]).await.unwrap();

        let text = provider.disconnect().await.unwrap();
        assert_eq!(text.as_deref(), Some("hello cloud"));
        server.await.unwrap();
        assert!(provider.take_retry_audio().is_none());
    }

    #[tokio::test]
    async fn mid_stream_take_retry_audio_drains_buffer_and_prevents_disconnect_upload() {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let base_url = "http://127.0.0.1:9".to_string();
        let mut provider = CloudSttProvider::with_client(base_url.clone(), client);
        let pcm = vec![7u8; 48];
        provider
            .connect(&SttConfig {
                api_key: "synthetic-midstream-secret".into(),
                managed_audio: None,
                ..stt_config()
            })
            .await
            .unwrap();
        provider.send_audio(&pcm).await.unwrap();

        let retry = provider
            .take_retry_audio()
            .expect("mid-stream take_retry_audio should return buffered PCM");
        assert_eq!(retry.pcm, pcm);
        assert!(retry.config.api_key.is_empty());
        assert!(matches!(
            retry.kind(),
            crate::retry_audio::RetryProviderKind::Cloud { api_base_url }
                if api_base_url == &base_url
        ));
        assert!(provider.take_retry_audio().is_none());
        // Buffer is now empty, so disconnect cleans up without attempting any HTTP upload.
        assert_eq!(provider.disconnect().await.unwrap(), None);
        assert!(provider.stt_config.is_none());
    }

    #[tokio::test]
    async fn non_16khz_managed_audio_keeps_wav_within_cap_and_rejects_oversized_without_opus_fallback(
    ) {
        let small_managed = super::super::managed_audio::ManagedAudioEncodingConfig {
            preferred_wav_max_bytes: 1_000,
            max_audio_bytes: 50_000,
            bitrate_bits_per_second: super::super::managed_audio::MANAGED_OPUS_BITRATE,
        };
        let config = SttConfig {
            sample_rate: 48_000,
            managed_audio: Some(small_managed),
            ..stt_config()
        };
        let mut provider = CloudSttProvider::new("https://example.test".to_string());
        provider.connect(&config).await.unwrap();
        assert!(provider.managed_audio_failed);
        assert!(provider.managed_audio_worker.is_none());
        assert_eq!(provider.recording_limit_override_seconds(), Some(0));

        // Within the safe WAV cap: preserves WAV with the original 48 kHz header.
        let short_pcm = vec![0u8; 640]; // WAV = 684 <= 1_000
        let expected_wav = WhisperCompatProvider::build_wav(&short_pcm, 48_000);
        let payload = provider.build_payload(short_pcm, &config).await.unwrap();
        assert_eq!(payload.file_name, "audio.wav");
        assert_eq!(payload.mime_type, "audio/wav");
        assert_eq!(payload.kind, PAYLOAD_KIND_WAV);
        assert_eq!(payload.bytes, expected_wav);

        // Above the safe WAV cap: must NOT silently encode 48 kHz PCM as 16 kHz Opus.
        provider.connect(&config).await.unwrap();
        let oversized_pcm = vec![0u8; 2_560]; // WAV = 2_604 > 1_000
        let err = provider
            .build_payload(oversized_pcm, &config)
            .await
            .err()
            .expect("oversized non-16kHz audio should return a bounded error");
        assert!(
            matches!(err, AppError::Config(ref msg) if msg.contains("managed_audio_unsupported_sample_rate")),
            "unexpected error: {err:?}"
        );
    }

    #[tokio::test]
    async fn wav_safe_seconds_and_override_respect_small_caps_without_30s_fallback() {
        let make_config = |sample_rate, preferred_wav_max_bytes, max_audio_bytes| SttConfig {
            sample_rate,
            managed_audio: Some(super::super::managed_audio::ManagedAudioEncodingConfig {
                preferred_wav_max_bytes,
                max_audio_bytes,
                bitrate_bits_per_second: super::super::managed_audio::MANAGED_OPUS_BITRATE,
            }),
            ..stt_config()
        };

        // 16 KB cap (< 32_044 bytes = 1s WAV at 16 kHz) must yield 0s, never 30s.
        let tiny_cap = make_config(16_000, 16_000, 50_000);
        assert_eq!(wav_safe_seconds(&tiny_cap), Some(0));

        let mut provider = CloudSttProvider::new("https://example.test".to_string());
        provider.connect(&tiny_cap).await.unwrap();
        provider.managed_audio_failed = true;
        provider.managed_audio_worker.take();
        assert_eq!(provider.recording_limit_override_seconds(), Some(0));
        assert_eq!(
            provider.recording_limit_override_explanation_key(),
            Some("recordingLimits.reasons.encoderFallback")
        );

        // Exact 1-second boundary at 16 kHz: 44 header + 32_000 PCM = 32_044 bytes.
        assert_eq!(
            wav_safe_seconds(&make_config(16_000, 32_043, 50_000)),
            Some(0)
        );
        assert_eq!(
            wav_safe_seconds(&make_config(16_000, 32_044, 50_000)),
            Some(1)
        );

        // Respects max_audio_bytes when smaller than preferred_wav_max_bytes.
        assert_eq!(
            wav_safe_seconds(&make_config(16_000, 100_000, 16_000)),
            Some(0)
        );

        // Scales with sample rate (48 kHz = 96_000 B/s).
        assert_eq!(
            wav_safe_seconds(&make_config(48_000, 3_500_000, 4_000_000)),
            Some(36)
        );

        // Zero sample rate does not divide by zero and does not fall back to 30s.
        let zero_rate = make_config(0, 3_500_000, 4_000_000);
        assert_eq!(wav_safe_seconds(&zero_rate), None);
        provider.connect(&zero_rate).await.unwrap();
        assert_eq!(provider.recording_limit_override_seconds(), Some(0));
    }

    #[tokio::test]
    async fn managed_fallback_rejects_odd_length_pcm_at_opus_threshold() {
        let small_managed = super::super::managed_audio::ManagedAudioEncodingConfig {
            preferred_wav_max_bytes: 1_000,
            max_audio_bytes: 50_000,
            bitrate_bits_per_second: super::super::managed_audio::MANAGED_OPUS_BITRATE,
        };
        let config = SttConfig {
            managed_audio: Some(small_managed),
            ..stt_config()
        };
        let mut provider = CloudSttProvider::new("https://example.test".to_string());
        provider.connect(&config).await.unwrap();
        provider.managed_audio_failed = true;
        provider.managed_audio_worker.take();

        let odd_pcm = vec![0u8; 1_001]; // WAV = 1_045 > 1_000, odd PCM length
        let err = provider
            .build_payload(odd_pcm, &config)
            .await
            .err()
            .expect("odd-length PCM on managed Opus fallback must fail");
        assert!(
            matches!(err, AppError::Config(ref msg) if msg.contains("managed_audio_invalid_pcm")),
            "unexpected error: {err:?}"
        );
    }
}
