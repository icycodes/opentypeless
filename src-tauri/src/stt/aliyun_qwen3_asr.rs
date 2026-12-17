use std::{collections::HashSet, time::Duration};

use async_trait::async_trait;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Error as WsError, Message},
};
use uuid::Uuid;

use crate::error::AppError;

use super::{SttConfig, SttProvider, TranscriptEvent};

type WsStream =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

pub const ALIYUN_QWEN3_ASR_PROVIDER: &str = "aliyun-qwen3-asr";
pub const ALIYUN_QWEN3_ASR_REGION_CHINA_MAINLAND: &str = "china-mainland";
pub const ALIYUN_QWEN3_ASR_REGION_INTERNATIONAL: &str = "international";
pub const ALIYUN_QWEN3_ASR_CHINA_URL: &str =
    "wss://dashscope.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime";
pub const ALIYUN_QWEN3_ASR_INTERNATIONAL_URL: &str =
    "wss://dashscope-intl.aliyuncs.com/api-ws/v1/realtime?model=qwen3-asr-flash-realtime";
const AUDIO_CHUNK_BYTES: usize = 3200;
const DEFAULT_SAMPLE_RATE: u32 = 16_000;
const MAX_CONNECT_ATTEMPTS: usize = 3;
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const CONNECT_RETRY_BASE_DELAY: Duration = Duration::from_millis(250);
const INITIAL_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);
const FINISH_RESPONSE_TIMEOUT: Duration = Duration::from_secs(8);
const CLOSE_HANDSHAKE_TIMEOUT: Duration = Duration::from_millis(500);

enum ServerEvent {
    Transcript(TranscriptEvent),
    Error {
        code: Option<String>,
        message: String,
    },
    SessionCreated,
    SessionUpdated,
    SessionFinished,
    Ignored,
}

pub struct AliyunQwen3AsrProvider {
    ws: Option<WsStream>,
    pending_audio: Vec<u8>,
    completed_item_ids: HashSet<String>,
    url_override: Option<String>,
    region: &'static str,
    last_connect_attempt: usize,
}

impl Default for AliyunQwen3AsrProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl AliyunQwen3AsrProvider {
    pub fn new() -> Self {
        Self {
            ws: None,
            pending_audio: Vec::with_capacity(AUDIO_CHUNK_BYTES),
            completed_item_ids: HashSet::new(),
            url_override: None,
            region: ALIYUN_QWEN3_ASR_REGION_CHINA_MAINLAND,
            last_connect_attempt: 0,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_url(url: String) -> Self {
        let mut provider = Self::new();
        provider.url_override = Some(url);
        provider
    }

    fn build_request(
        &self,
        api_key: &str,
        region: Option<&str>,
    ) -> Result<http::Request<()>, AppError> {
        let url = self
            .url_override
            .as_deref()
            .unwrap_or_else(|| qwen_realtime_url(region));
        let uri = url
            .parse::<http::Uri>()
            .map_err(|error| AppError::Config(error.to_string()))?;
        let host = uri
            .authority()
            .map(http::uri::Authority::as_str)
            .ok_or_else(|| AppError::Config("Aliyun Qwen3 ASR endpoint has no host".to_string()))?;
        http::Request::builder()
            .uri(uri.clone())
            .header("Authorization", format!("Bearer {api_key}"))
            .header("User-Agent", "OpenTypeless/1")
            .header("Host", host)
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .header("Sec-WebSocket-Version", "13")
            .header(
                "Sec-WebSocket-Key",
                tokio_tungstenite::tungstenite::handshake::client::generate_key(),
            )
            .body(())
            .map_err(|error| AppError::Config(error.to_string()))
    }

    async fn send_json(ws: &mut WsStream, value: serde_json::Value) -> Result<(), AppError> {
        ws.send(Message::Text(value.to_string()))
            .await
            .map_err(|error| AppError::Network(error.to_string()))
    }

    async fn send_session_update(&mut self, config: &SttConfig) -> Result<(), AppError> {
        let sample_rate = if config.sample_rate == 0 {
            DEFAULT_SAMPLE_RATE
        } else {
            config.sample_rate
        };
        let mut session = serde_json::json!({
            "input_audio_format": "pcm",
            "sample_rate": sample_rate,
            "turn_detection": {
                "type": "server_vad",
                "threshold": 0.0,
                "silence_duration_ms": 400
            }
        });
        if let Some(language) = qwen_language(config.language.as_deref()) {
            session["input_audio_transcription"] = serde_json::json!({ "language": language });
        }

        let ws = self
            .ws
            .as_mut()
            .ok_or_else(|| AppError::Network("Aliyun Qwen3 ASR is not connected".to_string()))?;
        Self::send_json(
            ws,
            serde_json::json!({
                "event_id": event_id(),
                "type": "session.update",
                "session": session,
            }),
        )
        .await
    }

    async fn append_audio_to_ws(ws: &mut WsStream, audio: &[u8]) -> Result<(), AppError> {
        Self::send_json(
            ws,
            serde_json::json!({
                "event_id": event_id(),
                "type": "input_audio_buffer.append",
                "audio": STANDARD.encode(audio),
            }),
        )
        .await
    }

    async fn append_audio(&mut self, audio: &[u8]) -> Result<(), AppError> {
        let ws = self
            .ws
            .as_mut()
            .ok_or_else(|| AppError::Network("Aliyun Qwen3 ASR is not connected".to_string()))?;
        Self::append_audio_to_ws(ws, audio).await
    }

    async fn wait_for_session_event(
        &mut self,
        expected: fn(&ServerEvent) -> bool,
        attempt: usize,
        phase: &'static str,
    ) -> Result<(), AppError> {
        let region = self.region;
        let ws = self
            .ws
            .as_mut()
            .ok_or_else(|| AppError::Network("Aliyun Qwen3 ASR is not connected".to_string()))?;
        let deadline = tokio::time::Instant::now() + INITIAL_RESPONSE_TIMEOUT;
        loop {
            if tokio::time::Instant::now() >= deadline {
                tracing::warn!(
                    provider = ALIYUN_QWEN3_ASR_PROVIDER,
                    attempt,
                    phase,
                    region,
                    "Aliyun Qwen3 ASR session setup timed out"
                );
                return Err(AppError::Network(
                    "Aliyun Qwen3 ASR session setup timed out".to_string(),
                ));
            }
            let next = tokio::time::timeout_at(deadline, ws.next())
                .await
                .map_err(|_| {
                    tracing::warn!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt,
                        phase,
                        region,
                        "Aliyun Qwen3 ASR session setup timed out"
                    );
                    AppError::Network("Aliyun Qwen3 ASR session setup timed out".to_string())
                })?;
            match next {
                Some(Ok(Message::Text(text))) => {
                    let event = parse_server_message(&text)?;
                    if let ServerEvent::Error { code, message } = event {
                        return Err(map_server_error(code.as_deref(), &message));
                    }
                    if expected(&event) {
                        return Ok(());
                    }
                }
                Some(Ok(Message::Ping(payload))) => {
                    let _ =
                        tokio::time::timeout_at(deadline, ws.send(Message::Pong(payload))).await;
                }
                Some(Ok(Message::Close(_))) | None => {
                    return Err(AppError::Network(
                        "Aliyun Qwen3 ASR WebSocket closed during session setup".to_string(),
                    ));
                }
                Some(Err(error)) => return Err(AppError::Network(error.to_string())),
                Some(Ok(_)) => {}
            }
        }
    }

    async fn connect_once(&mut self, config: &SttConfig, attempt: usize) -> Result<(), AppError> {
        self.ws = None;
        self.pending_audio.clear();
        self.completed_item_ids.clear();

        let request =
            self.build_request(config.api_key.trim(), config.provider_region.as_deref())?;
        let (ws, _) = tokio::time::timeout(CONNECT_TIMEOUT, connect_async(request))
            .await
            .map_err(|_| {
                AppError::Network("Aliyun Qwen3 ASR WebSocket handshake timed out".to_string())
            })?
            .map_err(map_connect_error)?;
        self.ws = Some(ws);
        self.wait_for_session_event(
            |event| matches!(event, ServerEvent::SessionCreated),
            attempt,
            "session_created",
        )
        .await?;
        self.send_session_update(config).await?;
        self.wait_for_session_event(
            |event| matches!(event, ServerEvent::SessionUpdated),
            attempt,
            "session_updated",
        )
        .await?;
        Ok(())
    }
}

pub fn qwen_realtime_url(region: Option<&str>) -> &'static str {
    match region {
        Some(ALIYUN_QWEN3_ASR_REGION_INTERNATIONAL) => ALIYUN_QWEN3_ASR_INTERNATIONAL_URL,
        _ => ALIYUN_QWEN3_ASR_CHINA_URL,
    }
}

fn normalized_region(region: Option<&str>) -> &'static str {
    match region {
        Some(ALIYUN_QWEN3_ASR_REGION_INTERNATIONAL) => ALIYUN_QWEN3_ASR_REGION_INTERNATIONAL,
        _ => ALIYUN_QWEN3_ASR_REGION_CHINA_MAINLAND,
    }
}

fn event_id() -> String {
    format!("event_{}", Uuid::new_v4())
}

fn qwen_language(language: Option<&str>) -> Option<&str> {
    let language = language?.trim();
    match language {
        "zh" | "yue" | "en" | "ja" | "de" | "ko" | "ru" | "fr" | "pt" | "ar" | "it" | "es"
        | "hi" | "id" | "th" | "tr" | "uk" | "vi" | "cs" | "da" | "fil" | "fi" | "is" | "ms"
        | "no" | "pl" | "sv" => Some(language),
        _ => None,
    }
}

fn extract_error_code(value: &serde_json::Value) -> Option<String> {
    let field = value
        .get("error")
        .and_then(|error| error.get("code"))
        .or_else(|| value.get("code"))?;
    match field {
        serde_json::Value::String(code) if !code.trim().is_empty() => Some(code.trim().to_string()),
        serde_json::Value::Number(code) => Some(code.to_string()),
        _ => None,
    }
}

fn format_server_error_message(code: Option<&str>, message: &str) -> String {
    match code {
        Some(code) if !code.is_empty() => format!("{code}: {message}"),
        _ => message.to_string(),
    }
}

fn map_server_error(code: Option<&str>, message: &str) -> AppError {
    let formatted = format_server_error_message(code, message);
    let Some(raw_code) = code.map(str::trim).filter(|code| !code.is_empty()) else {
        return AppError::Api {
            status: 400,
            body: formatted,
        };
    };

    if let Ok(status) = raw_code.parse::<u16>() {
        return match status {
            401 | 403 => AppError::Auth(formatted),
            429 => AppError::Quota(formatted),
            _ => AppError::Api {
                status,
                body: formatted,
            },
        };
    }

    let normalized = raw_code.to_ascii_lowercase();
    if normalized.contains("auth")
        || normalized.contains("apikey")
        || normalized.contains("api_key")
        || normalized.contains("invalid_key")
        || normalized.contains("accessdenied")
        || normalized.contains("access_denied")
        || normalized.contains("forbidden")
        || normalized.contains("unauthorized")
    {
        return AppError::Auth(formatted);
    }

    if normalized.contains("quota")
        || normalized.contains("throttl")
        || normalized.contains("rate_limit")
        || normalized.contains("ratelimit")
        || normalized.contains("arrearage")
        || normalized.contains("balance")
    {
        return AppError::Quota(formatted);
    }

    if normalized.contains("serviceunavailable")
        || normalized.contains("service_unavailable")
        || normalized.contains("modelunavailable")
        || normalized.contains("overloaded")
    {
        return AppError::Api {
            status: 503,
            body: formatted,
        };
    }

    if normalized.contains("internalerror")
        || normalized.contains("internal_error")
        || normalized.contains("server_error")
        || normalized.contains("systemerror")
    {
        return AppError::Api {
            status: 500,
            body: formatted,
        };
    }

    AppError::Api {
        status: 400,
        body: formatted,
    }
}

fn parse_server_message(text: &str) -> Result<ServerEvent, AppError> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|error| AppError::Config(error.to_string()))?;
    match value["type"].as_str().unwrap_or_default() {
        "session.created" => Ok(ServerEvent::SessionCreated),
        "session.updated" => Ok(ServerEvent::SessionUpdated),
        "session.finished" => Ok(ServerEvent::SessionFinished),
        "input_audio_buffer.speech_started" => {
            Ok(ServerEvent::Transcript(TranscriptEvent::SpeechStarted))
        }
        "input_audio_buffer.speech_stopped" => {
            Ok(ServerEvent::Transcript(TranscriptEvent::SpeechEnded))
        }
        "conversation.item.input_audio_transcription.text" => {
            let text = format!(
                "{}{}",
                value["text"].as_str().unwrap_or_default(),
                value["stash"].as_str().unwrap_or_default()
            );
            if text.trim().is_empty() {
                Ok(ServerEvent::Ignored)
            } else {
                Ok(ServerEvent::Transcript(TranscriptEvent::Partial { text }))
            }
        }
        "conversation.item.input_audio_transcription.completed" => {
            let text = value["transcript"].as_str().unwrap_or_default().to_string();
            if text.trim().is_empty() {
                Ok(ServerEvent::Ignored)
            } else {
                Ok(ServerEvent::Transcript(TranscriptEvent::Final {
                    text,
                    confidence: 1.0,
                }))
            }
        }
        "conversation.item.input_audio_transcription.failed" | "error" => {
            let code = extract_error_code(&value);
            let message = value["error"]["message"]
                .as_str()
                .or_else(|| value["message"].as_str())
                .unwrap_or("Unknown Aliyun Qwen3 ASR error")
                .to_string();
            Ok(ServerEvent::Error { code, message })
        }
        _ => Ok(ServerEvent::Ignored),
    }
}

fn completed_item_id(message: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(message).ok()?;
    (value["type"].as_str() == Some("conversation.item.input_audio_transcription.completed"))
        .then(|| value["item_id"].as_str().unwrap_or_default().to_string())
        .filter(|item_id| !item_id.is_empty())
}

fn map_connect_error(error: WsError) -> AppError {
    match error {
        WsError::Http(response) if response.status() == 401 || response.status() == 403 => {
            AppError::Auth("Aliyun Qwen3 ASR authentication failed. Make sure the API key was created in the selected Beijing or Singapore region and has realtime ASR access.".to_string())
        }
        WsError::Http(response) => AppError::Api {
            status: response.status().as_u16(),
            body: response.status().to_string(),
        },
        WsError::Url(error) => AppError::Config(error.to_string()),
        other => AppError::Network(other.to_string()),
    }
}

#[async_trait]
impl SttProvider for AliyunQwen3AsrProvider {
    async fn connect(&mut self, config: &SttConfig) -> Result<(), AppError> {
        self.region = normalized_region(config.provider_region.as_deref());
        if config.api_key.trim().is_empty() {
            return Err(AppError::Auth(
                "Aliyun Qwen3 ASR API key is empty".to_string(),
            ));
        }

        let mut last_error: Option<AppError> = None;
        for attempt in 1..=MAX_CONNECT_ATTEMPTS {
            self.last_connect_attempt = attempt;
            match self.connect_once(config, attempt).await {
                Ok(()) => {
                    tracing::info!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt,
                        phase = "connect",
                        region = self.region,
                        "Aliyun Qwen3 ASR WebSocket connected"
                    );
                    return Ok(());
                }
                Err(error) => {
                    self.ws = None;
                    self.pending_audio.clear();
                    self.completed_item_ids.clear();
                    let retryable = error.is_retryable();
                    if retryable && attempt < MAX_CONNECT_ATTEMPTS {
                        let delay = CONNECT_RETRY_BASE_DELAY * (1u32 << (attempt - 1));
                        tracing::warn!(
                            provider = ALIYUN_QWEN3_ASR_PROVIDER,
                            attempt,
                            phase = "connect",
                            region = self.region,
                            error = %error,
                            retry_delay_ms = delay.as_millis() as u64,
                            "Aliyun Qwen3 ASR connect attempt failed; retrying"
                        );
                        tokio::time::sleep(delay).await;
                        last_error = Some(error);
                    } else {
                        tracing::warn!(
                            provider = ALIYUN_QWEN3_ASR_PROVIDER,
                            attempt,
                            phase = "connect",
                            region = self.region,
                            retryable,
                            error = %error,
                            "Aliyun Qwen3 ASR connect failed"
                        );
                        return Err(error);
                    }
                }
            }
        }

        Err(last_error
            .unwrap_or_else(|| AppError::Network("Aliyun Qwen3 ASR failed to connect".to_string())))
    }

    async fn send_audio(&mut self, chunk: &[u8]) -> Result<(), AppError> {
        if self.ws.is_none() {
            return Err(AppError::Network(
                "Aliyun Qwen3 ASR is not connected".to_string(),
            ));
        }
        self.pending_audio.extend_from_slice(chunk);
        while self.pending_audio.len() >= AUDIO_CHUNK_BYTES {
            let audio: Vec<u8> = self.pending_audio.drain(..AUDIO_CHUNK_BYTES).collect();
            self.append_audio(&audio).await?;
        }
        Ok(())
    }

    async fn recv_transcript(&mut self) -> Result<Option<TranscriptEvent>, AppError> {
        loop {
            let next = match self.ws.as_mut() {
                Some(ws) => ws.next().await,
                None => return Ok(None),
            };
            match next {
                Some(Ok(Message::Text(text))) => {
                    let item_id = completed_item_id(&text);
                    match parse_server_message(&text)? {
                        ServerEvent::Transcript(TranscriptEvent::Final { text, confidence }) => {
                            if let Some(item_id) = item_id {
                                if !self.completed_item_ids.insert(item_id) {
                                    continue;
                                }
                            }
                            return Ok(Some(TranscriptEvent::Final { text, confidence }));
                        }
                        ServerEvent::Transcript(event) => return Ok(Some(event)),
                        ServerEvent::Error { code, message } => {
                            return Ok(Some(TranscriptEvent::Error {
                                message: format_server_error_message(code.as_deref(), &message),
                            }));
                        }
                        ServerEvent::SessionCreated
                        | ServerEvent::SessionUpdated
                        | ServerEvent::SessionFinished
                        | ServerEvent::Ignored => continue,
                    }
                }
                Some(Ok(Message::Ping(payload))) => {
                    if let Some(ws) = self.ws.as_mut() {
                        if let Err(error) = ws.send(Message::Pong(payload)).await {
                            self.ws = None;
                            tracing::warn!(
                                provider = ALIYUN_QWEN3_ASR_PROVIDER,
                                attempt = self.last_connect_attempt,
                                phase = "recv",
                                region = self.region,
                                error = %error,
                                "Aliyun Qwen3 ASR failed to send WebSocket pong"
                            );
                            return Err(AppError::Network(error.to_string()));
                        }
                    }
                }
                Some(Ok(Message::Close(frame))) => {
                    self.ws = None;
                    let reason = frame
                        .map(|frame| {
                            format!(
                                "Aliyun Qwen3 ASR WebSocket closed unexpectedly ({}): {}",
                                frame.code, frame.reason
                            )
                        })
                        .unwrap_or_else(|| {
                            "Aliyun Qwen3 ASR WebSocket closed unexpectedly".to_string()
                        });
                    tracing::warn!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "recv",
                        region = self.region,
                        error = %reason,
                        "Aliyun Qwen3 ASR WebSocket closed during receive"
                    );
                    return Err(AppError::Network(reason));
                }
                None => {
                    self.ws = None;
                    tracing::warn!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "recv",
                        region = self.region,
                        "Aliyun Qwen3 ASR WebSocket stream ended unexpectedly"
                    );
                    return Err(AppError::Network(
                        "Aliyun Qwen3 ASR WebSocket stream ended unexpectedly".to_string(),
                    ));
                }
                Some(Err(error)) => {
                    self.ws = None;
                    tracing::warn!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "recv",
                        region = self.region,
                        error = %error,
                        "Aliyun Qwen3 ASR WebSocket transport error"
                    );
                    return Err(AppError::Network(error.to_string()));
                }
                Some(Ok(_)) => continue,
            }
        }
    }

    async fn disconnect(&mut self) -> Result<Option<String>, AppError> {
        let pending_audio = std::mem::take(&mut self.pending_audio);
        let Some(mut ws) = self.ws.take() else {
            return Ok(None);
        };

        if !pending_audio.is_empty() {
            Self::append_audio_to_ws(&mut ws, &pending_audio).await?;
        }
        Self::send_json(
            &mut ws,
            serde_json::json!({
                "event_id": event_id(),
                "type": "session.finish",
            }),
        )
        .await?;

        let deadline = tokio::time::Instant::now() + FINISH_RESPONSE_TIMEOUT;
        let mut final_texts = Vec::new();
        let mut finish_error: Option<AppError> = None;
        let mut session_finished = false;

        while tokio::time::Instant::now() < deadline {
            match tokio::time::timeout_at(deadline, ws.next()).await {
                Ok(Some(Ok(Message::Text(text)))) => {
                    let item_id = completed_item_id(&text);
                    match parse_server_message(&text) {
                        Ok(ServerEvent::SessionFinished) => {
                            session_finished = true;
                            break;
                        }
                        Ok(ServerEvent::Transcript(TranscriptEvent::Final { text, .. })) => {
                            let is_new = item_id
                                .map(|item_id| self.completed_item_ids.insert(item_id))
                                .unwrap_or(true);
                            if is_new {
                                final_texts.push(text);
                            }
                        }
                        Ok(ServerEvent::Error { code, message }) => {
                            let error = map_server_error(code.as_deref(), &message);
                            tracing::warn!(
                                provider = ALIYUN_QWEN3_ASR_PROVIDER,
                                attempt = self.last_connect_attempt,
                                phase = "disconnect",
                                region = self.region,
                                collected_segments = final_texts.len(),
                                error = %error,
                                "Aliyun Qwen3 ASR received server error during disconnect"
                            );
                            finish_error = Some(error);
                            break;
                        }
                        Ok(_) => {}
                        Err(error) => {
                            tracing::warn!(
                                provider = ALIYUN_QWEN3_ASR_PROVIDER,
                                attempt = self.last_connect_attempt,
                                phase = "disconnect",
                                region = self.region,
                                collected_segments = final_texts.len(),
                                error = %error,
                                "Aliyun Qwen3 ASR received malformed event during disconnect"
                            );
                            finish_error = Some(error);
                            break;
                        }
                    }
                }
                Ok(Some(Ok(Message::Ping(payload)))) => {
                    let _ =
                        tokio::time::timeout_at(deadline, ws.send(Message::Pong(payload))).await;
                }
                Ok(Some(Ok(Message::Close(_)))) | Ok(None) => {
                    tracing::warn!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "disconnect",
                        region = self.region,
                        collected_segments = final_texts.len(),
                        "Aliyun Qwen3 ASR WebSocket closed before session finished"
                    );
                    finish_error = Some(AppError::Network(
                        "Aliyun Qwen3 ASR WebSocket closed before session finished".to_string(),
                    ));
                    break;
                }
                Ok(Some(Ok(_))) => {}
                Ok(Some(Err(error))) => {
                    tracing::warn!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "disconnect",
                        region = self.region,
                        collected_segments = final_texts.len(),
                        error = %error,
                        "Aliyun Qwen3 ASR WebSocket transport error during disconnect"
                    );
                    finish_error = Some(AppError::Network(error.to_string()));
                    break;
                }
                Err(_) => {
                    tracing::warn!(
                        provider = ALIYUN_QWEN3_ASR_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "disconnect",
                        region = self.region,
                        collected_segments = final_texts.len(),
                        "Aliyun Qwen3 ASR timed out waiting for session finish"
                    );
                    finish_error = Some(AppError::Network(
                        "Aliyun Qwen3 ASR timed out waiting for session finish".to_string(),
                    ));
                    break;
                }
            }
        }

        if !session_finished && finish_error.is_none() {
            tracing::warn!(
                provider = ALIYUN_QWEN3_ASR_PROVIDER,
                attempt = self.last_connect_attempt,
                phase = "disconnect",
                region = self.region,
                collected_segments = final_texts.len(),
                "Aliyun Qwen3 ASR timed out waiting for session finish"
            );
            finish_error = Some(AppError::Network(
                "Aliyun Qwen3 ASR timed out waiting for session finish".to_string(),
            ));
        }

        let _ = tokio::time::timeout(CLOSE_HANDSHAKE_TIMEOUT, ws.close(None)).await;

        if !final_texts.is_empty() {
            tracing::info!(
                provider = ALIYUN_QWEN3_ASR_PROVIDER,
                attempt = self.last_connect_attempt,
                phase = "disconnect",
                region = self.region,
                collected_segments = final_texts.len(),
                "Aliyun Qwen3 ASR disconnected"
            );
            return Ok(Some(final_texts.join(" ")));
        }

        if let Some(error) = finish_error {
            return Err(error);
        }

        tracing::info!(
            provider = ALIYUN_QWEN3_ASR_PROVIDER,
            attempt = self.last_connect_attempt,
            phase = "disconnect",
            region = self.region,
            "Aliyun Qwen3 ASR disconnected"
        );
        Ok(None)
    }

    fn name(&self) -> &str {
        "Aliyun Qwen3 Realtime ASR"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;

    fn test_config(language: Option<&str>) -> SttConfig {
        SttConfig {
            api_key: "test-key".to_string(),
            language: language.map(str::to_string),
            smart_format: true,
            sample_rate: 16_000,
            resource_id: None,
            operation_id: None,
            managed_audio: None,
            provider_region: None,
        }
    }

    #[test]
    fn builds_authorized_beijing_realtime_request() {
        let provider = AliyunQwen3AsrProvider::new();
        let request = provider
            .build_request("test-key", Some(ALIYUN_QWEN3_ASR_REGION_CHINA_MAINLAND))
            .unwrap();

        assert_eq!(request.uri(), ALIYUN_QWEN3_ASR_CHINA_URL);
        assert_eq!(request.headers()["authorization"], "Bearer test-key");
        assert_eq!(request.headers()["user-agent"], "OpenTypeless/1");
        assert_eq!(request.headers()["host"], "dashscope.aliyuncs.com");
    }

    #[test]
    fn builds_authorized_international_realtime_request() {
        let provider = AliyunQwen3AsrProvider::new();
        let request = provider
            .build_request("test-key", Some(ALIYUN_QWEN3_ASR_REGION_INTERNATIONAL))
            .unwrap();

        assert_eq!(request.uri(), ALIYUN_QWEN3_ASR_INTERNATIONAL_URL);
        assert_eq!(request.headers()["authorization"], "Bearer test-key");
        assert_eq!(request.headers()["host"], "dashscope-intl.aliyuncs.com");
    }

    #[test]
    fn missing_or_unknown_region_falls_back_to_beijing() {
        assert_eq!(qwen_realtime_url(None), ALIYUN_QWEN3_ASR_CHINA_URL);
        assert_eq!(
            qwen_realtime_url(Some("not-a-region")),
            ALIYUN_QWEN3_ASR_CHINA_URL
        );
    }

    #[test]
    fn maps_supported_languages_and_falls_back_to_auto_detect() {
        assert_eq!(qwen_language(Some("zh")), Some("zh"));
        assert_eq!(qwen_language(Some("nl")), None);
        assert_eq!(qwen_language(None), None);
    }

    #[test]
    fn parses_partial_using_confirmed_text_and_stash() {
        let event = parse_server_message(
            r#"{"type":"conversation.item.input_audio_transcription.text","text":"hello ","stash":"world"}"#,
        )
        .unwrap();

        match event {
            ServerEvent::Transcript(TranscriptEvent::Partial { text }) => {
                assert_eq!(text, "hello world");
            }
            _ => panic!("expected partial transcript"),
        }
    }

    #[test]
    fn parses_completed_transcript_and_error() {
        let completed = parse_server_message(
            r#"{"type":"conversation.item.input_audio_transcription.completed","transcript":"hello world"}"#,
        )
        .unwrap();
        let error = parse_server_message(
            r#"{"type":"error","error":{"code":"InvalidApiKey","message":"bad key"}}"#,
        )
        .unwrap();

        assert!(matches!(
            completed,
            ServerEvent::Transcript(TranscriptEvent::Final { text, .. }) if text == "hello world"
        ));
        assert!(matches!(
            error,
            ServerEvent::Error { code, message }
                if code.as_deref() == Some("InvalidApiKey") && message == "bad key"
        ));
    }

    #[test]
    fn parses_error_codes_and_maps_auth_quota_and_api_errors() {
        let nested_auth = parse_server_message(
            r#"{"type":"error","error":{"code":"InvalidApiKey","message":"invalid key"}}"#,
        )
        .unwrap();
        match nested_auth {
            ServerEvent::Error { code, message } => {
                let mapped = map_server_error(code.as_deref(), &message);
                assert!(matches!(mapped, AppError::Auth(_)));
                assert!(!mapped.is_retryable());
            }
            _ => panic!("expected server error"),
        }

        let top_level_quota = parse_server_message(
            r#"{"type":"error","code":"Throttling.RateQuota","message":"rate limited"}"#,
        )
        .unwrap();
        match top_level_quota {
            ServerEvent::Error { code, message } => {
                let mapped = map_server_error(code.as_deref(), &message);
                assert!(matches!(mapped, AppError::Quota(_)));
                assert!(!mapped.is_retryable());
            }
            _ => panic!("expected server error"),
        }

        let numeric_quota =
            parse_server_message(r#"{"type":"error","error":{"code":429,"message":"slow down"}}"#)
                .unwrap();
        match numeric_quota {
            ServerEvent::Error { code, message } => {
                let mapped = map_server_error(code.as_deref(), &message);
                assert!(matches!(mapped, AppError::Quota(_)));
            }
            _ => panic!("expected server error"),
        }

        let transient_api = parse_server_message(
            r#"{"type":"error","error":{"code":"ServiceUnavailable","message":"try later"}}"#,
        )
        .unwrap();
        match transient_api {
            ServerEvent::Error { code, message } => {
                let mapped = map_server_error(code.as_deref(), &message);
                assert!(matches!(mapped, AppError::Api { status: 503, .. }));
                assert!(mapped.is_retryable());
            }
            _ => panic!("expected server error"),
        }

        let bad_request = parse_server_message(
            r#"{"type":"conversation.item.input_audio_transcription.failed","error":{"code":"InvalidParameter","message":"bad format"}}"#,
        )
        .unwrap();
        match bad_request {
            ServerEvent::Error { code, message } => {
                let mapped = map_server_error(code.as_deref(), &message);
                assert!(matches!(mapped, AppError::Api { status: 400, .. }));
                assert!(!mapped.is_retryable());
            }
            _ => panic!("expected server error"),
        }
    }

    async fn accept_and_complete_setup(
        stream: tokio::net::TcpStream,
    ) -> (
        tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
        serde_json::Value,
    ) {
        let mut ws = accept_async(stream).await.unwrap();
        ws.send(Message::Text(
            serde_json::json!({ "type": "session.created" }).to_string(),
        ))
        .await
        .unwrap();

        let update = ws.next().await.unwrap().unwrap().into_text().unwrap();
        let update_json: serde_json::Value = serde_json::from_str(&update).unwrap();
        assert_eq!(update_json["type"], "session.update");
        ws.send(Message::Text(
            serde_json::json!({ "type": "session.updated" }).to_string(),
        ))
        .await
        .unwrap();
        (ws, update_json)
    }

    async fn reject_http_upgrade(mut stream: tokio::net::TcpStream, status: u16, reason: &str) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut buf = [0_u8; 4096];
        let _ = stream.read(&mut buf).await;
        let response =
            format!("HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        let _ = stream.write_all(response.as_bytes()).await;
        let _ = stream.shutdown().await;
    }

    #[tokio::test]
    async fn streams_100ms_audio_and_drains_the_final_transcript() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (mut ws, _) = accept_and_complete_setup(stream).await;

            let append = ws.next().await.unwrap().unwrap().into_text().unwrap();
            let append: serde_json::Value = serde_json::from_str(&append).unwrap();
            assert_eq!(append["type"], "input_audio_buffer.append");
            assert_eq!(
                STANDARD
                    .decode(append["audio"].as_str().unwrap())
                    .unwrap()
                    .len(),
                3200
            );
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "conversation.item.input_audio_transcription.text",
                    "text": "hello ",
                    "stash": "world"
                })
                .to_string(),
            ))
            .await
            .unwrap();

            let finish = ws.next().await.unwrap().unwrap().into_text().unwrap();
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&finish).unwrap()["type"],
                "session.finish"
            );
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "item-1",
                    "transcript": "hello world"
                })
                .to_string(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({ "type": "session.finished" }).to_string(),
            ))
            .await
            .unwrap();
        });

        let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(Some("zh"))).await.unwrap();
        for _ in 0..5 {
            provider.send_audio(&vec![1; 640]).await.unwrap();
        }
        assert!(matches!(
            provider.recv_transcript().await.unwrap(),
            Some(TranscriptEvent::Partial { text }) if text == "hello world"
        ));
        assert_eq!(
            provider.disconnect().await.unwrap().as_deref(),
            Some("hello world")
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn connect_retries_on_5xx_and_succeeds_on_third_attempt() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_attempts = attempts.clone();
        let server = tokio::spawn(async move {
            for attempt in 1..=3 {
                let (stream, _) = listener.accept().await.unwrap();
                server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if attempt < 3 {
                    reject_http_upgrade(stream, 503, "Service Unavailable").await;
                } else {
                    let (mut ws, _) = accept_and_complete_setup(stream).await;
                    let _ = ws.next().await;
                    let _ = ws
                        .send(Message::Text(
                            serde_json::json!({ "type": "session.finished" }).to_string(),
                        ))
                        .await;
                }
            }
        });

        let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(Some("en"))).await.unwrap();
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(provider.disconnect().await.unwrap(), None);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn connect_exhausts_three_attempts_on_persistent_5xx() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_attempts = attempts.clone();
        let server = tokio::spawn(async move {
            for _ in 0..MAX_CONNECT_ATTEMPTS {
                let (stream, _) = listener.accept().await.unwrap();
                server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                reject_http_upgrade(stream, 503, "Service Unavailable").await;
            }
        });

        let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
        let err = provider.connect(&test_config(None)).await.unwrap_err();
        assert!(matches!(err, AppError::Api { status: 503, .. }));
        assert_eq!(
            attempts.load(std::sync::atomic::Ordering::SeqCst),
            MAX_CONNECT_ATTEMPTS
        );
        assert!(provider.ws.is_none());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn connect_does_not_retry_on_401_or_403_or_config_error() {
        for (status, reason) in [(401, "Unauthorized"), (403, "Forbidden")] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let server_attempts = attempts.clone();
            let server = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                reject_http_upgrade(stream, status, reason).await;
            });

            let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
            let err = provider.connect(&test_config(None)).await.unwrap_err();
            assert!(matches!(err, AppError::Auth(_)));
            assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
            server.await.unwrap();
        }

        let mut invalid_url_provider = AliyunQwen3AsrProvider::with_url("not-a-valid-url".into());
        let err = invalid_url_provider
            .connect(&test_config(None))
            .await
            .unwrap_err();
        assert!(matches!(err, AppError::Config(_)));
    }

    #[tokio::test(start_paused = true)]
    async fn connect_retries_on_setup_timeout_and_enforces_overall_deadline_despite_pings_and_ignored_frames(
    ) {
        tokio::time::resume();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let server_attempts = attempts.clone();
        let server = tokio::spawn(async move {
            // Attempt 1: send endless Ping + Ignored frames every 1s (never session.created)
            let (stream1, _) = listener.accept().await.unwrap();
            server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut ws1 = accept_async(stream1).await.unwrap();
            tokio::time::pause();
            for tick in 0..8 {
                let frame = if tick % 2 == 0 {
                    Message::Ping(vec![1, 2, 3])
                } else {
                    Message::Text(serde_json::json!({ "type": "rate_limits.updated" }).to_string())
                };
                if ws1.send(frame).await.is_err() {
                    break;
                }
                tokio::time::sleep(Duration::from_secs(1)).await;
            }
            tokio::time::resume();

            // Attempt 2: succeed cleanly
            let (stream2, _) = listener.accept().await.unwrap();
            server_attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let (mut ws2, _) = accept_and_complete_setup(stream2).await;
            let _ = ws2.next().await;
            let _ = ws2
                .send(Message::Text(
                    serde_json::json!({ "type": "session.finished" }).to_string(),
                ))
                .await;
        });

        let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(provider.disconnect().await.unwrap(), None);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn send_session_update_normalizes_zero_sample_rate_to_16000() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (mut ws, update) = accept_and_complete_setup(stream).await;
            assert_eq!(update["session"]["sample_rate"], 16_000);
            let _ = ws.next().await;
            let _ = ws
                .send(Message::Text(
                    serde_json::json!({ "type": "session.finished" }).to_string(),
                ))
                .await;
        });

        let mut cfg = test_config(None);
        cfg.sample_rate = 0;
        let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
        provider.connect(&cfg).await.unwrap();
        assert_eq!(provider.disconnect().await.unwrap(), None);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn send_audio_fails_upfront_when_not_connected() {
        let mut provider = AliyunQwen3AsrProvider::new();
        let err = provider.send_audio(&[1; 640]).await.unwrap_err();
        assert!(matches!(err, AppError::Network(_)));
        assert!(provider.pending_audio.is_empty());
    }

    #[tokio::test]
    async fn recv_transcript_loops_over_ignored_frames_and_returns_server_error_json() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (mut ws, _) = accept_and_complete_setup(stream).await;

            // Ignored unknown event, empty partial, ping, then real partial
            ws.send(Message::Text(
                serde_json::json!({ "type": "rate_limits.updated" }).to_string(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "conversation.item.input_audio_transcription.text",
                    "text": "   ",
                    "stash": ""
                })
                .to_string(),
            ))
            .await
            .unwrap();
            ws.send(Message::Ping(vec![9, 9])).await.unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "conversation.item.input_audio_transcription.text",
                    "text": "hi",
                    "stash": ""
                })
                .to_string(),
            ))
            .await
            .unwrap();
            ws.send(Message::Text(
                serde_json::json!({
                    "type": "error",
                    "error": { "code": "InvalidParameter", "message": "bad audio" }
                })
                .to_string(),
            ))
            .await
            .unwrap();

            // Drain pong and close cleanly
            let _ = ws.send(Message::Close(None)).await;
        });

        let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();

        assert!(matches!(
            provider.recv_transcript().await.unwrap(),
            Some(TranscriptEvent::Partial { text }) if text == "hi"
        ));
        assert!(matches!(
            provider.recv_transcript().await.unwrap(),
            Some(TranscriptEvent::Error { message }) if message == "InvalidParameter: bad audio"
        ));

        // Unexpected close clears ws and returns Err(AppError::Network(_)), preventing busy-spin
        let err = provider.recv_transcript().await.unwrap_err();
        assert!(matches!(err, AppError::Network(_)));
        assert!(provider.ws.is_none());
        assert!(provider.recv_transcript().await.unwrap().is_none());
        server.await.unwrap();
    }

    #[tokio::test(start_paused = true)]
    async fn disconnect_preserves_collected_final_texts_on_early_close_and_late_error() {
        tokio::time::resume();
        for mode in ["early_close", "late_error", "timeout"] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let (mut ws, _) = accept_and_complete_setup(stream).await;
                let finish = ws.next().await.unwrap().unwrap().into_text().unwrap();
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&finish).unwrap()["type"],
                    "session.finish"
                );
                ws.send(Message::Text(
                    serde_json::json!({
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": "item-1",
                        "transcript": "preserved text"
                    })
                    .to_string(),
                ))
                .await
                .unwrap();
                match mode {
                    "early_close" => {
                        let _ = ws.send(Message::Close(None)).await;
                    }
                    "late_error" => {
                        ws.send(Message::Text(
                            serde_json::json!({
                                "type": "error",
                                "error": { "code": "InternalError", "message": "late boom" }
                            })
                            .to_string(),
                        ))
                        .await
                        .unwrap();
                    }
                    "timeout" => {
                        tokio::time::sleep(Duration::from_millis(20)).await;
                        tokio::time::pause();
                        tokio::time::sleep(FINISH_RESPONSE_TIMEOUT + Duration::from_secs(2)).await;
                        tokio::time::resume();
                    }
                    _ => unreachable!(),
                }
            });

            let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
            provider.connect(&test_config(None)).await.unwrap();
            let transcript = provider.disconnect().await.unwrap();
            assert_eq!(transcript.as_deref(), Some("preserved text"), "{mode}");
            assert!(provider.ws.is_none());
            server.await.unwrap();
        }
    }

    #[tokio::test(start_paused = true)]
    async fn disconnect_fails_with_network_error_on_premature_close_or_timeout_without_text() {
        tokio::time::resume();
        for mode in ["premature_close", "timeout"] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let (mut ws, _) = accept_and_complete_setup(stream).await;
                let finish = ws.next().await.unwrap().unwrap().into_text().unwrap();
                assert_eq!(
                    serde_json::from_str::<serde_json::Value>(&finish).unwrap()["type"],
                    "session.finish"
                );
                match mode {
                    "premature_close" => {
                        let _ = ws.send(Message::Close(None)).await;
                    }
                    "timeout" => {
                        tokio::time::pause();
                        tokio::time::sleep(FINISH_RESPONSE_TIMEOUT + Duration::from_secs(2)).await;
                        tokio::time::resume();
                    }
                    _ => unreachable!(),
                }
            });

            let mut provider = AliyunQwen3AsrProvider::with_url(format!("ws://{address}"));
            provider.connect(&test_config(None)).await.unwrap();
            let err = provider.disconnect().await.unwrap_err();
            assert!(matches!(err, AppError::Network(_)), "{mode}: {err}");
            assert!(provider.ws.is_none());
            server.await.unwrap();
        }
    }

    #[test]
    fn maps_unauthorized_websocket_upgrade_to_auth_error() {
        let response = http::Response::builder().status(401).body(None).unwrap();
        assert!(matches!(
            map_connect_error(WsError::Http(response)),
            AppError::Auth(_)
        ));
    }
}
