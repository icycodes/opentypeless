use std::collections::HashSet;
use std::io::{Read, Write};
use std::time::Duration;

use async_trait::async_trait;
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{Error as WsError, Message},
};

use crate::error::AppError;

use super::{SttConfig, SttProvider, TranscriptEvent};

type WsStream =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

pub const VOLCENGINE_DOUBAO_PROVIDER: &str = "volcengine-doubao";
pub const VOLCENGINE_SEEDASR_RESOURCE_ID: &str = "volc.seedasr.sauc.duration";
pub const VOLCENGINE_BIGASR_RESOURCE_ID: &str = "volc.bigasr.sauc.duration";
const VOLCENGINE_ASR_URL: &str = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async";

const FULL_CLIENT_REQUEST: u8 = 0x1;
const AUDIO_ONLY_REQUEST: u8 = 0x2;
const FULL_SERVER_RESPONSE: u8 = 0x9;
const ERROR_RESPONSE: u8 = 0xf;
const POS_SEQUENCE: u8 = 0x1;
const NEG_SEQUENCE: u8 = 0x2;
const NEG_WITH_SEQUENCE: u8 = 0x3;
const JSON_SERIALIZATION: u8 = 0x1;
const NO_SERIALIZATION: u8 = 0x0;
const GZIP_COMPRESSION: u8 = 0x1;
const MAX_CONNECT_ATTEMPTS: u32 = 3;
const CONNECT_TIMEOUT_SECS: u64 = 10;
const CONNECT_RETRY_BASE_DELAY_MS: u64 = 250;
const INITIAL_RESPONSE_TIMEOUT_SECS: u64 = 5;
const DISCONNECT_TIMEOUT_SECS: u64 = 8;
const CLOSE_HANDSHAKE_TIMEOUT_MS: u64 = 500;
const MAX_RESPONSE_BYTES: usize = 1_048_576;
const AUDIO_PACKET_BYTES: usize = 6_400;

#[derive(Debug)]
enum ParsedFrame {
    Response {
        event: Option<TranscriptEvent>,
        is_last: bool,
    },
    Error {
        code: Option<i64>,
        message: String,
    },
    Ignored,
}

pub struct VolcengineDoubaoProvider {
    ws: Option<WsStream>,
    sequence: i32,
    sent_audio: bool,
    pending_audio: Vec<u8>,
    latest_partial: Option<String>,
    emitted_finals: HashSet<String>,
    url: String,
    last_connect_attempt: u32,
    initial_response_timeout: Duration,
    disconnect_timeout: Duration,
}

impl Default for VolcengineDoubaoProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl VolcengineDoubaoProvider {
    pub fn new() -> Self {
        Self {
            ws: None,
            sequence: 1,
            sent_audio: false,
            pending_audio: Vec::new(),
            latest_partial: None,
            emitted_finals: HashSet::new(),
            url: VOLCENGINE_ASR_URL.to_string(),
            last_connect_attempt: 0,
            initial_response_timeout: Duration::from_secs(INITIAL_RESPONSE_TIMEOUT_SECS),
            disconnect_timeout: Duration::from_secs(DISCONNECT_TIMEOUT_SECS),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_url(url: String) -> Self {
        let mut provider = Self::new();
        provider.url = url;
        provider
    }

    #[cfg(test)]
    fn with_timeouts(
        mut self,
        initial_response_timeout: Duration,
        disconnect_timeout: Duration,
    ) -> Self {
        self.initial_response_timeout = initial_response_timeout;
        self.disconnect_timeout = disconnect_timeout;
        self
    }

    fn build_request(&self, config: &SttConfig) -> Result<http::Request<()>, AppError> {
        let uri = self
            .url
            .parse::<http::Uri>()
            .map_err(|e| AppError::Config(e.to_string()))?;
        let host = uri
            .authority()
            .map(http::uri::Authority::as_str)
            .ok_or_else(|| {
                AppError::Config("Volcengine Doubao ASR endpoint has no host".to_string())
            })?;

        let mut builder = http::Request::builder()
            .uri(uri.clone())
            .header("Host", host)
            .header("Connection", "Upgrade")
            .header("Upgrade", "websocket")
            .header("Sec-WebSocket-Version", "13")
            .header(
                "Sec-WebSocket-Key",
                tokio_tungstenite::tungstenite::handshake::client::generate_key(),
            )
            .header("X-Api-Resource-Id", resolve_resource_id(config))
            .header("X-Api-Connect-Id", connect_id());

        if let Some((app_key, access_key)) = config.api_key.split_once(':') {
            builder = builder
                .header("X-Api-App-Key", app_key.trim())
                .header("X-Api-Access-Key", access_key.trim());
        } else {
            builder = builder.header("X-Api-Key", config.api_key.trim());
        }

        builder
            .body(())
            .map_err(|e| AppError::Config(e.to_string()))
    }

    async fn connect_once(&mut self, config: &SttConfig, attempt: u32) -> Result<(), AppError> {
        self.ws = None;
        self.sequence = 1;
        self.sent_audio = false;
        self.pending_audio.clear();
        self.latest_partial = None;
        self.emitted_finals.clear();

        let request = self.build_request(config)?;
        let (mut ws, _) = tokio::time::timeout(
            Duration::from_secs(CONNECT_TIMEOUT_SECS),
            connect_async(request),
        )
        .await
        .map_err(|_| {
            AppError::Network(format!(
                "Volcengine Doubao ASR WebSocket handshake timed out after {}s",
                CONNECT_TIMEOUT_SECS
            ))
        })?
        .map_err(map_connect_error)?;

        let frame = build_full_client_request_frame(config, self.sequence)?;
        ws.send(Message::Binary(frame))
            .await
            .map_err(|e| AppError::Network(e.to_string()))?;

        read_initial_response(
            &mut ws,
            attempt,
            self.sequence,
            self.initial_response_timeout,
        )
        .await?;

        self.ws = Some(ws);
        Ok(())
    }
}

fn gzip_payload(payload: &[u8]) -> Result<Vec<u8>, AppError> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(payload)
        .map_err(|e| AppError::Config(e.to_string()))?;
    encoder
        .finish()
        .map_err(|e| AppError::Config(e.to_string()))
}

fn ungzip_payload(payload: &[u8]) -> Result<Vec<u8>, AppError> {
    let decoder = GzDecoder::new(payload);
    let mut out = Vec::new();
    decoder
        .take((MAX_RESPONSE_BYTES + 1) as u64)
        .read_to_end(&mut out)
        .map_err(|e| AppError::Config(e.to_string()))?;
    if out.len() > MAX_RESPONSE_BYTES {
        return Err(AppError::Config(
            "Volcengine ASR response limit exceeded".to_string(),
        ));
    }
    Ok(out)
}

fn volcengine_language(language: Option<&str>) -> String {
    match language.unwrap_or("zh").trim() {
        "" | "multi" | "zh" | "zh-CN" => "zh-CN".to_string(),
        "en" | "en-US" => "en-US".to_string(),
        "ja" | "ja-JP" => "ja-JP".to_string(),
        "ko" | "ko-KR" => "ko-KR".to_string(),
        other => other.to_string(),
    }
}

fn resolve_resource_id(config: &SttConfig) -> &str {
    config
        .resource_id
        .as_deref()
        .map(str::trim)
        .filter(|resource_id| !resource_id.is_empty())
        .unwrap_or(VOLCENGINE_SEEDASR_RESOURCE_ID)
}

fn header(message_type: u8, flags: u8, serialization: u8, compression: u8) -> [u8; 4] {
    [
        0x11,
        (message_type << 4) | flags,
        (serialization << 4) | compression,
        0x00,
    ]
}

fn build_frame(
    message_type: u8,
    flags: u8,
    serialization: u8,
    payload: &[u8],
    sequence: i32,
) -> Result<Vec<u8>, AppError> {
    let compressed = gzip_payload(payload)?;
    let mut frame = Vec::with_capacity(12 + compressed.len());
    frame.extend_from_slice(&header(
        message_type,
        flags,
        serialization,
        GZIP_COMPRESSION,
    ));
    frame.extend_from_slice(&sequence.to_be_bytes());
    frame.extend_from_slice(&(compressed.len() as u32).to_be_bytes());
    frame.extend_from_slice(&compressed);
    Ok(frame)
}

fn build_full_client_request_frame(config: &SttConfig, sequence: i32) -> Result<Vec<u8>, AppError> {
    let payload = serde_json::json!({
        "user": {
            "uid": "opentypeless"
        },
        "audio": {
            "format": "pcm",
            "codec": "raw",
            "rate": config.sample_rate,
            "bits": 16,
            "channel": 1,
            "language": volcengine_language(config.language.as_deref())
        },
        "request": {
            "model_name": "bigmodel",
            "enable_itn": config.smart_format,
            "enable_ddc": false,
            "enable_punc": config.smart_format,
            "show_utterances": true
        }
    });
    build_frame(
        FULL_CLIENT_REQUEST,
        POS_SEQUENCE,
        JSON_SERIALIZATION,
        payload.to_string().as_bytes(),
        sequence,
    )
}

fn build_audio_request_frame(chunk: &[u8], sequence: i32) -> Result<Vec<u8>, AppError> {
    let flags = if sequence < 0 {
        NEG_WITH_SEQUENCE
    } else {
        POS_SEQUENCE
    };
    build_frame(AUDIO_ONLY_REQUEST, flags, NO_SERIALIZATION, chunk, sequence)
}

fn extract_transcript(value: &serde_json::Value) -> String {
    value["result"]["text"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .map(str::to_string)
        .or_else(|| {
            value["result"]["utterances"]
                .as_array()
                .and_then(|utterances| utterances.last())
                .and_then(|item| item["text"].as_str())
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
        })
        .unwrap_or_default()
}

fn response_message(value: &serde_json::Value) -> String {
    value["message"]
        .as_str()
        .or_else(|| value["error"].as_str())
        .or_else(|| value["error"]["message"].as_str())
        .unwrap_or("Unknown Volcengine ASR error")
        .to_string()
}

fn format_server_error_body(code: Option<i64>, message: &str) -> String {
    let trimmed = message.trim();
    match (code, trimmed.is_empty()) {
        (Some(code), true) => format!("Volcengine ASR error {code}"),
        (Some(code), false)
            if !(100..=599).contains(&code) && !trimmed.contains(&code.to_string()) =>
        {
            format!("Volcengine ASR error {code}: {trimmed}")
        }
        (_, false) => trimmed.to_string(),
        (None, true) => "Unknown Volcengine ASR error".to_string(),
    }
}

fn map_server_error(code: Option<i64>, message: &str) -> AppError {
    let detail = format_server_error_body(code, message);
    let normalized = message.to_ascii_lowercase();

    if let Some(code) = code {
        match code {
            401
            | 403
            | 40100000..=40199999
            | 40300000..=40399999
            | 45000010
            | 45000011
            | 45000030 => {
                return AppError::Auth(detail);
            }
            429 | 42900000..=42999999 | 45000292 => {
                return AppError::Quota(detail);
            }
            500..=599 => {
                return AppError::Api {
                    status: code as u16,
                    body: detail,
                };
            }
            55000031 | 50300000..=50399999 => {
                return AppError::Api {
                    status: 503,
                    body: detail,
                };
            }
            50200000..=50299999 => {
                return AppError::Api {
                    status: 502,
                    body: detail,
                };
            }
            50400000..=50499999 => {
                return AppError::Api {
                    status: 504,
                    body: detail,
                };
            }
            50000000..=59999999 => {
                return AppError::Api {
                    status: 500,
                    body: detail,
                };
            }
            400..=499 => {
                return AppError::Api {
                    status: code as u16,
                    body: detail,
                };
            }
            40000000..=49999999 => {
                if normalized.contains("auth")
                    || normalized.contains("unauthorized")
                    || normalized.contains("forbidden")
                    || normalized.contains("access denied")
                    || normalized.contains("invalid key")
                    || normalized.contains("invalid api key")
                    || normalized.contains("permission")
                {
                    return AppError::Auth(detail);
                }
                if normalized.contains("quota")
                    || normalized.contains("rate limit")
                    || normalized.contains("ratelimit")
                    || normalized.contains("too many requests")
                    || normalized.contains("throttl")
                    || normalized.contains("concurrency")
                    || normalized.contains("qps")
                {
                    return AppError::Quota(detail);
                }
                return AppError::Api {
                    status: 400,
                    body: detail,
                };
            }
            _ => {}
        }
    }

    if normalized.contains("auth")
        || normalized.contains("unauthorized")
        || normalized.contains("forbidden")
        || normalized.contains("access denied")
        || normalized.contains("invalid key")
        || normalized.contains("invalid api key")
    {
        return AppError::Auth(detail);
    }

    if normalized.contains("quota")
        || normalized.contains("rate limit")
        || normalized.contains("ratelimit")
        || normalized.contains("too many requests")
        || normalized.contains("throttl")
        || normalized.contains("concurrency")
    {
        return AppError::Quota(detail);
    }

    AppError::Api {
        status: 400,
        body: detail,
    }
}

fn parse_response_frame(frame: &[u8]) -> Result<ParsedFrame, AppError> {
    if frame.len() < 8 {
        return Err(AppError::Config(
            "Volcengine ASR frame is too short".to_string(),
        ));
    }

    if frame[0] >> 4 != 1 || frame[0] & 0x0f == 0 {
        return Err(AppError::Config(
            "Unsupported Volcengine ASR protocol header".to_string(),
        ));
    }
    let header_size = ((frame[0] & 0x0f) as usize) * 4;
    if frame.len() < header_size + 4 {
        return Err(AppError::Config(
            "Volcengine ASR frame header is incomplete".to_string(),
        ));
    }

    let message_type = frame[1] >> 4;
    let flags = frame[1] & 0x0f;
    let serialization = frame[2] >> 4;
    let compression = frame[2] & 0x0f;
    if !matches!(compression, 0 | GZIP_COMPRESSION) {
        return Err(AppError::Config(
            "Unsupported Volcengine ASR response compression".to_string(),
        ));
    }

    let mut offset = header_size;
    let sequence = if flags & POS_SEQUENCE != 0 {
        if frame.len() < offset + 4 {
            return Err(AppError::Config(
                "Volcengine ASR frame sequence is incomplete".to_string(),
            ));
        }
        let seq = i32::from_be_bytes(frame[offset..offset + 4].try_into().unwrap());
        offset += 4;
        Some(seq)
    } else {
        None
    };
    let is_last = flags & NEG_SEQUENCE != 0;

    if flags & 0x04 != 0 {
        if frame.len() < offset + 4 {
            return Err(AppError::Config(
                "Volcengine ASR frame event is incomplete".to_string(),
            ));
        }
        offset += 4;
    }

    let error_code = if message_type == ERROR_RESPONSE {
        if frame.len() < offset + 8 {
            return Err(AppError::Config(
                "Volcengine ASR error frame is incomplete".to_string(),
            ));
        }
        let code = i32::from_be_bytes(frame[offset..offset + 4].try_into().unwrap());
        offset += 4;
        Some(code)
    } else {
        None
    };

    if frame.len() < offset + 4 {
        return Err(AppError::Config(
            "Volcengine ASR frame payload size is incomplete".to_string(),
        ));
    }
    let payload_size = u32::from_be_bytes(frame[offset..offset + 4].try_into().unwrap()) as usize;
    offset += 4;

    if payload_size > MAX_RESPONSE_BYTES {
        return Err(AppError::Config(
            "Volcengine ASR response limit exceeded".to_string(),
        ));
    }

    if payload_size == 0 && message_type == ERROR_RESPONSE {
        let code = error_code.map(i64::from);
        let message = code
            .map(|code| format!("Volcengine ASR error {code}"))
            .unwrap_or_else(|| "Unknown Volcengine ASR error".to_string());
        return Ok(ParsedFrame::Error { code, message });
    }

    if frame.len() < offset + payload_size {
        return Err(AppError::Config(
            "Volcengine ASR frame payload is incomplete".to_string(),
        ));
    }
    let payload = &frame[offset..offset + payload_size];
    let payload = if compression == GZIP_COMPRESSION {
        ungzip_payload(payload)?
    } else {
        payload.to_vec()
    };

    if serialization != JSON_SERIALIZATION {
        if message_type == ERROR_RESPONSE {
            let code = error_code.map(i64::from);
            let message = code
                .map(|code| format!("Volcengine ASR error {code}"))
                .unwrap_or_else(|| "Unknown Volcengine ASR error".to_string());
            return Ok(ParsedFrame::Error { code, message });
        }
        return Ok(ParsedFrame::Ignored);
    }

    let value: serde_json::Value =
        serde_json::from_slice(&payload).map_err(|e| AppError::Config(e.to_string()))?;

    let body_code = value["code"]
        .as_i64()
        .filter(|&code| code != 0 && code != 20000000);
    let effective_code = body_code.or_else(|| error_code.map(i64::from));

    if message_type == ERROR_RESPONSE || body_code.is_some() {
        let message = response_message(&value);
        let message = if message == "Unknown Volcengine ASR error" {
            effective_code
                .map(|code| format!("Volcengine ASR error {code}"))
                .unwrap_or(message)
        } else {
            message
        };
        return Ok(ParsedFrame::Error {
            code: effective_code,
            message,
        });
    }

    if message_type != FULL_SERVER_RESPONSE {
        return Ok(ParsedFrame::Ignored);
    }

    let is_final = is_last || sequence.is_some_and(|seq| seq < 0);
    let text = extract_transcript(&value);
    if text.trim().is_empty() {
        return Ok(ParsedFrame::Response {
            event: None,
            is_last: is_final,
        });
    }

    let event = if is_final {
        TranscriptEvent::Final {
            text,
            confidence: 1.0,
        }
    } else {
        TranscriptEvent::Partial { text }
    };
    Ok(ParsedFrame::Response {
        event: Some(event),
        is_last: is_final,
    })
}

async fn read_initial_response(
    ws: &mut WsStream,
    attempt: u32,
    sequence: i32,
    timeout: Duration,
) -> Result<(), AppError> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        if tokio::time::Instant::now() >= deadline {
            tracing::warn!(
                provider = VOLCENGINE_DOUBAO_PROVIDER,
                attempt,
                phase = "initial_response",
                sequence,
                "Volcengine Doubao ASR initial response timed out"
            );
            return Err(AppError::Network(format!(
                "Volcengine ASR initial response timed out after {}s",
                INITIAL_RESPONSE_TIMEOUT_SECS
            )));
        }

        let next = tokio::time::timeout_at(deadline, ws.next())
            .await
            .map_err(|_| {
                tracing::warn!(
                    provider = VOLCENGINE_DOUBAO_PROVIDER,
                    attempt,
                    phase = "initial_response",
                    sequence,
                    "Volcengine Doubao ASR initial response timed out"
                );
                AppError::Network(format!(
                    "Volcengine ASR initial response timed out after {}s",
                    INITIAL_RESPONSE_TIMEOUT_SECS
                ))
            })?;

        match next {
            Some(Ok(Message::Binary(data))) => match parse_response_frame(&data)? {
                ParsedFrame::Response { .. } => return Ok(()),
                ParsedFrame::Error { code, message } => {
                    return Err(map_server_error(code, &message));
                }
                ParsedFrame::Ignored => continue,
            },
            Some(Ok(Message::Ping(payload))) => {
                tokio::time::timeout_at(deadline, ws.send(Message::Pong(payload)))
                    .await
                    .map_err(|_| {
                        AppError::Network(format!(
                            "Volcengine ASR initial response timed out after {}s",
                            INITIAL_RESPONSE_TIMEOUT_SECS
                        ))
                    })?
                    .map_err(|e| AppError::Network(e.to_string()))?;
            }
            Some(Ok(Message::Pong(_))) | Some(Ok(Message::Frame(_))) => continue,
            Some(Ok(Message::Text(_))) => {
                return Err(AppError::Config(
                    "Unexpected text frame from Volcengine ASR".to_string(),
                ));
            }
            Some(Ok(Message::Close(_))) | None => {
                return Err(AppError::Network(
                    "Volcengine ASR WebSocket closed before initial response".to_string(),
                ));
            }
            Some(Err(e)) => return Err(AppError::Network(e.to_string())),
        }
    }
}

fn connect_id() -> String {
    format!(
        "opentypeless-{}-{}",
        std::process::id(),
        chrono::Utc::now().timestamp_millis()
    )
}

fn auth_error_message() -> String {
    "Volcengine Doubao ASR authentication failed. Use a Volcengine Speech API key, or old-console app_id:access_token; Ark LLM keys are separate and only work for Doubao LLM."
        .to_string()
}

fn map_connect_error(error: WsError) -> AppError {
    match error {
        WsError::Http(response) if response.status() == 401 || response.status() == 403 => {
            AppError::Auth(auth_error_message())
        }
        WsError::Http(response) => AppError::Api {
            status: response.status().as_u16(),
            body: String::new(),
        },
        WsError::Url(error) => AppError::Config(error.to_string()),
        other => AppError::Network(other.to_string()),
    }
}

#[async_trait]
impl SttProvider for VolcengineDoubaoProvider {
    async fn connect(&mut self, config: &SttConfig) -> Result<(), AppError> {
        if config.api_key.trim().is_empty() {
            return Err(AppError::Auth(
                "Volcengine Doubao ASR API key is empty".to_string(),
            ));
        }

        let mut last_error: Option<AppError> = None;
        for attempt in 1..=MAX_CONNECT_ATTEMPTS {
            self.last_connect_attempt = attempt;
            match self.connect_once(config, attempt).await {
                Ok(()) => {
                    tracing::info!(
                        provider = VOLCENGINE_DOUBAO_PROVIDER,
                        attempt,
                        phase = "connect",
                        sequence = self.sequence,
                        "Volcengine Doubao ASR WebSocket connected"
                    );
                    return Ok(());
                }
                Err(error) => {
                    self.ws = None;
                    self.sent_audio = false;
                    self.pending_audio.clear();
                    self.latest_partial = None;
                    self.emitted_finals.clear();

                    let retryable = error.is_retryable();
                    if retryable && attempt < MAX_CONNECT_ATTEMPTS {
                        let delay = Duration::from_millis(
                            CONNECT_RETRY_BASE_DELAY_MS * (1u64 << (attempt - 1)),
                        );
                        tracing::warn!(
                            provider = VOLCENGINE_DOUBAO_PROVIDER,
                            attempt,
                            phase = "connect",
                            sequence = self.sequence,
                            error = %error,
                            retry_delay_ms = delay.as_millis() as u64,
                            "Volcengine Doubao ASR connect failed (attempt {}/{}): {}",
                            attempt,
                            MAX_CONNECT_ATTEMPTS,
                            error
                        );
                        tokio::time::sleep(delay).await;
                        last_error = Some(error);
                    } else {
                        tracing::warn!(
                            provider = VOLCENGINE_DOUBAO_PROVIDER,
                            attempt,
                            phase = "connect",
                            sequence = self.sequence,
                            retryable,
                            error = %error,
                            "Volcengine Doubao ASR connection aborted"
                        );
                        return Err(error);
                    }
                }
            }
        }

        Err(last_error.unwrap_or_else(|| {
            AppError::Network("Volcengine Doubao ASR failed to connect".to_string())
        }))
    }

    async fn send_audio(&mut self, chunk: &[u8]) -> Result<(), AppError> {
        if self.ws.is_none() {
            return Err(AppError::Network("Speech connection is unavailable".into()));
        }
        self.pending_audio.extend_from_slice(chunk);
        while self.pending_audio.len() >= AUDIO_PACKET_BYTES {
            let Some(ws) = &mut self.ws else {
                return Err(AppError::Network("Speech connection is unavailable".into()));
            };
            self.sequence += 1;
            let frame = build_audio_request_frame(
                &self.pending_audio[..AUDIO_PACKET_BYTES],
                self.sequence,
            )?;
            ws.send(Message::Binary(frame))
                .await
                .map_err(|e| AppError::Network(e.to_string()))?;
            self.pending_audio.drain(..AUDIO_PACKET_BYTES);
            self.sent_audio = true;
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
                Some(Ok(Message::Binary(data))) => match parse_response_frame(&data)? {
                    ParsedFrame::Response {
                        event: Some(event), ..
                    } => {
                        match &event {
                            TranscriptEvent::Partial { text } => {
                                self.latest_partial = Some(text.clone());
                            }
                            TranscriptEvent::Final { text, .. } => {
                                self.latest_partial = None;
                                self.emitted_finals.insert(text.trim().to_string());
                            }
                            _ => {}
                        }
                        return Ok(Some(event));
                    }
                    ParsedFrame::Response { event: None, .. } | ParsedFrame::Ignored => continue,
                    ParsedFrame::Error { code, message } => {
                        tracing::warn!(
                            provider = VOLCENGINE_DOUBAO_PROVIDER,
                            attempt = self.last_connect_attempt,
                            phase = "recv",
                            sequence = self.sequence,
                            error_code = ?code,
                            "Volcengine Doubao ASR server reported an error"
                        );
                        return Ok(Some(TranscriptEvent::Error { message }));
                    }
                },
                Some(Ok(Message::Text(_))) => {
                    return Ok(Some(TranscriptEvent::Error {
                        message: "Unexpected text frame from Volcengine ASR".to_string(),
                    }));
                }
                Some(Ok(Message::Ping(payload))) => {
                    if let Some(ws) = self.ws.as_mut() {
                        if let Err(error) = ws.send(Message::Pong(payload)).await {
                            self.ws = None;
                            tracing::warn!(
                                provider = VOLCENGINE_DOUBAO_PROVIDER,
                                attempt = self.last_connect_attempt,
                                phase = "recv",
                                sequence = self.sequence,
                                error = %error,
                                "Volcengine Doubao ASR failed to send WebSocket pong"
                            );
                            return Err(AppError::Network(error.to_string()));
                        }
                    }
                }
                Some(Ok(Message::Pong(_))) | Some(Ok(Message::Frame(_))) => continue,
                Some(Ok(Message::Close(frame))) => {
                    self.ws = None;
                    let reason = frame
                        .map(|frame| {
                            format!(
                                "Volcengine Doubao ASR WebSocket closed unexpectedly ({}): {}",
                                frame.code, frame.reason
                            )
                        })
                        .unwrap_or_else(|| {
                            "Volcengine Doubao ASR WebSocket closed unexpectedly".to_string()
                        });
                    tracing::warn!(
                        provider = VOLCENGINE_DOUBAO_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "recv",
                        sequence = self.sequence,
                        error = %reason,
                        "Volcengine Doubao ASR WebSocket closed during receive"
                    );
                    return Err(AppError::Network(reason));
                }
                None => {
                    self.ws = None;
                    tracing::warn!(
                        provider = VOLCENGINE_DOUBAO_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "recv",
                        sequence = self.sequence,
                        "Volcengine Doubao ASR WebSocket stream ended unexpectedly"
                    );
                    return Err(AppError::Network(
                        "Volcengine Doubao ASR WebSocket stream ended unexpectedly".to_string(),
                    ));
                }
                Some(Err(error)) => {
                    self.ws = None;
                    tracing::warn!(
                        provider = VOLCENGINE_DOUBAO_PROVIDER,
                        attempt = self.last_connect_attempt,
                        phase = "recv",
                        sequence = self.sequence,
                        error = %error,
                        "Volcengine Doubao ASR WebSocket transport error"
                    );
                    return Err(AppError::Network(error.to_string()));
                }
            }
        }
    }

    async fn disconnect(&mut self) -> Result<Option<String>, AppError> {
        let Some(mut ws) = self.ws.take() else {
            return Ok(None);
        };
        let pending_audio = std::mem::take(&mut self.pending_audio);
        let sent_audio = std::mem::replace(&mut self.sent_audio, false);
        let mut collected_text = self.latest_partial.take();
        let emitted_finals = std::mem::take(&mut self.emitted_finals);

        if !sent_audio && pending_audio.is_empty() {
            let _ = tokio::time::timeout(
                Duration::from_millis(CLOSE_HANDSHAKE_TIMEOUT_MS),
                ws.close(None),
            )
            .await;
            tracing::info!(
                provider = VOLCENGINE_DOUBAO_PROVIDER,
                attempt = self.last_connect_attempt,
                phase = "disconnect",
                sequence = self.sequence,
                "Volcengine Doubao ASR disconnected"
            );
            return Ok(None);
        }

        self.sequence += 1;
        let final_sequence = -self.sequence.abs();
        let final_frame = build_audio_request_frame(&pending_audio, final_sequence)?;
        if let Err(error) = ws.send(Message::Binary(final_frame)).await {
            tracing::warn!(
                provider = VOLCENGINE_DOUBAO_PROVIDER,
                attempt = self.last_connect_attempt,
                phase = "disconnect",
                sequence = final_sequence,
                error = %error,
                "Volcengine Doubao ASR failed to send final audio frame"
            );
            if let Some(text) = collected_text {
                if !emitted_finals.contains(text.trim()) {
                    return Ok(Some(text));
                }
                return Ok(None);
            }
            if !emitted_finals.is_empty() {
                return Ok(None);
            }
            return Err(AppError::Network(error.to_string()));
        }

        let deadline = tokio::time::Instant::now() + self.disconnect_timeout;
        let mut terminal_received = false;
        let mut drain_error: Option<AppError> = None;

        while tokio::time::Instant::now() < deadline {
            let next = tokio::time::timeout_at(deadline, ws.next()).await;
            match next {
                Ok(Some(Ok(Message::Binary(data)))) => match parse_response_frame(&data) {
                    Ok(ParsedFrame::Response { event, is_last }) => {
                        match event {
                            Some(TranscriptEvent::Final { text, .. }) => {
                                collected_text = Some(text);
                            }
                            Some(TranscriptEvent::Partial { text }) => {
                                collected_text = Some(text);
                            }
                            _ => {}
                        }
                        if is_last {
                            terminal_received = true;
                            break;
                        }
                    }
                    Ok(ParsedFrame::Error { code, message }) => {
                        drain_error = Some(map_server_error(code, &message));
                        break;
                    }
                    Ok(ParsedFrame::Ignored) => {}
                    Err(error) => {
                        drain_error = Some(error);
                        break;
                    }
                },
                Ok(Some(Ok(Message::Ping(payload)))) => {
                    match tokio::time::timeout_at(deadline, ws.send(Message::Pong(payload))).await {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => {
                            drain_error = Some(AppError::Network(error.to_string()));
                            break;
                        }
                        Err(_) => {
                            drain_error = Some(AppError::Network(format!(
                                "Volcengine Doubao ASR final response timed out after {}s",
                                DISCONNECT_TIMEOUT_SECS
                            )));
                            break;
                        }
                    }
                }
                Ok(Some(Ok(Message::Pong(_)))) | Ok(Some(Ok(Message::Frame(_)))) => {}
                Ok(Some(Ok(Message::Text(_)))) => {
                    drain_error = Some(AppError::Config(
                        "Unexpected text frame from Volcengine ASR during disconnect".to_string(),
                    ));
                    break;
                }
                Ok(Some(Ok(Message::Close(frame)))) => {
                    let reason = frame
                        .map(|frame| {
                            format!(
                                "Volcengine Doubao ASR WebSocket closed before final response ({}): {}",
                                frame.code, frame.reason
                            )
                        })
                        .unwrap_or_else(|| {
                            "Volcengine Doubao ASR WebSocket closed before final response"
                                .to_string()
                        });
                    drain_error = Some(AppError::Network(reason));
                    break;
                }
                Ok(None) => {
                    drain_error = Some(AppError::Network(
                        "Volcengine Doubao ASR WebSocket stream ended before final response"
                            .to_string(),
                    ));
                    break;
                }
                Ok(Some(Err(error))) => {
                    drain_error = Some(AppError::Network(error.to_string()));
                    break;
                }
                Err(_) => {
                    drain_error = Some(AppError::Network(format!(
                        "Volcengine Doubao ASR final response timed out after {}s",
                        DISCONNECT_TIMEOUT_SECS
                    )));
                    break;
                }
            }
        }

        if !terminal_received && drain_error.is_none() {
            drain_error = Some(AppError::Network(format!(
                "Volcengine Doubao ASR final response timed out after {}s",
                DISCONNECT_TIMEOUT_SECS
            )));
        }

        let _ = tokio::time::timeout(
            Duration::from_millis(CLOSE_HANDSHAKE_TIMEOUT_MS),
            ws.close(None),
        )
        .await;

        if let Some(text) = collected_text {
            if let Some(error) = &drain_error {
                tracing::warn!(
                    provider = VOLCENGINE_DOUBAO_PROVIDER,
                    attempt = self.last_connect_attempt,
                    phase = "disconnect",
                    sequence = final_sequence,
                    error = %error,
                    "Volcengine Doubao ASR preserving collected transcript after late disconnect error"
                );
            } else {
                tracing::info!(
                    provider = VOLCENGINE_DOUBAO_PROVIDER,
                    attempt = self.last_connect_attempt,
                    phase = "disconnect",
                    sequence = final_sequence,
                    "Volcengine Doubao ASR disconnected"
                );
            }
            if emitted_finals.contains(text.trim()) {
                return Ok(None);
            }
            return Ok(Some(text));
        }

        if terminal_received {
            tracing::info!(
                provider = VOLCENGINE_DOUBAO_PROVIDER,
                attempt = self.last_connect_attempt,
                phase = "disconnect",
                sequence = final_sequence,
                "Volcengine Doubao ASR disconnected"
            );
            return Ok(None);
        }

        if !emitted_finals.is_empty() {
            if let Some(error) = &drain_error {
                tracing::warn!(
                    provider = VOLCENGINE_DOUBAO_PROVIDER,
                    attempt = self.last_connect_attempt,
                    phase = "disconnect",
                    sequence = final_sequence,
                    error = %error,
                    "Volcengine Doubao ASR disconnected with late error after final transcript was already emitted"
                );
            }
            return Ok(None);
        }

        let error = drain_error.unwrap_or_else(|| {
            AppError::Network(
                "Volcengine Doubao ASR disconnected before final response".to_string(),
            )
        });
        tracing::warn!(
            provider = VOLCENGINE_DOUBAO_PROVIDER,
            attempt = self.last_connect_attempt,
            phase = "disconnect",
            sequence = final_sequence,
            error = %error,
            "Volcengine Doubao ASR disconnect failed without transcript"
        );
        Err(error)
    }

    fn name(&self) -> &str {
        "Volcengine Doubao Realtime ASR"
    }
}

#[cfg(test)]
fn build_test_server_response_frame(sequence: i32, payload: &[u8]) -> Vec<u8> {
    let mut frame = Vec::with_capacity(12 + payload.len());
    frame.extend_from_slice(&header(
        FULL_SERVER_RESPONSE,
        if sequence < 0 { 0x03 } else { POS_SEQUENCE },
        JSON_SERIALIZATION,
        GZIP_COMPRESSION,
    ));
    frame.extend_from_slice(&sequence.to_be_bytes());
    frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    frame.extend_from_slice(payload);
    frame
}

#[cfg(test)]
mod tests {
    use crate::stt::{SttConfig, TranscriptEvent};
    use futures_util::{SinkExt, StreamExt};
    use tokio::net::TcpListener;
    use tokio_tungstenite::accept_async;

    use super::*;

    #[test]
    fn unrelated_message_types_do_not_publish_transcripts() {
        let payload = gzip_payload(br#"{"result":{"text":"synthetic unrelated text"}}"#).unwrap();
        for message_type in 0u8..=15 {
            if matches!(message_type, FULL_SERVER_RESPONSE | ERROR_RESPONSE) {
                continue;
            }
            let mut frame = build_test_server_response_frame(-1, &payload);
            frame[1] = (message_type << 4) | NEG_WITH_SEQUENCE;
            assert!(
                matches!(parse_response_frame(&frame).unwrap(), ParsedFrame::Ignored),
                "unexpected transcript from message type {message_type}"
            );
        }
    }

    #[test]
    fn unsupported_compression_cannot_be_parsed_as_plain_json() {
        let payload = br#"{"result":{"text":"synthetic transcript"}}"#;
        let mut frame = vec![
            0x11,
            FULL_SERVER_RESPONSE << 4,
            (JSON_SERIALIZATION << 4) | 0x02,
            0,
        ];
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(payload);
        assert!(parse_response_frame(&frame).is_err());
    }

    #[test]
    fn unsupported_protocol_version_is_rejected_before_transcript_parsing() {
        let payload = gzip_payload(br#"{"result":{"text":"synthetic transcript"}}"#).unwrap();
        let mut frame = build_test_server_response_frame(-1, &payload);
        frame[0] = 0x21;
        assert!(parse_response_frame(&frame).is_err());
    }

    #[test]
    fn compressed_response_cannot_expand_past_response_budget() {
        let compressed = gzip_payload(&vec![b' '; 1_048_577]).unwrap();
        assert!(compressed.len() < 4096);
        assert!(ungzip_payload(&compressed).is_err());
    }

    #[test]
    fn response_at_budget_remains_readable() {
        let original = vec![b' '; 1_048_576];
        let compressed = gzip_payload(&original).unwrap();
        assert_eq!(ungzip_payload(&compressed).unwrap(), original);
    }

    #[test]
    fn uncompressed_response_is_rejected_before_copying_oversized_payload() {
        let payload = vec![b' '; 1_048_577];
        let mut frame = vec![0x11, FULL_SERVER_RESPONSE << 4, JSON_SERIALIZATION << 4, 0];
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(&payload);
        let error = parse_response_frame(&frame).unwrap_err();
        assert!(error.to_string().contains("response limit"));
    }

    fn test_config(language: Option<&str>) -> SttConfig {
        SttConfig {
            api_key: "test-key".to_string(),
            language: language.map(str::to_string),
            smart_format: true,
            sample_rate: 16000,
            resource_id: None,
            operation_id: None,
            managed_audio: None,
            provider_region: None,
        }
    }

    #[test]
    fn resolves_default_and_custom_resource_id() {
        let mut config = test_config(None);
        assert_eq!(resolve_resource_id(&config), "volc.seedasr.sauc.duration");

        config.resource_id = Some(" volc.bigasr.sauc.duration ".to_string());
        assert_eq!(resolve_resource_id(&config), "volc.bigasr.sauc.duration");
    }

    #[test]
    fn builds_full_client_request_with_sequence_and_gzipped_json_payload() {
        let frame = build_full_client_request_frame(&test_config(Some("zh")), 1).unwrap();

        assert_eq!(frame[0], 0x11);
        assert_eq!(frame[1], 0x11);
        assert_eq!(frame[2], 0x11);
        assert_eq!(frame[3], 0x00);
        assert_eq!(i32::from_be_bytes(frame[4..8].try_into().unwrap()), 1);

        let payload_size = u32::from_be_bytes(frame[8..12].try_into().unwrap()) as usize;
        let payload = ungzip_payload(&frame[12..12 + payload_size]).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&payload).unwrap();

        assert_eq!(value["audio"]["format"], "pcm");
        assert_eq!(value["audio"]["rate"], 16000);
        assert_eq!(value["audio"]["bits"], 16);
        assert_eq!(value["audio"]["channel"], 1);
        assert_eq!(value["audio"]["language"], "zh-CN");
        assert_eq!(value["request"]["model_name"], "bigmodel");
        assert_eq!(value["request"]["enable_itn"], true);
        assert_eq!(value["request"]["enable_punc"], true);
        assert_eq!(value["request"]["show_utterances"], true);
    }

    #[test]
    fn builds_final_audio_frame_with_negative_sequence() {
        let frame = build_audio_request_frame(b"\x01\x02", -2).unwrap();

        assert_eq!(frame[0], 0x11);
        assert_eq!(frame[1], 0x23);
        assert_eq!(frame[2], 0x01);
        assert_eq!(frame[3], 0x00);
        assert_eq!(i32::from_be_bytes(frame[4..8].try_into().unwrap()), -2);

        let payload_size = u32::from_be_bytes(frame[8..12].try_into().unwrap()) as usize;
        assert_eq!(
            ungzip_payload(&frame[12..12 + payload_size]).unwrap(),
            b"\x01\x02"
        );
    }

    fn build_test_error_response_frame(code: i32, payload: &[u8]) -> Vec<u8> {
        let mut frame = Vec::with_capacity(12 + payload.len());
        frame.extend_from_slice(&header(
            ERROR_RESPONSE,
            0x00,
            JSON_SERIALIZATION,
            GZIP_COMPRESSION,
        ));
        frame.extend_from_slice(&code.to_be_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(payload);
        frame
    }

    #[test]
    fn parses_error_response_code_and_message_payload() {
        let payload = gzip_payload(
            serde_json::json!({
                "message": "invalid resource"
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        let frame = build_test_error_response_frame(400, &payload);

        let parsed = parse_response_frame(&frame).unwrap();

        match parsed {
            ParsedFrame::Error { code, message } => {
                assert_eq!(code, Some(400));
                assert_eq!(message, "invalid resource");
                let err = map_server_error(code, &message);
                assert!(matches!(err, AppError::Api { status: 400, .. }));
                assert!(!err.is_retryable());
            }
            other => panic!("expected error response, got {other:?}"),
        }
    }

    #[test]
    fn parses_final_response_without_sequence_flag() {
        let payload = gzip_payload(
            serde_json::json!({
                "result": { "text": "hello world" }
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        let mut frame = Vec::with_capacity(8 + payload.len());
        frame.extend_from_slice(&header(
            FULL_SERVER_RESPONSE,
            0x02,
            JSON_SERIALIZATION,
            GZIP_COMPRESSION,
        ));
        frame.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        frame.extend_from_slice(&payload);

        let parsed = parse_response_frame(&frame).unwrap();

        match parsed {
            ParsedFrame::Response {
                event: Some(TranscriptEvent::Final { text, confidence }),
                is_last: true,
            } => {
                assert_eq!(text, "hello world");
                assert_eq!(confidence, 1.0);
            }
            other => panic!("expected final transcript, got {other:?}"),
        }
    }

    #[test]
    fn parses_final_server_response_text() {
        let payload = gzip_payload(
            serde_json::json!({
                "result": {
                    "text": "hello world",
                    "utterances": [
                        {"text": "hello world", "definite": true}
                    ]
                }
            })
            .to_string()
            .as_bytes(),
        )
        .unwrap();
        let frame = build_test_server_response_frame(-3, &payload);

        let parsed = parse_response_frame(&frame).unwrap();

        match parsed {
            ParsedFrame::Response {
                event: Some(TranscriptEvent::Final { text, confidence }),
                is_last: true,
            } => {
                assert_eq!(text, "hello world");
                assert_eq!(confidence, 1.0);
            }
            other => panic!("expected final transcript, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn short_recording_with_empty_terminal_completes_without_waiting_for_close() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut socket = accept_async(stream).await.unwrap();
            let _ = socket.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            socket
                .send(Message::Binary(build_test_server_response_frame(
                    1, &initial,
                )))
                .await
                .unwrap();
            let Message::Binary(frame) = socket.next().await.unwrap().unwrap() else {
                panic!("expected final audio");
            };
            assert_ne!(frame[1] & NEG_SEQUENCE, 0);
            let length = u32::from_be_bytes(frame[8..12].try_into().unwrap()) as usize;
            assert_eq!(
                ungzip_payload(&frame[12..12 + length]).unwrap(),
                vec![1; 640]
            );
            socket
                .send(Message::Binary(build_test_server_response_frame(
                    -2, &initial,
                )))
                .await
                .unwrap();
            let _ = socket.next().await;
        });
        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        provider.send_audio(&vec![1; 640]).await.unwrap();
        let result = tokio::time::timeout(std::time::Duration::from_secs(2), provider.disconnect())
            .await
            .expect("empty terminal must finish without waiting for server close")
            .unwrap();
        assert!(result.is_none());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn audio_is_batched_and_short_tail_is_sent_in_the_final_packet() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let expected_audio = vec![7u8; 7_040];
        let server_audio = expected_audio.clone();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut socket = accept_async(stream).await.unwrap();
            socket.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            socket
                .send(Message::Binary(build_test_server_response_frame(
                    1, &initial,
                )))
                .await
                .unwrap();
            let mut received = Vec::new();
            let mut lengths = Vec::new();
            loop {
                let Message::Binary(frame) = socket.next().await.unwrap().unwrap() else {
                    panic!("expected audio frame");
                };
                let length = u32::from_be_bytes(frame[8..12].try_into().unwrap()) as usize;
                let audio = ungzip_payload(&frame[12..12 + length]).unwrap();
                lengths.push(audio.len());
                received.extend_from_slice(&audio);
                if frame[1] & NEG_SEQUENCE != 0 {
                    break;
                }
            }
            let result = gzip_payload(br#"{"result":{"text":"synthetic final"}}"#).unwrap();
            socket
                .send(Message::Binary(build_test_server_response_frame(
                    -3, &result,
                )))
                .await
                .unwrap();
            assert_eq!(received, server_audio);
            assert_eq!(lengths, vec![6_400, 640]);
        });
        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        for chunk in expected_audio.chunks(640) {
            provider.send_audio(chunk).await.unwrap();
        }
        assert_eq!(
            provider.disconnect().await.unwrap().as_deref(),
            Some("synthetic final")
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn disconnect_preserves_partial_consumed_before_empty_final_response() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut socket = accept_async(stream).await.unwrap();
            socket.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            socket
                .send(Message::Binary(build_test_server_response_frame(
                    1, &initial,
                )))
                .await
                .unwrap();
            socket.next().await.unwrap().unwrap();
            let partial =
                gzip_payload(br#"{"result":{"text":"synthetic spoken sentence"}}"#).unwrap();
            socket
                .send(Message::Binary(build_test_server_response_frame(
                    2, &partial,
                )))
                .await
                .unwrap();
            socket.next().await.unwrap().unwrap();
            socket
                .send(Message::Binary(build_test_server_response_frame(
                    -3, &initial,
                )))
                .await
                .unwrap();
            socket.close(None).await.unwrap();
        });
        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        provider
            .send_audio(&vec![0; AUDIO_PACKET_BYTES])
            .await
            .unwrap();
        assert!(matches!(
            provider.recv_transcript().await.unwrap(),
            Some(TranscriptEvent::Partial { text }) if text == "synthetic spoken sentence"
        ));
        let result = provider.disconnect().await.unwrap();
        server.await.unwrap();
        assert_eq!(result.as_deref(), Some("synthetic spoken sentence"));
    }

    #[tokio::test]
    async fn connect_fails_when_initial_server_response_is_error() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();

            let payload = gzip_payload(
                serde_json::json!({
                    "message": "invalid resource"
                })
                .to_string()
                .as_bytes(),
            )
            .unwrap();
            let frame = build_test_error_response_frame(400, &payload);
            ws.send(Message::Binary(frame)).await.unwrap();
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{}", addr));
        let err = provider.connect(&test_config(None)).await.unwrap_err();

        assert!(err.to_string().contains("invalid resource"));
        server.await.unwrap();
    }

    #[test]
    fn maps_websocket_unauthorized_to_actionable_auth_error() {
        let response = http::Response::builder().status(401).body(None).unwrap();

        let error = map_connect_error(WsError::Http(response));

        match error {
            AppError::Auth(message) => {
                assert!(message.contains("Volcengine Speech API key"));
                assert!(message.contains("Ark LLM keys"));
            }
            other => panic!("expected auth error, got {other}"),
        }
    }

    #[test]
    fn handshake_errors_preserve_status_without_echoing_private_response_body() {
        for status in [400, 429, 500, 503] {
            let response = http::Response::builder()
                .status(status)
                .body(Some(b"synthetic-api-key private spoken words".to_vec()))
                .unwrap();
            let error = map_connect_error(WsError::Http(response));
            assert!(!error.to_string().contains("synthetic-api-key"));
            assert!(!error.to_string().contains("private spoken words"));
            assert_eq!(error.is_retryable(), status >= 500);
            match error {
                AppError::Api {
                    status: actual,
                    body,
                } => {
                    assert_eq!(actual, status);
                    assert!(body.is_empty());
                }
                other => panic!("expected API status, got {other}"),
            }
        }
    }

    #[tokio::test]
    async fn retry_logs_exclude_http_handshake_response_body() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tracing::instrument::WithSubscriber;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let private_body = "synthetic-api-key private spoken words";
        let server = tokio::spawn(async move {
            for _attempt in 0..3 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                while !request.ends_with(b"\r\n\r\n") {
                    let mut byte = [0u8; 1];
                    socket.read_exact(&mut byte).await.unwrap();
                    request.push(byte[0]);
                }
                let response = format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    private_body.len(),
                    private_body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
            }
        });
        let logs = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let writer = logs.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || TestLogWriter(writer.clone()))
            .finish();
        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        let error = provider
            .connect(&test_config(None))
            .with_subscriber(subscriber)
            .await
            .unwrap_err();
        server.await.unwrap();
        let text = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
        assert_eq!(text.matches("connect failed").count(), 2);
        assert!(text.contains("503"));
        assert!(!text.contains(private_body));
        assert!(!text.contains("synthetic-api-key"));
        assert!(!error.to_string().contains(private_body));
    }

    struct TestLogWriter(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl Write for TestLogWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn build_request_derives_host_header_from_url_authority() {
        let default_provider = VolcengineDoubaoProvider::new();
        let req = default_provider.build_request(&test_config(None)).unwrap();
        assert_eq!(
            req.headers().get("Host").unwrap().to_str().unwrap(),
            "openspeech.bytedance.com"
        );

        let custom_provider =
            VolcengineDoubaoProvider::with_url("ws://127.0.0.1:4242/custom".to_string());
        let custom_req = custom_provider.build_request(&test_config(None)).unwrap();
        assert_eq!(
            custom_req.headers().get("Host").unwrap().to_str().unwrap(),
            "127.0.0.1:4242"
        );
    }

    #[tokio::test]
    async fn connect_sends_dynamic_host_header_over_wire() {
        use tokio::io::AsyncReadExt;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let expected_host = address.to_string();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = Vec::new();
            let mut byte = [0u8; 1];
            while !buf.ends_with(b"\r\n\r\n") {
                stream.read_exact(&mut byte).await.unwrap();
                buf.push(byte[0]);
            }
            let headers = String::from_utf8_lossy(&buf).to_string();
            assert!(
                headers.contains(&format!("host: {expected_host}\r\n"))
                    || headers.contains(&format!("Host: {expected_host}\r\n")),
                "expected dynamic Host header {expected_host}, got:\n{headers}"
            );
            assert!(!headers.contains("openspeech.bytedance.com"));
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        let _ = provider.connect(&test_config(None)).await;
        server.await.unwrap();
    }

    #[test]
    fn classifies_numeric_error_code_and_body_code_accurately() {
        // Header error_code 401 -> Auth (non-retryable)
        let payload = gzip_payload(br#"{"message":"unauthorized token"}"#).unwrap();
        let frame = build_test_error_response_frame(401, &payload);
        let ParsedFrame::Error { code, message } = parse_response_frame(&frame).unwrap() else {
            panic!("expected error frame");
        };
        let err = map_server_error(code, &message);
        assert!(matches!(err, AppError::Auth(_)));
        assert!(!err.is_retryable());

        // JSON body code 45000292 -> Quota (non-retryable)
        let quota_payload =
            gzip_payload(br#"{"code":45000292,"message":"concurrency quota exceeded"}"#).unwrap();
        let quota_frame = build_test_server_response_frame(1, &quota_payload);
        let ParsedFrame::Error { code, message } = parse_response_frame(&quota_frame).unwrap()
        else {
            panic!("expected error frame");
        };
        assert_eq!(code, Some(45000292));
        let err = map_server_error(code, &message);
        assert!(matches!(err, AppError::Quota(_)));
        assert!(!err.is_retryable());

        // JSON body code 55000031 -> 503 Api (retryable)
        let busy_payload = gzip_payload(br#"{"code":55000031,"message":"server busy"}"#).unwrap();
        let busy_frame = build_test_server_response_frame(1, &busy_payload);
        let ParsedFrame::Error { code, message } = parse_response_frame(&busy_frame).unwrap()
        else {
            panic!("expected error frame");
        };
        assert_eq!(code, Some(55000031));
        let err = map_server_error(code, &message);
        assert!(matches!(err, AppError::Api { status: 503, .. }));
        assert!(err.is_retryable());

        // Header error_code 500 -> 500 Api (retryable)
        let err500_frame = build_test_error_response_frame(500, &[]);
        let ParsedFrame::Error { code, message } = parse_response_frame(&err500_frame).unwrap()
        else {
            panic!("expected error frame");
        };
        assert_eq!(code, Some(500));
        let err = map_server_error(code, &message);
        assert!(matches!(err, AppError::Api { status: 500, .. }));
        assert!(err.is_retryable());

        // JSON body code 45000001 -> 400 Api (non-retryable)
        let bad_req_payload =
            gzip_payload(br#"{"code":45000001,"message":"invalid parameter"}"#).unwrap();
        let bad_req_frame = build_test_server_response_frame(1, &bad_req_payload);
        let ParsedFrame::Error { code, message } = parse_response_frame(&bad_req_frame).unwrap()
        else {
            panic!("expected error frame");
        };
        assert_eq!(code, Some(45000001));
        let err = map_server_error(code, &message);
        assert!(matches!(err, AppError::Api { status: 400, .. }));
        assert!(!err.is_retryable());
    }

    #[tokio::test]
    async fn connect_retries_retryable_initial_response_failures_and_succeeds() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            // Attempt 1: close before initial response (Network -> retryable)
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let _ = ws.close(None).await;

            // Attempt 2: 503 / 55000031 server busy error frame (Api 503 -> retryable)
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let busy = gzip_payload(br#"{"code":55000031,"message":"server overloaded"}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(1, &busy)))
                .await
                .unwrap();

            // Attempt 3: valid initial response
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();
            let _ = ws.next().await;
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        assert_eq!(provider.last_connect_attempt, 3);
        provider.disconnect().await.unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn connect_does_not_retry_non_retryable_initial_server_errors() {
        for (error_code, expect_auth) in [(401, true), (429, false)] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                let mut ws = accept_async(stream).await.unwrap();
                let _ = ws.next().await.unwrap().unwrap();
                let payload = gzip_payload(br#"{"message":"rejected"}"#).unwrap();
                ws.send(Message::Binary(build_test_error_response_frame(
                    error_code, &payload,
                )))
                .await
                .unwrap();
            });

            let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
            let err = provider.connect(&test_config(None)).await.unwrap_err();
            assert_eq!(provider.last_connect_attempt, 1);
            assert!(!err.is_retryable());
            if expect_auth {
                assert!(matches!(err, AppError::Auth(_)));
            } else {
                assert!(matches!(err, AppError::Quota(_)));
            }
            server.await.unwrap();
        }
    }

    #[tokio::test]
    async fn read_initial_response_loops_over_ping_pong_and_ignored_frames() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();

            // Send Ping and expect Pong back
            ws.send(Message::Ping(b"ping-payload".to_vec()))
                .await
                .unwrap();
            let pong = ws.next().await.unwrap().unwrap();
            assert_eq!(pong, Message::Pong(b"ping-payload".to_vec()));

            // Send Pong and an ignored binary frame (unrelated message type 0x3)
            ws.send(Message::Pong(b"unsolicited".to_vec()))
                .await
                .unwrap();
            let ignored_payload = gzip_payload(br#"{"ignored":true}"#).unwrap();
            let mut ignored_frame = build_test_server_response_frame(1, &ignored_payload);
            ignored_frame[1] = (0x3 << 4) | POS_SEQUENCE;
            ws.send(Message::Binary(ignored_frame)).await.unwrap();

            // Finally send real initial response
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();
            let _ = ws.next().await;
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        provider.disconnect().await.unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn read_initial_response_enforces_single_overall_deadline_across_control_frames() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            for _ in 0..MAX_CONNECT_ATTEMPTS {
                let (stream, _) = listener.accept().await.unwrap();
                let mut ws = accept_async(stream).await.unwrap();
                let _ = ws.next().await;
                for _ in 0..10 {
                    if ws.send(Message::Pong(b"keepalive".to_vec())).await.is_err() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(30)).await;
                }
            }
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"))
            .with_timeouts(Duration::from_millis(120), Duration::from_secs(2));
        let err = provider.connect(&test_config(None)).await.unwrap_err();
        assert!(matches!(err, AppError::Network(_)));
        assert!(err.to_string().contains("timed out"));
        assert_eq!(provider.last_connect_attempt, MAX_CONNECT_ATTEMPTS);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn recv_transcript_clears_ws_and_errors_on_unexpected_close() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();

            let partial = gzip_payload(br#"{"result":{"text":"hello"}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                2, &partial,
            )))
            .await
            .unwrap();
            ws.close(None).await.unwrap();
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();

        assert!(matches!(
            provider.recv_transcript().await.unwrap(),
            Some(TranscriptEvent::Partial { text }) if text == "hello"
        ));

        let err = provider.recv_transcript().await.unwrap_err();
        assert!(matches!(err, AppError::Network(_)));
        // Connection was cleared; subsequent calls return Ok(None) without busy-spinning.
        assert!(provider.recv_transcript().await.unwrap().is_none());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn recv_transcript_clears_ws_and_errors_on_abrupt_drop() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();
            drop(ws);
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();

        let err = provider.recv_transcript().await.unwrap_err();
        assert!(matches!(err, AppError::Network(_)));
        assert!(provider.recv_transcript().await.unwrap().is_none());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn disconnect_fails_when_connection_drops_before_neg_sequence_without_transcript() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();
            // Receive final audio frame then close without sending NEG_SEQUENCE
            let _ = ws.next().await.unwrap().unwrap();
            ws.close(None).await.unwrap();
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        provider.send_audio(&vec![1; 640]).await.unwrap();

        let err = provider.disconnect().await.unwrap_err();
        assert!(matches!(err, AppError::Network(_)));
        // self.ws was taken upfront; second disconnect is a clean no-op
        assert!(provider.disconnect().await.unwrap().is_none());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn disconnect_fails_when_neg_sequence_times_out_without_transcript() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();
            // Receive final audio frame and stay silent
            let _ = ws.next().await.unwrap().unwrap();
            tokio::time::sleep(Duration::from_millis(300)).await;
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"))
            .with_timeouts(Duration::from_secs(2), Duration::from_millis(120));
        provider.connect(&test_config(None)).await.unwrap();
        provider.send_audio(&vec![1; 640]).await.unwrap();

        let err = provider.disconnect().await.unwrap_err();
        assert!(matches!(err, AppError::Network(_)));
        assert!(err.to_string().contains("timed out"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn disconnect_preserves_partial_text_when_late_error_or_drop_hits() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let partial = gzip_payload(br#"{"result":{"text":"preserved partial"}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                2, &partial,
            )))
            .await
            .unwrap();
            // Late server error before NEG_SEQUENCE
            let err_payload = gzip_payload(br#"{"code":55000031,"message":"late busy"}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                3,
                &err_payload,
            )))
            .await
            .unwrap();
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        provider.send_audio(&vec![1; 640]).await.unwrap();

        let result = provider.disconnect().await.unwrap();
        assert_eq!(result.as_deref(), Some("preserved partial"));
        server.await.unwrap();
    }

    #[tokio::test]
    async fn disconnect_deduplicates_final_text_already_emitted_via_recv_transcript() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();

        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();

            // Receive first audio packet and emit Final
            let _ = ws.next().await.unwrap().unwrap();
            let final_payload = gzip_payload(br#"{"result":{"text":"already emitted"}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                -2,
                &final_payload,
            )))
            .await
            .unwrap();

            // Receive disconnect final audio frame and repeat same Final text
            let _ = ws.next().await.unwrap().unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                -3,
                &final_payload,
            )))
            .await
            .unwrap();
            let _ = ws.next().await;
        });

        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        provider.connect(&test_config(None)).await.unwrap();
        provider
            .send_audio(&vec![0; AUDIO_PACKET_BYTES])
            .await
            .unwrap();

        assert!(matches!(
            provider.recv_transcript().await.unwrap(),
            Some(TranscriptEvent::Final { text, .. }) if text == "already emitted"
        ));

        let result = provider.disconnect().await.unwrap();
        assert!(result.is_none());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn structured_tracing_emits_required_fields_without_leaking_api_key() {
        use tracing::instrument::WithSubscriber;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let secret_key = "super-secret-volc-key-98765";

        let server = tokio::spawn(async move {
            // Attempt 1: close before initial response to trigger retry log
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let _ = ws.close(None).await;

            // Attempt 2: succeed then complete disconnect
            let (stream, _) = listener.accept().await.unwrap();
            let mut ws = accept_async(stream).await.unwrap();
            let _ = ws.next().await.unwrap().unwrap();
            let initial = gzip_payload(br#"{"result":{"text":""}}"#).unwrap();
            ws.send(Message::Binary(build_test_server_response_frame(
                1, &initial,
            )))
            .await
            .unwrap();
            let _ = ws.next().await;
        });

        let logs = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let writer = logs.clone();
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_max_level(tracing::Level::INFO)
            .with_writer(move || TestLogWriter(writer.clone()))
            .finish();

        let mut config = test_config(None);
        config.api_key = secret_key.to_string();
        let mut provider = VolcengineDoubaoProvider::with_url(format!("ws://{address}"));
        async {
            provider.connect(&config).await.unwrap();
            provider.disconnect().await.unwrap();
        }
        .with_subscriber(subscriber)
        .await;
        server.await.unwrap();

        let text = String::from_utf8(logs.lock().unwrap().clone()).unwrap();
        assert!(text.contains("provider=\"volcengine-doubao\""));
        assert!(text.contains("attempt="));
        assert!(text.contains("phase=\"connect\""));
        assert!(text.contains("phase=\"disconnect\""));
        assert!(text.contains("sequence="));
        assert!(!text.contains(secret_key));
    }
}
