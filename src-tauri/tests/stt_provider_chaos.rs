//! Cross-provider STT chaos & contract test harness (Issue #8).
//!
//! Exercises all 6 network STT providers (`deepgram`, `assemblyai`,
//! `aliyun-qwen3-asr`, `volcengine-doubao`, `whisper-compat`, `cloud`) against
//! local `TcpListener` fault-injection servers while capturing structured
//! `tracing` events via a test-only `JsonTracingLayer`.

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use flate2::{read::GzDecoder, write::GzEncoder, Compression};
use futures_util::{SinkExt, StreamExt};
use opentypeless_lib::error::AppError;
use opentypeless_lib::retry_audio::{RetryAudio, RetryProviderKind};
use opentypeless_lib::stt::aliyun_qwen3_asr::AliyunQwen3AsrProvider;
use opentypeless_lib::stt::assemblyai::AssemblyAiProvider;
use opentypeless_lib::stt::cloud::CloudSttProvider;
use opentypeless_lib::stt::deepgram::DeepgramProvider;
use opentypeless_lib::stt::managed_audio::{encode_pcm_to_ogg_opus, ManagedAudioEncodingConfig};
use opentypeless_lib::stt::volcengine::VolcengineDoubaoProvider;
use opentypeless_lib::stt::whisper_compat::{WhisperCompatConfig, WhisperCompatProvider};
use opentypeless_lib::stt::{SttConfig, SttProvider, TranscriptEvent};
use serde_json::{json, Map, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::handshake::server::{
    Request as WsRequest, Response as WsResponse,
};
use tokio_tungstenite::tungstenite::Message;
use tracing::field::{Field, Visit};
use tracing::instrument::WithSubscriber;
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::{Layer, Registry};

// ============================================================================
// 1. Test-Only JSON Tracing Capture Layer (no extra Cargo dependencies)
// ============================================================================

#[derive(Default)]
struct JsonFieldVisitor {
    message: Option<String>,
    fields: Map<String, Value>,
}

impl Visit for JsonFieldVisitor {
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.fields.insert(field.name().to_string(), json!(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.fields.insert(field.name().to_string(), json!(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields.insert(field.name().to_string(), json!(value));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.fields.insert(field.name().to_string(), json!(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        } else {
            self.fields.insert(field.name().to_string(), json!(value));
        }
    }

    fn record_error(&mut self, field: &Field, value: &(dyn std::error::Error + 'static)) {
        self.fields
            .insert(field.name().to_string(), json!(value.to_string()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        let rendered = format!("{value:?}");
        if field.name() == "message" {
            self.message = Some(rendered);
        } else {
            self.fields
                .insert(field.name().to_string(), json!(rendered));
        }
    }
}

#[derive(Clone, Default)]
struct JsonTracingLayer {
    events: Arc<Mutex<Vec<Value>>>,
}

impl JsonTracingLayer {
    fn new() -> Self {
        Self::default()
    }

    fn subscriber(&self) -> impl Subscriber + Send + Sync {
        Registry::default().with(self.clone())
    }

    fn events(&self) -> Vec<Value> {
        self.events.lock().unwrap().clone()
    }
}

impl<S: Subscriber> Layer<S> for JsonTracingLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let mut visitor = JsonFieldVisitor::default();
        event.record(&mut visitor);
        let metadata = event.metadata();
        let record = json!({
            "level": metadata.level().as_str(),
            "target": metadata.target(),
            "message": visitor.message.unwrap_or_default(),
            "fields": Value::Object(visitor.fields),
        });
        self.events.lock().unwrap().push(record);
    }
}

fn assert_no_secret_leakage(events: &[Value], secrets: &[&str]) {
    let forbidden_prefixes = ["Bearer ", "Token "];
    for event in events {
        let serialized = event.to_string();
        for secret in secrets {
            assert!(
                !serialized.contains(secret),
                "tracing event leaked forbidden secret {secret:?}: {serialized}"
            );
        }
        for prefix in forbidden_prefixes {
            assert!(
                !serialized.contains(prefix),
                "tracing event leaked auth header prefix {prefix:?}: {serialized}"
            );
        }
    }
}

fn assert_error_no_secret_leakage(error: &AppError, secrets: &[&str]) {
    let display = error.to_string();
    let debug = format!("{error:?}");
    for secret in secrets {
        assert!(
            !display.contains(secret) && !debug.contains(secret),
            "AppError leaked secret {secret:?}: display={display:?}, debug={debug:?}"
        );
    }
    for prefix in ["Bearer ", "Token "] {
        assert!(
            !display.contains(prefix) && !debug.contains(prefix),
            "AppError leaked auth prefix {prefix:?}: display={display:?}"
        );
    }
}

fn provider_events<'a>(events: &'a [Value], provider: &str) -> Vec<&'a Value> {
    events
        .iter()
        .filter(|e| e["fields"]["provider"].as_str() == Some(provider))
        .collect()
}

fn recorded_attempts(events: &[&Value]) -> Vec<u64> {
    events
        .iter()
        .filter_map(|e| e["fields"]["attempt"].as_u64())
        .collect()
}

#[test]
fn json_tracing_layer_works_with_sync_with_default() {
    let layer = JsonTracingLayer::new();
    let secret = "sk-sync-layer-secret-999";
    tracing::subscriber::with_default(layer.subscriber(), || {
        tracing::info!(
            provider = "deepgram",
            attempt = 1u32,
            phase = "connect",
            "synthetic sync event"
        );
    });
    let events = layer.events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["level"], "INFO");
    assert_eq!(events[0]["message"], "synthetic sync event");
    assert_eq!(events[0]["fields"]["provider"], "deepgram");
    assert_eq!(events[0]["fields"]["attempt"], 1);
    assert_eq!(events[0]["fields"]["phase"], "connect");
    assert_no_secret_leakage(&events, &[secret]);
}

// ============================================================================
// 2. Local TcpListener ChaosHttpServer
// ============================================================================

#[derive(Debug, Clone)]
struct CapturedHttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

enum HttpChaosAction {
    Respond {
        status: u16,
        reason: &'static str,
        headers: Vec<(String, String)>,
        body: Vec<u8>,
        delay: Option<Duration>,
    },
    DropImmediately,
    ResetAfterHeaders {
        status: u16,
        content_length: usize,
    },
    StalledBody {
        status: u16,
        content_length: usize,
        partial_body: Vec<u8>,
        hold_for: Duration,
    },
}

impl HttpChaosAction {
    fn json(status: u16, reason: &'static str, body: Value) -> Self {
        Self::Respond {
            status,
            reason,
            headers: vec![("Content-Type".into(), "application/json".into())],
            body: body.to_string().into_bytes(),
            delay: None,
        }
    }
}

struct ChaosHttpServer {
    addr: SocketAddr,
    requests: Arc<Mutex<Vec<CapturedHttpRequest>>>,
    handle: JoinHandle<()>,
}

impl ChaosHttpServer {
    async fn start(actions: Vec<HttpChaosAction>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&requests);
        let mut queue = VecDeque::from(actions);

        let handle = tokio::spawn(async move {
            while let Some(action) = queue.pop_front() {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                match action {
                    HttpChaosAction::DropImmediately => {
                        drop(socket);
                    }
                    HttpChaosAction::Respond {
                        status,
                        reason,
                        headers,
                        body,
                        delay,
                    } => {
                        if let Some(req) = read_http_request(&mut socket).await {
                            captured.lock().unwrap().push(req);
                        }
                        if let Some(d) = delay {
                            tokio::time::sleep(d).await;
                        }
                        let mut head = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
                            body.len()
                        );
                        for (k, v) in headers {
                            head.push_str(&format!("{k}: {v}\r\n"));
                        }
                        head.push_str("\r\n");
                        let _ = socket.write_all(head.as_bytes()).await;
                        let _ = socket.write_all(&body).await;
                        let _ = socket.shutdown().await;
                    }
                    HttpChaosAction::ResetAfterHeaders {
                        status,
                        content_length,
                    } => {
                        if let Some(req) = read_http_request(&mut socket).await {
                            captured.lock().unwrap().push(req);
                        }
                        let head = format!(
                            "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {content_length}\r\nConnection: close\r\n\r\n"
                        );
                        let _ = socket.write_all(head.as_bytes()).await;
                        let _ = socket.flush().await;
                        // Abruptly close without sending body bytes.
                        drop(socket);
                    }
                    HttpChaosAction::StalledBody {
                        status,
                        content_length,
                        partial_body,
                        hold_for,
                    } => {
                        if let Some(req) = read_http_request(&mut socket).await {
                            captured.lock().unwrap().push(req);
                        }
                        let head = format!(
                            "HTTP/1.1 {status} OK\r\nContent-Type: application/json\r\nContent-Length: {content_length}\r\nConnection: close\r\n\r\n"
                        );
                        let _ = socket.write_all(head.as_bytes()).await;
                        let _ = socket.write_all(&partial_body).await;
                        let _ = socket.flush().await;
                        tokio::time::sleep(hold_for).await;
                        drop(socket);
                    }
                }
            }
        });

        Self {
            addr,
            requests,
            handle,
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }

    async fn finish(self) -> Vec<CapturedHttpRequest> {
        let _ = tokio::time::timeout(Duration::from_secs(2), self.handle).await;
        self.requests.lock().unwrap().clone()
    }
}

async fn read_http_request(socket: &mut TcpStream) -> Option<CapturedHttpRequest> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = socket.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let header_str = String::from_utf8_lossy(&buf[..header_end - 4]);
    let mut lines = header_str.lines();
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

    let mut body_raw = buf[header_end..].to_vec();
    let body = if is_chunked {
        loop {
            if let Some(decoded) = try_decode_chunked(&body_raw) {
                break decoded;
            }
            let n = socket.read(&mut tmp).await.ok()?;
            if n == 0 {
                break body_raw;
            }
            body_raw.extend_from_slice(&tmp[..n]);
        }
    } else if let Some(len) = headers
        .get("content-length")
        .and_then(|v| v.parse::<usize>().ok())
    {
        while body_raw.len() < len {
            let n = socket.read(&mut tmp).await.ok()?;
            if n == 0 {
                break;
            }
            body_raw.extend_from_slice(&tmp[..n]);
        }
        body_raw.truncate(len);
        body_raw
    } else {
        body_raw
    };

    Some(CapturedHttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn try_decode_chunked(raw: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut cursor = 0;
    loop {
        let rel_crlf = raw[cursor..].windows(2).position(|w| w == b"\r\n")?;
        let size_line = std::str::from_utf8(&raw[cursor..cursor + rel_crlf]).ok()?;
        let size_hex = size_line.split(';').next()?.trim();
        let chunk_size = usize::from_str_radix(size_hex, 16).ok()?;
        cursor += rel_crlf + 2;
        if chunk_size == 0 {
            if raw.len() >= cursor + 2 {
                return Some(out);
            }
            return None;
        }
        if raw.len() < cursor + chunk_size + 2 {
            return None;
        }
        out.extend_from_slice(&raw[cursor..cursor + chunk_size]);
        cursor += chunk_size + 2;
    }
}

// ============================================================================
// 3. Local TcpListener ChaosWsServer & Protocol Codecs
// ============================================================================

#[derive(Debug, Clone)]
enum CapturedWsFrame {
    Text(String),
    Binary(Vec<u8>),
}

#[derive(Debug, Clone)]
struct CapturedWsConnection {
    path: String,
    headers: HashMap<String, String>,
    client_frames: Vec<CapturedWsFrame>,
}

enum WsFrameStep {
    ExpectClientText,
    ExpectClientBinary,
    DrainUntilClientText,
    DrainVolcengineUntilFinalAudio,
    SendText(String),
    SendBinary(Vec<u8>),
    SendPing(Vec<u8>),
    SendClose,
    DropConnection,
    Sleep(Duration),
}

enum WsChaosAction {
    RejectUpgrade {
        status: u16,
        reason: &'static str,
        body: String,
    },
    DropBeforeUpgrade,
    AcceptThenReset,
    AcceptThenPingFlood {
        count: usize,
        then: Vec<WsFrameStep>,
    },
    Scripted(Vec<WsFrameStep>),
}

struct ChaosWsServer {
    addr: SocketAddr,
    connections: Arc<Mutex<Vec<CapturedWsConnection>>>,
    handle: JoinHandle<()>,
}

impl ChaosWsServer {
    async fn start(actions: Vec<WsChaosAction>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let connections = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&connections);
        let mut queue = VecDeque::from(actions);

        let handle = tokio::spawn(async move {
            while let Some(action) = queue.pop_front() {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                match action {
                    WsChaosAction::DropBeforeUpgrade => {
                        drop(socket);
                    }
                    WsChaosAction::RejectUpgrade {
                        status,
                        reason,
                        body,
                    } => {
                        if let Some(req) = read_http_request(&mut socket).await {
                            captured.lock().unwrap().push(CapturedWsConnection {
                                path: req.path,
                                headers: req.headers,
                                client_frames: Vec::new(),
                            });
                        }
                        let response = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = socket.write_all(response.as_bytes()).await;
                        let _ = socket.shutdown().await;
                    }
                    WsChaosAction::AcceptThenReset => {
                        if let Ok((ws, conn)) = accept_and_capture(socket).await {
                            captured.lock().unwrap().push(conn);
                            drop(ws);
                        }
                    }
                    WsChaosAction::AcceptThenPingFlood { count, then } => {
                        if let Ok((mut ws, mut conn)) = accept_and_capture(socket).await {
                            for i in 0..count {
                                if ws
                                    .send(Message::Ping(format!("ping-{i}").into_bytes()))
                                    .await
                                    .is_err()
                                {
                                    break;
                                }
                            }
                            run_ws_steps(&mut ws, &mut conn, then).await;
                            captured.lock().unwrap().push(conn);
                        }
                    }
                    WsChaosAction::Scripted(steps) => {
                        if let Ok((mut ws, mut conn)) = accept_and_capture(socket).await {
                            run_ws_steps(&mut ws, &mut conn, steps).await;
                            captured.lock().unwrap().push(conn);
                        }
                    }
                }
            }
        });

        Self {
            addr,
            connections,
            handle,
        }
    }

    fn ws_url(&self, path: &str) -> String {
        format!("ws://{}{path}", self.addr)
    }

    async fn finish(self) -> Vec<CapturedWsConnection> {
        let _ = tokio::time::timeout(Duration::from_secs(3), self.handle).await;
        self.connections.lock().unwrap().clone()
    }
}

#[allow(clippy::result_large_err)]
async fn accept_and_capture(
    socket: TcpStream,
) -> Result<
    (
        tokio_tungstenite::WebSocketStream<TcpStream>,
        CapturedWsConnection,
    ),
    (),
> {
    let meta = Arc::new(Mutex::new((String::new(), HashMap::new())));
    let meta_clone = Arc::clone(&meta);
    let callback = move |req: &WsRequest, resp: WsResponse| {
        let mut headers = HashMap::new();
        for (k, v) in req.headers() {
            if let Ok(val) = v.to_str() {
                headers.insert(k.as_str().to_ascii_lowercase(), val.to_string());
            }
        }
        *meta_clone.lock().unwrap() = (req.uri().to_string(), headers);
        Ok(resp)
    };
    let ws = accept_hdr_async(socket, callback).await.map_err(|_| ())?;
    let (path, headers) = meta.lock().unwrap().clone();
    Ok((
        ws,
        CapturedWsConnection {
            path,
            headers,
            client_frames: Vec::new(),
        },
    ))
}

async fn run_ws_steps(
    ws: &mut tokio_tungstenite::WebSocketStream<TcpStream>,
    conn: &mut CapturedWsConnection,
    steps: Vec<WsFrameStep>,
) {
    for step in steps {
        match step {
            WsFrameStep::ExpectClientText => loop {
                match ws.next().await {
                    Some(Ok(Message::Text(text))) => {
                        conn.client_frames.push(CapturedWsFrame::Text(text));
                        break;
                    }
                    Some(Ok(Message::Pong(_))) => continue,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = ws.send(Message::Pong(p)).await;
                    }
                    _ => return,
                }
            },
            WsFrameStep::ExpectClientBinary => loop {
                match ws.next().await {
                    Some(Ok(Message::Binary(bin))) => {
                        conn.client_frames.push(CapturedWsFrame::Binary(bin));
                        break;
                    }
                    Some(Ok(Message::Pong(_))) => continue,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = ws.send(Message::Pong(p)).await;
                    }
                    _ => return,
                }
            },
            WsFrameStep::DrainUntilClientText => loop {
                match ws.next().await {
                    Some(Ok(Message::Binary(bin))) => {
                        conn.client_frames.push(CapturedWsFrame::Binary(bin));
                    }
                    Some(Ok(Message::Text(text))) => {
                        conn.client_frames.push(CapturedWsFrame::Text(text));
                        break;
                    }
                    Some(Ok(Message::Pong(_))) => continue,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = ws.send(Message::Pong(p)).await;
                    }
                    _ => return,
                }
            },
            WsFrameStep::DrainVolcengineUntilFinalAudio => loop {
                match ws.next().await {
                    Some(Ok(Message::Binary(bin))) => {
                        let is_final = bin.len() >= 2 && (bin[1] & 0x02) != 0;
                        conn.client_frames.push(CapturedWsFrame::Binary(bin));
                        if is_final {
                            break;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => continue,
                    Some(Ok(Message::Ping(p))) => {
                        let _ = ws.send(Message::Pong(p)).await;
                    }
                    _ => return,
                }
            },
            WsFrameStep::SendText(text) => {
                if ws.send(Message::Text(text)).await.is_err() {
                    return;
                }
            }
            WsFrameStep::SendBinary(bin) => {
                if ws.send(Message::Binary(bin)).await.is_err() {
                    return;
                }
            }
            WsFrameStep::SendPing(payload) => {
                if ws.send(Message::Ping(payload)).await.is_err() {
                    return;
                }
            }
            WsFrameStep::SendClose => {
                let _ = ws.send(Message::Close(None)).await;
                return;
            }
            WsFrameStep::DropConnection => {
                return;
            }
            WsFrameStep::Sleep(d) => {
                tokio::time::sleep(d).await;
            }
        }
    }
}

// Volcengine Doubao binary 0x11 gzip frame codec helpers
fn build_volcengine_server_response(payload: &Value, sequence: i32, is_last: bool) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(payload.to_string().as_bytes()).unwrap();
    let compressed = encoder.finish().unwrap();
    let flags: u8 = if is_last { 0x03 } else { 0x01 };
    let mut frame = Vec::with_capacity(12 + compressed.len());
    frame.extend_from_slice(&[0x11, (0x09 << 4) | flags, (0x01 << 4) | 0x01, 0x00]);
    frame.extend_from_slice(&sequence.to_be_bytes());
    frame.extend_from_slice(&(compressed.len() as u32).to_be_bytes());
    frame.extend_from_slice(&compressed);
    frame
}

fn decode_volcengine_client_frame(frame: &[u8]) -> (u8, u8, i32, Vec<u8>) {
    assert!(frame.len() >= 12, "Volcengine frame too short");
    assert_eq!(frame[0], 0x11, "expected Volcengine 0x11 protocol header");
    let msg_type = frame[1] >> 4;
    let flags = frame[1] & 0x0f;
    let seq = i32::from_be_bytes(frame[4..8].try_into().unwrap());
    let len = u32::from_be_bytes(frame[8..12].try_into().unwrap()) as usize;
    let mut decoder = GzDecoder::new(&frame[12..12 + len]);
    let mut payload = Vec::new();
    decoder.read_to_end(&mut payload).unwrap();
    (msg_type, flags, seq, payload)
}

fn test_http_client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

fn base_stt_config(api_key: &str) -> SttConfig {
    SttConfig {
        api_key: api_key.to_string(),
        language: Some("en".to_string()),
        smart_format: true,
        sample_rate: 16_000,
        resource_id: None,
        operation_id: Some("op-chaos-test".to_string()),
        managed_audio: None,
        provider_region: None,
    }
}

fn sample_pcm(bytes: usize) -> Vec<u8> {
    (0..bytes).map(|i| ((i * 37) % 251) as u8).collect()
}

fn expected_cloud_stream_serial(operation_id: Option<&str>) -> u32 {
    let mut hash = 0x811c_9dc5u32;
    for byte in operation_id.unwrap_or("opentypeless-cloud-stt").bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash.max(1)
}

/// Shared bounded `tokio::select!` consumer-loop harness verifying that a
/// mid-stream close/drop surfaces `Err(AppError::Network(_))` promptly without
/// hanging or busy-spinning on `Ok(None)`.
async fn assert_bounded_consumer_drop_no_busy_spin(provider: &mut dyn SttProvider) {
    let mut ok_none_count = 0usize;
    let mut received_error: Option<AppError> = None;

    let loop_result = tokio::time::timeout(Duration::from_secs(3), async {
        for _ in 0..16 {
            tokio::select! {
                res = provider.recv_transcript() => {
                    match res {
                        Ok(Some(_)) => {}
                        Ok(None) => {
                            ok_none_count += 1;
                            assert!(
                                ok_none_count <= 2,
                                "recv_transcript busy-spun returning Ok(None) {ok_none_count} times"
                            );
                        }
                        Err(err) => {
                            received_error = Some(err);
                            break;
                        }
                    }
                }
            }
        }
    })
    .await;

    assert!(loop_result.is_ok(), "consumer loop hung on mid-stream drop");
    assert!(
        matches!(received_error, Some(AppError::Network(_))),
        "expected AppError::Network on mid-stream drop, got {received_error:?}"
    );
}

// ============================================================================
// 4. Unified 6-Provider Contract & Chaos Matrix
// ============================================================================

// --- A. Happy Path Audio -> Transcript Drain (All 6 Providers) ---

#[tokio::test]
async fn chaos_happy_path_deepgram() {
    let secret = "dg-secret-happy-12345";
    let spoken = "deepgram private transcript";
    let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
        WsFrameStep::ExpectClientBinary,
        WsFrameStep::SendText(
            json!({
                "type": "Results",
                "is_final": false,
                "channel": { "alternatives": [{ "transcript": "deepgram private" }] }
            })
            .to_string(),
        ),
        WsFrameStep::DrainUntilClientText,
        WsFrameStep::SendText(
            json!({
                "type": "Results",
                "is_final": true,
                "from_finalize": true,
                "start": 0.0,
                "duration": 1.0,
                "channel": { "alternatives": [{ "transcript": spoken, "confidence": 0.99 }] }
            })
            .to_string(),
        ),
        WsFrameStep::SendClose,
    ])])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = DeepgramProvider::with_url(server.ws_url("/v1/listen"));
    let config = base_stt_config(secret);

    let (partial, final_text) = async {
        provider.connect(&config).await.unwrap();
        provider.send_audio(&sample_pcm(1600)).await.unwrap();
        let partial = provider.recv_transcript().await.unwrap();
        let final_text = provider.disconnect().await.unwrap();
        (partial, final_text)
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert!(
        matches!(partial, Some(TranscriptEvent::Partial { ref text }) if text == "deepgram private")
    );
    assert_eq!(final_text.as_deref(), Some(spoken));

    let conns = server.finish().await;
    assert_eq!(conns.len(), 1);
    assert_eq!(conns[0].path, "/v1/listen");
    assert_eq!(
        conns[0].headers.get("authorization").map(String::as_str),
        Some("Token dg-secret-happy-12345")
    );
    assert!(conns[0]
        .client_frames
        .iter()
        .any(|f| matches!(f, CapturedWsFrame::Text(t) if t.contains("Finalize"))));

    let events = layer.events();
    let pe = provider_events(&events, "deepgram");
    assert!(pe
        .iter()
        .any(|e| e["fields"]["phase"] == "connect" && e["fields"]["attempt"] == 1));
    assert!(pe.iter().any(|e| e["fields"]["phase"] == "disconnect"));
    assert_no_secret_leakage(&events, &[secret, spoken]);
}

#[tokio::test]
async fn chaos_happy_path_assemblyai() {
    let secret = "aai-secret-happy-67890";
    let spoken = "assemblyai private transcript";
    let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
        WsFrameStep::ExpectClientBinary,
        WsFrameStep::SendText(
            json!({
                "type": "Turn",
                "transcript": "assemblyai private",
                "end_of_turn": false
            })
            .to_string(),
        ),
        WsFrameStep::DrainUntilClientText,
        WsFrameStep::SendText(
            json!({
                "type": "Turn",
                "transcript": spoken,
                "end_of_turn": true,
                "turn_is_formatted": true
            })
            .to_string(),
        ),
        WsFrameStep::SendText(json!({ "type": "Termination" }).to_string()),
    ])])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = AssemblyAiProvider::with_url(server.ws_url("/v3/ws"));
    let config = base_stt_config(secret);

    let (partial, final_text) = async {
        provider.connect(&config).await.unwrap();
        // Send 20ms chunks (640 bytes at 16kHz s16le mono); provider must re-buffer to >= 50ms (1600B)
        for _ in 0..6 {
            provider.send_audio(&sample_pcm(640)).await.unwrap();
        }
        let partial = provider.recv_transcript().await.unwrap();
        let final_text = provider.disconnect().await.unwrap();
        (partial, final_text)
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert!(
        matches!(partial, Some(TranscriptEvent::Partial { ref text }) if text == "assemblyai private")
    );
    assert_eq!(final_text.as_deref(), Some(spoken));

    let conns = server.finish().await;
    assert_eq!(conns.len(), 1);
    assert_eq!(
        conns[0].headers.get("authorization").map(String::as_str),
        Some(secret)
    );
    for frame in &conns[0].client_frames {
        if let CapturedWsFrame::Binary(bin) = frame {
            // 50ms..=1000ms at 16kHz 16-bit mono = 1600..=32000 bytes
            assert!(
                (1600..=32_000).contains(&bin.len()),
                "AssemblyAI binary chunk {} outside 50-1000ms window",
                bin.len()
            );
        }
    }

    let events = layer.events();
    let pe = provider_events(&events, "assemblyai");
    assert!(pe
        .iter()
        .any(|e| e["fields"]["phase"] == "connect" && e["fields"]["attempt"] == 1));
    assert!(pe.iter().any(|e| e["fields"]["phase"] == "disconnect"));
    assert_no_secret_leakage(&events, &[secret, spoken]);
}

#[tokio::test]
async fn chaos_happy_path_aliyun_qwen3_asr() {
    let secret = "sk-aliyun-secret-happy-111";
    let spoken = "aliyun private transcript";
    let pcm = sample_pcm(3200);
    let expected_b64 = base64::engine::general_purpose::STANDARD.encode(&pcm);

    let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
        WsFrameStep::SendText(json!({ "type": "session.created" }).to_string()),
        WsFrameStep::ExpectClientText, // session.update
        WsFrameStep::SendText(json!({ "type": "session.updated" }).to_string()),
        WsFrameStep::ExpectClientText, // input_audio_buffer.append
        WsFrameStep::SendText(
            json!({
                "type": "conversation.item.input_audio_transcription.text",
                "text": "aliyun private"
            })
            .to_string(),
        ),
        WsFrameStep::ExpectClientText, // session.finish
        WsFrameStep::SendText(
            json!({
                "type": "conversation.item.input_audio_transcription.completed",
                "item_id": "item-1",
                "transcript": spoken
            })
            .to_string(),
        ),
        WsFrameStep::SendText(json!({ "type": "session.finished" }).to_string()),
    ])])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = AliyunQwen3AsrProvider::with_url(server.ws_url("/api-ws/v1/realtime"));
    let config = base_stt_config(secret);

    let (partial, final_text) = async {
        provider.connect(&config).await.unwrap();
        provider.send_audio(&pcm).await.unwrap();
        let partial = provider.recv_transcript().await.unwrap();
        let final_text = provider.disconnect().await.unwrap();
        (partial, final_text)
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert!(
        matches!(partial, Some(TranscriptEvent::Partial { ref text }) if text == "aliyun private")
    );
    assert_eq!(final_text.as_deref(), Some(spoken));

    let conns = server.finish().await;
    assert_eq!(conns.len(), 1);
    assert_eq!(
        conns[0].headers.get("authorization").map(String::as_str),
        Some("Bearer sk-aliyun-secret-happy-111")
    );
    assert!(conns[0].client_frames.iter().any(|f| {
        matches!(f, CapturedWsFrame::Text(t) if t.contains("input_audio_buffer.append") && t.contains(&expected_b64))
    }));

    let events = layer.events();
    let pe = provider_events(&events, "aliyun-qwen3-asr");
    assert!(pe
        .iter()
        .any(|e| e["fields"]["phase"] == "connect" && e["fields"]["attempt"] == 1));
    assert!(pe.iter().any(|e| e["fields"]["phase"] == "disconnect"));
    assert_no_secret_leakage(&events, &[secret, spoken]);
}

#[tokio::test]
async fn chaos_happy_path_volcengine_doubao() {
    let secret = "volc-secret-happy-222";
    let spoken = "volcengine private transcript";
    let pcm = sample_pcm(6400);

    let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
        WsFrameStep::ExpectClientBinary, // full client request
        WsFrameStep::SendBinary(build_volcengine_server_response(
            &json!({ "result": { "text": "" } }),
            1,
            false,
        )),
        WsFrameStep::ExpectClientBinary, // audio frame
        WsFrameStep::SendBinary(build_volcengine_server_response(
            &json!({ "result": { "text": "volcengine private" } }),
            2,
            false,
        )),
        WsFrameStep::DrainVolcengineUntilFinalAudio,
        WsFrameStep::SendBinary(build_volcengine_server_response(
            &json!({ "result": { "text": spoken } }),
            -3,
            true,
        )),
    ])])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider =
        VolcengineDoubaoProvider::with_url(server.ws_url("/api/v3/sauc/bigmodel_async"));
    let config = base_stt_config(secret);

    let (partial, final_text) = async {
        provider.connect(&config).await.unwrap();
        provider.send_audio(&pcm).await.unwrap();
        let partial = provider.recv_transcript().await.unwrap();
        let final_text = provider.disconnect().await.unwrap();
        (partial, final_text)
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert!(
        matches!(partial, Some(TranscriptEvent::Partial { ref text }) if text == "volcengine private")
    );
    assert_eq!(final_text.as_deref(), Some(spoken));

    let expected_host = server.addr.to_string();
    let conns = server.finish().await;
    assert_eq!(conns.len(), 1);
    assert_eq!(
        conns[0].headers.get("host").map(String::as_str),
        Some(expected_host.as_str())
    );
    let CapturedWsFrame::Binary(ref first_frame) = conns[0].client_frames[0] else {
        panic!("expected binary full client request");
    };
    let (msg_type, _, seq, _) = decode_volcengine_client_frame(first_frame);
    assert_eq!(msg_type, 0x01);
    assert_eq!(seq, 1);

    let events = layer.events();
    let pe = provider_events(&events, "volcengine-doubao");
    assert!(pe
        .iter()
        .any(|e| e["fields"]["phase"] == "connect" && e["fields"]["attempt"] == 1));
    assert!(pe.iter().any(|e| e["fields"]["phase"] == "disconnect"));
    assert_no_secret_leakage(&events, &[secret, spoken]);
}

#[tokio::test]
async fn chaos_happy_path_whisper_compat() {
    let secret = "whisp-secret-happy-333";
    let spoken = "whisper private transcript";
    let server = ChaosHttpServer::start(vec![HttpChaosAction::json(
        200,
        "OK",
        json!({ "text": spoken }),
    )])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = WhisperCompatProvider::with_client(
        WhisperCompatConfig {
            provider_name: "openai-whisper".to_string(),
            endpoint: format!("{}/v1/audio/transcriptions", server.base_url()),
            model: "whisper-1".to_string(),
            extra_fields: vec![],
            api_key_required: true,
        },
        test_http_client(),
    );
    let config = base_stt_config(secret);

    let final_text = async {
        provider.connect(&config).await.unwrap();
        provider.send_audio(&sample_pcm(3200)).await.unwrap();
        provider.disconnect().await.unwrap()
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert_eq!(final_text.as_deref(), Some(spoken));
    let reqs = server.finish().await;
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].method, "POST");
    assert_eq!(reqs[0].path, "/v1/audio/transcriptions");
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer whisp-secret-happy-333")
    );
    assert!(reqs[0].body.windows(4).any(|w| w == b"RIFF"));
    assert!(reqs[0].body.windows(9).any(|w| w == b"whisper-1"));

    let events = layer.events();
    let pe = provider_events(&events, "openai-whisper");
    assert!(pe
        .iter()
        .any(|e| e["fields"]["attempt"] == 1 && e["fields"]["status"] == 200));
    assert_no_secret_leakage(&events, &[secret, spoken]);
}

#[tokio::test]
async fn chaos_happy_path_cloud_with_odd_length_pcm_opus() {
    let secret = "cloud-secret-happy-444";
    let spoken = "cloud odd chunk opus transcript";
    let managed = ManagedAudioEncodingConfig {
        preferred_wav_max_bytes: 1_000,
        max_audio_bytes: 1_000_000,
        bitrate_bits_per_second: 48_000,
    };
    let full_pcm = sample_pcm(12_800); // 400ms at 16kHz s16le mono
    let expected_opus =
        encode_pcm_to_ogg_opus(&full_pcm, expected_cloud_stream_serial(None), managed).unwrap();

    let server = ChaosHttpServer::start(vec![HttpChaosAction::json(
        200,
        "OK",
        json!({ "text": spoken }),
    )])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = CloudSttProvider::with_client(server.base_url(), test_http_client());
    let mut config = base_stt_config(secret);
    config.operation_id = None; // deterministic serial = 0
    config.managed_audio = Some(managed);

    let final_text = async {
        provider.connect(&config).await.unwrap();
        // Stream odd-length PCM chunks into CloudSttProvider Opus worker.
        let mut cursor = 0;
        let odd_sizes = [321, 639, 1, 641, 1279, 513];
        let mut idx = 0;
        while cursor < full_pcm.len() {
            let step = odd_sizes[idx % odd_sizes.len()].min(full_pcm.len() - cursor);
            provider
                .send_audio(&full_pcm[cursor..cursor + step])
                .await
                .unwrap();
            cursor += step;
            idx += 1;
        }
        provider.disconnect().await.unwrap()
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert_eq!(final_text.as_deref(), Some(spoken));
    let reqs = server.finish().await;
    assert_eq!(reqs.len(), 1);
    assert_eq!(
        reqs[0].headers.get("authorization").map(String::as_str),
        Some("Bearer cloud-secret-happy-444")
    );
    assert!(reqs[0].body.windows(4).any(|w| w == b"OggS"));
    assert!(
        reqs[0]
            .body
            .windows(expected_opus.bytes.len())
            .any(|w| w == expected_opus.bytes.as_slice()),
        "odd-length PCM chunk streaming altered Opus payload"
    );

    let events = layer.events();
    let pe = provider_events(&events, "Cloud");
    assert!(pe.iter().any(|e| {
        e["fields"]["attempt"] == 1
            && e["fields"]["status"] == 200
            && e["fields"]["payload_kind"] == "ogg_opus"
    }));
    assert_no_secret_leakage(&events, &[secret, spoken]);
}

// --- B. 401/403 Fast-Fail (1 Attempt, Zero Secret Leakage) ---

#[tokio::test]
async fn chaos_auth_fast_fail_all_6_providers() {
    // 1. Deepgram 401
    {
        let secret = "dg-auth-fail-secret";
        let server = ChaosWsServer::start(vec![WsChaosAction::RejectUpgrade {
            status: 401,
            reason: "Unauthorized",
            body: r#"{"err_code":"INVALID_AUTH"}"#.into(),
        }])
        .await;
        let layer = JsonTracingLayer::new();
        let mut provider = DeepgramProvider::with_url(server.ws_url("/v1/listen"));
        let err = provider
            .connect(&base_stt_config(secret))
            .with_subscriber(layer.subscriber())
            .await
            .unwrap_err();
        assert!(matches!(err, AppError::Auth(_)), "deepgram 401 -> {err:?}");
        assert_error_no_secret_leakage(&err, &[secret]);
        assert_eq!(server.finish().await.len(), 1);
        let events = layer.events();
        assert_eq!(
            recorded_attempts(&provider_events(&events, "deepgram")),
            vec![1]
        );
        assert_no_secret_leakage(&events, &[secret]);
    }

    // 2. AssemblyAI 403
    {
        let secret = "aai-auth-fail-secret";
        let server = ChaosWsServer::start(vec![WsChaosAction::RejectUpgrade {
            status: 403,
            reason: "Forbidden",
            body: r#"{"error":"forbidden"}"#.into(),
        }])
        .await;
        let layer = JsonTracingLayer::new();
        let mut provider = AssemblyAiProvider::with_url(server.ws_url("/v3/ws"));
        let err = provider
            .connect(&base_stt_config(secret))
            .with_subscriber(layer.subscriber())
            .await
            .unwrap_err();
        assert!(
            matches!(err, AppError::Auth(_)),
            "assemblyai 403 -> {err:?}"
        );
        assert_error_no_secret_leakage(&err, &[secret]);
        assert_eq!(server.finish().await.len(), 1);
        let events = layer.events();
        assert_eq!(
            recorded_attempts(&provider_events(&events, "assemblyai")),
            vec![1]
        );
        assert_no_secret_leakage(&events, &[secret]);
    }

    // 3. Aliyun Qwen3 ASR 401
    {
        let secret = "sk-aliyun-auth-fail-secret";
        let server = ChaosWsServer::start(vec![WsChaosAction::RejectUpgrade {
            status: 401,
            reason: "Unauthorized",
            body: r#"{"code":"InvalidApiKey"}"#.into(),
        }])
        .await;
        let layer = JsonTracingLayer::new();
        let mut provider = AliyunQwen3AsrProvider::with_url(server.ws_url("/api-ws/v1/realtime"));
        let err = provider
            .connect(&base_stt_config(secret))
            .with_subscriber(layer.subscriber())
            .await
            .unwrap_err();
        assert!(matches!(err, AppError::Auth(_)), "aliyun 401 -> {err:?}");
        assert_error_no_secret_leakage(&err, &[secret]);
        assert_eq!(server.finish().await.len(), 1);
        let events = layer.events();
        assert_eq!(
            recorded_attempts(&provider_events(&events, "aliyun-qwen3-asr")),
            vec![1]
        );
        assert_no_secret_leakage(&events, &[secret]);
    }

    // 4. Volcengine Doubao 403
    {
        let secret = "volc-auth-fail-secret";
        let server = ChaosWsServer::start(vec![WsChaosAction::RejectUpgrade {
            status: 403,
            reason: "Forbidden",
            body: r#"{"message":"forbidden"}"#.into(),
        }])
        .await;
        let layer = JsonTracingLayer::new();
        let mut provider = VolcengineDoubaoProvider::with_url(server.ws_url("/api/v3/sauc"));
        let err = provider
            .connect(&base_stt_config(secret))
            .with_subscriber(layer.subscriber())
            .await
            .unwrap_err();
        assert!(
            matches!(err, AppError::Auth(_)),
            "volcengine 403 -> {err:?}"
        );
        assert_error_no_secret_leakage(&err, &[secret]);
        assert_eq!(server.finish().await.len(), 1);
        let events = layer.events();
        assert_eq!(
            recorded_attempts(&provider_events(&events, "volcengine-doubao")),
            vec![1]
        );
        assert_no_secret_leakage(&events, &[secret]);
    }

    // 5. WhisperCompat 401
    {
        let secret = "whisp-auth-fail-secret";
        let server = ChaosHttpServer::start(vec![HttpChaosAction::json(
            401,
            "Unauthorized",
            json!({ "error": { "message": "invalid key" } }),
        )])
        .await;
        let layer = JsonTracingLayer::new();
        let mut provider = WhisperCompatProvider::with_client(
            WhisperCompatConfig {
                provider_name: "openai-whisper".to_string(),
                endpoint: format!("{}/v1/audio/transcriptions", server.base_url()),
                model: "whisper-1".to_string(),
                extra_fields: vec![],
                api_key_required: true,
            },
            test_http_client(),
        );
        let err = async {
            provider.connect(&base_stt_config(secret)).await.unwrap();
            provider.send_audio(&sample_pcm(1600)).await.unwrap();
            provider.disconnect().await.unwrap_err()
        }
        .with_subscriber(layer.subscriber())
        .await;
        assert!(
            matches!(err, AppError::Api { status: 401, .. }),
            "whisper 401 -> {err:?}"
        );
        assert_error_no_secret_leakage(&err, &[secret]);
        assert_eq!(server.finish().await.len(), 1);
        let events = layer.events();
        assert_eq!(
            recorded_attempts(&provider_events(&events, "openai-whisper")),
            vec![1]
        );
        assert_no_secret_leakage(&events, &[secret]);
    }

    // 6. Cloud 401 (CloudSessionInvalid) & 403 (Quota)
    {
        let secret = "cloud-auth-fail-secret";
        let server = ChaosHttpServer::start(vec![
            HttpChaosAction::json(
                401,
                "Unauthorized",
                json!({ "error": { "code": "AUTH_SESSION_INVALID", "message": "expired" } }),
            ),
            HttpChaosAction::json(
                403,
                "Forbidden",
                json!({ "error": { "code": "STT_QUOTA_EXCEEDED", "message": "limit reached" } }),
            ),
        ])
        .await;
        let layer = JsonTracingLayer::new();
        let mut provider = CloudSttProvider::with_client(server.base_url(), test_http_client());

        let (err_401, err_403) = async {
            provider.connect(&base_stt_config(secret)).await.unwrap();
            provider.send_audio(&sample_pcm(1600)).await.unwrap();
            let err_401 = provider.disconnect().await.unwrap_err();

            provider.connect(&base_stt_config(secret)).await.unwrap();
            provider.send_audio(&sample_pcm(1600)).await.unwrap();
            let err_403 = provider.disconnect().await.unwrap_err();
            (err_401, err_403)
        }
        .with_subscriber(layer.subscriber())
        .await;

        assert!(
            matches!(err_401, AppError::CloudSessionInvalid),
            "cloud 401 -> {err_401:?}"
        );
        assert!(
            matches!(err_403, AppError::Quota(_)),
            "cloud 403 quota -> {err_403:?}"
        );
        assert_error_no_secret_leakage(&err_401, &[secret]);
        assert_error_no_secret_leakage(&err_403, &[secret]);
        assert_eq!(server.finish().await.len(), 2);
        let events = layer.events();
        assert_eq!(
            recorded_attempts(&provider_events(&events, "Cloud")),
            vec![1, 1]
        );
        assert_no_secret_leakage(&events, &[secret]);
    }
}

// --- C. 429 (HTTP) / 503 / Transient TCP-Reset Bounded Retry Recovery ---

#[tokio::test]
async fn chaos_retry_recovery_deepgram() {
    let secret = "dg-retry-secret";
    let server = ChaosWsServer::start(vec![
        WsChaosAction::RejectUpgrade {
            status: 503,
            reason: "Service Unavailable",
            body: "try again".into(),
        },
        WsChaosAction::DropBeforeUpgrade,
        WsChaosAction::Scripted(vec![WsFrameStep::Sleep(Duration::from_millis(50))]),
    ])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = DeepgramProvider::with_url(server.ws_url("/v1/listen"));
    provider
        .connect(&base_stt_config(secret))
        .with_subscriber(layer.subscriber())
        .await
        .unwrap();

    let events = layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&events, "deepgram")),
        vec![1, 2, 3]
    );
    assert_no_secret_leakage(&events, &[secret]);
    let _ = server.finish().await;
}

#[tokio::test]
async fn chaos_retry_recovery_assemblyai() {
    let secret = "aai-retry-secret";
    let server = ChaosWsServer::start(vec![
        WsChaosAction::RejectUpgrade {
            status: 503,
            reason: "Service Unavailable",
            body: "overload".into(),
        },
        WsChaosAction::DropBeforeUpgrade,
        WsChaosAction::Scripted(vec![WsFrameStep::Sleep(Duration::from_millis(50))]),
    ])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = AssemblyAiProvider::with_url(server.ws_url("/v3/ws"));
    provider
        .connect(&base_stt_config(secret))
        .with_subscriber(layer.subscriber())
        .await
        .unwrap();

    let events = layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&events, "assemblyai")),
        vec![1, 2, 3]
    );
    assert_no_secret_leakage(&events, &[secret]);
    let _ = server.finish().await;
}

#[tokio::test]
async fn chaos_retry_recovery_aliyun_qwen3_asr() {
    let secret = "sk-aliyun-retry-secret";
    let server = ChaosWsServer::start(vec![
        WsChaosAction::RejectUpgrade {
            status: 503,
            reason: "Service Unavailable",
            body: "busy".into(),
        },
        WsChaosAction::AcceptThenReset,
        WsChaosAction::Scripted(vec![
            WsFrameStep::SendText(json!({ "type": "session.created" }).to_string()),
            WsFrameStep::ExpectClientText,
            WsFrameStep::SendText(json!({ "type": "session.updated" }).to_string()),
            WsFrameStep::Sleep(Duration::from_millis(50)),
        ]),
    ])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = AliyunQwen3AsrProvider::with_url(server.ws_url("/api-ws/v1/realtime"));
    provider
        .connect(&base_stt_config(secret))
        .with_subscriber(layer.subscriber())
        .await
        .unwrap();

    let events = layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&events, "aliyun-qwen3-asr")),
        vec![1, 2, 3]
    );
    assert_no_secret_leakage(&events, &[secret]);
    let _ = server.finish().await;
}

#[tokio::test]
async fn chaos_retry_recovery_volcengine_doubao() {
    let secret = "volc-retry-secret";
    let server = ChaosWsServer::start(vec![
        WsChaosAction::RejectUpgrade {
            status: 503,
            reason: "Service Unavailable",
            body: "busy".into(),
        },
        WsChaosAction::AcceptThenReset,
        WsChaosAction::Scripted(vec![
            WsFrameStep::ExpectClientBinary,
            WsFrameStep::SendBinary(build_volcengine_server_response(
                &json!({ "result": { "text": "" } }),
                1,
                false,
            )),
            WsFrameStep::Sleep(Duration::from_millis(50)),
        ]),
    ])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = VolcengineDoubaoProvider::with_url(server.ws_url("/api/v3/sauc"));
    provider
        .connect(&base_stt_config(secret))
        .with_subscriber(layer.subscriber())
        .await
        .unwrap();

    let events = layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&events, "volcengine-doubao")),
        vec![1, 2, 3]
    );
    assert_no_secret_leakage(&events, &[secret]);
    let _ = server.finish().await;
}

#[tokio::test]
async fn chaos_retry_recovery_whisper_compat_429_503_and_tcp_reset() {
    let secret = "whisp-retry-secret";
    // 1. 429 -> 503 -> 200
    let server = ChaosHttpServer::start(vec![
        HttpChaosAction::json(429, "Too Many Requests", json!({ "error": "rate" })),
        HttpChaosAction::json(503, "Service Unavailable", json!({ "error": "down" })),
        HttpChaosAction::json(200, "OK", json!({ "text": "recovered after 429/503" })),
    ])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = WhisperCompatProvider::with_client(
        WhisperCompatConfig {
            provider_name: "openai-whisper".to_string(),
            endpoint: format!("{}/v1/audio/transcriptions", server.base_url()),
            model: "whisper-1".to_string(),
            extra_fields: vec![],
            api_key_required: true,
        },
        test_http_client(),
    );

    let text = async {
        provider.connect(&base_stt_config(secret)).await.unwrap();
        provider.send_audio(&sample_pcm(1600)).await.unwrap();
        provider.disconnect().await.unwrap()
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert_eq!(text.as_deref(), Some("recovered after 429/503"));
    assert_eq!(server.finish().await.len(), 3);
    let events = layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&events, "openai-whisper")),
        vec![1, 2, 3]
    );
    assert_no_secret_leakage(&events, &[secret, "recovered after 429/503"]);

    // 2. TCP reset -> 200 recovery
    let reset_server = ChaosHttpServer::start(vec![
        HttpChaosAction::DropImmediately,
        HttpChaosAction::json(200, "OK", json!({ "text": "recovered after reset" })),
    ])
    .await;
    let reset_layer = JsonTracingLayer::new();
    let mut reset_provider = WhisperCompatProvider::with_client(
        WhisperCompatConfig {
            provider_name: "openai-whisper".to_string(),
            endpoint: format!("{}/v1/audio/transcriptions", reset_server.base_url()),
            model: "whisper-1".to_string(),
            extra_fields: vec![],
            api_key_required: true,
        },
        test_http_client(),
    );
    let text = async {
        reset_provider
            .connect(&base_stt_config(secret))
            .await
            .unwrap();
        reset_provider.send_audio(&sample_pcm(1600)).await.unwrap();
        reset_provider.disconnect().await.unwrap()
    }
    .with_subscriber(reset_layer.subscriber())
    .await;
    assert_eq!(text.as_deref(), Some("recovered after reset"));
    let reset_events = reset_layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&reset_events, "openai-whisper")),
        vec![1, 2]
    );
    let _ = reset_server.finish().await;
}

#[tokio::test]
async fn chaos_retry_recovery_cloud_429_503_and_tcp_reset() {
    let secret = "cloud-retry-secret";
    // 1. 429 -> 503 -> 200
    let server = ChaosHttpServer::start(vec![
        HttpChaosAction::json(429, "Too Many Requests", json!({ "error": "rate" })),
        HttpChaosAction::json(503, "Service Unavailable", json!({ "error": "down" })),
        HttpChaosAction::json(200, "OK", json!({ "text": "cloud recovered" })),
    ])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = CloudSttProvider::with_client(server.base_url(), test_http_client());

    let text = async {
        provider.connect(&base_stt_config(secret)).await.unwrap();
        provider.send_audio(&sample_pcm(1600)).await.unwrap();
        provider.disconnect().await.unwrap()
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert_eq!(text.as_deref(), Some("cloud recovered"));
    assert_eq!(server.finish().await.len(), 3);
    let events = layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&events, "Cloud")),
        vec![1, 2, 3]
    );
    assert_no_secret_leakage(&events, &[secret, "cloud recovered"]);

    // 2. TCP reset -> 200 recovery
    let reset_server = ChaosHttpServer::start(vec![
        HttpChaosAction::DropImmediately,
        HttpChaosAction::json(200, "OK", json!({ "text": "cloud reset recovered" })),
    ])
    .await;
    let reset_layer = JsonTracingLayer::new();
    let mut reset_provider =
        CloudSttProvider::with_client(reset_server.base_url(), test_http_client());
    let text = async {
        reset_provider
            .connect(&base_stt_config(secret))
            .await
            .unwrap();
        reset_provider.send_audio(&sample_pcm(1600)).await.unwrap();
        reset_provider.disconnect().await.unwrap()
    }
    .with_subscriber(reset_layer.subscriber())
    .await;
    assert_eq!(text.as_deref(), Some("cloud reset recovered"));
    let reset_events = reset_layer.events();
    assert_eq!(
        recorded_attempts(&provider_events(&reset_events, "Cloud")),
        vec![1, 2]
    );
    let _ = reset_server.finish().await;
}

// --- D. Ping Flood Resilience (WS Handshake & Streaming) ---

#[tokio::test]
async fn chaos_ping_flood_resilience_ws_providers() {
    // Aliyun handles ping flood during setup before session.created / session.updated
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::AcceptThenPingFlood {
            count: 5,
            then: vec![
                WsFrameStep::SendText(json!({ "type": "session.created" }).to_string()),
                WsFrameStep::ExpectClientText,
                WsFrameStep::SendPing(b"mid-setup".to_vec()),
                WsFrameStep::SendText(json!({ "type": "session.updated" }).to_string()),
                WsFrameStep::SendPing(b"streaming".to_vec()),
                WsFrameStep::SendText(
                    json!({
                        "type": "conversation.item.input_audio_transcription.text",
                        "text": "after pings"
                    })
                    .to_string(),
                ),
                WsFrameStep::Sleep(Duration::from_millis(150)),
            ],
        }])
        .await;
        let mut provider = AliyunQwen3AsrProvider::with_url(server.ws_url("/api-ws/v1/realtime"));
        provider.connect(&base_stt_config("sk-ping")).await.unwrap();
        let ev = provider.recv_transcript().await.unwrap();
        assert!(matches!(ev, Some(TranscriptEvent::Partial { ref text }) if text == "after pings"));
        let _ = server.finish().await;
    }

    // Volcengine ignores pings during initial response handshake and streaming
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::AcceptThenPingFlood {
            count: 5,
            then: vec![
                WsFrameStep::ExpectClientBinary,
                WsFrameStep::SendPing(b"before-initial".to_vec()),
                WsFrameStep::SendBinary(build_volcengine_server_response(
                    &json!({ "result": { "text": "" } }),
                    1,
                    false,
                )),
                WsFrameStep::SendPing(b"before-partial".to_vec()),
                WsFrameStep::SendBinary(build_volcengine_server_response(
                    &json!({ "result": { "text": "volc after pings" } }),
                    2,
                    false,
                )),
                WsFrameStep::Sleep(Duration::from_millis(150)),
            ],
        }])
        .await;
        let mut provider = VolcengineDoubaoProvider::with_url(server.ws_url("/api/v3/sauc"));
        provider
            .connect(&base_stt_config("volc-ping"))
            .await
            .unwrap();
        let ev = provider.recv_transcript().await.unwrap();
        assert!(
            matches!(ev, Some(TranscriptEvent::Partial { ref text }) if text == "volc after pings")
        );
        let _ = server.finish().await;
    }
}

// --- E. Mid-Stream Drop / Unexpected Close + HTTP Reset/Stall Bounded Failure ---

#[tokio::test]
async fn chaos_mid_stream_drop_bounded_no_busy_spin_all_ws_providers() {
    // Deepgram unexpected Close
    {
        let server =
            ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![WsFrameStep::SendClose])]).await;
        let mut provider = DeepgramProvider::with_url(server.ws_url("/v1/listen"));
        provider.connect(&base_stt_config("dg-drop")).await.unwrap();
        assert_bounded_consumer_drop_no_busy_spin(&mut provider).await;
        let _ = server.finish().await;
    }

    // AssemblyAI abrupt TCP drop
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
            WsFrameStep::DropConnection,
        ])])
        .await;
        let mut provider = AssemblyAiProvider::with_url(server.ws_url("/v3/ws"));
        provider
            .connect(&base_stt_config("aai-drop"))
            .await
            .unwrap();
        assert_bounded_consumer_drop_no_busy_spin(&mut provider).await;
        let _ = server.finish().await;
    }

    // Aliyun unexpected Close mid-stream
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
            WsFrameStep::SendText(json!({ "type": "session.created" }).to_string()),
            WsFrameStep::ExpectClientText,
            WsFrameStep::SendText(json!({ "type": "session.updated" }).to_string()),
            WsFrameStep::SendClose,
        ])])
        .await;
        let mut provider = AliyunQwen3AsrProvider::with_url(server.ws_url("/api-ws/v1/realtime"));
        provider.connect(&base_stt_config("sk-drop")).await.unwrap();
        assert_bounded_consumer_drop_no_busy_spin(&mut provider).await;
        let _ = server.finish().await;
    }

    // Volcengine abrupt TCP drop mid-stream
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
            WsFrameStep::ExpectClientBinary,
            WsFrameStep::SendBinary(build_volcengine_server_response(
                &json!({ "result": { "text": "" } }),
                1,
                false,
            )),
            WsFrameStep::DropConnection,
        ])])
        .await;
        let mut provider = VolcengineDoubaoProvider::with_url(server.ws_url("/api/v3/sauc"));
        provider
            .connect(&base_stt_config("volc-drop"))
            .await
            .unwrap();
        assert_bounded_consumer_drop_no_busy_spin(&mut provider).await;
        let _ = server.finish().await;
    }
}

#[tokio::test]
async fn chaos_http_reset_after_headers_and_stalled_body_bounded_failure() {
    // WhisperCompat: ResetAfterHeaders -> bounded AppError::Network (no hang)
    {
        let server = ChaosHttpServer::start(vec![HttpChaosAction::ResetAfterHeaders {
            status: 200,
            content_length: 128,
        }])
        .await;
        let mut provider = WhisperCompatProvider::with_client(
            WhisperCompatConfig {
                provider_name: "openai-whisper".to_string(),
                endpoint: format!("{}/v1/audio/transcriptions", server.base_url()),
                model: "whisper-1".to_string(),
                extra_fields: vec![],
                api_key_required: true,
            },
            test_http_client(),
        );
        provider
            .connect(&base_stt_config("whisp-reset"))
            .await
            .unwrap();
        provider.send_audio(&sample_pcm(1600)).await.unwrap();
        let err = tokio::time::timeout(Duration::from_secs(3), provider.disconnect())
            .await
            .expect("whisper reset-after-headers hung")
            .unwrap_err();
        assert!(
            matches!(err, AppError::Network(_)),
            "expected Network, got {err:?}"
        );
        let _ = server.finish().await;
    }

    // Cloud: StalledBody (partial body then drop) -> bounded AppError::Network (no hang)
    {
        let server = ChaosHttpServer::start(vec![HttpChaosAction::StalledBody {
            status: 200,
            content_length: 256,
            partial_body: br#"{"text":"trunc"#.to_vec(),
            hold_for: Duration::from_millis(150),
        }])
        .await;
        let mut provider = CloudSttProvider::with_client(server.base_url(), test_http_client());
        provider
            .connect(&base_stt_config("cloud-stall"))
            .await
            .unwrap();
        provider.send_audio(&sample_pcm(1600)).await.unwrap();
        let err = tokio::time::timeout(Duration::from_secs(3), provider.disconnect())
            .await
            .expect("cloud stalled-body hung")
            .unwrap_err();
        assert!(
            matches!(err, AppError::Network(_)),
            "expected Network, got {err:?}"
        );
        let _ = server.finish().await;
    }
}

// --- F. Early Close Preserving Finalized Transcript (WS) & Cloud WAV<->Opus + Fallback + RetryAudio ---

#[tokio::test]
async fn chaos_early_close_preserves_finalized_transcript_all_ws_providers() {
    // 1. Deepgram: sends final during Finalize drain, then closes immediately
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
            WsFrameStep::DrainUntilClientText,
            WsFrameStep::SendText(
                json!({
                    "type": "Results",
                    "is_final": true,
                    "start": 0.0,
                    "duration": 0.5,
                    "channel": { "alternatives": [{ "transcript": "dg preserved", "confidence": 0.9 }] }
                })
                .to_string(),
            ),
            WsFrameStep::SendClose,
        ])])
        .await;
        let mut provider = DeepgramProvider::with_url(server.ws_url("/v1/listen"));
        provider
            .connect(&base_stt_config("dg-early"))
            .await
            .unwrap();
        provider.send_audio(&sample_pcm(1600)).await.unwrap();
        let text = provider.disconnect().await.unwrap();
        assert_eq!(text.as_deref(), Some("dg preserved"));
        let _ = server.finish().await;
    }

    // 2. AssemblyAI: sends final Turn during Terminate drain, then closes before Termination
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
            WsFrameStep::DrainUntilClientText,
            WsFrameStep::SendText(
                json!({
                    "type": "Turn",
                    "transcript": "aai preserved",
                    "end_of_turn": true,
                    "turn_is_formatted": true
                })
                .to_string(),
            ),
            WsFrameStep::SendClose,
        ])])
        .await;
        let mut provider = AssemblyAiProvider::with_url(server.ws_url("/v3/ws"));
        provider
            .connect(&base_stt_config("aai-early"))
            .await
            .unwrap();
        provider.send_audio(&sample_pcm(3200)).await.unwrap();
        let text = provider.disconnect().await.unwrap();
        assert_eq!(text.as_deref(), Some("aai preserved"));
        let _ = server.finish().await;
    }

    // 3. Aliyun: sends completed transcript during finish drain, then closes before session.finished
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
            WsFrameStep::SendText(json!({ "type": "session.created" }).to_string()),
            WsFrameStep::ExpectClientText,
            WsFrameStep::SendText(json!({ "type": "session.updated" }).to_string()),
            WsFrameStep::ExpectClientText, // audio append
            WsFrameStep::ExpectClientText, // session.finish
            WsFrameStep::SendText(
                json!({
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": "item-early",
                    "transcript": "aliyun preserved"
                })
                .to_string(),
            ),
            WsFrameStep::SendClose,
        ])])
        .await;
        let mut provider = AliyunQwen3AsrProvider::with_url(server.ws_url("/api-ws/v1/realtime"));
        provider
            .connect(&base_stt_config("sk-early"))
            .await
            .unwrap();
        provider.send_audio(&sample_pcm(3200)).await.unwrap();
        let text = provider.disconnect().await.unwrap();
        assert_eq!(text.as_deref(), Some("aliyun preserved"));
        let _ = server.finish().await;
    }

    // 4. Volcengine: sends final text during disconnect, then closes before NEG_SEQUENCE
    {
        let server = ChaosWsServer::start(vec![WsChaosAction::Scripted(vec![
            WsFrameStep::ExpectClientBinary,
            WsFrameStep::SendBinary(build_volcengine_server_response(
                &json!({ "result": { "text": "" } }),
                1,
                false,
            )),
            WsFrameStep::DrainVolcengineUntilFinalAudio,
            WsFrameStep::SendBinary(build_volcengine_server_response(
                &json!({ "result": { "text": "volc preserved" } }),
                2,
                false,
            )),
            WsFrameStep::SendClose,
        ])])
        .await;
        let mut provider = VolcengineDoubaoProvider::with_url(server.ws_url("/api/v3/sauc"));
        provider
            .connect(&base_stt_config("volc-early"))
            .await
            .unwrap();
        provider.send_audio(&sample_pcm(1600)).await.unwrap();
        let text = provider.disconnect().await.unwrap();
        assert_eq!(text.as_deref(), Some("volc preserved"));
        let _ = server.finish().await;
    }
}

#[tokio::test]
async fn chaos_cloud_wav_opus_switch_fallback_and_retry_audio_secret_stripping() {
    let secret = "cloud-switch-secret-555";
    let managed = ManagedAudioEncodingConfig {
        preferred_wav_max_bytes: 2_000,
        max_audio_bytes: 2_000_000,
        bitrate_bits_per_second: 48_000,
    };
    let short_pcm = sample_pcm(640); // WAV = 684B <= 2000B -> WAV
    let long_pcm = sample_pcm(192_000); // 6s of PCM; rapid bursts stress/overflow 64-slot worker queue
    let expected_opus =
        encode_pcm_to_ogg_opus(&long_pcm, expected_cloud_stream_serial(None), managed).unwrap();

    let server = ChaosHttpServer::start(vec![
        HttpChaosAction::json(200, "OK", json!({ "text": "wav-path" })),
        HttpChaosAction::json(200, "OK", json!({ "text": "opus-burst-path" })),
    ])
    .await;

    let layer = JsonTracingLayer::new();
    let mut provider = CloudSttProvider::with_client(server.base_url(), test_http_client());
    let mut config = base_stt_config(secret);
    config.operation_id = None;
    config.managed_audio = Some(managed);

    let (wav_res, opus_res) = async {
        // 1. Short audio stays WAV
        provider.connect(&config).await.unwrap();
        provider.send_audio(&short_pcm).await.unwrap();
        let wav_res = provider.disconnect().await.unwrap();

        // 2. Burst-feed 300 chunks of 640B (exceeds 64-slot worker queue capacity) -> Opus
        //    preserves every sample whether encoded by worker or stop-time fallback.
        provider.connect(&config).await.unwrap();
        for chunk in long_pcm.chunks(640) {
            provider.send_audio(chunk).await.unwrap();
        }
        let opus_res = provider.disconnect().await.unwrap();
        (wav_res, opus_res)
    }
    .with_subscriber(layer.subscriber())
    .await;

    assert_eq!(wav_res.as_deref(), Some("wav-path"));
    assert_eq!(opus_res.as_deref(), Some("opus-burst-path"));

    let base_url = server.base_url();
    let reqs = server.finish().await;
    assert_eq!(reqs.len(), 2);
    assert!(reqs[0].body.windows(4).any(|w| w == b"RIFF"));
    assert!(reqs[1].body.windows(4).any(|w| w == b"OggS"));
    assert!(
        reqs[1]
            .body
            .windows(expected_opus.bytes.len())
            .any(|w| w == expected_opus.bytes.as_slice()),
        "Cloud Opus upload (worker or fallback) did not preserve exact samples"
    );

    // 3. RetryAudio strips secrets for both Cloud (RetryAudio::for_cloud) and WhisperCompatProvider.
    // Note: CloudSttProvider does not yet override SttProvider::take_retry_audio() (reported as follow-up).
    let cloud_retry = RetryAudio::for_cloud(base_url, config.clone(), short_pcm.clone())
        .expect("expected RetryAudio::for_cloud");
    assert!(cloud_retry.config.api_key.is_empty());
    assert!(matches!(
        cloud_retry.kind(),
        RetryProviderKind::Cloud { .. }
    ));

    let mut whisper = WhisperCompatProvider::with_client(
        WhisperCompatConfig {
            provider_name: "openai-whisper".to_string(),
            endpoint: "http://127.0.0.1:9/v1/audio/transcriptions".to_string(),
            model: "whisper-1".to_string(),
            extra_fields: vec![],
            api_key_required: true,
        },
        test_http_client(),
    );
    whisper.connect(&base_stt_config(secret)).await.unwrap();
    whisper.send_audio(&short_pcm).await.unwrap();
    let whisper_retry = whisper
        .take_retry_audio()
        .expect("expected whisper RetryAudio");
    assert!(whisper_retry.config.api_key.is_empty());
    assert!(matches!(
        whisper_retry.kind(),
        RetryProviderKind::WhisperCompat(_)
    ));

    let events = layer.events();
    assert_no_secret_leakage(&events, &[secret, "wav-path", "opus-burst-path"]);
}
