use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, StreamTrait};
use cpal::Sample;
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, oneshot};

struct CaptureStartupNotifier {
    sender: Option<
        oneshot::Sender<std::result::Result<crate::recording_deadline::CaptureReadyAt, String>>,
    >,
}

struct CaptureStartupWaiter {
    receiver:
        oneshot::Receiver<std::result::Result<crate::recording_deadline::CaptureReadyAt, String>>,
}

fn capture_startup_channel() -> (CaptureStartupNotifier, CaptureStartupWaiter) {
    let (sender, receiver) = oneshot::channel();
    (
        CaptureStartupNotifier {
            sender: Some(sender),
        },
        CaptureStartupWaiter { receiver },
    )
}

impl CaptureStartupNotifier {
    fn ready(&mut self, ready_at: crate::recording_deadline::CaptureReadyAt) {
        if let Some(sender) = self.sender.take() {
            let _ = sender.send(Ok(ready_at));
        }
    }

    fn failed(&mut self, message: String) {
        if let Some(sender) = self.sender.take() {
            let _ = sender.send(Err(message));
        }
    }
}

impl CaptureStartupWaiter {
    async fn wait(self) -> std::result::Result<crate::recording_deadline::CaptureReadyAt, String> {
        self.receiver.await.unwrap_or_else(|_| {
            Err("Audio capture thread ended before reporting readiness".to_string())
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CaptureState {
    Idle,
    Starting,
    Recording,
}

fn initial_capture_state() -> CaptureState {
    CaptureState::Starting
}

fn start_capture_stream(
    state: &Mutex<CaptureState>,
    play: impl FnOnce() -> Result<()>,
) -> Result<()> {
    let mut current = state.lock().unwrap_or_else(|error| error.into_inner());
    if *current != CaptureState::Starting {
        return Err(anyhow::anyhow!("Audio capture startup cancelled"));
    }
    play()?;
    *current = CaptureState::Recording;
    Ok(())
}

fn retry_capture_startup(
    pending_stop: &std::sync::mpsc::Receiver<()>,
    mut capture: impl FnMut() -> Result<()>,
    retry_device_busy: bool,
) -> Result<()> {
    use std::sync::mpsc::RecvTimeoutError;
    use std::time::Duration;

    let mut result = capture();
    if !retry_device_busy {
        return result;
    }
    for delay_ms in [80, 200] {
        let device_busy = result
            .as_ref()
            .err()
            .and_then(|error| error.downcast_ref::<cpal::Error>())
            .is_some_and(|error| error.kind() == cpal::ErrorKind::DeviceBusy);
        if !device_busy {
            break;
        }
        tracing::debug!(
            delay_ms,
            "Retrying WASAPI input startup after a busy device"
        );
        if pending_stop.recv_timeout(Duration::from_millis(delay_ms))
            != Err(RecvTimeoutError::Timeout)
        {
            return Err(anyhow::anyhow!("Audio capture startup cancelled"));
        }
        result = capture();
    }
    result
}

#[derive(Debug, Clone)]
pub struct AudioConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub chunk_duration_ms: u32,
    /// Input device name chosen in settings; `None` records from the system default.
    pub device_name: Option<String>,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            channels: 1,
            chunk_duration_ms: 20,
            device_name: None,
        }
    }
}

impl AudioConfig {
    /// Default capture format recording from the microphone selected in settings.
    pub fn for_device(microphone_device: &str) -> Self {
        let name = microphone_device.trim();
        Self {
            device_name: (!name.is_empty()).then(|| name.to_string()),
            ..Self::default()
        }
    }
}

/// Maximum audio buffer size in samples before we stop accumulating.
/// ~24 MB of i16 samples ≈ 12.5 min at 16kHz mono, matching the STT provider limits.
pub const MAX_BUFFER_SAMPLES: usize = 12 * 1024 * 1024;
const AUDIO_CHANNEL_BUFFER_DURATION_MS: u32 = 60_000;
const DEFAULT_FLUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

fn audio_channel_capacity(config: &AudioConfig) -> usize {
    let chunk_duration_ms = config.chunk_duration_ms.max(1);
    AUDIO_CHANNEL_BUFFER_DURATION_MS.div_ceil(chunk_duration_ms) as usize
}

type SharedAudioTx = Arc<Mutex<Option<mpsc::Sender<Vec<u8>>>>>;

/// Handle to control audio capture running on a dedicated thread.
/// This is Send + Sync safe because it only holds channels and atomic state.
pub struct AudioCaptureHandle {
    device_name: Arc<Mutex<Option<String>>>,
    stop_tx: Option<std::sync::mpsc::Sender<()>>,
    startup_waiter: Option<CaptureStartupWaiter>,
    volume: Arc<Mutex<f32>>,
    status: CaptureStatus,
    synthetic_audio_tx: Option<SharedAudioTx>,
    synthetic_auto_close_on_stop: Option<Arc<std::sync::atomic::AtomicBool>>,
}

/// Deterministic controller for a synthetic [`AudioCaptureHandle`] used in tests
/// and async simulations.
pub struct SyntheticCaptureControl {
    startup_notifier: Mutex<Option<CaptureStartupNotifier>>,
    audio_tx: SharedAudioTx,
    auto_close_on_stop: Arc<std::sync::atomic::AtomicBool>,
    stop_rx: Mutex<std::sync::mpsc::Receiver<()>>,
    device_name: Arc<Mutex<Option<String>>>,
    volume: Arc<Mutex<f32>>,
    status: CaptureStatus,
}

impl SyntheticCaptureControl {
    /// Signal that capture startup succeeded at `ready_at`.
    pub fn mark_ready(&self, ready_at: crate::recording_deadline::CaptureReadyAt) {
        {
            let mut state = self
                .status
                .state
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if *state == CaptureState::Starting {
                *state = CaptureState::Recording;
            }
        }
        if let Some(mut notifier) = self
            .startup_notifier
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            notifier.ready(ready_at);
        }
    }

    /// Signal that capture startup failed before recording began.
    pub fn mark_startup_failed(&self, message: impl Into<String>) {
        let message = message.into();
        mark_capture_failed(&self.status, &self.volume, message.clone());
        if let Some(mut notifier) = self
            .startup_notifier
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            notifier.failed(message);
        }
    }

    /// Configure whether `AudioCaptureHandle::stop()` immediately closes the PCM channel.
    pub fn set_auto_close_on_stop(&self, auto_close: bool) {
        self.auto_close_on_stop
            .store(auto_close, std::sync::atomic::Ordering::SeqCst);
    }

    /// Attempt to push a PCM chunk without awaiting.
    pub fn try_send_chunk(
        &self,
        pcm: Vec<u8>,
    ) -> std::result::Result<(), mpsc::error::TrySendError<Vec<u8>>> {
        let sender = self
            .audio_tx
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone();
        match sender {
            Some(tx) => tx.try_send(pcm),
            None => Err(mpsc::error::TrySendError::Closed(pcm)),
        }
    }

    /// Push a PCM chunk asynchronously, returning `false` if the audio stream is closed.
    pub async fn send_chunk(&self, pcm: Vec<u8>) -> bool {
        let sender = self
            .audio_tx
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone();
        match sender {
            Some(tx) => tx.send(pcm).await.is_ok(),
            None => false,
        }
    }

    /// Close the PCM chunk channel (as when the real capture thread exits).
    pub fn close_audio(&self) {
        *self
            .audio_tx
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = None;
    }

    /// Inject a mid-recording capture failure into [`CaptureStatus`].
    pub fn inject_capture_error(&self, message: impl Into<String>) {
        mark_capture_failed(&self.status, &self.volume, message.into());
    }

    /// Update the synthetic microphone volume, heard-audio flag, and input freshness.
    pub fn set_volume(&self, level: f32, heard_audio: bool, fresh_input: bool) {
        *self
            .volume
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = level;
        self.status
            .heard_audio
            .store(heard_audio, std::sync::atomic::Ordering::SeqCst);
        self.status
            .synthetic_fresh_input
            .store(fresh_input, std::sync::atomic::Ordering::SeqCst);
        *self
            .status
            .last_input
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = None;
    }

    /// Set the reported input device name.
    pub fn set_device_name(&self, name: Option<String>) {
        *self
            .device_name
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = name;
    }

    /// Returns `true` once `AudioCaptureHandle::stop()` (or drop) has been called.
    pub fn is_stopped(&self) -> bool {
        let disconnected = matches!(
            self.stop_rx
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .try_recv(),
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        );
        disconnected || self.state() == CaptureState::Idle
    }

    pub fn state(&self) -> CaptureState {
        *self
            .status
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }
}

#[derive(Clone)]
pub struct CaptureStatus {
    state: Arc<Mutex<CaptureState>>,
    failure: Arc<Mutex<Option<String>>>,
    last_input: Arc<Mutex<Option<std::time::Instant>>>,
    synthetic_fresh_input: Arc<std::sync::atomic::AtomicBool>,
    heard_audio: Arc<std::sync::atomic::AtomicBool>,
    dropped_samples: Arc<std::sync::atomic::AtomicU64>,
    dropped_chunks: Arc<std::sync::atomic::AtomicU64>,
}

impl CaptureStatus {
    pub fn heard_audio(&self) -> bool {
        self.heard_audio.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn dropped_samples(&self) -> u64 {
        self.dropped_samples
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn dropped_chunks(&self) -> u64 {
        self.dropped_chunks
            .load(std::sync::atomic::Ordering::SeqCst)
    }

    fn record_dropped(&self, samples: usize, samples_per_chunk: usize) {
        if samples == 0 {
            return;
        }
        let chunk_size = samples_per_chunk.max(1);
        let chunks = samples.div_ceil(chunk_size) as u64;
        self.dropped_samples
            .fetch_add(samples as u64, std::sync::atomic::Ordering::SeqCst);
        self.dropped_chunks
            .fetch_add(chunks, std::sync::atomic::Ordering::SeqCst);
    }

    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(initial_capture_state())),
            failure: Arc::new(Mutex::new(None)),
            last_input: Arc::new(Mutex::new(None)),
            synthetic_fresh_input: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            heard_audio: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            dropped_samples: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            dropped_chunks: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        }
    }

    pub fn error(&self) -> Option<crate::error::AppError> {
        self.failure
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .as_ref()
            .map(|message| {
                crate::error::AppError::Config(format!("Audio capture failed: {message}"))
            })
    }
}

#[derive(Clone)]
pub struct CaptureMeter {
    volume: Arc<Mutex<f32>>,
    state: Arc<Mutex<CaptureState>>,
    last_input: Arc<Mutex<Option<std::time::Instant>>>,
    synthetic_fresh_input: Arc<std::sync::atomic::AtomicBool>,
    heard_audio: Arc<std::sync::atomic::AtomicBool>,
}

impl CaptureMeter {
    pub fn heard_audio(&self) -> bool {
        self.heard_audio.load(std::sync::atomic::Ordering::SeqCst)
    }

    pub fn fresh_level(&self) -> Option<f32> {
        if self
            .synthetic_fresh_input
            .load(std::sync::atomic::Ordering::SeqCst)
        {
            return self.level();
        }
        let last_input = self
            .last_input
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if !last_input.is_some_and(|updated| updated.elapsed() <= std::time::Duration::from_secs(1))
        {
            return None;
        }
        self.level()
    }

    pub fn level(&self) -> Option<f32> {
        if *self.state.lock().unwrap_or_else(|error| error.into_inner()) != CaptureState::Recording
        {
            return None;
        }
        Some(
            *self
                .volume
                .lock()
                .unwrap_or_else(|error| error.into_inner()),
        )
    }
}

impl AudioCaptureHandle {
    /// Create a synthetic capture handle with controllable startup readiness,
    /// PCM chunk streaming, capture errors, and meter state.
    pub fn synthetic_with_control(
        channel_capacity: usize,
    ) -> (Self, mpsc::Receiver<Vec<u8>>, SyntheticCaptureControl) {
        let (audio_tx, audio_rx) = mpsc::channel::<Vec<u8>>(channel_capacity.max(1));
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let volume = Arc::new(Mutex::new(0.0f32));
        let status = CaptureStatus::new();
        let (startup_notifier, startup_waiter) = capture_startup_channel();
        let device_name = Arc::new(Mutex::new(None));
        let shared_audio_tx = Arc::new(Mutex::new(Some(audio_tx)));
        let auto_close_on_stop = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let handle = Self {
            device_name: device_name.clone(),
            stop_tx: Some(stop_tx),
            startup_waiter: Some(startup_waiter),
            volume: volume.clone(),
            status: status.clone(),
            synthetic_audio_tx: Some(shared_audio_tx.clone()),
            synthetic_auto_close_on_stop: Some(auto_close_on_stop.clone()),
        };
        let control = SyntheticCaptureControl {
            startup_notifier: Mutex::new(Some(startup_notifier)),
            audio_tx: shared_audio_tx,
            auto_close_on_stop,
            stop_rx: Mutex::new(stop_rx),
            device_name,
            volume,
            status,
        };
        (handle, audio_rx, control)
    }

    #[cfg(test)]
    pub(crate) fn synthetic_recording() -> (Self, std::sync::mpsc::Receiver<()>) {
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        (
            Self {
                device_name: Arc::new(Mutex::new(None)),
                stop_tx: Some(stop_tx),
                startup_waiter: None,
                volume: Arc::new(Mutex::new(0.5)),
                status: CaptureStatus {
                    state: Arc::new(Mutex::new(CaptureState::Recording)),
                    failure: Arc::new(Mutex::new(None)),
                    last_input: Arc::new(Mutex::new(Some(std::time::Instant::now()))),
                    synthetic_fresh_input: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    heard_audio: Arc::new(std::sync::atomic::AtomicBool::new(true)),
                    dropped_samples: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                    dropped_chunks: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                },
                synthetic_audio_tx: None,
                synthetic_auto_close_on_stop: None,
            },
            stop_rx,
        )
    }

    /// Start audio capture on a dedicated thread. Returns a handle and a receiver for audio chunks.
    pub fn start(config: AudioConfig) -> Result<(Self, mpsc::Receiver<Vec<u8>>)> {
        let (audio_tx, audio_rx) = mpsc::channel::<Vec<u8>>(audio_channel_capacity(&config));
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let volume = Arc::new(Mutex::new(0.0f32));
        let status = CaptureStatus::new();
        let (mut startup_notifier, startup_waiter) = capture_startup_channel();

        let vol_clone = volume.clone();
        let status_clone = status.clone();
        let failed_status = status.clone();
        let failed_volume = volume.clone();
        let device_name = Arc::new(Mutex::new(None));
        let captured_device_name = device_name.clone();

        // Audio capture must run on a dedicated OS thread because cpal::Stream is !Send
        std::thread::spawn(move || {
            let result = retry_capture_startup(
                &stop_rx,
                || {
                    run_capture(
                        &config,
                        audio_tx.clone(),
                        &stop_rx,
                        vol_clone.clone(),
                        status_clone.clone(),
                        &mut startup_notifier,
                        captured_device_name.clone(),
                    )
                },
                cfg!(target_os = "windows"),
            );
            if let Err(e) = result {
                let error_kind = e.downcast_ref::<cpal::Error>().map(cpal::Error::kind);
                let message = format!("{e:#}");
                mark_capture_failed(&failed_status, &failed_volume, message.clone());
                startup_notifier.failed(message.clone());
                tracing::error!(?error_kind, "Audio capture thread error: {message}");
            }
        });

        Ok((
            Self {
                device_name,
                stop_tx: Some(stop_tx),
                startup_waiter: Some(startup_waiter),
                volume,
                status,
                synthetic_audio_tx: None,
                synthetic_auto_close_on_stop: None,
            },
            audio_rx,
        ))
    }

    /// Wait until the platform backend has opened the input stream and
    /// `play()` has succeeded. The CPAL boundary is shared by CoreAudio,
    /// WASAPI, ALSA and PipeWire, so callers do not need platform delays.
    pub async fn wait_until_ready(&mut self) -> Result<crate::recording_deadline::CaptureReadyAt> {
        let waiter = self
            .startup_waiter
            .take()
            .ok_or_else(|| anyhow::anyhow!("Audio capture readiness was already consumed"))?;
        waiter.wait().await.map_err(anyhow::Error::msg)
    }

    pub fn stop(&mut self) {
        // Signal the capture thread to stop
        self.stop_tx = None;
        if let (Some(tx), Some(auto_close)) =
            (&self.synthetic_audio_tx, &self.synthetic_auto_close_on_stop)
        {
            if auto_close.load(std::sync::atomic::Ordering::SeqCst) {
                *tx.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
        }
        *self.volume.lock().unwrap_or_else(|e| e.into_inner()) = 0.0;
        *self.status.state.lock().unwrap_or_else(|e| e.into_inner()) = CaptureState::Idle;
    }

    pub fn get_volume(&self) -> f32 {
        *self.volume.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn device_name(&self) -> Option<String> {
        self.device_name
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    pub fn meter(&self) -> CaptureMeter {
        CaptureMeter {
            volume: self.volume.clone(),
            state: self.status.state.clone(),
            last_input: self.status.last_input.clone(),
            synthetic_fresh_input: self.status.synthetic_fresh_input.clone(),
            heard_audio: self.status.heard_audio.clone(),
        }
    }

    pub fn state(&self) -> CaptureState {
        *self.status.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn status(&self) -> CaptureStatus {
        self.status.clone()
    }
}

impl Drop for AudioCaptureHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Phase-continuous linear-interpolation resampler across arbitrary callback boundaries.
struct StreamingResampler {
    from_rate: u32,
    to_rate: u32,
    input_base: u64,
    output_index: u64,
    prev_sample: Option<f32>,
}

impl StreamingResampler {
    fn new(from_rate: u32, to_rate: u32) -> Self {
        Self {
            from_rate,
            to_rate,
            input_base: 0,
            output_index: 0,
            prev_sample: None,
        }
    }

    fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() || self.from_rate == 0 || self.to_rate == 0 {
            return Vec::new();
        }
        if self.from_rate == self.to_rate {
            self.input_base += samples.len() as u64;
            self.output_index += samples.len() as u64;
            self.prev_sample = samples.last().copied();
            return samples.to_vec();
        }

        let from = u128::from(self.from_rate);
        let to = u128::from(self.to_rate);
        let input_end = self.input_base + samples.len() as u64;
        let est_out = ((samples.len() as u128 * to) / from) as usize + 2;
        let mut out = Vec::with_capacity(est_out);

        loop {
            let num = u128::from(self.output_index) * from;
            let global_idx = (num / to) as u64;
            let rem = (num % to) as u64;

            if rem == 0 {
                if global_idx >= input_end {
                    break;
                }
                let s = if global_idx >= self.input_base {
                    samples[(global_idx - self.input_base) as usize]
                } else {
                    self.prev_sample.unwrap_or(samples[0])
                };
                out.push(s);
            } else {
                if global_idx + 1 >= input_end {
                    break;
                }
                let s0 = if global_idx >= self.input_base {
                    samples[(global_idx - self.input_base) as usize]
                } else {
                    self.prev_sample.unwrap_or(samples[0])
                };
                let s1 = samples[(global_idx + 1 - self.input_base) as usize];
                let frac = rem as f64 / self.to_rate as f64;
                let interpolated = f64::from(s0) * (1.0 - frac) + f64::from(s1) * frac;
                out.push(interpolated as f32);
            }
            self.output_index += 1;
        }

        self.prev_sample = samples.last().copied();
        self.input_base = input_end;
        out
    }
}

struct InputDspState {
    pending_frame: Vec<f32>,
    resampler: StreamingResampler,
}

impl InputDspState {
    fn new(device_sample_rate: u32, target_rate: u32) -> Self {
        Self {
            pending_frame: Vec::new(),
            resampler: StreamingResampler::new(device_sample_rate, target_rate),
        }
    }

    fn downmix_chunk(
        &mut self,
        data: &[f32],
        device_channels: u16,
        target_channels: u16,
    ) -> Vec<f32> {
        if device_channels == 0 || target_channels == 0 || data.is_empty() {
            return Vec::new();
        }
        if device_channels <= target_channels || device_channels == 1 {
            return data.to_vec();
        }

        let ch = device_channels as usize;
        let total = self.pending_frame.len() + data.len();
        let complete_frames = total / ch;
        let mut mono = Vec::with_capacity(complete_frames);

        if self.pending_frame.is_empty() {
            let mut chunks = data.chunks_exact(ch);
            for frame in &mut chunks {
                mono.push(frame.iter().sum::<f32>() / ch as f32);
            }
            self.pending_frame.extend_from_slice(chunks.remainder());
        } else {
            let needed = ch - self.pending_frame.len();
            if data.len() < needed {
                self.pending_frame.extend_from_slice(data);
                return mono;
            }
            let sum = self.pending_frame.iter().sum::<f32>() + data[..needed].iter().sum::<f32>();
            mono.push(sum / ch as f32);
            self.pending_frame.clear();

            let mut chunks = data[needed..].chunks_exact(ch);
            for frame in &mut chunks {
                mono.push(frame.iter().sum::<f32>() / ch as f32);
            }
            self.pending_frame.extend_from_slice(chunks.remainder());
        }

        mono
    }

    fn flush_pending_frame(&mut self) -> Vec<f32> {
        if self.pending_frame.is_empty() {
            return Vec::new();
        }
        let sample = self.pending_frame.iter().sum::<f32>() / self.pending_frame.len() as f32;
        self.pending_frame.clear();
        self.resampler.process(&[sample])
    }
}

/// Resample audio from `from_rate` to `to_rate` (linear interpolation, mono).
pub fn downsample(samples: &[f32], from_rate: u32, to_rate: u32) -> Vec<f32> {
    if samples.is_empty() || from_rate == 0 || to_rate == 0 {
        return Vec::new();
    }
    if from_rate == to_rate {
        return samples.to_vec();
    }
    let mut resampler = StreamingResampler::new(from_rate, to_rate);
    resampler.process(samples)
}

/// Mix multi-channel audio down to mono by averaging channels.
pub fn to_mono(samples: &[f32], channels: u16) -> Vec<f32> {
    if channels == 0 || samples.is_empty() {
        return Vec::new();
    }
    if channels == 1 {
        return samples.to_vec();
    }
    let ch = channels as usize;
    samples
        .chunks(ch)
        .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
        .collect()
}

pub fn samples_to_f32<T>(samples: &[T]) -> Vec<f32>
where
    T: cpal::SizedSample,
    f32: cpal::FromSample<T>,
{
    samples.iter().copied().map(f32::from_sample).collect()
}

struct InputProcessingContext {
    status: CaptureStatus,
    device_channels: u16,
    target_channels: u16,
    samples_per_chunk: usize,
    sender: mpsc::Sender<Vec<u8>>,
    volume: Arc<Mutex<f32>>,
    buffer: Arc<Mutex<Vec<i16>>>,
    dsp: Arc<Mutex<InputDspState>>,
}

/// Headless audio DSP frame processor for deterministic simulation and testing
/// without opening a `cpal` audio device.
pub struct AudioFrameProcessor {
    context: InputProcessingContext,
}

impl AudioFrameProcessor {
    /// Create a new headless processor starting in [`CaptureState::Recording`].
    pub fn new(
        device_sample_rate: u32,
        device_channels: u16,
        config: &AudioConfig,
        channel_capacity: usize,
    ) -> (Self, mpsc::Receiver<Vec<u8>>) {
        let (sender, receiver) = mpsc::channel::<Vec<u8>>(channel_capacity.max(1));
        let status = CaptureStatus::new();
        *status
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = CaptureState::Recording;
        let samples_per_chunk =
            ((u64::from(config.sample_rate) * u64::from(config.chunk_duration_ms) / 1000) as usize)
                .max(1);
        let context = InputProcessingContext {
            status,
            device_channels,
            target_channels: config.channels,
            samples_per_chunk,
            sender,
            volume: Arc::new(Mutex::new(0.0)),
            buffer: Arc::new(Mutex::new(Vec::with_capacity(samples_per_chunk))),
            dsp: Arc::new(Mutex::new(InputDspState::new(
                device_sample_rate,
                config.sample_rate,
            ))),
        };
        (Self { context }, receiver)
    }

    pub fn push_f32(&self, samples: &[f32]) {
        process_input_samples(samples, &self.context);
    }

    pub fn push_i16(&self, samples: &[i16]) {
        let converted = samples_to_f32(samples);
        process_input_samples(&converted, &self.context);
    }

    pub fn flush(&self) {
        self.flush_with_timeout(DEFAULT_FLUSH_TIMEOUT);
    }

    pub fn flush_with_timeout(&self, timeout: std::time::Duration) {
        let trailing = self
            .context
            .dsp
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .flush_pending_frame();
        let mut buffer = self
            .context
            .buffer
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        append_resampled_to_buffer(
            &trailing,
            &mut buffer,
            self.context.samples_per_chunk,
            &self.context.status,
        );
        flush_remaining_samples_with_timeout(
            &mut buffer,
            self.context.samples_per_chunk,
            &self.context.sender,
            &self.context.status,
            timeout,
        );
    }

    pub fn meter(&self) -> CaptureMeter {
        CaptureMeter {
            volume: self.context.volume.clone(),
            state: self.context.status.state.clone(),
            last_input: self.context.status.last_input.clone(),
            synthetic_fresh_input: self.context.status.synthetic_fresh_input.clone(),
            heard_audio: self.context.status.heard_audio.clone(),
        }
    }

    pub fn status(&self) -> CaptureStatus {
        self.context.status.clone()
    }

    pub fn buffered_samples(&self) -> usize {
        self.context
            .buffer
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .len()
    }

    pub fn dropped_samples(&self) -> u64 {
        self.context.status.dropped_samples()
    }

    pub fn dropped_chunks(&self) -> u64 {
        self.context.status.dropped_chunks()
    }

    pub fn stop(&self) {
        *self
            .context
            .volume
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = 0.0;
        *self
            .context
            .status
            .state
            .lock()
            .unwrap_or_else(|error| error.into_inner()) = CaptureState::Idle;
    }
}

fn mark_capture_failed(status: &CaptureStatus, volume: &Mutex<f32>, message: String) {
    let mut state = status
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if *state == CaptureState::Idle {
        return;
    }
    let mut failure = status
        .failure
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    if failure.is_none() {
        *failure = Some(message);
    }
    *state = CaptureState::Idle;
    *volume.lock().unwrap_or_else(|error| error.into_inner()) = 0.0;
}

fn handle_input_stream_error(
    status: &CaptureStatus,
    volume: &Mutex<f32>,
    error: cpal::Error,
    wasapi: bool,
) {
    if wasapi && error.kind() == cpal::ErrorKind::Xrun {
        tracing::debug!("WASAPI input reported a recoverable buffer discontinuity");
        return;
    }
    mark_capture_failed(status, volume, error.to_string());
    tracing::error!(kind = ?error.kind(), "Audio capture error: {error}");
}

pub fn normalized_rms(data: &[f32]) -> f32 {
    if data.is_empty() {
        return 0.0;
    }

    let sum_sq: f64 = data
        .iter()
        .map(|&sample| {
            let sanitized = if sample.is_finite() {
                f64::from(sample.clamp(-1.0, 1.0))
            } else {
                0.0
            };
            sanitized * sanitized
        })
        .sum();
    let rms = (sum_sq / data.len() as f64).sqrt() as f32;
    if rms.is_finite() {
        rms.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn record_input_level(data: &[f32], status: &CaptureStatus, volume: &Mutex<f32>) {
    let level = normalized_rms(data);
    if let Ok(mut current) = volume.lock() {
        *current = level;
    }
    if data.is_empty() {
        return;
    }
    if level > 0.001 {
        status
            .heard_audio
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }
    *status
        .last_input
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = Some(std::time::Instant::now());
}

fn append_resampled_to_buffer(
    resampled: &[f32],
    buffer: &mut Vec<i16>,
    samples_per_chunk: usize,
    status: &CaptureStatus,
) {
    if resampled.is_empty() {
        return;
    }
    let available = MAX_BUFFER_SAMPLES.saturating_sub(buffer.len());
    let to_take = resampled.len().min(available);
    let dropped = resampled.len() - to_take;
    for &sample in &resampled[..to_take] {
        let pcm = if sample.is_finite() {
            (sample * 32767.0).clamp(-32768.0, 32767.0) as i16
        } else {
            0
        };
        buffer.push(pcm);
    }
    if dropped > 0 {
        status.record_dropped(dropped, samples_per_chunk);
        tracing::warn!(
            dropped_samples = dropped,
            max_buffer_samples = MAX_BUFFER_SAMPLES,
            "Audio capture buffer reached capacity; dropping incoming samples"
        );
    }
}

fn encode_pcm_chunk(samples: &[i16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(samples.len() * 2);
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

fn process_input_samples(data: &[f32], context: &InputProcessingContext) {
    if *context
        .status
        .state
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        == CaptureState::Idle
    {
        return;
    }
    // Calculate RMS volume from raw data
    record_input_level(data, &context.status, &context.volume);
    if data.is_empty() {
        return;
    }

    // Downmix to mono (carrying partial frames across callbacks) and resample phase-continuously
    let resampled = {
        let mut dsp = context
            .dsp
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let mono = dsp.downmix_chunk(data, context.device_channels, context.target_channels);
        dsp.resampler.process(&mono)
    };

    // Convert f32 to i16 PCM and buffer
    let mut buffer = context
        .buffer
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    append_resampled_to_buffer(
        &resampled,
        &mut buffer,
        context.samples_per_chunk,
        &context.status,
    );

    send_complete_chunks(
        &mut buffer,
        context.samples_per_chunk,
        &context.sender,
        &context.status,
    );
}

fn send_complete_chunks(
    buffer: &mut Vec<i16>,
    samples_per_chunk: usize,
    sender: &mpsc::Sender<Vec<u8>>,
    status: &CaptureStatus,
) {
    let chunk_size = samples_per_chunk.max(1);
    while buffer.len() >= chunk_size {
        match sender.try_reserve() {
            Ok(permit) => {
                let bytes = encode_pcm_chunk(&buffer[..chunk_size]);
                permit.send(bytes);
                buffer.drain(..chunk_size);
            }
            Err(mpsc::error::TrySendError::Full(())) => break,
            Err(mpsc::error::TrySendError::Closed(())) => {
                status.record_dropped(buffer.len(), chunk_size);
                buffer.clear();
                break;
            }
        }
    }
}

fn flush_remaining_samples(
    buffer: &mut Vec<i16>,
    samples_per_chunk: usize,
    sender: &mpsc::Sender<Vec<u8>>,
    status: &CaptureStatus,
) {
    flush_remaining_samples_with_timeout(
        buffer,
        samples_per_chunk,
        sender,
        status,
        DEFAULT_FLUSH_TIMEOUT,
    );
}

fn flush_remaining_samples_with_timeout(
    buffer: &mut Vec<i16>,
    samples_per_chunk: usize,
    sender: &mpsc::Sender<Vec<u8>>,
    status: &CaptureStatus,
    timeout: std::time::Duration,
) {
    let deadline = std::time::Instant::now() + timeout;
    let max_chunk_size = samples_per_chunk.max(1);
    while !buffer.is_empty() {
        let chunk_size = buffer.len().min(max_chunk_size);
        match sender.try_reserve() {
            Ok(permit) => {
                let bytes = encode_pcm_chunk(&buffer[..chunk_size]);
                permit.send(bytes);
                buffer.drain(..chunk_size);
            }
            Err(mpsc::error::TrySendError::Closed(())) => {
                status.record_dropped(buffer.len(), max_chunk_size);
                buffer.clear();
                break;
            }
            Err(mpsc::error::TrySendError::Full(())) => {
                if std::time::Instant::now() >= deadline {
                    let dropped = buffer.len();
                    status.record_dropped(dropped, max_chunk_size);
                    tracing::warn!(
                        dropped_samples = dropped,
                        dropped_chunks = dropped.div_ceil(max_chunk_size),
                        "Audio tail could not be delivered before shutdown: {} samples pending",
                        dropped
                    );
                    buffer.clear();
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }
}

fn build_input_stream_for_sample<T>(
    device: &cpal::Device,
    stream_config: &cpal::StreamConfig,
    context: InputProcessingContext,
) -> std::result::Result<cpal::Stream, cpal::Error>
where
    T: cpal::SizedSample,
    f32: cpal::FromSample<T>,
{
    let failure_status = context.status.clone();
    let failure_volume = context.volume.clone();
    device.build_input_stream(
        *stream_config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            let samples = samples_to_f32(data);
            process_input_samples(&samples, &context);
        },
        move |error| {
            handle_input_stream_error(
                &failure_status,
                &failure_volume,
                error,
                cfg!(target_os = "windows"),
            );
        },
        None,
    )
}

fn run_capture(
    config: &AudioConfig,
    sender: mpsc::Sender<Vec<u8>>,
    stop_rx: &std::sync::mpsc::Receiver<()>,
    volume: Arc<Mutex<f32>>,
    status: CaptureStatus,
    startup_notifier: &mut CaptureStartupNotifier,
    captured_device_name: Arc<Mutex<Option<String>>>,
) -> Result<()> {
    let (device, fell_back) = super::devices::select_input_device(config.device_name.as_deref())
        .ok_or_else(|| anyhow::anyhow!("No input device available"))?;
    if fell_back {
        tracing::info!("Selected microphone is unavailable; recording from the system default");
    }

    let device_description = device
        .description()
        .map(|description| description.name().to_string())
        .unwrap_or_else(|_| "Default microphone".to_string());
    tracing::info!("Using input device: {}", device_description);
    *captured_device_name
        .lock()
        .unwrap_or_else(|error| error.into_inner()) = device
        .description()
        .ok()
        .map(|description| description.name().to_string());

    // Use the device's default config instead of forcing 16kHz mono
    let default_config = device
        .default_input_config()
        .context("Could not read the microphone input format")?;
    let device_sample_rate = default_config.sample_rate();
    let device_channels = default_config.channels();
    let device_sample_format = default_config.sample_format();

    tracing::info!(
        "Device default config: {}Hz, {} channels, format: {:?}",
        device_sample_rate,
        device_channels,
        device_sample_format
    );

    let stream_config = cpal::StreamConfig {
        channels: device_channels,
        sample_rate: device_sample_rate,
        buffer_size: cpal::BufferSize::Default,
    };

    let target_rate = config.sample_rate;
    let target_channels = config.channels;
    let samples_per_chunk =
        ((u64::from(target_rate) * u64::from(config.chunk_duration_ms) / 1000) as usize).max(1);
    let buffer: Arc<Mutex<Vec<i16>>> = Arc::new(Mutex::new(Vec::with_capacity(samples_per_chunk)));
    let dsp = Arc::new(Mutex::new(InputDspState::new(
        device_sample_rate,
        target_rate,
    )));
    let final_buffer = buffer.clone();
    let final_dsp = dsp.clone();
    let final_sender = sender.clone();

    let processing_context = InputProcessingContext {
        status: status.clone(),
        device_channels,
        target_channels,
        samples_per_chunk,
        sender,
        volume,
        buffer,
        dsp,
    };

    let stream = match device_sample_format {
        cpal::SampleFormat::F32 => {
            build_input_stream_for_sample::<f32>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::F64 => {
            build_input_stream_for_sample::<f64>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::I8 => {
            build_input_stream_for_sample::<i8>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::I16 => {
            build_input_stream_for_sample::<i16>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::I24 => {
            build_input_stream_for_sample::<cpal::I24>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::I32 => {
            build_input_stream_for_sample::<i32>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::I64 => {
            build_input_stream_for_sample::<i64>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::U8 => {
            build_input_stream_for_sample::<u8>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::U16 => {
            build_input_stream_for_sample::<u16>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::U24 => {
            build_input_stream_for_sample::<cpal::U24>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::U32 => {
            build_input_stream_for_sample::<u32>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::U64 => {
            build_input_stream_for_sample::<u64>(&device, &stream_config, processing_context)
        }
        cpal::SampleFormat::DsdU8 | cpal::SampleFormat::DsdU16 | cpal::SampleFormat::DsdU32 => {
            return Err(anyhow::anyhow!(
                "Unsupported DSD input sample format: {device_sample_format}"
            ));
        }
        _ => {
            return Err(anyhow::anyhow!(
                "Unsupported input sample format: {device_sample_format}"
            ));
        }
    }
    .context("Could not open the microphone input stream")?;

    start_capture_stream(&status.state, || stream.play().map_err(anyhow::Error::from))
        .context("Could not start the microphone input stream")?;
    let capture_ready_at = crate::recording_deadline::CaptureReadyAt::now();
    startup_notifier.ready(capture_ready_at);
    tracing::info!(
        "Audio capture started (device: {}Hz {}ch -> target: {}Hz {}ch)",
        device_sample_rate,
        device_channels,
        target_rate,
        target_channels
    );

    // Block until stop signal (sender dropped)
    loop {
        match stop_rx.recv_timeout(std::time::Duration::from_millis(50)) {
            Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if *status
                    .state
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    == CaptureState::Idle
                {
                    break;
                }
            }
        }
    }

    // Stream is dropped here, stopping capture
    drop(stream);
    let trailing = final_dsp
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .flush_pending_frame();
    {
        let mut locked_buffer = final_buffer
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        append_resampled_to_buffer(&trailing, &mut locked_buffer, samples_per_chunk, &status);
        flush_remaining_samples(
            &mut locked_buffer,
            samples_per_chunk,
            &final_sender,
            &status,
        );
    }
    *status.state.lock().unwrap_or_else(|e| e.into_inner()) = CaptureState::Idle;
    tracing::info!("Audio capture stopped");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn brief_audio_activity_remains_latched_after_volume_returns_to_zero() {
        let status = CaptureStatus::new();
        let volume = Mutex::new(0.0);
        record_input_level(&[0.01, 0.01], &status, &volume);
        record_input_level(&[0.0, 0.0], &status, &volume);
        assert_eq!(*volume.lock().unwrap(), 0.0);
        assert!(status.heard_audio.load(std::sync::atomic::Ordering::SeqCst));
        let silent = CaptureStatus::new();
        record_input_level(&[0.0, 0.0], &silent, &volume);
        assert!(!silent.heard_audio.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[test]
    fn callback_activity_disarms_silent_stop_even_after_meter_returns_to_zero() {
        let status = CaptureStatus::new();
        *status.state.lock().unwrap() = CaptureState::Recording;
        let volume = Arc::new(Mutex::new(0.0));
        let meter = CaptureMeter {
            volume: volume.clone(),
            state: status.state.clone(),
            last_input: status.last_input.clone(),
            synthetic_fresh_input: status.synthetic_fresh_input.clone(),
            heard_audio: status.heard_audio.clone(),
        };
        let mut detection = super::super::initial_silence::InitialSilence::default();
        for sample in 1..=120 {
            if sample == 40 {
                record_input_level(&[0.01, 0.01], &status, &volume);
            }
            record_input_level(&[0.0, 0.0], &status, &volume);
            detection.observe_audio_activity(meter.heard_audio());
            assert!(!detection.observe_sample(
                Duration::from_millis(sample * 50),
                meter.fresh_level(),
                || panic!("callback activity must prevent a silent-stop key query"),
            ));
        }
        assert_eq!(meter.fresh_level(), Some(0.0));
        assert!(meter.heard_audio());
    }

    #[test]
    fn silence_meter_requires_recent_nonempty_audio_callback() {
        let (capture, _) = AudioCaptureHandle::synthetic_recording();
        let meter = capture.meter();
        assert_eq!(meter.fresh_level(), Some(0.5));
        *meter.last_input.lock().unwrap() = None;
        assert_eq!(meter.fresh_level(), None);
        assert_eq!(meter.level(), Some(0.5));
        *meter.last_input.lock().unwrap() =
            Some(std::time::Instant::now() - Duration::from_secs(2));
        assert_eq!(meter.fresh_level(), None);
        *meter.last_input.lock().unwrap() = Some(std::time::Instant::now());
        assert_eq!(meter.fresh_level(), Some(0.5));
    }

    #[test]
    fn wasapi_discontinuity_does_not_stop_capture_but_invalidation_does() {
        let status = CaptureStatus::new();
        *status.state.lock().unwrap() = CaptureState::Recording;
        let volume = Mutex::new(0.5);

        handle_input_stream_error(&status, &volume, cpal::ErrorKind::Xrun.into(), true);
        assert!(status.error().is_none());
        assert!(*status.state.lock().unwrap() == CaptureState::Recording);
        assert_eq!(*volume.lock().unwrap(), 0.5);

        handle_input_stream_error(
            &status,
            &volume,
            cpal::ErrorKind::StreamInvalidated.into(),
            true,
        );
        assert!(status.error().is_some());
        assert!(*status.state.lock().unwrap() == CaptureState::Idle);
        assert_eq!(*volume.lock().unwrap(), 0.0);
    }

    #[test]
    fn capture_startup_retries_a_transient_busy_device() {
        let (_stop_tx, stop_rx) = std::sync::mpsc::channel();
        let mut attempts = 0;
        retry_capture_startup(
            &stop_rx,
            || {
                attempts += 1;
                if attempts == 1 {
                    Err(
                        anyhow::Error::from(cpal::Error::from(cpal::ErrorKind::DeviceBusy))
                            .context("Could not open the microphone input stream"),
                    )
                } else {
                    Ok(())
                }
            },
            true,
        )
        .unwrap();
        assert_eq!(attempts, 2);
    }

    #[test]
    fn capture_startup_does_not_retry_a_permanently_unavailable_device() {
        let (_stop_tx, stop_rx) = std::sync::mpsc::channel();
        let mut attempts = 0;
        let error = retry_capture_startup(
            &stop_rx,
            || {
                attempts += 1;
                Err(cpal::Error::from(cpal::ErrorKind::DeviceNotAvailable).into())
            },
            true,
        )
        .unwrap_err();
        assert_eq!(attempts, 1);
        assert_eq!(
            error.downcast_ref::<cpal::Error>().unwrap().kind(),
            cpal::ErrorKind::DeviceNotAvailable
        );
    }

    #[test]
    fn cancelling_capture_startup_prevents_busy_device_retry() {
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        drop(stop_tx);
        let mut attempts = 0;
        let error = retry_capture_startup(
            &stop_rx,
            || {
                attempts += 1;
                Err(cpal::Error::from(cpal::ErrorKind::DeviceBusy).into())
            },
            true,
        )
        .unwrap_err();
        assert_eq!(attempts, 1);
        assert_eq!(error.to_string(), "Audio capture startup cancelled");
    }

    #[test]
    fn capture_failure_survives_stop_and_is_bound_to_its_recording() {
        let (stop_tx, _) = std::sync::mpsc::channel();
        let mut capture = AudioCaptureHandle {
            device_name: Arc::new(Mutex::new(None)),
            stop_tx: Some(stop_tx),
            startup_waiter: None,
            volume: Arc::new(Mutex::new(0.5)),
            status: CaptureStatus::new(),
            synthetic_audio_tx: None,
            synthetic_auto_close_on_stop: None,
        };
        let status = capture.status();
        mark_capture_failed(&status, &capture.volume, "device disconnected".into());
        capture.stop();
        drop(capture);

        let error = status
            .error()
            .expect("capture failure must survive shutdown");
        assert_eq!(
            error.to_string(),
            "Config error: Audio capture failed: device disconnected"
        );
        assert!(CaptureStatus::new().error().is_none());
    }

    #[test]
    fn ordinary_capture_stop_does_not_become_a_failure() {
        let (stop_tx, _) = std::sync::mpsc::channel();
        let mut capture = AudioCaptureHandle {
            device_name: Arc::new(Mutex::new(None)),
            stop_tx: Some(stop_tx),
            startup_waiter: None,
            volume: Arc::new(Mutex::new(0.5)),
            status: CaptureStatus::new(),
            synthetic_audio_tx: None,
            synthetic_auto_close_on_stop: None,
        };
        let status = capture.status();
        capture.stop();
        mark_capture_failed(&status, &capture.volume, "stream teardown".into());
        assert!(status.error().is_none());
    }

    #[test]
    fn capture_error_disables_meter_and_clears_its_level() {
        let state = Arc::new(Mutex::new(CaptureState::Recording));
        let status = CaptureStatus {
            state: state.clone(),
            failure: Arc::new(Mutex::new(None)),
            last_input: Arc::new(Mutex::new(None)),
            synthetic_fresh_input: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            heard_audio: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            dropped_samples: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            dropped_chunks: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        };
        let volume = Arc::new(Mutex::new(0.5));
        let meter = CaptureMeter {
            state: state.clone(),
            volume: volume.clone(),
            last_input: status.last_input.clone(),
            synthetic_fresh_input: status.synthetic_fresh_input.clone(),
            heard_audio: status.heard_audio.clone(),
        };
        mark_capture_failed(&status, &volume, "backend failed".into());
        assert_eq!(meter.level(), None);
        assert_eq!(*volume.lock().unwrap(), 0.0);
    }

    #[test]
    fn stopped_startup_never_plays_or_returns_to_recording() {
        let state = Mutex::new(CaptureState::Idle);
        let mut played = false;
        let result = start_capture_stream(&state, || {
            played = true;
            Ok(())
        });
        assert!(result.is_err());
        assert!(!played);
        assert_eq!(*state.lock().unwrap(), CaptureState::Idle);
    }

    #[test]
    fn failed_stream_start_keeps_capture_out_of_recording() {
        let state = Mutex::new(CaptureState::Starting);
        assert!(start_capture_stream(&state, || Err(anyhow::anyhow!("backend failed"))).is_err());
        assert_eq!(*state.lock().unwrap(), CaptureState::Starting);
    }

    #[test]
    fn dropping_capture_stops_its_meter_and_disconnects_the_worker() {
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        let capture = AudioCaptureHandle {
            device_name: Arc::new(Mutex::new(Some("USB".into()))),
            stop_tx: Some(stop_tx),
            startup_waiter: None,
            volume: Arc::new(Mutex::new(0.2)),
            status: CaptureStatus {
                state: Arc::new(Mutex::new(CaptureState::Recording)),
                failure: Arc::new(Mutex::new(None)),
                last_input: Arc::new(Mutex::new(Some(std::time::Instant::now()))),
                synthetic_fresh_input: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                heard_audio: Arc::new(std::sync::atomic::AtomicBool::new(true)),
                dropped_samples: Arc::new(std::sync::atomic::AtomicU64::new(0)),
                dropped_chunks: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            },
            synthetic_audio_tx: None,
            synthetic_auto_close_on_stop: None,
        };
        let meter = capture.meter();
        assert_eq!(meter.level(), Some(0.2));
        drop(capture);
        assert_eq!(meter.level(), None);
        assert_eq!(
            stop_rx.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Disconnected)
        );
    }

    #[tokio::test]
    async fn full_queue_preserves_pending_audio_until_it_can_be_sent() {
        let (sender, mut receiver) = mpsc::channel(1);
        let status = CaptureStatus::new();
        sender.try_send(vec![9, 0]).unwrap();
        let mut pending = vec![1_i16, 2];
        send_complete_chunks(&mut pending, 2, &sender, &status);
        assert_eq!(pending, vec![1, 2]);
        assert_eq!(status.dropped_samples(), 0);
        assert_eq!(receiver.recv().await.unwrap(), vec![9, 0]);
        send_complete_chunks(&mut pending, 2, &sender, &status);
        assert!(pending.is_empty());
        assert_eq!(receiver.recv().await.unwrap(), vec![1, 0, 2, 0]);
    }

    #[test]
    fn final_partial_chunk_is_sent_after_capture_stops() {
        let (sender, mut receiver) = mpsc::channel(2);
        let status = CaptureStatus::new();
        let mut pending = vec![1_i16, 2, 3];
        flush_remaining_samples(&mut pending, 2, &sender, &status);
        assert!(pending.is_empty());
        assert_eq!(status.dropped_samples(), 0);
        assert_eq!(receiver.try_recv().unwrap(), vec![1, 0, 2, 0]);
        assert_eq!(receiver.try_recv().unwrap(), vec![3, 0]);
    }

    #[test]
    fn shutdown_flush_waits_for_a_slow_consumer_and_preserves_order() {
        let (sender, mut receiver) = mpsc::channel(1);
        let status = CaptureStatus::new();
        sender.try_send(vec![9, 0]).unwrap();
        let consumer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            let mut received = Vec::new();
            while let Some(chunk) = receiver.blocking_recv() {
                received.push(chunk);
            }
            received
        });
        let mut pending = vec![1_i16, 2, 3];
        flush_remaining_samples(&mut pending, 2, &sender, &status);
        drop(sender);
        assert!(pending.is_empty());
        assert_eq!(status.dropped_samples(), 0);
        assert_eq!(
            consumer.join().unwrap(),
            vec![vec![9, 0], vec![1, 0, 2, 0], vec![3, 0]]
        );
    }

    #[test]
    fn closed_receiver_does_not_block_shutdown() {
        let (sender, receiver) = mpsc::channel(1);
        let status = CaptureStatus::new();
        drop(receiver);
        let mut pending = vec![1_i16, 2];
        send_complete_chunks(&mut pending, 2, &sender, &status);
        assert!(pending.is_empty());
        assert_eq!(status.dropped_samples(), 2);
        assert_eq!(status.dropped_chunks(), 1);
        pending.push(3);
        flush_remaining_samples(&mut pending, 2, &sender, &status);
        assert!(pending.is_empty());
        assert_eq!(status.dropped_samples(), 3);
        assert_eq!(status.dropped_chunks(), 2);
    }

    #[test]
    fn capture_does_not_report_recording_before_the_backend_is_ready() {
        assert_eq!(initial_capture_state(), CaptureState::Starting);
    }

    #[test]
    fn audio_config_for_device_treats_blank_names_as_system_default() {
        assert_eq!(AudioConfig::for_device("").device_name, None);
        assert_eq!(AudioConfig::for_device("   ").device_name, None);
        let usb = AudioConfig::for_device(" USB Mic ");
        assert_eq!(usb.device_name.as_deref(), Some("USB Mic"));
        assert_eq!(usb.sample_rate, 16000);
    }

    #[test]
    fn audio_queue_preserves_a_minute_while_the_provider_connects() {
        assert_eq!(audio_channel_capacity(&AudioConfig::default()), 3_000);
    }

    #[test]
    fn converts_f32_input_samples_without_changing_values() {
        assert_eq!(
            samples_to_f32(&[-1.0_f32, 0.0, 0.5, 1.0]),
            vec![-1.0, 0.0, 0.5, 1.0]
        );
    }

    #[test]
    fn converts_i16_input_samples_to_normalized_f32() {
        assert_eq!(
            samples_to_f32(&[i16::MIN, 0, i16::MAX]),
            vec![-1.0, 0.0, i16::MAX as f32 / 32768.0]
        );
    }

    #[test]
    fn converts_u16_input_samples_around_unsigned_equilibrium() {
        assert_eq!(
            samples_to_f32(&[u16::MIN, 32768, u16::MAX]),
            vec![-1.0, 0.0, (u16::MAX as f32 - 32768.0) / 32768.0]
        );
    }

    #[test]
    fn empty_input_reports_zero_volume() {
        assert_eq!(normalized_rms(&[]), 0.0);
    }

    #[test]
    fn non_finite_input_reports_zero_volume() {
        assert_eq!(normalized_rms(&[f32::NAN]), 0.0);
        assert_eq!(normalized_rms(&[f32::INFINITY]), 0.0);
    }

    #[tokio::test]
    async fn capture_startup_waits_for_the_backend_ready_signal() {
        let (_notifier, waiter) = capture_startup_channel();

        assert!(
            tokio::time::timeout(Duration::from_millis(20), waiter.wait())
                .await
                .is_err(),
            "capture startup completed before the backend reported readiness"
        );
    }

    #[tokio::test]
    async fn capture_startup_completes_after_the_backend_is_ready() {
        let (mut notifier, waiter) = capture_startup_channel();
        let ready_at = crate::recording_deadline::CaptureReadyAt::now();
        notifier.ready(ready_at);

        let observed = waiter.wait().await.unwrap();
        assert_eq!(observed.unix_millis, ready_at.unix_millis);
        assert_eq!(observed.monotonic, ready_at.monotonic);
    }

    #[tokio::test]
    async fn capture_startup_propagates_backend_failure() {
        let (mut notifier, waiter) = capture_startup_channel();
        notifier.failed("input device unavailable".to_string());

        assert_eq!(
            waiter.wait().await,
            Err("input device unavailable".to_string())
        );
    }

    #[tokio::test(start_paused = true)]
    async fn synthetic_capture_meter_fresh_level_stays_deterministic_across_paused_clock() {
        let (handle, _rx, control) = AudioCaptureHandle::synthetic_with_control(4);
        control.mark_ready(crate::recording_deadline::CaptureReadyAt::now());
        control.set_volume(0.0, false, true);
        let meter = handle.meter();
        assert_eq!(meter.fresh_level(), Some(0.0));

        tokio::time::advance(Duration::from_secs(10)).await;
        assert_eq!(meter.fresh_level(), Some(0.0));

        control.set_volume(0.25, true, false);
        assert_eq!(meter.fresh_level(), None);
        assert!(meter.heard_audio());
    }

    #[test]
    fn resampler_preserves_count_and_phase_across_48khz_and_44_1khz_callbacks() {
        for (from_rate, to_rate, expected_approx) in [
            (48_000_u32, 16_000_u32, 17_066.67_f64),
            (44_100, 16_000, 18_575.96),
        ] {
            let total_in = 100 * 512;
            let freq = 440.0_f64;
            let full_input: Vec<f32> = (0..total_in)
                .map(|i| {
                    let t = i as f64 / f64::from(from_rate);
                    (2.0 * std::f64::consts::PI * freq * t).sin() as f32 * 0.5
                })
                .collect();

            let single_shot = downsample(&full_input, from_rate, to_rate);

            let mut streaming = StreamingResampler::new(from_rate, to_rate);
            let mut chunked = Vec::new();
            for cb in full_input.chunks(512) {
                chunked.extend(streaming.process(cb));
            }

            assert_eq!(
                chunked, single_shot,
                "chunked resampling must be bit-for-bit identical to single-shot for {from_rate}->{to_rate}"
            );
            let diff = (chunked.len() as f64 - expected_approx).abs();
            assert!(
                diff <= 1.0,
                "expected ~{expected_approx} samples for {from_rate}->{to_rate}, got {}",
                chunked.len()
            );

            // Verify sine phase continuity across callback boundaries via AudioFrameProcessor.
            let config = AudioConfig {
                sample_rate: to_rate,
                channels: 1,
                chunk_duration_ms: 20,
                device_name: None,
            };
            let (processor, mut rx) = AudioFrameProcessor::new(from_rate, 1, &config, 256);
            for cb in full_input.chunks(512) {
                processor.push_f32(cb);
            }
            processor.flush_with_timeout(Duration::from_millis(50));
            let mut pcm_bytes = Vec::new();
            while let Ok(chunk) = rx.try_recv() {
                pcm_bytes.extend_from_slice(&chunk);
            }
            assert_eq!(pcm_bytes.len(), chunked.len() * 2);
            assert_eq!(processor.dropped_samples(), 0);
            assert_eq!(processor.buffered_samples(), 0);
        }
    }

    #[test]
    fn downsample_guards_zero_sample_rates_without_panicking() {
        assert!(downsample(&[0.1, 0.2, 0.3], 48_000, 0).is_empty());
        assert!(downsample(&[0.1, 0.2, 0.3], 0, 16_000).is_empty());
        assert!(downsample(&[], 48_000, 16_000).is_empty());

        let config = AudioConfig {
            sample_rate: 0,
            channels: 1,
            chunk_duration_ms: 20,
            device_name: None,
        };
        let (processor, mut rx) = AudioFrameProcessor::new(48_000, 1, &config, 4);
        processor.push_f32(&[0.5, 0.5, 0.5]);
        processor.flush_with_timeout(Duration::from_millis(10));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn to_mono_guards_zero_channels_and_does_not_attenuate_partial_frames() {
        assert!(to_mono(&[0.5, -0.5], 0).is_empty());
        assert_eq!(to_mono(&[0.25, 0.75], 1), vec![0.25, 0.75]);

        let mono = to_mono(&[0.2, 0.4, 0.8], 2);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.3).abs() < 1e-6);
        assert!((mono[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn frame_processor_carries_partial_interleaved_frames_and_flushes_trailing_unattenuated() {
        let config = AudioConfig {
            sample_rate: 16_000,
            channels: 1,
            chunk_duration_ms: 20,
            device_name: None,
        };
        let (processor, mut rx) = AudioFrameProcessor::new(16_000, 2, &config, 8);
        // 3 stereo samples: complete frame (0.2, 0.4) -> 0.3, partial [0.6] carried
        processor.push_f32(&[0.2, 0.4, 0.6]);
        // Next callback completes (0.6, 0.8) -> 0.7, then (0.5, 0.5) -> 0.5, then partial [0.8]
        processor.push_f32(&[0.8, 0.5, 0.5, 0.8]);
        processor.flush_with_timeout(Duration::from_millis(20));

        let mut samples = Vec::new();
        while let Ok(chunk) = rx.try_recv() {
            for &[lo, hi] in chunk.as_chunks::<2>().0 {
                samples.push(i16::from_le_bytes([lo, hi]));
            }
        }
        assert_eq!(samples.len(), 4);
        let expected = [0.3_f32, 0.7, 0.5, 0.8];
        for (got, exp) in samples.iter().zip(expected.iter()) {
            let exp_i16 = (exp * 32767.0) as i16;
            assert!((got - exp_i16).abs() <= 1, "expected ~{exp_i16}, got {got}");
        }
    }

    #[test]
    fn normalized_rms_clamps_before_squaring_and_isolates_non_finite_samples() {
        assert_eq!(normalized_rms(&[1e20_f32]), 1.0);
        assert_eq!(normalized_rms(&[-1e20_f32]), 1.0);
        assert_eq!(
            normalized_rms(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
            0.0
        );

        let rms_with_nan = normalized_rms(&[0.5, 0.5, 0.5, f32::NAN]);
        let expected = ((0.25_f64 * 3.0) / 4.0).sqrt() as f32;
        assert!((rms_with_nan - expected).abs() < 1e-6);

        let rms_with_inf = normalized_rms(&[0.5, f32::INFINITY]);
        let expected_inf = (0.25_f64 / 2.0).sqrt() as f32;
        assert!((rms_with_inf - expected_inf).abs() < 1e-6);
    }

    #[test]
    fn non_finite_garbage_alone_does_not_latch_heard_audio() {
        let config = AudioConfig::default();
        let (processor, _rx) = AudioFrameProcessor::new(16_000, 1, &config, 4);
        processor.push_f32(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        assert_eq!(processor.meter().level(), Some(0.0));
        assert!(!processor.status().heard_audio());
        assert!(!processor.meter().heard_audio());

        // Real speech mixed with a single NaN must still latch heard_audio.
        processor.push_f32(&[0.5, f32::NAN]);
        assert!(processor.meter().level().unwrap() > 0.3);
        assert!(processor.status().heard_audio());
        assert!(processor.meter().heard_audio());
    }

    #[test]
    fn buffer_overflow_and_flush_timeout_record_dropped_samples_and_chunks() {
        // Test MAX_BUFFER_SAMPLES overflow accounting directly without huge allocation churn.
        let status = CaptureStatus::new();
        let mut buffer = vec![0_i16; MAX_BUFFER_SAMPLES - 2];
        append_resampled_to_buffer(&[0.1, 0.2, 0.3, 0.4, 0.5], &mut buffer, 320, &status);
        assert_eq!(buffer.len(), MAX_BUFFER_SAMPLES);
        assert_eq!(status.dropped_samples(), 3);
        assert_eq!(status.dropped_chunks(), 1);

        // Test flush timeout drop accounting via AudioFrameProcessor.
        let config = AudioConfig {
            sample_rate: 16_000,
            channels: 1,
            chunk_duration_ms: 20, // 320 samples per chunk
            device_name: None,
        };
        let (processor, _rx) = AudioFrameProcessor::new(16_000, 1, &config, 1);
        // Push 2 full chunks + 100 trailing samples: 1st chunk fills channel, rest stays buffered.
        processor.push_i16(&vec![1000_i16; 740]);
        assert_eq!(processor.buffered_samples(), 420);
        assert_eq!(processor.dropped_samples(), 0);

        processor.flush_with_timeout(Duration::from_millis(15));
        assert_eq!(processor.buffered_samples(), 0);
        assert_eq!(processor.dropped_samples(), 420);
        assert_eq!(processor.dropped_chunks(), 2); // ceil(420 / 320) == 2

        processor.stop();
        assert_eq!(processor.meter().level(), None);
        // Pushing after stop is ignored.
        processor.push_f32(&[0.5; 320]);
        assert_eq!(processor.buffered_samples(), 0);
    }
}
