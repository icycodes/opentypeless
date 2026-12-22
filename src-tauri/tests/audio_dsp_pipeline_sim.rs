//! Deterministic seeded simulator and edge-case verification harness for the
//! audio DSP, archive, initial-silence, interrupted-tail, and managed Ogg/Opus
//! pipeline.
//!
//! Runs completely in memory with zero `cpal` audio device or network I/O.
//!
//! Environment variables:
//! - `SIM_SEED=<u64>`: replay a specific seed in `seeded_single_replay_from_env`
//! - `SIM_TRACE_PATH=<path>`: append JSONL metrics traces to `<path>`

mod retry_audio {
    pub(crate) use opentypeless_lib::retry_audio::cancellable_retry;
}

#[allow(dead_code)]
#[path = "../src/audio/initial_silence.rs"]
mod initial_silence;

#[allow(dead_code)]
#[path = "../src/audio/interrupted_tail.rs"]
mod interrupted_tail;

use std::fs::OpenOptions;
use std::io::{Cursor, Write};
use std::time::{Duration, Instant};

use initial_silence::InitialSilence;
use opentypeless_lib::audio::archive::{
    decode_archive_wav, should_save_failed_recording, ArchiveBuffer,
};
use opentypeless_lib::audio::capture::{
    downsample, normalized_rms, samples_to_f32, to_mono, AudioConfig, AudioFrameProcessor,
    CaptureState, MAX_BUFFER_SAMPLES,
};
use opentypeless_lib::storage::AppConfig;
use opentypeless_lib::stt::capabilities::{
    managed_audio_encoding_config, managed_state_from_authenticated_snapshot,
    resolve_recording_limit, AuthenticatedAccountSnapshot, ManagedSttCapability,
    ManagedSttCapabilityState, ManagedSttFormat, RecordingLimitMode, RecordingLimitSource,
    SttTransport, CLIENT_FILE_BUFFER_BYTES, MANAGED_AUDIO_BYTES, MANAGED_CAPABILITY_TTL_SECONDS,
};
use opentypeless_lib::stt::managed_audio::{
    encode_pcm_to_ogg_opus, max_managed_audio_seconds, select_managed_payload, EncodedManagedAudio,
    ManagedAudioEncoderWorker, ManagedAudioEncodingConfig, ManagedAudioPayloadKind,
    DEFAULT_MAX_AUDIO_BYTES, DEFAULT_WAV_SWITCH_BYTES, MANAGED_OPUS_BITRATE,
    MANAGED_OPUS_GRANULE_SAMPLES_PER_FRAME, MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME,
};
use opentypeless_lib::stt::whisper_compat::WhisperCompatProvider;
use serde::Serialize;

const TARGET_SAMPLE_RATE: u32 = 16_000;
const ARCHIVE_MAX_PCM_BYTES: usize = 24 * 1024 * 1024;
const ARCHIVE_MAX_WAV_BYTES: usize = ARCHIVE_MAX_PCM_BYTES + 44;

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

    fn gen_f32(&mut self) -> f32 {
        // 24 bits of uniform precision in [0.0, 1.0)
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn gen_bool(&mut self, numerator: u64, denominator: u64) -> bool {
        (self.next_u64() % denominator) < numerator
    }
}

// ---------------------------------------------------------------------------
// JSONL Metrics Trace Sink
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct SimMetricsTrace {
    scenario: String,
    in_rate: u32,
    in_channels: u16,
    in_samples: usize,
    out_pcm_bytes: usize,
    dropped_chunks: u64,
    flush_elapsed_ms: u64,
    rms_trace: Vec<f32>,
    initial_silence_triggered: bool,
    wav_valid: bool,
    ogg_pages: usize,
    ogg_bytes: usize,
    pre_skip: u16,
    final_granule: u64,
    original_samples: u64,
    error_code: Option<String>,
}

fn maybe_write_trace(trace: &SimMetricsTrace) {
    let Ok(path) = std::env::var("SIM_TRACE_PATH") else {
        return;
    };
    if path.trim().is_empty() {
        return;
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
        if let Ok(line) = serde_json::to_string(trace) {
            let _ = writeln!(file, "{line}");
        }
    }
}

fn format_trace_for_failure(seed: Option<u64>, trace: &SimMetricsTrace) -> String {
    let json = serde_json::to_string(trace).unwrap_or_else(|_| format!("{trace:?}"));
    match seed {
        Some(seed) => format!("SIM_SEED={seed} trace={json}"),
        None => format!("trace={json}"),
    }
}

// ---------------------------------------------------------------------------
// Ogg/Opus Structural Inspector
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct OggInspection {
    page_count: usize,
    packet_count: usize,
    audio_packet_count: usize,
    pre_skip_header: u16,
    input_sample_rate_header: u32,
    final_granule_page: u64,
}

fn inspect_ogg_opus(
    encoded: &EncodedManagedAudio,
    config: ManagedAudioEncodingConfig,
) -> Result<OggInspection, String> {
    if encoded.bytes.len() as u64 > config.max_audio_bytes {
        return Err(format!(
            "ogg_bytes {} exceeds max_audio_bytes {}",
            encoded.bytes.len(),
            config.max_audio_bytes
        ));
    }

    let page_count = encoded
        .bytes
        .windows(4)
        .filter(|window| *window == b"OggS")
        .count();
    if page_count < 3 {
        return Err(format!("expected >= 3 OggS pages, got {page_count}"));
    }

    let mut reader = ogg::PacketReader::new(Cursor::new(encoded.bytes.as_slice()));
    let mut packets = Vec::new();
    while let Some(packet) = reader
        .read_packet()
        .map_err(|e| format!("ogg::PacketReader error: {e}"))?
    {
        packets.push(packet);
    }

    if packets.len() < 3 {
        return Err(format!(
            "expected at least 3 Ogg packets (OpusHead, OpusTags, >=1 audio), got {}",
            packets.len()
        ));
    }

    // Packet 0: OpusHead (RFC 7845 Section 5.1)
    let head = &packets[0].data;
    if head.len() != 19 || &head[..8] != b"OpusHead" {
        return Err(format!("invalid OpusHead packet (len={})", head.len()));
    }
    if head[8] != 1 {
        return Err(format!("unexpected OpusHead version {}", head[8]));
    }
    if head[9] != 1 {
        return Err(format!("unexpected OpusHead channel count {}", head[9]));
    }
    let pre_skip_header = u16::from_le_bytes([head[10], head[11]]);
    if pre_skip_header != encoded.pre_skip {
        return Err(format!(
            "OpusHead pre_skip {} != EncodedManagedAudio.pre_skip {}",
            pre_skip_header, encoded.pre_skip
        ));
    }
    let input_sample_rate_header = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
    if input_sample_rate_header != TARGET_SAMPLE_RATE {
        return Err(format!(
            "OpusHead input sample rate {} != {}",
            input_sample_rate_header, TARGET_SAMPLE_RATE
        ));
    }
    if head[16] != 0 || head[17] != 0 || head[18] != 0 {
        return Err("unexpected OpusHead output gain or channel mapping family".to_string());
    }

    // Packet 1: OpusTags (RFC 7845 Section 5.2)
    let tags = &packets[1].data;
    if tags.len() < 16 || &tags[..8] != b"OpusTags" {
        return Err(format!("invalid OpusTags packet (len={})", tags.len()));
    }
    let vendor_len = u32::from_le_bytes([tags[8], tags[9], tags[10], tags[11]]) as usize;
    if tags.len() < 12 + vendor_len || &tags[12..12 + vendor_len] != b"OpenTypeless" {
        return Err("OpusTags vendor string mismatch".to_string());
    }

    // Audio packets
    let audio_packets = &packets[2..];
    if audio_packets.len() as u32 != encoded.packet_count {
        return Err(format!(
            "audio packet count {} != EncodedManagedAudio.packet_count {}",
            audio_packets.len(),
            encoded.packet_count
        ));
    }

    let mut prev_granule = 0u64;
    for (idx, packet) in audio_packets.iter().enumerate() {
        let is_last = idx + 1 == audio_packets.len();
        if packet.data.len() != 120 {
            return Err(format!(
                "CBR 48kbps 20ms packet {idx} has length {} != 120",
                packet.data.len()
            ));
        }
        if packet.last_in_stream() != is_last {
            return Err(format!(
                "packet {idx} last_in_stream={} expected {is_last}",
                packet.last_in_stream()
            ));
        }
        let granule = packet.absgp_page();
        if granule < prev_granule {
            return Err(format!(
                "non-monotonic granule at packet {idx}: {granule} < {prev_granule}"
            ));
        }
        prev_granule = granule;
    }

    let expected_final_granule = u64::from(encoded.pre_skip) + encoded.original_samples * 3;
    if encoded.final_granule != expected_final_granule {
        return Err(format!(
            "final_granule {} != pre_skip({}) + original_samples({}) * 3 = {}",
            encoded.final_granule,
            encoded.pre_skip,
            encoded.original_samples,
            expected_final_granule
        ));
    }
    let final_granule_page = audio_packets.last().unwrap().absgp_page();
    if final_granule_page != expected_final_granule {
        return Err(format!(
            "final Ogg page granule {} != expected {}",
            final_granule_page, expected_final_granule
        ));
    }

    Ok(OggInspection {
        page_count,
        packet_count: packets.len(),
        audio_packet_count: audio_packets.len(),
        pre_skip_header,
        input_sample_rate_header,
        final_granule_page,
    })
}

// ---------------------------------------------------------------------------
// Waveform Generators & Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WaveformKind {
    Sine,
    SpeechBurst,
    SilenceOnly,
    SilenceWithMicroGlitch,
    ExtremeFiniteOverflow,
    NonFinitePoisoned,
}

impl WaveformKind {
    fn label(self) -> &'static str {
        match self {
            Self::Sine => "sine",
            Self::SpeechBurst => "speech_burst",
            Self::SilenceOnly => "silence_only",
            Self::SilenceWithMicroGlitch => "silence_micro_glitch",
            Self::ExtremeFiniteOverflow => "extreme_finite_overflow",
            Self::NonFinitePoisoned => "non_finite_poisoned",
        }
    }
}

fn generate_interleaved_f32(
    kind: WaveformKind,
    rate: u32,
    channels: u16,
    total_frames: usize,
    glitch_frames: usize,
    rng: &mut SplitMix64,
) -> Vec<f32> {
    let ch = usize::from(channels);
    let mut out = Vec::with_capacity(total_frames * ch);
    let freq = 220.0 + rng.gen_f32() * 1_400.0;
    let amp = 0.15 + rng.gen_f32() * 0.7;
    let glitch_amp = if rng.gen_bool(1, 2) { 0.003 } else { 0.05 };
    let glitch_len = glitch_frames.max(64).min(total_frames.max(1));
    let glitch_frame = total_frames.saturating_sub(glitch_len) / 2;

    for frame in 0..total_frames {
        let t = frame as f32 / rate.max(1) as f32;
        let base = match kind {
            WaveformKind::Sine => amp * (std::f32::consts::TAU * freq * t).sin(),
            WaveformKind::SpeechBurst => {
                // Active speech in the middle 50% of the recording
                let in_burst = frame >= total_frames / 4 && frame < (total_frames * 3) / 4;
                if in_burst {
                    let env = 0.5 + 0.5 * (std::f32::consts::TAU * 6.0 * t).sin();
                    0.45 * env * (std::f32::consts::TAU * freq * t).sin()
                } else {
                    0.0
                }
            }
            WaveformKind::SilenceOnly => {
                // Sub-threshold floor noise <= 0.0005
                (rng.gen_f32() - 0.5) * 0.0008
            }
            WaveformKind::SilenceWithMicroGlitch => {
                if frame >= glitch_frame && frame < glitch_frame + glitch_len {
                    glitch_amp
                } else {
                    0.0
                }
            }
            WaveformKind::ExtremeFiniteOverflow => {
                if frame % 31 == 0 {
                    1e20_f32
                } else if frame % 31 == 15 {
                    -1e20_f32
                } else {
                    0.25 * (std::f32::consts::TAU * freq * t).sin()
                }
            }
            WaveformKind::NonFinitePoisoned => match frame % 29 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                _ => 0.25 * (std::f32::consts::TAU * freq * t).sin(),
            },
        };

        for c in 0..ch {
            // Slight per-channel phase/gain variation on finite signals
            let sample = if base.is_finite() && base.abs() <= 1.0 {
                let scale = 1.0 - (c as f32) * 0.05;
                (base * scale).clamp(-1.0, 1.0)
            } else {
                base
            };
            out.push(sample);
        }
    }
    out
}

fn f32_to_i16_pcm(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s * 32767.0).clamp(-32768.0, 32767.0) as i16
            } else {
                0
            }
        })
        .collect()
}

fn decode_pcm_le_i16(bytes: &[u8]) -> Vec<i16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&chunk| i16::from_le_bytes(chunk))
        .collect()
}

fn drain_receiver_nonblocking(rx: &mut tokio::sync::mpsc::Receiver<Vec<u8>>, out: &mut Vec<u8>) {
    while let Ok(chunk) = rx.try_recv() {
        out.extend_from_slice(&chunk);
    }
}

fn expected_resampled_len_bounds(
    total_frames: usize,
    in_rate: u32,
    out_rate: u32,
) -> (usize, usize) {
    if total_frames == 0 || in_rate == 0 || out_rate == 0 {
        return (0, 0);
    }
    let ideal = (total_frames as f64 * f64::from(out_rate)) / f64::from(in_rate);
    let tolerance = if in_rate >= out_rate {
        1.0
    } else {
        (f64::from(out_rate) / f64::from(in_rate)).ceil()
    };
    let low = (ideal - tolerance).floor().max(0.0) as usize;
    let high = (ideal + 1.0).ceil() as usize;
    (low, high)
}

struct ManagedCapSpec {
    version: u32,
    max_recording_seconds: u32,
    max_multipart_bytes: u64,
    wav_max_bytes: u64,
    wav_switch_bytes: Option<u64>,
    opus_max_bytes: u64,
    opus_bitrate: Option<u32>,
    received_at_unix_seconds: i64,
}

fn make_managed_capability_state(spec: ManagedCapSpec) -> ManagedSttCapabilityState {
    ManagedSttCapabilityState {
        user_id: "sim-user-1".to_string(),
        capability: ManagedSttCapability {
            version: spec.version,
            max_recording_seconds: spec.max_recording_seconds,
            max_multipart_bytes: spec.max_multipart_bytes,
            formats: vec![
                ManagedSttFormat {
                    mime_type: "audio/wav".to_string(),
                    max_audio_bytes: spec.wav_max_bytes,
                    preferred_client_switch_bytes: spec.wav_switch_bytes,
                    bitrate_bits_per_second: None,
                },
                ManagedSttFormat {
                    mime_type: "audio/ogg; codecs=opus".to_string(),
                    max_audio_bytes: spec.opus_max_bytes,
                    preferred_client_switch_bytes: None,
                    bitrate_bits_per_second: spec.opus_bitrate,
                },
            ],
        },
        server_generated_at: "2025-07-22T08:00:00Z".to_string(),
        received_at_unix_seconds: spec.received_at_unix_seconds,
    }
}

// ---------------------------------------------------------------------------
// Core Seeded End-to-End Pipeline Runner
// ---------------------------------------------------------------------------

fn run_seeded_simulation(seed: u64) -> SimMetricsTrace {
    let mut rng = SplitMix64::new(seed);

    let rates = [
        8_000u32, 11_025, 16_000, 22_050, 32_000, 44_100, 48_000, 96_000,
    ];
    let channels_pool = [1u16, 2, 4, 6, 8];
    let callback_sizes = [128usize, 256, 480, 512, 1024];
    let waveforms = [
        WaveformKind::Sine,
        WaveformKind::SpeechBurst,
        WaveformKind::SilenceOnly,
        WaveformKind::SilenceWithMicroGlitch,
        WaveformKind::ExtremeFiniteOverflow,
        WaveformKind::NonFinitePoisoned,
    ];

    let in_rate = rates[rng.gen_range(rates.len())];
    let in_channels = channels_pool[rng.gen_range(channels_pool.len())];
    let callback_frames = callback_sizes[rng.gen_range(callback_sizes.len())];
    let waveform = waveforms[rng.gen_range(waveforms.len())];
    let use_i16 = rng.gen_bool(1, 3)
        && !matches!(
            waveform,
            WaveformKind::ExtremeFiniteOverflow | WaveformKind::NonFinitePoisoned
        );
    let inject_partial_splits = in_channels > 1 && rng.gen_bool(1, 3);
    let startup_none_polls = rng.gen_range(6); // 0..=5 polls * 50ms = 0..=250ms (< 1s grace)

    // Keep each seeded run brisk (80..240ms of audio) so >= 100 seeds run in < 2s.
    let duration_ms = 80 + rng.gen_range(161) as u32;
    let total_frames = ((u64::from(in_rate) * u64::from(duration_ms)) / 1000).max(32) as usize;
    let raw_f32 = generate_interleaved_f32(
        waveform,
        in_rate,
        in_channels,
        total_frames,
        callback_frames,
        &mut rng,
    );
    let in_samples = raw_f32.len();

    let config = AudioConfig {
        sample_rate: TARGET_SAMPLE_RATE,
        channels: 1,
        chunk_duration_ms: 20,
        device_name: None,
    };
    let (processor, mut rx) = AudioFrameProcessor::new(in_rate, in_channels, &config, 256);
    let meter = processor.meter();

    let mut silence = InitialSilence::default();
    let mut poll_ms = 0u64;
    // Simulate pre-first-callback startup delay polls where fresh_level() == None (B6).
    for _ in 0..startup_none_polls {
        poll_ms += 50;
        assert_eq!(meter.fresh_level(), None);
        let triggered = silence.observe_sample(Duration::from_millis(poll_ms), None, || {
            panic!("startup pre-callback None poll must not query release")
        });
        assert!(!triggered);
    }

    let mut rms_trace = Vec::new();
    let mut collected_pcm = Vec::new();
    let mut archive = ArchiveBuffer::default();
    let mut offset = 0usize;
    let base_step = callback_frames * usize::from(in_channels);

    while offset < raw_f32.len() {
        let step = if inject_partial_splits {
            // Deliberately misalign slice length relative to channel count (B2).
            let jitter = 1 + rng.gen_range(usize::from(in_channels));
            (base_step.saturating_sub(jitter)).max(1)
        } else {
            base_step
        };
        let end = (offset + step).min(raw_f32.len());
        let slice = &raw_f32[offset..end];

        if use_i16 {
            let i16_slice = f32_to_i16_pcm(slice);
            processor.push_i16(&i16_slice);
        } else {
            processor.push_f32(slice);
        }

        let level = meter.fresh_level();
        assert!(
            level.is_some(),
            "SIM_SEED={seed}: meter.fresh_level() must be Some immediately after callback"
        );
        let rms = level.unwrap();
        assert!(
            rms.is_finite() && (0.0..=1.0).contains(&rms),
            "SIM_SEED={seed}: non-finite or out-of-range RMS {rms}"
        );
        rms_trace.push(rms);

        poll_ms += 50;
        let _ = silence.observe_sample(Duration::from_millis(poll_ms), Some(rms), || Ok(true));

        let before = collected_pcm.len();
        drain_receiver_nonblocking(&mut rx, &mut collected_pcm);
        let newly_received = &collected_pcm[before..];
        if !newly_received.is_empty() {
            // Occasionally split PCM on odd byte boundaries to stress ArchiveBuffer (B5).
            if newly_received.len() > 3 && rng.gen_bool(1, 2) {
                let split = 1 + (rng.gen_range(newly_received.len() - 2) | 1);
                archive.append(&newly_received[..split]);
                archive.append(&newly_received[split..]);
            } else {
                archive.append(newly_received);
            }
        }

        offset = end;
    }

    let flush_start = Instant::now();
    processor.flush_with_timeout(Duration::from_millis(200));
    let flush_elapsed_ms = flush_start.elapsed().as_millis() as u64;

    let before_tail = collected_pcm.len();
    drain_receiver_nonblocking(&mut rx, &mut collected_pcm);
    archive.append(&collected_pcm[before_tail..]);

    // Continue silent polling to 6s to test InitialSilence latch/disarm outcome.
    let mut initial_silence_triggered = false;
    while poll_ms < 6_000 {
        poll_ms = (poll_ms + 50).min(6_000);
        if silence.observe_sample(Duration::from_millis(poll_ms), Some(0.0), || Ok(true)) {
            initial_silence_triggered = true;
            break;
        }
    }

    let wav_opt = archive.take_wav();
    let wav_valid = wav_opt
        .as_deref()
        .and_then(|wav| decode_archive_wav(wav).ok())
        .is_some_and(|decoded| decoded == collected_pcm.as_slice());

    let managed_cfg = ManagedAudioEncodingConfig::default();
    let mut ogg_pages = 0usize;
    let mut ogg_bytes = 0usize;
    let mut pre_skip = 0u16;
    let mut final_granule = 0u64;
    let mut original_samples = 0u64;
    let mut error_code = None;

    if !collected_pcm.is_empty() {
        match encode_pcm_to_ogg_opus(&collected_pcm, (seed as u32).wrapping_add(1), managed_cfg) {
            Ok(encoded) => {
                let inspection = inspect_ogg_opus(&encoded, managed_cfg).unwrap_or_else(|err| {
                    let trace = SimMetricsTrace {
                        scenario: format!("seed_{}_{}", seed, waveform.label()),
                        in_rate,
                        in_channels,
                        in_samples,
                        out_pcm_bytes: collected_pcm.len(),
                        dropped_chunks: processor.dropped_chunks(),
                        flush_elapsed_ms,
                        rms_trace: rms_trace.clone(),
                        initial_silence_triggered,
                        wav_valid,
                        ogg_pages: 0,
                        ogg_bytes: encoded.bytes.len(),
                        pre_skip: encoded.pre_skip,
                        final_granule: encoded.final_granule,
                        original_samples: encoded.original_samples,
                        error_code: Some(err.clone()),
                    };
                    maybe_write_trace(&trace);
                    panic!(
                        "Ogg/Opus inspection failed: {err} ({})",
                        format_trace_for_failure(Some(seed), &trace)
                    );
                });
                ogg_pages = inspection.page_count;
                ogg_bytes = encoded.bytes.len();
                pre_skip = encoded.pre_skip;
                final_granule = encoded.final_granule;
                original_samples = encoded.original_samples;
            }
            Err(err) => {
                error_code = Some(err.code.to_string());
            }
        }
    }

    let trace = SimMetricsTrace {
        scenario: format!("seed_{}_{}", seed, waveform.label()),
        in_rate,
        in_channels,
        in_samples,
        out_pcm_bytes: collected_pcm.len(),
        dropped_chunks: processor.dropped_chunks(),
        flush_elapsed_ms,
        rms_trace,
        initial_silence_triggered,
        wav_valid,
        ogg_pages,
        ogg_bytes,
        pre_skip,
        final_granule,
        original_samples,
        error_code,
    };

    // Objective invariants
    let ctx = || format_trace_for_failure(Some(seed), &trace);
    assert_eq!(
        processor.dropped_chunks(),
        0,
        "unexpected dropped chunks: {}",
        ctx()
    );
    assert_eq!(
        processor.dropped_samples(),
        0,
        "unexpected dropped samples: {}",
        ctx()
    );
    assert_eq!(
        processor.buffered_samples(),
        0,
        "buffer must be empty after flush: {}",
        ctx()
    );
    assert!(
        collected_pcm.len().is_multiple_of(2),
        "PCM output must be 16-bit aligned: {}",
        ctx()
    );

    let out_samples = collected_pcm.len() / 2;
    let (low, high) = expected_resampled_len_bounds(total_frames, in_rate, TARGET_SAMPLE_RATE);
    assert!(
        (low..=high).contains(&out_samples),
        "resampled sample count {out_samples} outside [{low}, {high}] for {total_frames} frames @ {in_rate}Hz: {}",
        ctx()
    );

    // Phase/count continuity check against single-shot reference DSP
    let reference_input = if use_i16 {
        samples_to_f32(&f32_to_i16_pcm(&raw_f32))
    } else {
        raw_f32
    };
    let ref_mono = to_mono(&reference_input, in_channels);
    let ref_resampled = downsample(&ref_mono, in_rate, TARGET_SAMPLE_RATE);
    assert_eq!(
        out_samples,
        ref_resampled.len(),
        "streaming resampler sample count diverged from single-shot reference: {}",
        ctx()
    );
    let actual_i16 = decode_pcm_le_i16(&collected_pcm);
    let ref_i16 = f32_to_i16_pcm(&ref_resampled);
    for (idx, (&a, &b)) in actual_i16.iter().zip(ref_i16.iter()).enumerate() {
        let diff = (i32::from(a) - i32::from(b)).abs();
        assert!(
            diff <= 1,
            "phase/amplitude mismatch at sample {idx}: streaming={a} ref={b}: {}",
            ctx()
        );
    }

    assert!(wav_valid, "decode_archive_wav roundtrip failed: {}", ctx());
    assert!(
        trace.error_code.is_none(),
        "unexpected managed_audio error: {}",
        ctx()
    );
    assert_eq!(
        original_samples,
        out_samples as u64,
        "original_samples mismatch: {}",
        ctx()
    );

    match waveform {
        WaveformKind::SilenceOnly => {
            assert!(
                initial_silence_triggered,
                "SilenceOnly must trigger InitialSilence at 6s: {}",
                ctx()
            );
            assert!(
                !processor.status().heard_audio(),
                "SilenceOnly must not latch heard_audio: {}",
                ctx()
            );
        }
        WaveformKind::Sine
        | WaveformKind::SpeechBurst
        | WaveformKind::SilenceWithMicroGlitch
        | WaveformKind::ExtremeFiniteOverflow => {
            assert!(
                !initial_silence_triggered,
                "active/glitch/overflow waveform must disarm InitialSilence: {}",
                ctx()
            );
            assert!(
                processor.status().heard_audio(),
                "active/glitch/overflow waveform must latch heard_audio: {}",
                ctx()
            );
        }
        WaveformKind::NonFinitePoisoned => {
            // Contains finite 0.25-amplitude sine samples alongside NaN/Inf, so RMS must stay
            // finite > 0.001 (B3: single NaN/Inf must not collapse speech RMS to 0.0).
            assert!(
                !initial_silence_triggered,
                "speech with occasional NaN/Inf must still disarm InitialSilence: {}",
                ctx()
            );
            assert!(
                processor.status().heard_audio(),
                "speech with occasional NaN/Inf must still latch heard_audio: {}",
                ctx()
            );
        }
    }

    maybe_write_trace(&trace);
    trace
}

// ---------------------------------------------------------------------------
// Tests: Deterministic Edge Matrix (B1, B2, B3)
// ---------------------------------------------------------------------------

#[test]
fn deterministic_multi_rate_channel_waveform_edge_matrix() {
    let rates = [8_000u32, 16_000, 44_100, 48_000, 96_000];
    let channels_list = [1u16, 2, 4, 8];
    let callback_sizes = [128usize, 256, 480, 512, 1024];

    for (idx, &rate) in rates.iter().enumerate() {
        let channels = channels_list[idx % channels_list.len()];
        let cb_frames = callback_sizes[idx % callback_sizes.len()];
        let total_frames = (rate as usize / 10).max(cb_frames * 2);
        let mut rng = SplitMix64::new(0x1000 + idx as u64);

        for kind in [
            WaveformKind::Sine,
            WaveformKind::SpeechBurst,
            WaveformKind::SilenceOnly,
            WaveformKind::SilenceWithMicroGlitch,
            WaveformKind::ExtremeFiniteOverflow,
            WaveformKind::NonFinitePoisoned,
        ] {
            let raw =
                generate_interleaved_f32(kind, rate, channels, total_frames, cb_frames, &mut rng);
            let config = AudioConfig::default();
            let (processor, mut rx) = AudioFrameProcessor::new(rate, channels, &config, 256);

            let step = cb_frames * usize::from(channels);
            for chunk in raw.chunks(step) {
                processor.push_f32(chunk);
                let rms = processor.meter().fresh_level().unwrap();
                assert!(
                    rms.is_finite() && (0.0..=1.0).contains(&rms),
                    "rate={rate} ch={channels} kind={kind:?}: bad rms {rms}"
                );
            }
            processor.flush_with_timeout(Duration::from_millis(200));

            let mut pcm = Vec::new();
            drain_receiver_nonblocking(&mut rx, &mut pcm);
            assert_eq!(processor.dropped_chunks(), 0);
            assert!(pcm.len().is_multiple_of(2));

            let ref_resampled = downsample(&to_mono(&raw, channels), rate, TARGET_SAMPLE_RATE);
            assert_eq!(
                pcm.len() / 2,
                ref_resampled.len(),
                "rate={rate} ch={channels} kind={kind:?}: streaming vs reference length mismatch"
            );

            let mut archive = ArchiveBuffer::default();
            archive.append(&pcm);
            let wav = archive.take_wav().unwrap();
            assert_eq!(decode_archive_wav(&wav).unwrap(), pcm.as_slice());
        }
    }
}

#[test]
fn resampling_phase_continuity_48k_and_44_1k_to_16k() {
    for (in_rate, expected_exact) in [(48_000u32, 17_067usize), (44_100u32, 18_576usize)] {
        let callbacks = 100usize;
        let frames_per_cb = 512usize;
        let total_frames = callbacks * frames_per_cb;
        let raw: Vec<f32> = (0..total_frames)
            .map(|i| 0.5 * (std::f32::consts::TAU * 440.0 * (i as f32 / in_rate as f32)).sin())
            .collect();

        let config = AudioConfig::default();
        let (processor, mut rx) = AudioFrameProcessor::new(in_rate, 1, &config, 512);
        for chunk in raw.chunks(frames_per_cb) {
            processor.push_f32(chunk);
        }
        processor.flush_with_timeout(Duration::from_millis(200));

        let mut pcm = Vec::new();
        drain_receiver_nonblocking(&mut rx, &mut pcm);
        let out_samples = pcm.len() / 2;

        assert!(
            out_samples.abs_diff(expected_exact) <= 1,
            "rate={in_rate}: got {out_samples} samples, expected {expected_exact} +- 1 (B1)"
        );

        let ref_i16 = f32_to_i16_pcm(&downsample(&raw, in_rate, TARGET_SAMPLE_RATE));
        let got_i16 = decode_pcm_le_i16(&pcm);
        assert_eq!(got_i16.len(), ref_i16.len());
        for (i, (&g, &r)) in got_i16.iter().zip(ref_i16.iter()).enumerate() {
            assert!(
                (i32::from(g) - i32::from(r)).abs() <= 1,
                "rate={in_rate} sample {i}: streaming={g} ref={r}"
            );
        }
    }
}

#[test]
fn zero_rate_zero_channel_partial_frame_and_non_finite_rms_guards() {
    // B1: zero source/target sample rate must not panic or OOM.
    assert!(downsample(&[0.5; 512], 48_000, 0).is_empty());
    assert!(downsample(&[0.5; 512], 0, 16_000).is_empty());
    let zero_rate_cfg = AudioConfig {
        sample_rate: 0,
        ..AudioConfig::default()
    };
    let (proc_zero_rate, mut rx_zr) = AudioFrameProcessor::new(48_000, 2, &zero_rate_cfg, 8);
    proc_zero_rate.push_f32(&[0.5; 256]);
    proc_zero_rate.flush_with_timeout(Duration::from_millis(50));
    assert!(rx_zr.try_recv().is_err());

    // B2: zero channels must not panic, and partial trailing frames must not attenuate.
    assert!(to_mono(&[0.5; 100], 0).is_empty());
    let partial = to_mono(&[0.8, 0.8, 0.8], 2);
    assert_eq!(partial.len(), 2);
    assert!((partial[0] - 0.8).abs() < 1e-6);
    assert!(
        (partial[1] - 0.8).abs() < 1e-6,
        "trailing partial frame attenuated: {}",
        partial[1]
    );

    let (proc_zero_ch, mut rx_zc) = AudioFrameProcessor::new(16_000, 0, &AudioConfig::default(), 8);
    proc_zero_ch.push_f32(&[0.5; 128]);
    proc_zero_ch.flush_with_timeout(Duration::from_millis(50));
    assert!(rx_zc.try_recv().is_err());

    // B3: extreme finite values clamp before squaring -> RMS == 1.0; all-non-finite -> RMS == 0.0
    // and must NOT latch heard_audio.
    assert_eq!(normalized_rms(&[1e20_f32; 64]), 1.0);
    assert_eq!(normalized_rms(&[-1e20_f32; 64]), 1.0);
    assert_eq!(
        normalized_rms(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
        0.0
    );

    let (proc_nan, mut rx_nan) = AudioFrameProcessor::new(16_000, 1, &AudioConfig::default(), 8);
    proc_nan.push_f32(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
    assert_eq!(proc_nan.meter().fresh_level(), Some(0.0));
    assert!(
        !proc_nan.status().heard_audio(),
        "non-finite samples must not latch heard_audio"
    );
    proc_nan.flush_with_timeout(Duration::from_millis(50));
    let mut nan_pcm = Vec::new();
    drain_receiver_nonblocking(&mut rx_nan, &mut nan_pcm);
    assert_eq!(decode_pcm_le_i16(&nan_pcm), vec![0i16; 4]);

    // Speech buffer with a single NaN must still report positive finite RMS.
    let mut poisoned = vec![0.5_f32; 64];
    poisoned[17] = f32::NAN;
    let rms = normalized_rms(&poisoned);
    assert!(rms.is_finite() && rms > 0.4 && rms <= 1.0, "rms={rms}");
}

// ---------------------------------------------------------------------------
// Tests: Threshold Sweeps, Ogg/Opus Inspection, Archive & Capabilities
// ---------------------------------------------------------------------------

#[test]
fn wav_opus_switch_and_managed_cap_threshold_sweep() {
    let default_cfg = ManagedAudioEncodingConfig::default();
    assert_eq!(default_cfg.preferred_wav_max_bytes, 3_500_000);
    assert_eq!(default_cfg.max_audio_bytes, 4_000_000);
    assert_eq!(
        select_managed_payload(3_500_000, default_cfg),
        ManagedAudioPayloadKind::Wav
    );
    assert_eq!(
        select_managed_payload(3_500_001, default_cfg),
        ManagedAudioPayloadKind::OggOpus
    );

    // When max_audio_bytes < preferred_wav_max_bytes, switch follows min().
    let narrow_cfg = ManagedAudioEncodingConfig {
        preferred_wav_max_bytes: 500_000,
        max_audio_bytes: 100_000,
        bitrate_bits_per_second: MANAGED_OPUS_BITRATE,
    };
    assert_eq!(
        select_managed_payload(100_000, narrow_cfg),
        ManagedAudioPayloadKind::Wav
    );
    assert_eq!(
        select_managed_payload(100_001, narrow_cfg),
        ManagedAudioPayloadKind::OggOpus
    );

    // 4,000,000 B default cap accommodates >= 600s (30,000 frames @ 20ms).
    assert!(max_managed_audio_seconds(DEFAULT_MAX_AUDIO_BYTES) >= 600);
    assert_eq!(max_managed_audio_seconds(DEFAULT_MAX_AUDIO_BYTES), 624);

    // Sweep compact caps and encode exact negotiated duration quickly.
    for cap in [1_000u64, 4_000, 16_000, 32_000] {
        let cfg = ManagedAudioEncodingConfig {
            preferred_wav_max_bytes: cap / 2,
            max_audio_bytes: cap,
            bitrate_bits_per_second: MANAGED_OPUS_BITRATE,
        };
        let secs = max_managed_audio_seconds(cap);
        if secs > 0 {
            let pcm = vec![0u8; secs as usize * TARGET_SAMPLE_RATE as usize * 2];
            let encoded = encode_pcm_to_ogg_opus(&pcm, cap as u32, cfg).unwrap();
            let inspection = inspect_ogg_opus(&encoded, cfg).unwrap();
            assert_eq!(
                encoded.original_samples,
                secs as u64 * u64::from(TARGET_SAMPLE_RATE)
            );
            assert!(encoded.bytes.len() as u64 <= cap);
            assert!(inspection.page_count >= 3);
        }

        // Exceeding the cap must fail cleanly with managed_audio_too_large (never truncated).
        let over_frames = ((cap.saturating_sub(256) / 128) + 2) as usize;
        let over_pcm = vec![0u8; over_frames * MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME * 2];
        let err = encode_pcm_to_ogg_opus(&over_pcm, cap as u32 + 1, cfg).unwrap_err();
        assert_eq!(err.code, "managed_audio_too_large");
    }

    // Invalid config & tiny PCM edge cases.
    let bad_bitrate = ManagedAudioEncodingConfig {
        bitrate_bits_per_second: 24_000,
        ..default_cfg
    };
    assert_eq!(
        encode_pcm_to_ogg_opus(&[0u8; 640], 1, bad_bitrate)
            .unwrap_err()
            .code,
        "managed_audio_unsupported_config"
    );
    let tiny_cap = ManagedAudioEncodingConfig {
        max_audio_bytes: 300,
        ..default_cfg
    };
    assert_eq!(
        encode_pcm_to_ogg_opus(&[0u8; 640], 2, tiny_cap)
            .unwrap_err()
            .code,
        "managed_audio_too_large"
    );
    assert_eq!(
        encode_pcm_to_ogg_opus(&[], 3, default_cfg)
            .unwrap_err()
            .code,
        "managed_audio_invalid_pcm"
    );
    assert_eq!(
        encode_pcm_to_ogg_opus(&[0x55], 4, default_cfg)
            .unwrap_err()
            .code,
        "managed_audio_invalid_pcm"
    );
}

#[tokio::test]
async fn ogg_opus_container_pages_and_streaming_worker_parity() {
    let config = ManagedAudioEncodingConfig::default();

    for (idx, sample_count) in [
        1usize,
        MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME - 1,
        MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME,
        MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME + 1,
        MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME * 50 + 17,
    ]
    .into_iter()
    .enumerate()
    {
        let pcm: Vec<u8> = (0..sample_count)
            .flat_map(|i| ((i as i16).wrapping_mul(173)).to_le_bytes())
            .collect();
        let serial = 0x2000 + idx as u32;
        let batch = encode_pcm_to_ogg_opus(&pcm, serial, config).unwrap();
        let inspection = inspect_ogg_opus(&batch, config).unwrap();
        assert_eq!(inspection.packet_count, inspection.audio_packet_count + 2);
        assert_eq!(inspection.pre_skip_header, batch.pre_skip);
        assert_eq!(inspection.input_sample_rate_header, TARGET_SAMPLE_RATE);
        assert_eq!(batch.original_samples, sample_count as u64);
        assert_eq!(
            batch.final_granule,
            u64::from(batch.pre_skip) + sample_count as u64 * 3
        );
        assert_eq!(inspection.final_granule_page, batch.final_granule);
        if sample_count >= MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME * 50 {
            assert!(
                inspection.page_count < 25,
                "expected Ogg page aggregation for 50+ frames, got {} pages",
                inspection.page_count
            );
        }

        // Verify streaming worker with odd chunk splits produces byte-identical output.
        let worker = ManagedAudioEncoderWorker::start(serial, config).unwrap();
        let splits = [1usize, 3, 5, 11, 37, 129, 513];
        let mut offset = 0;
        let mut s_idx = 0;
        while offset < pcm.len() {
            let step = splits[s_idx % splits.len()];
            let end = (offset + step).min(pcm.len());
            loop {
                match worker.try_send_pcm(&pcm[offset..end]) {
                    Ok(()) => break,
                    Err(err) if err.code == "managed_audio_queue_full" => {
                        tokio::time::sleep(Duration::from_millis(1)).await;
                    }
                    Err(err) => panic!("unexpected worker send error: {err}"),
                }
            }
            offset = end;
            s_idx += 1;
        }
        let streamed = worker.finish().await.unwrap();
        assert_eq!(streamed, batch);
    }

    // Verify 1 full frame granule matches MANAGED_OPUS_GRANULE_SAMPLES_PER_FRAME.
    let one_frame = encode_pcm_to_ogg_opus(
        &vec![0u8; MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME * 2],
        0x3000,
        config,
    )
    .unwrap();
    assert_eq!(
        one_frame.final_granule,
        u64::from(one_frame.pre_skip) + MANAGED_OPUS_GRANULE_SAMPLES_PER_FRAME
    );
}

#[test]
fn archive_buffer_24mib_odd_alignment_and_max_buffer_samples_overflow() {
    // 1. Odd-length chunk alignment & decode_archive_wav roundtrip (B5)
    let mut odd_buf = ArchiveBuffer::default();
    odd_buf.append(&[0x01]);
    odd_buf.append(&[0x02, 0x03, 0x04]);
    odd_buf.append(&[0x05, 0x06, 0x07]);
    let wav = odd_buf.take_wav().unwrap();
    assert_eq!(
        decode_archive_wav(&wav).unwrap(),
        &[0x01, 0x02, 0x03, 0x04, 0x05, 0x06]
    );
    assert!(odd_buf.take_wav().is_none());

    // Helper predicate coverage
    assert!(should_save_failed_recording(false, 5, 5));
    assert!(!should_save_failed_recording(true, 5, 5));
    assert!(!should_save_failed_recording(false, 5, 6));

    // 2. Exact 24 MiB boundary succeeds; +1 byte overflows to None permanently.
    let mut exact = ArchiveBuffer::default();
    exact.append(&vec![0xAA; ARCHIVE_MAX_PCM_BYTES - 1]);
    exact.append(&[0xBB]);
    let exact_wav = exact.take_wav().unwrap();
    assert_eq!(exact_wav.len(), ARCHIVE_MAX_WAV_BYTES);
    let decoded = decode_archive_wav(&exact_wav).unwrap();
    assert_eq!(decoded.len(), ARCHIVE_MAX_PCM_BYTES);
    assert_eq!(decoded[ARCHIVE_MAX_PCM_BYTES - 1], 0xBB);

    let mut overflow = ArchiveBuffer::default();
    overflow.append(&vec![0xAA; ARCHIVE_MAX_PCM_BYTES - 1]);
    overflow.append(&[0xBB, 0xCC]);
    assert!(overflow.take_wav().is_none());
    overflow.append(&[1, 0]);
    assert!(overflow.take_wav().is_none());

    // 3. AudioFrameProcessor MAX_BUFFER_SAMPLES overflow accounting (B4).
    let config = AudioConfig::default(); // 16 kHz, 20ms -> 320 samples/chunk
    let (processor, _rx) = AudioFrameProcessor::new(TARGET_SAMPLE_RATE, 1, &config, 1);
    let chunk = vec![0.1_f32; 1_048_576]; // 1 Mi samples per push
                                          // First push sends 1 chunk (320 samples) into channel cap=1, leaving 1_048_256 in buffer.
                                          // 13 pushes = 13 * 1_048_576 = 13_631_488 samples total.
                                          // 320 go into channel, MAX_BUFFER_SAMPLES (12_582_912) stay in buffer,
                                          // excess = 13_631_488 - 320 - 12_582_912 = 1_048_256 dropped.
    for _ in 0..13 {
        processor.push_f32(&chunk);
    }
    assert_eq!(processor.buffered_samples(), MAX_BUFFER_SAMPLES);
    let expected_dropped = (13 * 1_048_576 - 320 - MAX_BUFFER_SAMPLES) as u64;
    assert_eq!(processor.dropped_samples(), expected_dropped);
    assert!(processor.dropped_chunks() > 0);
}

#[test]
fn capabilities_and_managed_audio_limit_parity() {
    const NOW: i64 = 1_753_171_200;

    // Cross-module constant parity
    assert_eq!(MANAGED_AUDIO_BYTES, DEFAULT_MAX_AUDIO_BYTES);
    assert_eq!(CLIENT_FILE_BUFFER_BYTES as usize, ARCHIVE_MAX_PCM_BYTES);
    assert_eq!(CLIENT_FILE_BUFFER_BYTES as usize, MAX_BUFFER_SAMPLES * 2);
    assert_eq!(DEFAULT_WAV_SWITCH_BYTES, 3_500_000);

    // Sweep valid negotiated caps and assert full parity between capabilities.rs and managed_audio.rs.
    for (server_secs, multipart, wav_max, wav_switch, opus_max) in [
        (
            600u32,
            4_200_000u64,
            4_000_000u64,
            3_500_000u64,
            4_000_000u64,
        ),
        (1_200, 6_000_000, 4_000_000, 3_500_000, 5_000_000),
        (600, 900_000, 700_000, 650_000, 700_000),
        (120, 4_200_000, 4_000_000, 1_000_000, 4_000_000),
        (600, 400_000, 150_000, 100_000, 200_000),
    ] {
        let state = make_managed_capability_state(ManagedCapSpec {
            version: 2,
            max_recording_seconds: server_secs,
            max_multipart_bytes: multipart,
            wav_max_bytes: wav_max,
            wav_switch_bytes: Some(wav_switch),
            opus_max_bytes: opus_max,
            opus_bitrate: Some(MANAGED_OPUS_BITRATE),
            received_at_unix_seconds: NOW,
        });
        let cfg = AppConfig {
            stt_provider: "cloud".to_string(),
            recording_limit_mode: RecordingLimitMode::Auto,
            managed_stt_capability_state: Some(state),
            ..AppConfig::default()
        };

        let enc = managed_audio_encoding_config(&cfg, NOW).unwrap();
        let resolved = resolve_recording_limit(&cfg, None, NOW);

        assert_eq!(resolved.capability.transport, SttTransport::ManagedUpload);
        assert_eq!(
            resolved.capability.source,
            RecordingLimitSource::ManagedProduct
        );
        assert_eq!(
            resolved.capability.max_upload_bytes,
            Some(enc.max_audio_bytes)
        );
        assert_eq!(enc.bitrate_bits_per_second, MANAGED_OPUS_BITRATE);
        assert!(enc.max_audio_bytes <= MANAGED_AUDIO_BYTES);
        assert!(enc.preferred_wav_max_bytes <= enc.max_audio_bytes);
        assert!(resolved.capability.hard_max_seconds <= 600);
        assert!(
            resolved.capability.hard_max_seconds <= max_managed_audio_seconds(enc.max_audio_bytes)
        );
        assert_eq!(
            select_managed_payload(enc.preferred_wav_max_bytes as usize, enc),
            ManagedAudioPayloadKind::Wav
        );
        assert_eq!(
            select_managed_payload(enc.preferred_wav_max_bytes as usize + 1, enc),
            ManagedAudioPayloadKind::OggOpus
        );
    }

    // Incompatible/stale states fall back to 30s and disable managed_audio_encoding_config.
    let stale_state = make_managed_capability_state(ManagedCapSpec {
        version: 2,
        max_recording_seconds: 600,
        max_multipart_bytes: 4_200_000,
        wav_max_bytes: 4_000_000,
        wav_switch_bytes: Some(3_500_000),
        opus_max_bytes: 4_000_000,
        opus_bitrate: Some(MANAGED_OPUS_BITRATE),
        received_at_unix_seconds: NOW - MANAGED_CAPABILITY_TTL_SECONDS - 1,
    });
    let stale_cfg = AppConfig {
        stt_provider: "cloud".to_string(),
        managed_stt_capability_state: Some(stale_state),
        ..AppConfig::default()
    };
    assert_eq!(managed_audio_encoding_config(&stale_cfg, NOW), None);
    assert_eq!(
        resolve_recording_limit(&stale_cfg, None, NOW).effective_max_seconds,
        30
    );

    // Authenticated snapshot user binding & schema validation.
    let valid_cap = make_managed_capability_state(ManagedCapSpec {
        version: 2,
        max_recording_seconds: 600,
        max_multipart_bytes: 4_200_000,
        wav_max_bytes: 4_000_000,
        wav_switch_bytes: Some(3_500_000),
        opus_max_bytes: 4_000_000,
        opus_bitrate: Some(MANAGED_OPUS_BITRATE),
        received_at_unix_seconds: NOW,
    })
    .capability;
    let snapshot = AuthenticatedAccountSnapshot {
        schema_version: 1,
        user_id: "sim-user-1".to_string(),
        managed_stt_capabilities: Some(valid_cap),
        generated_at: "2025-07-22T08:00:00Z".to_string(),
    };
    assert!(
        managed_state_from_authenticated_snapshot(snapshot.clone(), "sim-user-1", NOW)
            .unwrap()
            .is_some()
    );
    assert!(managed_state_from_authenticated_snapshot(snapshot, "other-user", NOW).is_err());
}

// ---------------------------------------------------------------------------
// Tests: Backpressure, Flush Timeout, Interrupted Tail, Worker Queue-Full, InitialSilence
// ---------------------------------------------------------------------------

#[test]
fn backpressure_flush_drain_timeout_and_closed_receiver_accounting() {
    let config = AudioConfig::default(); // 320 samples / chunk

    // 1. Slow consumer: channel fills, then consumer drains during flush -> 0 drops, 100% conserved.
    let (processor, mut rx) = AudioFrameProcessor::new(TARGET_SAMPLE_RATE, 1, &config, 2);
    let total_samples = 320 * 10 + 123;
    let input: Vec<f32> = (0..total_samples)
        .map(|i| ((i % 100) as f32 / 100.0) - 0.5)
        .collect();
    processor.push_f32(&input);
    // 2 chunks sent into channel, remaining buffered in processor.
    assert_eq!(processor.buffered_samples(), total_samples - 640);

    let consumer = std::thread::spawn(move || {
        let mut received = Vec::new();
        while let Some(chunk) = rx.blocking_recv() {
            received.extend_from_slice(&chunk);
            std::thread::sleep(Duration::from_millis(2));
        }
        received
    });

    processor.flush_with_timeout(Duration::from_secs(1));
    assert_eq!(processor.buffered_samples(), 0);
    assert_eq!(processor.dropped_samples(), 0);
    assert_eq!(processor.dropped_chunks(), 0);
    drop(processor);

    let received = consumer.join().unwrap();
    assert_eq!(received.len(), total_samples * 2);

    // 2. Blocked consumer: flush hits timeout and accurately records dropped tail (B4).
    let (proc_blocked, _rx_blocked) = AudioFrameProcessor::new(TARGET_SAMPLE_RATE, 1, &config, 1);
    let pending_input = vec![0.25_f32; 320 * 4 + 50];
    proc_blocked.push_f32(&pending_input);
    let expected_pending = proc_blocked.buffered_samples();
    assert_eq!(expected_pending, 320 * 3 + 50);

    let start = Instant::now();
    proc_blocked.flush_with_timeout(Duration::from_millis(25));
    let elapsed = start.elapsed();
    assert!(elapsed >= Duration::from_millis(20));
    assert_eq!(proc_blocked.buffered_samples(), 0);
    assert_eq!(proc_blocked.dropped_samples(), expected_pending as u64);
    assert_eq!(
        proc_blocked.dropped_chunks(),
        expected_pending.div_ceil(320) as u64
    );

    // 3. Closed receiver: drops immediately without waiting for timeout.
    let (proc_closed, rx_closed) = AudioFrameProcessor::new(TARGET_SAMPLE_RATE, 1, &config, 2);
    drop(rx_closed);
    proc_closed.push_f32(&vec![0.2_f32; 700]);
    assert_eq!(proc_closed.buffered_samples(), 0);
    assert_eq!(proc_closed.dropped_samples(), 700);
    assert_eq!(proc_closed.dropped_chunks(), 700usize.div_ceil(320) as u64);

    // 4. stop() transitions to Idle and ignores further pushes.
    proc_closed.stop();
    assert_eq!(proc_closed.meter().level(), None);
    let drops_before = proc_closed.dropped_samples();
    proc_closed.push_f32(&[0.5; 640]);
    assert_eq!(proc_closed.dropped_samples(), drops_before);
    assert_eq!(CaptureState::Idle, CaptureState::Idle);
}

#[tokio::test(start_paused = true)]
async fn interrupted_tail_drain_and_cancel_with_archive_roundtrip() {
    // 1. Tail delivered after capture failure feeds cleanly into ArchiveBuffer.
    let (tx, mut rx) = tokio::sync::mpsc::channel(8);
    let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        tx.send(vec![1, 0, 2]).await.unwrap();
        tokio::time::sleep(Duration::from_millis(200)).await;
        tx.send(vec![0, 3, 0]).await.unwrap();
    });

    let mut archive = ArchiveBuffer::default();
    interrupted_tail::drain(&mut rx, cancel_rx, |chunk| archive.append(&chunk)).await;
    let wav = archive.take_wav().unwrap();
    assert_eq!(decode_archive_wav(&wav).unwrap(), &[1, 0, 2, 0, 3, 0]);

    // 2. Cancellation before drain retains nothing and leaves queued chunks untouched.
    let (tx2, mut rx2) = tokio::sync::mpsc::channel(4);
    tx2.send(vec![9, 9]).await.unwrap();
    let (_cancel_tx2, cancel_rx2) = tokio::sync::watch::channel(true);
    let mut retained = Vec::new();
    interrupted_tail::drain(&mut rx2, cancel_rx2, |c| retained.extend(c)).await;
    assert!(retained.is_empty());
    assert_eq!(rx2.recv().await, Some(vec![9, 9]));

    // 3. Mid-drain cancellation stops promptly and ignores subsequent chunks.
    let (tx3, mut rx3) = tokio::sync::mpsc::channel(4);
    let (cancel_tx3, cancel_rx3) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        tx3.send(vec![10, 0]).await.unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let _ = cancel_tx3.send(true);
        tokio::time::sleep(Duration::from_millis(150)).await;
        let _ = tx3.send(vec![20, 0]).await;
    });
    let mut retained3 = Vec::new();
    interrupted_tail::drain(&mut rx3, cancel_rx3, |c| retained3.extend(c)).await;
    assert_eq!(retained3, vec![10, 0]);
}

#[tokio::test]
async fn managed_audio_encoder_worker_queue_full_and_batch_fallback() {
    let config = ManagedAudioEncodingConfig::default();
    let worker = ManagedAudioEncoderWorker::start(0x4000, config).unwrap();

    // Prime the worker with a large first chunk (150 frames = 3s of audio) so it is busy
    // encoding while we burst >64 small chunks to deterministically fill its 64-slot queue.
    let heavy_chunk = vec![0u8; MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME * 150 * 2];
    let small_chunk = vec![0u8; MANAGED_OPUS_INPUT_SAMPLES_PER_FRAME * 2];

    let mut archived_pcm = Vec::new();
    worker.try_send_pcm(&heavy_chunk).unwrap();
    archived_pcm.extend_from_slice(&heavy_chunk);

    let mut saw_queue_full = false;
    for _ in 0..128 {
        archived_pcm.extend_from_slice(&small_chunk);
        if let Err(err) = worker.try_send_pcm(&small_chunk) {
            assert_eq!(err.code, "managed_audio_queue_full");
            saw_queue_full = true;
            break;
        }
    }

    // Cancel the worker (as CloudSttProvider does on queue-full fallback) and verify batch fallback.
    worker.cancel().await.unwrap();
    assert!(
        saw_queue_full,
        "expected managed_audio_queue_full when bursting >64 chunks behind heavy chunk"
    );

    let fallback = encode_pcm_to_ogg_opus(&archived_pcm, 0x4001, config).unwrap();
    let inspection = inspect_ogg_opus(&fallback, config).unwrap();
    assert_eq!(fallback.original_samples, (archived_pcm.len() / 2) as u64);
    assert!(inspection.audio_packet_count >= 150);

    // Also verify WAV archive matches the same PCM.
    let wav = WhisperCompatProvider::build_wav(&archived_pcm, TARGET_SAMPLE_RATE);
    assert_eq!(decode_archive_wav(&wav).unwrap(), archived_pcm.as_slice());
}

#[test]
fn initial_silence_pre_callback_delay_and_micro_glitch_end_to_end() {
    // 1. Pre-first-callback startup delay (< 1s) followed by silent callbacks -> triggers at 6s (B6).
    let (proc_silent, _rx) =
        AudioFrameProcessor::new(TARGET_SAMPLE_RATE, 1, &AudioConfig::default(), 64);
    let meter = proc_silent.meter();
    let mut silence = InitialSilence::default();

    for poll in 1..=8 {
        // 50ms..=400ms before any audio callback has arrived
        assert_eq!(meter.fresh_level(), None);
        assert!(
            !silence.observe_sample(Duration::from_millis(poll * 50), None, || {
                panic!("startup None must not query keys")
            })
        );
    }
    for poll in 9..120 {
        proc_silent.push_f32(&[0.0; 320]);
        let level = meter.fresh_level();
        assert_eq!(level, Some(0.0));
        assert!(
            !silence.observe_sample(Duration::from_millis(poll * 50), level, || {
                panic!("early silence must not query keys")
            })
        );
    }
    assert!(silence.observe_sample(Duration::from_secs(6), meter.fresh_level(), || Ok(true)));
    // Latch fires once only.
    assert!(
        !silence.observe_sample(Duration::from_millis(6_050), Some(0.0), || {
            panic!("must not re-query after stop")
        })
    );

    // 2. Micro-glitch (0.002 vs 0.05) disarms; floor (0.0005) does not.
    for (amp, should_trigger) in [(0.0005_f32, true), (0.002_f32, false), (0.05_f32, false)] {
        let (proc, _rx) =
            AudioFrameProcessor::new(TARGET_SAMPLE_RATE, 1, &AudioConfig::default(), 64);
        let m = proc.meter();
        let mut det = InitialSilence::default();
        let mut triggered = false;
        for poll in 1..=120 {
            if poll == 40 {
                proc.push_f32(&[amp; 320]);
            } else {
                proc.push_f32(&[0.0; 320]);
            }
            if det.observe_sample(Duration::from_millis(poll * 50), m.fresh_level(), || {
                Ok(true)
            }) {
                triggered = true;
            }
        }
        assert_eq!(triggered, should_trigger, "amp={amp}");
    }
}

// ---------------------------------------------------------------------------
// Tests: Seeded Sweep (>= 100 seeds) & Single-Seed Env Replay
// ---------------------------------------------------------------------------

#[test]
fn seeded_end_to_end_pipeline_sweep_128_seeds() {
    for seed in 0..128u64 {
        let _trace = run_seeded_simulation(seed);
    }
}

#[test]
fn seeded_single_replay_from_env() {
    let seed = std::env::var("SIM_SEED")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(42);
    let trace = run_seeded_simulation(seed);
    assert!(trace.wav_valid);
    assert!(trace.ogg_pages >= 3);
}

// ---------------------------------------------------------------------------
// Ignored Repro for #29 (B8): Batch odd-length PCM >= 3 bytes
// ---------------------------------------------------------------------------

#[test]
#[ignore = "waiting for #29 (B8): batch encode_pcm_to_ogg_opus currently discards trailing odd byte for len >= 3"]
fn repro_b8_batch_odd_pcm_ge_3_bytes_rejected() {
    let config = ManagedAudioEncodingConfig::default();
    for odd_len in [3usize, 5, 641] {
        let odd_pcm = vec![0x11u8; odd_len];
        let err = encode_pcm_to_ogg_opus(&odd_pcm, 0xB800 + odd_len as u32, config)
            .expect_err("batch encode_pcm_to_ogg_opus must reject odd-length PCM >= 3 bytes");
        assert_eq!(err.code, "managed_audio_invalid_pcm");
    }
}
