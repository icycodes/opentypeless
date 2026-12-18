use crate::stt::{whisper_compat::WhisperCompatConfig, SttConfig};
use std::time::Duration;
use tokio::time::Instant;

const MAX_RETRY_AUDIO_BYTES: usize = 24 * 1024 * 1024;
const RETENTION: Duration = Duration::from_secs(600);

pub async fn cancellable_retry<F, T>(
    mut cancel: tokio::sync::watch::Receiver<bool>,
    operation: F,
) -> Option<T>
where
    F: std::future::Future<Output = T>,
{
    if *cancel.borrow() {
        return None;
    }
    tokio::select! {
        biased;
        _ = cancel.changed() => None,
        result = operation => {
            if *cancel.borrow() { None } else { Some(result) }
        }
    }
}

#[derive(Debug, Clone)]
pub enum RetryProviderKind {
    WhisperCompat(WhisperCompatConfig),
    Cloud { api_base_url: String },
}

pub struct RetryAudio {
    pub provider: WhisperCompatConfig,
    pub config: SttConfig,
    pub pcm: Vec<u8>,
    kind: RetryProviderKind,
    captured_at: Instant,
    session_id: Option<u64>,
    history_id: Option<i64>,
}

impl RetryAudio {
    pub fn new(provider: WhisperCompatConfig, mut config: SttConfig, pcm: Vec<u8>) -> Option<Self> {
        if pcm.is_empty() || pcm.len() > MAX_RETRY_AUDIO_BYTES {
            return None;
        }
        config.api_key.clear();
        let kind = RetryProviderKind::WhisperCompat(provider.clone());
        Some(Self {
            provider,
            config,
            pcm,
            kind,
            captured_at: Instant::now(),
            session_id: None,
            history_id: None,
        })
    }

    pub fn for_cloud(api_base_url: String, mut config: SttConfig, pcm: Vec<u8>) -> Option<Self> {
        if pcm.is_empty() || pcm.len() > MAX_RETRY_AUDIO_BYTES {
            return None;
        }
        config.api_key.clear();
        let provider = WhisperCompatConfig {
            provider_name: "cloud".to_string(),
            endpoint: api_base_url.clone(),
            model: String::new(),
            extra_fields: Vec::new(),
            api_key_required: false,
        };
        Some(Self {
            provider,
            config,
            pcm,
            kind: RetryProviderKind::Cloud { api_base_url },
            captured_at: Instant::now(),
            session_id: None,
            history_id: None,
        })
    }

    pub fn kind(&self) -> &RetryProviderKind {
        &self.kind
    }

    pub fn session_id(&self) -> Option<u64> {
        self.session_id
    }

    pub fn set_session_id(&mut self, session_id: u64) {
        self.session_id = Some(session_id);
    }

    pub fn history_id(&self) -> Option<i64> {
        self.history_id
    }

    pub fn set_history_id(&mut self, history_id: i64) {
        self.history_id = Some(history_id);
    }

    pub fn is_expired(&self) -> bool {
        self.captured_at.elapsed() >= RETENTION
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancellation_ends_idle_chunk_wait_while_producer_remains_open() {
        let (cancel, cancellation) = tokio::sync::watch::channel(false);
        let (producer, mut chunks) = tokio::sync::mpsc::unbounded_channel::<String>();
        let mut pending = Box::pin(cancellable_retry(cancellation, chunks.recv()));
        let mut context = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(std::future::Future::poll(pending.as_mut(), &mut context).is_pending());
        cancel.send(true).unwrap();
        assert!(pending.await.is_none());
        producer.send("Synthetic next chunk".into()).unwrap();
        assert_eq!(chunks.recv().await.as_deref(), Some("Synthetic next chunk"));
    }

    #[tokio::test]
    async fn cancelled_retry_drops_the_pending_operation() {
        let (sender, receiver) = tokio::sync::watch::channel(false);
        let task = tokio::spawn(cancellable_retry(
            receiver,
            std::future::pending::<String>(),
        ));
        sender.send(true).unwrap();
        assert!(tokio::time::timeout(Duration::from_millis(100), task)
            .await
            .unwrap()
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn completed_retry_returns_its_value_without_cancellation() {
        let (_sender, receiver) = tokio::sync::watch::channel(false);
        assert_eq!(
            cancellable_retry(receiver, async { "text" }).await,
            Some("text")
        );
    }

    #[tokio::test]
    async fn cancellation_before_polling_does_not_run_the_operation() {
        let (sender, receiver) = tokio::sync::watch::channel(false);
        sender.send(true).unwrap();
        let ran = std::sync::atomic::AtomicBool::new(false);
        let result = cancellable_retry(receiver, async {
            ran.store(true, std::sync::atomic::Ordering::SeqCst);
            "late text"
        })
        .await;
        assert!(result.is_none());
        assert!(!ran.load(std::sync::atomic::Ordering::SeqCst));
    }

    fn provider() -> WhisperCompatConfig {
        WhisperCompatConfig {
            provider_name: "custom-whisper".to_string(),
            endpoint: "http://localhost:8000/v1/audio/transcriptions".to_string(),
            model: "test".to_string(),
            extra_fields: vec![],
            api_key_required: false,
        }
    }

    #[test]
    fn retains_audio_but_not_credentials() {
        let config = SttConfig {
            api_key: "secret".to_string(),
            ..SttConfig::default()
        };
        let retry = RetryAudio::new(provider(), config, vec![1, 2]).unwrap();
        assert_eq!(retry.pcm, [1, 2]);
        assert!(retry.config.api_key.is_empty());
        assert!(!retry.is_expired());
    }

    #[test]
    fn rejects_empty_or_oversized_audio() {
        assert!(RetryAudio::new(provider(), SttConfig::default(), vec![]).is_none());
        assert!(RetryAudio::new(
            provider(),
            SttConfig::default(),
            vec![0; MAX_RETRY_AUDIO_BYTES + 1],
        )
        .is_none());
    }

    #[test]
    fn expires_after_ten_minutes() {
        let mut retry = RetryAudio::new(provider(), SttConfig::default(), vec![0, 0]).unwrap();
        retry.captured_at = Instant::now() - RETENTION;
        assert!(retry.is_expired());
    }

    #[test]
    fn whisper_compat_retry_audio_exposes_kind_and_strips_credentials() {
        let config = SttConfig {
            api_key: "sk-whisper-secret".to_string(),
            ..SttConfig::default()
        };
        let retry = RetryAudio::new(provider(), config, vec![1, 2, 3, 4]).unwrap();
        assert!(retry.config.api_key.is_empty());
        assert_eq!(retry.pcm, [1, 2, 3, 4]);
        match retry.kind() {
            RetryProviderKind::WhisperCompat(cfg) => {
                assert_eq!(cfg.provider_name, "custom-whisper");
                assert_eq!(
                    cfg.endpoint,
                    "http://localhost:8000/v1/audio/transcriptions"
                );
            }
            RetryProviderKind::Cloud { .. } => panic!("expected WhisperCompat kind"),
        }
    }

    #[test]
    fn cloud_retry_audio_strips_credentials_and_validates_audio_bounds() {
        let config = SttConfig {
            api_key: "cloud-session-secret".to_string(),
            language: Some("en".to_string()),
            ..SttConfig::default()
        };
        let retry = RetryAudio::for_cloud(
            "https://api.example.com".to_string(),
            config,
            vec![5, 6, 7, 8],
        )
        .unwrap();
        assert!(retry.config.api_key.is_empty());
        assert_eq!(retry.config.language.as_deref(), Some("en"));
        assert_eq!(retry.pcm, [5, 6, 7, 8]);
        assert!(!retry.is_expired());
        match retry.kind() {
            RetryProviderKind::Cloud { api_base_url } => {
                assert_eq!(api_base_url, "https://api.example.com");
            }
            RetryProviderKind::WhisperCompat(_) => panic!("expected Cloud kind"),
        }

        assert!(RetryAudio::for_cloud(
            "https://api.example.com".to_string(),
            SttConfig::default(),
            vec![]
        )
        .is_none());
        assert!(RetryAudio::for_cloud(
            "https://api.example.com".to_string(),
            SttConfig::default(),
            vec![0; MAX_RETRY_AUDIO_BYTES + 1],
        )
        .is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn retry_audio_expires_deterministically_on_paused_tokio_clock() {
        let retry = RetryAudio::new(provider(), SttConfig::default(), vec![1, 2, 3, 4]).unwrap();
        assert!(!retry.is_expired());
        tokio::time::advance(RETENTION - Duration::from_secs(1)).await;
        assert!(!retry.is_expired());
        tokio::time::advance(Duration::from_secs(1)).await;
        assert!(retry.is_expired());
    }

    #[test]
    fn retry_audio_tracks_session_and_history_ownership() {
        let mut retry = RetryAudio::new(provider(), SttConfig::default(), vec![1, 2]).unwrap();
        assert_eq!(retry.session_id(), None);
        assert_eq!(retry.history_id(), None);
        retry.set_session_id(42);
        retry.set_history_id(99);
        assert_eq!(retry.session_id(), Some(42));
        assert_eq!(retry.history_id(), Some(99));
    }
}
