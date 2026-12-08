use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use oxide_io::OxidePaths;
use serde::Serialize;
use serde::de::DeserializeOwned;
use tokio::sync::mpsc;

use crate::error::ClientError;
use crate::http::{default_http_client_with_key, ensure_success, normalize_base_url, parse_json};
use crate::lifecycle::OwnedServer;
use crate::sse::{SseFrame, SseParser};
use crate::types::{
    CompletionDone, CompletionEvent, CompletionRequest, CompletionResult, CompletionUsage,
    LoadRequest, LoadResult, Meta, ModelsResponse, Usage,
};

const COMPLETION_CHANNEL_CAPACITY: usize = 64;
const DEFAULT_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

pub(crate) struct ClientInner {
    pub(crate) base_url: String,
    pub(crate) http: reqwest::Client,
    pub(crate) paths: Option<OxidePaths>,
    pub(crate) owner: Mutex<Option<OwnedServer>>,
    pub(crate) close_timeout: Duration,
}

impl Drop for ClientInner {
    fn drop(&mut self) {
        let _ = crate::lifecycle::shutdown_owned(self);
    }
}

/// Typed HTTP and SSE client for one Oxide server.
#[derive(Clone)]
pub struct Client {
    pub(crate) inner: Arc<ClientInner>,
}

/// Receivers and task handle for channel-based completion streaming.
pub struct CompletionChannel {
    pub events: mpsc::Receiver<CompletionEvent>,
    pub handle: tokio::task::JoinHandle<Result<CompletionResult, ClientError>>,
}

impl Client {
    /// Creates an attached client for an arbitrary base URL.
    ///
    /// # Errors
    /// Returns an error when the HTTP client cannot be built.
    pub fn new(base_url: impl Into<String>) -> Result<Self, ClientError> {
        Self::attach_with_key(base_url, None)
    }

    /// Creates an attached client for an existing server URL.
    ///
    /// # Errors
    /// Returns an error when the HTTP client cannot be built.
    pub fn attach(base_url: impl Into<String>) -> Result<Self, ClientError> {
        Self::new(base_url)
    }

    /// Creates an attached client with an explicit API key, falling back to
    /// `OXIDE_API_KEY` when absent.
    ///
    /// # Errors
    /// Returns an error when the HTTP client or API key header cannot be built.
    pub fn attach_with_key(
        base_url: impl Into<String>,
        api_key: Option<&str>,
    ) -> Result<Self, ClientError> {
        let base_url = normalize_base_url(&base_url.into());
        let env_key = std::env::var("OXIDE_API_KEY").ok();
        let key = api_key
            .map(str::trim)
            .filter(|key| !key.is_empty())
            .or_else(|| {
                env_key
                    .as_deref()
                    .map(str::trim)
                    .filter(|key| !key.is_empty())
            });
        let http = default_http_client_with_key(key)?;
        Ok(Self::from_parts(
            base_url,
            http,
            None,
            None,
            DEFAULT_CLOSE_TIMEOUT,
        ))
    }

    pub(crate) fn from_parts(
        base_url: String,
        http: reqwest::Client,
        paths: Option<OxidePaths>,
        owner: Option<OwnedServer>,
        close_timeout: Duration,
    ) -> Self {
        Self {
            inner: Arc::new(ClientInner {
                base_url,
                http,
                paths,
                owner: Mutex::new(owner),
                close_timeout,
            }),
        }
    }

    /// Base URL of the connected server.
    #[must_use]
    pub fn server_url(&self) -> &str {
        &self.inner.base_url
    }

    /// Whether this client owns and may stop the server process.
    #[must_use]
    pub fn is_owner(&self) -> bool {
        let Ok(guard) = self.inner.owner.lock() else {
            return false;
        };
        guard.is_some()
    }

    /// Fetches live server metadata.
    ///
    /// # Errors
    /// Returns transport, HTTP status, or JSON errors.
    pub async fn meta(&self) -> Result<Meta, ClientError> {
        self.get_json("/oxide/v1/meta").await
    }

    /// Fetches the local model catalog and active flags.
    ///
    /// # Errors
    /// Returns transport, HTTP status, or JSON errors.
    pub async fn models(&self) -> Result<ModelsResponse, ClientError> {
        self.get_json("/oxide/v1/models").await
    }

    /// Requests a model load or switch.
    ///
    /// # Errors
    /// Returns transport, HTTP status, or JSON errors.
    pub async fn load_model(
        &self,
        model: &str,
        draft: Option<&str>,
        lora: Option<&str>,
    ) -> Result<LoadResult, ClientError> {
        let request = LoadRequest {
            model: model.to_owned(),
            draft: draft.map(str::to_owned),
            lora: lora.map(str::to_owned),
        };
        self.load(&request).await
    }

    /// Sends a prepared model load request.
    ///
    /// # Errors
    /// Returns transport, HTTP status, or JSON errors.
    pub async fn load(&self, request: &LoadRequest) -> Result<LoadResult, ClientError> {
        self.post_json("/oxide/v1/models/load", request).await
    }

    /// Fetches live usage, timings, and memory samples.
    ///
    /// # Errors
    /// Returns transport, HTTP status, or JSON errors.
    pub async fn usage(&self) -> Result<Usage, ClientError> {
        self.get_json("/oxide/v1/usage").await
    }

    /// Streams a completion and invokes the callback for each event.
    ///
    /// # Errors
    /// Returns transport, HTTP status, SSE, or JSON errors.
    pub async fn complete<F>(
        &self,
        request: CompletionRequest,
        mut on_event: F,
    ) -> Result<CompletionResult, ClientError>
    where
        F: FnMut(CompletionEvent),
    {
        let mut stream = self.open_completion_stream(request).await?;
        while let Some(event) = stream.next_event().await? {
            on_event(event);
        }
        Ok(std::mem::take(&mut stream.result))
    }

    /// Runs a non-streaming completion and returns the collected result.
    ///
    /// # Errors
    /// Returns transport, HTTP status, or JSON errors.
    pub async fn complete_once(
        &self,
        request: CompletionRequest,
    ) -> Result<CompletionResult, ClientError> {
        let mut request = request;
        request.stream = Some(false);
        self.post_json("/oxide/v1/complete", &request).await
    }

    /// Streams a completion into a bounded channel on a background task.
    ///
    /// Dropping the receiver cancels the HTTP stream by dropping the response.
    #[must_use]
    pub fn complete_channel(&self, request: CompletionRequest) -> CompletionChannel {
        let (sender, receiver) = mpsc::channel(COMPLETION_CHANNEL_CAPACITY);
        let client = self.clone();
        let handle = tokio::spawn(async move {
            let mut stream = client.open_completion_stream(request).await?;
            while let Some(event) = stream.next_event().await? {
                if sender.send(event).await.is_err() {
                    return Err(ClientError::Cancelled);
                }
            }
            Ok(std::mem::take(&mut stream.result))
        });
        CompletionChannel {
            events: receiver,
            handle,
        }
    }

    async fn open_completion_stream(
        &self,
        mut request: CompletionRequest,
    ) -> Result<CompletionStream, ClientError> {
        request.stream = Some(true);
        let response = self
            .inner
            .http
            .post(self.endpoint("/oxide/v1/complete"))
            .json(&request)
            .send()
            .await?;
        let response = ensure_success(response).await?;
        Ok(CompletionStream::new(response))
    }

    async fn get_json<T: DeserializeOwned>(&self, path: &str) -> Result<T, ClientError> {
        let response = self.inner.http.get(self.endpoint(path)).send().await?;
        let response = ensure_success(response).await?;
        parse_json(response).await
    }

    async fn post_json<T: DeserializeOwned, B: Serialize + ?Sized>(
        &self,
        path: &str,
        body: &B,
    ) -> Result<T, ClientError> {
        let response = self
            .inner
            .http
            .post(self.endpoint(path))
            .json(body)
            .send()
            .await?;
        let response = ensure_success(response).await?;
        parse_json(response).await
    }

    fn endpoint(&self, path: &str) -> String {
        format!("{}{path}", self.inner.base_url)
    }
}

struct CompletionStream {
    response: reqwest::Response,
    parser: SseParser,
    ready: VecDeque<CompletionEvent>,
    done: bool,
    eof: bool,
    result: CompletionResult,
}

impl CompletionStream {
    fn new(response: reqwest::Response) -> Self {
        Self {
            response,
            parser: SseParser::new(),
            ready: VecDeque::new(),
            done: false,
            eof: false,
            result: CompletionResult::default(),
        }
    }

    async fn next_event(&mut self) -> Result<Option<CompletionEvent>, ClientError> {
        loop {
            if let Some(event) = self.ready.pop_front() {
                return Ok(Some(event));
            }
            if self.done {
                return Ok(None);
            }
            if self.eof {
                return Err(ClientError::Sse(
                    "completion stream ended before done event".into(),
                ));
            }
            if let Some(bytes) = self.response.chunk().await? {
                let frames = self.parser.push(&bytes)?;
                self.process_frames(frames)?;
            } else {
                let frames = self.parser.finish()?;
                self.process_frames(frames)?;
                self.eof = true;
            }
        }
    }

    fn process_frames(&mut self, frames: Vec<SseFrame>) -> Result<(), ClientError> {
        for frame in frames {
            self.process_frame(frame)?;
            if self.done {
                break;
            }
        }
        Ok(())
    }

    fn process_frame(&mut self, frame: SseFrame) -> Result<(), ClientError> {
        let Some(event) = frame.event else {
            return Ok(());
        };
        match event.as_str() {
            "reasoning" => {
                let payload: TextPayload = parse_event(&event, &frame.data)?;
                self.result.reasoning.push_str(&payload.text);
                self.ready
                    .push_back(CompletionEvent::Reasoning(payload.text));
            }
            "content" => {
                let payload: TextPayload = parse_event(&event, &frame.data)?;
                self.result.content.push_str(&payload.text);
                self.ready.push_back(CompletionEvent::Content(payload.text));
            }
            "usage" => {
                let payload: UsagePayload = parse_event(&event, &frame.data)?;
                self.result.usage = payload.usage.clone();
                self.ready.push_back(CompletionEvent::Usage(payload.usage));
            }
            "done" => {
                let done: CompletionDone = parse_event(&event, &frame.data)?;
                self.result.model.clone_from(&done.model);
                self.result.finish_reason.clone_from(&done.finish_reason);
                self.result.reason.clone_from(&done.reason);
                self.result.usage.clone_from(&done.usage);
                self.done = true;
                self.ready.push_back(CompletionEvent::Done(done));
            }
            _ => {}
        }
        Ok(())
    }
}

#[derive(serde::Deserialize)]
struct TextPayload {
    #[serde(default)]
    text: String,
}

#[derive(serde::Deserialize)]
struct UsagePayload {
    usage: CompletionUsage,
}

fn parse_event<T: DeserializeOwned>(event: &str, data: &str) -> Result<T, ClientError> {
    serde_json::from_str(data)
        .map_err(|error| ClientError::Sse(format!("invalid {event} event payload: {error}")))
}
