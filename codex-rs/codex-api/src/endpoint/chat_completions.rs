use crate::auth::SharedAuthProvider;
use crate::common::ResponseEvent;
use crate::common::ResponseStream;
use crate::common::ResponsesApiRequest;
use crate::endpoint::session::EndpointSession;
use crate::error::ApiError;
use crate::provider::Provider;
use codex_client::HttpTransport;
use codex_protocol::models::ContentItem;
use codex_protocol::models::LocalShellAction;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::TokenUsage;
use eventsource_stream::Eventsource;
use futures::StreamExt;
use http::HeaderMap;
use http::HeaderValue;
use http::Method;
use serde::Deserialize;
use serde::Serialize;
use serde_json::Value;
use std::io::Write;
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio::time::timeout;
use tracing::debug;
use tracing::instrument;

static DEBUG_FILE: Mutex<Option<std::fs::File>> = Mutex::new(None);

fn debug_log(msg: &str) {
    let mut guard = DEBUG_FILE.lock().unwrap();
    if guard.is_none() {
        if let Ok(f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open("/tmp/codex-chat-debug.log")
        {
            *guard = Some(f);
        } else {
            return;
        }
    }
    if let Some(ref mut f) = *guard {
        let _ = writeln!(f, "{msg}");
        let _ = f.flush();
    }
}

pub struct ChatCompletionsClient<T: HttpTransport> {
    session: EndpointSession<T>,
}

impl<T: HttpTransport> ChatCompletionsClient<T> {
    pub fn new(transport: T, provider: Provider, auth: SharedAuthProvider) -> Self {
        Self {
            session: EndpointSession::new(transport, provider, auth),
        }
    }

    fn path() -> &'static str {
        "chat/completions"
    }

    #[instrument(
        name = "chat_completions.stream_request",
        level = "info",
        skip_all,
        fields(
            transport = "chat_completions_http",
            http.method = "POST",
            api.path = "chat/completions"
        )
    )]
    pub async fn stream_request(
        &self,
        request: ResponsesApiRequest,
        _options: ChatCompletionsOptions,
    ) -> Result<ResponseStream, ApiError> {
        let chat_request = convert_to_chat_request(&request);
        let body = serde_json::to_value(&chat_request)
            .map_err(|e| ApiError::Stream(format!("failed to encode chat request: {e}")))?;

        debug_log(&format!("[chat_completions] POST {}/{}", self.session.provider().base_url, Self::path()));
        debug_log(&format!("[chat_completions] body: {}", serde_json::to_string_pretty(&body).unwrap_or_default()));

        let stream_response = match self
            .session
            .stream_with(
                Method::POST,
                Self::path(),
                HeaderMap::new(),
                Some(body),
                |req| {
                    req.headers.insert(
                        http::header::ACCEPT,
                        HeaderValue::from_static("text/event-stream"),
                    );
                },
            )
            .await
        {
            Ok(resp) => {
                debug_log(&format!("[chat_completions] status: {}", resp.status));
                resp
            }
            Err(e) => {
                debug_log(&format!("[chat_completions] error: {e:?}"));
                return Err(e);
            }
        };

        let request_id = stream_response
            .headers
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string);

        let (tx_event, rx_event) = mpsc::channel::<Result<ResponseEvent, ApiError>>(1600);
        let idle_timeout = self.session.provider().stream_idle_timeout;

        tokio::spawn(async move {
            process_chat_sse(stream_response.bytes, tx_event, idle_timeout).await;
        });

        Ok(ResponseStream {
            rx_event,
            upstream_request_id: request_id,
        })
    }
}

#[derive(Default)]
pub struct ChatCompletionsOptions {
    pub session_id: Option<String>,
    pub thread_id: Option<String>,
}

#[derive(Debug, Serialize)]
struct ChatCompletionRequest<'a> {
    model: &'a str,
    messages: Vec<ChatMessage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<ChatTool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<ThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<String>,
}

#[derive(Debug, Serialize)]
struct ThinkingConfig {
    #[serde(rename = "type")]
    thinking_type: String,
}

#[derive(Debug, Serialize, Clone)]
struct ChatMessage {
    role: String,
    content: ChatMessageContent,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
}

#[derive(Debug, Serialize, Clone)]
#[serde(untagged)]
enum ChatMessageContent {
    Text(String),
    MultiPart(Vec<ChatContentPart>),
}

#[derive(Debug, Serialize, Clone)]
struct ChatContentPart {
    #[serde(rename = "type")]
    part_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image_url: Option<ChatImageUrl>,
}

#[derive(Debug, Serialize, Clone)]
struct ChatImageUrl {
    url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
}

#[derive(Debug, Serialize, Clone)]
struct ChatTool {
    #[serde(rename = "type")]
    tool_type: String,
    function: ChatToolFunction,
}

#[derive(Debug, Serialize, Clone)]
struct ChatToolFunction {
    name: String,
    description: String,
    parameters: Value,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct ChatToolCall {
    id: String,
    #[serde(rename = "type")]
    call_type: String,
    function: ChatToolCallFunction,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct ChatToolCallFunction {
    name: String,
    arguments: String,
}

fn convert_to_chat_request(request: &ResponsesApiRequest) -> ChatCompletionRequest<'_> {
    let mut messages = Vec::new();

    let mut system_text = String::new();

    if !request.instructions.is_empty() {
        system_text.push_str(&request.instructions);
    }

    for item in &request.input {
        if let ResponseItem::Message { role, content, .. } = item {
            if role == "developer" {
                if !system_text.is_empty() {
                    system_text.push('\n');
                }
                for c in content {
                    match c {
                        ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                            system_text.push_str(text);
                            system_text.push('\n');
                        }
                        _ => {}
                    }
                }
                continue;
            }
        }
        if let Some(msg) = convert_response_item_to_message(item) {
            debug_log(&format!("[chat_completions] item -> role={}, content_len={}", msg.role,
                match &msg.content {
                    ChatMessageContent::Text(s) => s.len(),
                    ChatMessageContent::MultiPart(v) => v.len(),
                }));
            messages.push(msg);
        } else {
            debug_log(&format!("[chat_completions] skipped item: {:?}", std::mem::discriminant(item)));
        }
    }

    if !system_text.is_empty() {
        messages.insert(0, ChatMessage {
            role: "system".to_string(),
            content: ChatMessageContent::Text(system_text),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        });
    }

    let tools = convert_tools(&request.tools);
    debug_log(&format!("[chat_completions] tools count: {}", tools.len()));

    let tool_choice = if request.tools.is_empty() {
        None
    } else {
        Some(Value::String(request.tool_choice.clone()))
    };

    let model_lower = request.model.to_lowercase();
    let thinking = if model_lower.contains("deepseek") || model_lower.contains("qwen") {
        Some(ThinkingConfig {
            thinking_type: "enabled".to_string(),
        })
    } else {
        None
    };

    ChatCompletionRequest {
        model: &request.model,
        messages,
        tools,
        tool_choice,
        stream: true,
        max_tokens: None,
        thinking,
        reasoning_effort: None,
    }
}

fn convert_response_item_to_message(item: &ResponseItem) -> Option<ChatMessage> {
    match item {
        ResponseItem::Message { role, content, .. } => {
            let chat_content = convert_content_items(content);
            Some(ChatMessage {
                role: role.clone(),
                content: chat_content,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            })
        }
        ResponseItem::FunctionCall {
            name,
            arguments,
            call_id,
            ..
        } => {
            let tool_call = ChatToolCall {
                id: call_id.clone(),
                call_type: "function".to_string(),
                function: ChatToolCallFunction {
                    name: name.clone(),
                    arguments: arguments.clone(),
                },
            };
            Some(ChatMessage {
                role: "assistant".to_string(),
                content: ChatMessageContent::Text(String::new()),
                tool_calls: Some(vec![tool_call]),
                tool_call_id: None,
                name: None,
            })
        }
        ResponseItem::FunctionCallOutput {
            call_id, output, ..
        } => {
            let text = output.text_content().unwrap_or_default().to_string();
            Some(ChatMessage {
                role: "tool".to_string(),
                content: ChatMessageContent::Text(text),
                tool_calls: None,
                tool_call_id: Some(call_id.clone()),
                name: None,
            })
        }
        ResponseItem::CustomToolCall {
            call_id,
            name,
            input,
            ..
        } => {
            let tool_call = ChatToolCall {
                id: call_id.clone(),
                call_type: "function".to_string(),
                function: ChatToolCallFunction {
                    name: name.clone(),
                    arguments: input.clone(),
                },
            };
            Some(ChatMessage {
                role: "assistant".to_string(),
                content: ChatMessageContent::Text(String::new()),
                tool_calls: Some(vec![tool_call]),
                tool_call_id: None,
                name: None,
            })
        }
        ResponseItem::CustomToolCallOutput {
            call_id, output, ..
        } => {
            let text = output.text_content().unwrap_or_default().to_string();
            Some(ChatMessage {
                role: "tool".to_string(),
                content: ChatMessageContent::Text(text),
                tool_calls: None,
                tool_call_id: Some(call_id.clone()),
                name: None,
            })
        }
        ResponseItem::LocalShellCall {
            call_id, action, ..
        } => {
            let (tool_name, tool_input) = match action {
                LocalShellAction::Exec(exec) => {
                    let cmd = exec.command.join(" ");
                    ("shell".to_string(), cmd)
                }
            };
            let tool_call = ChatToolCall {
                id: call_id.clone().unwrap_or_default(),
                call_type: "function".to_string(),
                function: ChatToolCallFunction {
                    name: tool_name,
                    arguments: tool_input,
                },
            };
            Some(ChatMessage {
                role: "assistant".to_string(),
                content: ChatMessageContent::Text(String::new()),
                tool_calls: Some(vec![tool_call]),
                tool_call_id: None,
                name: None,
            })
        }
        _ => None,
    }
}

fn convert_content_items(content: &[ContentItem]) -> ChatMessageContent {
    if content.len() == 1 {
        match &content[0] {
            ContentItem::InputText { text } | ContentItem::OutputText { text } => {
                return ChatMessageContent::Text(text.clone());
            }
            ContentItem::InputImage {
                image_url, detail, ..
            } => {
                return ChatMessageContent::MultiPart(vec![ChatContentPart {
                    part_type: "image_url".to_string(),
                    text: None,
                    image_url: Some(ChatImageUrl {
                        url: image_url.clone(),
                        detail: detail.map(|d| format!("{d:?}").to_lowercase()),
                    }),
                }]);
            }
        }
    }

    let parts: Vec<ChatContentPart> = content
        .iter()
        .map(|item| match item {
            ContentItem::InputText { text } | ContentItem::OutputText { text } => ChatContentPart {
                part_type: "text".to_string(),
                text: Some(text.clone()),
                image_url: None,
            },
            ContentItem::InputImage {
                image_url, detail, ..
            } => ChatContentPart {
                part_type: "image_url".to_string(),
                text: None,
                image_url: Some(ChatImageUrl {
                    url: image_url.clone(),
                    detail: detail.map(|d| format!("{d:?}").to_lowercase()),
                }),
            },
        })
        .collect();

    ChatMessageContent::MultiPart(parts)
}

fn convert_tools(tools: &[Value]) -> Vec<ChatTool> {
    let mut chat_tools = Vec::new();

    for tool in tools {
        match tool.get("type").and_then(|t| t.as_str()) {
            Some("function") => {
                if let (Some(name), Some(description)) = (
                    tool.get("name").and_then(|v| v.as_str()),
                    tool.get("description").and_then(|v| v.as_str()),
                ) {
                    let parameters = tool
                        .get("parameters")
                        .cloned()
                        .unwrap_or(Value::Object(serde_json::Map::new()));
                    chat_tools.push(ChatTool {
                        tool_type: "function".to_string(),
                        function: ChatToolFunction {
                            name: name.to_string(),
                            description: description.to_string(),
                            parameters,
                        },
                    });
                }
            }
            Some("namespace") => {
                if let Some(namespace_tools) = tool.get("tools").and_then(|t| t.as_array()) {
                    for ns_tool in namespace_tools {
                        if let (Some(name), Some(description)) = (
                            ns_tool.get("name").and_then(|v| v.as_str()),
                            ns_tool.get("description").and_then(|v| v.as_str()),
                        ) {
                            let parameters = ns_tool
                                .get("parameters")
                                .cloned()
                                .unwrap_or(Value::Object(serde_json::Map::new()));
                            chat_tools.push(ChatTool {
                                tool_type: "function".to_string(),
                                function: ChatToolFunction {
                                    name: name.to_string(),
                                    description: description.to_string(),
                                    parameters,
                                },
                            });
                        }
                    }
                }
            }
            Some("custom") => {
                if let (Some(name), Some(description)) = (
                    tool.get("name").and_then(|v| v.as_str()),
                    tool.get("description").and_then(|v| v.as_str()),
                ) {
                    let parameters = tool
                        .get("parameters")
                        .cloned()
                        .unwrap_or(Value::Object(serde_json::Map::new()));
                    chat_tools.push(ChatTool {
                        tool_type: "function".to_string(),
                        function: ChatToolFunction {
                            name: name.to_string(),
                            description: description.to_string(),
                            parameters,
                        },
                    });
                }
            }
            _ => {}
        }
    }

    chat_tools
}

#[derive(Debug, Deserialize)]
struct ChatCompletionChunk {
    #[serde(default)]
    choices: Vec<ChatChoice>,
    #[serde(default)]
    usage: Option<ChatUsage>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    #[serde(default)]
    delta: ChatDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ChatDelta {
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<ChatToolCallDelta>>,
    #[serde(default)]
    reasoning: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatToolCallDelta {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<ChatToolCallFunctionDelta>,
}

#[derive(Debug, Deserialize)]
struct ChatToolCallFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatUsage {
    prompt_tokens: i64,
    completion_tokens: i64,
    total_tokens: i64,
}

async fn process_chat_sse(
    stream: codex_client::ByteStream,
    tx_event: mpsc::Sender<Result<ResponseEvent, ApiError>>,
    idle_timeout: Duration,
) {
    let mut stream = stream.eventsource();
    let mut created_sent = false;
    let mut text_buf = String::new();
    let mut tool_calls_state: Vec<ToolCallAccumulator> = Vec::new();
    let mut reasoning_buf = String::new();
    let mut reasoning_added = false;
    let mut response_id = String::new();

    loop {
        let _start = Instant::now();
        let response = timeout(idle_timeout, stream.next()).await;
        let sse = match response {
            Ok(Some(Ok(sse))) => sse,
            Ok(Some(Err(e))) => {
                debug!("SSE Error: {e:#}");
                let _ = tx_event.send(Err(ApiError::Stream(e.to_string()))).await;
                return;
            }
            Ok(None) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream(
                        "stream closed before completion".into(),
                    )))
                    .await;
                return;
            }
            Err(_) => {
                let _ = tx_event
                    .send(Err(ApiError::Stream("idle timeout waiting for SSE".into())))
                    .await;
                return;
            }
        };

        if sse.data == "[DONE]" {
            emit_final_events(
                &mut text_buf,
                &mut reasoning_buf,
                &tool_calls_state,
                &mut response_id,
                &tx_event,
            )
            .await;
            return;
        }

        let chunk: ChatCompletionChunk = match serde_json::from_str(&sse.data) {
            Ok(chunk) => chunk,
            Err(e) => {
                debug!("Failed to parse chat SSE chunk: {e}, data: {}", sse.data);
                continue;
            }
        };

        if response_id.is_empty() {
            response_id = "chatcmpl-local".to_string();
        }

        for choice in &chunk.choices {
            let delta = &choice.delta;

            if !created_sent && (delta.role.is_some() || delta.content.is_some()) {
                created_sent = true;
                let _ = tx_event.send(Ok(ResponseEvent::Created)).await;
                let _ = tx_event.send(Ok(ResponseEvent::OutputItemAdded(
                    ResponseItem::Message {
                        id: None,
                        role: "assistant".to_string(),
                        content: vec![],
                        phase: None,
                    }
                ))).await;
            }

            if let Some(ref content) = delta.content {
                if !content.is_empty() {
                    let _ = tx_event
                        .send(Ok(ResponseEvent::OutputTextDelta(content.clone())))
                        .await;
                    text_buf.push_str(content);
                }
            }

            if let Some(ref reasoning) = delta.reasoning {
                if !reasoning.is_empty() {
                    if !reasoning_added {
                        reasoning_added = true;
                        let _ = tx_event.send(Ok(ResponseEvent::OutputItemAdded(
                            ResponseItem::Reasoning {
                                id: String::new(),
                                summary: vec![],
                                content: None,
                                encrypted_content: None,
                            }
                        ))).await;
                    }
                    let _ = tx_event
                        .send(Ok(ResponseEvent::ReasoningContentDelta {
                            delta: reasoning.clone(),
                            content_index: 0,
                        }))
                        .await;
                    reasoning_buf.push_str(reasoning);
                }
            }

            if let Some(ref tool_calls) = delta.tool_calls {
                for tc_delta in tool_calls {
                    while tool_calls_state.len() <= tc_delta.index {
                        tool_calls_state.push(ToolCallAccumulator {
                            id: String::new(),
                            name: String::new(),
                            arguments: String::new(),
                            added_sent: false,
                        });
                    }
                    let state = &mut tool_calls_state[tc_delta.index];

                    if let Some(ref id) = tc_delta.id {
                        state.id = id.clone();
                    }
                    if let Some(ref func) = tc_delta.function {
                        if let Some(ref name) = func.name {
                            state.name = name.clone();
                        }
                        if let Some(ref args) = func.arguments {
                            if !state.added_sent && !state.name.is_empty() {
                                state.added_sent = true;
                                let _ = tx_event.send(Ok(ResponseEvent::OutputItemAdded(
                                    ResponseItem::FunctionCall {
                                        id: None,
                                        name: state.name.clone(),
                                        namespace: None,
                                        arguments: String::new(),
                                        call_id: state.id.clone(),
                                    }
                                ))).await;
                            }
                            state.arguments.push_str(args);
                            let item_id = if state.id.is_empty() {
                                "tool_call".to_string()
                            } else {
                                state.id.clone()
                            };
                            let _ = tx_event
                                .send(Ok(ResponseEvent::ToolCallInputDelta {
                                    item_id,
                                    call_id: Some(state.id.clone()),
                                    delta: args.clone(),
                                }))
                                .await;
                        }
                    }
                }
            }

            if let Some(ref finish_reason) = choice.finish_reason {
                if finish_reason == "stop" || finish_reason == "tool_calls" {
                    emit_final_events(
                        &mut text_buf,
                        &mut reasoning_buf,
                        &tool_calls_state,
                        &mut response_id,
                        &tx_event,
                    )
                    .await;
                    return;
                }
            }
        }
    }
}

async fn emit_final_events(
    text_buf: &mut String,
    reasoning_buf: &mut String,
    tool_calls_state: &[ToolCallAccumulator],
    response_id: &mut String,
    tx_event: &mpsc::Sender<Result<ResponseEvent, ApiError>>,
) {
    if !reasoning_buf.is_empty() {
        let output_item = ResponseItem::Reasoning {
            id: "reasoning-0".to_string(),
            summary: vec![],
            content: Some(vec![
                codex_protocol::models::ReasoningItemContent::ReasoningText {
                    text: std::mem::take(reasoning_buf),
                }
            ]),
            encrypted_content: None,
        };
        let _ = tx_event
            .send(Ok(ResponseEvent::OutputItemDone(output_item)))
            .await;
    }

    if !text_buf.is_empty() {
        let output_item = ResponseItem::Message {
            id: None,
            role: "assistant".to_string(),
            content: vec![ContentItem::OutputText {
                text: std::mem::take(text_buf),
            }],
            phase: None,
        };
        let _ = tx_event
            .send(Ok(ResponseEvent::OutputItemDone(output_item)))
            .await;
    }

    for tc in tool_calls_state {
        if !tc.name.is_empty() {
            let output_item = ResponseItem::FunctionCall {
                id: None,
                name: tc.name.clone(),
                namespace: None,
                arguments: tc.arguments.clone(),
                call_id: tc.id.clone(),
            };
            let _ = tx_event
                .send(Ok(ResponseEvent::OutputItemDone(output_item)))
                .await;
        }
    }

    let _ = tx_event
        .send(Ok(ResponseEvent::Completed {
            response_id: std::mem::take(response_id),
            token_usage: Some(TokenUsage::default()),
            end_turn: Some(true),
        }))
        .await;
}

struct ToolCallAccumulator {
    id: String,
    name: String,
    arguments: String,
    added_sent: bool,
}
