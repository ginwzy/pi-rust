use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use super::OpenAIResponses;
use super::request::{Compat, outgoing_body};
use crate::providers::mock_server::{MockResponse, MockServer, collect, frame, test_model};
use crate::registry::{ApiProvider, CacheRetention, StreamOptions, payload_hook};
use crate::request::RequestBody;
use crate::types::{AssistantMessage, ContentBlock, Context, Message, Model, StopReason};

#[test]
fn ordered_input_and_model_overrides_reach_both_payloads() {
    let model = Model {
        id: "original".into(),
        sampling_params: json!({"z":0,"model":"provider","stream":"overridden","a":1}).as_object().cloned(),
        ..Default::default()
    };
    let messages = [Message::user("test")];
    for (replacement, expected_input) in [
        (None, r#"[{"role":"user","content":[{"type":"input_text","text":"test"}]}]"#),
        (Some(Value::Null), "null"),
        (Some(json!({"z":"中文\t\"","a":[true, null]})), r#"{"z":"中文\t\"","a":[true,null]}"#),
    ] {
        let mut params = json!({"a":2,"model":null,"b":3}).as_object().unwrap().clone();
        if let Some(input) = replacement {
            params.insert("input".into(), input);
        }
        let expected = format!(
            r#"{{"model":null,"input":{expected_input},"stream":"overridden","store":false,"max_output_tokens":16,"z":0,"a":2,"b":3}}"#
        );
        for hook in [None, Some(payload_hook(|_, _| None))] {
            let options = StreamOptions {
                on_payload: hook,
                cache_retention: Some(CacheRetention::Short),
                sampling_params: Some(params.clone()),
                ..Default::default()
            };
            match outgoing_body(&model, &messages, &options, &Compat::resolve(&model), &BTreeMap::new()).unwrap() {
                RequestBody::Json(tree) => {
                    assert!(options.on_payload.is_some());
                    assert_eq!(tree.to_string(), expected);
                }
                RequestBody::Encoded(bytes) => {
                    assert!(options.on_payload.is_none());
                    assert_eq!(bytes, expected.as_bytes());
                }
                RequestBody::Streaming(_) => panic!("small payload was streamed"),
            }
        }
    }
}

#[test]
fn input_override_still_validates_transcript_tool_calls() {
    let target = Model { id: "test".into(), ..Default::default() };
    let mut assistant = AssistantMessage::empty(&target);
    assistant.stop_reason = StopReason::ToolUse;
    let block: ContentBlock = serde_json::from_value(json!({
        "type":"toolCall", "id":"call_1", "name":"query", "arguments":{"input":42}
    }))
    .unwrap();
    assistant.content.push(block);
    let messages = [Message::from(assistant)];
    let grammar = BTreeMap::from([("query".into(), "input".into())]);
    for hook in [None, Some(payload_hook(|_, _| None))] {
        let options = StreamOptions {
            on_payload: hook,
            sampling_params: json!({"input": null}).as_object().cloned(),
            ..Default::default()
        };
        let result = outgoing_body(&target, &messages, &options, &Compat::resolve(&target), &grammar);
        assert_eq!(
            result.err().as_deref(),
            Some("Grammar tool call \"query\" requires argument \"input\" to be a string.")
        );
    }
}

#[tokio::test]
async fn cancelled_requests_do_not_upload() {
    let server = MockServer::start(MockResponse::Sse(Vec::new())).await;
    let model = test_model("openai-responses", "fixture", &server.base_url);
    let context = Context { messages: vec![Message::user("test")], ..Default::default() };
    for on_payload in [None, Some(payload_hook(|_, _| None))] {
        let options = StreamOptions { api_key: Some("fixture".into()), on_payload, ..Default::default() };
        options.cancel.cancel();
        let (_, message) = collect(OpenAIResponses.stream(&model, &context, options)).await;
        assert_eq!(message.stop_reason, StopReason::Aborted);
    }
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn encoded_streaming_and_hooked_requests_replay_through_redirect_and_retry() {
    let calls = Arc::new(AtomicUsize::new(0));
    let observed = calls.clone();
    let hook = payload_hook(move |body, _| {
        observed.fetch_add(1, Ordering::Relaxed);
        assert_eq!(body["input"][0]["content"][0]["text"], "中文\"\n");
        Some(json!({"new":body["input"],"first":"updated"}))
    });
    for (on_payload, stream_upload) in [(None, false), (None, true), (Some(hook), true)] {
        let frames = vec![frame(None, &json!({"type":"response.completed","response":{"status":"completed"}}))];
        let server = MockServer::sequence(vec![
            MockResponse::with_headers(307, &[("location", "/forward")], ""),
            MockResponse::with_headers(429, &[("retry-after-ms", "0")], ""),
            MockResponse::with_headers(308, &[("location", "/forward")], ""),
            MockResponse::Sse(frames),
        ])
        .await;
        let model = test_model("openai-responses", "fixture", &server.base_url);
        let tail = "x".repeat(300_000);
        let context =
            Context { messages: vec![Message::user("中文\"\n"), Message::user(tail)], ..Default::default() };
        let hooked = on_payload.is_some();
        let options = StreamOptions {
            api_key: Some("fixture".into()),
            max_retries: Some(1),
            #[cfg(unix)]
            map_upload: Some(if stream_upload { |_| panic!("request must bypass mapping") } else { mapped }),
            stream_upload,
            on_payload,
            headers: [("content-type".into(), "application/vnd.test+json".into())].into(),
            ..Default::default()
        };
        let (_, message) = collect(OpenAIResponses.stream(&model, &context, options)).await;
        assert_eq!(message.stop_reason, StopReason::Stop, "{:?}", message.error_message);
        let attempts = server.requests();
        assert_eq!(
            attempts.iter().map(|attempt| attempt.path.as_str()).collect::<Vec<_>>(),
            ["/responses", "/forward", "/responses", "/forward"]
        );
        assert_eq!(attempts[0].body.get("first").is_some(), hooked);
        for attempt in &attempts {
            assert_eq!(attempt.body.to_string(), attempts[0].body.to_string());
            assert_eq!(attempt.headers["content-length"], attempt.body.to_string().len().to_string());
            assert_eq!(attempt.headers["content-type"], "application/vnd.test+json");
        }
        assert_eq!(calls.load(Ordering::Relaxed), usize::from(hooked));
    }
}

#[tokio::test]
async fn streaming_redirects_drop_cross_origin_credentials_and_switch_to_get_when_required() {
    let completed = frame(None, &json!({"type":"response.completed","response":{"status":"completed"}}));
    let target = MockServer::sequence(vec![
        MockResponse::with_headers(303, &[("location", "/events")], ""),
        MockResponse::Sse(vec![completed]),
    ])
    .await;
    let location = format!("{}/forward", target.base_url);
    let entry = MockServer::start(MockResponse::with_headers(307, &[("location", &location)], "")).await;
    let model = test_model("openai-responses", "fixture", &entry.base_url);
    let context = Context { messages: vec![Message::user("\\\n中".repeat(90_000))], ..Default::default() };
    let options = StreamOptions {
        api_key: Some("fixture".into()),
        stream_upload: true,
        headers: [
            ("cf-aig-authorization".into(), "fixture".into()),
            ("cookie".into(), "fixture".into()),
            ("x-api-key".into(), "fixture".into()),
            ("x-compatible".into(), "fixture".into()),
        ]
        .into(),
        ..Default::default()
    };
    let (_, message) = collect(OpenAIResponses.stream(&model, &context, options)).await;
    assert_eq!(message.stop_reason, StopReason::Stop, "{:?}", message.error_message);
    let initial = entry.requests();
    let redirects = target.requests();
    assert_eq!(initial.len(), 1);
    assert_eq!(redirects.len(), 2);
    let [forward, events] = redirects.as_slice() else { unreachable!() };
    assert_eq!(forward.path, "/forward");
    assert_eq!(forward.body, initial[0].body);
    assert_eq!(forward.headers["content-length"], initial[0].headers["content-length"]);
    assert_eq!(events.path, "/events");
    assert!(events.body.is_null());
    assert!(!events.headers.contains_key("content-length"));
    assert!(!events.headers.contains_key("content-type"));
    for redirected in [forward, events] {
        for name in ["authorization", "cf-aig-authorization", "cookie", "x-api-key"] {
            assert!(initial[0].headers.contains_key(name));
            assert!(!redirected.headers.contains_key(name));
        }
        assert_eq!(redirected.headers["x-compatible"], "fixture");
    }
}

#[cfg(unix)]
fn mapped(file: &crate::UploadFile) -> std::io::Result<Box<dyn AsRef<[u8]> + Send + Sync>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    file.as_ref().read_to_end(&mut bytes)?;
    Ok(Box::new(bytes))
}

#[cfg(unix)]
#[tokio::test]
async fn failed_mapping_never_sends_a_request() {
    let server = MockServer::start(MockResponse::Sse(Vec::new())).await;
    let model = test_model("openai-responses", "fixture", &server.base_url);
    let context = Context { messages: vec![Message::user("x".repeat(300_000))], ..Default::default() };
    let options = StreamOptions {
        api_key: Some("fixture".into()),
        map_upload: Some(|_| Err(std::io::Error::other("fixture mapping failed"))),
        ..Default::default()
    };
    let (_, message) = collect(OpenAIResponses.stream(&model, &context, options)).await;
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(message.error_message.as_deref(), Some("fixture mapping failed"));
    assert!(server.requests().is_empty());
}

#[cfg(unix)]
#[tokio::test]
async fn mapping_lives_through_upload_and_drops_at_headers_or_cancellation() {
    use crate::AssistantMessageEvent;
    use futures::StreamExt;
    use std::io::Read;
    use std::time::Duration;

    static OWNERS: AtomicUsize = AtomicUsize::new(0);
    struct Owner(Vec<u8>);
    impl AsRef<[u8]> for Owner {
        fn as_ref(&self) -> &[u8] {
            &self.0
        }
    }
    impl Drop for Owner {
        fn drop(&mut self) {
            OWNERS.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let context = Context { messages: vec![Message::user("x".repeat(300_000))], ..Default::default() };
    let frames = [
        frame(
            None,
            &json!({"type":"response.output_item.added", "output_index":0,"item":{"type":"message","id":"m","content":[]}}),
        ),
        frame(None, &json!({"type":"response.output_text.delta","output_index":0,"delta":"ok"})),
    ];
    for before_headers in [true, false] {
        let response = MockResponse::SseThenHang(frames.to_vec());
        let mut server = MockServer::start(if before_headers {
            MockResponse::Delayed(Duration::from_secs(10), Box::new(response))
        } else {
            response
        })
        .await;
        let options = StreamOptions {
            api_key: Some("fixture".into()),
            map_upload: Some(|sealed| {
                let mut bytes = Vec::new();
                sealed.as_ref().read_to_end(&mut bytes)?;
                OWNERS.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(Owner(bytes)))
            }),
            ..Default::default()
        };
        let cancel = options.cancel.clone();
        let model = test_model("openai-responses", "fixture", &server.base_url);
        let mut stream = OpenAIResponses.stream(&model, &context, options);
        server.request().await;
        if before_headers {
            assert_eq!(OWNERS.load(Ordering::SeqCst), 1);
        } else {
            tokio::time::timeout(Duration::from_secs(5), async {
                while !matches!(stream.next().await.unwrap(), AssistantMessageEvent::TextDelta { .. }) {}
            })
            .await
            .unwrap();
            assert_eq!(OWNERS.load(Ordering::SeqCst), 0);
        }
        cancel.cancel();
        let (_, message) = collect(stream).await;
        assert_eq!(message.stop_reason, StopReason::Aborted);
        assert_eq!(OWNERS.load(Ordering::SeqCst), 0);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn cancellation_returns_while_the_receiver_pauses_mid_upload() {
    use std::time::Duration;
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpSocket;

    let context = Context { messages: vec![Message::user("x".repeat(8 * 1024 * 1024))], ..Default::default() };
    for stream_upload in [false, true] {
        let listener = TcpSocket::new_v4().unwrap();
        listener.set_recv_buffer_size(16 * 1024).unwrap();
        listener.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        let listener = listener.listen(1).unwrap();
        let model = test_model("openai-responses", "fixture", &format!("http://{}", listener.local_addr().unwrap()));
        let options = StreamOptions {
            api_key: Some("fixture".into()),
            map_upload: Some(mapped),
            stream_upload,
            ..Default::default()
        };
        let cancel = options.cancel.clone();
        let stream = OpenAIResponses.stream(&model, &context, options);
        tokio::time::timeout(Duration::from_secs(5), async {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut chunk = [0; 4096];
            assert!(socket.read(&mut chunk).await.unwrap() > 0);
            cancel.cancel();
            let (_, message) = collect(stream).await;
            assert_eq!(message.stop_reason, StopReason::Aborted);
            loop {
                match socket.read(&mut chunk).await {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::ConnectionReset => break,
                    Err(error) => panic!("unexpected receive error: {error}"),
                }
            }
        })
        .await
        .unwrap();
    }
}
