use std::io::Read;
use std::path::Path;

use pi_agent::Agent;
use pi_ai::providers::faux::FauxProvider;
use pi_ai::{ContentBlock, Message, ThinkingLevel, ToolResultMessage, UserContent, UserMessage};
use serde_json::json;

use super::assert_same;
use crate::agent_session::{
    CreateAgentSessionOptions, CreateServicesOptions, ResourceOptions, create_agent_session,
    create_agent_session_services,
};
use crate::session::entry::PagedHistory;
use crate::session::{Entry, SessionManager};

fn page(manager: &mut SessionManager) {
    let mut pages = PagedHistory::default();
    for entry in manager.entries.drain(..) {
        pages.push(entry).unwrap();
    }
    manager.entries = pages
        .seal(|mut file| {
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes)?;
            Ok(Box::new(bytes))
        })
        .unwrap();
    manager.build_index();
    assert!(manager.has_paged_history());
}

#[tokio::test]
async fn restored_session_metadata_leaves_the_execution_projection_cold() {
    let directory = tempfile::tempdir().unwrap();
    let services = create_agent_session_services(CreateServicesOptions {
        resources: ResourceOptions { home: Some(directory.path().into()), ..ResourceOptions::default() },
        ..CreateServicesOptions::new(directory.path(), &directory.path().join("agent"))
    })
    .await;
    for valid in [true, false] {
        let mut manager = SessionManager::in_memory(directory.path());
        let saved = Message::user("frozen");
        if valid {
            manager.append_thinking_level_change(ThinkingLevel::High).unwrap();
            manager.append_message(&saved).unwrap();
        } else {
            manager.entries.push(Entry::from_json_line(r#"{"type":"message","id":"malformed","parentId":null,"timestamp":"1","message":{"role":"user","content":false,"timestamp":1}}"#).unwrap());
        }
        page(&mut manager);
        assert_eq!(manager.has_context_messages(), valid);
        let mut options = CreateAgentSessionOptions::new(services.clone(), manager);
        options.model = Some(FauxProvider::model());
        let session = create_agent_session(options).await.unwrap().session;
        let agent = session.agent().clone();
        agent.subscribe_async(|_, _| async {});
        agent.update_hooks(|hooks| hooks.temperature = Some(0.5));
        assert_eq!(session.model(), Some(FauxProvider::model()));
        assert!(session.is_idle());
        if valid {
            assert_eq!(session.thinking_level(), ThinkingLevel::High);
        }
        {
            let manager = session.session_manager();
            assert_eq!(manager.entries().iter().any(|entry| entry.kind() == "model_change"), !valid);
            assert!(manager.read_current_projection(|_| ()).is_none());
        }
        drop(session);
        if valid {
            assert_eq!(agent.state().messages, [saved]);
        } else {
            assert!(agent.state().messages.is_empty());
        }
    }
}

#[test]
fn first_reader_and_later_appends_share_the_restored_messages() {
    for manager_first in [true, false] {
        let mut manager = SessionManager::in_memory(Path::new("."));
        manager.append_custom_message_entry("example", UserContent::Text("original".into()), false, None).unwrap();
        page(&mut manager);
        let agent = Agent::with_restored_messages(FauxProvider::model(), manager.restored_messages());
        let messages = if manager_first { manager.build_session_context().messages } else { agent.state().messages };
        manager.append_message(&Message::user("new")).unwrap();
        assert_same(&messages[0], &manager.build_session_context().messages[0]);
        assert_same(&messages[0], &agent.state().messages[0]);
        assert_eq!(agent.state().messages.len(), 1);
    }
}

#[test]
fn first_read_after_replacement_uses_the_frozen_fields_and_preserves_newer_projection() {
    let mut manager = SessionManager::in_memory(Path::new("."));
    manager.append_custom_message_entry("example", UserContent::Text("keep".into()), false, None).unwrap();
    let target = manager.append_message(&Message::user("previous")).unwrap();
    page(&mut manager);
    let restore = manager.restored_messages();
    let before = manager.get_entry(&target).unwrap();
    let old = before.message().unwrap().into_owned();
    let changed = before.with_field("message", Some(json!({"role":"user","content":"replacement","timestamp":2})));
    manager.replace_entry(changed).unwrap();
    let current = manager.build_session_context().messages;
    let frozen = restore();
    assert_same(&current[0], &frozen[0]);
    assert_eq!(frozen[1], old);
    assert_ne!(frozen[1], current[1]);
    assert_same(&current[1], &manager.build_session_context().messages[1]);
}

#[test]
fn projected_tool_images_share_the_verified_bytes_and_keep_their_frozen_version() {
    let image = |data: String| ContentBlock::Image { data: data.into(), mime_type: "image/png".into() };
    let plain = "YWJj".repeat(20_000);
    let saved: Message = ToolResultMessage {
        tool_call_id: "saved-call".into(),
        tool_name: "read".into(),
        content: vec![ContentBlock::text("preview"), image(plain.clone()), image(format!("{plain}\n"))],
        details: Some(json!({"exitCode": 0})),
        ..Default::default()
    }
    .into();
    let mut manager = SessionManager::in_memory(Path::new("."));
    let target = manager.append_message(&saved).unwrap();
    page(&mut manager);
    let raw = manager.get_entry(&target).unwrap().raw_message().unwrap().get().as_bytes().as_ptr_range();
    let messages = manager.restored_messages()();
    assert_eq!(messages, std::slice::from_ref(&saved));
    let Message::ToolResult(result) = &messages[0] else { panic!("tool result") };
    let [_, ContentBlock::Image { data: mapped, .. }, ContentBlock::Image { data: escaped, .. }] =
        result.content.as_slice()
    else {
        panic!("two images")
    };
    let inside = |address| raw.start <= address && address < raw.end;
    assert!(inside(mapped.as_ptr()));
    assert!(!inside(escaped.as_ptr()));
    assert_eq!(mapped.clone().as_ptr(), mapped.as_ptr());
    assert_same(&messages[0], &manager.build_session_context().messages[0]);
    manager.append_context_edit(&target, Some(json!("replaced"))).unwrap();
    let current = manager.build_session_context().messages;
    let Message::ToolResult(result) = &current[0] else { panic!("edited tool result") };
    assert_eq!(result.content, [ContentBlock::text("replaced")]);
    drop(manager);
    assert_eq!(serde_json::to_vec(&messages[0]).unwrap(), serde_json::to_vec(&saved).unwrap());
}

#[test]
fn persisting_a_user_message_shares_its_image_without_storing_the_input_identity() {
    let image = ContentBlock::Image { data: "YWJj".repeat(20_000).into(), mime_type: "image/png".into() };
    let ContentBlock::Image { data, .. } = &image else { unreachable!() };
    let expected = data.as_ptr();
    let live: Message =
        UserMessage { input_id: Some("submission".into()), content: UserContent::Blocks(vec![image]), timestamp: 1 }
            .into();
    let mut manager = SessionManager::in_memory(Path::new("."));
    let entry = manager.append_message(&live).unwrap();
    let Some(Message::User(saved)) = manager.get_entry(&entry).unwrap().native_message() else { panic!("user") };
    assert!(saved.input_id.is_none());
    let UserContent::Blocks(blocks) = &saved.content else { panic!("blocks") };
    let [ContentBlock::Image { data, .. }] = blocks.as_slice() else { panic!("image") };
    assert_eq!(data.as_ptr(), expected);
}
