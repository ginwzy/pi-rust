use super::readonly_map;
use crate::session::{MapPages, SessionManager};
use pi_ai::Message;
use serde::ser::{Error, SerializeSeq};
use serde::{Serialize, Serializer};
use std::cell::Cell;
use std::fs;
use std::io;

struct Payload {
    text: String,
    calls: Cell<usize>,
    fail: bool,
}

impl Serialize for Payload {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.calls.set(self.calls.get() + 1);
        let mut parts = serializer.serialize_seq(Some(3))?;
        parts.serialize_element("测试\n\"")?;
        parts.serialize_element(&self.text)?;
        if self.fail {
            return Err(S::Error::custom("partial failure"));
        }
        parts.serialize_element(&self.text)?;
        parts.end()
    }
}

#[test]
fn paged_custom_serializes_once_and_only_publishes_after_writing() {
    let directory = tempfile::tempdir().unwrap();
    let mut manager = SessionManager::create(directory.path(), Some(directory.path()));
    let seed = manager.append_message(&Message::user("seed")).unwrap();
    let path = manager.session_file().unwrap().to_owned();
    let previous = fs::read(&path).unwrap();
    let revision = manager.revision();
    let context = manager.build_session_context();
    let mut payload = Payload { text: "abc".repeat(40_000), calls: Cell::new(0), fail: true };
    let unmapped: MapPages = |_| panic!("partial serialization reached the mapper");
    assert!(manager.append_paged_custom_entry("test", &payload, unmapped).is_err());
    payload.fail = false;
    assert!(
        manager.append_paged_custom_entry("test", &payload, |_| Err(io::ErrorKind::PermissionDenied.into())).is_err()
    );
    assert!(manager.append_paged_custom_entry("test", &payload, |_| Ok(Box::new(Vec::<u8>::new()))).is_err());
    assert_eq!(fs::read(&path).unwrap(), previous);
    let original = directory.path().join("previous");
    fs::rename(&path, &original).unwrap();
    fs::create_dir(&path).unwrap();
    assert!(manager.append_paged_custom_entry("test", &payload, readonly_map).is_err());
    assert_eq!(manager.revision(), revision);
    assert_eq!(manager.entries().len(), 1);
    assert_eq!(manager.leaf_id(), Some(seed.as_str()));
    assert!(!manager.has_paged_history());
    assert_eq!(manager.build_session_context().messages, context.messages);
    assert_eq!(fs::read(&original).unwrap(), previous);
    fs::remove_dir(&path).unwrap();
    fs::rename(original, &path).unwrap();
    let id = manager.append_paged_custom_entry("test", &payload, readonly_map).unwrap();
    assert_eq!(payload.calls.get(), 5);
    let entry = manager.get_entry(&id).unwrap().clone();
    assert!(entry.is_paged());
    let line = entry.to_json_line();
    assert_eq!(entry.encoded_bytes(), line.len());
    let mut expected = previous;
    expected.extend_from_slice(line.as_bytes());
    expected.push(b'\n');
    assert_eq!(fs::read(&path).unwrap(), expected);
    let reopened = SessionManager::open(&path).unwrap();
    assert_eq!(reopened.get_entry(&id).unwrap().to_json_line(), line);
    assert_eq!(manager.build_session_context().messages, context.messages);
    drop(manager);
    assert_eq!(entry.to_json_line(), line);
    let mut memory = SessionManager::in_memory(directory.path());
    let id = memory.append_paged_custom_entry("test", &payload, unmapped).unwrap();
    assert!(!memory.get_entry(&id).unwrap().is_paged());
}
