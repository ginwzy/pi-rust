//! Appending entries. Each entry becomes a child of the leaf and the new leaf. Field order
//! follows the upstream object literals so files match ones the TypeScript pi writes.

use pi_ai::{ContentBlock, Message, SystemMessage, ThinkingLevel, Usage, UserContent};
use serde::Serialize;
use serde_json::{Value, json};

use super::SessionManager;
use super::entry::{
    BranchSummaryEntry, CompactionEntry, ContextReplacement, CustomMessageEntry, Entry, EntryData, UsageEntry,
};
use super::ids::{iso_timestamp, parse_iso};

/// Fields of a compaction entry. `first_kept_entry_id: None` keeps nothing before the entry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NewCompaction {
    pub summary: String,
    pub first_kept_entry_id: Option<String>,
    pub tokens_before: u64,
    pub details: Option<Value>,
    pub from_hook: Option<bool>,
    pub usage: Option<Usage>,
}

pub(crate) struct PendingEntry<'a> {
    pub id: String,
    pub parent: Option<&'a str>,
}

impl PendingEntry<'_> {
    fn native(self, kind: &str, data: EntryData) -> Entry {
        Entry::native(kind, self.id, self.parent, iso_timestamp(), data)
    }

    pub fn custom(self, custom_type: &str, data: Option<&Value>) -> serde_json::Result<Entry> {
        match data {
            Some(data) => self.custom_with_data(custom_type, data),
            None => Ok(self.native("custom", EntryData::Custom { custom_type: custom_type.into(), data: None })),
        }
    }

    fn custom_with_data<T: Serialize + ?Sized>(self, custom_type: &str, data: &T) -> serde_json::Result<Entry> {
        Entry::custom_with_data(custom_type, &self.id, self.parent, &iso_timestamp(), data)
    }

    pub fn custom_message(
        self,
        custom_type: &str,
        content: UserContent,
        display: bool,
        details: Option<Value>,
    ) -> Entry {
        self.native(
            "custom_message",
            EntryData::CustomMessage(CustomMessageEntry { custom_type: custom_type.into(), content, display, details }),
        )
    }

    pub fn compaction(self, mut system: Option<SystemMessage>, compaction: NewCompaction) -> Entry {
        let first_kept = compaction.first_kept_entry_id.as_deref().unwrap_or(&self.id).to_owned();
        let timestamp = iso_timestamp();
        if let Some(system) = &mut system {
            system.timestamp = parse_iso(&timestamp).unwrap_or_default();
        }
        Entry::native(
            "compaction",
            self.id,
            self.parent,
            timestamp,
            EntryData::Compaction(CompactionEntry {
                summary: compaction.summary,
                first_kept_entry_id: first_kept,
                tokens_before: compaction.tokens_before,
                details: compaction.details,
                usage: compaction.usage,
                from_hook: compaction.from_hook,
                system_message: system,
            }),
        )
    }

    pub fn context_edit(self, target: &Entry, replacement: Option<Value>) -> anyhow::Result<Entry> {
        if replacement.as_ref().is_some_and(|content| !content.is_string() && !content.is_array()) {
            anyhow::bail!("Context edit replacement must be null or contain string/array content");
        }
        let target_id = target.id();
        let data = target.data();
        let role = match data.as_ref() {
            EntryData::CustomMessage(_) => "custom",
            EntryData::Message(message) if matches!(message.role(), "user" | "assistant" | "toolResult") => {
                message.role()
            }
            _ => anyhow::bail!("Entry {target_id} does not contribute editable model content"),
        };
        let replacement = match replacement {
            Some(Value::String(text)) if matches!(role, "assistant" | "toolResult") => {
                Some(ContextReplacement { content: json!([ContentBlock::text(text)]) })
            }
            Some(content) => Some(ContextReplacement { content }),
            None => None,
        };
        Ok(self.native("context_edit", EntryData::ContextEdit { target_id: target_id.into(), replacement }))
    }

    fn message(self, message: &Message) -> Entry {
        let stored = match message {
            Message::User(user) if user.input_id.is_some() => {
                pi_ai::UserMessage { input_id: None, content: user.content.clone(), timestamp: user.timestamp }.into()
            }
            _ => message.clone(),
        };
        self.native("message", EntryData::Message(stored))
    }
}

impl SessionManager {
    fn append_typed(&mut self, kind: &str, data: EntryData) -> anyhow::Result<String> {
        self.append_entry(self.pending_entry().native(kind, data))
    }

    fn pending_entry(&self) -> PendingEntry<'_> {
        PendingEntry { id: self.new_entry_id(), parent: self.leaf_id() }
    }

    /// Append a message. Summary roles belong in compaction and branch summary entries instead.
    pub fn append_message(&mut self, message: &Message) -> anyhow::Result<String> {
        self.append_entry(self.pending_entry().message(message))
    }

    /// Append a message under an id from [`reserve_entry_id`](Self::reserve_entry_id).
    pub fn append_message_as(&mut self, id: &str, message: &Message) -> anyhow::Result<String> {
        anyhow::ensure!(self.reserved.remove(id), "entry id {id} is not reserved");
        self.append_entry(PendingEntry { id: id.into(), parent: self.leaf_id() }.message(message))
    }

    pub fn append_thinking_level_change(&mut self, level: ThinkingLevel) -> anyhow::Result<String> {
        self.append_typed(
            "thinking_level_change",
            EntryData::ThinkingLevelChange { thinking_level: level.as_str().into() },
        )
    }

    pub fn append_model_change(&mut self, provider: &str, model_id: &str) -> anyhow::Result<String> {
        self.append_typed(
            "model_change",
            EntryData::ModelChange { provider: provider.into(), model_id: model_id.into() },
        )
    }

    /// Model-attributed usage outside the LLM context, such as `cache_warm`.
    pub fn append_usage(
        &mut self,
        kind: &str,
        provider: &str,
        model: &str,
        usage: &Usage,
        note: Option<&str>,
    ) -> anyhow::Result<String> {
        self.append_typed(
            "usage",
            EntryData::Usage(UsageEntry {
                kind: kind.into(),
                provider: provider.into(),
                model: model.into(),
                usage: *usage,
                note: note.filter(|note| !note.is_empty()).map(str::to_owned),
            }),
        )
    }

    /// A compaction with only the required fields.
    pub fn append_compaction(
        &mut self,
        summary: &str,
        first_kept_entry_id: &str,
        tokens_before: u64,
    ) -> anyhow::Result<String> {
        self.append_compaction_with(NewCompaction {
            summary: summary.to_string(),
            first_kept_entry_id: Some(first_kept_entry_id.to_string()),
            tokens_before,
            ..NewCompaction::default()
        })
    }

    /// A compaction entry with its system checkpoint: the replayed prompt and tools at this point.
    pub fn append_compaction_with(&mut self, compaction: NewCompaction) -> anyhow::Result<String> {
        let entry = self.pending_entry().compaction(self.current_system_message(), compaction);
        self.append_entry(entry)
    }

    /// Extension state that never enters the LLM context.
    pub fn append_custom_entry(&mut self, custom_type: &str, data: Option<Value>) -> anyhow::Result<String> {
        let entry = self.pending_entry().custom(custom_type, data.as_ref())?;
        self.append_entry(entry)
    }

    /// Append a custom entry by serializing its borrowed data directly into the stored JSON line.
    pub fn append_custom_entry_with_data<T: Serialize + ?Sized>(
        &mut self,
        custom_type: &str,
        data: &T,
    ) -> anyhow::Result<String> {
        let entry = self.pending_entry().custom_with_data(custom_type, data)?;
        self.append_entry(entry)
    }

    /// Serialize borrowed data once into sealed pages and publish the custom entry after the public write succeeds.
    pub fn append_paged_custom_entry<T: Serialize + ?Sized>(
        &mut self,
        custom_type: &str,
        data: &T,
        map: super::MapPages,
    ) -> anyhow::Result<String> {
        if !self.is_persisted() {
            return self.append_custom_entry_with_data(custom_type, data);
        }
        let pending = self.pending_entry();
        let entry = Entry::paged_custom(custom_type, &pending.id, pending.parent, &iso_timestamp(), data, map)?;
        self.entries.push(entry);
        let result = self.persist_entry(self.entries.len() - 1);
        let entry = self.entries.pop().expect("staged custom entry");
        result?;
        Ok(self.publish_entry(entry))
    }

    /// Set the display name. Line breaks become spaces; an empty name clears it.
    pub fn append_session_info(&mut self, name: &str) -> anyhow::Result<String> {
        let mut sanitized = String::new();
        let mut in_break = false;
        for ch in name.chars() {
            if ch == '\r' || ch == '\n' {
                if !in_break {
                    sanitized.push(' ');
                }
                in_break = true;
            } else {
                sanitized.push(ch);
                in_break = false;
            }
        }
        self.append_typed("session_info", EntryData::SessionInfo { name: Some(sanitized.trim().into()) })
    }

    /// An extension message that enters the LLM context as a `custom` role message.
    pub fn append_custom_message_entry(
        &mut self,
        custom_type: &str,
        content: UserContent,
        display: bool,
        details: Option<Value>,
    ) -> anyhow::Result<String> {
        let entry = self.pending_entry().custom_message(custom_type, content, display, details);
        self.append_entry(entry)
    }

    /// Edit an earlier entry's contribution to future model context on this branch. `None`
    /// omits the target; `Some(content)` (string or block array) replaces only its content.
    pub fn append_context_edit(&mut self, target_id: &str, replacement: Option<Value>) -> anyhow::Result<String> {
        if replacement.as_ref().is_some_and(|content| !content.is_string() && !content.is_array()) {
            anyhow::bail!("Context edit replacement must be null or contain string/array content");
        }
        let Some(target) = self.get_entry(target_id) else { anyhow::bail!("Entry {target_id} not found") };
        if !self.get_branch(None).iter().any(|entry| entry.id() == target_id) {
            anyhow::bail!("Entry {target_id} is not on the active branch");
        }
        let entry = self.pending_entry().context_edit(target, replacement)?;
        self.append_entry(entry)
    }

    /// Set (or clear with `None` or an empty label) a bookmark on an entry.
    pub fn append_label_change(&mut self, target_id: &str, label: Option<&str>) -> anyhow::Result<String> {
        if self.get_entry(target_id).is_none() {
            anyhow::bail!("Entry {target_id} not found");
        }
        let id = self
            .append_typed("label", EntryData::Label { target_id: target_id.into(), label: label.map(str::to_owned) })?;
        let timestamp = self.get_entry(&id).map(|entry| entry.timestamp().to_string()).unwrap_or_default();
        match label.filter(|label| !label.is_empty()) {
            Some(label) => {
                self.labels.insert(target_id.to_string(), (label.to_string(), timestamp));
            }
            None => {
                self.labels.remove(target_id);
            }
        }
        Ok(id)
    }

    /// Move the leaf to `branch_from` (`None` for a new root) and record a summary of the
    /// abandoned path there. `fromId` is the leaf before the move, or `root`.
    pub fn branch_with_summary(
        &mut self,
        branch_from: Option<&str>,
        summary: &str,
        details: Option<Value>,
        from_hook: Option<bool>,
        usage: Option<Usage>,
    ) -> anyhow::Result<String> {
        if let Some(id) = branch_from
            && self.get_entry(id).is_none()
        {
            anyhow::bail!("Entry {id} not found");
        }
        let from_id = self.leaf.clone().unwrap_or_else(|| "root".into());
        self.leaf = branch_from.map(String::from);
        self.bump_revision();
        self.append_typed(
            "branch_summary",
            EntryData::BranchSummary(BranchSummaryEntry {
                from_id,
                summary: summary.into(),
                details,
                usage,
                from_hook,
            }),
        )
    }
}
