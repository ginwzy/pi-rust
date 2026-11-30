use std::io;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use pi_ai::{ContentBlock, Message};
use serde_json::value::{RawValue, to_raw_value};

use super::{Body as StoredBody, Entry, FileEntry, StoredEntry, raw_message, raw_role};
use crate::session::pages::{MapPages, Pages, Range as PageRange};

const MAPPED_IMAGE_MIN: usize = 4 * 1024;

#[derive(Debug)]
pub(super) struct Body {
    pub(super) line: PageRange,
    pub(super) role: Option<Box<str>>,
    pub(super) typed_message: bool,
    pub(super) share_tool_images: bool,
    pub(super) message: Option<Range<usize>>,
}

pub struct ParsedLine<'a> {
    entry: Entry,
    source: Source<'a>,
}

enum Source<'a> {
    Exact { line: &'a str, message: Option<&'a RawValue> },
    Compact { has_message: bool },
}

impl<'a> ParsedLine<'a> {
    pub fn parse(line: &'a str) -> serde_json::Result<Self> {
        if let Some((entry, message)) = Entry::candidate(line) {
            return Ok(Self { entry, source: Source::Exact { line, message } });
        }
        let raw: FileEntry = serde_json::from_str(line)?;
        let has_message = raw.get("message").is_some_and(|value| !value.is_null());
        let compact = to_raw_value(&raw)?;
        Ok(Self { entry: Entry::ordered_raw(&raw, compact), source: Source::Compact { has_message } })
    }

    pub fn entry(&self) -> &Entry {
        &self.entry
    }

    pub(super) fn into_entry(self) -> Entry {
        self.entry
    }

    pub fn is_exact(&self) -> bool {
        matches!(self.source, Source::Exact { .. })
    }
}

impl Body {
    pub(super) fn raw(&self) -> io::Result<&RawValue> {
        Ok(serde_json::from_slice(self.line.bytes()?)?)
    }

    pub(super) fn message(&self) -> io::Result<Option<&RawValue>> {
        let Some(range) = &self.message else { return Ok(None) };
        Ok(Some(serde_json::from_slice(&self.line.bytes()?[range.clone()])?))
    }

    pub(super) fn execution_message(&self) -> io::Result<Option<Message>> {
        let Some(range) = self.message.as_ref().filter(|_| self.share_tool_images) else { return Ok(None) };
        let json = self.line.share(range.clone())?;
        Ok(Message::tool_result_from_mapped_json(json, MAPPED_IMAGE_MIN).ok())
    }
}

/// Streams canonical SDK entries into a private snapshot. Only sealing publishes its entries.
#[derive(Default)]
pub struct PagedHistory {
    pages: Option<Pages>,
    entries: Vec<Entry>,
}

impl PagedHistory {
    pub fn push_line(&mut self, parsed: ParsedLine<'_>) -> io::Result<()> {
        match parsed.source {
            Source::Exact { line, message } => self.store(&parsed.entry, line, message),
            Source::Compact { has_message } => {
                let raw = parsed.entry.ordered_json().expect("compact ordered entry").get();
                self.store(&parsed.entry, raw, if has_message { raw_message(raw)? } else { None })
            }
        }
    }

    pub fn push(&mut self, entry: Entry) -> io::Result<()> {
        match &entry.0.body {
            StoredBody::Native(_) => {
                let raw = serde_json::to_string(&entry)?;
                let message = if entry.native_message().is_some() { raw_message(&raw)? } else { None };
                self.store(&entry, &raw, message)
            }
            StoredBody::OrderedRaw(raw) => self.store(&entry, raw.get(), raw_message(raw.get())?),
            StoredBody::Paged(body) => {
                let raw = body.raw()?;
                self.store(&entry, raw.get(), raw_message(raw.get())?)
            }
        }
    }

    fn store(&mut self, entry: &Entry, raw: &str, message: Option<&RawValue>) -> io::Result<()> {
        let pages = match &mut self.pages {
            Some(pages) => pages,
            slot @ None => slot.insert(Pages::new()?),
        };
        let role = match &entry.0.body {
            StoredBody::Native(_) => entry.native_message().map(|message| Box::from(message.role())),
            StoredBody::Paged(body) => body.role.clone(),
            StoredBody::OrderedRaw(_) if entry.kind() == "message" => {
                message.and_then(raw_role).map(|role| role.into_owned().into_boxed_str())
            }
            StoredBody::OrderedRaw(_) => None,
        };
        let message = message.map(|message| {
            let start = message.get().as_ptr() as usize - raw.as_ptr() as usize;
            start..start + message.get().len()
        });
        let typed_message =
            entry.native_message().is_some() || matches!(&entry.0.body, StoredBody::Paged(body) if body.typed_message);
        let share_tool_images = match &entry.0.body {
            StoredBody::Native(_) => {
                matches!(entry.native_message(), Some(Message::ToolResult(result)) if result.content.iter().any(
                |block| matches!(block, ContentBlock::Image { data, .. } if data.len() >= MAPPED_IMAGE_MIN)))
            }
            StoredBody::Paged(body) => body.share_tool_images,
            StoredBody::OrderedRaw(_) => false,
        };
        let line = pages.push(raw.as_bytes())?;
        self.entries.push(Entry(Arc::new(StoredEntry {
            metadata: entry.0.metadata.clone(),
            encoded_bytes: OnceLock::from(line.len()),
            body: StoredBody::Paged(Body { line, role, typed_message, share_tool_images, message }),
        })));
        Ok(())
    }

    pub fn seal(self, map: MapPages) -> io::Result<Vec<Entry>> {
        if let Some(pages) = self.pages {
            pages.seal(map)?;
        }
        Ok(self.entries)
    }
}
