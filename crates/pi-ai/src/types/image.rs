use std::borrow::Cow;
use std::fmt;
use std::ops::Deref;
use std::str;
use std::sync::Arc;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::value::RawValue;
use tokio_util::bytes::Bytes;

use super::{ContentBlock, Message, ToolResultMessage};

#[derive(Clone)]
pub struct ImageData(Storage);

#[derive(Clone)]
enum Storage {
    Owned(Arc<String>),
    Mapped(Bytes),
    WithOriginal(Arc<Original>),
}

struct Original {
    encoded: Bytes,
    bytes: Bytes,
}

impl ImageData {
    pub fn from_encoded_and_original(encoded: Bytes, bytes: Bytes) -> Option<Self> {
        let mut buffer = [0; 12 * 1024];
        if encoded.len() != bytes.len().div_ceil(3).checked_mul(4)? {
            return None;
        }
        for (block, original) in encoded.chunks(buffer.len() / 3 * 4).zip(bytes.chunks(buffer.len())) {
            let count = STANDARD.decode_slice(block, &mut buffer).ok()?;
            if buffer[..count] != *original {
                return None;
            }
        }
        Some(Self(Storage::WithOriginal(Arc::new(Original { encoded, bytes }))))
    }

    pub fn original_bytes(&self) -> Option<Bytes> {
        match &self.0 {
            Storage::WithOriginal(original) => Some(original.bytes.clone()),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &str {
        match &self.0 {
            Storage::Owned(data) => data.as_str(),
            Storage::Mapped(data) => str::from_utf8(data).expect("verified UTF-8 image data"),
            Storage::WithOriginal(original) => str::from_utf8(&original.encoded).expect("verified Base64 image data"),
        }
    }
}

impl From<String> for ImageData {
    fn from(data: String) -> Self {
        Self(Storage::Owned(Arc::new(data)))
    }
}

impl From<&str> for ImageData {
    fn from(data: &str) -> Self {
        data.to_owned().into()
    }
}

impl Deref for ImageData {
    type Target = str;

    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl AsRef<[u8]> for ImageData {
    fn as_ref(&self) -> &[u8] {
        self.as_str().as_bytes()
    }
}

impl fmt::Debug for ImageData {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(output)
    }
}

impl fmt::Display for ImageData {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(output)
    }
}

impl PartialEq for ImageData {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for ImageData {}

impl Serialize for ImageData {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for ImageData {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        String::deserialize(deserializer).map(Self::from)
    }
}

impl Message {
    pub fn tool_result_from_mapped_json(json: Bytes, minimum: usize) -> serde_json::Result<Self> {
        let input = str::from_utf8(&json).map_err(serde::de::Error::custom)?;
        let ToolResultMessage {
            tool_call_id,
            tool_name,
            content,
            details,
            usage,
            nested_calls,
            is_error,
            timestamp,
            duration_ms,
        } = serde_json::from_str::<ToolResultMessage<Vec<&RawValue>>>(input)?;
        let content = content
            .into_iter()
            .map(|block| mapped_block(&json, block.get(), minimum))
            .collect::<serde_json::Result<_>>()?;
        Ok(ToolResultMessage {
            tool_call_id,
            tool_name,
            content,
            details,
            usage,
            nested_calls,
            is_error,
            timestamp,
            duration_ms,
        }
        .into())
    }
}

fn mapped_block(json: &Bytes, raw: &str, minimum: usize) -> serde_json::Result<ContentBlock> {
    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct Fields<'a> {
        #[serde(rename = "type")]
        kind: &'a str,
        #[serde(borrow)]
        data: Cow<'a, str>,
        mime_type: String,
    }

    if raw.len() >= minimum
        && let Ok(Fields { kind: "image", data: Cow::Borrowed(data), mime_type }) = serde_json::from_str(raw)
        && data.len() >= minimum
    {
        return Ok(ContentBlock::Image {
            data: ImageData(Storage::Mapped(json.slice_ref(data.as_bytes()))),
            mime_type,
        });
    }
    serde_json::from_str(raw)
}

#[cfg(test)]
mod tests;
